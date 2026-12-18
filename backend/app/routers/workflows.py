"""Admin & Production /v1 Workflow Studio routers and lifespan wiring."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app import schemas as s
from app.adapters.comfy_client import ComfyClient, apply_comfy_param_bindings
from app.adapters.comfy_converter import (
    convert_api_prompt_to_ui_workflow,
    sanitize_comfy_workflow_filename,
)
from app.assets.store import StudioAssetStore, is_nsfw_admin, parse_tags_form
from app.auth.deps import (
    AuthPrincipal,
    assert_workflow_allowed,
    assert_workflow_asset_upload_allowed,
    is_workflow_allowed,
    require_any_permission,
    require_inference,
    require_permission,
)
from app.catalog.registry import validate_comfy_workflow_json
from app.colab.manager import RuntimeManager
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.jobs.queue import touch_runtime_activity_for_app
from app.workflows.ffmpeg_ops import FfmpegMediaProcessor, MediaProcessor, MockMediaProcessor
from app.workflows.runner import WorkflowRunner
from app.workflows.store import WorkflowStore

router = APIRouter(tags=["workflows"])
PermUse = Annotated[AuthPrincipal, Depends(require_permission("playground:use"))]
PermWorkflowList = Annotated[
    AuthPrincipal, Depends(require_any_permission("playground:use", "keys:manage"))
]
PermManage = Annotated[AuthPrincipal, Depends(require_permission("settings:manage"))]
InfP = Annotated[AuthPrincipal, Depends(require_inference)]


class WorkflowListResponse(s.StudioModel):
    items: list[s.WorkflowDTO]


class WorkflowRunListResponse(s.StudioModel):
    items: list[s.WorkflowRunDTO]


def _st(req: Request) -> WorkflowStore:
    return cast(WorkflowStore, req.app.state.workflow_store)


def _rn(req: Request) -> WorkflowRunner:
    return cast(WorkflowRunner, req.app.state.workflow_runner)


def _ast(req: Request) -> StudioAssetStore:
    return cast(StudioAssetStore, req.app.state.studio_asset_store)


async def _pub(req: Request, event: str, **payload: Any) -> None:
    await cast(EventBus, req.app.state.event_bus).publish(event, payload)


def _no_viewer(p: AuthPrincipal, msg: str = "Viewer role cannot modify workflows") -> None:
    if p.kind == "admin" and p.role == "viewer":
        raise AppError(403, "permission_denied", msg, error_type="permission_error")


def register_lifespan(app: FastAPI) -> None:
    """Attach WorkflowStore, MediaProcessor, and WorkflowRunner to app.state."""

    async def _startup(application: FastAPI) -> None:
        cfg = cast(Settings, application.state.settings)
        db = cast(Database, application.state.db)
        bus = cast(EventBus, application.state.event_bus)
        ex = cast(dict[str, Any], getattr(application.state, "extra_deps", {}))
        if (astore := getattr(application.state, "studio_asset_store", None)) is None:
            astore = StudioAssetStore(db=db, settings=cfg, clock=ex.get("asset_clock"))
            application.state.studio_asset_store = astore
        if (wstore := getattr(application.state, "workflow_store", None)) is None:
            wstore = WorkflowStore(db=db, clock=ex.get("workflow_clock"))
            application.state.workflow_store = wstore
        await cast(WorkflowStore, wstore).seed_builtins()
        if (mproc := getattr(application.state, "media_processor", None)) is None:
            mproc = ex.get("media_processor") or (
                MockMediaProcessor(allowed_root=cfg.data_dir)
                if cfg.driver_mode == "mock"
                else FfmpegMediaProcessor(
                    allowed_root=cfg.data_dir, ffmpeg_bin=cfg.ffmpeg_bin,
                    max_concurrency=cfg.ffmpeg_max_concurrency, timeout_sec=cfg.ffmpeg_timeout_sec,
                )
            )
            application.state.media_processor = mproc
        if (wrun := getattr(application.state, "workflow_runner", None)) is None:
            wrun = WorkflowRunner(
                app=application, db=db, settings=cfg, event_bus=bus,
                workflow_store=cast(WorkflowStore, wstore),
                asset_store=cast(StudioAssetStore, astore),
                media_processor=cast(MediaProcessor, mproc), clock=ex.get("workflow_clock"),
                comfy_transport=ex.get("comfy_transport"), tts_transport=ex.get("tts_transport"),
                step_hook=ex.get("workflow_step_hook"),
            )
            application.state.workflow_runner = wrun
        if callable(start_fn := getattr(wrun, "start", None)):
            await cast(Callable[[], Awaitable[None]], start_fn)()

    async def _shutdown(application: FastAPI) -> None:
        wrun = getattr(application.state, "workflow_runner", None)
        if callable(stop_fn := getattr(wrun, "shutdown", None)):
            await cast(Callable[[], Awaitable[None]], stop_fn)()

    app.state.startup_hooks.append(_startup)
    app.state.shutdown_hooks.append(_shutdown)


@router.get("/api/admin/workflows", response_model=WorkflowListResponse)
async def admin_list_workflows(
    request: Request, _: PermWorkflowList, category: s.WorkflowCategory | None = None,
    search: str | None = None, published_only: bool = False, include_hidden: bool = False,
) -> WorkflowListResponse:
    items = await _st(request).list_workflows(
        category=category, search=search,
        published_only=published_only, include_hidden=include_hidden,
    )
    return WorkflowListResponse(items=items)


@router.get("/api/admin/workflows/runs", response_model=WorkflowRunListResponse)
async def admin_list_workflow_runs(
    request: Request, principal: PermUse, workflow_id: str | None = None,
    status: s.WorkflowRunStatus | None = None,
    limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
) -> WorkflowRunListResponse:
    items = await _rn(request).list_runs(
        workflow_id=workflow_id, status=status, limit=limit, offset=offset, principal=principal
    )
    return WorkflowRunListResponse(items=items)


@router.get("/api/admin/workflows/runs/{run_id}", response_model=s.WorkflowRunDTO)
async def admin_get_workflow_run(
    run_id: str, request: Request, principal: PermUse
) -> s.WorkflowRunDTO:
    return await _rn(request).get_run(run_id, principal, public_api=False)


@router.post("/api/admin/workflows/runs/{run_id}/cancel", response_model=s.WorkflowRunDTO)
async def admin_cancel_workflow_run(
    run_id: str, request: Request, principal: PermUse
) -> s.WorkflowRunDTO:
    _no_viewer(principal, "Viewer role cannot cancel workflow runs")
    return await _rn(request).cancel_run(run_id, principal, public_api=False)


@router.get("/api/admin/workflows/{workflow_id}", response_model=s.WorkflowDTO)
async def admin_get_workflow(workflow_id: str, request: Request, _: PermUse) -> s.WorkflowDTO:
    if (dto := await _st(request).get_workflow(workflow_id)) is None:
        raise AppError(
            404, "workflow_not_found", "Workflow not found", error_type="not_found_error"
        )
    return dto


@router.post("/api/admin/workflows", status_code=201, response_model=s.WorkflowDTO)
async def admin_create_workflow(
    body: s.WorkflowCreateRequest, request: Request, principal: PermUse
) -> s.WorkflowDTO:
    _no_viewer(principal)
    dto = await _st(request).create_workflow(body, principal)
    await _pub(
        request, "workflow.created", workflow_id=dto.id, name=dto.name, actor=principal.subject
    )
    return dto


@router.put("/api/admin/workflows/{workflow_id}", response_model=s.WorkflowDTO)
async def admin_update_workflow(
    workflow_id: str, body: s.WorkflowUpdateRequest, request: Request, principal: PermUse
) -> s.WorkflowDTO:
    _no_viewer(principal)
    dto = await _st(request).update_workflow(workflow_id, body, principal)
    await _pub(
        request, "workflow.updated", workflow_id=dto.id, name=dto.name,
        version=dto.version, actor=principal.subject,
    )
    return dto


@router.delete("/api/admin/workflows/{workflow_id}", status_code=204)
async def admin_delete_workflow(workflow_id: str, request: Request, principal: PermUse) -> Response:
    _no_viewer(principal)
    d = await _st(request).delete_workflow(workflow_id, principal)
    await _pub(request, "workflow.deleted", workflow_id=d.id, name=d.name, actor=principal.subject)
    return Response(status_code=204)


@router.post("/api/admin/workflows/{workflow_id}/publish", response_model=s.WorkflowDTO)
async def admin_publish_workflow(
    workflow_id: str, body: s.WorkflowPublishRequest, request: Request, principal: PermManage
) -> s.WorkflowDTO:
    _no_viewer(principal, "Viewer role cannot publish workflows")
    dto = await _st(request).set_published(workflow_id, body.is_published, principal)
    await _pub(
        request, "workflow.published", workflow_id=dto.id,
        is_published=dto.is_published, actor=principal.subject,
    )
    return dto


@router.post("/api/admin/workflows/{workflow_id}/visibility", response_model=s.WorkflowDTO)
async def admin_set_workflow_visibility(
    workflow_id: str, body: s.WorkflowVisibilityRequest, request: Request, principal: PermUse
) -> s.WorkflowDTO:
    _no_viewer(principal)
    dto = await _st(request).set_visibility(workflow_id, body.is_hidden, principal)
    await _pub(
        request, "workflow.visibility_updated", workflow_id=dto.id,
        is_hidden=dto.is_hidden, actor=principal.subject,
    )
    return dto


@router.post(
    "/api/admin/workflows/{workflow_id}/launch-plan", response_model=s.WorkflowLaunchPlanDTO
)
async def admin_workflow_launch_plan(
    workflow_id: str, request: Request, _: PermUse
) -> s.WorkflowLaunchPlanDTO:
    return await _rn(request).compute_launch_plan(workflow_id)


@router.post(
    "/api/admin/workflows/{workflow_id}/run", status_code=202, response_model=s.WorkflowRunDTO
)
async def admin_run_workflow(
    workflow_id: str, body: s.WorkflowRunRequest, request: Request, principal: PermUse
) -> s.WorkflowRunDTO:
    _no_viewer(principal, "Viewer role cannot run workflows")
    return await _rn(request).start_run(workflow_id, body, principal, public_api=False)


def _resolve_comfy_node_for_push(
    wf: s.WorkflowDTO, body: s.WorkflowPushToComfyRequest
) -> tuple[str, dict[str, Any], dict[str, str]]:
    if isinstance(body.comfy_workflow_json, dict) and body.comfy_workflow_json:
        validated = validate_comfy_workflow_json(body.comfy_workflow_json)
        if validated is None:
            raise AppError(400, "invalid_comfy_workflow", "Invalid ComfyUI workflow JSON")
        nid = (body.node_id or "custom_comfy_api").strip() or "custom_comfy_api"
        return nid, validated, dict(body.param_bindings or {})
    candidates = [
        n for n in wf.spec.nodes
        if n.type == "custom_comfy_api"
        and isinstance(n.comfy_workflow_json, dict)
        and bool(n.comfy_workflow_json)
    ]
    if body.node_id:
        for n in candidates:
            if n.id == body.node_id:
                assert n.comfy_workflow_json is not None
                return n.id, n.comfy_workflow_json, dict(n.param_bindings)
        raise AppError(
            400, "no_comfy_api_node",
            f"工作流中未找到包含 API JSON 的节点 '{body.node_id}'",
        )
    if not candidates:
        raise AppError(
            400, "no_comfy_api_node", "当前工作流不包含可转入的 ComfyUI API 节点"
        )
    target = candidates[0]
    assert target.comfy_workflow_json is not None
    return target.id, target.comfy_workflow_json, dict(target.param_bindings)


@router.post(
    "/api/admin/workflows/{workflow_id}/push-to-comfyui",
    response_model=s.WorkflowPushToComfyResponseDTO,
)
async def admin_push_workflow_to_comfyui(
    workflow_id: str, body: s.WorkflowPushToComfyRequest, request: Request, principal: PermUse
) -> s.WorkflowPushToComfyResponseDTO:
    _no_viewer(principal, "Viewer role cannot push workflows to ComfyUI")
    if (wf := await _st(request).get_workflow(workflow_id)) is None:
        raise AppError(
            404, "workflow_not_found", "Workflow not found", error_type="not_found_error"
        )
    resolved_node_id, raw_graph, bindings = _resolve_comfy_node_for_push(wf, body)
    mgr = cast(RuntimeManager, request.app.state.runtime_manager)
    if (rt := await mgr.get_runtime(body.runtime_id)) is None:
        raise AppError(
            404, "runtime_not_found",
            f"未找到 GPU 实例 '{body.runtime_id}'", error_type="not_found_error",
        )
    if rt.status != "ready" or rt.comfy_local_port is None:
        raise AppError(
            503, "comfyui_not_ready",
            "该 GPU 实例的 ComfyUI 尚未就绪或未挂载 ComfyUI 服务",
            error_type="service_unavailable_error",
        )

    filename = sanitize_comfy_workflow_filename(body.filename or wf.name, fallback_stem=wf.id)
    cfg = cast(Settings, request.app.state.settings)
    ex = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    comfy_transport = ex.get("comfy_proxy_transport") or ex.get("comfy_transport")
    pure_mock = cfg.driver_mode == "mock" and comfy_transport is None

    clean_inputs: dict[str, Any] = {}
    if body.apply_inputs and bindings:
        for field in wf.spec.inputs:
            if field.default is not None and field.default != "":
                clean_inputs[field.key] = field.default
        for k, v in body.inputs.items():
            if v is not None and v != "":
                clean_inputs[k] = v

    client: ComfyClient | None = (
        None if pure_mock else ComfyClient(port=rt.comfy_local_port, transport=comfy_transport)
    )
    try:
        bsteps: dict[str, dict[str, Any]] = {}
        if body.apply_inputs and bindings:
            for node in wf.spec.nodes:
                key = str(node.params.get("input_key") or node.id)
                if node.type == "input_text" and key in clean_inputs:
                    bsteps[node.id] = {"text": str(clean_inputs[key])}
                elif node.type == "input_asset" and isinstance(
                    raw_aid := clean_inputs.get(key), str
                ) and raw_aid.strip() and client is not None:
                    adto, ap = await _ast(request).resolve_asset_file(
                        raw_aid.strip(), principal=principal
                    )
                    if adto.is_nsfw and not is_nsfw_admin(principal):
                        raise AppError(
                            403,
                            "permission_denied",
                            "Only administrators can access NSFW assets",
                            error_type="permission_error",
                        )
                    raw_bytes = await asyncio.to_thread(ap.read_bytes)
                    uploaded_name = await client.upload_media(
                        raw_bytes, filename=adto.filename, mime_type=adto.mime_type
                    )
                    bsteps[node.id] = {"filename": uploaded_name}

        bctx = {"inputs": clean_inputs, "steps": bsteps}
        graph = (
            apply_comfy_param_bindings(raw_graph, bindings, bctx)
            if body.apply_inputs and bindings
            else raw_graph
        )
        if pure_mock:
            conv = convert_api_prompt_to_ui_workflow(graph, {})
        else:
            assert client is not None
            object_info = await client.get_object_info()
            conv = convert_api_prompt_to_ui_workflow(graph, object_info)
            await client.save_userdata_workflow(
                filename, conv.workflow_json, overwrite=body.overwrite
            )
    finally:
        if client is not None:
            await client.aclose()

    await touch_runtime_activity_for_app(request.app, rt.id)
    workflow_path = f"workflows/{filename}"
    await _pub(
        request, "workflow.pushed_to_comfyui",
        workflow_id=wf.id, runtime_id=rt.id, node_id=resolved_node_id,
        filename=filename, actor=principal.subject,
    )
    return s.WorkflowPushToComfyResponseDTO(
        runtime_id=rt.id,
        runtime_label=rt.label or rt.id,
        node_id=resolved_node_id,
        filename=filename,
        workflow_path=workflow_path,
        comfy_url=rt.comfy_url or f"/comfyui/{rt.id}/",
        node_count=conv.node_count,
        link_count=conv.link_count,
        missing_nodes=conv.missing_nodes,
        warnings=conv.warnings,
    )


@router.get("/v1/workflows", response_model=WorkflowListResponse)
async def v1_list_published_workflows(
    request: Request, principal: InfP,
    category: s.WorkflowCategory | None = None, search: str | None = None,
) -> WorkflowListResponse:
    items = await _st(request).list_workflows(category=category, search=search, published_only=True)
    items = [wf for wf in items if is_workflow_allowed(principal, wf.id)]
    return WorkflowListResponse(items=items)


@router.post("/v1/workflows/assets/upload", status_code=201, response_model=s.StudioAssetDTO)
async def v1_upload_workflow_asset(
    request: Request, principal: InfP, file: UploadFile = File(...),
    title: str = Form(""), tags: str = Form(""),
) -> s.StudioAssetDTO:
    _no_viewer(principal, "Viewer role cannot upload studio assets")
    assert_workflow_asset_upload_allowed(principal)
    has_key = principal.kind == "api_key" and principal.api_key_id
    meta = {"api_key_id": principal.api_key_id} if has_key else {}
    dto = await _ast(request).save_upload(
        file, owner_user_id=principal.user_id, owner_username=principal.subject, title=title,
        tags=parse_tags_form(tags), pinned=False, metadata=meta,
        content_url_prefix="/v1/workflows/assets",
    )
    await _pub(
        request, "asset.created", asset_id=dto.id, kind=dto.kind, source=dto.source,
        size_bytes=dto.size_bytes, actor=principal.subject,
    )
    return dto


@router.get("/v1/workflows/runs/{run_id}", response_model=s.WorkflowRunDTO)
async def v1_get_workflow_run(run_id: str, request: Request, principal: InfP) -> s.WorkflowRunDTO:
    return await _rn(request).get_run(run_id, principal, public_api=True)


@router.post("/v1/workflows/runs/{run_id}/cancel", response_model=s.WorkflowRunDTO)
async def v1_cancel_workflow_run(
    run_id: str, request: Request, principal: InfP
) -> s.WorkflowRunDTO:
    _no_viewer(principal, "Viewer role cannot cancel workflow runs")
    return await _rn(request).cancel_run(run_id, principal, public_api=True)


@router.post("/v1/workflows/{workflow_id}/run", status_code=202, response_model=s.WorkflowRunDTO)
async def v1_run_workflow(
    workflow_id: str, body: s.WorkflowRunRequest, request: Request, principal: InfP
) -> s.WorkflowRunDTO:
    _no_viewer(principal, "Viewer role cannot run workflows")
    assert_workflow_allowed(principal, workflow_id)
    return await _rn(request).start_run(workflow_id, body, principal, public_api=True)


@router.get("/v1/workflows/assets/{asset_id}/content")
async def v1_download_workflow_asset_content(
    asset_id: str, request: Request, principal: InfP
) -> FileResponse:
    dto, path = await _ast(request).resolve_asset_file(
        asset_id, content_url_prefix="/v1/workflows/assets"
    )
    if dto.is_nsfw and principal.kind == "admin" and principal.role not in ("owner", "admin"):
        raise AppError(
            403, "permission_denied", "Only administrators can access NSFW assets",
            error_type="permission_error",
        )
    await _rn(request).verify_public_asset_access(dto, principal)
    return FileResponse(
        path, media_type=dto.mime_type, filename=dto.filename,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/v1/workflows/{workflow_id}", response_model=s.WorkflowDTO)
async def v1_get_published_workflow(
    workflow_id: str, request: Request, principal: InfP
) -> s.WorkflowDTO:
    assert_workflow_allowed(principal, workflow_id)
    dto = await _st(request).get_workflow(workflow_id)
    if dto is None or not dto.is_published or dto.is_hidden:
        msg = "Published workflow not found"
        raise AppError(404, "workflow_not_found", msg, error_type="not_found_error")
    return dto
