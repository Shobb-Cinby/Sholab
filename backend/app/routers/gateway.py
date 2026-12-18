"""OpenAI-compatible multimodal inference gateway (/v1/* and pinned /instances/*)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Any, Literal, cast

import httpx
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import Field
from starlette.background import BackgroundTask

from app.adapters.llm_client import extract_chat_prompt_summary, validate_chat_messages
from app.auth.deps import (
    AuthPrincipal,
    assert_model_allowed,
    assert_runtime_allowed,
    effective_allowed_runtime_ids,
    is_model_allowed,
    is_runtime_allowed,
    require_inference,
)
from app.catalog.registry import (
    get_model_spec,
    list_custom_models,
    validate_comfy_workflow_json,
)
from app.config import Settings
from app.db.database import Database
from app.errors import AppError, redact_secrets
from app.jobs.artifacts import ArtifactStore, read_validated_upload, validate_slug_id
from app.jobs.dispatch import (
    dispatch_chat_completion,
    dispatch_chat_completion_stream,
    dispatch_inference,
)
from app.jobs.media_io import build_media_file_response
from app.jobs.queue import (
    JobQueue,
    list_ready_models_for_app,
    resolve_ready_runtime_for_app,
    touch_runtime_activity_for_app,
    track_runtime_inflight_for_app,
)
from app.schemas import (
    ArtifactDTO,
    ChatCompletionRequest,
    JobDTO,
    JobKind,
    RuntimeDTO,
    StudioModel,
)
from app.voices.catalog import SUPPORTED_VOICE_LANGUAGES, list_native_voices
from app.voices.resolver import resolve_voice_profile_for_synthesis
from app.voices.store import VoiceStore

router = APIRouter(tags=["gateway"])


class _ManagedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing sync job & inflight cleanup even if never iterated."""

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        on_cleanup: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        self._on_cleanup = on_cleanup
        super().__init__(content, background=BackgroundTask(on_cleanup), **kwargs)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await asyncio.shield(cast(Callable[[], Awaitable[Any]], aclose)())
            with contextlib.suppress(Exception):
                await asyncio.shield(self._on_cleanup())


class ImageGenerationRequest(StudioModel):
    model: str = Field(..., min_length=1, max_length=128)
    prompt: str = Field(..., min_length=1, max_length=16000)
    n: int = Field(default=1, ge=1, le=4)
    size: str = Field(default="1024x1024", max_length=32)
    response_format: Literal["url", "b64_json"] = "url"
    async_mode: bool = False
    seed: int | None = None
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg: float | None = Field(default=None, ge=0.0, le=30.0)
    image_url: str | None = None
    workflow_json: dict[str, Any] | None = None


class VideoGenerationRequest(StudioModel):
    model: str = Field(..., min_length=1, max_length=128)
    prompt: str = Field(..., min_length=1, max_length=16000)
    duration_sec: int = Field(default=5, ge=1, le=30)
    size: str = Field(default="832x480", max_length=32)
    fps: int = Field(default=16, ge=8, le=60)
    seed: int | None = None
    workflow_json: dict[str, Any] | None = None


class SpeechCreateRequest(StudioModel):
    model: str = Field(..., min_length=1, max_length=128)
    input: str = Field(..., min_length=1, max_length=16000)
    voice: str = Field(default="default", max_length=128)
    language: str | None = Field(default=None, max_length=32)
    response_format: Literal["wav", "mp3"] = "wav"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    instruct: str | None = Field(default=None, max_length=2000)
    emotion: str | None = Field(default=None, max_length=200)
    pinyin_overrides: dict[str, str] | None = None
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    lora_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    pause_ms: int | None = Field(default=None, ge=0, le=2000)


class VoiceDesignCreateRequest(StudioModel):
    model: str = Field(..., min_length=1, max_length=128)
    input: str = Field(..., min_length=1, max_length=16000)
    voice_description: str = Field(..., min_length=2, max_length=2000)
    language: str | None = Field(default=None, max_length=32)
    response_format: Literal["wav", "mp3"] = "wav"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    pause_ms: int | None = Field(default=None, ge=0, le=2000)


AudioSpeechRequest = SpeechCreateRequest


def _get_job_queue(request: Request) -> JobQueue:
    if (jq := getattr(request.app.state, "job_queue", None)) is None:
        raise AppError(
            503, "job_queue_unavailable", "Inference job queue is not initialized",
            error_type="service_unavailable_error",
        )
    return cast(JobQueue, jq)


def _get_artifact_store(request: Request) -> ArtifactStore:
    if (store := getattr(request.app.state, "artifact_store", None)) is None:
        raise AppError(
            503, "artifact_store_unavailable", "Artifact store is not initialized",
            error_type="service_unavailable_error",
        )
    return cast(ArtifactStore, store)


async def _resolve_model_spec(request: Request, model_id: str) -> Any:
    db = getattr(request.app.state, "db", None)
    if isinstance(db, Database) and model_id in (custom := await list_custom_models(db)):
        return custom[model_id]
    return get_model_spec(model_id)


async def _require_ready_runtime(
    request: Request,
    *,
    principal: AuthPrincipal,
    model_id: str,
    expected_kind: JobKind,
    runtime_id: str | None = None,
) -> RuntimeDTO:
    assert_model_allowed(principal, model_id)
    if runtime_id is not None:
        validate_slug_id(runtime_id, "runtime_id")
        assert_runtime_allowed(principal, runtime_id)
    allowed_rids = effective_allowed_runtime_ids(principal)
    if allowed_rids is not None and len(allowed_rids) == 0:
        raise AppError(
            403,
            "api_key_scope_denied",
            "API key is not permitted to access any runtime",
            error_type="permission_error",
        )
    spec = await _resolve_model_spec(request, model_id)
    if spec is not None and spec.kind != expected_kind:
        raise AppError(
            400, "invalid_model_kind",
            f"Model '{model_id}' is '{spec.kind}' and cannot serve '{expected_kind}' requests",
            param="model",
        )
    runtime = await resolve_ready_runtime_for_app(
        request.app, model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_rids
    )
    if runtime is None:
        if (
            runtime_id is None
            and allowed_rids is not None
            and await resolve_ready_runtime_for_app(request.app, model_id) is not None
        ):
            raise AppError(
                403,
                "api_key_scope_denied",
                f"API key is not permitted to access any ready runtime serving model '{model_id}'",
                error_type="permission_error",
                param="model",
            )
        target = f" on runtime '{runtime_id}'" if runtime_id else " on any ready GPU runtime"
        raise AppError(
            503, "model_not_running",
            f"Model '{model_id}' is offline{target}. "
            "Gateway never auto-spawns GPUs; launch the model from the Admin Console first.",
            error_type="service_unavailable_error", param="model",
        )
    return runtime


async def _run_pinned_openai_handler(
    call: Callable[[], Awaitable[Response | dict[str, Any]]],
) -> Response | dict[str, Any]:
    try:
        return await call()
    except AppError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {
                "message": redact_secrets(exc.message), "type": exc.error_type,
                "param": exc.param, "code": exc.code,
            }},
            headers=exc.headers,
        )


def _iso_to_unix(iso_str: str) -> int:
    try:
        return int(datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return int(time.time())


async def _run_sync_gateway_job(
    request: Request, *, principal: AuthPrincipal, kind: JobKind, model_id: str,
    runtime: RuntimeDTO, prompt: str, params: dict[str, Any],
    input_image: tuple[bytes, str, str] | None = None,
    reference_audio: tuple[bytes, str, str] | None = None,
    mock_prompt_override: str | None = None,
    fallback_error_code: str = "upstream_inference_error",
) -> tuple[JobDTO, ArtifactDTO, bytes, str]:
    settings = cast(Settings, request.app.state.settings)
    db, job_queue = cast(Database, request.app.state.db), _get_job_queue(request)
    extra = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    running_job = await job_queue.create_job_record(
        kind=kind, model_id=model_id, runtime_id=runtime.id,
        api_key_id=principal.api_key_id, prompt=prompt, params=params,
        status="running", progress=25.0,
    )
    cancel_event = job_queue.register_sync_job(running_job.id)
    try:
        if cancel_event.is_set():
            await job_queue.cancel_job(running_job.id)
            raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
        eng = "tts" if kind == "audio" else "comfy"
        with track_runtime_inflight_for_app(request.app, eng, runtime.id):
            out_bytes, mime_type, filename = await dispatch_inference(
                driver_mode=settings.driver_mode, db=db, kind=kind, model_id=model_id,
                runtime=runtime, prompt=prompt, params=params, input_image=input_image,
                reference_audio=reference_audio,
                mock_prompt_override=mock_prompt_override,
                comfy_transport=cast(
                    httpx.AsyncBaseTransport | None, extra.get("comfy_transport")
                ),
                tts_transport=cast(httpx.AsyncBaseTransport | None, extra.get("tts_transport")),
                cancel_event=cancel_event,
                adapter_root=settings.voice_adapters_dir,
            )
        if cancel_event.is_set():
            await job_queue.cancel_job(running_job.id)
            raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
    except asyncio.CancelledError:
        await job_queue.cancel_job(running_job.id)
        raise AppError(
            409, "job_canceled", "Job was canceled", error_type="conflict_error"
        ) from None
    except AppError as exc:
        if exc.code != "job_canceled":
            await job_queue.fail_job(
                job_id=running_job.id,
                error_code=exc.code,
                error_message=redact_secrets(exc.message),
            )
        raise
    except Exception as exc:
        await job_queue.fail_job(
            job_id=running_job.id,
            error_code=fallback_error_code,
            error_message=redact_secrets(str(exc)),
        )
        raise
    finally:
        job_queue.unregister_sync_job(running_job.id)

    completed_job, artifact = await job_queue.complete_job_with_bytes(
        job_id=running_job.id, data=out_bytes, filename=filename, mime_type=mime_type
    )
    if completed_job.status == "canceled":
        raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
    return completed_job, artifact, out_bytes, mime_type


def _audio_response(job: JobDTO, artifact: ArtifactDTO, data: bytes, mime: str) -> Response:
    return Response(
        content=data, media_type=mime,
        headers={
            "X-Job-Id": job.id, "X-Artifact-Id": artifact.id,
            "Content-Disposition": f'inline; filename="{artifact.filename}"',
        },
    )


async def _format_v1_models_response(
    request: Request, pairs: list[tuple[str, RuntimeDTO]]
) -> dict[str, Any]:
    by_model: dict[str, dict[str, Any]] = {}
    for model_id, rt in pairs:
        if (existing := by_model.get(model_id)) is None:
            spec = await _resolve_model_spec(request, model_id)
            by_model[model_id] = {
                "id": model_id, "object": "model", "created": _iso_to_unix(rt.created_at),
                "owned_by": "colab-model-studio", "kind": spec.kind if spec else "image",
                "runtime_ids": [rt.id],
            }
        elif rt.id not in (rids := cast(list[str], existing["runtime_ids"])):
            rids.append(rt.id)
    return {"object": "list", "data": list(by_model.values())}


@router.get("/v1/models")
async def list_v1_models(
    request: Request, principal: AuthPrincipal = Depends(require_inference)
) -> dict[str, Any]:
    pairs = [
        (mid, rt)
        for mid, rt in await list_ready_models_for_app(request.app)
        if is_runtime_allowed(principal, rt.id) and is_model_allowed(principal, mid)
    ]
    return await _format_v1_models_response(request, pairs)


@router.get("/instances/{runtime_id}/v1/models")
async def list_pinned_v1_models(
    runtime_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_inference),
) -> dict[str, Any]:
    validate_slug_id(runtime_id, "runtime_id")
    assert_runtime_allowed(principal, runtime_id)
    pairs = [
        (mid, rt)
        for mid, rt in await list_ready_models_for_app(request.app)
        if rt.id == runtime_id and is_model_allowed(principal, mid)
    ]
    return await _format_v1_models_response(request, pairs)


async def _handle_image_generation(
    request: Request, principal: AuthPrincipal, body: ImageGenerationRequest,
    *, runtime_id: str | None = None,
) -> Response | dict[str, Any]:
    if body.image_url:
        raise AppError(
            400, "remote_url_forbidden",
            "Remote image_url is forbidden; use multipart /v1/images/edits instead.",
            param="image_url",
        )
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=body.model,
        expected_kind="image",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    params: dict[str, Any] = {
        "size": body.size, "n": body.n, "response_format": body.response_format
    }
    if body.workflow_json is not None:
        validate_comfy_workflow_json(body.workflow_json)
    for k, v in (
        ("seed", body.seed), ("steps", body.steps),
        ("cfg", body.cfg), ("workflow_json", body.workflow_json),
    ):
        if v is not None:
            params[k] = v
    if body.async_mode:
        job = await _get_job_queue(request).enqueue_job(
            kind="image", model_id=body.model, runtime_id=runtime.id,
            api_key_id=principal.api_key_id, prompt=body.prompt, params=params,
        )
        return JSONResponse(status_code=202, content={
            "id": job.id, "job_id": job.id, "object": "image.job", "status": job.status,
            "progress": 0, "model": body.model, "created_at": job.created_at,
            "poll_url": f"/v1/jobs/{job.id}",
        })
    data_items: list[dict[str, str]] = []
    primary_job_id = ""
    for idx in range(body.n):
        iter_params = dict(params)
        iter_params["n"] = 1
        if body.seed is not None:
            iter_params["seed"] = body.seed + idx
        mock_override = (
            f"{body.prompt}#n={idx + 1}:seed={iter_params.get('seed', idx)}" if idx > 0 else None
        )
        completed_job, artifact, img_bytes, _ = await _run_sync_gateway_job(
            request,
            principal=principal,
            kind="image",
            model_id=body.model,
            runtime=runtime,
            prompt=body.prompt,
            params=iter_params,
            mock_prompt_override=mock_override,
        )
        if idx == 0:
            primary_job_id = completed_job.id
        key, val = (
            ("b64_json", base64.b64encode(img_bytes).decode("ascii"))
            if body.response_format == "b64_json"
            else ("url", f"/v1/artifacts/{artifact.id}")
        )
        data_items.append({key: val, "revised_prompt": body.prompt})
    return {
        "created": int(time.time()),
        "job_id": primary_job_id,
        "data": data_items,
    }


@router.post("/v1/images/generations", response_model=None)
async def create_image_generation(
    request: Request, body: ImageGenerationRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _handle_image_generation(request, principal, body)


@router.post("/instances/{runtime_id}/v1/images/generations", response_model=None)
async def create_pinned_image_generation(
    runtime_id: str, request: Request, body: ImageGenerationRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_image_generation(request, principal, body, runtime_id=runtime_id)
    )


@router.post("/v1/images/edits", response_model=None)
async def create_image_edit(
    request: Request, image: UploadFile = File(...), prompt: str = Form(...),
    model: str = Form(...), size: str = Form(default="1024x1024"),
    response_format: Literal["url", "b64_json"] = Form(default="url"),
    image_url: str | None = Form(default=None),
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    if image_url:
        raise AppError(
            400, "remote_url_forbidden",
            "Remote image_url is forbidden to prevent SSRF; upload image bytes directly.",
            param="image_url",
        )
    clean_prompt, clean_model = prompt.strip(), model.strip()
    if not clean_prompt:
        raise AppError(400, "invalid_prompt", "Prompt must not be empty")
    if not clean_model:
        raise AppError(400, "invalid_model", "Model must not be empty")
    assert_model_allowed(principal, clean_model)
    settings = cast(Settings, request.app.state.settings)
    img_bytes, img_mime = await read_validated_upload(
        image, max_bytes=settings.max_upload_bytes, allowed_kind="image"
    )
    runtime = await _require_ready_runtime(
        request, principal=principal, model_id=clean_model, expected_kind="image"
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    completed_job, artifact, out_bytes, _ = await _run_sync_gateway_job(
        request, principal=principal, kind="image", model_id=clean_model, runtime=runtime,
        prompt=clean_prompt,
        params={"size": size, "mode": "edit", "response_format": response_format},
        input_image=(img_bytes, image.filename or "input.png", img_mime),
    )
    key, val = (
        ("b64_json", base64.b64encode(out_bytes).decode("ascii"))
        if response_format == "b64_json"
        else ("url", f"/v1/artifacts/{artifact.id}")
    )
    return {
        "created": int(time.time()), "job_id": completed_job.id,
        "data": [{key: val, "revised_prompt": clean_prompt}],
    }


async def _handle_video_generation(
    request: Request, principal: AuthPrincipal, body: VideoGenerationRequest,
    *, runtime_id: str | None = None,
) -> Response:
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=body.model,
        expected_kind="video",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    params: dict[str, Any] = {
        "duration_sec": body.duration_sec, "size": body.size, "fps": body.fps
    }
    if body.seed is not None:
        params["seed"] = body.seed
    if body.workflow_json is not None:
        validate_comfy_workflow_json(body.workflow_json)
        params["workflow_json"] = body.workflow_json
    job = await _get_job_queue(request).enqueue_job(
        kind="video", model_id=body.model, runtime_id=runtime.id,
        api_key_id=principal.api_key_id, prompt=body.prompt, params=params,
    )
    return JSONResponse(status_code=202, content={
        "id": job.id, "job_id": job.id, "object": "video.job", "status": "queued",
        "progress": 0, "model": body.model, "created_at": job.created_at,
        "poll_url": f"/v1/videos/generations/{job.id}", "download_url": None, "video_url": None,
    })


@router.post("/v1/videos/generations", status_code=202, response_model=None)
async def create_video_generation(
    request: Request, body: VideoGenerationRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response:
    return await _handle_video_generation(request, principal, body)


@router.post("/instances/{runtime_id}/v1/videos/generations", status_code=202, response_model=None)
async def create_pinned_video_generation(
    runtime_id: str, request: Request, body: VideoGenerationRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_video_generation(request, principal, body, runtime_id=runtime_id)
    )


@router.get("/v1/jobs/{job_id}")
async def get_v1_job(
    job_id: str, request: Request, principal: AuthPrincipal = Depends(require_inference)
) -> dict[str, Any]:
    validate_slug_id(job_id, "job_id")
    job = await _get_job_queue(request).get_job(job_id, for_admin=False)
    if job is None or (
        principal.kind == "api_key"
        and (job.api_key_id is None or job.api_key_id != principal.api_key_id)
    ):
        raise AppError(
            404, "job_not_found", f"Job '{job_id}' not found",
            error_type="not_found_error",
        )
    dl_url = f"/v1/artifacts/{job.artifact_id}" if (job.status == "succeeded" and job.artifact_id) else None  # noqa: E501
    err = (
        {"code": job.error_code or "job_failed", "message": job.error_message or "Failed"}
        if (job.error_code or job.error_message) else None
    )
    return {
        "id": job.id, "job_id": job.id, "object": f"{job.kind}.job", "status": job.status,
        "progress": job.progress, "model": job.model_id, "created_at": job.created_at,
        "poll_url": f"/v1/jobs/{job.id}", "download_url": dl_url,
        "error": err, "error_message": job.error_message,
    }


@router.get("/v1/videos/generations/{task_id}")
@router.get("/v1/videos/{task_id}")
async def get_video_generation(
    task_id: str, request: Request, principal: AuthPrincipal = Depends(require_inference)
) -> dict[str, Any]:
    validate_slug_id(task_id, "task_id")
    job = await _get_job_queue(request).get_job(task_id, for_admin=False)
    if job is None or job.kind != "video" or (
        principal.kind == "api_key"
        and (job.api_key_id is None or job.api_key_id != principal.api_key_id)
    ):
        raise AppError(
            404, "job_not_found", f"Video generation task '{task_id}' not found",
            error_type="not_found_error",
        )
    url = (
        f"/v1/videos/generations/{job.id}/content"
        if job.status == "succeeded" and job.artifact_id else None
    )
    err = (
        {"code": job.error_code or "job_failed", "message": job.error_message or "Failed"}
        if (job.error_code or job.error_message) else None
    )
    return {
        "id": job.id, "job_id": job.id, "object": "video.job", "status": job.status,
        "progress": job.progress, "model": job.model_id, "created_at": job.created_at,
        "artifact_id": job.artifact_id if job.status == "succeeded" else None,
        "poll_url": f"/v1/videos/generations/{job.id}", "download_url": url,
        "video_url": url, "error": err, "error_message": job.error_message,
    }


@router.get("/v1/videos/generations/{task_id}/content")
@router.get("/v1/videos/{task_id}/content")
async def download_video_generation_content(
    task_id: str, request: Request, principal: AuthPrincipal = Depends(require_inference)
) -> FileResponse:
    validate_slug_id(task_id, "task_id")
    job = await _get_job_queue(request).get_job(task_id, for_admin=False)
    if job is None or job.kind != "video" or (
        principal.kind == "api_key"
        and (job.api_key_id is None or job.api_key_id != principal.api_key_id)
    ):
        raise AppError(
            404, "job_not_found", f"Video generation task '{task_id}' not found",
            error_type="not_found_error",
        )
    if job.status != "succeeded" or not job.artifact_id:
        raise AppError(
            404, "video_not_ready",
            f"Video task '{task_id}' has no completed output yet (status={job.status})",
            error_type="not_found_error",
        )
    art, path = await _get_artifact_store(request).get_artifact_for_read(job.artifact_id)
    return build_media_file_response(path, media_type=art.mime_type, filename=art.filename)


@router.get("/v1/artifacts/{artifact_id:path}")
async def download_v1_artifact(
    artifact_id: str, request: Request, principal: AuthPrincipal = Depends(require_inference)
) -> FileResponse:
    art, path = await _get_artifact_store(request).get_artifact_for_read(artifact_id)
    if principal.kind == "api_key":
        db = cast(Database, request.app.state.db)
        async with db.connection() as conn:
            cur = await conn.execute(
                "SELECT api_key_id FROM jobs WHERE artifact_id = ? LIMIT 1", (art.id,)
            )
            owner_row = await cur.fetchone()
            await cur.close()
        if (
            owner_row is None
            or owner_row["api_key_id"] is None
            or str(owner_row["api_key_id"]) != principal.api_key_id
        ):
            raise AppError(
                404, "artifact_not_found", f"Artifact '{artifact_id}' not found",
                error_type="not_found_error",
            )
    return build_media_file_response(path, media_type=art.mime_type, filename=art.filename)


async def _build_v1_voices_response(
    request: Request,
    *,
    principal: AuthPrincipal,
    model: str | None = None,
    language: str | None = None,
    runtime_id: str | None = None,
) -> dict[str, Any]:
    allowed_models: set[str] | None = None
    if runtime_id is not None:
        validate_slug_id(runtime_id, "runtime_id")
        assert_runtime_allowed(principal, runtime_id)
        pairs = await list_ready_models_for_app(request.app)
        allowed_models = {
            mid for mid, rt in pairs if rt.id == runtime_id and is_model_allowed(principal, mid)
        }
    elif principal.kind == "api_key":
        allowed_rids = effective_allowed_runtime_ids(principal)
        if allowed_rids is not None:
            if not allowed_rids:
                allowed_models = set()
            else:
                rid_set = set(allowed_rids)
                pairs = await list_ready_models_for_app(request.app)
                allowed_models = {mid for mid, rt in pairs if rt.id in rid_set}
        if principal.allowed_models is not None:
            key_models = set(principal.allowed_models)
            allowed_models = key_models if allowed_models is None else (allowed_models & key_models)
    native = list_native_voices(model_id=model, language=language)
    if allowed_models is not None:
        native = [v for v in native if v.model in allowed_models]
    custom_items: list[dict[str, Any]] = []
    vs = cast(VoiceStore | None, getattr(request.app.state, "voice_store", None))
    if vs is not None:
        for prof in await vs.list_voices(model_id=model, language=language):
            if allowed_models is not None and prof.model_id not in allowed_models:
                continue
            custom_items.append({
                "id": prof.id,
                "model": prof.model_id,
                "name": prof.name,
                "language": prof.language,
                "languages": prof.languages,
                "voice_type": prof.voice_type,
                "lora_status": prof.lora_status,
                "description": prof.description,
                "source": "custom",
            })
    native_map = {
        f"{v.id}:{v.model}": {**v.model_dump(mode="json"), "source": "native"}
        for v in native
    }
    return {
        "object": "list",
        "voices": [*native_map.values(), *custom_items],
        "languages": [lang.model_dump(mode="json") for lang in SUPPORTED_VOICE_LANGUAGES],
    }


@router.get("/v1/audio/voices")
async def list_v1_audio_voices(
    request: Request,
    model: str | None = None,
    language: str | None = None,
    principal: AuthPrincipal = Depends(require_inference),
) -> dict[str, Any]:
    return await _build_v1_voices_response(
        request, principal=principal, model=model, language=language
    )


@router.get("/instances/{runtime_id}/v1/audio/voices")
async def list_pinned_v1_audio_voices(
    runtime_id: str,
    request: Request,
    model: str | None = None,
    language: str | None = None,
    principal: AuthPrincipal = Depends(require_inference),
) -> dict[str, Any]:
    return await _build_v1_voices_response(
        request, principal=principal, model=model, language=language, runtime_id=runtime_id
    )


async def _handle_audio_speech(
    request: Request, principal: AuthPrincipal, body: SpeechCreateRequest,
    *, runtime_id: str | None = None,
) -> Response:
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=body.model,
        expected_kind="audio",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    params: dict[str, Any] = {
        "voice": body.voice, "response_format": body.response_format, "speed": body.speed
    }
    for k, v in (
        ("language", body.language),
        ("instruct", body.instruct),
        ("emotion", body.emotion),
        ("pinyin_overrides", body.pinyin_overrides),
        ("cfg_value", body.cfg_value),
        ("inference_timesteps", body.inference_timesteps),
        ("lora_scale", body.lora_scale),
        ("pause_ms", body.pause_ms),
    ):
        if v is not None and v != "":
            params[k] = v
    eff_params, ref_audio, _profile = await resolve_voice_profile_for_synthesis(
        request.app, voice_ref=body.voice, params=params, principal=principal
    )
    job, art, data, mime = await _run_sync_gateway_job(
        request, principal=principal, kind="audio", model_id=body.model, runtime=runtime,
        prompt=body.input, params=eff_params, reference_audio=ref_audio,
        fallback_error_code="upstream_tts_error",
    )
    return _audio_response(job, art, data, mime)


@router.post("/v1/audio/speech", response_model=None)
async def create_audio_speech(
    request: Request, body: SpeechCreateRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response:
    return await _handle_audio_speech(request, principal, body)


@router.post("/instances/{runtime_id}/v1/audio/speech", response_model=None)
async def create_pinned_audio_speech(
    runtime_id: str, request: Request, body: SpeechCreateRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_audio_speech(request, principal, body, runtime_id=runtime_id)
    )


async def _handle_audio_design(
    request: Request, principal: AuthPrincipal, body: VoiceDesignCreateRequest,
    *, runtime_id: str | None = None,
) -> Response:
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=body.model,
        expected_kind="audio",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    params: dict[str, Any] = {
        "mode": "design",
        "voice_description": body.voice_description.strip(),
        "response_format": body.response_format,
        "speed": body.speed,
    }
    for k, v in (
        ("language", body.language),
        ("cfg_value", body.cfg_value),
        ("inference_timesteps", body.inference_timesteps),
        ("pause_ms", body.pause_ms),
    ):
        if v is not None and v != "":
            params[k] = v
    job, art, data, mime = await _run_sync_gateway_job(
        request, principal=principal, kind="audio", model_id=body.model, runtime=runtime,
        prompt=body.input, params=params, fallback_error_code="upstream_tts_error",
    )
    return _audio_response(job, art, data, mime)


@router.post("/v1/audio/design", response_model=None)
async def create_audio_design(
    request: Request, body: VoiceDesignCreateRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response:
    return await _handle_audio_design(request, principal, body)


@router.post("/instances/{runtime_id}/v1/audio/design", response_model=None)
async def create_pinned_audio_design(
    runtime_id: str, request: Request, body: VoiceDesignCreateRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_audio_design(request, principal, body, runtime_id=runtime_id)
    )


async def _handle_audio_clone(
    request: Request,
    principal: AuthPrincipal,
    *,
    input: str,
    model: str,
    response_format: Literal["wav", "mp3"],
    speed: float,
    language: str | None,
    reference_text: str | None,
    instruct: str | None,
    emotion: str | None,
    pinyin_overrides: str | None,
    cfg_value: float | None,
    inference_timesteps: int | None,
    x_vector_only: bool | None,
    pause_ms: int | None,
    upload: UploadFile | None,
    audio_url: str | None,
    reference_audio_url: str | None,
    runtime_id: str | None = None,
) -> Response:
    if audio_url or reference_audio_url:
        raise AppError(
            400, "remote_url_forbidden",
            "Remote audio URLs are forbidden; upload reference audio via multipart form.",
            param="reference_audio",
        )
    if not math.isfinite(speed) or not (0.25 <= speed <= 4.0):
        raise AppError(
            400,
            "invalid_speed",
            "speed must be a finite number between 0.25 and 4.0",
            param="speed",
        )
    if cfg_value is not None and (not math.isfinite(cfg_value) or not (0.0 <= cfg_value <= 20.0)):
        raise AppError(
            400,
            "invalid_cfg_value",
            "cfg_value must be a finite number between 0.0 and 20.0",
            param="cfg_value",
        )
    if inference_timesteps is not None and not (1 <= inference_timesteps <= 128):
        raise AppError(
            400,
            "invalid_inference_timesteps",
            "inference_timesteps must be between 1 and 128",
            param="inference_timesteps",
        )
    if pause_ms is not None and not (0 <= pause_ms <= 10000):
        raise AppError(
            400,
            "invalid_pause_ms",
            "pause_ms must be between 0 and 10000",
            param="pause_ms",
        )
    if upload is None:
        raise AppError(
            400, "missing_reference_audio",
            "Multipart reference_audio file is required for voice cloning", param="reference_audio",
        )
    clean_text, clean_model = input.strip(), model.strip()
    if not clean_text:
        raise AppError(400, "invalid_input", "Input text is required")
    if not clean_model:
        raise AppError(400, "invalid_model", "Model ID is required")
    assert_model_allowed(principal, clean_model)
    if runtime_id is not None:
        validate_slug_id(runtime_id, "runtime_id")
        assert_runtime_allowed(principal, runtime_id)
    settings = cast(Settings, request.app.state.settings)
    ref_bytes, ref_mime = await read_validated_upload(
        upload, max_bytes=settings.max_upload_bytes, allowed_kind="audio"
    )
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=clean_model,
        expected_kind="audio",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)
    params: dict[str, Any] = {"mode": "clone", "response_format": response_format, "speed": speed}
    for k, v in (
        ("reference_text", reference_text),
        ("language", language),
        ("instruct", instruct),
        ("emotion", emotion),
        ("cfg_value", cfg_value),
        ("inference_timesteps", inference_timesteps),
        ("x_vector_only", x_vector_only),
        ("pause_ms", pause_ms),
    ):
        if v is not None and v != "":
            params[k] = v
    if pinyin_overrides:
        try:
            if isinstance(parsed := json.loads(pinyin_overrides), dict):
                params["pinyin_overrides"] = {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError as exc:
            raise AppError(400, "invalid_pinyin_overrides", f"Invalid JSON: {exc}") from exc
    job, art, data, mime = await _run_sync_gateway_job(
        request, principal=principal, kind="audio", model_id=clean_model, runtime=runtime,
        prompt=clean_text, params=params,
        reference_audio=(ref_bytes, upload.filename or "ref.wav", ref_mime),
        fallback_error_code="upstream_tts_error",
    )
    return _audio_response(job, art, data, mime)


@router.post("/v1/audio/clone", response_model=None)
async def create_audio_clone(
    request: Request,
    input: str = Form(...),
    model: str = Form(...),
    response_format: Literal["wav", "mp3"] = Form(default="wav"),
    speed: float = Form(default=1.0),
    language: str | None = Form(default=None),
    reference_text: str | None = Form(default=None),
    instruct: str | None = Form(default=None),
    emotion: str | None = Form(default=None),
    pinyin_overrides: str | None = Form(default=None),
    cfg_value: float | None = Form(default=None),
    inference_timesteps: int | None = Form(default=None),
    x_vector_only: bool | None = Form(default=None),
    pause_ms: int | None = Form(default=None),
    reference_audio: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    audio_url: str | None = Form(default=None),
    reference_audio_url: str | None = Form(default=None),
    principal: AuthPrincipal = Depends(require_inference),
) -> Response:
    return await _handle_audio_clone(
        request, principal, input=input, model=model, response_format=response_format,
        speed=speed, language=language, reference_text=reference_text, instruct=instruct,
        emotion=emotion, pinyin_overrides=pinyin_overrides, cfg_value=cfg_value,
        inference_timesteps=inference_timesteps, x_vector_only=x_vector_only, pause_ms=pause_ms,
        upload=reference_audio or file or audio, audio_url=audio_url,
        reference_audio_url=reference_audio_url,
    )


@router.post("/instances/{runtime_id}/v1/audio/clone", response_model=None)
async def create_pinned_audio_clone(
    runtime_id: str,
    request: Request,
    input: str = Form(...),
    model: str = Form(...),
    response_format: Literal["wav", "mp3"] = Form(default="wav"),
    speed: float = Form(default=1.0),
    language: str | None = Form(default=None),
    reference_text: str | None = Form(default=None),
    instruct: str | None = Form(default=None),
    emotion: str | None = Form(default=None),
    pinyin_overrides: str | None = Form(default=None),
    cfg_value: float | None = Form(default=None),
    inference_timesteps: int | None = Form(default=None),
    x_vector_only: bool | None = Form(default=None),
    pause_ms: int | None = Form(default=None),
    reference_audio: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    audio_url: str | None = Form(default=None),
    reference_audio_url: str | None = Form(default=None),
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_audio_clone(
            request, principal, input=input, model=model, response_format=response_format,
            speed=speed, language=language, reference_text=reference_text, instruct=instruct,
            emotion=emotion, pinyin_overrides=pinyin_overrides, cfg_value=cfg_value,
            inference_timesteps=inference_timesteps, x_vector_only=x_vector_only,
            pause_ms=pause_ms, upload=reference_audio or file or audio, audio_url=audio_url,
            reference_audio_url=reference_audio_url, runtime_id=runtime_id,
        )
    )


def _build_chat_upstream_payload(
    body: ChatCompletionRequest, messages_dicts: list[dict[str, Any]]
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": body.model,
        "messages": messages_dicts,
        "stream": body.stream,
    }
    for key, val in (
        ("temperature", body.temperature),
        ("top_p", body.top_p),
        ("max_tokens", body.max_tokens),
        ("max_completion_tokens", body.max_completion_tokens),
        ("stop", body.stop),
        ("tools", body.tools),
        ("tool_choice", body.tool_choice),
        ("response_format", body.response_format),
        ("seed", body.seed),
    ):
        if val is not None:
            payload[key] = val
    return payload


async def _handle_chat_completion(
    request: Request,
    principal: AuthPrincipal,
    body: ChatCompletionRequest,
    *,
    runtime_id: str | None = None,
) -> Response:
    settings = cast(Settings, request.app.state.settings)
    messages_dicts = [m.model_dump(exclude_none=True) for m in body.messages]
    image_count = validate_chat_messages(
        messages_dicts, max_upload_bytes=settings.max_upload_bytes
    )
    runtime = await _require_ready_runtime(
        request,
        principal=principal,
        model_id=body.model,
        expected_kind="chat",
        runtime_id=runtime_id,
    )
    await touch_runtime_activity_for_app(request.app, runtime.id)

    payload = _build_chat_upstream_payload(body, messages_dicts)
    prompt_summary = extract_chat_prompt_summary(messages_dicts)
    job_params: dict[str, Any] = {
        "stream": body.stream,
        "message_count": len(messages_dicts),
        "image_count": image_count,
    }
    if body.temperature is not None:
        job_params["temperature"] = body.temperature
    if body.max_tokens is not None:
        job_params["max_tokens"] = body.max_tokens
    if body.max_completion_tokens is not None:
        job_params["max_completion_tokens"] = body.max_completion_tokens
    if body.tools:
        job_params["tool_count"] = len(body.tools)

    job_queue = _get_job_queue(request)
    extra = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    llm_transport = cast(httpx.AsyncBaseTransport | None, extra.get("llm_transport"))

    running_job = await job_queue.create_job_record(
        kind="chat",
        model_id=body.model,
        runtime_id=runtime.id,
        api_key_id=principal.api_key_id,
        prompt=prompt_summary,
        params=job_params,
        status="running",
        progress=25.0,
    )
    cancel_event = job_queue.register_sync_job(running_job.id)

    if not body.stream:
        try:
            if cancel_event.is_set():
                await job_queue.cancel_job(running_job.id)
                raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
            with track_runtime_inflight_for_app(request.app, "llm", runtime.id):
                result = await dispatch_chat_completion(
                    driver_mode=settings.driver_mode,
                    model_id=body.model,
                    runtime=runtime,
                    payload=payload,
                    llm_transport=llm_transport,
                    cancel_event=cancel_event,
                )
            if cancel_event.is_set():
                await job_queue.cancel_job(running_job.id)
                raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
        except asyncio.CancelledError:
            await job_queue.cancel_job(running_job.id)
            raise AppError(
                409, "job_canceled", "Job was canceled", error_type="conflict_error"
            ) from None
        except AppError as exc:
            if exc.code != "job_canceled":
                await job_queue.fail_job(
                    job_id=running_job.id,
                    error_code=exc.code,
                    error_message=redact_secrets(exc.message),
                )
            raise
        except Exception as exc:
            await job_queue.fail_job(
                job_id=running_job.id,
                error_code="upstream_llm_error",
                error_message=redact_secrets(str(exc)) or "LLM completion failed",
            )
            raise
        finally:
            job_queue.unregister_sync_job(running_job.id)

        completed_job = await job_queue.complete_job_without_artifact(running_job.id)
        if completed_job.status == "canceled":
            raise AppError(409, "job_canceled", "Job was canceled", error_type="conflict_error")
        return JSONResponse(content=result, headers={"X-Job-Id": completed_job.id})

    terminal_set = False
    cleaned_up = False
    inflight_cm = track_runtime_inflight_for_app(request.app, "llm", runtime.id)
    inflight_cm.__enter__()
    inflight_active = True

    def _release_inflight() -> None:
        nonlocal inflight_active
        if inflight_active:
            inflight_active = False
            inflight_cm.__exit__(None, None, None)

    async def _cleanup_stream_job() -> None:
        nonlocal cleaned_up, terminal_set
        _release_inflight()
        if cleaned_up:
            return
        cleaned_up = True
        cancel_event.set()
        job_queue.unregister_sync_job(running_job.id)
        if not terminal_set:
            terminal_set = True
            with contextlib.suppress(Exception):
                await job_queue.cancel_job(running_job.id)

    async def _sse_stream() -> AsyncIterator[str]:
        nonlocal terminal_set
        try:
            try:
                async with contextlib.aclosing(
                    dispatch_chat_completion_stream(
                        driver_mode=settings.driver_mode,
                        model_id=body.model,
                        runtime=runtime,
                        payload=payload,
                        llm_transport=llm_transport,
                        cancel_event=cancel_event,
                    )
                ) as stream:
                    async for chunk in stream:
                        if cancel_event.is_set():
                            await job_queue.cancel_job(running_job.id)
                            terminal_set = True
                            return
                        yield chunk
            finally:
                _release_inflight()
            if cancel_event.is_set():
                await job_queue.cancel_job(running_job.id)
            else:
                await job_queue.complete_job_without_artifact(running_job.id)
            terminal_set = True
        except asyncio.CancelledError:
            if not terminal_set:
                with contextlib.suppress(Exception):
                    await job_queue.cancel_job(running_job.id)
                terminal_set = True
            raise
        except AppError as exc:
            if not terminal_set and exc.code != "job_canceled":
                await job_queue.fail_job(
                    job_id=running_job.id,
                    error_code=exc.code,
                    error_message=redact_secrets(exc.message),
                )
                terminal_set = True
            err_payload = {
                "error": {
                    "message": redact_secrets(exc.message),
                    "type": exc.error_type,
                    "param": exc.param,
                    "code": exc.code,
                }
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            if not terminal_set:
                await job_queue.fail_job(
                    job_id=running_job.id,
                    error_code="upstream_llm_error",
                    error_message=redact_secrets(str(exc)) or "LLM stream failed",
                )
                terminal_set = True
            err_payload = {
                "error": {
                    "message": redact_secrets(str(exc)) or "LLM stream failed",
                    "type": "server_error",
                    "param": None,
                    "code": "upstream_llm_error",
                }
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            await _cleanup_stream_job()

    return _ManagedStreamingResponse(
        _sse_stream(),
        on_cleanup=_cleanup_stream_job,
        media_type="text/event-stream",
        headers={
            "X-Job-Id": running_job.id,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/v1/chat/completions", response_model=None)
async def create_chat_completion(
    request: Request,
    body: ChatCompletionRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response:
    return await _handle_chat_completion(request, principal, body)


@router.post("/instances/{runtime_id}/v1/chat/completions", response_model=None)
async def create_pinned_chat_completion(
    runtime_id: str,
    request: Request,
    body: ChatCompletionRequest,
    principal: AuthPrincipal = Depends(require_inference),
) -> Response | dict[str, Any]:
    return await _run_pinned_openai_handler(
        lambda: _handle_chat_completion(request, principal, body, runtime_id=runtime_id)
    )
