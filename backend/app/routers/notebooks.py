"""Admin router and lifespan wiring for runtime notebooks, GDrive mounting, and output sync."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, Request, Response

from app import schemas
from app.assets.store import is_nsfw_admin
from app.auth.deps import AuthPrincipal, require_permission
from app.colab.manager import RuntimeManager
from app.db.database import Database
from app.errors import AppError
from app.notebooks.store import NotebookStore, notebook_to_ipynb

router = APIRouter(prefix="/api/admin", tags=["notebooks"])
_READ = Annotated[AuthPrincipal, Depends(require_permission("fleet:read"))]
_LAUNCH = Annotated[AuthPrincipal, Depends(require_permission("fleet:launch"))]
_USE = Annotated[AuthPrincipal, Depends(require_permission("playground:use"))]
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


class NotebookListResponse(schemas.StudioModel):
    items: list[schemas.RuntimeNotebookDTO]


class NotebookDeleteResponse(schemas.StudioModel):
    deleted: bool
    notebook_id: str


class SyncOutputsNowResponse(schemas.StudioModel):
    runtime_id: str
    synced_count: int
    items: list[schemas.RuntimeOutputItemDTO]


def _nb(request: Request) -> NotebookStore:
    return cast(NotebookStore, request.app.state.notebook_store)


def _mgr(request: Request) -> RuntimeManager:
    return cast(RuntimeManager, request.app.state.runtime_manager)


def _forbid_viewer(
    principal: AuthPrincipal, msg: str = "只读角色不允许修改或执行笔记本脚本"
) -> None:
    if principal.role == "viewer":
        raise AppError(403, "permission_denied", msg, error_type="permission_error")


def register_lifespan(app: FastAPI) -> None:
    """Attach NotebookStore to app.state and seed built-in startup templates at startup."""

    async def _startup(application: FastAPI) -> None:
        store = getattr(application.state, "notebook_store", None)
        if not isinstance(store, NotebookStore):
            clock_obj = getattr(application.state, "clock", None)
            clock_fn = (lambda: clock_obj.now()) if clock_obj is not None else None
            store = NotebookStore(db=cast(Database, application.state.db), clock=clock_fn)
            application.state.notebook_store = store
        await store.ensure_builtin_templates()

    hooks = getattr(app.state, "startup_hooks", None)
    if isinstance(hooks, list):
        hooks.append(_startup)


@router.get("/notebooks", response_model=NotebookListResponse)
async def list_notebooks(request: Request, _: _READ) -> NotebookListResponse:
    return NotebookListResponse(items=await _nb(request).list_notebooks())


@router.post("/notebooks", status_code=201, response_model=schemas.RuntimeNotebookDTO)
async def create_notebook(
    body: schemas.NotebookCreateRequest, request: Request, principal: _LAUNCH
) -> schemas.RuntimeNotebookDTO:
    _forbid_viewer(principal)
    return await _nb(request).create_notebook(
        body,
        owner_user_id=principal.user_id,
        owner_username=principal.subject,
    )


@router.post("/notebooks/import-ipynb", status_code=201, response_model=schemas.RuntimeNotebookDTO)
async def import_notebook_ipynb(
    body: schemas.NotebookImportIpynbRequest, request: Request, principal: _LAUNCH
) -> schemas.RuntimeNotebookDTO:
    _forbid_viewer(principal)
    return await _nb(request).import_ipynb(
        body,
        owner_user_id=principal.user_id,
        owner_username=principal.subject,
    )


@router.get("/notebooks/{notebook_id}", response_model=schemas.RuntimeNotebookDTO)
async def get_notebook(
    notebook_id: str, request: Request, _: _READ
) -> schemas.RuntimeNotebookDTO:
    nb = await _nb(request).get_notebook(notebook_id)
    if nb is None:
        raise AppError(
            404,
            "notebook_not_found",
            f"笔记本 '{notebook_id}' 不存在",
            error_type="not_found_error",
        )
    return nb


@router.patch("/notebooks/{notebook_id}", response_model=schemas.RuntimeNotebookDTO)
async def update_notebook(
    notebook_id: str,
    body: schemas.NotebookUpdateRequest,
    request: Request,
    principal: _LAUNCH,
) -> schemas.RuntimeNotebookDTO:
    _forbid_viewer(principal)
    return await _nb(request).update_notebook(notebook_id, body, principal=principal)


@router.delete("/notebooks/{notebook_id}", response_model=NotebookDeleteResponse)
async def delete_notebook(
    notebook_id: str, request: Request, principal: _LAUNCH
) -> NotebookDeleteResponse:
    _forbid_viewer(principal)
    return NotebookDeleteResponse.model_validate(
        await _nb(request).delete_notebook(notebook_id, principal=principal)
    )


@router.get("/notebooks/{notebook_id}/export-ipynb")
async def export_notebook_ipynb(notebook_id: str, request: Request, _: _READ) -> Response:
    nb = await _nb(request).get_notebook(notebook_id)
    if nb is None:
        raise AppError(
            404,
            "notebook_not_found",
            f"笔记本 '{notebook_id}' 不存在",
            error_type="not_found_error",
        )
    ipynb: dict[str, Any] = notebook_to_ipynb(
        nb.name,
        nb.cells,
        gdrive_folder=nb.gdrive_folder,
        gdrive_sync_dirs=nb.gdrive_sync_dirs,
    )
    slug = _SAFE_FILENAME_RE.sub("_", nb.name).strip("_.-") or nb.id
    return Response(
        content=json.dumps(ipynb, ensure_ascii=False, indent=2),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{slug}.ipynb"'},
    )


@router.get("/runtimes/{runtime_id}/notebook", response_model=schemas.RuntimeNotebookStateDTO)
async def get_runtime_notebook(
    runtime_id: str, request: Request, _: _READ
) -> schemas.RuntimeNotebookStateDTO:
    return await _mgr(request).get_runtime_notebook_state(runtime_id)


@router.put("/runtimes/{runtime_id}/notebook", response_model=schemas.RuntimeNotebookStateDTO)
async def update_runtime_notebook(
    runtime_id: str,
    body: schemas.RuntimeNotebookUpdateRequest,
    request: Request,
    principal: _LAUNCH,
) -> schemas.RuntimeNotebookStateDTO:
    _forbid_viewer(principal)
    return await _mgr(request).update_runtime_notebook(runtime_id, body)


@router.post(
    "/runtimes/{runtime_id}/notebook/cells/{cell_id}/run",
    response_model=schemas.NotebookCellExecutionDTO,
)
async def run_runtime_notebook_cell(
    runtime_id: str,
    cell_id: str,
    request: Request,
    principal: _LAUNCH,
    body: schemas.NotebookCellRunRequest | None = None,
) -> schemas.NotebookCellExecutionDTO:
    _forbid_viewer(principal)
    return await _mgr(request).run_runtime_notebook_cell(runtime_id, cell_id, body)


@router.post(
    "/runtimes/{runtime_id}/notebook/run-selected",
    response_model=list[schemas.NotebookCellExecutionDTO],
)
async def run_runtime_selected_cells(
    runtime_id: str,
    body: schemas.NotebookRunSelectedRequest,
    request: Request,
    principal: _LAUNCH,
) -> list[schemas.NotebookCellExecutionDTO]:
    _forbid_viewer(principal)
    return await _mgr(request).run_runtime_selected_cells(runtime_id, body)


@router.post("/runtimes/{runtime_id}/drive/mount", response_model=schemas.RuntimeDTO)
async def mount_runtime_drive(
    runtime_id: str,
    body: schemas.RuntimeDriveMountRequest,
    request: Request,
    principal: _LAUNCH,
) -> schemas.RuntimeDTO:
    _forbid_viewer(principal)
    return await _mgr(request).trigger_runtime_drive_mount(runtime_id, body)


@router.post("/runtimes/{runtime_id}/drive/confirm-auth", response_model=schemas.RuntimeDTO)
async def confirm_runtime_drive_auth(
    runtime_id: str,
    request: Request,
    principal: _LAUNCH,
) -> schemas.RuntimeDTO:
    _forbid_viewer(principal)
    return await _mgr(request).confirm_runtime_drive_auth(runtime_id)


@router.post(
    "/runtimes/{runtime_id}/drive/sync-now",
    response_model=schemas.RuntimeDriveSyncResponseDTO,
)
async def sync_runtime_drive_now(
    runtime_id: str,
    request: Request,
    principal: _USE,
    body: schemas.RuntimeDriveSyncRequest | None = None,
) -> schemas.RuntimeDriveSyncResponseDTO:
    _forbid_viewer(principal)
    include_models = bool(body.include_models) if body is not None else False
    return await _mgr(request).sync_runtime_drive_now(runtime_id, include_models=include_models)


@router.get("/runtimes/{runtime_id}/outputs", response_model=schemas.RuntimeOutputsResponseDTO)
async def list_runtime_outputs(
    runtime_id: str, request: Request, principal: _READ
) -> schemas.RuntimeOutputsResponseDTO:
    return await _mgr(request).list_runtime_outputs(
        runtime_id, include_nsfw=is_nsfw_admin(principal)
    )


@router.post("/runtimes/{runtime_id}/outputs/sync-now", response_model=SyncOutputsNowResponse)
async def sync_runtime_outputs_now(
    runtime_id: str, request: Request, principal: _USE
) -> SyncOutputsNowResponse:
    _forbid_viewer(principal)
    await _mgr(request)._load_runtime_row(runtime_id)
    items = await _mgr(request).sync_runtime_outputs_once(runtime_id=runtime_id)
    if not is_nsfw_admin(principal):
        items = await _mgr(request).filter_nsfw_output_items(items)
    return SyncOutputsNowResponse(runtime_id=runtime_id, synced_count=len(items), items=items)
