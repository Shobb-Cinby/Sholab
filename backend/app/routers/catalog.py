"""Admin catalog router exposing built-in + custom GPU/model specs and JSON import."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import cast

from fastapi import APIRouter, Depends, FastAPI, Query, Request

from app import schemas as s
from app.auth.deps import AuthPrincipal, require_permission
from app.catalog import registry as reg
from app.catalog.hf_search import search_huggingface_models
from app.catalog.tracker_sync import FetchMarkdownFn, GDriveTrackerService
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.errors import AppError
from app.events import EventBus

router = APIRouter(prefix="/api/admin", tags=["catalog"])

_UPSERT_CUSTOM_MODEL_SQL = (
    "INSERT INTO custom_models (id, spec_json, source, updated_at) VALUES (?, ?, 'custom', ?) "
    "ON CONFLICT(id) DO UPDATE SET "
    "spec_json = excluded.spec_json, source = 'custom', updated_at = excluded.updated_at"
)


def _db_bus(request: Request) -> tuple[Database, EventBus]:
    return cast(Database, request.app.state.db), cast(EventBus, request.app.state.event_bus)


@router.get("/catalog", response_model=s.CatalogResponseDTO)
async def read_catalog(
    request: Request, _: AuthPrincipal = Depends(require_permission("fleet:read"))
) -> s.CatalogResponseDTO:
    """Return effective GPU profiles and built-in + imported models (strictly read-only)."""
    return await reg.get_effective_catalog(cast(Database, request.app.state.db))


@router.put("/catalog/gpu-rates", response_model=s.CatalogResponseDTO)
async def put_catalog_gpu_rates(
    body: s.GpuRatesUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.CatalogResponseDTO:
    """Persist custom GPU CU/hr rates (or reset specific GPUs to default when value is null)."""
    db, bus = _db_bus(request)
    catalog = await reg.update_gpu_rates(db, body.rates)
    await bus.publish(
        "catalog.updated",
        {"action": "gpu_rates", "gpu_types": sorted(body.rates.keys()), "actor": principal.subject},
    )
    return catalog


@router.get("/catalog/hf-search", response_model=s.HfModelSearchResponseDTO)
async def search_hf_catalog(
    request: Request,
    q: str = Query(default="", max_length=120),
    kind: s.JobKind | None = Query(default=None),
    limit: int = Query(default=8, ge=1, le=15),
    _: AuthPrincipal = Depends(require_permission("fleet:read")),
) -> s.HfModelSearchResponseDTO:
    """Fuzzy-search Hugging Face Hub models with suggested specs (strictly read-only)."""
    hook = cast(
        Callable[..., Awaitable[s.HfModelSearchResponseDTO]] | None,
        getattr(request.app.state, "hf_search_fn", None),
    )
    if hook is not None:
        return await hook(q, kind=kind, limit=limit)
    return await search_huggingface_models(q, kind=kind, limit=limit)


@router.post("/catalog/import", response_model=s.CatalogImportResponseDTO)
async def import_catalog_models(
    body: s.CatalogImportRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.CatalogImportResponseDTO:
    """Upsert custom open-weight model specifications into the catalog."""
    db, bus = _db_bus(request)
    validated = [reg.validate_custom_model_spec(item) for item in body.models]
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        for spec in validated:
            await conn.execute(
                _UPSERT_CUSTOM_MODEL_SQL, (spec.id, reg.serialize_model_spec(spec), now_iso)
            )
    mids = [item.id for item in validated]
    ev = {
        "action": "import", "imported_count": len(mids),
        "model_ids": mids, "actor": principal.subject,
    }
    await bus.publish("catalog.updated", ev)
    return s.CatalogImportResponseDTO(
        imported_count=len(mids), model_ids=mids, catalog=await reg.get_effective_catalog(db)
    )


@router.put("/catalog/models/{model_id}/comfy-config", response_model=s.CatalogResponseDTO)
async def update_model_comfy_config(
    model_id: str,
    body: s.ModelComfyConfigRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.CatalogResponseDTO:
    """Persist ComfyUI workflow JSON, custom node repos, and HF weights for a model."""
    db, bus = _db_bus(request)
    catalog = await reg.get_effective_catalog(db)
    target = next((m for m in catalog.models if m.id == model_id), None)
    if target is None:
        raise AppError(
            status_code=404, code="model_not_found",
            message=f"未找到模型 '{model_id}'", error_type="not_found_error",
        )
    wf_json = reg.validate_comfy_workflow_json(body.comfy_workflow_json)
    nodes = reg.validate_custom_nodes(body.custom_nodes)
    hf_files = reg.validate_hf_files(body.hf_files)
    updated = target.model_copy(
        update={
            "source": "custom", "comfy_workflow_json": wf_json,
            "custom_nodes": nodes, "hf_files": hf_files,
        }
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            _UPSERT_CUSTOM_MODEL_SQL, (updated.id, reg.serialize_model_spec(updated), utc_now_iso())
        )
    await bus.publish(
        "catalog.updated",
        {
            "action": "comfy_config", "model_id": updated.id, "has_workflow": wf_json is not None,
            "custom_nodes_count": len(nodes), "hf_files_count": len(hf_files),
            "actor": principal.subject,
        },
    )
    return await reg.get_effective_catalog(db)


@router.delete("/catalog/models/{model_id}", response_model=s.CatalogResponseDTO)
async def delete_custom_model(
    model_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.CatalogResponseDTO:
    """Remove a custom imported/overridden model from SQLite."""
    db, bus = _db_bus(request)
    async with db.write_transaction() as conn:
        cur = await conn.execute("DELETE FROM custom_models WHERE id = ?", (model_id,))
        deleted = cur.rowcount
        await cur.close()
        if deleted > 0:
            await conn.execute(
                "UPDATE tracker_feed_items SET status = 'dismissed' WHERE id = ?",
                (model_id,),
            )
    if deleted <= 0:
        raise AppError(
            status_code=404, code="custom_model_not_found",
            message=f"未找到自定义模型 '{model_id}'", error_type="not_found_error",
        )
    await bus.publish(
        "catalog.updated", {"action": "delete", "model_id": model_id, "actor": principal.subject}
    )
    return await reg.get_effective_catalog(db)


def _get_tracker_service(app: FastAPI) -> GDriveTrackerService:
    svc = getattr(app.state, "tracker_sync_service", None)
    if isinstance(svc, GDriveTrackerService):
        return svc
    fetch_fn = cast(FetchMarkdownFn | None, getattr(app.state, "tracker_fetch_fn", None))
    svc = GDriveTrackerService(
        cast(Database, app.state.db),
        cast(EventBus, app.state.event_bus),
        fetch_fn=fetch_fn,
    )
    app.state.tracker_sync_service = svc
    return svc


def register_lifespan(app: FastAPI) -> None:
    """Mount daily Google Doc tracker sync startup/shutdown hooks onto FastAPI lifespan."""
    async def _startup(application: FastAPI) -> None:
        svc = _get_tracker_service(application)
        cfg = cast(Settings, application.state.settings)
        if cfg.driver_mode == "real":
            svc.start()

    async def _shutdown(application: FastAPI) -> None:
        svc = getattr(application.state, "tracker_sync_service", None)
        if isinstance(svc, GDriveTrackerService):
            await svc.stop()

    app.state.startup_hooks.append(_startup)
    app.state.shutdown_hooks.append(_shutdown)


@router.get("/catalog/tracker-feed", response_model=s.TrackerFeedResponseDTO)
async def read_tracker_feed(
    request: Request,
    limit: int = Query(default=120, ge=1, le=500),
    _: AuthPrincipal = Depends(require_permission("fleet:read")),
) -> s.TrackerFeedResponseDTO:
    """Return daily Google Doc tracker config and staged candidate items (strictly read-only)."""
    svc = _get_tracker_service(cast(FastAPI, request.app))
    return await svc.get_feed(limit=limit)


@router.put("/catalog/tracker-config", response_model=s.TrackerSyncConfigDTO)
async def put_tracker_config(
    body: s.TrackerSyncConfigUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.TrackerSyncConfigDTO:
    """Persist daily Google Doc tracker sync settings."""
    svc = _get_tracker_service(cast(FastAPI, request.app))
    cfg = await svc.update_config(body)
    _, bus = _db_bus(request)
    await bus.publish(
        "catalog.tracker_config_updated",
        {
            "enabled": cfg.enabled,
            "doc_id": cfg.doc_id,
            "sync_hour_utc": cfg.sync_hour_utc,
            "auto_import_policy": cfg.auto_import_policy,
            "actor": principal.subject,
        },
    )
    return cfg


@router.post("/catalog/tracker-sync", response_model=s.TrackerSyncResultDTO)
async def trigger_tracker_sync(
    request: Request,
    force: bool = Query(default=False),
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.TrackerSyncResultDTO:
    """Trigger an immediate fetch and parse of the configured Google Doc tracker."""
    svc = _get_tracker_service(cast(FastAPI, request.app))
    return await svc.sync_once(force=force, actor=principal.subject)


@router.post(
    "/catalog/tracker-feed/{model_id}/import",
    response_model=s.TrackerItemActionResponseDTO,
)
async def import_tracker_feed_item(
    model_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.TrackerItemActionResponseDTO:
    """Promote a staged Google Doc tracker candidate into custom_models."""
    svc = _get_tracker_service(cast(FastAPI, request.app))
    return await svc.import_feed_item(model_id, actor=principal.subject)


@router.post(
    "/catalog/tracker-feed/{model_id}/dismiss",
    response_model=s.TrackerItemActionResponseDTO,
)
async def dismiss_tracker_feed_item(
    model_id: str,
    request: Request,
    restore: bool = Query(default=False),
    _: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> s.TrackerItemActionResponseDTO:
    """Dismiss (or restore) a staged Google Doc tracker candidate."""
    svc = _get_tracker_service(cast(FastAPI, request.app))
    return await svc.set_feed_item_status(model_id, "new" if restore else "dismissed")
