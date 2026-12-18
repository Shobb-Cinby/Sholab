"""Admin persistent Studio Asset Library router and lifespan wiring."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app.assets.store import StudioAssetStore, is_nsfw_admin, parse_tags_form
from app.auth.deps import AuthPrincipal, require_permission
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.jobs.artifacts import ArtifactStore
from app.jobs.media_io import build_media_file_response
from app.schemas import (
    AssetKind,
    AssetSource,
    NsfwVisibility,
    StudioAssetBatchDeleteRequest,
    StudioAssetBatchDeleteResponseDTO,
    StudioAssetBatchUpdateRequest,
    StudioAssetBatchUpdateResponseDTO,
    StudioAssetDTO,
    StudioAssetListResponseDTO,
    StudioAssetNsfwScanRequest,
    StudioAssetNsfwScanResponseDTO,
    StudioAssetPatchRequest,
)

router = APIRouter(prefix="/api/admin/assets", tags=["assets"])


def _store(request: Request) -> StudioAssetStore:
    return cast(StudioAssetStore, request.app.state.studio_asset_store)


def _bus(request: Request) -> EventBus:
    return cast(EventBus, request.app.state.event_bus)


def _forbid_viewer(principal: AuthPrincipal) -> None:
    if principal.role == "viewer":
        raise AppError(
            403, "permission_denied", "Viewer role cannot modify studio assets",
            error_type="permission_error",
        )


def _require_nsfw_admin(principal: AuthPrincipal, message: str) -> None:
    if not is_nsfw_admin(principal):
        raise AppError(
            403, "permission_denied", message, error_type="permission_error",
        )


def register_lifespan(app: FastAPI) -> None:
    async def _startup(application: FastAPI) -> None:
        if getattr(application.state, "studio_asset_store", None) is None:
            extra = cast(dict[str, Any], getattr(application.state, "extra_deps", {}))
            application.state.studio_asset_store = StudioAssetStore(
                db=cast(Database, application.state.db),
                settings=cast(Settings, application.state.settings),
                clock=extra.get("asset_clock"),
            )

    cast(list[Callable[[FastAPI], Awaitable[None]]], app.state.startup_hooks).append(_startup)


@router.get("", response_model=StudioAssetListResponseDTO)
async def list_studio_assets(
    request: Request,
    kind: AssetKind | None = None,
    source: AssetSource | None = None,
    category: str | None = None,
    nsfw: NsfwVisibility = "hide",
    pinned: bool | None = None,
    tag: str | None = None,
    q: str | None = None,
    workflow_run_id: str | None = None,
    owner_user_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetListResponseDTO:
    can_nsfw = is_nsfw_admin(principal)
    if nsfw != "hide" and not can_nsfw:
        raise AppError(
            403, "permission_denied", "Only administrators can view NSFW assets",
            error_type="permission_error",
        )
    return await _store(request).list_assets(
        kind=kind, source=source, category=category, nsfw=nsfw, pinned=pinned,
        tag=tag, q=q, workflow_run_id=workflow_run_id, owner_user_id=owner_user_id,
        quota_owner_user_id=principal.user_id, quota_owner_username=principal.subject,
        include_nsfw_quota=can_nsfw, limit=limit, offset=offset,
    )


@router.post("/upload", status_code=201, response_model=StudioAssetDTO)
async def upload_studio_asset(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(""),
    tags: str = Form(""),
    pinned: bool = Form(False),
    category: str = Form("uncategorized"),
    is_nsfw: bool | None = Form(None),
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetDTO:
    _forbid_viewer(principal)
    if is_nsfw is not None:
        _require_nsfw_admin(principal, "Only administrators can set NSFW status on upload")
    dto = await _store(request).save_upload(
        file, owner_user_id=principal.user_id, owner_username=principal.subject,
        title=title, tags=parse_tags_form(tags), pinned=pinned,
        category=category, is_nsfw=is_nsfw,
    )
    await _bus(request).publish("asset.created", {
        "asset_id": dto.id, "kind": dto.kind, "source": dto.source,
        "category": dto.category, "is_nsfw": dto.is_nsfw,
        "size_bytes": dto.size_bytes, "actor": principal.subject,
    })
    return dto


@router.post("/from-artifact/{artifact_id}", status_code=201, response_model=StudioAssetDTO)
async def promote_artifact_to_asset(
    artifact_id: str,
    request: Request,
    title: str | None = None,
    tags: str = "",
    pinned: bool = False,
    category: str = "uncategorized",
    is_nsfw: bool | None = None,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetDTO:
    _forbid_viewer(principal)
    if is_nsfw is not None:
        _require_nsfw_admin(principal, "Only administrators can set NSFW status")
    dto = await _store(request).promote_from_artifact(
        artifact_id, cast(ArtifactStore, request.app.state.artifact_store),
        owner_user_id=principal.user_id, owner_username=principal.subject,
        title=title, tags=parse_tags_form(tags), pinned=pinned,
        category=category, is_nsfw=is_nsfw,
    )
    await _bus(request).publish("asset.created", {
        "asset_id": dto.id, "kind": dto.kind, "source": dto.source,
        "category": dto.category, "is_nsfw": dto.is_nsfw,
        "size_bytes": dto.size_bytes, "source_artifact_id": artifact_id,
        "actor": principal.subject,
    })
    return dto


@router.post("/batch-update", response_model=StudioAssetBatchUpdateResponseDTO)
async def batch_update_studio_assets(
    body: StudioAssetBatchUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetBatchUpdateResponseDTO:
    _forbid_viewer(principal)
    updated, skipped, quota = await _store(request).batch_update_assets(
        body.asset_ids, principal, category=body.category, is_nsfw=body.is_nsfw
    )
    updated_ids = [dto.id for dto in updated]
    if updated_ids:
        await _bus(request).publish("asset.updated", {
            "asset_ids": updated_ids, "category": body.category,
            "is_nsfw": body.is_nsfw, "actor": principal.subject,
        })
    return StudioAssetBatchUpdateResponseDTO(
        updated_ids=updated_ids, skipped=skipped, quota=quota
    )


@router.post("/scan-nsfw", response_model=StudioAssetNsfwScanResponseDTO)
async def scan_studio_assets_nsfw(
    body: StudioAssetNsfwScanRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetNsfwScanResponseDTO:
    _require_nsfw_admin(principal, "Only administrators can run NSFW scans")
    result = await _store(request).scan_nsfw_assets(
        principal, dry_run=body.dry_run, include_already_marked=body.include_already_marked
    )
    if result.flagged_ids and not body.dry_run:
        await _bus(request).publish("asset.updated", {
            "asset_ids": result.flagged_ids, "is_nsfw": True,
            "scan": True, "actor": principal.subject,
        })
    return result


@router.post("/batch-delete", response_model=StudioAssetBatchDeleteResponseDTO)
async def batch_delete_studio_assets(
    body: StudioAssetBatchDeleteRequest, request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetBatchDeleteResponseDTO:
    _forbid_viewer(principal)
    deleted, skipped, quota = await _store(request).batch_delete_assets(
        body.asset_ids, principal, force=body.force
    )
    bus, deleted_ids = _bus(request), [dto.id for dto in deleted]
    for dto in deleted:
        await bus.publish("asset.deleted", {
            "asset_id": dto.id, "kind": dto.kind, "force": body.force, "actor": principal.subject,
        })
    if deleted_ids:
        await bus.publish("asset.batch_deleted", {
            "deleted_ids": deleted_ids, "skipped_count": len(skipped),
            "force": body.force, "actor": principal.subject,
        })
    return StudioAssetBatchDeleteResponseDTO(deleted_ids=deleted_ids, skipped=skipped, quota=quota)


@router.get("/{asset_id}/content")
async def download_studio_asset_content(
    asset_id: str, request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> FileResponse:
    dto, path = await _store(request).resolve_asset_file(asset_id)
    if dto.is_nsfw:
        _require_nsfw_admin(principal, "Only administrators can access NSFW assets")
    return build_media_file_response(path, media_type=dto.mime_type, filename=dto.filename)


@router.get("/{asset_id}", response_model=StudioAssetDTO)
async def get_studio_asset(
    asset_id: str, request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetDTO:
    if (dto := await _store(request).get_asset(asset_id)) is None:
        raise AppError(
            404, "asset_not_found", "Studio asset not found", error_type="not_found_error"
        )
    if dto.is_nsfw:
        _require_nsfw_admin(principal, "Only administrators can access NSFW assets")
    return dto


@router.patch("/{asset_id}", response_model=StudioAssetDTO)
async def patch_studio_asset(
    asset_id: str, body: StudioAssetPatchRequest, request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> StudioAssetDTO:
    _forbid_viewer(principal)
    dto = await _store(request).patch_asset(asset_id, body, principal)
    await _bus(request).publish("asset.updated", {
        "asset_id": dto.id, "title": dto.title, "pinned": dto.pinned,
        "category": dto.category, "is_nsfw": dto.is_nsfw,
        "tags": dto.tags, "actor": principal.subject,
    })
    return dto


@router.delete("/{asset_id}", status_code=204)
async def delete_studio_asset(
    asset_id: str, request: Request, force: bool = False,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> Response:
    _forbid_viewer(principal)
    deleted = await _store(request).delete_asset(asset_id, principal, force=force)
    await _bus(request).publish("asset.deleted", {
        "asset_id": deleted.id, "kind": deleted.kind, "force": force, "actor": principal.subject,
    })
    return Response(status_code=204)
