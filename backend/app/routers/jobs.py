"""Admin jobs & artifacts router and lifespan wiring."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse

from app.assets.classifier import _extract_comfy_positive_texts, detect_nsfw_signals
from app.assets.store import is_nsfw_admin
from app.auth.deps import AuthPrincipal, require_permission
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.jobs.artifacts import ArtifactStore, validate_slug_id
from app.jobs.media_io import build_media_file_response
from app.jobs.queue import JobQueue
from app.schemas import JobDTO, JobKind, JobStatus, StudioModel

router = APIRouter(prefix="/api/admin", tags=["jobs"])
_SAFE_JOB_PARAM_KEYS: frozenset[str] = frozenset({
    "size", "n", "steps", "cfg", "duration_sec", "fps", "stream",
    "message_count", "image_count", "tool_count", "response_format", "speed", "mode",
})


def _has_playground(principal: AuthPrincipal) -> bool:
    return principal.role == "owner" or "playground:use" in principal.permissions


def _is_job_content_nsfw(prompt: str, params: dict[str, Any]) -> bool:
    if bool(params.get("is_nsfw")):
        return True
    raw_tags = params.get("tags")
    tags = [str(t) for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else None
    meta: dict[str, Any] = {"prompt": prompt}
    for k in ("positive_prompt", "caption", "revised_prompt"):
        if isinstance(val := params.get(k), str) and val.strip():
            meta[k] = val
    if detect_nsfw_signals(tags=tags, metadata=meta)[0]:
        return True
    wf = params.get("workflow_json")
    if isinstance(wf, dict):
        pos_texts = _extract_comfy_positive_texts(wf)
        if pos_texts and detect_nsfw_signals(metadata={"prompt": "\n".join(pos_texts)})[0]:
            return True
    return False


def _redact_job_dto(job: JobDTO) -> JobDTO:
    safe_params = {k: v for k, v in job.params.items() if k in _SAFE_JOB_PARAM_KEYS}
    return job.model_copy(
        update={
            "prompt": "[REDACTED]" if job.prompt else "",
            "params": safe_params,
            "artifact_id": None,
            "download_url": None,
        }
    )


async def _load_nsfw_linked_ids(db: Database) -> tuple[set[str], set[str]]:
    job_ids: set[str] = set()
    art_ids: set[str] = set()
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT metadata_json FROM studio_assets WHERE is_nsfw = 1"
        )
        rows = await cur.fetchall()
        await cur.close()
    for r in rows:
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            meta = json.loads(str(r["metadata_json"]))
            if isinstance(meta, dict):
                if isinstance(jid := meta.get("source_job_id"), str) and jid:
                    job_ids.add(jid)
                if isinstance(aid := meta.get("source_artifact_id"), str) and aid:
                    art_ids.add(aid)
    return job_ids, art_ids


async def _sanitize_jobs_for_principal(
    db: Database, items: list[JobDTO], principal: AuthPrincipal
) -> list[JobDTO]:
    if not items:
        return []
    if not _has_playground(principal):
        return [_redact_job_dto(j) for j in items]
    if is_nsfw_admin(principal):
        return items
    nsfw_job_ids, nsfw_art_ids = await _load_nsfw_linked_ids(db)
    out: list[JobDTO] = []
    for j in items:
        is_nsfw = (
            j.id in nsfw_job_ids
            or (j.artifact_id is not None and j.artifact_id in nsfw_art_ids)
            or _is_job_content_nsfw(j.prompt, j.params)
        )
        out.append(_redact_job_dto(j) if is_nsfw else j)
    return out


class JobListResponse(StudioModel):
    items: list[JobDTO]


def register_lifespan(app: FastAPI) -> None:
    """Register startup & shutdown hooks attaching ArtifactStore and JobQueue to app.state."""

    async def _startup(application: FastAPI) -> None:
        settings = cast(Settings, application.state.settings)
        db = cast(Database, application.state.db)
        event_bus = cast(EventBus, application.state.event_bus)
        extra = cast(dict[str, Any], getattr(application.state, "extra_deps", {}))

        artifact_store = getattr(application.state, "artifact_store", None)
        if artifact_store is None:
            artifact_store = ArtifactStore(
                db=db,
                root_dir=settings.artifacts_dir,
                ttl_sec=settings.artifact_ttl_sec,
                max_total_bytes=settings.artifact_max_bytes,
                clock=extra.get("artifact_clock"),
            )
            application.state.artifact_store = artifact_store

        job_queue = getattr(application.state, "job_queue", None)
        if job_queue is None:
            job_queue = JobQueue(
                app=application,
                db=db,
                settings=settings,
                event_bus=event_bus,
                artifact_store=cast(ArtifactStore, artifact_store),
                comfy_transport=extra.get("comfy_transport"),
                tts_transport=extra.get("tts_transport"),
            )
            application.state.job_queue = job_queue

        start_fn = getattr(job_queue, "start", None)
        if callable(start_fn) and inspect.isawaitable(res := start_fn()):
            await res

    async def _shutdown(application: FastAPI) -> None:
        job_queue = getattr(application.state, "job_queue", None)
        stop_fn = getattr(job_queue, "stop", None) if job_queue is not None else None
        if callable(stop_fn) and inspect.isawaitable(res := stop_fn()):
            await res

    cast(list[Callable[[FastAPI], Awaitable[None]]], app.state.startup_hooks).append(_startup)
    cast(list[Callable[[FastAPI], Awaitable[None]]], app.state.shutdown_hooks).append(_shutdown)


@router.get("/jobs", response_model=JobListResponse)
async def list_jobs(
    request: Request,
    kind: JobKind | None = None,
    status: JobStatus | None = None,
    principal: AuthPrincipal = Depends(require_permission("fleet:read")),
) -> JobListResponse:
    items = await cast(JobQueue, request.app.state.job_queue).list_jobs(
        kind=kind, status=status, for_admin=True
    )
    sanitized = await _sanitize_jobs_for_principal(
        cast(Database, request.app.state.db), items, principal
    )
    return JobListResponse(items=sanitized)


@router.get("/jobs/{job_id}", response_model=JobDTO)
async def get_job_detail(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("fleet:read")),
) -> JobDTO:
    validate_slug_id(job_id, "job_id")
    job = await cast(JobQueue, request.app.state.job_queue).get_job(job_id, for_admin=True)
    if job is None:
        raise AppError(
            404, "job_not_found", f"Job '{job_id}' not found", error_type="not_found_error"
        )
    sanitized = await _sanitize_jobs_for_principal(
        cast(Database, request.app.state.db), [job], principal
    )
    return sanitized[0]


@router.post("/jobs/{job_id}/cancel", response_model=JobDTO)
async def cancel_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("fleet:stop")),
) -> JobDTO:
    dto = await cast(JobQueue, request.app.state.job_queue).cancel_job(job_id)
    sanitized = await _sanitize_jobs_for_principal(
        cast(Database, request.app.state.db), [dto], principal
    )
    return sanitized[0]


@router.get("/artifacts/{artifact_id:path}")
async def download_artifact(
    artifact_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> FileResponse:
    dto, path = await cast(ArtifactStore, request.app.state.artifact_store).get_artifact_for_read(
        artifact_id
    )
    if not is_nsfw_admin(principal):
        db = cast(Database, request.app.state.db)
        nsfw_job_ids, nsfw_art_ids = await _load_nsfw_linked_ids(db)
        is_nsfw = dto.id in nsfw_art_ids or dto.job_id in nsfw_job_ids
        if not is_nsfw:
            async with db.connection() as conn:
                cur = await conn.execute(
                    "SELECT prompt, params_json FROM jobs WHERE id = ? LIMIT 1", (dto.job_id,)
                )
                jrow = await cur.fetchone()
                await cur.close()
            if jrow is not None:
                jparams: dict[str, Any] = {}
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    parsed_p = json.loads(str(jrow["params_json"] or "{}"))
                    if isinstance(parsed_p, dict):
                        jparams = parsed_p
                is_nsfw = _is_job_content_nsfw(str(jrow["prompt"] or ""), jparams)
        if not is_nsfw:
            flagged, _terms, _src = await asyncio.to_thread(
                detect_nsfw_signals,
                title=dto.filename,
                file_path=path,
                is_png=(dto.mime_type == "image/png" or path.suffix.lower() == ".png"),
            )
            is_nsfw = flagged
        if is_nsfw:
            raise AppError(
                403,
                "permission_denied",
                "Only administrators can access NSFW artifacts",
                error_type="permission_error",
            )
    return build_media_file_response(path, media_type=dto.mime_type, filename=dto.filename)
