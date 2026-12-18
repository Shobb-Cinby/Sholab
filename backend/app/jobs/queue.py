"""Async JobQueue, runtime resolution helpers, and absorbing-terminal job state transitions."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import AsyncIterator, Collection
from typing import Any, cast

import aiosqlite
import httpx
from fastapi import FastAPI

from app.auth.deps import parse_scope_ids_json
from app.config import Settings
from app.db.database import Database, is_iso_expired, utc_now_iso
from app.errors import AppError, redact_secrets
from app.events import EventBus
from app.jobs.artifacts import ArtifactStore, validate_slug_id
from app.jobs.dispatch import dispatch_inference
from app.jobs.media_io import safe_unlink
from app.schemas import (
    ArtifactDTO,
    GpuType,
    InstanceMode,
    JobDTO,
    JobKind,
    JobStatus,
    RuntimeDTO,
    RuntimeStatus,
)

logger = logging.getLogger("app.jobs.queue")
_TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "canceled"})
_SEL_JOB = "SELECT * FROM jobs WHERE id = ? LIMIT 1"


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    with contextlib.suppress(json.JSONDecodeError):
        if isinstance(parsed := json.loads(raw), list):
            return [str(x) for x in parsed]
    return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    with contextlib.suppress(json.JSONDecodeError):
        if isinstance(parsed := json.loads(raw), dict):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _row_to_runtime_dto(row: aiosqlite.Row) -> RuntimeDTO:
    def _s(k: str) -> str | None:
        return str(row[k]) if row[k] is not None else None

    def _i(k: str) -> int | None:
        return int(row[k]) if row[k] is not None else None

    cols = tuple(row.keys())
    req_gpu = row["requested_gpu_type"]
    return RuntimeDTO(
        id=str(row["id"]), label=_s("label"), gpu_type=cast(GpuType, str(row["gpu_type"])),
        gpu_variant=_s("gpu_variant") if "gpu_variant" in cols else None,
        gpu_model_name=_s("gpu_model_name") if "gpu_model_name" in cols else None,
        requested_gpu_type=cast(GpuType, str(req_gpu)) if req_gpu is not None else None,
        high_mem=bool(row["high_mem"]), status=cast(RuntimeStatus, str(row["status"])),
        models=_parse_json_list(row["models_json"]), endpoint_id=_s("endpoint_id"),
        comfy_local_port=_i("comfy_local_port"), tts_local_port=_i("tts_local_port"),
        llm_local_port=_i("llm_local_port") if "llm_local_port" in cols else None,
        idle_timeout_sec=int(row["idle_timeout_sec"]),
        hard_ceiling_sec=int(row["hard_ceiling_sec"]),
        last_activity_at=str(row["last_activity_at"]), created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]), stopped_at=_s("stopped_at"),
        error_message=_s("error_message"), generation=int(row["generation"]),
        cu_per_hour=float(row["cu_per_hour"]), vram_used_gb=float(row["vram_used_gb"]),
        vram_total_gb=float(row["vram_total_gb"]),
    )


def _row_to_job_dto(row: aiosqlite.Row, *, for_admin: bool = False) -> JobDTO:
    def _s(k: str) -> str | None:
        return str(row[k]) if row[k] is not None else None

    job_id, kind = str(row["id"]), cast(JobKind, str(row["kind"]))
    aid = _s("artifact_id")
    url: str | None = None
    if aid is not None:
        if for_admin:
            url = f"/api/admin/artifacts/{aid}"
        elif kind == "video":
            url = f"/v1/videos/generations/{job_id}/content"
        else:
            url = f"/v1/artifacts/{aid}"
    return JobDTO(
        id=job_id, kind=kind, model_id=str(row["model_id"]), runtime_id=_s("runtime_id"),
        api_key_id=_s("api_key_id"), status=cast(JobStatus, str(row["status"])),
        progress=float(row["progress"]), prompt=str(row["prompt"]),
        params=_parse_json_dict(row["params_json"]), artifact_id=aid, download_url=url,
        error_code=_s("error_code"), error_message=_s("error_message"),
        created_at=str(row["created_at"]), started_at=_s("started_at"),
        finished_at=_s("finished_at"),
    )


async def resolve_ready_runtime_for_app(
    app: FastAPI,
    model_id: str,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> RuntimeDTO | None:
    rm = getattr(app.state, "runtime_manager", None)
    if rm is not None and hasattr(rm, "resolve_ready_runtime"):
        if allowed_runtime_ids is None:
            return cast(
                RuntimeDTO | None, await rm.resolve_ready_runtime(model_id, runtime_id=runtime_id)
            )
        return cast(
            RuntimeDTO | None,
            await rm.resolve_ready_runtime(
                model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
            ),
        )
    allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
    if allowed_set is not None and not allowed_set:
        return None
    db = cast(Database, app.state.db)
    async with db.connection() as conn:
        if runtime_id is not None:
            validate_slug_id(runtime_id, "runtime_id")
            if allowed_set is not None and runtime_id not in allowed_set:
                return None
            cur = await conn.execute(
                "SELECT * FROM runtimes WHERE status = 'ready' AND id = ? "
                "ORDER BY created_at ASC LIMIT 1",
                (runtime_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                return None
            dto = _row_to_runtime_dto(row)
            return dto if model_id in dto.models else None
        cur = await conn.execute(
            "SELECT * FROM runtimes WHERE status = 'ready' ORDER BY created_at ASC"
        )
        rows = await cur.fetchall()
        await cur.close()
    for row in rows:
        if allowed_set is not None and str(row["id"]) not in allowed_set:
            continue
        if model_id in (dto := _row_to_runtime_dto(row)).models:
            return dto
    return None


async def resolve_ready_comfy_runtime_for_app(
    app: FastAPI,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> RuntimeDTO | None:
    rm = getattr(app.state, "runtime_manager", None)
    if callable(resolver := getattr(rm, "resolve_ready_comfy_runtime", None) if rm else None):
        if allowed_runtime_ids is None:
            return cast(RuntimeDTO | None, await resolver(runtime_id=runtime_id))
        return cast(
            RuntimeDTO | None,
            await resolver(runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids),
        )
    allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
    if allowed_set is not None and not allowed_set:
        return None
    db = cast(Database, app.state.db)
    async with db.connection() as conn:
        if runtime_id is not None:
            validate_slug_id(runtime_id, "runtime_id")
            if allowed_set is not None and runtime_id not in allowed_set:
                return None
            cur = await conn.execute(
                "SELECT * FROM runtimes WHERE status = 'ready' AND comfy_local_port IS NOT NULL "
                "AND id = ? ORDER BY created_at ASC LIMIT 1",
                (runtime_id,),
            )
            rows = [r] if (r := await cur.fetchone()) is not None else []
        else:
            cur = await conn.execute(
                "SELECT * FROM runtimes WHERE status = 'ready' AND comfy_local_port IS NOT NULL "
                "ORDER BY CASE WHEN instance_mode = 'standalone_comfy' THEN 0 ELSE 1 END, "
                "created_at ASC"
            )
            rows = list(await cur.fetchall())
        await cur.close()
    row = next(
        (r for r in rows if allowed_set is None or str(r["id"]) in allowed_set),
        None,
    )
    if row is None:
        return None
    dto = _row_to_runtime_dto(row)
    if (
        "instance_mode" in tuple(row.keys())
        and row["instance_mode"] is not None
        and (mode := str(row["instance_mode"])) in ("single", "multi", "standalone_comfy")
    ):
        dto = dto.model_copy(update={"instance_mode": cast(InstanceMode, mode)})
    return dto


async def resolve_ready_llm_runtime_for_app(
    app: FastAPI,
    model_id: str | None = None,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> tuple[RuntimeDTO, str] | None:
    rm = getattr(app.state, "runtime_manager", None)
    if callable(resolver := getattr(rm, "resolve_ready_llm_runtime", None) if rm else None):
        if allowed_runtime_ids is None:
            return cast(
                tuple[RuntimeDTO, str] | None,
                await resolver(model_id=model_id, runtime_id=runtime_id),
            )
        return cast(
            tuple[RuntimeDTO, str] | None,
            await resolver(
                model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
            ),
        )
    allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
    if allowed_set is not None and not allowed_set:
        return None
    raw_mid = (model_id or "").strip()
    is_auto = (not raw_mid) or raw_mid.lower() == "auto"
    settings = getattr(app.state, "settings", None)
    is_mock = getattr(settings, "driver_mode", "mock") == "mock"
    db = cast(Database, app.state.db)
    async with db.connection() as conn:
        if runtime_id is not None:
            validate_slug_id(runtime_id, "runtime_id")
            if allowed_set is not None and runtime_id not in allowed_set:
                return None
            sql = (
                "SELECT * FROM runtimes WHERE status = 'ready' AND id = ? "
                "ORDER BY created_at ASC LIMIT 1"
                if is_mock
                else "SELECT * FROM runtimes WHERE status = 'ready' "
                "AND llm_local_port IS NOT NULL AND id = ? ORDER BY created_at ASC LIMIT 1"
            )
            cur = await conn.execute(sql, (runtime_id,))
            row = await cur.fetchone()
            await cur.close()
            rows = [row] if row is not None else []
        else:
            sql = (
                "SELECT * FROM runtimes WHERE status = 'ready' "
                "ORDER BY last_activity_at DESC, created_at DESC"
                if is_mock
                else "SELECT * FROM runtimes WHERE status = 'ready' "
                "AND llm_local_port IS NOT NULL ORDER BY last_activity_at DESC, created_at DESC"
            )
            cur = await conn.execute(sql)
            rows = list(await cur.fetchall())
            await cur.close()
    for row in rows:
        if allowed_set is not None and str(row["id"]) not in allowed_set:
            continue
        dto = _row_to_runtime_dto(row)
        if not is_auto and raw_mid not in dto.models:
            continue
        eff = raw_mid if not is_auto else (dto.models[0] if dto.models else "default")
        return dto, eff
    return None


async def resolve_ready_tts_runtime_for_app(
    app: FastAPI,
    model_id: str | None = None,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> tuple[RuntimeDTO, str] | None:
    rm = getattr(app.state, "runtime_manager", None)
    if callable(resolver := getattr(rm, "resolve_ready_tts_runtime", None) if rm else None):
        if allowed_runtime_ids is None:
            return cast(
                tuple[RuntimeDTO, str] | None,
                await resolver(model_id=model_id, runtime_id=runtime_id),
            )
        return cast(
            tuple[RuntimeDTO, str] | None,
            await resolver(
                model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
            ),
        )
    allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
    if allowed_set is not None and not allowed_set:
        return None
    raw_mid = (model_id or "").strip()
    is_auto = (not raw_mid) or raw_mid.lower() == "auto"
    settings = getattr(app.state, "settings", None)
    is_mock = getattr(settings, "driver_mode", "mock") == "mock"
    db = cast(Database, app.state.db)
    async with db.connection() as conn:
        if runtime_id is not None:
            validate_slug_id(runtime_id, "runtime_id")
            if allowed_set is not None and runtime_id not in allowed_set:
                return None
            sql = (
                "SELECT * FROM runtimes WHERE status = 'ready' AND id = ? "
                "ORDER BY created_at ASC LIMIT 1"
                if is_mock
                else "SELECT * FROM runtimes WHERE status = 'ready' "
                "AND tts_local_port IS NOT NULL AND id = ? ORDER BY created_at ASC LIMIT 1"
            )
            cur = await conn.execute(sql, (runtime_id,))
            row = await cur.fetchone()
            await cur.close()
            rows = [row] if row is not None else []
        else:
            sql = (
                "SELECT * FROM runtimes WHERE status = 'ready' "
                "ORDER BY last_activity_at DESC, created_at DESC"
                if is_mock
                else "SELECT * FROM runtimes WHERE status = 'ready' "
                "AND tts_local_port IS NOT NULL ORDER BY last_activity_at DESC, created_at DESC"
            )
            cur = await conn.execute(sql)
            rows = list(await cur.fetchall())
            await cur.close()
    for row in rows:
        if allowed_set is not None and str(row["id"]) not in allowed_set:
            continue
        dto = _row_to_runtime_dto(row)
        if not is_auto and raw_mid not in dto.models:
            continue
        eff = raw_mid if not is_auto else (dto.models[0] if dto.models else "qwen3-tts")
        return dto, eff
    return None


def track_runtime_inflight_for_app(
    app: FastAPI, engine: str, runtime_id: str
) -> contextlib.AbstractContextManager[None]:
    rm = getattr(app.state, "runtime_manager", None)
    tracker = getattr(rm, "track_inflight", None) if rm is not None else None
    if callable(tracker):
        return cast(contextlib.AbstractContextManager[None], tracker(engine, runtime_id))
    return contextlib.nullcontext()


@contextlib.asynccontextmanager
async def reserve_ready_comfy_runtime_for_app(
    app: FastAPI,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> AsyncIterator[RuntimeDTO | None]:
    rm = getattr(app.state, "runtime_manager", None)
    reserver = getattr(rm, "reserve_ready_comfy_runtime", None) if rm is not None else None
    if callable(reserver):
        cm = (
            reserver(runtime_id=runtime_id)
            if allowed_runtime_ids is None
            else reserver(runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids)
        )
        async with cm as rt:
            yield cast(RuntimeDTO | None, rt)
        return
    rt = await resolve_ready_comfy_runtime_for_app(
        app, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
    )
    yield rt


@contextlib.asynccontextmanager
async def reserve_ready_llm_runtime_for_app(
    app: FastAPI,
    model_id: str | None = None,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> AsyncIterator[tuple[RuntimeDTO, str] | None]:
    rm = getattr(app.state, "runtime_manager", None)
    reserver = getattr(rm, "reserve_ready_llm_runtime", None) if rm is not None else None
    if callable(reserver):
        cm = (
            reserver(model_id=model_id, runtime_id=runtime_id)
            if allowed_runtime_ids is None
            else reserver(
                model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
            )
        )
        async with cm as pair:
            yield cast(tuple[RuntimeDTO, str] | None, pair)
        return
    pair = await resolve_ready_llm_runtime_for_app(
        app, model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
    )
    yield pair


@contextlib.asynccontextmanager
async def reserve_ready_tts_runtime_for_app(
    app: FastAPI,
    model_id: str | None = None,
    runtime_id: str | None = None,
    *,
    allowed_runtime_ids: Collection[str] | None = None,
) -> AsyncIterator[tuple[RuntimeDTO, str] | None]:
    rm = getattr(app.state, "runtime_manager", None)
    reserver = getattr(rm, "reserve_ready_tts_runtime", None) if rm is not None else None
    if callable(reserver):
        cm = (
            reserver(model_id=model_id, runtime_id=runtime_id)
            if allowed_runtime_ids is None
            else reserver(
                model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
            )
        )
        async with cm as pair:
            yield cast(tuple[RuntimeDTO, str] | None, pair)
        return
    pair = await resolve_ready_tts_runtime_for_app(
        app, model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
    )
    yield pair


@contextlib.asynccontextmanager
async def reserve_ready_runtime_for_app(
    app: FastAPI,
    model_id: str,
    *,
    engine: str,
    runtime_id: str | None = None,
    allowed_runtime_ids: Collection[str] | None = None,
) -> AsyncIterator[RuntimeDTO | None]:
    rm = getattr(app.state, "runtime_manager", None)
    reserver = getattr(rm, "reserve_ready_runtime", None) if rm is not None else None
    if callable(reserver):
        cm = (
            reserver(model_id, engine=engine, runtime_id=runtime_id)
            if allowed_runtime_ids is None
            else reserver(
                model_id,
                engine=engine,
                runtime_id=runtime_id,
                allowed_runtime_ids=allowed_runtime_ids,
            )
        )
        async with cm as rt:
            yield cast(RuntimeDTO | None, rt)
        return
    rt = await resolve_ready_runtime_for_app(
        app, model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
    )
    yield rt


async def touch_runtime_activity_for_app(app: FastAPI, runtime_id: str) -> None:
    rm = getattr(app.state, "runtime_manager", None)
    if rm is not None and hasattr(rm, "touch_activity"):
        await rm.touch_activity(runtime_id)
        return
    validate_slug_id(runtime_id, "runtime_id")
    now_iso = utc_now_iso()
    async with cast(Database, app.state.db).write_transaction() as conn:
        await conn.execute(
            "UPDATE runtimes SET last_activity_at = ?, updated_at = ? WHERE id = ?",
            (now_iso, now_iso, runtime_id),
        )


async def list_ready_models_for_app(app: FastAPI) -> list[tuple[str, RuntimeDTO]]:
    rm = getattr(app.state, "runtime_manager", None)
    if rm is not None and hasattr(rm, "list_ready_models"):
        return cast(list[tuple[str, RuntimeDTO]], await rm.list_ready_models())
    async with cast(Database, app.state.db).connection() as conn:
        cur = await conn.execute(
            "SELECT * FROM runtimes WHERE status = 'ready' ORDER BY created_at ASC"
        )
        rows = await cur.fetchall()
        await cur.close()
    return [(m, dto) for row in rows for dto in (_row_to_runtime_dto(row),) for m in dto.models]


class JobQueue:
    """App-scoped async job queue with strictly absorbing terminal states (INV-06)."""

    def __init__(
        self, *, app: FastAPI, db: Database, settings: Settings, event_bus: EventBus,
        artifact_store: ArtifactStore, comfy_transport: httpx.AsyncBaseTransport | None = None,
        tts_transport: httpx.AsyncBaseTransport | None = None,
        max_concurrent_jobs: int | None = None,
    ) -> None:
        self._app, self._db, self._settings = app, db, settings
        self._event_bus, self._artifact_store = event_bus, artifact_store
        self._comfy_transport, self._tts_transport = comfy_transport, tts_transport
        raw_max = (
            max_concurrent_jobs
            if max_concurrent_jobs is not None
            else getattr(settings, "max_concurrent_jobs", 4)
        )
        self._max_concurrent_jobs = max(1, int(raw_max))
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._input_images: dict[str, tuple[bytes, str, str]] = {}
        self._job_api_keys: dict[str, str] = {}
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._in_flight: set[asyncio.Task[None]] = set()
        self._worker_task: asyncio.Task[None] | None = None
        self._stopped = False

    async def _reconcile_stale_jobs_on_startup(self) -> None:
        """Fail leftover queued/running DB rows from a previous crashed/restarted process."""
        in_memory = set(self._cancel_events.keys()) | set(self._active_tasks.keys())
        now_iso = utc_now_iso()
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id FROM jobs WHERE status IN ('queued', 'running')"
            )
            rows = await cur.fetchall()
            await cur.close()
            stale_ids = [str(r["id"]) for r in rows if str(r["id"]) not in in_memory]
            if stale_ids:
                ph = ",".join("?" for _ in stale_ids)
                await conn.execute(
                    f"UPDATE jobs SET status = 'failed', finished_at = ?, "
                    f"error_code = 'server_restarted', "
                    f"error_message = 'Server restarted while job was in progress' "
                    f"WHERE id IN ({ph}) AND status IN ('queued', 'running')",
                    (now_iso, *stale_ids),
                )
                logger.warning("Reconciled %d stale jobs on startup", len(stale_ids))

    async def start(self) -> None:
        await self._reconcile_stale_jobs_on_startup()
        if self._worker_task is None or self._worker_task.done():
            self._stopped = False
            self._worker_task = asyncio.create_task(self._worker_loop(), name="job-queue-worker")

    async def stop(self) -> None:
        self._stopped = True
        for ev in self._cancel_events.values():
            ev.set()
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._worker_task
            self._worker_task = None
        pending = list(self._in_flight | set(self._active_tasks.values()))
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._in_flight.clear()
        self._active_tasks.clear()
        while not self._queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                pending_id = self._queue.get_nowait()
                self._queue.task_done()
                with contextlib.suppress(Exception):
                    await self._mark_canceled_if_active(
                        pending_id, reason="Server shutting down"
                    )
                self._cancel_events.pop(pending_id, None)
                self._input_images.pop(pending_id, None)
                self._job_api_keys.pop(pending_id, None)

    def register_sync_job(self, job_id: str) -> asyncio.Event:
        return self._cancel_events.setdefault(job_id, asyncio.Event())

    def unregister_sync_job(self, job_id: str) -> None:
        self._cancel_events.pop(job_id, None)

    async def _publish_job_updated(self, dto: JobDTO) -> None:
        await self._event_bus.publish(
            "job.updated", dto.model_dump(), runtime_id=dto.runtime_id, job_id=dto.id
        )

    async def create_job_record(
        self, *, kind: JobKind, model_id: str, runtime_id: str | None, api_key_id: str | None,
        prompt: str, params: dict[str, Any], status: JobStatus = "queued", progress: float = 0.0,
    ) -> JobDTO:
        job_id, created_at = f"job_{uuid.uuid4().hex[:24]}", utc_now_iso()
        started_at = created_at if status == "running" else None
        params_json = json.dumps(params, ensure_ascii=False, separators=(",", ":"))
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO jobs (id, kind, model_id, runtime_id, api_key_id, status, "
                "progress, prompt, params_json, created_at, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id, kind, model_id, runtime_id, api_key_id, status,
                    float(progress), prompt, params_json, created_at, started_at,
                ),
            )
        dto = JobDTO(
            id=job_id, kind=kind, model_id=model_id, runtime_id=runtime_id,
            api_key_id=api_key_id, status=status, progress=float(progress),
            prompt=prompt, params=params, created_at=created_at, started_at=started_at,
        )
        await self._publish_job_updated(dto)
        return dto

    async def complete_job_with_artifact(
        self, *, job_id: str, artifact: ArtifactDTO, for_admin: bool = False,
        delete_artifact_on_reject: bool = True,
    ) -> JobDTO:
        """Mark active job succeeded with artifact; unlink orphan artifact if already terminal."""
        valid_job_id, now_iso, rejected = validate_slug_id(job_id, "job_id"), utc_now_iso(), False
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                "UPDATE jobs SET status = 'succeeded', progress = 100.0, artifact_id = ?, "
                "started_at = COALESCE(started_at, ?), finished_at = ?, "
                "error_code = NULL, error_message = NULL "
                "WHERE id = ? AND status IN ('queued', 'running')",
                (artifact.id, now_iso, now_iso, valid_job_id),
            )
            if upd.rowcount == 0:
                rejected = True
                if delete_artifact_on_reject:
                    await conn.execute("DELETE FROM artifacts WHERE id = ?", (artifact.id,))
            await upd.close()
            cur = await conn.execute(_SEL_JOB, (valid_job_id,))
            row = await cur.fetchone()
            await cur.close()
        if rejected and delete_artifact_on_reject:
            with contextlib.suppress(AppError):
                safe_unlink(self._artifact_store.resolve_contained_path(artifact.storage_path))
        if row is None:
            raise AppError(404, "job_not_found", "Job not found", error_type="not_found_error")
        dto = _row_to_job_dto(row, for_admin=for_admin)
        if not rejected:
            await self._publish_job_updated(dto)
        return dto

    async def complete_job_with_bytes(
        self, *, job_id: str, data: bytes, filename: str, mime_type: str, for_admin: bool = False
    ) -> tuple[JobDTO, ArtifactDTO]:
        valid_job_id = validate_slug_id(job_id, "job_id")
        artifact = await self._artifact_store.store_bytes(
            job_id=valid_job_id, data=data, filename=filename, mime_type=mime_type
        )
        dto = await self.complete_job_with_artifact(
            job_id=valid_job_id, artifact=artifact, for_admin=for_admin,
            delete_artifact_on_reject=True,
        )
        return dto, artifact

    async def complete_job_without_artifact(
        self, job_id: str, *, for_admin: bool = False
    ) -> JobDTO:
        """Mark an active non-artifact job (e.g., chat) succeeded respecting INV-06."""
        valid_job_id, now_iso = validate_slug_id(job_id, "job_id"), utc_now_iso()
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                "UPDATE jobs SET status = 'succeeded', progress = 100.0, "
                "started_at = COALESCE(started_at, ?), finished_at = ?, "
                "error_code = NULL, error_message = NULL "
                "WHERE id = ? AND status IN ('queued', 'running')",
                (now_iso, now_iso, valid_job_id),
            )
            updated = upd.rowcount
            await upd.close()
            cur = await conn.execute(_SEL_JOB, (valid_job_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(404, "job_not_found", "Job not found", error_type="not_found_error")
        dto = _row_to_job_dto(row, for_admin=for_admin)
        if updated > 0:
            await self._publish_job_updated(dto)
        return dto

    async def fail_job(self, *, job_id: str, error_code: str, error_message: str) -> JobDTO:
        valid_job_id, now_iso = validate_slug_id(job_id, "job_id"), utc_now_iso()
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                "UPDATE jobs SET status = 'failed', error_code = ?, error_message = ?, "
                "finished_at = ? WHERE id = ? AND status IN ('queued', 'running')",
                (error_code, error_message, now_iso, valid_job_id),
            )
            updated = upd.rowcount
            await upd.close()
            cur = await conn.execute(_SEL_JOB, (valid_job_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(404, "job_not_found", "Job not found", error_type="not_found_error")
        dto = _row_to_job_dto(row)
        if updated > 0:
            await self._publish_job_updated(dto)
        return dto

    async def enqueue_job(
        self, *, kind: JobKind, model_id: str, runtime_id: str, api_key_id: str | None,
        prompt: str, params: dict[str, Any], input_image: tuple[bytes, str, str] | None = None,
    ) -> JobDTO:
        dto = await self.create_job_record(
            kind=kind, model_id=model_id, runtime_id=runtime_id, api_key_id=api_key_id,
            prompt=prompt, params=params, status="queued", progress=0.0,
        )
        if input_image is not None:
            self._input_images[dto.id] = input_image
        if api_key_id is not None:
            self._job_api_keys[dto.id] = api_key_id
        self._cancel_events[dto.id] = asyncio.Event()
        self._queue.put_nowait(dto.id)
        return dto

    async def _worker_loop(self) -> None:
        sem = asyncio.Semaphore(self._max_concurrent_jobs)
        try:
            while not self._stopped:
                await sem.acquire()
                try:
                    job_id = await self._queue.get()
                except BaseException:
                    sem.release()
                    raise
                if self._stopped:
                    self._queue.task_done()
                    sem.release()
                    with contextlib.suppress(Exception):
                        await self._mark_canceled_if_active(
                            job_id, reason="Server shutting down"
                        )
                    self._cancel_events.pop(job_id, None)
                    self._input_images.pop(job_id, None)
                    self._job_api_keys.pop(job_id, None)
                    break

                async def _run_guarded(jid: str = job_id) -> None:
                    try:
                        await self._run_single_job(jid)
                    except asyncio.CancelledError:
                        if self._stopped:
                            raise
                    except Exception:
                        logger.exception(
                            "Unhandled error in job task %s; keeping worker alive", jid
                        )
                    finally:
                        self._active_tasks.pop(jid, None)
                        self._queue.task_done()
                        sem.release()

                task = asyncio.create_task(_run_guarded(), name=f"job-{job_id}")
                self._active_tasks[job_id] = task
                self._in_flight.add(task)
                task.add_done_callback(self._in_flight.discard)
        finally:
            if self._in_flight:
                pending = list(self._in_flight)
                for t in pending:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                self._in_flight.clear()

    async def _verify_api_key_for_job(
        self,
        *,
        job_id: str,
        api_key_id: str | None,
        model_id: str,
        runtime_id: str | None,
    ) -> tuple[bool, list[str] | None]:
        """Re-query SQLite API key record to verify validity and return allowed_runtime_ids."""
        if not api_key_id:
            return True, None
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT id, revoked_at, expires_at, allowed_runtime_ids_json, "
                "allowed_models_json FROM api_keys WHERE id = ? LIMIT 1",
                (api_key_id,),
            )
            key_row = await cur.fetchone()
            await cur.close()
        if key_row is None:
            await self.fail_job(
                job_id=job_id,
                error_code="invalid_api_key",
                error_message="API key was deleted before queued job could execute",
            )
            return False, None
        if key_row["revoked_at"] is not None:
            await self.fail_job(
                job_id=job_id,
                error_code="api_key_revoked",
                error_message="API key was revoked before queued job could execute",
            )
            return False, None
        exp_raw = str(key_row["expires_at"]) if key_row["expires_at"] is not None else None
        if is_iso_expired(exp_raw):
            await self.fail_job(
                job_id=job_id,
                error_code="api_key_expired",
                error_message="API key expired before queued job could execute",
            )
            return False, None
        allowed_models = parse_scope_ids_json(key_row["allowed_models_json"])
        if allowed_models is not None and model_id not in allowed_models:
            await self.fail_job(
                job_id=job_id,
                error_code="api_key_scope_denied",
                error_message=f"API key is not permitted to access model '{model_id}'",
            )
            return False, None
        allowed_rids = parse_scope_ids_json(key_row["allowed_runtime_ids_json"])
        if allowed_rids is not None:
            if not allowed_rids:
                await self.fail_job(
                    job_id=job_id,
                    error_code="api_key_scope_denied",
                    error_message="API key is not permitted to access any runtime",
                )
                return False, None
            if runtime_id is not None and runtime_id not in allowed_rids:
                await self.fail_job(
                    job_id=job_id,
                    error_code="api_key_scope_denied",
                    error_message=f"API key is not permitted to access runtime '{runtime_id}'",
                )
                return False, None
        return True, allowed_rids

    async def _mark_canceled_if_active(self, job_id: str, reason: str = "Job canceled") -> None:
        now_iso, updated_row = utc_now_iso(), None
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                "UPDATE jobs SET status = 'canceled', finished_at = ?, error_code = 'canceled', "
                "error_message = ? WHERE id = ? AND status IN ('queued', 'running')",
                (now_iso, reason, job_id),
            )
            changed = upd.rowcount
            await upd.close()
            if changed > 0:
                cur = await conn.execute(_SEL_JOB, (job_id,))
                updated_row = await cur.fetchone()
                await cur.close()
        if updated_row is not None:
            await self._publish_job_updated(_row_to_job_dto(updated_row))

    async def _run_single_job(self, job_id: str) -> None:
        input_image = self._input_images.pop(job_id, None)
        origin_api_key_id = self._job_api_keys.pop(job_id, None)
        cancel_event = self._cancel_events.setdefault(job_id, asyncio.Event())
        try:
            if cancel_event.is_set():
                await self._mark_canceled_if_active(job_id)
                return
            async with self._db.connection() as conn:
                cur = await conn.execute(_SEL_JOB, (job_id,))
                pre_row = await cur.fetchone()
                await cur.close()
            if pre_row is None or str(pre_row["status"]) in _TERMINAL_JOB_STATUSES:
                return
            pre_job = _row_to_job_dto(pre_row)
            eff_key_id = pre_job.api_key_id or origin_api_key_id
            key_ok, allowed_rids = await self._verify_api_key_for_job(
                job_id=job_id,
                api_key_id=eff_key_id,
                model_id=pre_job.model_id,
                runtime_id=pre_job.runtime_id,
            )
            if not key_ok:
                return
            now_iso = utc_now_iso()
            async with self._db.write_transaction() as conn:
                upd = await conn.execute(
                    "UPDATE jobs SET status = 'running', progress = 25.0, "
                    "started_at = COALESCE(started_at, ?) "
                    "WHERE id = ? AND status IN ('queued', 'running')",
                    (now_iso, job_id),
                )
                changed = upd.rowcount
                await upd.close()
                if changed == 0:
                    return
                cur = await conn.execute(_SEL_JOB, (job_id,))
                running_row = await cur.fetchone()
                await cur.close()
            if running_row is None:
                return
            job = _row_to_job_dto(running_row)
            await self._publish_job_updated(job)

            eff_key_after = job.api_key_id or origin_api_key_id
            if eff_key_after != eff_key_id or job.runtime_id != pre_job.runtime_id:
                key_ok, allowed_rids = await self._verify_api_key_for_job(
                    job_id=job_id,
                    api_key_id=eff_key_after,
                    model_id=job.model_id,
                    runtime_id=job.runtime_id,
                )
                if not key_ok:
                    return

            runtime = await resolve_ready_runtime_for_app(
                self._app, job.model_id, job.runtime_id, allowed_runtime_ids=allowed_rids
            )
            if runtime is None:
                if (
                    allowed_rids is not None
                    and await resolve_ready_runtime_for_app(self._app, job.model_id) is not None
                ):
                    await self.fail_job(
                        job_id=job_id,
                        error_code="api_key_scope_denied",
                        error_message=(
                            f"API key is not permitted to access any ready runtime "
                            f"serving model '{job.model_id}'"
                        ),
                    )
                    return
                await self.fail_job(
                    job_id=job_id, error_code="model_not_running",
                    error_message=f"No ready runtime serving model '{job.model_id}'",
                )
                return
            await touch_runtime_activity_for_app(self._app, runtime.id)

            async def _on_progress(pct: float) -> None:
                if cancel_event.is_set():
                    return
                async with self._db.write_transaction() as conn:
                    upd = await conn.execute(
                        "UPDATE jobs SET progress = ? WHERE id = ? AND status = 'running'",
                        (max(0.0, min(100.0, float(pct))), job_id),
                    )
                    if upd.rowcount == 0:
                        await upd.close()
                        return
                    await upd.close()
                    cur = await conn.execute(_SEL_JOB, (job_id,))
                    prog_row = await cur.fetchone()
                    await cur.close()
                if prog_row is not None:
                    await self._publish_job_updated(_row_to_job_dto(prog_row))

            eng = "tts" if job.kind == "audio" else "comfy"
            with track_runtime_inflight_for_app(self._app, eng, runtime.id):
                data, mime_type, filename = await dispatch_inference(
                    driver_mode=self._settings.driver_mode, db=self._db, kind=job.kind,
                    model_id=job.model_id, runtime=runtime, prompt=job.prompt, params=job.params,
                    input_image=input_image, comfy_transport=self._comfy_transport,
                    tts_transport=self._tts_transport, cancel_event=cancel_event,
                    on_progress=_on_progress, adapter_root=self._settings.voice_adapters_dir,
                )
            if cancel_event.is_set():
                await self._mark_canceled_if_active(job_id)
                return
            await self.complete_job_with_bytes(
                job_id=job_id, data=data, filename=filename, mime_type=mime_type
            )
        except asyncio.CancelledError:
            await self._mark_canceled_if_active(job_id)
            if self._stopped:
                raise
        except AppError as exc:
            await self.fail_job(
                job_id=job_id, error_code=exc.code, error_message=redact_secrets(exc.message)
            )
        except Exception as exc:
            logger.exception("Job %s failed unexpectedly", job_id)
            await self.fail_job(
                job_id=job_id, error_code="inference_failed",
                error_message=redact_secrets(str(exc)) or "Inference failed",
            )
        finally:
            self._cancel_events.pop(job_id, None)
            self._input_images.pop(job_id, None)
            self._job_api_keys.pop(job_id, None)

    async def cancel_job(self, job_id: str) -> JobDTO:
        valid_job_id = validate_slug_id(job_id, "job_id")
        if (ev := self._cancel_events.get(valid_job_id)) is not None:
            ev.set()
        if (task := self._active_tasks.get(valid_job_id)) is not None and not task.done():
            task.cancel()
        now_iso = utc_now_iso()
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                "UPDATE jobs SET status = 'canceled', finished_at = ?, error_code = 'canceled', "
                "error_message = 'Job canceled' WHERE id = ? AND status IN ('queued', 'running')",
                (now_iso, valid_job_id),
            )
            did_cancel = upd.rowcount > 0
            await upd.close()
            cur = await conn.execute(_SEL_JOB, (valid_job_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(404, "job_not_found", "Job not found", error_type="not_found_error")
        dto = _row_to_job_dto(row, for_admin=True)
        if did_cancel:
            await self._publish_job_updated(dto)
        return dto

    async def cancel_all_active_jobs(self, reason: str = "Canceled by emergency stop") -> int:
        for ev in self._cancel_events.values():
            ev.set()
        for task in list(self._active_tasks.values()):
            if not task.done():
                task.cancel()
        now_iso, canceled_dtos = utc_now_iso(), []
        async with self._db.write_transaction() as conn:
            cur = await conn.execute("SELECT id FROM jobs WHERE status IN ('queued', 'running')")
            active_rows = await cur.fetchall()
            await cur.close()
            if active_rows:
                ids = [str(r["id"]) for r in active_rows]
                ph = ",".join("?" for _ in ids)
                await conn.execute(
                    f"UPDATE jobs SET status = 'canceled', finished_at = ?, "
                    f"error_code = 'canceled', error_message = ? "
                    f"WHERE id IN ({ph}) AND status IN ('queued', 'running')",
                    (now_iso, reason, *ids),
                )
                cur = await conn.execute(f"SELECT * FROM jobs WHERE id IN ({ph})", tuple(ids))
                canceled_dtos = [_row_to_job_dto(r, for_admin=True) for r in await cur.fetchall()]
                await cur.close()
        for dto in canceled_dtos:
            await self._publish_job_updated(dto)
        return len(canceled_dtos)

    async def get_job(self, job_id: str, *, for_admin: bool = False) -> JobDTO | None:
        valid_job_id = validate_slug_id(job_id, "job_id")
        async with self._db.connection() as conn:
            cur = await conn.execute(_SEL_JOB, (valid_job_id,))
            row = await cur.fetchone()
            await cur.close()
        return None if row is None else _row_to_job_dto(row, for_admin=for_admin)

    async def list_jobs(
        self, *, kind: JobKind | None = None, status: JobStatus | None = None,
        limit: int = 100, for_admin: bool = True,
    ) -> list[JobDTO]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self._db.connection() as conn:
            cur = await conn.execute(
                f"SELECT * FROM jobs {where_sql} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                tuple(params),
            )
            rows = await cur.fetchall()
            await cur.close()
        return [_row_to_job_dto(row, for_admin=for_admin) for row in rows]
