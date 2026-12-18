"""Async Colab GPU LoRA voice fine-tuning job manager."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import uuid
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

import aiosqlite
import httpx
from fastapi import FastAPI

from app import schemas as s
from app.adapters.tts_client import TtsClient
from app.assets.store import StudioAssetStore, resolve_contained_path
from app.auth.deps import AuthPrincipal
from app.config import Settings
from app.db.database import Database
from app.errors import AppError, redact_secrets
from app.events import EventBus
from app.jobs.artifacts import validate_slug_id
from app.jobs.queue import (
    resolve_ready_tts_runtime_for_app,
    touch_runtime_activity_for_app,
    track_runtime_inflight_for_app,
)
from app.voices.store import VoiceStore

_TERMINAL_STATES = frozenset({"succeeded", "failed", "canceled"})
_FINETUNE_MODELS = frozenset({"qwen3-tts", "voxcpm2", "voxcpm2-2b-48khz-tts"})


def _can_manage_voice_job(
    owner_user_id: str | None, owner_username: str, principal: AuthPrincipal
) -> bool:
    if principal.role in ("owner", "admin") or "settings:manage" in principal.permissions:
        return True
    if owner_user_id is not None and principal.user_id is not None:
        return owner_user_id == principal.user_id
    return owner_username == principal.subject


def _iso(dt: datetime) -> str:
    u = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return u.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_json(raw: Any, fallback: Any) -> Any:
    if not raw:
        return fallback
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        return json.loads(str(raw))
    return fallback


def _row_to_job_dto(row: aiosqlite.Row) -> s.VoiceFinetuneJobDTO:
    ds = _parse_json(row["dataset_json"], [])
    hp = _parse_json(row["hyperparams_json"], {})
    return s.VoiceFinetuneJobDTO(
        id=str(row["id"]),
        voice_id=str(row["voice_id"]),
        voice_name=str(row["voice_name"] or ""),
        model_id=str(row["model_id"]),
        runtime_id=str(row["runtime_id"]) if row["runtime_id"] else None,
        remote_job_id=str(row["remote_job_id"]) if row["remote_job_id"] else None,
        status=cast(s.VoiceFinetuneStatus, str(row["status"])),
        progress=float(row["progress"] or 0.0),
        current_step=int(row["current_step"] or 0),
        total_steps=int(row["total_steps"] or 0),
        loss=float(row["loss"]) if row["loss"] is not None else None,
        sample_count=len(ds) if isinstance(ds, list) else 0,
        hyperparams=hp if isinstance(hp, dict) else {},
        logs_tail=str(row["logs_tail"] or ""),
        adapter_size_bytes=int(row["adapter_size_bytes"] or 0),
        error_message=str(row["error_message"]) if row["error_message"] else None,
        owner_user_id=str(row["owner_user_id"]) if row["owner_user_id"] else None,
        owner_username=str(row["owner_username"] or "admin"),
        created_at=str(row["created_at"]),
        started_at=str(row["started_at"]) if row["started_at"] else None,
        finished_at=str(row["finished_at"]) if row["finished_at"] else None,
        updated_at=str(row["updated_at"]),
    )


def _build_mock_adapter_zip(
    *, voice_id: str, model_id: str, language: str, rank: int, alpha: int
) -> bytes:
    buf = io.BytesIO()
    meta = {
        "backend": "voxcpm2" if "voxcpm" in model_id.lower() else "qwen3-tts",
        "voice_id": voice_id,
        "model_id": model_id,
        "language": language,
        "lora_rank": rank,
        "lora_alpha": alpha,
        "mock": True,
    }
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("adapter_meta.json", json.dumps(meta, indent=2))
        zf.writestr("lora_config.json", json.dumps({"r": rank, "alpha": alpha}))
    return buf.getvalue()


class VoiceFinetuneManager:
    """Instance-scoped manager for async Colab GPU LoRA voice fine-tuning jobs."""

    def __init__(
        self,
        app: FastAPI,
        db: Database,
        settings: Settings,
        event_bus: EventBus,
        voice_store: VoiceStore,
        asset_store: StudioAssetStore,
        *,
        clock: Callable[[], datetime] | None = None,
        tts_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._app = app
        self._db = db
        self._settings = settings
        self._event_bus = event_bus
        self._voice_store = voice_store
        self._asset_store = asset_store
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self._tts_transport = tts_transport
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_voice_jobs: dict[str, str] = {}

    def _now(self) -> str:
        return _iso(self._clock())

    async def recover_interrupted_jobs(self) -> None:
        """Mark leftover in-flight fine-tuning jobs as failed on service restart."""
        now = self._now()
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id, voice_id FROM voice_finetune_jobs "
                "WHERE status IN ('queued', 'preparing', 'training', 'uploading')"
            )
            rows = await cur.fetchall()
            await cur.close()
            for row in rows:
                await conn.execute(
                    "UPDATE voice_finetune_jobs SET status='failed', "
                    "error_message='Service restarted while fine-tuning was in progress', "
                    "finished_at=?, updated_at=? WHERE id=?",
                    (now, now, str(row["id"])),
                )
                await conn.execute(
                    "UPDATE studio_voices SET lora_status='failed', updated_at=? "
                    "WHERE id=? AND lora_status='training'",
                    (now, str(row["voice_id"])),
                )

    async def shutdown(self) -> None:
        for ev in self._cancel_events.values():
            ev.set()
        tasks = list(self._tasks.values())
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._cancel_events.clear()
        self._active_voice_jobs.clear()

    async def list_jobs(
        self, *, voice_id: str | None = None, limit: int = 50
    ) -> list[s.VoiceFinetuneJobDTO]:
        """List fine-tuning jobs (strictly read-only)."""
        lim = max(1, min(200, int(limit)))
        async with self._db.connection() as conn:
            if voice_id:
                validate_slug_id(voice_id, "voice_id")
                cur = await conn.execute(
                    "SELECT * FROM voice_finetune_jobs WHERE voice_id = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (voice_id, lim),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM voice_finetune_jobs ORDER BY created_at DESC LIMIT ?",
                    (lim,),
                )
            rows = await cur.fetchall()
            await cur.close()
        return [_row_to_job_dto(r) for r in rows]

    async def get_job(self, job_id: str) -> s.VoiceFinetuneJobDTO | None:
        validate_slug_id(job_id, "job_id")
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM voice_finetune_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        return _row_to_job_dto(row) if row is not None else None

    async def _publish(self, job: s.VoiceFinetuneJobDTO) -> None:
        await self._event_bus.publish(
            "voice.finetune.updated",
            {
                "job_id": job.id,
                "voice_id": job.voice_id,
                "status": job.status,
                "progress": job.progress,
                "current_step": job.current_step,
                "total_steps": job.total_steps,
                "loss": job.loss,
                "error_message": job.error_message,
            },
            runtime_id=job.runtime_id,
            job_id=job.id,
        )

    async def _update_job(
        self, job_id: str, *, fields: dict[str, Any]
    ) -> s.VoiceFinetuneJobDTO | None:
        now = self._now()
        cols = [f"{k} = ?" for k in fields] + ["updated_at = ?"]
        vals = [*fields.values(), now, job_id]
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                f"UPDATE voice_finetune_jobs SET {', '.join(cols)} "
                f"WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'canceled')",
                tuple(vals),
            )
            changed = upd.rowcount > 0
            await upd.close()
            cur = await conn.execute(
                "SELECT * FROM voice_finetune_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        dto = _row_to_job_dto(row) if row is not None else None
        if dto is not None and changed:
            await self._publish(dto)
        return dto

    async def start_finetune(
        self, voice_id: str, req: s.VoiceFinetuneCreateRequest, principal: AuthPrincipal
    ) -> s.VoiceFinetuneJobDTO:
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot launch LoRA voice fine-tuning",
                error_type="permission_error",
            )
        voice = await self._voice_store.assert_writable(voice_id, principal)
        model_id = req.model_id.strip()
        low_mid = model_id.lower()
        if (
            low_mid not in _FINETUNE_MODELS
            and "voxcpm" not in low_mid
            and "qwen3-tts" not in low_mid
        ):
            raise AppError(
                400,
                "unsupported_finetune_model",
                f"模型 '{model_id}' 暂不支持 LoRA 微调；请使用 qwen3-tts 或 voxcpm2。",
                param="model_id",
            )
        # Validate every sample asset exists, is readable by caller (incl. NSFW), and is audio
        sample_files: list[tuple[str, bytes, str, str]] = []
        ds_meta: list[dict[str, str]] = []
        for idx, sample in enumerate(req.samples):
            validate_slug_id(sample.asset_id, "asset_id")
            adto, apath = await self._asset_store.resolve_asset_file(
                sample.asset_id, principal=principal
            )
            if adto.kind != "audio":
                raise AppError(
                    400,
                    "invalid_sample_kind",
                    f"训练样本资产 '{sample.asset_id}' 不是音频文件 (kind={adto.kind})",
                    param="samples",
                )
            data = await asyncio.to_thread(apath.read_bytes)
            ext = apath.suffix.lower() or ".wav"
            fname = f"sample_{idx:03d}{ext}"
            sample_files.append((fname, data, adto.mime_type, sample.text.strip()))
            ds_meta.append({
                "asset_id": sample.asset_id, "filename": fname, "text": sample.text.strip()
            })

        resolved = await resolve_ready_tts_runtime_for_app(
            self._app, model_id=model_id, runtime_id=req.runtime_id
        )
        if resolved is None:
            raise AppError(
                503,
                "tts_runtime_offline",
                f"未找到就绪的 '{model_id}' TTS GPU 实例，请先在「算力池与实例」启动"
                "对应模型（推荐 L4 / A100）。",
                error_type="service_unavailable_error",
            )
        runtime, eff_model = resolved
        await touch_runtime_activity_for_app(self._app, runtime.id)

        job_id = f"vft_{uuid.uuid4().hex[:14]}"
        now = self._now()
        hyperparams = {
            "language": req.language,
            "epochs": req.epochs,
            "learning_rate": req.learning_rate,
            "lora_rank": req.lora_rank,
            "lora_alpha": req.lora_alpha,
            "auto_transcribe": req.auto_transcribe,
        }
        async with self._db.write_transaction() as conn:
            cur_act = await conn.execute(
                "SELECT id FROM voice_finetune_jobs "
                "WHERE voice_id = ? AND status NOT IN ('succeeded', 'failed', 'canceled') LIMIT 1",
                (voice.id,),
            )
            if await cur_act.fetchone() is not None:
                await cur_act.close()
                raise AppError(
                    409,
                    "finetune_already_running",
                    "该音色已有一个正在进行的 LoRA 微调任务，请等待完成或先取消后再启动。",
                    error_type="conflict_error",
                )
            await cur_act.close()
            await conn.execute(
                "INSERT INTO voice_finetune_jobs (id, voice_id, voice_name, model_id, runtime_id, "
                "remote_job_id, status, progress, current_step, total_steps, loss, dataset_json, "
                "hyperparams_json, logs_tail, adapter_size_bytes, error_message, owner_user_id, "
                "owner_username, created_at, started_at, finished_at, updated_at) "
                "VALUES (?,?,?,?,?,NULL,'queued',0.0,0,0,NULL,?,?,?,0,NULL,?,?,?,?,NULL,?)",
                (
                    job_id, voice.id, voice.name, eff_model, runtime.id,
                    json.dumps(ds_meta, ensure_ascii=False, separators=(",", ":")),
                    json.dumps(hyperparams, ensure_ascii=False, separators=(",", ":")),
                    "[finetune] 任务已入队，正在准备训练样本...",
                    principal.user_id, principal.subject, now, now, now,
                ),
            )
            await conn.execute(
                "UPDATE studio_voices SET lora_status = 'training', updated_at = ? WHERE id = ?",
                (now, voice.id),
            )
            cur = await conn.execute(
                "SELECT * FROM voice_finetune_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        assert row is not None
        job = _row_to_job_dto(row)
        await self._publish(job)

        cancel_ev = asyncio.Event()
        self._cancel_events[job_id] = cancel_ev
        self._active_voice_jobs[voice.id] = job_id
        task = asyncio.create_task(
            self._run_job(
                job_id=job_id,
                voice=voice,
                runtime=runtime,
                model_id=eff_model,
                sample_files=sample_files,
                hyperparams=hyperparams,
                cancel_event=cancel_ev,
            ),
            name=f"voice-finetune-{job_id}",
        )
        self._tasks[job_id] = task

        def _on_done(
            _t: asyncio.Task[None], jid: str = job_id, vid: str = voice.id
        ) -> None:
            self._cleanup_task(jid, voice_id=vid, task=_t)

        task.add_done_callback(_on_done)
        return job

    def _cleanup_task(
        self,
        job_id: str,
        *,
        voice_id: str | None = None,
        task: asyncio.Task[None] | None = None,
    ) -> None:
        if task is None or self._tasks.get(job_id) is task:
            self._tasks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        if voice_id is not None and self._active_voice_jobs.get(voice_id) == job_id:
            self._active_voice_jobs.pop(voice_id, None)

    async def cancel_job(
        self, job_id: str, principal: AuthPrincipal
    ) -> s.VoiceFinetuneJobDTO:
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot cancel fine-tuning jobs",
                error_type="permission_error",
            )
        job = await self.get_job(job_id)
        if job is None:
            raise AppError(
                404, "finetune_job_not_found", f"Fine-tune job '{job_id}' not found",
                error_type="not_found_error",
            )
        if not _can_manage_voice_job(job.owner_user_id, job.owner_username, principal):
            raise AppError(
                403,
                "permission_denied",
                "仅任务创建者或管理员可取消该 LoRA 微调任务",
                error_type="permission_error",
            )
        if job.status in _TERMINAL_STATES:
            return job
        if ev := self._cancel_events.get(job_id):
            ev.set()
        if (task := self._tasks.get(job_id)) is not None and not task.done():
            task.cancel()
        now = self._now()
        updated = await self._update_job(
            job_id,
            fields={"status": "canceled", "finished_at": now, "error_message": "Canceled by user"},
        )
        await self._restore_lora_status_after_abort(
            job.voice_id, job_id=job_id, fallback="none"
        )
        if self._active_voice_jobs.get(job.voice_id) == job_id:
            self._active_voice_jobs.pop(job.voice_id, None)
        assert updated is not None
        return updated

    async def _is_job_superseded(self, voice_id: str, job_id: str) -> bool:
        active_jid = self._active_voice_jobs.get(voice_id)
        if active_jid is not None and active_jid != job_id:
            return True
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM voice_finetune_jobs "
                "WHERE voice_id = ? AND id != ? "
                "  AND ("
                "      status NOT IN ('succeeded', 'failed', 'canceled') "
                "      OR rowid > COALESCE("
                "          (SELECT rowid FROM voice_finetune_jobs WHERE id = ?), 0"
                "      )"
                "  ) LIMIT 1",
                (voice_id, job_id, job_id),
            )
            superseded = await cur.fetchone() is not None
            await cur.close()
        return superseded

    async def _has_existing_adapter_archive(self, voice_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT lora_storage_path FROM studio_voices WHERE id = ? LIMIT 1",
                (voice_id,),
            )
            row = await cur.fetchone()
            await cur.close()
        if row is None or not row["lora_storage_path"]:
            return False
        with contextlib.suppress(AppError, OSError):
            ap = resolve_contained_path(
                self._voice_store.adapters_dir, str(row["lora_storage_path"])
            )
            return await asyncio.to_thread(ap.is_file)
        return False

    async def _restore_lora_status_after_abort(
        self, voice_id: str, *, fallback: s.VoiceLoraStatus, job_id: str | None = None
    ) -> None:
        if job_id is not None and await self._is_job_superseded(voice_id, job_id):
            return
        has_archive = await self._has_existing_adapter_archive(voice_id)
        next_status: s.VoiceLoraStatus = "ready" if has_archive else fallback
        if job_id is None:
            await self._voice_store.set_lora_status(voice_id, lora_status=next_status)
            return
        now = self._now()
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE studio_voices SET lora_status = ?, updated_at = ? "
                "WHERE id = ? "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM voice_finetune_jobs "
                "      WHERE voice_id = ? AND id != ? "
                "        AND ("
                "            status NOT IN ('succeeded', 'failed', 'canceled') "
                "            OR rowid > COALESCE("
                "                (SELECT rowid FROM voice_finetune_jobs WHERE id = ?), 0"
                "            )"
                "        )"
                "  )",
                (next_status, now, voice_id, voice_id, job_id, job_id),
            )

    async def _run_job(
        self,
        *,
        job_id: str,
        voice: s.VoiceProfileDTO,
        runtime: s.RuntimeDTO,
        model_id: str,
        sample_files: list[tuple[str, bytes, str, str]],
        hyperparams: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> None:
        try:
            if self._settings.driver_mode == "mock":
                await self._run_mock_job(
                    job_id=job_id,
                    voice=voice,
                    runtime=runtime,
                    model_id=model_id,
                    sample_count=len(sample_files),
                    hyperparams=hyperparams,
                    cancel_event=cancel_event,
                )
                return
            await self._run_real_job(
                job_id=job_id,
                voice=voice,
                runtime=runtime,
                model_id=model_id,
                sample_files=sample_files,
                hyperparams=hyperparams,
                cancel_event=cancel_event,
            )
        except asyncio.CancelledError:
            await self._update_job(
                job_id,
                fields={"status": "canceled", "finished_at": self._now()},
            )
            await self._restore_lora_status_after_abort(
                voice.id, job_id=job_id, fallback="none"
            )
        except Exception as exc:
            msg = redact_secrets(str(exc)) or "Voice LoRA fine-tuning failed"
            await self._update_job(
                job_id,
                fields={
                    "status": "failed",
                    "error_message": msg,
                    "finished_at": self._now(),
                },
            )
            await self._restore_lora_status_after_abort(
                voice.id, job_id=job_id, fallback="failed"
            )

    async def _run_mock_job(
        self,
        *,
        job_id: str,
        voice: s.VoiceProfileDTO,
        runtime: s.RuntimeDTO,
        model_id: str,
        sample_count: int,
        hyperparams: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> None:
        total_steps = max(4, int(hyperparams.get("epochs", 8)))
        await self._update_job(
            job_id,
            fields={
                "status": "preparing",
                "progress": 10.0,
                "total_steps": total_steps,
                "logs_tail": f"[mock] normalized {sample_count} audio clips for {model_id}",
            },
        )
        for step in range(1, total_steps + 1):
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            await asyncio.sleep(0.03)
            loss = round(max(0.04, 0.82 * (0.78**step)), 4)
            pct = round(15.0 + (step / float(total_steps)) * 75.0, 1)
            await self._update_job(
                job_id,
                fields={
                    "status": "training",
                    "progress": pct,
                    "current_step": step,
                    "total_steps": total_steps,
                    "loss": loss,
                    "logs_tail": f"[mock] step={step}/{total_steps} loss={loss}",
                },
            )
        if cancel_event.is_set() or await self._is_job_superseded(voice.id, job_id):
            raise asyncio.CancelledError()
        zip_bytes = _build_mock_adapter_zip(
            voice_id=voice.id,
            model_id=model_id,
            language=str(hyperparams.get("language") or "auto"),
            rank=int(hyperparams.get("lora_rank", 16)),
            alpha=int(hyperparams.get("lora_alpha", 32)),
        )
        rel_path, size_bytes = await self._voice_store.save_adapter_zip(voice.id, zip_bytes)
        gdrive_rel = (
            f"{runtime.gdrive_folder}/workspace/voice_loras/{voice.id}"
            if runtime.gdrive_enabled
            else None
        )
        await self._voice_store.set_lora_status(
            voice.id,
            lora_status="ready",
            model_id=model_id,
            lora_storage_path=rel_path,
            lora_gdrive_relpath=gdrive_rel,
            lora_size_bytes=size_bytes,
            promote_to_finetuned=True,
        )
        await self._update_job(
            job_id,
            fields={
                "status": "succeeded",
                "progress": 100.0,
                "current_step": total_steps,
                "total_steps": total_steps,
                "adapter_size_bytes": size_bytes,
                "logs_tail": f"[mock] LoRA adapter archived ({size_bytes} bytes) -> {rel_path}",
                "finished_at": self._now(),
            },
        )

    async def _run_real_job(
        self,
        *,
        job_id: str,
        voice: s.VoiceProfileDTO,
        runtime: s.RuntimeDTO,
        model_id: str,
        sample_files: list[tuple[str, bytes, str, str]],
        hyperparams: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> None:
        if runtime.tts_local_port is None:
            raise AppError(502, "runtime_port_missing", "Runtime TTS port is missing")
        extra = cast(dict[str, Any], getattr(self._app.state, "extra_deps", {}) or {})
        transport = self._tts_transport or cast(
            httpx.AsyncBaseTransport | None, extra.get("tts_transport")
        )
        client = TtsClient(port=runtime.tts_local_port, transport=transport, timeout_sec=600.0)
        remote_id: str | None = None
        try:
            with track_runtime_inflight_for_app(self._app, "tts", runtime.id):
                await self._update_job(
                    job_id,
                    fields={
                        "status": "preparing",
                        "progress": 5.0,
                        "logs_tail": (
                            f"[finetune] uploading {len(sample_files)} clips to {runtime.id}..."
                        ),
                    },
                )
                started = await client.start_finetune(
                    voice_id=voice.id,
                    model=model_id,
                    language=str(hyperparams.get("language") or "auto"),
                    samples=sample_files,
                    epochs=int(hyperparams.get("epochs", 8)),
                    learning_rate=float(hyperparams.get("learning_rate", 1e-4)),
                    lora_rank=int(hyperparams.get("lora_rank", 16)),
                    lora_alpha=int(hyperparams.get("lora_alpha", 32)),
                    auto_transcribe=bool(hyperparams.get("auto_transcribe", True)),
                )
                remote_id = str(started.get("job_id") or "")
                if not remote_id:
                    raise RuntimeError("TTS worker did not return remote finetune job_id")
                await self._update_job(job_id, fields={"remote_job_id": remote_id})

                while True:
                    if cancel_event.is_set():
                        with contextlib.suppress(Exception):
                            await client.cancel_finetune(remote_id)
                        raise asyncio.CancelledError()
                    await asyncio.sleep(2.0)
                    await touch_runtime_activity_for_app(self._app, runtime.id)
                    st = await client.get_finetune_status(remote_id)
                    rstatus = str(st.get("status") or "training")
                    prog = float(st.get("progress") or 0.0)
                    cstep = int(st.get("current_step") or 0)
                    tsteps = int(st.get("total_steps") or 0)
                    loss = float(st["loss"]) if st.get("loss") is not None else None
                    logs = str(st.get("logs_tail") or "")[-4000:]
                    if rstatus == "succeeded":
                        final_fields: dict[str, Any] = {
                            "status": "uploading",
                            "progress": 96.0,
                            "logs_tail": logs,
                        }
                        if cstep > 0:
                            final_fields["current_step"] = cstep
                        if tsteps > 0:
                            final_fields["total_steps"] = tsteps
                        if loss is not None:
                            final_fields["loss"] = loss
                        await self._update_job(job_id, fields=final_fields)
                        zip_bytes = await client.download_finetune_adapter(remote_id)
                        if cancel_event.is_set() or await self._is_job_superseded(
                            voice.id, job_id
                        ):
                            raise asyncio.CancelledError()
                        rel_path, size_bytes = await self._voice_store.save_adapter_zip(
                            voice.id, zip_bytes
                        )
                        gdrive_rel = (
                            f"{runtime.gdrive_folder}/workspace/voice_loras/{voice.id}"
                            if runtime.gdrive_enabled
                            else None
                        )
                        await self._voice_store.set_lora_status(
                            voice.id,
                            lora_status="ready",
                            model_id=model_id,
                            lora_storage_path=rel_path,
                            lora_gdrive_relpath=gdrive_rel,
                            lora_size_bytes=size_bytes,
                            promote_to_finetuned=True,
                        )
                        done_fields: dict[str, Any] = {
                            "status": "succeeded",
                            "progress": 100.0,
                            "adapter_size_bytes": size_bytes,
                            "logs_tail": logs,
                            "finished_at": self._now(),
                        }
                        if cstep > 0:
                            done_fields["current_step"] = cstep
                        if tsteps > 0:
                            done_fields["total_steps"] = tsteps
                        if loss is not None:
                            done_fields["loss"] = loss
                        await self._update_job(job_id, fields=done_fields)
                        return
                    if rstatus in ("failed", "canceled"):
                        err_msg = str(st.get("error_message") or f"Remote finetune {rstatus}")
                        if rstatus == "canceled":
                            raise asyncio.CancelledError()
                        raise RuntimeError(err_msg)
                    mapped: s.VoiceFinetuneStatus = (
                        "preparing" if rstatus == "preparing" else "training"
                    )
                    await self._update_job(
                        job_id,
                        fields={
                            "status": mapped,
                            "progress": min(95.0, prog),
                            "current_step": cstep,
                            "total_steps": tsteps,
                            "loss": loss,
                            "logs_tail": logs,
                        },
                    )
        except asyncio.CancelledError:
            if remote_id:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(client.cancel_finetune(remote_id))
            raise
        finally:
            await client.aclose()
