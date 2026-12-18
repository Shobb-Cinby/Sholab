"""Instance-scoped manager for multi-speaker movie/video voice extraction & diarization."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import os
import re
import shutil
import signal
import struct
import uuid
import wave
import zipfile
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import aiosqlite
import httpx
from fastapi import FastAPI

from app import schemas as s
from app.adapters.tts_client import TtsClient
from app.assets.store import StudioAssetStore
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

_TERMINAL_STATES: frozenset[str] = frozenset({"succeeded", "failed", "canceled"})
_SAFE_SEG_RE = re.compile(r"^(?:seg_\d{3,4}|vocals)$")
_ALLOWED_MEDIA_EXTS: frozenset[str] = frozenset(
    {
        ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
        ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac",
    }
)
_MAX_EXTRACT_ZIP_BYTES = 400 * 1024 * 1024
_MAX_EXTRACT_FILE_BYTES = 250 * 1024 * 1024
_MAX_EXTRACT_JSON_BYTES = 16 * 1024 * 1024
_MAX_EXTRACT_ZIP_ENTRIES = 2000
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024


def _iso(dt: datetime) -> str:
    u = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return u.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _make_tone_wav(freq_hz: float, duration_sec: float = 2.4, sr: int = 24000) -> bytes:
    """Synthesize a gentle deterministic audible sine WAV for mock-mode extraction tests."""
    n = max(480, int(sr * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            env = min(1.0, i / 400.0, (n - 1 - i) / 400.0)
            val = int(7200.0 * env * math.sin(2.0 * math.pi * freq_hz * (i / float(sr))))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _parse_json_list(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    return []


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(str(raw))
        if isinstance(parsed, dict):
            return parsed
    return {}


def _build_segment_url(job_id: str, seg_id: str) -> str:
    return f"/api/admin/voices/extract-jobs/{job_id}/segments/{seg_id}/audio"


def _row_to_extract_dto(row: aiosqlite.Row) -> s.VoiceExtractJobDTO:
    job_id = str(row["id"])
    raw_speakers = _parse_json_list(row["speakers_json"])
    raw_segments = _parse_json_list(row["segments_json"])
    speakers = [s.VoiceExtractSpeakerDTO.model_validate(item) for item in raw_speakers]
    segments: list[s.VoiceExtractSegmentDTO] = []
    for seg in raw_segments:
        sid = str(seg.get("id") or "")
        if not sid:
            continue
        payload = {**seg, "audio_url": _build_segment_url(job_id, sid)}
        payload.pop("embedding", None)
        payload.pop("audio_relpath", None)
        segments.append(s.VoiceExtractSegmentDTO.model_validate(payload))
    vocals_ready = bool(row["vocals_ready"])
    return s.VoiceExtractJobDTO(
        id=job_id,
        title=str(row["title"] or ""),
        source_kind=cast(s.VoiceExtractSourceKind, str(row["source_kind"] or "upload")),
        source_label=str(row["source_label"] or ""),
        source_asset_id=str(row["source_asset_id"]) if row["source_asset_id"] else None,
        gdrive_relpath=str(row["gdrive_relpath"]) if row["gdrive_relpath"] else None,
        separation_mode=cast(
            s.VoiceExtractSeparationMode, str(row["separation_mode"] or "studio")
        ),
        dereverb=bool(row["dereverb"]),
        language=str(row["language"] or "auto"),
        detected_language=str(row["detected_language"]) if row["detected_language"] else None,
        num_speakers=int(row["num_speakers"] or 0),
        start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
        end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
        anchor_voice_id=str(row["anchor_voice_id"]) if row["anchor_voice_id"] else None,
        runtime_id=str(row["runtime_id"]) if row["runtime_id"] else None,
        remote_job_id=str(row["remote_job_id"]) if row["remote_job_id"] else None,
        status=cast(s.VoiceExtractStatus, str(row["status"])),
        progress=float(row["progress"] or 0.0),
        duration_sec=float(row["duration_sec"] or 0.0),
        separation_engine=str(row["separation_engine"] or ""),
        embedding_engine=str(row["embedding_engine"] or ""),
        has_anchor=bool(row["has_anchor"]),
        vocals_url=_build_segment_url(job_id, "vocals") if vocals_ready else None,
        speakers=speakers,
        segments=segments,
        logs_tail=str(row["logs_tail"] or ""),
        error_message=str(row["error_message"]) if row["error_message"] else None,
        owner_user_id=str(row["owner_user_id"]) if row["owner_user_id"] else None,
        owner_username=str(row["owner_username"] or "admin"),
        created_at=str(row["created_at"]),
        started_at=str(row["started_at"]) if row["started_at"] else None,
        finished_at=str(row["finished_at"]) if row["finished_at"] else None,
        updated_at=str(row["updated_at"]),
    )


def _rebuild_speaker_summaries(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for seg in segments:
        spk = str(seg.get("speaker_id") or "SPEAKER_00")
        buckets.setdefault(spk, []).append(seg)
    summaries: list[dict[str, Any]] = []
    for spk_id in sorted(buckets.keys()):
        items = buckets[spk_id]
        total_dur = round(sum(float(x.get("duration_sec") or 0.0) for x in items), 2)
        avg_q = round(
            sum(float(x.get("quality_score") or 0.0) for x in items) / max(1, len(items)), 1
        )
        sims = [
            float(x["anchor_similarity"])
            for x in items
            if x.get("anchor_similarity") is not None
        ]
        avg_sim = round(sum(sims) / len(sims), 4) if sims else None
        best = max(items, key=lambda x: float(x.get("quality_score") or 0.0))
        label = (
            f"角色 {int(spk_id.split('_')[-1]) + 1}"
            if "_" in spk_id and spk_id.split("_")[-1].isdigit()
            else spk_id
        )
        summaries.append(
            {
                "speaker_id": spk_id,
                "label": label,
                "segment_count": len(items),
                "total_duration_sec": total_dur,
                "avg_quality_score": avg_q,
                "avg_anchor_similarity": avg_sim,
                "sample_segment_id": str(best.get("id") or ""),
                "sample_text": str(best.get("text") or "")[:120],
            }
        )
    summaries.sort(
        key=lambda item: (
            -(
                float(item["avg_anchor_similarity"])
                if item["avg_anchor_similarity"] is not None
                else -1.0
            ),
            -float(item["total_duration_sec"]),
        )
    )
    return summaries


def _validate_gdrive_relpath(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/").lstrip("/")
    if (
        not cleaned
        or len(cleaned) > 400
        or cleaned.startswith("-")
        or "\x00" in cleaned
        or "\n" in cleaned
        or ".." in Path(cleaned).parts
    ):
        raise AppError(
            400, "invalid_gdrive_path",
            "Google Drive 相对路径无效（禁止包含 ..、前导 - 或空路径）",
            param="gdrive_relpath",
        )
    suffix = Path(cleaned).suffix.lower()
    if suffix not in _ALLOWED_MEDIA_EXTS:
        raise AppError(
            400, "unsupported_media_type",
            f"不支持的音视频格式 '{suffix or '无后缀'}'",
            param="gdrive_relpath",
        )
    return cleaned


def _can_manage_extract_job(
    owner_user_id: str | None, owner_username: str, principal: AuthPrincipal
) -> bool:
    if principal.role in ("owner", "admin") or "settings:manage" in principal.permissions:
        return True
    if owner_user_id is not None and principal.user_id is not None:
        return owner_user_id == principal.user_id
    return owner_username == principal.subject


def _stitch_wav_bytes_pure(wav_files: list[Path], pause_ms: int = 200) -> bytes:
    """Pure-Python PCM WAV stitcher fallback when ffmpeg is unavailable or clips are tiny."""
    all_pcm = bytearray()
    target_sr = 24000
    target_ch = 1
    target_sw = 2
    for idx, p in enumerate(wav_files):
        with wave.open(str(p), "rb") as wf:
            sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            if idx == 0:
                target_sr, target_ch, target_sw = sr, ch, sw
            elif (sr, ch, sw) != (target_sr, target_ch, target_sw):
                raise AppError(
                    400,
                    "wav_format_mismatch",
                    "干声片段采样率/声道参数不一致，且本地未安装 ffmpeg 无法重采样拼接。",
                )
            all_pcm.extend(wf.readframes(wf.getnframes()))
        if pause_ms > 0 and idx < len(wav_files) - 1:
            silence_frames = int(target_sr * (pause_ms / 1000.0))
            all_pcm.extend(b"\x00" * (target_ch * target_sw * silence_frames))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(target_ch)
        wf.setsampwidth(target_sw)
        wf.setframerate(target_sr)
        wf.writeframes(bytes(all_pcm))
    return buf.getvalue()


class VoiceExtractManager:
    """Orchestrates Colab GPU / local VPS vocal extraction, diarization, rematch & commit."""

    def __init__(
        self,
        *,
        app: FastAPI,
        db: Database,
        settings: Settings,
        event_bus: EventBus,
        voice_store: VoiceStore,
        asset_store: StudioAssetStore,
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
        self._ffmpeg_sem = asyncio.Semaphore(max(1, int(settings.ffmpeg_max_concurrency)))

    def _now(self) -> str:
        return _iso(self._clock())

    def _job_dir(self, job_id: str) -> Path:
        validate_slug_id(job_id, "job_id")
        root = self._settings.voice_extracts_dir.resolve()
        cand = (root / job_id).resolve()
        if not cand.is_relative_to(root):
            raise AppError(400, "path_traversal_detected", "Invalid extract job directory")
        return cand

    async def recover_interrupted_jobs(self) -> None:
        now = self._now()
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE voice_extract_jobs SET status = 'failed', "
                "error_message = 'Server restarted while voice extraction was in progress', "
                "finished_at = ?, updated_at = ? "
                "WHERE status NOT IN ('succeeded', 'failed', 'canceled')",
                (now, now),
            )
        # Sweep leftover tmp_pre_* / tmp_stitch_* scratch dirs from crashed runs
        def _sweep_tmp() -> None:
            root = self._settings.voice_extracts_dir
            if not root.is_dir():
                return
            for entry in root.iterdir():
                if entry.is_dir() and entry.name.startswith(("tmp_pre_", "tmp_stitch_")):
                    shutil.rmtree(entry, ignore_errors=True)

        await asyncio.to_thread(_sweep_tmp)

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

    async def list_jobs(self, *, limit: int = 30) -> list[s.VoiceExtractJobDTO]:
        """List recent voice extraction jobs (strictly read-only)."""
        lim = max(1, min(100, int(limit)))
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs ORDER BY created_at DESC LIMIT ?", (lim,)
            )
            rows = await cur.fetchall()
            await cur.close()
        return [_row_to_extract_dto(r) for r in rows]

    async def get_job(self, job_id: str) -> s.VoiceExtractJobDTO | None:
        validate_slug_id(job_id, "job_id")
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        return _row_to_extract_dto(row) if row is not None else None

    async def resolve_audio_file(self, job_id: str, seg_id: str) -> Path:
        """Resolve an extracted segment or full vocals WAV on disk (strictly read-only)."""
        validate_slug_id(job_id, "job_id")
        if not _SAFE_SEG_RE.fullmatch(seg_id):
            raise AppError(400, "invalid_segment_id", f"Invalid segment id '{seg_id}'")
        jdir = self._job_dir(job_id)
        target = (
            (jdir / "vocals.wav") if seg_id == "vocals" else (jdir / "segments" / f"{seg_id}.wav")
        )
        resolved = target.resolve()
        if not resolved.is_relative_to(jdir) or not await asyncio.to_thread(resolved.is_file):
            raise AppError(404, "segment_audio_not_found", f"Audio '{seg_id}' not found")
        return resolved

    async def _publish(self, job: s.VoiceExtractJobDTO) -> None:
        await self._event_bus.publish(
            "voice.extract.updated",
            {
                "job_id": job.id,
                "status": job.status,
                "progress": job.progress,
                "speaker_count": len(job.speakers),
                "segment_count": len(job.segments),
                "error_message": job.error_message,
            },
            runtime_id=job.runtime_id,
            job_id=job.id,
        )

    async def _update_job(
        self, job_id: str, *, fields: dict[str, Any]
    ) -> s.VoiceExtractJobDTO | None:
        now = self._now()
        cols = [f"{k} = ?" for k in fields] + ["updated_at = ?"]
        vals = [*fields.values(), now, job_id]
        async with self._db.write_transaction() as conn:
            upd = await conn.execute(
                f"UPDATE voice_extract_jobs SET {', '.join(cols)} "
                f"WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'canceled')",
                tuple(vals),
            )
            changed = upd.rowcount > 0
            await upd.close()
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        dto = _row_to_extract_dto(row) if row is not None else None
        if dto is not None and changed:
            await self._publish(dto)
        return dto

    async def start_extract(
        self,
        *,
        principal: AuthPrincipal,
        title: str,
        separation_mode: s.VoiceExtractSeparationMode,
        dereverb: bool,
        language: str,
        num_speakers: int,
        start_sec: float | None,
        end_sec: float | None,
        runtime_id: str | None,
        source_asset_id: str | None,
        gdrive_relpath: str | None,
        media_upload: tuple[str, bytes, str] | None,
        anchor_voice_id: str | None,
        anchor_upload: tuple[str, bytes, str] | None,
    ) -> s.VoiceExtractJobDTO:
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot run voice extraction",
                error_type="permission_error",
            )
        if start_sec is not None and start_sec < 0:
            raise AppError(400, "invalid_time_range", "start_sec must be >= 0", param="start_sec")
        if end_sec is not None and start_sec is not None and end_sec <= start_sec:
            raise AppError(
                400, "invalid_time_range", "end_sec must be greater than start_sec",
                param="end_sec",
            )

        # Resolve media source (upload vs asset vs gdrive)
        source_kind: s.VoiceExtractSourceKind
        source_label: str
        clean_gdrive: str | None = None
        local_media_bytes: tuple[str, bytes, str] | None = None
        clean_asset_id: str | None = None

        if gdrive_relpath and gdrive_relpath.strip():
            if separation_mode == "local_trim":
                raise AppError(
                    400, "local_trim_no_gdrive",
                    "无 GPU 本地裁切模式无法直接读取 Colab Google Drive 文件，"
                    "请改用本地上传或启动 TTS GPU 实例。",
                )
            clean_gdrive = _validate_gdrive_relpath(gdrive_relpath)
            source_kind = "gdrive"
            source_label = clean_gdrive
        elif source_asset_id and source_asset_id.strip():
            clean_asset_id = validate_slug_id(source_asset_id.strip(), "source_asset_id")
            adto, apath = await self._asset_store.resolve_asset_file(
                clean_asset_id, principal=principal
            )
            if adto.kind not in ("audio", "video"):
                raise AppError(
                    400, "invalid_source_asset",
                    f"所选资产 '{clean_asset_id}' 不是音视频文件 (kind={adto.kind})",
                    param="source_asset_id",
                )
            raw_bytes = await asyncio.to_thread(apath.read_bytes)
            local_media_bytes = (adto.filename or apath.name, raw_bytes, adto.mime_type)
            source_kind = "asset"
            source_label = adto.title or adto.filename
        elif media_upload is not None:
            fname, data, mime = media_upload
            ext = Path(fname).suffix.lower()
            if ext not in _ALLOWED_MEDIA_EXTS:
                raise AppError(
                    400, "unsupported_media_type",
                    f"不支持的音视频格式 '{ext or '无后缀'}'，"
                    "支持 MP4/MOV/MKV/WEBM/WAV/MP3/M4A/FLAC/OGG",
                )
            if not data:
                raise AppError(400, "empty_upload", "上传文件不能为空")
            local_media_bytes = (fname, data, mime)
            source_kind = "upload"
            source_label = fname
        else:
            raise AppError(
                400, "missing_media_source",
                "请提供本地音视频文件、媒资资产 ID 或 Google Drive 路径之一",
            )

        # Resolve optional anchor audio (either saved voc_* reference clip or uploaded clip)
        eff_anchor: tuple[str, bytes, str] | None = anchor_upload
        clean_anchor_vid: str | None = None
        if eff_anchor is None and anchor_voice_id and anchor_voice_id.strip():
            clean_anchor_vid = validate_slug_id(anchor_voice_id.strip(), "anchor_voice_id")
            vprof = await self._voice_store.get_voice(clean_anchor_vid)
            if vprof is None:
                raise AppError(404, "voice_not_found", f"锚点音色 '{clean_anchor_vid}' 不存在")
            ref_aid = vprof.reference_asset_id or vprof.preview_asset_id
            if not ref_aid:
                raise AppError(
                    400, "anchor_voice_no_audio",
                    f"音色 '{vprof.name}' 缺少参考或试听音频，无法作为声纹锚点",
                )
            a_dto, a_path = await self._asset_store.resolve_asset_file(
                ref_aid, principal=principal
            )
            eff_anchor = (
                a_dto.filename or "anchor.wav",
                await asyncio.to_thread(a_path.read_bytes),
                a_dto.mime_type,
            )

        # Require a ready TTS runtime unless mode == local_trim
        target_runtime: s.RuntimeDTO | None = None
        if separation_mode != "local_trim":
            resolved = await resolve_ready_tts_runtime_for_app(
                self._app, model_id="auto", runtime_id=runtime_id
            )
            if resolved is None:
                raise AppError(
                    503,
                    "tts_runtime_offline",
                    "未找到就绪的 Colab TTS GPU 实例。请先启动任意 TTS 实例"
                    "（如 qwen3-tts / voxcpm2），"
                    "或切换为「无 GPU 本地 FFmpeg 裁切」模式。",
                    error_type="service_unavailable_error",
                )
            target_runtime = resolved[0]
            await touch_runtime_activity_for_app(self._app, target_runtime.id)

        job_id = f"vex_{uuid.uuid4().hex[:14]}"
        now = self._now()
        eff_title = title.strip()[:120] or f"人声采集 · {Path(source_label).stem[:40]}"
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO voice_extract_jobs ("
                "id,title,source_kind,source_label,source_asset_id,gdrive_relpath,"
                "separation_mode,dereverb,language,num_speakers,start_sec,end_sec,"
                "anchor_voice_id,runtime_id,status,progress,has_anchor,logs_tail,"
                "owner_user_id,owner_username,created_at,started_at,updated_at"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'queued',0.0,?,?,?,?,?,?,?)",
                (
                    job_id, eff_title, source_kind, source_label[:240], clean_asset_id,
                    clean_gdrive, separation_mode, int(bool(dereverb)), language.strip() or "auto",
                    max(0, min(12, int(num_speakers))), start_sec, end_sec,
                    clean_anchor_vid, target_runtime.id if target_runtime else None,
                    int(eff_anchor is not None),
                    "[extract] 采集任务已入队...",
                    principal.user_id, principal.subject, now, now, now,
                ),
            )
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        assert row is not None
        job = _row_to_extract_dto(row)
        await self._publish(job)

        cancel_ev = asyncio.Event()
        self._cancel_events[job_id] = cancel_ev
        task = asyncio.create_task(
            self._run_job(
                job_id=job_id,
                runtime=target_runtime,
                separation_mode=separation_mode,
                dereverb=dereverb,
                language=language.strip() or "auto",
                num_speakers=max(0, min(12, int(num_speakers))),
                start_sec=start_sec,
                end_sec=end_sec,
                gdrive_relpath=clean_gdrive,
                local_media=local_media_bytes,
                anchor_audio=eff_anchor,
                cancel_event=cancel_ev,
            ),
            name=f"voice-extract-{job_id}",
        )
        self._tasks[job_id] = task

        def _on_done(_t: asyncio.Task[None], jid: str = job_id) -> None:
            if self._tasks.get(jid) is _t:
                self._tasks.pop(jid, None)
                self._cancel_events.pop(jid, None)

        task.add_done_callback(_on_done)
        return job

    async def cancel_job(self, job_id: str, principal: AuthPrincipal) -> s.VoiceExtractJobDTO:
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot cancel voice extraction jobs",
                error_type="permission_error",
            )
        job = await self.get_job(job_id)
        if job is None:
            raise AppError(
                404, "extract_job_not_found", f"Extract job '{job_id}' not found",
                error_type="not_found_error",
            )
        if not _can_manage_extract_job(job.owner_user_id, job.owner_username, principal):
            raise AppError(
                403, "permission_denied", "仅任务创建者或管理员可取消该人声提取任务",
                error_type="permission_error",
            )
        if job.status in _TERMINAL_STATES:
            return job
        if ev := self._cancel_events.get(job_id):
            ev.set()
        if (task := self._tasks.get(job_id)) is not None and not task.done():
            task.cancel()
        updated = await self._update_job(
            job_id,
            fields={
                "status": "canceled",
                "finished_at": self._now(),
                "error_message": "Canceled by user",
            },
        )
        assert updated is not None
        return updated

    async def delete_job(self, job_id: str, principal: AuthPrincipal) -> None:
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot delete voice extraction jobs",
                error_type="permission_error",
            )
        job = await self.get_job(job_id)
        if job is None:
            raise AppError(
                404, "extract_job_not_found", f"Extract job '{job_id}' not found",
                error_type="not_found_error",
            )
        if not _can_manage_extract_job(job.owner_user_id, job.owner_username, principal):
            raise AppError(
                403, "permission_denied", "仅任务创建者或管理员可删除该人声提取任务",
                error_type="permission_error",
            )
        if ev := self._cancel_events.get(job_id):
            ev.set()
        if (task := self._tasks.get(job_id)) is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._tasks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        async with self._db.write_transaction() as conn:
            await conn.execute("DELETE FROM voice_extract_jobs WHERE id = ?", (job_id,))
        jdir = self._job_dir(job_id)
        await asyncio.to_thread(shutil.rmtree, jdir, True)

    async def rematch_anchor(
        self,
        job_id: str,
        req: s.VoiceExtractRematchRequest,
        principal: AuthPrincipal,
    ) -> s.VoiceExtractJobDTO:
        """Zero-GPU millisecond speaker rematch using cached segment voiceprint embeddings."""
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot modify extraction jobs",
                error_type="permission_error",
            )
        validate_slug_id(job_id, "job_id")
        now = self._now()
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(404, "extract_job_not_found", f"Extract job '{job_id}' not found")
            owner_uid = str(row["owner_user_id"]) if row["owner_user_id"] else None
            if not _can_manage_extract_job(owner_uid, str(row["owner_username"] or ""), principal):
                raise AppError(
                    403, "permission_denied", "仅任务创建者或管理员可修改该人声提取任务",
                    error_type="permission_error",
                )
            if str(row["status"]) != "succeeded":
                raise AppError(
                    409, "extract_job_not_ready", "仅已完成的采集任务支持二次声纹锚点重筛"
                )

            segments = _parse_json_list(row["segments_json"])
            embeddings_raw = _parse_json_dict(row["embeddings_json"])
            seg_embs: dict[str, list[float]] = {
                str(k): [float(x) for x in v]
                for k, v in embeddings_raw.items()
                if isinstance(v, list) and v
            }
            anchor_vec: list[float] | None = None
            if req.anchor_segment_id:
                anchor_vec = seg_embs.get(req.anchor_segment_id.strip())
                if anchor_vec is None:
                    raise AppError(
                        400, "anchor_embedding_missing",
                        f"句段 '{req.anchor_segment_id}' 缺少声纹向量"
                        "（无 GPU 本地裁切模式不包含声纹向量）",
                    )
            else:
                anchor_vec = seg_embs.get("__anchor__")
                if anchor_vec is None:
                    raise AppError(400, "anchor_missing", "请指定一个目标参考句段作为声纹锚点")

            for seg in segments:
                sid = str(seg.get("id") or "")
                vec = seg_embs.get(sid)
                if vec is not None:
                    seg["anchor_similarity"] = round(_cosine_sim(vec, anchor_vec), 4)

            speakers = _rebuild_speaker_summaries(segments)
            await conn.execute(
                "UPDATE voice_extract_jobs SET has_anchor = 1, segments_json = ?, "
                "speakers_json = ?, updated_at = ? WHERE id = ?",
                (
                    json.dumps(segments, ensure_ascii=False, separators=(",", ":")),
                    json.dumps(speakers, ensure_ascii=False, separators=(",", ":")),
                    now,
                    job_id,
                ),
            )
            cur2 = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            updated_row = await cur2.fetchone()
            await cur2.close()
        assert updated_row is not None
        dto = _row_to_extract_dto(updated_row)
        await self._publish(dto)
        return dto

    async def commit_extraction(
        self,
        job_id: str,
        req: s.VoiceExtractCommitRequest,
        principal: AuthPrincipal,
    ) -> s.VoiceExtractCommitResponseDTO:
        """Persist selected clean segments as a cloned Voice Profile, LoRA dataset, or Assets."""
        if principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot commit extracted voice clips",
                error_type="permission_error",
            )
        validate_slug_id(job_id, "job_id")
        now = self._now()
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM voice_extract_jobs WHERE id = ? LIMIT 1", (job_id,)
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(404, "extract_job_not_found", f"Extract job '{job_id}' not found")
            owner_uid = str(row["owner_user_id"]) if row["owner_user_id"] else None
            if not _can_manage_extract_job(owner_uid, str(row["owner_username"] or ""), principal):
                raise AppError(
                    403, "permission_denied", "仅任务创建者或管理员可提交该人声提取任务结果",
                    error_type="permission_error",
                )
            if str(row["status"]) != "succeeded":
                raise AppError(409, "extract_job_not_ready", "采集任务尚未完成")

            segments = _parse_json_list(row["segments_json"])
            if req.text_overrides:
                ov_map = {
                    o.segment_id.strip(): (o.text or "").strip()
                    for o in req.text_overrides
                    if o.text is not None
                }
                for seg in segments:
                    sid = str(seg.get("id") or "")
                    if sid in ov_map:
                        seg["text"] = ov_map[sid]
                speakers = _rebuild_speaker_summaries(segments)
                await conn.execute(
                    "UPDATE voice_extract_jobs SET segments_json = ?, speakers_json = ?, "
                    "updated_at = ? WHERE id = ?",
                    (
                        json.dumps(segments, ensure_ascii=False, separators=(",", ":")),
                        json.dumps(speakers, ensure_ascii=False, separators=(",", ":")),
                        now,
                        job_id,
                    ),
                )

        by_id = {str(seg["id"]): seg for seg in segments if seg.get("id")}
        chosen: list[dict[str, Any]] = []
        if req.segment_ids:
            for sid in req.segment_ids:
                if (found := by_id.get(sid.strip())) is not None and found not in chosen:
                    chosen.append(found)
        elif req.speaker_id:
            pool = [s_it for s_it in segments if str(s_it.get("speaker_id")) == req.speaker_id]
            clean_pool = [s_it for s_it in pool if not s_it.get("suspected_overlap")]
            chosen = clean_pool or pool
        elif not req.include_full_vocals:
            raise AppError(400, "no_segments_selected", "请至少勾选 1 个干声片段或选择一个角色")

        jdir = self._job_dir(job_id)
        base_tags = ["voice_extract", *(t.strip()[:40] for t in req.tags if t.strip())]
        eff_lang = (
            req.language.strip()
            if req.language and req.language != "auto"
            else str(row["detected_language"] or row["language"] or "auto")
        )
        job_title = str(row["title"] or "影视角色")

        if req.action == "create_cloned_voice":
            if not chosen:
                raise AppError(
                    400, "no_segments_selected", "请至少选择 1 个干声片段用于创建克隆音色"
                )
            # Auto-curate best clean segments within max_clone_duration_sec for whole speaker
            selected_for_stitch = list(chosen)
            if not req.segment_ids:
                ranked = sorted(
                    chosen, key=lambda x: -float(x.get("quality_score") or 0.0)
                )
                picked: list[dict[str, Any]] = []
                acc_dur = 0.0
                for item in ranked:
                    d = float(item.get("duration_sec") or 0.0)
                    if picked and acc_dur + d > req.max_clone_duration_sec:
                        continue
                    picked.append(item)
                    acc_dur += d
                    if acc_dur >= min(12.0, req.max_clone_duration_sec):
                        break
                picked.sort(key=lambda x: float(x.get("start_sec") or 0.0))
                selected_for_stitch = picked or ranked[:1]

            wav_paths = [
                await self.resolve_audio_file(job_id, str(item["id"]))
                for item in selected_for_stitch
            ]
            stitched_bytes = await self._stitch_segments_audio(wav_paths, pause_ms=200)
            merged_text = " ".join(
                str(item.get("text") or "").strip()
                for item in selected_for_stitch
                if str(item.get("text") or "").strip()
            ).strip()
            total_dur = round(
                sum(float(item.get("duration_sec") or 0.0) for item in selected_for_stitch), 2
            )
            vname = (req.voice_name or "").strip() or f"{job_title[:48]} · 克隆音色"
            ref_asset = await self._asset_store.save_bytes(
                stitched_bytes,
                owner_user_id=principal.user_id,
                owner_username=principal.subject,
                title=f"克隆参考干声 · {vname[:48]}",
                category="voice_audio",
                tags=[*base_tags, "clone_ref"],
                source="playground_saved",
                metadata={
                    "extract_job_id": job_id,
                    "segment_ids": [str(x["id"]) for x in selected_for_stitch],
                    "duration_sec": total_dur,
                    "reference_text": merged_text,
                },
            )
            if req.target_voice_id:
                voice_dto = await self._voice_store.update_voice(
                    req.target_voice_id,
                    s.VoiceUpdateRequest(
                        reference_asset_id=ref_asset.id,
                        reference_text=merged_text or None,
                        preview_asset_id=ref_asset.id,
                        language=eff_lang,
                    ),
                    principal,
                )
            else:
                voice_dto = await self._voice_store.create_voice(
                    s.VoiceCreateRequest(
                        name=vname[:120],
                        description=(
                            req.voice_description.strip()
                            or f"从「{row['source_label']}」提取的 {total_dur:.1f}s 去背景干声"
                        )[:600],
                        voice_type="cloned",
                        model_id=req.model_id,
                        language=eff_lang,
                        languages=[eff_lang] if eff_lang != "auto" else [],
                        reference_asset_id=ref_asset.id,
                        reference_text=merged_text or None,
                        preview_asset_id=ref_asset.id,
                        tags=base_tags[:10],
                    ),
                    principal,
                )
            return s.VoiceExtractCommitResponseDTO(
                action="create_cloned_voice",
                voice=voice_dto,
                assets=[ref_asset],
                lora_samples=[
                    s.VoiceFinetuneSampleDTO(asset_id=ref_asset.id, text=merged_text)
                ],
                merged_text=merged_text,
                total_duration_sec=total_dur,
            )

        # Action: export_lora_dataset or save_clips_only
        saved_assets: list[s.StudioAssetDTO] = []
        lora_samples: list[s.VoiceFinetuneSampleDTO] = []
        total_dur = 0.0
        label_prefix = (req.voice_name or "").strip() or job_title[:36]

        for item in chosen:
            sid = str(item["id"])
            sp = await self.resolve_audio_file(job_id, sid)
            data = await asyncio.to_thread(sp.read_bytes)
            seg_text = str(item.get("text") or "").strip()
            seg_dur = float(item.get("duration_sec") or 0.0)
            total_dur += seg_dur
            asset = await self._asset_store.save_bytes(
                data,
                owner_user_id=principal.user_id,
                owner_username=principal.subject,
                title=f"{label_prefix} · {sid} ({float(item.get('start_sec') or 0.0):.1f}s)",
                category="voice_audio",
                tags=[
                    *base_tags,
                    "lora_sample" if req.action == "export_lora_dataset" else "dry_clip",
                ],
                source="playground_saved",
                metadata={
                    "extract_job_id": job_id,
                    "segment_id": sid,
                    "speaker_id": str(item.get("speaker_id") or ""),
                    "text": seg_text,
                    "duration_sec": seg_dur,
                },
            )
            saved_assets.append(asset)
            lora_samples.append(s.VoiceFinetuneSampleDTO(asset_id=asset.id, text=seg_text))

        if req.include_full_vocals:
            vpath = jdir / "vocals.wav"
            if await asyncio.to_thread(vpath.is_file):
                vbytes = await asyncio.to_thread(vpath.read_bytes)
                v_asset = await self._asset_store.save_bytes(
                    vbytes,
                    owner_user_id=principal.user_id,
                    owner_username=principal.subject,
                    title=f"纯人声分离轨 · {label_prefix}",
                    category="voice_audio",
                    tags=[*base_tags, "vocals_stem"],
                    source="playground_saved",
                    metadata={"extract_job_id": job_id, "full_vocals": True},
                )
                saved_assets.append(v_asset)

        created_voice: s.VoiceProfileDTO | None = None
        if req.action == "export_lora_dataset":
            if req.target_voice_id:
                created_voice = await self._voice_store.assert_writable(
                    req.target_voice_id, principal
                )
            elif req.voice_name and req.voice_name.strip() and saved_assets:
                first_txt = lora_samples[0].text if lora_samples else ""
                created_voice = await self._voice_store.create_voice(
                    s.VoiceCreateRequest(
                        name=req.voice_name.strip()[:120],
                        description=req.voice_description.strip()
                        or f"多集采集 LoRA 角色档案（已导入 {len(lora_samples)} 段干声）",
                        voice_type="cloned",
                        model_id=req.model_id,
                        language=eff_lang,
                        languages=[eff_lang] if eff_lang != "auto" else [],
                        reference_asset_id=saved_assets[0].id,
                        reference_text=first_txt or None,
                        preview_asset_id=saved_assets[0].id,
                        tags=[*base_tags[:8], "lora_ready"],
                    ),
                    principal,
                )

        return s.VoiceExtractCommitResponseDTO(
            action=req.action,
            voice=created_voice,
            assets=saved_assets,
            lora_samples=lora_samples,
            merged_text=" ".join(x.text for x in lora_samples if x.text),
            total_duration_sec=round(total_dur, 2),
        )

    async def _run_ffmpeg_bounded(
        self, cmd: list[str], *, timeout_sec: float
    ) -> tuple[int, bytes]:
        async with self._ffmpeg_sem:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                _out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
                return int(proc.returncode or 0), err
            except BaseException:
                if proc.returncode is None:
                    with contextlib.suppress(OSError, ProcessLookupError):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()
                raise

    async def _stitch_segments_audio(self, wav_paths: list[Path], pause_ms: int = 200) -> bytes:
        if len(wav_paths) == 1:
            return await asyncio.to_thread(wav_paths[0].read_bytes)
        ffmpeg = shutil.which(self._settings.ffmpeg_bin)
        if not ffmpeg:
            return await asyncio.to_thread(_stitch_wav_bytes_pure, wav_paths, pause_ms)
        tmp_dir = self._settings.voice_extracts_dir / f"tmp_stitch_{uuid.uuid4().hex[:8]}"
        await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
        try:
            out_wav = tmp_dir / "stitched.wav"
            inputs: list[str] = []
            parts: list[str] = []
            for idx, wp in enumerate(wav_paths):
                inputs.extend(["-i", str(wp)])
                parts.append(f"[{idx}:a]aresample=24000,aformat=channel_layouts=mono[a{idx}]")
            if pause_ms > 0:
                p_sec = pause_ms / 1000.0
                concat_in: list[str] = []
                for idx in range(len(wav_paths)):
                    concat_in.append(f"[a{idx}]")
                    if idx < len(wav_paths) - 1:
                        parts.append(f"aevalsrc=0:s=24000:c=mono:d={p_sec:.3f}[s{idx}]")
                        concat_in.append(f"[s{idx}]")
                n_total = len(concat_in)
                flt = ";".join(parts) + f";{''.join(concat_in)}concat=n={n_total}:v=0:a=1[out]"
            else:
                labels = "".join(f"[a{i}]" for i in range(len(wav_paths)))
                flt = ";".join(parts) + f";{labels}concat=n={len(wav_paths)}:v=0:a=1[out]"
            cmd = [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                *inputs, "-filter_complex", flt, "-map", "[out]",
                "-c:a", "pcm_s16le", str(out_wav),
            ]
            rc, _err = await self._run_ffmpeg_bounded(cmd, timeout_sec=60.0)
            if rc == 0 and await asyncio.to_thread(out_wav.is_file):
                return await asyncio.to_thread(out_wav.read_bytes)
            return await asyncio.to_thread(_stitch_wav_bytes_pure, wav_paths, pause_ms)
        finally:
            await asyncio.to_thread(shutil.rmtree, tmp_dir, True)

    async def _preprocess_local_media_to_wav(
        self,
        *,
        media: tuple[str, bytes, str],
        start_sec: float | None,
        end_sec: float | None,
        mono_24k_denoise: bool,
        compact_flac: bool = False,
    ) -> tuple[bytes, float]:
        """Extract & optionally trim uploaded media via VPS ffmpeg into WAV or compact FLAC."""
        fname, data, _mime = media
        ffmpeg = shutil.which(self._settings.ffmpeg_bin)
        if not ffmpeg:
            if Path(fname).suffix.lower() == ".wav" and data[:4] == b"RIFF" and not compact_flac:
                return data, 3.0
            raise AppError(
                503,
                "ffmpeg_unavailable",
                "VPS 未安装 ffmpeg，无法预处理/裁切该音视频文件。",
                error_type="service_unavailable_error",
            )
        tmp_dir = self._settings.voice_extracts_dir / f"tmp_pre_{uuid.uuid4().hex[:8]}"
        await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
        try:
            ext = Path(fname).suffix.lower() or ".wav"
            src = tmp_dir / f"in{ext}"
            dst_ext = ".flac" if compact_flac else ".wav"
            dst = tmp_dir / f"out{dst_ext}"
            await asyncio.to_thread(src.write_bytes, data)
            trim_pre: list[str] = []
            if start_sec is not None and start_sec > 0:
                trim_pre = ["-ss", f"{start_sec:.3f}"]
            trim_post: list[str] = []
            if end_sec is not None and end_sec > 0:
                if start_sec is not None and start_sec > 0:
                    trim_post = ["-t", f"{max(0.2, end_sec - start_sec):.3f}"]
                else:
                    trim_post = ["-to", f"{end_sec:.3f}"]
            codec_args = (
                ["-c:a", "flac", "-compression_level", "5"]
                if compact_flac
                else ["-c:a", "pcm_s16le"]
            )
            cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *trim_pre]
            cmd.extend(["-i", str(src), *trim_post])
            if mono_24k_denoise:
                cmd.extend([
                    "-vn", "-ac", "1", "-ar", "24000",
                    "-af", "highpass=f=80,afftdn=nf=-20",
                    *codec_args, str(dst),
                ])
            else:
                cmd.extend(["-vn", "-ac", "2", "-ar", "44100", *codec_args, str(dst)])
            rc, _err1 = await self._run_ffmpeg_bounded(cmd, timeout_sec=120.0)
            if rc != 0 or not await asyncio.to_thread(dst.is_file):
                # Fallback without audio filter while PRESERVING trim (-ss / -t / -to) args
                cmd_fb = [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    *trim_pre, "-i", str(src), *trim_post, "-vn",
                    "-ac", "1" if mono_24k_denoise else "2",
                    "-ar", "24000" if mono_24k_denoise else "44100",
                    *codec_args, str(dst),
                ]
                rc2, err2 = await self._run_ffmpeg_bounded(cmd_fb, timeout_sec=120.0)
                if rc2 != 0 or not await asyncio.to_thread(dst.is_file):
                    raise AppError(
                        400, "ffmpeg_extract_failed",
                        f"FFmpeg 抽取音轨失败: {err2.decode(errors='replace')[:240]}",
                    )
            out_bytes = await asyncio.to_thread(dst.read_bytes)
            dur = 0.0 if compact_flac else await self._probe_wav_duration(dst)
            return out_bytes, dur
        finally:
            await asyncio.to_thread(shutil.rmtree, tmp_dir, True)

    async def _probe_wav_duration(self, wav_path: Path) -> float:
        def _read_dur() -> float:
            with contextlib.suppress(Exception), wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                if sr > 0:
                    return round(wf.getnframes() / float(sr), 2)
            return 0.0

        return await asyncio.to_thread(_read_dur)

    async def _run_job(
        self,
        *,
        job_id: str,
        runtime: s.RuntimeDTO | None,
        separation_mode: s.VoiceExtractSeparationMode,
        dereverb: bool,
        language: str,
        num_speakers: int,
        start_sec: float | None,
        end_sec: float | None,
        gdrive_relpath: str | None,
        local_media: tuple[str, bytes, str] | None,
        anchor_audio: tuple[str, bytes, str] | None,
        cancel_event: asyncio.Event,
    ) -> None:
        try:
            if separation_mode == "local_trim":
                await self._run_local_trim_job(
                    job_id=job_id,
                    local_media=local_media,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    language=language,
                    cancel_event=cancel_event,
                )
                return
            if self._settings.driver_mode == "mock":
                await self._run_mock_gpu_job(
                    job_id=job_id,
                    separation_mode=separation_mode,
                    dereverb=dereverb,
                    language=language,
                    has_anchor=anchor_audio is not None,
                    cancel_event=cancel_event,
                )
                return
            assert runtime is not None
            await self._run_real_gpu_job(
                job_id=job_id,
                runtime=runtime,
                separation_mode=separation_mode,
                dereverb=dereverb,
                language=language,
                num_speakers=num_speakers,
                start_sec=start_sec,
                end_sec=end_sec,
                gdrive_relpath=gdrive_relpath,
                local_media=local_media,
                anchor_audio=anchor_audio,
                cancel_event=cancel_event,
            )
        except asyncio.CancelledError:
            await self._update_job(
                job_id, fields={"status": "canceled", "finished_at": self._now()}
            )
        except Exception as exc:
            msg = redact_secrets(str(exc)) or "Voice extraction failed"
            await self._update_job(
                job_id,
                fields={
                    "status": "failed",
                    "error_message": msg,
                    "finished_at": self._now(),
                },
            )

    async def _run_local_trim_job(
        self,
        *,
        job_id: str,
        local_media: tuple[str, bytes, str] | None,
        start_sec: float | None,
        end_sec: float | None,
        language: str,
        cancel_event: asyncio.Event,
    ) -> None:
        if local_media is None:
            raise AppError(400, "missing_media_source", "本地裁切模式需要上传或选取本地音视频")
        await self._update_job(
            job_id,
            fields={
                "status": "extracting_audio",
                "progress": 30.0,
                "logs_tail": "[local_trim] 正在使用 VPS FFmpeg 裁切音轨并降噪...",
            },
        )
        if cancel_event.is_set():
            raise asyncio.CancelledError()
        wav_bytes, dur = await self._preprocess_local_media_to_wav(
            media=local_media,
            start_sec=start_sec,
            end_sec=end_sec,
            mono_24k_denoise=True,
        )
        if cancel_event.is_set():
            raise asyncio.CancelledError()
        jdir = self._job_dir(job_id)
        seg_dir = jdir / "segments"
        await asyncio.to_thread(seg_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread((jdir / "vocals.wav").write_bytes, wav_bytes)
        await asyncio.to_thread((seg_dir / "seg_000.wav").write_bytes, wav_bytes)

        s0 = round(start_sec or 0.0, 3)
        e0 = round(s0 + max(0.2, dur), 3)
        seg = {
            "id": "seg_000",
            "speaker_id": "SPEAKER_00",
            "start_sec": s0,
            "end_sec": e0,
            "duration_sec": round(max(0.2, dur), 2),
            "text": "",
            "language": language,
            "quality_score": 82.0,
            "snr_db": 12.0,
            "suspected_overlap": False,
            "anchor_similarity": None,
        }
        speakers = _rebuild_speaker_summaries([seg])
        await self._update_job(
            job_id,
            fields={
                "status": "succeeded",
                "progress": 100.0,
                "duration_sec": round(max(0.2, dur), 2),
                "detected_language": language,
                "separation_engine": "vps_ffmpeg_local_trim",
                "embedding_engine": "none",
                "vocals_ready": 1,
                "speakers_json": json.dumps(speakers, ensure_ascii=False, separators=(",", ":")),
                "segments_json": json.dumps([seg], ensure_ascii=False, separators=(",", ":")),
                "embeddings_json": "{}",
                "logs_tail": f"[local_trim] 已在 VPS 本地裁切并降噪输出 ({dur:.2f}s)",
                "finished_at": self._now(),
            },
        )

    async def _run_mock_gpu_job(
        self,
        *,
        job_id: str,
        separation_mode: s.VoiceExtractSeparationMode,
        dereverb: bool,
        language: str,
        has_anchor: bool,
        cancel_event: asyncio.Event,
    ) -> None:
        stages = [
            ("extracting_audio", 15.0, "[mock] ffmpeg extracted 44.1kHz stereo mix"),
            ("separating_vocals", 40.0, f"[mock] separated vocals via {separation_mode}"),
            ("transcribing", 68.0, "[mock] faster-whisper VAD detected 4 clean dialogue lines"),
            ("diarizing", 88.0, "[mock] SpeechBrain ECAPA-TDNN clustered 2 speakers"),
        ]
        for st, pct, msg in stages:
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            await asyncio.sleep(0.02)
            await self._update_job(
                job_id, fields={"status": st, "progress": pct, "logs_tail": msg}
            )

        if cancel_event.is_set():
            raise asyncio.CancelledError()
        jdir = self._job_dir(job_id)
        seg_dir = jdir / "segments"
        await asyncio.to_thread(seg_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread((jdir / "vocals.wav").write_bytes, _make_tone_wav(320.0, 2.0))

        eff_lang = language if language != "auto" else "en"
        # Two distinct speaker voiceprint embeddings + 1 slightly noisy/overlapping clip
        emb_a1 = [0.95, 0.20, 0.10, 0.05, 0.02, 0.01, 0.0, 0.0]
        emb_a2 = [0.93, 0.24, 0.08, 0.06, 0.03, 0.01, 0.0, 0.0]
        emb_b1 = [0.10, 0.05, 0.94, 0.25, 0.08, 0.02, 0.0, 0.0]
        emb_mix = [0.68, 0.15, 0.68, 0.16, 0.05, 0.02, 0.0, 0.0]
        anchor_vec = emb_a1 if has_anchor else None

        mock_specs = [
            (
                "seg_000", "SPEAKER_00", 1.2, 6.8,
                "We cannot afford to wait until dawn; the whole city is watching.",
                94.5, 19.2, False, emb_a1, 290.0,
            ),
            (
                "seg_001", "SPEAKER_01", 7.4, 12.6,
                "Relax, we already rerouted the encrypted channel before they noticed.",
                91.0, 17.6, False, emb_b1, 440.0,
            ),
            (
                "seg_002", "SPEAKER_00", 13.5, 19.4,
                "Good. Keep the frequency clear and confirm once the archive is locked.",
                96.2, 21.4, False, emb_a2, 305.0,
            ),
            (
                "seg_003", "SPEAKER_00", 20.1, 23.4,
                "Wait—did you hear that sirens echo outside?",
                61.5, 3.2, True, emb_mix, 360.0,
            ),
        ]
        segments: list[dict[str, Any]] = []
        emb_map: dict[str, list[float]] = {}
        if anchor_vec is not None:
            emb_map["__anchor__"] = anchor_vec
        for sid, spk, s0, e0, txt, q, snr, ov, vec, freq in mock_specs:
            await asyncio.to_thread(
                (seg_dir / f"{sid}.wav").write_bytes, _make_tone_wav(freq, 1.2)
            )
            emb_map[sid] = vec
            sim = round(_cosine_sim(vec, anchor_vec), 4) if anchor_vec is not None else None
            segments.append(
                {
                    "id": sid,
                    "speaker_id": spk,
                    "start_sec": s0,
                    "end_sec": e0,
                    "duration_sec": round(e0 - s0, 2),
                    "text": txt,
                    "language": eff_lang,
                    "quality_score": q,
                    "snr_db": snr,
                    "suspected_overlap": ov,
                    "anchor_similarity": sim,
                }
            )
        speakers = _rebuild_speaker_summaries(segments)
        sep_eng = (
            "bs_roformer+dereverb" if (separation_mode == "studio" and dereverb)
            else "bs_roformer" if separation_mode == "studio"
            else "demucs_htdemucs" if separation_mode == "fast"
            else "ffmpeg_denoise"
        )
        await self._update_job(
            job_id,
            fields={
                "status": "succeeded",
                "progress": 100.0,
                "duration_sec": 24.0,
                "detected_language": eff_lang,
                "separation_engine": sep_eng,
                "embedding_engine": "speechbrain_ecapa_tdnn",
                "vocals_ready": 1,
                "speakers_json": json.dumps(speakers, ensure_ascii=False, separators=(",", ":")),
                "segments_json": json.dumps(segments, ensure_ascii=False, separators=(",", ":")),
                "embeddings_json": json.dumps(emb_map, separators=(",", ":")),
                "logs_tail": f"[mock] extracted {len(speakers)} speakers, {len(segments)} segments",
                "finished_at": self._now(),
            },
        )

    async def _run_real_gpu_job(
        self,
        *,
        job_id: str,
        runtime: s.RuntimeDTO,
        separation_mode: s.VoiceExtractSeparationMode,
        dereverb: bool,
        language: str,
        num_speakers: int,
        start_sec: float | None,
        end_sec: float | None,
        gdrive_relpath: str | None,
        local_media: tuple[str, bytes, str] | None,
        anchor_audio: tuple[str, bytes, str] | None,
        cancel_event: asyncio.Event,
    ) -> None:
        if runtime.tts_local_port is None:
            raise AppError(502, "runtime_port_missing", "Runtime TTS port is missing")

        # For uploaded/asset videos, strip video track on VPS first to shrink tunnel transfer
        upload_payload: tuple[str, bytes, str] | None = None
        remote_start = start_sec
        remote_end = end_sec
        if local_media is not None:
            await self._update_job(
                job_id,
                fields={
                    "status": "extracting_audio",
                    "progress": 6.0,
                    "logs_tail": "[extract] 正在 VPS 预抽取轻量化音轨并发送至 Colab GPU...",
                },
            )
            ext = Path(local_media[0]).suffix.lower()
            is_video = ext in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
            if is_video or start_sec is not None or end_sec is not None:
                flac_bytes, _dur = await self._preprocess_local_media_to_wav(
                    media=local_media,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    mono_24k_denoise=False,
                    compact_flac=True,
                )
                upload_payload = ("source_trimmed.flac", flac_bytes, "audio/flac")
                remote_start = None
                remote_end = None
            else:
                upload_payload = local_media

        extra = cast(dict[str, Any], getattr(self._app.state, "extra_deps", {}) or {})
        transport = self._tts_transport or cast(
            httpx.AsyncBaseTransport | None, extra.get("tts_transport")
        )
        client = TtsClient(port=runtime.tts_local_port, transport=transport, timeout_sec=600.0)
        remote_id: str | None = None
        try:
            with track_runtime_inflight_for_app(self._app, "tts", runtime.id):
                resp = await client.start_extract(
                    separation_mode=separation_mode,
                    dereverb=dereverb,
                    language=language,
                    num_speakers=num_speakers,
                    start_sec=remote_start,
                    end_sec=remote_end,
                    gdrive_relpath=gdrive_relpath,
                    media_file=upload_payload,
                    anchor_audio=anchor_audio,
                )
                remote_id = str(resp.get("job_id") or "")
                if not remote_id:
                    raise AppError(
                        502, "upstream_tts_error", "TTS worker did not return extract job_id"
                    )
                await self._update_job(
                    job_id,
                    fields={
                        "remote_job_id": remote_id,
                        "status": "extracting_audio",
                        "progress": 10.0,
                        "logs_tail": str(resp.get("logs_tail") or "[extract] 已提交至 Colab GPU"),
                    },
                )
                while True:
                    if cancel_event.is_set():
                        with contextlib.suppress(Exception):
                            await client.cancel_extract(remote_id)
                        raise asyncio.CancelledError()
                    await asyncio.sleep(2.0)
                    await touch_runtime_activity_for_app(self._app, runtime.id)
                    st = await client.get_extract_status(remote_id)
                    r_status = str(st.get("status") or "extracting_audio")
                    r_pct = float(st.get("progress") or 0.0)
                    r_logs = str(st.get("logs_tail") or "")
                    if r_status == "succeeded":
                        break
                    if r_status == "failed":
                        raise AppError(
                            502, "voice_extract_failed",
                            str(st.get("error_message") or "Colab GPU 音色采集失败"),
                        )
                    if r_status == "canceled":
                        raise asyncio.CancelledError()
                    mapped: s.VoiceExtractStatus = (
                        cast(s.VoiceExtractStatus, r_status)
                        if r_status in (
                            "queued", "extracting_audio", "separating_vocals",
                            "transcribing", "diarizing", "packaging",
                        )
                        else "separating_vocals"
                    )
                    await self._update_job(
                        job_id,
                        fields={
                            "status": mapped,
                            "progress": min(95.0, r_pct),
                            "logs_tail": r_logs,
                        },
                    )

                await self._update_job(
                    job_id,
                    fields={
                        "status": "packaging",
                        "progress": 96.0,
                        "logs_tail": "[extract] 正在从 Colab 拉取去背景干声与角色聚类结果...",
                    },
                )
                zip_bytes = await client.download_extract_result(remote_id)
        except asyncio.CancelledError:
            if remote_id:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(client.cancel_extract(remote_id))
            raise
        finally:
            await client.aclose()

        if cancel_event.is_set():
            raise asyncio.CancelledError()
        parsed = await asyncio.to_thread(self._unpack_result_zip, job_id, zip_bytes)
        segments_clean: list[dict[str, Any]] = []
        emb_map: dict[str, list[float]] = {}
        if isinstance(parsed.get("anchor_embedding"), list):
            emb_map["__anchor__"] = [float(x) for x in parsed["anchor_embedding"]]
        for seg in parsed.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            sid = str(seg.get("id") or "")
            if not sid:
                continue
            if isinstance(seg.get("embedding"), list):
                emb_map[sid] = [float(x) for x in seg["embedding"]]
            clean_seg = {k: v for k, v in seg.items() if k not in ("embedding", "audio_relpath")}
            segments_clean.append(clean_seg)
        speakers_out = _rebuild_speaker_summaries(segments_clean)

        await self._update_job(
            job_id,
            fields={
                "status": "succeeded",
                "progress": 100.0,
                "duration_sec": float(parsed.get("duration_sec") or 0.0),
                "detected_language": str(parsed.get("detected_language") or language),
                "separation_engine": str(parsed.get("separation_engine") or ""),
                "embedding_engine": str(parsed.get("embedding_engine") or ""),
                "has_anchor": int(bool(parsed.get("has_anchor"))),
                "vocals_ready": int((self._job_dir(job_id) / "vocals.wav").is_file()),
                "speakers_json": json.dumps(
                    speakers_out, ensure_ascii=False, separators=(",", ":")
                ),
                "segments_json": json.dumps(
                    segments_clean, ensure_ascii=False, separators=(",", ":")
                ),
                "embeddings_json": json.dumps(emb_map, separators=(",", ":")),
                "logs_tail": (
                    f"[extract] 完成：{len(speakers_out)} 位角色，{len(segments_clean)} 段干声"
                ),
                "finished_at": self._now(),
            },
        )

    def _unpack_result_zip(
        self,
        job_id: str,
        zip_bytes: bytes,
        *,
        max_total_bytes: int | None = None,
        max_file_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_total = max_total_bytes if max_total_bytes is not None else _MAX_EXTRACT_ZIP_BYTES
        eff_max_file = max_file_bytes if max_file_bytes is not None else _MAX_EXTRACT_FILE_BYTES
        jdir = self._job_dir(job_id)
        seg_dir = jdir / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        total_out = 0
        result_data: dict[str, Any] = {}
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_EXTRACT_ZIP_ENTRIES:
                    raise AppError(
                        413, "archive_too_large", "Extraction archive contains too many entries"
                    )
                for info in infos:
                    if info.is_dir():
                        continue
                    name = info.filename.replace("\\", "/")
                    if "\x00" in name or name.startswith("/") or ".." in Path(name).parts:
                        raise AppError(400, "unsafe_archive", "Unsafe path in extraction archive")
                    entry_cap = (
                        min(eff_max_file, _MAX_EXTRACT_JSON_BYTES)
                        if name == "result.json"
                        else eff_max_file
                    )
                    if info.file_size > entry_cap or (total_out + info.file_size) > eff_max_total:
                        raise AppError(
                            413, "archive_too_large", "Extraction archive exceeds limit"
                        )
                    target_path: Path | None = None
                    if name == "vocals.wav":
                        target_path = jdir / "vocals.wav"
                    elif name.startswith("segments/") and name.endswith(".wav"):
                        leaf = Path(name).name
                        if _SAFE_SEG_RE.fullmatch(Path(leaf).stem):
                            target_path = seg_dir / leaf

                    entry_bytes = 0
                    with zf.open(info, "r") as src:
                        if name == "result.json":
                            json_buf = bytearray()
                            while chunk := src.read(_ZIP_STREAM_CHUNK_BYTES):
                                clen = len(chunk)
                                entry_bytes += clen
                                total_out += clen
                                if entry_bytes > entry_cap or total_out > eff_max_total:
                                    raise AppError(
                                        413,
                                        "archive_too_large",
                                        "Extraction archive exceeds decompressed byte limit",
                                    )
                                json_buf.extend(chunk)
                            parsed = json.loads(json_buf.decode("utf-8"))
                            if isinstance(parsed, dict):
                                result_data = parsed
                        elif target_path is not None:
                            part_path = target_path.with_name(f"{target_path.name}.part")
                            try:
                                with part_path.open("wb") as dst:
                                    while chunk := src.read(_ZIP_STREAM_CHUNK_BYTES):
                                        clen = len(chunk)
                                        entry_bytes += clen
                                        total_out += clen
                                        if entry_bytes > entry_cap or total_out > eff_max_total:
                                            raise AppError(
                                                413,
                                                "archive_too_large",
                                                "Extraction archive exceeds decompressed limit",
                                            )
                                        dst.write(chunk)
                                part_path.replace(target_path)
                            except BaseException:
                                part_path.unlink(missing_ok=True)
                                raise
                        else:
                            while chunk := src.read(_ZIP_STREAM_CHUNK_BYTES):
                                clen = len(chunk)
                                entry_bytes += clen
                                total_out += clen
                                if entry_bytes > entry_cap or total_out > eff_max_total:
                                    raise AppError(
                                        413,
                                        "archive_too_large",
                                        "Extraction archive exceeds decompressed byte limit",
                                    )
        except (zipfile.BadZipFile, zlib.error) as exc:
            shutil.rmtree(jdir, ignore_errors=True)
            raise AppError(
                400, "invalid_archive", f"Corrupted or tampered extraction archive: {exc}"
            ) from exc
        except AppError:
            shutil.rmtree(jdir, ignore_errors=True)
            raise
        return result_data
