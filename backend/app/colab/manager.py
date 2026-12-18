"""RuntimeManager: app.state GPU lifecycle orchestration, fencing, reaping, and emergency stop."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import aiosqlite
import httpx

from app.adapters.comfy_client import ComfyClient
from app.adapters.llm_client import LlmClient
from app.adapters.model_resolver import ModelSourceResolver
from app.adapters.tts_client import TtsClient
from app.adapters.workflow_analyzer import analyze_comfy_workflow, parse_hf_resolve_url
from app.assets.store import StudioAssetStore
from app.auth.secrets_vault import inspect_rclone_gdrive_conf, load_runtime_secrets
from app.catalog.registry import (
    get_default_gpu_rate,
    get_effective_catalog,
    get_effective_gpu_profile,
    get_effective_gpu_variant_profile,
    load_gpu_rate_overrides,
    save_gpu_rate_override,
    serialize_model_spec,
    validate_hf_files,
    validate_launch_selection_with_db,
)
from app.colab.driver import (
    Clock,
    ColabDriver,
    DriverError,
    GpuMismatchError,
    KernelCellOutput,
    ProgressCallback,
    RemoteAccountInfo,
    RemoteOutputFileInfo,
    RemoteUsageInfo,
    RuntimeHandle,
    SystemClock,
    TunnelHandle,
    is_colab_auth_error,
    normalize_gpu_name_from_nvidia_smi,
    resolve_gpu_variant,
    validate_slug,
)
from app.colab.port_pool import PortPool
from app.colab.watchdog_guard import assert_colab_code_safe
from app.config import Settings
from app.db.database import Database
from app.errors import AppError, redact_secrets
from app.events import EventBus
from app.notebooks.store import (
    BUILTIN_NOTEBOOK_ID,
    NotebookStore,
    build_default_notebook_cells,
    normalize_sync_dirs,
    notebook_to_ipynb,
    validate_gdrive_folder,
)
from app.schemas import (
    ACTIVE_RUNTIME_STATUSES,
    DEFAULT_GDRIVE_SYNC_DIRS,
    AccountStatus,
    ComfyDownloadTaskDTO,
    ComfyModelSubdir,
    DriveMountStatus,
    DriveSyncMode,
    GDriveSyncDir,
    GpuRateKey,
    GpuType,
    HfWeightFileDTO,
    InstalledModelFileDTO,
    InstanceMode,
    KeepAlivePolicy,
    LaunchMode,
    ModelSpecDTO,
    NotebookCellDTO,
    NotebookCellExecutionDTO,
    NotebookCellOutputDTO,
    NotebookCellRunRequest,
    NotebookRunSelectedRequest,
    OrphanAdoptRequest,
    OrphanSessionDTO,
    ProvisionRetryMode,
    QuotaUsageDTO,
    RuntimeComfyModelsDTO,
    RuntimeDriveMountRequest,
    RuntimeDriveSyncResponseDTO,
    RuntimeDTO,
    RuntimeLaunchRequest,
    RuntimeLlmWarmupRequest,
    RuntimeLlmWarmupResponseDTO,
    RuntimeModelDownloadRequest,
    RuntimeModelDownloadResponseDTO,
    RuntimeModelsPatchRequest,
    RuntimeModelStageRequest,
    RuntimeModelStageResponseDTO,
    RuntimeNotebookStateDTO,
    RuntimeNotebookUpdateRequest,
    RuntimeOutputItemDTO,
    RuntimeOutputsResponseDTO,
    RuntimeProgressDTO,
    RuntimeSafeExecRequest,
    RuntimeSafeExecResponseDTO,
    RuntimeStartupStepDTO,
    RuntimeStatus,
    RuntimeTelemetryDTO,
    RuntimeVramUnloadRequest,
    RuntimeVramUnloadResponseDTO,
    StartupStepStatus,
    WorkflowAnalyzeResponseDTO,
)

logger = logging.getLogger("app.colab.manager")

_ACTIVE_PH = ",".join("?" for _ in ACTIVE_RUNTIME_STATUSES)
_RESPAWN_WINDOW_SEC = 86400.0


@dataclass(slots=True)
class _ProvisionProgress:
    attempt: int = 1
    max_retries: int = 10
    retry_mode: ProvisionRetryMode = "fixed_count"
    interval_sec: int = 15
    next_retry_at: str | None = None
    last_error: str | None = None


def _format_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_iso(raw: str) -> datetime:
    norm = raw.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    parsed = datetime.fromisoformat(norm)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _generate_runtime_id(clock: Clock) -> str:
    return f"rt_{int(clock.now().timestamp() * 1000):012x}_{secrets.token_hex(8)}"


def _parse_models_json(raw: Any) -> list[str]:
    try:
        parsed = json.loads(str(raw))
        return [str(m) for m in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _parse_cells_json(raw: Any) -> list[NotebookCellDTO]:
    try:
        parsed = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    out: list[NotebookCellDTO] = []
    for item in parsed:
        if isinstance(item, dict):
            with contextlib.suppress(Exception):
                out.append(NotebookCellDTO.model_validate(item))
    return out


def _parse_sync_dirs_json(raw: Any) -> list[GDriveSyncDir]:
    try:
        parsed = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return list(DEFAULT_GDRIVE_SYNC_DIRS)
    return normalize_sync_dirs(parsed if isinstance(parsed, list) else None)


def _safe_unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _kernel_output_to_dto(out: KernelCellOutput) -> NotebookCellOutputDTO:
    otype = (
        cast(Literal["stream", "execute_result", "display_data", "error"], out.output_type)
        if out.output_type in {"stream", "execute_result", "display_data", "error"}
        else "stream"
    )
    image_data_url = (
        f"data:{out.mime_type};base64,{out.data}"
        if (out.mime_type and out.data and out.mime_type.startswith("image/"))
        else None
    )
    return NotebookCellOutputDTO(
        output_type=otype,
        name=out.stream,
        text=out.text,
        image_data_url=image_data_url,
        ename=out.ename,
        evalue=out.evalue,
        traceback=list(out.traceback),
    )


_TIER1_MAX_RECONNECT_ATTEMPTS = 3
_MAX_BOOTSTRAP_SESSION_LOSS_RETRIES = 2


def _is_remote_session_lost_text(text: str) -> bool:
    low = text.lower()
    return any(
        marker in low
        for marker in (
            "不存在或已过期",
            "connection was lost",
            "kernel dead",
            "kernel restarting",
            "无法加载 colab 会话状态",
            "远端 colab 会话连接中断",
            "remote_session_lost",
        )
    )


def _is_remote_session_lost_error(exc: BaseException) -> bool:
    if isinstance(exc, DriverError) and exc.code in {
        "orphan_not_found",
        "session_not_found",
        "remote_session_lost",
    }:
        return True
    msg = exc.message if isinstance(exc, DriverError) else str(exc)
    return _is_remote_session_lost_text(msg)


def _is_default_gdrive_link_cell(cell: NotebookCellDTO) -> bool:
    return (
        cell.kind == "gdrive_mount"
        and "/content/bootstrap_gpu.py" in cell.code
        and "'gdrive-link'" in cell.code
    )


def _is_ssh_already_active_429(err_text: str) -> bool:
    low = err_text.lower()
    return "already-active ssh" in low or ("429" in low and "ssh" in low)


def _resolve_instance_mode(raw: str, model_count: int) -> InstanceMode:
    if raw in ("single", "multi", "standalone_comfy"):
        return cast(InstanceMode, raw)
    return "multi" if model_count > 1 else "single"


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_non_public_ip(ip_obj.ipv4_mapped)
    return False


def _err(
    status: int,
    code: str,
    msg: str,
    *,
    param: str | None = None,
    etype: str = "invalid_request_error",
) -> AppError:
    return AppError(status_code=status, code=code, message=msg, param=param, error_type=etype)


async def _fetch_one(
    conn: aiosqlite.Connection, sql: str, params: Sequence[Any] = ()
) -> aiosqlite.Row | None:
    cur = await conn.execute(sql, params)
    row = await cur.fetchone()
    await cur.close()
    return row


async def _fetch_all(
    conn: aiosqlite.Connection, sql: str, params: Sequence[Any] = ()
) -> list[aiosqlite.Row]:
    cur = await conn.execute(sql, params)
    rows = list(await cur.fetchall())
    await cur.close()
    return rows


class RuntimeManager:
    """Instance-scoped manager owning Colab GPU lifecycle, fencing, reaping, and emergency stop."""

    _HF_REPO_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
    _ALL_COMFY_SUBDIRS: tuple[ComfyModelSubdir, ...] = (
        "checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
        "controlnet", "upscale_models", "audio_encoders", "clip_vision",
        "ultralytics/bbox", "ultralytics/segm", "sams", "background_removal",
    )

    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        event_bus: EventBus,
        driver: ColabDriver,
        clock: Clock | None = None,
        cancel_jobs_callback: Callable[[], Awaitable[int]] | None = None,
        reaper_interval_sec: float = 15.0,
        orphan_scan_interval_sec: float = 60.0,
        telemetry_interval_sec: float = 5.0,
        inline_lifecycle: bool | None = None,
        comfy_http_transport: httpx.AsyncBaseTransport | None = None,
        model_resolver_transport: httpx.AsyncBaseTransport | None = None,
        session_secret: str | None = None,
        provision_retry_sleep_scale: float = 1.0,
        asset_store_getter: Callable[[], StudioAssetStore | None] | None = None,
        notebook_store_getter: Callable[[], NotebookStore | None] | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._event_bus = event_bus
        self._driver = driver
        self._clock: Clock = clock or SystemClock()
        self._session_secret = (
            session_secret if session_secret is not None else settings.session_secret
        )
        self._port_pool = PortPool(
            db, port_start=settings.tunnel_port_start, port_end=settings.tunnel_port_end
        )
        self._cancel_jobs_callback = cancel_jobs_callback
        self._reaper_interval_sec = reaper_interval_sec
        self._orphan_scan_interval_sec = orphan_scan_interval_sec
        self._telemetry_interval_sec = telemetry_interval_sec
        self._comfy_http_transport = comfy_http_transport
        self._asset_store_getter = asset_store_getter
        self._notebook_store_getter = notebook_store_getter
        self._fallback_notebook_store = NotebookStore(db, clock=lambda: self._clock.now())
        self._model_resolver = ModelSourceResolver(
            enable_online_lookup=(
                settings.driver_mode == "real" or model_resolver_transport is not None
            ),
            http_transport=model_resolver_transport,
        )
        self._inline_lifecycle: bool = (
            inline_lifecycle if inline_lifecycle is not None else settings.driver_mode == "mock"
        )
        self._provision_retry_sleep_scale = max(0.0, float(provision_retry_sleep_scale))
        self._handles: dict[str, RuntimeHandle] = {}
        self._tunnels: dict[str, TunnelHandle] = {}
        self._tunnel_locks: dict[str, asyncio.Lock] = {}
        self._tunnel_state_path: Path = settings.data_dir / "tunnel_pids.json"
        self._proc_root: Path = Path("/proc")
        self._lifecycle_tasks: dict[str, asyncio.Task[None]] = {}
        self._provision_progress: dict[str, _ProvisionProgress] = {}
        self._startup_progress: dict[str, RuntimeProgressDTO] = {}
        self._startup_progress_last_pub_mono: dict[str, float] = {}
        self._last_orphans: list[OrphanSessionDTO] = []
        self._telemetry_cache: dict[str, RuntimeTelemetryDTO] = {}
        self._last_rate_calibration_mono: dict[str, float] = {}
        self._calibrated_runtime_ids: set[str] = set()
        self._mock_comfy_files: dict[str, dict[str, list[InstalledModelFileDTO]]] = {}
        self._mock_downloads: dict[str, list[ComfyDownloadTaskDTO]] = {}
        self._kernel_locks: dict[str, asyncio.Lock] = {}
        self._output_sync_locks: dict[str, asyncio.Lock] = {}
        self._staged_runtimes: set[str] = set()
        self._drive_mount_tasks: dict[str, asyncio.Task[None]] = {}
        self._drive_auth_urls: dict[str, str] = {}
        self._drive_errors: dict[str, str] = {}
        self._drive_auth_events: dict[str, threading.Event] = {}
        self._drive_abort_events: dict[str, threading.Event] = {}
        self._synced_output_keys: dict[str, set[tuple[str, int, int]]] = {}
        self._synced_gdrive_prefixes: dict[str, set[str]] = {}
        self._synced_output_items: dict[str, list[RuntimeOutputItemDTO]] = {}
        self._quota_warned_runtimes: set[str] = set()
        self._tier1_reconnect_failures: dict[str, int] = {}
        self._tier1_reconnect_not_before: dict[str, datetime] = {}
        self._inflight_counts: dict[tuple[str, str], int] = {}
        self._last_activity_at_mem: dict[str, datetime] = {}
        self._activity_touch_tasks: set[asyncio.Task[None]] = set()
        self._cached_account_email: str | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._orphan_task: asyncio.Task[None] | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._account_probe_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def driver(self) -> ColabDriver:
        return self._driver

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def port_pool(self) -> PortPool:
        return self._port_pool

    def _get_tunnel_lock(self, runtime_id: str) -> asyncio.Lock:
        return self._tunnel_locks.setdefault(runtime_id, asyncio.Lock())

    def _read_persisted_tunnels_sync(self) -> dict[str, dict[str, Any]]:
        if not self._tunnel_state_path.is_file():
            return {}
        try:
            raw = json.loads(self._tunnel_state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}

    def _write_persisted_tunnels_sync(self, records: dict[str, dict[str, Any]]) -> None:
        with contextlib.suppress(OSError):
            self._tunnel_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._tunnel_state_path.with_suffix(".json.tmp")
            payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
            tmp_path.write_text(payload, encoding="utf-8")
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self._tunnel_state_path)

    def _persist_tunnel_handle(
        self, runtime_id: str, tunnel: TunnelHandle, *, session_name: str = ""
    ) -> None:
        if session_name and not tunnel.session_name:
            tunnel.session_name = session_name
        self._tunnels[runtime_id] = tunnel
        records = self._read_persisted_tunnels_sync()
        records[runtime_id] = {
            "endpoint_id": tunnel.endpoint_id,
            "session_name": tunnel.session_name or session_name,
            "pid": tunnel.pid,
            "pgid": tunnel.pgid,
            "comfy_local_port": tunnel.comfy_local_port,
            "tts_local_port": tunnel.tts_local_port,
            "llm_local_port": tunnel.llm_local_port,
            "argv": list(tunnel.argv),
        }
        self._write_persisted_tunnels_sync(records)

    def _unpersist_tunnel_handle(self, runtime_id: str) -> TunnelHandle | None:
        tun = self._tunnels.pop(runtime_id, None)
        records = self._read_persisted_tunnels_sync()
        if runtime_id in records:
            records.pop(runtime_id, None)
            self._write_persisted_tunnels_sync(records)
        return tun

    def _verify_persisted_record_alive(self, entry: dict[str, Any]) -> bool:
        ep = str(entry.get("endpoint_id") or "")
        sess = str(entry.get("session_name") or ep)
        pid_raw = entry.get("pid")
        verify_fn = getattr(self._driver, "verify_persisted_tunnel_pid", None)
        if callable(verify_fn):
            if not isinstance(pid_raw, int) or pid_raw <= 0 or not sess:
                return False
            return bool(
                verify_fn(pid=pid_raw, session_name=sess, proc_root=self._proc_root)
            )
        active_map = getattr(self._driver, "active_tunnels", None)
        if isinstance(active_map, dict):
            return ep in active_map
        return False

    @staticmethod
    def _record_to_tunnel_handle(entry: dict[str, Any]) -> TunnelHandle:
        raw_argv = entry.get("argv")
        argv = [str(x) for x in raw_argv] if isinstance(raw_argv, list) else []
        pid_raw = entry.get("pid")
        pgid_raw = entry.get("pgid")
        c_raw = entry.get("comfy_local_port")
        t_raw = entry.get("tts_local_port")
        l_raw = entry.get("llm_local_port")
        return TunnelHandle(
            endpoint_id=str(entry.get("endpoint_id") or ""),
            comfy_local_port=int(c_raw) if isinstance(c_raw, int) else None,
            tts_local_port=int(t_raw) if isinstance(t_raw, int) else None,
            llm_local_port=int(l_raw) if isinstance(l_raw, int) else None,
            pid=int(pid_raw) if isinstance(pid_raw, int) else None,
            pgid=int(pgid_raw) if isinstance(pgid_raw, int) else None,
            argv=argv,
            process=None,
            session_name=str(entry.get("session_name") or ""),
        )

    def _try_adopt_runtime_tunnel(
        self,
        runtime_id: str,
        handle: RuntimeHandle,
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None,
    ) -> TunnelHandle | None:
        existing = self._tunnels.get(runtime_id)
        if existing is not None:
            return existing
        records = self._read_persisted_tunnels_sync()
        entry = records.get(runtime_id)
        if entry is not None:
            if self._verify_persisted_record_alive(entry):
                tun = self._record_to_tunnel_handle(entry)
                if (
                    tun.endpoint_id == handle.endpoint_id
                    and tun.comfy_local_port == comfy_local_port
                    and tun.tts_local_port == tts_local_port
                    and tun.llm_local_port == llm_local_port
                ):
                    self._tunnels[runtime_id] = tun
                    return tun
            records.pop(runtime_id, None)
            self._write_persisted_tunnels_sync(records)

        find_fn = getattr(self._driver, "find_orphan_ssh_tunnel", None)
        if callable(find_fn):
            found = find_fn(
                endpoint_id=handle.endpoint_id,
                session_name=handle.session_name or handle.endpoint_id,
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
                proc_root=self._proc_root,
            )
            if isinstance(found, TunnelHandle):
                self._persist_tunnel_handle(
                    runtime_id, found, session_name=handle.session_name
                )
                return found
        return None

    async def _reconcile_persisted_tunnels(self) -> None:
        records = self._read_persisted_tunnels_sync()
        if not records:
            return
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT id, status, endpoint_id, comfy_local_port, tts_local_port, "
                "llm_local_port FROM runtimes WHERE status = 'ready'",
            )
        ready_by_id = {str(r["id"]): r for r in rows}
        kept: dict[str, dict[str, Any]] = {}
        for rid, entry in list(records.items()):
            if not self._verify_persisted_record_alive(entry):
                continue
            tun = self._record_to_tunnel_handle(entry)
            row = ready_by_id.get(rid)
            if row is not None:
                cols = frozenset(row.keys())
                c_p = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
                t_p = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None
                l_p = (
                    int(row["llm_local_port"])
                    if "llm_local_port" in cols and row["llm_local_port"] is not None
                    else None
                )
                if (
                    str(row["endpoint_id"] or "") == tun.endpoint_id
                    and tun.comfy_local_port == c_p
                    and tun.tts_local_port == t_p
                    and tun.llm_local_port == l_p
                ):
                    self._tunnels[rid] = tun
                    kept[rid] = entry
                    continue
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tun)
        self._write_persisted_tunnels_sync(kept)

    async def _load_runtime_row_optional(self, runtime_id: str) -> aiosqlite.Row | None:
        async with self._db.connection() as conn:
            return await _fetch_one(
                conn, "SELECT * FROM runtimes WHERE id = ? LIMIT 1", (runtime_id,)
            )

    def _get_asset_store(self) -> StudioAssetStore | None:
        return self._asset_store_getter() if self._asset_store_getter is not None else None

    def _get_notebook_store(self) -> NotebookStore:
        if self._notebook_store_getter is not None:
            store = self._notebook_store_getter()
            if store is not None:
                return store
        return self._fallback_notebook_store

    def _abort_drive_mount(self, runtime_id: str) -> None:
        if (abort_ev := self._drive_abort_events.get(runtime_id)) is not None:
            abort_ev.set()
        if (conf_ev := self._drive_auth_events.get(runtime_id)) is not None:
            conf_ev.set()
        if (dt := self._drive_mount_tasks.pop(runtime_id, None)) is not None and not dt.done():
            dt.cancel()

    def _clear_runtime_caches(self, runtime_id: str) -> None:
        self._telemetry_cache.pop(runtime_id, None)
        self._last_rate_calibration_mono.pop(runtime_id, None)
        self._calibrated_runtime_ids.discard(runtime_id)
        self._provision_progress.pop(runtime_id, None)
        self._startup_progress.pop(runtime_id, None)
        self._startup_progress_last_pub_mono.pop(runtime_id, None)
        self._mock_comfy_files.pop(runtime_id, None)
        self._mock_downloads.pop(runtime_id, None)
        self._staged_runtimes.discard(runtime_id)
        self._drive_auth_urls.pop(runtime_id, None)
        self._drive_errors.pop(runtime_id, None)
        self._abort_drive_mount(runtime_id)
        self._drive_auth_events.pop(runtime_id, None)
        self._drive_abort_events.pop(runtime_id, None)
        for lk_key in [k for k in self._kernel_locks if k == runtime_id or k.startswith(f"{runtime_id}:")]:  # noqa: E501
            self._kernel_locks.pop(lk_key, None)
        self._output_sync_locks.pop(runtime_id, None)
        self._synced_output_keys.pop(runtime_id, None)
        self._synced_gdrive_prefixes.pop(runtime_id, None)
        self._synced_output_items.pop(runtime_id, None)
        self._quota_warned_runtimes.discard(runtime_id)
        self._tier1_reconnect_failures.pop(runtime_id, None)
        self._tier1_reconnect_not_before.pop(runtime_id, None)
        for key in [k for k in self._inflight_counts if k[1] == runtime_id]:
            self._inflight_counts.pop(key, None)
        self._last_activity_at_mem.pop(runtime_id, None)

    async def _recover_interrupted_startup_runtimes(self) -> list[str]:
        """Reconcile orphaned provisioning/bootstrapping rows left behind after service restart.

        Safety invariants:
        - Never stops or unassigns any remote Colab endpoint (bootstrapping endpoints are surfaced
          to orphan adoption instead of destroyed).
        - Preserves pending Tier-2 auto_respawn retries (status='provisioning',
          keep_alive_policy='auto_respawn', consecutive_failures > 0) for check_and_heal_runtimes.
        - Releases local port allocations and GPU slots immediately via generation fencing.
        """
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT id, status, generation, endpoint_id, keep_alive_policy, "
                "consecutive_failures, respawn_count, max_daily_respawns FROM runtimes "
                "WHERE status IN ('provisioning', 'bootstrapping')",
            )
        recovered: list[str] = []
        for row in rows:
            rid = str(row["id"])
            if (t := self._lifecycle_tasks.get(rid)) is not None and not t.done():
                continue
            cols = frozenset(row.keys())
            status = str(row["status"])
            gen = int(row["generation"])
            ep = str(row["endpoint_id"]) if row["endpoint_id"] else None
            keep_alive = str(row["keep_alive_policy"] or "idle_reap")
            failures = (
                int(row["consecutive_failures"])
                if "consecutive_failures" in cols and row["consecutive_failures"] is not None
                else 0
            )
            respawns = (
                int(row["respawn_count"])
                if "respawn_count" in cols and row["respawn_count"] is not None
                else 0
            )
            max_respawns = (
                int(row["max_daily_respawns"])
                if "max_daily_respawns" in cols and row["max_daily_respawns"] is not None
                else 3
            )
            if keep_alive == "auto_respawn" and max_respawns > 0 and respawns <= max_respawns:
                if status == "provisioning" and (failures > 0 or respawns < max_respawns):
                    continue
                if status == "bootstrapping" and (failures > 0 or respawns < max_respawns):
                    await self.apply_status_update(
                        rid,
                        expected_generation=gen,
                        new_status="provisioning",
                        error_message="控制面服务重启导致重拉启动中断，等待自动恢复",
                        bump_generation=True,
                    )
                    self._clear_runtime_caches(rid)
                    recovered.append(rid)
                    continue
            if ep:
                err_msg = (
                    f"控制面服务重启导致初始化中断（远端 Colab 会话 {ep} 未被销毁，"
                    "请在「系统与权限 → 孤儿会话」中接管或释放）。"
                )
            elif status == "provisioning":
                err_msg = "控制面服务重启导致 GPU 分配任务中断，请点击「重试启动」重新分配。"
            else:
                err_msg = "控制面服务重启导致实例启动任务中断，请点击「重试启动」。"
            updated = await self.apply_status_update(
                rid,
                expected_generation=gen,
                new_status="error",
                error_message=err_msg,
                clear_ports=True,
                set_stopped_at=True,
                bump_generation=True,
            )
            if not updated:
                continue
            self._clear_runtime_caches(rid)
            recovered.append(rid)
            logger.warning(
                "Recovered interrupted %s runtime %s after service restart (endpoint=%s)",
                status,
                rid,
                ep or "-",
            )
            await self._event_bus.publish(
                "runtime.error",
                {
                    "runtime_id": rid,
                    "code": "service_restarted_interrupted",
                    "previous_status": status,
                    "endpoint_id": ep,
                    "message": err_msg,
                },
                runtime_id=rid,
            )
        return recovered

    async def start(self) -> None:
        self._closed = False
        with contextlib.suppress(Exception):
            await self._recover_interrupted_startup_runtimes()
        with contextlib.suppress(Exception):
            await self._reconcile_persisted_tunnels()
        with contextlib.suppress(Exception):
            await self.scan_orphans(reap=False)
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._reaper_loop(), name="cms-runtime-reaper")
        if self._orphan_task is None or self._orphan_task.done():
            self._orphan_task = asyncio.create_task(
                self._orphan_scan_loop(), name="cms-orphan-scanner"
            )
        if self._telemetry_task is None or self._telemetry_task.done():
            self._telemetry_task = asyncio.create_task(
                self._telemetry_loop(), name="cms-runtime-telemetry"
            )
        if (
            self._settings.driver_mode == "real"
            and not self._inline_lifecycle
            and (self._account_probe_task is None or self._account_probe_task.done())
        ):
            self._account_probe_task = asyncio.create_task(
                self._probe_account_info_once(), name="cms-account-probe"
            )

    async def _probe_account_info_once(self) -> None:
        try:
            info = await self._driver.get_account_info()
            if info.email:
                self._cached_account_email = info.email
        except Exception as exc:
            logger.debug("Initial Colab account probe skipped: %s", redact_secrets(str(exc)))

    async def shutdown(self) -> None:
        self._closed = True
        for rid in list(self._drive_mount_tasks):
            self._abort_drive_mount(rid)
        for ev in list(self._drive_abort_events.values()):
            ev.set()
        for ev in list(self._drive_auth_events.values()):
            ev.set()
        for task in (
            self._reaper_task, self._orphan_task, self._telemetry_task,
            self._account_probe_task, *self._drive_mount_tasks.values(),
        ):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._reaper_task = self._orphan_task = self._telemetry_task = None
        self._account_probe_task = None
        self._drive_mount_tasks.clear()
        for task in list(self._lifecycle_tasks.values()):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._lifecycle_tasks.clear()
        for task in list(self._activity_touch_tasks):
            if not task.done():
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(task, timeout=1.0)
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._activity_touch_tasks.clear()
        for rid, tunnel in list(self._tunnels.items()):
            self._unpersist_tunnel_handle(rid)
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tunnel)
        self._tunnels.clear()

    async def _reaper_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._reaper_interval_sec)
            if self._closed:
                break
            try:
                await self.reap_expired_runtimes()
            except Exception as exc:
                logger.warning("Reaper sweep error: %s", redact_secrets(str(exc)))
            try:
                await self.check_and_heal_runtimes()
            except Exception as exc:
                logger.warning("Runtime health-heal sweep error: %s", redact_secrets(str(exc)))

    async def _orphan_scan_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._orphan_scan_interval_sec)
            if self._closed:
                break
            try:
                await self.scan_orphans(reap=False)
            except Exception as exc:
                logger.warning("Periodic orphan scan error: %s", redact_secrets(str(exc)))

    async def _telemetry_loop(self) -> None:
        first_tick = True
        while not self._closed:
            await asyncio.sleep(0.25 if first_tick else self._telemetry_interval_sec)
            was_first = first_tick
            first_tick = False
            if self._closed:
                break
            try:
                await self.refresh_telemetry_once()
            except Exception as exc:
                logger.debug("Telemetry poll tick failed: %s", redact_secrets(str(exc)))
            if not was_first:
                try:
                    await self.sync_runtime_outputs_once()
                except Exception as exc:
                    logger.debug("Runtime output sync tick failed: %s", redact_secrets(str(exc)))

    def _build_mock_telemetry(
        self, *, runtime_id: str, vram_used_gb: float, vram_total_gb: float, high_mem: bool
    ) -> RuntimeTelemetryDTO:
        seed = sum(ord(ch) for ch in runtime_id) % 23
        ram_total, disk_total = (51.0 if high_mem else 25.5), 112.6
        disk_used = round(34.0 + (seed % 11) * 1.4, 2)
        real_vram = round(
            min(vram_total_gb, max(1.4, vram_used_gb * 0.62 if vram_used_gb > 0 else 2.1)), 2
        )
        return RuntimeTelemetryDTO(
            gpu_util_pct=round(12.0 + (seed % 19), 1),
            vram_used_gb=real_vram, vram_total_gb=round(vram_total_gb, 2),
            gpu_temp_c=float(46 + (seed % 12)),
            gpu_power_w=round(38.0 + (seed % 17) * 2.1, 1),
            gpu_power_limit_w=72.0 if vram_total_gb <= 24.0 else 300.0,
            ram_used_gb=round(min(ram_total * 0.75, 5.4 + (seed % 7) * 0.45), 2),
            ram_total_gb=ram_total, cpu_util_pct=round(9.5 + (seed % 15), 1),
            cpu_cores=12 if high_mem else 8,
            disk_used_gb=disk_used, disk_total_gb=disk_total,
            disk_free_gb=round(max(0.0, disk_total - disk_used), 2),
            models_disk_gb=round(max(2.5, real_vram * 1.15), 2),
            queue_running=0, queue_pending=0, source="mock",
            collected_at=_format_iso(self._clock.now()),
        )

    @staticmethod
    def parse_comfy_system_stats(
        payload: dict[str, Any], *, collected_at: str
    ) -> RuntimeTelemetryDTO | None:
        if not isinstance(payload, dict):
            return None
        gib = 1024.0 ** 3
        v_used = v_total = r_used = r_total = None
        devices = payload.get("devices")
        if isinstance(devices, list) and devices and isinstance(devices[0], dict):
            vt, vf = devices[0].get("vram_total"), devices[0].get("vram_free")
            if isinstance(vt, (int, float)) and vt > 0:
                v_total = round(float(vt) / gib, 2)
                if isinstance(vf, (int, float)):
                    v_used = round(max(0.0, float(vt) - float(vf)) / gib, 2)
        sys_info = payload.get("system")
        if isinstance(sys_info, dict):
            rt, rf = sys_info.get("ram_total"), sys_info.get("ram_free")
            if isinstance(rt, (int, float)) and rt > 0:
                r_total = round(float(rt) / gib, 2)
                if isinstance(rf, (int, float)):
                    r_used = round(max(0.0, float(rt) - float(rf)) / gib, 2)
        if v_total is None and r_total is None:
            return None
        return RuntimeTelemetryDTO(
            vram_used_gb=v_used,
            vram_total_gb=v_total,
            ram_used_gb=r_used,
            ram_total_gb=r_total,
            source="comfy_system_stats",
            collected_at=collected_at,
        )

    async def _probe_comfy_telemetry(self, port: int) -> RuntimeTelemetryDTO | None:
        now_iso = _format_iso(self._clock.now())
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(
            transport=self._comfy_http_transport, timeout=1.5, follow_redirects=False
        ) as client:
            with contextlib.suppress(Exception):
                resp = await client.get(f"{base}/cms_internal/telemetry")
                if resp.status_code == 200 and isinstance((data := resp.json()), dict):
                    merged = {
                        **data,
                        "source": "bridge",
                        "collected_at": data.get("collected_at") or now_iso,
                    }
                    return RuntimeTelemetryDTO.model_validate(merged)
            with contextlib.suppress(Exception):
                resp = await client.get(f"{base}/system_stats")
                if resp.status_code == 200 and isinstance((data := resp.json()), dict):
                    return self.parse_comfy_system_stats(data, collected_at=now_iso)
        return None

    async def _probe_worker_telemetry(
        self, port: int, *, source: Literal["llm_worker", "tts_worker"]
    ) -> RuntimeTelemetryDTO | None:
        now_iso = _format_iso(self._clock.now())
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(
            transport=self._comfy_http_transport, timeout=1.5, follow_redirects=False
        ) as client:
            with contextlib.suppress(Exception):
                resp = await client.get(f"{base}/cms_internal/telemetry")
                if resp.status_code == 200 and isinstance((data := resp.json()), dict):
                    merged = {
                        **data,
                        "source": source,
                        "collected_at": data.get("collected_at") or now_iso,
                    }
                    return RuntimeTelemetryDTO.model_validate(merged)
        return None

    async def _reconcile_runtime_variant_from_vram(
        self,
        *,
        runtime_id: str,
        gpu_type: GpuType,
        current_variant: str | None,
        gpu_model_name: str,
        generation: int,
        observed_vram_gb: float,
    ) -> None:
        if gpu_type != "A100" or observed_vram_gb <= 0:
            return
        detected = resolve_gpu_variant(
            gpu_type, vram_total_gb=observed_vram_gb, gpu_model_name=gpu_model_name
        )
        if detected not in {"A100-40GB", "A100-80GB"} or detected == current_variant:
            return
        variant_key, eff_cu, _eff_vram = await get_effective_gpu_variant_profile(
            self._db, gpu_type, gpu_variant=detected
        )
        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            if runtime_id in self._calibrated_runtime_ids:
                await conn.execute(
                    "UPDATE runtimes SET gpu_variant = ?, vram_total_gb = ?, updated_at = ? "
                    "WHERE id = ? AND generation = ?",
                    (variant_key, round(observed_vram_gb, 2), now_iso, runtime_id, generation),
                )
            else:
                await conn.execute(
                    "UPDATE runtimes SET gpu_variant = ?, vram_total_gb = ?, cu_per_hour = ?, "
                    "updated_at = ? WHERE id = ? AND generation = ?",
                    (
                        variant_key,
                        round(observed_vram_gb, 2),
                        eff_cu,
                        now_iso,
                        runtime_id,
                        generation,
                    ),
                )

    async def refresh_telemetry_once(self) -> None:
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT id, gpu_type, gpu_variant, gpu_model_name, generation, "
                "comfy_local_port, llm_local_port, tts_local_port, "
                "vram_used_gb, vram_total_gb, high_mem "
                "FROM runtimes WHERE status = 'ready'",
            )
        active_ids: set[str] = set()
        for row in rows:
            rid = str(row["id"])
            active_ids.add(rid)
            if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
                self._telemetry_cache[rid] = self._build_mock_telemetry(
                    runtime_id=rid,
                    vram_used_gb=float(row["vram_used_gb"] or 0.0),
                    vram_total_gb=float(row["vram_total_gb"] or 0.0),
                    high_mem=bool(row["high_mem"]),
                )
            else:
                telem: RuntimeTelemetryDTO | None = None
                if row["comfy_local_port"] is not None:
                    telem = await self._probe_comfy_telemetry(int(row["comfy_local_port"]))
                if telem is None and row["llm_local_port"] is not None:
                    telem = await self._probe_worker_telemetry(
                        int(row["llm_local_port"]), source="llm_worker"
                    )
                if telem is None and row["tts_local_port"] is not None:
                    telem = await self._probe_worker_telemetry(
                        int(row["tts_local_port"]), source="tts_worker"
                    )
                if telem is not None:
                    self._telemetry_cache[rid] = telem
                    obs_vram = float(telem.vram_total_gb or 0.0)
                    if obs_vram > 0:
                        with contextlib.suppress(Exception):
                            await self._reconcile_runtime_variant_from_vram(
                                runtime_id=rid,
                                gpu_type=cast(GpuType, str(row["gpu_type"])),
                                current_variant=(
                                    str(row["gpu_variant"]) if row["gpu_variant"] else None
                                ),
                                gpu_model_name=str(row["gpu_model_name"] or ""),
                                generation=int(row["generation"]),
                                observed_vram_gb=obs_vram,
                            )
        for stale in [k for k in self._telemetry_cache if k not in active_ids]:
            self._telemetry_cache.pop(stale, None)

    async def _load_effective_limits_in_tx(
        self, conn: aiosqlite.Connection
    ) -> tuple[int, int, int]:
        limits = {
            "max_concurrent_gpus": self._settings.max_concurrent_gpus,
            "default_idle_timeout_sec": self._settings.default_idle_timeout_sec,
            "hard_session_ceiling_sec": self._settings.hard_session_ceiling_sec,
        }
        rows = await _fetch_all(
            conn,
            "SELECT key, value_json FROM settings_kv WHERE key IN "
            "('max_concurrent_gpus','default_idle_timeout_sec','hard_session_ceiling_sec')",
        )
        for row in rows:
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(str(row["value_json"]))
                if isinstance(parsed, int) and not isinstance(parsed, bool):
                    limits[str(row["key"])] = parsed
        return (
            limits["max_concurrent_gpus"],
            limits["default_idle_timeout_sec"],
            limits["hard_session_ceiling_sec"],
        )

    async def _load_effective_provision_defaults_in_tx(
        self, conn: aiosqlite.Connection
    ) -> tuple[ProvisionRetryMode, int, int]:
        mode: ProvisionRetryMode = self._settings.default_provision_retry_mode
        max_retries = int(self._settings.default_provision_max_retries)
        interval_sec = int(self._settings.default_provision_retry_interval_sec)
        rows = await _fetch_all(
            conn,
            "SELECT key, value_json FROM settings_kv WHERE key IN "
            "('default_provision_retry_mode','default_provision_max_retries',"
            "'default_provision_retry_interval_sec')",
        )
        for row in rows:
            with contextlib.suppress(json.JSONDecodeError):
                key = str(row["key"])
                parsed = json.loads(str(row["value_json"]))
                if key == "default_provision_retry_mode" and parsed in (
                    "fixed_count",
                    "until_success",
                ):
                    mode = cast(ProvisionRetryMode, parsed)
                elif (
                    key == "default_provision_max_retries"
                    and isinstance(parsed, int)
                    and not isinstance(parsed, bool)
                ):
                    max_retries = max(0, min(500, parsed))
                elif (
                    key == "default_provision_retry_interval_sec"
                    and isinstance(parsed, int)
                    and not isinstance(parsed, bool)
                ):
                    interval_sec = max(5, min(120, parsed))
        return (mode, max_retries, interval_sec)

    def _row_to_dto(self, row: aiosqlite.Row) -> RuntimeDTO:
        rid = str(row["id"])
        status = cast(RuntimeStatus, str(row["status"]))
        models = _parse_models_json(row["models_json"])
        cols = frozenset(row.keys())
        ka_raw = row["keep_alive_policy"] if "keep_alive_policy" in cols else None
        keep_alive = cast(KeepAlivePolicy, str(ka_raw or "idle_reap"))
        raw_mode = str(row["instance_mode"]) if "instance_mode" in cols else ""
        mode = _resolve_instance_mode(raw_mode, len(models))
        idle_sec = int(row["idle_timeout_sec"])
        last_act = str(row["last_activity_at"])
        mem_act = self._last_activity_at_mem.get(rid)
        if mem_act is not None and mem_act > _parse_iso(last_act):
            last_act = _format_iso(mem_act)
        idle_rem: int | None = None
        if status in ACTIVE_RUNTIME_STATUSES and keep_alive == "idle_reap":
            elapsed = (self._clock.now() - _parse_iso(last_act)).total_seconds()
            idle_rem = max(0, int(idle_sec - elapsed))

        comfy_port = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
        tts_port = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None
        llm_raw = row["llm_local_port"] if "llm_local_port" in cols else None
        llm_port = int(llm_raw) if llm_raw is not None else None
        base = self._settings.public_base_url.rstrip("/")
        is_active = status in ACTIVE_RUNTIME_STATUSES
        telem = self._telemetry_cache.get(rid) if status == "ready" else None
        if (
            status == "ready"
            and telem is None
            and self._settings.driver_mode == "mock"
            and self._comfy_http_transport is None
        ):
            telem = self._build_mock_telemetry(
                runtime_id=rid,
                vram_used_gb=float(row["vram_used_gb"]),
                vram_total_gb=float(row["vram_total_gb"]),
                high_mem=bool(row["high_mem"]),
            )

        req_gpu = row["requested_gpu_type"]
        raw_rm = str(row["provision_retry_mode"]) if "provision_retry_mode" in cols else ""
        retry_mode: ProvisionRetryMode = (
            cast(ProvisionRetryMode, raw_rm)
            if raw_rm in ("fixed_count", "until_success")
            else "fixed_count"
        )
        max_retries = (
            int(row["provision_max_retries"])
            if "provision_max_retries" in cols and row["provision_max_retries"] is not None
            else 10
        )
        retry_interval_sec = (
            int(row["provision_retry_interval_sec"])
            if "provision_retry_interval_sec" in cols
            and row["provision_retry_interval_sec"] is not None
            else 15
        )
        prog = self._provision_progress.get(rid) if status == "provisioning" else None
        ep_str = str(row["endpoint_id"]) if row["endpoint_id"] else None
        raw_lm = str(row["launch_mode"]) if "launch_mode" in cols and row["launch_mode"] else ""
        launch_mode: LaunchMode = "notebook" if raw_lm == "notebook" else "standard"
        nb_id = str(row["notebook_id"]) if "notebook_id" in cols and row["notebook_id"] else None
        gd_enabled = bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False
        gd_folder = (
            str(row["gdrive_folder"])
            if "gdrive_folder" in cols and row["gdrive_folder"]
            else "ColabStudio"
        )
        gd_dirs = (
            _parse_sync_dirs_json(row["gdrive_sync_dirs_json"])
            if "gdrive_sync_dirs_json" in cols
            else list(DEFAULT_GDRIVE_SYNC_DIRS)
        )
        sync_vps = (
            bool(row["sync_outputs_to_vps"])
            if "sync_outputs_to_vps" in cols and row["sync_outputs_to_vps"] is not None
            else True
        )
        raw_dm = (
            str(row["drive_mount_status"])
            if "drive_mount_status" in cols and row["drive_mount_status"]
            else ""
        )
        drive_status: DriveMountStatus = (
            cast(DriveMountStatus, raw_dm)
            if raw_dm in {"disabled", "pending", "mounting", "auth_required", "mounted", "error"}
            else ("pending" if gd_enabled else "disabled")
        )
        ssh_avail = (
            bool(row["ssh_available"])
            if "ssh_available" in cols and row["ssh_available"] is not None
            else True
        )
        startup_prog: RuntimeProgressDTO | None = None
        if status in {"provisioning", "bootstrapping"}:
            startup_prog = (
                self._startup_progress.get(rid)
                or self._fallback_startup_progress(
                    status=status,
                    gpu_type=cast(GpuType, str(row["gpu_type"])),
                    created_at=str(row["created_at"]),
                    updated_at=str(row["updated_at"]),
                    launch_mode=launch_mode,
                    gdrive_enabled=gd_enabled,
                    drive_status=drive_status,
                    prog=prog,
                    has_ports=(
                        comfy_port is not None or tts_port is not None or llm_port is not None
                    ),
                )
            )
        elif status == "error":
            startup_prog = self._startup_progress.get(rid)
        gpu_t = cast(GpuType, str(row["gpu_type"]))
        raw_variant = (
            str(row["gpu_variant"]).strip()
            if ("gpu_variant" in cols and row["gpu_variant"])
            else None
        )
        raw_model_name = (
            str(row["gpu_model_name"]).strip()
            if ("gpu_model_name" in cols and row["gpu_model_name"])
            else None
        )
        vram_tot = float(row["vram_total_gb"])
        eff_variant: str | None = raw_variant
        if eff_variant is None:
            if gpu_t != "A100":
                eff_variant = gpu_t
            elif status != "provisioning" and vram_tot > 0:
                eff_variant = resolve_gpu_variant(
                    gpu_t, vram_total_gb=vram_tot, gpu_model_name=raw_model_name or ""
                )
        return RuntimeDTO(
            id=rid, label=row["label"], gpu_type=gpu_t,
            gpu_variant=eff_variant, gpu_model_name=raw_model_name,
            requested_gpu_type=cast(GpuType, str(req_gpu)) if req_gpu else None,
            high_mem=bool(row["high_mem"]), status=status, models=models,
            endpoint_id=row["endpoint_id"], comfy_local_port=comfy_port, tts_local_port=tts_port,
            llm_local_port=llm_port,
            idle_timeout_sec=idle_sec, hard_ceiling_sec=int(row["hard_ceiling_sec"]),
            last_activity_at=last_act, created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]), stopped_at=row["stopped_at"],
            error_message=row["error_message"], generation=int(row["generation"]),
            cu_per_hour=float(row["cu_per_hour"]), vram_used_gb=float(row["vram_used_gb"]),
            vram_total_gb=float(row["vram_total_gb"]), idle_remaining_sec=idle_rem,
            direct_endpoint_url=f"{base}/instances/{rid}/v1" if is_active else None,
            comfy_url=f"{base}/comfyui/{rid}/" if is_active and comfy_port is not None else None,
            keep_alive_policy=keep_alive,
            warmup_models=bool(row["warmup_models"]) if "warmup_models" in cols else True,
            respawn_count=int(row["respawn_count"]) if "respawn_count" in cols else 0,
            consecutive_failures=(
                int(row["consecutive_failures"]) if "consecutive_failures" in cols else 0
            ),
            max_daily_respawns=(
                int(row["max_daily_respawns"]) if "max_daily_respawns" in cols else 3
            ),
            min_balance_cu_floor=(
                float(row["min_balance_cu_floor"]) if "min_balance_cu_floor" in cols else 200.0
            ),
            instance_mode=mode,
            provision_retry_mode=retry_mode,
            provision_max_retries=max_retries,
            provision_retry_interval_sec=retry_interval_sec,
            provision_attempt=prog.attempt if prog is not None else 0,
            provision_next_retry_at=prog.next_retry_at if prog is not None else None,
            provision_last_error=prog.last_error if prog is not None else None,
            launch_mode=launch_mode,
            notebook_id=nb_id,
            gdrive_enabled=gd_enabled,
            gdrive_folder=gd_folder,
            gdrive_sync_dirs=gd_dirs,
            sync_outputs_to_vps=sync_vps,
            drive_mount_status=drive_status,
            drive_auth_url=(
                self._drive_auth_urls.get(rid)
                if (is_active and drive_status == "auth_required")
                else None
            ),
            drive_error_message=(
                self._drive_errors.get(rid)
                if (is_active and drive_status == "error")
                else None
            ),
            colab_web_url=(
                self._driver.get_colab_web_url(ep_str) if (is_active and ep_str) else None
            ),
            synced_output_count=len(self._synced_output_items.get(rid, ())),
            ssh_available=ssh_avail,
            inflight_requests=self.get_runtime_total_inflight(rid),
            telemetry=telem,
            startup_progress=startup_prog,
        )

    @staticmethod
    def _build_startup_steps(
        *,
        launch_mode: LaunchMode,
        gdrive_enabled: bool,
        has_ports: bool,
        gpu_type: GpuType,
        is_adopt: bool = False,
        attach_only: bool = False,
        run_cells_on_adopt: bool = False,
        now_iso: str,
    ) -> list[RuntimeStartupStepDTO]:
        defs: list[tuple[str, str]] = []
        if is_adopt:
            defs.append(("adopt", "接管远端会话与校验 GPU"))
        else:
            defs.append(("provision", f"申请 {gpu_type} GPU 与硬件校验"))
        if launch_mode == "notebook":
            defs.append(("stage", "上传启动脚本与笔记本"))
            if gdrive_enabled:
                defs.append(("gdrive", "挂载 Google Drive"))
            if not is_adopt or run_cells_on_adopt:
                defs.append(("cells", "执行笔记本启动 Cell"))
        else:
            if gdrive_enabled:
                defs.append(("gdrive", "挂载 Google Drive"))
            if not attach_only:
                defs.append(("stage", "上传运行脚本与清单"))
                defs.append(("bootstrap", "初始化环境与启动推理服务"))
        if has_ports:
            defs.append(("tunnel", "建立 SSH 隧道与端口健康检查"))
        steps: list[RuntimeStartupStepDTO] = []
        for idx, (k, lbl) in enumerate(defs):
            steps.append(
                RuntimeStartupStepDTO(
                    key=k,
                    label=lbl,
                    status="active" if idx == 0 else "pending",
                    started_at=now_iso if idx == 0 else None,
                )
            )
        return steps

    def _init_startup_progress(
        self,
        runtime_id: str,
        *,
        launch_mode: LaunchMode,
        gdrive_enabled: bool,
        has_ports: bool,
        gpu_type: GpuType,
        is_adopt: bool = False,
        attach_only: bool = False,
        run_cells_on_adopt: bool = False,
        initial_detail: str | None = None,
    ) -> RuntimeProgressDTO:
        now_iso = _format_iso(self._clock.now())
        steps = self._build_startup_steps(
            launch_mode=launch_mode,
            gdrive_enabled=gdrive_enabled,
            has_ports=has_ports,
            gpu_type=gpu_type,
            is_adopt=is_adopt,
            attach_only=attach_only,
            run_cells_on_adopt=run_cells_on_adopt,
            now_iso=now_iso,
        )
        phase = "adopting_session" if is_adopt else "allocating_gpu"
        label = (
            f"正在接管远端 {gpu_type} 会话并校验 GPU"
            if is_adopt
            else f"正在向 Google Colab 申请分配 {gpu_type} GPU"
        )
        dto = RuntimeProgressDTO(
            phase=phase,
            label=label,
            detail=initial_detail,
            step_index=1 if steps else 0,
            step_total=len(steps),
            started_at=now_iso,
            updated_at=now_iso,
            recent_logs=[],
            steps=steps,
        )
        self._startup_progress[runtime_id] = dto
        self._startup_progress_last_pub_mono.pop(runtime_id, None)
        return dto

    def _fallback_startup_progress(
        self,
        *,
        status: RuntimeStatus,
        gpu_type: GpuType,
        created_at: str,
        updated_at: str,
        launch_mode: LaunchMode,
        gdrive_enabled: bool,
        drive_status: DriveMountStatus,
        prog: _ProvisionProgress | None,
        has_ports: bool,
    ) -> RuntimeProgressDTO:
        steps = self._build_startup_steps(
            launch_mode=launch_mode,
            gdrive_enabled=gdrive_enabled,
            has_ports=has_ports,
            gpu_type=gpu_type,
            now_iso=created_at,
        )
        if status == "provisioning":
            is_retrying = prog is not None and (prog.attempt > 1 or bool(prog.next_retry_at))
            phase = "retry_waiting" if is_retrying else "allocating_gpu"
            label = (
                f"GPU 暂无库存，等待第 {max(1, prog.attempt)} 次重试抢卡"
                if (is_retrying and prog is not None)
                else f"正在向 Google Colab 申请分配 {gpu_type} GPU"
            )
            detail = prog.last_error if (prog is not None and prog.last_error) else None
            if steps:
                steps[0] = steps[0].model_copy(
                    update={"status": "warning" if is_retrying else "active", "detail": detail}
                )
            return RuntimeProgressDTO(
                phase=phase,
                label=label,
                detail=detail,
                step_index=1 if steps else 0,
                step_total=len(steps),
                started_at=created_at,
                updated_at=updated_at,
                recent_logs=[],
                steps=steps,
            )
        # bootstrapping fallback
        active_idx = 0
        for i, st in enumerate(steps):
            if st.key == "provision":
                steps[i] = st.model_copy(update={"status": "done", "finished_at": updated_at})
            elif st.key == "gdrive":
                dm_st: StartupStepStatus = (
                    "done"
                    if drive_status == "mounted"
                    else (
                        "warning"
                        if drive_status == "auth_required"
                        else ("error" if drive_status == "error" else "active")
                    )
                )
                steps[i] = st.model_copy(update={"status": dm_st})
                if dm_st in {"active", "warning"} and active_idx == 0:
                    active_idx = i
            elif st.key in {"bootstrap", "cells", "stage"} and active_idx == 0:
                steps[i] = st.model_copy(update={"status": "active", "started_at": updated_at})
                active_idx = i
        cur_step = steps[active_idx] if steps else None
        return RuntimeProgressDTO(
            phase="bootstrapping_env",
            label=cur_step.label if cur_step else "正在初始化 GPU 运行环境",
            detail="正在配置远端环境与推理服务…",
            step_index=(active_idx + 1) if steps else 0,
            step_total=len(steps),
            started_at=created_at,
            updated_at=updated_at,
            recent_logs=[],
            steps=steps,
        )

    def _update_startup_progress_sync(
        self,
        runtime_id: str,
        *,
        phase: str,
        label: str,
        detail: str | None = None,
        step_key: str | None = None,
        step_status: StartupStepStatus = "active",
        log_line: str | None = None,
        complete_prior: bool = True,
        force_publish: bool = False,
        preserve_main_if_later: bool = False,
    ) -> tuple[RuntimeProgressDTO | None, bool]:
        cur = self._startup_progress.get(runtime_id)
        if cur is None:
            return None, False
        now_iso = _format_iso(self._clock.now())
        safe_detail = redact_secrets(detail).strip()[:200] if detail else None
        steps = [s.model_copy() for s in cur.steps]
        changed_major = False

        target_idx = (
            next((i for i, s in enumerate(steps) if s.key == step_key), -1)
            if step_key is not None
            else -1
        )
        later_active = (
            target_idx >= 0
            and any(
                s.status == "active" for s in steps[target_idx + 1 :]
            )
        )

        if target_idx >= 0:
            if complete_prior and not preserve_main_if_later:
                for i in range(target_idx):
                    # Leave concurrent background gdrive step untouched while waiting/mounting
                    if steps[i].key == "gdrive" and steps[i].status in {"warning", "active"}:
                        continue
                    if steps[i].status != "done":
                        fin_ts = steps[i].finished_at or now_iso
                        steps[i] = steps[i].model_copy(
                            update={"status": "done", "finished_at": fin_ts}
                        )
                        changed_major = True
            prev_step = steps[target_idx]
            if prev_step.status != step_status:
                changed_major = True
            new_started = prev_step.started_at or now_iso
            new_finished = now_iso if step_status == "done" else prev_step.finished_at
            steps[target_idx] = prev_step.model_copy(
                update={
                    "status": step_status,
                    "detail": safe_detail if safe_detail is not None else prev_step.detail,
                    "started_at": new_started,
                    "finished_at": new_finished,
                }
            )

        logs = list(cur.recent_logs)
        raw_log = log_line if log_line is not None else (safe_detail if phase == "log" else None)
        if raw_log:
            clean_log = redact_secrets(raw_log).strip()[:200]
            if clean_log and (not logs or logs[-1] != clean_log):
                logs.append(clean_log)
                if len(logs) > 10:
                    logs = logs[-10:]

        if phase == "log" or (preserve_main_if_later and later_active):
            next_phase = cur.phase
            next_label = cur.label
            next_detail = safe_detail if (phase == "log" and safe_detail) else cur.detail
        else:
            next_phase = phase
            next_label = label or cur.label
            next_detail = safe_detail
            if next_phase != cur.phase or next_label != cur.label:
                changed_major = True

        active_indices = [
            i for i, s in enumerate(steps) if s.status in {"active", "warning", "error"}
        ]
        done_indices = [i for i, s in enumerate(steps) if s.status == "done"]
        if active_indices:
            step_index = active_indices[-1] + 1
        elif done_indices:
            step_index = done_indices[-1] + 1
        else:
            step_index = 1 if steps else 0

        updated = RuntimeProgressDTO(
            phase=next_phase,
            label=next_label,
            detail=next_detail,
            step_index=step_index,
            step_total=len(steps),
            started_at=cur.started_at,
            updated_at=now_iso,
            recent_logs=logs,
            steps=steps,
        )
        self._startup_progress[runtime_id] = updated

        now_mono = time.monotonic()
        last_pub = self._startup_progress_last_pub_mono.get(runtime_id, 0.0)
        should_pub = force_publish or changed_major or (now_mono - last_pub >= 1.2)
        if should_pub:
            self._startup_progress_last_pub_mono[runtime_id] = now_mono
        return updated, should_pub

    async def _publish_progress_event(
        self, runtime_id: str, progress: RuntimeProgressDTO
    ) -> None:
        with contextlib.suppress(Exception):
            await self._event_bus.publish(
                "runtime.progress",
                {
                    "runtime_id": runtime_id,
                    "phase": progress.phase,
                    "label": progress.label,
                    "detail": progress.detail,
                    "step_index": progress.step_index,
                    "step_total": progress.step_total,
                    "progress": progress.model_dump(mode="json"),
                },
                runtime_id=runtime_id,
            )

    async def _record_startup_progress(
        self,
        runtime_id: str,
        *,
        phase: str,
        label: str,
        detail: str | None = None,
        step_key: str | None = None,
        step_status: StartupStepStatus = "active",
        log_line: str | None = None,
        complete_prior: bool = True,
        force_publish: bool = False,
        preserve_main_if_later: bool = False,
    ) -> RuntimeProgressDTO | None:
        dto, should_pub = self._update_startup_progress_sync(
            runtime_id,
            phase=phase,
            label=label,
            detail=detail,
            step_key=step_key,
            step_status=step_status,
            log_line=log_line,
            complete_prior=complete_prior,
            force_publish=force_publish,
            preserve_main_if_later=preserve_main_if_later,
        )
        if dto is not None and should_pub:
            await self._publish_progress_event(runtime_id, dto)
        return dto

    def _make_driver_progress_cb(
        self, runtime_id: str, *, default_step_key: str | None = None
    ) -> ProgressCallback:
        phase_to_step: dict[str, str] = {
            "allocating_gpu": "provision",
            "verifying_gpu": "provision",
            "retry_waiting": "provision",
            "adopting_session": "adopt",
            "staging_files": "stage",
            "mounting_drive": "gdrive",
            "bootstrapping_env": "bootstrap",
            "downloading_models": "bootstrap",
            "starting_services": "bootstrap",
            "running_notebook_cell": "cells",
            "opening_tunnel": "tunnel",
        }

        def _cb(phase: str, label: str, detail: str | None) -> None:
            step_key = phase_to_step.get(phase, default_step_key)
            log_line = detail if detail else (label or None)
            dto, should_pub = self._update_startup_progress_sync(
                runtime_id,
                phase=phase,
                label=label,
                detail=detail,
                step_key=step_key,
                step_status="active",
                log_line=log_line,
            )
            if dto is not None and should_pub:
                with contextlib.suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    loop.create_task(self._publish_progress_event(runtime_id, dto))

        return _cb

    async def _mark_startup_failed(self, runtime_id: str, message: str) -> None:
        cur = self._startup_progress.get(runtime_id)
        if cur is None:
            return
        safe_msg = redact_secrets(message).strip()[:200]
        active_key = next(
            (s.key for s in reversed(cur.steps) if s.status in {"active", "warning"}),
            cur.steps[0].key if cur.steps else None,
        )
        await self._record_startup_progress(
            runtime_id,
            phase="error",
            label="启动失败",
            detail=safe_msg,
            step_key=active_key,
            step_status="error",
            log_line=f"✗ {safe_msg}",
            complete_prior=False,
            force_publish=True,
        )

    async def list_runtimes(self) -> list[RuntimeDTO]:
        async with self._db.connection() as conn:
            sql = "SELECT * FROM runtimes ORDER BY created_at DESC, id DESC"
            rows = await _fetch_all(conn, sql)
        return [self._row_to_dto(row) for row in rows]

    async def get_runtime(self, runtime_id: str) -> RuntimeDTO | None:
        validate_slug(runtime_id, field_name="runtime_id")
        async with self._db.connection() as conn:
            sql = "SELECT * FROM runtimes WHERE id = ? LIMIT 1"
            row = await _fetch_one(conn, sql, (runtime_id,))
        return self._row_to_dto(row) if row is not None else None

    def _spawn_lifecycle_task(self, runtime_id: str, name: str, coro: Awaitable[None]) -> None:
        task = asyncio.create_task(cast(Any, coro), name=name)
        self._lifecycle_tasks[runtime_id] = task

        def _cleanup(_t: asyncio.Task[None], rid: str = runtime_id) -> None:
            if self._lifecycle_tasks.get(rid) is _t:
                self._lifecycle_tasks.pop(rid, None)

        task.add_done_callback(_cleanup)

    async def _resolve_cells_and_gdrive(
        self,
        *,
        gdrive_folder: str,
        gdrive_sync_dirs: Sequence[str] | None,
        notebook_id: str | None,
        notebook_cells: list[NotebookCellDTO] | None,
        hint_engines: Collection[str],
    ) -> tuple[str, list[GDriveSyncDir], list[NotebookCellDTO], str | None]:
        folder = validate_gdrive_folder(gdrive_folder)
        sync_dirs = normalize_sync_dirs(gdrive_sync_dirs)
        if notebook_cells is not None:
            cells = [c.model_copy(deep=True) for c in notebook_cells]
            return folder, sync_dirs, cells, notebook_id
        if notebook_id:
            nb_store = self._get_notebook_store()
            tpl = await nb_store.get_notebook(notebook_id)
            if tpl is None:
                raise _err(
                    404,
                    "notebook_not_found",
                    f"未找到笔记本模板 '{notebook_id}'",
                    param="notebook_id",
                    etype="not_found_error",
                )
            if tpl.id == BUILTIN_NOTEBOOK_ID:
                cells = build_default_notebook_cells(
                    gdrive_folder=folder,
                    sync_dirs=sync_dirs,
                    enable_comfy=("comfyui" in hint_engines or not hint_engines),
                    enable_llm=("llm" in hint_engines),
                    enable_tts=("tts" in hint_engines),
                )
            else:
                cells = [c.model_copy(deep=True) for c in tpl.cells]
            return folder, sync_dirs, cells, tpl.id
        cells = build_default_notebook_cells(
            gdrive_folder=folder,
            sync_dirs=sync_dirs,
            enable_comfy=("comfyui" in hint_engines or not hint_engines),
            enable_llm=("llm" in hint_engines),
            enable_tts=("tts" in hint_engines),
        )
        return folder, sync_dirs, cells, None

    async def launch_runtime(self, request: RuntimeLaunchRequest) -> RuntimeDTO:
        if request.launch_mode == "notebook" and not request.models:
            gpu_profile = await get_effective_gpu_profile(self._db, request.gpu_type)
            model_specs: list[ModelSpecDTO] = []
            total_vram_gb = 0.0
        else:
            gpu_profile, model_specs, total_vram_gb = await validate_launch_selection_with_db(
                self._db, request.gpu_type, request.models, instance_mode=request.instance_mode
            )
        deduped = [spec.id for spec in model_specs]
        mode: InstanceMode = (
            request.instance_mode
            if request.instance_mode is not None
            else ("multi" if len(deduped) > 1 else "single")
        )
        model_engines = {spec.engine for spec in model_specs}
        if mode == "standalone_comfy":
            model_engines = {"comfyui"}
        folder, sync_dirs, cells, resolved_nb_id = await self._resolve_cells_and_gdrive(
            gdrive_folder=request.gdrive_folder,
            gdrive_sync_dirs=request.gdrive_sync_dirs,
            notebook_id=request.notebook_id,
            notebook_cells=request.notebook_cells,
            hint_engines=model_engines,
        )

        if request.launch_mode == "notebook":
            cell_engines = {
                c.kind
                for c in cells
                if c.enabled and c.cell_type == "code" and c.kind in {"comfyui", "tts", "llm"}
            }
            engines = model_engines | cell_engines
            warmup = (
                False
                if (not deduped and mode == "standalone_comfy")
                else request.warmup_models
            )
        elif mode == "standalone_comfy":
            engines, warmup = {"comfyui"}, False
        else:
            engines, warmup = model_engines, request.warmup_models

        need_comfy = "comfyui" in engines
        need_tts = "tts" in engines
        need_llm = "llm" in engines
        drive_status: DriveMountStatus = "pending" if request.gdrive_enabled else "disabled"

        rid = _generate_runtime_id(self._clock)
        now_iso = _format_iso(self._clock.now())
        models_json = json.dumps(deduped, separators=(",", ":"))
        cells_json = json.dumps(
            [c.model_dump(mode="json") for c in cells], ensure_ascii=False, separators=(",", ":")
        )
        sync_dirs_json = json.dumps(sync_dirs, separators=(",", ":"))
        label = (request.label.strip() if isinstance(request.label, str) else "") or None

        async with self._db.write_transaction() as conn:
            max_gpus, _idle, hard_ceiling = await self._load_effective_limits_in_tx(conn)
            def_mode, def_max, def_interval = await self._load_effective_provision_defaults_in_tx(
                conn
            )
            retry_mode: ProvisionRetryMode = request.provision_retry_mode or def_mode
            max_retries = (
                int(request.provision_max_retries)
                if request.provision_max_retries is not None
                else def_max
            )
            retry_interval_sec = (
                int(request.provision_retry_interval_sec)
                if request.provision_retry_interval_sec is not None
                else def_interval
            )
            cnt_row = await _fetch_one(
                conn,
                f"SELECT COUNT(*) AS cnt FROM runtimes WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
            active_cnt = int(cnt_row["cnt"]) if cnt_row is not None else 0
            if active_cnt >= max_gpus:
                raise _err(
                    409,
                    "max_concurrent_gpus_reached",
                    f"Concurrent GPU limit reached ({active_cnt}/{max_gpus}). "
                    "Stop an existing runtime before launching a new one.",
                    etype="conflict_error",
                )
            comfy_port, tts_port, llm_port = await self._port_pool.allocate_engine_ports_in_tx(
                conn, need_comfy=need_comfy, need_tts=need_tts, need_llm=need_llm
            )
            initial_variant = None if gpu_profile.gpu_type == "A100" else gpu_profile.gpu_type
            await conn.execute(
                "INSERT INTO runtimes (id, label, gpu_type, requested_gpu_type, high_mem, status, "
                "models_json, endpoint_id, comfy_local_port, tts_local_port, llm_local_port, "
                "idle_timeout_sec, hard_ceiling_sec, last_activity_at, created_at, updated_at, "
                "stopped_at, error_message, generation, cu_per_hour, vram_used_gb, vram_total_gb, "
                "keep_alive_policy, warmup_models, respawn_count, consecutive_failures, "
                "max_daily_respawns, min_balance_cu_floor, instance_mode, "
                "provision_retry_mode, provision_max_retries, provision_retry_interval_sec, "
                "launch_mode, notebook_id, notebook_cells_json, gdrive_enabled, gdrive_folder, "
                "gdrive_sync_dirs_json, sync_outputs_to_vps, drive_mount_status, ssh_available, "
                "gpu_variant, gpu_model_name) "
                "VALUES (?, ?, ?, ?, ?, 'provisioning', ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, NULL, "
                "NULL, 1, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "1, ?, NULL)",
                (
                    rid, label, gpu_profile.gpu_type, gpu_profile.gpu_type, int(request.high_mem),
                    models_json, comfy_port, tts_port, llm_port, request.idle_timeout_sec,
                    hard_ceiling, now_iso, now_iso, now_iso, gpu_profile.cu_per_hour,
                    total_vram_gb, gpu_profile.vram_gb, request.keep_alive_policy, int(warmup),
                    request.max_daily_respawns, request.min_balance_cu_floor, mode,
                    retry_mode, max_retries, retry_interval_sec,
                    request.launch_mode, resolved_nb_id, cells_json,
                    int(request.gdrive_enabled), folder, sync_dirs_json,
                    int(request.sync_outputs_to_vps), drive_status, initial_variant,
                ),
            )

        self._init_startup_progress(
            rid,
            launch_mode=request.launch_mode,
            gdrive_enabled=request.gdrive_enabled,
            has_ports=(comfy_port is not None or tts_port is not None or llm_port is not None),
            gpu_type=gpu_profile.gpu_type,
            initial_detail=f"模式：{request.launch_mode} · 模型 {len(deduped)} 个",
        )

        await self._event_bus.publish(
            "runtime.launched",
            {
                "runtime_id": rid, "gpu_type": gpu_profile.gpu_type, "models": deduped,
                "comfy_local_port": comfy_port, "tts_local_port": tts_port,
                "llm_local_port": llm_port,
                "keep_alive_policy": request.keep_alive_policy,
                "warmup_models": warmup, "instance_mode": mode,
                "provision_retry_mode": retry_mode,
                "provision_max_retries": max_retries,
                "provision_retry_interval_sec": retry_interval_sec,
                "launch_mode": request.launch_mode,
                "gdrive_enabled": request.gdrive_enabled,
                "gdrive_folder": folder,
            },
            runtime_id=rid,
        )

        kw: dict[str, Any] = {
            "runtime_id": rid, "expected_generation": 1, "session_name": rid,
            "gpu_type": gpu_profile.gpu_type, "high_mem": request.high_mem,
            "allow_fallback": request.allow_fallback, "models": deduped, "engines": engines,
            "comfy_port": comfy_port, "tts_port": tts_port, "llm_port": llm_port,
            "warmup_models": warmup, "is_respawn": False,
            "keep_alive_policy": request.keep_alive_policy,
            "max_daily_respawns": request.max_daily_respawns,
            "provision_retry_mode": retry_mode,
            "provision_max_retries": max_retries,
            "provision_retry_interval_sec": retry_interval_sec,
            "launch_mode": request.launch_mode,
            "notebook_cells": cells,
            "gdrive_enabled": request.gdrive_enabled,
            "gdrive_folder": folder,
            "gdrive_sync_dirs": sync_dirs,
            "raise_on_error": self._inline_lifecycle,
        }
        if self._inline_lifecycle:
            await self._execute_lifecycle(**kw)
        else:
            self._spawn_lifecycle_task(rid, f"cms-lifecycle-{rid}", self._execute_lifecycle(**kw))

        dto = await self.get_runtime(rid)
        if dto is None:
            raise _err(
                500, "runtime_persistence_error", "Runtime row disappeared after launch",
                etype="server_error",
            )
        return dto

    async def apply_status_update(
        self,
        runtime_id: str,
        *,
        expected_generation: int,
        new_status: RuntimeStatus,
        endpoint_id: str | None = None,
        gpu_type: GpuType | None = None,
        gpu_variant: str | None = None,
        gpu_model_name: str | None = None,
        cu_per_hour: float | None = None,
        vram_total_gb: float | None = None,
        error_message: str | None = None,
        clear_endpoint: bool = False,
        clear_ports: bool = False,
        set_stopped_at: bool = False,
        bump_generation: bool = False,
        touch_last_activity: bool = False,
        set_ready_at: bool = False,
        ssh_available: bool | None = None,
        drive_mount_status: DriveMountStatus | None = None,
    ) -> bool:
        now_iso = _format_iso(self._clock.now())
        sets: list[str] = ["status = ?", "updated_at = ?"]
        params: list[Any] = [new_status, now_iso]
        for col, val in (
            ("endpoint_id", endpoint_id),
            ("gpu_type", gpu_type),
            ("gpu_variant", gpu_variant),
            ("gpu_model_name", gpu_model_name),
            ("cu_per_hour", cu_per_hour),
        ):
            if val is not None:
                sets.append(f"{col} = ?")
                params.append(val)
        if clear_endpoint and endpoint_id is None:
            sets.append("endpoint_id = NULL")
        if vram_total_gb is not None and vram_total_gb > 0:
            sets.append("vram_total_gb = ?")
            params.append(vram_total_gb)
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(redact_secrets(error_message))
        if clear_ports:
            sets.extend([
                "comfy_local_port = NULL",
                "tts_local_port = NULL",
                "llm_local_port = NULL",
            ])
        if ssh_available is not None:
            sets.append("ssh_available = ?")
            params.append(int(ssh_available))
        if drive_mount_status is not None:
            sets.append("drive_mount_status = ?")
            params.append(drive_mount_status)
        if set_stopped_at:
            sets.append("stopped_at = ?")
            params.append(now_iso)
        if touch_last_activity:
            sets.append("last_activity_at = ?")
            params.append(now_iso)
        if set_ready_at:
            sets.append("ready_at = ?")
            params.append(now_iso)
        if bump_generation:
            sets.append("generation = generation + 1")

        params.extend([runtime_id, expected_generation])
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                f"UPDATE runtimes SET {', '.join(sets)} WHERE id = ? AND generation = ?", params
            )
            updated = cur.rowcount
            await cur.close()
        return updated > 0

    async def _increment_consecutive_failures(
        self, runtime_id: str, *, expected_generation: int
    ) -> tuple[int, int] | None:
        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "UPDATE runtimes SET consecutive_failures = consecutive_failures + 1, "
                "updated_at = ? WHERE id = ? AND generation = ?",
                (now_iso, runtime_id, expected_generation),
            )
            updated = cur.rowcount
            await cur.close()
            if updated <= 0:
                return None
            row = await _fetch_one(
                conn,
                "SELECT consecutive_failures, respawn_count FROM runtimes WHERE id = ? LIMIT 1",
                (runtime_id,),
            )
            return (int(row["consecutive_failures"]), int(row["respawn_count"])) if row else None

    async def _reset_failure_counters(self, runtime_id: str, *, expected_generation: int) -> None:
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET consecutive_failures = 0, error_message = NULL, "
                "updated_at = ? WHERE id = ? AND generation = ?",
                (_format_iso(self._clock.now()), runtime_id, expected_generation),
            )

    async def _handle_respawn_failure(
        self,
        *,
        runtime_id: str,
        expected_generation: int,
        safe_msg: str,
        max_daily_respawns: int,
    ) -> None:
        counts = await self._increment_consecutive_failures(
            runtime_id, expected_generation=expected_generation
        )
        if counts is None:
            return
        failures, respawns = counts
        if failures >= 3:
            reason = "consecutive_failures_limit"
            halt_msg = f"自动重拉已熔断 ({reason}): {safe_msg}"
            await self.apply_status_update(
                runtime_id,
                expected_generation=expected_generation,
                new_status="error",
                error_message=halt_msg,
                clear_ports=True,
                set_stopped_at=True,
                bump_generation=True,
            )
            await self._event_bus.publish(
                "runtime.respawn_halted",
                {
                    "runtime_id": runtime_id, "reason": reason,
                    "consecutive_failures": failures, "respawn_count": respawns,
                    "max_daily_respawns": max_daily_respawns, "message": halt_msg,
                },
                runtime_id=runtime_id,
            )
            return

        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET status = 'provisioning', endpoint_id = NULL, "
                "error_message = ?, updated_at = ? WHERE id = ? AND generation = ?",
                (safe_msg, _format_iso(self._clock.now()), runtime_id, expected_generation),
            )
        await self._event_bus.publish(
            "runtime.error",
            {
                "runtime_id": runtime_id, "code": "respawn_retry_pending",
                "message": safe_msg, "consecutive_failures": failures,
            },
            runtime_id=runtime_id,
        )

    async def _build_comfy_manifest(self, model_ids: list[str]) -> dict[str, Any] | None:
        by_id = {m.id: m for m in (await get_effective_catalog(self._db)).models}
        hf_files: list[dict[str, Any]] = []
        hf_repos: list[dict[str, Any]] = []
        custom_nodes: list[dict[str, Any]] = []
        llm_models: list[dict[str, Any]] = []
        tts_models: list[dict[str, Any]] = []
        seen_f: set[tuple[str, str, str]] = set()
        seen_r: set[str] = set()
        seen_n: set[str] = set()
        seen_llm: set[str] = set()
        seen_tts: set[str] = set()
        for mid in model_ids:
            spec = by_id.get(mid)
            if spec is None:
                continue
            if spec.engine == "llm":
                if spec.id not in seen_llm:
                    seen_llm.add(spec.id)
                    is_gguf = (
                        "gguf" in spec.id.lower()
                        or "gguf" in spec.precision.lower()
                        or bool(spec.hf_repo and "gguf" in spec.hf_repo.lower())
                    )
                    llm_entry: dict[str, Any] = {
                        "id": spec.id,
                        "engine": "llm",
                        "hf_repo": spec.hf_repo,
                        "format": "gguf" if is_gguf else "hf",
                    }
                    for opt_key in (
                        "n_ctx",
                        "n_batch",
                        "n_gpu_layers",
                        "flash_attn",
                        "swa_full",
                        "kv_cache_type",
                        "type_k",
                        "type_v",
                        "gguf_file",
                        "backend",
                        "ple_file",
                        "mmproj_file",
                        "tensor_overrides",
                        "force_tensor_overrides",
                        "extra_args",
                        "llama_server_release",
                        "reasoning_off",
                    ):
                        if (
                            opt_key in spec.default_params
                            and spec.default_params[opt_key] is not None
                        ):
                            llm_entry[opt_key] = spec.default_params[opt_key]
                    llm_models.append(llm_entry)
                continue
            if spec.engine == "tts":
                if spec.id not in seen_tts:
                    seen_tts.add(spec.id)
                    tts_entry: dict[str, Any] = {
                        "id": spec.id,
                        "engine": "tts",
                        "hf_repo": spec.hf_repo,
                    }
                    for opt_key in ("backend", "voice", "language", "cfg_value",
                                    "inference_timesteps"):
                        if (
                            opt_key in spec.default_params
                            and spec.default_params[opt_key] is not None
                        ):
                            tts_entry[opt_key] = spec.default_params[opt_key]
                    tts_models.append(tts_entry)
                continue
            if spec.engine != "comfyui":
                continue
            for wf in spec.hf_files:
                key = (wf.repo_id, wf.filename, wf.target_subdir)
                if key not in seen_f:
                    seen_f.add(key)
                    hf_files.append(wf.model_dump(mode="json"))
            if not spec.hf_files and spec.hf_repo and spec.hf_repo not in seen_r:
                seen_r.add(spec.hf_repo)
                hf_repos.append({"repo_id": spec.hf_repo, "kind": spec.kind})
            for node in spec.custom_nodes:
                if node.repo_url not in seen_n:
                    seen_n.add(node.repo_url)
                    custom_nodes.append(node.model_dump(mode="json"))
        if not hf_files and not hf_repos and not custom_nodes and not llm_models and not tts_models:
            return None
        payload: dict[str, Any] = {
            "hf_files": hf_files,
            "hf_repos": hf_repos,
            "custom_nodes": custom_nodes,
        }
        if llm_models:
            payload["models"] = llm_models
        if tts_models:
            payload["tts_models"] = tts_models
        return payload

    async def _cleanup_failed_lifecycle(
        self, runtime_id: str, handle: RuntimeHandle | None, tunnel: TunnelHandle | None
    ) -> None:
        self._abort_drive_mount(runtime_id)
        tracked_tun = self._unpersist_tunnel_handle(runtime_id)
        if tunnel is not None:
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tunnel)
        elif tracked_tun is not None:
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tracked_tun)
        if handle is not None:
            with contextlib.suppress(Exception):
                await self._driver.stop(
                    endpoint_id=handle.endpoint_id, session_name=handle.session_name
                )
        self._handles.pop(runtime_id, None)

    async def _is_remote_endpoint_gone(self, handle: RuntimeHandle) -> bool:
        """Return True only when list_remote_sessions succeeds and confirms endpoint is absent."""
        try:
            remote_sessions = await self._driver.list_remote_sessions()
        except Exception as exc:
            logger.warning(
                "Remote session liveness check failed for %s: %s",
                handle.endpoint_id,
                redact_secrets(str(exc)),
            )
            return False
        return not any(
            s.endpoint_id == handle.endpoint_id
            or (handle.session_name and s.session_name == handle.session_name)
            for s in remote_sessions
        )

    async def _load_runtime_secrets_safe(self) -> dict[str, str] | None:
        if not self._session_secret:
            return None
        with contextlib.suppress(Exception):
            return (await load_runtime_secrets(self._db, self._session_secret)) or None
        return None

    @staticmethod
    def _filter_runtime_secrets(
        secrets: dict[str, str] | None, *, include_rclone: bool
    ) -> dict[str, str] | None:
        if not secrets:
            return None
        if include_rclone:
            raw_conf = secrets.get("rclone_gdrive_conf")
            if raw_conf and inspect_rclone_gdrive_conf(raw_conf).get("direct_api_ready"):
                return dict(secrets)
        filtered = {k: v for k, v in secrets.items() if k.lower() != "rclone_gdrive_conf"}
        return filtered or None

    async def _provision_with_retries(
        self,
        *,
        runtime_id: str,
        expected_generation: int,
        session_name: str,
        gpu_type: GpuType,
        high_mem: bool,
        allow_fallback: bool,
        provision_retry_mode: ProvisionRetryMode,
        provision_max_retries: int,
        provision_retry_interval_sec: int,
    ) -> RuntimeHandle | None:
        attempt = 1
        last_err: str | None = None
        try:
            while True:
                if attempt > 1:
                    if self._closed:
                        return None
                    async with self._db.connection() as conn:
                        row = await _fetch_one(
                            conn,
                            "SELECT status, generation FROM runtimes WHERE id = ? LIMIT 1",
                            (runtime_id,),
                        )
                    if (
                        row is None
                        or str(row["status"]) != "provisioning"
                        or int(row["generation"]) != expected_generation
                    ):
                        return None
                self._provision_progress[runtime_id] = _ProvisionProgress(
                    attempt=attempt,
                    max_retries=provision_max_retries,
                    retry_mode=provision_retry_mode,
                    interval_sec=provision_retry_interval_sec,
                    next_retry_at=None,
                    last_error=last_err,
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="allocating_gpu",
                    label=(
                        f"正在申请分配 {gpu_type} GPU（第 {attempt} 次尝试）"
                        if attempt > 1
                        else f"正在向 Google Colab 申请分配 {gpu_type} GPU"
                    ),
                    detail=f"session={session_name}{' · high-mem' if high_mem else ''}",
                    step_key="provision",
                    step_status="active",
                    log_line=(
                        f"第 {attempt} 次向 Colab 申请 {gpu_type} GPU…"
                        if attempt > 1
                        else f"向 Colab 申请分配 {gpu_type} GPU…"
                    ),
                    force_publish=True,
                )
                try:
                    return await self._driver.provision(
                        runtime_id=runtime_id,
                        session_name=session_name,
                        gpu_type=gpu_type,
                        high_mem=high_mem,
                        allow_fallback=allow_fallback,
                        on_progress=self._make_driver_progress_cb(
                            runtime_id, default_step_key="provision"
                        ),
                    )
                except (GpuMismatchError, asyncio.CancelledError):
                    raise
                except DriverError as exc:
                    can_retry = (
                        exc.retryable
                        and not self._closed
                        and (
                            provision_retry_mode == "until_success"
                            or attempt <= provision_max_retries
                        )
                    )
                    if not can_retry:
                        if attempt > 1 and exc.retryable:
                            raise DriverError(
                                exc.code,
                                f"已自动重试 {attempt - 1} 次仍未分配成功：{exc.message}",
                                endpoint_id=exc.endpoint_id,
                                retryable=False,
                            ) from exc
                        raise
                    safe_err = redact_secrets(exc.message)
                    last_err = safe_err
                    next_retry_at = _format_iso(
                        self._clock.now() + timedelta(seconds=provision_retry_interval_sec)
                    )
                    self._provision_progress[runtime_id] = _ProvisionProgress(
                        attempt=attempt,
                        max_retries=provision_max_retries,
                        retry_mode=provision_retry_mode,
                        interval_sec=provision_retry_interval_sec,
                        next_retry_at=next_retry_at,
                        last_error=safe_err,
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="retry_waiting",
                        label=(
                            f"GPU 暂无库存，{provision_retry_interval_sec}s 后进行第 "
                            f"{attempt + 1} 次抢卡"
                        ),
                        detail=safe_err,
                        step_key="provision",
                        step_status="warning",
                        log_line=f"第 {attempt} 次分配未成功：{safe_err}",
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.provision_retrying",
                        {
                            "runtime_id": runtime_id,
                            "attempt": attempt,
                            "max_retries": provision_max_retries,
                            "retry_mode": provision_retry_mode,
                            "interval_sec": provision_retry_interval_sec,
                            "next_retry_at": next_retry_at,
                            "code": exc.code,
                            "message": safe_err,
                        },
                        runtime_id=runtime_id,
                    )
                    await asyncio.sleep(
                        float(provision_retry_interval_sec) * self._provision_retry_sleep_scale
                    )
                    attempt += 1
        finally:
            self._provision_progress.pop(runtime_id, None)

    async def _execute_lifecycle(
        self,
        *,
        runtime_id: str,
        expected_generation: int,
        session_name: str,
        gpu_type: GpuType,
        high_mem: bool,
        allow_fallback: bool,
        models: list[str],
        engines: set[str],
        comfy_port: int | None,
        tts_port: int | None,
        llm_port: int | None = None,
        warmup_models: bool = True,
        is_respawn: bool = False,
        keep_alive_policy: KeepAlivePolicy = "idle_reap",
        max_daily_respawns: int = 3,
        provision_retry_mode: ProvisionRetryMode = "fixed_count",
        provision_max_retries: int = 10,
        provision_retry_interval_sec: int = 15,
        launch_mode: LaunchMode = "standard",
        notebook_cells: list[NotebookCellDTO] | None = None,
        gdrive_enabled: bool = False,
        gdrive_folder: str = "ColabStudio",
        gdrive_sync_dirs: Sequence[str] | None = None,
        raise_on_error: bool,
    ) -> None:
        handle: RuntimeHandle | None = None
        tunnel: TunnelHandle | None = None
        sync_dirs_list = normalize_sync_dirs(gdrive_sync_dirs)
        bootstrap_loss_retries = 0
        max_bootstrap_loss_retries = (
            _MAX_BOOTSTRAP_SESSION_LOSS_RETRIES
            if (
                not is_respawn
                and (
                    keep_alive_policy == "auto_respawn"
                    or provision_retry_mode == "until_success"
                )
            )
            else 0
        )
        while True:
            handle = None
            tunnel = None
            try:
                handle = await self._provision_with_retries(
                    runtime_id=runtime_id,
                    expected_generation=expected_generation,
                    session_name=session_name,
                    gpu_type=gpu_type,
                    high_mem=high_mem,
                    allow_fallback=allow_fallback,
                    provision_retry_mode=provision_retry_mode,
                    provision_max_retries=provision_max_retries,
                    provision_retry_interval_sec=provision_retry_interval_sec,
                )
                if handle is None:
                    return
                eff_comfy = comfy_port if handle.ssh_available else None
                eff_tts = tts_port if handle.ssh_available else None
                eff_llm = llm_port if handle.ssh_available else None
                actual_variant = resolve_gpu_variant(
                    handle.gpu_type,
                    vram_total_gb=handle.vram_total_gb,
                    gpu_model_name=handle.gpu_model_name,
                )
                variant_key, eff_cu_hr, eff_vram_gb = await get_effective_gpu_variant_profile(
                    self._db, handle.gpu_type, gpu_variant=actual_variant
                )
                eff_model_name = handle.gpu_model_name.strip() or None
                if not await self.apply_status_update(
                    runtime_id,
                    expected_generation=expected_generation,
                    new_status="bootstrapping",
                    endpoint_id=handle.endpoint_id,
                    gpu_type=handle.gpu_type,
                    gpu_variant=variant_key,
                    gpu_model_name=eff_model_name,
                    cu_per_hour=eff_cu_hr,
                    vram_total_gb=handle.vram_total_gb or eff_vram_gb,
                    clear_ports=(not handle.ssh_available),
                    ssh_available=handle.ssh_available,
                ):
                    await self._cleanup_failed_lifecycle(runtime_id, handle, None)
                    return

                self._handles[runtime_id] = handle
                if runtime_id not in self._startup_progress:
                    self._init_startup_progress(
                        runtime_id,
                        launch_mode=launch_mode,
                        gdrive_enabled=gdrive_enabled,
                        has_ports=(
                            eff_comfy is not None or eff_tts is not None or eff_llm is not None
                        ),
                        gpu_type=handle.gpu_type,
                    )
                await self._record_startup_progress(
                    runtime_id,
                    phase="bootstrapping_env",
                    label=f"GPU 已就位（{variant_key}），进入环境启动阶段",
                    detail=(
                        f"{eff_model_name or variant_key} · "
                        f"{(handle.vram_total_gb or eff_vram_gb):.1f} GB · {eff_cu_hr:.2f} CU/hr · "
                        f"{handle.endpoint_id}"
                        + (" · 仅内核模式" if not handle.ssh_available else "")
                    ),
                    step_key="provision",
                    step_status="done",
                    log_line=(
                        f"✓ GPU 分配并校验通过：{variant_key} "
                        f"({eff_model_name or handle.gpu_type}, "
                        f"{(handle.vram_total_gb or eff_vram_gb):.1f} GB, {eff_cu_hr:.2f} CU/hr, "
                        f"{handle.endpoint_id})"
                    ),
                    force_publish=True,
                )
                await self._event_bus.publish(
                    "runtime.status",
                    {
                        "runtime_id": runtime_id, "status": "bootstrapping",
                        "endpoint_id": handle.endpoint_id, "gpu_type": handle.gpu_type,
                        "gpu_variant": variant_key, "gpu_model_name": eff_model_name,
                        "cu_per_hour": eff_cu_hr,
                        "vram_total_gb": handle.vram_total_gb or eff_vram_gb,
                        "ssh_available": handle.ssh_available,
                    },
                    runtime_id=runtime_id,
                )
                cells = list(notebook_cells or [])
                manifest = (
                    await self._build_comfy_manifest(models)
                    if ("comfyui" in engines or "llm" in engines or "tts" in engines)
                    else None
                )
                raw_secrets = await self._load_runtime_secrets_safe()
                runtime_secrets = self._filter_runtime_secrets(
                    raw_secrets, include_rclone=gdrive_enabled
                )

                if launch_mode == "notebook":
                    ipynb = notebook_to_ipynb(
                        runtime_id, cells, gdrive_folder=gdrive_folder,
                        gdrive_sync_dirs=sync_dirs_list,
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="staging_files",
                        label="正在上传启动脚本与笔记本",
                        detail="bootstrap_gpu.py / studio_startup.ipynb",
                        step_key="stage",
                        step_status="active",
                        force_publish=True,
                    )
                    await self._driver.stage_runtime_files(
                        handle,
                        engines=engines,
                        comfy_manifest=manifest,
                        runtime_secrets=runtime_secrets,
                        notebook_ipynb=ipynb,
                        on_progress=self._make_driver_progress_cb(
                            runtime_id, default_step_key="stage"
                        ),
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="staging_files",
                        label="启动脚本与笔记本上传完成",
                        step_key="stage",
                        step_status="done",
                        log_line="✓ 启动脚本与 studio_startup.ipynb 上传完成",
                        force_publish=True,
                    )
                    self._staged_runtimes.add(runtime_id)
                    if gdrive_enabled:
                        drive_st_nb = await self._mount_gdrive_nonblocking(
                            runtime_id, handle, gdrive_folder=gdrive_folder,
                            gdrive_sync_dirs=sync_dirs_list,
                            secrets_already_staged=True,
                        )
                        if drive_st_nb == "error" and (
                            _is_remote_session_lost_text(self._drive_errors.get(runtime_id) or "")
                            or await self._is_remote_endpoint_gone(handle)
                        ):
                            raise DriverError(
                                "remote_session_lost",
                                f"远端 Colab 会话 {handle.endpoint_id} 在挂载 Google Drive 期间"
                                "连接中断或已被回收。",
                                endpoint_id=handle.endpoint_id,
                            )
                    await self._run_startup_notebook_cells(
                        runtime_id, handle, cells=cells, gdrive_enabled=gdrive_enabled
                    )
                elif not handle.ssh_available:
                    if not cells:
                        cells = build_default_notebook_cells(
                            gdrive_folder=gdrive_folder,
                            sync_dirs=sync_dirs_list,
                            enable_comfy=("comfyui" in engines),
                            enable_llm=("llm" in engines),
                            enable_tts=("tts" in engines),
                        )
                        cells_raw = json.dumps(
                            [c.model_dump(mode="json") for c in cells],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        async with self._db.write_transaction() as conn:
                            cur = await conn.execute(
                                "UPDATE runtimes SET notebook_cells_json = ? "
                                "WHERE id = ? AND generation = ?",
                                (cells_raw, runtime_id, expected_generation),
                            )
                            await cur.close()
                    ipynb = notebook_to_ipynb(
                        runtime_id, cells, gdrive_folder=gdrive_folder,
                        gdrive_sync_dirs=sync_dirs_list,
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="staging_files",
                        label="SSH 受限，降级上传纯内核笔记本环境",
                        detail="studio_startup.ipynb",
                        step_key="stage",
                        step_status="active",
                        force_publish=True,
                    )
                    await self._driver.stage_runtime_files(
                        handle,
                        engines=engines,
                        comfy_manifest=manifest,
                        runtime_secrets=runtime_secrets,
                        notebook_ipynb=ipynb,
                        on_progress=self._make_driver_progress_cb(
                            runtime_id, default_step_key="stage"
                        ),
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="staging_files",
                        label="纯内核笔记本脚本上传完成",
                        step_key="stage",
                        step_status="done",
                        force_publish=True,
                    )
                    self._staged_runtimes.add(runtime_id)
                    if gdrive_enabled:
                        drive_st_deg = await self._mount_gdrive_nonblocking(
                            runtime_id, handle, gdrive_folder=gdrive_folder,
                            gdrive_sync_dirs=sync_dirs_list,
                            secrets_already_staged=True,
                        )
                        if drive_st_deg == "error" and (
                            _is_remote_session_lost_text(self._drive_errors.get(runtime_id) or "")
                            or await self._is_remote_endpoint_gone(handle)
                        ):
                            raise DriverError(
                                "remote_session_lost",
                                f"远端 Colab 会话 {handle.endpoint_id} 在挂载 Google Drive 期间"
                                "连接中断或已被回收。",
                                endpoint_id=handle.endpoint_id,
                            )
                    await self._event_bus.publish(
                        "runtime.ssh_degraded",
                        {
                            "runtime_id": runtime_id,
                            "endpoint_id": handle.endpoint_id,
                            "gpu_type": handle.gpu_type,
                            "message": (
                                "SSH 隧道不可用（/colab/ssh 握手受限），"
                                "已自动降级为纯 Kernel 笔记本模式保留 GPU 实例。"
                            ),
                        },
                        runtime_id=runtime_id,
                    )
                else:
                    drive_st_std: DriveMountStatus | None = None
                    if gdrive_enabled:
                        drive_st_std = await self._mount_gdrive_nonblocking(
                            runtime_id, handle, gdrive_folder=gdrive_folder,
                            gdrive_sync_dirs=sync_dirs_list,
                        )
                        if drive_st_std == "error" and (
                            _is_remote_session_lost_text(self._drive_errors.get(runtime_id) or "")
                            or await self._is_remote_endpoint_gone(handle)
                        ):
                            raise DriverError(
                                "remote_session_lost",
                                f"远端 Colab 会话 {handle.endpoint_id} 在挂载 Google Drive 期间"
                                "连接中断或已被回收。",
                                endpoint_id=handle.endpoint_id,
                            )
                    bootstrap_secrets = (
                        self._filter_runtime_secrets(runtime_secrets, include_rclone=False)
                        if drive_st_std == "mounted"
                        else runtime_secrets
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="staging_files",
                        label="正在上传运行脚本与配置清单",
                        step_key="stage",
                        step_status="active",
                        force_publish=True,
                    )
                    await self._driver.bootstrap(
                        handle,
                        models=models,
                        engines=engines,
                        warmup_models=warmup_models,
                        comfy_manifest=manifest,
                        runtime_secrets=bootstrap_secrets,
                        gdrive_folder=gdrive_folder if gdrive_enabled else None,
                        gdrive_sync_dirs=sync_dirs_list if gdrive_enabled else None,
                        on_progress=self._make_driver_progress_cb(
                            runtime_id, default_step_key="bootstrap"
                        ),
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="starting_services",
                        label="远程环境与推理服务初始化完成",
                        step_key="bootstrap",
                        step_status="done",
                        log_line="✓ 远程 bootstrap 初始化完成",
                        force_publish=True,
                    )
                    self._staged_runtimes.add(runtime_id)

                if eff_comfy is not None or eff_tts is not None or eff_llm is not None:
                    await self._record_startup_progress(
                        runtime_id,
                        phase="opening_tunnel",
                        label="正在建立 SSH 本地端口转发隧道并探测服务健康",
                        step_key="tunnel",
                        step_status="active",
                        force_publish=True,
                    )
                    tunnel = await self._driver.open_tunnel(
                        handle,
                        comfy_local_port=eff_comfy,
                        tts_local_port=eff_tts,
                        llm_local_port=eff_llm,
                        on_progress=self._make_driver_progress_cb(
                            runtime_id, default_step_key="tunnel"
                        ),
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="finalizing",
                        label="SSH 隧道与健康检查已通过，即将就绪",
                        step_key="tunnel",
                        step_status="done",
                        log_line="✓ SSH 端口转发隧道健康检查通过",
                        force_publish=True,
                    )
                if not await self.apply_status_update(
                    runtime_id,
                    expected_generation=expected_generation,
                    new_status="ready",
                    touch_last_activity=True,
                    set_ready_at=True,
                    clear_ports=(not handle.ssh_available),
                    ssh_available=handle.ssh_available,
                ):
                    await self._cleanup_failed_lifecycle(runtime_id, handle, tunnel)
                    return

                self._startup_progress.pop(runtime_id, None)
                self._startup_progress_last_pub_mono.pop(runtime_id, None)
                await self._reset_failure_counters(
                    runtime_id, expected_generation=expected_generation
                )
                if tunnel is not None:
                    self._persist_tunnel_handle(
                        runtime_id, tunnel, session_name=handle.session_name
                    )
                await self._event_bus.publish(
                    "runtime.ready",
                    {
                        "runtime_id": runtime_id, "endpoint_id": handle.endpoint_id,
                        "gpu_type": handle.gpu_type,
                        "comfy_local_port": eff_comfy, "tts_local_port": eff_tts,
                        "llm_local_port": eff_llm,
                        "ssh_available": handle.ssh_available,
                    },
                    runtime_id=runtime_id,
                )
                with contextlib.suppress(Exception):
                    await self._try_calibrate_live_gpu_rate(
                        runtime_id, handle.gpu_type, expected_generation=expected_generation
                    )
                if is_respawn:
                    dto = await self.get_runtime(runtime_id)
                    await self._event_bus.publish(
                        "runtime.respawned",
                        {
                            "runtime_id": runtime_id, "endpoint_id": handle.endpoint_id,
                            "gpu_type": handle.gpu_type,
                            "respawn_count": dto.respawn_count if dto is not None else 1,
                        },
                        runtime_id=runtime_id,
                    )
                return
            except GpuMismatchError as exc:
                if is_respawn and not raise_on_error:
                    await self._handle_respawn_failure(
                        runtime_id=runtime_id,
                        expected_generation=expected_generation,
                        safe_msg=redact_secrets(exc.message),
                        max_daily_respawns=max_daily_respawns,
                    )
                    return
                await self._mark_startup_failed(runtime_id, exc.message)
                await self.apply_status_update(
                    runtime_id,
                    expected_generation=expected_generation,
                    new_status="error",
                    endpoint_id=exc.endpoint_id,
                    error_message=exc.message,
                    clear_ports=True,
                    set_stopped_at=True,
                    bump_generation=True,
                )
                await self._event_bus.publish(
                    "runtime.error",
                    {
                        "runtime_id": runtime_id, "code": exc.code, "message": exc.message,
                        "requested_gpu": exc.requested_gpu, "actual_gpu": exc.actual_gpu,
                    },
                    runtime_id=runtime_id,
                )
                if raise_on_error:
                    raise _err(409, exc.code, exc.message, etype="conflict_error") from exc
                return
            except asyncio.CancelledError:
                if handle is not None and self._handles.get(runtime_id) is not handle:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            self._cleanup_failed_lifecycle(runtime_id, handle, tunnel)
                        )
                elif tunnel is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(self._driver.close_tunnel(tunnel))
                raise
            except Exception as exc:
                lost_ep = handle.endpoint_id if handle is not None else None
                remote_gone = (
                    handle is not None
                    and _is_remote_session_lost_error(exc)
                    and await self._is_remote_endpoint_gone(handle)
                )
                await self._cleanup_failed_lifecycle(runtime_id, handle, tunnel)
                is_drv = isinstance(exc, DriverError)
                code = (
                    "remote_session_lost"
                    if remote_gone
                    else (exc.code if isinstance(exc, DriverError) else "lifecycle_error")
                )
                raw_msg = exc.message if isinstance(exc, DriverError) else str(exc)
                if remote_gone and lost_ep:
                    if (
                        bootstrap_loss_retries < max_bootstrap_loss_retries
                        and not self._closed
                    ):
                        bootstrap_loss_retries += 1
                        wait_s = max(5, min(int(provision_retry_interval_sec), 15))
                        self._staged_runtimes.discard(runtime_id)
                        self._drive_errors.pop(runtime_id, None)
                        self._drive_auth_urls.pop(runtime_id, None)
                        self._startup_progress.pop(runtime_id, None)
                        self._startup_progress_last_pub_mono.pop(runtime_id, None)
                        self._init_startup_progress(
                            runtime_id,
                            launch_mode=launch_mode,
                            gdrive_enabled=gdrive_enabled,
                            has_ports=(
                                comfy_port is not None
                                or tts_port is not None
                                or llm_port is not None
                            ),
                            gpu_type=gpu_type,
                        )
                        reset_ok = await self.apply_status_update(
                            runtime_id,
                            expected_generation=expected_generation,
                            new_status="provisioning",
                            clear_endpoint=True,
                            drive_mount_status=("pending" if gdrive_enabled else None),
                        )
                        if not reset_ok:
                            return
                        retry_msg = (
                            f"远端 Colab 会话 {lost_ep} 在启动阶段被 Google Colab 上游回收或断开，"
                            f"{wait_s}s 后自动重新申请新实例"
                            f"（第 {bootstrap_loss_retries}/{max_bootstrap_loss_retries} 次恢复）"
                        )
                        await self._record_startup_progress(
                            runtime_id,
                            phase="retry_waiting",
                            label=(
                                f"远端实例被上游回收，{wait_s}s 后自动重新分配 "
                                f"({bootstrap_loss_retries}/{max_bootstrap_loss_retries})"
                            ),
                            detail=retry_msg,
                            step_key="provision",
                            step_status="warning",
                            log_line=f"⚠ {retry_msg}",
                            force_publish=True,
                        )
                        await self._event_bus.publish(
                            "runtime.provision_retrying",
                            {
                                "runtime_id": runtime_id,
                                "attempt": bootstrap_loss_retries,
                                "max_retries": max_bootstrap_loss_retries,
                                "retry_mode": provision_retry_mode,
                                "interval_sec": wait_s,
                                "next_retry_at": _format_iso(
                                    self._clock.now() + timedelta(seconds=wait_s)
                                ),
                                "code": "remote_session_lost",
                                "message": retry_msg,
                            },
                            runtime_id=runtime_id,
                        )
                        await asyncio.sleep(float(wait_s) * self._provision_retry_sleep_scale)
                        async with self._db.connection() as conn:
                            cur_row = await _fetch_one(
                                conn,
                                "SELECT status, generation FROM runtimes WHERE id = ? LIMIT 1",
                                (runtime_id,),
                            )
                        if (
                            self._closed
                            or cur_row is None
                            or str(cur_row["status"]) != "provisioning"
                            or int(cur_row["generation"]) != expected_generation
                        ):
                            return
                        continue
                    retry_suffix = (
                        f"（已自动重新申请 {bootstrap_loss_retries} 次仍失败）"
                        if bootstrap_loss_retries > 0
                        else ""
                    )
                    raw_msg = (
                        f"远端 Colab 会话 {lost_ep} 在启动阶段被 Google Colab 上游回收或断开"
                        f"{retry_suffix}，请点击「重试启动」或切换其他 GPU 型号。"
                    )
                safe_msg = redact_secrets(raw_msg)
                if is_respawn and not raise_on_error:
                    await self._handle_respawn_failure(
                        runtime_id=runtime_id,
                        expected_generation=expected_generation,
                        safe_msg=safe_msg,
                        max_daily_respawns=max_daily_respawns,
                    )
                    return
                await self._mark_startup_failed(runtime_id, safe_msg)
                await self.apply_status_update(
                    runtime_id,
                    expected_generation=expected_generation,
                    new_status="error",
                    error_message=safe_msg,
                    clear_ports=True,
                    set_stopped_at=True,
                    bump_generation=True,
                )
                await self._event_bus.publish(
                    "runtime.error",
                    {"runtime_id": runtime_id, "code": code, "message": safe_msg},
                    runtime_id=runtime_id,
                )
                if raise_on_error:
                    msg = raw_msg if (is_drv or remote_gone) else safe_msg
                    raise _err(
                        502 if (is_drv or remote_gone) else 500,
                        code,
                        msg,
                        etype="server_error",
                    ) from exc
                return

    async def stop_runtime(
        self,
        runtime_id: str,
        *,
        reason: str = "admin_requested",
        expected_generation: int | None = None,
    ) -> RuntimeDTO:
        validate_slug(runtime_id, field_name="runtime_id")
        endpoint_id: str | None = None
        fallback_respawns = 0
        sel_sql = "SELECT * FROM runtimes WHERE id = ? LIMIT 1"
        async with self._db.write_transaction() as conn:
            row = await _fetch_one(conn, sel_sql, (runtime_id,))
            if row is None:
                raise _err(
                    404, "runtime_not_found", f"Runtime '{runtime_id}' not found",
                    etype="not_found_error",
                )
            cols = frozenset(row.keys())
            was_ready = str(row["status"]) == "ready"
            gdrive_enabled_row = bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False
            comfy_port_row = (
                int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
            )
            endpoint_id = str(row["endpoint_id"]) if row["endpoint_id"] else None
            fallback_respawns = int(row["respawn_count"] or 0) if "respawn_count" in cols else 0
            if str(row["status"]) in {"stopped", "error"}:
                return self._row_to_dto(row)
            if expected_generation is not None and int(row["generation"]) != expected_generation:
                return self._row_to_dto(row)
            await conn.execute(
                "UPDATE runtimes SET status = 'stopping', generation = generation + 1, "
                "updated_at = ? WHERE id = ?",
                (_format_iso(self._clock.now()), runtime_id),
            )

        await self._event_bus.publish(
            "runtime.stopping", {"runtime_id": runtime_id, "reason": reason}, runtime_id=runtime_id
        )
        self._abort_drive_mount(runtime_id)
        task = self._lifecycle_tasks.pop(runtime_id, None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # Bounded final Google Drive flush before graceful VM teardown (never blocks stop on error)
        flush_handle = self._handles.get(runtime_id)
        if (
            was_ready
            and gdrive_enabled_row
            and (endpoint_id or flush_handle is not None)
            and reason not in {"remote_session_lost", "emergency_stop"}
        ):
            if flush_handle is None and endpoint_id is not None:
                flush_handle = RuntimeHandle(
                    endpoint_id=endpoint_id,
                    gpu_type=cast(GpuType, str(row["gpu_type"])),
                    requested_gpu_type=cast(
                        GpuType, str(row["requested_gpu_type"] or row["gpu_type"])
                    ),
                    high_mem=bool(row["high_mem"]),
                    vram_total_gb=float(row["vram_total_gb"] or 0.0),
                    session_name=(
                        f"{runtime_id}_r{fallback_respawns}"
                        if fallback_respawns > 0
                        else runtime_id
                    ),
                    ssh_available=(
                        bool(row["ssh_available"])
                        if "ssh_available" in cols and row["ssh_available"] is not None
                        else True
                    ),
                )
            if flush_handle is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self._flush_runtime_gdrive_remote(
                            runtime_id,
                            flush_handle,
                            comfy_local_port=comfy_port_row,
                            include_models=False,
                            timeout_sec=20.0,
                        ),
                        timeout=25.0,
                    )

        async with self._get_tunnel_lock(runtime_id):
            tunnel = self._unpersist_tunnel_handle(runtime_id)
            if tunnel is not None:
                with contextlib.suppress(Exception):
                    await self._driver.close_tunnel(tunnel)

        handle = self._handles.pop(runtime_id, None)
        fallback_sess = (
            f"{runtime_id}_r{fallback_respawns}" if fallback_respawns > 0 else runtime_id
        )
        session_name = handle.session_name if handle is not None else fallback_sess
        effective_ep = endpoint_id or (handle.endpoint_id if handle is not None else None)
        session_probe_failed = False
        if effective_ep is None and session_name:
            try:
                remote_list = await self._driver.list_remote_sessions()
                matched_sess = next(
                    (s for s in remote_list if s.session_name == session_name),
                    None,
                )
                if matched_sess is not None:
                    effective_ep = matched_sess.endpoint_id
            except Exception as exc:
                session_probe_failed = True
                logger.warning(
                    "Remote session lookup by session_name failed for %s: %s",
                    session_name,
                    redact_secrets(str(exc)),
                )
        if effective_ep is not None:
            with contextlib.suppress(Exception):
                await self._driver.stop(endpoint_id=effective_ep, session_name=session_name)
            try:
                remaining = await self._driver.list_remote_sessions()
                for rem_s in remaining:
                    if rem_s.endpoint_id == effective_ep or (
                        session_name and rem_s.session_name == session_name
                    ):
                        await self._driver.unassign_endpoint(rem_s.endpoint_id)
            except Exception as exc:
                logger.warning(
                    "Post-stop remote check failed %s: %s", effective_ep, redact_secrets(str(exc))
                )
            if session_name:
                with contextlib.suppress(Exception):
                    await self._driver.remove_local_session(session_name)
        elif session_name:
            # No endpoint_id recorded yet (e.g. cancelled mid-provision): clean up by session_name.
            is_mock_drv = type(self._driver).__name__ == "MockColabDriver"
            if session_probe_failed or not is_mock_drv:
                with contextlib.suppress(Exception):
                    await self._driver.stop(endpoint_id=session_name, session_name=session_name)
            with contextlib.suppress(Exception):
                await self._driver.remove_local_session(session_name)

        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET status = 'stopped', comfy_local_port = NULL, "
                "tts_local_port = NULL, llm_local_port = NULL, stopped_at = ?, updated_at = ?, "
                "generation = generation + 1 WHERE id = ?",
                (now_iso, now_iso, runtime_id),
            )
            final_row = await _fetch_one(conn, sel_sql, (runtime_id,))

        self._clear_runtime_caches(runtime_id)
        await self._event_bus.publish(
            "runtime.stopped",
            {"runtime_id": runtime_id, "endpoint_id": effective_ep, "reason": reason},
            runtime_id=runtime_id,
        )
        if final_row is None:
            raise _err(
                404, "runtime_not_found", f"Runtime '{runtime_id}' not found",
                etype="not_found_error",
            )
        return self._row_to_dto(final_row)

    async def delete_runtime_record(self, runtime_id: str) -> dict[str, Any]:
        validate_slug(runtime_id, field_name="runtime_id")
        async with self._db.write_transaction() as conn:
            sql = "SELECT status FROM runtimes WHERE id = ? LIMIT 1"
            row = await _fetch_one(conn, sql, (runtime_id,))
            if row is None:
                raise _err(
                    404, "runtime_not_found", f"未找到实例 '{runtime_id}'",
                    etype="not_found_error",
                )
            if str(row["status"]) in ACTIVE_RUNTIME_STATUSES:
                raise _err(
                    409,
                    "runtime_still_active",
                    "只能移除已停止或异常状态的实例记录，请先停止该实例。",
                    etype="conflict_error",
                )
            await conn.execute("DELETE FROM runtimes WHERE id = ?", (runtime_id,))
        self._clear_runtime_caches(runtime_id)
        self._tunnel_locks.pop(runtime_id, None)
        await self._event_bus.publish(
            "runtime.deleted", {"runtime_id": runtime_id}, runtime_id=runtime_id
        )
        return {"deleted": True, "runtime_id": runtime_id}

    async def prune_inactive_runtimes(self) -> dict[str, Any]:
        async with self._db.write_transaction() as conn:
            sql = "SELECT id FROM runtimes WHERE status IN ('stopped', 'error')"
            rows = await _fetch_all(conn, sql)
            ids = [str(r["id"]) for r in rows]
            if ids:
                await conn.execute("DELETE FROM runtimes WHERE status IN ('stopped', 'error')")
        for dead_id in ids:
            self._clear_runtime_caches(dead_id)
            self._tunnel_locks.pop(dead_id, None)
        if ids:
            await self._event_bus.publish(
                "runtime.pruned", {"deleted_count": len(ids), "deleted_runtime_ids": ids}
            )
        return {"deleted_count": len(ids), "deleted_runtime_ids": ids}

    async def touch_activity(self, runtime_id: str) -> None:
        validate_slug(runtime_id, field_name="runtime_id")
        now_dt = self._clock.now()
        self._last_activity_at_mem[runtime_id] = now_dt
        now_iso = _format_iso(now_dt)
        async with self._db.write_transaction() as conn:
            await conn.execute(
                f"UPDATE runtimes SET last_activity_at = ?, updated_at = ? "
                f"WHERE id = ? AND status IN ({_ACTIVE_PH})",
                (now_iso, now_iso, runtime_id, *ACTIVE_RUNTIME_STATUSES),
            )

    def _schedule_touch_activity(self, runtime_id: str) -> None:
        now_dt = self._clock.now()
        self._last_activity_at_mem[runtime_id] = now_dt
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _persist() -> None:
            if self._closed:
                return
            with contextlib.suppress(Exception):
                await self.touch_activity(runtime_id)

        task = loop.create_task(_persist(), name=f"cms-touch-{runtime_id}")
        self._activity_touch_tasks.add(task)
        task.add_done_callback(self._activity_touch_tasks.discard)

    def get_inflight_count(self, engine: str, runtime_id: str) -> int:
        return self._inflight_counts.get((engine, runtime_id), 0)

    def get_runtime_total_inflight(self, runtime_id: str) -> int:
        return sum(
            cnt
            for (_eng, rid), cnt in self._inflight_counts.items()
            if rid == runtime_id and cnt > 0
        )

    @contextlib.contextmanager
    def track_inflight(self, engine: str, runtime_id: str) -> Iterator[None]:
        key = (engine, runtime_id)
        self._inflight_counts[key] = self._inflight_counts.get(key, 0) + 1
        self._schedule_touch_activity(runtime_id)
        try:
            yield
        finally:
            rem = self._inflight_counts.get(key, 0) - 1
            if rem > 0:
                self._inflight_counts[key] = rem
            else:
                self._inflight_counts.pop(key, None)
            self._schedule_touch_activity(runtime_id)

    def _sort_candidates_least_busy(
        self,
        dtos: list[RuntimeDTO],
        *,
        engine: str,
        prefer_standalone_comfy: bool = False,
    ) -> list[RuntimeDTO]:
        """Least-Busy + MRU hot-machine packing: fan out under concurrency, pack when idle."""
        def _sort_key(d: RuntimeDTO) -> tuple[int, int, float, float]:
            inflight = self.get_inflight_count(engine, d.id)
            standalone_prio = (
                0 if (prefer_standalone_comfy and d.instance_mode == "standalone_comfy") else 1
            )
            try:
                last_act_ts = -_parse_iso(d.last_activity_at).timestamp()
            except Exception:
                last_act_ts = 0.0
            try:
                created_ts = -_parse_iso(d.created_at).timestamp()
            except Exception:
                created_ts = 0.0
            return (inflight, standalone_prio, last_act_ts, created_ts)

        return sorted(dtos, key=_sort_key)

    async def resolve_ready_runtime(
        self,
        model_id: str,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> RuntimeDTO | None:
        allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
        if allowed_set is not None and not allowed_set:
            return None
        async with self._db.connection() as conn:
            if runtime_id is not None:
                validate_slug(runtime_id, field_name="runtime_id")
                if allowed_set is not None and runtime_id not in allowed_set:
                    return None
                row = await _fetch_one(
                    conn,
                    "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' LIMIT 1",
                    (runtime_id,),
                )
                if row is None:
                    return None
                dto = self._row_to_dto(row)
                return dto if model_id in dto.models else None
            rows = await _fetch_all(
                conn,
                "SELECT * FROM runtimes WHERE status = 'ready' "
                "ORDER BY last_activity_at DESC, created_at DESC",
            )
        candidates = [
            dto
            for r in rows
            if (allowed_set is None or str(r["id"]) in allowed_set)
            and model_id in (dto := self._row_to_dto(r)).models
        ]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        cat = await get_effective_catalog(self._db)
        spec = next((m for m in cat.models if m.id == model_id), None)
        engine = (
            "llm"
            if spec is not None and spec.engine == "llm"
            else ("tts" if spec is not None and spec.engine == "tts" else "comfy")
        )
        return self._sort_candidates_least_busy(candidates, engine=engine)[0]

    async def resolve_ready_comfy_runtime(
        self,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> RuntimeDTO | None:
        allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
        if allowed_set is not None and not allowed_set:
            return None
        async with self._db.connection() as conn:
            if runtime_id is not None:
                validate_slug(runtime_id, field_name="runtime_id")
                if allowed_set is not None and runtime_id not in allowed_set:
                    return None
                row = await _fetch_one(
                    conn,
                    "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' "
                    "AND comfy_local_port IS NOT NULL LIMIT 1",
                    (runtime_id,),
                )
                return self._row_to_dto(row) if row is not None else None
            rows = await _fetch_all(
                conn,
                "SELECT * FROM runtimes WHERE status = 'ready' "
                "AND comfy_local_port IS NOT NULL "
                "ORDER BY CASE WHEN instance_mode = 'standalone_comfy' THEN 0 ELSE 1 END ASC, "
                "last_activity_at DESC, created_at DESC",
            )
        dtos = [
            self._row_to_dto(r)
            for r in rows
            if allowed_set is None or str(r["id"]) in allowed_set
        ]
        if not dtos:
            return None
        return self._sort_candidates_least_busy(
            dtos, engine="comfy", prefer_standalone_comfy=True
        )[0]

    async def resolve_ready_llm_runtime(
        self,
        model_id: str | None = None,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> tuple[RuntimeDTO, str] | None:
        allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
        if allowed_set is not None and not allowed_set:
            return None
        raw_mid = (model_id or "").strip()
        is_auto = (not raw_mid) or raw_mid.lower() == "auto"
        is_mock = self._settings.driver_mode == "mock"
        async with self._db.connection() as conn:
            if runtime_id is not None:
                validate_slug(runtime_id, field_name="runtime_id")
                if allowed_set is not None and runtime_id not in allowed_set:
                    return None
                sql = (
                    "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' LIMIT 1"
                    if is_mock
                    else "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' "
                    "AND llm_local_port IS NOT NULL LIMIT 1"
                )
                row = await _fetch_one(conn, sql, (runtime_id,))
                rows = [row] if row is not None else []
            else:
                sql = (
                    "SELECT * FROM runtimes WHERE status = 'ready' "
                    "ORDER BY last_activity_at DESC, created_at DESC"
                    if is_mock
                    else "SELECT * FROM runtimes WHERE status = 'ready' "
                    "AND llm_local_port IS NOT NULL "
                    "ORDER BY last_activity_at DESC, created_at DESC"
                )
                rows = await _fetch_all(conn, sql)
        if not rows:
            return None
        cat = await get_effective_catalog(self._db)
        llm_ids = {m.id for m in cat.models if m.engine == "llm"}
        candidates: list[RuntimeDTO] = []
        for row in rows:
            if allowed_set is not None and str(row["id"]) not in allowed_set:
                continue
            dto = self._row_to_dto(row)
            has_llm = any(m in llm_ids for m in dto.models) or (
                dto.llm_local_port is not None and not dto.models
            )
            if not has_llm:
                continue
            if not is_auto and raw_mid not in dto.models:
                continue
            candidates.append(dto)
        if not candidates:
            return None
        chosen = self._sort_candidates_least_busy(candidates, engine="llm")[0]
        if not is_auto:
            return chosen, raw_mid
        resolved_model = (
            next((m for m in chosen.models if m in llm_ids), None)
            or (chosen.models[0] if chosen.models else "default")
        )
        return chosen, resolved_model

    @contextlib.asynccontextmanager
    async def reserve_ready_comfy_runtime(
        self,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> AsyncIterator[RuntimeDTO | None]:
        """Atomically select the least-busy ready ComfyUI runtime and reserve an inflight slot."""
        rt = await self.resolve_ready_comfy_runtime(
            runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
        )
        if rt is None:
            yield None
            return
        # Synchronous slot increment right after DB read prevents concurrent asyncio races.
        try:
            with self.track_inflight("comfy", rt.id):
                yield rt
        finally:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.touch_activity(rt.id)

    @contextlib.asynccontextmanager
    async def reserve_ready_llm_runtime(
        self,
        model_id: str | None = None,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> AsyncIterator[tuple[RuntimeDTO, str] | None]:
        """Atomically select the least-busy ready LLM runtime and reserve an inflight slot."""
        resolved = await self.resolve_ready_llm_runtime(
            model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
        )
        if resolved is None:
            yield None
            return
        rt, eff_model = resolved
        try:
            with self.track_inflight("llm", rt.id):
                yield (rt, eff_model)
        finally:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.touch_activity(rt.id)

    async def resolve_ready_tts_runtime(
        self,
        model_id: str | None = None,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> tuple[RuntimeDTO, str] | None:
        allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
        if allowed_set is not None and not allowed_set:
            return None
        raw_mid = (model_id or "").strip()
        is_auto = (not raw_mid) or raw_mid.lower() == "auto"
        is_mock = self._settings.driver_mode == "mock"
        async with self._db.connection() as conn:
            if runtime_id is not None:
                validate_slug(runtime_id, field_name="runtime_id")
                if allowed_set is not None and runtime_id not in allowed_set:
                    return None
                sql = (
                    "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' LIMIT 1"
                    if is_mock
                    else "SELECT * FROM runtimes WHERE id = ? AND status = 'ready' "
                    "AND tts_local_port IS NOT NULL LIMIT 1"
                )
                row = await _fetch_one(conn, sql, (runtime_id,))
                rows = [row] if row is not None else []
            else:
                sql = (
                    "SELECT * FROM runtimes WHERE status = 'ready' "
                    "ORDER BY last_activity_at DESC, created_at DESC"
                    if is_mock
                    else "SELECT * FROM runtimes WHERE status = 'ready' "
                    "AND tts_local_port IS NOT NULL "
                    "ORDER BY last_activity_at DESC, created_at DESC"
                )
                rows = await _fetch_all(conn, sql)
        if not rows:
            return None
        cat = await get_effective_catalog(self._db)
        tts_ids = {m.id for m in cat.models if m.engine == "tts" or m.kind == "audio"}
        candidates: list[RuntimeDTO] = []
        for row in rows:
            if allowed_set is not None and str(row["id"]) not in allowed_set:
                continue
            dto = self._row_to_dto(row)
            has_tts = any(m in tts_ids for m in dto.models) or (
                dto.tts_local_port is not None and not dto.models
            )
            if not has_tts:
                continue
            if not is_auto and raw_mid not in dto.models:
                continue
            candidates.append(dto)
        if not candidates:
            return None
        chosen = self._sort_candidates_least_busy(candidates, engine="tts")[0]
        if not is_auto:
            return chosen, raw_mid
        resolved_model = (
            next((m for m in chosen.models if m in tts_ids), None)
            or (chosen.models[0] if chosen.models else "qwen3-tts")
        )
        return chosen, resolved_model

    @contextlib.asynccontextmanager
    async def reserve_ready_tts_runtime(
        self,
        model_id: str | None = None,
        runtime_id: str | None = None,
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> AsyncIterator[tuple[RuntimeDTO, str] | None]:
        """Atomically select the least-busy ready TTS runtime and reserve an inflight slot."""
        resolved = await self.resolve_ready_tts_runtime(
            model_id=model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
        )
        if resolved is None:
            yield None
            return
        rt, eff_model = resolved
        try:
            with self.track_inflight("tts", rt.id):
                yield (rt, eff_model)
        finally:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.touch_activity(rt.id)

    @contextlib.asynccontextmanager
    async def reserve_ready_runtime(
        self,
        model_id: str,
        *,
        engine: str,
        runtime_id: str | None = None,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> AsyncIterator[RuntimeDTO | None]:
        """Atomically select the least-busy runtime for model_id and reserve an inflight slot."""
        rt = await self.resolve_ready_runtime(
            model_id, runtime_id=runtime_id, allowed_runtime_ids=allowed_runtime_ids
        )
        if rt is None:
            yield None
            return
        try:
            with self.track_inflight(engine, rt.id):
                yield rt
        finally:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.touch_activity(rt.id)

    async def list_ready_models(self) -> list[tuple[str, RuntimeDTO]]:
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT * FROM runtimes WHERE status = 'ready' "
                "ORDER BY last_activity_at DESC, created_at DESC",
            )
        return [(mid, dto) for r in rows for dto in (self._row_to_dto(r),) for mid in dto.models]

    async def reap_expired_runtimes(self) -> list[str]:
        """Stop expired idle_reap runtimes and stuck provisioning/bootstrapping past ceiling."""
        now = self._clock.now()
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT id, status, generation, idle_timeout_sec, hard_ceiling_sec, "
                "last_activity_at, created_at, updated_at, keep_alive_policy, ready_at, "
                "provision_retry_mode, consecutive_failures FROM runtimes "
                "WHERE status IN ('provisioning', 'bootstrapping', 'ready')",
            )
        to_stop: list[tuple[str, str, int]] = []
        for row in rows:
            cols = frozenset(row.keys())
            rid, status = str(row["id"]), str(row["status"])
            gen = int(row["generation"])
            keep_alive = str(row["keep_alive_policy"] or "idle_reap")
            retry_mode = (
                str(row["provision_retry_mode"])
                if "provision_retry_mode" in cols and row["provision_retry_mode"]
                else "fixed_count"
            )
            failures = (
                int(row["consecutive_failures"])
                if "consecutive_failures" in cols and row["consecutive_failures"] is not None
                else 0
            )
            ceiling = int(row["hard_ceiling_sec"])
            if status in ("provisioning", "bootstrapping"):
                if status == "provisioning" and retry_mode == "until_success":
                    t = self._lifecycle_tasks.get(rid)
                    if t is not None and not t.done():
                        continue
                if status == "provisioning" and keep_alive == "auto_respawn" and failures > 0:
                    continue
                phase_base_raw = (
                    row["updated_at"]
                    if "updated_at" in cols and row["updated_at"]
                    else row["created_at"]
                )
                phase_age_sec = (now - _parse_iso(str(phase_base_raw))).total_seconds()
                if phase_age_sec >= ceiling:
                    to_stop.append((rid, "hard_ceiling_reached", gen))
                continue
            if keep_alive in {"manual_sticky", "auto_respawn"}:
                continue
            ready_at_raw = row["ready_at"] if "ready_at" in cols else None
            ceiling_base = str(ready_at_raw) if ready_at_raw else str(row["created_at"])
            age_sec = (now - _parse_iso(ceiling_base)).total_seconds()
            db_last_act = _parse_iso(str(row["last_activity_at"]))
            mem_last_act = self._last_activity_at_mem.get(rid)
            eff_last_act = (
                max(db_last_act, mem_last_act) if mem_last_act is not None else db_last_act
            )
            idle_sec = (now - eff_last_act).total_seconds()
            if age_sec >= ceiling:
                to_stop.append((rid, "hard_ceiling_reached", gen))
            elif (
                status == "ready"
                and idle_sec >= int(row["idle_timeout_sec"])
                and self.get_runtime_total_inflight(rid) == 0
            ):
                to_stop.append((rid, "idle_timeout_expired", gen))

        stopped: list[str] = []
        for rid, reason, expected_gen in to_stop:
            try:
                dto = await self.stop_runtime(
                    rid, reason=reason, expected_generation=expected_gen
                )
                if dto.status == "stopped":
                    stopped.append(rid)
            except Exception as exc:
                logger.warning("Failed auto-stopping expired runtime %s: %s", rid, exc)
        return stopped

    async def check_and_heal_runtimes(self) -> dict[str, list[str]]:
        """Two-tier self-healing: reconnect dropped SSH tunnels or respawn lost VMs."""
        results: dict[str, list[str]] = {
            "reconnected": [], "respawned": [], "halted": [], "stopped": [],
        }
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                "SELECT * FROM runtimes WHERE status = 'ready' OR (status = 'provisioning' "
                "AND keep_alive_policy = 'auto_respawn') "
                "ORDER BY created_at ASC",
            )

        for row in rows:
            rid = str(row["id"])
            if (t := self._lifecycle_tasks.get(rid)) is not None and not t.done():
                continue
            cols = frozenset(row.keys())
            status, gen = str(row["status"]), int(row["generation"])
            keep_alive = cast(KeepAlivePolicy, str(row["keep_alive_policy"] or "idle_reap"))
            warmup = bool(row["warmup_models"])
            respawns, failures = int(row["respawn_count"]), int(row["consecutive_failures"])
            max_respawns = int(row["max_daily_respawns"])
            cu_floor = float(row["min_balance_cu_floor"])
            comfy_raw = row["comfy_local_port"]
            comfy_port = int(comfy_raw) if comfy_raw is not None else None
            tts_port = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None
            llm_raw = row["llm_local_port"] if "llm_local_port" in cols else None
            llm_port = int(llm_raw) if llm_raw is not None else None
            gpu = cast(GpuType, str(row["gpu_type"]))
            req_gpu = cast(GpuType, str(row["requested_gpu_type"] or row["gpu_type"]))
            high_mem = bool(row["high_mem"])
            old_ep = str(row["endpoint_id"]) if row["endpoint_id"] else None
            models = _parse_models_json(row["models_json"])
            ssh_avail = (
                bool(row["ssh_available"])
                if "ssh_available" in cols and row["ssh_available"] is not None
                else True
            )

            handle = self._handles.get(rid)
            if handle is None and old_ep:
                handle = RuntimeHandle(
                    endpoint_id=old_ep, gpu_type=gpu, requested_gpu_type=req_gpu,
                    high_mem=high_mem, vram_total_gb=float(row["vram_total_gb"]),
                    session_name=f"{rid}_r{respawns}" if respawns > 0 else rid,
                    ssh_available=ssh_avail,
                )
            elif handle is not None and not ssh_avail:
                handle.ssh_available = False

            # Backfill legacy records where endpoint_id fell back to runtime_id.
            if handle is not None and old_ep == rid and handle.session_name:
                with contextlib.suppress(Exception):
                    remote_list = await self._driver.list_remote_sessions()
                    matched = next(
                        (
                            s
                            for s in remote_list
                            if s.session_name == handle.session_name and s.endpoint_id != old_ep
                        ),
                        None,
                    )
                    if matched is not None:
                        async with self._db.write_transaction() as conn:
                            await conn.execute(
                                "UPDATE runtimes SET endpoint_id = ?, updated_at = ? "
                                "WHERE id = ? AND generation = ?",
                                (matched.endpoint_id, _format_iso(self._clock.now()), rid, gen),
                            )
                        handle.endpoint_id = matched.endpoint_id
                        old_ep = matched.endpoint_id

            is_retry = status == "provisioning"
            has_ports = (
                comfy_port is not None or tts_port is not None or llm_port is not None
            )
            needs_tunnel = bool(handle is not None and handle.ssh_available and has_ports)
            if not is_retry and handle is not None and not needs_tunnel:
                try:
                    remote_sessions = await self._driver.list_remote_sessions()
                except Exception as exc:
                    logger.warning(
                        "Remote session probe failed for non-tunnel runtime %s (skipping): %s",
                        rid,
                        redact_secrets(str(exc)),
                    )
                    continue
                remote_alive = any(
                    s.endpoint_id == handle.endpoint_id
                    or (handle.session_name and s.session_name == handle.session_name)
                    for s in remote_sessions
                )
                if remote_alive:
                    self._handles[rid] = handle
                    with contextlib.suppress(Exception):
                        await self._try_calibrate_live_gpu_rate(
                            rid, gpu, expected_generation=gen
                        )
                    continue
            elif not is_retry and handle is not None:
                skip_to_next_runtime = False
                async with self._get_tunnel_lock(rid):
                    latest_row = await self._load_runtime_row_optional(rid)
                    if (
                        latest_row is None
                        or str(latest_row["status"]) != "ready"
                        or int(latest_row["generation"]) != gen
                    ):
                        skip_to_next_runtime = True
                    else:
                        lcols = frozenset(latest_row.keys())
                        comfy_port = (
                            int(latest_row["comfy_local_port"])
                            if latest_row["comfy_local_port"] is not None
                            else None
                        )
                        tts_port = (
                            int(latest_row["tts_local_port"])
                            if latest_row["tts_local_port"] is not None
                            else None
                        )
                        llm_port = (
                            int(latest_row["llm_local_port"])
                            if "llm_local_port" in lcols
                            and latest_row["llm_local_port"] is not None
                            else None
                        )
                        cur_tun = self._try_adopt_runtime_tunnel(
                            rid,
                            handle,
                            comfy_local_port=comfy_port,
                            tts_local_port=tts_port,
                            llm_local_port=llm_port,
                        )
                        try:
                            health = await self._driver.check_health_detailed(
                                handle,
                                cur_tun,
                                comfy_local_port=comfy_port,
                                tts_local_port=tts_port,
                                llm_local_port=llm_port,
                            )
                        except Exception as exc:
                            logger.warning(
                                "Health probe failed for runtime %s (skipping sweep): %s",
                                rid,
                                redact_secrets(str(exc)),
                            )
                            skip_to_next_runtime = True
                        else:
                            if health.remote_alive and health.tunnel_alive:
                                if rid not in self._tunnels:
                                    active_map = getattr(self._driver, "active_tunnels", None)
                                    adopted_tun = (
                                        active_map.get(handle.endpoint_id)
                                        if isinstance(active_map, dict)
                                        else None
                                    )
                                    if not isinstance(adopted_tun, TunnelHandle):
                                        adopted_tun = TunnelHandle(
                                            endpoint_id=handle.endpoint_id,
                                            comfy_local_port=comfy_port,
                                            tts_local_port=tts_port,
                                            llm_local_port=llm_port,
                                            session_name=handle.session_name,
                                        )
                                    self._tunnels[rid] = adopted_tun
                                self._handles[rid] = handle
                                self._tier1_reconnect_failures.pop(rid, None)
                                self._tier1_reconnect_not_before.pop(rid, None)
                                with contextlib.suppress(Exception):
                                    await self._try_calibrate_live_gpu_rate(
                                        rid, gpu, expected_generation=gen
                                    )
                                skip_to_next_runtime = True
                            elif health.remote_alive and not health.tunnel_alive:
                                now_t1 = self._clock.now()
                                not_before = self._tier1_reconnect_not_before.get(rid)
                                if not_before is not None and now_t1 < not_before:
                                    skip_to_next_runtime = True
                                else:
                                    if (dead := self._unpersist_tunnel_handle(rid)) is not None:
                                        with contextlib.suppress(Exception):
                                            await self._driver.close_tunnel(dead)
                                    try:
                                        new_tun = await self._driver.open_tunnel(
                                            handle,
                                            comfy_local_port=comfy_port,
                                            tts_local_port=tts_port,
                                            llm_local_port=llm_port,
                                        )
                                    except Exception as exc:
                                        err_txt = redact_secrets(str(exc))
                                        t1_fails = self._tier1_reconnect_failures.get(rid, 0) + 1
                                        self._tier1_reconnect_failures[rid] = t1_fails
                                        cooldown_sec = (
                                            min(60, 30 + (t1_fails - 1) * 15)
                                            if _is_ssh_already_active_429(err_txt)
                                            else 0
                                        )
                                        if cooldown_sec > 0:
                                            self._tier1_reconnect_not_before[rid] = (
                                                now_t1 + timedelta(seconds=cooldown_sec)
                                            )
                                        logger.warning(
                                            "Tier-1 reconnect failed %s (%d/%d, cooldown=%ds): %s",
                                            rid,
                                            t1_fails,
                                            _TIER1_MAX_RECONNECT_ATTEMPTS,
                                            cooldown_sec,
                                            err_txt,
                                        )
                                        if t1_fails < _TIER1_MAX_RECONNECT_ATTEMPTS:
                                            skip_to_next_runtime = True
                                        else:
                                            self._tier1_reconnect_failures.pop(rid, None)
                                            self._tier1_reconnect_not_before.pop(rid, None)
                                            logger.warning(
                                                "Tier-1 reconnect exhausted for %s; "
                                                "escalating to Tier-2",
                                                rid,
                                            )
                                    else:
                                        post_row = await self._load_runtime_row_optional(rid)
                                        if (
                                            post_row is None
                                            or str(post_row["status"]) != "ready"
                                            or int(post_row["generation"]) != gen
                                        ):
                                            with contextlib.suppress(Exception):
                                                await self._driver.close_tunnel(new_tun)
                                            skip_to_next_runtime = True
                                        else:
                                            self._persist_tunnel_handle(
                                                rid, new_tun, session_name=handle.session_name
                                            )
                                            self._handles[rid] = handle
                                            self._tier1_reconnect_failures.pop(rid, None)
                                            self._tier1_reconnect_not_before.pop(rid, None)
                                            await self._reset_failure_counters(
                                                rid, expected_generation=gen
                                            )
                                            await self._event_bus.publish(
                                                "runtime.tunnel_reconnected",
                                                {
                                                    "runtime_id": rid,
                                                    "endpoint_id": handle.endpoint_id,
                                                    "comfy_local_port": comfy_port,
                                                    "tts_local_port": tts_port,
                                                    "llm_local_port": llm_port,
                                                },
                                                runtime_id=rid,
                                            )
                                            results["reconnected"].append(rid)
                                            skip_to_next_runtime = True
                            else:
                                if (dead := self._unpersist_tunnel_handle(rid)) is not None:
                                    with contextlib.suppress(Exception):
                                        await self._driver.close_tunnel(dead)
                if skip_to_next_runtime:
                    continue

            if (dead := self._unpersist_tunnel_handle(rid)) is not None:
                with contextlib.suppress(Exception):
                    await self._driver.close_tunnel(dead)
            self._handles.pop(rid, None)

            if keep_alive != "auto_respawn":
                with contextlib.suppress(Exception):
                    await self.stop_runtime(rid, reason="remote_session_lost")
                    results["stopped"].append(rid)
                continue

            now = self._clock.now()
            now_iso = _format_iso(now)
            win_k = "respawn_window_started_at"
            win_str = str(row[win_k]) if win_k in cols and row[win_k] else None
            if win_str and (now - _parse_iso(win_str)).total_seconds() >= _RESPAWN_WINDOW_SEC:
                respawns, win_str = 0, now_iso
            win_str = win_str or now_iso

            halt_reason: str | None = None
            balance_cu: float | None = None
            if failures >= 3:
                halt_reason = "consecutive_failures_limit"
            elif max_respawns <= 0 or respawns > max_respawns or (
                not is_retry and respawns >= max_respawns
            ):
                halt_reason = "max_daily_respawns_reached"
            else:
                try:
                    balance_cu = (await self._driver.get_usage()).balance_cu
                except Exception as exc:
                    logger.warning("Usage check failed before respawn for %s: %s", rid, exc)
                if balance_cu is not None and balance_cu < cu_floor:
                    halt_reason = "min_balance_cu_floor_reached"

            if halt_reason is not None:
                if old_ep:
                    with contextlib.suppress(Exception):
                        await self._driver.unassign_endpoint(old_ep)
                bal_str = balance_cu if balance_cu is not None else "N/A"
                halt_msg = (
                    f"自动重拉已熔断 ({halt_reason}): respawn={respawns}/{max_respawns}, "
                    f"failures={failures}, balance={bal_str} CU (底线 {cu_floor:.1f} CU)"
                )
                if await self.apply_status_update(
                    rid,
                    expected_generation=gen,
                    new_status="error",
                    error_message=halt_msg,
                    clear_ports=True,
                    set_stopped_at=True,
                    bump_generation=True,
                ):
                    await self._event_bus.publish(
                        "runtime.respawn_halted",
                        {
                            "runtime_id": rid, "reason": halt_reason, "respawn_count": respawns,
                            "max_daily_respawns": max_respawns, "consecutive_failures": failures,
                            "balance_cu": balance_cu, "min_balance_cu_floor": cu_floor,
                        },
                        runtime_id=rid,
                    )
                    results["halted"].append(rid)
                continue

            if old_ep:
                with contextlib.suppress(Exception):
                    await self._driver.unassign_endpoint(old_ep)

            new_respawns = (max(1, respawns) if is_retry else respawns + 1)
            new_gen = gen + 1
            respawn_gd_en = bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False
            next_drive_status: DriveMountStatus = "pending" if respawn_gd_en else "disabled"
            self._abort_drive_mount(rid)
            self._staged_runtimes.discard(rid)
            self._startup_progress.pop(rid, None)
            self._startup_progress_last_pub_mono.pop(rid, None)
            self._calibrated_runtime_ids.discard(rid)
            self._last_rate_calibration_mono.pop(rid, None)
            self._drive_auth_urls.pop(rid, None)
            self._drive_errors.pop(rid, None)
            update_sets = [
                "status = 'provisioning'",
                "endpoint_id = NULL",
                "error_message = NULL",
                "respawn_count = ?",
                "generation = ?",
                "updated_at = ?",
            ]
            update_params: list[Any] = [new_respawns, new_gen, now_iso]
            if "respawn_window_started_at" in cols:
                update_sets.append("respawn_window_started_at = ?")
                update_params.append(win_str)
            if "ready_at" in cols:
                update_sets.append("ready_at = NULL")
            if "drive_mount_status" in cols:
                update_sets.append("drive_mount_status = ?")
                update_params.append(next_drive_status)
            if "gpu_model_name" in cols:
                update_sets.append("gpu_model_name = NULL")
            if "gpu_variant" in cols and req_gpu == "A100":
                update_sets.append("gpu_variant = NULL")
            update_params.extend([rid, gen])
            async with self._db.write_transaction() as conn:
                cur = await conn.execute(
                    f"UPDATE runtimes SET {', '.join(update_sets)} "
                    "WHERE id = ? AND generation = ?",
                    update_params,
                )
                updated = cur.rowcount
                await cur.close()
            if updated <= 0:
                continue

            await self._event_bus.publish(
                "runtime.respawning",
                {
                    "runtime_id": rid,
                    "respawn_count": new_respawns,
                    "max_daily_respawns": max_respawns,
                },
                runtime_id=rid,
            )

            # INV-07 fix: keep catalog validation & port allocation inside try/except.
            respawn_lm: LaunchMode = (
                "notebook"
                if ("launch_mode" in cols and row["launch_mode"] == "notebook")
                else "standard"
            )
            respawn_cells = (
                _parse_cells_json(row["notebook_cells_json"])
                if "notebook_cells_json" in cols
                else []
            )
            respawn_gd_folder = (
                str(row["gdrive_folder"])
                if "gdrive_folder" in cols and row["gdrive_folder"]
                else "ColabStudio"
            )
            respawn_gd_dirs = (
                _parse_sync_dirs_json(row["gdrive_sync_dirs_json"])
                if "gdrive_sync_dirs_json" in cols
                else list(DEFAULT_GDRIVE_SYNC_DIRS)
            )
            respawn_retry_mode: ProvisionRetryMode = (
                "until_success"
                if (
                    "provision_retry_mode" in cols
                    and row["provision_retry_mode"] == "until_success"
                )
                else "fixed_count"
            )
            respawn_max_retries = (
                int(row["provision_max_retries"])
                if "provision_max_retries" in cols and row["provision_max_retries"] is not None
                else int(self._settings.default_provision_max_retries)
            )
            respawn_retry_interval = (
                int(row["provision_retry_interval_sec"])
                if (
                    "provision_retry_interval_sec" in cols
                    and row["provision_retry_interval_sec"] is not None
                )
                else int(self._settings.default_provision_retry_interval_sec)
            )
            try:
                mode = _resolve_instance_mode(
                    str(row["instance_mode"]) if "instance_mode" in cols else "", len(models)
                )
                if mode == "standalone_comfy":
                    await validate_launch_selection_with_db(
                        self._db, req_gpu, [], instance_mode="standalone_comfy"
                    )
                    engines = {"comfyui"}
                    deduped = list(dict.fromkeys(models))
                    eff_warmup = False
                    if deduped:
                        cat_all = await get_effective_catalog(self._db)
                        spec_map = {m.id: m for m in cat_all.models}
                        for mid in deduped:
                            if (sp := spec_map.get(mid)) is not None:
                                engines.add(sp.engine)
                        eff_warmup = warmup
                    if respawn_lm == "notebook":
                        engines.update(
                            c.kind
                            for c in respawn_cells
                            if c.enabled
                            and c.cell_type == "code"
                            and c.kind in {"comfyui", "tts", "llm"}
                        )
                    if llm_port is not None:
                        engines.add("llm")
                    if tts_port is not None:
                        engines.add("tts")
                elif respawn_lm == "notebook" and not models:
                    engines = {
                        c.kind
                        for c in respawn_cells
                        if c.enabled
                        and c.cell_type == "code"
                        and c.kind in {"comfyui", "tts", "llm"}
                    }
                    deduped_empty: list[str] = []
                    deduped, eff_warmup = deduped_empty, False
                else:
                    _, specs, _ = await validate_launch_selection_with_db(
                        self._db, req_gpu, models, instance_mode=mode
                    )
                    engines, deduped = {s.engine for s in specs}, [s.id for s in specs]
                    if respawn_lm == "notebook":
                        engines.update(
                            c.kind
                            for c in respawn_cells
                            if c.enabled
                            and c.cell_type == "code"
                            and c.kind in {"comfyui", "tts", "llm"}
                        )
                    eff_warmup = warmup
                need_c = "comfyui" in engines
                need_t = "tts" in engines
                need_l = "llm" in engines
                if (
                    (need_c and comfy_port is None)
                    or (need_t and tts_port is None)
                    or (need_l and llm_port is None)
                ):
                    comfy_port, tts_port, llm_port = (
                        await self._port_pool.assign_engine_ports_atomic(
                            runtime_id=rid,
                            need_comfy=need_c,
                            need_tts=need_t,
                            need_llm=need_l,
                        )
                    )
            except Exception as exc:
                safe_msg = redact_secrets(str(exc))
                await self._increment_consecutive_failures(rid, expected_generation=new_gen)
                await self.apply_status_update(
                    rid,
                    expected_generation=new_gen,
                    new_status="error",
                    error_message=safe_msg,
                    clear_ports=True,
                    set_stopped_at=True,
                    bump_generation=True,
                )
                await self._event_bus.publish(
                    "runtime.error",
                    {"runtime_id": rid, "code": "respawn_setup_failed", "message": safe_msg},
                    runtime_id=rid,
                )
                results["halted"].append(rid)
                continue

            self._init_startup_progress(
                rid,
                launch_mode=respawn_lm,
                gdrive_enabled=respawn_gd_en,
                has_ports=(
                    comfy_port is not None or tts_port is not None or llm_port is not None
                ),
                gpu_type=req_gpu,
                initial_detail=(
                    f"自动重拉 #{new_respawns} · 模式：{respawn_lm} · 模型 {len(deduped)} 个"
                ),
            )
            kw: dict[str, Any] = {
                "runtime_id": rid, "expected_generation": new_gen,
                "session_name": f"{rid}_r{new_respawns}", "gpu_type": req_gpu,
                "high_mem": high_mem, "allow_fallback": False, "models": deduped,
                "engines": engines, "comfy_port": comfy_port, "tts_port": tts_port,
                "llm_port": llm_port, "warmup_models": eff_warmup, "is_respawn": True,
                "keep_alive_policy": keep_alive, "max_daily_respawns": max_respawns,
                "provision_retry_mode": respawn_retry_mode,
                "provision_max_retries": respawn_max_retries,
                "provision_retry_interval_sec": respawn_retry_interval,
                "launch_mode": respawn_lm,
                "notebook_cells": respawn_cells,
                "gdrive_enabled": respawn_gd_en,
                "gdrive_folder": respawn_gd_folder,
                "gdrive_sync_dirs": respawn_gd_dirs,
                "raise_on_error": False,
            }
            if self._inline_lifecycle:
                await self._execute_lifecycle(**kw)
                after = await self.get_runtime(rid)
                if after is not None and after.status == "ready":
                    results["respawned"].append(rid)
                elif after is not None and after.status == "error":
                    results["halted"].append(rid)
            else:
                self._spawn_lifecycle_task(rid, f"cms-respawn-{rid}", self._execute_lifecycle(**kw))
                results["respawned"].append(rid)
        return results

    async def _get_tracked_active_identity(self) -> tuple[set[str], set[str]]:
        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                f"SELECT id, endpoint_id, respawn_count FROM runtimes "
                f"WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
        endpoints: set[str] = set()
        sessions: set[str] = set()
        for r in rows:
            if r["endpoint_id"]:
                endpoints.add(str(r["endpoint_id"]))
            rid = str(r["id"])
            sessions.add(rid)
            respawns = int(r["respawn_count"] or 0)
            if respawns > 0:
                sessions.add(f"{rid}_r{respawns}")
        return endpoints, sessions

    async def detect_orphans_readonly(self) -> list[OrphanSessionDTO]:
        remote = await self._driver.list_remote_sessions()
        tracked_eps, tracked_sessions = await self._get_tracked_active_identity()
        orphans = [
            OrphanSessionDTO(
                endpoint_id=s.endpoint_id,
                gpu_type=s.gpu_type,
                created_at=s.created_at,
                reason=(
                    "orphan_marker_detected" if s.is_orphan_marker else "untracked_remote_session"
                ),
                reaped=False,
            )
            for s in remote
            if s.is_orphan_marker
            or (
                s.endpoint_id not in tracked_eps
                and (s.session_name is None or s.session_name not in tracked_sessions)
            )
        ]
        self._last_orphans = orphans
        return orphans

    async def _cleanup_failed_adopt(
        self,
        *,
        runtime_id: str,
        session_name: str,
        tunnel: TunnelHandle | None,
    ) -> None:
        # Safety invariant: NEVER call stop() or unassign_endpoint() when adoption fails.
        self._abort_drive_mount(runtime_id)
        tracked_tun = self._unpersist_tunnel_handle(runtime_id)
        if tunnel is not None:
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tunnel)
        elif tracked_tun is not None:
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(tracked_tun)
        with contextlib.suppress(Exception):
            await self._driver.remove_local_session(session_name)
        self._handles.pop(runtime_id, None)

    async def _execute_adopt_lifecycle(
        self,
        *,
        runtime_id: str,
        expected_generation: int,
        session_name: str,
        endpoint_id: str,
        models: list[str],
        engines: set[str],
        attach_only: bool,
        comfy_port: int | None,
        tts_port: int | None,
        llm_port: int | None,
        warmup_models: bool,
        launch_mode: LaunchMode = "standard",
        notebook_cells: list[NotebookCellDTO] | None = None,
        gdrive_enabled: bool = False,
        gdrive_folder: str = "ColabStudio",
        gdrive_sync_dirs: Sequence[str] | None = None,
        run_cells_on_adopt: bool = False,
        raise_on_error: bool,
    ) -> None:
        handle: RuntimeHandle | None = None
        tunnel: TunnelHandle | None = None
        sync_dirs_list = normalize_sync_dirs(gdrive_sync_dirs)
        try:
            handle = await self._driver.adopt_session(
                runtime_id=runtime_id,
                session_name=session_name,
                endpoint_id=endpoint_id,
                allow_kernel_fallback=(launch_mode == "notebook"),
                on_progress=self._make_driver_progress_cb(
                    runtime_id, default_step_key="adopt"
                ),
            )
            eff_comfy = comfy_port if handle.ssh_available else None
            eff_tts = tts_port if handle.ssh_available else None
            eff_llm = llm_port if handle.ssh_available else None
            actual_variant = resolve_gpu_variant(
                handle.gpu_type,
                vram_total_gb=handle.vram_total_gb,
                gpu_model_name=handle.gpu_model_name,
            )
            variant_key, eff_cu_hr, eff_vram_gb = await get_effective_gpu_variant_profile(
                self._db, handle.gpu_type, gpu_variant=actual_variant
            )
            eff_model_name = handle.gpu_model_name.strip() or None
            if not await self.apply_status_update(
                runtime_id,
                expected_generation=expected_generation,
                new_status="bootstrapping",
                endpoint_id=handle.endpoint_id,
                gpu_type=handle.gpu_type,
                gpu_variant=variant_key,
                gpu_model_name=eff_model_name,
                cu_per_hour=eff_cu_hr,
                vram_total_gb=handle.vram_total_gb or eff_vram_gb,
                clear_ports=(not handle.ssh_available),
                ssh_available=handle.ssh_available,
            ):
                await self._cleanup_failed_adopt(
                    runtime_id=runtime_id, session_name=session_name, tunnel=None
                )
                return

            self._handles[runtime_id] = handle
            await self._record_startup_progress(
                runtime_id,
                phase="bootstrapping_env",
                label=f"远端会话接管成功（{variant_key}），准备运行环境",
                detail=(
                    f"{eff_model_name or variant_key} · "
                    f"{(handle.vram_total_gb or eff_vram_gb):.1f} GB · {eff_cu_hr:.2f} CU/hr · "
                    f"{handle.endpoint_id}"
                ),
                step_key="adopt",
                step_status="done",
                log_line=(
                    f"✓ 接管并校验 GPU：{variant_key} "
                    f"({eff_model_name or handle.gpu_type}, "
                    f"{(handle.vram_total_gb or eff_vram_gb):.1f} GB, {eff_cu_hr:.2f} CU/hr, "
                    f"{handle.endpoint_id})"
                ),
                force_publish=True,
            )
            await self._event_bus.publish(
                "runtime.status",
                {
                    "runtime_id": runtime_id, "status": "bootstrapping",
                    "endpoint_id": handle.endpoint_id, "gpu_type": handle.gpu_type,
                    "gpu_variant": variant_key, "gpu_model_name": eff_model_name,
                    "cu_per_hour": eff_cu_hr,
                    "vram_total_gb": handle.vram_total_gb or eff_vram_gb,
                    "adopted": True, "attach_only": attach_only,
                    "launch_mode": launch_mode, "ssh_available": handle.ssh_available,
                },
                runtime_id=runtime_id,
            )
            cells = list(notebook_cells or [])
            manifest = (
                await self._build_comfy_manifest(models)
                if ("comfyui" in engines or "llm" in engines or "tts" in engines)
                else None
            )
            raw_secrets = await self._load_runtime_secrets_safe()
            runtime_secrets = self._filter_runtime_secrets(
                raw_secrets, include_rclone=gdrive_enabled
            )

            if launch_mode == "notebook":
                ipynb = notebook_to_ipynb(
                    runtime_id, cells, gdrive_folder=gdrive_folder, gdrive_sync_dirs=sync_dirs_list
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="staging_files",
                    label="正在上传启动脚本与笔记本",
                    step_key="stage",
                    step_status="active",
                    force_publish=True,
                )
                await self._driver.stage_runtime_files(
                    handle,
                    engines=engines,
                    comfy_manifest=manifest,
                    runtime_secrets=runtime_secrets,
                    notebook_ipynb=ipynb,
                    on_progress=self._make_driver_progress_cb(
                        runtime_id, default_step_key="stage"
                    ),
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="staging_files",
                    label="启动脚本与笔记本上传完成",
                    step_key="stage",
                    step_status="done",
                    force_publish=True,
                )
                self._staged_runtimes.add(runtime_id)
                if gdrive_enabled:
                    await self._mount_gdrive_nonblocking(
                        runtime_id, handle, gdrive_folder=gdrive_folder,
                        gdrive_sync_dirs=sync_dirs_list,
                        secrets_already_staged=True,
                    )
                if run_cells_on_adopt:
                    await self._run_startup_notebook_cells(
                        runtime_id, handle, cells=cells, gdrive_enabled=gdrive_enabled
                    )
            elif not attach_only:
                drive_st_adopt: DriveMountStatus | None = None
                if gdrive_enabled:
                    drive_st_adopt = await self._mount_gdrive_nonblocking(
                        runtime_id, handle, gdrive_folder=gdrive_folder,
                        gdrive_sync_dirs=sync_dirs_list,
                    )
                adopt_boot_secrets = (
                    self._filter_runtime_secrets(runtime_secrets, include_rclone=False)
                    if drive_st_adopt == "mounted"
                    else runtime_secrets
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="staging_files",
                    label="正在上传运行脚本与配置清单",
                    step_key="stage",
                    step_status="active",
                    force_publish=True,
                )
                await self._driver.bootstrap(
                    handle,
                    models=models,
                    engines=engines,
                    warmup_models=warmup_models,
                    comfy_manifest=manifest,
                    runtime_secrets=adopt_boot_secrets,
                    gdrive_folder=gdrive_folder if gdrive_enabled else None,
                    gdrive_sync_dirs=sync_dirs_list if gdrive_enabled else None,
                    on_progress=self._make_driver_progress_cb(
                        runtime_id, default_step_key="bootstrap"
                    ),
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="starting_services",
                    label="远程环境与推理服务初始化完成",
                    step_key="bootstrap",
                    step_status="done",
                    force_publish=True,
                )
                self._staged_runtimes.add(runtime_id)

            if eff_comfy is not None or eff_tts is not None or eff_llm is not None:
                await self._record_startup_progress(
                    runtime_id,
                    phase="opening_tunnel",
                    label="正在建立 SSH 本地端口转发隧道并探测服务健康",
                    step_key="tunnel",
                    step_status="active",
                    force_publish=True,
                )
                tunnel = await self._driver.open_tunnel(
                    handle,
                    comfy_local_port=eff_comfy,
                    tts_local_port=eff_tts,
                    llm_local_port=eff_llm,
                    on_progress=self._make_driver_progress_cb(
                        runtime_id, default_step_key="tunnel"
                    ),
                )
                await self._record_startup_progress(
                    runtime_id,
                    phase="finalizing",
                    label="SSH 隧道与健康检查已通过，即将就绪",
                    step_key="tunnel",
                    step_status="done",
                    force_publish=True,
                )
            if not await self.apply_status_update(
                runtime_id,
                expected_generation=expected_generation,
                new_status="ready",
                touch_last_activity=True,
                set_ready_at=True,
                clear_ports=(not handle.ssh_available),
                ssh_available=handle.ssh_available,
            ):
                await self._cleanup_failed_adopt(
                    runtime_id=runtime_id, session_name=session_name, tunnel=tunnel
                )
                return

            self._startup_progress.pop(runtime_id, None)
            self._startup_progress_last_pub_mono.pop(runtime_id, None)
            await self._reset_failure_counters(runtime_id, expected_generation=expected_generation)
            if tunnel is not None:
                self._persist_tunnel_handle(
                    runtime_id, tunnel, session_name=handle.session_name
                )
            await self._event_bus.publish(
                "runtime.ready",
                {
                    "runtime_id": runtime_id, "endpoint_id": handle.endpoint_id,
                    "gpu_type": handle.gpu_type, "adopted": True,
                    "launch_mode": launch_mode, "ssh_available": handle.ssh_available,
                    "comfy_local_port": eff_comfy, "tts_local_port": eff_tts,
                    "llm_local_port": eff_llm,
                },
                runtime_id=runtime_id,
            )
            with contextlib.suppress(Exception):
                await self._try_calibrate_live_gpu_rate(
                    runtime_id, handle.gpu_type, expected_generation=expected_generation
                )
        except asyncio.CancelledError:
            await self._cleanup_failed_adopt(
                runtime_id=runtime_id, session_name=session_name, tunnel=tunnel
            )
            raise
        except Exception as exc:
            await self._cleanup_failed_adopt(
                runtime_id=runtime_id, session_name=session_name, tunnel=tunnel
            )
            is_drv = isinstance(exc, DriverError)
            code = exc.code if isinstance(exc, DriverError) else "adopt_lifecycle_error"
            raw_msg = exc.message if isinstance(exc, DriverError) else str(exc)
            safe_msg = redact_secrets(raw_msg)
            await self._mark_startup_failed(runtime_id, safe_msg)
            await self.apply_status_update(
                runtime_id,
                expected_generation=expected_generation,
                new_status="error",
                error_message=safe_msg,
                clear_endpoint=True,
                clear_ports=True,
                set_stopped_at=True,
                bump_generation=True,
            )
            await self._event_bus.publish(
                "runtime.error",
                {"runtime_id": runtime_id, "code": code, "message": safe_msg, "adopted": True},
                runtime_id=runtime_id,
            )
            if raise_on_error:
                status = 409 if code == "adopt_ssh_occupied" else (502 if is_drv else 500)
                msg = raw_msg if is_drv else safe_msg
                raise _err(status, code, msg, etype="server_error") from exc

    async def adopt_orphan(self, endpoint_id: str, request: OrphanAdoptRequest) -> RuntimeDTO:
        safe_ep = validate_slug(endpoint_id, field_name="endpoint_id")
        remote = await self._driver.list_remote_sessions()
        target = next((s for s in remote if s.endpoint_id == safe_ep), None)
        if target is None:
            raise _err(
                404,
                "orphan_not_found",
                f"未找到可接管的远端会话 '{safe_ep}'（可能已停止或尚未刷新）。",
                param="endpoint_id",
                etype="not_found_error",
            )

        deduped: list[str] = []
        seen_m: set[str] = set()
        for raw_m in request.models:
            clean_m = raw_m.strip()
            if clean_m and clean_m not in seen_m:
                seen_m.add(clean_m)
                deduped.append(clean_m)

        norm_remote_gpu = normalize_gpu_name_from_nvidia_smi(target.gpu_type or "")
        initial_gpu: GpuType = norm_remote_gpu or "A100"

        catalog = await get_effective_catalog(self._db)
        by_id = {m.id: m for m in catalog.models}
        model_specs: list[ModelSpecDTO] = []
        if deduped:
            for mid in deduped:
                spec = by_id.get(mid)
                if spec is None:
                    raise _err(
                        400,
                        "unknown_model",
                        f"Unknown model ID: '{mid}'",
                        param="models",
                    )
                model_specs.append(spec)
            if (
                not request.attach_only
                and request.launch_mode != "notebook"
                and norm_remote_gpu is not None
            ):
                mode_hint: InstanceMode = "multi" if len(deduped) > 1 else "single"
                await validate_launch_selection_with_db(
                    self._db, norm_remote_gpu, deduped, instance_mode=mode_hint
                )

        model_engines = {spec.engine for spec in model_specs}
        req_engines = set(request.engines)
        hint_engines = model_engines | req_engines
        folder, sync_dirs, cells, resolved_nb_id = await self._resolve_cells_and_gdrive(
            gdrive_folder=request.gdrive_folder,
            gdrive_sync_dirs=request.gdrive_sync_dirs,
            notebook_id=request.notebook_id,
            notebook_cells=request.notebook_cells,
            hint_engines=hint_engines,
        )

        if request.launch_mode == "notebook":
            cell_engines = (
                {
                    c.kind
                    for c in cells
                    if c.enabled and c.cell_type == "code" and c.kind in {"comfyui", "tts", "llm"}
                }
                if request.run_cells_on_adopt
                else set()
            )
            engines = model_engines | req_engines | cell_engines
            warmup = False if not deduped else request.warmup_models
        else:
            engines = model_engines | req_engines
            if not engines:
                engines = {"comfyui"}
            warmup = (
                False
                if (request.attach_only or (not deduped and engines == {"comfyui"}))
                else request.warmup_models
            )

        need_comfy = "comfyui" in engines
        need_tts = "tts" in engines
        need_llm = "llm" in engines
        mode: InstanceMode = (
            "standalone_comfy"
            if (not deduped and engines == {"comfyui"})
            else ("multi" if (len(deduped) > 1 or len(engines) > 1) else "single")
        )
        total_vram_gb = round(sum(spec.vram_gb for spec in model_specs), 3)
        gpu_profile = await get_effective_gpu_profile(self._db, initial_gpu)

        rid = _generate_runtime_id(self._clock)
        now_iso = _format_iso(self._clock.now())
        models_json = json.dumps(deduped, separators=(",", ":"))
        cells_json = json.dumps(
            [c.model_dump(mode="json") for c in cells], ensure_ascii=False, separators=(",", ":")
        )
        sync_dirs_json = json.dumps(sync_dirs, separators=(",", ":"))
        drive_status: DriveMountStatus = "pending" if request.gdrive_enabled else "disabled"
        raw_lbl = request.label.strip() if isinstance(request.label, str) else ""
        label = raw_lbl or f"接管 {safe_ep[-8:]}"

        async with self._db.write_transaction() as conn:
            dup_row = await _fetch_one(
                conn,
                f"SELECT id FROM runtimes WHERE status IN ({_ACTIVE_PH}) "
                "AND endpoint_id = ? LIMIT 1",
                (*ACTIVE_RUNTIME_STATUSES, safe_ep),
            )
            if dup_row is not None:
                raise _err(
                    409,
                    "runtime_already_tracked",
                    f"远端会话 '{safe_ep}' 已由站点实例 {dup_row['id']} 纳管，无需重复接管。",
                    param="endpoint_id",
                    etype="conflict_error",
                )
            max_gpus, _idle, hard_ceiling = await self._load_effective_limits_in_tx(conn)
            def_rm, def_mr, def_ri = await self._load_effective_provision_defaults_in_tx(conn)
            cnt_row = await _fetch_one(
                conn,
                f"SELECT COUNT(*) AS cnt FROM runtimes WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
            active_cnt = int(cnt_row["cnt"]) if cnt_row is not None else 0
            if active_cnt >= max_gpus:
                raise _err(
                    409,
                    "max_concurrent_gpus_reached",
                    f"Concurrent GPU limit reached ({active_cnt}/{max_gpus}). "
                    "Stop an existing runtime before adopting another session.",
                    etype="conflict_error",
                )
            comfy_port, tts_port, llm_port = await self._port_pool.allocate_engine_ports_in_tx(
                conn, need_comfy=need_comfy, need_tts=need_tts, need_llm=need_llm
            )
            initial_adopt_variant = None if gpu_profile.gpu_type == "A100" else gpu_profile.gpu_type
            await conn.execute(
                "INSERT INTO runtimes (id, label, gpu_type, requested_gpu_type, high_mem, status, "
                "models_json, endpoint_id, comfy_local_port, tts_local_port, llm_local_port, "
                "idle_timeout_sec, hard_ceiling_sec, last_activity_at, created_at, updated_at, "
                "stopped_at, error_message, generation, cu_per_hour, vram_used_gb, vram_total_gb, "
                "keep_alive_policy, warmup_models, respawn_count, consecutive_failures, "
                "max_daily_respawns, min_balance_cu_floor, instance_mode, "
                "provision_retry_mode, provision_max_retries, provision_retry_interval_sec, "
                "launch_mode, notebook_id, notebook_cells_json, gdrive_enabled, gdrive_folder, "
                "gdrive_sync_dirs_json, sync_outputs_to_vps, drive_mount_status, ssh_available, "
                "gpu_variant, gpu_model_name) "
                "VALUES (?, ?, ?, ?, 0, 'bootstrapping', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, "
                "NULL, 1, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, "
                "?, NULL)",
                (
                    rid, label, gpu_profile.gpu_type, gpu_profile.gpu_type,
                    models_json, safe_ep, comfy_port, tts_port, llm_port,
                    request.idle_timeout_sec, hard_ceiling, now_iso, now_iso, now_iso,
                    gpu_profile.cu_per_hour, total_vram_gb, gpu_profile.vram_gb,
                    request.keep_alive_policy, int(warmup), request.max_daily_respawns,
                    request.min_balance_cu_floor, mode,
                    def_rm, def_mr, def_ri,
                    request.launch_mode, resolved_nb_id, cells_json,
                    int(request.gdrive_enabled), folder, sync_dirs_json,
                    int(request.sync_outputs_to_vps), drive_status, initial_adopt_variant,
                ),
            )

        self._init_startup_progress(
            rid,
            launch_mode=request.launch_mode,
            gdrive_enabled=request.gdrive_enabled,
            has_ports=(comfy_port is not None or tts_port is not None or llm_port is not None),
            gpu_type=gpu_profile.gpu_type,
            is_adopt=True,
            attach_only=request.attach_only,
            run_cells_on_adopt=request.run_cells_on_adopt,
            initial_detail=f"endpoint={safe_ep}",
        )

        await self._event_bus.publish(
            "runtime.adopted",
            {
                "runtime_id": rid, "endpoint_id": safe_ep, "gpu_type": gpu_profile.gpu_type,
                "models": deduped, "engines": sorted(engines), "attach_only": request.attach_only,
                "launch_mode": request.launch_mode, "gdrive_enabled": request.gdrive_enabled,
                "gdrive_folder": folder, "comfy_local_port": comfy_port,
                "tts_local_port": tts_port, "llm_local_port": llm_port, "instance_mode": mode,
            },
            runtime_id=rid,
        )

        kw: dict[str, Any] = {
            "runtime_id": rid, "expected_generation": 1, "session_name": rid,
            "endpoint_id": safe_ep, "models": deduped, "engines": engines,
            "attach_only": request.attach_only, "comfy_port": comfy_port,
            "tts_port": tts_port, "llm_port": llm_port, "warmup_models": warmup,
            "launch_mode": request.launch_mode,
            "notebook_cells": cells,
            "gdrive_enabled": request.gdrive_enabled,
            "gdrive_folder": folder,
            "gdrive_sync_dirs": sync_dirs,
            "run_cells_on_adopt": request.run_cells_on_adopt,
            "raise_on_error": self._inline_lifecycle,
        }
        if self._inline_lifecycle:
            await self._execute_adopt_lifecycle(**kw)
        else:
            self._spawn_lifecycle_task(rid, f"cms-adopt-{rid}", self._execute_adopt_lifecycle(**kw))

        dto = await self.get_runtime(rid)
        if dto is None:
            raise _err(
                500, "runtime_persistence_error", "Runtime row disappeared after adopt",
                etype="server_error",
            )
        return dto

    async def scan_orphans(self, *, reap: bool = False) -> tuple[list[OrphanSessionDTO], int]:
        orphans = await self.detect_orphans_readonly()
        if not orphans:
            return ([], 0)
        if not reap:
            await self._event_bus.publish(
                "orphan.detected",
                {"orphan_count": len(orphans), "endpoint_ids": [o.endpoint_id for o in orphans]},
            )
            return (orphans, 0)

        reaped_cnt = 0
        results: list[OrphanSessionDTO] = []
        for o in orphans:
            with contextlib.suppress(Exception):
                await self._driver.stop(endpoint_id=o.endpoint_id, session_name=None)
            try:
                sess = await self._driver.list_remote_sessions()
                alive = any(s.endpoint_id == o.endpoint_id for s in sess)
            except Exception:
                alive = True
            if alive:
                with contextlib.suppress(Exception):
                    await self._driver.unassign_endpoint(o.endpoint_id)
                try:
                    sess = await self._driver.list_remote_sessions()
                    alive = any(s.endpoint_id == o.endpoint_id for s in sess)
                except Exception:
                    alive = True
            reaped_cnt += int(not alive)
            results.append(o.model_copy(update={"reaped": not alive}))

        remaining = [item for item in results if not item.reaped]
        self._last_orphans = remaining
        await self._event_bus.publish(
            "orphan.reaped",
            {
                "reaped_count": reaped_cnt,
                "remaining_orphan_count": len(remaining),
                "endpoint_ids": [o.endpoint_id for o in results if o.reaped],
            },
        )
        return (results, reaped_cnt)

    async def _try_calibrate_live_gpu_rate(
        self,
        runtime_id: str,
        gpu_type: GpuType,
        *,
        expected_generation: int,
        force: bool = False,
    ) -> float | None:
        if not force and self._settings.driver_mode != "real":
            return None
        now_mono = self._clock.monotonic()
        last = self._last_rate_calibration_mono.get(runtime_id)
        if not force and last is not None and (now_mono - last) < 300.0:
            return None

        async with self._db.connection() as conn:
            rows = await _fetch_all(
                conn,
                f"SELECT id, gpu_type, gpu_variant, gpu_model_name, vram_total_gb, "
                f"status, generation, cu_per_hour FROM runtimes "
                f"WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
        target_row = next((r for r in rows if str(r["id"]) == runtime_id), None)
        if target_row is None:
            return None
        if (
            str(target_row["gpu_type"]) != gpu_type
            or int(target_row["generation"]) != expected_generation
        ):
            return None

        def _row_rate_key(row: aiosqlite.Row) -> GpuRateKey:
            gt = cast(GpuType, str(row["gpu_type"]))
            stored_var = str(row["gpu_variant"] or "").strip()
            if stored_var in {"T4", "L4", "A100", "A100-40GB", "A100-80GB", "G4", "H100"}:
                return cast(GpuRateKey, stored_var)
            return resolve_gpu_variant(
                gt,
                vram_total_gb=float(row["vram_total_gb"] or 0.0),
                gpu_model_name=str(row["gpu_model_name"] or ""),
            )

        rate_key = _row_rate_key(target_row)
        if gpu_type == "A100" and rate_key == "A100":
            return None

        other_rows = [r for r in rows if str(r["id"]) != runtime_id]
        overrides: dict[GpuRateKey, tuple[float, Any, str | None]] = {}
        if other_rows:
            overrides = await load_gpu_rate_overrides(self._db)
            for other in other_rows:
                if str(other["status"]) != "ready":
                    return None
                other_id = str(other["id"])
                other_key = _row_rate_key(other)
                ov_entry = overrides.get(other_key)
                other_row_rate = float(other["cu_per_hour"] or 0.0)
                has_known_rate = (
                    other_id in self._calibrated_runtime_ids
                    or (
                        ov_entry is not None
                        and ov_entry[1] == "calibrated"
                        and abs(ov_entry[0] - other_row_rate) < 0.05
                    )
                )
                if not has_known_rate:
                    return None

        self._last_rate_calibration_mono[runtime_id] = now_mono
        try:
            usage = await self._driver.get_usage()
        except Exception as exc:
            logger.debug("Live GPU rate calibration skipped for %s: %s", runtime_id, exc)
            return None
        if usage.active_assignments is not None and usage.active_assignments != len(rows):
            return None

        total_burn = float(usage.active_burn_rate_cu_hr)
        if not other_rows:
            measured = round(total_burn, 2)
        else:
            other_burn = sum(float(r["cu_per_hour"] or 0.0) for r in other_rows)
            delta = round(total_burn - other_burn, 2)
            ref_rate = get_default_gpu_rate(rate_key)
            min_ok = max(0.3, round(ref_rate * 0.25, 2))
            max_ok = min(500.0, round(ref_rate * 3.5, 2))
            if not (min_ok <= delta <= max_ok):
                logger.debug(
                    "Multi-runtime delta calibration out of bounds for %s (%s): "
                    "total=%.2f other=%.2f delta=%.2f range=[%.2f, %.2f]",
                    runtime_id,
                    rate_key,
                    total_burn,
                    other_burn,
                    delta,
                    min_ok,
                    max_ok,
                )
                return None
            measured = delta

        if not (0.01 <= measured <= 500.0):
            return None

        self._calibrated_runtime_ids.add(runtime_id)
        if abs(float(target_row["cu_per_hour"]) - measured) >= 0.005:
            async with self._db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE runtimes SET cu_per_hour = ?, updated_at = ? "
                    "WHERE id = ? AND generation = ?",
                    (measured, _format_iso(self._clock.now()), runtime_id, expected_generation),
                )
        if await save_gpu_rate_override(
            self._db, rate_key, measured, source="calibrated", only_if_not_custom=True
        ):
            await self._event_bus.publish(
                "catalog.updated",
                {
                    "action": "gpu_rate_calibrated",
                    "gpu_type": gpu_type,
                    "gpu_variant": rate_key,
                    "cu_per_hour": measured,
                    "runtime_id": runtime_id,
                },
                runtime_id=runtime_id,
            )
        return measured

    @staticmethod
    def _classify_account_error(exc: Exception) -> tuple[AccountStatus, str]:
        raw = redact_secrets(str(exc)).strip()
        if (
            (isinstance(exc, DriverError) and exc.code == "account_auth_failed")
            or is_colab_auth_error(raw)
        ):
            return (
                "auth_error",
                "Google Colab ADC 凭据已失效或未授权，请在服务器重新执行 gcloud ADC 登录。",
            )
        compact = re.sub(r"\s+", " ", raw).strip()
        if len(compact) > 220:
            compact = compact[:219] + "…"
        return ("error", compact or "Colab 账号状态查询失败")

    async def get_quota_usage(self, *, refresh_account: bool = False) -> QuotaUsageDTO:
        async with self._db.connection() as conn:
            max_gpus, _i, _c = await self._load_effective_limits_in_tx(conn)
            row = await _fetch_one(
                conn,
                f"SELECT COUNT(*) AS cnt, COALESCE(SUM(cu_per_hour), 0.0) AS burn "
                f"FROM runtimes WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
        active_cnt = int(row["cnt"]) if row is not None else 0
        db_burn = float(row["burn"]) if row is not None else 0.0

        usage_res: RemoteUsageInfo | BaseException
        orphans_res: list[OrphanSessionDTO] | BaseException
        account_res: RemoteAccountInfo | BaseException | None = None
        if refresh_account:
            usage_res, orphans_res, account_res = await asyncio.gather(
                self._driver.get_usage(),
                self.detect_orphans_readonly(),
                self._driver.get_account_info(),
                return_exceptions=True,
            )
        else:
            usage_res, orphans_res = await asyncio.gather(
                self._driver.get_usage(),
                self.detect_orphans_readonly(),
                return_exceptions=True,
            )

        for res in (usage_res, orphans_res, account_res):
            if isinstance(res, asyncio.CancelledError):
                raise res

        whoami_status: AccountStatus | None = None
        whoami_error: str | None = None
        if refresh_account:
            if isinstance(account_res, Exception):
                logger.warning(
                    "Failed querying Colab account identity: %s", redact_secrets(str(account_res))
                )
                whoami_status, whoami_error = self._classify_account_error(account_res)
                if whoami_status == "auth_error":
                    self._cached_account_email = None
            elif isinstance(account_res, RemoteAccountInfo):
                self._cached_account_email = account_res.email

        fetched = False
        usage_status: AccountStatus
        usage_error: str | None = None
        if isinstance(usage_res, Exception):
            logger.warning("Failed querying remote usage: %s", redact_secrets(str(usage_res)))
            usage = RemoteUsageInfo(balance_cu=None, active_burn_rate_cu_hr=db_burn)
            usage_status, usage_error = self._classify_account_error(usage_res)
            if usage_status == "auth_error":
                self._cached_account_email = None
        elif isinstance(usage_res, RemoteUsageInfo):
            usage = usage_res
            fetched = True
            if self._settings.driver_mode == "real" and usage.balance_cu is None:
                usage_status = "error"
                usage_error = "未能从 Colab CLI 输出解析剩余额度，请点击刷新重试。"
            else:
                usage_status = "mock" if self._settings.driver_mode == "mock" else "ok"
        else:
            usage = RemoteUsageInfo(balance_cu=None, active_burn_rate_cu_hr=db_burn)
            usage_status = "error"
            usage_error = "Colab 账号状态查询返回异常"

        orphans = (
            list(self._last_orphans)
            if isinstance(orphans_res, BaseException)
            else orphans_res
        )

        if fetched and (
            usage.active_burn_rate_cu_hr > 0.0 or active_cnt == 0 or usage.active_assignments == 0
        ):
            burn = round(usage.active_burn_rate_cu_hr, 2)
        else:
            burn = round(max(db_burn, usage.active_burn_rate_cu_hr), 2)

        final_status: AccountStatus = usage_status
        final_error: str | None = usage_error
        if final_status in ("ok", "mock") and whoami_status == "auth_error":
            final_status = "auth_error"
            final_error = whoami_error

        dto = QuotaUsageDTO(
            balance_cu=usage.balance_cu,
            active_burn_rate_cu_hr=burn,
            active_gpu_count=active_cnt,
            max_concurrent_gpus=max_gpus,
            orphan_count=len(orphans),
            driver_mode=self._settings.driver_mode,
            updated_at=_format_iso(self._clock.now()),
            account_status=final_status,
            account_email=self._cached_account_email,
            account_error=final_error,
            active_assignments=usage.active_assignments,
        )
        if refresh_account:
            await self._event_bus.publish("quota.updated", dto.model_dump(mode="json"))
        return dto

    async def emergency_stop_all(self) -> dict[str, Any]:
        if self._cancel_jobs_callback is not None:
            with contextlib.suppress(Exception):
                await self._cancel_jobs_callback()
        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            for tbl in ("jobs", "workflow_runs"):
                with contextlib.suppress(aiosqlite.OperationalError):
                    await conn.execute(
                        f"UPDATE {tbl} SET status = 'canceled', "
                        "error_code = COALESCE(error_code, 'emergency_stop'), "
                        "error_message = COALESCE(error_message, "
                        "'Canceled by Emergency Stop-All'), "
                        "finished_at = COALESCE(finished_at, ?) "
                        "WHERE status IN ('queued', 'running')",
                        (now_iso,),
                    )
        async with self._db.connection() as conn:
            active_rows = await _fetch_all(
                conn,
                f"SELECT id FROM runtimes WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )

        stopped_ids: list[str] = []
        for row in active_rows:
            rid = str(row["id"])
            with contextlib.suppress(Exception):
                await self.stop_runtime(rid, reason="emergency_stop")
                stopped_ids.append(rid)

        await self.scan_orphans(reap=True)
        rem_orphans = await self.detect_orphans_readonly()
        rem_burn = round(float((await self._driver.get_usage()).active_burn_rate_cu_hr), 2)
        zero_burn = rem_burn <= 0.0 and len(rem_orphans) == 0
        msg = (
            f"Emergency Stop-All completed: stopped {len(stopped_ids)} runtime(s), "
            "verified 0.00 CU/hr burn rate."
            if zero_burn
            else (
                f"Emergency Stop-All stopped {len(stopped_ids)} runtime(s), "
                f"WARNING: remaining burn rate {rem_burn:.2f} CU/hr "
                f"with {len(rem_orphans)} orphan(s)."
            )
        )
        await self._event_bus.publish(
            "emergency.stop",
            {
                "stopped_count": len(stopped_ids), "stopped_runtime_ids": stopped_ids,
                "remaining_burn_rate_cu_hr": rem_burn, "orphan_count": len(rem_orphans),
                "verified_zero_burn": zero_burn,
            },
        )
        return {
            "stopped_count": len(stopped_ids),
            "stopped_runtime_ids": stopped_ids,
            "active_burn_rate_cu_hr": rem_burn,
            "remaining_burn_rate_cu_hr": rem_burn,
            "orphans": [o.model_dump() for o in rem_orphans],
            "orphan_count": len(rem_orphans),
            "verified_zero_burn": zero_burn,
            "message": msg,
        }

    # --- Live ComfyUI Model Manager & Workflow Missing-Model Hot Downloader ---

    @staticmethod
    def _validate_public_https_url(url: str) -> str:
        cleaned = url.strip()
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme.lower() != "https":
            raise _err(
                400, "invalid_download_url",
                "仅允许使用 https:// 开头的模型直链进行热下载", param="url",
            )
        host = (parsed.hostname or "").strip().lower()
        if not host or host in {"localhost", "metadata.google.internal"}:
            raise _err(
                400, "invalid_download_url",
                f"不允许的内网或本机下载地址 host='{host}'", param="url",
            )
        host_ip_candidate = host.split("%", 1)[0]
        try:
            lit_ip = ipaddress.ip_address(host_ip_candidate)
        except ValueError:
            lit_ip = None
        if lit_ip is not None:
            if _is_non_public_ip(lit_ip):
                raise _err(
                    400, "invalid_download_url",
                    f"禁止访问内网或回环 IP 地址 '{host}'", param="url",
                )
        else:
            try:
                infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            except OSError:
                infos = []
            for info in infos:
                ip_str = str(info[4][0]).split("%", 1)[0]
                if _is_non_public_ip(ipaddress.ip_address(ip_str)):
                    raise _err(
                        400, "invalid_download_url",
                        f"域名 '{host}' 解析到非公网地址 ({ip_str})，已拒绝下载", param="url",
                    )
        return cleaned

    @staticmethod
    def _validate_basename(filename: str) -> str:
        cleaned = filename.strip()
        if not cleaned or any(ch in cleaned for ch in ("/", "\\", "..")) or cleaned.startswith("."):
            raise _err(
                400, "invalid_model_filename",
                f"非法权重文件名 '{filename}'：仅允许单文件名，禁止路径穿越", param="filename",
            )
        return cleaned

    def _seed_mock_comfy_folders(self, dto: RuntimeDTO) -> dict[str, list[InstalledModelFileDTO]]:
        if (existing := self._mock_comfy_files.get(dto.id)) is not None:
            return existing
        folders: dict[str, list[InstalledModelFileDTO]] = {s: [] for s in self._ALL_COMFY_SUBDIRS}
        for mid in dto.models:
            if mid == "qwen-image-2.1-int8":
                sub, fname, sz = (
                    "diffusion_models", "qwen_image_2.1_int8.safetensors", 12_400_000_000
                )
            elif mid == "flux2-klein-4b":
                sub, fname, sz = "diffusion_models", "flux-2-klein-4b.safetensors", 8_200_000_000
            elif "wan" in mid:
                sub, fname, sz = "diffusion_models", f"{mid}.safetensors", 14_200_000_000
            else:
                sub, fname, sz = "checkpoints", f"{mid}.safetensors", 6_800_000_000
            folders[sub].append(InstalledModelFileDTO(filename=fname, size_bytes=sz))
        self._mock_comfy_files[dto.id] = folders
        return folders

    async def _require_ready_comfy_runtime(self, runtime_id: str) -> RuntimeDTO:
        dto = await self.get_runtime(runtime_id)
        if dto is None:
            raise _err(
                404, "runtime_not_found", f"未找到 GPU 实例 '{runtime_id}'",
                etype="not_found_error",
            )
        if dto.status != "ready" or dto.comfy_local_port is None:
            raise _err(
                503, "comfyui_not_ready",
                "该 GPU 实例的 ComfyUI 尚未就绪或未绑定隧道端口，无法管理模型",
                etype="service_unavailable_error",
            )
        return dto

    async def get_runtime_comfy_models(self, runtime_id: str) -> RuntimeComfyModelsDTO:
        dto = await self._require_ready_comfy_runtime(runtime_id)
        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            folders = self._seed_mock_comfy_folders(dto)
            telem = dto.telemetry
            on_gdrive = bool(dto.gdrive_enabled and "models" in (dto.gdrive_sync_dirs or []))
            return RuntimeComfyModelsDTO(
                runtime_id=runtime_id,
                bridge_available=True,
                models_on_gdrive=on_gdrive,
                disk_free_gb=telem.disk_free_gb if telem else 72.4,
                models_disk_gb=telem.models_disk_gb if telem else 12.6,
                folders={k: list(v) for k, v in folders.items()},
                downloads=list(self._mock_downloads.get(runtime_id, [])),
            )

        port = dto.comfy_local_port
        assert port is not None
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(
            transport=self._comfy_http_transport, timeout=5.0, follow_redirects=False
        ) as client:
            try:
                resp = await client.get(f"{base}/cms_internal/models/list")
                if resp.status_code == 200:
                    payload = resp.json()
                    raw_folders = payload.get("folders", {})
                    out_folders: dict[str, list[InstalledModelFileDTO]] = {}
                    for sub in self._ALL_COMFY_SUBDIRS:
                        entries: list[InstalledModelFileDTO] = []
                        for item in raw_folders.get(sub, []):
                            if not isinstance(item, dict):
                                continue
                            entry = InstalledModelFileDTO.model_validate(item)
                            bn = entry.filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
                            if (
                                not bn or bn.startswith(".") or bn.endswith((".part", ".tmp"))
                                or (bn.startswith("put_") and bn.endswith("_here"))
                                or (entry.size_bytes == 0 and "." not in bn)
                            ):
                                continue
                            entries.append(entry)
                        out_folders[sub] = entries
                    return RuntimeComfyModelsDTO(
                        runtime_id=runtime_id,
                        bridge_available=True,
                        models_on_gdrive=bool(payload.get("models_on_gdrive", False)),
                        disk_free_gb=payload.get("disk_free_gb"),
                        models_disk_gb=payload.get("models_disk_gb"),
                        folders=out_folders,
                        downloads=[
                            ComfyDownloadTaskDTO.model_validate(i)
                            for i in payload.get("downloads", []) if isinstance(i, dict)
                        ],
                    )
            except Exception as exc:
                logger.debug(
                    "Bridge /cms_internal/models/list unavailable on %s: %s",
                    runtime_id, redact_secrets(str(exc)),
                )

            fb: dict[str, list[InstalledModelFileDTO]] = {}
            reachable = False
            for sub in self._ALL_COMFY_SUBDIRS:
                fb[sub] = []
                with contextlib.suppress(Exception):
                    r = await client.get(f"{base}/models/{sub}")
                    if r.status_code == 200:
                        reachable = True
                        if isinstance((names := r.json()), list):
                            fb[sub] = [
                                InstalledModelFileDTO(
                                    filename=PurePosixPath(str(n).replace("\\", "/")).name,
                                    size_bytes=0,
                                )
                                for n in names if isinstance(n, str) and n.strip()
                            ]
            if not reachable:
                raise _err(
                    502, "comfyui_bridge_unreachable",
                    f"无法通过本地隧道 ({port}) 连接 ComfyUI 实例", etype="server_error",
                )
            telem = self._telemetry_cache.get(runtime_id)
            return RuntimeComfyModelsDTO(
                runtime_id=runtime_id,
                bridge_available=False,
                disk_free_gb=telem.disk_free_gb if telem else None,
                models_disk_gb=telem.models_disk_gb if telem else None,
                folders=fb,
                downloads=[],
            )

    async def analyze_runtime_workflow(
        self, runtime_id: str, workflow_json: dict[str, Any]
    ) -> WorkflowAnalyzeResponseDTO:
        state = await self.get_runtime_comfy_models(runtime_id)
        analysis = analyze_comfy_workflow(
            runtime_id=runtime_id,
            workflow_json=workflow_json,
            installed_folders=state.folders,
            disk_free_gb=state.disk_free_gb,
            models_on_gdrive=state.models_on_gdrive,
        )
        enriched = await self._model_resolver.enrich_requirements(
            analysis.requirements, db=self._db
        )
        return analysis.model_copy(update={"requirements": enriched})

    async def _persist_downloaded_weights_to_catalog(
        self, model_id: str, hf_weights: list[HfWeightFileDTO]
    ) -> str | None:
        if not hf_weights:
            return None
        cat = await get_effective_catalog(self._db)
        target = next((m for m in cat.models if m.id == model_id), None)
        if target is None:
            raise _err(
                404, "model_not_found",
                f"要同步保存的目录模型 '{model_id}' 不存在", etype="not_found_error",
            )
        merged = list(target.hf_files)
        seen = {(w.repo_id, w.filename, w.target_subdir) for w in merged}
        for wf in validate_hf_files(hf_weights):
            key = (wf.repo_id, wf.filename, wf.target_subdir)
            if key not in seen:
                seen.add(key)
                merged.append(wf)
        updated = target.model_copy(update={"source": "custom", "hf_files": merged})
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO custom_models (id, spec_json, source, updated_at) "
                "VALUES (?, ?, 'custom', ?) ON CONFLICT(id) DO UPDATE SET "
                "spec_json = excluded.spec_json, source = 'custom', "
                "updated_at = excluded.updated_at",
                (updated.id, serialize_model_spec(updated), _format_iso(self._clock.now())),
            )
        await self._event_bus.publish(
            "catalog.updated", {"action": "runtime_hot_download_sync", "model_id": str(updated.id)}
        )
        return str(updated.id)

    async def trigger_runtime_model_downloads(
        self, runtime_id: str, request: RuntimeModelDownloadRequest
    ) -> RuntimeModelDownloadResponseDTO:
        dto = await self._require_ready_comfy_runtime(runtime_id)
        payloads: list[dict[str, Any]] = []
        hf_weights: list[HfWeightFileDTO] = []

        for item in request.items:
            fname = self._validate_basename(item.filename)
            raw_repo = item.repo_id.strip() if isinstance(item.repo_id, str) else ""
            repo_id = raw_repo or None
            repo_fn = (
                item.repo_filename.strip()
                if isinstance(item.repo_filename, str) and item.repo_filename.strip()
                else None
            )
            url = (
                self._validate_public_https_url(item.url)
                if isinstance(item.url, str) and item.url.strip()
                else None
            )
            if repo_id is not None and (".." in repo_id or not self._HF_REPO_RE.fullmatch(repo_id)):
                raise _err(
                    400, "invalid_hf_repo",
                    f"非法 Hugging Face 仓库 '{repo_id}'，格式应为 owner/repo", param="repo_id",
                )
            if repo_fn is not None and (
                repo_fn.startswith(("/", "\\")) or ".." in repo_fn.split("/") or "\\" in repo_fn
            ):
                raise _err(
                    400, "invalid_hf_filename",
                    f"非法 Hugging Face 文件路径 '{repo_fn}'", param="repo_filename",
                )
            if repo_id is None and url is None:
                raise _err(
                    400, "missing_download_source",
                    f"模型 '{fname}' 必须提供 Hugging Face 仓库或 HTTPS 直链地址", param="items",
                )
            if repo_id is None and url is not None:
                phf = parse_hf_resolve_url(url)
                if phf is not None:
                    repo_id, repo_fn = phf

            payloads.append({
                "filename": fname, "target_subdir": item.target_subdir,
                "repo_id": repo_id, "repo_filename": repo_fn, "url": url,
            })
            if repo_id is not None:
                use_local = bool(repo_fn and PurePosixPath(repo_fn).name != fname)
                hf_weights.append(
                    HfWeightFileDTO(
                        repo_id=repo_id,
                        filename=repo_fn or fname,
                        target_subdir=item.target_subdir,
                        local_name=fname if use_local else None,
                    )
                )

        tasks: list[ComfyDownloadTaskDTO] = []
        now_iso = _format_iso(self._clock.now())
        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            folders = self._seed_mock_comfy_folders(dto)
            hist = self._mock_downloads.setdefault(runtime_id, [])
            for spec in payloads:
                t = ComfyDownloadTaskDTO(
                    task_id=f"dl_{secrets.token_hex(5)}",
                    filename=spec["filename"],
                    target_subdir=spec["target_subdir"],
                    source="huggingface" if spec["repo_id"] else "url",
                    status="completed",
                    downloaded_bytes=2_147_483_648,
                    total_bytes=2_147_483_648,
                    progress=100.0,
                    started_at=now_iso,
                    finished_at=now_iso,
                )
                tasks.append(t)
                hist.insert(0, t)
                bucket = folders.setdefault(spec["target_subdir"], [])
                if not any(f.filename.lower() == spec["filename"].lower() for f in bucket):
                    bucket.append(
                        InstalledModelFileDTO(
                            filename=spec["filename"], size_bytes=2_147_483_648
                        )
                    )
        else:
            port = dto.comfy_local_port
            assert port is not None
            async with httpx.AsyncClient(
                transport=self._comfy_http_transport, timeout=10.0, follow_redirects=False
            ) as client:
                for spec in payloads:
                    try:
                        resp = await client.post(
                            f"http://127.0.0.1:{port}/cms_internal/models/download", json=spec
                        )
                    except httpx.HTTPError as exc:
                        raise _err(
                            502, "comfyui_bridge_unreachable",
                            f"无法通知 ComfyUI 实例下载模型: {exc}", etype="server_error",
                        ) from exc
                    if resp.status_code == 404:
                        raise _err(
                            409, "comfyui_bridge_missing",
                            "该运行中的实例早于热下载扩展部署，请重新启动一个实例以启用在线补齐缺失模型",
                            etype="conflict_error",
                        )
                    if resp.status_code >= 400:
                        raise _err(
                            400 if resp.status_code < 500 else 502,
                            "comfyui_download_rejected",
                            f"热下载任务下发失败: {resp.text[:300]}",
                        )
                    tasks.append(ComfyDownloadTaskDTO.model_validate(resp.json()))

        saved_id = (
            await self._persist_downloaded_weights_to_catalog(request.save_to_model_id, hf_weights)
            if request.save_to_model_id and hf_weights
            else None
        )
        await self.touch_activity(runtime_id)
        await self._event_bus.publish(
            "runtime.model_download_started",
            {
                "runtime_id": runtime_id, "count": len(tasks),
                "filenames": [t.filename for t in tasks], "saved_to_model_id": saved_id,
            },
            runtime_id=runtime_id,
        )
        return RuntimeModelDownloadResponseDTO(
            runtime_id=runtime_id, tasks=tasks, saved_to_model_id=saved_id
        )

    async def stage_runtime_models_to_local(
        self, runtime_id: str, request: RuntimeModelStageRequest
    ) -> RuntimeModelStageResponseDTO:
        dto = await self._require_ready_comfy_runtime(runtime_id)
        payloads: list[dict[str, str]] = [
            {
                "filename": self._validate_basename(item.filename),
                "target_subdir": str(item.target_subdir),
            }
            for item in request.items
        ]
        tasks: list[ComfyDownloadTaskDTO] = []
        now_iso = _format_iso(self._clock.now())
        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            folders = self._seed_mock_comfy_folders(dto)
            hist = self._mock_downloads.setdefault(runtime_id, [])
            for spec in payloads:
                bucket = folders.setdefault(spec["target_subdir"], [])
                matched_idx = next(
                    (
                        idx for idx, f in enumerate(bucket)
                        if f.filename.lower() == spec["filename"].lower()
                    ),
                    None,
                )
                sz = bucket[matched_idx].size_bytes if matched_idx is not None else 2_147_483_648
                if matched_idx is not None:
                    bucket[matched_idx] = bucket[matched_idx].model_copy(
                        update={"storage_location": "local"}
                    )
                t = ComfyDownloadTaskDTO(
                    task_id=f"stg_{secrets.token_hex(5)}",
                    filename=spec["filename"],
                    target_subdir=cast(ComfyModelSubdir, spec["target_subdir"]),
                    source="gdrive_stage",
                    status="completed",
                    downloaded_bytes=sz,
                    total_bytes=sz or None,
                    progress=100.0,
                    started_at=now_iso,
                    finished_at=now_iso,
                )
                tasks.append(t)
                hist.insert(0, t)
        else:
            port = dto.comfy_local_port
            assert port is not None
            async with httpx.AsyncClient(
                transport=self._comfy_http_transport, timeout=15.0, follow_redirects=False
            ) as client:
                for spec in payloads:
                    try:
                        resp = await client.post(
                            f"http://127.0.0.1:{port}/cms_internal/models/stage-local",
                            json=spec,
                        )
                    except httpx.HTTPError as exc:
                        raise _err(
                            502, "comfyui_bridge_unreachable",
                            f"无法通知 ComfyUI 实例拉取模型到本地硬盘: {exc}",
                            etype="server_error",
                        ) from exc
                    if resp.status_code == 404:
                        err_msg = ""
                        with contextlib.suppress(Exception):
                            err_msg = str(resp.json().get("error") or "")
                        if "Source model not found" in err_msg:
                            sub, fn = spec["target_subdir"], spec["filename"]
                            raise _err(
                                404, "model_file_not_found",
                                f"在实例模型目录中未找到 '{sub}/{fn}'",
                                etype="not_found_error",
                            )
                        raise _err(
                            409, "comfyui_bridge_outdated",
                            "当前运行中实例的 bridge 尚不支持本地盘预热，请更新或重启 ComfyUI 实例",
                            etype="conflict_error",
                        )
                    if resp.status_code >= 400:
                        raise _err(
                            400 if resp.status_code < 500 else 502,
                            "comfyui_stage_rejected",
                            f"拉取模型到实例硬盘失败: {resp.text[:300]}",
                        )
                    tasks.append(ComfyDownloadTaskDTO.model_validate(resp.json()))

        await self.touch_activity(runtime_id)
        await self._event_bus.publish(
            "runtime.model_stage_started",
            {
                "runtime_id": runtime_id,
                "count": len(tasks),
                "filenames": [t.filename for t in tasks],
            },
            runtime_id=runtime_id,
        )
        return RuntimeModelStageResponseDTO(runtime_id=runtime_id, tasks=tasks)

    # --- Interactive Multi-Cell Notebook, Custom GDrive Persistence & Output Sync ---

    async def _load_runtime_row(self, runtime_id: str) -> aiosqlite.Row:
        validate_slug(runtime_id, field_name="runtime_id")
        async with self._db.connection() as conn:
            row = await _fetch_one(
                conn, "SELECT * FROM runtimes WHERE id = ? LIMIT 1", (runtime_id,)
            )
        if row is None:
            raise _err(
                404,
                "runtime_not_found",
                f"未找到 GPU 实例 '{runtime_id}'",
                etype="not_found_error",
            )
        return row

    async def _resolve_active_handle(
        self, row: aiosqlite.Row, *, allow_bootstrapping: bool = False
    ) -> RuntimeHandle:
        rid = str(row["id"])
        ep = str(row["endpoint_id"]) if row["endpoint_id"] else None
        allowed_statuses = {"ready", "bootstrapping"} if allow_bootstrapping else {"ready"}
        if str(row["status"]) not in allowed_statuses or not ep:
            raise _err(
                409,
                "runtime_not_ready",
                f"GPU 实例 '{rid}' 当前处于 '{row['status']}' 状态，无法执行实时操作",
                etype="conflict_error",
            )
        handle = self._handles.get(rid)
        cols = frozenset(row.keys())
        ssh_avail = (
            bool(row["ssh_available"])
            if "ssh_available" in cols and row["ssh_available"] is not None
            else True
        )
        if handle is None or handle.endpoint_id != ep:
            respawns = int(row["respawn_count"]) if "respawn_count" in cols else 0
            handle = RuntimeHandle(
                endpoint_id=ep,
                gpu_type=cast(GpuType, str(row["gpu_type"])),
                requested_gpu_type=cast(GpuType, str(row["requested_gpu_type"] or row["gpu_type"])),
                high_mem=bool(row["high_mem"]),
                vram_total_gb=float(row["vram_total_gb"] or 0.0),
                session_name=f"{rid}_r{respawns}" if respawns > 0 else rid,
                ssh_available=ssh_avail,
            )
            self._handles[rid] = handle
        else:
            handle.ssh_available = ssh_avail
        return handle

    async def _set_drive_status(
        self,
        runtime_id: str,
        status: DriveMountStatus,
        *,
        auth_url: str | None = None,
        clear_auth_url: bool = False,
        error_message: str | None = None,
    ) -> None:
        if auth_url:
            self._drive_auth_urls[runtime_id] = auth_url
        elif clear_auth_url:
            self._drive_auth_urls.pop(runtime_id, None)
        if status == "error" and error_message:
            self._drive_errors[runtime_id] = redact_secrets(error_message).strip()[:300]
        elif status in {"mounting", "mounted", "disabled"}:
            self._drive_errors.pop(runtime_id, None)
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET drive_mount_status = ?, updated_at = ? WHERE id = ?",
                (status, _format_iso(self._clock.now()), runtime_id),
            )

    async def _apply_gdrive_symlinks_in_kernel(
        self,
        runtime_id: str,
        handle: RuntimeHandle,
        *,
        gdrive_folder: str,
        gdrive_sync_dirs: Sequence[str],
        restart_comfy: bool = False,
        rclone_secrets: dict[str, str] | None = None,
        secrets_already_staged: bool = False,
    ) -> list[str]:
        dirs_csv = ",".join(normalize_sync_dirs(gdrive_sync_dirs))
        if runtime_id not in self._staged_runtimes or (
            rclone_secrets and not secrets_already_staged
        ):
            await self._driver.stage_runtime_files(
                handle, engines=set(), runtime_secrets=rclone_secrets
            )
            self._staged_runtimes.add(runtime_id)
        extra_flags = ", '--restart-comfy'" if restart_comfy else ""
        if rclone_secrets:
            code = (
                "import os, subprocess, sys\n"
                "cmd = [\n"
                "    sys.executable, '/content/bootstrap_gpu.py', '--stage', 'gdrive-link',\n"
                f"    '--gdrive-folder', {gdrive_folder!r},\n"
                f"    '--gdrive-sync-dirs', {dirs_csv!r}{extra_flags},\n"
                "]\n"
                "if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
                "    cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
                "proc = subprocess.Popen(\n"
                "    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1\n"
                ")\n"
                "tail = []\n"
                "assert proc.stdout is not None\n"
                "for ln in proc.stdout:\n"
                "    print(ln, end='', flush=True)\n"
                "    s = ln.strip()\n"
                "    if s:\n"
                "        tail = (tail + [s])[-5:]\n"
                "rc = proc.wait()\n"
                "if rc != 0:\n"
                "    raise RuntimeError(\n"
                "        f'rclone gdrive sync failed (rc={rc}): ' + ' | '.join(tail[-3:])\n"
                "    )\n"
            )
        else:
            code = (
                "import os, subprocess, sys\n"
                "if os.path.isdir('/content/drive/MyDrive'):\n"
                "    cmd = [\n"
                "        sys.executable, '/content/bootstrap_gpu.py', '--stage', 'gdrive-link',\n"
                f"        '--gdrive-folder', {gdrive_folder!r},\n"
                f"        '--gdrive-sync-dirs', {dirs_csv!r}{extra_flags},\n"
                "    ]\n"
                "    proc = subprocess.Popen(\n"
                "        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n"
                "        text=True, bufsize=1,\n"
                "    )\n"
                "    tail = []\n"
                "    assert proc.stdout is not None\n"
                "    for ln in proc.stdout:\n"
                "        print(ln, end='', flush=True)\n"
                "        s = ln.strip()\n"
                "        if s:\n"
                "            tail = (tail + [s])[-5:]\n"
                "    rc = proc.wait()\n"
                "    if rc != 0:\n"
                "        raise RuntimeError(\n"
                "            f'gdrive-link failed (rc={rc}): ' + ' | '.join(tail[-3:])\n"
                "        )\n"
            )
        stream_tasks: list[asyncio.Task[Any]] = []

        def _on_gdrive_out(raw_out: KernelCellOutput) -> None:
            if runtime_id not in self._startup_progress or not raw_out.text:
                return
            lines = [ln.strip() for ln in raw_out.text.splitlines() if ln.strip()]
            if not lines:
                return
            last_ln = redact_secrets(lines[-1])
            prog_dto, should_pub = self._update_startup_progress_sync(
                runtime_id,
                phase="mounting_drive",
                label="",
                detail=last_ln,
                step_key="gdrive",
                step_status="active",
                log_line=last_ln,
            )
            if prog_dto is not None and should_pub:
                stream_tasks.append(
                    asyncio.create_task(self._publish_progress_event(runtime_id, prog_dto))
                )

        lock_key = f"{runtime_id}:{handle.endpoint_id}"
        lock = self._kernel_locks.setdefault(lock_key, asyncio.Lock())
        try:
            async with lock:
                outputs = await self._driver.execute_kernel_cell(
                    handle, code, on_output=_on_gdrive_out, timeout_sec=300.0
                )
        finally:
            if stream_tasks:
                await asyncio.gather(*stream_tasks, return_exceptions=True)
        logs: list[str] = []
        for out in outputs:
            if out.output_type == "error":
                detail = f"{out.ename or 'KernelError'}: {out.evalue or ''}".strip(": ")
                raise RuntimeError(redact_secrets(detail) or "gdrive-link cell failed")
            if out.text:
                logs.extend(ln.strip() for ln in out.text.splitlines() if ln.strip())
        return logs

    async def _mount_gdrive_nonblocking(
        self,
        runtime_id: str,
        handle: RuntimeHandle,
        *,
        gdrive_folder: str,
        gdrive_sync_dirs: Sequence[str],
        wait_initial_sec: float = 20.0,
        secrets_already_staged: bool = False,
    ) -> DriveMountStatus:
        self._abort_drive_mount(runtime_id)
        runtime_secrets = await self._load_runtime_secrets_safe()
        raw_drive_conf = (runtime_secrets or {}).get("rclone_gdrive_conf")
        drive_caps = inspect_rclone_gdrive_conf(raw_drive_conf)
        has_direct_drive_api = bool(drive_caps.get("direct_api_ready"))
        is_legacy_default_client = drive_caps.get("auth_kind") == "legacy_rclone_default"
        confirm_ev = threading.Event()
        abort_ev = threading.Event()
        self._drive_auth_events[runtime_id] = confirm_ev
        self._drive_abort_events[runtime_id] = abort_ev
        await self._set_drive_status(runtime_id, "mounting", clear_auth_url=True)
        await self._record_startup_progress(
            runtime_id,
            phase="mounting_drive",
            label=(
                "正在通过纯 Python Drive API v3 初始化冷热同步（零 rclone / 免手动授权）"
                if has_direct_drive_api
                else (
                    "检测到旧版默认 OAuth Client，自动切换为 Colab 原生冷仓库同步"
                    if is_legacy_default_client
                    else "正在挂载 Google Drive（冷热仓库同步模式）"
                )
            ),
            detail=f"目标目录：MyDrive/{gdrive_folder}",
            step_key="gdrive",
            step_status="active",
            log_line=(
                f"正在初始化纯 Python Google Drive API v3 冷热同步 (MyDrive/{gdrive_folder})…"
                if has_direct_drive_api
                else (
                    "⚠ 密钥保险箱中的 Drive 凭据为旧版 rclone 默认 Client（Colab 已查杀 rclone "
                    "进程，且默认 Client 无法由纯 Python 刷新），已自动降级为 Colab 原生冷仓库同步"
                    if is_legacy_default_client
                    else f"正在挂载 Google Drive 冷仓库 (MyDrive/{gdrive_folder})…"
                )
            ),
            preserve_main_if_later=True,
            force_publish=True,
        )
        await self._event_bus.publish(
            "runtime.drive_mounting",
            {
                "runtime_id": runtime_id,
                "gdrive_folder": gdrive_folder,
                "mount_method": "gdrive_api" if has_direct_drive_api else "colab_native_sync",
                "message": (
                    "正在通过纯 Python Google Drive API v3 初始化冷热仓库（零 rclone）…"
                    if has_direct_drive_api
                    else (
                        "旧版 rclone 默认 Client 已自动降级为 Colab 原生冷仓库模式，正在挂载…"
                        if is_legacy_default_client
                        else "正在请求挂载 Google Drive（本地 SSD 冷热仓库模式）…"
                    )
                ),
            },
            runtime_id=runtime_id,
        )

        auth_needed_async = asyncio.Event()
        auth_update_tasks: list[asyncio.Task[None]] = []

        async def _persist_auth_url(url: str) -> None:
            await self._set_drive_status(runtime_id, "auth_required", auth_url=url)
            await self._record_startup_progress(
                runtime_id,
                phase="mounting_drive",
                label="等待完成 Google Drive 一次性 OAuth 授权",
                detail="请打开授权页同意访问，再点击「我已授权」继续挂载（其余环境初始化后台继续）",
                step_key="gdrive",
                step_status="warning",
                log_line="Google Drive 需要一次性 OAuth 授权",
                preserve_main_if_later=True,
                force_publish=True,
            )
            await self._event_bus.publish(
                "runtime.drive_auth_required",
                {"runtime_id": runtime_id, "auth_url": url},
                runtime_id=runtime_id,
            )

        def _on_auth(url: str) -> None:
            self._drive_auth_urls[runtime_id] = url
            t = asyncio.create_task(_persist_auth_url(url))
            auth_update_tasks.append(t)
            auth_needed_async.set()

        sync_dirs_norm = normalize_sync_dirs(gdrive_sync_dirs)

        async def _mount_worker() -> None:
            try:
                if has_direct_drive_api:
                    full_drive_secrets = self._filter_runtime_secrets(
                        runtime_secrets, include_rclone=True
                    )
                    api_logs = await self._apply_gdrive_symlinks_in_kernel(
                        runtime_id,
                        handle,
                        gdrive_folder=gdrive_folder,
                        gdrive_sync_dirs=sync_dirs_norm,
                        rclone_secrets=full_drive_secrets,
                        secrets_already_staged=secrets_already_staged,
                    )
                    if abort_ev.is_set():
                        return
                    api_reloaded = any(
                        "reloaded with Drive custom_nodes" in ln for ln in api_logs
                    )
                    await self._set_drive_status(runtime_id, "mounted", clear_auth_url=True)
                    done_log = (
                        f"✓ Google Drive API v3 冷热同步已就绪并重载 ComfyUI 节点 "
                        f"(MyDrive/{gdrive_folder})"
                        if api_reloaded
                        else (
                            f"✓ Google Drive API v3 冷热同步已就绪 "
                            f"(MyDrive/{gdrive_folder})"
                        )
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label=f"Google Drive API v3 冷热同步已就绪 (MyDrive/{gdrive_folder})",
                        detail=(
                            f"MyDrive/{gdrive_folder} · Drive API v3 · 已重载 ComfyUI 节点"
                            if api_reloaded
                            else f"MyDrive/{gdrive_folder} · 纯 Python Drive API v3 零 rclone"
                        ),
                        step_key="gdrive",
                        step_status="done",
                        log_line=done_log,
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.drive_mounted",
                        {
                            "runtime_id": runtime_id,
                            "gdrive_folder": gdrive_folder,
                            "gdrive_sync_dirs": sync_dirs_norm,
                            "comfy_reloaded": api_reloaded,
                            "mount_method": "gdrive_api",
                        },
                        runtime_id=runtime_id,
                    )
                    return

                res = await self._driver.mount_gdrive(
                    handle,
                    on_auth_url=_on_auth,
                    confirm_event=confirm_ev,
                    abort_event=abort_ev,
                    timeout_sec=300.0,
                )
                if auth_update_tasks:
                    await asyncio.gather(*auth_update_tasks, return_exceptions=True)
                if abort_ev.is_set():
                    return
                if res.status == "mounted":
                    k_lock = self._kernel_locks.setdefault(
                        f"{runtime_id}:{handle.endpoint_id}", asyncio.Lock()
                    )
                    if k_lock.locked():
                        wait_msg = (
                            "Google Drive 已挂载，等待当前内核初始化步骤结束后建立目录软链…"
                        )
                        await self._record_startup_progress(
                            runtime_id,
                            phase="mounting_drive",
                            label="Google Drive 已挂载，排队建立目录软链",
                            detail=wait_msg,
                            step_key="gdrive",
                            step_status="active",
                            log_line=wait_msg,
                            preserve_main_if_later=True,
                            force_publish=True,
                        )
                        await self._event_bus.publish(
                            "runtime.drive_mounting",
                            {
                                "runtime_id": runtime_id,
                                "gdrive_folder": gdrive_folder,
                                "message": wait_msg,
                            },
                            runtime_id=runtime_id,
                        )
                    sync_msg = (
                        "Google Drive 已挂载，正在建立目录软链、同步持久化节点依赖并重载 ComfyUI…"
                        if "custom_nodes" in sync_dirs_norm
                        else "Google Drive 已挂载，正在建立目录软链…"
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label="正在同步 Google Drive 软链与节点依赖",
                        detail=sync_msg,
                        step_key="gdrive",
                        step_status="active",
                        log_line=sync_msg,
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.drive_mounting",
                        {
                            "runtime_id": runtime_id,
                            "gdrive_folder": gdrive_folder,
                            "message": sync_msg,
                        },
                        runtime_id=runtime_id,
                    )
                    link_logs: list[str] = []
                    link_warning: str | None = None
                    try:
                        link_logs = await self._apply_gdrive_symlinks_in_kernel(
                            runtime_id,
                            handle,
                            gdrive_folder=gdrive_folder,
                            gdrive_sync_dirs=sync_dirs_norm,
                        )
                    except Exception as link_exc:
                        link_warning = redact_secrets(str(link_exc)).strip()[:300]
                        logger.warning(
                            "Post-mount GDrive link/reload failed for %s: %s",
                            runtime_id,
                            link_warning,
                        )
                    comfy_reloaded = any(
                        "reloaded with Drive custom_nodes" in ln for ln in link_logs
                    )
                    await self._set_drive_status(runtime_id, "mounted", clear_auth_url=True)
                    done_log = (
                        f"⚠ Google Drive 已挂载，但软链/节点重载未完成：{link_warning}"
                        if link_warning
                        else (
                            f"✓ Google Drive 挂载完成，已同步节点依赖并重载 ComfyUI "
                            f"(MyDrive/{gdrive_folder})"
                            if comfy_reloaded
                            else f"✓ Google Drive 挂载并软链完成 (MyDrive/{gdrive_folder})"
                        )
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label=f"Google Drive 已挂载 (MyDrive/{gdrive_folder})",
                        detail=(
                            f"MyDrive/{gdrive_folder} · 警告：{link_warning}"
                            if link_warning
                            else (
                                f"MyDrive/{gdrive_folder} · 已自动重载 ComfyUI 节点"
                                if comfy_reloaded
                                else f"MyDrive/{gdrive_folder}"
                            )
                        ),
                        step_key="gdrive",
                        step_status="warning" if link_warning else "done",
                        log_line=done_log,
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    mounted_payload: dict[str, Any] = {
                        "runtime_id": runtime_id,
                        "gdrive_folder": gdrive_folder,
                        "gdrive_sync_dirs": sync_dirs_norm,
                        "comfy_reloaded": comfy_reloaded,
                    }
                    if link_warning:
                        mounted_payload["warning"] = link_warning
                    await self._event_bus.publish(
                        "runtime.drive_mounted",
                        mounted_payload,
                        runtime_id=runtime_id,
                    )
                elif res.status == "auth_required":
                    await self._set_drive_status(
                        runtime_id, "auth_required", auth_url=res.auth_url
                    )
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label="等待完成 Google Drive 一次性 OAuth 授权",
                        detail=res.message,
                        step_key="gdrive",
                        step_status="warning",
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.drive_auth_required",
                        {
                            "runtime_id": runtime_id,
                            "auth_url": res.auth_url or self._drive_auth_urls.get(runtime_id),
                        },
                        runtime_id=runtime_id,
                    )
                else:
                    safe_err = redact_secrets(res.message or "Google Drive 挂载失败")
                    await self._set_drive_status(runtime_id, "error", error_message=safe_err)
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label="Google Drive 挂载失败（可点击重试）",
                        detail=safe_err,
                        step_key="gdrive",
                        step_status="warning",
                        log_line=f"⚠ Google Drive 挂载失败：{safe_err}",
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.drive_error",
                        {"runtime_id": runtime_id, "message": safe_err},
                        runtime_id=runtime_id,
                    )
            except asyncio.CancelledError:
                abort_ev.set()
                confirm_ev.set()
                raise
            except Exception as exc:
                if not abort_ev.is_set():
                    raw_err = redact_secrets(
                        exc.message if isinstance(exc, DriverError) else str(exc)
                    )
                    if _is_remote_session_lost_error(exc):
                        safe_err = f"远端 Colab 会话连接中断（{raw_err}）"
                    elif has_direct_drive_api:
                        safe_err = (
                            f"{raw_err}（请检查密钥保险箱中的 Google Drive API 凭据，"
                            "或清除该配置以回退 Colab 原生冷仓库模式）"
                        )
                    else:
                        safe_err = raw_err
                    await self._set_drive_status(runtime_id, "error", error_message=safe_err)
                    await self._record_startup_progress(
                        runtime_id,
                        phase="mounting_drive",
                        label="Google Drive 挂载异常（可点击重试）",
                        detail=safe_err,
                        step_key="gdrive",
                        step_status="warning",
                        log_line=f"⚠ Google Drive 挂载异常：{safe_err}",
                        preserve_main_if_later=True,
                        force_publish=True,
                    )
                    await self._event_bus.publish(
                        "runtime.drive_error",
                        {"runtime_id": runtime_id, "message": safe_err},
                        runtime_id=runtime_id,
                    )
            finally:
                if self._drive_auth_events.get(runtime_id) is confirm_ev:
                    self._drive_auth_events.pop(runtime_id, None)
                if self._drive_abort_events.get(runtime_id) is abort_ev:
                    self._drive_abort_events.pop(runtime_id, None)

        mount_task = asyncio.create_task(_mount_worker(), name=f"cms-drive-{runtime_id}")
        self._drive_mount_tasks[runtime_id] = mount_task
        auth_wait_task = asyncio.create_task(auth_needed_async.wait())
        eff_wait_sec = (
            max(120.0, float(wait_initial_sec))
            if has_direct_drive_api
            else max(1.0, float(wait_initial_sec))
        )
        try:
            done, _pending = await asyncio.wait(
                {mount_task, auth_wait_task},
                timeout=eff_wait_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if auth_wait_task not in done and not auth_wait_task.done():
                auth_wait_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await auth_wait_task
            if auth_update_tasks:
                await asyncio.gather(*auth_update_tasks, return_exceptions=True)
        except BaseException:
            if not auth_wait_task.done():
                auth_wait_task.cancel()
            raise
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        st_raw = str(row["drive_mount_status"]) if "drive_mount_status" in cols else "disabled"
        return (
            cast(DriveMountStatus, st_raw)
            if st_raw in {"disabled", "pending", "mounting", "auth_required", "mounted", "error"}
            else "mounting"
        )

    async def _run_single_cell_core(
        self,
        *,
        runtime_id: str,
        handle: RuntimeHandle,
        cell: NotebookCellDTO,
        code: str,
        timeout_sec: float = 600.0,
    ) -> NotebookCellExecutionDTO:
        nb_store = self._get_notebook_store()
        started = await nb_store.record_cell_run_start(
            runtime_id=runtime_id, cell=cell, code_snapshot=code
        )
        await self._event_bus.publish(
            "runtime.cell_started",
            {
                "runtime_id": runtime_id,
                "run_id": started.id,
                "cell_id": cell.id,
                "cell_title": cell.title,
                "cell_kind": cell.kind,
            },
            runtime_id=runtime_id,
        )
        streamed_outputs: list[NotebookCellOutputDTO] = []
        stream_tasks: list[asyncio.Task[Any]] = []

        def _on_kernel_out(raw_out: KernelCellOutput) -> None:
            dto = _kernel_output_to_dto(raw_out)
            streamed_outputs.append(dto)
            if runtime_id in self._startup_progress and dto.text:
                lines = [ln.strip() for ln in dto.text.splitlines() if ln.strip()]
                if lines:
                    last_ln = lines[-1]
                    prog_dto, should_pub = self._update_startup_progress_sync(
                        runtime_id,
                        phase="log",
                        label="",
                        detail=last_ln,
                        step_key="cells",
                        step_status="active",
                        log_line=last_ln,
                    )
                    if prog_dto is not None and should_pub:
                        stream_tasks.append(
                            asyncio.create_task(self._publish_progress_event(runtime_id, prog_dto))
                        )
            t = asyncio.create_task(
                self._event_bus.publish(
                    "runtime.cell_output",
                    {
                        "runtime_id": runtime_id,
                        "run_id": started.id,
                        "cell_id": cell.id,
                        "output": dto.model_dump(mode="json"),
                    },
                    runtime_id=runtime_id,
                )
            )
            stream_tasks.append(t)

        status: Literal["succeeded", "failed", "canceled"] = "succeeded"
        err_msg: str | None = None
        lock_key = f"{runtime_id}:{handle.endpoint_id}"
        lock = self._kernel_locks.setdefault(lock_key, asyncio.Lock())
        try:
            async with lock:
                raw_results = await self._driver.execute_kernel_cell(
                    handle, code, on_output=_on_kernel_out, timeout_sec=timeout_sec
                )
            if stream_tasks:
                await asyncio.gather(*stream_tasks, return_exceptions=True)
            if len(streamed_outputs) < len(raw_results):
                streamed_outputs = [_kernel_output_to_dto(o) for o in raw_results]
            for o in streamed_outputs:
                if o.output_type == "error":
                    status = "failed"
                    err_msg = f"{o.ename or 'Error'}: {o.evalue or ''}".strip(": ")
                    break
        except asyncio.CancelledError:
            status = "canceled"
            err_msg = "Cell execution canceled"
            await nb_store.record_cell_run_finish(
                started.id, status="canceled", outputs=streamed_outputs, error_message=err_msg
            )
            raise
        except Exception as exc:
            status = "failed"
            err_msg = redact_secrets(exc.message if isinstance(exc, DriverError) else str(exc))
            err_out = NotebookCellOutputDTO(
                output_type="error", ename="ExecutionError", evalue=err_msg, traceback=[err_msg]
            )
            streamed_outputs.append(err_out)

        finished = await nb_store.record_cell_run_finish(
            started.id, status=status, outputs=streamed_outputs, error_message=err_msg
        )
        final_dto = finished or started.model_copy(
            update={"status": status, "outputs": streamed_outputs, "error_message": err_msg}
        )
        await self._event_bus.publish(
            "runtime.cell_finished",
            {
                "runtime_id": runtime_id,
                "run_id": final_dto.id,
                "cell_id": cell.id,
                "cell_kind": cell.kind,
                "status": status,
                "error_message": err_msg,
            },
            runtime_id=runtime_id,
        )
        return final_dto

    async def _run_startup_notebook_cells(
        self,
        runtime_id: str,
        handle: RuntimeHandle,
        *,
        cells: Sequence[NotebookCellDTO],
        gdrive_enabled: bool,
    ) -> None:
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        drive_status = (
            str(row["drive_mount_status"]) if "drive_mount_status" in cols else "disabled"
        )
        runnable = [
            cell
            for cell in cells
            if cell.enabled
            and cell.cell_type == "code"
            and cell.code.strip()
            and not (
                cell.kind == "gdrive_mount"
                and (
                    not gdrive_enabled
                    or drive_status == "auth_required"
                    or (drive_status == "mounted" and _is_default_gdrive_link_cell(cell))
                )
            )
        ]
        total = len(runnable)
        for idx, cell in enumerate(runnable, start=1):
            await self._record_startup_progress(
                runtime_id,
                phase="running_notebook_cell",
                label=f"正在执行启动 Cell ({idx}/{total})：{cell.title}",
                detail=f"{cell.title} ({cell.kind})",
                step_key="cells",
                step_status="active",
                log_line=f"▶ Cell {idx}/{total}：{cell.title}",
                force_publish=True,
            )
            run = await self._run_single_cell_core(
                runtime_id=runtime_id, handle=handle, cell=cell, code=cell.code
            )
            if run.status == "failed":
                err_detail = run.error_message or "unknown error"
                raise DriverError(
                    "notebook_cell_failed",
                    f"启动笔记本 Cell '{cell.title}' 执行失败: {err_detail}",
                    endpoint_id=handle.endpoint_id,
                )
        if total > 0:
            await self._record_startup_progress(
                runtime_id,
                phase="running_notebook_cell",
                label=f"启动笔记本全部 {total} 个 Cell 执行完成",
                step_key="cells",
                step_status="done",
                log_line=f"✓ 启动笔记本全部 {total} 个 Cell 执行完成",
                force_publish=True,
            )

    async def get_runtime_notebook_state(self, runtime_id: str) -> RuntimeNotebookStateDTO:
        """Return current notebook cells, GDrive settings, and recent runs (strictly read-only)."""
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        cells = (
            _parse_cells_json(row["notebook_cells_json"])
            if "notebook_cells_json" in cols
            else []
        )
        gd_folder = (
            str(row["gdrive_folder"])
            if "gdrive_folder" in cols and row["gdrive_folder"]
            else "ColabStudio"
        )
        gd_dirs = (
            _parse_sync_dirs_json(row["gdrive_sync_dirs_json"])
            if "gdrive_sync_dirs_json" in cols
            else list(DEFAULT_GDRIVE_SYNC_DIRS)
        )
        if not cells:
            models = _parse_models_json(row["models_json"])
            by_id = {m.id: m for m in (await get_effective_catalog(self._db)).models}
            engs = {by_id[m].engine for m in models if m in by_id}
            cells = build_default_notebook_cells(
                gdrive_folder=gd_folder,
                sync_dirs=gd_dirs,
                enable_comfy=(row["comfy_local_port"] is not None or "comfyui" in engs),
                enable_llm=(
                    ("llm_local_port" in cols and row["llm_local_port"] is not None)
                    or "llm" in engs
                ),
                enable_tts=(row["tts_local_port"] is not None or "tts" in engs),
            )
        raw_dm = (
            str(row["drive_mount_status"])
            if "drive_mount_status" in cols and row["drive_mount_status"]
            else "disabled"
        )
        drive_status: DriveMountStatus = (
            cast(DriveMountStatus, raw_dm)
            if raw_dm in {"disabled", "pending", "mounting", "auth_required", "mounted", "error"}
            else "disabled"
        )
        ep = str(row["endpoint_id"]) if row["endpoint_id"] else None
        recent_runs = await self._get_notebook_store().list_recent_cell_runs(runtime_id, limit=30)
        return RuntimeNotebookStateDTO(
            runtime_id=runtime_id,
            launch_mode=(
                "notebook"
                if ("launch_mode" in cols and row["launch_mode"] == "notebook")
                else "standard"
            ),
            notebook_id=(
                str(row["notebook_id"]) if "notebook_id" in cols and row["notebook_id"] else None
            ),
            gdrive_enabled=bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False,
            gdrive_folder=gd_folder,
            gdrive_sync_dirs=gd_dirs,
            sync_outputs_to_vps=(
                bool(row["sync_outputs_to_vps"])
                if "sync_outputs_to_vps" in cols and row["sync_outputs_to_vps"] is not None
                else True
            ),
            drive_mount_status=drive_status,
            drive_auth_url=(
                self._drive_auth_urls.get(runtime_id)
                if drive_status == "auth_required"
                else None
            ),
            colab_web_url=self._driver.get_colab_web_url(ep) if ep else None,
            cells=cells,
            recent_runs=recent_runs,
        )

    async def update_runtime_notebook(
        self, runtime_id: str, req: RuntimeNotebookUpdateRequest
    ) -> RuntimeNotebookStateDTO:
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        now_iso = _format_iso(self._clock.now())
        sets: list[str] = ["updated_at = ?"]
        params: list[Any] = [now_iso]
        if req.cells is not None:
            sets.append("notebook_cells_json = ?")
            params.append(
                json.dumps(
                    [c.model_dump(mode="json") for c in req.cells],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if req.gdrive_enabled is not None:
            sets.append("gdrive_enabled = ?")
            params.append(int(req.gdrive_enabled))
            cur_dm = str(row["drive_mount_status"]) if "drive_mount_status" in cols else "disabled"
            if not req.gdrive_enabled and cur_dm != "mounted":
                sets.append("drive_mount_status = ?")
                params.append("disabled")
            elif req.gdrive_enabled and cur_dm == "disabled":
                sets.append("drive_mount_status = ?")
                params.append("pending")
        if req.gdrive_folder is not None:
            sets.append("gdrive_folder = ?")
            params.append(validate_gdrive_folder(req.gdrive_folder))
        if req.gdrive_sync_dirs is not None:
            sets.append("gdrive_sync_dirs_json = ?")
            params.append(
                json.dumps(normalize_sync_dirs(req.gdrive_sync_dirs), separators=(",", ":"))
            )
        if req.sync_outputs_to_vps is not None:
            sets.append("sync_outputs_to_vps = ?")
            params.append(int(req.sync_outputs_to_vps))
        params.append(runtime_id)

        async with self._db.write_transaction() as conn:
            await conn.execute(f"UPDATE runtimes SET {', '.join(sets)} WHERE id = ?", params)

        state = await self.get_runtime_notebook_state(runtime_id)
        if str(row["status"]) == "ready" and row["endpoint_id"]:
            with contextlib.suppress(Exception):
                handle = await self._resolve_active_handle(row)
                ipynb = notebook_to_ipynb(
                    runtime_id,
                    state.cells,
                    gdrive_folder=state.gdrive_folder,
                    gdrive_sync_dirs=state.gdrive_sync_dirs,
                )
                await self._driver.stage_runtime_files(handle, engines=set(), notebook_ipynb=ipynb)
                self._staged_runtimes.add(runtime_id)

        await self._event_bus.publish(
            "runtime.notebook_updated",
            {
                "runtime_id": runtime_id,
                "cell_count": len(state.cells),
                "gdrive_folder": state.gdrive_folder,
                "sync_outputs_to_vps": state.sync_outputs_to_vps,
            },
            runtime_id=runtime_id,
        )
        return state

    async def _maybe_upgrade_tunnel_for_cell(
        self, runtime_id: str, handle: RuntimeHandle, cell_kind: str
    ) -> list[str]:
        if cell_kind not in {"comfyui", "tts", "llm"} or not handle.ssh_available:
            return []
        async with self._get_tunnel_lock(runtime_id):
            return await self._maybe_upgrade_tunnel_for_cell_locked(runtime_id, handle, cell_kind)

    async def _maybe_upgrade_tunnel_for_cell_locked(
        self, runtime_id: str, handle: RuntimeHandle, cell_kind: str
    ) -> list[str]:
        row = await self._load_runtime_row_optional(runtime_id)
        if row is None or str(row["status"]) != "ready":
            return []
        expected_gen = int(row["generation"])
        cols = frozenset(row.keys())
        cur_c = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
        cur_t = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None
        cur_l = (
            int(row["llm_local_port"])
            if "llm_local_port" in cols and row["llm_local_port"] is not None
            else None
        )
        add_c = cell_kind == "comfyui" and cur_c is None
        add_t = cell_kind == "tts" and cur_t is None
        add_l = cell_kind == "llm" and cur_l is None
        has_tun = runtime_id in self._tunnels
        if not (add_c or add_t or add_l or not has_tun):
            return []

        new_c, new_t, new_l = await self._port_pool.ensure_engine_ports_atomic(
            runtime_id=runtime_id, add_comfy=add_c, add_tts=add_t, add_llm=add_l
        )
        if not (new_c or new_t or new_l):
            return []

        # Re-check generation & active ready status before tearing down existing tunnel.
        pre_row = await self._load_runtime_row_optional(runtime_id)
        if (
            pre_row is None
            or str(pre_row["status"]) != "ready"
            or int(pre_row["generation"]) != expected_gen
        ):
            if add_c or add_t or add_l:
                async with self._db.write_transaction() as conn:
                    await conn.execute(
                        "UPDATE runtimes SET comfy_local_port = ?, tts_local_port = ?, "
                        "llm_local_port = ?, updated_at = ? "
                        "WHERE id = ? AND status = 'ready' AND generation = ?",
                        (
                            cur_c,
                            cur_t,
                            cur_l,
                            _format_iso(self._clock.now()),
                            runtime_id,
                            expected_gen,
                        ),
                    )
            return []

        old_tun = self._unpersist_tunnel_handle(runtime_id)
        if old_tun is not None:
            with contextlib.suppress(Exception):
                await self._driver.close_tunnel(old_tun)
        try:
            new_tun = await self._driver.open_tunnel(
                handle, comfy_local_port=new_c, tts_local_port=new_t, llm_local_port=new_l
            )
            post_row = await self._load_runtime_row_optional(runtime_id)
            if (
                post_row is None
                or str(post_row["status"]) != "ready"
                or int(post_row["generation"]) != expected_gen
            ):
                with contextlib.suppress(Exception):
                    await self._driver.close_tunnel(new_tun)
                return []
            self._persist_tunnel_handle(
                runtime_id, new_tun, session_name=handle.session_name
            )
            await self._event_bus.publish(
                "runtime.tunnel_reconnected",
                {
                    "runtime_id": runtime_id,
                    "endpoint_id": handle.endpoint_id,
                    "comfy_local_port": new_c,
                    "tts_local_port": new_t,
                    "llm_local_port": new_l,
                },
                runtime_id=runtime_id,
            )
            return []
        except Exception as exc:
            if add_c or add_t or add_l:
                async with self._db.write_transaction() as conn:
                    await conn.execute(
                        "UPDATE runtimes SET comfy_local_port = ?, tts_local_port = ?, "
                        "llm_local_port = ?, updated_at = ? "
                        "WHERE id = ? AND status = 'ready' AND generation = ?",
                        (
                            cur_c,
                            cur_t,
                            cur_l,
                            _format_iso(self._clock.now()),
                            runtime_id,
                            expected_gen,
                        ),
                    )
            # Reopen original tunnel so already-attached engines stay connected.
            if cur_c is not None or cur_t is not None or cur_l is not None:
                err_row = await self._load_runtime_row_optional(runtime_id)
                if (
                    err_row is not None
                    and str(err_row["status"]) == "ready"
                    and int(err_row["generation"]) == expected_gen
                ):
                    try:
                        restored_tun = await self._driver.open_tunnel(
                            handle,
                            comfy_local_port=cur_c,
                            tts_local_port=cur_t,
                            llm_local_port=cur_l,
                        )
                        chk_row = await self._load_runtime_row_optional(runtime_id)
                        if (
                            chk_row is not None
                            and str(chk_row["status"]) == "ready"
                            and int(chk_row["generation"]) == expected_gen
                        ):
                            self._persist_tunnel_handle(
                                runtime_id, restored_tun, session_name=handle.session_name
                            )
                        else:
                            with contextlib.suppress(Exception):
                                await self._driver.close_tunnel(restored_tun)
                    except Exception as restore_exc:
                        logger.warning(
                            "Failed restoring original tunnel for %s after upgrade error: %s",
                            runtime_id,
                            redact_secrets(str(restore_exc)),
                        )
            return [
                f"[warning] 已执行 {cell_kind} Cell，但 SSH 端口隧道升级失败: "
                f"{redact_secrets(str(exc))}"
            ]

    async def run_runtime_notebook_cell(
        self,
        runtime_id: str,
        cell_id: str,
        req: NotebookCellRunRequest | None = None,
    ) -> NotebookCellExecutionDTO:
        row = await self._load_runtime_row(runtime_id)
        handle = await self._resolve_active_handle(row)
        state = await self.get_runtime_notebook_state(runtime_id)
        idx = next((i for i, c in enumerate(state.cells) if c.id == cell_id), None)
        if idx is None:
            raise _err(
                404, "cell_not_found", f"未找到 Cell '{cell_id}'", etype="not_found_error"
            )
        cell = state.cells[idx]
        if cell.cell_type != "code":
            raise _err(
                400, "markdown_cell_not_runnable", "Markdown 说明单元不可执行", param="cell_id"
            )

        run_code = req.code_override if (req and req.code_override is not None) else cell.code
        if req and req.code_override is not None and req.save_before_run:
            updated_cells = list(state.cells)
            updated_cells[idx] = cell.model_copy(update={"code": run_code})
            await self.update_runtime_notebook(
                runtime_id, RuntimeNotebookUpdateRequest(cells=updated_cells)
            )
            cell = updated_cells[idx]

        if runtime_id not in self._staged_runtimes:
            models = _parse_models_json(row["models_json"])
            manifest = await self._build_comfy_manifest(models) if models else None
            ipynb = notebook_to_ipynb(
                runtime_id,
                state.cells,
                gdrive_folder=state.gdrive_folder,
                gdrive_sync_dirs=state.gdrive_sync_dirs,
            )
            await self._driver.stage_runtime_files(
                handle,
                engines=set(),
                comfy_manifest=manifest,
                runtime_secrets=self._filter_runtime_secrets(
                    await self._load_runtime_secrets_safe(),
                    include_rclone=state.gdrive_enabled,
                ),
                notebook_ipynb=ipynb,
            )
            self._staged_runtimes.add(runtime_id)

        if cell.kind == "gdrive_mount" and state.drive_mount_status != "mounted":
            mount_status = await self._mount_gdrive_nonblocking(
                runtime_id,
                handle,
                gdrive_folder=state.gdrive_folder,
                gdrive_sync_dirs=state.gdrive_sync_dirs,
            )
            if mount_status == "auth_required":
                nb_store = self._get_notebook_store()
                started = await nb_store.record_cell_run_start(
                    runtime_id=runtime_id, cell=cell, code_snapshot=run_code
                )
                msg = (
                    "需要先完成 Google Drive 一次性 OAuth 授权：请点击上方提示中的 Google 授权"
                    "链接，同意后再点击「我已完成授权，继续挂载」。"
                )
                out_dto = NotebookCellOutputDTO(
                    output_type="stream", name="stdout", text=msg + "\n"
                )
                fin = await nb_store.record_cell_run_finish(
                    started.id, status="succeeded", outputs=[out_dto]
                )
                return fin or started.model_copy(
                    update={"status": "succeeded", "outputs": [out_dto]}
                )

        res = await self._run_single_cell_core(
            runtime_id=runtime_id,
            handle=handle,
            cell=cell,
            code=run_code,
            timeout_sec=float(req.timeout_sec) if req is not None else 600.0,
        )
        await self.touch_activity(runtime_id)
        if res.status == "succeeded" and cell.kind in {"comfyui", "tts", "llm"}:
            notes = await self._maybe_upgrade_tunnel_for_cell(runtime_id, handle, cell.kind)
            if notes:
                note_out = NotebookCellOutputDTO(
                    output_type="stream", name="stderr", text="\n".join(notes) + "\n"
                )
                res = res.model_copy(update={"outputs": [*res.outputs, note_out]})
        return res

    async def run_runtime_selected_cells(
        self, runtime_id: str, req: NotebookRunSelectedRequest
    ) -> list[NotebookCellExecutionDTO]:
        state = await self.get_runtime_notebook_state(runtime_id)
        if req.cell_ids is not None:
            wanted = set(req.cell_ids)
            targets = [c for c in state.cells if c.id in wanted and c.cell_type == "code"]
        else:
            targets = [c for c in state.cells if c.enabled and c.cell_type == "code"]
        runs: list[NotebookCellExecutionDTO] = []
        for cell in targets:
            r = await self.run_runtime_notebook_cell(
                runtime_id,
                cell.id,
                NotebookCellRunRequest(save_before_run=False, timeout_sec=req.timeout_sec),
            )
            runs.append(r)
            if r.status == "failed" and req.stop_on_error:
                break
        return runs

    async def trigger_runtime_drive_mount(
        self, runtime_id: str, req: RuntimeDriveMountRequest
    ) -> RuntimeDTO:
        row = await self._load_runtime_row(runtime_id)
        handle = await self._resolve_active_handle(row, allow_bootstrapping=True)
        state = await self.get_runtime_notebook_state(runtime_id)
        folder = validate_gdrive_folder(req.gdrive_folder or state.gdrive_folder)
        dirs = normalize_sync_dirs(
            req.gdrive_sync_dirs if req.gdrive_sync_dirs is not None else state.gdrive_sync_dirs
        )
        await self.update_runtime_notebook(
            runtime_id,
            RuntimeNotebookUpdateRequest(
                gdrive_enabled=True, gdrive_folder=folder, gdrive_sync_dirs=dirs
            ),
        )
        await self._mount_gdrive_nonblocking(
            runtime_id,
            handle,
            gdrive_folder=folder,
            gdrive_sync_dirs=dirs,
            wait_initial_sec=8.0,
        )
        dto = await self.get_runtime(runtime_id)
        assert dto is not None
        return dto

    async def confirm_runtime_drive_auth(self, runtime_id: str) -> RuntimeDTO:
        row = await self._load_runtime_row(runtime_id)
        handle = await self._resolve_active_handle(row, allow_bootstrapping=True)
        ev = self._drive_auth_events.get(runtime_id)
        task = self._drive_mount_tasks.get(runtime_id)
        if ev is not None and task is not None and not task.done():
            confirm_msg = "已收到授权确认，正在挂载 Google Drive 并建立目录软链…"
            await self._set_drive_status(runtime_id, "mounting")
            await self._record_startup_progress(
                runtime_id,
                phase="mounting_drive",
                label="授权已确认，正在挂载 Google Drive",
                detail=confirm_msg,
                step_key="gdrive",
                step_status="active",
                log_line=confirm_msg,
                preserve_main_if_later=True,
                force_publish=True,
            )
            await self._event_bus.publish(
                "runtime.drive_mounting",
                {"runtime_id": runtime_id, "message": confirm_msg},
                runtime_id=runtime_id,
            )
            ev.set()
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        else:
            state = await self.get_runtime_notebook_state(runtime_id)
            await self._mount_gdrive_nonblocking(
                runtime_id,
                handle,
                gdrive_folder=state.gdrive_folder,
                gdrive_sync_dirs=state.gdrive_sync_dirs,
                wait_initial_sec=5.0,
            )
        dto = await self.get_runtime(runtime_id)
        assert dto is not None
        return dto

    async def _flush_runtime_gdrive_remote(
        self,
        runtime_id: str,
        handle: RuntimeHandle,
        *,
        comfy_local_port: int | None = None,
        include_models: bool = False,
        timeout_sec: float = 25.0,
    ) -> dict[str, Any]:
        """Flush hot local dirs on Colab VM to Google Drive via bridge HTTP or bootstrap CLI."""
        if comfy_local_port is not None:
            try:
                async with httpx.AsyncClient(
                    transport=self._comfy_http_transport,
                    timeout=max(5.0, float(timeout_sec) + 5.0),
                    follow_redirects=False,
                ) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{comfy_local_port}/cms_internal/gdrive/flush",
                        json={
                            "include_models": bool(include_models),
                            "timeout_sec": float(timeout_sec),
                        },
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict):
                            return data
            except Exception as exc:
                logger.debug(
                    "Bridge /cms_internal/gdrive/flush unavailable on %s, "
                    "falling back to kernel: %s",
                    runtime_id,
                    redact_secrets(str(exc)),
                )

        inc_flag = ", '--include-models'" if include_models else ""
        code = (
            "import subprocess, sys\n"
            "cmd = [\n"
            "    sys.executable, '/content/bootstrap_gpu.py', '--stage', 'gdrive-flush',\n"
            f"    '--flush-timeout', {str(float(timeout_sec))!r}{inc_flag},\n"
            "]\n"
            "res = subprocess.run(cmd, capture_output=True, text=True, check=False)\n"
            "if res.stdout:\n"
            "    print(res.stdout, end='', flush=True)\n"
            "if res.stderr:\n"
            "    print(res.stderr, end='', flush=True)\n"
        )
        lock_key = f"{runtime_id}:{handle.endpoint_id}"
        lock = self._kernel_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            outputs = await self._driver.execute_kernel_cell(
                handle, code, timeout_sec=max(10.0, float(timeout_sec) + 15.0)
            )
        for out in outputs:
            if not out.text:
                continue
            for line in out.text.splitlines():
                marker = "[bootstrap] gdrive_flush_result="
                if marker in line:
                    raw_json = line.split(marker, 1)[1].strip()
                    with contextlib.suppress(ValueError):
                        parsed = json.loads(raw_json)
                        if isinstance(parsed, dict):
                            return parsed
        return {
            "mode": "gdrive_api",
            "synced": True,
            "synced_dirs": [],
            "pending_model_backups": 0,
            "completed_model_backups": 0,
            "synced_at": _format_iso(self._clock.now()),
        }

    async def sync_runtime_drive_now(
        self, runtime_id: str, *, include_models: bool = False
    ) -> RuntimeDriveSyncResponseDTO:
        """Manually flush hot dirs (and optionally queued HF model backups) to Google Drive."""
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        gdrive_enabled = bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False
        gdrive_folder = (
            str(row["gdrive_folder"])
            if "gdrive_folder" in cols and row["gdrive_folder"]
            else "ColabStudio"
        )
        if not gdrive_enabled:
            raise _err(
                400,
                "gdrive_not_enabled",
                "当前实例未开启 Google Drive 持久化，无法执行 Drive 同步",
                param="runtime_id",
            )
        handle = await self._resolve_active_handle(row, allow_bootstrapping=False)
        comfy_port = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
        now_iso = _format_iso(self._clock.now())

        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            raw_secrets = await self._load_runtime_secrets_safe()
            caps = inspect_rclone_gdrive_conf((raw_secrets or {}).get("rclone_gdrive_conf"))
            direct_ready = bool(caps.get("direct_api_ready"))
            mode: DriveSyncMode = "gdrive_api" if direct_ready else "colab_native_sync"
            synced_dirs = ["outputs", "comfy_user", "workspace", "training", "state"]
            payload: dict[str, Any] = {
                "mode": mode,
                "synced": True,
                "gdrive_folder": gdrive_folder,
                "synced_dirs": synced_dirs,
                "pending_model_backups": 0,
                "completed_model_backups": 0,
                "synced_at": now_iso,
            }
        else:
            payload = await self._flush_runtime_gdrive_remote(
                runtime_id,
                handle,
                comfy_local_port=comfy_port,
                include_models=include_models,
                timeout_sec=60.0 if include_models else 25.0,
            )

        raw_mode = str(payload.get("mode") or "gdrive_api")
        eff_mode: DriveSyncMode = (
            cast(DriveSyncMode, raw_mode)
            if raw_mode in {"gdrive_api", "colab_native_sync", "colab_native", "disabled"}
            else "gdrive_api"
        )
        synced = bool(payload.get("synced", False))
        synced_dirs_out = [str(x) for x in (payload.get("synced_dirs") or []) if str(x).strip()]
        pending_bk = int(payload.get("pending_model_backups") or 0)
        done_bk = int(payload.get("completed_model_backups") or 0)
        eff_folder = str(payload.get("gdrive_folder") or gdrive_folder)
        if eff_mode in {"gdrive_api", "colab_native_sync"}:
            mode_label = (
                "纯 Python Drive API v3" if eff_mode == "gdrive_api" else "Colab 原生冷仓库"
            )
            msg = (
                f"已通过 {mode_label} 将本地进度与产出同步至 MyDrive/{eff_folder}"
                + (f"（{', '.join(synced_dirs_out)}）" if synced_dirs_out else "")
                + (f"，后台仍有 {pending_bk} 个 HF 模型备份排队中" if pending_bk > 0 else "")
            )
        elif eff_mode == "colab_native":
            msg = f"当前实例使用 Colab 原生 Drive 挂载（MyDrive/{eff_folder}），写入已直通网盘。"
        else:
            msg = "当前实例未激活 Google Drive 同步。"

        await self.touch_activity(runtime_id)
        await self._event_bus.publish(
            "runtime.drive_synced",
            {
                "runtime_id": runtime_id,
                "mode": eff_mode,
                "synced": synced,
                "gdrive_folder": eff_folder,
                "synced_dirs": synced_dirs_out,
                "pending_model_backups": pending_bk,
                "completed_model_backups": done_bk,
            },
            runtime_id=runtime_id,
        )
        return RuntimeDriveSyncResponseDTO(
            runtime_id=runtime_id,
            mode=eff_mode,
            synced=synced,
            gdrive_folder=eff_folder,
            synced_dirs=synced_dirs_out,
            pending_model_backups=pending_bk,
            completed_model_backups=done_bk,
            message=msg,
            synced_at=str(payload.get("synced_at") or now_iso),
        )

    async def filter_nsfw_output_items(
        self, items: list[RuntimeOutputItemDTO]
    ) -> list[RuntimeOutputItemDTO]:
        """Filter out runtime outputs linked to NSFW studio assets for non-admin callers."""
        asset_ids = [it.synced_asset_id for it in items if it.synced_asset_id]
        if not asset_ids:
            return items
        ph = ",".join("?" for _ in asset_ids)
        async with self._db.connection() as conn:
            cur = await conn.execute(
                f"SELECT id FROM studio_assets WHERE id IN ({ph}) AND is_nsfw = 1",
                tuple(asset_ids),
            )
            nsfw_ids = {str(r["id"]) for r in await cur.fetchall()}
            await cur.close()
        if not nsfw_ids:
            return items
        return [it for it in items if it.synced_asset_id not in nsfw_ids]

    async def list_runtime_outputs(
        self, runtime_id: str, *, include_nsfw: bool = True
    ) -> RuntimeOutputsResponseDTO:
        """Return synced outputs for a runtime (strictly read-only, INV-08)."""
        row = await self._load_runtime_row(runtime_id)
        cols = frozenset(row.keys())
        items = list(self._synced_output_items.get(runtime_id, ()))
        if not include_nsfw:
            items = await self.filter_nsfw_output_items(items)
        return RuntimeOutputsResponseDTO(
            runtime_id=runtime_id,
            sync_outputs_to_vps=(
                bool(row["sync_outputs_to_vps"])
                if "sync_outputs_to_vps" in cols and row["sync_outputs_to_vps"] is not None
                else True
            ),
            gdrive_enabled=bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False,
            gdrive_folder=(
                str(row["gdrive_folder"])
                if "gdrive_folder" in cols and row["gdrive_folder"]
                else "ColabStudio"
            ),
            items=items,
            synced_count=len(items),
        )

    @staticmethod
    def _strip_output_root_prefix(rel_path: str) -> str:
        clean = str(rel_path or "").strip().lstrip("/")
        for prefix in (
            "content/ComfyUI/output/",
            "content/outputs/",
            "comfy_output/",
            "outputs/",
        ):
            if clean.startswith(prefix):
                return clean[len(prefix) :]
        return clean

    @classmethod
    def _canonical_output_scope_key(
        cls,
        *,
        runtime_id: str,
        rel_path: str,
        gdrive_path: str | None,
        gdrive_outputs_mounted: bool,
        gdrive_folder: str,
    ) -> tuple[str, str | None]:
        """Normalize output paths across dual symlinks and runtimes into a stable dedup scope."""
        clean_rel = str(rel_path or "").strip().lstrip("/")
        resolved_gd = str(gdrive_path).strip().lstrip("/") if gdrive_path else None
        if not resolved_gd and gdrive_outputs_mounted:
            sub_rel = cls._strip_output_root_prefix(clean_rel)
            if sub_rel:
                folder = gdrive_folder.strip("/") or "ColabStudio"
                resolved_gd = f"MyDrive/{folder}/outputs/{sub_rel}"
        if resolved_gd:
            return f"gdrive:{resolved_gd}", resolved_gd
        return f"rt:{runtime_id}:{clean_rel}", None

    async def _hydrate_synced_output_keys(
        self, runtime_id: str, *, gdrive_folder: str | None
    ) -> set[tuple[str, int, int]]:
        """Hydrate persisted sync/baseline keys from SQLite once per runtime and GDrive prefix."""
        gd_prefix: str | None = None
        if gdrive_folder:
            clean_folder = gdrive_folder.strip("/") or "ColabStudio"
            gd_prefix = f"gdrive:MyDrive/{clean_folder}/outputs/%"

        existing = self._synced_output_keys.get(runtime_id)
        loaded_prefixes = self._synced_gdrive_prefixes.setdefault(runtime_id, set())
        need_rt_load = existing is None
        need_gd_load = gd_prefix is not None and gd_prefix not in loaded_prefixes
        if not need_rt_load and not need_gd_load:
            assert existing is not None
            return existing

        keys = existing if existing is not None else set()
        async with self._db.connection() as conn:
            if need_rt_load and gd_prefix is not None:
                rows = await _fetch_all(
                    conn,
                    "SELECT scope_key, size_bytes, mtime_sec FROM runtime_synced_outputs "
                    "WHERE runtime_id = ? OR scope_key LIKE ?",
                    (runtime_id, gd_prefix),
                )
            elif need_rt_load:
                rows = await _fetch_all(
                    conn,
                    "SELECT scope_key, size_bytes, mtime_sec FROM runtime_synced_outputs "
                    "WHERE runtime_id = ?",
                    (runtime_id,),
                )
            else:
                assert gd_prefix is not None
                rows = await _fetch_all(
                    conn,
                    "SELECT scope_key, size_bytes, mtime_sec FROM runtime_synced_outputs "
                    "WHERE scope_key LIKE ?",
                    (gd_prefix,),
                )
        for r in rows:
            keys.add((str(r["scope_key"]), int(r["size_bytes"]), int(r["mtime_sec"])))
        if gd_prefix is not None:
            loaded_prefixes.add(gd_prefix)
        self._synced_output_keys[runtime_id] = keys
        return keys

    async def _record_synced_outputs(
        self,
        entries: Sequence[
            tuple[str, int, int, str, str, str | None, str | None, str | None, str]
        ],
    ) -> None:
        """Persist synced, baselined, or dedup-reused output markers idempotently in SQLite."""
        if not entries:
            return
        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            for (
                scope_key,
                size_bytes,
                mtime_sec,
                runtime_id,
                rel_path,
                gdrive_path,
                sha256,
                asset_id,
                status,
            ) in entries:
                await conn.execute(
                    "INSERT INTO runtime_synced_outputs ("
                    "scope_key, size_bytes, mtime_sec, runtime_id, rel_path, "
                    "gdrive_path, sha256, asset_id, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(scope_key, size_bytes, mtime_sec) DO UPDATE SET "
                    "sha256 = COALESCE(excluded.sha256, runtime_synced_outputs.sha256), "
                    "asset_id = COALESCE(excluded.asset_id, runtime_synced_outputs.asset_id), "
                    "status = CASE WHEN runtime_synced_outputs.status = 'synced' "
                    "THEN 'synced' ELSE excluded.status END",
                    (
                        scope_key,
                        int(size_bytes),
                        int(mtime_sec),
                        runtime_id,
                        rel_path,
                        gdrive_path,
                        sha256,
                        asset_id,
                        status,
                        now_iso,
                    ),
                )

    async def _ingest_synced_output(
        self,
        *,
        runtime_id: str,
        endpoint_id: str,
        asset_store: StudioAssetStore,
        tmp_path: Path,
        rel_path: str,
        filename: str,
        size_bytes: int,
        mtime: float,
        gdrive_path: str | None,
        scope_key: str,
    ) -> RuntimeOutputItemDTO | None:
        reused_ids: list[str] = []
        asset = await asset_store.save_file_move(
            tmp_path,
            owner_user_id="system",
            owner_username="runtime",
            title=Path(filename).stem[:120] or filename[:120],
            source="runtime_output",
            metadata={
                "runtime_id": runtime_id,
                "endpoint_id": endpoint_id,
                "rel_path": rel_path,
                "gdrive_path": gdrive_path,
            },
            content_url_prefix="/api/admin/assets",
            dedup_by_sha256=True,
            on_duplicate_reused=reused_ids.append,
        )
        mtime_sec = int(mtime)
        key = (scope_key, int(size_bytes), mtime_sec)
        self._synced_output_keys.setdefault(runtime_id, set()).add(key)
        status = "dedup_reused" if reused_ids else "synced"
        await self._record_synced_outputs(
            [
                (
                    scope_key,
                    int(size_bytes),
                    mtime_sec,
                    runtime_id,
                    rel_path,
                    gdrive_path,
                    asset.sha256,
                    asset.id,
                    status,
                )
            ]
        )
        if reused_ids:
            return None
        src_root: Literal["comfy", "workspace"] = (
            "comfy" if "comfy" in rel_path.lower() else "workspace"
        )
        item_dto = RuntimeOutputItemDTO(
            rel_path=rel_path,
            filename=filename,
            size_bytes=asset.size_bytes,
            mtime=round(float(mtime), 3),
            mime_type=asset.mime_type,
            source_root=src_root,
            gdrive_path=gdrive_path,
            synced_asset_id=asset.id,
            synced_asset_url=asset.content_url,
        )
        bucket = self._synced_output_items.setdefault(runtime_id, [])
        bucket.insert(0, item_dto)
        if len(bucket) > 200:
            del bucket[200:]
        await self._event_bus.publish(
            "asset.created",
            {
                "asset_id": asset.id,
                "kind": asset.kind,
                "source": asset.source,
                "is_nsfw": asset.is_nsfw,
                "size_bytes": asset.size_bytes,
                "actor": "runtime",
            },
        )
        await self._event_bus.publish(
            "runtime.output_synced",
            {
                "runtime_id": runtime_id,
                "asset_id": asset.id,
                "filename": filename,
                "rel_path": rel_path,
                "gdrive_path": gdrive_path,
                "content_url": asset.content_url,
                "is_nsfw": asset.is_nsfw,
            },
            runtime_id=runtime_id,
        )
        return item_dto

    async def sync_runtime_outputs_once(
        self, runtime_id: str | None = None
    ) -> list[RuntimeOutputItemDTO]:
        asset_store = self._get_asset_store()
        if asset_store is None:
            return []
        cols_sql = (
            "SELECT id, endpoint_id, comfy_local_port, gpu_type, requested_gpu_type, high_mem, "
            "vram_total_gb, respawn_count, ssh_available, sync_outputs_to_vps, "
            "gdrive_enabled, gdrive_folder, gdrive_sync_dirs_json, created_at, ready_at "
            "FROM runtimes "
        )
        if runtime_id is not None:
            validate_slug(runtime_id, field_name="runtime_id")
            sql = cols_sql + "WHERE id = ? AND status = 'ready' LIMIT 1"
            params: tuple[Any, ...] = (runtime_id,)
        else:
            sql = cols_sql + "WHERE status = 'ready'"
            params = ()
        async with self._db.connection() as conn:
            rows = await _fetch_all(conn, sql, params)

        newly_synced: list[RuntimeOutputItemDTO] = []
        await asyncio.to_thread(asset_store.root_dir.mkdir, parents=True, exist_ok=True)
        for row in rows:
            cols = frozenset(row.keys())
            sync_enabled = (
                bool(row["sync_outputs_to_vps"])
                if "sync_outputs_to_vps" in cols and row["sync_outputs_to_vps"] is not None
                else True
            )
            if not sync_enabled:
                continue
            rid = str(row["id"])
            ep = str(row["endpoint_id"]) if row["endpoint_id"] else None
            if not ep:
                continue
            comfy_port = (
                int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
            )
            gdrive_enabled = bool(row["gdrive_enabled"]) if "gdrive_enabled" in cols else False
            gdrive_folder = (
                str(row["gdrive_folder"])
                if "gdrive_folder" in cols and row["gdrive_folder"]
                else "ColabStudio"
            )
            gdrive_sync_dirs = (
                _parse_sync_dirs_json(row["gdrive_sync_dirs_json"])
                if "gdrive_sync_dirs_json" in cols
                else list(DEFAULT_GDRIVE_SYNC_DIRS)
            )
            gdrive_outputs_mounted = gdrive_enabled and ("outputs" in gdrive_sync_dirs)
            history_cutoff_ts: float | None = None
            if gdrive_outputs_mounted:
                birth_raw = (
                    str(row["created_at"])
                    if "created_at" in cols and row["created_at"]
                    else (
                        str(row["ready_at"])
                        if "ready_at" in cols and row["ready_at"]
                        else None
                    )
                )
                if birth_raw:
                    with contextlib.suppress(ValueError):
                        history_cutoff_ts = _parse_iso(birth_raw).timestamp() - 60.0

            sync_lock = self._output_sync_locks.setdefault(rid, asyncio.Lock())
            async with sync_lock:
                seen_keys = await self._hydrate_synced_output_keys(
                    rid, gdrive_folder=(gdrive_folder if gdrive_outputs_mounted else None)
                )
                baseline_entries: list[
                    tuple[str, int, int, str, str, str | None, str | None, str | None, str]
                ] = []

                use_bridge = comfy_port is not None and (
                    self._settings.driver_mode != "mock"
                    or self._comfy_http_transport is not None
                )
                if use_bridge and comfy_port is not None:
                    base = f"http://127.0.0.1:{comfy_port}"
                    async with httpx.AsyncClient(
                        transport=self._comfy_http_transport,
                        timeout=15.0,
                        follow_redirects=False,
                    ) as client:
                        try:
                            lresp = await client.get(f"{base}/cms_internal/outputs/list")
                        except Exception:
                            continue
                        if lresp.status_code != 200:
                            continue
                        items = (lresp.json() or {}).get("items") or []
                        for raw in items:
                            if not isinstance(raw, dict):
                                continue
                            rel_p = str(raw.get("rel_path") or "")
                            fn = str(raw.get("filename") or Path(rel_p).name)
                            sz = int(raw.get("size_bytes") or 0)
                            mt = float(raw.get("mtime") or 0.0)
                            gd_p = str(raw["gdrive_path"]) if raw.get("gdrive_path") else None
                            if not rel_p or sz <= 0:
                                continue
                            scope_key, resolved_gd = self._canonical_output_scope_key(
                                runtime_id=rid,
                                rel_path=rel_p,
                                gdrive_path=gd_p,
                                gdrive_outputs_mounted=gdrive_outputs_mounted,
                                gdrive_folder=gdrive_folder,
                            )
                            mtime_sec = int(mt)
                            key = (scope_key, sz, mtime_sec)
                            if key in seen_keys:
                                continue
                            if history_cutoff_ts is not None and (
                                mt <= 0.0 or mt < history_cutoff_ts
                            ):
                                seen_keys.add(key)
                                baseline_entries.append(
                                    (
                                        scope_key,
                                        sz,
                                        mtime_sec,
                                        rid,
                                        rel_p,
                                        resolved_gd,
                                        None,
                                        None,
                                        "baseline",
                                    )
                                )
                                continue
                            tmp_path = (
                                asset_store.root_dir
                                / f".sync_{secrets.token_hex(8)}_{Path(fn).name}"
                            )
                            try:
                                async with client.stream(
                                    "GET",
                                    f"{base}/cms_internal/outputs/file",
                                    params={"path": rel_p},
                                ) as fresp:
                                    if fresp.status_code != 200:
                                        continue
                                    with tmp_path.open("wb") as out_f:
                                        async for chunk in fresp.aiter_bytes(65536):
                                            if chunk:
                                                out_f.write(chunk)
                                item_dto = await self._ingest_synced_output(
                                    runtime_id=rid,
                                    endpoint_id=ep,
                                    asset_store=asset_store,
                                    tmp_path=tmp_path,
                                    rel_path=rel_p,
                                    filename=fn,
                                    size_bytes=sz,
                                    mtime=mt,
                                    gdrive_path=resolved_gd,
                                    scope_key=scope_key,
                                )
                                if item_dto is not None:
                                    newly_synced.append(item_dto)
                            except AppError as exc:
                                _safe_unlink(tmp_path)
                                if exc.status_code == 507:
                                    if rid not in self._quota_warned_runtimes:
                                        self._quota_warned_runtimes.add(rid)
                                        await self._event_bus.publish(
                                            "runtime.output_sync_warning",
                                            {
                                                "runtime_id": rid,
                                                "code": exc.code,
                                                "message": exc.message,
                                            },
                                            runtime_id=rid,
                                        )
                                    break
                            except Exception:
                                _safe_unlink(tmp_path)
                else:
                    handle = self._handles.get(rid) or RuntimeHandle(
                        endpoint_id=ep,
                        gpu_type=cast(GpuType, str(row["gpu_type"])),
                        requested_gpu_type=cast(
                            GpuType, str(row["requested_gpu_type"] or row["gpu_type"])
                        ),
                        high_mem=bool(row["high_mem"]),
                        vram_total_gb=float(row["vram_total_gb"] or 0.0),
                        session_name=(
                            f"{rid}_r{int(row['respawn_count'])}"
                            if "respawn_count" in cols and int(row["respawn_count"]) > 0
                            else rid
                        ),
                        ssh_available=(
                            bool(row["ssh_available"]) if "ssh_available" in cols else True
                        ),
                    )
                    remote_items: list[RemoteOutputFileInfo] = []
                    with contextlib.suppress(Exception):
                        remote_items = await self._driver.list_remote_outputs(handle, limit=200)
                    for item in remote_items:
                        if item.size_bytes <= 0:
                            continue
                        scope_key, resolved_gd = self._canonical_output_scope_key(
                            runtime_id=rid,
                            rel_path=item.rel_path,
                            gdrive_path=item.gdrive_path,
                            gdrive_outputs_mounted=gdrive_outputs_mounted,
                            gdrive_folder=gdrive_folder,
                        )
                        mtime_sec = int(item.mtime)
                        key = (scope_key, item.size_bytes, mtime_sec)
                        if key in seen_keys:
                            continue
                        if history_cutoff_ts is not None and (
                            item.mtime <= 0.0 or item.mtime < history_cutoff_ts
                        ):
                            seen_keys.add(key)
                            baseline_entries.append(
                                (
                                    scope_key,
                                    item.size_bytes,
                                    mtime_sec,
                                    rid,
                                    item.rel_path,
                                    resolved_gd,
                                    None,
                                    None,
                                    "baseline",
                                )
                            )
                            continue
                        tmp_path = (
                            asset_store.root_dir
                            / f".sync_{secrets.token_hex(8)}_{Path(item.filename).name}"
                        )
                        try:
                            await self._driver.download_remote_output(
                                handle, item.rel_path, tmp_path
                            )
                            item_dto = await self._ingest_synced_output(
                                runtime_id=rid,
                                endpoint_id=ep,
                                asset_store=asset_store,
                                tmp_path=tmp_path,
                                rel_path=item.rel_path,
                                filename=item.filename,
                                size_bytes=item.size_bytes,
                                mtime=item.mtime,
                                gdrive_path=resolved_gd,
                                scope_key=scope_key,
                            )
                            if item_dto is not None:
                                newly_synced.append(item_dto)
                        except AppError as exc:
                            _safe_unlink(tmp_path)
                            if exc.status_code == 507:
                                if rid not in self._quota_warned_runtimes:
                                    self._quota_warned_runtimes.add(rid)
                                    await self._event_bus.publish(
                                        "runtime.output_sync_warning",
                                        {
                                            "runtime_id": rid,
                                            "code": exc.code,
                                            "message": exc.message,
                                        },
                                        runtime_id=rid,
                                    )
                                break
                        except Exception:
                            _safe_unlink(tmp_path)
                if baseline_entries:
                    await self._record_synced_outputs(baseline_entries)
        return newly_synced

    async def unload_runtime_vram(
        self, runtime_id: str, req: RuntimeVramUnloadRequest
    ) -> RuntimeVramUnloadResponseDTO:
        """Gracefully unload resident GPU engine VRAM while keeping the Colab VM & SSD cache."""
        row = await self._load_runtime_row(runtime_id)
        if str(row["status"]) != "ready":
            raise _err(
                409,
                "runtime_not_ready",
                f"实例 '{runtime_id}' 当前状态为 '{row['status']}'，仅就绪实例支持显存卸载",
                etype="conflict_error",
            )
        cols = frozenset(row.keys())
        llm_port = (
            int(row["llm_local_port"])
            if "llm_local_port" in cols and row["llm_local_port"] is not None
            else None
        )
        comfy_port = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
        tts_port = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None

        port_by_engine: dict[str, int | None] = {
            "llm": llm_port,
            "comfyui": comfy_port,
            "tts": tts_port,
        }
        inflight_key_map = {"llm": "llm", "comfyui": "comfy", "tts": "tts"}

        if req.engine == "all":
            targets = [eng for eng, port in port_by_engine.items() if port is not None]
        else:
            if port_by_engine.get(req.engine) is None:
                raise _err(
                    409,
                    "engine_not_attached",
                    f"实例 '{runtime_id}' 未挂载 {req.engine} 引擎端口",
                    etype="conflict_error",
                )
            targets = [req.engine]

        if not req.force:
            for eng in targets:
                cnt = self.get_inflight_count(inflight_key_map[eng], runtime_id)
                if cnt > 0:
                    raise _err(
                        409,
                        "runtime_busy",
                        f"实例 '{runtime_id}' 的 {eng} 引擎当前有 {cnt} 个活跃推理任务，"
                        "请等待完成或传入 force=true",
                        etype="conflict_error",
                    )

        cached_telem = self._telemetry_cache.get(runtime_id)
        vram_before = (
            cached_telem.vram_used_gb
            if cached_telem is not None and cached_telem.vram_used_gb is not None
            else (float(row["vram_used_gb"]) if row["vram_used_gb"] is not None else None)
        )
        vram_total = (
            cached_telem.vram_total_gb
            if cached_telem is not None and cached_telem.vram_total_gb is not None
            else (float(row["vram_total_gb"]) if row["vram_total_gb"] is not None else None)
        )

        unloaded_engines: list[str] = []
        unloaded_models: list[str] = []
        details: dict[str, Any] = {}
        reported_after: float | None = None

        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            for eng in targets:
                unloaded_engines.append(eng)
                details[eng] = {"status": "ok", "mock": True}
            if "llm" in targets:
                unloaded_models.extend(_parse_models_json(row["models_json"]))
            reported_after = 0.0
            self._telemetry_cache[runtime_id] = self._build_mock_telemetry(
                runtime_id=runtime_id,
                vram_used_gb=0.0,
                vram_total_gb=float(vram_total or row["vram_total_gb"] or 0.0),
                high_mem=bool(row["high_mem"]),
            )
            async with self._db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE runtimes SET vram_used_gb = ?, updated_at = ? WHERE id = ?",
                    (0.0, _format_iso(self._clock.now()), runtime_id),
                )
        else:
            for eng in targets:
                port = port_by_engine[eng]
                if port is None:
                    continue
                if eng == "llm":
                    llm_cli = LlmClient(port=port, transport=self._comfy_http_transport)
                    try:
                        res = await llm_cli.unload_models(
                            model_id=req.model_id, force=req.force
                        )
                    finally:
                        await llm_cli.aclose()
                    details["llm"] = res
                    unloaded_engines.append("llm")
                    raw_unloaded = res.get("unloaded")
                    if isinstance(raw_unloaded, list):
                        unloaded_models.extend(str(m) for m in raw_unloaded)
                    if isinstance(res.get("vram_used_gb"), (int, float)):
                        reported_after = float(res["vram_used_gb"])
                elif eng == "comfyui":
                    comfy_cli = ComfyClient(port=port, transport=self._comfy_http_transport)
                    try:
                        res = await comfy_cli.free_memory(unload_models=True, free_memory=True)
                    finally:
                        await comfy_cli.aclose()
                    details["comfyui"] = res
                    unloaded_engines.append("comfyui")
                elif eng == "tts":
                    tts_cli = TtsClient(port=port, transport=self._comfy_http_transport)
                    try:
                        res = await tts_cli.unload_models(force=req.force)
                    finally:
                        await tts_cli.aclose()
                    details["tts"] = res
                    unloaded_engines.append("tts")
                    raw_unloaded = res.get("unloaded")
                    if isinstance(raw_unloaded, list):
                        unloaded_models.extend(str(m) for m in raw_unloaded)
                    if isinstance(res.get("vram_used_gb"), (int, float)):
                        reported_after = float(res["vram_used_gb"])
            await self.refresh_telemetry_once()
            refreshed = self._telemetry_cache.get(runtime_id)
            if refreshed is not None and refreshed.vram_used_gb is not None:
                reported_after = refreshed.vram_used_gb
            if refreshed is not None and refreshed.vram_total_gb is not None:
                vram_total = refreshed.vram_total_gb
            if reported_after is not None:
                async with self._db.write_transaction() as conn:
                    await conn.execute(
                        "UPDATE runtimes SET vram_used_gb = ?, updated_at = ? WHERE id = ?",
                        (round(reported_after, 2), _format_iso(self._clock.now()), runtime_id),
                    )

        await self.touch_activity(runtime_id)
        await self._event_bus.publish(
            "runtime.vram_unloaded",
            {
                "runtime_id": runtime_id,
                "unloaded_engines": unloaded_engines,
                "unloaded_models": unloaded_models,
                "vram_before_gb": vram_before,
                "vram_after_gb": reported_after,
            },
            runtime_id=runtime_id,
        )
        return RuntimeVramUnloadResponseDTO(
            runtime_id=runtime_id,
            unloaded_engines=unloaded_engines,
            unloaded_models=unloaded_models,
            vram_before_gb=vram_before,
            vram_after_gb=reported_after,
            vram_total_gb=vram_total,
            details=details,
        )

    async def warmup_runtime_llm(
        self, runtime_id: str, req: RuntimeLlmWarmupRequest
    ) -> RuntimeLlmWarmupResponseDTO:
        """Reload/prewarm LLM weights on a ready runtime from local SSD with full catalog specs."""
        row = await self._load_runtime_row(runtime_id)
        if str(row["status"]) != "ready":
            raise _err(
                409,
                "runtime_not_ready",
                f"实例 '{runtime_id}' 当前状态为 '{row['status']}'，无法预热 LLM",
                etype="conflict_error",
            )
        cols = frozenset(row.keys())
        llm_port = (
            int(row["llm_local_port"])
            if "llm_local_port" in cols and row["llm_local_port"] is not None
            else None
        )
        if llm_port is None:
            raise _err(
                409,
                "engine_not_attached",
                f"实例 '{runtime_id}' 未挂载 LLM 引擎端口",
                etype="conflict_error",
            )
        cat = await get_effective_catalog(self._db)
        by_id = {m.id: m for m in cat.models}
        targets = [m.strip() for m in req.models if m.strip()]
        if not targets:
            targets = [
                mid
                for mid in _parse_models_json(row["models_json"])
                if (spec := by_id.get(mid)) is not None and spec.engine == "llm"
            ]
        if not targets:
            raise _err(
                400,
                "no_llm_models_specified",
                "未指定要加载的 LLM 模型，且实例当前未绑定 LLM 模型",
                param="models",
            )
        manifest = await self._build_comfy_manifest(targets)
        raw_specs = (
            (manifest.get("models") or manifest.get("llm_models"))
            if isinstance(manifest, dict)
            else None
        )
        model_specs = raw_specs if isinstance(raw_specs, list) and raw_specs else None

        if self._settings.driver_mode == "mock" and self._comfy_http_transport is None:
            status_str = "warming" if req.background else "ok"
            loaded_models = list(targets)
            telem = self._telemetry_cache.get(runtime_id)
            vram_used = telem.vram_used_gb if telem is not None else None
            vram_total = telem.vram_total_gb if telem is not None else None
        else:
            llm_cli = LlmClient(port=llm_port, transport=self._comfy_http_transport)
            try:
                res = await llm_cli.warmup_models(
                    targets, model_specs=model_specs, background=req.background
                )
            finally:
                await llm_cli.aclose()
            status_str = str(res.get("status") or "ok")
            raw_loaded = res.get("loaded_models")
            loaded_models = (
                [str(m) for m in raw_loaded] if isinstance(raw_loaded, list) else list(targets)
            )
            await self.refresh_telemetry_once()
            telem = self._telemetry_cache.get(runtime_id)
            vram_used = telem.vram_used_gb if telem is not None else None
            vram_total = telem.vram_total_gb if telem is not None else None
            if vram_used is not None:
                async with self._db.write_transaction() as conn:
                    await conn.execute(
                        "UPDATE runtimes SET vram_used_gb = ?, updated_at = ? WHERE id = ?",
                        (round(vram_used, 2), _format_iso(self._clock.now()), runtime_id),
                    )

        await self.touch_activity(runtime_id)
        await self._event_bus.publish(
            "runtime.llm_warmed",
            {
                "runtime_id": runtime_id,
                "status": status_str,
                "models": targets,
                "loaded_models": loaded_models,
            },
            runtime_id=runtime_id,
        )
        return RuntimeLlmWarmupResponseDTO(
            runtime_id=runtime_id,
            status=status_str,
            models=targets,
            loaded_models=loaded_models,
            vram_used_gb=vram_used,
            vram_total_gb=vram_total,
        )

    async def update_runtime_models(
        self, runtime_id: str, req: RuntimeModelsPatchRequest
    ) -> RuntimeDTO:
        """Dynamically add/remove/replace registered catalog models on a runtime."""
        row = await self._load_runtime_row(runtime_id)
        cat = await get_effective_catalog(self._db)
        by_id = {m.id: m for m in cat.models}

        if req.set_models is not None:
            next_models = list(dict.fromkeys(m.strip() for m in req.set_models if m.strip()))
        else:
            current = _parse_models_json(row["models_json"])
            removals = {m.strip() for m in req.remove_models if m.strip()}
            next_models = [m for m in current if m not in removals]
            for raw_add in req.add_models:
                mid = raw_add.strip()
                if mid and mid not in next_models:
                    next_models.append(mid)

        unknown = [mid for mid in next_models if mid not in by_id]
        if unknown:
            raise _err(
                400,
                "unknown_model",
                f"以下模型未在目录中注册: {', '.join(unknown)}",
                param="models",
            )

        now_iso = _format_iso(self._clock.now())
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET models_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(next_models, ensure_ascii=False), now_iso, runtime_id),
            )
        updated = await self._load_runtime_row(runtime_id)
        dto = self._row_to_dto(updated)
        await self._event_bus.publish(
            "runtime.models_updated",
            {"runtime_id": runtime_id, "models": next_models},
            runtime_id=runtime_id,
        )
        return dto

    async def exec_safe_python_on_runtime(
        self, runtime_id: str, req: RuntimeSafeExecRequest
    ) -> RuntimeSafeExecResponseDTO:
        """Execute Watchdog-guarded Python code on a ready runtime via its notebook cell."""
        assert_colab_code_safe(req.code)
        execution = await self.run_runtime_notebook_cell(
            runtime_id,
            req.cell_id,
            NotebookCellRunRequest(
                code_override=req.code,
                save_before_run=req.save_cell,
                timeout_sec=req.timeout_sec,
            ),
        )
        synced: list[RuntimeOutputItemDTO] = []
        if req.sync_outputs and execution.status == "succeeded":
            synced = await self.sync_runtime_outputs_once(runtime_id=runtime_id)
        return RuntimeSafeExecResponseDTO(
            runtime_id=runtime_id,
            execution=execution,
            synced_outputs=synced,
        )
