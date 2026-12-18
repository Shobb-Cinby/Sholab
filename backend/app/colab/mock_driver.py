"""Deterministic zero-CU MockColabDriver with fault-injection knobs for tests & local dev."""

from __future__ import annotations

import asyncio
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.colab.driver import (
    DriveMountResult,
    DriverError,
    GpuMismatchError,
    HealthStatus,
    KernelCellOutput,
    ProgressCallback,
    RemoteAccountInfo,
    RemoteOutputFileInfo,
    RemoteSessionInfo,
    RemoteUsageInfo,
    RuntimeHandle,
    TunnelHandle,
    validate_gpu_type,
    validate_slug,
)
from app.db.database import utc_now_iso
from app.schemas import GpuType

_GPU_VRAM_GB: dict[GpuType, float] = {
    "T4": 15.0, "L4": 22.5, "A100": 40.0, "G4": 96.0, "H100": 80.0,
}
_GPU_CU_PER_HOUR: dict[str, float] = {
    "T4": 1.15, "L4": 1.94, "A100": 6.77, "G4": 10.05, "H100": 18.05,
}


class MockColabDriver:
    """In-memory zero-CU ColabDriver with deterministic fault injection."""

    def __init__(
        self,
        *,
        balance_cu: float = 2702.17,
        provision_delay_sec: float = 0.0,
        bootstrap_delay_sec: float = 0.0,
        inject_gpu_mismatch: GpuType | None = None,
        inject_orphan_session: RemoteSessionInfo | str | None = None,
        inject_stop_exit0_orphan: bool = False,
        inject_nonzero_usage_after_stop: float | None = None,
        inject_provision_error: Exception | str | None = None,
        inject_provision_errors: list[Exception | str] | None = None,
        inject_adopt_error: Exception | str | None = None,
        inject_drive_auth_url: str | None = None,
        inject_cell_errors: dict[str, str] | None = None,
        inject_ssh_unavailable: bool = False,
        account_email: str | None = "mock-colab@example.com",
        inject_usage_error: Exception | None = None,
        inject_account_error: Exception | None = None,
    ) -> None:
        self.balance_cu = balance_cu
        self.provision_delay_sec = provision_delay_sec
        self.bootstrap_delay_sec = bootstrap_delay_sec
        self.inject_gpu_mismatch = inject_gpu_mismatch
        self.inject_gpu_vram_gb: float | None = None
        self.inject_gpu_model_name: str | None = None
        self.inject_orphan_session = inject_orphan_session
        self.inject_stop_exit0_orphan = inject_stop_exit0_orphan
        self.inject_nonzero_usage_after_stop = inject_nonzero_usage_after_stop
        self.inject_provision_error = inject_provision_error
        self.inject_provision_errors: list[Exception | str] = list(inject_provision_errors or [])
        self.inject_adopt_error = inject_adopt_error
        self.inject_drive_auth_url = inject_drive_auth_url
        self.inject_cell_errors: dict[str, str] = dict(inject_cell_errors or {})
        self.inject_ssh_unavailable = inject_ssh_unavailable
        self.account_email = account_email
        self.inject_usage_error = inject_usage_error
        self.inject_account_error = inject_account_error
        self.usage_calls: int = 0
        self.account_info_calls: int = 0
        self.provision_attempts: int = 0

        self.remote_sessions: dict[str, RemoteSessionInfo] = {}
        self.active_tunnels: dict[str, TunnelHandle] = {}
        self.stopped_endpoints: list[str] = []
        self.unassigned_endpoints: list[str] = []
        self.closed_tunnels: list[str] = []
        self.removed_local_sessions: list[str] = []
        self.bootstrap_calls: list[dict[str, Any]] = []
        self.staged_files: list[dict[str, Any]] = []
        self.executed_cells: list[dict[str, Any]] = []
        self.mounted_drives: list[str] = []
        self.remote_output_files: dict[str, dict[str, bytes]] = {}
        self._next_pid = 50000

        if inject_orphan_session is not None:
            self._register_injected_orphan(inject_orphan_session)

    def _register_injected_orphan(self, orphan: RemoteSessionInfo | str) -> RemoteSessionInfo:
        info = (
            orphan
            if isinstance(orphan, RemoteSessionInfo)
            else RemoteSessionInfo(
                endpoint_id=orphan,
                gpu_type="L4",
                created_at=utc_now_iso(),
                is_orphan_marker=True,
                raw_line=f"[?] {orphan} L4",
            )
        )
        self.remote_sessions[info.endpoint_id] = info
        return info

    def add_orphan_session(
        self,
        endpoint_id: str,
        *,
        gpu_type: str = "L4",
        created_at: str | None = None,
        is_orphan_marker: bool = True,
    ) -> RemoteSessionInfo:
        info = RemoteSessionInfo(
            endpoint_id=endpoint_id,
            gpu_type=gpu_type,
            created_at=created_at or utc_now_iso(),
            is_orphan_marker=is_orphan_marker,
            raw_line=f"[?] {endpoint_id} {gpu_type}",
        )
        self.remote_sessions[endpoint_id] = info
        return info

    async def provision(
        self,
        *,
        runtime_id: str,
        session_name: str,
        gpu_type: GpuType,
        high_mem: bool = False,
        allow_fallback: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RuntimeHandle:
        validate_slug(runtime_id, field_name="runtime_id")
        validate_slug(session_name, field_name="session_name")
        requested_gpu = validate_gpu_type(gpu_type)
        self.provision_attempts += 1
        if on_progress is not None:
            on_progress("allocating_gpu", f"向 Colab 申请分配 {requested_gpu} GPU", session_name)
        if self.provision_delay_sec > 0:
            await asyncio.sleep(self.provision_delay_sec)
        if self.inject_provision_errors:
            err = self.inject_provision_errors.pop(0)
            if isinstance(err, Exception):
                raise err
            raise DriverError("provision_failed", str(err))
        if self.inject_provision_error is not None:
            if isinstance(self.inject_provision_error, Exception):
                raise self.inject_provision_error
            raise DriverError("provision_failed", str(self.inject_provision_error))

        endpoint_id = f"m-s-mock-{uuid.uuid4().hex[:12]}"
        actual_gpu: GpuType = (
            validate_gpu_type(self.inject_gpu_mismatch)
            if self.inject_gpu_mismatch is not None
            else requested_gpu
        )
        self.remote_sessions[endpoint_id] = RemoteSessionInfo(
            endpoint_id=endpoint_id,
            session_name=session_name,
            gpu_type=actual_gpu,
            created_at=utc_now_iso(),
            raw_line=f"{session_name} {endpoint_id} {actual_gpu}",
        )
        if actual_gpu != requested_gpu and not allow_fallback:
            await self.unassign_endpoint(endpoint_id)
            raise GpuMismatchError(
                requested_gpu=requested_gpu, actual_gpu=actual_gpu, endpoint_id=endpoint_id
            )
        actual_vram = (
            float(self.inject_gpu_vram_gb)
            if self.inject_gpu_vram_gb is not None
            else _GPU_VRAM_GB[actual_gpu]
        )
        actual_model = self.inject_gpu_model_name or (
            f"NVIDIA A100-SXM4-{int(round(actual_vram))}GB"
            if actual_gpu == "A100"
            else f"Mock NVIDIA {actual_gpu}"
        )
        return RuntimeHandle(
            endpoint_id=endpoint_id,
            gpu_type=actual_gpu,
            requested_gpu_type=requested_gpu,
            high_mem=high_mem,
            vram_total_gb=actual_vram,
            gpu_model_name=actual_model,
            session_name=session_name,
        )

    async def adopt_session(
        self,
        *,
        runtime_id: str,
        session_name: str,
        endpoint_id: str,
        allow_kernel_fallback: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RuntimeHandle:
        validate_slug(runtime_id, field_name="runtime_id")
        validate_slug(session_name, field_name="session_name")
        validate_slug(endpoint_id, field_name="endpoint_id")
        if on_progress is not None:
            on_progress("adopting_session", f"接管远端 Colab 会话 {endpoint_id}", session_name)
        if self.inject_adopt_error is not None:
            if isinstance(self.inject_adopt_error, Exception):
                raise self.inject_adopt_error
            raise DriverError(
                "adopt_verify_failed", str(self.inject_adopt_error), endpoint_id=endpoint_id
            )

        await self.list_remote_sessions()
        target = self.remote_sessions.get(endpoint_id)
        if target is None:
            raise DriverError(
                "orphan_not_found",
                f"远端 Colab 会话 {endpoint_id} 不存在或已过期。",
                endpoint_id=endpoint_id,
            )

        if self.inject_ssh_unavailable and not allow_kernel_fallback:
            raise DriverError(
                "adopt_ssh_unsupported",
                "目标 Colab 实例未开启原生 /colab/ssh 端点（HTTP 404），无法通过 SSH 隧道接管。",
                endpoint_id=endpoint_id,
            )

        actual_gpu = validate_gpu_type(target.gpu_type or "L4")
        self.remote_sessions[endpoint_id] = RemoteSessionInfo(
            endpoint_id=endpoint_id,
            session_name=session_name,
            gpu_type=actual_gpu,
            created_at=target.created_at,
            is_orphan_marker=False,
            raw_line=f"[{session_name}] {endpoint_id} | Hardware: {actual_gpu} | Variant: GPU",
        )
        actual_vram = (
            float(self.inject_gpu_vram_gb)
            if self.inject_gpu_vram_gb is not None
            else _GPU_VRAM_GB[actual_gpu]
        )
        actual_model = self.inject_gpu_model_name or (
            f"NVIDIA A100-SXM4-{int(round(actual_vram))}GB"
            if actual_gpu == "A100"
            else f"Mock NVIDIA {actual_gpu}"
        )
        return RuntimeHandle(
            endpoint_id=endpoint_id,
            gpu_type=actual_gpu,
            requested_gpu_type=actual_gpu,
            high_mem=False,
            vram_total_gb=actual_vram,
            gpu_model_name=actual_model,
            session_name=session_name,
            ssh_available=not self.inject_ssh_unavailable,
        )

    async def remove_local_session(self, session_name: str) -> None:
        validate_slug(session_name, field_name="session_name")
        self.removed_local_sessions.append(session_name)
        for ep, info in list(self.remote_sessions.items()):
            if info.session_name == session_name:
                self.remote_sessions[ep] = RemoteSessionInfo(
                    endpoint_id=info.endpoint_id,
                    session_name=None,
                    gpu_type=info.gpu_type,
                    created_at=info.created_at,
                    is_orphan_marker=True,
                    raw_line=f"[?] {info.endpoint_id} {info.gpu_type or 'L4'}",
                )

    async def bootstrap(
        self,
        handle: RuntimeHandle,
        *,
        models: list[str],
        engines: set[str],
        warmup_models: bool = True,
        comfy_manifest: dict[str, Any] | None = None,
        runtime_secrets: dict[str, str] | None = None,
        gdrive_folder: str | None = None,
        gdrive_sync_dirs: Sequence[str] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        if on_progress is not None:
            on_progress(
                "bootstrapping_env",
                "初始化 GPU 运行环境与推理服务",
                ",".join(sorted(engines)) or None,
            )
        self.bootstrap_calls.append(
            {
                "endpoint_id": handle.endpoint_id,
                "models": list(models),
                "engines": set(engines),
                "warmup_models": warmup_models,
                "comfy_manifest": comfy_manifest,
                "runtime_secrets": dict(runtime_secrets) if runtime_secrets else None,
                "gdrive_folder": gdrive_folder,
                "gdrive_sync_dirs": (
                    list(gdrive_sync_dirs) if gdrive_sync_dirs is not None else None
                ),
            }
        )
        if self.bootstrap_delay_sec > 0:
            await asyncio.sleep(self.bootstrap_delay_sec)

    def get_colab_web_url(self, endpoint_id: str) -> str:
        safe_ep = validate_slug(endpoint_id, field_name="endpoint_id")
        backend_path = f"/tun/m/{safe_ep}"
        dbu = urllib.parse.quote(backend_path, safe="")
        return (
            f"https://colab.research.google.com/notebooks/empty.ipynb"
            f"?dbu={dbu}#datalabBackendUrl=https://colab.research.google.com{backend_path}"
        )

    async def stage_runtime_files(
        self,
        handle: RuntimeHandle,
        *,
        engines: set[str],
        comfy_manifest: dict[str, Any] | None = None,
        runtime_secrets: dict[str, str] | None = None,
        notebook_ipynb: dict[str, Any] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        if on_progress is not None:
            on_progress("staging_files", "上传启动脚本与配置清单", handle.endpoint_id)
        self.staged_files.append(
            {
                "endpoint_id": handle.endpoint_id,
                "engines": set(engines),
                "has_manifest": comfy_manifest is not None,
                "has_secrets": bool(runtime_secrets),
                "notebook_cells_count": (
                    len(notebook_ipynb.get("cells", [])) if notebook_ipynb else 0
                ),
            }
        )

    async def execute_kernel_cell(
        self,
        handle: RuntimeHandle,
        code: str,
        *,
        on_output: Callable[[KernelCellOutput], None] | None = None,
        timeout_sec: float = 600.0,
    ) -> list[KernelCellOutput]:
        _ = timeout_sec
        self.executed_cells.append({"endpoint_id": handle.endpoint_id, "code": code})
        if handle.endpoint_id not in self.remote_sessions:
            raise DriverError(
                "kernel_execution_failed",
                f"Remote session {handle.endpoint_id} is not active",
                endpoint_id=handle.endpoint_id,
            )
        for marker, err_msg in self.inject_cell_errors.items():
            if marker in code:
                err_out = KernelCellOutput(
                    output_type="error",
                    ename="RuntimeError",
                    evalue=err_msg,
                    traceback=[f"RuntimeError: {err_msg}"],
                )
                if on_output:
                    on_output(err_out)
                return [err_out]
        line = f"[mock-kernel] executed {len(code)} chars on {handle.endpoint_id}\n"
        out = KernelCellOutput(output_type="stream", stream="stdout", text=line)
        if on_output:
            on_output(out)
        return [out]

    async def mount_gdrive(
        self,
        handle: RuntimeHandle,
        *,
        on_auth_url: Callable[[str], None] | None = None,
        confirm_event: threading.Event | None = None,
        abort_event: threading.Event | None = None,
        timeout_sec: float = 300.0,
    ) -> DriveMountResult:
        if self.inject_drive_auth_url:
            if on_auth_url:
                on_auth_url(self.inject_drive_auth_url)
            if confirm_event is None:
                return DriveMountResult(
                    status="auth_required",
                    auth_url=self.inject_drive_auth_url,
                    message="Waiting for Google Drive OAuth consent",
                )
            confirmed = await asyncio.to_thread(confirm_event.wait, timeout_sec)
            if (abort_event is not None and abort_event.is_set()) or not confirmed:
                return DriveMountResult(
                    status="auth_required",
                    auth_url=self.inject_drive_auth_url,
                    message="Google Drive OAuth was not confirmed before timeout/cancel",
                )
        if handle.endpoint_id not in self.mounted_drives:
            self.mounted_drives.append(handle.endpoint_id)
        return DriveMountResult(
            status="mounted",
            mount_path="/content/drive",
            message="Google Drive mounted successfully",
        )

    async def list_remote_outputs(
        self, handle: RuntimeHandle, *, limit: int = 200
    ) -> list[RemoteOutputFileInfo]:
        files = self.remote_output_files.get(handle.endpoint_id, {})
        now_ts = round(time.time(), 3)
        items: list[RemoteOutputFileInfo] = []
        for rel_path, content in list(files.items())[: max(1, limit)]:
            name = rel_path.rsplit("/", 1)[-1]
            mime = (
                "image/png"
                if name.lower().endswith(".png")
                else (
                    "image/jpeg"
                    if name.lower().endswith((".jpg", ".jpeg"))
                    else "application/octet-stream"
                )
            )
            items.append(
                RemoteOutputFileInfo(
                    rel_path=rel_path,
                    filename=name,
                    size_bytes=len(content),
                    mtime=now_ts,
                    mime_type=mime,
                )
            )
        return items

    async def download_remote_output(
        self, handle: RuntimeHandle, remote_path: str, local_dest: Path
    ) -> None:
        files = self.remote_output_files.get(handle.endpoint_id, {})
        if remote_path not in files:
            raise DriverError(
                "output_not_found",
                f"Remote output file '{remote_path}' not found",
                endpoint_id=handle.endpoint_id,
            )
        data = files[remote_path]
        await asyncio.to_thread(local_dest.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(local_dest.write_bytes, data)

    async def open_tunnel(
        self,
        handle: RuntimeHandle,
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TunnelHandle:
        if on_progress is not None:
            on_progress("opening_tunnel", "建立 SSH 端口转发隧道并探测服务健康", handle.endpoint_id)
        self._next_pid += 1
        pid = self._next_pid
        argv = ["ssh", "-N"]
        if comfy_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{comfy_local_port}:127.0.0.1:8188"])
        if tts_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{tts_local_port}:127.0.0.1:8190"])
        if llm_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{llm_local_port}:127.0.0.1:8191"])
        argv.append(handle.session_name or handle.endpoint_id)
        tunnel = TunnelHandle(
            endpoint_id=handle.endpoint_id,
            comfy_local_port=comfy_local_port,
            tts_local_port=tts_local_port,
            llm_local_port=llm_local_port,
            pid=pid,
            pgid=pid,
            argv=argv,
            session_name=handle.session_name or handle.endpoint_id,
        )
        self.active_tunnels[handle.endpoint_id] = tunnel
        return tunnel

    def drop_tunnel(self, endpoint_id: str) -> None:
        self.active_tunnels.pop(endpoint_id, None)

    def kill_remote_session(self, endpoint_id: str) -> None:
        self.remote_sessions.pop(endpoint_id, None)
        self.active_tunnels.pop(endpoint_id, None)

    async def close_tunnel(self, tunnel: TunnelHandle) -> None:
        self.active_tunnels.pop(tunnel.endpoint_id, None)
        self.closed_tunnels.append(tunnel.endpoint_id)

    async def check_health_detailed(
        self,
        handle: RuntimeHandle,
        tunnel: TunnelHandle | None,
        *,
        comfy_local_port: int | None = None,
        tts_local_port: int | None = None,
        llm_local_port: int | None = None,
    ) -> HealthStatus:
        remote_alive = handle.endpoint_id in self.remote_sessions
        active_tun = self.active_tunnels.get(handle.endpoint_id)
        ports_match_active = (
            active_tun is not None
            and (
                comfy_local_port is not None
                or tts_local_port is not None
                or llm_local_port is not None
            )
            and active_tun.comfy_local_port == comfy_local_port
            and active_tun.tts_local_port == tts_local_port
            and active_tun.llm_local_port == llm_local_port
        )
        tunnel_alive = remote_alive and active_tun is not None and (
            tunnel is not None or ports_match_active
        )
        detail = (
            "ok"
            if (remote_alive and tunnel_alive)
            else ("ssh_tunnel_disconnected" if remote_alive else "remote_session_gone")
        )
        return HealthStatus(remote_alive=remote_alive, tunnel_alive=tunnel_alive, detail=detail)

    async def health_check(self, handle: RuntimeHandle, tunnel: TunnelHandle | None) -> bool:
        st = await self.check_health_detailed(handle, tunnel)
        return st.remote_alive and st.tunnel_alive

    async def stop(self, *, endpoint_id: str, session_name: str | None = None) -> None:
        _ = session_name
        self.stopped_endpoints.append(endpoint_id)
        if self.inject_stop_exit0_orphan:
            existing = self.remote_sessions.get(endpoint_id)
            if existing is not None:
                self.remote_sessions[endpoint_id] = RemoteSessionInfo(
                    endpoint_id=existing.endpoint_id,
                    gpu_type=existing.gpu_type,
                    created_at=existing.created_at,
                    is_orphan_marker=True,
                    raw_line=f"[?] {existing.endpoint_id} {existing.gpu_type or 'UNKNOWN'}",
                )
            return
        self.remote_sessions.pop(endpoint_id, None)
        self.active_tunnels.pop(endpoint_id, None)

    async def unassign_endpoint(self, endpoint_id: str) -> bool:
        self.unassigned_endpoints.append(endpoint_id)
        removed = self.remote_sessions.pop(endpoint_id, None) is not None
        self.active_tunnels.pop(endpoint_id, None)
        inj = self.inject_orphan_session
        if (isinstance(inj, RemoteSessionInfo) and inj.endpoint_id == endpoint_id) or (
            isinstance(inj, str) and inj == endpoint_id
        ):
            self.inject_orphan_session = None
        return removed

    async def list_remote_sessions(self) -> list[RemoteSessionInfo]:
        inj = self.inject_orphan_session
        if inj is not None:
            ep_id = inj.endpoint_id if isinstance(inj, RemoteSessionInfo) else inj
            if ep_id not in self.remote_sessions:
                self._register_injected_orphan(inj)
        return list(self.remote_sessions.values())

    async def get_usage(self) -> RemoteUsageInfo:
        self.usage_calls += 1
        if self.inject_usage_error is not None:
            raise self.inject_usage_error
        burn = sum(
            _GPU_CU_PER_HOUR.get(s.gpu_type or "", 1.15) for s in self.remote_sessions.values()
        )
        if self.inject_nonzero_usage_after_stop is not None:
            burn = max(burn, float(self.inject_nonzero_usage_after_stop))
        return RemoteUsageInfo(
            balance_cu=self.balance_cu,
            active_burn_rate_cu_hr=round(burn, 2),
            active_assignments=len(self.remote_sessions),
            raw_output=(
                f"Balance: {self.balance_cu:.2f} CU | Burn rate: {burn:.2f} CU/hr | "
                f"Active assignments: {len(self.remote_sessions)}"
            ),
        )

    async def get_account_info(self) -> RemoteAccountInfo:
        self.account_info_calls += 1
        if self.inject_account_error is not None:
            raise self.inject_account_error
        return RemoteAccountInfo(
            email=self.account_email,
            auth_provider="mock",
            authenticated=True,
            detail="expires_in=60m",
        )
