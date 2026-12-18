"""Production RealColabDriver for native Linux VPS driving google-colab-cli and SSH tunnels."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import mimetypes
import os
import re
import shlex
import signal
import socket
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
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
    is_colab_auth_error,
    normalize_gpu_name_from_nvidia_smi,
    parse_colab_sessions,
    parse_colab_usage,
    parse_colab_whoami,
    validate_gpu_type,
    validate_slug,
)
from app.errors import redact_secrets
from app.schemas import GpuType

logger = logging.getLogger("app.colab.real_driver")

_COLAB_GPU_FLAG_MAP: dict[GpuType, str] = {
    "T4": "T4", "L4": "L4", "A100": "A100", "G4": "G4", "H100": "H100",
}
# #1002: L4, G4, H100 are single-shape High-RAM GPUs; passing --high-mem (shape=hm) hits HTTP 400.
_SINGLE_SHAPE_HIGH_MEM_GPUS: frozenset[GpuType] = frozenset({"L4", "G4", "H100"})
_ENDPOINT_LINE_PATTERN = re.compile(
    r"\b((?:m-s-|(?:gpu|tpu|cpu)-[a-z0-9]+-s-)[a-zA-Z0-9_-]+)\b"
)
_FORBIDDEN_CONFIG_CHAR_PATTERN = re.compile(r"[\r\n\x00]")
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CLI_SHIM_DIR = Path(__file__).resolve().parent / "cli_shim"


def _is_ssh_unavailable_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        marker in low
        for marker in (
            "http 403",
            "forbidden (http 403)",
            "http 404",
            "endpoint not found (http 404)",
            "/colab/ssh",
        )
    )


def classify_colab_cli_error(
    raw_output: str, *, rc: int, requested_gpu: GpuType | None = None
) -> tuple[str, str, bool]:
    """Classify google-colab-cli failures into (code, concise_message, retryable)."""
    cleaned = _ANSI_ESCAPE_PATTERN.sub("", redact_secrets(raw_output)).strip()
    gpu_label = requested_gpu or "GPU"

    tail = cleaned
    if "╰" in cleaned and "╯" in cleaned:
        after_box = cleaned.rsplit("╯", 1)[-1].strip()
        if after_box:
            tail = re.sub(r"\s+", " ", after_box).strip()
    elif "Traceback (most recent call last)" in cleaned:
        non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if non_empty:
            tail = non_empty[-1]

    low = f"{tail}\n{cleaned}".lower()
    if any(
        k in low
        for k in (
            "service unavailable",
            " 503",
            "http 503",
            "bad gateway",
            " 502",
            "http 502",
            "gateway timeout",
            " 504",
            "http 504",
        )
    ):
        status_label = (
            "HTTP 502"
            if (" 502" in low or "http 502" in low or "bad gateway" in low)
            else "HTTP 504"
            if (" 504" in low or "http 504" in low or "gateway timeout" in low)
            else "HTTP 503"
        )
        return (
            "provision_upstream_unavailable",
            f"Google Colab 上游 {gpu_label} 算力池临时不可用（{status_label}），"
            "请点击「重试启动」或通过「修改配置重启」切换其他 GPU 型号。",
            True,
        )
    if any(
        k in low
        for k in (
            "too many assignments",
            "toomanyassignmentserror",
            "too many requests",
            " 429",
            "allocation refused",
            "precondition failed",
            "capacity limit",
        )
    ):
        return (
            "provision_capacity_limited",
            "Google Colab 账号并发实例数或算力配额临时达到上限，请先停止闲置实例或稍后重试。",
            True,
        )
    if any(
        k in low
        for k in (
            "read timed out",
            "timed out",
            "connectionerror",
            "connection reset",
            "remotedisconnected",
            "temporary failure in name resolution",
            "chunkedencodingerror",
        )
    ):
        return (
            "provision_network_timeout",
            f"连接 Google Colab 申请 {gpu_label} 超时或网络波动，可稍后重试。",
            True,
        )
    if "backend rejected accelerator" in low:
        return (
            "provision_accelerator_rejected",
            f"Google Colab 拒绝分配 {gpu_label} 规格（可能为账号权限或规格不兼容），"
            "请点击「修改配置重启」切换其他 GPU 型号。",
            False,
        )
    if any(
        k in low
        for k in ("invalid_grant", "401 unauthorized", "unauthenticated", "refresherror")
    ):
        return (
            "provision_auth_failed",
            "Google Colab ADC 凭据鉴权失败或已过期，请检查服务器 ADC 登录状态。",
            False,
        )

    compact = re.sub(r"\s+", " ", tail).strip()
    return (
        "provision_failed",
        f"colab new failed (rc={rc}): {compact[:397] + '...' if len(compact) > 400 else compact}",
        False,
    )


def summarize_colab_cli_error(
    raw_output: str, *, rc: int, requested_gpu: GpuType | None = None
) -> str:
    """Turn noisy google-colab-cli Rich tracebacks into concise, actionable error messages."""
    return classify_colab_cli_error(raw_output, rc=rc, requested_gpu=requested_gpu)[1]


def _validate_persistent_config_path(config_path: Path) -> Path:
    raw = str(config_path)
    if not raw.strip() or _FORBIDDEN_CONFIG_CHAR_PATTERN.search(raw):
        raise ValueError("colab_config_path must be a non-empty path without control characters")
    norm = raw.replace("\\", "/").rstrip("/")
    if norm == "/tmp" or norm.startswith("/tmp/"):
        raise ValueError("colab_config_path MUST be a persistent path and NEVER under /tmp/")
    return config_path


def _validate_binary_name(binary: str, field_name: str) -> str:
    if not binary.strip() or _FORBIDDEN_CONFIG_CHAR_PATTERN.search(binary):
        raise ValueError(f"{field_name} must be a valid executable path/name")
    return binary.strip()


def parse_nvidia_smi_output(stdout: str) -> tuple[str, GpuType | None, float]:
    """Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` output."""
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        name_part, mem_part = line.split(",", 1)
        gpu_name = name_part.strip()
        mem_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", mem_part)
        vram_gb = 0.0
        if mem_m:
            val = float(mem_m.group(1))
            is_gb = "gib" in mem_part.lower() or "gb" in mem_part.lower()
            vram_gb = round(val if is_gb else val / 1024.0, 2)
        return (gpu_name, normalize_gpu_name_from_nvidia_smi(gpu_name), vram_gb)
    return ("", None, 0.0)


class RealColabDriver:
    """Native Linux ColabDriver using google-colab-cli and a single persistent SSH -N tunnel."""

    def __init__(
        self,
        *,
        colab_cli_bin: str = "colab",
        colab_config_path: Path | None = None,
        ssh_bin: str = "ssh",
        ssh_key_path: Path | None = None,
        request_timeout_sec: int = 300,
        templates_dir: Path | None = None,
        cli_assign_retries: int = 0,
    ) -> None:
        self.colab_cli_bin = _validate_binary_name(colab_cli_bin, "colab_cli_bin")
        self.ssh_bin = _validate_binary_name(ssh_bin, "ssh_bin")
        self.colab_config_path = _validate_persistent_config_path(
            colab_config_path or (Path.home() / ".config" / "colab")
        )
        self.ssh_key_path = ssh_key_path or (Path.home() / ".ssh" / "id_ed25519_colab")
        self.request_timeout_sec = max(30, int(request_timeout_sec))
        self.templates_dir = templates_dir or (
            Path(__file__).resolve().parents[3] / "colab_templates"
        )
        self.cli_assign_retries = max(0, int(cli_assign_retries))
        self._tunnel_drain_tasks: dict[int, asyncio.Task[None]] = {}

    async def _ensure_ssh_key(self) -> Path:
        pub_path = Path(f"{self.ssh_key_path}.pub")
        key_ok, pub_ok = await asyncio.to_thread(
            lambda: (self.ssh_key_path.exists(), pub_path.exists())
        )
        if key_ok and pub_ok:
            return self.ssh_key_path
        await asyncio.to_thread(self.ssh_key_path.parent.mkdir, parents=True, exist_ok=True)
        if not key_ok:
            proc = await asyncio.create_subprocess_exec(
                "ssh-keygen", "-t", "ed25519", "-N", "", "-C", "colab-studio", "-f",
                str(self.ssh_key_path),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _out, err = await proc.communicate()
            if proc.returncode != 0:
                err_txt = err.decode("utf-8", errors="replace").strip()
                raise DriverError(
                    "ssh_key_generation_failed",
                    f"ssh-keygen failed (rc={proc.returncode}): {err_txt}",
                )
        return self.ssh_key_path

    def build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["COLAB_CLI_REQUEST_TIMEOUT"] = str(self.request_timeout_sec)
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(self.cli_assign_retries)
        env["COLAB_CLI_RETRY_BACKOFF"] = "0"
        if _CLI_SHIM_DIR.is_dir():
            shim_str = str(_CLI_SHIM_DIR)
            raw_pp = env.get("PYTHONPATH", "")
            parts = [p for p in raw_pp.split(os.pathsep) if p] if raw_pp else []
            if shim_str not in parts:
                parts.insert(0, shim_str)
            env["PYTHONPATH"] = os.pathsep.join(parts)
        return env

    def build_colab_argv(self, *subcommand_args: str) -> list[str]:
        return [
            self.colab_cli_bin, "--auth", "adc", "--config", str(self.colab_config_path),
            *subcommand_args,
        ]

    def build_proxy_command(self, session_name: str) -> str:
        safe = validate_slug(session_name, field_name="session_name")
        return " ".join(
            [
                shlex.quote(self.colab_cli_bin), "--auth", "adc", "--config",
                shlex.quote(str(self.colab_config_path)), "ssh", "--proxy-mode",
                "-s", shlex.quote(safe), "-i", shlex.quote(str(self.ssh_key_path)),
                "--colab-internal-mode", "cmd",
            ]
        )

    def build_ssh_tunnel_argv(
        self,
        *,
        session_name: str,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
    ) -> list[str]:
        safe = validate_slug(session_name, field_name="session_name")
        if comfy_local_port is None and tts_local_port is None and llm_local_port is None:
            raise DriverError(
                "invalid_tunnel_ports",
                "At least one local port (comfy_local_port, tts_local_port, "
                "or llm_local_port) must be specified",
            )
        argv = [
            self.ssh_bin, "-N", "-i", str(self.ssh_key_path),
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "-o", "ExitOnForwardFailure=yes",
            "-o", f"ProxyCommand={self.build_proxy_command(safe)}",
        ]
        if comfy_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{int(comfy_local_port)}:127.0.0.1:8188"])
        if tts_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{int(tts_local_port)}:127.0.0.1:8190"])
        if llm_local_port is not None:
            argv.extend(["-L", f"127.0.0.1:{int(llm_local_port)}:127.0.0.1:8191"])
        argv.append(f"root@{safe}")
        return argv

    def build_ssh_exec_argv(self, session_name: str, remote_cmd: list[str]) -> list[str]:
        safe = validate_slug(session_name, field_name="session_name")
        return self.build_colab_argv(
            "ssh", "-s", safe, "-i", str(self.ssh_key_path), "--", *remote_cmd
        )

    @staticmethod
    async def _terminate_exec_proc(proc: asyncio.subprocess.Process) -> None:
        if os.name == "posix" and proc.pid is not None:
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", None)
            if callable(killpg) and sigkill is not None:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    killpg(proc.pid, sigkill)
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(TimeoutError, Exception):
            await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    async def _run_exec(
        self,
        argv: list[str],
        *,
        timeout_sec: float | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> tuple[int, str, str]:
        timeout = timeout_sec or float(self.request_timeout_sec)
        kw: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": self.build_env(),
        }
        if os.name == "posix":
            kw["start_new_session"] = True
        proc = await asyncio.create_subprocess_exec(*argv, **kw)
        if on_line is None:
            try:
                out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.CancelledError:
                await self._terminate_exec_proc(proc)
                raise
            except TimeoutError as exc:
                await self._terminate_exec_proc(proc)
                raise DriverError(
                    "cli_timeout",
                    f"Command timed out after {timeout:.0f}s: {argv[0]}",
                    retryable=True,
                ) from exc
            return (
                int(proc.returncode or 0),
                out_b.decode("utf-8", errors="replace"),
                err_b.decode("utf-8", errors="replace"),
            )

        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []

        async def _pump(stream: asyncio.StreamReader | None, bucket: list[bytes]) -> None:
            if stream is None:
                return
            buf = ""
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                bucket.append(chunk)
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf or "\r" in buf:
                    idx_n = buf.find("\n")
                    idx_r = buf.find("\r")
                    split_at = (
                        min(idx_n, idx_r)
                        if (idx_n != -1 and idx_r != -1)
                        else max(idx_n, idx_r)
                    )
                    raw_line = buf[:split_at]
                    buf = buf[split_at + 1 :]
                    if raw_line.strip():
                        with contextlib.suppress(Exception):
                            on_line(raw_line)
            if buf.strip():
                with contextlib.suppress(Exception):
                    on_line(buf)

        async def _wait_all() -> tuple[int, str, str]:
            await asyncio.gather(
                _pump(proc.stdout, out_chunks),
                _pump(proc.stderr, err_chunks),
            )
            rc_val = await proc.wait()
            return (
                int(rc_val or 0),
                b"".join(out_chunks).decode("utf-8", errors="replace"),
                b"".join(err_chunks).decode("utf-8", errors="replace"),
            )

        try:
            return await asyncio.wait_for(_wait_all(), timeout=timeout)
        except asyncio.CancelledError:
            await self._terminate_exec_proc(proc)
            raise
        except TimeoutError as exc:
            await self._terminate_exec_proc(proc)
            raise DriverError(
                "cli_timeout",
                f"Command timed out after {timeout:.0f}s: {argv[0]}",
                retryable=True,
            ) from exc

    async def _upload_file(
        self,
        *,
        session: str,
        local_path: Path,
        remote_path: str,
        endpoint_id: str,
        label: str,
        timeout_sec: float = 120.0,
    ) -> None:
        argv = self.build_colab_argv("upload", "-s", session, str(local_path), remote_path)
        rc, out, err = await self._run_exec(argv, timeout_sec=timeout_sec)
        if rc != 0:
            raise DriverError(
                "upload_failed",
                f"Failed to upload {label} (rc={rc}): {redact_secrets((err or out).strip())}",
                endpoint_id=endpoint_id,
            )

    async def _upload_temp_json(
        self,
        *,
        session: str,
        payload: dict[str, Any],
        remote_path: str,
        endpoint_id: str,
        label: str,
        restrict_mode: bool = False,
    ) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".json", delete=False
            ) as tmp_f:
                tmp_path = Path(tmp_f.name)
                if restrict_mode and os.name == "posix":
                    with contextlib.suppress(OSError):
                        os.chmod(tmp_path, 0o600)
                json.dump(payload, tmp_f, separators=(",", ":"))
            await self._upload_file(
                session=session,
                local_path=tmp_path,
                remote_path=remote_path,
                endpoint_id=endpoint_id,
                label=label,
                timeout_sec=60.0,
            )
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

    async def _teardown_remote(self, endpoint_id: str, session_name: str) -> None:
        with contextlib.suppress(Exception):
            await self.stop(endpoint_id=endpoint_id, session_name=session_name)
        with contextlib.suppress(Exception):
            await self.unassign_endpoint(endpoint_id)
        with contextlib.suppress(Exception):
            await self.remove_local_session(session_name)

    async def _verify_gpu_tier(self, session_name: str) -> tuple[str, GpuType | None, float]:
        argv = self.build_ssh_exec_argv(
            session_name,
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        )
        rc, stdout, stderr = await self._run_exec(argv, timeout_sec=60.0)
        if rc != 0:
            raise DriverError(
                "gpu_verification_failed",
                f"nvidia-smi verification failed (rc={rc}): {redact_secrets(stderr.strip())}",
                retryable=True,
            )
        return parse_nvidia_smi_output(stdout)

    async def _verify_gpu_tier_via_kernel(
        self, handle: RuntimeHandle, *, timeout_sec: float = 45.0
    ) -> tuple[str, GpuType | None, float]:
        probe_code = (
            "import subprocess\n"
            "print(subprocess.check_output("
            "['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], "
            "text=True).strip())\n"
        )
        outs = await self.execute_kernel_cell(handle, probe_code, timeout_sec=timeout_sec)
        err_parts = [
            f"{o.ename}: {o.evalue}".strip(": ")
            for o in outs
            if o.output_type == "error"
        ]
        if err_parts:
            raise DriverError(
                "gpu_verification_failed",
                f"Kernel nvidia-smi failed: {redact_secrets('; '.join(err_parts))}",
                endpoint_id=handle.endpoint_id,
                retryable=True,
            )
        stdout_txt = "\n".join(
            o.text for o in outs if o.output_type == "stream" and o.text
        ).strip()
        if not stdout_txt:
            raise DriverError(
                "gpu_verification_failed",
                "Kernel nvidia-smi returned empty output",
                endpoint_id=handle.endpoint_id,
                retryable=True,
            )
        return parse_nvidia_smi_output(stdout_txt)

    @staticmethod
    def _emit_progress(
        on_progress: ProgressCallback | None,
        phase: str,
        label: str,
        detail: str | None = None,
    ) -> None:
        if on_progress is not None:
            with contextlib.suppress(Exception):
                on_progress(phase, label, detail)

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
        safe_session = validate_slug(session_name, field_name="session_name")
        requested_gpu = validate_gpu_type(gpu_type)

        base_args = ["new", "-s", safe_session, "--gpu", _COLAB_GPU_FLAG_MAP[requested_gpu]]
        pass_hm = high_mem and (requested_gpu not in _SINGLE_SHAPE_HIGH_MEM_GPUS)
        if high_mem and not pass_hm:
            logger.info(
                "Omitting --high-mem for single-shape High-RAM GPU %s (session=%s)",
                requested_gpu, safe_session,
            )

        self._emit_progress(
            on_progress,
            "allocating_gpu",
            f"正在向 Google Colab 申请分配 {requested_gpu} GPU",
            f"session={safe_session}{' · high-mem' if pass_hm else ''}",
        )
        sub_args = [*base_args, "--high-mem"] if pass_hm else list(base_args)
        probe_timeout = min(float(self.request_timeout_sec), 120.0)
        endpoint_id: str | None = None
        allocated_or_inflight = False
        torn_down = False
        try:
            allocated_or_inflight = True
            rc, stdout, stderr = await self._run_exec(
                self.build_colab_argv(*sub_args), timeout_sec=probe_timeout
            )
            effective_hm = high_mem

            if rc != 0 and pass_hm:
                combined = f"{stderr}\n{stdout}".lower()
                if "backend rejected accelerator" in combined or "shape" in combined:
                    logger.warning(
                        "colab new --high-mem rejected for %s (%s); retrying without --high-mem",
                        requested_gpu, safe_session,
                    )
                    self._emit_progress(
                        on_progress,
                        "allocating_gpu",
                        f"{requested_gpu} 拒绝高内存规格，改用标准规格重新申请",
                        f"session={safe_session}",
                    )
                    rc, stdout, stderr = await self._run_exec(
                        self.build_colab_argv(*base_args), timeout_sec=probe_timeout
                    )
                    if rc == 0:
                        effective_hm = False

            if rc != 0:
                allocated_or_inflight = False
                err_code, err_msg, is_retryable = classify_colab_cli_error(
                    stderr or stdout, rc=rc, requested_gpu=requested_gpu
                )
                raise DriverError(err_code, err_msg, retryable=is_retryable)

            ep_m = _ENDPOINT_LINE_PATTERN.search(stdout) or _ENDPOINT_LINE_PATTERN.search(stderr)
            endpoint_id = ep_m.group(1) if ep_m else None
            if endpoint_id is None:
                endpoint_id = next(
                    (s.endpoint_id for s in await self.list_remote_sessions()
                     if s.session_name == safe_session),
                    safe_session,
                )

            self._emit_progress(
                on_progress,
                "verifying_gpu",
                "已分配 Colab 端点，正在通过 SSH 校验 GPU 型号与显存",
                f"endpoint={endpoint_id}",
            )
            await self._ensure_ssh_key()
            ssh_available = True
            try:
                gpu_model_name, detected_gpu, vram_total_gb = (
                    await self._verify_gpu_tier(safe_session)
                )
            except Exception as verify_exc:
                if not _is_ssh_unavailable_error(verify_exc):
                    torn_down = True
                    await self._teardown_remote(endpoint_id, safe_session)
                    raise
                logger.warning(
                    "SSH verification unavailable for %s (%s); falling back to kernel nvidia-smi",
                    safe_session,
                    redact_secrets(str(verify_exc)),
                )
                self._emit_progress(
                    on_progress,
                    "verifying_gpu",
                    "SSH 握手受限，降级通过 Colab 内核校验 GPU 型号",
                    f"endpoint={endpoint_id}",
                )
                ssh_available = False
                temp_handle = RuntimeHandle(
                    endpoint_id=endpoint_id,
                    gpu_type=requested_gpu,
                    requested_gpu_type=requested_gpu,
                    high_mem=effective_hm,
                    session_name=safe_session,
                    ssh_available=False,
                )
                try:
                    gpu_model_name, detected_gpu, vram_total_gb = (
                        await self._verify_gpu_tier_via_kernel(temp_handle)
                    )
                except Exception as kernel_exc:
                    torn_down = True
                    await self._teardown_remote(endpoint_id, safe_session)
                    raise DriverError(
                        "gpu_verification_failed",
                        "SSH unavailable and Kernel nvidia-smi verification failed: "
                        f"{redact_secrets(str(kernel_exc))}",
                        endpoint_id=endpoint_id,
                        retryable=True,
                    ) from kernel_exc

            actual_gpu: GpuType = detected_gpu or requested_gpu
            if detected_gpu is not None and detected_gpu != requested_gpu and not allow_fallback:
                logger.warning(
                    "GPU tier drift for %s (requested=%s, actual=%s); auto-unassigning",
                    endpoint_id, requested_gpu, detected_gpu,
                )
                torn_down = True
                await self._teardown_remote(endpoint_id, safe_session)
                raise GpuMismatchError(
                    requested_gpu=requested_gpu, actual_gpu=detected_gpu, endpoint_id=endpoint_id
                )

            return RuntimeHandle(
                endpoint_id=endpoint_id,
                gpu_type=actual_gpu,
                requested_gpu_type=requested_gpu,
                high_mem=effective_hm,
                vram_total_gb=vram_total_gb,
                gpu_model_name=gpu_model_name,
                session_name=safe_session,
                ssh_available=ssh_available,
            )
        except BaseException:
            if allocated_or_inflight and not torn_down:
                with contextlib.suppress(Exception):
                    target_ep = endpoint_id
                    if target_ep is None:
                        with contextlib.suppress(Exception):
                            remote_list = await asyncio.shield(self.list_remote_sessions())
                            target_ep = next(
                                (
                                    s.endpoint_id
                                    for s in remote_list
                                    if s.session_name == safe_session
                                ),
                                None,
                            )
                    await asyncio.shield(
                        self._teardown_remote(target_ep or safe_session, safe_session)
                    )
            raise

    def _register_adopted_assignment_sync(
        self, *, endpoint_id: str, session_name: str
    ) -> dict[str, Any]:
        common_mod = importlib.import_module("colab_cli.common")
        auth_mod = importlib.import_module("colab_cli.auth")
        state_mod = importlib.import_module("colab_cli.state")
        state_obj = common_mod.state
        auth_p = auth_mod.AuthProvider
        session_cls = state_mod.SessionState
        store_cls = state_mod.StateStore

        cfg_str = str(self.colab_config_path)
        state_obj.auth_provider = auth_p.ADC
        state_obj.config_path = cfg_str
        state_obj._store = None

        assignments = state_obj.client.list_assignments()
        target = next((a for a in assignments if getattr(a, "endpoint", None) == endpoint_id), None)
        if target is None:
            raise DriverError(
                "orphan_not_found",
                f"远端 Colab 会话 {endpoint_id} 不存在或已过期。",
                endpoint_id=endpoint_id,
            )

        info = target.runtime_proxy_info
        acc_val = getattr(target.accelerator, "value", str(target.accelerator))
        var_name = getattr(target.variant, "name", str(target.variant))
        shape_name = getattr(target.machine_shape, "name", str(target.machine_shape))
        sess = session_cls(
            name=session_name,
            token=info.token,
            url=info.url,
            endpoint=target.endpoint,
            token_expires_at=info.expires_at(),
            variant=var_name,
            accelerator=acc_val,
            machine_shape=shape_name,
        )
        store_cls(cfg_str).add(sess)
        return {
            "endpoint_id": str(target.endpoint),
            "accelerator": str(acc_val),
            "high_mem": shape_name == "HIGH_RAM",
        }

    def _remove_local_session_sync(self, session_name: str) -> None:
        state_mod = importlib.import_module("colab_cli.state")
        store_cls = state_mod.StateStore
        store_cls(str(self.colab_config_path)).remove(session_name)

    async def remove_local_session(self, session_name: str) -> None:
        safe_session = validate_slug(session_name, field_name="session_name")
        await asyncio.to_thread(self._remove_local_session_sync, safe_session)

    def get_colab_web_url(self, endpoint_id: str) -> str:
        safe_ep = validate_slug(endpoint_id, field_name="endpoint_id")
        backend_path = f"/tun/m/{safe_ep}"
        dbu = urllib.parse.quote(backend_path, safe="")
        return (
            f"https://colab.research.google.com/notebooks/empty.ipynb"
            f"?dbu={dbu}#datalabBackendUrl=https://colab.research.google.com{backend_path}"
        )

    def _get_or_restore_session_sync(self, handle: RuntimeHandle) -> Any:
        safe_session = validate_slug(
            handle.session_name or handle.endpoint_id, field_name="session_name"
        )
        state_mod = importlib.import_module("colab_cli.state")
        store = state_mod.StateStore(str(self.colab_config_path))
        sess = store.get(safe_session)
        if sess is not None and sess.endpoint == handle.endpoint_id:
            exp_raw = getattr(sess, "token_expires_at", None)
            needs_refresh = False
            if isinstance(exp_raw, datetime):
                exp_dt = (
                    exp_raw.replace(tzinfo=UTC)
                    if exp_raw.tzinfo is None
                    else exp_raw.astimezone(UTC)
                )
                if (exp_dt - datetime.now(UTC)).total_seconds() <= 300.0:
                    needs_refresh = True
            elif isinstance(exp_raw, str) and exp_raw.strip():
                try:
                    parsed_dt = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
                    exp_dt = (
                        parsed_dt.replace(tzinfo=UTC)
                        if parsed_dt.tzinfo is None
                        else parsed_dt.astimezone(UTC)
                    )
                    if (exp_dt - datetime.now(UTC)).total_seconds() <= 300.0:
                        needs_refresh = True
                except ValueError:
                    needs_refresh = True
            elif isinstance(exp_raw, (int, float)) and exp_raw > 0:
                import time as _time
                if float(exp_raw) - _time.time() <= 300.0:
                    needs_refresh = True
            if not needs_refresh:
                return sess
        self._register_adopted_assignment_sync(
            endpoint_id=handle.endpoint_id, session_name=safe_session
        )
        sess = store.get(safe_session)
        if sess is None:
            raise DriverError(
                "session_not_found",
                f"无法加载 Colab 会话状态 '{safe_session}'",
                endpoint_id=handle.endpoint_id,
            )
        return sess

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
        safe_session = validate_slug(session_name, field_name="session_name")
        safe_ep = validate_slug(endpoint_id, field_name="endpoint_id")

        self._emit_progress(
            on_progress, "adopting_session", f"正在注册远端 Colab 会话 {safe_ep}", safe_session
        )
        reg = await asyncio.to_thread(
            self._register_adopted_assignment_sync,
            endpoint_id=safe_ep,
            session_name=safe_session,
        )
        gpu_model_name = ""
        detected_gpu: GpuType | None = None
        vram_total_gb = 0.0
        ssh_available = True
        try:
            self._emit_progress(
                on_progress, "verifying_gpu", "正在通过 SSH 校验远端 GPU 型号", safe_ep
            )
            await self._ensure_ssh_key()
            gpu_model_name, detected_gpu, vram_total_gb = await self._verify_gpu_tier(safe_session)
        except Exception as exc:
            if not allow_kernel_fallback:
                # Safety invariant: NEVER stop or unassign an adopted remote runtime on failure.
                with contextlib.suppress(Exception):
                    await self.remove_local_session(safe_session)
                msg = str(exc)
                low = msg.lower()
                if "already-active-session" in low or "429" in low:
                    raise DriverError(
                        "adopt_ssh_occupied",
                        "目标 Colab 实例当前已有活跃 SSH 连接占用了隧道名额（HTTP 429），"
                        "请关闭其他 SSH/IDE 连接后重试。",
                        endpoint_id=safe_ep,
                    ) from exc
                if "404" in low or "/colab/ssh" in low:
                    raise DriverError(
                        "adopt_ssh_unsupported",
                        "目标 Colab 实例未开启原生 /colab/ssh 端点（HTTP 404），"
                        "无法通过 SSH 隧道接管。",
                        endpoint_id=safe_ep,
                    ) from exc
                raise DriverError(
                    "adopt_verify_failed",
                    f"接管 GPU 校验失败（已保留远端实例）: {redact_secrets(msg)}",
                    endpoint_id=safe_ep,
                ) from exc

            ssh_available = False
            fallback_gpu = normalize_gpu_name_from_nvidia_smi(str(reg["accelerator"])) or "A100"
            temp_handle = RuntimeHandle(
                endpoint_id=safe_ep,
                gpu_type=fallback_gpu,
                requested_gpu_type=fallback_gpu,
                high_mem=bool(reg["high_mem"]),
                session_name=safe_session,
                ssh_available=False,
            )
            with contextlib.suppress(Exception):
                gpu_model_name, detected_gpu, vram_total_gb = (
                    await self._verify_gpu_tier_via_kernel(temp_handle, timeout_sec=30.0)
                )

        actual_gpu = detected_gpu or normalize_gpu_name_from_nvidia_smi(str(reg["accelerator"]))
        if actual_gpu is None:
            with contextlib.suppress(Exception):
                await self.remove_local_session(safe_session)
            raise DriverError(
                "unsupported_gpu_type",
                f"目标 Colab 实例加速器暂不支持接管（{gpu_model_name or reg['accelerator']}）。",
                endpoint_id=safe_ep,
            )

        return RuntimeHandle(
            endpoint_id=safe_ep,
            gpu_type=actual_gpu,
            requested_gpu_type=actual_gpu,
            high_mem=bool(reg["high_mem"]),
            vram_total_gb=vram_total_gb,
            gpu_model_name=gpu_model_name,
            session_name=safe_session,
            ssh_available=ssh_available,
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
        _ = engines
        safe_session = validate_slug(
            handle.session_name or handle.endpoint_id, field_name="session_name"
        )
        self._emit_progress(
            on_progress, "staging_files", "正在准备并上传运行脚本与配置", handle.endpoint_id
        )
        await asyncio.to_thread(self._get_or_restore_session_sync, handle)
        templates = (
            "bootstrap_gpu.py",
            "cms_gdrive_sync.py",
            "cms_studio_bridge.py",
            "tts_worker.py",
            "tts_finetune.py",
            "tts_extract.py",
            "llm_worker.py",
        )
        for filename in templates:
            local_script = self.templates_dir / filename
            if local_script.is_file():
                self._emit_progress(
                    on_progress,
                    "staging_files",
                    f"正在上传运行脚本：{filename}",
                    f"/content/{filename}",
                )
                await self._upload_file(
                    session=safe_session,
                    local_path=local_script,
                    remote_path=f"/content/{filename}",
                    endpoint_id=handle.endpoint_id,
                    label=filename,
                )
        if comfy_manifest is not None:
            self._emit_progress(
                on_progress,
                "staging_files",
                "正在上传模型与扩展清单",
                "/content/comfy_manifest.json",
            )
            await self._upload_temp_json(
                session=safe_session,
                payload=comfy_manifest,
                remote_path="/content/comfy_manifest.json",
                endpoint_id=handle.endpoint_id,
                label="comfy_manifest.json",
            )
        clean_secrets = {
            k: v.strip()
            for k, v in (runtime_secrets or {}).items()
            if isinstance(k, str) and isinstance(v, str) and v.strip()
        }
        if clean_secrets:
            self._emit_progress(
                on_progress,
                "staging_files",
                "正在安全注入运行时令牌",
                "/content/cms_runtime_secrets.json",
            )
            await self._upload_temp_json(
                session=safe_session,
                payload=clean_secrets,
                remote_path="/content/cms_runtime_secrets.json",
                endpoint_id=handle.endpoint_id,
                label="cms_runtime_secrets.json",
                restrict_mode=True,
            )
        if notebook_ipynb is not None:
            self._emit_progress(
                on_progress, "staging_files", "正在上传启动笔记本", "/content/studio_startup.ipynb"
            )
            await self._upload_temp_json(
                session=safe_session,
                payload=notebook_ipynb,
                remote_path="/content/studio_startup.ipynb",
                endpoint_id=handle.endpoint_id,
                label="studio_startup.ipynb",
            )

    @staticmethod
    def _nb_output_to_kernel_outputs(raw: dict[str, Any]) -> list[KernelCellOutput]:
        otype = str(raw.get("output_type") or "")
        if otype == "stream":
            raw_txt = raw.get("text", "")
            text = "".join(str(x) for x in raw_txt) if isinstance(raw_txt, list) else str(raw_txt)
            return [
                KernelCellOutput(
                    output_type="stream",
                    stream=str(raw.get("name") or "stdout"),
                    text=redact_secrets(text),
                )
            ]
        if otype in {"execute_result", "display_data"}:
            raw_data = raw.get("data")
            data_map: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
            items: list[KernelCellOutput] = []
            for mime in ("image/png", "image/jpeg"):
                if mime in data_map:
                    val = data_map[mime]
                    b64 = "".join(str(x) for x in val) if isinstance(val, list) else str(val)
                    items.append(
                        KernelCellOutput(output_type=otype, mime_type=mime, data=b64.strip())
                    )
            if "text/plain" in data_map:
                ptxt = data_map["text/plain"]
                tstr = "".join(str(x) for x in ptxt) if isinstance(ptxt, list) else str(ptxt)
                items.append(
                    KernelCellOutput(
                        output_type=otype, mime_type="text/plain", text=redact_secrets(tstr)
                    )
                )
            elif not items and data_map:
                first_mime, first_val = next(iter(data_map.items()))
                items.append(
                    KernelCellOutput(
                        output_type=otype,
                        mime_type=str(first_mime),
                        text=redact_secrets(str(first_val)),
                    )
                )
            return items
        if otype == "error":
            raw_tb_obj = raw.get("traceback")
            raw_tb: list[Any] = raw_tb_obj if isinstance(raw_tb_obj, list) else []
            clean_tb = [
                redact_secrets(_ANSI_ESCAPE_PATTERN.sub("", str(line))) for line in raw_tb
            ]
            return [
                KernelCellOutput(
                    output_type="error",
                    ename=str(raw.get("ename") or "Error"),
                    evalue=redact_secrets(str(raw.get("evalue") or "")),
                    traceback=clean_tb,
                )
            ]
        return []

    def _execute_kernel_cell_sync(
        self,
        handle: RuntimeHandle,
        code: str,
        *,
        on_output: Callable[[KernelCellOutput], None] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        timeout_sec: float = 600.0,
    ) -> list[KernelCellOutput]:
        rt_mod = importlib.import_module("colab_cli.runtime")
        state_mod = importlib.import_module("colab_cli.state")
        s = self._get_or_restore_session_sync(handle)
        store = state_mod.StateStore(str(self.colab_config_path))

        def _update_ids(*, kernel_id: str | None = None, session_id: str | None = None) -> None:
            cur = store.get(s.name)
            if cur is not None:
                if kernel_id:
                    cur.kernel_id = kernel_id
                if session_id:
                    cur.session_id = session_id
                store.add(cur)

        def _run_once(
            use_kernel_id: str | None, use_session_id: str | None
        ) -> list[KernelCellOutput]:
            rt = rt_mod.ColabRuntime(
                s.url,
                s.token,
                session_name=s.name,
                kernel_id=use_kernel_id,
                session_id=use_session_id,
                on_kernel_started=lambda kid: _update_ids(kernel_id=kid),
                on_session_started=lambda sid: _update_ids(session_id=sid),
            )
            emitted_count = 0
            collected: list[KernelCellOutput] = []

            def _hook(raw_item: dict[str, Any]) -> None:
                nonlocal emitted_count
                emitted_count += 1
                for item in self._nb_output_to_kernel_outputs(raw_item):
                    collected.append(item)
                    if on_output is not None:
                        if loop is not None:
                            loop.call_soon_threadsafe(on_output, item)
                        else:
                            on_output(item)

            try:
                raw_outputs = rt.execute_code(
                    code,
                    allow_stdin=False,
                    output_hook=_hook,
                    timeout=timeout_sec,
                )
                if len(raw_outputs) > emitted_count:
                    for trailing in raw_outputs[emitted_count:]:
                        for item in self._nb_output_to_kernel_outputs(trailing):
                            collected.append(item)
                            if on_output is not None:
                                if loop is not None:
                                    loop.call_soon_threadsafe(on_output, item)
                                else:
                                    on_output(item)
                return collected
            finally:
                with contextlib.suppress(Exception):
                    rt.stop(shutdown_kernel=False)

        try:
            return _run_once(s.kernel_id, s.session_id)
        except Exception as exc:
            if s.kernel_id:
                cur = store.get(s.name)
                if cur is not None:
                    cur.kernel_id = None
                    cur.session_id = None
                    store.add(cur)
                try:
                    return _run_once(None, None)
                except Exception as exc2:
                    raise DriverError(
                        "kernel_execution_failed",
                        f"Colab 内核执行脚本失败: {redact_secrets(str(exc2))}",
                        endpoint_id=handle.endpoint_id,
                    ) from exc2
            raise DriverError(
                "kernel_execution_failed",
                f"Colab 内核执行脚本失败: {redact_secrets(str(exc))}",
                endpoint_id=handle.endpoint_id,
            ) from exc

    async def execute_kernel_cell(
        self,
        handle: RuntimeHandle,
        code: str,
        *,
        on_output: Callable[[KernelCellOutput], None] | None = None,
        timeout_sec: float = 600.0,
    ) -> list[KernelCellOutput]:
        loop = asyncio.get_running_loop()
        return await asyncio.to_thread(
            self._execute_kernel_cell_sync,
            handle,
            code,
            on_output=on_output,
            loop=loop,
            timeout_sec=timeout_sec,
        )

    def _mount_gdrive_sync(
        self,
        handle: RuntimeHandle,
        *,
        on_auth_url: Callable[[str], None] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        confirm_event: threading.Event | None = None,
        abort_event: threading.Event | None = None,
        timeout_sec: float = 300.0,
    ) -> DriveMountResult:
        s = self._get_or_restore_session_sync(handle)
        common_mod = importlib.import_module("colab_cli.common")
        auth_mod = importlib.import_module("colab_cli.auth")
        rt_mod = importlib.import_module("colab_cli.runtime")
        state_mod = importlib.import_module("colab_cli.state")
        utils_mod = importlib.import_module("colab_cli.utils")

        state_obj = common_mod.state
        state_obj.auth_provider = auth_mod.AuthProvider.ADC
        state_obj.config_path = str(self.colab_config_path)
        store = state_mod.StateStore(str(self.colab_config_path))

        def _update_ids(*, kernel_id: str | None = None, session_id: str | None = None) -> None:
            cur = store.get(s.name)
            if cur is not None:
                if kernel_id:
                    cur.kernel_id = kernel_id
                if session_id:
                    cur.session_id = session_id
                store.add(cur)

        rt = rt_mod.ColabRuntime(
            s.url,
            s.token,
            session_name=s.name,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=lambda kid: _update_ids(kernel_id=kid),
            on_session_started=lambda sid: _update_ids(session_id=sid),
        )
        mount_state: dict[str, Any] = {
            "auth_url": None,
            "error": None,
            "timed_out": False,
            "aborted": False,
        }

        def _stop_rt_from_hook() -> None:
            def _runner() -> None:
                with contextlib.suppress(Exception):
                    rt.stop(shutdown_kernel=False)

            threading.Thread(target=_runner, daemon=True).start()

        def drivefs_hook(deserialize_msg: dict[str, Any], wsclient: Any) -> bool:
            content = deserialize_msg.get("content", {})
            if content.get("request", {}).get("authType") != "dfs_ephemeral":
                return False
            msg_id = deserialize_msg.get("metadata", {}).get("colab_msg_id")
            url = f"{state_obj.client.colab_domain}/tun/m/credentials-propagation/{s.endpoint}"
            params = {
                "authuser": "0",
                "authtype": "dfs_ephemeral",
                "version": "2",
                "dryrun": "true",
                "propagate": "true",
                "record": "false",
            }
            creds = auth_mod.get_credentials(
                state_obj.client_oauth_config, provider=state_obj.auth_provider
            )
            resp = creds.request("GET", url, params=params)
            token = (
                json.loads(resp.text.split("\n", 1)[-1]).get("token")
                if utils_mod.get_status_code(resp) == 200
                else None
            )
            headers = {"x-goog-colab-token": token}
            resp2 = creds.request(
                "POST",
                url,
                params=params,
                headers=headers,
                files={"file_id": (None, "empty.ipynb")},
            )
            data = json.loads(resp2.text.split("\n", 1)[-1])
            if not data.get("success"):
                uri = data.get("unauthorized_redirect_uri")
                mount_state["auth_url"] = str(uri) if uri else None
                if uri and on_auth_url is not None:
                    if loop is not None:
                        loop.call_soon_threadsafe(on_auth_url, str(uri))
                    else:
                        on_auth_url(str(uri))
                if confirm_event is None:
                    mount_state["timed_out"] = True
                    _stop_rt_from_hook()
                    return True
                confirmed = confirm_event.wait(timeout=timeout_sec)
                if abort_event is not None and abort_event.is_set():
                    mount_state["aborted"] = True
                    _stop_rt_from_hook()
                    return True
                if not confirmed:
                    mount_state["timed_out"] = True
                    _stop_rt_from_hook()
                    return True

            params["dryrun"] = "false"
            resp3 = creds.request(
                "POST",
                url,
                params=params,
                headers=headers,
                files={"file_id": (None, "empty.ipynb")},
            )
            if utils_mod.get_status_code(resp3) == 200:
                reply = wsclient.session.msg(
                    "input_reply",
                    {"value": {"type": "colab_reply", "colab_msg_id": msg_id}},
                )
                if "header" in deserialize_msg:
                    reply["parent_header"] = deserialize_msg["header"]
                wsclient.stdin_channel.send(reply)
            else:
                mount_state["error"] = (
                    f"Google Drive authorization propagation failed "
                    f"(HTTP {utils_mod.get_status_code(resp3)})"
                )
                _stop_rt_from_hook()
            return True

        rt.colab_request_hook = drivefs_hook
        mount_code = (
            "from google.colab import drive\n"
            "drive.mount('/content/drive', force_remount=True)\n"
        )
        try:
            outs = rt.execute_code(mount_code, allow_stdin=True, timeout=timeout_sec)
        except Exception as exc:
            if mount_state["aborted"]:
                return DriveMountResult(
                    status="error",
                    auth_url=mount_state["auth_url"],
                    message="Google Drive mount aborted",
                )
            if mount_state["timed_out"]:
                return DriveMountResult(
                    status="auth_required" if mount_state["auth_url"] else "error",
                    auth_url=mount_state["auth_url"],
                    message="Waiting for Google Drive OAuth authorization confirmation",
                )
            return DriveMountResult(
                status="error",
                auth_url=mount_state["auth_url"],
                message=mount_state["error"] or redact_secrets(str(exc)),
            )
        finally:
            with contextlib.suppress(Exception):
                rt.stop(shutdown_kernel=False)

        if mount_state["aborted"]:
            return DriveMountResult(
                status="error", auth_url=mount_state["auth_url"], message="Mount aborted"
            )
        if mount_state["timed_out"]:
            return DriveMountResult(
                status="auth_required" if mount_state["auth_url"] else "error",
                auth_url=mount_state["auth_url"],
                message="Waiting for Google Drive OAuth authorization confirmation",
            )
        if mount_state["error"]:
            return DriveMountResult(
                status="error", auth_url=mount_state["auth_url"], message=mount_state["error"]
            )
        for out in outs:
            if isinstance(out, dict) and out.get("output_type") == "error":
                return DriveMountResult(
                    status="error",
                    auth_url=mount_state["auth_url"],
                    message=redact_secrets(
                        f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
                    ),
                )
        return DriveMountResult(
            status="mounted",
            mount_path="/content/drive",
            message="Google Drive mounted at /content/drive",
        )

    async def mount_gdrive(
        self,
        handle: RuntimeHandle,
        *,
        on_auth_url: Callable[[str], None] | None = None,
        confirm_event: threading.Event | None = None,
        abort_event: threading.Event | None = None,
        timeout_sec: float = 300.0,
    ) -> DriveMountResult:
        loop = asyncio.get_running_loop()
        return await asyncio.to_thread(
            self._mount_gdrive_sync,
            handle,
            on_auth_url=on_auth_url,
            loop=loop,
            confirm_event=confirm_event,
            abort_event=abort_event,
            timeout_sec=timeout_sec,
        )

    def _list_remote_outputs_sync(
        self, handle: RuntimeHandle, *, limit: int = 200
    ) -> list[RemoteOutputFileInfo]:
        s = self._get_or_restore_session_sync(handle)
        contents_mod = importlib.import_module("colab_cli.contents")
        client = contents_mod.ContentsClient(s)
        max_bytes = 200 * 1024 * 1024
        safe_limit = max(1, limit)
        scan_cap = max(safe_limit * 4, 1000)
        results: list[RemoteOutputFileInfo] = []
        seen_paths: set[str] = set()
        seen_equiv: set[tuple[str, int, int]] = set()

        def _walk(root_prefix: str, dir_path: str, depth: int) -> None:
            if depth > 2 or len(results) >= scan_cap:
                return
            try:
                data = client.list_dir(dir_path)
            except FileNotFoundError:
                return
            except Exception:
                return
            if data.get("type") != "directory":
                return
            for entry in data.get("content") or []:
                if len(results) >= scan_cap:
                    return
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "")
                etype = str(entry.get("type") or "")
                child_path = f"{dir_path.rstrip('/')}/{name}"
                if not name or name.startswith("."):
                    continue
                if etype == "directory":
                    _walk(root_prefix, child_path, depth + 1)
                    continue
                if name.endswith((".tmp", ".part")):
                    continue
                size_val = int(entry.get("size") or 0)
                if size_val <= 0 or size_val > max_bytes:
                    continue
                if child_path in seen_paths:
                    continue
                seen_paths.add(child_path)
                lm_raw = entry.get("last_modified")
                mtime = 0.0
                if isinstance(lm_raw, str) and lm_raw:
                    with contextlib.suppress(ValueError):
                        norm = lm_raw[:-1] + "+00:00" if lm_raw.endswith("Z") else lm_raw
                        mtime = round(datetime.fromisoformat(norm).timestamp(), 3)
                sub_rel = child_path.removeprefix(f"{root_prefix.rstrip('/')}/")
                equiv_key = (sub_rel, size_val, int(mtime))
                if equiv_key in seen_equiv:
                    continue
                seen_equiv.add(equiv_key)
                mime_t, _ = mimetypes.guess_type(name)
                results.append(
                    RemoteOutputFileInfo(
                        rel_path=child_path,
                        filename=name,
                        size_bytes=size_val,
                        mtime=mtime,
                        mime_type=mime_t or "application/octet-stream",
                    )
                )

        for root in ("content/ComfyUI/output", "content/outputs"):
            _walk(root, root, 0)
        results.sort(key=lambda item: item.mtime, reverse=True)
        return results[:safe_limit]

    async def list_remote_outputs(
        self, handle: RuntimeHandle, *, limit: int = 200
    ) -> list[RemoteOutputFileInfo]:
        return await asyncio.to_thread(self._list_remote_outputs_sync, handle, limit=limit)

    def _download_remote_output_sync(
        self, handle: RuntimeHandle, remote_path: str, local_dest: Path
    ) -> None:
        clean = str(remote_path or "").strip().lstrip("/")
        if (
            not clean
            or "\\" in clean
            or ".." in clean.split("/")
            or not clean.startswith(("content/outputs/", "content/ComfyUI/output/"))
        ):
            raise DriverError(
                "invalid_output_path",
                f"非法远端产出文件路径 '{remote_path}'",
                endpoint_id=handle.endpoint_id,
            )
        s = self._get_or_restore_session_sync(handle)
        contents_mod = importlib.import_module("colab_cli.contents")
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            contents_mod.ContentsClient(s).download(clean, str(local_dest))
        except Exception as exc:
            raise DriverError(
                "output_download_failed",
                f"下载远端产出文件失败: {redact_secrets(str(exc))}",
                endpoint_id=handle.endpoint_id,
            ) from exc

    async def download_remote_output(
        self, handle: RuntimeHandle, remote_path: str, local_dest: Path
    ) -> None:
        await asyncio.to_thread(
            self._download_remote_output_sync, handle, remote_path, local_dest
        )

    @staticmethod
    def parse_bootstrap_progress_line(raw_line: str) -> tuple[str, str, str] | None:
        """Map a remote bootstrap_gpu.py stdout/stderr line to (phase, label, detail)."""
        raw_clean = _ANSI_ESCAPE_PATTERN.sub("", raw_line).strip()
        if not raw_clean:
            return None
        # Skip noisy terminal progress bar redraws (e.g. " 42%|████      |")
        if len(raw_clean) < 3 or ("%|" in raw_clean and "it/s" in raw_clean):
            return None
        snippet = redact_secrets(raw_clean)[:180]
        low = raw_clean.lower()
        if "[bootstrap] arch=" in low:
            return ("bootstrapping_env", "检测 GPU 架构与 CUDA 运行时", snippet)
        if (
            "[bootstrap] gdrive_sync_ready=" in low
            or "[bootstrap] gdrive_rclone_sync_ready=" in low
        ):
            return ("bootstrapping_env", "Google Drive 纯 Python 冷热仓库同步已就绪", snippet)
        if "[bootstrap] gdrive_startup_pull=" in low:
            return ("bootstrapping_env", "已从 Google Drive 拉取配置与工作区状态", snippet)
        if "[bootstrap] gdrive_cold_pull" in low:
            return ("downloading_models", "正在从 Google Drive 冷仓高速预热模型", snippet)
        if "[bootstrap] gdrive_cache=" in low:
            return ("bootstrapping_env", "关联 Google Drive 持久化目录软链", snippet)
        if "[bootstrap] bridge_install" in low:
            return ("bootstrapping_env", "安装硬件遥测与缺模下载桥接组件", snippet)
        if "patch_custom_node" in low or "patched comfyui-openai-api" in low:
            return ("bootstrapping_env", "应用自定义节点兼容补丁", snippet)
        if (
            "[bootstrap] hf_download" in low
            or "[bootstrap] hf_repo_autodiscover" in low
            or "llama-server" in low
            or "downloading" in low
        ):
            return ("downloading_models", "下载/校验模型权重与推理引擎", snippet)
        if "git clone" in low or "custom_nodes" in low:
            return ("bootstrapping_env", "拉取 ComfyUI 与自定义节点", snippet)
        if "uv pip" in low or "pip install" in low or "requirements" in low:
            return ("bootstrapping_env", "安装 Python / CUDA 依赖包", snippet)
        if (
            "uvicorn" in low
            or "llm_worker" in low
            or "tts_worker" in low
            or "main.py" in low
            or "warmup" in low
            or "waiting for http" in low
            or "listening" in low
            or "starting server" in low
        ):
            return ("starting_services", "启动推理服务并等待端口就绪", snippet)
        if "[bootstrap]" in low:
            return ("bootstrapping_env", "执行远程环境初始化脚本", snippet)
        return ("log", "", snippet)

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
        safe_session = validate_slug(
            handle.session_name or handle.endpoint_id, field_name="session_name"
        )
        for model_id in models:
            validate_slug(model_id.replace(".", "-"), field_name="model_id")
        await self._ensure_ssh_key()

        for filename, cond in (
            ("bootstrap_gpu.py", True),
            ("cms_gdrive_sync.py", True),
            ("cms_studio_bridge.py", True),
            ("tts_worker.py", "tts" in engines),
            ("tts_finetune.py", "tts" in engines),
            ("tts_extract.py", "tts" in engines),
            ("llm_worker.py", "llm" in engines),
        ):
            local_script = self.templates_dir / filename
            if cond and local_script.is_file():
                self._emit_progress(
                    on_progress,
                    "staging_files",
                    f"正在上传运行脚本：{filename}",
                    f"/content/{filename}",
                )
                await self._upload_file(
                    session=safe_session,
                    local_path=local_script,
                    remote_path=f"/content/{filename}",
                    endpoint_id=handle.endpoint_id,
                    label=filename,
                )

        cmd = ["python3", "/content/bootstrap_gpu.py", "--daemon"]
        if models:
            cmd.extend(["--models", ",".join(models)])
        cmd.extend([
            "--engines", ",".join(sorted(engines)), "--comfy-port", "8188", "--tts-port", "8190",
        ])
        if "llm" in engines:
            cmd.extend(["--llm-port", "8191"])
        if gdrive_folder:
            cmd.extend(["--gdrive-folder", gdrive_folder])
        if gdrive_sync_dirs:
            cmd.extend(["--gdrive-sync-dirs", ",".join(gdrive_sync_dirs)])

        if (
            ("comfyui" in engines or "llm" in engines or "tts" in engines)
            and comfy_manifest is not None
        ):
            self._emit_progress(
                on_progress,
                "staging_files",
                "正在上传模型与扩展清单",
                "/content/comfy_manifest.json",
            )
            await self._upload_temp_json(
                session=safe_session,
                payload=comfy_manifest,
                remote_path="/content/comfy_manifest.json",
                endpoint_id=handle.endpoint_id,
                label="comfy_manifest.json",
            )
            cmd.extend(["--comfy-manifest", "/content/comfy_manifest.json"])

        clean_secrets = {
            k: v.strip()
            for k, v in (runtime_secrets or {}).items()
            if isinstance(k, str) and isinstance(v, str) and v.strip()
        }
        if clean_secrets:
            self._emit_progress(
                on_progress,
                "staging_files",
                "正在安全注入运行时令牌",
                "/content/cms_runtime_secrets.json",
            )
            await self._upload_temp_json(
                session=safe_session,
                payload=clean_secrets,
                remote_path="/content/cms_runtime_secrets.json",
                endpoint_id=handle.endpoint_id,
                label="cms_runtime_secrets.json",
                restrict_mode=True,
            )
            cmd.extend(["--secrets-file", "/content/cms_runtime_secrets.json"])

        if warmup_models:
            cmd.append("--warmup")

        self._emit_progress(
            on_progress,
            "bootstrapping_env",
            "正在远程执行 GPU 环境初始化与服务启动",
            f"引擎：{', '.join(sorted(engines)) or 'default'}",
        )

        def _handle_line(line: str) -> None:
            parsed = self.parse_bootstrap_progress_line(line)
            if parsed is not None:
                self._emit_progress(on_progress, parsed[0], parsed[1], parsed[2])

        exec_argv = self.build_ssh_exec_argv(safe_session, cmd)
        exec_timeout = max(600.0, float(self.request_timeout_sec))
        if on_progress is not None:
            rc, stdout, stderr = await self._run_exec(
                exec_argv,
                timeout_sec=exec_timeout,
                on_line=_handle_line,
            )
        else:
            rc, stdout, stderr = await self._run_exec(
                exec_argv,
                timeout_sec=exec_timeout,
            )
        if rc != 0:
            raise DriverError(
                "bootstrap_failed",
                f"Remote bootstrap failed (rc={rc}): {redact_secrets((stderr or stdout).strip())}",
                endpoint_id=handle.endpoint_id,
            )

    @staticmethod
    def _is_pid_alive(pid: int, *, proc_root: Path = Path("/proc")) -> bool:
        if pid <= 0:
            return False
        stat_file = proc_root / str(pid) / "stat"
        if proc_root.is_dir():
            if not stat_file.is_file():
                return False
            with contextlib.suppress(OSError):
                raw_stat = stat_file.read_text(encoding="utf-8", errors="replace")
                rparen = raw_stat.rfind(")")
                if rparen != -1:
                    after = raw_stat[rparen + 1 :].lstrip()
                    if after.startswith("Z"):
                        return False
                return True
        if os.name == "posix":
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            except OSError:
                return False
        return False

    @staticmethod
    def _is_pgid_alive(pgid: int) -> bool:
        if pgid <= 0 or os.name != "posix":
            return False
        killpg = getattr(os, "killpg", None)
        if not callable(killpg):
            return False
        try:
            killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    @staticmethod
    def _read_proc_cmdline(pid: int, *, proc_root: Path = Path("/proc")) -> list[str] | None:
        cmd_file = proc_root / str(pid) / "cmdline"
        try:
            raw = cmd_file.read_bytes()
        except OSError:
            return None
        if not raw:
            return None
        parts = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00")]
        while parts and parts[-1] == "":
            parts.pop()
        return parts or None

    def matches_tunnel_cmdline(
        self,
        cmdline: Sequence[str],
        *,
        session_name: str,
        comfy_local_port: int | None = None,
        tts_local_port: int | None = None,
        llm_local_port: int | None = None,
        require_ports: bool = False,
        require_config_path: bool = True,
    ) -> bool:
        if "-N" not in cmdline:
            return False
        joined = " ".join(cmdline)
        has_host = f"root@{session_name}" in cmdline
        has_flag = f"-s {session_name}" in joined or f"-s {shlex.quote(session_name)}" in joined
        if not (has_host or has_flag):
            return False
        if require_config_path and str(self.colab_config_path) not in joined:
            return False
        if require_ports:
            expected_forwards: list[str] = []
            if comfy_local_port is not None:
                expected_forwards.append(f"127.0.0.1:{int(comfy_local_port)}:127.0.0.1:8188")
            if tts_local_port is not None:
                expected_forwards.append(f"127.0.0.1:{int(tts_local_port)}:127.0.0.1:8190")
            if llm_local_port is not None:
                expected_forwards.append(f"127.0.0.1:{int(llm_local_port)}:127.0.0.1:8191")
            if not expected_forwards or not all(fwd in cmdline for fwd in expected_forwards):
                return False
        return True

    def verify_persisted_tunnel_pid(
        self,
        *,
        pid: int,
        session_name: str,
        proc_root: Path = Path("/proc"),
        require_config_path: bool = True,
    ) -> bool:
        if not self._is_pid_alive(pid, proc_root=proc_root):
            return False
        if not proc_root.is_dir():
            return True
        cmdline = self._read_proc_cmdline(pid, proc_root=proc_root)
        if cmdline is None:
            return False
        return self.matches_tunnel_cmdline(
            cmdline,
            session_name=session_name,
            require_ports=False,
            require_config_path=require_config_path,
        )

    def find_orphan_ssh_tunnel(
        self,
        *,
        endpoint_id: str,
        session_name: str,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
        proc_root: Path = Path("/proc"),
    ) -> TunnelHandle | None:
        if not proc_root.is_dir():
            return None
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return None
        for entry in entries:
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if not self._is_pid_alive(pid, proc_root=proc_root):
                continue
            cmdline = self._read_proc_cmdline(pid, proc_root=proc_root)
            if cmdline is None:
                continue
            if not self.matches_tunnel_cmdline(
                cmdline,
                session_name=session_name,
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
                require_ports=True,
                require_config_path=True,
            ):
                continue
            pgid: int | None = pid
            if os.name == "posix" and proc_root == Path("/proc"):
                getpgid_fn = getattr(os, "getpgid", None)
                if callable(getpgid_fn):
                    with contextlib.suppress(OSError):
                        pgid = int(getpgid_fn(pid))
            return TunnelHandle(
                endpoint_id=endpoint_id,
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
                pid=pid,
                pgid=pgid,
                argv=list(cmdline),
                process=None,
                session_name=session_name,
            )
        return None

    @staticmethod
    def _probe_local_http_sync(url: str) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                return int(getattr(resp, "status", 500)) < 500
        except urllib.error.HTTPError as exc:
            return exc.code < 500
        except OSError:
            return False

    @staticmethod
    def _probe_local_tcp_sync(port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            return False

    async def _probe_tunnel_ready(
        self,
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
    ) -> bool:
        probed = False
        if tts_local_port is not None:
            probed = True
            if not await asyncio.to_thread(
                self._probe_local_http_sync, f"http://127.0.0.1:{int(tts_local_port)}/health"
            ):
                return False
        if llm_local_port is not None:
            probed = True
            if not await asyncio.to_thread(
                self._probe_local_http_sync, f"http://127.0.0.1:{int(llm_local_port)}/health"
            ):
                return False
        if comfy_local_port is not None:
            probed = True
            if not await asyncio.to_thread(self._probe_local_tcp_sync, int(comfy_local_port)):
                return False
        return probed

    async def open_tunnel(
        self,
        handle: RuntimeHandle,
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TunnelHandle:
        safe_session = validate_slug(
            handle.session_name or handle.endpoint_id, field_name="session_name"
        )
        port_parts: list[str] = []
        if comfy_local_port is not None:
            port_parts.append(f"ComfyUI:{comfy_local_port}")
        if llm_local_port is not None:
            port_parts.append(f"LLM:{llm_local_port}")
        if tts_local_port is not None:
            port_parts.append(f"TTS:{tts_local_port}")
        port_summary = " / ".join(port_parts) or safe_session
        self._emit_progress(
            on_progress, "opening_tunnel", "正在建立 SSH 本地端口转发隧道", port_summary
        )
        await self._ensure_ssh_key()
        argv = self.build_ssh_tunnel_argv(
            session_name=safe_session,
            comfy_local_port=comfy_local_port,
            tts_local_port=tts_local_port,
            llm_local_port=llm_local_port,
        )
        kw: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.DEVNULL,
            "stderr": asyncio.subprocess.PIPE,
            "env": self.build_env(),
        }
        if os.name == "posix":
            kw["start_new_session"] = True
        proc = await asyncio.create_subprocess_exec(*argv, **kw)
        pgid: int | None = None
        if os.name == "posix" and proc.pid is not None:
            getpgid_fn = getattr(os, "getpgid", None)
            if callable(getpgid_fn):
                with contextlib.suppress(OSError):
                    pgid = int(getpgid_fn(proc.pid))

        tunnel = TunnelHandle(
            endpoint_id=handle.endpoint_id,
            comfy_local_port=comfy_local_port,
            tts_local_port=tts_local_port,
            llm_local_port=llm_local_port,
            pid=proc.pid,
            pgid=pgid,
            argv=argv,
            process=proc,
            session_name=safe_session,
        )
        stderr_tail: deque[str] = deque(maxlen=20)

        async def _drain_stderr(stream: asyncio.StreamReader) -> None:
            try:
                while True:
                    line = await stream.readline()
                    if not line:
                        break
                    txt = line.decode("utf-8", errors="replace").strip()
                    if txt:
                        stderr_tail.append(txt)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

        if proc.stderr is not None:
            self._tunnel_drain_tasks[id(tunnel)] = asyncio.create_task(
                _drain_stderr(proc.stderr),
                name=f"cms-ssh-stderr-{handle.endpoint_id}",
            )

        self._emit_progress(
            on_progress, "opening_tunnel", "隧道已连接，正在探测远端服务端口健康状态", port_summary
        )
        deadline = asyncio.get_running_loop().time() + 25.0
        try:
            while asyncio.get_running_loop().time() < deadline:
                if proc.returncode is not None:
                    if (dt := self._tunnel_drain_tasks.get(id(tunnel))) is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(asyncio.shield(dt), timeout=1.0)
                    stderr_msg = redact_secrets(" | ".join(stderr_tail))
                    await self.close_tunnel(tunnel)
                    raise DriverError(
                        "tunnel_failed",
                        f"SSH tunnel exited prematurely (rc={proc.returncode}): {stderr_msg}",
                        endpoint_id=handle.endpoint_id,
                    )
                if await self._probe_tunnel_ready(
                    comfy_local_port=comfy_local_port,
                    tts_local_port=tts_local_port,
                    llm_local_port=llm_local_port,
                ):
                    return tunnel
                await asyncio.sleep(0.5)
        except BaseException:
            with contextlib.suppress(Exception):
                await asyncio.shield(self.close_tunnel(tunnel))
            raise

        await self.close_tunnel(tunnel)
        raise DriverError(
            "tunnel_timeout",
            "SSH tunnel opened but forwarded local service did not respond within 25s",
            endpoint_id=handle.endpoint_id,
        )

    async def _wait_pgid_exit(self, pgid: int, timeout_sec: float) -> bool:
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout_sec)
        while True:
            if not self._is_pgid_alive(pgid):
                return True
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.05)

    async def _wait_pid_exit(self, pid: int, timeout_sec: float) -> bool:
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout_sec)
        while True:
            if not self._is_pid_alive(pid):
                return True
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.05)

    async def close_tunnel(self, tunnel: TunnelHandle) -> None:
        proc = tunnel.process
        try:
            if os.name == "posix" and tunnel.pgid is not None:
                killpg = getattr(os, "killpg", None)
                sigterm = getattr(signal, "SIGTERM", None)
                sigkill = getattr(signal, "SIGKILL", None)
                if callable(killpg) and sigterm is not None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        killpg(tunnel.pgid, sigterm)
                timed_out = False
                if proc is not None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=3.0)
                    except TimeoutError:
                        timed_out = True
                else:
                    timed_out = not await self._wait_pgid_exit(tunnel.pgid, 3.0)
                # Ensure no residual ProxyCommand child remains in pgid even if ssh exited early.
                if timed_out or not await self._wait_pgid_exit(tunnel.pgid, 0.3):
                    if callable(killpg) and sigkill is not None:
                        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                            killpg(tunnel.pgid, sigkill)
                    if proc is not None and getattr(proc, "returncode", None) is None:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(proc.wait(), timeout=2.0)
                    else:
                        await self._wait_pgid_exit(tunnel.pgid, 1.0)
                return
            if os.name == "posix" and proc is None and tunnel.pid is not None:
                sigterm = getattr(signal, "SIGTERM", None)
                sigkill = getattr(signal, "SIGKILL", None)
                if sigterm is not None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(tunnel.pid, sigterm)
                if not await self._wait_pid_exit(tunnel.pid, 3.0) and sigkill is not None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(tunnel.pid, sigkill)
                    await self._wait_pid_exit(tunnel.pid, 1.0)
                return
            if proc is not None and getattr(proc, "returncode", None) is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
        finally:
            drain_task = self._tunnel_drain_tasks.pop(id(tunnel), None)
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await drain_task

    async def check_health_detailed(
        self,
        handle: RuntimeHandle,
        tunnel: TunnelHandle | None,
        *,
        comfy_local_port: int | None = None,
        tts_local_port: int | None = None,
        llm_local_port: int | None = None,
    ) -> HealthStatus:
        if tunnel is not None:
            if tunnel.process is not None:
                proc_alive = getattr(tunnel.process, "returncode", None) is None
            elif tunnel.pid is not None:
                proc_alive = self._is_pid_alive(tunnel.pid)
            else:
                proc_alive = True
            if proc_alive and await self._probe_tunnel_ready(
                comfy_local_port=tunnel.comfy_local_port,
                tts_local_port=tunnel.tts_local_port,
                llm_local_port=tunnel.llm_local_port,
            ):
                return HealthStatus(remote_alive=True, tunnel_alive=True, detail="ok")

        remote_alive = any(
            s.endpoint_id == handle.endpoint_id
            or (handle.session_name and s.session_name == handle.session_name)
            for s in await self.list_remote_sessions()
        )
        has_fallback_ports = (
            comfy_local_port is not None
            or tts_local_port is not None
            or llm_local_port is not None
        )
        if (
            remote_alive
            and tunnel is None
            and has_fallback_ports
            and await self._probe_tunnel_ready(
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
            )
        ):
            return HealthStatus(
                remote_alive=True,
                tunnel_alive=True,
                detail="adopted_loopback_ports",
            )
        return (
            HealthStatus(remote_alive=True, tunnel_alive=False, detail="ssh_tunnel_disconnected")
            if remote_alive
            else HealthStatus(remote_alive=False, tunnel_alive=False, detail="remote_session_gone")
        )

    async def health_check(self, handle: RuntimeHandle, tunnel: TunnelHandle | None) -> bool:
        st = await self.check_health_detailed(handle, tunnel)
        return st.remote_alive and st.tunnel_alive

    async def stop(self, *, endpoint_id: str, session_name: str | None = None) -> None:
        safe = validate_slug(session_name or endpoint_id, field_name="session_name")
        rc, _out, stderr = await self._run_exec(
            self.build_colab_argv("stop", "-s", safe), timeout_sec=60.0
        )
        if rc != 0:
            logger.warning(
                "colab stop exited %d for %s: %s", rc, safe, redact_secrets(stderr.strip())
            )
        matched_eps = [
            s.endpoint_id
            for s in await self.list_remote_sessions()
            if s.endpoint_id == endpoint_id or (session_name and s.session_name == session_name)
        ]
        for ep in matched_eps:
            logger.warning("Endpoint %s remained active after stop; unassigning", ep)
            await self.unassign_endpoint(ep)

    async def unassign_endpoint(self, endpoint_id: str) -> bool:
        safe_ep = validate_slug(endpoint_id, field_name="endpoint_id")
        if await asyncio.to_thread(self._try_sdk_unassign, safe_ep):
            return True
        rc, out, stderr = await self._run_exec(
            self.build_colab_argv("stop", "-s", safe_ep), timeout_sec=60.0
        )
        combined = f"{out}\n{stderr}".lower()
        if rc != 0 or "not found" in combined:
            logger.warning(
                "Fallback CLI unassign for %s exited %d: %s",
                safe_ep, rc, redact_secrets((stderr or out).strip()),
            )
            return False
        return True

    def _try_sdk_unassign(self, endpoint_id: str) -> bool:
        with contextlib.suppress(Exception):
            state_obj = getattr(importlib.import_module("colab_cli.common"), "state", None)
            auth_p = getattr(importlib.import_module("colab_cli.auth"), "AuthProvider", None)
            if state_obj is not None and auth_p is not None:
                state_obj.auth_provider = auth_p.ADC
                state_obj.config_path = str(self.colab_config_path)
                state_obj.client.unassign(endpoint_id)
                return True
        for mod_name in ("colab_cli.client", "google_colab_cli.client", "colab.client"):
            try:
                client_cls = getattr(importlib.import_module(mod_name), "Client", None)
            except ModuleNotFoundError:
                continue
            if client_cls is None:
                continue
            try:
                client = client_cls(config_path=str(self.colab_config_path), auth="adc")
            except TypeError:
                try:
                    client = client_cls()
                except Exception:
                    continue
            unassign_fn = getattr(client, "unassign", None)
            if callable(unassign_fn):
                unassign_fn(endpoint_id)
                return True
        return False

    async def list_remote_sessions(self) -> list[RemoteSessionInfo]:
        rc, stdout, stderr = await self._run_exec(
            self.build_colab_argv("sessions"), timeout_sec=60.0
        )
        if rc != 0:
            raise DriverError(
                "list_sessions_failed",
                f"colab sessions failed (rc={rc}): {redact_secrets(stderr.strip())}",
            )
        return parse_colab_sessions(stdout)

    async def get_usage(self) -> RemoteUsageInfo:
        rc, stdout, stderr = await self._run_exec(self.build_colab_argv("usage"), timeout_sec=60.0)
        if rc != 0:
            raw_err = redact_secrets((stderr or stdout).strip())
            code = "account_auth_failed" if is_colab_auth_error(raw_err) else "get_usage_failed"
            raise DriverError(code, f"colab usage failed (rc={rc}): {raw_err}")
        return parse_colab_usage(stdout)

    async def get_account_info(self) -> RemoteAccountInfo:
        rc, stdout, stderr = await self._run_exec(self.build_colab_argv("whoami"), timeout_sec=30.0)
        if rc != 0:
            raw_err = redact_secrets((stderr or stdout).strip())
            code = (
                "account_auth_failed"
                if is_colab_auth_error(raw_err)
                else "get_account_info_failed"
            )
            raise DriverError(code, f"colab whoami failed (rc={rc}): {raw_err}")
        return parse_colab_whoami(stdout)
