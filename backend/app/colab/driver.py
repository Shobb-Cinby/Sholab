"""ColabDriver protocol, domain handles, clock abstraction, validators, and pure CLI parsers."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from app.errors import AppError
from app.schemas import GpuRateKey, GpuType

SLUG_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")
VALID_GPU_TYPES: frozenset[str] = frozenset({"T4", "L4", "A100", "G4", "H100"})

_ENDPOINT_RE = re.compile(r"\b((?:m-s-|(?:gpu|tpu|cpu)-[a-z0-9]+-s-)[a-zA-Z0-9_-]+)\b")
_ISO_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)\b"
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BALANCE_PATTERNS = (
    re.compile(
        r"(?:(?:current|paid|compute\s*units?)\s+)?balance\s*[:=]\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:remaining|compute\s*units?)\s*[:=]\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])\s*"
        r"(?:CU|compute\s*units?)\b(?!\s*/\s*(?:h|hr|hour))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!is\s)available\s*[:=]\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])",
        re.IGNORECASE,
    ),
)
_BURN_RATE_PATTERNS = (
    re.compile(
        r"(?:usage\s*rate|burn\s*rate|consumption\s*rate|active\s*rate|rate)\s*[:=]\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])\s*(?:(?:CU\s*)?/\s*(?:h|hr|hour))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)(?!\.[0-9])\s*CU\s*/\s*(?:h|hr|hour)\b",
        re.IGNORECASE,
    ),
)
_ASSIGNMENTS_RE = re.compile(
    r"(?:active\s*assignments?|assignments?\s*count)\s*[:=]\s*([0-9]+)", re.IGNORECASE
)
_WHOAMI_EMAIL_RE = re.compile(r"^\s*email\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_WHOAMI_PROVIDER_RE = re.compile(
    r"^\s*auth\s*provider\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE
)
_WHOAMI_EXPIRES_RE = re.compile(r"^\s*expires\s*in\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_AUTH_ERROR_MARKERS = (
    "invalid_grant",
    "401 unauthorized",
    "http 401",
    "unauthenticated",
    "refresherror",
    "failed to refresh credentials",
    "invalid_token",
    "token has been expired or revoked",
    "credentials have no access token",
    "could not automatically determine credentials",
    "reauthentication is needed",
    "re-authenticate",
)
_HEADER_MARKERS = frozenset({"NAME", "SESSION", "ENDPOINT", "GPU", "STATUS", "CREATED", "ID"})


class Clock(Protocol):
    def now(self) -> datetime: ...
    def monotonic(self) -> float: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()


class DriverError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        endpoint_id: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.endpoint_id = endpoint_id
        self.retryable = retryable


class GpuMismatchError(DriverError):
    def __init__(
        self,
        *,
        requested_gpu: GpuType,
        actual_gpu: GpuType,
        endpoint_id: str,
        message: str | None = None,
    ) -> None:
        detail = message or (
            f"Requested GPU tier {requested_gpu} but received {actual_gpu} "
            f"on endpoint {endpoint_id}; runtime auto-unassigned"
        )
        super().__init__("gpu_tier_mismatch", detail, endpoint_id=endpoint_id)
        self.requested_gpu = requested_gpu
        self.actual_gpu = actual_gpu


@dataclass(slots=True)
class RuntimeHandle:
    endpoint_id: str
    gpu_type: GpuType
    requested_gpu_type: GpuType
    high_mem: bool = False
    vram_total_gb: float = 0.0
    gpu_model_name: str = ""
    session_name: str = ""
    ssh_available: bool = True


@dataclass(slots=True)
class KernelCellOutput:
    output_type: str
    stream: str | None = None
    text: str = ""
    mime_type: str | None = None
    data: str | None = None
    ename: str | None = None
    evalue: str | None = None
    traceback: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DriveMountResult:
    status: str
    mount_path: str = "/content/drive"
    auth_url: str | None = None
    message: str = ""


@dataclass(slots=True)
class RemoteOutputFileInfo:
    rel_path: str
    filename: str
    size_bytes: int
    mtime: float
    mime_type: str = "application/octet-stream"
    gdrive_path: str | None = None


@dataclass(slots=True)
class TunnelHandle:
    endpoint_id: str
    comfy_local_port: int | None = None
    tts_local_port: int | None = None
    llm_local_port: int | None = None
    pid: int | None = None
    pgid: int | None = None
    argv: list[str] = field(default_factory=list)
    process: Any = None
    session_name: str = ""


@dataclass(slots=True)
class RemoteSessionInfo:
    endpoint_id: str
    session_name: str | None = None
    gpu_type: str | None = None
    created_at: str | None = None
    is_orphan_marker: bool = False
    raw_line: str = ""


@dataclass(slots=True)
class RemoteUsageInfo:
    balance_cu: float | None = None
    active_burn_rate_cu_hr: float = 0.0
    active_assignments: int | None = None
    raw_output: str = ""


@dataclass(slots=True)
class RemoteAccountInfo:
    email: str | None = None
    auth_provider: str | None = None
    authenticated: bool = True
    detail: str = ""


@dataclass(slots=True)
class HealthStatus:
    remote_alive: bool
    tunnel_alive: bool
    detail: str = ""


def validate_slug(value: str, *, field_name: str = "identifier") -> str:
    if not isinstance(value, str) or not SLUG_PATTERN.fullmatch(value):
        raise AppError(
            status_code=400,
            code="invalid_identifier",
            message=f"Invalid {field_name}: must match ^[a-zA-Z0-9_-]{{3,64}}$",
            param=field_name,
        )
    return value


def validate_gpu_type(gpu_type: str) -> GpuType:
    if not isinstance(gpu_type, str) or gpu_type not in VALID_GPU_TYPES:
        raise AppError(
            status_code=400,
            code="invalid_gpu_type",
            message=f"Unsupported GPU type '{gpu_type}'. Must be one of: T4, L4, A100, G4, H100",
            param="gpu_type",
        )
    return cast(GpuType, gpu_type)


def normalize_gpu_name_from_nvidia_smi(raw_name: str) -> GpuType | None:
    upper = raw_name.strip().upper()
    if not upper:
        return None
    if re.search(r"\bH100\b", upper) or "NVIDIA H100" in upper:
        return "H100"
    if re.search(r"\bA100\b", upper) or "NVIDIA A100" in upper:
        return "A100"
    if "RTX PRO 6000" in upper or "BLACKWELL" in upper or re.search(r"\bG4\b", upper):
        return "G4"
    if re.search(r"\bL4\b", upper) or "NVIDIA L4" in upper:
        return "L4"
    if re.search(r"\bT4\b", upper) or "TESLA T4" in upper:
        return "T4"
    return None


def resolve_gpu_variant(
    gpu_type: GpuType,
    *,
    vram_total_gb: float = 0.0,
    gpu_model_name: str = "",
) -> GpuRateKey:
    """Resolve concrete hardware variant (e.g. A100-40GB vs A100-80GB) from nvidia-smi telemetry."""
    if gpu_type != "A100":
        return gpu_type
    upper = gpu_model_name.strip().upper()
    if vram_total_gb >= 60.0 or re.search(r"(?:\b|[-_])80\s*GB\b|80GB", upper):
        return "A100-80GB"
    if vram_total_gb > 0.0 or re.search(r"(?:\b|[-_])40\s*GB\b|40GB", upper):
        return "A100-40GB"
    return "A100"


def _parse_float_token(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "").strip())
    except ValueError:
        return None


def _extract_gpu_from_text(text: str) -> str | None:
    norm = normalize_gpu_name_from_nvidia_smi(text)
    if norm is not None:
        return norm
    m = re.search(r"\b(V100|P100|K80|TPU)\b", text, re.IGNORECASE)
    return m.group(1).upper() if m else None


def _first_present(payload: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in payload:
            return payload[k]
    return default


def _parse_sessions_json(payload: Any) -> list[RemoteSessionInfo]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = next(
            (v for k in ("sessions", "items", "runtimes", "assignments")
             if isinstance((v := payload.get(k)), list)),
            [],
        )
    else:
        return []

    results: list[RemoteSessionInfo] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        ep = _first_present(entry, ("endpoint_id", "endpoint", "id", "runtime_id"))
        if not isinstance(ep, str) or not ep.strip():
            continue
        sn_raw = entry.get("name") or entry.get("session_name")
        sn = sn_raw.strip() if isinstance(sn_raw, str) and sn_raw.strip() else None
        orphan = bool(
            entry.get("orphan") or entry.get("is_orphan") or sn in {"[?]", "?", "unknown", None}
        )
        if sn in {"[?]", "?"}:
            sn = None
        gpu_raw = _first_present(entry, ("gpu_type", "accelerator", "gpu"))
        created_raw = _first_present(entry, ("created_at", "created", "start_time"))
        results.append(
            RemoteSessionInfo(
                endpoint_id=ep.strip(),
                session_name=sn,
                gpu_type=_extract_gpu_from_text(str(gpu_raw)) if gpu_raw is not None else None,
                created_at=str(created_raw).strip() if created_raw else None,
                is_orphan_marker=orphan,
                raw_line=json.dumps(entry, separators=(",", ":")),
            )
        )
    return results


def is_colab_auth_error(message: str) -> bool:
    """Return True if a CLI/driver error message indicates expired or missing Colab auth."""
    low = message.lower()
    return any(marker in low for marker in _AUTH_ERROR_MARKERS)


def _strip_colab_cli_banners(stdout: str, *, keep_endpoint_lines: bool = False) -> str:
    """Strip ANSI codes and unsolicited `[colab]` status/update banner lines."""
    cleaned_lines: list[str] = []
    for raw_line in _ANSI_ESCAPE_RE.sub("", stdout).splitlines():
        low = raw_line.lstrip().lower()
        if low.startswith("[colab]") and (
            not keep_endpoint_lines or _ENDPOINT_RE.search(raw_line) is None
        ):
            continue
        cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def parse_colab_sessions(stdout: str) -> list[RemoteSessionInfo]:
    """Pure parser for `colab sessions` stdout, including `[?]` orphan rows and JSON output."""
    cleaned = _strip_colab_cli_banners(stdout, keep_endpoint_lines=True)
    stripped = cleaned.strip()
    if not stripped:
        return []
    if stripped.startswith(("{", "[")):
        try:
            return _parse_sessions_json(json.loads(stripped))
        except json.JSONDecodeError:
            pass

    sessions: list[RemoteSessionInfo] = []
    seen: set[str] = set()
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or set(line) <= {"-", "=", "+", "|", " ", "\t"}:
            continue
        low = line.lower()
        if (
            "no active sessions" in low
            or "no sessions found" in low
            or low.startswith(("no active", "no sessions"))
            or (low.startswith("[colab]") and _ENDPOINT_RE.search(line) is None)
        ):
            continue

        tokens = [t for t in re.split(r"\s*\|\s*|\s+", line.strip("|").strip()) if t]
        if not tokens:
            continue
        hdr_hits = len({t.upper().rstrip(":") for t in tokens} & _HEADER_MARKERS)
        if hdr_hits >= 2 and "[?]" not in line:
            continue

        is_orphan = "[?]" in line or tokens[0] in {"[?]", "?"}
        ep_m = _ENDPOINT_RE.search(line)
        ep_id: str | None = ep_m.group(1) if ep_m else None
        sname: str | None = None

        if is_orphan:
            non_m = [t for t in tokens if t not in {"[?]", "?", "*", "-"}]
            if ep_id is None and non_m:
                ep_id = non_m[0]
        else:
            first = tokens[0]
            clean0 = first[1:-1] if first.startswith("[") and first.endswith("]") else first
            if ep_id is not None:
                if clean0 != ep_id:
                    sname = clean0
            elif (
                len(tokens) >= 2
                and SLUG_PATTERN.fullmatch(tokens[1])
                and _extract_gpu_from_text(tokens[1]) is None
            ):
                sname, ep_id = clean0, tokens[1]
            else:
                ep_id = clean0

        if not ep_id or ep_id in seen or ep_id.upper() in _HEADER_MARKERS:
            continue
        seen.add(ep_id)
        ts_m = _ISO_TS_RE.search(line)
        sessions.append(
            RemoteSessionInfo(
                endpoint_id=ep_id,
                session_name=sname,
                gpu_type=_extract_gpu_from_text(line),
                created_at=ts_m.group(1).replace(" ", "T") if ts_m else None,
                is_orphan_marker=is_orphan,
                raw_line=line,
            )
        )
    return sessions


def parse_colab_usage(stdout: str) -> RemoteUsageInfo:
    """Pure parser for `colab usage` stdout (supports text or JSON, resilient to update banners)."""
    cleaned = _strip_colab_cli_banners(stdout)
    stripped = cleaned.strip()
    if not stripped:
        return RemoteUsageInfo(balance_cu=None, active_burn_rate_cu_hr=0.0, raw_output=stdout)

    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                bal = _first_present(
                    payload,
                    (
                        "balance_cu",
                        "balance",
                        "compute_units",
                        "currentBalance",
                        "paidComputeUnitsBalance",
                    ),
                )
                rate = _first_present(
                    payload,
                    (
                        "active_burn_rate_cu_hr", "burn_rate_cu_hr",
                        "consumption_rate_hourly", "consumptionRateHourly", "burn_rate",
                    ),
                    0.0,
                )
                asgn = _first_present(
                    payload, ("active_assignments", "assignments_count", "assignmentsCount")
                )
                valid_asgn = isinstance(asgn, int) and not isinstance(asgn, bool)
                return RemoteUsageInfo(
                    balance_cu=float(bal) if isinstance(bal, (int, float)) else None,
                    active_burn_rate_cu_hr=max(
                        0.0, float(rate) if isinstance(rate, (int, float)) else 0.0
                    ),
                    active_assignments=max(0, int(asgn)) if valid_asgn else None,
                    raw_output=stdout,
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    bal_val: float | None = None
    for p in _BALANCE_PATTERNS:
        if (m := p.search(cleaned)) and (v := _parse_float_token(m.group(1))) is not None:
            bal_val = v
            break
    burn_val = 0.0
    for p in _BURN_RATE_PATTERNS:
        if (m := p.search(cleaned)) and (v := _parse_float_token(m.group(1))) is not None:
            burn_val = max(0.0, v)
            break
    asgn_val: int | None = None
    if m := _ASSIGNMENTS_RE.search(cleaned):
        try:
            asgn_val = max(0, int(m.group(1)))
        except ValueError:
            asgn_val = None
    return RemoteUsageInfo(
        balance_cu=bal_val,
        active_burn_rate_cu_hr=burn_val,
        active_assignments=asgn_val,
        raw_output=stdout,
    )


def parse_colab_whoami(stdout: str) -> RemoteAccountInfo:
    """Pure parser for `colab whoami` stdout."""
    cleaned = _strip_colab_cli_banners(stdout)
    email: str | None = None
    if m := _WHOAMI_EMAIL_RE.search(cleaned):
        raw_email = m.group(1).strip()
        if raw_email and not raw_email.startswith("<") and raw_email.lower() != "none":
            email = raw_email
    provider: str | None = None
    if m := _WHOAMI_PROVIDER_RE.search(cleaned):
        raw_provider = m.group(1).strip()
        if raw_provider and not raw_provider.startswith("<"):
            provider = raw_provider
    detail = ""
    if m := _WHOAMI_EXPIRES_RE.search(cleaned):
        raw_exp = m.group(1).strip()
        if raw_exp and not raw_exp.startswith("<"):
            detail = f"expires_in={raw_exp}"
    return RemoteAccountInfo(
        email=email,
        auth_provider=provider,
        authenticated=True,
        detail=detail,
    )


ProgressCallback = Callable[[str, str, str | None], None]


@runtime_checkable
class ColabDriver(Protocol):
    async def provision(
        self,
        *,
        runtime_id: str,
        session_name: str,
        gpu_type: GpuType,
        high_mem: bool = False,
        allow_fallback: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RuntimeHandle: ...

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
    ) -> None: ...

    async def open_tunnel(
        self,
        handle: RuntimeHandle,
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TunnelHandle: ...

    async def close_tunnel(self, tunnel: TunnelHandle) -> None: ...

    async def check_health_detailed(
        self,
        handle: RuntimeHandle,
        tunnel: TunnelHandle | None,
        *,
        comfy_local_port: int | None = None,
        tts_local_port: int | None = None,
        llm_local_port: int | None = None,
    ) -> HealthStatus: ...

    async def health_check(
        self, handle: RuntimeHandle, tunnel: TunnelHandle | None
    ) -> bool: ...

    async def stop(self, *, endpoint_id: str, session_name: str | None = None) -> None: ...
    async def unassign_endpoint(self, endpoint_id: str) -> bool: ...
    async def list_remote_sessions(self) -> list[RemoteSessionInfo]: ...
    async def get_usage(self) -> RemoteUsageInfo: ...
    async def get_account_info(self) -> RemoteAccountInfo: ...

    async def adopt_session(
        self,
        *,
        runtime_id: str,
        session_name: str,
        endpoint_id: str,
        allow_kernel_fallback: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RuntimeHandle: ...

    async def remove_local_session(self, session_name: str) -> None: ...

    def get_colab_web_url(self, endpoint_id: str) -> str: ...

    async def stage_runtime_files(
        self,
        handle: RuntimeHandle,
        *,
        engines: set[str],
        comfy_manifest: dict[str, Any] | None = None,
        runtime_secrets: dict[str, str] | None = None,
        notebook_ipynb: dict[str, Any] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None: ...

    async def execute_kernel_cell(
        self,
        handle: RuntimeHandle,
        code: str,
        *,
        on_output: Callable[[KernelCellOutput], None] | None = None,
        timeout_sec: float = 600.0,
    ) -> list[KernelCellOutput]: ...

    async def mount_gdrive(
        self,
        handle: RuntimeHandle,
        *,
        on_auth_url: Callable[[str], None] | None = None,
        confirm_event: threading.Event | None = None,
        abort_event: threading.Event | None = None,
        timeout_sec: float = 300.0,
    ) -> DriveMountResult: ...

    async def list_remote_outputs(
        self, handle: RuntimeHandle, *, limit: int = 200
    ) -> list[RemoteOutputFileInfo]: ...

    async def download_remote_output(
        self, handle: RuntimeHandle, remote_path: str, local_dest: Path
    ) -> None: ...
