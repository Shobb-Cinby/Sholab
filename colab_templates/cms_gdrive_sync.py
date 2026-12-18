#!/usr/bin/env python3
"""Zero-rclone, zero-FUSE Google Drive cold/hot warehouse & organized HF auto-backup.

Google Colab actively terminates VMs running user-space FUSE mounts OR long-running
``rclone`` processes (even local-only ``rclone copy``). This module implements a 100%
pure-Python dual-backend transport with ZERO external binaries and ZERO ``subprocess``
calls:

1. ``gdrive_api``: Direct official Google Drive REST API v3 over HTTPS (OAuth2
   ``client_id`` + ``client_secret`` + ``refresh_token`` or Service Account JSON) with
   32 MiB resumable chunked uploads, streaming range-resumable downloads, and
   non-duplicate folder caching. Enables unattended 24h auto-respawn without manual
   OAuth clicks.
2. ``colab_native_sync``: Official Colab ``drive.mount('/content/drive')`` used
   strictly as a cold warehouse (no FUSE symlinks on hot model/cache paths). All
   inference runs on local NVMe SSD ``/content/`` while models are staged on-demand
   and HF downloads auto-backup in the background into organized folders.

Organized Google Drive taxonomy under ``MyDrive/<gdrive_folder>/``:
- ``models/comfyui/<subdir>/<owner>/<repo>/<filename>`` (HF ComfyUI models)
- ``models/comfyui/<subdir>/_direct/<host>/<filename>`` (direct HTTPS models)
- ``models/llm/gguf/<owner>/<repo>/<rel_filename>`` (GGUF weights / shards / mmproj)
- ``models/llm/transformers/<owner>/<repo>/`` (dereferenced HF Transformers/VLM)
- ``models/tts/<owner>/<repo>/`` (dereferenced TTS base models)
- ``models/hf/<owner>/<repo>/`` (generic HF repositories)
- ``training/voice_finetune/<voice_id>/<job_id>/`` (LoRA checkpoints & adapters)
- ``training/custom/`` (user custom training progress)
- ``outputs/`` (generated media assets; ``outputs/voice_extracts/`` for extractions)
- ``workspace/`` (user workspace & ``voice_loras/``)
- ``comfy_user/`` (ComfyUI workflows & settings)
- ``snapshots/custom_nodes.tar.gz`` (single-archive ComfyUI nodes snapshot)
- ``state/`` (lightweight runtime/progress state)

Read/discovery paths remain backward-compatible with legacy flat folders
(``models/<subdir>/``, ``hf_cache/gguf/``, ``LLM/``, ``custom_nodes/``).
"""

from __future__ import annotations

import configparser
import contextlib
import fnmatch
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import tarfile
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import parse as uparse

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

DEFAULT_AUTH_CONF_PATH = Path.home() / ".config/cms/gdrive_auth.conf"
DEFAULT_RCLONE_CONF_PATH = Path.home() / ".config/rclone/cms_gdrive.conf"
DEFAULT_SYNC_CONFIG_PATH = Path("/content/cms_gdrive_sync.json")
DEFAULT_SYNC_STATUS_PATH = Path("/content/cms_gdrive_sync_status.json")
DEFAULT_STATE_DIR = Path("/content/cms_state")
DEFAULT_BACKUP_QUEUE_DIR = DEFAULT_STATE_DIR / "gdrive_backup_queue"
DEFAULT_TRAINING_DIR = Path("/content/training")
DEFAULT_DAEMON_LOCK_PATH = Path(tempfile.gettempdir()) / "cms_gdrive_sync_daemon.lock"
DEFAULT_SYNC_LOCK_PATH = Path(tempfile.gettempdir()) / "cms_gdrive_sync.lock"
DEFAULT_META_LOCK_PATH = Path(tempfile.gettempdir()) / "cms_gdrive_meta.lock"
DEFAULT_MIN_FREE_SSD_GB = 10.0

DEFAULT_OAUTH_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DEFAULT_DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB (multiple of 256 KiB per Drive v3 spec)
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming chunks

ACTIVE_SYNC_MODES = frozenset({"gdrive_api", "colab_native_sync"})

ALLOWED_COMFY_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "text_encoders",
    "clip",
    "vae",
    "loras",
    "controlnet",
    "upscale_models",
    "audio_encoders",
    "clip_vision",
    "ultralytics/bbox",
    "ultralytics/segm",
    "sams",
    "background_removal",
)
_ALLOWED_COMFY_SUBDIRS_SET = frozenset(ALLOWED_COMFY_SUBDIRS)
_FORBIDDEN_CONFIG_KEYS = frozenset({"rclone_gdrive_conf", "RCLONE_GDRIVE_CONF"})
_QUOTA_ERROR_MARKERS = (
    "userratelimitexceeded",
    "quotaexceeded",
    "dailylimitexceeded",
    "storagequotaexceeded",
    "upload limit",
    "750gb",
)

_COMFY_MODELS_CACHE_LOCK = threading.Lock()
_COMFY_MODELS_CACHE: dict[str, tuple[float, dict[str, list[dict[str, Any]]]]] = {}
_BACKEND_CACHE_LOCK = threading.Lock()
_BACKEND_CACHE: dict[tuple[str, str, str, str], Any] = {}
_PROC_RLOCKS_GUARD = threading.Lock()
_PROC_RLOCKS: dict[str, threading.RLock] = {}
_PROC_LOCK_DEPTH: dict[str, tuple[int, Any]] = {}
_ACTIVE_BACKUP_CLAIMS_LOCK = threading.Lock()
_ACTIVE_BACKUP_CLAIMS: set[str] = set()
_CUSTOM_NODES_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules"})


def _resolve_sync_lock_path(lock_path: Path | None = None) -> Path:
    if lock_path is not None:
        return lock_path
    override = os.environ.get("CMS_GDRIVE_SYNC_LOCK_PATH", "").strip()
    return Path(override) if override else DEFAULT_SYNC_LOCK_PATH


def _resolve_meta_lock_path(lock_path: Path | None = None) -> Path:
    if lock_path is not None:
        return lock_path
    override = os.environ.get("CMS_GDRIVE_META_LOCK_PATH", "").strip()
    return Path(override) if override else DEFAULT_META_LOCK_PATH


@contextlib.contextmanager
def gdrive_sync_lock(
    lock_path: Path | None = None,
    *,
    timeout_sec: float | None = None,
) -> Iterator[None]:
    """Thread-reentrant and cross-process ``fcntl.flock`` mutex for Drive sync operations."""
    eff_path = _resolve_sync_lock_path(lock_path)
    key = str(eff_path)
    with _PROC_RLOCKS_GUARD:
        rlock = _PROC_RLOCKS.get(key)
        if rlock is None:
            rlock = threading.RLock()
            _PROC_RLOCKS[key] = rlock

    deadline = (
        time.monotonic() + max(0.05, float(timeout_sec))
        if timeout_sec is not None
        else None
    )
    if deadline is not None:
        rem = max(0.01, deadline - time.monotonic())
        if not rlock.acquire(timeout=rem):
            raise TimeoutError(f"Timed out waiting for in-process Drive lock: {eff_path}")
    else:
        rlock.acquire()

    try:
        depth, lf = _PROC_LOCK_DEPTH.get(key, (0, None))
        if depth > 0:
            _PROC_LOCK_DEPTH[key] = (depth + 1, lf)
            try:
                yield
            finally:
                cur_d, cur_f = _PROC_LOCK_DEPTH[key]
                _PROC_LOCK_DEPTH[key] = (cur_d - 1, cur_f)
            return

        opened_f: Any = None
        if fcntl is not None:
            eff_path.parent.mkdir(parents=True, exist_ok=True)
            opened_f = eff_path.open("a+", encoding="utf-8")
            try:
                if deadline is None:
                    fcntl.flock(opened_f.fileno(), fcntl.LOCK_EX)
                else:
                    while True:
                        try:
                            fcntl.flock(opened_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError as exc:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out waiting for Drive flock: {eff_path}"
                                ) from exc
                            time.sleep(0.05)
            except BaseException:
                with contextlib.suppress(OSError):
                    opened_f.close()
                raise

        _PROC_LOCK_DEPTH[key] = (1, opened_f)
        try:
            yield
        finally:
            _PROC_LOCK_DEPTH.pop(key, None)
            if opened_f is not None:
                with contextlib.suppress(OSError):
                    if fcntl is not None:
                        fcntl.flock(opened_f.fileno(), fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    opened_f.close()
    finally:
        rlock.release()


@contextlib.contextmanager
def _gdrive_meta_lock(timeout_sec: float | None = 60.0) -> Iterator[None]:
    with gdrive_sync_lock(_resolve_meta_lock_path(), timeout_sec=timeout_sec):
        yield


@contextlib.contextmanager
def _claim_backup_task_lock(task_file: Path) -> Iterator[bool]:
    """Non-blocking cross-thread and cross-process atomic claim on a ``bk_*.json`` job."""
    claim_path = task_file.parent / f".{task_file.stem}.claim.lock"
    claim_key = str(claim_path.resolve()) if task_file.parent.exists() else str(claim_path)
    with _ACTIVE_BACKUP_CLAIMS_LOCK:
        if claim_key in _ACTIVE_BACKUP_CLAIMS:
            already_in_proc = True
        else:
            _ACTIVE_BACKUP_CLAIMS.add(claim_key)
            already_in_proc = False
    if already_in_proc:
        yield False
        return

    lf: Any = None
    locked = True
    try:
        if fcntl is not None:
            task_file.parent.mkdir(parents=True, exist_ok=True)
            lf = claim_path.open("a+", encoding="utf-8")
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                locked = False
        yield locked
    finally:
        if locked and not task_file.exists():
            with contextlib.suppress(OSError):
                claim_path.unlink(missing_ok=True)
        if lf is not None:
            if locked and fcntl is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                lf.close()
        with _ACTIVE_BACKUP_CLAIMS_LOCK:
            _ACTIVE_BACKUP_CLAIMS.discard(claim_key)


class GDriveLegacyClientError(RuntimeError):
    """Raised when a Drive config lacks custom client_id/client_secret or service account."""


class DriveQuotaError(RuntimeError):
    """Raised when Google Drive returns a daily/rate quota error."""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sanitize_segment(raw: str, *, fallback: str = "_misc", max_len: int = 100) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:max_len]


def sanitize_repo_parts(repo_id: str) -> tuple[str, str]:
    """Normalize a HuggingFace ``owner/repo`` into safe two-level folder segments."""
    raw = (repo_id or "").strip().replace("\\", "/").strip("/")
    parts = [p.strip() for p in raw.split("/") if p.strip() and p.strip() not in {".", ".."}]
    if len(parts) >= 2:
        return (
            sanitize_segment(parts[0], fallback="_org"),
            sanitize_segment("_".join(parts[1:]), fallback="_repo"),
        )
    if len(parts) == 1:
        return ("_misc", sanitize_segment(parts[0], fallback="_repo"))
    return ("_misc", "_unknown")


def sanitize_rel_subpath(rel: str) -> str:
    """Normalize a relative POSIX file path while stripping traversal segments."""
    raw = (rel or "").strip().replace("\\", "/").strip("/")
    parts = [
        sanitize_segment(p, fallback="file", max_len=140)
        for p in raw.split("/")
        if p.strip() and p.strip() not in {".", ".."}
    ]
    return "/".join(parts) if parts else "model.bin"


def build_comfy_model_relpath(
    subdir: str,
    filename: str,
    *,
    repo_id: str | None = None,
    source_url: str | None = None,
) -> str:
    """Build organized Google Drive path for a ComfyUI model file.

    Layout:
    - HF repo: ``models/comfyui/<subdir>/<owner>/<repo>/<filename>``
    - Direct URL: ``models/comfyui/<subdir>/_direct/<host>/<filename>``
    - Local/unknown: ``models/comfyui/<subdir>/_local/<filename>``
    """
    clean_sub = subdir.strip().strip("/")
    if clean_sub not in _ALLOWED_COMFY_SUBDIRS_SET:
        raise ValueError(f"Unsupported ComfyUI model subdir: {subdir!r}")
    safe_fn = sanitize_segment(Path(filename).name, fallback="model.safetensors", max_len=160)
    if repo_id and repo_id.strip():
        owner, repo = sanitize_repo_parts(repo_id)
        return f"models/comfyui/{clean_sub}/{owner}/{repo}/{safe_fn}"
    if source_url and source_url.strip():
        host = uparse.urlsplit(source_url.strip()).hostname or "url"
        safe_host = sanitize_segment(host.lower(), fallback="url", max_len=80)
        return f"models/comfyui/{clean_sub}/_direct/{safe_host}/{safe_fn}"
    return f"models/comfyui/{clean_sub}/_local/{safe_fn}"


def build_llm_gguf_relpath(repo_id: str, filename: str) -> str:
    """Build organized Google Drive path for an LLM GGUF weight/shard/mmproj file."""
    owner, repo = sanitize_repo_parts(repo_id)
    rel_fn = sanitize_rel_subpath(filename)
    return f"models/llm/gguf/{owner}/{repo}/{rel_fn}"


def build_llm_transformers_relpath(repo_id: str) -> str:
    """Build organized Google Drive path for a Transformers/VLM HF repo."""
    owner, repo = sanitize_repo_parts(repo_id)
    return f"models/llm/transformers/{owner}/{repo}"


def build_tts_repo_relpath(repo_id: str) -> str:
    """Build organized Google Drive path for a TTS HF repo."""
    owner, repo = sanitize_repo_parts(repo_id)
    return f"models/tts/{owner}/{repo}"


def build_hf_generic_relpath(repo_id: str) -> str:
    """Build organized Google Drive path for a generic HF model repo."""
    owner, repo = sanitize_repo_parts(repo_id)
    return f"models/hf/{owner}/{repo}"


def build_hf_repo_relpath(repo_id: str, *, category: str = "hf") -> str:
    cat = (category or "hf").strip().lower()
    if cat in {"llm", "llm_transformers", "transformers", "vlm"}:
        return build_llm_transformers_relpath(repo_id)
    if cat in {"tts", "voice", "audio"}:
        return build_tts_repo_relpath(repo_id)
    return build_hf_generic_relpath(repo_id)


def build_voice_finetune_relpath(voice_id: str, job_id: str) -> str:
    return (
        f"training/voice_finetune/"
        f"{sanitize_segment(voice_id, fallback='voice')}/"
        f"{sanitize_segment(job_id, fallback='job')}"
    )


def _atomic_write_json(path: Path, payload: dict[str, Any], *, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    with contextlib.suppress(OSError):
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def _parse_iso_epoch(raw: str | None) -> float:
    if not raw or not isinstance(raw, str):
        return 0.0
    txt = raw.strip()
    if not txt:
        return 0.0
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    with contextlib.suppress(ValueError):
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    return 0.0


def parse_gdrive_credentials(raw_text: str) -> dict[str, Any]:
    """Parse Google Drive INI or JSON credentials into a normalized dict (pure Python)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Google Drive credentials cannot be empty")
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid Google Drive JSON credentials: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError("Google Drive JSON credentials must be an object")
        if str(obj.get("type") or "").strip().lower() == "service_account":
            if not obj.get("client_email") or not obj.get("private_key"):
                raise ValueError("Service account JSON missing client_email or private_key")
            return {
                "auth_type": "service_account",
                "remote": "gdrive",
                "service_account_info": obj,
                "root_folder_id": str(obj.get("root_folder_id") or "").strip(),
                "team_drive": str(obj.get("team_drive") or "").strip(),
                "api_base_url": str(obj.get("api_base_url") or DEFAULT_DRIVE_API_BASE).rstrip("/"),
                "upload_base_url": str(
                    obj.get("upload_base_url") or DEFAULT_DRIVE_UPLOAD_BASE
                ).rstrip("/"),
                "token_uri": str(obj.get("token_uri") or DEFAULT_OAUTH_TOKEN_URI).strip(),
            }
        client_id = str(obj.get("client_id") or "").strip()
        client_secret = str(obj.get("client_secret") or "").strip()
        refresh_token = str(obj.get("refresh_token") or "").strip()
        access_token = str(obj.get("access_token") or "").strip()
        if not refresh_token and not access_token:
            raise ValueError("OAuth JSON missing refresh_token/access_token")
        return {
            "auth_type": "oauth2",
            "remote": "gdrive",
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "access_token": access_token,
            "expiry_epoch": _parse_iso_epoch(str(obj.get("expiry") or "")),
            "root_folder_id": str(obj.get("root_folder_id") or "").strip(),
            "team_drive": str(obj.get("team_drive") or "").strip(),
            "api_base_url": str(obj.get("api_base_url") or DEFAULT_DRIVE_API_BASE).rstrip("/"),
            "upload_base_url": str(
                obj.get("upload_base_url") or DEFAULT_DRIVE_UPLOAD_BASE
            ).rstrip("/"),
            "token_uri": str(obj.get("token_uri") or DEFAULT_OAUTH_TOKEN_URI).strip(),
        }

    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(text)
    drive_sec: str | None = None
    for sec in cp.sections():
        stype = cp.get(sec, "type", fallback="").strip().lower()
        if stype == "drive":
            drive_sec = sec
            break
    if drive_sec is None:
        raise ValueError("Google Drive config missing a section with `type = drive`")

    sec_map = cp[drive_sec]
    root_folder_id = sec_map.get("root_folder_id", "").strip()
    team_drive = sec_map.get("team_drive", "").strip()
    api_base = sec_map.get("api_base_url", DEFAULT_DRIVE_API_BASE).strip().rstrip("/")
    upload_base = sec_map.get("upload_base_url", DEFAULT_DRIVE_UPLOAD_BASE).strip().rstrip("/")
    token_uri = sec_map.get("token_uri", DEFAULT_OAUTH_TOKEN_URI).strip()

    raw_sa = sec_map.get("service_account_credentials", "").strip()
    sa_file = sec_map.get("service_account_file", "").strip()
    if raw_sa or sa_file:
        sa_text = raw_sa
        if not sa_text and sa_file and Path(sa_file).is_file():
            sa_text = Path(sa_file).read_text(encoding="utf-8")
        try:
            sa_info = json.loads(sa_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid service_account_credentials JSON: {exc.msg}") from exc
        if not isinstance(sa_info, dict) or not sa_info.get("client_email"):
            raise ValueError("service_account_credentials missing client_email")
        return {
            "auth_type": "service_account",
            "remote": drive_sec,
            "service_account_info": sa_info,
            "root_folder_id": root_folder_id,
            "team_drive": team_drive,
            "api_base_url": api_base,
            "upload_base_url": upload_base,
            "token_uri": str(sa_info.get("token_uri") or token_uri),
        }

    raw_tok = sec_map.get("token", "").strip()
    tok_obj: dict[str, Any] = {}
    if raw_tok:
        try:
            parsed = json.loads(raw_tok)
            if isinstance(parsed, dict):
                tok_obj = parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid `token` JSON in [{drive_sec}]: {exc.msg}") from exc

    refresh_token = str(tok_obj.get("refresh_token") or "").strip()
    access_token = str(tok_obj.get("access_token") or "").strip()
    if not refresh_token and not access_token:
        raise ValueError(f"Section [{drive_sec}] missing `token` or `service_account_credentials`")

    return {
        "auth_type": "oauth2",
        "remote": drive_sec,
        "client_id": sec_map.get("client_id", "").strip(),
        "client_secret": sec_map.get("client_secret", "").strip(),
        "refresh_token": refresh_token,
        "access_token": access_token,
        "expiry_epoch": _parse_iso_epoch(str(tok_obj.get("expiry") or "")),
        "root_folder_id": root_folder_id,
        "team_drive": team_drive,
        "api_base_url": api_base,
        "upload_base_url": upload_base,
        "token_uri": str(tok_obj.get("token_uri") or token_uri),
    }


def inspect_credentials_capability(raw_text: str | None) -> dict[str, Any]:
    """Classify Google Drive credential capability without raising on legacy configs."""
    if not raw_text or not raw_text.strip():
        return {
            "configured": False,
            "auth_kind": "none",
            "can_use_direct_api": False,
            "remote": None,
            "has_root_id": False,
        }
    try:
        creds = parse_gdrive_credentials(raw_text)
    except ValueError as exc:
        return {
            "configured": True,
            "auth_kind": "invalid",
            "can_use_direct_api": False,
            "remote": None,
            "has_root_id": False,
            "error": str(exc),
        }
    auth_type = creds.get("auth_type")
    has_root = bool(creds.get("root_folder_id"))
    if auth_type == "service_account":
        return {
            "configured": True,
            "auth_kind": "service_account",
            "can_use_direct_api": True,
            "remote": creds.get("remote") or "gdrive",
            "has_root_id": has_root,
        }
    has_custom_oauth = bool(creds.get("client_id") and creds.get("client_secret"))
    if has_custom_oauth:
        return {
            "configured": True,
            "auth_kind": "oauth_custom",
            "can_use_direct_api": True,
            "remote": creds.get("remote") or "gdrive",
            "has_root_id": has_root,
        }
    return {
        "configured": True,
        "auth_kind": "legacy_rclone_default",
        "can_use_direct_api": False,
        "remote": creds.get("remote") or "gdrive",
        "has_root_id": has_root,
    }


def _is_quota_error(err_text: str) -> bool:
    low = (err_text or "").lower()
    return any(marker in low for marker in _QUOTA_ERROR_MARKERS)


def _match_excludes(rel_posix: str, excludes: Sequence[str]) -> bool:
    if not excludes:
        return False
    clean = rel_posix.strip().replace("\\", "/").strip("/")
    parts = clean.split("/")
    name = parts[-1] if parts else clean
    for pat in excludes:
        p = pat.strip().replace("\\", "/")
        if not p:
            continue
        if p.endswith("/**"):
            prefix = p[:-3].strip("/")
            if clean == prefix or clean.startswith(prefix + "/") or prefix in parts:
                return True
        elif "/" in p:
            if fnmatch.fnmatch(clean, p):
                return True
        elif fnmatch.fnmatch(name, p) or fnmatch.fnmatch(clean, p):
            return True
    return False


def _http_open(
    url: str, *, timeout: float = 60.0
) -> tuple[http.client.HTTPConnection, str]:
    parsed = uparse.urlsplit(url)
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname or ""
    if not host:
        raise ValueError(f"Invalid URL (missing host): {url!r}")
    port = parsed.port
    path_q = parsed.path or "/"
    if parsed.query:
        path_q = f"{path_q}?{parsed.query}"
    if scheme == "http":
        conn: http.client.HTTPConnection = http.client.HTTPConnection(
            host, port or 80, timeout=timeout
        )
    elif scheme == "https":
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection(host, port or 443, timeout=timeout, context=ctx)
    else:
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")
    return conn, path_q


class _DriveAuthProvider:
    """Thread-safe OAuth2 / Service Account Bearer token manager (zero external binaries)."""

    def __init__(self, creds: dict[str, Any]) -> None:
        self._creds = dict(creds)
        self._lock = threading.Lock()
        self._access_token: str = str(creds.get("access_token") or "")
        self._expires_at: float = float(creds.get("expiry_epoch") or 0.0)
        self._sa_creds: Any = None

    def invalidate(self) -> None:
        with self._lock:
            self._access_token = ""
            self._expires_at = 0.0

    def _can_refresh_locked(self) -> bool:
        auth_type = str(self._creds.get("auth_type") or "")
        if auth_type == "service_account":
            return True
        return bool(
            str(self._creds.get("refresh_token") or "").strip()
            and str(self._creds.get("client_id") or "").strip()
            and str(self._creds.get("client_secret") or "").strip()
        )

    def get_access_token(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()
            if not force_refresh and self._access_token:
                if self._expires_at > 0.0 and now < self._expires_at - 120.0:
                    return self._access_token
                if self._expires_at <= 0.0 and not self._can_refresh_locked():
                    return self._access_token
            auth_type = str(self._creds.get("auth_type") or "")
            if auth_type == "service_account":
                return self._refresh_service_account_locked()
            return self._refresh_oauth2_locked()

    def _refresh_service_account_locked(self) -> str:
        try:
            from google.auth.transport.requests import Request  # type: ignore[import-not-found]
            from google.oauth2 import service_account  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "Service Account auth requires `google-auth` (preinstalled on Google Colab)"
            ) from exc
        if self._sa_creds is None:
            self._sa_creds = service_account.Credentials.from_service_account_info(
                self._creds["service_account_info"],
                scopes=["https://www.googleapis.com/auth/drive"],
            )
        self._sa_creds.refresh(Request())
        token = str(self._sa_creds.token or "").strip()
        if not token:
            raise RuntimeError("Service Account token refresh returned empty access_token")
        self._access_token = token
        exp = getattr(self._sa_creds, "expiry", None)
        if exp is not None:
            exp_dt = exp if exp.tzinfo is not None else exp.replace(tzinfo=UTC)
            self._expires_at = exp_dt.timestamp()
        else:
            self._expires_at = time.time() + 3300.0
        return token

    def _refresh_oauth2_locked(self) -> str:
        client_id = str(self._creds.get("client_id") or "").strip()
        client_secret = str(self._creds.get("client_secret") or "").strip()
        refresh_token = str(self._creds.get("refresh_token") or "").strip()
        if not (client_id and client_secret):
            raise GDriveLegacyClientError(
                "Google Drive 配置缺少自定义 OAuth client_id/client_secret，无法通过纯 Python "
                "直连刷新令牌（请配置自己的 GCP OAuth Client 或改用 Colab 原生冷仓库同步模式）。"
            )
        if not refresh_token:
            raise RuntimeError("Google Drive OAuth 配置缺少 refresh_token，无法刷新访问令牌。")
        token_uri = str(self._creds.get("token_uri") or DEFAULT_OAUTH_TOKEN_URI)
        body = uparse.urlencode(
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        conn, path_q = _http_open(token_uri, timeout=30.0)
        try:
            conn.request(
                "POST",
                path_q,
                body=body,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                },
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(
                    f"Google OAuth2 token refresh failed (HTTP {resp.status}): {raw[:240]}"
                )
            data = json.loads(raw)
        finally:
            with contextlib.suppress(Exception):
                conn.close()
        token = str(data.get("access_token") or "").strip()
        if not token:
            raise RuntimeError("Google OAuth2 token refresh response missing access_token")
        expires_in = int(data.get("expires_in") or 3600)
        self._access_token = token
        self._expires_at = time.time() + max(60, expires_in)
        return token


class GoogleDriveAPIv3Backend:
    """Pure-Python Google Drive REST API v3 cold/hot warehouse backend (zero rclone)."""

    def __init__(
        self,
        creds: dict[str, Any],
        *,
        gdrive_folder: str = "ColabStudio",
        base_folder_id: str | None = None,
    ) -> None:
        self._creds = dict(creds)
        self._auth = _DriveAuthProvider(creds)
        self._gdrive_folder = (gdrive_folder or "ColabStudio").strip().strip("/")
        self._root_folder_id = str(creds.get("root_folder_id") or "").strip()
        self._team_drive = str(creds.get("team_drive") or "").strip()
        self._api_base = str(creds.get("api_base_url") or DEFAULT_DRIVE_API_BASE).rstrip("/")
        self._upload_base = str(
            creds.get("upload_base_url") or DEFAULT_DRIVE_UPLOAD_BASE
        ).rstrip("/")
        self._folder_lock = threading.RLock()
        self._folder_cache: dict[str, str] = {}
        if base_folder_id:
            self._folder_cache[""] = base_folder_id
        elif self._root_folder_id:
            self._folder_cache[""] = self._root_folder_id

    def _drive_query_params(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        params: dict[str, str] = {
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if self._team_drive:
            params["corpora"] = "drive"
            params["driveId"] = self._team_drive
        if extra:
            params.update(extra)
        return params

    def _api_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 45.0,
        max_attempts: int = 5,
    ) -> dict[str, Any]:
        qs = f"?{uparse.urlencode(params)}" if params else ""
        url = f"{self._api_base}{path}{qs}"
        body_bytes = (
            json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            if json_body is not None
            else None
        )
        refreshed = False
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            token = self._auth.get_access_token(force_refresh=refreshed)
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            }
            if body_bytes is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
                headers["Content-Length"] = str(len(body_bytes))
            conn, path_q = _http_open(url, timeout=timeout)
            try:
                conn.request(method, path_q, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                status = resp.status
            except (OSError, TimeoutError, http.client.HTTPException) as exc:
                last_err = exc
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            finally:
                with contextlib.suppress(Exception):
                    conn.close()

            if status == 401 and not refreshed:
                self._auth.invalidate()
                refreshed = True
                continue
            if status in {403, 429} and _is_quota_error(raw):
                raise DriveQuotaError(f"Drive API quota exceeded (HTTP {status}): {raw[:240]}")
            if status in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"Drive API transient HTTP {status}: {raw[:240]}")
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            if status < 200 or status >= 300:
                raise RuntimeError(f"Drive API {method} {path} failed (HTTP {status}): {raw[:240]}")
            return json.loads(raw) if raw.strip() else {}
        raise RuntimeError(f"Drive API {method} {path} exhausted retries: {last_err}")

    @staticmethod
    def _q_escape(name: str) -> str:
        return name.replace("\\", "\\\\").replace("'", "\\'")

    def _find_child(
        self, parent_id: str, name: str, *, folders_only: bool | None = None
    ) -> dict[str, Any] | None:
        esc = self._q_escape(name)
        clauses = [
            f"name = '{esc}'",
            f"'{parent_id}' in parents",
            "trashed = false",
        ]
        if folders_only is True:
            clauses.append(f"mimeType = '{FOLDER_MIME}'")
        elif folders_only is False:
            clauses.append(f"mimeType != '{FOLDER_MIME}'")
        data = self._api_json(
            "GET",
            "/files",
            params=self._drive_query_params(
                {
                    "q": " and ".join(clauses),
                    "fields": "files(id,name,mimeType,size,modifiedTime)",
                    "orderBy": "modifiedTime desc",
                    "pageSize": "5",
                }
            ),
        )
        files = data.get("files") or []
        return files[0] if files else None

    def _create_folder(self, parent_id: str, name: str) -> str:
        data = self._api_json(
            "POST",
            "/files",
            params={"supportsAllDrives": "true", "fields": "id"},
            json_body={
                "name": name,
                "mimeType": FOLDER_MIME,
                "parents": [parent_id],
            },
        )
        fid = str(data.get("id") or "").strip()
        if not fid:
            raise RuntimeError(f"Drive API create folder '{name}' returned empty id")
        return fid

    def ensure_root_folder(self) -> str:
        with _gdrive_meta_lock(), self._folder_lock:
            cached = self._folder_cache.get("")
            if cached:
                if self._root_folder_id:
                    # Verify access to explicit root_folder_id
                    self._api_json(
                        "GET",
                        f"/files/{uparse.quote(cached, safe='')}",
                        params={"supportsAllDrives": "true", "fields": "id,name,trashed"},
                    )
                return cached
            parent_id = self._team_drive or "root"
            segs = [s for s in self._gdrive_folder.split("/") if s]
            cur_id = parent_id
            for seg in segs:
                found = self._find_child(cur_id, seg, folders_only=True)
                cur_id = str(found["id"]) if found else self._create_folder(cur_id, seg)
            self._folder_cache[""] = cur_id
            return cur_id

    def _get_base_folder_id(self) -> str:
        with self._folder_lock:
            if "" in self._folder_cache:
                return self._folder_cache[""]
        return self.ensure_root_folder()

    def _resolve_folder_id(self, rel_dir: str, *, create: bool = False) -> str | None:
        clean = (rel_dir or "").strip().replace("\\", "/").strip("/")
        if not clean:
            return self._get_base_folder_id()
        lock_ctx = _gdrive_meta_lock() if create else contextlib.nullcontext()
        with lock_ctx, self._folder_lock:
            if clean in self._folder_cache:
                return self._folder_cache[clean]
            cur_id = self._get_base_folder_id()
            built = ""
            for seg in [p for p in clean.split("/") if p and p not in {".", ".."}]:
                built = f"{built}/{seg}" if built else seg
                if built in self._folder_cache:
                    cur_id = self._folder_cache[built]
                    continue
                found = self._find_child(cur_id, seg, folders_only=True)
                if found:
                    cur_id = str(found["id"])
                    self._folder_cache[built] = cur_id
                elif create:
                    cur_id = self._create_folder(cur_id, seg)
                    self._folder_cache[built] = cur_id
                else:
                    return None
            return cur_id

    def resolve_file_meta(self, rel_file: str) -> dict[str, Any] | None:
        clean = (rel_file or "").strip().replace("\\", "/").strip("/")
        if not clean:
            return None
        if "/" in clean:
            parent_rel, name = clean.rsplit("/", 1)
        else:
            parent_rel, name = "", clean
        parent_id = self._resolve_folder_id(parent_rel, create=False)
        if not parent_id:
            return None
        return self._find_child(parent_id, name, folders_only=False)

    def file_size(self, rel_file: str) -> int | None:
        meta = self.resolve_file_meta(rel_file)
        if not meta:
            return None
        with contextlib.suppress(ValueError, TypeError):
            return max(0, int(meta.get("size") or 0))
        return 0

    def _list_folder_children(self, folder_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            extra: dict[str, str] = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime)",
                "pageSize": "1000",
            }
            if page_token:
                extra["pageToken"] = page_token
            data = self._api_json("GET", "/files", params=self._drive_query_params(extra))
            items.extend(data.get("files") or [])
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def list_files_with_meta(
        self,
        rel_dir: str,
        *,
        recursive: bool = True,
        max_depth: int | None = None,
    ) -> list[dict[str, Any]]:
        clean_root = (rel_dir or "").strip().replace("\\", "/").strip("/")
        start_id = self._resolve_folder_id(clean_root, create=False)
        if not start_id:
            return []
        results: list[dict[str, Any]] = []
        queue: deque[tuple[str, str, int]] = deque([(start_id, "", 1)])
        while queue:
            fid, prefix, depth = queue.popleft()
            for child in self._list_folder_children(fid):
                cid = str(child.get("id") or "")
                cname = str(child.get("name") or "")
                cmime = str(child.get("mimeType") or "")
                if not cid or not cname:
                    continue
                rel = f"{prefix}/{cname}" if prefix else cname
                if cmime == FOLDER_MIME:
                    full_dir_rel = f"{clean_root}/{rel}" if clean_root else rel
                    with self._folder_lock:
                        self._folder_cache[full_dir_rel] = cid
                    if recursive and (max_depth is None or depth < max_depth):
                        queue.append((cid, rel, depth + 1))
                elif not cmime.startswith("application/vnd.google-apps."):
                    try:
                        sz = max(0, int(child.get("size") or 0))
                    except (ValueError, TypeError):
                        sz = 0
                    results.append(
                        {
                            "id": cid,
                            "rel": rel,
                            "size": sz,
                            "mtime": _parse_iso_epoch(str(child.get("modifiedTime") or "")),
                        }
                    )
        return results

    def list_files(
        self,
        rel_dir: str,
        *,
        recursive: bool = True,
        max_depth: int | None = None,
    ) -> list[tuple[int, str]]:
        return [
            (int(item["size"]), str(item["rel"]))
            for item in self.list_files_with_meta(
                rel_dir, recursive=recursive, max_depth=max_depth
            )
        ]

    def download_file_by_id(
        self,
        file_id: str,
        dest_file: Path,
        *,
        expected_size: int = 0,
        min_free_gb: float | None = None,
        progress_cb: Callable[[int, int | None], None] | None = None,
        timeout_sec: float = 1800.0,
    ) -> Path:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        ok_space, free_gb = has_enough_disk_space(
            dest_file.parent, expected_size, min_free_gb=min_free_gb
        )
        if not ok_space:
            need_gb = (expected_size / (1024.0**3)) + _effective_min_free_gb(min_free_gb)
            raise OSError(
                f"Insufficient local SSD space ({free_gb:.1f}GB free < {need_gb:.1f}GB required)"
            )
        part_file = dest_file.with_name(
            f".{dest_file.name}.{os.getpid()}.{threading.get_ident()}.part"
        )
        url = (
            f"{self._api_base}/files/{uparse.quote(file_id, safe='')}"
            "?alt=media&supportsAllDrives=true"
        )
        deadline = time.monotonic() + max(15.0, float(timeout_sec))
        written = 0
        total_bytes = expected_size or None
        last_cb = 0.0
        refreshed = False
        try:
            with part_file.open("wb") as out_f:
                for attempt in range(6):
                    rem = deadline - time.monotonic()
                    if rem <= 1.0:
                        raise TimeoutError(f"Drive download timed out for file_id={file_id}")
                    token = self._auth.get_access_token(force_refresh=refreshed)
                    headers = {"Authorization": f"Bearer {token}"}
                    if written > 0:
                        headers["Range"] = f"bytes={written}-"
                    conn, path_q = _http_open(url, timeout=min(rem, 120.0))
                    try:
                        conn.request("GET", path_q, headers=headers)
                        resp = conn.getresponse()
                        if resp.status == 401 and not refreshed:
                            resp.read()
                            self._auth.invalidate()
                            refreshed = True
                            continue
                        if resp.status in {403, 429}:
                            body = resp.read().decode("utf-8", errors="replace")
                            if _is_quota_error(body):
                                raise DriveQuotaError(
                                    f"Drive download quota error (HTTP {resp.status}): {body[:200]}"
                                )
                            time.sleep(min(16.0, 1.0 * (2**attempt)))
                            continue
                        if resp.status in {500, 502, 503, 504}:
                            resp.read()
                            time.sleep(min(16.0, 1.0 * (2**attempt)))
                            continue
                        if resp.status == 416 and written > 0:
                            break
                        if resp.status not in {200, 206}:
                            body = resp.read().decode("utf-8", errors="replace")
                            raise RuntimeError(
                                f"Drive download failed (HTTP {resp.status}): {body[:240]}"
                            )
                        if resp.status == 200 and written > 0:
                            out_f.seek(0)
                            out_f.truncate(0)
                            written = 0
                        cl = resp.getheader("Content-Length")
                        if total_bytes is None and cl and cl.isdigit():
                            total_bytes = written + int(cl)
                        while True:
                            chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            written += len(chunk)
                            now_m = time.monotonic()
                            if progress_cb is not None and (now_m - last_cb) >= 0.3:
                                progress_cb(written, total_bytes)
                                last_cb = now_m
                        if total_bytes is not None and total_bytes > 0 and written < total_bytes:
                            raise http.client.IncompleteRead(b"", total_bytes - written)
                        break
                    except (OSError, TimeoutError, http.client.HTTPException):
                        if attempt >= 5:
                            raise
                        time.sleep(min(16.0, 1.0 * (2**attempt)))
                    finally:
                        with contextlib.suppress(Exception):
                            conn.close()
            if total_bytes is not None and total_bytes > 0 and written < total_bytes:
                raise http.client.IncompleteRead(b"", total_bytes - written)
            os.replace(part_file, dest_file)
            if progress_cb is not None:
                final_sz = int(dest_file.stat().st_size)
                progress_cb(final_sz, total_bytes or final_sz)
            return dest_file
        except BaseException:
            with contextlib.suppress(OSError):
                part_file.unlink(missing_ok=True)
            raise

    def download_file(
        self,
        rel_file: str,
        dest_file: Path,
        *,
        expected_size: int = 0,
        min_free_gb: float | None = None,
        progress_cb: Callable[[int, int | None], None] | None = None,
        timeout_sec: float = 1800.0,
    ) -> Path:
        meta = self.resolve_file_meta(rel_file)
        if not meta or not meta.get("id"):
            raise FileNotFoundError(f"Remote Drive file not found: {rel_file}")
        sz = expected_size or int(meta.get("size") or 0)
        return self.download_file_by_id(
            str(meta["id"]),
            dest_file,
            expected_size=sz,
            min_free_gb=min_free_gb,
            progress_cb=progress_cb,
            timeout_sec=timeout_sec,
        )

    def _start_resumable_upload(
        self,
        *,
        filename: str,
        parent_id: str,
        existing_file_id: str | None,
        total_bytes: int,
        timeout: float = 60.0,
    ) -> str:
        if existing_file_id:
            method = "PATCH"
            url = (
                f"{self._upload_base}/files/{uparse.quote(existing_file_id, safe='')}"
                "?uploadType=resumable&supportsAllDrives=true"
            )
            meta_bytes = json.dumps({"name": filename}, ensure_ascii=False).encode("utf-8")
        else:
            method = "POST"
            url = f"{self._upload_base}/files?uploadType=resumable&supportsAllDrives=true"
            meta_bytes = json.dumps(
                {"name": filename, "parents": [parent_id]}, ensure_ascii=False
            ).encode("utf-8")

        refreshed = False
        last_err: Exception | None = None
        for attempt in range(5):
            token = self._auth.get_access_token(force_refresh=refreshed)
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
                "Content-Length": str(len(meta_bytes)),
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(total_bytes),
            }
            conn, path_q = _http_open(url, timeout=timeout)
            try:
                conn.request(method, path_q, body=meta_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                loc = resp.getheader("Location")
                status = resp.status
            except (OSError, TimeoutError, http.client.HTTPException) as exc:
                last_err = exc
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            finally:
                with contextlib.suppress(Exception):
                    conn.close()

            if status == 401 and not refreshed:
                self._auth.invalidate()
                refreshed = True
                continue
            if status in {403, 429} and _is_quota_error(raw):
                raise DriveQuotaError(
                    f"Drive upload init quota exceeded (HTTP {status}): {raw[:240]}"
                )
            if status in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"Drive upload init HTTP {status}: {raw[:240]}")
                time.sleep(min(16.0, 1.0 * (2**attempt)))
                continue
            if status not in {200, 201} or not loc:
                raise RuntimeError(
                    f"Drive resumable upload init failed (HTTP {status}): {raw[:240]}"
                )
            return loc
        raise RuntimeError(f"Drive resumable upload init exhausted retries: {last_err}")

    def _probe_upload_offset(self, session_uri: str, total_bytes: int) -> tuple[int | None, int]:
        refreshed = False
        for _ in range(2):
            conn, path_q = _http_open(session_uri, timeout=30.0)
            try:
                token = self._auth.get_access_token(force_refresh=refreshed)
                conn.request(
                    "PUT",
                    path_q,
                    body=b"",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Length": "0",
                        "Content-Range": f"bytes */{total_bytes}",
                    },
                )
                resp = conn.getresponse()
                resp.read()
                if resp.status == 401 and not refreshed:
                    self._auth.invalidate()
                    refreshed = True
                    continue
                if resp.status in {200, 201}:
                    return total_bytes, resp.status
                if resp.status == 308:
                    rng = resp.getheader("Range") or ""
                    m = re.search(r"bytes=0-(\d+)", rng)
                    return (int(m.group(1)) + 1 if m else 0), 308
                return None, resp.status
            except (OSError, TimeoutError, http.client.HTTPException):
                return None, 0
            finally:
                with contextlib.suppress(Exception):
                    conn.close()
        return None, 401

    def _query_upload_offset(self, session_uri: str, total_bytes: int) -> int | None:
        acked, _status = self._probe_upload_offset(session_uri, total_bytes)
        return acked

    def upload_file(
        self,
        src_file: Path,
        rel_file: str,
        *,
        skip_if_same_size: bool = True,
        existing_file_id: str | None = None,
        timeout_sec: float = 1800.0,
        chunk_bytes: int | None = None,
    ) -> bool:
        """Resumable chunked upload to Drive (dereferences symlinks; updates in-place)."""
        real_src = src_file.resolve() if src_file.is_symlink() else src_file
        if not real_src.is_file():
            raise FileNotFoundError(f"Local upload source missing: {src_file}")
        total_bytes = int(real_src.stat().st_size)
        clean = rel_file.strip().replace("\\", "/").strip("/")
        if "/" in clean:
            parent_rel, filename = clean.rsplit("/", 1)
        else:
            parent_rel, filename = "", clean

        with _gdrive_meta_lock():
            parent_id = self._resolve_folder_id(parent_rel, create=True)
            if not parent_id:
                raise RuntimeError(f"Failed to resolve/create Drive folder: {parent_rel}")

            target_id = existing_file_id
            if target_id is None:
                existing = self._find_child(parent_id, filename, folders_only=False)
                if existing:
                    ex_sz = int(existing.get("size") or 0)
                    if skip_if_same_size and total_bytes > 0 and ex_sz == total_bytes:
                        return False
                    target_id = str(existing["id"])

            session_uri = self._start_resumable_upload(
                filename=filename,
                parent_id=parent_id,
                existing_file_id=target_id,
                total_bytes=total_bytes,
                timeout=min(60.0, float(timeout_sec)),
            )

        deadline = time.monotonic() + max(15.0, float(timeout_sec))

        if total_bytes == 0:
            refreshed_zero = False
            restarts_zero = 0
            for _ in range(4):
                conn, path_q = _http_open(session_uri, timeout=30.0)
                try:
                    token = self._auth.get_access_token(force_refresh=refreshed_zero)
                    conn.request(
                        "PUT",
                        path_q,
                        body=b"",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Length": "0",
                        },
                    )
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8", errors="replace")
                    status = resp.status
                finally:
                    with contextlib.suppress(Exception):
                        conn.close()
                if status in {200, 201}:
                    return True
                if status == 401 and not refreshed_zero:
                    self._auth.invalidate()
                    refreshed_zero = True
                    continue
                if status in {404, 410} and restarts_zero < 2:
                    restarts_zero += 1
                    with _gdrive_meta_lock():
                        session_uri = self._start_resumable_upload(
                            filename=filename,
                            parent_id=parent_id,
                            existing_file_id=target_id,
                            total_bytes=0,
                            timeout=30.0,
                        )
                    continue
                raise RuntimeError(f"Drive 0-byte upload failed (HTTP {status}): {raw[:200]}")
            raise RuntimeError(f"Drive 0-byte upload exhausted retries for {rel_file}")

        raw_chunk = UPLOAD_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes)
        eff_chunk = max(256 * 1024, (raw_chunk // (256 * 1024)) * (256 * 1024))
        offset = 0
        retries = 0
        session_restarts = 0

        def _restart_session(reason_status: int) -> str:
            nonlocal session_restarts, offset, retries
            session_restarts += 1
            if session_restarts > 3:
                raise RuntimeError(
                    f"Drive resumable upload session expired repeatedly "
                    f"(HTTP {reason_status}) for {rel_file}"
                )
            rem_init = max(5.0, min(60.0, deadline - time.monotonic()))
            with _gdrive_meta_lock():
                new_uri = self._start_resumable_upload(
                    filename=filename,
                    parent_id=parent_id,
                    existing_file_id=target_id,
                    total_bytes=total_bytes,
                    timeout=rem_init,
                )
            offset = 0
            retries = 0
            return new_uri

        with real_src.open("rb") as in_f:
            while offset < total_bytes:
                rem = deadline - time.monotonic()
                if rem <= 1.0:
                    raise TimeoutError(f"Drive upload timed out for {rel_file}")
                cur_size = int(real_src.stat().st_size)
                if cur_size != total_bytes:
                    raise RuntimeError(
                        f"Local file size changed mid-upload for {rel_file}: "
                        f"{cur_size} != {total_bytes} bytes"
                    )
                in_f.seek(offset)
                chunk = in_f.read(min(eff_chunk, total_bytes - offset))
                if not chunk:
                    raise RuntimeError(
                        f"Local file truncated mid-upload for {rel_file} at "
                        f"{offset}/{total_bytes} bytes"
                    )
                end = offset + len(chunk) - 1
                token = self._auth.get_access_token()
                conn, path_q = _http_open(session_uri, timeout=min(rem, 180.0))
                try:
                    conn.request(
                        "PUT",
                        path_q,
                        body=chunk,
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/octet-stream",
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{total_bytes}",
                        },
                    )
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8", errors="replace")
                    status = resp.status
                    rng_hdr = resp.getheader("Range") or ""
                except (OSError, TimeoutError, http.client.HTTPException) as exc:
                    retries += 1
                    if retries > 6:
                        raise RuntimeError(f"Drive chunk upload failed: {exc}") from exc
                    time.sleep(min(16.0, 1.0 * (2 ** (retries - 1))))
                    acked, p_status = self._probe_upload_offset(session_uri, total_bytes)
                    if p_status in {404, 410}:
                        session_uri = _restart_session(p_status)
                    elif acked is not None:
                        offset = acked
                    continue
                finally:
                    with contextlib.suppress(Exception):
                        conn.close()

                if status in {200, 201}:
                    offset = end + 1
                    final_local_sz = int(real_src.stat().st_size)
                    if final_local_sz != total_bytes or offset != total_bytes:
                        raise RuntimeError(
                            f"Drive upload finalized with size mismatch for {rel_file}: "
                            f"uploaded={offset}, expected={total_bytes}, local={final_local_sz}"
                        )
                    break
                if status == 308:
                    retries = 0
                    m = re.search(r"bytes=0-(\d+)", rng_hdr)
                    offset = int(m.group(1)) + 1 if m else (end + 1)
                    continue
                if status == 401:
                    retries += 1
                    if retries > 6:
                        raise RuntimeError(
                            f"Drive chunk upload HTTP 401 after token refreshes: {raw[:200]}"
                        )
                    self._auth.invalidate()
                    self._auth.get_access_token(force_refresh=True)
                    acked, p_status = self._probe_upload_offset(session_uri, total_bytes)
                    if p_status in {404, 410}:
                        session_uri = _restart_session(p_status)
                    elif acked is not None:
                        offset = acked
                    continue
                if status in {404, 410}:
                    session_uri = _restart_session(status)
                    continue
                if status in {403, 429} and _is_quota_error(raw):
                    raise DriveQuotaError(
                        f"Drive upload quota exceeded (HTTP {status}): {raw[:240]}"
                    )
                if status in {429, 500, 502, 503, 504}:
                    retries += 1
                    if retries > 6:
                        raise RuntimeError(
                            f"Drive chunk upload HTTP {status} after retries: {raw[:200]}"
                        )
                    time.sleep(min(16.0, 1.0 * (2 ** (retries - 1))))
                    acked, p_status = self._probe_upload_offset(session_uri, total_bytes)
                    if p_status in {404, 410}:
                        session_uri = _restart_session(p_status)
                    elif acked is not None:
                        offset = acked
                    continue
                raise RuntimeError(
                    f"Drive chunk upload failed (HTTP {status}): {raw[:240]}"
                )
        if offset != total_bytes:
            raise RuntimeError(
                f"Drive upload incomplete for {rel_file}: uploaded {offset}/{total_bytes} bytes"
            )
        return True

    def copy_remote_dir_to_local(
        self,
        rel_dir: str,
        local_dir: Path,
        *,
        excludes: Sequence[str] = (),
        timeout_sec: float = 300.0,
        max_workers: int = 4,
    ) -> tuple[int, list[str]]:
        items = self.list_files_with_meta(rel_dir, recursive=True)
        if not items:
            return 0, []
        local_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(10.0, float(timeout_sec))
        to_download: list[tuple[dict[str, Any], Path]] = []
        for item in items:
            rel = str(item["rel"])
            if _match_excludes(rel, excludes):
                continue
            dest = (local_dir / rel).resolve()
            if not dest.is_relative_to(local_dir.resolve()):
                continue
            if dest.is_file():
                st = dest.stat()
                if int(st.st_size) == int(item["size"]) and st.st_mtime >= float(item["mtime"]):
                    continue
            to_download.append((item, dest))
        if not to_download:
            return 0, []
        downloaded = 0
        errors: list[str] = []

        def _one(pair: tuple[dict[str, Any], Path]) -> str | None:
            it, dst = pair
            rem = deadline - time.monotonic()
            if rem <= 1.0:
                return f"timeout pulling {it['rel']}"
            self.download_file_by_id(
                str(it["id"]),
                dst,
                expected_size=int(it["size"]),
                min_free_gb=1.0,
                timeout_sec=rem,
            )
            return None

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(to_download)))) as pool:
            futs = [pool.submit(_one, pair) for pair in to_download]
            for fut in as_completed(futs):
                try:
                    err = fut.result()
                    if err:
                        errors.append(err)
                    else:
                        downloaded += 1
                except Exception as exc:
                    errors.append(str(exc)[:180])
        return downloaded, errors

    def copy_local_dir_to_remote(
        self,
        local_dir: Path,
        rel_dir: str,
        *,
        excludes: Sequence[str] = (),
        min_age_sec: int = 0,
        copy_links: bool = False,
        timeout_sec: float = 300.0,
        max_workers: int = 2,
    ) -> tuple[int, list[str]]:
        if not local_dir.is_dir():
            return 0, []
        clean_root = rel_dir.strip().replace("\\", "/").strip("/")
        existing_map: dict[str, dict[str, Any]] = {
            str(it["rel"]): it for it in self.list_files_with_meta(clean_root, recursive=True)
        }
        now_ts = time.time()
        to_upload: list[tuple[Path, str, str | None]] = []
        for dirpath, dirnames, filenames in os.walk(local_dir, followlinks=copy_links):
            dp = Path(dirpath)
            rel_d = dp.relative_to(local_dir).as_posix()
            # Prune excluded subdirectories early
            kept_dirs: list[str] = []
            for dname in dirnames:
                sub_rel = dname if rel_d == "." else f"{rel_d}/{dname}"
                if not _match_excludes(sub_rel + "/x", excludes):
                    kept_dirs.append(dname)
            dirnames[:] = kept_dirs
            for fname in filenames:
                fpath = dp / fname
                rel_f = fname if rel_d == "." else f"{rel_d}/{fname}"
                if _match_excludes(rel_f, excludes):
                    continue
                if fpath.is_symlink() and not copy_links:
                    continue
                try:
                    real_f = fpath.resolve() if fpath.is_symlink() else fpath
                    if not real_f.is_file():
                        continue
                    st = real_f.stat()
                except OSError:
                    continue
                if min_age_sec > 0 and (now_ts - st.st_mtime) < float(min_age_sec):
                    continue
                ex = existing_map.get(rel_f)
                if ex is not None:
                    ex_sz = int(ex["size"])
                    ex_mt = float(ex["mtime"])
                    if ex_sz == int(st.st_size) and (
                        ex_mt == 0.0 or st.st_mtime <= ex_mt + 2.0
                    ):
                        continue
                rem_target = f"{clean_root}/{rel_f}" if clean_root else rel_f
                to_upload.append((real_f, rem_target, str(ex["id"]) if ex else None))

        if not to_upload:
            return 0, []
        deadline = time.monotonic() + max(10.0, float(timeout_sec))
        uploaded = 0
        errors: list[str] = []

        def _one(triple: tuple[Path, str, str | None]) -> str | None:
            src, rem_rel, ex_id = triple
            rem = deadline - time.monotonic()
            if rem <= 1.0:
                return f"timeout uploading {rem_rel}"
            self.upload_file(
                src,
                rem_rel,
                skip_if_same_size=False,
                existing_file_id=ex_id,
                timeout_sec=rem,
            )
            return None

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(to_upload)))) as pool:
            futs = [pool.submit(_one, t) for t in to_upload]
            for fut in as_completed(futs):
                try:
                    err = fut.result()
                    if err:
                        errors.append(err)
                    else:
                        uploaded += 1
                except DriveQuotaError:
                    raise
                except Exception as exc:
                    errors.append(str(exc)[:180])
        return uploaded, errors


class LocalMountDriveBackend:
    """Cold/hot warehouse backend over official Colab native ``/content/drive/MyDrive/<folder>``.

    Never creates FUSE symlinks for models/caches: copies files cleanly between local
    NVMe SSD ``/content/`` and ``local_root`` with atomic ``.part`` -> ``os.replace``.
    """

    def __init__(self, local_root: Path) -> None:
        self._root = local_root

    def ensure_root_folder(self) -> str:
        self._root.mkdir(parents=True, exist_ok=True)
        return str(self._root)

    def _resolve_safe(self, rel_path: str) -> Path:
        clean = (rel_path or "").strip().replace("\\", "/").strip("/")
        root_res = self._root.resolve()
        if not clean:
            return root_res
        target = (root_res / clean).resolve()
        if not target.is_relative_to(root_res):
            raise ValueError(f"Path traversal blocked: {rel_path!r}")
        return target

    def file_size(self, rel_file: str) -> int | None:
        with contextlib.suppress(ValueError, OSError):
            p = self._resolve_safe(rel_file)
            if p.is_file():
                return int(p.stat().st_size)
        return None

    def list_files(
        self,
        rel_dir: str,
        *,
        recursive: bool = True,
        max_depth: int | None = None,
    ) -> list[tuple[int, str]]:
        try:
            base = self._resolve_safe(rel_dir)
        except ValueError:
            return []
        if not base.is_dir():
            return []
        out: list[tuple[int, str]] = []
        base_depth = len(base.parts)
        if not recursive:
            with contextlib.suppress(OSError):
                for child in base.iterdir():
                    if child.is_file():
                        out.append((int(child.stat().st_size), child.name))
            return out
        for dirpath, dirnames, filenames in os.walk(base):
            dp = Path(dirpath)
            cur_depth = len(dp.parts) - base_depth + 1
            if max_depth is not None and cur_depth >= max_depth:
                dirnames[:] = []
            for fname in filenames:
                fp = dp / fname
                with contextlib.suppress(OSError):
                    if fp.is_file():
                        rel = fp.relative_to(base).as_posix()
                        out.append((int(fp.stat().st_size), rel))
        return out

    @staticmethod
    def _stream_copy_atomic(
        src: Path,
        dst: Path,
        *,
        expected_size: int = 0,
        progress_cb: Callable[[int, int | None], None] | None = None,
    ) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.part")
        total = expected_size or int(src.stat().st_size)
        written = 0
        last_cb = 0.0
        try:
            with src.open("rb") as sf, part.open("wb") as df:
                while True:
                    buf = sf.read(DOWNLOAD_CHUNK_BYTES)
                    if not buf:
                        break
                    df.write(buf)
                    written += len(buf)
                    now_m = time.monotonic()
                    if progress_cb is not None and (now_m - last_cb) >= 0.3:
                        progress_cb(written, total or None)
                        last_cb = now_m
            if total > 0 and written != total:
                raise OSError(f"Incomplete stream copy for {dst.name}: {written}/{total} bytes")
            os.replace(part, dst)
            if progress_cb is not None:
                progress_cb(written, total or written)
            return dst
        except BaseException:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)
            raise

    def download_file(
        self,
        rel_file: str,
        dest_file: Path,
        *,
        expected_size: int = 0,
        min_free_gb: float | None = None,
        progress_cb: Callable[[int, int | None], None] | None = None,
        timeout_sec: float = 1800.0,
    ) -> Path:
        _ = timeout_sec
        src = self._resolve_safe(rel_file)
        if not src.is_file():
            raise FileNotFoundError(f"Remote Drive file not found: {rel_file}")
        sz = expected_size or int(src.stat().st_size)
        ok_space, free_gb = has_enough_disk_space(
            dest_file.parent, sz, min_free_gb=min_free_gb
        )
        if not ok_space:
            need_gb = (sz / (1024.0**3)) + _effective_min_free_gb(min_free_gb)
            raise OSError(
                f"Insufficient local SSD space ({free_gb:.1f}GB free < {need_gb:.1f}GB required)"
            )
        return self._stream_copy_atomic(src, dest_file, expected_size=sz, progress_cb=progress_cb)

    def upload_file(
        self,
        src_file: Path,
        rel_file: str,
        *,
        skip_if_same_size: bool = True,
        timeout_sec: float = 1800.0,
    ) -> bool:
        _ = timeout_sec
        real_src = src_file.resolve() if src_file.is_symlink() else src_file
        if not real_src.is_file():
            raise FileNotFoundError(f"Local upload source missing: {src_file}")
        dst = self._resolve_safe(rel_file)
        local_sz = int(real_src.stat().st_size)
        if skip_if_same_size and dst.is_file() and local_sz > 0:
            with contextlib.suppress(OSError):
                if int(dst.stat().st_size) == local_sz:
                    return False
        self._stream_copy_atomic(real_src, dst, expected_size=local_sz)
        return True

    def copy_remote_dir_to_local(
        self,
        rel_dir: str,
        local_dir: Path,
        *,
        excludes: Sequence[str] = (),
        timeout_sec: float = 300.0,
        max_workers: int = 4,
    ) -> tuple[int, list[str]]:
        _ = max_workers
        try:
            src_root = self._resolve_safe(rel_dir)
        except ValueError:
            return 0, []
        if not src_root.is_dir():
            return 0, []
        local_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(10.0, float(timeout_sec))
        copied = 0
        errors: list[str] = []
        for dirpath, dirnames, filenames in os.walk(src_root):
            dp = Path(dirpath)
            rel_d = dp.relative_to(src_root).as_posix()
            dirnames[:] = [
                d
                for d in dirnames
                if not _match_excludes((d if rel_d == "." else f"{rel_d}/{d}") + "/x", excludes)
            ]
            for fname in filenames:
                if time.monotonic() > deadline:
                    errors.append(f"timeout pulling {rel_dir}")
                    return copied, errors
                rel_f = fname if rel_d == "." else f"{rel_d}/{fname}"
                if _match_excludes(rel_f, excludes):
                    continue
                sf = dp / fname
                df = (local_dir / rel_f).resolve()
                if not df.is_relative_to(local_dir.resolve()):
                    continue
                try:
                    sst = sf.stat()
                    if df.is_file():
                        dst = df.stat()
                        if int(dst.st_size) == int(sst.st_size) and dst.st_mtime >= sst.st_mtime:
                            continue
                    self._stream_copy_atomic(sf, df, expected_size=int(sst.st_size))
                    copied += 1
                except OSError as exc:
                    errors.append(f"{rel_f}: {exc}")
        return copied, errors

    def copy_local_dir_to_remote(
        self,
        local_dir: Path,
        rel_dir: str,
        *,
        excludes: Sequence[str] = (),
        min_age_sec: int = 0,
        copy_links: bool = False,
        timeout_sec: float = 300.0,
        max_workers: int = 2,
    ) -> tuple[int, list[str]]:
        _ = max_workers
        if not local_dir.is_dir():
            return 0, []
        dst_root = self._resolve_safe(rel_dir)
        dst_root.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(10.0, float(timeout_sec))
        now_ts = time.time()
        copied = 0
        errors: list[str] = []
        for dirpath, dirnames, filenames in os.walk(local_dir, followlinks=copy_links):
            dp = Path(dirpath)
            rel_d = dp.relative_to(local_dir).as_posix()
            dirnames[:] = [
                d
                for d in dirnames
                if not _match_excludes((d if rel_d == "." else f"{rel_d}/{d}") + "/x", excludes)
            ]
            for fname in filenames:
                if time.monotonic() > deadline:
                    errors.append(f"timeout pushing {rel_dir}")
                    return copied, errors
                rel_f = fname if rel_d == "." else f"{rel_d}/{fname}"
                if _match_excludes(rel_f, excludes):
                    continue
                fp = dp / fname
                if fp.is_symlink() and not copy_links:
                    continue
                try:
                    real_f = fp.resolve() if fp.is_symlink() else fp
                    if not real_f.is_file():
                        continue
                    sst = real_f.stat()
                    if min_age_sec > 0 and (now_ts - sst.st_mtime) < float(min_age_sec):
                        continue
                    df = (dst_root / rel_f).resolve()
                    if not df.is_relative_to(dst_root.resolve()):
                        continue
                    if df.is_file():
                        dst = df.stat()
                        if (
                            int(dst.st_size) == int(sst.st_size)
                            and sst.st_mtime <= dst.st_mtime + 2.0
                        ):
                            continue
                    self._stream_copy_atomic(real_f, df, expected_size=int(sst.st_size))
                    copied += 1
                except OSError as exc:
                    errors.append(f"{rel_f}: {exc}")
        return copied, errors


def write_sync_config(
    cfg: dict[str, Any], *, config_path: Path = DEFAULT_SYNC_CONFIG_PATH
) -> Path:
    """Persist non-sensitive Drive sync configuration to local SSD."""
    env_override = os.environ.get("CMS_GDRIVE_SYNC_CONFIG", "").strip()
    target = (
        Path(env_override)
        if (env_override and config_path == DEFAULT_SYNC_CONFIG_PATH)
        else config_path
    )
    clean = {k: v for k, v in cfg.items() if k.lower() not in _FORBIDDEN_CONFIG_KEYS}
    mode = str(clean.get("mode") or "gdrive_api")
    if mode not in ACTIVE_SYNC_MODES:
        mode = "gdrive_api"
    clean["mode"] = mode
    clean["updated_at"] = utc_now_iso()
    _atomic_write_json(target, clean, mode=0o644)
    return target


def load_sync_config(
    *, config_path: Path = DEFAULT_SYNC_CONFIG_PATH
) -> dict[str, Any] | None:
    """Load active pure-Python Drive sync config (``gdrive_api`` or ``colab_native_sync``)."""
    env_override = os.environ.get("CMS_GDRIVE_SYNC_CONFIG", "").strip()
    target = (
        Path(env_override)
        if (env_override and config_path == DEFAULT_SYNC_CONFIG_PATH)
        else config_path
    )
    try:
        if not target.is_file():
            return None
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    mode = str(raw.get("mode") or "").strip()
    if mode == "gdrive_api":
        conf_path = Path(str(raw.get("conf_path") or DEFAULT_AUTH_CONF_PATH))
        try:
            if not conf_path.is_file():
                return None
        except OSError:
            return None
        return raw
    if mode == "colab_native_sync":
        local_root = str(raw.get("local_root") or "").strip()
        try:
            if not local_root or not Path(local_root).parent.exists():
                return None
        except OSError:
            return None
        return raw
    return None


def is_drive_sync_active(*, config_path: Path = DEFAULT_SYNC_CONFIG_PATH) -> bool:
    return load_sync_config(config_path=config_path) is not None


# Backward-compatible alias for existing template imports
is_rclone_sync_active = is_drive_sync_active


def remote_target(cfg: dict[str, Any], relpath: str = "") -> str:
    """Return a human-readable Drive target identifier for logging and cache keys."""
    base = str(
        cfg.get("remote_root")
        or cfg.get("local_root")
        or f"gdrive:{cfg.get('gdrive_folder') or 'ColabStudio'}"
    ).strip()
    rel = (relpath or "").strip().replace("\\", "/").strip("/")
    if not rel:
        return base
    if base.endswith(":"):
        return f"{base}{rel}"
    return f"{base.rstrip('/')}/{rel}"


def get_backend(cfg: dict[str, Any]) -> GoogleDriveAPIv3Backend | LocalMountDriveBackend:
    """Return a cached pure-Python Drive backend for ``cfg`` (zero rclone/subprocess)."""
    mode = str(cfg.get("mode") or "gdrive_api").strip()
    if mode == "colab_native_sync":
        local_root = str(cfg.get("local_root") or "").strip()
        if not local_root:
            raise RuntimeError("colab_native_sync config missing local_root")
        key = (mode, "", local_root, "")
        with _BACKEND_CACHE_LOCK:
            cached = _BACKEND_CACHE.get(key)
            if isinstance(cached, LocalMountDriveBackend):
                return cached
            backend: GoogleDriveAPIv3Backend | LocalMountDriveBackend = LocalMountDriveBackend(
                Path(local_root)
            )
            _BACKEND_CACHE[key] = backend
            return backend

    conf_path = Path(str(cfg.get("conf_path") or DEFAULT_AUTH_CONF_PATH))
    folder = str(cfg.get("gdrive_folder") or "ColabStudio").strip()
    base_fid = str(cfg.get("base_folder_id") or "").strip()
    mtime_tag = ""
    with contextlib.suppress(OSError):
        mtime_tag = str(conf_path.stat().st_mtime_ns)
    key = (mode, str(conf_path), f"{folder}:{base_fid}", mtime_tag)
    with _BACKEND_CACHE_LOCK:
        cached = _BACKEND_CACHE.get(key)
        if isinstance(cached, GoogleDriveAPIv3Backend):
            return cached
        raw_conf = conf_path.read_text(encoding="utf-8")
        creds = parse_gdrive_credentials(raw_conf)
        backend = GoogleDriveAPIv3Backend(
            creds,
            gdrive_folder=folder,
            base_folder_id=base_fid or None,
        )
        _BACKEND_CACHE[key] = backend
        return backend


def verify_and_init_backend(cfg: dict[str, Any]) -> str:
    """Verify credentials and resolve/create the root Drive folder; returns folder id/path."""
    backend = get_backend(cfg)
    return backend.ensure_root_folder()


def _effective_min_free_gb(min_free_gb: float | None) -> float:
    if min_free_gb is not None:
        return max(0.0, float(min_free_gb))
    raw = os.environ.get("CMS_MIN_FREE_SSD_GB", "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            return max(0.0, float(raw))
    return DEFAULT_MIN_FREE_SSD_GB


def has_enough_disk_space(
    target_dir: Path, required_bytes: int, *, min_free_gb: float | None = None
) -> tuple[bool, float]:
    """Return ``(ok, free_gb)`` checking local SSD free space >= required + headroom."""
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_bytes = shutil.disk_usage(str(probe)).free
    except OSError:
        return True, 0.0
    free_gb = round(free_bytes / (1024.0**3), 2)
    headroom_bytes = int(_effective_min_free_gb(min_free_gb) * (1024.0**3))
    return free_bytes >= max(0, int(required_bytes)) + headroom_bytes, free_gb


def list_remote_files(
    cfg: dict[str, Any],
    rel_dir: str,
    *,
    recursive: bool = True,
    max_depth: int | None = None,
    timeout_sec: float = 60.0,
) -> list[tuple[int, str]]:
    """Return ``[(size_bytes, rel_posix_path), ...]`` for files under ``rel_dir``."""
    _ = timeout_sec
    try:
        return get_backend(cfg).list_files(
            rel_dir, recursive=recursive, max_depth=max_depth
        )
    except Exception:
        return []


def remote_file_size(
    cfg: dict[str, Any], rel_file: str, *, timeout_sec: float = 30.0
) -> int | None:
    """Return byte size if exact remote file exists, otherwise ``None``."""
    _ = timeout_sec
    clean = (rel_file or "").strip().replace("\\", "/").strip("/")
    if not clean:
        return None
    try:
        return get_backend(cfg).file_size(clean)
    except Exception:
        return None


def _parse_comfy_models_relpath(rel_under_models: str) -> tuple[str, str, str, bool] | None:
    """Parse a path under ``models/`` into ``(subdir, filename, repo_folder, is_organized)``."""
    clean = rel_under_models.strip().replace("\\", "/").strip("/")
    if not clean or "/" not in clean:
        return None
    is_organized = False
    rest = clean
    if clean.startswith("comfyui/"):
        is_organized = True
        rest = clean[len("comfyui/") :]
    elif clean.startswith(("llm/", "tts/", "hf/")):
        return None

    matched_sub: str | None = None
    tail = ""
    for sub in sorted(ALLOWED_COMFY_SUBDIRS, key=len, reverse=True):
        prefix = sub + "/"
        if rest.startswith(prefix):
            matched_sub = sub
            tail = rest[len(prefix) :]
            break
    if matched_sub is None or not tail:
        return None
    parts = [p for p in tail.split("/") if p]
    if not parts:
        return None
    filename = parts[-1]
    if filename.startswith(".") or filename.endswith((".part", ".tmp")):
        return None
    repo_folder = "/".join(parts[:-1])
    return matched_sub, filename, repo_folder, is_organized


def invalidate_comfy_models_cache() -> None:
    with _COMFY_MODELS_CACHE_LOCK:
        _COMFY_MODELS_CACHE.clear()


def list_comfy_drive_models(
    cfg: dict[str, Any],
    *,
    ttl_sec: float = 60.0,
    force_refresh: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """List ComfyUI models available in Google Drive cold warehouse (organized + legacy)."""
    cache_key = remote_target(cfg, "models")
    now = time.monotonic()
    if not force_refresh:
        with _COMFY_MODELS_CACHE_LOCK:
            cached = _COMFY_MODELS_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < ttl_sec:
                return {k: [dict(item) for item in v] for k, v in cached[1].items()}

    raw_files = list_remote_files(cfg, "models", recursive=True, max_depth=6, timeout_sec=60.0)
    by_subdir: dict[str, dict[str, dict[str, Any]]] = {sub: {} for sub in ALLOWED_COMFY_SUBDIRS}
    for sz, rel in raw_files:
        parsed = _parse_comfy_models_relpath(rel)
        if parsed is None:
            continue
        sub, fn, repo_folder, is_org = parsed
        low = fn.lower()
        existing = by_subdir[sub].get(low)
        entry = {
            "filename": fn,
            "size_bytes": sz,
            "gdrive_relpath": f"models/{rel}",
            "repo_folder": repo_folder,
            "_organized": is_org,
        }
        if existing is None or (is_org and not existing.get("_organized")):
            by_subdir[sub][low] = entry

    result: dict[str, list[dict[str, Any]]] = {}
    for sub in ALLOWED_COMFY_SUBDIRS:
        items = [
            {k: v for k, v in e.items() if k != "_organized"}
            for e in sorted(by_subdir[sub].values(), key=lambda x: str(x["filename"]).lower())
        ]
        result[sub] = items

    with _COMFY_MODELS_CACHE_LOCK:
        _COMFY_MODELS_CACHE[cache_key] = (now, result)
    return {k: [dict(item) for item in v] for k, v in result.items()}


def find_comfy_model_on_drive(
    cfg: dict[str, Any],
    subdir: str,
    filename: str,
    *,
    repo_id: str | None = None,
) -> tuple[str, int] | None:
    """Locate a ComfyUI model in Google Drive cold warehouse (organized first, then legacy)."""
    if repo_id and repo_id.strip():
        cand = build_comfy_model_relpath(subdir, filename, repo_id=repo_id)
        sz = remote_file_size(cfg, cand)
        if sz is not None and sz > 0:
            return cand, sz
    catalog = list_comfy_drive_models(cfg, ttl_sec=60.0)
    low = Path(filename).name.lower()
    for item in catalog.get(subdir, []):
        if str(item.get("filename") or "").lower() == low:
            rel = str(item.get("gdrive_relpath") or "")
            if rel:
                return rel, int(item.get("size_bytes") or 0)
    return None


def download_remote_file_atomic(
    cfg: dict[str, Any],
    remote_relpath: str,
    dest_file: Path,
    *,
    expected_size: int = 0,
    min_free_gb: float | None = None,
    progress_cb: Callable[[int, int | None], None] | None = None,
    timeout_sec: float = 1800.0,
) -> Path:
    """Download a single remote file atomically to ``dest_file`` via pure-Python transport."""
    return get_backend(cfg).download_file(
        remote_relpath,
        dest_file,
        expected_size=expected_size,
        min_free_gb=min_free_gb,
        progress_cb=progress_cb,
        timeout_sec=timeout_sec,
    )


def stage_comfy_model_from_drive(
    cfg: dict[str, Any],
    subdir: str,
    filename: str,
    dest_file: Path,
    *,
    gdrive_relpath: str | None = None,
    expected_size: int = 0,
    min_free_gb: float | None = None,
    progress_cb: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Pull a ComfyUI model from Google Drive cold warehouse onto Colab local NVMe SSD."""
    rel = gdrive_relpath
    sz = expected_size
    if not rel:
        found = find_comfy_model_on_drive(cfg, subdir, filename)
        if found is None:
            raise FileNotFoundError(
                f"Model '{subdir}/{filename}' not found in Google Drive warehouse"
            )
        rel, sz = found
    if dest_file.is_file() and (sz <= 0 or int(dest_file.stat().st_size) == sz):
        if progress_cb is not None:
            cur = int(dest_file.stat().st_size)
            progress_cb(cur, sz or cur)
        return dest_file
    return download_remote_file_atomic(
        cfg,
        rel,
        dest_file,
        expected_size=sz,
        min_free_gb=min_free_gb,
        progress_cb=progress_cb,
    )


def find_and_stage_gguf_from_drive(
    cfg: dict[str, Any],
    repo_id: str,
    filename: str,
    local_dest: Path,
    *,
    min_free_gb: float | None = None,
) -> Path | None:
    """Locate an LLM GGUF asset in Google Drive (organized + legacy) and pull to local SSD."""
    owner, repo = sanitize_repo_parts(repo_id)
    basename = Path(filename).name
    organized = build_llm_gguf_relpath(repo_id, filename)
    candidates = [
        organized,
        f"models/llm/gguf/{owner}/{repo}/{basename}",
        f"hf_cache/gguf/{basename}",
        f"LLM/{owner}/{repo}/{basename}",
        f"LLM/{basename}",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        sz = remote_file_size(cfg, cand)
        if sz is None or sz <= 1_000_000:
            continue
        if local_dest.is_file() and int(local_dest.stat().st_size) == sz:
            return local_dest
        t0 = time.monotonic()
        try:
            staged = download_remote_file_atomic(
                cfg, cand, local_dest, expected_size=sz, min_free_gb=min_free_gb
            )
            dt = max(time.monotonic() - t0, 0.01)
            print(
                f"[gdrive_sync] pulled GGUF from Drive ({cand}) -> {staged} "
                f"({sz / 1e9:.2f}GB in {dt:.1f}s, {sz / 1e6 / dt:.0f}MB/s)",
                flush=True,
            )
            return staged
        except Exception as exc:
            print(f"[gdrive_sync] warning: Drive GGUF pull failed ({cand}): {exc}", flush=True)
            return None
    return None


def pull_hf_repo_from_drive(
    cfg: dict[str, Any],
    repo_id: str,
    *,
    category: str,
    local_dir: Path,
    required_marker: str | None = None,
    min_free_gb: float | None = None,
) -> Path | None:
    """Pull an organized HF repo folder (Transformers/VLM/TTS) from Drive onto local SSD."""
    remote_rel = build_hf_repo_relpath(repo_id, category=category)
    files = list_remote_files(cfg, remote_rel, recursive=True, max_depth=4, timeout_sec=60.0)
    if not files:
        return None
    if required_marker and not any(
        rel == required_marker or rel.endswith("/" + required_marker) for _sz, rel in files
    ):
        return None
    total_bytes = sum(sz for sz, _ in files)
    ok_space, free_gb = has_enough_disk_space(local_dir, total_bytes, min_free_gb=min_free_gb)
    if not ok_space:
        print(
            f"[gdrive_sync] skip pulling {remote_rel}: free={free_gb:.1f}GB insufficient",
            flush=True,
        )
        return None
    local_dir.mkdir(parents=True, exist_ok=True)
    _cnt, errs = get_backend(cfg).copy_remote_dir_to_local(
        remote_rel, local_dir, timeout_sec=1800.0, max_workers=4
    )
    if errs:
        print(
            f"[gdrive_sync] warning: pull {remote_rel} failed: {' | '.join(errs[-2:])}",
            flush=True,
        )
        return None
    return local_dir


def locate_hf_snapshot_dir(repo_id: str, *, cache_dir: str | None = None) -> Path | None:
    """Find the local HuggingFace Hub snapshot directory for ``repo_id`` without network calls."""
    with contextlib.suppress(Exception):
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        snap = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir or os.environ.get("HF_HOME") or None,
            local_files_only=True,
        )
        if snap and Path(snap).is_dir():
            return Path(snap)
    hub_base = Path(cache_dir or os.environ.get("HF_HOME") or "/content/hf_cache")
    if (hub_base / "hub").is_dir():
        hub_base = hub_base / "hub"
    slug = "models--" + repo_id.strip().replace("/", "--")
    snaps_root = hub_base / slug / "snapshots"
    if not snaps_root.is_dir():
        return None
    cands = [p for p in snaps_root.iterdir() if p.is_dir()]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _backup_queue_dir(queue_dir: Path | None = None) -> Path:
    if queue_dir is not None:
        return queue_dir
    override = os.environ.get("CMS_GDRIVE_BACKUP_QUEUE_DIR", "").strip()
    return Path(override) if override else DEFAULT_BACKUP_QUEUE_DIR


def enqueue_model_backup(
    *,
    local_path: Path,
    remote_relpath: str,
    kind: str = "file",
    repo_id: str | None = None,
    category: str = "model",
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    queue_dir: Path | None = None,
) -> str | None:
    """Enqueue an automatic non-blocking Google Drive backup task (deduped by remote_relpath)."""
    cfg = load_sync_config(config_path=config_path)
    if cfg is None:
        return None
    if not bool(cfg.get("auto_backup_hf_models", True)):
        return None
    sync_dirs = set(cfg.get("sync_dirs") or [])
    if sync_dirs and not (sync_dirs & {"models", "hf_cache"}):
        return None
    if kind == "file" and not local_path.is_file():
        return None
    if kind == "dir" and not local_path.is_dir():
        return None

    clean_rel = remote_relpath.strip().replace("\\", "/").strip("/")
    task_id = f"bk_{hashlib.sha256(clean_rel.encode('utf-8')).hexdigest()[:12]}"
    qdir = _backup_queue_dir(queue_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    task_file = qdir / f"{task_id}.json"
    resolved_local = str(local_path.resolve()) if local_path.exists() else str(local_path)
    payload = {
        "task_id": task_id,
        "kind": "dir" if kind == "dir" else "file",
        "local_path": resolved_local,
        "remote_relpath": clean_rel,
        "repo_id": (repo_id or "").strip() or None,
        "category": category,
        "enqueued_at": utc_now_iso(),
        "attempts": 0,
        "next_retry_at": 0.0,
    }
    _atomic_write_json(task_file, payload, mode=0o644)
    print(f"[gdrive_sync] queued auto-backup ({category}) -> {clean_rel}", flush=True)
    return task_id


def enqueue_comfy_model_backup(
    local_file: Path,
    subdir: str,
    filename: str,
    *,
    repo_id: str | None = None,
    source_url: str | None = None,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    queue_dir: Path | None = None,
) -> str | None:
    rel = build_comfy_model_relpath(subdir, filename, repo_id=repo_id, source_url=source_url)
    return enqueue_model_backup(
        local_path=local_file,
        remote_relpath=rel,
        kind="file",
        repo_id=repo_id,
        category=f"comfyui/{subdir}",
        config_path=config_path,
        queue_dir=queue_dir,
    )


def enqueue_llm_gguf_backup(
    local_file: Path,
    repo_id: str,
    filename: str,
    *,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    queue_dir: Path | None = None,
) -> str | None:
    rel = build_llm_gguf_relpath(repo_id, filename)
    return enqueue_model_backup(
        local_path=local_file,
        remote_relpath=rel,
        kind="file",
        repo_id=repo_id,
        category="llm_gguf",
        config_path=config_path,
        queue_dir=queue_dir,
    )


def enqueue_hf_repo_backup(
    repo_id: str,
    *,
    category: str = "hf",
    local_dir: Path | None = None,
    cache_dir: str | None = None,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    queue_dir: Path | None = None,
) -> str | None:
    src_dir = (
        local_dir
        if (local_dir is not None and local_dir.is_dir())
        else locate_hf_snapshot_dir(repo_id, cache_dir=cache_dir)
    )
    if src_dir is None or not src_dir.is_dir():
        return None
    rel = build_hf_repo_relpath(repo_id, category=category)
    return enqueue_model_backup(
        local_path=src_dir,
        remote_relpath=rel,
        kind="dir",
        repo_id=repo_id,
        category=category,
        config_path=config_path,
        queue_dir=queue_dir,
    )


def process_backup_task(
    cfg: dict[str, Any],
    task_file: Path,
    *,
    timeout_sec: float = 1800.0,
) -> dict[str, Any]:
    """Execute one queued model auto-backup item via pure-Python Drive backend."""
    with _claim_backup_task_lock(task_file) as claimed:
        if not claimed:
            return {"status": "in_progress", "task_id": task_file.stem}
        if not task_file.is_file():
            return {"status": "already_processed", "task_id": task_file.stem}
        return _process_backup_task_claimed(cfg, task_file, timeout_sec=timeout_sec)


def _process_backup_task_claimed(
    cfg: dict[str, Any],
    task_file: Path,
    *,
    timeout_sec: float = 1800.0,
) -> dict[str, Any]:
    try:
        item = json.loads(task_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        task_file.unlink(missing_ok=True)
        return {"status": "dropped_invalid"}
    if not isinstance(item, dict):
        task_file.unlink(missing_ok=True)
        return {"status": "dropped_invalid"}

    now_ts = time.time()
    next_retry = float(item.get("next_retry_at") or 0.0)
    if next_retry > now_ts:
        return {"status": "deferred", "task_id": item.get("task_id")}

    local_path = Path(str(item.get("local_path") or ""))
    remote_rel = str(item.get("remote_relpath") or "").strip()
    kind = str(item.get("kind") or "file")
    task_id = str(item.get("task_id") or task_file.stem)
    if not remote_rel or not local_path.exists():
        task_file.unlink(missing_ok=True)
        return {"status": "dropped_missing", "task_id": task_id, "remote_relpath": remote_rel}

    backend = get_backend(cfg)
    t0 = time.monotonic()
    err_txt = ""
    quota_hit = False
    try:
        if kind == "file" and local_path.is_file():
            local_sz = int(local_path.stat().st_size)
            uploaded = backend.upload_file(
                local_path,
                remote_rel,
                skip_if_same_size=True,
                timeout_sec=timeout_sec,
            )
            if not uploaded:
                task_file.unlink(missing_ok=True)
                invalidate_comfy_models_cache()
                return {
                    "status": "skipped_exists",
                    "task_id": task_id,
                    "remote_relpath": remote_rel,
                    "size_bytes": local_sz,
                }
        else:
            _cnt, errs = backend.copy_local_dir_to_remote(
                local_path,
                remote_rel,
                excludes=("*.tmp", "*.part", ".git/**"),
                copy_links=True,
                timeout_sec=timeout_sec,
                max_workers=2,
            )
            if errs:
                err_txt = " | ".join(errs[-2:])[:300]
    except DriveQuotaError as exc:
        quota_hit = True
        err_txt = str(exc)[:300]
    except Exception as exc:
        err_txt = str(exc)[:300]
        quota_hit = _is_quota_error(err_txt)

    if not err_txt:
        task_file.unlink(missing_ok=True)
        invalidate_comfy_models_cache()
        dt = round(time.monotonic() - t0, 1)
        print(f"[gdrive_sync] backed up -> {remote_rel} ({dt}s)", flush=True)
        return {
            "status": "completed",
            "task_id": task_id,
            "remote_relpath": remote_rel,
            "elapsed_sec": dt,
            "finished_at": utc_now_iso(),
        }

    attempts = int(item.get("attempts") or 0) + 1
    if quota_hit:
        item["attempts"] = attempts
        item["last_error"] = err_txt
        item["next_retry_at"] = now_ts + 3600.0
        _atomic_write_json(task_file, item)
        return {
            "status": "quota_paused",
            "task_id": task_id,
            "remote_relpath": remote_rel,
            "error": err_txt,
        }
    if attempts >= 5:
        task_file.unlink(missing_ok=True)
        return {
            "status": "failed",
            "task_id": task_id,
            "remote_relpath": remote_rel,
            "error": err_txt,
        }
    backoff = min(600.0, 30.0 * (2 ** (attempts - 1)))
    item["attempts"] = attempts
    item["last_error"] = err_txt
    item["next_retry_at"] = now_ts + backoff
    _atomic_write_json(task_file, item)
    return {
        "status": "retry_scheduled",
        "task_id": task_id,
        "remote_relpath": remote_rel,
        "attempts": attempts,
        "error": err_txt,
    }


def _safe_extract_tar_gz(archive_path: Path, target_dir: Path) -> int:
    """Safely extract tar.gz into ``target_dir``, blocking path traversal and unsafe links."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_real = target_dir.resolve()
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            raw_name = member.name.replace("\\", "/")
            if raw_name.startswith("/") or ".." in Path(raw_name).parts:
                continue
            dest = (target_real / raw_name).resolve()
            if not dest.is_relative_to(target_real):
                continue
            if member.issym() or member.islnk():
                link_target = (dest.parent / member.linkname).resolve()
                if not link_target.is_relative_to(target_real):
                    continue
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                with src_f, dest.open("wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
                with contextlib.suppress(OSError):
                    os.chmod(dest, member.mode & 0o777)
                extracted += 1
    return extracted


def _custom_nodes_signature(custom_nodes_dir: Path) -> str:
    """Compute a recursive signature over ``(rel_path, st_size, st_mtime_ns)`` in custom_nodes."""
    if not custom_nodes_dir.is_dir():
        return ""
    records: list[str] = []
    for top in sorted(custom_nodes_dir.iterdir(), key=lambda x: x.name.lower()):
        if (
            top.name.startswith((".", "__"))
            or top.name == "cms_studio_bridge.py"
            or top.name == "cms_studio_bridge"
        ):
            continue
        if top.is_file():
            if top.name.endswith((".pyc", ".pyo")):
                continue
            with contextlib.suppress(OSError):
                st = top.stat()
                records.append(f"{top.name}:{int(st.st_size)}:{int(st.st_mtime_ns)}")
            continue
        if not top.is_dir():
            continue
        found_in_dir = False
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _CUSTOM_NODES_SKIP_DIRS
            )
            dp = Path(dirpath)
            for fname in sorted(filenames):
                if fname.endswith((".pyc", ".pyo")):
                    continue
                fpath = dp / fname
                if fpath.is_symlink() and not fpath.exists():
                    continue
                with contextlib.suppress(OSError):
                    st = fpath.stat()
                    rel = fpath.relative_to(custom_nodes_dir).as_posix()
                    records.append(f"{rel}:{int(st.st_size)}:{int(st.st_mtime_ns)}")
                    found_in_dir = True
        if not found_in_dir:
            with contextlib.suppress(OSError):
                st = top.stat()
                records.append(f"{top.name}/:0:{int(st.st_mtime_ns)}")
    if not records:
        return ""
    hasher = hashlib.sha256()
    for rec in records:
        hasher.update(rec.encode("utf-8"))
        hasher.update(b"|")
    return hasher.hexdigest()[:16]


def snapshot_and_upload_custom_nodes(
    cfg: dict[str, Any],
    custom_nodes_dir: Path,
    *,
    last_signature: str = "",
    timeout_sec: float = 180.0,
) -> tuple[bool, str]:
    """Pack ``custom_nodes`` into a single ``snapshots/custom_nodes.tar.gz`` when changed."""
    sig = _custom_nodes_signature(custom_nodes_dir)
    if not sig or sig == last_signature:
        return False, sig
    with tempfile.TemporaryDirectory(prefix="cms_nodes_snap_") as td:
        archive = Path(td) / "custom_nodes.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=3) as tf:
            for child in sorted(custom_nodes_dir.iterdir(), key=lambda p: p.name.lower()):
                if (
                    child.name.startswith((".", "__"))
                    or child.name == "cms_studio_bridge.py"
                    or child.name == "cms_studio_bridge"
                ):
                    continue

                def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                    parts = Path(ti.name.replace("\\", "/")).parts
                    if any(p in {".git", "__pycache__", ".venv", "node_modules"} for p in parts):
                        return None
                    if ti.name.endswith((".pyc", ".pyo")):
                        return None
                    return ti

                tf.add(child, arcname=child.name, filter=_filter)
        try:
            get_backend(cfg).upload_file(
                archive,
                "snapshots/custom_nodes.tar.gz",
                skip_if_same_size=False,
                timeout_sec=timeout_sec,
            )
            return True, sig
        except Exception:
            return False, last_signature


def pull_startup_state(
    cfg: dict[str, Any],
    *,
    content_root: Path = Path("/content"),
    comfy_dir: Path | None = None,
) -> dict[str, Any]:
    """Pull lightweight configs/workspace/state & custom_nodes snapshot on VM boot/respawn."""
    sync_dirs = set(cfg.get("sync_dirs") or [])
    comfy_path = comfy_dir or Path(str(cfg.get("comfy_dir") or "/content/ComfyUI"))
    pulled: list[str] = []
    warnings: list[str] = []
    backend = get_backend(cfg)

    pairs: list[tuple[str, str, Path, tuple[str, ...]]] = []
    if not sync_dirs or "comfy_user" in sync_dirs:
        pairs.append(("comfy_user", "comfy_user", comfy_path / "user", ()))
    if not sync_dirs or "workspace" in sync_dirs:
        pairs.append(("workspace", "workspace", content_root / "workspace", ()))
    pairs.append(("state", "state", content_root / "cms_state", ("gdrive_backup_queue/**",)))
    pairs.append(("training_custom", "training/custom", content_root / "training" / "custom", ()))

    for label, rem_rel, loc_dir, excludes in pairs:
        loc_dir.mkdir(parents=True, exist_ok=True)
        try:
            cnt, errs = backend.copy_remote_dir_to_local(
                rem_rel, loc_dir, excludes=excludes, timeout_sec=120.0, max_workers=4
            )
            if errs:
                warnings.append(f"{label}: {' | '.join(errs[-2:])[:120]}")
            elif cnt > 0:
                pulled.append(label)
        except Exception as exc:
            warnings.append(f"{label}: {str(exc)[:120]}")

    (content_root / "outputs").mkdir(parents=True, exist_ok=True)
    (content_root / "training" / "voice_finetune").mkdir(parents=True, exist_ok=True)

    if not sync_dirs or "custom_nodes" in sync_dirs:
        nodes_dir = comfy_path / "custom_nodes"
        nodes_dir.mkdir(parents=True, exist_ok=True)
        snap_sz = remote_file_size(cfg, "snapshots/custom_nodes.tar.gz")
        if snap_sz is not None and snap_sz > 0:
            with tempfile.TemporaryDirectory(prefix="cms_nodes_pull_") as td:
                arc = Path(td) / "custom_nodes.tar.gz"
                try:
                    download_remote_file_atomic(
                        cfg,
                        "snapshots/custom_nodes.tar.gz",
                        arc,
                        expected_size=snap_sz,
                        min_free_gb=2.0,
                    )
                    _safe_extract_tar_gz(arc, nodes_dir)
                    pulled.append("custom_nodes_snapshot")
                except Exception as exc:
                    warnings.append(f"custom_nodes_snapshot: {exc}")
        else:
            try:
                cnt, errs = backend.copy_remote_dir_to_local(
                    "custom_nodes",
                    nodes_dir,
                    excludes=(
                        ".git/**",
                        "__pycache__/**",
                        "cms_studio_bridge.py",
                        "cms_studio_bridge/**",
                    ),
                    timeout_sec=180.0,
                    max_workers=4,
                )
                if errs:
                    warnings.append(f"custom_nodes_legacy: {' | '.join(errs[-2:])[:120]}")
                elif cnt > 0:
                    pulled.append("custom_nodes_legacy")
            except Exception as exc:
                warnings.append(f"custom_nodes_legacy: {str(exc)[:120]}")

    return {"pulled": pulled, "warnings": warnings}


def push_hot_dirs(
    cfg: dict[str, Any],
    *,
    content_root: Path = Path("/content"),
    comfy_dir: Path | None = None,
    include_custom_nodes_snapshot: bool = False,
    last_nodes_sig: str = "",
    min_age_sec: int = 2,
    timeout_sec: float = 90.0,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    """Incrementally push outputs, comfy_user, workspace, training & state to Google Drive."""
    t_start = time.monotonic()
    eff_timeout = max(5.0, float(timeout_sec))
    try:
        with gdrive_sync_lock(lock_path, timeout_sec=eff_timeout):
            rem_after_lock = max(3.0, eff_timeout - (time.monotonic() - t_start))
            return _push_hot_dirs_locked(
                cfg,
                content_root=content_root,
                comfy_dir=comfy_dir,
                include_custom_nodes_snapshot=include_custom_nodes_snapshot,
                last_nodes_sig=last_nodes_sig,
                min_age_sec=min_age_sec,
                timeout_sec=rem_after_lock,
            )
    except TimeoutError as exc:
        return {
            "synced_dirs": [],
            "errors": [str(exc)[:120]],
            "nodes_signature": last_nodes_sig,
            "synced_at": utc_now_iso(),
        }


def _push_hot_dirs_locked(
    cfg: dict[str, Any],
    *,
    content_root: Path = Path("/content"),
    comfy_dir: Path | None = None,
    include_custom_nodes_snapshot: bool = False,
    last_nodes_sig: str = "",
    min_age_sec: int = 2,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    sync_dirs = set(cfg.get("sync_dirs") or [])
    comfy_path = comfy_dir or Path(str(cfg.get("comfy_dir") or "/content/ComfyUI"))
    synced: list[str] = []
    errors: list[str] = []
    backend = get_backend(cfg)
    base_excludes = ("*.tmp", "*.part", ".tmp_*", "__pycache__/**", "*.pyc")

    push_specs: list[tuple[str, Path, str, tuple[str, ...], int]] = []
    if not sync_dirs or "outputs" in sync_dirs:
        push_specs.append(
            ("outputs", content_root / "outputs", "outputs", base_excludes, min_age_sec)
        )
        push_specs.append(
            ("comfy_output", comfy_path / "output", "outputs", base_excludes, min_age_sec)
        )
        push_specs.append(
            (
                "voice_extracts",
                content_root / "voice_extracts",
                "outputs/voice_extracts",
                base_excludes,
                min_age_sec,
            )
        )
    if not sync_dirs or "comfy_user" in sync_dirs:
        push_specs.append(("comfy_user", comfy_path / "user", "comfy_user", base_excludes, 0))
    if not sync_dirs or "workspace" in sync_dirs:
        push_specs.append(("workspace", content_root / "workspace", "workspace", base_excludes, 0))
    push_specs.append(("training", content_root / "training", "training", base_excludes, 0))
    push_specs.append(
        (
            "state",
            content_root / "cms_state",
            "state",
            (*base_excludes, "gdrive_backup_queue/**"),
            0,
        )
    )

    seen_src: set[Path] = set()
    deadline = time.monotonic() + max(5.0, float(timeout_sec))
    for label, local_dir, rem_rel, excl, age_s in push_specs:
        if not local_dir.is_dir():
            continue
        try:
            real_src = local_dir.resolve()
            if real_src in seen_src or not any(local_dir.iterdir()):
                continue
            seen_src.add(real_src)
        except OSError:
            continue
        rem_time = deadline - time.monotonic()
        if rem_time <= 2.0:
            break
        try:
            _cnt, errs = backend.copy_local_dir_to_remote(
                local_dir,
                rem_rel,
                excludes=excl,
                min_age_sec=age_s,
                copy_links=False,
                timeout_sec=min(rem_time, 60.0),
                max_workers=2,
            )
            if errs:
                errors.append(f"{label}: {' | '.join(errs[-2:])[:120]}")
            else:
                synced.append(label)
        except Exception as exc:
            errors.append(f"{label}: {str(exc)[:120]}")

    new_nodes_sig = last_nodes_sig
    if include_custom_nodes_snapshot and (not sync_dirs or "custom_nodes" in sync_dirs):
        rem_time = deadline - time.monotonic()
        if rem_time > 8.0 and (comfy_path / "custom_nodes").is_dir():
            ok_snap, new_nodes_sig = snapshot_and_upload_custom_nodes(
                cfg,
                comfy_path / "custom_nodes",
                last_signature=last_nodes_sig,
                timeout_sec=min(rem_time, 90.0),
            )
            if ok_snap:
                synced.append("custom_nodes_snapshot")

    return {
        "synced_dirs": synced,
        "errors": errors,
        "nodes_signature": new_nodes_sig,
        "synced_at": utc_now_iso(),
    }


def sync_training_job_dir(
    job_dir: Path,
    *,
    voice_id: str,
    job_id: str,
    publish_dir: Path | None = None,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    timeout_sec: float = 120.0,
    lock_path: Path | None = None,
) -> bool:
    """Immediately push a voice fine-tuning job's checkpoints/status/adapter to Drive."""
    cfg = load_sync_config(config_path=config_path)
    if cfg is None or not job_dir.is_dir():
        return False
    t_start = time.monotonic()
    eff_timeout = max(5.0, float(timeout_sec))
    try:
        with gdrive_sync_lock(lock_path, timeout_sec=eff_timeout):
            rem = max(5.0, eff_timeout - (time.monotonic() - t_start))
            backend = get_backend(cfg)
            rem_rel = build_voice_finetune_relpath(voice_id, job_id)
            try:
                _cnt, errs = backend.copy_local_dir_to_remote(
                    job_dir,
                    rem_rel,
                    excludes=("*.tmp", "*.part"),
                    timeout_sec=rem,
                    max_workers=2,
                )
                ok = not errs
            except Exception:
                ok = False
            if publish_dir is not None and publish_dir.is_dir():
                pub_rel = f"workspace/voice_loras/{sanitize_segment(voice_id, fallback='voice')}"
                try:
                    _cnt2, errs2 = backend.copy_local_dir_to_remote(
                        publish_dir,
                        pub_rel,
                        excludes=("*.tmp", "*.part"),
                        timeout_sec=min(60.0, max(5.0, eff_timeout - (time.monotonic() - t_start))),
                        max_workers=2,
                    )
                    ok = ok and not errs2
                except Exception:
                    ok = False
            return ok
    except TimeoutError:
        return False


def flush_drive_sync(
    cfg: dict[str, Any],
    *,
    content_root: Path = Path("/content"),
    comfy_dir: Path | None = None,
    include_models: bool = False,
    timeout_sec: float = 25.0,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    status_path: Path = DEFAULT_SYNC_STATUS_PATH,
    queue_dir: Path | None = None,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    """Run a cross-process locked Drive flush across hot dirs and optional queued model backups."""
    t0 = time.monotonic()
    eff_timeout = max(5.0, float(timeout_sec))
    res = push_hot_dirs(
        cfg,
        content_root=content_root,
        comfy_dir=comfy_dir,
        include_custom_nodes_snapshot=True,
        min_age_sec=0,
        timeout_sec=eff_timeout,
        lock_path=lock_path,
    )
    completed_now = 0
    qdir = _backup_queue_dir(queue_dir)
    if include_models and qdir.is_dir():
        for task_file in sorted(qdir.glob("bk_*.json")):
            rem = eff_timeout - (time.monotonic() - t0)
            if rem <= 3.0:
                break
            bres = process_backup_task(cfg, task_file, timeout_sec=rem)
            if bres.get("status") in {"completed", "skipped_exists"}:
                completed_now += 1
    pending = len(list(qdir.glob("bk_*.json"))) if qdir.is_dir() else 0
    st = read_sync_status(
        config_path=config_path,
        status_path=status_path,
        queue_dir=queue_dir,
    )
    return {
        "mode": str(cfg.get("mode") or "gdrive_api"),
        "synced": not bool(res.get("errors")),
        "gdrive_folder": cfg.get("gdrive_folder"),
        "synced_dirs": list(res.get("synced_dirs") or []),
        "errors": list(res.get("errors") or []),
        "pending_model_backups": pending,
        "completed_model_backups": int(st.get("completed_model_backups") or 0) + completed_now,
        "synced_at": res.get("synced_at") or utc_now_iso(),
    }


def pull_training_job_dir(
    job_dir: Path,
    *,
    voice_id: str,
    job_id: str,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    timeout_sec: float = 120.0,
) -> bool:
    """Pull previously persisted checkpoints for a fine-tuning job from Drive (resume support)."""
    cfg = load_sync_config(config_path=config_path)
    if cfg is None:
        return False
    rem_rel = build_voice_finetune_relpath(voice_id, job_id)
    files = list_remote_files(cfg, rem_rel, recursive=True, max_depth=4, timeout_sec=30.0)
    if not files:
        return False
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        _cnt, errs = get_backend(cfg).copy_remote_dir_to_local(
            rem_rel, job_dir, timeout_sec=timeout_sec, max_workers=4
        )
        return not errs
    except Exception:
        return False


def read_sync_status(
    *,
    config_path: Path = DEFAULT_SYNC_CONFIG_PATH,
    status_path: Path = DEFAULT_SYNC_STATUS_PATH,
    queue_dir: Path | None = None,
) -> dict[str, Any]:
    """Return read-only status summary of pure-Python Drive sync & HF model backup queue."""
    cfg = load_sync_config(config_path=config_path)
    qdir = _backup_queue_dir(queue_dir)
    pending = len(list(qdir.glob("bk_*.json"))) if qdir.is_dir() else 0
    status_data: dict[str, Any] = {}
    if status_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            parsed = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                status_data = parsed
    if cfg is None:
        has_native = Path("/content/drive/MyDrive").is_dir()
        return {
            "mode": "colab_native" if has_native else "disabled",
            "active": has_native,
            "gdrive_folder": None,
            "remote_root": None,
            "pending_model_backups": 0,
            "completed_model_backups": 0,
            "last_sync_at": None,
            "daemon_pid": None,
            "daemon_alive": False,
        }
    pid = status_data.get("daemon_pid")
    alive = False
    if isinstance(pid, int) and pid > 1:
        with contextlib.suppress(OSError):
            os.kill(pid, 0)
            alive = True
    return {
        "mode": str(cfg.get("mode") or "gdrive_api"),
        "active": True,
        "gdrive_folder": cfg.get("gdrive_folder"),
        "remote_root": cfg.get("remote_root") or cfg.get("local_root"),
        "sync_dirs": cfg.get("sync_dirs") or [],
        "auto_backup_hf_models": bool(cfg.get("auto_backup_hf_models", True)),
        "pending_model_backups": pending,
        "completed_model_backups": int(status_data.get("completed_model_backups") or 0),
        "recent_backups": list(status_data.get("recent_backups") or [])[-10:],
        "last_sync_at": status_data.get("last_sync_at"),
        "last_synced_dirs": list(status_data.get("last_synced_dirs") or []),
        "last_error": status_data.get("last_error"),
        "daemon_pid": pid if alive else None,
        "daemon_alive": alive,
    }


def write_sync_status(
    payload: dict[str, Any], *, status_path: Path = DEFAULT_SYNC_STATUS_PATH
) -> None:
    _atomic_write_json(status_path, payload, mode=0o644)
