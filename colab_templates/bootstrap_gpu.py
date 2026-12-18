#!/usr/bin/env python3
"""GPU-architecture-aware Colab VM bootstrapper for Colab Model Studio."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

AUTO_UNASSIGN_GPU = False
DEFAULT_HF_HOME = "/content/hf_cache"
DEFAULT_GDRIVE_CACHE = "/content/drive/MyDrive/cms-cache"
DEFAULT_AUTH_CONF_PATH = Path.home() / ".config/cms/gdrive_auth.conf"
DEFAULT_SECRETS_CACHE_PATH = Path.home() / ".config/cms/runtime_env_secrets.json"
DEFAULT_RCLONE_CONF_PATH = Path.home() / ".config/rclone/cms_gdrive.conf"
DEFAULT_COMFY_DIR = "/content/ComfyUI"
DEFAULT_INDEXTTS2_VENV = "/content/venvs/indextts2"
PYTORCH_CU128_INDEX = "https://download.pytorch.org/whl/cu128"
LLAMA_CPP_CU124_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cu124"
LLAMA_CPP_CU130_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cu130"
DEFAULT_LLAMA_SERVER_RELEASE = "b13069"
DEFAULT_LLAMA_SERVER_CUDA_TAG = "12.8"
DEFAULT_LLAMA_SERVER_BIN_DIR = "/content/llama_cpp_bin"
COMFY_MODELS = frozenset({"qwen-image-2.1", "minimax-h3", "wan-2.2", "flux2-klein-zimage"})
TTS_MODELS = frozenset({
    "kokoro-82m", "qwen3-tts", "voxcpm2", "voxcpm2-2b-48khz-tts",
    "omnivoice", "omnivoice-0.6b-fp16", "omnivoice-cpp-gguf-q8",
    "indextts2", "indextts-2.5", "indextts",
    "fun-cosyvoice3-0.5b", "cosyvoice", "gpt-sovits-v5", "gpt-sovits"})
LLM_MODELS = frozenset({
    "qwen3-8b-instruct", "qwen3-32b-gguf", "qwen2.5-vl-7b-instruct",
    "deepseek-r1-distill-32b-gguf", "gemma-3-27b-it-gguf"})
DEFAULT_COMFY_CUSTOM_NODES: tuple[tuple[str, str], ...] = tuple(
    (p.split("/")[1], f"https://github.com/{p}.git") for p in (
        "ltdrdata/ComfyUI-Manager", "Kosinkadink/ComfyUI-VideoHelperSuite", "city96/ComfyUI-GGUF",
        "KohakuBlueleaf/z-tipo-extension", "pythongosssss/ComfyUI-WD14-Tagger",
        "1038lab/ComfyUI-JoyCaption", "1038lab/ComfyUI-QwenVL",
        "ComfyUI-Kelin/ComfyUI-LLMs-Toolkit", "bgreene2/ComfyUI-OpenAI-API"))
_BLOCKED_NODE_PIP_PREFIXES = (
    "torch", "torchvision", "torchaudio", "xformers", "triton", "llama-cpp-python")
ALLOWED_COMFY_MODEL_SUBDIRS = frozenset({
    "checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
    "controlnet", "upscale_models", "audio_encoders", "clip_vision",
    "ultralytics/bbox", "ultralytics/segm", "sams", "background_removal"})
@dataclass(frozen=True, slots=True)
class GpuProfile:
    arch_name: str
    gpu_name: str
    compute_major: int
    compute_minor: int
    dtype: str
    attn_backend: str
    disable_bf16: bool
    skip_flash_attn: bool
    torch_index_url: str | None
    vram_gb: float = 0.0
ALL_GDRIVE_SYNC_DIRS = (
    "outputs", "workspace", "comfy_user", "models", "hf_cache", "custom_nodes")
_UPPERCASE_SECRET_KEYS = frozenset({"hf_token", "civitai_token"})
_FORBIDDEN_CHILD_ENV_KEYS = frozenset({"rclone_gdrive_conf", "RCLONE_GDRIVE_CONF"})


def _sanitized_child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    for key in _FORBIDDEN_CHILD_ENV_KEYS:
        env.pop(key, None)
    return env


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _default_auth_conf_path() -> Path:
    override = os.environ.get("CMS_GDRIVE_AUTH_CONF_PATH", "").strip()
    return Path(override) if override else DEFAULT_AUTH_CONF_PATH


def _resolve_secrets_cache_path(cache_path: Path | None = None) -> Path:
    if cache_path is not None:
        return cache_path
    override = os.environ.get("CMS_RUNTIME_SECRETS_CACHE", "").strip()
    return Path(override) if override else DEFAULT_SECRETS_CACHE_PATH


def _persist_protected_file(target: Path, content: str) -> bool:
    """Atomically write ``target`` with 0700 directory and 0600 file permissions."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(target.parent, 0o700)
        fd, tmp_str = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_str)
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out_f:
                out_f.write(content)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            return True
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
    except OSError:
        return False


def _export_secret_token(key: str, val: str) -> None:
    os.environ[key] = val
    if key.lower() in _UPPERCASE_SECRET_KEYS:
        os.environ[key.upper()] = val


def load_secrets_file(
    secrets_file: str | None,
    *,
    dry_run: bool = False,
    unlink: bool = True,
    migrate_to_cache: bool = False,
    cache_path: Path | None = None,
    auth_conf_path: Path | None = None,
) -> str | None:
    """Load provider tokens into env and return rclone_gdrive_conf without leaking it to env."""
    use_cache = (
        migrate_to_cache
        or cache_path is not None
        or bool(os.environ.get("CMS_RUNTIME_SECRETS_CACHE", "").strip())
    )
    eff_cache = _resolve_secrets_cache_path(cache_path) if use_cache else None
    eff_auth = auth_conf_path or _default_auth_conf_path()
    cached_tokens: dict[str, str] = {}

    if eff_cache is not None and _safe_is_file(eff_cache):
        if not dry_run:
            with contextlib.suppress(OSError):
                os.chmod(eff_cache, 0o600)
        with contextlib.suppress(OSError, ValueError):
            raw_cached = json.loads(eff_cache.read_text(encoding="utf-8"))
            if isinstance(raw_cached, dict):
                for k, v in raw_cached.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        ck, cv = k.strip(), v.strip()
                        if ck.lower() != "rclone_gdrive_conf":
                            cached_tokens[ck] = cv
                            _export_secret_token(ck, cv)

    path = Path(secrets_file) if secrets_file else None
    rclone_conf: str | None = None
    migrated_ok = False
    try:
        if path is not None and _safe_is_file(path):
            if not dry_run:
                with contextlib.suppress(OSError):
                    os.chmod(path, 0o600)
            new_tokens: dict[str, str] = {}
            if isinstance(raw := json.loads(path.read_text(encoding="utf-8")), dict):
                for k, v in raw.items():
                    if not (isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()):
                        continue
                    ck, cv = k.strip(), v.strip()
                    if ck.lower() == "rclone_gdrive_conf":
                        rclone_conf = cv
                        continue
                    new_tokens[ck] = cv
                    _export_secret_token(ck, cv)
            if migrate_to_cache and not dry_run and eff_cache is not None:
                merged = {**cached_tokens, **new_tokens}
                cache_ok = (
                    _persist_protected_file(
                        eff_cache, json.dumps(merged, separators=(",", ":")) + "\n"
                    )
                    if merged
                    else True
                )
                auth_ok = (
                    _persist_protected_file(eff_auth, rclone_conf + "\n")
                    if rclone_conf
                    else True
                )
                migrated_ok = cache_ok and auth_ok
    except (OSError, ValueError) as exc:
        print(f"[bootstrap] warning: failed to read secrets file {path}: {exc}", flush=True)
    finally:
        if path is not None and not dry_run and (unlink or migrated_ok):
            path.unlink(missing_ok=True)

    if rclone_conf is None and use_cache and _safe_is_file(eff_auth):
        if not dry_run:
            with contextlib.suppress(OSError):
                os.chmod(eff_auth, 0o600)
        with contextlib.suppress(OSError):
            rclone_conf = eff_auth.read_text(encoding="utf-8").strip() or None
    return rclone_conf


def _strip_rclone_secret_from_file(secrets_file: str | None, *, dry_run: bool = False) -> None:
    """Remove rclone_gdrive_conf from staged secrets file once persisted into 0600 conf."""
    if not secrets_file or dry_run:
        return
    path = Path(secrets_file)
    if not _safe_is_file(path):
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        remaining = {k: v for k, v in raw.items() if str(k).strip().lower() != "rclone_gdrive_conf"}
        if len(remaining) == len(raw):
            return
        if not remaining:
            path.unlink(missing_ok=True)
            return
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(remaining, separators=(",", ":")), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except (OSError, ValueError):
        pass


def _load_gdrive_sync_mod() -> Any | None:
    """Load sibling ``cms_gdrive_sync.py`` whether executed from /content or repo tree."""
    cached = sys.modules.get("cms_gdrive_sync")
    if cached is not None:
        return cached
    candidates = [
        Path(__file__).resolve().with_name("cms_gdrive_sync.py"),
        Path("/content/cms_gdrive_sync.py"),
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        spec = importlib.util.spec_from_file_location("cms_gdrive_sync", str(cand))
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cms_gdrive_sync"] = mod
        spec.loader.exec_module(mod)
        return mod
    return None


@contextlib.contextmanager
def _gdrive_sync_lock(*, dry_run: bool = False) -> Any:
    if dry_run:
        yield
        return
    gds = _load_gdrive_sync_mod()
    if gds is not None and hasattr(gds, "gdrive_sync_lock"):
        with gds.gdrive_sync_lock():
            yield
        return
    if fcntl is None:
        yield
        return
    lock_path = Path(
        os.environ.get("CMS_GDRIVE_SYNC_LOCK_PATH", "").strip()
        or str(Path(tempfile.gettempdir()) / "cms_gdrive_sync.lock")
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _is_path_mounted(target: Path, *, proc_mounts: Path = Path("/proc/mounts")) -> bool:
    """Detect official Colab native ``drive.mount`` FUSE path."""
    if not proc_mounts.is_file():
        return False
    try:
        target_str = str(target).rstrip("/") or "/"
        lines = proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return False
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = parts[1].replace("\\040", " ").rstrip("/") or "/"
        fstype = parts[2].lower()
        if "fuse" not in fstype and fstype != "drive":
            continue
        if target_str == mp or target_str.startswith(mp + "/"):
            return True
    return False


def _spawn_gdrive_sync_daemon(
    *,
    comfy_dir: str = DEFAULT_COMFY_DIR,
    log_path: Path = Path("/content/gdrive_sync_daemon.log"),
    dry_run: bool = False,
) -> int | None:
    """Launch detached singleton background pure-Python Drive sync & HF auto-backup daemon."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        "gdrive-sync-daemon",
        "--comfy-dir",
        comfy_dir,
    ]
    if dry_run:
        print(f"[bootstrap] dry-run spawn gdrive-sync-daemon: {' '.join(cmd)}", flush=True)
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = _spawn_process(cmd, log_path, _sanitized_child_env(), daemon=True)
    print(f"[bootstrap] gdrive_sync_daemon_started pid={proc.pid}", flush=True)
    return int(proc.pid)


def setup_gdrive_sync(
    *,
    gdrive_folder: str | None = None,
    sync_dirs: list[str] | None = None,
    comfy_dir: str = DEFAULT_COMFY_DIR,
    content_root: str = "/content",
    mydrive_root: str = "/content/drive/MyDrive",
    rclone_conf_text: str | None = None,
    conf_path: Path | None = None,
    config_path: Path | None = None,
    pull_state: bool = True,
    start_daemon: bool = True,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Configure zero-rclone, zero-FUSE Drive cold/hot sync (Drive API v3 or Colab native)."""
    eff_conf_path = conf_path if conf_path is not None else _default_auth_conf_path()
    conf = (
        rclone_conf_text
        if rclone_conf_text is not None
        else os.environ.get("RCLONE_GDRIVE_CONF", "")
    ).strip()
    if not conf:
        for cand_path in (eff_conf_path, DEFAULT_RCLONE_CONF_PATH):
            if _safe_is_file(cand_path):
                with contextlib.suppress(OSError):
                    conf = cand_path.read_text(encoding="utf-8").strip()
                if conf:
                    break
    conf_path = eff_conf_path

    safe_folder = _sanitize_gdrive_folder(gdrive_folder) if gdrive_folder else "ColabStudio"
    active_dirs = _resolve_active_gdrive_sync_dirs(sync_dirs, gdrive_folder=safe_folder)
    gds = _load_gdrive_sync_mod()
    if gds is None:
        raise RuntimeError("cms_gdrive_sync.py helper not found next to bootstrap_gpu.py")
    eff_cfg_path = config_path or gds.DEFAULT_SYNC_CONFIG_PATH
    mydrive_path = Path(mydrive_root)
    native_available = mydrive_path.is_dir()

    with _gdrive_sync_lock(dry_run=dry_run):
        if conf:
            caps = gds.inspect_credentials_capability(conf)
            if caps.get("can_use_direct_api"):
                remote = str(caps.get("remote") or "gdrive")
                has_root_id = bool(caps.get("has_root_id"))
                remote_root = f"{remote}:" if has_root_id else f"{remote}:{safe_folder}"
                if dry_run:
                    print(
                        f"[bootstrap] dry-run Drive API v3 sync remote={remote_root} "
                        f"dirs={','.join(active_dirs)}",
                        flush=True,
                    )
                    return {
                        "mode": "gdrive_api",
                        "remote": remote,
                        "has_root_id": has_root_id,
                        "gdrive_folder": safe_folder,
                        "remote_root": remote_root,
                        "conf_path": str(conf_path),
                        "sync_dirs": active_dirs,
                        "auto_backup_hf_models": True,
                        "comfy_dir": comfy_dir,
                    }

                conf_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                os.chmod(conf_path.parent, 0o700)
                tmp_conf = conf_path.with_name(f"{conf_path.name}.{os.getpid()}.tmp")
                tmp_conf.write_text(conf + "\n", encoding="utf-8", newline="\n")
                os.chmod(tmp_conf, 0o600)
                os.replace(tmp_conf, conf_path)

                cfg_payload: dict[str, Any] = {
                    "mode": "gdrive_api",
                    "remote": remote,
                    "has_root_id": has_root_id,
                    "gdrive_folder": safe_folder,
                    "remote_root": remote_root,
                    "conf_path": str(conf_path),
                    "sync_dirs": active_dirs,
                    "auto_backup_hf_models": True,
                    "comfy_dir": comfy_dir,
                }
                print(
                    f"[bootstrap] connecting pure-Python Google Drive API v3 ({remote_root})...",
                    flush=True,
                )
                base_folder_id = gds.verify_and_init_backend(cfg_payload)
                cfg_payload["base_folder_id"] = base_folder_id
                gds.write_sync_config(cfg_payload, config_path=eff_cfg_path)

                if pull_state:
                    print(
                        f"[bootstrap] pulling lightweight state & custom_nodes "
                        f"from {remote_root} via Drive API v3...",
                        flush=True,
                    )
                    pull_res = gds.pull_startup_state(
                        cfg_payload, content_root=Path(content_root), comfy_dir=Path(comfy_dir)
                    )
                    pulled_lbl = ",".join(pull_res.get("pulled") or []) or "none"
                    print(f"[bootstrap] gdrive_startup_pull={pulled_lbl}", flush=True)
                    for warn in pull_res.get("warnings") or []:
                        print(f"[bootstrap] warning: gdrive pull {warn}", flush=True)

                if start_daemon:
                    _spawn_gdrive_sync_daemon(comfy_dir=comfy_dir, dry_run=False)

                print(
                    f"[bootstrap] gdrive_sync_ready=MyDrive/{safe_folder} "
                    f"remote={remote_root} mode=gdrive_api",
                    flush=True,
                )
                return cfg_payload

            if caps.get("auth_kind") == "legacy_rclone_default":
                if not native_available:
                    raise gds.GDriveLegacyClientError(
                        "检测到旧版 rclone 默认 OAuth Client 配置（缺少自定义 client_id/"
                        "client_secret）：Google Colab 已查杀运行中的 rclone 进程，且默认 Client "
                        "无法由纯 Python 刷新令牌。请在密钥保险箱补充自己的 GCP OAuth "
                        "client_id/client_secret 或 Service Account，或清除该配置以使用 Colab "
                        "原生冷仓库同步模式。"
                    )
                print(
                    "[bootstrap] warning: legacy default OAuth client cannot refresh via direct "
                    "API; falling back to Colab native cold-warehouse sync",
                    flush=True,
                )
            elif caps.get("auth_kind") == "invalid" and not native_available:
                raise RuntimeError(f"Invalid Google Drive credentials: {caps.get('error')}")

        if not native_available:
            return None

        local_root = mydrive_path / safe_folder
        if dry_run:
            print(
                f"[bootstrap] dry-run Colab native cold-warehouse sync root={local_root} "
                f"dirs={','.join(active_dirs)}",
                flush=True,
            )
            return {
                "mode": "colab_native_sync",
                "gdrive_folder": safe_folder,
                "local_root": str(local_root),
                "remote_root": f"MyDrive/{safe_folder}",
                "sync_dirs": active_dirs,
                "auto_backup_hf_models": True,
                "comfy_dir": comfy_dir,
            }

        cfg_native: dict[str, Any] = {
            "mode": "colab_native_sync",
            "gdrive_folder": safe_folder,
            "local_root": str(local_root),
            "remote_root": f"MyDrive/{safe_folder}",
            "sync_dirs": active_dirs,
            "auto_backup_hf_models": True,
            "comfy_dir": comfy_dir,
        }
        gds.verify_and_init_backend(cfg_native)
        gds.write_sync_config(cfg_native, config_path=eff_cfg_path)

        if pull_state:
            print(
                f"[bootstrap] pulling lightweight state & custom_nodes from "
                f"MyDrive/{safe_folder} (local SSD cold-warehouse mode)...",
                flush=True,
            )
            pull_res = gds.pull_startup_state(
                cfg_native, content_root=Path(content_root), comfy_dir=Path(comfy_dir)
            )
            pulled_lbl = ",".join(pull_res.get("pulled") or []) or "none"
            print(f"[bootstrap] gdrive_startup_pull={pulled_lbl}", flush=True)
            for warn in pull_res.get("warnings") or []:
                print(f"[bootstrap] warning: gdrive pull {warn}", flush=True)

        if start_daemon:
            _spawn_gdrive_sync_daemon(comfy_dir=comfy_dir, dry_run=False)

        print(
            f"[bootstrap] gdrive_sync_ready=MyDrive/{safe_folder} "
            f"remote={local_root} mode=colab_native_sync",
            flush=True,
        )
        return cfg_native


def run_gdrive_sync_daemon(
    *,
    comfy_dir: str = DEFAULT_COMFY_DIR,
    content_root: str = "/content",
    interval_sec: float = 35.0,
    config_path: Path | None = None,
    status_path: Path | None = None,
    queue_dir: Path | None = None,
    lock_path: Path | None = None,
    max_cycles: int | None = None,
) -> int:
    """Run singleton background daemon: Thread 1 fast hot-dir sync + Thread 2 HF model backup."""
    gds = _load_gdrive_sync_mod()
    if gds is None:
        return 1
    eff_cfg_path = config_path or gds.DEFAULT_SYNC_CONFIG_PATH
    eff_status_path = status_path or gds.DEFAULT_SYNC_STATUS_PATH
    eff_lock = lock_path or gds.DEFAULT_DAEMON_LOCK_PATH
    eff_lock.parent.mkdir(parents=True, exist_ok=True)

    lock_f = eff_lock.open("a+", encoding="utf-8")
    try:
        if fcntl is not None:
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("[gdrive_daemon] already running; exiting duplicate instance", flush=True)
                return 0
        stop_ev = threading.Event()
        sig_stop_ev = threading.Event()

        def _on_sig(_s: int, _f: object) -> None:
            sig_stop_ev.set()
            stop_ev.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, _on_sig)

        state_lock = threading.Lock()
        shared_state: dict[str, Any] = {
            "daemon_pid": os.getpid(),
            "started_at": gds.utc_now_iso(),
            "last_sync_at": None,
            "last_synced_dirs": [],
            "last_error": None,
            "completed_model_backups": 0,
            "recent_backups": [],
        }

        def _flush_status() -> None:
            with state_lock:
                snap = dict(shared_state)
            with contextlib.suppress(OSError):
                gds.write_sync_status(snap, status_path=eff_status_path)

        _flush_status()

        def _backup_worker_loop() -> None:
            qdir = gds._backup_queue_dir(queue_dir)
            while not stop_ev.is_set():
                cfg = gds.load_sync_config(config_path=eff_cfg_path)
                if cfg is None:
                    stop_ev.wait(10.0)
                    continue
                tasks = sorted(qdir.glob("bk_*.json")) if qdir.is_dir() else []
                processed_any = False
                for task_file in tasks:
                    if sig_stop_ev.is_set() or (stop_ev.is_set() and max_cycles is None):
                        break
                    res = gds.process_backup_task(cfg, task_file)
                    st = str(res.get("status") or "")
                    if st in {"completed", "skipped_exists"}:
                        processed_any = True
                        with state_lock:
                            if st == "completed":
                                shared_state["completed_model_backups"] = (
                                    int(shared_state["completed_model_backups"]) + 1
                                )
                            rec = list(shared_state["recent_backups"])
                            rec.append({
                                "remote_relpath": res.get("remote_relpath"),
                                "status": st,
                                "finished_at": res.get("finished_at") or gds.utc_now_iso(),
                            })
                            shared_state["recent_backups"] = rec[-15:]
                        _flush_status()
                    elif st == "quota_paused":
                        with state_lock:
                            shared_state["last_error"] = (
                                f"Drive upload quota paused: {res.get('error', '')}"
                            )
                        _flush_status()
                        break
                    elif st in {"retry_scheduled", "failed"}:
                        with state_lock:
                            shared_state["last_error"] = str(res.get("error") or "")[:200]
                        _flush_status()
                if max_cycles is not None:
                    break
                if not processed_any:
                    stop_ev.wait(5.0)

        bk_thread = threading.Thread(target=_backup_worker_loop, daemon=True)
        bk_thread.start()

        tick = 0
        last_nodes_sig = ""
        while not stop_ev.is_set():
            cfg = gds.load_sync_config(config_path=eff_cfg_path)
            if cfg is not None:
                res = gds.push_hot_dirs(
                    cfg,
                    content_root=Path(content_root),
                    comfy_dir=Path(comfy_dir),
                    include_custom_nodes_snapshot=(tick % 6 == 0),
                    last_nodes_sig=last_nodes_sig,
                    min_age_sec=2,
                    timeout_sec=90.0,
                )
                last_nodes_sig = str(res.get("nodes_signature") or last_nodes_sig)
                with state_lock:
                    shared_state["last_sync_at"] = res.get("synced_at") or gds.utc_now_iso()
                    shared_state["last_synced_dirs"] = list(res.get("synced_dirs") or [])
                    if res.get("errors"):
                        shared_state["last_error"] = " | ".join(res["errors"])[:240]
                _flush_status()
            tick += 1
            if max_cycles is not None and tick >= max_cycles:
                stop_ev.set()
                break
            stop_ev.wait(max(5.0, float(interval_sec)))

        bk_thread.join(timeout=30.0 if max_cycles is not None else 5.0)
        return 0
    finally:
        with contextlib.suppress(OSError):
            if fcntl is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()


def run_gdrive_flush(
    *,
    comfy_dir: str = DEFAULT_COMFY_DIR,
    content_root: str = "/content",
    include_models: bool = False,
    timeout_sec: float = 25.0,
    config_path: Path | None = None,
    status_path: Path | None = None,
    queue_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a bounded immediate Drive flush (used before stop or on manual sync-now)."""
    gds = _load_gdrive_sync_mod()
    if gds is None:
        return {
            "mode": "disabled",
            "synced": False,
            "synced_dirs": [],
            "errors": ["helper missing"],
        }
    eff_cfg_path = config_path or gds.DEFAULT_SYNC_CONFIG_PATH
    cfg = gds.load_sync_config(config_path=eff_cfg_path)
    if cfg is None:
        has_native = Path("/content/drive/MyDrive").is_dir()
        return {
            "mode": "colab_native" if has_native else "disabled",
            "synced": has_native,
            "gdrive_folder": None,
            "synced_dirs": [],
            "pending_model_backups": 0,
            "completed_model_backups": 0,
            "synced_at": gds.utc_now_iso(),
        }
    if hasattr(gds, "flush_drive_sync"):
        out = dict(
            gds.flush_drive_sync(
                cfg,
                content_root=Path(content_root),
                comfy_dir=Path(comfy_dir),
                include_models=include_models,
                timeout_sec=max(5.0, float(timeout_sec)),
                config_path=eff_cfg_path,
                status_path=status_path or gds.DEFAULT_SYNC_STATUS_PATH,
                queue_dir=queue_dir,
            )
        )
    else:
        t0 = time.monotonic()
        res = gds.push_hot_dirs(
            cfg,
            content_root=Path(content_root),
            comfy_dir=Path(comfy_dir),
            include_custom_nodes_snapshot=True,
            min_age_sec=0,
            timeout_sec=max(5.0, float(timeout_sec)),
        )
        completed_now = 0
        qdir = gds._backup_queue_dir(queue_dir)
        if include_models and qdir.is_dir():
            for task_file in sorted(qdir.glob("bk_*.json")):
                rem = float(timeout_sec) - (time.monotonic() - t0)
                if rem <= 3.0:
                    break
                bres = gds.process_backup_task(cfg, task_file, timeout_sec=rem)
                if bres.get("status") in {"completed", "skipped_exists"}:
                    completed_now += 1
        pending = len(list(qdir.glob("bk_*.json"))) if qdir.is_dir() else 0
        status_snap = gds.read_sync_status(
            config_path=eff_cfg_path,
            status_path=status_path or gds.DEFAULT_SYNC_STATUS_PATH,
            queue_dir=queue_dir,
        )
        out = {
            "mode": str(cfg.get("mode") or "gdrive_api"),
            "synced": not bool(res.get("errors")),
            "gdrive_folder": cfg.get("gdrive_folder"),
            "synced_dirs": list(res.get("synced_dirs") or []),
            "errors": list(res.get("errors") or []),
            "pending_model_backups": pending,
            "completed_model_backups": int(status_snap.get("completed_model_backups") or 0)
            + completed_now,
            "synced_at": res.get("synced_at") or gds.utc_now_iso(),
        }
    print(f"[bootstrap] gdrive_flush_result={json.dumps(out, ensure_ascii=False)}", flush=True)
    return out


def _merge_dir_contents(
    src_dir: Path,
    dst_dir: Path,
    *,
    skip_existing_dirs_ci: bool = False,
    overwrite_older: bool = True,
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    existing_dirs_ci = (
        {p.name.lower() for p in dst_dir.iterdir() if p.is_dir() or p.is_symlink()}
        if skip_existing_dirs_ci
        else set()
    )
    for item in list(src_dir.iterdir()):
        dst_item = dst_dir / item.name
        if item.is_symlink():
            if not (dst_item.exists() or dst_item.is_symlink()):
                try:
                    dst_item.symlink_to(item.readlink())
                except OSError:
                    with contextlib.suppress(OSError):
                        resolved = item.resolve()
                        if resolved.is_file():
                            shutil.copy2(str(resolved), str(dst_item))
            item.unlink(missing_ok=True)
        elif item.is_dir():
            if skip_existing_dirs_ci and item.name.lower() in existing_dirs_ci:
                shutil.rmtree(item, ignore_errors=True)
                continue
            _merge_dir_contents(item, dst_item, overwrite_older=overwrite_older)
            with contextlib.suppress(OSError):
                item.rmdir()
        elif not (dst_item.exists() or dst_item.is_symlink()):
            try:
                shutil.move(str(item), str(dst_item))
            except OSError:
                shutil.copy2(str(item), str(dst_item))
                item.unlink(missing_ok=True)
        else:
            should_replace = False
            if overwrite_older and not (dst_item.is_dir() and not dst_item.is_symlink()):
                try:
                    src_st = item.stat()
                    dst_st = dst_item.stat()
                    should_replace = (src_st.st_mtime_ns > dst_st.st_mtime_ns) or (
                        src_st.st_mtime_ns == dst_st.st_mtime_ns
                        and src_st.st_size > dst_st.st_size
                    )
                except OSError:
                    should_replace = dst_item.is_symlink() and not dst_item.exists()
            if should_replace:
                tmp_dst = dst_dir / f".{item.name}.{os.getpid()}.merge.tmp"
                try:
                    shutil.copy2(str(item), str(tmp_dst))
                    os.replace(str(tmp_dst), str(dst_item))
                    item.unlink(missing_ok=True)
                except OSError:
                    with contextlib.suppress(OSError):
                        tmp_dst.unlink(missing_ok=True)
            else:
                item.unlink(missing_ok=True)
def _symlink_cache_dir(
    link_path: Path, target_dir: Path, *, skip_existing_dirs_ci: bool = False
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        try:
            if link_path.resolve() == target_dir.resolve():
                return
        except OSError:
            pass
        link_path.unlink()
    elif link_path.is_dir():
        if any(link_path.iterdir()):
            _merge_dir_contents(
                link_path, target_dir, skip_existing_dirs_ci=skip_existing_dirs_ci
            )
        shutil.rmtree(link_path, ignore_errors=True)
    elif link_path.exists():
        return
    link_path.symlink_to(target_dir)
def _sanitize_gdrive_folder(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned or "\\" in cleaned or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"Invalid gdrive_folder: {raw!r}")
    parts = [p.strip() for p in cleaned.split("/") if p.strip()]
    if not parts or any(p in {".", ".."} or ".." in p for p in parts):
        raise ValueError(f"Invalid gdrive_folder segments: {raw!r}")
    return "/".join(parts)
def _resolve_active_gdrive_sync_dirs(
    sync_dirs: list[str] | None, *, gdrive_folder: str | None
) -> list[str]:
    if sync_dirs is not None:
        return [d for d in sync_dirs if d in ALL_GDRIVE_SYNC_DIRS]
    if gdrive_folder:
        return list(ALL_GDRIVE_SYNC_DIRS)
    return ["hf_cache", "models"]
def _detect_existing_gdrive_root(
    mydrive: Path, comfy_path: Path, content_path: Path, hf_home_path: Path
) -> Path | None:
    """Detect an already-linked MyDrive/<folder> root so staged runs do not hijack it."""
    try:
        mydrive_real = mydrive.resolve()
    except OSError:
        return None
    for link_path in (
        hf_home_path,
        comfy_path / "models",
        content_path / "outputs",
        content_path / "workspace",
        comfy_path / "user",
        comfy_path / "custom_nodes",
    ):
        if not link_path.is_symlink():
            continue
        try:
            rel = link_path.resolve().relative_to(mydrive_real)
        except (OSError, ValueError):
            continue
        if len(rel.parts) >= 2:
            return mydrive / Path(*rel.parts[:-1])
    return None
def configure_gdrive_cache(
    gdrive_cache_dir: str | None,
    comfy_dir: str,
    *,
    gdrive_folder: str | None = None,
    sync_dirs: list[str] | None = None,
    dry_run: bool = False,
    mydrive_root: str = "/content/drive/MyDrive",
    content_root: str = "/content",
    hf_home: str = DEFAULT_HF_HOME,
) -> Path | None:
    mydrive = Path(mydrive_root)
    comfy_path, content_path, hf_home_path = Path(comfy_dir), Path(content_root), Path(hf_home)
    if gdrive_folder:
        safe_folder = _sanitize_gdrive_folder(gdrive_folder)
        root: Path | None = mydrive / safe_folder if (mydrive.is_dir() or dry_run) else None
    elif gdrive_cache_dir:
        root = Path(gdrive_cache_dir)
    else:
        existing_root = (
            _detect_existing_gdrive_root(mydrive, comfy_path, content_path, hf_home_path)
            if mydrive.is_dir()
            else None
        )
        if existing_root is not None and sync_dirs is None:
            print(f"[bootstrap] gdrive_cache_preserved={existing_root}", flush=True)
            return existing_root
        root = existing_root or (Path(DEFAULT_GDRIVE_CACHE) if mydrive.is_dir() else None)
    if root is None or (not root.exists() and not mydrive.is_dir() and not dry_run):
        return None
    if (
        not dry_run
        and mydrive_root == "/content/drive/MyDrive"
        and str(root).startswith("/content/drive/MyDrive")
        and not (_is_path_mounted(root) or _is_path_mounted(mydrive))
    ):
        print(
            f"[bootstrap] warning: {root} is not mounted on Google Drive FUSE; skipping symlink",
            flush=True,
        )
        return None
    active_dirs = _resolve_active_gdrive_sync_dirs(sync_dirs, gdrive_folder=gdrive_folder)
    print(f"[bootstrap] gdrive_cache={root} sync_dirs={','.join(active_dirs)}", flush=True)
    if not dry_run:
        models_target = "models" if (gdrive_folder or sync_dirs is not None) else "comfy_models"
        if "outputs" in active_dirs:
            _symlink_cache_dir(content_path / "outputs", root / "outputs")
            _symlink_cache_dir(comfy_path / "output", root / "outputs")
        if "workspace" in active_dirs:
            _symlink_cache_dir(content_path / "workspace", root / "workspace")
        if "comfy_user" in active_dirs:
            _symlink_cache_dir(comfy_path / "user", root / "comfy_user")
        if "models" in active_dirs:
            _symlink_cache_dir(comfy_path / "models", root / models_target)
        if "hf_cache" in active_dirs:
            _symlink_cache_dir(hf_home_path, root / "hf_cache")
        if "custom_nodes" in active_dirs:
            _symlink_cache_dir(
                comfy_path / "custom_nodes",
                root / "custom_nodes",
                skip_existing_dirs_ci=True,
            )
    return root
def resolve_gpu_variant(profile: GpuProfile) -> str:
    if profile.arch_name == "A100":
        up = profile.gpu_name.upper()
        if profile.vram_gb >= 60.0 or re.search(r"(?:\b|[-_])80\s*GB\b|80GB", up):
            return "A100-80GB"
        return "A100-40GB"
    return profile.arch_name
def configure_environment(profile: GpuProfile, *, dry_run: bool = False) -> dict[str, str]:
    hf_home = DEFAULT_HF_HOME
    if not dry_run:
        try:
            Path(hf_home).mkdir(parents=True, exist_ok=True)
        except PermissionError:
            hf_home = str(Path(tempfile.gettempdir()) / "cms_hf_cache")
            Path(hf_home).mkdir(parents=True, exist_ok=True)
    env = {"AUTO_UNASSIGN_GPU": "0", "HF_HOME": hf_home, "HF_HUB_ENABLE_HF_XET": "1",
           "ATTN_BACKEND": profile.attn_backend, "DTYPE": profile.dtype,
           "DISABLE_BF16": str(int(profile.disable_bf16)),
           "SKIP_FLASH_ATTN": str(int(profile.skip_flash_attn)),
           "GPU_VARIANT": resolve_gpu_variant(profile),
           "GPU_MODEL_NAME": profile.gpu_name,
           "GPU_VRAM_GB": f"{profile.vram_gb:.1f}" if profile.vram_gb > 0 else "0"}
    os.environ.update(env)
    return env
def _probe_gpu_vram_gb() -> float:
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", line)
            if m:
                val = float(m.group(1))
                is_gb = "gib" in line.lower() or "gb" in line.lower()
                return round(val if is_gb else val / 1024.0, 2)
    except OSError:
        pass
    try:
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(float(props.total_memory) / (1024.0**3), 2)
    except Exception:
        pass
    return 0.0
def _probe_nvidia_smi() -> tuple[str, tuple[int, int] | None]:
    try:
        cmd = ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    except OSError:
        return "", None
    if res.returncode != 0 or not res.stdout.strip():
        return "", None
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    m = re.search(r"(\d+)\.(\d+)", parts[1]) if len(parts) > 1 else None
    return (parts[0] if parts else ""), ((int(m.group(1)), int(m.group(2))) if m else None)
def _probe_torch_capability() -> tuple[str, tuple[int, int] | None]:
    try:
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability(0)
            return str(torch.cuda.get_device_name(0)), (int(maj), int(min_))
    except ImportError:
        pass
    return "", None
def detect_gpu_arch() -> GpuProfile:
    name, cap = _probe_nvidia_smi()
    if cap is None or not name:
        tn, tc = _probe_torch_capability()
        name, cap = name or tn, cap or tc
    vram_gb = _probe_gpu_vram_gb()
    maj, min_ = cap or (0, 0)
    up = name.upper()
    if maj >= 12 or "BLACKWELL" in up or "RTX PRO 6000" in up or re.search(r"\bG4\b", up):
        return GpuProfile("G4", name or "Blackwell G4", maj or 12, min_, "bf16", "sdpa",
                          False, True, PYTORCH_CU128_INDEX, vram_gb)
    if (maj == 7 and min_ == 5) or "T4" in up:
        return GpuProfile("T4", name or "Tesla T4", 7, 5, "fp16", "sdpa", True, True, None, vram_gb)
    amap = (((8, 9), "L4"), ((8, 0), "A100"), ((9, 0), "H100"))
    arch = next((a for mm, a in amap if (maj, min_) == mm or a in up), "") or (
        "CUDA" if maj > 0 else "CPU")
    return GpuProfile(arch, name or arch, maj, min_, "bf16" if maj >= 8 else "fp16", "sdpa",
                      maj < 8, True, None, vram_gb)
def _run_cmd(
    argv: list[str], *, dry_run: bool = False, check: bool = True, env: dict[str, str] | None = None
) -> int:
    print(f"[bootstrap] exec: {' '.join(argv)}", flush=True)
    if dry_run:
        return 0
    proc_env = (
        _sanitized_child_env() if env is None else _sanitized_child_env({**os.environ, **env})
    )
    return subprocess.run(argv, check=check, env=proc_env).returncode
def _pip_install_cmd(python_bin: str | None = None) -> list[str]:
    target = python_bin or sys.executable
    if shutil.which("uv"):
        return ["uv", "pip", "install", "--python", target, "-q"]
    return [target, "-m", "pip", "install", "-q"]
def ensure_uv_and_hf_xet(*, dry_run: bool = False) -> None:
    _run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub[hf_xet]"],
             dry_run=dry_run)
def install_torch_for_profile(profile: GpuProfile, *, dry_run: bool = False) -> None:
    if profile.torch_index_url:
        _run_cmd([*_pip_install_cmd(), "--upgrade", "torch", "torchvision", "torchaudio",
                  "--index-url", profile.torch_index_url], dry_run=dry_run)
def setup_indextts2_venv(venv_dir: str = DEFAULT_INDEXTTS2_VENV, *, dry_run: bool = False) -> Path:
    py = Path(venv_dir) / "bin" / "python"
    if not py.exists():
        _run_cmd(["uv", "venv", "--python", "3.11", venv_dir], dry_run=dry_run)
    _run_cmd([*_pip_install_cmd(str(py)), "indextts", "soundfile", "numpy"],
             dry_run=dry_run, check=False)
    return py
def setup_comfyui(comfy_dir: str = DEFAULT_COMFY_DIR, *, dry_run: bool = False) -> Path:
    comfy_path = Path(comfy_dir)
    if not (main_py := comfy_path / "main.py").exists():
        url = "https://github.com/comfyanonymous/ComfyUI.git"
        has_precreated = comfy_path.exists() and any(comfy_path.iterdir())
        if dry_run or not has_precreated:
            _run_cmd(["git", "clone", "--depth", "1", url, str(comfy_path)], dry_run=dry_run)
        else:
            with tempfile.TemporaryDirectory(prefix="cms_comfy_clone_") as tmp_dir:
                tmp_comfy = Path(tmp_dir) / "ComfyUI"
                _run_cmd(["git", "clone", "--depth", "1", url, str(tmp_comfy)], dry_run=False)
                for entry in list(tmp_comfy.iterdir()):
                    dst = comfy_path / entry.name
                    if dst.is_symlink() or dst.is_dir():
                        target = dst.resolve() if dst.is_symlink() else dst
                        if entry.is_dir():
                            _merge_dir_contents(entry, target, overwrite_older=False)
                    elif not dst.exists():
                        shutil.move(str(entry), str(dst))
    if (req := comfy_path / "requirements.txt").exists():
        _run_cmd([*_pip_install_cmd(), "-r", str(req)], dry_run=dry_run)
    if (mreq := comfy_path / "manager_requirements.txt").exists():
        _run_cmd([*_pip_install_cmd(), "-r", str(mreq)], dry_run=dry_run, check=False)
    return main_py
def ensure_ffmpeg(*, dry_run: bool = False) -> None:
    if shutil.which("ffmpeg") is None and (dry_run or shutil.which("apt-get") is not None):
        _run_cmd(["apt-get", "update", "-qq"], dry_run=dry_run, check=False)
        _run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg"], dry_run=dry_run, check=False)
def _derive_repo_dirname(repo_url: str, custom_name: str | None) -> str:
    tail = repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    raw = custom_name.strip() if custom_name else tail
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip(".-_") or "custom-node"
def _install_filtered_node_requirements(dname: str, req: Path, *, dry_run: bool = False) -> None:
    if not req.is_file():
        return
    if dry_run:
        _run_cmd([*_pip_install_cmd(), "-r", str(req)], dry_run=True, check=False)
        return
    filtered = [s for ln in req.read_text(encoding="utf-8", errors="ignore").splitlines()
                if (s := ln.strip()) and not s.startswith("#")
                and re.split(r"[<>=!~\[\s;]", s, maxsplit=1)[0].lower()
                not in _BLOCKED_NODE_PIP_PREFIXES]
    if filtered:
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", dname).strip("._-") or "node"
        fd, tmp_str = tempfile.mkstemp(prefix=f"cms_req_{safe}_", suffix=".txt")
        tmp_req = Path(tmp_str)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out_f:
                out_f.write("\n".join(filtered) + "\n")
            _run_cmd([*_pip_install_cmd(), "-r", str(tmp_req)], dry_run=False, check=False)
        finally:
            with contextlib.suppress(OSError):
                tmp_req.unlink(missing_ok=True)
def install_comfy_persisted_node_deps(
    comfy_dir: str,
    *,
    skip_dirs_lower: set[str] | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Install filtered Python requirements for all active custom_nodes directories."""
    comfy_path = Path(comfy_dir)
    custom_root = comfy_path / "custom_nodes"
    uses_builtin_manager = (comfy_path / "manager_requirements.txt").is_file()
    skip_lower = skip_dirs_lower or set()
    processed: list[str] = []
    if not custom_root.is_dir():
        return processed
    for entry in sorted(custom_root.iterdir(), key=lambda p: p.name.lower()):
        dname = entry.name
        low = dname.lower()
        if (low in skip_lower or not entry.is_dir()
                or dname.startswith((".", "__")) or low.endswith(".disabled")
                or low == "cms_studio_bridge"
                or (uses_builtin_manager and low == "comfyui-manager")):
            continue
        _install_filtered_node_requirements(dname, entry / "requirements.txt", dry_run=dry_run)
        processed.append(dname)
    return processed
def install_comfy_custom_nodes(comfy_dir: str, extra_nodes: list[dict[str, Any]],
                               *, dry_run: bool = False) -> None:
    comfy_path = Path(comfy_dir)
    custom_root = comfy_path / "custom_nodes"
    uses_builtin_manager = (comfy_path / "manager_requirements.txt").is_file()
    if not dry_run:
        custom_root.mkdir(parents=True, exist_ok=True)
    repos = [
        (name, url, True) for name, url in DEFAULT_COMFY_CUSTOM_NODES
        if not (uses_builtin_manager and name == "ComfyUI-Manager")
    ]
    seen = {url for _, url, _ in repos}
    for e in extra_nodes:
        url = str(e.get("repo_url") or "").strip() if isinstance(e, dict) else ""
        if url.startswith("https://") and ".." not in url and url not in seen:
            seen.add(url)
            repos.append((_derive_repo_dirname(url, str(e.get("name") or "") or None), url,
                          bool(e.get("install_requirements", True))))
    existing_ci: dict[str, Path] = (
        {p.name.lower(): p for p in custom_root.iterdir() if p.is_dir()}
        if custom_root.is_dir()
        else {}
    )
    handled_lower: set[str] = set()
    for dname, url, inst_req in repos:
        existing = existing_ci.get(dname.lower())
        if existing is not None:
            tdir = existing
        else:
            tdir = custom_root / dname
            if not tdir.exists():
                _run_cmd(["git", "clone", "--depth", "1", url, str(tdir)],
                         dry_run=dry_run, check=False)
        handled_lower.add(tdir.name.lower())
        if inst_req:
            _install_filtered_node_requirements(tdir.name, tdir / "requirements.txt",
                                                dry_run=dry_run)
    # Also install Python requirements for Drive-persisted custom nodes on fresh Colab VMs.
    install_comfy_persisted_node_deps(
        comfy_dir, skip_dirs_lower=handled_lower, dry_run=dry_run
    )
    patch_comfy_custom_nodes(comfy_dir, dry_run=dry_run)
def patch_comfy_custom_nodes(comfy_dir: str, *, dry_run: bool = False) -> bool:
    """Ensure custom node INT seed inputs declare control_after_generate for ComfyUI frontend."""
    custom_root = Path(comfy_dir) / "custom_nodes"
    target = custom_root / "ComfyUI-OpenAI-API" / "openai_chat_completion.py"
    if not target.is_file() and custom_root.is_dir():
        for entry in custom_root.iterdir():
            if entry.is_dir() and entry.name.lower() == "comfyui-openai-api":
                cand = entry / "openai_chat_completion.py"
                if cand.is_file():
                    target = cand
                    break
    if dry_run:
        print(f"[bootstrap] patch_custom_node -> {target}", flush=True)
        return False
    if not target.is_file():
        return False
    original = target.read_text(encoding="utf-8")
    pattern = re.compile(r'("seed"\s*:\s*\(\s*"INT"\s*,\s*\{[^}\n]*?)(\}\s*\))')
    def _inject_seed_control(match: re.Match[str]) -> str:
        body, tail = match.group(1), match.group(2)
        if "control_after_generate" in body:
            return match.group(0)
        sep = "" if body.rstrip().endswith(("{", ",")) else ", "
        return f'{body}{sep}"control_after_generate": True{tail}'
    updated = pattern.sub(_inject_seed_control, original, count=1)
    if updated == original:
        return False
    target.write_text(updated, encoding="utf-8", newline="\n")
    print(f"[bootstrap] patched {target.parent.name} seed control_after_generate", flush=True)
    return True
def install_cms_studio_bridge(comfy_dir: str, *, dry_run: bool = False) -> Path:
    custom_root = Path(comfy_dir) / "custom_nodes"
    bridge_file = custom_root / "cms_studio_bridge.py"
    legacy_dir = custom_root / "cms_studio_bridge"
    print(f"[bootstrap] bridge_install -> {bridge_file}", flush=True)
    if not dry_run:
        custom_root.mkdir(parents=True, exist_ok=True)
        if legacy_dir.is_dir() and not legacy_dir.is_symlink():
            shutil.rmtree(legacy_dir, ignore_errors=True)
        src = Path(__file__).resolve().with_name("cms_studio_bridge.py")
        bridge_file.write_text(src.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return bridge_file
def _link_or_copy_weight(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.is_file() or dst.is_symlink()):
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
def download_comfy_hf_files(comfy_dir: str, hf_files: list[dict[str, Any]],
                            *, dry_run: bool = False) -> None:
    models_root = Path(comfy_dir) / "models"
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if (gds is not None and not dry_run) else None
    for e in hf_files:
        if not isinstance(e, dict):
            continue
        repo, fn = str(e.get("repo_id") or "").strip(), str(e.get("filename") or "").strip()
        sub = str(e.get("target_subdir") or "diffusion_models").strip()
        name = str(e.get("local_name") or "").strip() or Path(fn).name
        if (not repo or "/" not in repo or ".." in repo or not fn or ".." in fn or ".." in name
                or "/" in name or fn.startswith(("/", "\\"))
                or sub not in ALLOWED_COMFY_MODEL_SUBDIRS):
            continue
        dst = models_root / sub / name
        print(f"[bootstrap] hf_download repo={repo} file={fn} -> {dst}", flush=True)
        if dry_run or dst.is_file():
            continue
        # 1) Try pulling from organized Google Drive cold warehouse before hitting HuggingFace
        if sync_cfg is not None and gds is not None:
            found = gds.find_comfy_model_on_drive(sync_cfg, sub, name, repo_id=repo)
            if found is not None:
                rem_rel, rem_sz = found
                try:
                    gds.stage_comfy_model_from_drive(
                        sync_cfg, sub, name, dst, gdrive_relpath=rem_rel, expected_size=rem_sz
                    )
                    print(
                        f"[bootstrap] gdrive_cold_pull {rem_rel} -> {dst}",
                        flush=True,
                    )
                    continue
                except Exception as exc:
                    print(
                        f"[bootstrap] warning: Drive cold pull failed for {rem_rel}: {exc}",
                        flush=True,
                    )
        # 2) Download from HuggingFace onto local NVMe SSD & auto-queue organized Drive backup
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        _link_or_copy_weight(Path(hf_hub_download(repo_id=repo, filename=fn)), dst)
        if sync_cfg is not None and gds is not None:
            gds.enqueue_comfy_model_backup(dst, sub, name, repo_id=repo)
def download_comfy_hf_repos(comfy_dir: str, hf_repos: list[dict[str, Any]],
                            covered: set[str], *, dry_run: bool = False) -> None:
    models_root = Path(comfy_dir) / "models"
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if (gds is not None and not dry_run) else None
    for e in hf_repos:
        if not isinstance(e, dict):
            continue
        repo = str(e.get("repo_id") or "").strip()
        kind = str(e.get("kind") or "image").strip().lower()
        if not repo or "/" not in repo or ".." in repo or repo in covered:
            continue
        print(f"[bootstrap] hf_repo_autodiscover repo={repo}", flush=True)
        if dry_run:
            continue
        try:
            from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
            files = [f for f in HfApi().list_repo_files(repo_id=repo)
                     if f.lower().endswith((".safetensors", ".ckpt", ".gguf"))]
            roots = [f for f in files if "/" not in f]
            px = ("checkpoints/", "diffusion_models/", "unet/")
            for rp in (roots[:2] or [f for f in files if f.lower().startswith(px)][:1]):
                low, d = rp.lower(), "diffusion_models"
                ckpt = roots and not low.endswith(".gguf") and kind != "video"
                sub = "checkpoints" if ckpt or low.startswith("checkpoints/") else d
                name = Path(rp).name
                dst = models_root / sub / name
                if dst.is_file():
                    continue
                if sync_cfg is not None and gds is not None:
                    found = gds.find_comfy_model_on_drive(sync_cfg, sub, name, repo_id=repo)
                    if found is not None:
                        rem_rel, rem_sz = found
                        try:
                            gds.stage_comfy_model_from_drive(
                                sync_cfg,
                                sub,
                                name,
                                dst,
                                gdrive_relpath=rem_rel,
                                expected_size=rem_sz,
                            )
                            continue
                        except Exception:
                            pass
                _link_or_copy_weight(Path(hf_hub_download(repo_id=repo, filename=rp)), dst)
                if sync_cfg is not None and gds is not None:
                    gds.enqueue_comfy_model_backup(dst, sub, name, repo_id=repo)
        except Exception as exc:
            print(f"[bootstrap] warning: hf_repo auto-download failed for {repo}: {exc}",
                  flush=True)
def _infer_tts_backends(
    models: list[str], tts_model_specs: list[dict[str, Any]] | None = None
) -> set[str]:
    spec_by_id = {
        str(s.get("id") or "").strip().lower(): s
        for s in (tts_model_specs or [])
        if isinstance(s, dict)
    }
    backends: set[str] = set()
    for raw in models:
        low = raw.strip().lower()
        spec = spec_by_id.get(low, {})
        cand = str(spec.get("backend") or "").strip().lower()
        repo = str(spec.get("hf_repo") or "").strip().lower()
        joined = f"{low} {cand} {repo}"
        if "kokoro" in joined:
            backends.add("kokoro-82m")
        elif "qwen3-tts" in joined or "qwen-tts" in joined:
            backends.add("qwen3-tts")
        elif "voxcpm" in joined:
            backends.add("voxcpm2")
        elif "omnivoice" in joined:
            backends.add("omnivoice")
        elif "cosyvoice" in joined:
            backends.add("fun-cosyvoice3-0.5b")
        elif "indextts" in joined:
            backends.add("indextts-2.5")
        elif "gpt-sovits" in joined:
            backends.add("gpt-sovits-v5")
    return backends


def setup_tts_worker_deps(
    models: list[str],
    *,
    tts_model_specs: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> None:
    ensure_ffmpeg(dry_run=dry_run)
    backends = _infer_tts_backends(models, tts_model_specs)
    pkgs = ["fastapi", "uvicorn[standard]", "python-multipart", "soundfile", "numpy", "scipy"]
    if "kokoro-82m" in backends:
        if shutil.which("espeak-ng") is None and (dry_run or shutil.which("apt-get") is not None):
            _run_cmd(["apt-get", "update", "-qq"], dry_run=dry_run, check=False)
            _run_cmd(["apt-get", "install", "-y", "-qq", "espeak-ng"], dry_run=dry_run, check=False)
        pkgs += ["kokoro", "misaki[zh,ja]"]
    if "qwen3-tts" in backends:
        pkgs += ["qwen-tts", "transformers", "accelerate", "peft"]
    if "voxcpm2" in backends:
        pkgs += ["voxcpm", "peft", "einops"]
    if "omnivoice" in backends:
        pkgs += ["omnivoice"]
    _run_cmd([*_pip_install_cmd(), *pkgs], dry_run=dry_run, check=False)
    # Install zero-token vocal isolation & speaker diarization stack (non-fatal if offline)
    extract_pkgs = [
        "faster-whisper", "demucs", "audio-separator", "speechbrain", "scikit-learn",
    ]
    _run_cmd([*_pip_install_cmd(), *extract_pkgs], dry_run=dry_run, check=False)
    if "indextts-2.5" in backends or "indextts2" in models:
        setup_indextts2_venv(dry_run=dry_run)
    if "fun-cosyvoice3-0.5b" in backends:
        cdir = Path("/content/CosyVoice")
        if not cdir.exists():
            _run_cmd(
                ["git", "clone", "--depth", "1", "https://github.com/FunAudioLLM/CosyVoice.git",
                 str(cdir)],
                dry_run=dry_run,
                check=False,
            )
    if "gpt-sovits-v5" in backends:
        gdir = Path("/content/GPT-SoVITS")
        if not gdir.exists():
            _run_cmd(
                ["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git",
                 str(gdir)],
                dry_run=dry_run,
                check=False,
            )
def _detect_cuda_major() -> int | None:
    if shutil.which("nvcc"):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            res = subprocess.run(
                ["nvcc", "--version"], capture_output=True, text=True, check=False, timeout=10
            )
            if res.returncode == 0 and (m := re.search(r"release\s+(\d+)\.", res.stdout)):
                return int(m.group(1))
    cuda_lib = Path("/usr/local/cuda/lib64")
    if cuda_lib.is_dir():
        majors = [
            int(m.group(1))
            for p in cuda_lib.glob("libcudart.so.*")
            if (m := re.search(r"libcudart\.so\.(\d+)", p.name))
        ]
        if majors:
            return max(majors)
    with contextlib.suppress(Exception):
        import torch  # type: ignore[import-not-found]
        ver = getattr(getattr(torch, "version", None), "cuda", None)
        if isinstance(ver, str) and (m := re.match(r"(\d+)\.", ver)):
            return int(m.group(1))
    return None
def select_llama_cpp_wheel_index() -> str:
    cuda_major = _detect_cuda_major()
    if cuda_major is not None and cuda_major >= 13:
        return LLAMA_CPP_CU130_INDEX
    return LLAMA_CPP_CU124_INDEX
def _llama_cpp_wheel_install_cmd(wheel_index: str) -> list[str]:
    pip_cmd = _pip_install_cmd()
    if pip_cmd and Path(pip_cmd[0]).name == "uv":
        return [
            *pip_cmd, "--only-binary", "llama-cpp-python",
            "--index-strategy", "unsafe-best-match",
            "--extra-index-url", wheel_index, "llama-cpp-python",
        ]
    return [
        *pip_cmd, "--only-binary", "llama-cpp-python", "--prefer-binary",
        "--extra-index-url", wheel_index, "llama-cpp-python",
    ]
def build_llama_server_download_urls(
    release: str = DEFAULT_LLAMA_SERVER_RELEASE,
    cuda_tag: str = DEFAULT_LLAMA_SERVER_CUDA_TAG,
) -> tuple[str, str]:
    rel = (release or DEFAULT_LLAMA_SERVER_RELEASE).strip()
    tag = (cuda_tag or DEFAULT_LLAMA_SERVER_CUDA_TAG).strip()
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{rel}"
    return (
        f"{base}/llama-{rel}-bin-ubuntu-cuda-{tag}-x64.tar.gz",
        f"{base}/cudart-llama-{rel}-bin-ubuntu-cuda-{tag}-x64.tar.gz",
    )


def ensure_llama_server_binary(
    release: str = DEFAULT_LLAMA_SERVER_RELEASE,
    bin_dir: str = DEFAULT_LLAMA_SERVER_BIN_DIR,
    *,
    dry_run: bool = False,
) -> Path:
    rel = (release or DEFAULT_LLAMA_SERVER_RELEASE).strip()
    target_dir = Path(bin_dir)
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
        existing = next((p for p in target_dir.rglob("llama-server") if p.is_file()), None)
        if existing is not None:
            with contextlib.suppress(OSError):
                os.chmod(existing, 0o755)
            return existing
    urls = build_llama_server_download_urls(release=rel)
    if dry_run:
        print(f"[bootstrap] dry-run: would fetch llama-server ({rel}) from {urls}", flush=True)
        return target_dir / "llama-server"
    tmp_dir = Path("/content/tmp_llama")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        archive = tmp_dir / url.rsplit("/", 1)[-1]
        _run_cmd(["curl", "-fSL", "--retry", "3", "-o", str(archive), url], dry_run=False)
        _run_cmd(["tar", "-xzf", str(archive), "-C", str(target_dir)], dry_run=False)
        with contextlib.suppress(OSError):
            archive.unlink(missing_ok=True)
    server_bin = next((p for p in target_dir.rglob("llama-server") if p.is_file()), None)
    if server_bin is None:
        raise RuntimeError(f"llama-server not found after extracting {rel} into {target_dir}")
    os.chmod(server_bin, 0o755)
    return server_bin


def setup_llm_worker_deps(
    models: list[str],
    *,
    gguf_needed: bool | None = None,
    llama_server_needed: bool = False,
    llama_server_release: str | None = None,
    dry_run: bool = False,
) -> None:
    pkgs = ["fastapi", "uvicorn[standard]", "transformers", "accelerate",
            "huggingface_hub", "pillow", "sentencepiece"]
    _run_cmd([*_pip_install_cmd(), *pkgs], dry_run=dry_run)
    if llama_server_needed:
        ensure_llama_server_binary(
            release=llama_server_release or DEFAULT_LLAMA_SERVER_RELEASE,
            dry_run=dry_run,
        )
    need_gguf = gguf_needed if gguf_needed is not None else any("gguf" in m.lower() for m in models)
    if need_gguf:
        primary_idx = select_llama_cpp_wheel_index()
        rc = _run_cmd(_llama_cpp_wheel_install_cmd(primary_idx), dry_run=dry_run, check=False)
        if rc != 0 and not dry_run:
            alt_idx = (
                LLAMA_CPP_CU124_INDEX
                if primary_idx == LLAMA_CPP_CU130_INDEX
                else LLAMA_CPP_CU130_INDEX
            )
            rc = _run_cmd(_llama_cpp_wheel_install_cmd(alt_idx), dry_run=False, check=False)
        if rc != 0 and not dry_run:
            _run_cmd(
                [*_pip_install_cmd(), "llama-cpp-python"],
                dry_run=False,
                check=False,
                env={"CMAKE_ARGS": "-DGGML_CUDA=on", "FORCE_CMAKE": "1"},
            )
def build_comfyui_command(
    profile: GpuProfile, comfy_dir: str, port: int, *, standalone: bool = False
) -> list[str]:
    cmd = [sys.executable, str(Path(comfy_dir) / "main.py"), "--listen", "127.0.0.1",
           "--port", str(port), "--disable-auto-launch", "--enable-cors-header"]
    if (Path(comfy_dir) / "manager_requirements.txt").is_file():
        cmd.append("--enable-manager")
    if profile.disable_bf16:
        cmd.extend(["--force-fp16", "--fp16-unet"])
    elif (
        standalone
        and profile.vram_gb >= 38.0
        and os.environ.get("COMFY_DISABLE_HIGHVRAM", "0").strip() != "1"
    ):
        cmd.append("--highvram")
    return cmd
def build_tts_worker_command(
    worker_path: str, port: int, manifest_path: str | None = None
) -> list[str]:
    cmd = [sys.executable, worker_path, "--host", "127.0.0.1", "--port", str(port)]
    if manifest_path:
        cmd.extend(["--manifest", manifest_path])
    return cmd
def build_llm_worker_command(
    worker_path: str, port: int, manifest_path: str | None = None
) -> list[str]:
    cmd = [sys.executable, worker_path, "--host", "127.0.0.1", "--port", str(port)]
    if manifest_path:
        cmd.extend(["--manifest", manifest_path])
    return cmd
def _parse_csv_items(values: list[str]) -> list[str]:
    items: list[str] = []
    for raw in values:
        for part in raw.split(","):
            if (cleaned := part.strip()) and cleaned not in items:
                items.append(cleaned)
    return items
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bootstrap Colab GPU runtime for ComfyUI, TTS, and LLM.")
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--engines", nargs="+", default=["comfyui", "tts"])
    for flag, port in (("--comfy-port", 8188), ("--tts-port", 8190), ("--llm-port", 8191)):
        p.add_argument(flag, type=int, default=port)
    p.add_argument("--comfy-dir", default=DEFAULT_COMFY_DIR)
    for flag in (
        "--comfy-manifest", "--secrets-file", "--gdrive-cache-dir",
        "--gdrive-folder", "--gdrive-sync-dirs",
    ):
        p.add_argument(flag, default=None)
    p.add_argument(
        "--stage",
        choices=(
            "all",
            "gdrive-link",
            "gdrive-sync-daemon",
            "gdrive-flush",
            "env",
            "comfyui",
            "tts",
            "llm",
        ),
        default="all",
    )
    p.add_argument("--flush-timeout", type=float, default=25.0)
    p.add_argument("--tts-worker-path",
                   default=str(Path(__file__).resolve().with_name("tts_worker.py")))
    p.add_argument("--llm-worker-path",
                   default=str(Path(__file__).resolve().with_name("llm_worker.py")))
    for flag in ("--daemon", "--warmup", "--dry-run", "--restart-comfy", "--include-models"):
        p.add_argument(flag, action="store_true")
    return p.parse_args(argv)
def _tail_file(path: Path, lines: int = 50) -> str:
    return ("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
            if path.is_file() else "")
def _http_probe_ok(url: str, timeout_sec: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            return int(getattr(resp, "status", 500)) == 200
    except (urllib.error.URLError, OSError):
        return False


def _wait_for_http_ready(url: str, proc: subprocess.Popen[bytes], log_path: Path,
                         timeout_sec: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(f"[bootstrap] process exited early (rc={proc.returncode}); log:\n"
                  f"{_tail_file(log_path)}", file=sys.stderr, flush=True)
            return False
        if _http_probe_ok(url, timeout_sec=2.0):
            return True
        time.sleep(1.0)
    print(f"[bootstrap] timed out waiting for {url}; log:\n{_tail_file(log_path)}",
          file=sys.stderr, flush=True)
    return False
def _warmup_worker_models(
    port: int,
    models: list[str],
    log_path: Path,
    label: str = "TTS",
    timeout_sec: float = 300.0,
    model_specs: list[dict[str, Any]] | None = None,
    background: bool = False,
) -> bool:
    payload: dict[str, Any] = {"models": models}
    if model_specs:
        payload["model_specs"] = model_specs
    if background:
        payload["background"] = True
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/internal/warmup", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(getattr(resp, "status", 500)) == 200
    except (urllib.error.URLError, OSError) as exc:
        print(f"[bootstrap] {label} warmup failed ({exc}); log:\n{_tail_file(log_path)}",
              file=sys.stderr, flush=True)
        return False
def _warmup_tts_models(
    port: int,
    models: list[str],
    log_path: Path,
    timeout_sec: float = 30.0,
    *,
    model_specs: list[dict[str, Any]] | None = None,
    background: bool = True,
) -> bool:
    return _warmup_worker_models(
        port,
        models,
        log_path,
        label="TTS",
        timeout_sec=timeout_sec,
        model_specs=model_specs,
        background=background,
    )
def _spawn_process(cmd: list[str], log_path: Path, env: dict[str, str],
                   daemon: bool) -> subprocess.Popen[bytes]:
    if not daemon:
        return subprocess.Popen(cmd, env=env)
    with log_path.open("ab") as log_f:
        return subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True, env=env)
def _comfy_scope_hash(comfy_dir: str) -> str:
    return hashlib.sha256(str(Path(comfy_dir)).encode("utf-8")).hexdigest()[:8]
@contextlib.contextmanager
def _comfy_sync_lock(comfy_dir: str, *, dry_run: bool = False) -> Iterator[None]:
    if dry_run or fcntl is None:
        yield
        return
    lock_name = f"cms_bootstrap_comfy_{_comfy_scope_hash(comfy_dir)}.lock"
    lock_path = Path(tempfile.gettempdir()) / lock_name
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
def _resolved_symlink_target(path: Path) -> str | None:
    if not path.is_symlink():
        return None
    try:
        return str(path.resolve())
    except OSError:
        return None
def _comfy_sync_state_path(comfy_dir: str, port: int) -> Path:
    return Path(tempfile.gettempdir()) / (
        f"cms_comfy_gdrive_state_{port}_{_comfy_scope_hash(comfy_dir)}.json"
    )
def _write_comfy_gdrive_state(comfy_dir: str, port: int, pid: int | None) -> None:
    comfy_path = Path(comfy_dir)
    payload = {
        "pid": pid,
        "custom_nodes": _resolved_symlink_target(comfy_path / "custom_nodes"),
        "comfy_user": _resolved_symlink_target(comfy_path / "user"),
    }
    with contextlib.suppress(OSError):
        _comfy_sync_state_path(comfy_dir, port).write_text(
            json.dumps(payload), encoding="utf-8", newline="\n"
        )
def _read_comfy_gdrive_state(comfy_dir: str, port: int) -> dict[str, Any] | None:
    path = _comfy_sync_state_path(comfy_dir, port)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None
def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            stat_txt = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_txt.rfind(")")
            if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == "Z":
                return False
    return True
def _cmdline_matches_comfyui(
    cmdline: list[str], comfy_dir: str, port: int, *, cwd: Path | None = None
) -> bool:
    if not cmdline:
        return False
    comfy_path = Path(comfy_dir)
    expected_main = str(comfy_path / "main.py")
    has_main = any(arg == expected_main for arg in cmdline)
    if not has_main and cwd is not None:
        with contextlib.suppress(OSError):
            if cwd.resolve() == comfy_path.resolve():
                has_main = any(arg in {"main.py", "./main.py"} for arg in cmdline)
    if not has_main:
        return False
    port_str = str(port)
    for idx, arg in enumerate(cmdline):
        if arg == "--port" and idx + 1 < len(cmdline):
            return cmdline[idx + 1] == port_str
        if arg.startswith("--port="):
            return arg.split("=", 1)[1] == port_str
    return port == 8188
def _find_running_comfyui_procs(
    comfy_dir: str, port: int, *, proc_root: Path = Path("/proc")
) -> list[tuple[int, list[str], dict[str, str]]]:
    if not proc_root.is_dir():
        return []
    my_pid = os.getpid()
    matches: list[tuple[int, list[str], dict[str, str]]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            raw_cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        cmdline = [p.decode("utf-8", errors="replace") for p in raw_cmd.split(b"\x00") if p]
        cwd_path: Path | None = None
        with contextlib.suppress(OSError):
            cwd_path = (entry / "cwd").resolve()
        if not _cmdline_matches_comfyui(cmdline, comfy_dir, port, cwd=cwd_path):
            continue
        env_map: dict[str, str] = {}
        with contextlib.suppress(OSError):
            raw_env = (entry / "environ").read_bytes()
            for kv in raw_env.split(b"\x00"):
                if b"=" in kv:
                    k, v = kv.split(b"=", 1)
                    env_map[k.decode("utf-8", errors="replace")] = v.decode(
                        "utf-8", errors="replace"
                    )
        matches.append((pid, cmdline, env_map))
    return matches
def _restart_comfyui_daemon(
    comfy_dir: str,
    port: int,
    *,
    procs_info: list[tuple[int, list[str], dict[str, str]]],
    log_path: Path = Path("/content/comfyui.log"),
    timeout_sec: float = 180.0,
) -> int | None:
    if (
        procs_info
        and procs_info[0][1]
        and (Path(procs_info[0][1][0]).exists() or shutil.which(procs_info[0][1][0]))
    ):
        cmd = list(procs_info[0][1])
        child_env = _sanitized_child_env({**os.environ, **procs_info[0][2]})
    else:
        profile = detect_gpu_arch()
        configure_environment(profile, dry_run=False)
        cmd = build_comfyui_command(profile, comfy_dir, port)
        child_env = _sanitized_child_env()
    pids = [pid for pid, _, _ in procs_info]
    for pid in pids:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15.0
    while pids and time.monotonic() < deadline and any(_pid_is_alive(p) for p in pids):
        time.sleep(0.3)
    for pid in pids:
        if _pid_is_alive(pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
    kill_deadline = time.monotonic() + 5.0
    while pids and time.monotonic() < kill_deadline and any(_pid_is_alive(p) for p in pids):
        time.sleep(0.2)
    url = f"http://127.0.0.1:{port}/system_stats"
    port_deadline = time.monotonic() + 5.0
    while time.monotonic() < port_deadline and _http_probe_ok(url, timeout_sec=0.5):
        time.sleep(0.3)
    if _http_probe_ok(url, timeout_sec=0.5):
        print(
            f"[bootstrap] error: port {port} still occupied after stopping ComfyUI; aborting",
            file=sys.stderr,
            flush=True,
        )
        return None
    proc = _spawn_process(cmd, log_path, child_env, daemon=True)
    print(f"[bootstrap] restarting ComfyUI (pid={proc.pid}) to load Drive custom_nodes", flush=True)
    if not _wait_for_http_ready(url, proc, log_path, timeout_sec=timeout_sec):
        return None
    return int(proc.pid)
def sync_gdrive_and_reload_comfy(
    args: argparse.Namespace,
    sync_dirs: list[str] | None,
    *,
    mydrive_root: str = "/content/drive/MyDrive",
    content_root: str = "/content",
    hf_home: str = DEFAULT_HF_HOME,
    rclone_conf_text: str | None = None,
) -> int:
    comfy_path = Path(args.comfy_dir)
    with _comfy_sync_lock(args.comfy_dir, dry_run=args.dry_run):
        nodes_dir = comfy_path / "custom_nodes"
        prev_nodes_names = (
            {p.name.lower() for p in nodes_dir.iterdir() if p.is_dir()}
            if nodes_dir.is_dir()
            else set()
        )
        try:
            sync_cfg = setup_gdrive_sync(
                gdrive_folder=args.gdrive_folder,
                sync_dirs=sync_dirs,
                comfy_dir=args.comfy_dir,
                content_root=content_root,
                mydrive_root=mydrive_root,
                rclone_conf_text=rclone_conf_text,
                dry_run=args.dry_run,
            )
            if sync_cfg is not None:
                _strip_rclone_secret_from_file(args.secrets_file, dry_run=args.dry_run)
        except RuntimeError as exc:
            print(f"[bootstrap] error: {exc}", file=sys.stderr, flush=True)
            return 1

        if sync_cfg is not None:
            # Zero-rclone cold/hot warehouse mode: all hot directories remain on local NVMe SSD.
            if not (comfy_path / "main.py").is_file():
                return 0
            active_dirs = _resolve_active_gdrive_sync_dirs(
                sync_dirs, gdrive_folder=args.gdrive_folder
            )
            if "custom_nodes" in active_dirs:
                print(
                    "[bootstrap] syncing Drive custom_nodes Python dependencies...",
                    flush=True,
                )
                install_comfy_persisted_node_deps(args.comfy_dir, dry_run=args.dry_run)
                install_cms_studio_bridge(args.comfy_dir, dry_run=args.dry_run)
                patch_comfy_custom_nodes(args.comfy_dir, dry_run=args.dry_run)
            if args.dry_run or not any(d in active_dirs for d in ("custom_nodes", "comfy_user")):
                return 0
            cur_nodes_names = (
                {p.name.lower() for p in nodes_dir.iterdir() if p.is_dir()}
                if nodes_dir.is_dir()
                else set()
            )
            pulled_new_nodes = bool(cur_nodes_names - prev_nodes_names)
            procs_info = _find_running_comfyui_procs(args.comfy_dir, args.comfy_port)
            is_running = bool(procs_info) or _http_probe_ok(
                f"http://127.0.0.1:{args.comfy_port}/system_stats", timeout_sec=1.5
            )
            if not is_running:
                return 0
            force_restart = bool(getattr(args, "restart_comfy", False))
            if force_restart or pulled_new_nodes:
                new_pid = _restart_comfyui_daemon(
                    args.comfy_dir, args.comfy_port, procs_info=procs_info
                )
                if new_pid is None:
                    return 1
                _write_comfy_gdrive_state(args.comfy_dir, args.comfy_port, new_pid)
                print(
                    f"[bootstrap] ComfyUI reloaded with Drive custom_nodes (pid={new_pid})",
                    flush=True,
                )
            return 0

        # Fallback: official Colab native drive.mount FUSE path when rclone is not configured.
        prev_nodes = _resolved_symlink_target(comfy_path / "custom_nodes")
        prev_user = _resolved_symlink_target(comfy_path / "user")
        gd_root = configure_gdrive_cache(
            args.gdrive_cache_dir,
            args.comfy_dir,
            gdrive_folder=args.gdrive_folder,
            sync_dirs=sync_dirs,
            dry_run=args.dry_run,
            mydrive_root=mydrive_root,
            content_root=content_root,
            hf_home=hf_home,
        )
        if gd_root is None or not (comfy_path / "main.py").is_file():
            return 0
        active_dirs = _resolve_active_gdrive_sync_dirs(
            sync_dirs, gdrive_folder=args.gdrive_folder
        )
        if "custom_nodes" in active_dirs:
            print(
                "[bootstrap] syncing Drive custom_nodes Python dependencies...",
                flush=True,
            )
            install_comfy_persisted_node_deps(args.comfy_dir, dry_run=args.dry_run)
            install_cms_studio_bridge(args.comfy_dir, dry_run=args.dry_run)
            patch_comfy_custom_nodes(args.comfy_dir, dry_run=args.dry_run)
        if args.dry_run or not any(d in active_dirs for d in ("custom_nodes", "comfy_user")):
            return 0
        new_nodes = _resolved_symlink_target(comfy_path / "custom_nodes")
        new_user = _resolved_symlink_target(comfy_path / "user")
        relinked = (
            (new_nodes is not None and new_nodes != prev_nodes)
            or (new_user is not None and new_user != prev_user)
        )
        procs_info = _find_running_comfyui_procs(args.comfy_dir, args.comfy_port)
        is_running = bool(procs_info) or _http_probe_ok(
            f"http://127.0.0.1:{args.comfy_port}/system_stats", timeout_sec=1.5
        )
        if not is_running:
            return 0
        state = _read_comfy_gdrive_state(args.comfy_dir, args.comfy_port)
        running_pid = procs_info[0][0] if procs_info else None
        state_matches = (
            state is not None
            and running_pid is not None
            and state.get("pid") == running_pid
            and state.get("custom_nodes") == new_nodes
            and state.get("comfy_user") == new_user
        )
        force_restart = bool(getattr(args, "restart_comfy", False))
        if force_restart or relinked or not state_matches:
            new_pid = _restart_comfyui_daemon(
                args.comfy_dir, args.comfy_port, procs_info=procs_info
            )
            if new_pid is None:
                return 1
            _write_comfy_gdrive_state(args.comfy_dir, args.comfy_port, new_pid)
            print(
                f"[bootstrap] ComfyUI reloaded with Drive custom_nodes (pid={new_pid})",
                flush=True,
            )
        return 0

def main(argv: list[str] | None = None) -> int:
    assert AUTO_UNASSIGN_GPU is False
    args = parse_args(argv)
    stage = str(getattr(args, "stage", "all") or "all")
    if stage == "gdrive-sync-daemon":
        return run_gdrive_sync_daemon(comfy_dir=args.comfy_dir)
    if stage == "gdrive-flush":
        res = run_gdrive_flush(
            comfy_dir=args.comfy_dir,
            include_models=bool(getattr(args, "include_models", False)),
            timeout_sec=float(getattr(args, "flush_timeout", 25.0)),
        )
        return 0 if (res.get("synced") or res.get("mode") == "disabled") else 1
    rclone_conf = load_secrets_file(
        args.secrets_file,
        dry_run=args.dry_run,
        unlink=(stage == "all"),
        migrate_to_cache=(stage != "all"),
    )
    models, engines = _parse_csv_items(args.models), set(_parse_csv_items(args.engines))
    sync_dirs = _parse_csv_items([args.gdrive_sync_dirs]) if args.gdrive_sync_dirs else None
    if stage == "gdrive-link":
        return sync_gdrive_and_reload_comfy(args, sync_dirs, rclone_conf_text=rclone_conf)
    profile = detect_gpu_arch()
    env_updates = configure_environment(profile, dry_run=args.dry_run)
    gds = _load_gdrive_sync_mod()
    drive_sync_active = False
    with _comfy_sync_lock(args.comfy_dir, dry_run=args.dry_run):
        if args.gdrive_folder:
            already_synced = bool(gds is not None and gds.is_drive_sync_active())
            try:
                cfg = setup_gdrive_sync(
                    gdrive_folder=args.gdrive_folder,
                    sync_dirs=sync_dirs,
                    comfy_dir=args.comfy_dir,
                    rclone_conf_text=rclone_conf,
                    pull_state=(not already_synced),
                    start_daemon=(not already_synced),
                    dry_run=args.dry_run,
                )
                if cfg is not None:
                    drive_sync_active = True
                    _strip_rclone_secret_from_file(args.secrets_file, dry_run=args.dry_run)
            except RuntimeError as exc:
                print(f"[bootstrap] warning: Drive cold/hot sync init failed: {exc}", flush=True)
        elif gds is not None and gds.is_drive_sync_active():
            drive_sync_active = True
        if not drive_sync_active:
            configure_gdrive_cache(
                args.gdrive_cache_dir, args.comfy_dir,
                gdrive_folder=args.gdrive_folder, sync_dirs=sync_dirs, dry_run=args.dry_run,
            )
    print(f"[bootstrap] arch={profile.arch_name} variant={resolve_gpu_variant(profile)} "
          f"vram_gb={profile.vram_gb:.1f} gpu={profile.gpu_name!r} "
          f"dtype={profile.dtype} hf_home={env_updates['HF_HOME']} stage={stage}", flush=True)
    if stage in {"all", "env"}:
        ensure_uv_and_hf_xet(dry_run=args.dry_run)
        install_torch_for_profile(profile, dry_run=args.dry_run)
    if stage == "env":
        ensure_ffmpeg(dry_run=args.dry_run)
        return 0
    manifest: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("hf_files", "hf_repos", "custom_nodes")}
    custom_llm_models: set[str] = set()
    llm_model_specs: list[dict[str, Any]] = []
    custom_tts_models: set[str] = set()
    tts_model_specs: list[dict[str, Any]] = []
    if args.comfy_manifest and Path(args.comfy_manifest).is_file():
        try:
            data = json.loads(Path(args.comfy_manifest).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in manifest:
                    manifest[k] = [x for x in (data.get(k) or []) if isinstance(x, dict)]
                for item in data.get("models") or []:
                    if not isinstance(item, dict):
                        continue
                    eng_name = str(item.get("engine") or "").strip().lower()
                    mid = str(item.get("id") or "").strip()
                    if eng_name == "llm" and mid:
                        custom_llm_models.add(mid)
                        llm_model_specs.append(item)
                    elif eng_name == "tts" and mid:
                        custom_tts_models.add(mid)
                        tts_model_specs.append(item)
                for item in data.get("tts_models") or []:
                    if (
                        isinstance(item, dict)
                        and (mid := str(item.get("id") or "").strip())
                        and mid not in custom_tts_models
                    ):
                        custom_tts_models.add(mid)
                        tts_model_specs.append(item)
        except (OSError, ValueError) as exc:
            print(f"[bootstrap] warning: invalid comfy manifest ignored: {exc}", flush=True)
    def _is_llm_model(mid: str) -> bool:
        return mid in LLM_MODELS or mid in custom_llm_models
    def _is_tts_model(mid: str) -> bool:
        return mid in TTS_MODELS or mid in custom_tts_models
    want_comfy = stage == "comfyui" or (
        stage == "all" and "comfyui" in engines and (
            not models or any(
                m in COMFY_MODELS or (not _is_tts_model(m) and not _is_llm_model(m))
                for m in models)))
    want_tts = stage == "tts" or (
        stage == "all" and "tts" in engines and (
            not models or any(_is_tts_model(m) for m in models)))
    want_llm = stage == "llm" or (
        stage == "all" and "llm" in engines and (
            not models or any(
                _is_llm_model(m) or (m not in COMFY_MODELS and not _is_tts_model(m))
                for m in models)))
    child_env, procs = _sanitized_child_env(), []
    reused_any = False
    def _launch(cmd: list[str], log: Path, url: str) -> None:
        nonlocal reused_any
        if args.dry_run:
            print(f"[bootstrap] exec: {' '.join(cmd)}", flush=True)
        elif args.daemon and _http_probe_ok(url, timeout_sec=1.5):
            reused_any = True
            print(f"[bootstrap] reusing already-running service at {url}", flush=True)
        else:
            procs.append((_spawn_process(cmd, log, child_env, args.daemon), url, log))
    if want_comfy:
        with _comfy_sync_lock(args.comfy_dir, dry_run=args.dry_run):
            ensure_ffmpeg(dry_run=args.dry_run)
            setup_comfyui(args.comfy_dir, dry_run=args.dry_run)
            if not drive_sync_active:
                configure_gdrive_cache(
                    args.gdrive_cache_dir, args.comfy_dir,
                    gdrive_folder=args.gdrive_folder, sync_dirs=sync_dirs, dry_run=args.dry_run,
                )
            install_comfy_custom_nodes(
                args.comfy_dir, manifest["custom_nodes"], dry_run=args.dry_run
            )
            install_cms_studio_bridge(args.comfy_dir, dry_run=args.dry_run)
            download_comfy_hf_files(args.comfy_dir, manifest["hf_files"], dry_run=args.dry_run)
            covered = {str(e.get("repo_id") or "").strip() for e in manifest["hf_files"]}
            download_comfy_hf_repos(
                args.comfy_dir, manifest["hf_repos"], covered, dry_run=args.dry_run
            )
            is_standalone_comfy = (
                want_comfy
                and not want_llm
                and not want_tts
                and not llm_model_specs
                and not tts_model_specs
                and (
                    args.dry_run
                    or (
                        not _http_probe_ok(
                            f"http://127.0.0.1:{args.llm_port}/health", timeout_sec=0.3
                        )
                        and not _http_probe_ok(
                            f"http://127.0.0.1:{args.tts_port}/health", timeout_sec=0.3
                        )
                    )
                )
            )
            comfy_cmd = build_comfyui_command(
                profile,
                args.comfy_dir,
                args.comfy_port,
                standalone=is_standalone_comfy,
            )
            comfy_log = Path("/content/comfyui.log")
            comfy_url = f"http://127.0.0.1:{args.comfy_port}/system_stats"
            if args.dry_run:
                print(f"[bootstrap] exec: {' '.join(comfy_cmd)}", flush=True)
            elif args.daemon and _http_probe_ok(comfy_url, timeout_sec=1.5):
                reused_any = True
                print(f"[bootstrap] reusing already-running service at {comfy_url}", flush=True)
            else:
                comfy_proc = _spawn_process(comfy_cmd, comfy_log, child_env, args.daemon)
                if args.daemon:
                    if not _wait_for_http_ready(
                        comfy_url, comfy_proc, comfy_log, timeout_sec=180.0
                    ):
                        return 1
                    _write_comfy_gdrive_state(args.comfy_dir, args.comfy_port, comfy_proc.pid)
                    reused_any = True
                else:
                    procs.append((comfy_proc, comfy_url, comfy_log))
    tts_models, tts_log = [], Path("/content/tts_worker.log")
    if want_tts:
        tts_models = (
            [m for m in models if _is_tts_model(m)]
            or [str(s["id"]) for s in tts_model_specs if s.get("id")]
            or ["qwen3-tts"]
        )
        setup_tts_worker_deps(tts_models, tts_model_specs=tts_model_specs, dry_run=args.dry_run)
        tts_manifest_arg = (
            args.comfy_manifest
            if args.comfy_manifest and (args.dry_run or Path(args.comfy_manifest).is_file())
            else None
        )
        _launch(
            build_tts_worker_command(args.tts_worker_path, args.tts_port, tts_manifest_arg),
            tts_log,
            f"http://127.0.0.1:{args.tts_port}/health",
        )
    llm_models, llm_log = [], Path("/content/llm_worker.log")
    if want_llm:
        known_llm = [m for m in models if _is_llm_model(m)]
        llm_models = (
            known_llm
            or [m for m in models if m not in COMFY_MODELS and m not in TTS_MODELS]
            or [str(s["id"]) for s in llm_model_specs if s.get("id")]
            or ["qwen3-8b-instruct"]
        )
        spec_by_id = {str(s.get("id") or ""): s for s in llm_model_specs}
        need_llama_server = any(
            str(s.get("backend") or "").strip().lower() == "llama_server"
            for s in llm_model_specs
        )
        llama_server_rel = next(
            (
                str(s.get("llama_server_release") or "").strip()
                for s in llm_model_specs
                if str(s.get("llama_server_release") or "").strip()
            ),
            DEFAULT_LLAMA_SERVER_RELEASE,
        )
        need_gguf = any(
            (
                str(spec_by_id.get(m, {}).get("backend") or "").strip().lower() != "llama_server"
                and (
                    "gguf" in m.lower()
                    or str(spec_by_id.get(m, {}).get("format") or "").lower() == "gguf"
                )
            )
            for m in llm_models
        )
        setup_llm_worker_deps(
            llm_models,
            gguf_needed=need_gguf,
            llama_server_needed=need_llama_server,
            llama_server_release=llama_server_rel,
            dry_run=args.dry_run,
        )
        manifest_arg = (
            args.comfy_manifest
            if args.comfy_manifest and (args.dry_run or Path(args.comfy_manifest).is_file())
            else None
        )
        _launch(build_llm_worker_command(args.llm_worker_path, args.llm_port, manifest_arg),
                llm_log, f"http://127.0.0.1:{args.llm_port}/health")
    if args.dry_run or (not procs and not reused_any):
        return 0
    if args.daemon:
        if not all(_wait_for_http_ready(u, p, lp, timeout_sec=180.0) for p, u, lp in procs):
            return 1
        if args.warmup:
            if want_tts and not _warmup_tts_models(
                args.tts_port,
                tts_models,
                tts_log,
                timeout_sec=30.0,
                model_specs=tts_model_specs or None,
                background=True,
            ):
                return 1
            if want_llm and not _warmup_worker_models(
                args.llm_port,
                llm_models,
                llm_log,
                label="LLM",
                timeout_sec=30.0,
                model_specs=llm_model_specs or None,
                background=True,
            ):
                return 1
        return 0
    def _handle_signal(_s: int, _f: object) -> None:
        for proc, _u, _l in procs:
            if proc.poll() is None:
                proc.terminate()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _handle_signal)
    return max((proc.wait() for proc, _u, _l in procs), default=0)

if __name__ == "__main__":
    raise SystemExit(main())
