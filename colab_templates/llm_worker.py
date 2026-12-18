#!/usr/bin/env python3
"""Resident in-VRAM multi-backend LLM HTTP worker for Colab Model Studio."""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import http.client
import importlib.util
import inspect
import io
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

BUILTIN_LLM_REPOS: dict[str, str] = {
    "qwen3-8b-instruct": "Qwen/Qwen3-8B",
    "qwen3-32b-gguf": "Qwen/Qwen3-32B-GGUF",
    "qwen2.5-vl-7b-instruct": "Qwen/Qwen2.5-VL-7B-Instruct",
    "deepseek-r1-distill-32b-gguf": "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
    "gemma-3-27b-it-gguf": "google/gemma-3-27b-it-qat-q4_0-gguf",
}
MAX_LOADED_MODELS = max(1, int(os.environ.get("LLM_MAX_LOADED_MODELS", "1")))
_TOOL_CALL_RE: re.Pattern[str] = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_SECONDARY_SHARD_RE: re.Pattern[str] = re.compile(r"-(?!00001-of-)\d{5}-of-\d{5}\.gguf$", re.I)
_SPLIT_SHARD1_RE: re.Pattern[str] = re.compile(r"-00001-of-(\d{5})\.gguf$", re.I)
DEFAULT_LLAMA_SERVER_RELEASE = "b13069"
DEFAULT_LLAMA_SERVER_BIN_DIR = "/content/llama_cpp_bin"
DEFAULT_LLAMA_SERVER_PID_DIR = str(Path(tempfile.gettempdir()) / "cms_llama_server_pids")
PR_SET_PDEATHSIG = 1

_CACHE_LOCK = threading.Lock()
_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()
_METRICS_LOCK = threading.Lock()
_SPAWNER_LOCK = threading.Lock()
_SPAWNER_QUEUE: (
    queue.Queue[tuple[Callable[[], Any], queue.Queue[tuple[bool, Any]]]] | None
) = None
_SPAWNER_THREAD: threading.Thread | None = None
_PREV_CPU: tuple[int, int] | None = None
_ACTIVE_REQUESTS = 0
_WARMUP_STATE: dict[str, Any] = {
    "status": "idle",
    "loading_model": None,
    "pending_models": [],
    "error": None,
}
_MODEL_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MODEL_SPECS: dict[str, dict[str, Any]] = {}


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(..., min_length=1)
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    stream: bool = Field(default=False)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=1.0, ge=0.0, le=1.0)
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None


def _sampling_params(req: ChatCompletionRequest) -> tuple[float, float, int | None]:
    temp = 0.7 if req.temperature is None else req.temperature
    top_p = 1.0 if req.top_p is None else req.top_p
    max_toks = req.max_completion_tokens or req.max_tokens
    return temp, top_p, max_toks


class WarmupRequest(BaseModel):
    models: list[str] = Field(default_factory=list)
    model: str | None = Field(default=None)
    model_specs: dict[str, dict[str, Any]] | list[dict[str, Any]] | None = Field(default=None)
    background: bool = Field(default=False)


class UnloadRequest(BaseModel):
    model: str | None = Field(default=None)
    force: bool = Field(default=False)


def _torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def _empty_cuda_cache() -> None:
    gc.collect()
    if (t := _torch()) and t.cuda.is_available():
        t.cuda.empty_cache()


def _max_loaded_models() -> int:
    return max(1, int(os.environ.get("LLM_MAX_LOADED_MODELS", str(MAX_LOADED_MODELS))))


_ENTRY_COND = threading.Condition(_CACHE_LOCK)


def _cache_get(key: str, *, acquire: bool = False) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        if (val := _MODEL_CACHE.get(key)) is not None:
            _MODEL_CACHE.move_to_end(key)
            if acquire:
                val["_refs"] = int(val.get("_refs") or 0) + 1
        return val


def _release_entry(entry: dict[str, Any] | None) -> None:
    if entry is None:
        return
    should_close = False
    with _CACHE_LOCK:
        cur_refs = max(0, int(entry.get("_refs") or 0) - 1)
        entry["_refs"] = cur_refs
        if cur_refs == 0:
            _ENTRY_COND.notify_all()
            if entry.get("_evicted") and not entry.get("_closed"):
                entry["_closed"] = True
                should_close = True
    if should_close:
        _close_cache_entry(entry)
        _empty_cuda_cache()


def _llama_pid_dir() -> Path:
    raw = os.environ.get("LLM_LLAMA_SERVER_PID_DIR", DEFAULT_LLAMA_SERVER_PID_DIR).strip()
    return Path(raw or DEFAULT_LLAMA_SERVER_PID_DIR)


def _record_llama_server_pid(pid: int, internal_port: int, server_bin: Path) -> None:
    if pid <= 0:
        return
    with suppress(OSError):
        pdir = _llama_pid_dir()
        pdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": int(pid),
            "internal_port": int(internal_port),
            "owner_pid": os.getpid(),
            "server_bin": str(server_bin),
            "started_at": datetime.now(UTC).isoformat(),
        }
        tmp = pdir / f".{pid}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
        os.replace(tmp, pdir / f"{pid}.json")


def _remove_llama_server_pid(pid: int | None) -> None:
    if not pid or pid <= 0:
        return
    with suppress(OSError):
        (_llama_pid_dir() / f"{int(pid)}.json").unlink(missing_ok=True)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        with suppress(OSError, ValueError):
            txt = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen != -1 and txt[rparen + 2 : rparen + 3] == "Z":
                return False
    return True


def _pid_matches_llama_server(pid: int, expected_bin: str = "") -> bool:
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.is_file():
        return True
    try:
        raw = cmdline_path.read_bytes().decode("utf-8", errors="ignore")
    except OSError:
        return False
    if not raw:
        return False
    bin_name = Path(expected_bin).name if expected_bin else "llama-server"
    return "llama-server" in raw or (bool(bin_name) and bin_name in raw)


def _terminate_pid_tree(pid: int, *, grace_sec: float = 3.0) -> None:
    if not _is_pid_alive(pid):
        return
    pgid: int | None = None
    with suppress(OSError, ProcessLookupError):
        cand_pgid = os.getpgid(pid)
        if cand_pgid == pid:
            pgid = cand_pgid
    if pgid is not None:
        with suppress(OSError, ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
    with suppress(OSError, ProcessLookupError):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.05, grace_sec)
    while time.monotonic() < deadline and _is_pid_alive(pid):
        time.sleep(0.05)
    if _is_pid_alive(pid):
        if pgid is not None:
            with suppress(OSError, ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
        with suppress(OSError, ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _cleanup_stale_llama_servers(*, include_self_owned: bool = False) -> list[int]:
    """Reap orphaned llama-server processes recorded in PID files from crashed/reloaded workers."""
    pdir = _llama_pid_dir()
    if not pdir.is_dir():
        return []
    reaped: list[int] = []
    my_pid = os.getpid()
    for pfile in sorted(pdir.glob("*.json")):
        try:
            meta = json.loads(pfile.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            with suppress(OSError):
                pfile.unlink(missing_ok=True)
            continue
        if not isinstance(meta, dict):
            with suppress(OSError):
                pfile.unlink(missing_ok=True)
            continue
        pid = int(meta.get("pid") or 0)
        owner_pid = int(meta.get("owner_pid") or 0)
        expected_bin = str(meta.get("server_bin") or "")
        if pid <= 1 or not _is_pid_alive(pid):
            with suppress(OSError):
                pfile.unlink(missing_ok=True)
            continue
        should_reap = (include_self_owned and owner_pid == my_pid) or (
            owner_pid != my_pid and (owner_pid <= 1 or not _is_pid_alive(owner_pid))
        )
        if not should_reap:
            continue
        if _pid_matches_llama_server(pid, expected_bin):
            _terminate_pid_tree(pid)
            reaped.append(pid)
        with suppress(OSError):
            pfile.unlink(missing_ok=True)
    return reaped


def _make_pdeathsig_preexec(expected_ppid: int) -> Callable[[], None] | None:
    """Return Linux preexec_fn setting PR_SET_PDEATHSIG(SIGKILL) so children die with parent."""
    if not sys.platform.startswith("linux"):
        return None

    def _preexec() -> None:
        with suppress(Exception):
            import ctypes

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
            if os.getppid() != expected_ppid:
                os.kill(os.getpid(), signal.SIGKILL)

    return _preexec


def _run_on_immortal_spawner(fn: Callable[[], Any]) -> Any:
    """Fork long-lived child daemons from a non-exiting thread.

    Linux ``PR_SET_PDEATHSIG`` triggers when the *thread* that called ``fork()`` exits.
    Spawning ``llama-server`` from a persistent daemon thread keeps it alive after short-lived
    warmup/HTTP worker threads finish, while still delivering ``SIGKILL`` immediately if the
    ``llm_worker.py`` process itself crashes or receives ``SIGKILL``.
    """
    global _SPAWNER_QUEUE, _SPAWNER_THREAD
    with _SPAWNER_LOCK:
        if _SPAWNER_THREAD is None or not _SPAWNER_THREAD.is_alive() or _SPAWNER_QUEUE is None:
            q: queue.Queue[tuple[Callable[[], Any], queue.Queue[tuple[bool, Any]]]] = (
                queue.Queue()
            )
            _SPAWNER_QUEUE = q

            def _loop() -> None:
                while True:
                    job_fn, reply_q = q.get()
                    try:
                        reply_q.put((True, job_fn()))
                    except BaseException as exc:
                        reply_q.put((False, exc))

            t = threading.Thread(target=_loop, name="cms-llama-spawner", daemon=True)
            t.start()
            _SPAWNER_THREAD = t
        work_q = _SPAWNER_QUEUE

    reply: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
    work_q.put((fn, reply))
    ok, payload = reply.get()
    if ok:
        return payload
    raise payload


def _close_cache_entry(entry: dict[str, Any]) -> None:
    entry["_closed"] = True
    entry_close = entry.get("close")
    if callable(entry_close):
        with suppress(Exception):
            entry_close()
    proc = entry.get("proc")
    proc_pid = getattr(proc, "pid", None)
    if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
        if isinstance(proc_pid, int) and proc_pid > 1:
            with suppress(OSError, ProcessLookupError):
                if os.getpgid(proc_pid) == proc_pid:
                    os.killpg(proc_pid, signal.SIGTERM)
        with suppress(Exception):
            proc.terminate()
            proc.wait(timeout=5)
        if getattr(proc, "poll", lambda: 0)() is None:
            if isinstance(proc_pid, int) and proc_pid > 1:
                with suppress(OSError, ProcessLookupError):
                    if os.getpgid(proc_pid) == proc_pid:
                        os.killpg(proc_pid, signal.SIGKILL)
            with suppress(Exception):
                proc.kill()
                proc.wait(timeout=3)
    if isinstance(proc_pid, int):
        _remove_llama_server_pid(proc_pid)
    model = entry.get("model")
    close_fn = getattr(model, "close", None)
    if callable(close_fn):
        with suppress(Exception):
            close_fn()


def _retire_evicted_entry(old: dict[str, Any], *, wait_timeout_sec: float = 30.0) -> bool:
    """Wait for active readers on an evicted model entry to finish before closing it."""
    deadline = time.monotonic() + max(0.0, float(wait_timeout_sec))
    with _CACHE_LOCK:
        old["_evicted"] = True
        while int(old.get("_refs") or 0) > 0:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            _ENTRY_COND.wait(timeout=min(rem, 0.5))
        if old.get("_closed"):
            return False
        old["_closed"] = True
    _close_cache_entry(old)
    return True


def _evict_for_new_model(key: str) -> None:
    to_retire: list[dict[str, Any]] = []
    limit = _max_loaded_models()
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return
        while len(_MODEL_CACHE) >= limit:
            _, old = _MODEL_CACHE.popitem(last=False)
            old["_evicted"] = True
            to_retire.append(old)
    closed_any = False
    for old in to_retire:
        if _retire_evicted_entry(old):
            closed_any = True
    if closed_any:
        _empty_cuda_cache()


def _cache_put(key: str, entry: dict[str, Any], *, acquire: bool = False) -> dict[str, Any]:
    to_retire: list[dict[str, Any]] = []
    limit = _max_loaded_models()
    with _CACHE_LOCK:
        entry.setdefault("_refs", 0)
        entry["_evicted"] = False
        entry["_closed"] = False
        if acquire:
            entry["_refs"] = int(entry.get("_refs") or 0) + 1
        if key in _MODEL_CACHE:
            old = _MODEL_CACHE[key]
            if old is not entry:
                old["_evicted"] = True
                to_retire.append(old)
            _MODEL_CACHE[key] = entry
            _MODEL_CACHE.move_to_end(key)
        else:
            while len(_MODEL_CACHE) >= limit:
                _, old = _MODEL_CACHE.popitem(last=False)
                old["_evicted"] = True
                to_retire.append(old)
            _MODEL_CACHE[key] = entry
    closed_any = False
    for old in to_retire:
        if _retire_evicted_entry(old):
            closed_any = True
    if closed_any:
        _empty_cuda_cache()
    return entry


def _register_model_specs(
    specs: dict[str, dict[str, Any]] | list[dict[str, Any]] | None,
) -> None:
    if not specs:
        return
    with _CACHE_LOCK:
        if isinstance(specs, dict):
            for model_id, spec in specs.items():
                if isinstance(spec, dict):
                    _MODEL_SPECS[model_id.strip()] = spec
        elif isinstance(specs, list):
            for spec in specs:
                if isinstance(spec, dict) and (mid := str(spec.get("id") or "").strip()):
                    _MODEL_SPECS[mid] = spec


def _resolve_model_target(model_id: str) -> tuple[str, str, bool, str | None]:
    raw_id = model_id.strip()
    norm = raw_id.lower()
    with _CACHE_LOCK:
        spec = _MODEL_SPECS.get(raw_id) or _MODEL_SPECS.get(norm) or {}
    repo_id = str(spec.get("hf_repo") or spec.get("repo_id") or "").strip()
    if not repo_id:
        repo_id = BUILTIN_LLM_REPOS.get(norm, "")
    if not repo_id and "/" in raw_id:
        repo_id = raw_id
    if not repo_id:
        raise HTTPException(status_code=400, detail=f"Unsupported LLM model '{model_id}'")
    gguf_file = str(spec.get("gguf_file") or spec.get("filename") or "").strip() or None
    is_gguf = bool(
        gguf_file
        or spec.get("format") == "gguf"
        or norm.endswith("-gguf")
        or "gguf" in repo_id.lower()
    )
    return raw_id, repo_id, is_gguf, gguf_file


def _load_manifest_file(manifest_path: str | None) -> None:
    if not manifest_path:
        return
    p = Path(manifest_path)
    if not p.is_file():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[llm_worker] warning: failed to read manifest {p}: {exc}", flush=True)
        return
    if isinstance(data, dict) and (models := data.get("models")):
        _register_model_specs(models)


def _is_aux_gguf(filename: str) -> bool:
    low = filename.lower().replace("\\", "/")
    base = Path(low).name
    return (
        "mmproj" in low
        or low.startswith(("mtp/", "ngram/"))
        or "/mtp/" in low
        or "/ngram/" in low
        or base.startswith(("mtp-", "mtp_"))
        or "-ngram-" in base
        or "engram" in base
        or "-lora" in base
        or "_lora" in base
        or base.endswith("lora.gguf")
    )


def _select_gguf_file(repo_id: str, preferred: str | None) -> str | None:
    if preferred:
        return preferred
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=503, detail=f"huggingface_hub not installed: {exc}"
        ) from exc
    files = [
        f
        for f in HfApi().list_repo_files(repo_id=repo_id)
        if f.lower().endswith(".gguf") and not _is_aux_gguf(f)
    ]
    if not files:
        return None
    primary = [f for f in files if not _SECONDARY_SHARD_RE.search(f)]
    candidates = primary or files
    for hint in ("q4_k_m", "q4_0", "q4_k_s", "q5_k_m", "q8_0"):
        for fn in candidates:
            if hint in fn.lower():
                return fn
    return sorted(candidates)[0]


def _parse_bool_flag(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    raw = str(val).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int_opt(val: Any, default: int, *, minimum: int | None = None) -> int:
    if val is None or val == "":
        out = default
    else:
        try:
            out = int(val)
        except (TypeError, ValueError):
            out = default
    return max(minimum, out) if minimum is not None else out


_GGML_TYPE_FALLBACKS: dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "bf16": 30,
}


def _resolve_ggml_type(llama_mod: Any, raw: Any) -> tuple[int | None, str | None]:
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw, str(raw)
    name = str(raw).strip().lower()
    if not name or name in ("none", "auto", "default"):
        return None, None
    if name.isdigit():
        return int(name), name
    attr = f"GGML_TYPE_{name.upper()}"
    val = getattr(llama_mod, attr, None)
    if isinstance(val, int):
        return val, name
    if name in _GGML_TYPE_FALLBACKS:
        return _GGML_TYPE_FALLBACKS[name], name
    return None, None


def _resolve_gguf_runtime_config(spec: dict[str, Any]) -> dict[str, Any]:
    env_ctx = os.environ.get("LLM_N_CTX")
    n_ctx = _parse_int_opt(
        spec.get("n_ctx") if spec.get("n_ctx") is not None else env_ctx,
        16384,
        minimum=512,
    )
    env_ngl = os.environ.get("LLM_N_GPU_LAYERS")
    n_gpu_layers = _parse_int_opt(
        spec.get("n_gpu_layers") if spec.get("n_gpu_layers") is not None else env_ngl,
        -1,
    )
    env_batch = os.environ.get("LLM_N_BATCH")
    n_batch = min(
        n_ctx,
        _parse_int_opt(
            spec.get("n_batch") if spec.get("n_batch") is not None else env_batch,
            512,
            minimum=64,
        ),
    )
    default_fa = os.environ.get("SKIP_FLASH_ATTN", "0") != "1"
    fa_raw = spec.get("flash_attn")
    if fa_raw is None:
        fa_raw = os.environ.get("LLM_FLASH_ATTN")
    flash_attn = _parse_bool_flag(fa_raw, default_fa)
    kv_default = "q8_0" if flash_attn else None
    kv_base = spec.get("kv_cache_type") or os.environ.get("LLM_KV_CACHE_TYPE") or kv_default
    type_k = spec.get("type_k") or os.environ.get("LLM_TYPE_K") or kv_base
    type_v = spec.get("type_v") or os.environ.get("LLM_TYPE_V") or kv_base
    swa_raw = spec.get("swa_full")
    if swa_raw is None:
        swa_raw = os.environ.get("LLM_SWA_FULL")
    swa_full = _parse_bool_flag(swa_raw, False)
    return {
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "n_batch": n_batch,
        "flash_attn": flash_attn,
        "swa_full": swa_full,
        "type_k": type_k if flash_attn else None,
        "type_v": type_v if flash_attn else None,
    }


def _ctx_candidates(requested_ctx: int) -> list[int]:
    cands = [requested_ctx]
    for step in (98304, 65536, 32768, 16384, 8192):
        if step < requested_ctx:
            cands.append(step)
    return cands


def _load_gguf_model(
    repo_id: str,
    gguf_file: str,
    cache_dir: str | None,
    spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        import llama_cpp  # type: ignore[import-not-found]
        from llama_cpp import Llama  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"llama_cpp not installed: {exc}") from exc
    local_path = str(_locate_or_download_gguf_asset(repo_id, gguf_file, cache_dir))
    cfg = _resolve_gguf_runtime_config(spec or {})
    try:
        params = inspect.signature(Llama.__init__).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, accepts_var_kw = {}, True

    def _supports(param_name: str) -> bool:
        return accepts_var_kw or param_name in params

    tk_int, tk_label = _resolve_ggml_type(llama_cpp, cfg["type_k"])
    tv_int, tv_label = _resolve_ggml_type(llama_cpp, cfg["type_v"])

    attempts: list[tuple[int, bool, int | None, str | None, int | None, str | None]] = [
        (ctx, bool(cfg["flash_attn"]), tk_int, tk_label, tv_int, tv_label)
        for ctx in _ctx_candidates(int(cfg["n_ctx"]))
    ]
    if cfg["flash_attn"]:
        attempts.append((attempts[-1][0], False, None, None, None, None))

    last_err = "unknown error"
    use_swa_full = bool(cfg["swa_full"])
    for cand_ctx, use_fa, cand_tk, cand_tk_lbl, cand_tv, cand_tv_lbl in attempts:
        cand_batch = min(int(cfg["n_batch"]), cand_ctx)
        kwargs: dict[str, Any] = {
            "model_path": local_path,
            "n_gpu_layers": int(cfg["n_gpu_layers"]),
            "n_ctx": cand_ctx,
            "verbose": False,
        }
        if _supports("n_batch"):
            kwargs["n_batch"] = cand_batch
        if _supports("flash_attn"):
            kwargs["flash_attn"] = use_fa
        if _supports("swa_full"):
            kwargs["swa_full"] = use_swa_full
        if use_fa and cand_tk is not None and _supports("type_k"):
            kwargs["type_k"] = cand_tk
        if use_fa and cand_tv is not None and _supports("type_v"):
            kwargs["type_v"] = cand_tv
        try:
            llm = Llama(**kwargs)
            print(
                f"[llm_worker] loaded {gguf_file} n_ctx={cand_ctx} n_batch={cand_batch} "
                f"flash_attn={use_fa} swa_full={use_swa_full} "
                f"type_k={cand_tk_lbl or 'f16'} type_v={cand_tv_lbl or 'f16'}",
                flush=True,
            )
            return {
                "backend": "gguf",
                "model": llm,
                "repo_id": repo_id,
                "gguf_file": gguf_file,
                "n_ctx": cand_ctx,
                "n_batch": cand_batch,
                "flash_attn": use_fa,
                "swa_full": use_swa_full,
                "type_k": cand_tk_lbl or "f16",
                "type_v": cand_tv_lbl or "f16",
            }
        except (ValueError, RuntimeError) as exc:
            last_err = str(exc)
            print(
                f"[llm_worker] warning: load failed for {gguf_file} "
                f"(n_ctx={cand_ctx}, flash_attn={use_fa}, swa_full={use_swa_full}): {last_err}",
                flush=True,
            )
            if exc.__traceback__ is not None:
                traceback.clear_frames(exc.__traceback__)
            del exc
            _empty_cuda_cache()
            gc.collect()
    raise HTTPException(
        status_code=503,
        detail=f"Failed to initialize GGUF model '{gguf_file}': {last_err}",
    )


def _load_gdrive_sync_mod() -> Any | None:
    cached = sys.modules.get("cms_gdrive_sync")
    if cached is not None:
        return cached
    for cand in (
        Path(__file__).resolve().with_name("cms_gdrive_sync.py"),
        Path("/content/cms_gdrive_sync.py"),
    ):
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


def _load_transformers_model(repo_id: str, cache_dir: str | None) -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"transformers/torch missing: {exc}") from exc
    if torch.cuda.is_available():
        dtype = torch.float16 if os.environ.get("DISABLE_BF16", "0") == "1" else torch.bfloat16
    else:
        dtype = torch.float32

    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if gds is not None else None
    load_target = repo_id
    pulled_from_drive = False
    if gds is not None and sync_cfg is not None and _is_writable_content_dir():
        owner, repo = gds.sanitize_repo_parts(repo_id)
        local_repo_dir = Path("/content/llm_models/transformers") / owner / repo
        if (local_repo_dir / "config.json").is_file():
            load_target = str(local_repo_dir)
            pulled_from_drive = True
        else:
            pulled = gds.pull_hf_repo_from_drive(
                sync_cfg,
                repo_id,
                category="llm_transformers",
                local_dir=local_repo_dir,
                required_marker="config.json",
            )
            if pulled is not None and (pulled / "config.json").is_file():
                load_target = str(pulled)
                pulled_from_drive = True

    cfg = transformers.AutoConfig.from_pretrained(
        load_target, cache_dir=cache_dir, trust_remote_code=True
    )
    is_vlm = "vl" in repo_id.lower() or hasattr(cfg, "vision_config")
    if is_vlm:
        processor = transformers.AutoProcessor.from_pretrained(
            load_target, cache_dir=cache_dir, trust_remote_code=True
        )
        vlm_cls = (
            getattr(transformers, "AutoModelForImageTextToText", None)
            or transformers.AutoModelForVision2Seq
        )
        model = vlm_cls.from_pretrained(
            load_target,
            torch_dtype=dtype,
            device_map="auto",
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        result = {"backend": "vlm", "model": model, "processor": processor, "repo_id": repo_id}
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            load_target, cache_dir=cache_dir, trust_remote_code=True
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            load_target,
            torch_dtype=dtype,
            device_map="auto",
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        result = {
            "backend": "transformers",
            "model": model,
            "tokenizer": tokenizer,
            "repo_id": repo_id,
        }
    if not pulled_from_drive and gds is not None and sync_cfg is not None:
        with suppress(Exception):
            gds.enqueue_hf_repo_backup(repo_id, category="llm_transformers", cache_dir=cache_dir)
    return result


def _is_local_port_occupied(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _find_free_local_port() -> int:
    env_port = os.environ.get("LLM_LLAMA_SERVER_INTERNAL_PORT", "").strip()
    if env_port.isdigit():
        return int(env_port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_gguf_pointer_stub(path: Path, *, max_hops: int = 4) -> tuple[Path, bool]:
    """Dereference Google Drive FUSE pseudo-symlink text stubs (e.g. ``../../blobs/ce/...``).

    On Google Drive ``drivefs``, Hugging Face 1.x blob symlinks can materialize as ~79-byte
    regular text files whose content is the relative symlink target path. Passing such a stub
    to ``llama-server`` or ``llama_cpp`` fails with ``invalid magic characters: '../.'``.

    Returns ``(resolved_path, is_broken_stub)``.
    """
    cur = path
    for _ in range(max_hops):
        try:
            cur = cur.resolve()
        except OSError:
            return cur, False
        if not cur.is_file():
            return cur, False
        try:
            sz = cur.stat().st_size
        except OSError:
            return cur, False
        if sz >= 4096:
            return cur, False
        try:
            raw = cur.read_bytes()
        except OSError:
            return cur, False
        if raw.startswith(b"GGUF") or b"\x00" in raw:
            return cur, False
        rel = raw.decode("utf-8", errors="ignore").strip()
        if not rel or "\n" in rel or "\r" in rel:
            return cur, False
        if not (rel.startswith(("../", "./", "/", "blobs/")) or "/blobs/" in rel):
            return cur, False
        target = (cur.parent / rel).resolve()
        if target == cur or not target.is_file():
            return cur, True
        if not cur.is_symlink():
            with suppress(OSError):
                if target.stat().st_size >= 4096:
                    tmp_link = cur.with_name(f".{cur.name}.{os.getpid()}.lnk")
                    try:
                        tmp_link.unlink(missing_ok=True)
                        tmp_link.symlink_to(rel)
                        os.replace(tmp_link, cur)
                    except OSError:
                        with suppress(OSError):
                            tmp_link.unlink(missing_ok=True)
        cur = target
    return cur, False


def _is_gdrive_path(path: Path) -> bool:
    gdrive_root = os.environ.get("CMS_GDRIVE_ROOT", "/content/drive").strip().rstrip("/")
    if not gdrive_root:
        return False
    try:
        real = os.path.realpath(str(path))
    except OSError:
        real = str(path)
    return real == gdrive_root or real.startswith(gdrive_root + "/")


def _repo_stage_slug(repo_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", (repo_id or "").strip()).strip("._-")
    return clean[:80]


def _stage_gdrive_gguf_to_local_ssd(
    src: Path, *, basename: str, local_dir: Path | None = None, repo_id: str = ""
) -> Path:
    """Copy a Google Drive FUSE GGUF shard onto local NVMe SSD to avoid FUSE mmap stalls."""
    if os.environ.get("LLM_STAGE_GDRIVE_TO_LOCAL", "1").strip() == "0":
        return src
    if not _is_gdrive_path(src):
        return src
    base_dir = local_dir or Path("/content/llm_models")
    slug = _repo_stage_slug(repo_id) if local_dir is None else ""
    target_dir = (base_dir / slug) if slug else base_dir
    if local_dir is None and not _is_writable_content_dir():
        return src
    try:
        src_real = src.resolve()
        src_size = src_real.stat().st_size
    except OSError:
        return src
    if src_size < 1_000_000 and local_dir is None:
        return src
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / basename
    try:
        if dst.is_file() and not dst.is_symlink() and dst.stat().st_size == src_size:
            return dst
        free_bytes = shutil.disk_usage(str(target_dir)).free
        min_headroom = 8 * 1024 * 1024 * 1024 if local_dir is None else 0
        if free_bytes < src_size + min_headroom:
            print(
                f"[llm_worker] skip local SSD staging for {basename}: "
                f"free={free_bytes / 1e9:.1f}GB < needed={(src_size + min_headroom) / 1e9:.1f}GB",
                flush=True,
            )
            return src
        part = target_dir / f".{basename}.{os.getpid()}.part"
        t0 = time.monotonic()
        copied = 0
        try:
            with src_real.open("rb") as in_f, part.open("wb") as out_f:
                while chunk := in_f.read(8 * 1024 * 1024):
                    out_f.write(chunk)
                    copied += len(chunk)
            os.replace(part, dst)
        except BaseException:
            with suppress(OSError):
                part.unlink(missing_ok=True)
            raise
        dt = max(time.monotonic() - t0, 0.01)
        print(
            f"[llm_worker] staged GDrive GGUF -> local SSD: {dst} "
            f"({copied / 1e9:.2f}GB in {dt:.1f}s, {copied / 1e6 / dt:.0f}MB/s)",
            flush=True,
        )
        return dst
    except OSError as exc:
        print(f"[llm_worker] warning: local SSD staging failed for {basename}: {exc}", flush=True)
        return src


def _locate_or_download_gguf_asset(
    repo_id: str, filename: str, cache_dir: str | None
) -> Path:
    basename = Path(filename).name
    slug = _repo_stage_slug(repo_id)
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if gds is not None else None

    search_candidates: list[Path] = []
    organized_local_dest: Path | None = None
    if gds is not None:
        owner, repo = gds.sanitize_repo_parts(repo_id)
        rel_fn = gds.sanitize_rel_subpath(filename)
        use_custom_cache = bool(cache_dir and not str(cache_dir).startswith("/content"))
        llm_base = (
            Path(cache_dir) / "_cms_llm_models"
            if (use_custom_cache and cache_dir)
            else (
                Path("/content/llm_models")
                if _is_writable_content_dir()
                else Path(cache_dir or tempfile.gettempdir()) / "_cms_llm_models"
            )
        )
        organized_local_dest = llm_base / owner / repo / rel_fn
        search_candidates.append(organized_local_dest)
        search_candidates.append(llm_base / owner / repo / basename)
    if slug and not (cache_dir and not str(cache_dir).startswith("/content")):
        search_candidates.append(Path("/content/llm_models") / slug / basename)
    if sync_cfg is None:
        search_candidates.append(
            Path("/content/drive/MyDrive/ColabStudio/hf_cache/gguf") / basename
        )
    if cache_dir:
        search_candidates.append(Path(cache_dir) / "gguf" / basename)

    for cand in search_candidates:
        if cand.is_file():
            resolved, broken = _resolve_gguf_pointer_stub(cand)
            if not broken and resolved.is_file() and resolved.stat().st_size > 1_000_000:
                return _stage_gdrive_gguf_to_local_ssd(
                    resolved, basename=basename, repo_id=repo_id
                )

    # Zero-FUSE Google Drive cold warehouse probe (organized models/llm/gguf + legacy)
    if gds is not None and sync_cfg is not None and organized_local_dest is not None:
        pulled = gds.find_and_stage_gguf_from_drive(
            sync_cfg, repo_id, filename, organized_local_dest
        )
        if pulled is not None and pulled.is_file():
            return pulled

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=503, detail=f"huggingface_hub not installed: {exc}"
        ) from exc
    downloaded = Path(hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir))
    resolved, broken = _resolve_gguf_pointer_stub(downloaded)
    if not broken:
        final_p = _stage_gdrive_gguf_to_local_ssd(resolved, basename=basename, repo_id=repo_id)
        if gds is not None and sync_cfg is not None:
            with suppress(Exception):
                gds.enqueue_llm_gguf_backup(final_p, repo_id, filename)
        return final_p
    print(
        f"[llm_worker] warning: broken GDrive pointer stub for {filename} ({resolved}); "
        "purging stub and re-downloading",
        flush=True,
    )
    with suppress(OSError):
        resolved.unlink(missing_ok=True)
    with suppress(OSError):
        downloaded.unlink(missing_ok=True)
    try:
        retried = Path(
            hf_hub_download(
                repo_id=repo_id, filename=filename, cache_dir=cache_dir, force_download=True
            )
        )
    except TypeError:
        retried = Path(hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir))
    resolved2, broken2 = _resolve_gguf_pointer_stub(retried)
    if broken2:
        raise HTTPException(
            status_code=503,
            detail=(
                f"GGUF asset '{filename}' from '{repo_id}' resolved to a broken Drive "
                f"pointer stub: {resolved2}"
            ),
        )
    final_p2 = _stage_gdrive_gguf_to_local_ssd(resolved2, basename=basename, repo_id=repo_id)
    if gds is not None and sync_cfg is not None:
        with suppress(Exception):
            gds.enqueue_llm_gguf_backup(final_p2, repo_id, filename)
    return final_p2


def _is_writable_content_dir() -> bool:
    return Path("/content").is_dir() and os.access("/content", os.W_OK | os.X_OK)


def _resolve_gguf_stage_root(cache_dir: str | None) -> Path:
    if (not cache_dir or str(cache_dir).startswith("/content")) and _is_writable_content_dir():
        cand = Path("/content/llm_models/_staged")
        if not cand.exists() or os.access(cand, os.W_OK | os.X_OK):
            return cand
    return Path(cache_dir or tempfile.gettempdir()) / "_cms_staged_gguf"


def _prepare_llama_server_files(
    model_id: str,
    repo_id: str,
    gguf_file: str,
    cache_dir: str | None,
    spec: dict[str, Any],
) -> tuple[Path, Path | None, Path | None]:
    """Download/reuse GGUF + optional split/PLE shard + optional mmproj; stage split symlinks."""
    shard1_src = _locate_or_download_gguf_asset(repo_id, gguf_file, cache_dir)
    ple_file = str(spec.get("ple_file") or "").strip() or None
    mmproj_file = str(spec.get("mmproj_file") or "").strip() or None

    model_path = shard1_src
    ple_cli_path: Path | None = None
    split_match = _SPLIT_SHARD1_RE.search(Path(gguf_file).name)

    if ple_file:
        ple_src = _locate_or_download_gguf_asset(repo_id, ple_file, cache_dir)
        if split_match is not None:
            # Split GGUF (multi-shard -00001-of-00002): symlink shard 2 next to shard 1
            # so upstream llama-server auto-loads the n-gram engram shard cleanly.
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_") or "model"
            stage_root = _resolve_gguf_stage_root(cache_dir)
            stage_dir = stage_root / slug
            stage_dir.mkdir(parents=True, exist_ok=True)
            s1_name = Path(gguf_file).name
            s2_name = _SPLIT_SHARD1_RE.sub(r"-00002-of-\1.gguf", s1_name)
            s1_link = stage_dir / s1_name
            s2_link = stage_dir / s2_name
            for link, target in ((s1_link, shard1_src), (s2_link, ple_src)):
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target.resolve())
            model_path = s1_link
        else:
            ple_cli_path = ple_src
    elif split_match is not None:
        total_shards = int(split_match.group(1))
        if total_shards >= 2:
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_") or "model"
            stage_root = _resolve_gguf_stage_root(cache_dir)
            stage_dir = stage_root / slug
            stage_dir.mkdir(parents=True, exist_ok=True)
            s1_name = Path(gguf_file).name
            s1_link = stage_dir / s1_name
            if s1_link.is_symlink() or s1_link.exists():
                s1_link.unlink()
            s1_link.symlink_to(shard1_src.resolve())
            for idx in range(2, total_shards + 1):
                sib_rel = _SPLIT_SHARD1_RE.sub(f"-{idx:05d}-of-{total_shards:05d}.gguf", gguf_file)
                sib_src = _locate_or_download_gguf_asset(repo_id, sib_rel, cache_dir)
                sib_link = stage_dir / Path(sib_rel).name
                if sib_link.is_symlink() or sib_link.exists():
                    sib_link.unlink()
                sib_link.symlink_to(sib_src.resolve())
            model_path = s1_link

    mmproj_path = (
        _locate_or_download_gguf_asset(repo_id, mmproj_file, cache_dir) if mmproj_file else None
    )
    return model_path, ple_cli_path, mmproj_path


def _find_llama_server_bin(spec: dict[str, Any]) -> tuple[Path, Path]:
    bin_dir = Path(os.environ.get("LLM_LLAMA_SERVER_BIN_DIR", DEFAULT_LLAMA_SERVER_BIN_DIR))
    found = next((p for p in bin_dir.rglob("llama-server") if p.is_file()), None)
    if found is not None:
        return found, bin_dir
    if (sys_bin := shutil.which("llama-server")) is not None:
        p = Path(sys_bin)
        return p, p.parent
    rel = str(spec.get("llama_server_release") or DEFAULT_LLAMA_SERVER_RELEASE).strip()
    bin_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/content/tmp_llama") if _is_writable_content_dir() else bin_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{rel}"
    for url in (
        f"{base}/llama-{rel}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        f"{base}/cudart-llama-{rel}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ):
        dst = tmp_dir / url.rsplit("/", 1)[-1]
        subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(dst), url], check=True)
        subprocess.run(["tar", "-xzf", str(dst), "-C", str(bin_dir)], check=True)
        with suppress(OSError):
            dst.unlink(missing_ok=True)
    found = next((p for p in bin_dir.rglob("llama-server") if p.is_file()), None)
    if found is None:
        raise HTTPException(
            status_code=503,
            detail=f"llama-server binary not found in {bin_dir} (release {rel})",
        )
    os.chmod(found, 0o755)
    return found, bin_dir


_CPU_OFFLOAD_OT_RE = re.compile(r"=\s*CPU\s*$", re.IGNORECASE)


def _detect_gpu_vram_gb() -> float:
    raw_env = os.environ.get("GPU_VRAM_GB", "").strip()
    if raw_env:
        with suppress(ValueError):
            val = float(raw_env)
            if val > 0:
                return round(val, 2)
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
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


def _estimate_gguf_footprint_gb(
    model_path: Path, ple_cli_path: Path | None, mmproj_path: Path | None
) -> float:
    paths: list[Path] = [model_path]
    split_m = _SPLIT_SHARD1_RE.search(model_path.name)
    if split_m is not None:
        total_shards = int(split_m.group(1))
        for idx in range(2, total_shards + 1):
            sib_name = _SPLIT_SHARD1_RE.sub(
                f"-{idx:05d}-of-{total_shards:05d}.gguf", model_path.name
            )
            sib = model_path.parent / sib_name
            if sib.is_file():
                paths.append(sib)
    if ple_cli_path is not None and ple_cli_path.is_file():
        paths.append(ple_cli_path)
    if mmproj_path is not None and mmproj_path.is_file():
        paths.append(mmproj_path)
    seen: set[str] = set()
    total_bytes = 0
    for p in paths:
        try:
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            total_bytes += p.stat().st_size
        except OSError:
            continue
    return round(total_bytes / (1024.0**3), 2)


def _extract_tensor_overrides(spec: dict[str, Any]) -> list[str]:
    raw_ots = spec.get("tensor_overrides")
    if isinstance(raw_ots, str) and raw_ots.strip():
        return [raw_ots.strip()]
    if isinstance(raw_ots, list):
        return [item.strip() for item in raw_ots if isinstance(item, str) and item.strip()]
    return []


def _adapt_llama_server_params_for_vram(
    cfg: dict[str, Any],
    spec: dict[str, Any],
    *,
    model_path: Path,
    ple_cli_path: Path | None = None,
    mmproj_path: Path | None = None,
    vram_gb: float | None = None,
    model_footprint_gb: float | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Adapt llama-server batch/context/CPU-offload flags to actual allocated GPU VRAM."""
    adapted = dict(cfg)
    ots = _extract_tensor_overrides(spec)
    eff_vram = round(float(vram_gb), 2) if vram_gb is not None else _detect_gpu_vram_gb()
    footprint = (
        round(float(model_footprint_gb), 2)
        if model_footprint_gb is not None
        else _estimate_gguf_footprint_gb(model_path, ple_cli_path, mmproj_path)
    )
    meta: dict[str, Any] = {
        "gpu_vram_gb": eff_vram,
        "model_footprint_gb": footprint,
        "dropped_cpu_offloads": [],
        "vram_adapted": False,
    }
    if os.environ.get("LLM_ADAPTIVE_VRAM", "1").strip() == "0" or eff_vram <= 0:
        return adapted, ots, meta

    if (
        ots
        and not _parse_bool_flag(spec.get("force_tensor_overrides"), False)
        and footprint > 0
        and eff_vram >= footprint + 12.0
    ):
        kept: list[str] = []
        dropped: list[str] = []
        for ot in ots:
            if _CPU_OFFLOAD_OT_RE.search(ot):
                dropped.append(ot)
            else:
                kept.append(ot)
        if dropped:
            ots = kept
            meta["dropped_cpu_offloads"] = dropped
            meta["vram_adapted"] = True

    explicit_ctx = spec.get("n_ctx") is not None or bool(os.environ.get("LLM_N_CTX"))
    if not explicit_ctx:
        if (
            eff_vram >= 70.0
            and (footprint <= 0 or eff_vram >= footprint + 24.0)
            and int(adapted["n_ctx"]) < 65536
        ):
            adapted["n_ctx"] = 65536
            meta["vram_adapted"] = True
        elif (
            eff_vram >= 38.0
            and (footprint <= 0 or eff_vram >= footprint + 12.0)
            and int(adapted["n_ctx"]) < 32768
        ):
            adapted["n_ctx"] = 32768
            meta["vram_adapted"] = True

    explicit_batch = spec.get("n_batch") is not None or bool(os.environ.get("LLM_N_BATCH"))
    if not explicit_batch:
        target_batch = 2048 if eff_vram >= 70.0 else (1024 if eff_vram >= 38.0 else 0)
        if target_batch > int(adapted["n_batch"]):
            adapted["n_batch"] = min(int(adapted["n_ctx"]), target_batch)
            meta["vram_adapted"] = True

    return adapted, ots, meta


def _build_llama_server_command(
    *,
    server_bin: Path,
    model_path: Path,
    model_id: str,
    internal_port: int,
    cfg: dict[str, Any],
    spec: dict[str, Any],
    ple_cli_path: Path | None = None,
    mmproj_path: Path | None = None,
    tensor_overrides: list[str] | None = None,
) -> list[str]:
    ngl = int(cfg["n_gpu_layers"])
    ngl_arg = "99" if ngl < 0 else str(ngl)
    cmd = [
        str(server_bin),
        "--model",
        str(model_path),
        "--alias",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(internal_port),
        "--n-gpu-layers",
        ngl_arg,
        "--ctx-size",
        str(int(cfg["n_ctx"])),
        "--parallel",
        "1",
        "--jinja",
    ]
    n_batch = int(cfg.get("n_batch") or 512)
    if n_batch > 512 or spec.get("n_batch") is not None:
        cmd.extend(["--batch-size", str(n_batch)])
    if cfg.get("flash_attn"):
        cmd.extend(["--flash-attn", "on"])
    if cfg.get("type_k"):
        cmd.extend(["--cache-type-k", str(cfg["type_k"])])
    if cfg.get("type_v"):
        cmd.extend(["--cache-type-v", str(cfg["type_v"])])
    if ple_cli_path is not None:
        cmd.extend(["--ple", str(ple_cli_path)])
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
    eff_ots = _extract_tensor_overrides(spec) if tensor_overrides is None else tensor_overrides
    for item in eff_ots:
        if item.strip():
            cmd.extend(["-ot", item.strip()])
    if _parse_bool_flag(spec.get("reasoning_off"), False):
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0", "--no-reasoning-preserve"])
    raw_extra = spec.get("extra_args")
    if isinstance(raw_extra, list):
        for arg in raw_extra:
            if isinstance(arg, str) and arg.strip():
                cmd.append(arg.strip())
    return cmd


def _load_llama_server_model(
    model_id: str,
    repo_id: str,
    gguf_file: str,
    cache_dir: str | None,
    spec: dict[str, Any],
) -> dict[str, Any]:
    server_bin, bin_dir = _find_llama_server_bin(spec)
    model_path, ple_cli_path, mmproj_path = _prepare_llama_server_files(
        model_id, repo_id, gguf_file, cache_dir, spec
    )
    base_cfg = _resolve_gguf_runtime_config(spec)
    cfg, eff_ots, adapt_meta = _adapt_llama_server_params_for_vram(
        base_cfg,
        spec,
        model_path=model_path,
        ple_cli_path=ple_cli_path,
        mmproj_path=mmproj_path,
    )
    if adapt_meta.get("vram_adapted"):
        print(
            f"[llm_worker] VRAM-adaptive for {model_id}: "
            f"vram={adapt_meta['gpu_vram_gb']}GB footprint={adapt_meta['model_footprint_gb']}GB "
            f"n_ctx={cfg['n_ctx']} n_batch={cfg['n_batch']} "
            f"dropped_cpu_offloads={adapt_meta['dropped_cpu_offloads']}",
            flush=True,
        )
    _cleanup_stale_llama_servers()
    internal_port = _find_free_local_port()
    if _is_local_port_occupied(internal_port):
        raise HTTPException(
            status_code=503,
            detail=f"Internal llama-server port {internal_port} is already occupied",
        )
    cmd = _build_llama_server_command(
        server_bin=server_bin,
        model_path=model_path,
        model_id=model_id,
        internal_port=internal_port,
        cfg=cfg,
        spec=spec,
        ple_cli_path=ple_cli_path,
        mmproj_path=mmproj_path,
        tensor_overrides=eff_ots,
    )
    env = os.environ.copy()
    lib_dirs = sorted({str(p.parent) for p in bin_dir.rglob("*.so*")})
    if lib_dirs:
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing_ld] if existing_ld else []))
    log_path = (
        Path(f"/content/llama_server_{internal_port}.log")
        if _is_writable_content_dir() and (not cache_dir or str(cache_dir).startswith("/content"))
        else Path(cache_dir or tempfile.gettempdir()) / f"llama_server_{internal_port}.log"
    )
    parent_pid = os.getpid()
    preexec_fn = _make_pdeathsig_preexec(parent_pid)
    log_f = open(log_path, "ab")  # noqa: SIM115
    try:
        proc = _run_on_immortal_spawner(
            lambda: subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=preexec_fn,
            )
        )
    except Exception as exc:
        log_f.close()
        raise HTTPException(
            status_code=503, detail=f"Failed to start llama-server: {exc}"
        ) from exc
    finally:
        with suppress(OSError):
            log_f.close()

    proc_pid = getattr(proc, "pid", None)
    if isinstance(proc_pid, int) and proc_pid > 0:
        _record_llama_server_pid(proc_pid, internal_port, server_bin)

    def _raise_early_exit() -> None:
        if isinstance(proc_pid, int):
            _remove_llama_server_pid(proc_pid)
        tail = ""
        if log_path.is_file():
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            )
        raise HTTPException(
            status_code=503,
            detail=f"llama-server exited early (rc={proc.returncode}): {tail}",
        )

    deadline = time.monotonic() + float(os.environ.get("LLM_LLAMA_SERVER_READY_TIMEOUT", "600"))
    health_url = f"http://127.0.0.1:{internal_port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _raise_early_exit()
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if proc.poll() is not None:
                    _raise_early_exit()
                if resp.status == 200 and proc.poll() is None:
                    print(
                        f"[llm_worker] llama-server ready for {model_id} on :{internal_port} "
                        f"(ctx={cfg['n_ctx']}, mmproj={bool(mmproj_path)})",
                        flush=True,
                    )
                    return {
                        "backend": "llama_server",
                        "proc": proc,
                        "internal_port": internal_port,
                        "repo_id": repo_id,
                        "gguf_file": gguf_file,
                        "ple_file": spec.get("ple_file"),
                        "mmproj_file": spec.get("mmproj_file"),
                        "n_ctx": int(cfg["n_ctx"]),
                        "n_batch": int(cfg["n_batch"]),
                        "flash_attn": bool(cfg["flash_attn"]),
                        "type_k": cfg["type_k"] or "f16",
                        "type_v": cfg["type_v"] or "f16",
                        "gpu_vram_gb": adapt_meta.get("gpu_vram_gb") or None,
                        "dropped_cpu_offloads": list(adapt_meta.get("dropped_cpu_offloads") or []),
                    }
        except (urllib.error.URLError, OSError):
            if proc.poll() is not None:
                _raise_early_exit()
            time.sleep(1.5)

    with suppress(Exception):
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
    if isinstance(proc_pid, int):
        _remove_llama_server_pid(proc_pid)
    raise HTTPException(
        status_code=503,
        detail=f"llama-server health check timed out on :{internal_port} for {model_id}",
    )


def _is_entry_alive(entry: dict[str, Any] | None) -> bool:
    if entry is None:
        return False
    if entry.get("backend") != "llama_server":
        return True
    proc = entry.get("proc")
    return proc is not None and proc.poll() is None


def _load_or_get_model(model_id: str, *, acquire: bool = False) -> dict[str, Any]:
    raw_id, repo_id, is_gguf, gguf_file = _resolve_model_target(model_id)
    if (cached := _cache_get(raw_id, acquire=acquire)) is not None:
        if _is_entry_alive(cached):
            return cached
        if acquire:
            _release_entry(cached)
    with _LOAD_LOCK:
        if (cached := _cache_get(raw_id, acquire=acquire)) is not None:
            if _is_entry_alive(cached):
                return cached
            if acquire:
                _release_entry(cached)
        with _CACHE_LOCK:
            spec = dict(_MODEL_SPECS.get(raw_id) or _MODEL_SPECS.get(raw_id.lower()) or {})
        _evict_for_new_model(raw_id)
        cache_dir = os.environ.get("HF_HOME") or None
        if is_gguf:
            chosen = _select_gguf_file(repo_id, gguf_file)
            if not chosen:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"No GGUF weight file found in repo '{repo_id}' for GGUF model '{model_id}'"
                    ),
                )
            if str(spec.get("backend") or "").strip().lower() == "llama_server":
                entry = _load_llama_server_model(raw_id, repo_id, chosen, cache_dir, spec=spec)
            else:
                entry = _load_gguf_model(repo_id, chosen, cache_dir, spec=spec)
        else:
            entry = _load_transformers_model(repo_id, cache_dir)
        return _cache_put(raw_id, entry, acquire=acquire)


def _decode_data_url_image(url: str) -> Any:
    if not url.startswith("data:image/") or ";base64," not in url:
        raise HTTPException(status_code=400, detail="Only base64 data:image/* URLs are supported")
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Pillow not installed: {exc}") from exc
    _, b64_data = url.split(";base64,", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")


def _extract_messages_and_images(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Any]]:
    norm_msgs: list[dict[str, Any]] = []
    images: list[Any] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            norm_msgs.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    parts.append({"type": "text", "text": str(item.get("text") or "")})
                elif item.get("type") == "image_url":
                    img_obj = item.get("image_url")
                    url = (
                        img_obj.get("url", "")
                        if isinstance(img_obj, dict)
                        else str(img_obj or "")
                    )
                    images.append(_decode_data_url_image(url))
                    parts.append({"type": "image"})
            norm_msgs.append({"role": role, "content": parts})
        else:
            norm_msgs.append({"role": role, "content": str(content)})
    return norm_msgs, images


def _text_only_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        if content is None:
            norm_content: str = ""
        elif isinstance(content, list):
            norm_content = "\n".join(
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        else:
            norm_content = str(content)
        item: dict[str, Any] = {"role": role, "content": norm_content}
        for key in ("tool_calls", "tool_call_id", "name"):
            if msg.get(key) is not None:
                item[key] = msg[key]
        out.append(item)
    return out


def _normalize_stop_seqs(stop: str | list[str] | None) -> list[str]:
    if not stop:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and s]


def _truncate_at_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    earliest: int | None = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


def _inject_json_hint(
    messages: list[dict[str, Any]], response_format: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if not isinstance(response_format, dict):
        return messages
    fmt_type = str(response_format.get("type") or "").lower()
    if fmt_type not in ("json_object", "json_schema"):
        return messages
    hint = "Respond strictly with valid JSON only, without markdown fences or extra prose."
    if fmt_type == "json_schema" and isinstance(schema := response_format.get("json_schema"), dict):
        hint = f"{hint} Follow JSON schema: {json.dumps(schema, ensure_ascii=False)}"
    out = [dict(m) for m in messages]
    if out and str(out[0].get("role") or "") == "system" and isinstance(out[0].get("content"), str):
        out[0]["content"] = f"{out[0]['content'].rstrip()}\n\n{hint}".strip()
    else:
        out.insert(0, {"role": "system", "content": hint})
    return out


def _apply_chat_template_safe(
    tok_or_proc: Any, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None
) -> str:
    if hasattr(tok_or_proc, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            try:
                return str(tok_or_proc.apply_chat_template(messages, tools=tools, **kwargs))
            except TypeError:
                pass
        return str(tok_or_proc.apply_chat_template(messages, **kwargs))
    return "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant:"


def _parse_tool_calls_from_text(
    text: str, tools: list[dict[str, Any]] | None
) -> tuple[str | None, list[dict[str, Any]] | None]:
    if not tools or "<tool_call>" not in text:
        return text, None
    tool_calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict) or not (name := str(parsed.get("name") or "").strip()):
            continue
        args = parsed.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        })
    if not tool_calls:
        return text, None
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    return (cleaned or None), tool_calls


def _prepare_hf_inputs(
    entry: dict[str, Any], req: ChatCompletionRequest
) -> tuple[Any, Any, int]:
    model = entry["model"]
    msgs = _inject_json_hint(req.messages, req.response_format)
    if entry["backend"] == "vlm":
        processor = entry["processor"]
        norm_msgs, images = _extract_messages_and_images(msgs)
        prompt = _apply_chat_template_safe(processor, norm_msgs, tools=req.tools)
        inputs = processor(
            text=[prompt],
            images=images or None,
            return_tensors="pt",
            padding=True,
        )
        tok = getattr(processor, "tokenizer", processor)
    else:
        tok = entry["tokenizer"]
        text_msgs = _text_only_messages(msgs)
        prompt = _apply_chat_template_safe(tok, text_msgs, tools=req.tools)
        inputs = tok(prompt, return_tensors="pt")
    if hasattr(model, "device"):
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[-1])
    return inputs, tok, prompt_len


def _apply_torch_seed(torch_mod: Any, seed: int | None) -> None:
    if seed is None or torch_mod is None:
        return
    torch_mod.manual_seed(int(seed))
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(int(seed))


def _run_hf_completion(entry: dict[str, Any], req: ChatCompletionRequest) -> dict[str, Any]:
    torch = _torch()
    inputs, tok, prompt_len = _prepare_hf_inputs(entry, req)
    temp, top_p, max_toks = _sampling_params(req)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_toks or 1024,
        "do_sample": temp > 0.0,
        "top_p": top_p,
    }
    if temp > 0.0:
        gen_kwargs["temperature"] = temp
    with _GEN_LOCK:
        _apply_torch_seed(torch, req.seed)
        ctx = torch.inference_mode() if torch else None
        if ctx is not None:
            with ctx:
                out_ids = entry["model"].generate(**inputs, **gen_kwargs)
        else:
            out_ids = entry["model"].generate(**inputs, **gen_kwargs)
    new_ids = out_ids[0][prompt_len:]
    raw_text = tok.decode(new_ids, skip_special_tokens=True)
    stops = _normalize_stop_seqs(req.stop)
    text, _ = _truncate_at_stop(raw_text, stops) if stops else (raw_text, False)
    content, tool_calls = _parse_tool_calls_from_text(text, req.tools)
    message: dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    comp_len = int(len(new_ids))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": comp_len,
            "total_tokens": prompt_len + comp_len,
        },
    }


def _build_gguf_kwargs(req: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
    temp, top_p, max_toks = _sampling_params(req)
    kwargs: dict[str, Any] = {
        "messages": _text_only_messages(req.messages),
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_toks,
        "stream": stream,
    }
    for key, val in (
        ("stop", req.stop),
        ("seed", req.seed),
        ("tools", req.tools),
        ("tool_choice", req.tool_choice),
        ("response_format", req.response_format),
    ):
        if val is not None:
            kwargs[key] = val
    return kwargs


def _sse_line(payload: dict[str, Any] | str) -> str:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n"


def _build_llama_server_payload(req: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
    temp, top_p, max_toks = _sampling_params(req)
    payload: dict[str, Any] = {
        "model": req.model,
        "messages": req.messages,
        "temperature": temp,
        "top_p": top_p,
        "stream": stream,
    }
    if max_toks is not None:
        payload["max_tokens"] = max_toks
    for key, val in (
        ("stop", req.stop),
        ("seed", req.seed),
        ("tools", req.tools),
        ("tool_choice", req.tool_choice),
        ("response_format", req.response_format),
    ):
        if val is not None:
            payload[key] = val
    return payload


def _run_llama_server_completion(
    entry: dict[str, Any], req: ChatCompletionRequest
) -> dict[str, Any]:
    port = int(entry["internal_port"])
    body = json.dumps(_build_llama_server_payload(req, stream=False), ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status >= 400:
            detail = raw.decode("utf-8", errors="replace")[:500]
            raise HTTPException(
                status_code=502 if resp.status >= 500 else resp.status,
                detail=f"llama-server error ({resp.status}): {detail}",
            )
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict):
            parsed["model"] = req.model
            return parsed
        raise HTTPException(status_code=502, detail="Invalid JSON response from llama-server")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"llama-server proxy failed: {exc}") from exc
    finally:
        with suppress(Exception):
            conn.close()


def _stream_llama_server(
    entry: dict[str, Any],
    req: ChatCompletionRequest,
    stop_event: threading.Event | None = None,
) -> Iterator[str]:
    port = int(entry["internal_port"])
    body = json.dumps(_build_llama_server_payload(req, stream=True), ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    finished = threading.Event()
    if stop_event is not None:
        def _abort_on_cancel() -> None:
            stop_event.wait()
            if not finished.is_set():
                with suppress(Exception):
                    if conn.sock is not None:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    conn.close()

        threading.Thread(target=_abort_on_cancel, daemon=True).start()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            detail = resp.read().decode("utf-8", errors="replace")[:500]
            raise HTTPException(
                status_code=502 if resp.status >= 500 else resp.status,
                detail=f"llama-server stream error ({resp.status}): {detail}",
            )
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                raw_line = resp.readline()
            except OSError:
                if stop_event is not None and stop_event.is_set():
                    return
                raise
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    yield _sse_line("[DONE]")
                    return
                try:
                    chunk_obj = json.loads(data_str)
                    if isinstance(chunk_obj, dict):
                        chunk_obj["model"] = req.model
                        yield _sse_line(chunk_obj)
                        continue
                except ValueError:
                    pass
                yield f"{line}\n\n"
    finally:
        finished.set()
        with suppress(Exception):
            conn.close()


def _stream_gguf(
    entry: dict[str, Any],
    req: ChatCompletionRequest,
    stop_event: threading.Event | None = None,
) -> Iterator[str]:
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    yield _sse_line(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
    )
    while not _GEN_LOCK.acquire(timeout=0.2):
        if stop_event is not None and stop_event.is_set():
            return
    try:
        if stop_event is not None and stop_event.is_set():
            return
        stream = entry["model"].create_chat_completion(**_build_gguf_kwargs(req, stream=True))
        try:
            for part in stream:
                if stop_event is not None and stop_event.is_set():
                    return
                choices = part.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                finish = choices[0].get("finish_reason")
                out_delta: dict[str, Any] = {}
                for field in ("content", "tool_calls", "reasoning_content"):
                    if (val := delta.get(field)) is not None and val != "":
                        out_delta[field] = val
                if out_delta:
                    yield _sse_line(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": out_delta, "finish_reason": None}],
                        }
                    )
                if finish is not None:
                    yield _sse_line(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        }
                    )
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()
    finally:
        _GEN_LOCK.release()
    if stop_event is None or not stop_event.is_set():
        yield _sse_line("[DONE]")


def _build_hf_stopping_criteria(transformers_mod: Any, stop_event: threading.Event) -> Any:
    base_cls = getattr(transformers_mod, "StoppingCriteria", object)
    list_cls = getattr(transformers_mod, "StoppingCriteriaList", list)

    class _CancelStoppingCriteria(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self, ev: threading.Event) -> None:
            with suppress(Exception):
                super().__init__()
            self.stop_event = ev

        def __call__(self, input_ids: Any, scores: Any, **_kwargs: Any) -> bool:
            _ = (input_ids, scores)
            return self.stop_event.is_set()

    return list_cls([_CancelStoppingCriteria(stop_event)])


def _stream_hf(
    entry: dict[str, Any],
    req: ChatCompletionRequest,
    stop_event: threading.Event | None = None,
) -> Iterator[str]:
    import transformers as _tf_mod  # type: ignore[import-not-found]

    eff_stop = stop_event if stop_event is not None else threading.Event()
    torch = _torch()
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    inputs, tok, _ = _prepare_hf_inputs(entry, req)
    streamer = _tf_mod.TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    stopping_criteria = _build_hf_stopping_criteria(_tf_mod, eff_stop)
    temp, top_p, max_toks = _sampling_params(req)
    gen_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_toks or 1024,
        "do_sample": temp > 0.0,
        "top_p": top_p,
        "streamer": streamer,
        "stopping_criteria": stopping_criteria,
    }
    if temp > 0.0:
        gen_kwargs["temperature"] = temp
    stops = _normalize_stop_seqs(req.stop)

    gen_exc: list[BaseException | None] = [None]

    def _run_gen() -> None:
        try:
            while not _GEN_LOCK.acquire(timeout=0.1):
                if eff_stop.is_set():
                    return
            try:
                if eff_stop.is_set():
                    return
                _apply_torch_seed(torch, req.seed)
                ctx = torch.inference_mode() if torch else None
                if ctx is not None:
                    with ctx:
                        entry["model"].generate(**gen_kwargs)
                else:
                    entry["model"].generate(**gen_kwargs)
            finally:
                _GEN_LOCK.release()
        except BaseException as exc:
            gen_exc[0] = exc
        finally:
            with suppress(Exception):
                streamer.end()

    thread = threading.Thread(target=_run_gen, daemon=True)
    thread.start()
    try:
        yield _sse_line(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )
        if eff_stop.is_set():
            return

        finish_reason = "stop"
        if req.tools:
            full_tokens: list[str] = []
            for token in streamer:
                if eff_stop.is_set():
                    return
                if token:
                    full_tokens.append(token)
            thread.join()
            if gen_exc[0] is not None:
                raise gen_exc[0]
            raw_text = "".join(full_tokens)
            text, _ = _truncate_at_stop(raw_text, stops) if stops else (raw_text, False)
            content, tool_calls = _parse_tool_calls_from_text(text, req.tools)
            if content:
                yield _sse_line(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {"content": content}, "finish_reason": None}
                        ],
                    }
                )
            if tool_calls:
                finish_reason = "tool_calls"
                indexed_calls = [{"index": i, **tc} for i, tc in enumerate(tool_calls)]
                yield _sse_line(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": indexed_calls},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
        else:
            acc = ""
            emitted_len = 0
            max_stop_len = max((len(s) for s in stops), default=0)
            for token in streamer:
                if eff_stop.is_set():
                    return
                if not token:
                    continue
                acc += token
                if stops:
                    clipped, hit = _truncate_at_stop(acc, stops)
                    if hit:
                        if len(clipped) > emitted_len:
                            yield _sse_line(
                                {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": clipped[emitted_len:]},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                            emitted_len = len(clipped)
                        eff_stop.set()
                        break
                    safe_end = max(emitted_len, len(acc) - max_stop_len + 1)
                    if safe_end > emitted_len:
                        yield _sse_line(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": acc[emitted_len:safe_end]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                        emitted_len = safe_end
                else:
                    yield _sse_line(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {"index": 0, "delta": {"content": token}, "finish_reason": None}
                            ],
                        }
                    )
            if not eff_stop.is_set() and stops and len(acc) > emitted_len:
                clipped, _ = _truncate_at_stop(acc, stops)
                if len(clipped) > emitted_len:
                    yield _sse_line(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": clipped[emitted_len:]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            thread.join()
            if gen_exc[0] is not None:
                raise gen_exc[0]
        if not eff_stop.is_set():
            yield _sse_line(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
            )
            yield _sse_line("[DONE]")
    finally:
        eff_stop.set()
        text_q = getattr(streamer, "text_queue", None)
        while thread.is_alive():
            if text_q is not None:
                with suppress(Exception):
                    while not text_q.empty():
                        text_q.get_nowait()
            thread.join(timeout=0.05)
        thread.join()


def _track_active_request(delta: int) -> None:
    global _ACTIVE_REQUESTS
    with _METRICS_LOCK:
        _ACTIVE_REQUESTS = max(0, _ACTIVE_REQUESTS + delta)


def _parse_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or "N/A" in cleaned.upper() or "NOT SUPPORTED" in cleaned.upper():
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _read_gpu_metrics() -> dict[str, float | None]:
    keys = (
        "gpu_util_pct", "vram_used_gb", "vram_total_gb",
        "gpu_temp_c", "gpu_power_w", "gpu_power_limit_w",
    )
    res: dict[str, float | None] = dict.fromkeys(keys)
    q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        cmd = ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=2.0)
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
            vals = [_parse_float(x) for x in parts[:6]] + [None] * max(0, 6 - len(parts))
            res["gpu_util_pct"], used_mb, tot_mb = vals[0], vals[1], vals[2]
            res["vram_used_gb"] = round(used_mb / 1024.0, 2) if used_mb is not None else None
            res["vram_total_gb"] = round(tot_mb / 1024.0, 2) if tot_mb is not None else None
            res["gpu_temp_c"], res["gpu_power_w"], res["gpu_power_limit_w"] = vals[3:6]
    except (OSError, subprocess.SubprocessError):
        pass
    return res


def _read_ram_metrics() -> tuple[float | None, float | None]:
    meminfo, total_kb, avail_kb = Path("/proc/meminfo"), None, None
    if not meminfo.is_file():
        return None, None
    try:
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemTotal:"):
                total_kb = int(ln.split()[1])
            elif ln.startswith("MemAvailable:") or (
                ln.startswith("MemFree:") and avail_kb is None
            ):
                avail_kb = int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    if not total_kb or total_kb <= 0:
        return None, None
    gb = 1024.0**2
    return round(max(0, total_kb - (avail_kb or 0)) / gb, 2), round(total_kb / gb, 2)


def _read_cpu_metrics() -> tuple[float | None, int | None]:
    global _PREV_CPU
    cores, stat_path = os.cpu_count() or 1, Path("/proc/stat")
    if stat_path.is_file():
        try:
            first_line = stat_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.startswith("cpu "):
                nums = [int(x) for x in first_line.split()[1:]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                total = sum(nums)
                with _METRICS_LOCK:
                    prev, _PREV_CPU = _PREV_CPU, (idle, total)
                if prev is not None and (total - prev[1]) > 0:
                    pct = (1.0 - (idle - prev[0]) / (total - prev[1])) * 100.0
                    return round(max(0.0, min(100.0, pct)), 1), cores
        except (OSError, ValueError, IndexError):
            pass
    try:
        return round(max(0.0, min(100.0, (os.getloadavg()[0] / cores) * 100.0)), 1), cores
    except (OSError, AttributeError):
        return None, cores


def _read_disk_metrics() -> dict[str, float | None]:
    target = Path("/content") if Path("/content").exists() else Path("/")
    gb = 1024.0**3
    try:
        usage = shutil.disk_usage(str(target))
        du = round(usage.used / gb, 2)
        dt = round(usage.total / gb, 2)
        df = round(usage.free / gb, 2)
    except OSError:
        du = dt = df = None
    mbytes, seen = 0, set()
    cache_root = Path(os.environ.get("HF_HOME") or "/content/hf_cache")
    if cache_root.is_dir():
        for rdir, _dirs, files in os.walk(cache_root, followlinks=True):
            for fn in files:
                try:
                    st = (Path(rdir) / fn).stat()
                    if (st.st_dev, st.st_ino) not in seen:
                        seen.add((st.st_dev, st.st_ino))
                        mbytes += st.st_size
                except OSError:
                    continue
    return {
        "disk_used_gb": du,
        "disk_total_gb": dt,
        "disk_free_gb": df,
        "models_disk_gb": round(mbytes / gb, 2),
    }


def _collect_hardware_telemetry() -> dict[str, Any]:
    ru, rt = _read_ram_metrics()
    cpu, cores = _read_cpu_metrics()
    with _METRICS_LOCK:
        active = _ACTIVE_REQUESTS
        loading = 1 if _WARMUP_STATE.get("loading_model") else 0
        pending = len(_WARMUP_STATE.get("pending_models") or [])
    return {
        **_read_gpu_metrics(),
        "ram_used_gb": ru,
        "ram_total_gb": rt,
        "cpu_util_pct": cpu,
        "cpu_cores": cores,
        **_read_disk_metrics(),
        "queue_running": active + loading,
        "queue_pending": pending,
        "source": "llm_worker",
        "collected_at": datetime.now(UTC).isoformat(),
    }


def _prewarm_background(models: list[str]) -> None:
    targets = [m for m in models if m]
    if not targets:
        return
    with _METRICS_LOCK:
        _WARMUP_STATE["status"] = "warming"
        _WARMUP_STATE["pending_models"] = list(targets)
        _WARMUP_STATE["error"] = None
    last_err: str | None = None
    try:
        for idx, m in enumerate(targets):
            with _METRICS_LOCK:
                _WARMUP_STATE["loading_model"] = m
                _WARMUP_STATE["pending_models"] = list(targets[idx + 1 :])
            try:
                _load_or_get_model(m)
            except Exception as exc:
                last_err = str(exc)
                print(f"[llm_worker] startup prewarm skipped for {m}: {exc}", flush=True)
    finally:
        with _CACHE_LOCK:
            has_loaded = bool(_MODEL_CACHE)
        with _METRICS_LOCK:
            _WARMUP_STATE["loading_model"] = None
            _WARMUP_STATE["pending_models"] = []
            _WARMUP_STATE["error"] = last_err
            _WARMUP_STATE["status"] = "ready" if (has_loaded or last_err is None) else "error"


def _unload_cached_models(
    model_id: str | None = None, *, force: bool = False
) -> dict[str, Any]:
    """Gracefully release loaded LLM/llama-server VRAM while keeping worker & local SSD files."""
    with _METRICS_LOCK:
        active = _ACTIVE_REQUESTS
    if active > 0 and not force:
        raise HTTPException(
            status_code=409,
            detail=(
                f"LLM worker busy with {active} active request(s); "
                "wait for completion or pass force=true"
            ),
        )
    target = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
    to_retire: list[tuple[str, dict[str, Any]]] = []
    with _LOAD_LOCK:
        with _CACHE_LOCK:
            keys = [target] if target is not None else list(_MODEL_CACHE.keys())
            for k in keys:
                if (entry := _MODEL_CACHE.pop(k, None)) is not None:
                    entry["_evicted"] = True
                    to_retire.append((k, entry))
        unloaded: list[str] = []
        for k, entry in to_retire:
            if force:
                with _CACHE_LOCK:
                    already_closed = bool(entry.get("_closed"))
                    entry["_closed"] = True
                if not already_closed:
                    _close_cache_entry(entry)
            else:
                _retire_evicted_entry(entry, wait_timeout_sec=10.0)
            unloaded.append(k)
        if unloaded:
            _empty_cuda_cache()
        with _CACHE_LOCK:
            remaining = list(_MODEL_CACHE.keys())
        if target is None and not remaining:
            _cleanup_stale_llama_servers(include_self_owned=True)
        with _METRICS_LOCK:
            if not remaining and _WARMUP_STATE.get("status") == "ready":
                _WARMUP_STATE["status"] = "idle"
    gpu = _read_gpu_metrics()
    return {
        "status": "ok",
        "unloaded": unloaded,
        "loaded_models": remaining,
        "vram_used_gb": gpu.get("vram_used_gb"),
        "vram_total_gb": gpu.get("vram_total_gb"),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _cleanup_stale_llama_servers()
    _load_manifest_file(os.environ.get("LLM_MANIFEST_PATH", "").strip() or None)
    if raw := os.environ.get("LLM_WARMUP_MODELS", "").strip():
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            threading.Thread(target=_prewarm_background, args=(models,), daemon=True).start()
    yield
    with _CACHE_LOCK:
        for entry in _MODEL_CACHE.values():
            _close_cache_entry(entry)
        _MODEL_CACHE.clear()
    _cleanup_stale_llama_servers(include_self_owned=True)
    _empty_cuda_cache()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Colab Model Studio Resident LLM Worker",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        with _CACHE_LOCK:
            loaded = list(_MODEL_CACHE.keys())
            runtime_info = {
                mid: {
                    k: entry[k]
                    for k in (
                        "backend",
                        "gguf_file",
                        "ple_file",
                        "mmproj_file",
                        "internal_port",
                        "n_ctx",
                        "n_batch",
                        "flash_attn",
                        "swa_full",
                        "type_k",
                        "type_v",
                    )
                    if k in entry
                }
                for mid, entry in _MODEL_CACHE.items()
            }
        with _METRICS_LOCK:
            w_status = _WARMUP_STATE["status"]
            w_loading = _WARMUP_STATE["loading_model"]
            w_error = _WARMUP_STATE["error"]
        return {
            "status": "ok",
            "engine": "llm",
            "loaded_models": loaded,
            "model_runtime": runtime_info,
            "warmup_status": w_status,
            "loading_model": w_loading,
            "warmup_error": w_error,
        }

    @app.get("/cms_internal/telemetry")
    def cms_telemetry() -> dict[str, Any]:
        return _collect_hardware_telemetry()

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        with _CACHE_LOCK:
            ids = list(dict.fromkeys([
                *_MODEL_CACHE.keys(),
                *_MODEL_SPECS.keys(),
                *BUILTIN_LLM_REPOS.keys(),
            ]))
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "created": now, "owned_by": "colab-model-studio"}
                for mid in ids
            ],
        }

    @app.post("/internal/warmup")
    def warmup(req: WarmupRequest) -> dict[str, Any]:
        _register_model_specs(req.model_specs)
        targets = list(req.models)
        if req.model and req.model not in targets:
            targets.append(req.model)
        if not targets:
            targets = ["qwen3-8b-instruct"]
        if req.background:
            threading.Thread(target=_prewarm_background, args=(targets,), daemon=True).start()
            with _CACHE_LOCK:
                loaded = list(_MODEL_CACHE.keys())
            return {"status": "warming", "warming": targets, "loaded_models": loaded}
        warmed = []
        for mid in targets:
            _load_or_get_model(mid)
            warmed.append(mid)
        with _CACHE_LOCK:
            loaded = list(_MODEL_CACHE.keys())
        return {"status": "ok", "warmed": warmed, "loaded_models": loaded}

    @app.post("/internal/unload")
    def unload(req: UnloadRequest | None = None) -> dict[str, Any]:
        body = req or UnloadRequest()
        return _unload_cached_models(body.model, force=body.force)

    async def _stream_iter_cancel_safe(
        gen_factory: Callable[[threading.Event], Iterator[str]],
        *,
        on_done: Callable[[], None] | None = None,
    ) -> AsyncIterator[str]:
        stop_event = threading.Event()
        out_q: queue.Queue[str | None | BaseException] = queue.Queue(maxsize=64)
        loop = asyncio.get_running_loop()
        cleanup_lock = threading.Lock()
        cleaned_up = False

        def _finalize_lease() -> None:
            nonlocal cleaned_up
            with cleanup_lock:
                if cleaned_up:
                    return
                cleaned_up = True
            if on_done is not None:
                with suppress(Exception):
                    on_done()
            _track_active_request(-1)

        def _producer() -> None:
            gen: Iterator[str] | None = None
            try:
                gen = gen_factory(stop_event)
                for chunk in gen:
                    while not stop_event.is_set():
                        try:
                            out_q.put(chunk, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    if stop_event.is_set():
                        break
            except BaseException as exc:
                if not stop_event.is_set():
                    with suppress(Exception):
                        out_q.put(exc, timeout=1.0)
            finally:
                stop_event.set()
                close_fn = getattr(gen, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
                _finalize_lease()
                with suppress(queue.Full):
                    out_q.put_nowait(None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                item = await loop.run_in_executor(None, out_q.get)
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            while thread.is_alive():
                while True:
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break
                await loop.run_in_executor(None, thread.join, 0.05)
            await loop.run_in_executor(None, thread.join)
            while True:
                try:
                    out_q.get_nowait()
                except queue.Empty:
                    break
            _finalize_lease()

    @app.post("/v1/chat/completions", response_model=None)
    def chat_completions(req: ChatCompletionRequest) -> dict[str, Any] | StreamingResponse:
        _track_active_request(1)
        handed_off = False
        entry: dict[str, Any] | None = None
        try:
            entry = _load_or_get_model(req.model, acquire=True)
            if req.stream:
                leased_entry = entry
                if leased_entry["backend"] == "llama_server":
                    def _make_gen(ev: threading.Event) -> Iterator[str]:
                        return _stream_llama_server(leased_entry, req, stop_event=ev)
                elif leased_entry["backend"] == "gguf":
                    def _make_gen(ev: threading.Event) -> Iterator[str]:
                        return _stream_gguf(leased_entry, req, stop_event=ev)
                else:
                    def _make_gen(ev: threading.Event) -> Iterator[str]:
                        return _stream_hf(leased_entry, req, stop_event=ev)
                handed_off = True
                return StreamingResponse(
                    _stream_iter_cancel_safe(
                        _make_gen, on_done=lambda: _release_entry(leased_entry)
                    ),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    },
                )
            if entry["backend"] == "llama_server":
                return _run_llama_server_completion(entry, req)
            if entry["backend"] == "gguf":
                with _GEN_LOCK:
                    res = entry["model"].create_chat_completion(
                        **_build_gguf_kwargs(req, stream=False)
                    )
                res["model"] = req.model
                return dict(res)
            return _run_hf_completion(entry, req)
        finally:
            if not handed_off:
                _release_entry(entry)
                _track_active_request(-1)

    return app


app = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run resident multi-backend Colab LLM worker.")
    p.add_argument("--host", default=os.environ.get("LLM_WORKER_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("LLM_WORKER_PORT", "8191")))
    p.add_argument("--models", default=os.environ.get("LLM_WARMUP_MODELS", ""))
    p.add_argument("--cache-dir", default=os.environ.get("HF_HOME", ""))
    p.add_argument("--manifest", default=os.environ.get("LLM_MANIFEST_PATH", ""))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.models:
        os.environ["LLM_WARMUP_MODELS"] = args.models
    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    if args.manifest:
        os.environ["LLM_MANIFEST_PATH"] = args.manifest
        _load_manifest_file(args.manifest)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
