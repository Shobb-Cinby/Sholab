#!/usr/bin/env python3
"""Resident in-RAM multilingual TTS, voice cloning, design & LoRA worker."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hashlib
import importlib.util
import io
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
import uuid
import wave
import zipfile
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

SUPPORTED_TTS_MODELS = (
    "qwen3-tts",
    "voxcpm2",
    "voxcpm2-2b-48khz-tts",
    "omnivoice",
    "omnivoice-0.6b-fp16",
    "kokoro-82m",
    "indextts-2.5",
    "indextts",
    "indextts2",
    "fun-cosyvoice3-0.5b",
    "cosyvoice",
    "gpt-sovits-v5",
    "gpt-sovits",
)
MAX_RESIDENT_ENGINES = max(1, int(os.environ.get("TTS_MAX_RESIDENT_ENGINES", "2")))
MAX_CLONE_PROMPTS = 16
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_ADAPTER_BYTES = 512 * 1024 * 1024
ALLOWED_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"})
_SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")

_LANG_TO_FULL: dict[str, str] = {
    "auto": "Auto",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "es": "Spanish",
    "es-es": "Spanish",
    "es-mx": "Spanish",
    "spanish": "Spanish",
    "de": "German",
    "de-de": "German",
    "german": "German",
    "fr": "French",
    "fr-fr": "French",
    "french": "French",
    "pt": "Portuguese",
    "pt-br": "Portuguese",
    "pt-pt": "Portuguese",
    "portuguese": "Portuguese",
    "it": "Italian",
    "italian": "Italian",
    "ru": "Russian",
    "russian": "Russian",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
}
_LANG_TO_KOKORO: dict[str, str] = {
    "en": "a", "en-us": "a", "en-gb": "b", "es": "e", "es-es": "e", "es-mx": "e",
    "fr": "f", "fr-fr": "f", "pt": "p", "pt-br": "p", "pt-pt": "p",
    "it": "i", "zh": "z", "zh-cn": "z", "ja": "j", "hi": "h",
}
_KOKORO_PREFIX_CODES = frozenset({"a", "b", "e", "f", "p", "i", "z", "j", "h"})
_QWEN3_LANGS = ["en", "es", "de", "fr", "pt", "it", "ru", "zh", "ja", "ko"]
_VOXCPM2_LANGS = ["en", "es", "de", "fr", "pt", "it", "nl", "pl", "ru", "zh", "ja", "ko"]
_OMNIVOICE_LANGS = ["en", "es", "de", "fr", "pt", "it", "nl", "pl", "ru", "zh", "ja", "ko"]

_VOICE_ROWS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # Qwen3-TTS (9 native speakers, all speak 10 languages incl. EN/ES/DE/FR/PT)
    ("Vivian", "qwen3-tts", "Vivian · 明亮微酷青年女声", "zh", "female", "10 语种原生/情感指令"),
    ("Serena", "qwen3-tts", "Serena · 温润柔和女声", "zh", "female", "10 语种原生/情感指令"),
    ("Uncle_Fu", "qwen3-tts", "Uncle Fu · 沉稳磁性中年男声", "zh", "male", "10 语种原生/旁白"),
    ("Dylan", "qwen3-tts", "Dylan · 清朗北京青年男声", "zh", "male", "10 语种/京腔自然"),
    ("Eric", "qwen3-tts", "Eric · 活泼微哑男声", "zh", "male", "10 语种/川渝特色"),
    ("Ryan", "qwen3-tts", "Ryan · 富有节奏感英文男声", "en", "male", "EN/ES/DE/FR/PT 多语种"),
    ("Aiden", "qwen3-tts", "Aiden · 阳光美式男声", "en", "male", "EN/ES/DE/FR/PT 多语种"),
    ("Ono_Anna", "qwen3-tts", "Ono Anna · 轻快灵动女声", "ja", "female", "JA/EN/多语种"),
    ("Sohee", "qwen3-tts", "Sohee · 温暖抒情女声", "ko", "female", "KO/EN/多语种"),
    # VoxCPM2 (48kHz multilingual native + design + clone + LoRA)
    ("default", "voxcpm2", "VoxCPM2 48kHz 自动多语种", "auto", "neutral", "30 语种 · 48kHz"),
    # OmniVoice (600+ languages)
    ("default", "omnivoice", "OmniVoice 600+ 语种默认", "auto", "neutral", "600+ 语种 · 自动风格"),
    # Kokoro-82M (curated multilingual speakers: EN-US, EN-GB, ES, FR, PT-BR, IT, ZH, JA)
    ("af_heart", "kokoro-82m", "Heart (EN-US 女)", "en", "female", "美式英语高分默认"),
    ("af_bella", "kokoro-82m", "Bella (EN-US 女)", "en", "female", "美式英语自然女声"),
    ("af_nicole", "kokoro-82m", "Nicole (EN-US 女)", "en", "female", "美式英语轻柔女声"),
    ("am_adam", "kokoro-82m", "Adam (EN-US 男)", "en", "male", "美式英语浑厚男声"),
    ("am_michael", "kokoro-82m", "Michael (EN-US 男)", "en", "male", "美式英语播音男声"),
    ("bf_emma", "kokoro-82m", "Emma (EN-GB 女)", "en", "female", "英式英语优雅女声"),
    ("bf_isabella", "kokoro-82m", "Isabella (EN-GB 女)", "en", "female", "英式英语知性女声"),
    ("bm_george", "kokoro-82m", "George (EN-GB 男)", "en", "male", "英式英语绅士男声"),
    ("ef_dora", "kokoro-82m", "Dora (Español 西语女)", "es", "female", "西班牙语原生女声"),
    ("em_alex", "kokoro-82m", "Alex (Español 西语男)", "es", "male", "西班牙语原生男声"),
    ("em_santa", "kokoro-82m", "Santa (Español 西语男)", "es", "male", "西班牙语低沉男声"),
    ("ff_siwis", "kokoro-82m", "Siwis (Français 法语女)", "fr", "female", "法语原生女声"),
    ("pf_dora", "kokoro-82m", "Dora (Português 葡语女)", "pt", "female", "巴西葡萄牙语女声"),
    ("pm_alex", "kokoro-82m", "Alex (Português 葡语男)", "pt", "male", "巴西葡萄牙语男声"),
    ("if_sara", "kokoro-82m", "Sara (Italiano 意语女)", "it", "female", "意大利语女声"),
    ("im_nicola", "kokoro-82m", "Nicola (Italiano 意语男)", "it", "male", "意大利语男声"),
    ("zf_xiaoxiao", "kokoro-82m", "晓晓 (中文女)", "zh", "female", "普通话自然女声"),
    ("zf_xiaobei", "kokoro-82m", "晓北 (中文女)", "zh", "female", "普通话亲切女声"),
    ("zm_yunxi", "kokoro-82m", "云希 (中文男)", "zh", "male", "普通话青年男声"),
    ("zm_yunjian", "kokoro-82m", "云健 (中文男)", "zh", "male", "普通话稳重男声"),
    ("jf_alpha", "kokoro-82m", "Alpha (日本語 女)", "ja", "female", "日语女声"),
    ("jm_kumo", "kokoro-82m", "Kumo (日本語 男)", "ja", "male", "日语男声"),
    # Legacy / extra engines
    ("default", "indextts-2.5", "IndexTTS 2.5 Default", "zh", "neutral", "中英情感/多音字"),
    ("clone", "indextts-2.5", "IndexTTS 2.5 Clone", "zh", "neutral", "零样本参考克隆"),
    ("中文女", "fun-cosyvoice3-0.5b", "CosyVoice3 中文女", "zh", "female", "多语种指令控制"),
    ("default", "gpt-sovits-v5", "GPT-SoVITS V5 Clone", "zh", "neutral", "参考音色克隆"),
)

VOICE_CATALOG: list[dict[str, Any]] = [
    {
        "id": vid,
        "model": mdl,
        "name": name,
        "language": lang,
        "gender": gender,
        "description": desc,
        "languages": (
            _QWEN3_LANGS if mdl == "qwen3-tts"
            else _VOXCPM2_LANGS if mdl == "voxcpm2"
            else _OMNIVOICE_LANGS if mdl == "omnivoice"
            else [lang]
        ),
    }
    for vid, mdl, name, lang, gender, desc in _VOICE_ROWS
]

_CACHE_LOCK = threading.Lock()
_GPU_LOCK = threading.RLock()
_METRICS_LOCK = threading.Lock()
_WARMUP_LOCK = threading.Lock()
_FINETUNE_LOCK = threading.Lock()
_EXTRACT_LOCK = threading.Lock()
_PREV_CPU: tuple[int, int] | None = None
_ACTIVE_REQUESTS = 0
_SPAWNING_SUBPROCS = 0
_UNLOAD_GEN = 0
_MODEL_CACHE: OrderedDict[str, Any] = OrderedDict()
_CLONE_PROMPT_CACHE: OrderedDict[str, Any] = OrderedDict()
_MANIFEST_SPECS: dict[str, dict[str, Any]] = {}
_WARMUP_STATE: dict[str, Any] = {
    "status": "idle", "requested": [], "warmed": [], "errors": {},
}
_FINETUNE_PROCS: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}
_EXTRACT_PROCS: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}
_REF_AUDIO_FILE = File(...)
_ADAPTER_ZIP_FILE = File(...)
_OPT_MEDIA_FILE = File(None)
_OPT_ANCHOR_FILE = File(None)
_EXTRACT_MEDIA_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac",
}


class SpeechRequest(BaseModel):
    model: str = Field(default="qwen3-tts")
    input: str = Field(..., min_length=1)
    voice: str = Field(default="default")
    language: str | None = Field(default=None)
    response_format: Literal["wav", "mp3"] = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    emotion: str | None = Field(default=None)
    pinyin_overrides: dict[str, str] | None = Field(default=None)
    instruct: str | None = Field(default=None)
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    lora_voice_id: str | None = Field(default=None)
    lora_scale: float = Field(default=0.7, ge=0.0, le=2.0)
    pause_ms: int = Field(default=180, ge=0, le=2000)


class DesignRequest(BaseModel):
    model: str = Field(default="qwen3-tts")
    input: str = Field(..., min_length=1)
    voice_description: str = Field(..., min_length=2)
    language: str | None = Field(default=None)
    response_format: Literal["wav", "mp3"] = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    pause_ms: int = Field(default=180, ge=0, le=2000)


class WarmupRequest(BaseModel):
    models: list[str] = Field(default_factory=list)
    model_specs: list[dict[str, Any]] | None = Field(default=None)
    background: bool = Field(default=False)


class UnloadRequest(BaseModel):
    force: bool = Field(default=False)


def _adapters_root() -> Path:
    base = Path(os.environ.get("CMS_VOICE_LORAS_DIR", "/content/workspace/voice_loras"))
    if not base.parent.exists():
        base = Path(tempfile.gettempdir()) / "cms_voice_loras"
    base.mkdir(parents=True, exist_ok=True)
    return base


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


def _is_writable_content_dir() -> bool:
    return Path("/content").is_dir() and os.access("/content", os.W_OK | os.X_OK)


def _resolve_tts_hf_repo_source(repo_id: str) -> tuple[str, bool]:
    """Pull TTS HF repo from organized Drive warehouse ``models/tts/<owner>/<repo>`` if cached."""
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if gds is not None else None
    if gds is None or sync_cfg is None or not _is_writable_content_dir():
        return repo_id, False
    owner, repo = gds.sanitize_repo_parts(repo_id)
    local_dir = Path("/content/tts_models") / owner / repo
    if local_dir.is_dir() and any(local_dir.iterdir()):
        return str(local_dir), True
    pulled = gds.pull_hf_repo_from_drive(
        sync_cfg, repo_id, category="tts", local_dir=local_dir
    )
    if pulled is not None and any(pulled.iterdir()):
        return str(pulled), True
    return repo_id, False


def _backup_tts_hf_repo_if_needed(repo_id: str, from_drive: bool) -> None:
    if from_drive or "/" not in repo_id:
        return
    gds = _load_gdrive_sync_mod()
    if gds is not None:
        with contextlib.suppress(Exception):
            gds.enqueue_hf_repo_backup(repo_id, category="tts")


def _finetune_root() -> Path:
    env_override = os.environ.get("CMS_VOICE_FINETUNE_DIR", "").strip()
    if env_override:
        base = Path(env_override)
    elif _is_writable_content_dir():
        base = Path("/content/training/voice_finetune")
    else:
        base = Path(tempfile.gettempdir()) / "cms_voice_finetune_jobs"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _extract_root() -> Path:
    env_override = os.environ.get("CMS_VOICE_EXTRACT_DIR", "").strip()
    if env_override:
        base = Path(env_override)
    elif _is_writable_content_dir():
        base = Path("/content/voice_extracts")
    else:
        base = Path(tempfile.gettempdir()) / "cms_voice_extract_jobs"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _prune_old_job_dirs(root: Path, *, max_age_sec: float = 86400.0) -> None:
    now = time.time()
    with contextlib.suppress(OSError):
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            with contextlib.suppress(OSError):
                if (now - entry.stat().st_mtime) > max_age_sec:
                    shutil.rmtree(entry, ignore_errors=True)


def _validate_slug(raw: str, label: str) -> str:
    cleaned = raw.strip()
    if not _SAFE_SLUG_RE.fullmatch(cleaned) or ".." in cleaned or cleaned.startswith("-"):
        raise HTTPException(400, f"Invalid {label}: '{raw}'")
    return cleaned


def _validate_cli_token(raw: str, label: str, *, allow_slash: bool = False) -> str:
    cleaned = raw.strip()
    if not cleaned or cleaned.startswith("-") or "\x00" in cleaned or "\n" in cleaned:
        raise HTTPException(400, f"Unsafe {label} parameter")
    if allow_slash and ".." in Path(cleaned.replace("\\", "/")).parts:
        raise HTTPException(400, f"Path traversal forbidden in {label}")
    if not allow_slash and not re.fullmatch(r"[a-zA-Z0-9._-]{1,40}", cleaned):
        raise HTTPException(400, f"Invalid {label} value")
    return cleaned


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    buf = bytearray()
    chunk_size = 1024 * 1024
    while chunk := await upload.read(chunk_size):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(413, f"{label} exceeds maximum allowed size ({max_bytes} bytes)")
    if not buf:
        raise HTTPException(400, f"{label} must not be empty")
    return bytes(buf)


def _is_valid_adapter_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "adapter_config.json").is_file() or (path / "lora_weights.safetensors").is_file()


def _read_adapter_digest(path: Path) -> str:
    df = path / ".digest"
    if df.is_file():
        with contextlib.suppress(OSError):
            return df.read_text(encoding="utf-8").strip()
    return ""


def _clear_all_caches(*, lora_slug: str | None = None) -> None:
    with _GPU_LOCK, _CACHE_LOCK:
        if lora_slug is None:
            _MODEL_CACHE.clear()
            _CLONE_PROMPT_CACHE.clear()
        else:
            needle = f":lora:{lora_slug}"
            for k in [key for key in _MODEL_CACHE if needle in key]:
                _MODEL_CACHE.pop(k, None)
            for k in [key for key in _CLONE_PROMPT_CACHE if lora_slug in key]:
                _CLONE_PROMPT_CACHE.pop(k, None)
    _empty_cuda_cache()


def _register_manifest_specs(specs: list[dict[str, Any]] | None) -> None:
    if not specs:
        return
    with _CACHE_LOCK:
        for item in specs:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "").strip()
            if mid:
                _MANIFEST_SPECS[mid.lower()] = dict(item)


def _load_manifest_file(path: str | None) -> None:
    if not path:
        return
    p = Path(path)
    if not p.is_file():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _register_manifest_specs(data.get("tts_models"))
            models_list = data.get("models")
            if isinstance(models_list, list):
                tts_only = [
                    x for x in models_list
                    if isinstance(x, dict) and str(x.get("engine") or "").lower() == "tts"
                ]
                _register_manifest_specs(tts_only)
    except Exception as exc:
        print(f"[tts_worker] manifest load ignored ({path}): {exc}", flush=True)


def _torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError:
        return None


def _detect_device() -> str:
    t = _torch()
    return "cuda:0" if t and t.cuda.is_available() else "cpu"


def _empty_cuda_cache() -> None:
    gc.collect()
    if (t := _torch()) and t.cuda.is_available():
        t.cuda.empty_cache()


def _cache_get(key: str) -> Any | None:
    with _CACHE_LOCK:
        if (val := _MODEL_CACHE.get(key)) is not None:
            _MODEL_CACHE.move_to_end(key)
        return val


def _cache_put(key: str, engine: Any) -> Any:
    evicted = False
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            _MODEL_CACHE[key] = engine
            _MODEL_CACHE.move_to_end(key)
            return engine
        while len(_MODEL_CACHE) >= MAX_RESIDENT_ENGINES:
            _MODEL_CACHE.popitem(last=False)
            evicted = True
        _MODEL_CACHE[key] = engine
        if evicted:
            _CLONE_PROMPT_CACHE.clear()
    if evicted:
        _empty_cuda_cache()
    return engine


def _prompt_cache_get(key: str) -> Any | None:
    with _CACHE_LOCK:
        if (val := _CLONE_PROMPT_CACHE.get(key)) is not None:
            _CLONE_PROMPT_CACHE.move_to_end(key)
        return val


def _prompt_cache_put(key: str, val: Any) -> Any:
    with _CACHE_LOCK:
        _CLONE_PROMPT_CACHE[key] = val
        _CLONE_PROMPT_CACHE.move_to_end(key)
        while len(_CLONE_PROMPT_CACHE) > MAX_CLONE_PROMPTS:
            _CLONE_PROMPT_CACHE.popitem(last=False)
    return val


def _resolve_language_name(language: str | None, text: str) -> str:
    if language:
        key = language.strip().lower()
        if key in _LANG_TO_FULL:
            return _LANG_TO_FULL[key]
        if key and key != "auto":
            return language.strip().title()
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "Chinese"
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return "Japanese"
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "Korean"
    return "Auto"


def _apply_pronunciation_overrides(
    text: str, overrides: dict[str, str] | None, *, style: Literal["paren", "bracket"] = "paren"
) -> str:
    if not overrides:
        return text
    out = text
    for word, repl in overrides.items():
        w, r = word.strip(), repl.strip()
        if not w or not r:
            continue
        if style == "bracket":
            out = out.replace(w, r if (r.startswith("[") and r.endswith("]")) else f"[{r}]")
        else:
            out = out.replace(w, f"{w}({r})")
    return out


def _split_long_text(text: str, max_chars: int = 280) -> list[str]:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？\n;；])\s*", cleaned) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if len(part) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(part), max_chars):
                seg = part[i : i + max_chars].strip()
                if seg:
                    chunks.append(seg)
            continue
        sep = " " if (cur and ord(cur[-1]) < 128 and ord(part[0]) < 128) else ""
        if cur and len(cur) + len(sep) + len(part) > max_chars:
            chunks.append(cur)
            cur = part
        else:
            cur = f"{cur}{sep}{part}" if cur else part
    if cur:
        chunks.append(cur)
    return chunks or [cleaned]


def _encode_wav_bytes(samples: Any, sample_rate: int) -> bytes:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"numpy not installed: {exc}") from exc
    arr = np.clip(np.asarray(samples, dtype=np.float32).squeeze(), -1.0, 1.0)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())
    return buf.getvalue()


def _stitch_wav_segments(segments: list[tuple[Any, int]], pause_ms: int = 180) -> bytes:
    import numpy as np  # type: ignore[import-not-found]

    if not segments:
        raise HTTPException(500, "TTS returned empty audio segments")
    sr = segments[0][1]
    silence = (
        np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32) if pause_ms > 0 else None
    )
    arrays: list[Any] = []
    for idx, (arr, _seg_sr) in enumerate(segments):
        a = np.asarray(arr, dtype=np.float32).squeeze()
        if a.ndim > 1:
            a = a.mean(axis=0)
        arrays.append(a)
        if silence is not None and idx < len(segments) - 1:
            arrays.append(silence)
    return _encode_wav_bytes(np.concatenate(arrays, axis=-1), sample_rate=sr)


def _apply_atempo_speed(wav_bytes: bytes, speed: float) -> bytes:
    if abs(speed - 1.0) <= 0.02 or shutil.which("ffmpeg") is None:
        return wav_bytes
    factors: list[str] = []
    rem = max(0.25, min(4.0, float(speed)))
    while rem > 2.0:
        factors.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        factors.append("atempo=0.5")
        rem /= 0.5
    factors.append(f"atempo={rem:.4f}")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src:
        src.write(wav_bytes)
        src_path = Path(src.name)
    dst_path = src_path.with_name(f"{src_path.stem}_spd.wav")
    try:
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_path), "-filter:a", ",".join(factors), str(dst_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        if res.returncode == 0 and dst_path.is_file() and dst_path.stat().st_size > 44:
            return dst_path.read_bytes()
        return wav_bytes
    finally:
        src_path.unlink(missing_ok=True)
        dst_path.unlink(missing_ok=True)


def _format_audio_response(wav_bytes: bytes, response_format: str) -> Response:
    if response_format != "mp3":
        return Response(content=wav_bytes, media_type="audio/wav")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src:
        src.write(wav_bytes)
        src_path = Path(src.name)
    dst_path = src_path.with_suffix(".mp3")
    try:
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_path), "-codec:a", "libmp3lame", "-q:a", "2", str(dst_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        if res.returncode != 0 or not dst_path.exists():
            raise HTTPException(status_code=500, detail="ffmpeg mp3 encoding failed")
        return Response(content=dst_path.read_bytes(), media_type="audio/mpeg")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"ffmpeg unavailable: {exc}") from exc
    finally:
        src_path.unlink(missing_ok=True)
        dst_path.unlink(missing_ok=True)


def _normalize_model(model_id: str) -> str:
    m = model_id.strip().lower()
    spec = _MANIFEST_SPECS.get(m)
    if spec:
        backend = str(spec.get("backend") or "").strip().lower()
        if backend:
            m = backend
        else:
            repo = str(spec.get("hf_repo") or "").lower()
            if "voxcpm" in repo:
                return "voxcpm2"
            if "omnivoice" in repo:
                return "omnivoice"
            if "qwen3-tts" in repo:
                return "qwen3-tts"
            if "kokoro" in repo:
                return "kokoro-82m"
            if "cosyvoice" in repo:
                return "fun-cosyvoice3-0.5b"
            if "indextts" in repo:
                return "indextts-2.5"
    aliases = {
        "indextts": "indextts-2.5",
        "indextts2": "indextts-2.5",
        "cosyvoice": "fun-cosyvoice3-0.5b",
        "gpt-sovits": "gpt-sovits-v5",
        "voxcpm": "voxcpm2",
        "voxcpm2-2b-48khz-tts": "voxcpm2",
        "omnivoice-0.6b-fp16": "omnivoice",
        "omnivoice-cpp-gguf-q8": "omnivoice",
        "qwen3-tts-1.7b-cpp-gguf-q8": "qwen3-tts",
        "qwen3-tts-voicedesign": "qwen3-tts",
        "qwen3-tts-base": "qwen3-tts",
    }
    if m in aliases:
        return aliases[m]
    if "voxcpm" in m:
        return "voxcpm2"
    if "omnivoice" in m:
        return "omnivoice"
    if "qwen3-tts" in m:
        return "qwen3-tts"
    if "kokoro" in m:
        return "kokoro-82m"
    return m


def _resolve_adapter_dir(lora_voice_id: str | None) -> Path | None:
    if not lora_voice_id:
        return None
    slug = _validate_slug(lora_voice_id, "lora_voice_id")
    candidate = _adapters_root() / slug
    if _is_valid_adapter_dir(candidate):
        return candidate
    nested = candidate / "adapter"
    if _is_valid_adapter_dir(nested):
        return nested
    return None


# ── Engine Loaders ────────────────────────────────────────────────────────────


def _load_indextts25() -> Any:
    if (cached := _cache_get("indextts-2.5")) is not None:
        return cached
    try:
        from indextts.infer_v2 import IndexTTS2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"IndexTTS 2.5 package not installed: {exc}") from exc
    d = os.environ.get("INDEXTTS2_MODEL_DIR", "/content/models/IndexTTS-2.5")
    c = os.environ.get("INDEXTTS2_CONFIG", f"{d}/config.yaml")
    eng = IndexTTS2(cfg_path=c, model_dir=d) if Path(c).is_file() else IndexTTS2()
    return _cache_put("indextts-2.5", eng)


def _load_cosyvoice3() -> Any:
    if (cached := _cache_get("fun-cosyvoice3-0.5b")) is not None:
        return cached
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"Fun-CosyVoice3 package not installed: {exc}") from exc
    mid = os.environ.get("COSYVOICE3_MODEL_ID", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    return _cache_put("fun-cosyvoice3-0.5b", CosyVoice2(mid))


def _load_gpt_sovits_v5() -> Any:
    if (cached := _cache_get("gpt-sovits-v5")) is not None:
        return cached
    try:
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"GPT-SoVITS V5 package not installed: {exc}") from exc
    c = os.environ.get("GPT_SOVITS_CONFIG", "/content/models/GPT-SoVITS-v5/tts_infer.yaml")
    return _cache_put("gpt-sovits-v5", TTS(TTS_Config(c) if Path(c).is_file() else TTS_Config()))


def _load_qwen3_tts(
    variant: Literal["custom_voice", "base", "voice_design"] = "custom_voice",
    lora_dir: Path | None = None,
) -> Any:
    key = f"qwen3-tts:{variant}" + (f":lora:{lora_dir.name}" if lora_dir else "")
    if (cached := _cache_get(key)) is not None:
        return cached
    try:
        import torch  # type: ignore[import-not-found]
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"qwen-tts not installed: {exc}") from exc
    env_map = {
        "custom_voice": (
            "QWEN3_TTS_CUSTOM_MODEL_ID",
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        ),
        "base": ("QWEN3_TTS_BASE_MODEL_ID", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
        "voice_design": (
            "QWEN3_TTS_DESIGN_MODEL_ID",
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        ),
    }
    env_key, default_repo = env_map[variant]
    mid = os.environ.get(env_key, default_repo)
    if lora_dir and (meta_f := lora_dir / "adapter_meta.json").is_file():
        with contextlib.suppress(Exception):
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            if isinstance(meta.get("base_model"), str) and meta["base_model"].strip():
                mid = meta["base_model"].strip()
    dt = torch.float16 if os.environ.get("DISABLE_BF16", "0") == "1" else torch.bfloat16
    load_src, from_drive = _resolve_tts_hf_repo_source(mid)
    try:
        eng = Qwen3TTSModel.from_pretrained(
            load_src, device_map=_detect_device(), dtype=dt, attn_implementation="sdpa"
        )
    except Exception:
        if not from_drive:
            raise
        from_drive = False
        eng = Qwen3TTSModel.from_pretrained(
            mid, device_map=_detect_device(), dtype=dt, attn_implementation="sdpa"
        )
    _backup_tts_hf_repo_if_needed(mid, from_drive)
    if lora_dir is not None and (lora_dir / "adapter_config.json").is_file():
        try:
            from peft import PeftModel  # type: ignore[import-not-found]

            core = getattr(eng, "model", eng)
            if hasattr(core, "talker"):
                core.talker = PeftModel.from_pretrained(core.talker, str(lora_dir))
        except Exception as exc:
            raise HTTPException(500, f"Failed to load Qwen3-TTS LoRA adapter: {exc}") from exc
    return _cache_put(key, eng)


def _load_voxcpm2(lora_dir: Path | None = None) -> Any:
    key = "voxcpm2" + (f":lora:{lora_dir.name}" if lora_dir else "")
    if (cached := _cache_get(key)) is not None:
        return cached
    try:
        from voxcpm import VoxCPM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"voxcpm not installed: {exc}") from exc
    mid = os.environ.get("VOXCPM2_MODEL_ID", "openbmb/VoxCPM2")
    load_src, from_drive = _resolve_tts_hf_repo_source(mid)
    kw: dict[str, Any] = {"hf_model_id": load_src, "load_denoiser": False}
    if lora_dir is not None:
        wpath = lora_dir / "lora_weights.safetensors"
        cpath = lora_dir / "lora_config.json"
        if wpath.is_file():
            kw["lora_weights_path"] = str(wpath)
            if cpath.is_file():
                with contextlib.suppress(Exception):
                    from voxcpm.model.voxcpm import LoRAConfig  # type: ignore[import-not-found]

                    kw["lora_config"] = LoRAConfig(**json.loads(cpath.read_text(encoding="utf-8")))
    try:
        eng = VoxCPM.from_pretrained(**kw)
    except Exception:
        if from_drive:
            from_drive = False
            kw["hf_model_id"] = mid
            try:
                eng = VoxCPM.from_pretrained(**kw)
            except TypeError:
                eng = VoxCPM.from_pretrained(mid, load_denoiser=False)
        else:
            eng = VoxCPM.from_pretrained(mid, load_denoiser=False)
    _backup_tts_hf_repo_if_needed(mid, from_drive)
    return _cache_put(key, eng)


def _load_omnivoice() -> Any:
    if (cached := _cache_get("omnivoice")) is not None:
        return cached
    try:
        import torch  # type: ignore[import-not-found]
        from omnivoice import OmniVoice  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(503, f"omnivoice not installed: {exc}") from exc
    mid = os.environ.get("OMNIVOICE_MODEL_ID", "k2-fsa/OmniVoice")
    dt = torch.float16 if os.environ.get("DISABLE_BF16", "0") == "1" else torch.bfloat16
    load_src, from_drive = _resolve_tts_hf_repo_source(mid)
    try:
        eng = OmniVoice.from_pretrained(load_src, device_map=_detect_device(), dtype=dt)
    except Exception:
        if not from_drive:
            raise
        from_drive = False
        eng = OmniVoice.from_pretrained(mid, device_map=_detect_device(), dtype=dt)
    _backup_tts_hf_repo_if_needed(mid, from_drive)
    return _cache_put("omnivoice", eng)


# ── Synthesis Functions ───────────────────────────────────────────────────────


def _synthesize_indextts(
    text: str, speed: float, emotion: str | None = None,
    pinyin_overrides: dict[str, str] | None = None, ref_audio: Path | None = None,
) -> bytes:
    engine = _load_indextts25()
    text = _apply_pronunciation_overrides(text, pinyin_overrides, style="paren")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        kw: dict[str, Any] = {
            "spk_audio_prompt": str(ref_audio) if ref_audio else None,
            "text": text, "output_path": str(out_path), "speed": speed,
        }
        if emotion:
            kw.update(emo_text=emotion, use_emo_text=True)
        engine.infer(**kw)
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise HTTPException(500, "IndexTTS 2.5 returned empty audio")
        return out_path.read_bytes()
    finally:
        out_path.unlink(missing_ok=True)


def _synthesize_cosyvoice(
    text: str, voice: str, speed: float, instruct: str | None = None,
    ref_audio: Path | None = None, ref_text: str | None = None,
) -> bytes:
    import numpy as np  # type: ignore[import-not-found]

    engine = _load_cosyvoice3()
    spk = voice if voice and voice != "default" else "中文女"
    if ref_audio is not None:
        gen = engine.inference_zero_shot(text, ref_text or "", str(ref_audio), speed=speed)
    elif instruct:
        gen = engine.inference_instruct2(text, instruct, spk, speed=speed)
    else:
        gen = engine.inference_sft(text, spk, speed=speed)
    chunks = [
        x["tts_speech"].cpu().numpy() if hasattr(x["tts_speech"], "cpu") else x["tts_speech"]
        for x in gen if isinstance(x, dict) and x.get("tts_speech") is not None
    ]
    if not chunks:
        raise HTTPException(500, "CosyVoice3 returned empty audio")
    sr = int(getattr(engine, "sample_rate", 24000))
    return _encode_wav_bytes(np.concatenate(chunks, axis=-1), sample_rate=sr)


def _synthesize_gpt_sovits(
    text: str, speed: float, ref_audio: Path | None = None, ref_text: str | None = None,
) -> bytes:
    engine = _load_gpt_sovits_v5()
    if ref_audio is None:
        raise HTTPException(400, "GPT-SoVITS V5 requires reference_audio via /v1/audio/clone")
    req = {
        "text": text, "text_lang": "auto", "ref_audio_path": str(ref_audio),
        "prompt_text": ref_text or "", "prompt_lang": "auto", "speed_factor": speed,
    }
    sr, audio = next(engine.run(req))
    return _encode_wav_bytes(audio, sample_rate=int(sr))


def _resolve_kokoro_voice_and_lang(voice: str, language: str | None = None) -> tuple[str, str]:
    v = voice.strip() if voice and voice.strip() != "default" else "af_heart"
    if language and language.strip().lower() in _LANG_TO_KOKORO:
        lang = _LANG_TO_KOKORO[language.strip().lower()]
        if v[0].lower() != lang and v == "af_heart":
            defaults = {
                "a": "af_heart", "b": "bf_emma", "e": "ef_dora", "f": "ff_siwis",
                "p": "pf_dora", "i": "if_sara", "z": "zf_xiaoxiao", "j": "jf_alpha",
            }
            v = defaults.get(lang, v)
    elif len(v) >= 3 and v[0].lower() in _KOKORO_PREFIX_CODES and v[2] == "_":
        lang = v[0].lower()
    else:
        lang = "a"
    return v, lang


def _synthesize_kokoro(
    text: str, voice: str, speed: float, language: str | None = None
) -> bytes:
    try:
        import numpy as np  # type: ignore[import-not-found]
        from kokoro import KPipeline  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"kokoro not installed: {exc}") from exc
    v, lang = _resolve_kokoro_voice_and_lang(voice, language)
    key = f"kokoro-82m:{lang}"
    pipeline = _cache_get(key) or _cache_put(key, KPipeline(lang_code=lang))
    chunks = [a for _g, _p, a in pipeline(text, voice=v, speed=speed) if a is not None]
    if not chunks:
        raise HTTPException(status_code=500, detail="Kokoro returned empty audio")
    return _encode_wav_bytes(np.concatenate(chunks), sample_rate=24000)


def _apply_peft_lora_scale(eng: Any, lora_scale: float | None) -> None:
    """Apply runtime LoRA scaling factor on PEFT talker layers when present."""
    if lora_scale is None:
        return
    core = getattr(eng, "model", eng)
    talker = getattr(core, "talker", None)
    if talker is None:
        return
    scale = max(0.0, min(2.0, float(lora_scale)))
    with contextlib.suppress(Exception):
        for mod in talker.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                if not hasattr(mod, "_cms_base_scaling"):
                    mod._cms_base_scaling = dict(mod.scaling)
                for adapter_name, base_val in mod._cms_base_scaling.items():
                    mod.scaling[adapter_name] = float(base_val) * scale


def _synthesize_qwen3(
    text: str,
    voice: str,
    *,
    language: str | None = None,
    speed: float = 1.0,
    instruct: str | None = None,
    emotion: str | None = None,
    pinyin_overrides: dict[str, str] | None = None,
    ref_audio: Path | None = None,
    ref_audio_sha: str | None = None,
    ref_text: str | None = None,
    x_vector_only: bool | None = None,
    voice_description: str | None = None,
    lora_dir: Path | None = None,
    lora_scale: float | None = None,
    pause_ms: int = 180,
) -> bytes:
    cleaned = _apply_pronunciation_overrides(text, pinyin_overrides, style="paren")
    lang = _resolve_language_name(language, cleaned)
    chunks = _split_long_text(cleaned, max_chars=280)
    eff_instruct = " ".join(x.strip() for x in (instruct or "", emotion or "") if x.strip())

    # If a LoRA adapter carries reference.wav and caller didn't pass ref_audio, use it
    eff_ref = ref_audio
    eff_ref_text = ref_text
    if eff_ref is None and lora_dir is not None and (lora_dir / "reference.wav").is_file():
        eff_ref = lora_dir / "reference.wav"
        if not eff_ref_text and (meta_f := lora_dir / "adapter_meta.json").is_file():
            with contextlib.suppress(Exception):
                meta = json.loads(meta_f.read_text(encoding="utf-8"))
                eff_ref_text = str(meta.get("reference_text") or "") or None

    segments: list[tuple[Any, int]] = []
    with _GPU_LOCK:
        if voice_description:
            eng = _load_qwen3_tts("voice_design")
            for seg in chunks:
                wavs, sr = eng.generate_voice_design(
                    text=seg, language=lang, instruct=voice_description
                )
                segments.append((wavs[0], int(sr)))
        elif eff_ref is not None:
            eng = _load_qwen3_tts("base", lora_dir=lora_dir)
            if lora_dir is not None:
                _apply_peft_lora_scale(eng, lora_scale)
            xvec = bool(x_vector_only) if x_vector_only is not None else (not bool(eff_ref_text))
            clone_prompt = None
            eff_sha = ref_audio_sha
            if eff_sha is None and eff_ref.is_file():
                eff_sha = hashlib.sha256(eff_ref.read_bytes()).hexdigest()[:24]
            if eff_sha and hasattr(eng, "create_voice_clone_prompt"):
                lora_tag = (
                    f"{lora_dir.name}:{_read_adapter_digest(lora_dir)}" if lora_dir else "none"
                )
                pkey = f"qwen3:base:{lora_tag}:{eff_sha}:{eff_ref_text or ''}:{int(xvec)}"
                clone_prompt = _prompt_cache_get(pkey)
                if clone_prompt is None:
                    clone_prompt = eng.create_voice_clone_prompt(
                        ref_audio=str(eff_ref),
                        ref_text=eff_ref_text or "",
                        x_vector_only_mode=xvec,
                    )
                    _prompt_cache_put(pkey, clone_prompt)
            for seg in chunks:
                if clone_prompt is not None:
                    wavs, sr = eng.generate_voice_clone(
                        text=seg, language=lang, voice_clone_prompt=clone_prompt
                    )
                else:
                    wavs, sr = eng.generate_voice_clone(
                        text=seg, language=lang, ref_audio=str(eff_ref),
                        ref_text=eff_ref_text or "", x_vector_only_mode=xvec,
                    )
                segments.append((wavs[0], int(sr)))
        else:
            # Never load a Base-trained LoRA onto custom_voice without a reference clip
            eng = _load_qwen3_tts("custom_voice", lora_dir=None)
            spk = voice if voice and voice.lower() not in ("default", "clone") else "Vivian"
            for seg in chunks:
                wavs, sr = eng.generate_custom_voice(
                    text=seg, language=lang, speaker=spk, instruct=eff_instruct
                )
                segments.append((wavs[0], int(sr)))
    wav = _stitch_wav_segments(segments, pause_ms=pause_ms)
    return _apply_atempo_speed(wav, speed)


def _synthesize_voxcpm2(
    text: str,
    *,
    speed: float = 1.0,
    instruct: str | None = None,
    emotion: str | None = None,
    voice_description: str | None = None,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    cfg_value: float | None = None,
    inference_timesteps: int | None = None,
    lora_dir: Path | None = None,
    pause_ms: int = 180,
) -> bytes:
    eng = _load_voxcpm2(lora_dir=lora_dir)
    sr = int(getattr(getattr(eng, "tts_model", eng), "sample_rate", 48000))
    cfg = float(cfg_value) if cfg_value is not None else 2.0
    steps = int(inference_timesteps) if inference_timesteps is not None else 10
    style_desc = voice_description or " ".join(
        x.strip() for x in (instruct or "", emotion or "") if x.strip()
    )
    chunks = _split_long_text(text, max_chars=260)
    segments: list[tuple[Any, int]] = []
    for seg in chunks:
        eff_text = f"({style_desc}) {seg}" if (style_desc and ref_audio is None) else seg
        if style_desc and ref_audio is not None and not ref_text:
            eff_text = f"({style_desc}) {seg}"
        kw: dict[str, Any] = {"text": eff_text, "cfg_value": cfg, "inference_timesteps": steps}
        if ref_audio is not None:
            if ref_text and ref_text.strip():
                kw["prompt_wav_path"] = str(ref_audio)
                kw["prompt_text"] = ref_text.strip()
            else:
                kw["reference_wav_path"] = str(ref_audio)
        try:
            wav = eng.generate(**kw)
        except TypeError:
            kw.pop("reference_wav_path", None)
            if ref_audio is not None:
                kw["prompt_wav_path"] = str(ref_audio)
                kw["prompt_text"] = ref_text or ""
            wav = eng.generate(**kw)
        segments.append((wav, sr))
    out = _stitch_wav_segments(segments, pause_ms=pause_ms)
    return _apply_atempo_speed(out, speed)


def _synthesize_omnivoice(
    text: str,
    *,
    language: str | None = None,
    speed: float = 1.0,
    instruct: str | None = None,
    emotion: str | None = None,
    voice_description: str | None = None,
    pinyin_overrides: dict[str, str] | None = None,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    cfg_value: float | None = None,
    inference_timesteps: int | None = None,
    pause_ms: int = 180,
) -> bytes:
    eng = _load_omnivoice()
    cleaned = _apply_pronunciation_overrides(text, pinyin_overrides, style="bracket")
    lang = _resolve_language_name(language, cleaned)
    eff_instruct = voice_description or " ".join(
        x.strip() for x in (instruct or "", emotion or "") if x.strip()
    )
    chunks = _split_long_text(cleaned, max_chars=280)
    segments: list[tuple[Any, int]] = []
    for seg in chunks:
        kw: dict[str, Any] = {
            "text": seg,
            "speed": speed,
            "num_step": int(inference_timesteps) if inference_timesteps is not None else 24,
            "guidance_scale": float(cfg_value) if cfg_value is not None else 2.0,
        }
        if lang and lang != "Auto":
            kw["language"] = lang
        if ref_audio is not None:
            kw["ref_audio"] = str(ref_audio)
            if ref_text:
                kw["ref_text"] = ref_text
        elif eff_instruct:
            kw["instruct"] = eff_instruct
        audio = eng.generate(**kw)
        arr = audio[0] if isinstance(audio, (list, tuple)) else audio
        if hasattr(arr, "cpu"):
            arr = arr.cpu().numpy()
        segments.append((arr, int(getattr(eng, "sample_rate", 24000))))
    return _stitch_wav_segments(segments, pause_ms=pause_ms)


def _warmup_model(model_id: str) -> str:
    norm = _normalize_model(model_id)
    loaders: dict[str, tuple[str, Any]] = {
        "qwen3-tts": ("qwen3-tts:custom_voice", lambda: _load_qwen3_tts("custom_voice")),
        "voxcpm2": ("voxcpm2", _load_voxcpm2),
        "omnivoice": ("omnivoice", _load_omnivoice),
        "indextts-2.5": ("indextts-2.5", _load_indextts25),
        "fun-cosyvoice3-0.5b": ("fun-cosyvoice3-0.5b", _load_cosyvoice3),
        "gpt-sovits-v5": ("gpt-sovits-v5", _load_gpt_sovits_v5),
    }
    if entry := loaders.get(norm):
        entry[1]()
        return entry[0]
    if norm == "kokoro-82m":
        try:
            from kokoro import KPipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HTTPException(503, f"kokoro not installed: {exc}") from exc
        if _cache_get("kokoro-82m:a") is None:
            _cache_put("kokoro-82m:a", KPipeline(lang_code="a"))
        return "kokoro-82m:a"
    raise HTTPException(400, f"Unsupported TTS model '{model_id}'")


# ── Telemetry Helpers ─────────────────────────────────────────────────────────


def _get_unload_gen() -> int:
    with _WARMUP_LOCK:
        return _UNLOAD_GEN


def _bump_unload_gen() -> int:
    global _UNLOAD_GEN
    with _WARMUP_LOCK:
        _UNLOAD_GEN += 1
        return _UNLOAD_GEN


def _busy_409(message: str) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={"code": "runtime_busy", "message": message},
    )


def _active_gpu_subprocess_labels_locked() -> list[str]:
    active: list[str] = []
    for jid, (proc, _sf) in _FINETUNE_PROCS.items():
        if proc.poll() is None:
            active.append(f"finetune:{jid}")
    for jid, (proc, _sf) in _EXTRACT_PROCS.items():
        if proc.poll() is None:
            active.append(f"extract:{jid}")
    return active


def _active_gpu_subprocess_labels() -> list[str]:
    with _FINETUNE_LOCK, _EXTRACT_LOCK:
        return _active_gpu_subprocess_labels_locked()


def _assert_no_active_gpu_subprocesses() -> None:
    with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
        active_sub = _active_gpu_subprocess_labels_locked()
        if active_sub:
            raise _busy_409(
                f"TTS GPU busy with active background task ({', '.join(active_sub)}); "
                "wait for completion or cancel first"
            )
        if _SPAWNING_SUBPROCS > 0:
            raise _busy_409("TTS GPU busy launching a fine-tune or extraction job")


def _acquire_inference_slot() -> None:
    global _ACTIVE_REQUESTS
    with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
        active_sub = _active_gpu_subprocess_labels_locked()
        if active_sub:
            raise _busy_409(
                f"TTS GPU busy with active background task ({', '.join(active_sub)}); "
                "wait for completion or cancel first"
            )
        if _SPAWNING_SUBPROCS > 0:
            raise _busy_409("TTS GPU busy launching a fine-tune or extraction job")
        _ACTIVE_REQUESTS += 1


@contextlib.contextmanager
def _reserve_subprocess_launch(kind: str) -> Any:
    global _SPAWNING_SUBPROCS
    with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
        if _ACTIVE_REQUESTS > 0:
            raise _busy_409(
                f"Cannot start {kind}: TTS GPU busy with {_ACTIVE_REQUESTS} active request(s)"
            )
        active_sub = _active_gpu_subprocess_labels_locked()
        if active_sub or _SPAWNING_SUBPROCS > 0:
            desc = ", ".join(active_sub) if active_sub else "spawning_job"
            raise _busy_409(f"Cannot start {kind}: TTS GPU busy with active job ({desc})")
        _SPAWNING_SUBPROCS += 1
    _bump_unload_gen()
    try:
        yield
    finally:
        with _METRICS_LOCK:
            _SPAWNING_SUBPROCS = max(0, _SPAWNING_SUBPROCS - 1)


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
            res["gpu_util_pct"], u, t = vals[0], vals[1], vals[2]
            res["vram_used_gb"] = round(u / 1024.0, 2) if u is not None else None
            res["vram_total_gb"] = round(t / 1024.0, 2) if t is not None else None
            res["gpu_temp_c"], res["gpu_power_w"], res["gpu_power_limit_w"] = vals[3:6]
    except (OSError, subprocess.SubprocessError):
        pass
    return res


def _read_ram_metrics() -> tuple[float | None, float | None]:
    meminfo, tk, ak = Path("/proc/meminfo"), None, None
    if not meminfo.is_file():
        return None, None
    try:
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemTotal:"):
                tk = int(ln.split()[1])
            elif ln.startswith("MemAvailable:") or (ln.startswith("MemFree:") and ak is None):
                ak = int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    if not tk or tk <= 0:
        return None, None
    gb = 1024.0**2
    return round(max(0, tk - (ak or 0)) / gb, 2), round(tk / gb, 2)


def _read_cpu_metrics() -> tuple[float | None, int | None]:
    global _PREV_CPU
    cores, stat_path = os.cpu_count() or 1, Path("/proc/stat")
    if stat_path.is_file():
        try:
            first_line = stat_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.startswith("cpu "):
                nums = [int(x) for x in first_line.split()[1:]]
                idle, total = nums[3] + (nums[4] if len(nums) > 4 else 0), sum(nums)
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
    target, gb = Path("/content") if Path("/content").exists() else Path("/"), 1024.0**3
    try:
        u = shutil.disk_usage(str(target))
        du, dt, df = round(u.used / gb, 2), round(u.total / gb, 2), round(u.free / gb, 2)
    except OSError:
        du = dt = df = None
    return {"disk_used_gb": du, "disk_total_gb": dt, "disk_free_gb": df, "models_disk_gb": None}


def _collect_hardware_telemetry() -> dict[str, Any]:
    ru, rt = _read_ram_metrics()
    cpu, cores = _read_cpu_metrics()
    with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
        active = _ACTIVE_REQUESTS + len(_active_gpu_subprocess_labels_locked())
    return {
        **_read_gpu_metrics(), "ram_used_gb": ru, "ram_total_gb": rt, "cpu_util_pct": cpu,
        "cpu_cores": cores, **_read_disk_metrics(), "queue_running": active, "queue_pending": 0,
        "source": "tts_worker", "collected_at": datetime.now(UTC).isoformat(),
    }


def _prewarm_background(models: list[str], start_gen: int | None = None) -> None:
    gen = _get_unload_gen() if start_gen is None else start_gen
    with _WARMUP_LOCK:
        if gen != _UNLOAD_GEN:
            return
        _WARMUP_STATE.update(status="warming", requested=list(models), warmed=[], errors={})
    aborted = False
    for m in models:
        if _get_unload_gen() != gen or _active_gpu_subprocess_labels():
            aborted = True
            break
        try:
            with _GPU_LOCK:
                if _get_unload_gen() != gen or _active_gpu_subprocess_labels():
                    aborted = True
                    break
                key = _warmup_model(m)
                if _get_unload_gen() != gen:
                    with _CACHE_LOCK:
                        _MODEL_CACHE.clear()
                        _CLONE_PROMPT_CACHE.clear()
                    _empty_cuda_cache()
                    aborted = True
                    break
            with _WARMUP_LOCK:
                _WARMUP_STATE["warmed"].append(key)
        except Exception as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            print(f"[tts_worker] startup prewarm skipped for {m}: {detail}", flush=True)
            with _WARMUP_LOCK:
                _WARMUP_STATE["errors"][m] = str(detail)
    with _WARMUP_LOCK:
        if aborted or gen != _UNLOAD_GEN:
            _WARMUP_STATE["status"] = "idle"
        else:
            _WARMUP_STATE["status"] = (
                "ready" if _WARMUP_STATE["warmed"] or not _WARMUP_STATE["errors"] else "degraded"
            )


def _spawn_finetune_process(
    *,
    job_id: str,
    slug: str,
    norm: str,
    language: str,
    dataset_dir: Path,
    job_dir: Path,
    epochs: int,
    learning_rate: float,
    lora_rank: int,
    lora_alpha: int,
    auto_transcribe: bool,
) -> dict[str, Any]:
    safe_lang = _validate_cli_token(language or "auto", "language")
    trainer = Path(__file__).resolve().with_name("tts_finetune.py")
    if not trainer.is_file():
        raise HTTPException(503, f"tts_finetune.py not found at {trainer}")
    with _reserve_subprocess_launch("finetune"):
        _prune_old_job_dirs(_finetune_root())
        _clear_all_caches()
        output_dir = job_dir / "out"
        publish_dir = _adapters_root() / slug
        status_file = job_dir / "status.json"
        base_model = "openbmb/VoxCPM2" if norm == "voxcpm2" else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        cmd = [
            sys.executable, str(trainer),
            "--job-id", job_id, "--voice-id", slug, "--backend", norm,
            "--model-id", base_model, "--language", safe_lang,
            "--dataset-dir", str(dataset_dir), "--output-dir", str(output_dir),
            "--publish-dir", str(publish_dir),
            "--status-file", str(status_file), "--epochs", str(epochs),
            "--learning-rate", str(learning_rate), "--lora-rank", str(lora_rank),
            "--lora-alpha", str(lora_alpha),
        ]
        if auto_transcribe:
            cmd.append("--auto-transcribe")
        init_status = {
            "job_id": job_id, "voice_id": slug, "backend": norm, "status": "queued",
            "progress": 0.0, "current_step": 0, "total_steps": 0, "loss": None,
            "logs_tail": "[finetune] queued on Colab GPU...",
        }
        status_file.write_text(
            json.dumps(init_status, ensure_ascii=False), encoding="utf-8", newline="\n"
        )
        log_path = job_dir / "finetune.log"
        with log_path.open("ab") as lf:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        with _FINETUNE_LOCK:
            _FINETUNE_PROCS[job_id] = (proc, status_file)
        return init_status


def _read_finetune_status(job_id: str) -> dict[str, Any]:
    slug = _validate_slug(job_id, "job_id")
    status_file = _finetune_root() / slug / "status.json"
    if not status_file.is_file():
        raise HTTPException(404, f"Fine-tune job '{job_id}' not found")
    data = json.loads(status_file.read_text(encoding="utf-8"))
    with _FINETUNE_LOCK:
        proc_entry = _FINETUNE_PROCS.get(slug)
    if proc_entry is not None:
        proc, _sf = proc_entry
        rc = proc.poll()
        if rc is not None and data.get("status") in ("queued", "preparing", "training"):
            data["status"] = "failed" if rc != 0 else "succeeded"
            if rc != 0 and not data.get("error_message"):
                data["error_message"] = f"Fine-tune process exited unexpectedly (rc={rc})"
    return data if isinstance(data, dict) else {"status": "failed"}


def _spawn_extract_process(
    *,
    job_id: str,
    job_dir: Path,
    input_file: Path | None,
    gdrive_relpath: str | None,
    anchor_file: Path | None,
    separation_mode: str,
    dereverb: bool,
    language: str,
    num_speakers: int,
    start_sec: float | None,
    end_sec: float | None,
) -> dict[str, Any]:
    safe_lang = _validate_cli_token(language or "auto", "language")
    safe_gd = (
        _validate_cli_token(gdrive_relpath, "gdrive_relpath", allow_slash=True)
        if gdrive_relpath
        else None
    )
    extractor = Path(__file__).resolve().with_name("tts_extract.py")
    if not extractor.is_file():
        raise HTTPException(503, f"tts_extract.py not found at {extractor}")
    with _reserve_subprocess_launch("extract"):
        _prune_old_job_dirs(_extract_root())
        _clear_all_caches()
        status_file = job_dir / "status.json"
        cmd = [
            sys.executable, str(extractor),
            "--job-id", job_id,
            "--work-dir", str(job_dir),
            "--status-file", str(status_file),
            "--separation-mode", separation_mode,
            "--language", safe_lang,
            "--num-speakers", str(max(0, int(num_speakers))),
        ]
        if input_file is not None:
            cmd.extend(["--input-file", str(input_file)])
        if safe_gd:
            cmd.extend(["--gdrive-relpath", safe_gd])
        if anchor_file is not None:
            cmd.extend(["--anchor-audio", str(anchor_file)])
        if dereverb:
            cmd.append("--dereverb")
        if start_sec is not None:
            cmd.extend(["--start-sec", str(start_sec)])
        if end_sec is not None:
            cmd.extend(["--end-sec", str(end_sec)])
        init_status = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "logs_tail": "[extract] queued on Colab GPU...",
        }
        status_file.write_text(
            json.dumps(init_status, ensure_ascii=False), encoding="utf-8", newline="\n"
        )
        log_path = job_dir / "extract.log"
        with log_path.open("ab") as lf:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        with _EXTRACT_LOCK:
            _EXTRACT_PROCS[job_id] = (proc, status_file)
        return init_status


def _read_extract_status(job_id: str) -> dict[str, Any]:
    slug = _validate_slug(job_id, "job_id")
    status_file = _extract_root() / slug / "status.json"
    if not status_file.is_file():
        raise HTTPException(404, f"Extract job '{job_id}' not found")
    data = json.loads(status_file.read_text(encoding="utf-8"))
    with _EXTRACT_LOCK:
        proc_entry = _EXTRACT_PROCS.get(slug)
    if proc_entry is not None:
        proc, _sf = proc_entry
        rc = proc.poll()
        if rc is not None and data.get("status") not in ("succeeded", "failed", "canceled"):
            data["status"] = "failed" if rc != 0 else "succeeded"
            if rc != 0 and not data.get("error_message"):
                data["error_message"] = f"Extract process exited unexpectedly (rc={rc})"
    return data if isinstance(data, dict) else {"status": "failed"}


# ── FastAPI App Factory ───────────────────────────────────────────────────────


def _terminate_proc_group(
    proc: subprocess.Popen[bytes], *, grace_timeout_sec: float | None = None
) -> None:
    if proc.poll() is not None:
        return
    eff_grace = (
        float(grace_timeout_sec)
        if grace_timeout_sec is not None
        else float(os.environ.get("TTS_CANCEL_GRACE_SEC", "5.0"))
    )
    pgid: int | None = None
    with contextlib.suppress(OSError, ProcessLookupError):
        pgid = os.getpgid(proc.pid)
    if pgid is not None:
        with contextlib.suppress(OSError, ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
    with contextlib.suppress(OSError):
        proc.terminate()
    try:
        proc.wait(timeout=max(0.05, eff_grace))
        return
    except subprocess.TimeoutExpired:
        pass
    if pgid is not None:
        with contextlib.suppress(OSError, ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=2.0)


def create_app() -> FastAPI:
    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if mf := os.environ.get("TTS_MANIFEST_PATH", "").strip():
            _load_manifest_file(mf)
        if raw := os.environ.get("TTS_WARMUP_MODELS", "").strip():
            models = [m.strip() for m in raw.split(",") if m.strip()]
            gen = _get_unload_gen()
            threading.Thread(
                target=_prewarm_background, args=(models, gen), daemon=True
            ).start()
        yield

    app = FastAPI(
        title="Colab Model Studio Resident Multilingual TTS Worker",
        version="0.3.1",
        lifespan=_lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        with _CACHE_LOCK:
            loaded = list(_MODEL_CACHE.keys())
        with _WARMUP_LOCK:
            warmup_snap = dict(_WARMUP_STATE)
        adapters = sorted(p.name for p in _adapters_root().iterdir() if _is_valid_adapter_dir(p))
        return {
            "status": "ok",
            "loaded_models": loaded,
            "max_resident_engines": MAX_RESIDENT_ENGINES,
            "attn_backend": os.environ.get("ATTN_BACKEND", "sdpa"),
            "device": _detect_device(),
            "warmup": warmup_snap,
            "loaded_adapters": adapters,
        }

    @app.get("/cms_internal/telemetry")
    def cms_telemetry() -> dict[str, Any]:
        return _collect_hardware_telemetry()

    @app.post("/internal/warmup")
    def warmup(req: WarmupRequest) -> dict[str, Any]:
        _assert_no_active_gpu_subprocesses()
        _register_manifest_specs(req.model_specs)
        targets = req.models or ["qwen3-tts"]
        if req.background:
            gen = _get_unload_gen()
            threading.Thread(
                target=_prewarm_background, args=(targets, gen), daemon=True
            ).start()
            with _CACHE_LOCK:
                loaded = sorted(_MODEL_CACHE.keys())
            return {"status": "warming", "warmed": [], "loaded_models": loaded}
        with _GPU_LOCK:
            _assert_no_active_gpu_subprocesses()
            warmed = [_warmup_model(m) for m in targets]
        with _CACHE_LOCK:
            loaded = sorted(_MODEL_CACHE.keys())
        return {"status": "ok", "warmed": warmed, "loaded_models": loaded}

    @app.post("/internal/unload")
    def unload(req: UnloadRequest | None = None) -> dict[str, Any]:
        body = req or UnloadRequest()
        with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
            active = _ACTIVE_REQUESTS
            active_sub = _active_gpu_subprocess_labels_locked()
            spawning = _SPAWNING_SUBPROCS
        if (active > 0 or active_sub or spawning > 0) and not body.force:
            busy_desc = (
                f"{active} active request(s)"
                if active > 0
                else (", ".join(active_sub) if active_sub else "spawning job")
            )
            raise _busy_409(
                f"TTS worker busy with {busy_desc}; wait for completion or pass force=true"
            )
        _bump_unload_gen()
        if body.force:
            with _FINETUNE_LOCK:
                ft_procs = [p for p, _ in _FINETUNE_PROCS.values() if p.poll() is None]
            with _EXTRACT_LOCK:
                ex_procs = [p for p, _ in _EXTRACT_PROCS.values() if p.poll() is None]
            for p in (*ft_procs, *ex_procs):
                _terminate_proc_group(p)
        with _CACHE_LOCK:
            before = sorted(_MODEL_CACHE.keys())
        _clear_all_caches()
        gpu = _read_gpu_metrics()
        return {
            "status": "ok",
            "unloaded": before,
            "loaded_models": [],
            "vram_used_gb": gpu.get("vram_used_gb"),
            "vram_total_gb": gpu.get("vram_total_gb"),
        }

    @app.get("/internal/adapters")
    def list_adapters() -> dict[str, Any]:
        valid_dirs = sorted(
            (p for p in _adapters_root().iterdir() if _is_valid_adapter_dir(p)),
            key=lambda p: p.name,
        )
        return {
            "adapters": [p.name for p in valid_dirs],
            "digests": {p.name: _read_adapter_digest(p) for p in valid_dirs},
        }

    @app.post("/internal/adapters/{voice_id}")
    async def upload_adapter(
        voice_id: str, adapter_zip: UploadFile = _ADAPTER_ZIP_FILE
    ) -> dict[str, Any]:
        slug = _validate_slug(voice_id, "voice_id")
        payload = await _read_upload_bounded(adapter_zip, MAX_ADAPTER_BYTES, "adapter_zip")
        digest = hashlib.sha256(payload).hexdigest()

        def _extract_adapter() -> str:
            target = _adapters_root() / slug
            tmp_dir = _adapters_root() / f".tmp_{slug}_{uuid.uuid4().hex[:8]}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            max_uncompressed = MAX_ADAPTER_BYTES * 2
            max_entries = 256
            total_uncompressed = 0
            file_count = 0
            try:
                with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        file_count += 1
                        if file_count > max_entries:
                            raise HTTPException(400, "Adapter archive has too many files")
                        if (info.external_attr >> 16) & 0o170000 == 0o120000:
                            raise HTTPException(400, f"Symlink forbidden in zip: {info.filename}")
                        rel = Path(info.filename)
                        if rel.is_absolute() or ".." in rel.parts:
                            raise HTTPException(400, f"Unsafe zip member: {info.filename}")
                        dest = (tmp_dir / rel).resolve()
                        if not dest.is_relative_to(tmp_dir.resolve()):
                            raise HTTPException(400, f"Unsafe zip target: {info.filename}")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as zsrc, dest.open("wb") as zdst:
                            while chunk := zsrc.read(1024 * 1024):
                                total_uncompressed += len(chunk)
                                if total_uncompressed > max_uncompressed:
                                    raise HTTPException(
                                        413, "Adapter archive uncompressed size exceeds limit"
                                    )
                                zdst.write(chunk)
                (tmp_dir / ".digest").write_text(digest, encoding="utf-8", newline="\n")
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                tmp_dir.replace(target)
            except zipfile.BadZipFile as exc:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise HTTPException(400, f"Invalid adapter zip: {exc}") from exc
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            _clear_all_caches(lora_slug=slug)
            return str(target)

        target_str = await asyncio.to_thread(_extract_adapter)
        return {"status": "ok", "voice_id": slug, "path": target_str, "sha256": digest}

    @app.get("/v1/audio/voices")
    def list_voices(model: str | None = None) -> dict[str, list[dict[str, Any]]]:
        if not model:
            return {"voices": VOICE_CATALOG}
        norm = _normalize_model(model)
        return {"voices": [v for v in VOICE_CATALOG if v["model"] == norm]}

    @app.post("/v1/audio/speech")
    def create_speech(req: SpeechRequest) -> Response:
        _acquire_inference_slot()
        try:
            norm = _normalize_model(req.model)
            lora_dir = _resolve_adapter_dir(req.lora_voice_id)
            if norm == "qwen3-tts":
                wav = _synthesize_qwen3(
                    req.input, req.voice, language=req.language, speed=req.speed,
                    instruct=req.instruct, emotion=req.emotion,
                    pinyin_overrides=req.pinyin_overrides, lora_dir=lora_dir,
                    lora_scale=req.lora_scale, pause_ms=req.pause_ms,
                )
            elif norm == "voxcpm2":
                with _GPU_LOCK:
                    wav = _synthesize_voxcpm2(
                        req.input, speed=req.speed, instruct=req.instruct, emotion=req.emotion,
                        cfg_value=req.cfg_value, inference_timesteps=req.inference_timesteps,
                        lora_dir=lora_dir, pause_ms=req.pause_ms,
                    )
            elif norm == "omnivoice":
                with _GPU_LOCK:
                    wav = _synthesize_omnivoice(
                        req.input, language=req.language, speed=req.speed, instruct=req.instruct,
                        emotion=req.emotion, pinyin_overrides=req.pinyin_overrides,
                        cfg_value=req.cfg_value, inference_timesteps=req.inference_timesteps,
                        pause_ms=req.pause_ms,
                    )
            elif norm == "kokoro-82m":
                with _GPU_LOCK:
                    wav = _synthesize_kokoro(req.input, req.voice, req.speed, language=req.language)
            elif norm == "indextts-2.5":
                with _GPU_LOCK:
                    wav = _synthesize_indextts(
                        req.input, req.speed, req.emotion, req.pinyin_overrides
                    )
            elif norm == "fun-cosyvoice3-0.5b":
                with _GPU_LOCK:
                    wav = _synthesize_cosyvoice(req.input, req.voice, req.speed, req.instruct)
            elif norm == "gpt-sovits-v5":
                with _GPU_LOCK:
                    wav = _synthesize_gpt_sovits(req.input, req.speed)
            else:
                raise HTTPException(400, f"Unsupported TTS model '{req.model}'")
            return _format_audio_response(wav, req.response_format)
        finally:
            _track_active_request(-1)

    @app.post("/v1/audio/design")
    def design_voice(req: DesignRequest) -> Response:
        _acquire_inference_slot()
        try:
            norm = _normalize_model(req.model)
            if norm == "qwen3-tts":
                wav = _synthesize_qwen3(
                    req.input, "design", language=req.language, speed=req.speed,
                    voice_description=req.voice_description, pause_ms=req.pause_ms,
                )
            elif norm == "voxcpm2":
                with _GPU_LOCK:
                    wav = _synthesize_voxcpm2(
                        req.input, speed=req.speed, voice_description=req.voice_description,
                        cfg_value=req.cfg_value, inference_timesteps=req.inference_timesteps,
                        pause_ms=req.pause_ms,
                    )
            elif norm == "omnivoice":
                with _GPU_LOCK:
                    wav = _synthesize_omnivoice(
                        req.input, language=req.language, speed=req.speed,
                        voice_description=req.voice_description, cfg_value=req.cfg_value,
                        inference_timesteps=req.inference_timesteps, pause_ms=req.pause_ms,
                    )
            else:
                raise HTTPException(
                    400,
                    f"Voice design not supported for '{req.model}'; "
                    "use qwen3-tts, voxcpm2, or omnivoice",
                )
            return _format_audio_response(wav, req.response_format)
        finally:
            _track_active_request(-1)

    @app.post("/v1/audio/clone")
    async def clone_voice(
        model: str = Form("qwen3-tts"),
        input: str = Form(...),
        reference_audio: UploadFile = _REF_AUDIO_FILE,
        reference_text: str | None = Form(None),
        language: str | None = Form(None),
        response_format: Literal["wav", "mp3"] = Form("wav"),
        speed: float = Form(1.0),
        emotion: str | None = Form(None),
        instruct: str | None = Form(None),
        pinyin_overrides: str | None = Form(None),
        cfg_value: float | None = Form(None),
        inference_timesteps: int | None = Form(None),
        x_vector_only: bool | None = Form(None),
        lora_voice_id: str | None = Form(None),
        pause_ms: int = Form(180),
    ) -> Response:
        norm = _normalize_model(model)
        clone_engines = (
            "qwen3-tts", "voxcpm2", "omnivoice",
            "indextts-2.5", "fun-cosyvoice3-0.5b", "gpt-sovits-v5",
        )
        if norm not in clone_engines:
            raise HTTPException(400, f"Voice cloning not supported for '{model}'")
        if not input.strip():
            raise HTTPException(400, "input text must not be empty")
        _assert_no_active_gpu_subprocesses()
        suffix = Path(reference_audio.filename or "reference.wav").suffix.lower() or ".wav"
        if suffix not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(400, f"Unsupported audio extension '{suffix}'")
        payload = await _read_upload_bounded(reference_audio, MAX_UPLOAD_BYTES, "reference_audio")
        parsed_py: dict[str, str] | None = None
        if pinyin_overrides:
            with contextlib.suppress(json.JSONDecodeError):
                raw_py = json.loads(pinyin_overrides)
                if isinstance(raw_py, dict):
                    parsed_py = {str(k): str(v) for k, v in raw_py.items()}
        ref_sha = hashlib.sha256(payload).hexdigest()[:24]
        lora_dir = _resolve_adapter_dir(lora_voice_id)
        def _write_ref() -> Path:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(payload)
                return Path(tmp.name)

        rp = await asyncio.to_thread(_write_ref)
        try:
            _acquire_inference_slot()
        except BaseException:
            await asyncio.to_thread(rp.unlink, missing_ok=True)
            raise
        try:
            def _run_clone() -> bytes:
                if norm == "qwen3-tts":
                    return _synthesize_qwen3(
                        input, "clone", language=language, speed=speed,
                        instruct=instruct, emotion=emotion, pinyin_overrides=parsed_py,
                        ref_audio=rp, ref_audio_sha=ref_sha, ref_text=reference_text,
                        x_vector_only=x_vector_only, lora_dir=lora_dir, pause_ms=pause_ms,
                    )
                with _GPU_LOCK:
                    if norm == "voxcpm2":
                        return _synthesize_voxcpm2(
                            input, speed=speed, instruct=instruct, emotion=emotion,
                            ref_audio=rp, ref_text=reference_text, cfg_value=cfg_value,
                            inference_timesteps=inference_timesteps, lora_dir=lora_dir,
                            pause_ms=pause_ms,
                        )
                    if norm == "omnivoice":
                        return _synthesize_omnivoice(
                            input, language=language, speed=speed, instruct=instruct,
                            emotion=emotion, pinyin_overrides=parsed_py, ref_audio=rp,
                            ref_text=reference_text, cfg_value=cfg_value,
                            inference_timesteps=inference_timesteps, pause_ms=pause_ms,
                        )
                    if norm == "indextts-2.5":
                        return _synthesize_indextts(input, speed, emotion, parsed_py, rp)
                    if norm == "fun-cosyvoice3-0.5b":
                        return _synthesize_cosyvoice(
                            input, "clone", speed, instruct, rp, reference_text
                        )
                    return _synthesize_gpt_sovits(input, speed, rp, reference_text)

            wav = await asyncio.to_thread(_run_clone)
        finally:
            _track_active_request(-1)
            await asyncio.to_thread(rp.unlink, missing_ok=True)
        return _format_audio_response(wav, response_format)

    @app.post("/v1/audio/finetune")
    async def start_finetune(
        voice_id: str = Form(...),
        model: str = Form("qwen3-tts"),
        language: str = Form("auto"),
        dataset_manifest: str = Form(...),
        epochs: int = Form(8),
        learning_rate: float = Form(1e-4),
        lora_rank: int = Form(16),
        lora_alpha: int = Form(32),
        auto_transcribe: bool = Form(True),
        files: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        slug = _validate_slug(voice_id, "voice_id")
        norm = _normalize_model(model)
        if norm not in ("qwen3-tts", "voxcpm2"):
            raise HTTPException(
                400, f"LoRA fine-tuning supports qwen3-tts or voxcpm2 (got '{model}')"
            )
        try:
            manifest_rows = json.loads(dataset_manifest)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"Invalid dataset_manifest JSON: {exc}") from exc
        if not isinstance(manifest_rows, list) or not manifest_rows or not files:
            raise HTTPException(400, "At least one dataset audio clip is required")
        with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
            if (
                _ACTIVE_REQUESTS > 0
                or _SPAWNING_SUBPROCS > 0
                or _active_gpu_subprocess_labels_locked()
            ):
                raise _busy_409("TTS GPU is currently busy; cannot launch LoRA fine-tuning")

        job_id = f"ft_{uuid.uuid4().hex[:14]}"
        job_dir = _finetune_root() / job_id
        dataset_dir = job_dir / "dataset"
        staged_clips: list[tuple[str, str, bytes]] = []
        by_orig_name: dict[str, deque[str]] = {}
        for idx, up in enumerate(files):
            orig_name = Path(up.filename or f"clip_{idx:04d}.wav").name
            if not orig_name or ".." in orig_name or "/" in orig_name or "\\" in orig_name:
                raise HTTPException(400, f"Unsafe dataset clip name '{orig_name}'")
            safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", orig_name).strip("._-")
            if not safe_name:
                safe_name = f"clip_{idx:04d}.wav"
            prefixed_name = f"{idx:04d}_{safe_name}"
            data = await _read_upload_bounded(
                up, MAX_UPLOAD_BYTES, f"dataset clip '{orig_name}'"
            )
            staged_clips.append((orig_name, prefixed_name, data))
            by_orig_name.setdefault(orig_name, deque()).append(prefixed_name)

        normalized_manifest: list[dict[str, Any]] = []
        for r_idx, row in enumerate(manifest_rows):
            if not isinstance(row, dict):
                continue
            raw_fn = str(row.get("filename") or "").strip()
            if raw_fn and by_orig_name.get(raw_fn):
                mapped_fn = by_orig_name[raw_fn].popleft()
            elif r_idx < len(staged_clips):
                mapped_fn = staged_clips[r_idx][1]
            else:
                mapped_fn = raw_fn
            normalized_manifest.append(
                {**row, "filename": mapped_fn, "original_filename": raw_fn or mapped_fn}
            )

        def _stage_and_start_ft() -> dict[str, Any]:
            dataset_dir.mkdir(parents=True, exist_ok=True)
            for _orig_name, prefixed_name, data in staged_clips:
                (dataset_dir / prefixed_name).write_bytes(data)
            (dataset_dir / "dataset.json").write_text(
                json.dumps(normalized_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
                newline="\n",
            )
            return _spawn_finetune_process(
                job_id=job_id,
                slug=slug,
                norm=norm,
                language=language,
                dataset_dir=dataset_dir,
                job_dir=job_dir,
                epochs=epochs,
                learning_rate=learning_rate,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                auto_transcribe=auto_transcribe,
            )

        return await asyncio.to_thread(_stage_and_start_ft)

    @app.get("/v1/audio/finetune/{job_id}")
    def get_finetune_status(job_id: str) -> dict[str, Any]:
        return _read_finetune_status(job_id)

    @app.post("/v1/audio/finetune/{job_id}/cancel")
    def cancel_finetune(job_id: str) -> dict[str, Any]:
        slug = _validate_slug(job_id, "job_id")
        sf = _finetune_root() / slug / "status.json"
        if not sf.is_file():
            raise HTTPException(404, f"Fine-tune job '{job_id}' not found")
        pre_data = json.loads(sf.read_text(encoding="utf-8"))
        was_terminal = isinstance(pre_data, dict) and pre_data.get("status") in (
            "succeeded",
            "failed",
            "canceled",
        )
        with _FINETUNE_LOCK:
            entry = _FINETUNE_PROCS.get(slug)
        terminated = False
        if entry is not None and entry[0].poll() is None:
            _terminate_proc_group(entry[0])
            terminated = True
        post_raw = json.loads(sf.read_text(encoding="utf-8"))
        data = post_raw if isinstance(post_raw, dict) else {"job_id": slug}
        if (terminated and not was_terminal and data.get("status") != "succeeded") or (
            data.get("status") not in ("succeeded", "failed", "canceled")
        ):
            data["status"] = "canceled"
            sf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8", newline="\n")
            return data
        return _read_finetune_status(slug)

    @app.get("/v1/audio/finetune/{job_id}/adapter")
    def download_finetune_adapter(job_id: str) -> FileResponse:
        data = _read_finetune_status(job_id)
        zpath_raw = data.get("adapter_zip_path")
        if data.get("status") != "succeeded" or not isinstance(zpath_raw, str):
            raise HTTPException(404, "Fine-tune adapter is not ready yet")
        zpath = Path(zpath_raw)
        if not zpath.is_file():
            raise HTTPException(404, "Fine-tune adapter archive missing on disk")
        return FileResponse(path=zpath, media_type="application/zip", filename=zpath.name)

    @app.post("/v1/audio/extract")
    async def start_extract(
        separation_mode: Literal["studio", "fast", "none"] = Form("studio"),
        dereverb: bool = Form(True),
        language: str = Form("auto"),
        num_speakers: int = Form(0),
        start_sec: float | None = Form(None),
        end_sec: float | None = Form(None),
        gdrive_relpath: str | None = Form(None),
        media_file: UploadFile | None = _OPT_MEDIA_FILE,
        anchor_audio: UploadFile | None = _OPT_ANCHOR_FILE,
    ) -> dict[str, Any]:
        clean_gdrive = (gdrive_relpath or "").strip() or None
        if media_file is None and not clean_gdrive:
            raise HTTPException(400, "Either media_file or gdrive_relpath is required")
        with _FINETUNE_LOCK, _EXTRACT_LOCK, _METRICS_LOCK:
            if (
                _ACTIVE_REQUESTS > 0
                or _SPAWNING_SUBPROCS > 0
                or _active_gpu_subprocess_labels_locked()
            ):
                raise _busy_409("TTS GPU is currently busy; cannot launch vocal extraction")
        job_id = f"ex_{uuid.uuid4().hex[:14]}"
        job_dir = _extract_root() / job_id

        media_bytes: bytes | None = None
        media_ext = ".wav"
        if media_file is not None:
            media_ext = Path(media_file.filename or "input.wav").suffix.lower() or ".wav"
            if media_ext not in _EXTRACT_MEDIA_EXTS:
                raise HTTPException(400, f"Unsupported media extension '{media_ext}'")
            media_bytes = await _read_upload_bounded(
                media_file, MAX_UPLOAD_BYTES * 2, "media_file"
            )

        anchor_bytes: bytes | None = None
        anchor_ext = ".wav"
        if anchor_audio is not None:
            anchor_ext = Path(anchor_audio.filename or "anchor.wav").suffix.lower() or ".wav"
            if anchor_ext not in ALLOWED_AUDIO_EXTS:
                raise HTTPException(400, f"Unsupported anchor extension '{anchor_ext}'")
            anchor_bytes = await _read_upload_bounded(
                anchor_audio, MAX_UPLOAD_BYTES, "anchor_audio"
            )

        def _stage_and_spawn() -> dict[str, Any]:
            job_dir.mkdir(parents=True, exist_ok=True)
            in_path: Path | None = None
            if media_bytes is not None:
                in_path = job_dir / f"source{media_ext}"
                in_path.write_bytes(media_bytes)
            anc_path: Path | None = None
            if anchor_bytes is not None:
                anc_path = job_dir / f"anchor{anchor_ext}"
                anc_path.write_bytes(anchor_bytes)
            return _spawn_extract_process(
                job_id=job_id,
                job_dir=job_dir,
                input_file=in_path,
                gdrive_relpath=clean_gdrive,
                anchor_file=anc_path,
                separation_mode=separation_mode,
                dereverb=dereverb,
                language=language,
                num_speakers=num_speakers,
                start_sec=start_sec,
                end_sec=end_sec,
            )

        return await asyncio.to_thread(_stage_and_spawn)

    @app.get("/v1/audio/extract/{job_id}")
    def get_extract_status(job_id: str) -> dict[str, Any]:
        return _read_extract_status(job_id)

    @app.post("/v1/audio/extract/{job_id}/cancel")
    def cancel_extract(job_id: str) -> dict[str, Any]:
        slug = _validate_slug(job_id, "job_id")
        sf = _extract_root() / slug / "status.json"
        if not sf.is_file():
            raise HTTPException(404, f"Extract job '{job_id}' not found")
        pre_data = json.loads(sf.read_text(encoding="utf-8"))
        was_terminal = isinstance(pre_data, dict) and pre_data.get("status") in (
            "succeeded",
            "failed",
            "canceled",
        )
        with _EXTRACT_LOCK:
            entry = _EXTRACT_PROCS.get(slug)
        terminated = False
        if entry is not None and entry[0].poll() is None:
            _terminate_proc_group(entry[0])
            terminated = True
        post_raw = json.loads(sf.read_text(encoding="utf-8"))
        data = post_raw if isinstance(post_raw, dict) else {"job_id": slug}
        if (terminated and not was_terminal and data.get("status") != "succeeded") or (
            data.get("status") not in ("succeeded", "failed", "canceled")
        ):
            data["status"] = "canceled"
            sf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8", newline="\n")
            return data
        return _read_extract_status(slug)

    @app.get("/v1/audio/extract/{job_id}/result")
    def download_extract_result(job_id: str) -> FileResponse:
        data = _read_extract_status(job_id)
        zpath_raw = data.get("result_zip_path")
        if data.get("status") != "succeeded" or not isinstance(zpath_raw, str):
            raise HTTPException(404, "Extraction result bundle is not ready yet")
        zpath = Path(zpath_raw)
        if not zpath.is_file():
            raise HTTPException(404, "Extraction result bundle missing on disk")
        return FileResponse(path=zpath, media_type="application/zip", filename=zpath.name)

    return app


app = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run resident multilingual Colab TTS worker.")
    p.add_argument("--host", default=os.environ.get("TTS_WORKER_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("TTS_WORKER_PORT", "8190")))
    p.add_argument("--warmup-models", default=os.environ.get("TTS_WARMUP_MODELS", ""))
    p.add_argument("--manifest", default=os.environ.get("TTS_MANIFEST_PATH", ""))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.manifest:
        os.environ["TTS_MANIFEST_PATH"] = args.manifest
        _load_manifest_file(args.manifest)
    if args.warmup_models:
        os.environ["TTS_WARMUP_MODELS"] = args.warmup_models
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
