#!/usr/bin/env python3
"""Standalone Colab GPU vocal separation, speaker diarization & voiceprint extraction runner.

Pipeline (zero Hugging Face gated tokens required):
1. Extract & trim audio via ffmpeg (uploaded clip or Google Drive relative path).
2. Isolate clean vocals via BS-RoFormer (+ optional UVR DeEcho-DeReverb) or Demucs (htdemucs).
3. Segment utterances & transcribe multilingual speech via Faster-Whisper (Silero VAD).
4. Compute L2-normalized speaker embeddings via SpeechBrain ECAPA-TDNN (Apache-2.0, ungated),
   cluster speakers, score target-speaker anchor similarity, and compute cloning quality scores.
5. Export normalized dry segment WAVs + full vocals WAV + result.json -> extract_result.zip.
"""

from __future__ import annotations

import argparse
import array
import contextlib
import gc
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CANCEL_REQUESTED = False
_ALLOWED_MEDIA_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac",
}


def _release_gpu_memory() -> None:
    gc.collect()
    with contextlib.suppress(Exception):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _handle_sigterm(_signum: int, _frame: Any) -> None:
    global _CANCEL_REQUESTED
    _CANCEL_REQUESTED = True


def _check_cancel() -> None:
    if _CANCEL_REQUESTED:
        raise InterruptedError("Extraction canceled by user")


def _write_status(status_file: Path, payload: dict[str, Any]) -> None:
    status_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    tmp.replace(status_file)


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


def resolve_safe_gdrive_path(
    rel_path: str,
    *,
    allowed_roots: tuple[Path, ...] = (
        Path("/content/drive/MyDrive"),
        Path("/content/workspace"),
        Path("/content/outputs"),
    ),
) -> Path:
    """Resolve a user-supplied Google Drive / workspace relative path safely without traversal."""
    cleaned = rel_path.strip().replace("\\", "/").lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ValueError(f"Invalid relative media path: '{rel_path}'")
    if cleaned.lower().startswith("mydrive/"):
        cleaned = cleaned[8:]
    for root in allowed_roots:
        if not root.exists():
            continue
        root_res = root.resolve()
        cand = (root_res / cleaned).resolve()
        if cand.is_relative_to(root_res) and cand.is_file():
            if cand.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
                raise ValueError(f"Unsupported media extension: '{cand.suffix}'")
            return cand
    # Zero-rclone cold/hot sync fallback: pull the single media file onto local NVMe SSD
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if gds is not None else None
    if gds is not None and sync_cfg is not None:
        ext = Path(cleaned).suffix.lower()
        if ext not in _ALLOWED_MEDIA_EXTS:
            raise ValueError(f"Unsupported media extension: '{ext}'")
        folder = str(sync_cfg.get("gdrive_folder") or "").strip().strip("/")
        cands = [cleaned]
        if folder and cleaned.lower().startswith(folder.lower() + "/"):
            cands.insert(0, cleaned[len(folder) + 1 :])
        cache_dir = (
            Path("/content/voice_extracts/_gdrive_cache")
            if Path("/content").is_dir() and os.access("/content", os.W_OK | os.X_OK)
            else Path(tempfile.gettempdir()) / "cms_voice_extract_gdrive_cache"
        )
        for remote_rel in cands:
            sz = gds.remote_file_size(sync_cfg, remote_rel)
            if sz is not None and sz > 0:
                safe_name = gds.sanitize_segment(Path(remote_rel).name, fallback="media" + ext)
                local_dst = cache_dir / safe_name
                return Path(
                    gds.download_remote_file_atomic(
                        sync_cfg, remote_rel, local_dst, expected_size=sz
                    )
                )
    raise FileNotFoundError(
        f"Media file not found in Google Drive or workspace: '{rel_path}'"
    )


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1, 1] between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(vec_a, vec_b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in vec_a))
    nb = math.sqrt(sum(float(y) * float(y) for y in vec_b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _l2_normalize_list(vec: Sequence[float]) -> list[float]:
    arr = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in arr))
    return [x / norm for x in arr] if norm > 1e-8 else arr


def cluster_speaker_embeddings(
    embeddings: list[list[float]],
    *,
    num_speakers: int | None = None,
    max_speakers: int = 8,
    same_speaker_threshold: float = 0.78,
) -> tuple[list[int], list[float]]:
    """Cluster L2-normalized speaker embeddings into speaker IDs + centroid margin scores.

    Returns (cluster_ids, margins) where margin = sim_own - sim_second_best (higher = cleaner).
    """
    n = len(embeddings)
    if n == 0:
        return [], []
    if n == 1:
        return [0], [1.0]

    mat = [_l2_normalize_list(e) for e in embeddings]
    sim_matrix = [[cosine_similarity(mat[i], mat[j]) for j in range(n)] for i in range(n)]
    dist_matrix = [[max(0.0, min(2.0, 1.0 - sim_matrix[i][j])) for j in range(n)] for i in range(n)]

    # Fast path: only collapse to 1 speaker if almost every pair (p05) is >= 0.80
    # so minority speakers (~10-20% of dialogue) are preserved rather than merged away.
    upper_vals = sorted(sim_matrix[i][j] for i in range(n) for j in range(i + 1, n))
    p05 = upper_vals[int(0.05 * (len(upper_vals) - 1))] if upper_vals else 1.0
    if (num_speakers is None or num_speakers <= 0) and p05 >= max(same_speaker_threshold, 0.80):
        return [0] * n, [1.0] * n

    upper_k = min(max(2, max_speakers), n)
    if num_speakers is not None and num_speakers >= 1:
        chosen_k = min(num_speakers, n)
    else:
        chosen_k = _auto_select_k(n, dist_matrix, upper_k)

    if chosen_k <= 1:
        return [0] * n, [1.0] * n

    labels = _agglomerative_cosine(dist_matrix, chosen_k)

    # Relabel deterministically by size desc then first appearance
    counts: dict[int, int] = {}
    for lb in labels:
        counts[lb] = counts.get(lb, 0) + 1
    ordered = sorted(counts.keys(), key=lambda x: (-counts[x], labels.index(x)))
    remap = {old: idx for idx, old in enumerate(ordered)}
    norm_labels = [remap[lb] for lb in labels]

    # Compute speaker centroids and boundary margins
    k_actual = len(ordered)
    dim = len(mat[0])
    centroids: list[list[float]] = []
    for spk_idx in range(k_actual):
        members = [mat[i] for i, lb in enumerate(norm_labels) if lb == spk_idx]
        mean_v = [sum(m[d] for m in members) / float(len(members)) for d in range(dim)]
        centroids.append(_l2_normalize_list(mean_v))

    margins: list[float] = []
    for i, lb in enumerate(norm_labels):
        sims = [cosine_similarity(mat[i], c) for c in centroids]
        own = sims[lb]
        others = [s for idx, s in enumerate(sims) if idx != lb]
        second = max(others) if others else 0.0
        margins.append(round(own - second, 4))
    return norm_labels, margins


def _auto_select_k(n: int, dist_matrix: list[list[float]], max_k: int) -> int:
    if n <= 2:
        return 1 if dist_matrix[0][1] < 0.30 else 2
    best_k = 1
    best_score = 0.14  # Require meaningful separation to split beyond 1 speaker
    for k in range(2, min(max_k, n - 1) + 1):
        labels = _agglomerative_cosine(dist_matrix, k)
        score = _silhouette_score_precomputed(dist_matrix, labels)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def _agglomerative_cosine(dist_matrix: list[list[float]], n_clusters: int) -> list[int]:
    """Average-linkage agglomerative clustering on precomputed cosine distance matrix."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        from sklearn.cluster import AgglomerativeClustering  # type: ignore[import-not-found]

        model = AgglomerativeClustering(
            n_clusters=n_clusters, metric="precomputed", linkage="average"
        )
        return [int(x) for x in model.fit_predict(np.asarray(dist_matrix, dtype=np.float32))]
    except Exception:
        n = len(dist_matrix)
        clusters: list[list[int]] = [[i] for i in range(n)]
        while len(clusters) > n_clusters:
            best_pair = (0, 1)
            best_d = 999.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    total = sum(dist_matrix[a][b] for a in clusters[i] for b in clusters[j])
                    d = total / float(len(clusters[i]) * len(clusters[j]))
                    if d < best_d:
                        best_d = d
                        best_pair = (i, j)
            i, j = best_pair
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
        labels = [0] * n
        for cid, members in enumerate(clusters):
            for idx in members:
                labels[idx] = cid
        return labels


def _silhouette_score_precomputed(dist_matrix: list[list[float]], labels: list[int]) -> float:
    n = len(labels)
    unique = sorted(set(labels))
    if len(unique) < 2 or len(unique) >= n:
        return -1.0
    scores: list[float] = []
    for i in range(n):
        own_lb = labels[i]
        same = [j for j in range(n) if j != i and labels[j] == own_lb]
        a_i = sum(dist_matrix[i][j] for j in same) / float(len(same)) if same else 0.0
        b_vals: list[float] = []
        for other_lb in unique:
            if other_lb == own_lb:
                continue
            others = [j for j in range(n) if labels[j] == other_lb]
            if others:
                b_vals.append(sum(dist_matrix[i][j] for j in others) / float(len(others)))
        b_i = min(b_vals) if b_vals else 0.0
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 1e-8 else 0.0)
    return sum(scores) / float(len(scores)) if scores else -1.0


def score_segment_quality(
    *,
    duration_sec: float,
    snr_db: float,
    no_speech_prob: float,
    cluster_margin: float,
) -> tuple[float, bool]:
    """Score a voice segment 0-100 for cloning cleanliness and flag suspected overlap."""
    # Duration sweet spot: 3.0s - 12.0s scores full 25 pts
    if 3.0 <= duration_sec <= 12.0:
        dur_pts = 25.0
    elif duration_sec < 3.0:
        dur_pts = max(4.0, (duration_sec / 3.0) * 25.0)
    else:
        dur_pts = max(10.0, 25.0 - (duration_sec - 12.0) * 1.5)

    # Vocal-vs-accompaniment SNR score (0 - 30 pts)
    snr_clamped = max(-5.0, min(25.0, snr_db))
    snr_pts = ((snr_clamped + 5.0) / 30.0) * 30.0

    # ASR speech certainty (0 - 25 pts)
    speech_pts = max(0.0, min(1.0, 1.0 - no_speech_prob)) * 25.0

    # Speaker separation margin (0 - 20 pts)
    margin_clamped = max(0.0, min(0.35, cluster_margin))
    margin_pts = (margin_clamped / 0.35) * 20.0

    suspected_overlap = cluster_margin < 0.075 or (snr_db < 1.5 and duration_sec > 2.5)
    total = dur_pts + snr_pts + speech_pts + margin_pts
    if suspected_overlap:
        total *= 0.72
    return round(max(0.0, min(100.0, total)), 1), suspected_overlap


def refine_vad_segments(
    raw_segments: list[dict[str, Any]],
    *,
    min_sec: float = 1.2,
    max_sec: float = 14.0,
) -> list[dict[str, Any]]:
    """Split overly long ASR segments on word pauses and filter micro-fragments."""
    out: list[dict[str, Any]] = []
    for seg in raw_segments:
        start = float(seg["start"])
        end = float(seg["end"])
        text = str(seg.get("text") or "").strip()
        nsp = float(seg.get("no_speech_prob", 0.05))
        words = seg.get("words") or []
        dur = end - start
        if dur < min_sec:
            continue
        if dur <= max_sec or not words:
            out.append({"start": start, "end": end, "text": text, "no_speech_prob": nsp})
            continue
        # Split on pauses >= 0.25s or when chunk reaches ~10s
        chunk_words: list[dict[str, Any]] = []
        for idx, w in enumerate(words):
            chunk_words.append(w)
            w_end = float(w.get("end", end))
            c_start = float(chunk_words[0].get("start", start))
            nxt_gap = (
                float(words[idx + 1].get("start", w_end)) - w_end
                if idx + 1 < len(words)
                else 99.0
            )
            c_dur = w_end - c_start
            if (c_dur >= 8.0 and nxt_gap >= 0.22) or c_dur >= max_sec or idx == len(words) - 1:
                if c_dur >= min_sec:
                    c_text = "".join(str(x.get("word", "")) for x in chunk_words).strip()
                    out.append(
                        {
                            "start": c_start,
                            "end": w_end,
                            "text": c_text or text,
                            "no_speech_prob": nsp,
                        }
                    )
                chunk_words = []
    return out


def _probe_duration_sec(media_path: Path) -> float:
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(media_path),
            ],
            capture_output=True, text=True, check=False, timeout=30,
        )
        if res.returncode == 0 and res.stdout.strip():
            val = float(res.stdout.strip())
            if math.isfinite(val) and val > 0:
                return val
    except Exception:
        pass
    return 0.0


def _extract_input_audio(
    src_path: Path,
    out_wav: Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> float:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(src_path)])
    if end_sec is not None and end_sec > 0:
        if start_sec is not None and start_sec > 0:
            dur = max(0.5, end_sec - start_sec)
            cmd.extend(["-t", f"{dur:.3f}"])
        else:
            cmd.extend(["-to", f"{end_sec:.3f}"])
    cmd.extend(["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(out_wav)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if res.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise RuntimeError(f"ffmpeg audio extraction failed: {res.stderr.strip()[:300]}")
    return _probe_duration_sec(out_wav)


class _StdlibFloatBuffer:
    """Lightweight float32 sequence with ``.size`` / ``.shape`` for zero-numpy environments."""

    __slots__ = ("_data",)

    def __init__(self, values: array.array[float] | Sequence[float]) -> None:
        self._data = values if isinstance(values, array.array) else array.array("f", values)

    @property
    def size(self) -> int:
        return len(self._data)

    @property
    def shape(self) -> tuple[int]:
        return (len(self._data),)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Any:
        return iter(self._data)

    def __getitem__(self, item: Any) -> Any:
        res = self._data[item]
        return _StdlibFloatBuffer(res) if isinstance(res, array.array) else res


def _decode_raw_wav_pure_python(
    raw: bytes, fmt_tag: int, bps: int, channels: int
) -> _StdlibFloatBuffer:
    """Pure-stdlib RIFF sample decoder supporting IEEE Float32/64 and 8/16/24/32-bit PCM."""
    if not raw:
        return _StdlibFloatBuffer(array.array("f"))
    samples: list[float] = []
    if fmt_tag == 3:
        if bps == 4:
            cnt = len(raw) // 4
            vals = struct.unpack(f"<{cnt}f", raw[: cnt * 4])
            samples = [x if math.isfinite(x) else 0.0 for x in vals]
        elif bps == 8:
            cnt = len(raw) // 8
            vals = struct.unpack(f"<{cnt}d", raw[: cnt * 8])
            samples = [float(x) if math.isfinite(x) else 0.0 for x in vals]
        else:
            raise ValueError(f"Unsupported IEEE Float WAV bit depth: {bps * 8}")
    elif fmt_tag == 1:
        if bps == 2:
            cnt = len(raw) // 2
            ints16 = struct.unpack(f"<{cnt}h", raw[: cnt * 2])
            samples = [v / 32768.0 for v in ints16]
        elif bps == 3:
            usable_b = (len(raw) // 3) * 3
            for off in range(0, usable_b, 3):
                u = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16)
                s = u - 0x1000000 if (u & 0x800000) else u
                samples.append(s / 8388608.0)
        elif bps == 4:
            cnt = len(raw) // 4
            ints32 = struct.unpack(f"<{cnt}i", raw[: cnt * 4])
            samples = [v / 2147483648.0 for v in ints32]
        elif bps == 1:
            samples = [b / 128.0 - 1.0 for b in raw]
        else:
            raise ValueError(f"Unsupported PCM WAV bit depth: {bps * 8}")
    else:
        raise ValueError(f"Unsupported WAV format tag: {fmt_tag}")

    if channels > 1:
        frames = len(samples) // channels
        inv_ch = 1.0 / float(channels)
        mono = [
            sum(samples[f * channels : (f + 1) * channels]) * inv_ch
            for f in range(frames)
        ]
        return _StdlibFloatBuffer(array.array("f", mono))
    return _StdlibFloatBuffer(array.array("f", samples))


def _decode_wav_mono_slice(
    path: Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[Any, int]:
    """Decode full or windowed mono Float32 audio from PCM (8/16/24/32-bit) or IEEE Float WAV."""
    np_mod: Any = None
    with contextlib.suppress(Exception):
        import numpy as _np  # type: ignore[import-not-found]

        np_mod = _np

    # 1) Prefer soundfile (libsndfile handles IEEE Float32/64, 24-bit PCM, RF64, Extensible)
    with contextlib.suppress(Exception):
        import soundfile as sf  # type: ignore[import-not-found]

        if sf is not None:
            if start_sec is None and end_sec is None:
                data, sr_sf = sf.read(str(path), dtype="float32", always_2d=True)
                if np_mod is not None and hasattr(data, "mean"):
                    mono_sf = data.mean(axis=1).astype(np_mod.float32, copy=False)
                    return (
                        np_mod.nan_to_num(mono_sf, nan=0.0, posinf=1.0, neginf=-1.0),
                        int(sr_sf),
                    )
                rows = [
                    sum(float(c) for c in row) / max(1, len(row))
                    for row in data
                ]
                return _StdlibFloatBuffer(rows), int(sr_sf)
            info = sf.info(str(path))
            sr_sf = int(info.samplerate)
            total_sf = int(info.frames)
            f0_sf = 0 if start_sec is None else max(0, min(total_sf, int(start_sec * sr_sf)))
            f1_sf = (
                total_sf if end_sec is None else max(f0_sf, min(total_sf, int(end_sec * sr_sf)))
            )
            if f1_sf <= f0_sf:
                empty = (
                    np_mod.zeros(0, dtype=np_mod.float32)
                    if np_mod is not None
                    else _StdlibFloatBuffer(())
                )
                return empty, sr_sf
            data, _ = sf.read(str(path), start=f0_sf, stop=f1_sf, dtype="float32", always_2d=True)
            if np_mod is not None and hasattr(data, "mean"):
                mono_sf = data.mean(axis=1).astype(np_mod.float32, copy=False)
                return np_mod.nan_to_num(mono_sf, nan=0.0, posinf=1.0, neginf=-1.0), sr_sf
            rows = [sum(float(c) for c in row) / max(1, len(row)) for row in data]
            return _StdlibFloatBuffer(rows), sr_sf

    # 2) Pure-Python (+ NumPy when available) RIFF/WAVE parser supporting format_tag 1
    #    (PCM 8/16/24/32), format_tag 3 (IEEE Float 32/64), and 0xFFFE (WAVE_FORMAT_EXTENSIBLE)
    with path.open("rb") as f:
        hdr12 = f.read(12)
        if len(hdr12) < 12:
            raise ValueError(f"Truncated WAV header: {path}")
        riff_id, _riff_sz, wave_id = struct.unpack("<4sI4s", hdr12)
        if riff_id not in {b"RIFF", b"RF64"} or wave_id != b"WAVE":
            raise ValueError(f"Unsupported RIFF/WAVE container: {path}")
        fmt_tag: int | None = None
        channels = 1
        sr = 24000
        block_align = 0
        bits_per_sample = 16
        data_offset: int | None = None
        data_size = 0
        while True:
            chdr = f.read(8)
            if len(chdr) < 8:
                break
            cid, csize = struct.unpack("<4sI", chdr)
            if cid == b"fmt ":
                fmt_bytes = f.read(csize)
                if csize & 1:
                    f.seek(1, io.SEEK_CUR)
                if len(fmt_bytes) < 16:
                    raise ValueError(f"Invalid WAV fmt chunk in {path}")
                (
                    raw_tag,
                    channels,
                    sr,
                    _byte_rate,
                    block_align,
                    bits_per_sample,
                ) = struct.unpack("<HHIIHH", fmt_bytes[:16])
                if raw_tag == 0xFFFE and len(fmt_bytes) >= 26:
                    fmt_tag = int(struct.unpack("<H", fmt_bytes[24:26])[0])
                else:
                    fmt_tag = int(raw_tag)
            elif cid == b"data":
                data_offset = f.tell()
                data_size = csize
                if data_size == 0xFFFFFFFF:
                    cur_pos = f.tell()
                    f.seek(0, io.SEEK_END)
                    data_size = max(0, f.tell() - cur_pos)
                    f.seek(cur_pos, io.SEEK_SET)
                break
            else:
                f.seek(csize + (csize & 1), io.SEEK_CUR)

        if fmt_tag is None or data_offset is None or channels < 1 or sr <= 0:
            raise ValueError(f"Incomplete WAV chunks in {path}")

        bps = max(1, bits_per_sample // 8)
        frame_bytes = block_align if block_align >= channels * bps else channels * bps
        total_frames = data_size // frame_bytes
        f0 = 0 if start_sec is None else max(0, min(total_frames, int(start_sec * sr)))
        f1 = (
            total_frames
            if end_sec is None
            else max(f0, min(total_frames, int(end_sec * sr)))
        )
        if f1 <= f0:
            empty = (
                np_mod.zeros(0, dtype=np_mod.float32)
                if np_mod is not None
                else _StdlibFloatBuffer(())
            )
            return empty, sr
        f.seek(data_offset + f0 * frame_bytes, io.SEEK_SET)
        raw = f.read((f1 - f0) * frame_bytes)

    if np_mod is None:
        if fmt_tag in {1, 3}:
            return _decode_raw_wav_pure_python(raw, fmt_tag, bps, channels), sr
        with wave.open(str(path), "rb") as wf:
            ch_w = wf.getnchannels()
            sr_w = wf.getframerate()
            sw_w = wf.getsampwidth()
            tot_w = wf.getnframes()
            w0 = 0 if start_sec is None else max(0, min(tot_w, int(start_sec * sr_w)))
            w1 = tot_w if end_sec is None else max(w0, min(tot_w, int(end_sec * sr_w)))
            if w1 <= w0:
                return _StdlibFloatBuffer(()), sr_w
            wf.setpos(w0)
            raw_w = wf.readframes(w1 - w0)
        return _decode_raw_wav_pure_python(raw_w, 1, sw_w, ch_w), sr_w

    np = np_mod
    if fmt_tag == 3:
        if bps == 4:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
        elif bps == 8:
            arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE Float WAV bit depth: {bits_per_sample}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    elif fmt_tag == 1:
        if bps == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif bps == 3:
            n_samp = len(raw) // 3
            triplets = np.frombuffer(raw[: n_samp * 3], dtype=np.uint8).reshape(-1, 3)
            signed = (
                triplets[:, 0].astype(np.int32)
                | (triplets[:, 1].astype(np.int32) << 8)
                | (triplets[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            arr = signed.astype(np.float32) / 8388608.0
        elif bps == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif bps == 1:
            arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        else:
            raise ValueError(f"Unsupported PCM WAV bit depth: {bits_per_sample}")
    else:
        with wave.open(str(path), "rb") as wf:
            ch_w = wf.getnchannels()
            sr_w = wf.getframerate()
            sw_w = wf.getsampwidth()
            tot_w = wf.getnframes()
            w0 = 0 if start_sec is None else max(0, min(tot_w, int(start_sec * sr_w)))
            w1 = tot_w if end_sec is None else max(w0, min(tot_w, int(end_sec * sr_w)))
            if w1 <= w0:
                return np.zeros(0, dtype=np.float32), sr_w
            wf.setpos(w0)
            raw_w = wf.readframes(w1 - w0)
        if sw_w == 2:
            arr = np.frombuffer(raw_w, dtype="<i2").astype(np.float32) / 32768.0
        elif sw_w == 4:
            arr = np.frombuffer(raw_w, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            arr = np.frombuffer(raw_w, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        channels = ch_w
        sr = sr_w

    if channels > 1:
        usable = (arr.size // channels) * channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1)
    return arr.astype(np.float32, copy=False), sr


def _read_wav_mono(path: Path) -> tuple[Any, int]:
    return _decode_wav_mono_slice(path)


def _resample_wav_24k_mono(src: Path, dst: Path, *, denoise: bool = False) -> None:
    flt = (
        "highpass=f=80,afftdn=nf=-22,loudnorm=I=-16:TP=-1.5:LRA=11"
        if denoise
        else "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-ac", "1", "-ar", "24000", "-af", flt, "-c:a", "pcm_s16le", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    if res.returncode != 0 or not dst.is_file():
        # Fallback without filter chain if ffmpeg lacks afftdn
        cmd_fb = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst),
        ]
        subprocess.run(cmd_fb, capture_output=True, text=True, check=True, timeout=180)


def _run_vocal_separation(
    mix_wav: Path,
    work_dir: Path,
    *,
    mode: str,
    dereverb: bool,
    log_lines: list[str],
) -> tuple[Path, Path, str]:
    """Isolate clean vocals; returns (vocals_24k_mono_wav, raw_vocal_for_snr, effective_engine)."""
    vocals_24k = work_dir / "vocals_24k.wav"
    if mode == "none":
        log_lines.append("[extract] mode=none: applying ffmpeg highpass + loudness normalization")
        _resample_wav_24k_mono(mix_wav, vocals_24k, denoise=True)
        return vocals_24k, mix_wav, "ffmpeg_denoise"

    hf_home = Path(os.environ.get("HF_HOME", "/content/hf_cache"))
    sep_cache = hf_home / "audio_separator"
    sep_cache.mkdir(parents=True, exist_ok=True)

    # Attempt 1: BS-RoFormer (+ optional DeReverb) when mode == "studio"
    if mode == "studio":
        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]

            sep_out = work_dir / "sep_studio"
            sep_out.mkdir(parents=True, exist_ok=True)
            log_lines.append("[extract] loading BS-RoFormer (audio-separator)...")
            sep = Separator(
                output_dir=str(sep_out),
                model_file_dir=str(sep_cache),
                output_format="WAV",
                output_single_stem="Vocals",
            )
            sep.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
            out_files = sep.separate(str(mix_wav))
            del sep
            _release_gpu_memory()
            vocal_raw = next(
                (Path(sep_out / f) if not Path(f).is_absolute() else Path(f) for f in out_files),
                None,
            )
            if vocal_raw is None or not vocal_raw.is_file():
                raise RuntimeError("BS-RoFormer produced no vocal stem")
            engine_used = "bs_roformer"
            if dereverb:
                _check_cancel()
                try:
                    log_lines.append("[extract] applying UVR-DeEcho-DeReverb...")
                    derev_dir = work_dir / "sep_dereverb"
                    derev_dir.mkdir(parents=True, exist_ok=True)
                    dsep = Separator(
                        output_dir=str(derev_dir),
                        model_file_dir=str(sep_cache),
                        output_format="WAV",
                        output_single_stem="No Reverb",
                    )
                    dsep.load_model(model_filename="UVR-DeEcho-DeReverb.pth")
                    d_files = dsep.separate(str(vocal_raw))
                    del dsep
                    _release_gpu_memory()
                    cand = next(
                        (
                            Path(derev_dir / f) if not Path(f).is_absolute() else Path(f)
                            for f in d_files
                        ),
                        None,
                    )
                    if cand is not None and cand.is_file():
                        vocal_raw = cand
                        engine_used = "bs_roformer+dereverb"
                except InterruptedError:
                    raise
                except Exception as exc:
                    log_lines.append(f"[extract] DeReverb skipped ({str(exc)[:100]})")
                finally:
                    _release_gpu_memory()
            _resample_wav_24k_mono(vocal_raw, vocals_24k, denoise=False)
            return vocals_24k, vocal_raw, engine_used
        except InterruptedError:
            raise
        except Exception as exc:
            _release_gpu_memory()
            log_lines.append(
                f"[extract] BS-RoFormer unavailable ({str(exc)[:140]}); falling back to Demucs..."
            )

    # Attempt 2: Demucs (htdemucs) two-stem vocal separation
    try:
        _check_cancel()
        demucs_out = work_dir / "sep_demucs"
        demucs_out.mkdir(parents=True, exist_ok=True)
        log_lines.append("[extract] running Demucs (htdemucs --two-stems vocals)...")
        cmd = [
            sys.executable, "-m", "demucs", "-n", "htdemucs",
            "--two-stems", "vocals", "-o", str(demucs_out), str(mix_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=900)
        vocal_cand = next(demucs_out.rglob("vocals.wav"), None)
        if res.returncode == 0 and vocal_cand is not None and vocal_cand.is_file():
            _resample_wav_24k_mono(vocal_cand, vocals_24k, denoise=False)
            return vocals_24k, vocal_cand, "demucs_htdemucs"
        log_lines.append(
            f"[extract] Demucs failed (rc={res.returncode}: {res.stderr.strip()[:140]}); "
            "falling back to ffmpeg denoise"
        )
    except InterruptedError:
        raise
    except Exception as exc:
        log_lines.append(f"[extract] Demucs exception ({str(exc)[:140]}); falling back to ffmpeg")

    _resample_wav_24k_mono(mix_wav, vocals_24k, denoise=True)
    return vocals_24k, mix_wav, "ffmpeg_denoise_fallback"


def _transcribe_and_segment(
    vocals_wav: Path,
    *,
    language: str,
    log_lines: list[str],
) -> tuple[list[dict[str, Any]], str]:
    """Run Faster-Whisper with Silero VAD to extract speech segments and transcripts."""
    detected_lang = language if language and language != "auto" else "auto"
    try:
        import torch  # type: ignore[import-not-found]
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model_name = "large-v3-turbo" if device == "cuda" else "small"
        log_lines.append(f"[extract] loading faster-whisper ({model_name} on {device})...")
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception:
            fb_name = "medium" if device == "cuda" else "tiny"
            model = WhisperModel(fb_name, device=device, compute_type=compute_type)
        lang_arg = None if not language or language == "auto" else language.strip().lower()
        seg_iter, info = model.transcribe(
            str(vocals_wav),
            language=lang_arg,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 150},
            word_timestamps=True,
        )
        if getattr(info, "language", None):
            detected_lang = str(info.language)
        raw_segs: list[dict[str, Any]] = []
        for seg in seg_iter:
            _check_cancel()
            words = [
                {"word": w.word, "start": float(w.start), "end": float(w.end)}
                for w in (getattr(seg, "words", None) or [])
            ]
            raw_segs.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": str(seg.text or "").strip(),
                    "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.05)),
                    "words": words,
                }
            )
        refined = refine_vad_segments(raw_segs)
        log_lines.append(
            f"[extract] Whisper extracted {len(refined)} speech segments (lang={detected_lang})"
        )
        del model
        _release_gpu_memory()
        return refined, detected_lang
    except InterruptedError:
        _release_gpu_memory()
        raise
    except Exception as exc:
        _release_gpu_memory()
        log_lines.append(
            f"[extract] faster-whisper unavailable ({str(exc)[:120]}); using energy VAD fallback"
        )

    # Pure-numpy energy VAD fallback
    import numpy as np  # type: ignore[import-not-found]

    samples, sr = _read_wav_mono(vocals_wav)
    win = max(1, int(sr * 0.05))
    rms = np.array(
        [
            float(np.sqrt(np.mean(samples[i : i + win] ** 2) + 1e-12))
            for i in range(0, len(samples), win)
        ]
    )
    thresh = max(0.015, float(np.percentile(rms, 65)) * 0.45) if rms.size else 0.02
    active = rms >= thresh
    segs: list[dict[str, Any]] = []
    start_idx: int | None = None
    for idx, flag in enumerate(active):
        if flag and start_idx is None:
            start_idx = idx
        elif not flag and start_idx is not None:
            s_sec = start_idx * 0.05
            e_sec = idx * 0.05
            if e_sec - s_sec >= 1.2:
                segs.append({"start": s_sec, "end": e_sec, "text": "", "no_speech_prob": 0.1})
            start_idx = None
    if start_idx is not None:
        s_sec = start_idx * 0.05
        e_sec = len(samples) / float(sr)
        if e_sec - s_sec >= 1.2:
            segs.append({"start": s_sec, "end": e_sec, "text": "", "no_speech_prob": 0.1})
    return refine_vad_segments(segs), detected_lang


def _extract_spectral_embedding(samples: Any, sr: int) -> list[float]:
    """Deterministic lightweight spectral speaker signature fallback (64-dim)."""
    import numpy as np  # type: ignore[import-not-found]

    _ = sr
    if samples.size < 256:
        return [0.0] * 64
    n_fft = 1024
    hop = 512
    frames = max(1, (samples.size - n_fft) // hop)
    spec_accum = np.zeros(n_fft // 2 + 1, dtype=np.float32)
    window = np.hanning(n_fft).astype(np.float32)
    for i in range(min(frames, 120)):
        seg = samples[i * hop : i * hop + n_fft]
        if seg.size < n_fft:
            break
        mag = np.abs(np.fft.rfft(seg * window))
        spec_accum += np.log1p(mag)
    bins = np.array_split(spec_accum, 64)
    vec = _l2_normalize_list([float(np.mean(b)) for b in bins])
    return [round(float(x), 5) for x in vec]


def _compute_embeddings(
    segment_paths: list[Path],
    anchor_wav: Path | None,
    log_lines: list[str],
) -> tuple[list[list[float]], list[float] | None, str]:
    """Extract L2-normalized speaker embeddings using ungated SpeechBrain ECAPA-TDNN."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_dir = Path(os.environ.get("HF_HOME", "/content/hf_cache")) / "spkrec_ecapa"
        cache_dir.mkdir(parents=True, exist_ok=True)
        log_lines.append("[extract] loading SpeechBrain ECAPA-TDNN (ungated Apache-2.0)...")
        clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(cache_dir),
            run_opts={"device": device},
        )

        def _encode_path(encoder: Any, wav_p: Path) -> list[float]:
            arr, sr = _read_wav_mono(wav_p)
            if sr != 16000 and arr.size > 0:
                new_len = max(160, int(arr.size * 16000 / sr))
                arr = np.interp(
                    np.linspace(0, arr.size - 1, new_len),
                    np.arange(arr.size),
                    arr,
                ).astype(np.float32)
            t = torch.from_numpy(arr).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = encoder.encode_batch(t).squeeze().detach().cpu().numpy()
            vec = _l2_normalize_list(emb.ravel().tolist())
            return [round(float(x), 5) for x in vec]

        embs = [_encode_path(clf, p) for p in segment_paths]
        anchor_emb = (
            _encode_path(clf, anchor_wav) if anchor_wav and anchor_wav.is_file() else None
        )
        del clf
        _release_gpu_memory()
        return embs, anchor_emb, "speechbrain_ecapa_tdnn"
    except InterruptedError:
        _release_gpu_memory()
        raise
    except Exception as exc:
        _release_gpu_memory()
        log_lines.append(
            f"[extract] SpeechBrain unavailable ({str(exc)[:120]}); using spectral fallback"
        )

    embs_fb: list[list[float]] = []
    for p in segment_paths:
        arr, sr = _read_wav_mono(p)
        embs_fb.append(_extract_spectral_embedding(arr, sr))
    anchor_fb: list[float] | None = None
    if anchor_wav and anchor_wav.is_file():
        arr_a, sr_a = _read_wav_mono(anchor_wav)
        anchor_fb = _extract_spectral_embedding(arr_a, sr_a)
    return embs_fb, anchor_fb, "spectral_fallback"


def _read_wav_window_mono(path: Path, start_sec: float, end_sec: float) -> Any:
    """Stream-read only [start_sec, end_sec] from a WAV file to avoid multi-GB RAM spikes."""
    arr, _sr = _decode_wav_mono_slice(path, start_sec=start_sec, end_sec=end_sec)
    return arr


def _mean_square_power(samples: Any) -> float:
    with contextlib.suppress(Exception):
        import numpy as np  # type: ignore[import-not-found]

        if isinstance(samples, np.ndarray):
            return float(np.mean(samples**2))
    n = len(samples)
    if n <= 0:
        return 0.0
    return sum(float(x) * float(x) for x in samples) / float(n)


def _estimate_snr_db_from_files(
    mix_wav: Path,
    raw_vocals_wav: Path,
    start_sec: float,
    end_sec: float,
) -> float:
    """Estimate vocal-vs-background SNR on un-loudnormed stems without loading full movie WAV."""
    try:
        if mix_wav.resolve() == raw_vocals_wav.resolve():
            return 12.0
        m_slice = _read_wav_window_mono(mix_wav, start_sec, end_sec)
        v_slice = _read_wav_window_mono(raw_vocals_wav, start_sec, end_sec)
        if v_slice.size < 100 or m_slice.size < 100:
            return 12.0
        v_pow = _mean_square_power(v_slice) + 1e-10
        m_pow = _mean_square_power(m_slice) + 1e-10
        bg_pow = (
            max(1e-10, m_pow - v_pow)
            if m_pow > v_pow
            else max(1e-10, abs(m_pow - v_pow))
        )
        snr = 10.0 * math.log10(v_pow / bg_pow)
        if not math.isfinite(snr):
            return 12.0
        return float(max(-10.0, min(35.0, snr)))
    except Exception:
        return 12.0


def _slice_segment_wav(vocals_wav: Path, dst: Path, start_sec: float, end_sec: float) -> None:
    dur = max(0.2, end_sec - start_sec)
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, start_sec):.3f}", "-t", f"{dur:.3f}",
        "-i", str(vocals_wav),
        "-ac", "1", "-ar", "24000", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "pcm_s16le", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    if res.returncode != 0 or not dst.is_file():
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{max(0.0, start_sec):.3f}", "-t", f"{dur:.3f}",
                "-i", str(vocals_wav), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst),
            ],
            capture_output=True, check=True, timeout=60,
        )


def build_speaker_summaries(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-speaker metrics and pick the cleanest representative segment."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for seg in segments:
        spk = str(seg["speaker_id"])
        buckets.setdefault(spk, []).append(seg)
    summaries: list[dict[str, Any]] = []
    for spk_id in sorted(buckets.keys()):
        items = buckets[spk_id]
        total_dur = round(sum(float(x["duration_sec"]) for x in items), 2)
        avg_q = round(sum(float(x["quality_score"]) for x in items) / max(1, len(items)), 1)
        sims = [
            float(x["anchor_similarity"])
            for x in items
            if x.get("anchor_similarity") is not None
        ]
        avg_sim = round(sum(sims) / len(sims), 4) if sims else None
        best = max(items, key=lambda x: float(x["quality_score"]))
        summaries.append(
            {
                "speaker_id": spk_id,
                "label": f"角色 {int(spk_id.split('_')[-1]) + 1}" if "_" in spk_id else spk_id,
                "segment_count": len(items),
                "total_duration_sec": total_dur,
                "avg_quality_score": avg_q,
                "avg_anchor_similarity": avg_sim,
                "sample_segment_id": str(best["id"]),
                "sample_text": str(best.get("text") or "")[:120],
            }
        )
    summaries.sort(
        key=lambda s: (
            -(s["avg_anchor_similarity"] if s["avg_anchor_similarity"] is not None else -1.0),
            -float(s["total_duration_sec"]),
        )
    )
    return summaries


def run_extraction(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    status_file = Path(args.status_file)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = work_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = [f"[extract] started job={args.job_id} mode={args.separation_mode}"]

    def _progress(stage: str, pct: float, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "job_id": args.job_id,
            "status": stage,
            "progress": round(pct, 1),
            "logs_tail": "\n".join(log_lines[-25:]),
        }
        if extra:
            payload.update(extra)
        _write_status(status_file, payload)

    t0 = time.monotonic()
    try:
        _progress("extracting_audio", 8.0)
        if args.gdrive_relpath:
            src_media = resolve_safe_gdrive_path(args.gdrive_relpath)
            log_lines.append(f"[extract] resolved GDrive media: {src_media.name}")
        elif args.input_file:
            src_media = Path(args.input_file)
            if not src_media.is_file():
                raise FileNotFoundError(f"Input file not found: {src_media}")
        else:
            raise ValueError("Either --input-file or --gdrive-relpath is required")

        mix_wav = work_dir / "raw_mix.wav"
        duration_sec = _extract_input_audio(
            src_media,
            mix_wav,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
        )
        log_lines.append(f"[extract] extracted audio track ({duration_sec:.1f}s)")
        _check_cancel()

        # Stage 2: Vocal Separation
        _progress("separating_vocals", 25.0)
        vocals_wav, raw_vocals_wav, sep_engine = _run_vocal_separation(
            mix_wav,
            work_dir,
            mode=args.separation_mode,
            dereverb=bool(args.dereverb),
            log_lines=log_lines,
        )
        log_lines.append(f"[extract] vocal isolation finished ({sep_engine})")
        _check_cancel()

        # Stage 3: VAD + Multilingual ASR
        _progress("transcribing", 55.0)
        raw_segs, detected_lang = _transcribe_and_segment(
            vocals_wav, language=args.language, log_lines=log_lines
        )
        if not raw_segs:
            raise RuntimeError(
                "未在所选片段中检测到有效人声对白，请调整时间区间或关闭强降噪后重试。"
            )
        _check_cancel()

        # Slice individual segment WAVs & compute windowed SNR on un-loudnormed stems
        _progress("diarizing", 72.0)
        seg_paths: list[Path] = []
        seg_snrs: list[float] = []
        for idx, seg in enumerate(raw_segs):
            _check_cancel()
            sp = seg_dir / f"seg_{idx:03d}.wav"
            _slice_segment_wav(vocals_wav, sp, float(seg["start"]), float(seg["end"]))
            seg_paths.append(sp)
            try:
                snr_val = _estimate_snr_db_from_files(
                    mix_wav,
                    raw_vocals_wav,
                    float(seg["start"]),
                    float(seg["end"]),
                )
            except Exception as snr_exc:
                log_lines.append(f"[extract] SNR fallback on seg_{idx:03d}: {snr_exc}")
                snr_val = 12.0
            seg_snrs.append(snr_val)

        # Normalize optional anchor audio
        anchor_wav: Path | None = None
        if args.anchor_audio and Path(args.anchor_audio).is_file():
            anchor_wav = work_dir / "anchor_24k.wav"
            _resample_wav_24k_mono(Path(args.anchor_audio), anchor_wav, denoise=False)

        # Stage 4: Speaker Embeddings + Clustering + Anchor Matching
        embeddings, anchor_emb, emb_engine = _compute_embeddings(
            seg_paths, anchor_wav, log_lines
        )
        num_spk = args.num_speakers if args.num_speakers and args.num_speakers > 0 else None
        cluster_ids, margins = cluster_speaker_embeddings(
            embeddings, num_speakers=num_spk
        )

        # Build enriched segment records
        segments_out: list[dict[str, Any]] = []
        for idx, seg in enumerate(raw_segs):
            s_sec = round(float(seg["start"]), 3)
            e_sec = round(float(seg["end"]), 3)
            dur = round(max(0.1, e_sec - s_sec), 3)
            q_score, overlap = score_segment_quality(
                duration_sec=dur,
                snr_db=seg_snrs[idx],
                no_speech_prob=float(seg.get("no_speech_prob", 0.05)),
                cluster_margin=margins[idx],
            )
            sim_val = (
                round(cosine_similarity(embeddings[idx], anchor_emb), 4)
                if anchor_emb is not None
                else None
            )
            segments_out.append(
                {
                    "id": f"seg_{idx:03d}",
                    "speaker_id": f"SPEAKER_{cluster_ids[idx]:02d}",
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "duration_sec": dur,
                    "text": str(seg.get("text") or "").strip(),
                    "language": detected_lang,
                    "quality_score": q_score,
                    "snr_db": round(seg_snrs[idx], 1),
                    "suspected_overlap": overlap,
                    "anchor_similarity": sim_val,
                    "audio_relpath": f"segments/seg_{idx:03d}.wav",
                    "embedding": embeddings[idx],
                }
            )

        speakers_out = build_speaker_summaries(segments_out)
        _progress("packaging", 92.0)

        result_payload = {
            "job_id": args.job_id,
            "duration_sec": round(duration_sec, 2),
            "detected_language": detected_lang,
            "separation_engine": sep_engine,
            "embedding_engine": emb_engine,
            "has_anchor": anchor_emb is not None,
            "anchor_embedding": anchor_emb,
            "speakers": speakers_out,
            "segments": segments_out,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        result_json_path = work_dir / "result.json"
        result_json_path.write_text(
            json.dumps(result_payload, ensure_ascii=False), encoding="utf-8", newline="\n"
        )

        zip_path = work_dir / "extract_result.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(result_json_path, arcname="result.json")
            zf.write(vocals_wav, arcname="vocals.wav")
            for sp in seg_paths:
                zf.write(sp, arcname=f"segments/{sp.name}")

        log_lines.append(
            f"[extract] completed: {len(speakers_out)} speakers, {len(segments_out)} segments "
            f"({zip_path.stat().st_size} bytes)"
        )
        _progress(
            "succeeded",
            100.0,
            {
                "result_zip_path": str(zip_path),
                "speaker_count": len(speakers_out),
                "segment_count": len(segments_out),
                "detected_language": detected_lang,
                "separation_engine": sep_engine,
            },
        )
    except InterruptedError:
        log_lines.append("[extract] canceled")
        _progress("canceled", 0.0, {"error_message": "Canceled by user"})
    except Exception as exc:
        log_lines.append(f"[extract] ERROR: {exc}")
        _progress("failed", 0.0, {"error_message": str(exc)[:500]})
        raise SystemExit(1) from exc
    finally:
        # Clean heavy intermediate separation directories while keeping extract_result.zip
        for sub in ("sep_studio", "sep_dereverb", "sep_demucs"):
            shutil.rmtree(work_dir / sub, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab GPU multi-speaker voice extractor.")
    p.add_argument("--job-id", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--status-file", required=True)
    p.add_argument("--input-file", default="")
    p.add_argument("--gdrive-relpath", default="")
    p.add_argument("--anchor-audio", default="")
    p.add_argument("--separation-mode", choices=("studio", "fast", "none"), default="studio")
    p.add_argument("--dereverb", action="store_true")
    p.add_argument("--language", default="auto")
    p.add_argument("--num-speakers", type=int, default=0)
    p.add_argument("--start-sec", type=float, default=None)
    p.add_argument("--end-sec", type=float, default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_extraction(parse_args())
