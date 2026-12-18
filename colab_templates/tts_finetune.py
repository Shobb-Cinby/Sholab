#!/usr/bin/env python3
"""Colab GPU LoRA voice fine-tuning runner for Qwen3-TTS and VoxCPM2."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import wave
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_CANCELLED = False


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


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


def _sync_job_progress_to_drive(
    job_dir: Path | None,
    *,
    voice_id: str,
    job_id: str,
    publish_dir: Path | None = None,
) -> bool:
    if job_dir is None or not job_id:
        return False
    gds = _load_gdrive_sync_mod()
    if gds is None:
        return False
    with contextlib.suppress(Exception):
        return bool(
            gds.sync_training_job_dir(
                job_dir, voice_id=voice_id, job_id=job_id, publish_dir=publish_dir
            )
        )
    return False


def _pull_job_checkpoints_from_drive(
    job_dir: Path, *, voice_id: str, job_id: str, log_lines: list[str]
) -> bool:
    gds = _load_gdrive_sync_mod()
    if gds is None:
        return False
    with contextlib.suppress(Exception):
        if gds.pull_training_job_dir(job_dir, voice_id=voice_id, job_id=job_id):
            log_lines.append(
                f"[finetune] pulled previous Drive training checkpoints for {voice_id}/{job_id}"
            )
            return True
    return False


def _backup_tts_hf_repo(repo_id: str) -> None:
    if "/" not in repo_id:
        return
    gds = _load_gdrive_sync_mod()
    if gds is not None:
        with contextlib.suppress(Exception):
            gds.enqueue_hf_repo_backup(repo_id, category="tts")


def _write_status(status_file: Path, payload: dict[str, Any]) -> None:
    status_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_file.with_suffix(".tmp")
    body = {**payload, "updated_at": _now_iso()}
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    tmp.replace(status_file)


def _handle_signal(_signum: int, _frame: object) -> None:
    global _CANCELLED
    _CANCELLED = True


def _normalize_audio_clip(src: Path, dst: Path, sample_rate: int) -> float:
    """Resample audio to mono PCM WAV and return duration in seconds."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if res.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"ffmpeg resample failed for {src.name}: {res.stderr.strip()}")
    import wave

    with wave.open(str(dst), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or sample_rate
        return round(frames / float(rate), 3)


def _release_gpu_memory() -> None:
    gc.collect()
    with contextlib.suppress(Exception):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _AsrTranscriber:
    """Lazy single-load multilingual ASR session reused across all clips in a dataset."""

    def __init__(self, language: str | None = None) -> None:
        self._lang = None if not language or language.lower() == "auto" else language.lower()[:2]
        self._backend: str | None = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel("small", device="auto", compute_type="int8")
            self._backend = "faster_whisper"
            return
        except Exception:
            pass
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import pipeline  # type: ignore[import-not-found]

            dev = 0 if torch.cuda.is_available() else -1
            self._model = pipeline(
                "automatic-speech-recognition", model="openai/whisper-small", device=dev
            )
            self._backend = "transformers"
            return
        except Exception:
            self._backend = "none"

    def transcribe(self, wav_path: Path) -> str:
        self._ensure_loaded()
        if self._backend == "faster_whisper" and self._model is not None:
            with contextlib.suppress(Exception):
                segments, _info = self._model.transcribe(str(wav_path), language=self._lang)
                text = " ".join(
                    s.text.strip() for s in segments if getattr(s, "text", "").strip()
                ).strip()
                if text:
                    return text
        elif self._backend == "transformers" and self._model is not None:
            with contextlib.suppress(Exception):
                kw: dict[str, Any] = {}
                if self._lang:
                    kw["generate_kwargs"] = {"language": self._lang}
                out = self._model(str(wav_path), **kw)
                if isinstance(out, dict) and isinstance(out.get("text"), str):
                    return out["text"].strip()
        return ""

    def close(self) -> None:
        self._model = None
        self._backend = None
        _release_gpu_memory()


def _prepare_dataset(
    dataset_dir: Path,
    work_dir: Path,
    *,
    sample_rate: int,
    language: str,
    auto_transcribe: bool,
    log_lines: list[str],
) -> list[dict[str, Any]]:
    raw_manifest = dataset_dir / "dataset.json"
    if not raw_manifest.is_file():
        raise RuntimeError(f"Dataset manifest missing: {raw_manifest}")
    entries = json.loads(raw_manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Dataset manifest must contain at least one audio sample")
    root_resolved = dataset_dir.resolve()
    prepared: list[dict[str, Any]] = []
    norm_dir = work_dir / "normalized"
    asr = _AsrTranscriber(language=language) if auto_transcribe else None
    try:
        for idx, item in enumerate(entries):
            if _CANCELLED:
                raise InterruptedError("Fine-tuning canceled during dataset preparation")
            if not isinstance(item, dict):
                continue
            fname = str(item.get("filename") or "").strip()
            if not fname or "/" in fname or "\\" in fname or ".." in fname:
                raise RuntimeError(f"Unsafe dataset clip filename: '{fname}'")
            cand = dataset_dir / fname
            if cand.is_symlink():
                raise RuntimeError(f"Symlink dataset clip forbidden: '{fname}'")
            src = cand.resolve()
            if not src.is_relative_to(root_resolved) or not src.is_file():
                raise RuntimeError(f"Dataset clip missing or outside dataset_dir: {fname}")
            dst = norm_dir / f"clip_{idx:04d}.wav"
            dur = _normalize_audio_clip(src, dst, sample_rate)
            text = str(item.get("text") or "").strip()
            if not text and asr is not None:
                log_lines.append(f"[prep] auto-transcribing {fname} ({dur:.1f}s)...")
                text = asr.transcribe(dst)
            if not text:
                text = f"Sample voice reference clip {idx + 1}."
                log_lines.append(
                    f"[prep] warning: empty transcript for {fname}, using fallback prompt"
                )
            prepared.append({
                "audio": str(dst),
                "text": text,
                "duration_sec": dur,
                "source_filename": fname,
            })
    finally:
        if asr is not None:
            asr.close()
    if not prepared:
        raise RuntimeError("No valid audio clips found in dataset")
    ref_audio = prepared[0]["audio"]
    for row in prepared:
        row["ref_audio"] = ref_audio
    jsonl_path = work_dir / "train_manifest.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in prepared) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log_lines.append(
        f"[prep] normalized {len(prepared)} clips at {sample_rate}Hz -> {jsonl_path}"
    )
    return prepared


def _package_adapter(adapter_dir: Path, zip_path: Path) -> tuple[int, str]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(adapter_dir.rglob("*")):
            if fpath.is_file() and fpath.name != ".digest":
                zf.write(fpath, arcname=str(fpath.relative_to(adapter_dir)))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return int(zip_path.stat().st_size), digest


def _publish_adapter_dir(adapter_dir: Path, publish_dir: Path, digest: str) -> None:
    """Atomically install flattened adapter files and .digest into worker's voice_loras/<slug>."""
    publish_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = publish_dir.parent / f".tmp_pub_{publish_dir.name}_{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.copytree(adapter_dir, stage_dir)
    (stage_dir / ".digest").write_text(digest, encoding="utf-8", newline="\n")
    backup_dir: Path | None = None
    try:
        if publish_dir.exists():
            backup_dir = publish_dir.parent / f".bak_pub_{publish_dir.name}_{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            publish_dir.replace(backup_dir)
        stage_dir.replace(publish_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not publish_dir.exists():
            with contextlib.suppress(OSError):
                backup_dir.replace(publish_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _checkpoint_sort_key(path: Path) -> tuple[int, float, str]:
    """Sort checkpoints numerically by largest step number, then mtime."""
    nums = [int(m) for m in re.findall(r"\d+", str(path))]
    step = max(nums) if nums else -1
    mtime = path.stat().st_mtime if path.exists() else 0.0
    return (step, mtime, str(path))


def _export_voxcpm_weights_as_safetensors(src_path: Path, dst_path: Path) -> None:
    """Copy genuine .safetensors or convert .pt checkpoint to valid safetensors format."""
    if src_path.suffix.lower() == ".safetensors":
        shutil.copy2(src_path, dst_path)
        return
    import torch  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    ckpt = torch.load(str(src_path), map_location="cpu", weights_only=True)
    state = (
        ckpt.get("state_dict")
        or ckpt.get("model")
        or ckpt.get("lora_state_dict")
        or ckpt
        if isinstance(ckpt, dict)
        else ckpt
    )
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported VoxCPM2 checkpoint structure in {src_path.name}")
    tensors = {
        str(k): v.detach().cpu().contiguous()
        for k, v in state.items()
        if isinstance(v, torch.Tensor)
    }
    if not tensors:
        raise RuntimeError(f"No tensor weights found in VoxCPM2 checkpoint {src_path.name}")
    save_file(tensors, str(dst_path))


def _train_voxcpm2_lora(
    *,
    work_dir: Path,
    adapter_dir: Path,
    samples: list[dict[str, Any]],
    model_id: str,
    voice_id: str,
    language: str,
    epochs: int,
    learning_rate: float,
    lora_rank: int,
    lora_alpha: int,
    status_file: Path,
    base_status: dict[str, Any],
    log_lines: list[str],
    job_dir: Path | None = None,
    job_id: str = "",
) -> tuple[int, int, float | None]:
    repo_dir = Path("/content/VoxCPM")
    if not (repo_dir / "scripts" / "train_voxcpm_finetune.py").is_file():
        log_lines.append("[voxcpm2] cloning OpenBMB/VoxCPM training scripts...")
        _write_status(
            status_file,
            {**base_status, "status": "preparing", "logs_tail": "\n".join(log_lines[-40:])},
        )
        subprocess.run(
            [
                "git", "clone", "--depth", "1",
                "https://github.com/OpenBMB/VoxCPM.git", str(repo_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    total_steps = max(20, min(2000, epochs * max(1, len(samples)) * 4))
    save_dir = work_dir / "voxcpm_ckpt"
    save_dir.mkdir(parents=True, exist_ok=True)
    lora_cfg = {
        "enable_lm": True,
        "enable_dit": True,
        "r": lora_rank,
        "alpha": lora_alpha,
        "target_modules_lm": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "target_modules_dit": ["q_proj", "v_proj", "k_proj", "o_proj"],
    }
    cfg_yaml = (
        f"pretrained_path: \"{model_id}\"\n"
        f"train_manifest: \"{work_dir / 'train_manifest.jsonl'}\"\n"
        f"save_path: \"{save_dir}\"\n"
        f"sample_rate: 48000\n"
        f"batch_size: 1\n"
        f"grad_accum_steps: 4\n"
        f"num_workers: 0\n"
        f"num_iters: {total_steps}\n"
        f"learning_rate: {learning_rate}\n"
        f"weight_decay: 0.01\n"
        f"warmup_steps: {max(5, total_steps // 10)}\n"
        f"max_batch_tokens: 8192\n"
        f"save_interval: {max(20, total_steps // 4)}\n"
        f"log_interval: 5\n"
        f"lora:\n"
        f"  enable_lm: true\n"
        f"  enable_dit: true\n"
        f"  r: {lora_rank}\n"
        f"  alpha: {lora_alpha}\n"
        f"  target_modules_lm: [q_proj, v_proj, k_proj, o_proj]\n"
        f"  target_modules_dit: [q_proj, v_proj, k_proj, o_proj]\n"
    )
    cfg_path = work_dir / "voxcpm2_lora.yaml"
    cfg_path.write_text(cfg_yaml, encoding="utf-8", newline="\n")
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "train_voxcpm_finetune.py"),
        "--config_path",
        str(cfg_path),
    ]
    log_lines.append(f"[voxcpm2] launching LoRA training ({total_steps} steps, r={lora_rank})...")
    _write_status(
        status_file,
        {
            **base_status,
            "status": "training",
            "progress": 10.0,
            "current_step": 0,
            "total_steps": total_steps,
            "logs_tail": "\n".join(log_lines[-40:]),
        },
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    step_re = re.compile(r"(?:step|iter)\s*[=:/]?\s*(\d+)", re.IGNORECASE)
    loss_re = re.compile(r"loss\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
    cur_step = 0
    last_loss: float | None = None
    last_synced_step = 0
    sync_stride = max(20, total_steps // 4)
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        if _CANCELLED:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)
            _sync_job_progress_to_drive(job_dir, voice_id=voice_id, job_id=job_id)
            raise InterruptedError("VoxCPM2 LoRA training canceled")
        line = raw_line.strip()
        if not line:
            continue
        log_lines.append(line)
        if m := step_re.search(line):
            cur_step = min(total_steps, int(m.group(1)))
        if lm := loss_re.search(line):
            with contextlib.suppress(ValueError):
                last_loss = round(float(lm.group(1)), 5)
        pct = min(95.0, round(10.0 + (cur_step / float(total_steps)) * 85.0, 1))
        _write_status(
            status_file,
            {
                **base_status,
                "status": "training",
                "progress": pct,
                "current_step": cur_step,
                "total_steps": total_steps,
                "loss": last_loss,
                "logs_tail": "\n".join(log_lines[-40:]),
            },
        )
        if cur_step >= last_synced_step + sync_stride:
            last_synced_step = cur_step
            _sync_job_progress_to_drive(job_dir, voice_id=voice_id, job_id=job_id)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"VoxCPM2 LoRA training failed (rc={rc}): {' | '.join(log_lines[-6:])}")
    _backup_tts_hf_repo(model_id)
    st_weights = sorted(save_dir.rglob("*.safetensors"), key=_checkpoint_sort_key)
    pt_weights = sorted(save_dir.rglob("*.pt"), key=_checkpoint_sort_key)
    chosen_pool = st_weights or pt_weights
    if not chosen_pool:
        raise RuntimeError("VoxCPM2 training exited 0 but produced no LoRA weight files")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    latest_w = chosen_pool[-1]
    _export_voxcpm_weights_as_safetensors(latest_w, adapter_dir / "lora_weights.safetensors")
    (adapter_dir / "lora_config.json").write_text(
        json.dumps(lora_cfg, indent=2), encoding="utf-8", newline="\n"
    )
    (adapter_dir / "adapter_meta.json").write_text(
        json.dumps(
            {
                "backend": "voxcpm2",
                "base_model": model_id,
                "voice_id": voice_id,
                "language": language,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "current_step": cur_step or total_steps,
                "total_steps": total_steps,
                "final_loss": last_loss,
                "created_at": _now_iso(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return (cur_step or total_steps, total_steps, last_loss)


def _read_mono_24k_float32(wav_path: Path) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sr != 24000:
        raise RuntimeError(f"Expected 24000Hz WAV for Qwen3-TTS SFT, got {sr}Hz ({wav_path.name})")
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr


def _extract_qwen3_audio_codes(
    samples: list[dict[str, Any]], *, device: str, log_lines: list[str]
) -> list[list[list[int]]]:
    """Encode 24kHz WAV clips into 12Hz multi-codebook acoustic tokens via official tokenizer."""
    try:
        from qwen_tts import Qwen3TTSTokenizer  # type: ignore[import-not-found]
    except ImportError:
        from qwen_tts.inference.qwen3_tts_tokenizer import (  # type: ignore[import-not-found]
            Qwen3TTSTokenizer,
        )

    tok_repo = os.environ.get("QWEN3_TTS_TOKENIZER_ID", "Qwen/Qwen3-TTS-Tokenizer-12Hz")
    log_lines.append(f"[qwen3-tts] encoding {len(samples)} clips with {tok_repo}...")
    speech_tok = Qwen3TTSTokenizer.from_pretrained(tok_repo, device_map=device)
    _backup_tts_hf_repo(tok_repo)
    codes_all: list[list[list[int]]] = []
    try:
        for clip in samples:
            if _CANCELLED:
                raise InterruptedError("Qwen3-TTS tokenization canceled")
            enc = speech_tok.encode(clip["audio"])
            code_tensor = enc.audio_codes[0]
            if code_tensor.ndim != 2 or code_tensor.shape[0] < 2:
                raise RuntimeError(
                    f"Unexpected audio_codes shape {tuple(code_tensor.shape)} for {clip['audio']}"
                )
            codes_all.append(code_tensor.detach().cpu().tolist())
    finally:
        del speech_tok
        _release_gpu_memory()
    return codes_all


def _build_qwen3_sft_batch(
    *,
    text: str,
    audio_codes_list: list[list[int]],
    ref_mel: Any,
    processor: Any,
    config: Any,
    device: str,
) -> dict[str, Any]:
    """Build dual-track (text + 16-codebook acoustic) batch per official Qwen3-TTS sft_12hz."""
    import torch  # type: ignore[import-not-found]

    assistant_text = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    tok_out = processor(text=assistant_text, return_tensors="pt", padding=True)
    raw_text_ids = tok_out["input_ids"]
    if raw_text_ids.dim() == 1:
        raw_text_ids = raw_text_ids.unsqueeze(0)
    text_ids = raw_text_ids[:, :-5] if raw_text_ids.shape[1] > 8 else raw_text_ids
    text_ids_len = int(text_ids.shape[1])
    if text_ids_len < 3:
        raise RuntimeError(f"Tokenized transcript too short ({text_ids_len} tokens) for Qwen3-TTS")

    audio_codes = torch.tensor(audio_codes_list, dtype=torch.long)
    codec_ids_len, num_groups = int(audio_codes.shape[0]), int(audio_codes.shape[1])
    total_len = text_ids_len + codec_ids_len + 8

    input_ids = torch.zeros((1, total_len, 2), dtype=torch.long)
    codec_ids = torch.zeros((1, total_len, num_groups), dtype=torch.long)
    text_embedding_mask = torch.zeros((1, total_len), dtype=torch.bool)
    codec_embedding_mask = torch.zeros((1, total_len), dtype=torch.bool)
    codec_mask = torch.zeros((1, total_len), dtype=torch.bool)
    attention_mask = torch.zeros((1, total_len), dtype=torch.long)
    codec_0_labels = torch.full((1, total_len), -100, dtype=torch.long)

    tc = config.talker_config
    # Text channel
    input_ids[0, :3, 0] = text_ids[0, :3]
    input_ids[0, 3:7, 0] = int(config.tts_pad_token_id)
    input_ids[0, 7, 0] = int(config.tts_bos_token_id)
    input_ids[0, 8 : 8 + text_ids_len - 3, 0] = text_ids[0, 3:]
    input_ids[0, 8 + text_ids_len - 3, 0] = int(config.tts_eos_token_id)
    input_ids[0, 8 + text_ids_len - 2 : 8 + text_ids_len + codec_ids_len, 0] = int(
        config.tts_pad_token_id
    )
    text_embedding_mask[0, : 8 + text_ids_len + codec_ids_len] = True

    # Codec channel
    input_ids[0, 3:8, 1] = torch.tensor(
        [
            int(tc.codec_nothink_id),
            int(tc.codec_think_bos_id),
            int(tc.codec_think_eos_id),
            0,  # placeholder overwritten with speaker_embedding at index 6
            int(tc.codec_pad_id),
        ],
        dtype=torch.long,
    )
    input_ids[0, 8 : 8 + text_ids_len - 3, 1] = int(tc.codec_pad_id)
    input_ids[0, 8 + text_ids_len - 3, 1] = int(tc.codec_pad_id)
    input_ids[0, 8 + text_ids_len - 2, 1] = int(tc.codec_bos_id)
    codec_start = 8 + text_ids_len - 1
    codec_end = codec_start + codec_ids_len
    input_ids[0, codec_start:codec_end, 1] = audio_codes[:, 0]
    input_ids[0, codec_end, 1] = int(tc.codec_eos_token_id)

    codec_0_labels[0, codec_start:codec_end] = audio_codes[:, 0]
    codec_0_labels[0, codec_end] = int(tc.codec_eos_token_id)
    codec_ids[0, codec_start:codec_end, :] = audio_codes

    codec_embedding_mask[0, 3 : 8 + text_ids_len + codec_ids_len] = True
    codec_embedding_mask[0, 6] = False
    codec_mask[0, codec_start:codec_end] = True
    attention_mask[0, : 8 + text_ids_len + codec_ids_len] = 1

    return {
        "input_ids": input_ids.to(device),
        "codec_ids": codec_ids.to(device),
        "ref_mels": ref_mel.to(device),
        "text_embedding_mask": text_embedding_mask.unsqueeze(-1).to(device),
        "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1).to(device),
        "codec_mask": codec_mask.to(device),
        "attention_mask": attention_mask.to(device),
        "codec_0_labels": codec_0_labels.to(device),
        "num_groups": num_groups,
    }


def _train_qwen3_tts_lora(
    *,
    work_dir: Path,
    adapter_dir: Path,
    samples: list[dict[str, Any]],
    model_id: str,
    voice_id: str,
    language: str,
    epochs: int,
    learning_rate: float,
    lora_rank: int,
    lora_alpha: int,
    status_file: Path,
    base_status: dict[str, Any],
    log_lines: list[str],
    job_dir: Path | None = None,
    job_id: str = "",
) -> tuple[int, int, float | None]:
    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
    from qwen_tts.core.models.modeling_qwen3_tts import (  # type: ignore[import-not-found]
        mel_spectrogram,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        if torch.cuda.is_available()
        else 0.0
    )
    base_repo = model_id
    low_repo = base_repo.lower()
    if "customvoice" in low_repo or "voicedesign" in low_repo or "/" not in base_repo:
        base_repo = (
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
            if 0.0 < vram_gb < 18.0
            else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        )
    dtype = torch.float16 if os.environ.get("DISABLE_BF16", "0") == "1" else torch.bfloat16

    # Stage 1: Extract 12Hz multi-codebook acoustic tokens & unload tokenizer before model load
    _write_status(
        status_file,
        {
            **base_status,
            "status": "preparing",
            "progress": 6.0,
            "logs_tail": "\n".join(log_lines[-40:]),
        },
    )
    audio_codes_list = _extract_qwen3_audio_codes(samples, device=device, log_lines=log_lines)

    # Pre-compute reference 24kHz mel spectrogram for speaker_encoder conditioning
    ref_wav_np = _read_mono_24k_float32(Path(samples[0]["ref_audio"]))
    with torch.inference_mode():
        ref_mel = mel_spectrogram(
            torch.from_numpy(ref_wav_np).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)

    log_lines.append(f"[qwen3-tts] loading base model {base_repo} on {device} ({dtype})...")
    _write_status(
        status_file,
        {
            **base_status,
            "status": "preparing",
            "progress": 12.0,
            "logs_tail": "\n".join(log_lines[-40:]),
        },
    )
    wrapper = Qwen3TTSModel.from_pretrained(
        base_repo, device_map=device, dtype=dtype, attn_implementation="sdpa"
    )
    _backup_tts_hf_repo(base_repo)
    core_model = getattr(wrapper, "model", wrapper)
    processor = getattr(wrapper, "processor", None)
    config = getattr(core_model, "config", None)
    if processor is None or config is None or not hasattr(core_model, "talker"):
        raise RuntimeError(
            "Loaded Qwen3-TTS package does not expose processor/config/talker required for "
            "12Hz multi-codebook acoustic LoRA training"
        )
    if not hasattr(core_model, "speaker_encoder"):
        raise RuntimeError(
            "Loaded Qwen3-TTS base model is missing speaker_encoder (Base model required)"
        )

    talker = core_model.talker
    ckpt_root = work_dir / "checkpoints"
    ckpt_meta_file = ckpt_root / "latest_ckpt.json"
    ckpt_peft_dir = ckpt_root / "peft_ckpt"
    ckpt_opt_file = ckpt_root / "optimizer.pt"
    start_epoch = 0
    resumed_step = 0
    resumed_opt_steps = 0
    resumed_loss: float | None = None
    peft_talker: Any = None
    if ckpt_meta_file.is_file() and (ckpt_peft_dir / "adapter_config.json").is_file():
        with contextlib.suppress(Exception):
            cmeta = json.loads(ckpt_meta_file.read_text(encoding="utf-8"))
            if (
                isinstance(cmeta, dict)
                and int(cmeta.get("lora_rank") or 0) == lora_rank
                and int(cmeta.get("lora_alpha") or 0) == lora_alpha
                and int(cmeta.get("completed_epochs") or 0) > 0
            ):
                peft_talker = PeftModel.from_pretrained(
                    talker, str(ckpt_peft_dir), is_trainable=True
                )
                start_epoch = min(epochs, int(cmeta["completed_epochs"]))
                resumed_step = int(cmeta.get("current_step") or 0)
                resumed_opt_steps = int(cmeta.get("optimizer_steps") or resumed_step)
                resumed_loss = cmeta.get("last_loss")
                log_lines.append(
                    f"[qwen3-tts] resumed checkpoint from Drive/local epoch={start_epoch}/{epochs} "
                    f"step={resumed_step}"
                )

    if peft_talker is None:
        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ],
        )
        peft_talker = get_peft_model(talker, lora_cfg)
    core_model.talker = peft_talker
    talker_base = peft_talker.get_base_model()

    trainable_params = [p for p in peft_talker.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found on Qwen3-TTS talker")

    # Official Qwen3-TTS LoRA guidance: clamp extreme LRs gently only if <= 0
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    if start_epoch > 0 and ckpt_opt_file.is_file():
        with contextlib.suppress(Exception):
            optimizer.load_state_dict(
                torch.load(str(ckpt_opt_file), map_location="cpu", weights_only=True)
            )
    total_steps = max(1, epochs * len(samples))
    cur_step = resumed_step
    completed_opt_steps = resumed_opt_steps
    last_loss: float | None = resumed_loss
    peft_talker.train()

    def _save_resume_checkpoint(done_epochs: int) -> None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        peft_talker.save_pretrained(str(ckpt_peft_dir))
        with contextlib.suppress(Exception):
            torch.save(optimizer.state_dict(), str(ckpt_opt_file))
        meta_payload = {
            "completed_epochs": done_epochs,
            "current_step": cur_step,
            "total_steps": total_steps,
            "optimizer_steps": completed_opt_steps,
            "last_loss": last_loss,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "updated_at": _now_iso(),
        }
        tmp_meta = ckpt_meta_file.with_suffix(".tmp")
        tmp_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8", newline="\n")
        tmp_meta.replace(ckpt_meta_file)
        _sync_job_progress_to_drive(job_dir, voice_id=voice_id, job_id=job_id)

    # Pre-compute detached speaker embedding once from ref_mel
    with torch.no_grad():
        speaker_embedding = core_model.speaker_encoder(
            ref_mel.to(device).to(dtype)
        ).detach()

    # Pre-build dual-track tensors for every clip
    prepared_batches: list[dict[str, Any]] = []
    for clip, codes in zip(samples, audio_codes_list, strict=True):
        prepared_batches.append(
            _build_qwen3_sft_batch(
                text=clip["text"],
                audio_codes_list=codes,
                ref_mel=ref_mel,
                processor=processor,
                config=config,
                device=device,
            )
        )

    log_lines.append(
        f"[qwen3-tts] starting 12Hz acoustic PEFT LoRA "
        f"({epochs} epochs, {total_steps} steps, r={lora_rank}, lr={learning_rate})..."
    )
    for ep in range(start_epoch, epochs):
        for batch in prepared_batches:
            if _CANCELLED:
                _save_resume_checkpoint(ep)
                raise InterruptedError("Qwen3-TTS LoRA training canceled")
            cur_step += 1
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"]
            codec_ids = batch["codec_ids"]
            text_embedding_mask = batch["text_embedding_mask"]
            codec_embedding_mask = batch["codec_embedding_mask"]
            attention_mask = batch["attention_mask"]
            codec_0_labels = batch["codec_0_labels"]
            codec_mask = batch["codec_mask"]
            num_groups = int(batch["num_groups"])

            input_text_ids = input_ids[:, :, 0]
            input_codec_ids = input_ids[:, :, 1]

            raw_text_emb = talker_base.model.text_embedding(input_text_ids)
            if hasattr(talker_base, "text_projection") and callable(talker_base.text_projection):
                raw_text_emb = talker_base.text_projection(raw_text_emb)
            input_text_embedding = raw_text_emb * text_embedding_mask
            input_codec_embedding = (
                talker_base.model.codec_embedding(input_codec_ids) * codec_embedding_mask
            )
            input_codec_embedding[:, 6, :] = speaker_embedding.to(input_codec_embedding.dtype)

            input_embeddings = input_text_embedding + input_codec_embedding
            code_embs = talker_base.code_predictor.get_input_embeddings()
            for g in range(1, num_groups):
                c_emb = code_embs[g - 1](codec_ids[:, :, g])
                input_embeddings = input_embeddings + c_emb * codec_mask.unsqueeze(-1)

            outputs = peft_talker(
                inputs_embeds=input_embeddings[:, :-1, :],
                attention_mask=attention_mask[:, :-1],
                labels=codec_0_labels[:, 1:],
                output_hidden_states=True,
            )
            talker_loss = getattr(outputs, "loss", None)
            if talker_loss is None or not torch.isfinite(talker_loss):
                raise RuntimeError(
                    f"Qwen3-TTS talker forward returned invalid loss at step {cur_step}"
                )

            loss = talker_loss
            if hasattr(talker_base, "forward_sub_talker_finetune"):
                hs_all = outputs.hidden_states
                if isinstance(hs_all[0], (tuple, list)):
                    hidden_states = hs_all[0][-1]
                else:
                    hidden_states = hs_all[-1]
                talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                talker_codec_ids = codec_ids[codec_mask]
                if talker_hidden_states.shape[0] > 0:
                    _, sub_loss = talker_base.forward_sub_talker_finetune(
                        talker_codec_ids, talker_hidden_states
                    )
                    if sub_loss is not None and torch.isfinite(sub_loss):
                        loss = talker_loss + 0.3 * sub_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite total loss at step {cur_step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            completed_opt_steps += 1
            last_loss = round(float(loss.detach().item()), 5)

            pct = min(95.0, round(15.0 + (cur_step / float(total_steps)) * 80.0, 1))
            if cur_step == 1 or cur_step % 2 == 0 or cur_step == total_steps:
                log_lines.append(
                    f"[qwen3-tts] ep={ep + 1}/{epochs} step={cur_step}/{total_steps} "
                    f"loss={last_loss}"
                )
                _write_status(
                    status_file,
                    {
                        **base_status,
                        "status": "training",
                        "progress": pct,
                        "current_step": cur_step,
                        "total_steps": total_steps,
                        "loss": last_loss,
                        "logs_tail": "\n".join(log_lines[-40:]),
                    },
                )
        _save_resume_checkpoint(ep + 1)

    if completed_opt_steps == 0:
        raise RuntimeError("Qwen3-TTS LoRA training performed 0 optimizer steps")

    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_talker.save_pretrained(str(adapter_dir))
    # Persist reference speaker clip alongside LoRA adapter for zero-drift inference alignment
    shutil.copy2(samples[0]["audio"], adapter_dir / "reference.wav")
    (adapter_dir / "adapter_meta.json").write_text(
        json.dumps(
            {
                "backend": "qwen3-tts",
                "base_model": base_repo,
                "voice_id": voice_id,
                "language": language,
                "reference_text": samples[0]["text"],
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "epochs": epochs,
                "current_step": cur_step,
                "total_steps": total_steps,
                "optimizer_steps": completed_opt_steps,
                "final_loss": last_loss,
                "created_at": _now_iso(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return (cur_step, total_steps, last_loss)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Colab GPU LoRA voice fine-tuning job.")
    p.add_argument("--job-id", required=True)
    p.add_argument("--voice-id", required=True)
    p.add_argument("--backend", choices=("qwen3-tts", "voxcpm2"), required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--language", default="auto")
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--publish-dir", default="")
    p.add_argument("--status-file", required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--auto-transcribe", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    args = parse_args(argv)
    status_file = Path(args.status_file)
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    work_dir = output_dir / "_work"
    adapter_dir = output_dir / "adapter"
    zip_path = output_dir / "adapter.zip"
    log_lines: list[str] = [
        f"[finetune] job={args.job_id} voice={args.voice_id} backend={args.backend}"
    ]
    base_status: dict[str, Any] = {
        "job_id": args.job_id,
        "voice_id": args.voice_id,
        "backend": args.backend,
        "model_id": args.model_id,
        "progress": 2.0,
        "current_step": 0,
        "total_steps": 0,
        "loss": None,
        "adapter_zip_path": None,
        "adapter_size_bytes": 0,
        "error_message": None,
    }
    _write_status(
        status_file,
        {**base_status, "status": "preparing", "logs_tail": "\n".join(log_lines)},
    )
    try:
        job_dir = output_dir.parent
        _pull_job_checkpoints_from_drive(
            job_dir, voice_id=args.voice_id, job_id=args.job_id, log_lines=log_lines
        )
        sr = 48000 if args.backend == "voxcpm2" else 24000
        samples = _prepare_dataset(
            dataset_dir,
            work_dir,
            sample_rate=sr,
            language=args.language,
            auto_transcribe=bool(args.auto_transcribe),
            log_lines=log_lines,
        )
        if args.backend == "voxcpm2":
            final_step, final_total, final_loss = _train_voxcpm2_lora(
                work_dir=work_dir,
                adapter_dir=adapter_dir,
                samples=samples,
                model_id=args.model_id,
                voice_id=args.voice_id,
                language=args.language,
                epochs=max(1, args.epochs),
                learning_rate=args.learning_rate,
                lora_rank=max(4, args.lora_rank),
                lora_alpha=max(4, args.lora_alpha),
                status_file=status_file,
                base_status=base_status,
                log_lines=log_lines,
                job_dir=job_dir,
                job_id=args.job_id,
            )
        else:
            final_step, final_total, final_loss = _train_qwen3_tts_lora(
                work_dir=work_dir,
                adapter_dir=adapter_dir,
                samples=samples,
                model_id=args.model_id,
                voice_id=args.voice_id,
                language=args.language,
                epochs=max(1, args.epochs),
                learning_rate=args.learning_rate,
                lora_rank=max(4, args.lora_rank),
                lora_alpha=max(4, args.lora_alpha),
                status_file=status_file,
                base_status=base_status,
                log_lines=log_lines,
                job_dir=job_dir,
                job_id=args.job_id,
            )
        size_bytes, digest = _package_adapter(adapter_dir, zip_path)
        pub_path = Path(args.publish_dir) if str(args.publish_dir or "").strip() else None
        if pub_path is not None:
            _publish_adapter_dir(adapter_dir, pub_path, digest)
        log_lines.append(f"[finetune] packaged adapter ({size_bytes} bytes) -> {zip_path}")
        _write_status(
            status_file,
            {
                **base_status,
                "status": "succeeded",
                "progress": 100.0,
                "current_step": final_step,
                "total_steps": final_total,
                "loss": final_loss,
                "adapter_zip_path": str(zip_path),
                "adapter_size_bytes": size_bytes,
                "adapter_sha256": digest,
                "logs_tail": "\n".join(log_lines[-40:]),
            },
        )
        _sync_job_progress_to_drive(
            job_dir, voice_id=args.voice_id, job_id=args.job_id, publish_dir=pub_path
        )
        return 0
    except InterruptedError as exc:
        log_lines.append(f"[finetune] canceled: {exc}")
        _write_status(
            status_file,
            {
                **base_status,
                "status": "canceled",
                "error_message": str(exc),
                "logs_tail": "\n".join(log_lines[-40:]),
            },
        )
        _sync_job_progress_to_drive(
            output_dir.parent, voice_id=args.voice_id, job_id=args.job_id
        )
        return 130
    except Exception as exc:
        log_lines.append(f"[finetune] failed: {exc}")
        _write_status(
            status_file,
            {
                **base_status,
                "status": "failed",
                "error_message": str(exc),
                "logs_tail": "\n".join(log_lines[-40:]),
            },
        )
        _sync_job_progress_to_drive(
            output_dir.parent, voice_id=args.voice_id, job_id=args.job_id
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
