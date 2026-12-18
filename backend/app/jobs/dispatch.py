"""Shared inference dispatch helper reused by JobQueue, Gateway, Voice Studio, and Workflows."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from app.adapters.comfy_client import ComfyClient
from app.adapters.llm_client import LlmClient
from app.adapters.mock_inference import MockInference
from app.adapters.tts_client import TtsClient
from app.catalog.registry import get_model_spec, list_custom_models
from app.db.database import Database
from app.errors import AppError
from app.jobs.media_io import resolve_contained_path, validate_slug_id
from app.schemas import JobKind, RuntimeDTO

_MAX_ADAPTER_ZIP_BYTES = 256 * 1024 * 1024


def _parse_audio_format(params: dict[str, Any]) -> Literal["wav", "mp3"]:
    return "mp3" if str(params.get("response_format", "wav")).lower() == "mp3" else "wav"


def _opt_float(params: dict[str, Any], key: str) -> float | None:
    raw = params.get(key)
    if raw is None or raw == "":
        return None
    return float(raw)


def _opt_int(params: dict[str, Any], key: str) -> int | None:
    raw = params.get(key)
    if raw is None or raw == "":
        return None
    return int(raw)


def _opt_str(params: dict[str, Any], key: str) -> str | None:
    raw = params.get(key)
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _parse_tts_extras(params: dict[str, Any]) -> dict[str, Any]:
    raw_py = params.get("pinyin_overrides")
    pinyin = (
        {str(k): str(v) for k, v in raw_py.items()}
        if isinstance(raw_py, dict) and raw_py
        else None
    )
    xvec_raw = params.get("x_vector_only")
    xvec = bool(xvec_raw) if xvec_raw is not None else None
    return {
        "speed": float(params["speed"]) if params.get("speed") is not None else 1.0,
        "language": _opt_str(params, "language"),
        "instruct": _opt_str(params, "instruct"),
        "emotion": _opt_str(params, "emotion"),
        "pinyin_overrides": pinyin,
        "reference_text": _opt_str(params, "reference_text"),
        "voice_description": _opt_str(params, "voice_description"),
        "cfg_value": _opt_float(params, "cfg_value"),
        "inference_timesteps": _opt_int(params, "inference_timesteps"),
        "x_vector_only": xvec,
        "lora_voice_id": _opt_str(params, "lora_voice_id"),
        "lora_scale": _opt_float(params, "lora_scale"),
        "pause_ms": _opt_int(params, "pause_ms"),
        "adapter_zip_path": _opt_str(params, "_adapter_zip_path"),
    }


async def dispatch_inference(
    *,
    driver_mode: str,
    db: Database,
    kind: JobKind,
    model_id: str,
    runtime: RuntimeDTO,
    prompt: str,
    params: dict[str, Any],
    input_image: tuple[bytes, str, str] | None = None,
    reference_audio: tuple[bytes, str, str] | None = None,
    mock_prompt_override: str | None = None,
    comfy_transport: httpx.AsyncBaseTransport | None = None,
    tts_transport: httpx.AsyncBaseTransport | None = None,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[float], Awaitable[None]] | None = None,
    adapter_root: Path | None = None,
) -> tuple[bytes, str, str]:
    """Execute image, video, or audio inference against mock or live ComfyUI/TTS runtime."""
    if driver_mode == "mock":
        mock = MockInference()
        eff_prompt = mock_prompt_override if mock_prompt_override is not None else prompt
        if kind == "video":
            return await mock.generate_video(
                model_id=model_id,
                prompt=eff_prompt,
                duration_sec=int(params.get("duration_sec", 5)),
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        if kind == "image":
            if on_progress is not None:
                await on_progress(75.0)
            return await mock.generate_image(
                model_id=model_id,
                prompt=eff_prompt,
                size=str(params.get("size", "1024x1024")),
                input_image_bytes=input_image[0] if input_image is not None else None,
            )
        if on_progress is not None:
            await on_progress(75.0)
        fmt = _parse_audio_format(params)
        vdesc = _opt_str(params, "voice_description")
        if reference_audio is not None:
            return await mock.clone_voice(
                model_id=model_id,
                text=eff_prompt,
                reference_audio=reference_audio[0],
                response_format=fmt,
            )
        if vdesc and params.get("mode") == "design":
            return await mock.design_voice(
                model_id=model_id,
                text=eff_prompt,
                voice_description=vdesc,
                response_format=fmt,
            )
        return await mock.synthesize_speech(
            model_id=model_id,
            text=eff_prompt,
            voice=str(params.get("voice", "default")),
            response_format=fmt,
        )

    if kind in ("image", "video"):
        if runtime.comfy_local_port is None:
            raise AppError(
                502, "runtime_port_missing", "Runtime ComfyUI port is not assigned",
                error_type="server_error",
            )
        spec = (await list_custom_models(db)).get(model_id) or get_model_spec(model_id)
        comfy = ComfyClient(port=runtime.comfy_local_port, transport=comfy_transport)
        try:
            return await comfy.generate(
                model_id=model_id,
                kind=kind,
                prompt=prompt,
                params=params,
                input_image=input_image,
                template_name=spec.comfy_workflow_template if spec else None,
                custom_workflow=spec.comfy_workflow_json if spec else None,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        finally:
            await comfy.aclose()

    if runtime.tts_local_port is None:
        raise AppError(
            502, "runtime_port_missing", "Runtime TTS port is not assigned",
            error_type="server_error",
        )
    tts = TtsClient(port=runtime.tts_local_port, transport=tts_transport)
    fmt = _parse_audio_format(params)
    ext = _parse_tts_extras(params)
    try:
        if ext["lora_voice_id"] and ext["adapter_zip_path"]:
            safe_vid = validate_slug_id(ext["lora_voice_id"], "lora_voice_id")
            raw_ap = Path(ext["adapter_zip_path"])
            if raw_ap.name != f"{safe_vid}.zip" or raw_ap.suffix.lower() != ".zip":
                raise AppError(
                    400,
                    "invalid_adapter_path",
                    "Invalid LoRA adapter archive path",
                )
            def _read_adapter_safe(path: Path, root: Path | None) -> bytes | None:
                if root is not None:
                    contained = resolve_contained_path(root, path.name, label="voice_adapter")
                    if path.resolve() != contained.resolve():
                        raise AppError(
                            400,
                            "invalid_adapter_path",
                            "LoRA adapter path escapes configured voice adapter directory",
                        )
                    path = contained
                if path.is_symlink() or not path.is_file():
                    return None
                size = path.stat().st_size
                if size <= 0 or size > _MAX_ADAPTER_ZIP_BYTES:
                    raise AppError(
                        413,
                        "adapter_too_large",
                        "LoRA adapter archive exceeds allowed size limit",
                    )
                return path.read_bytes()

            zip_bytes = await asyncio.to_thread(_read_adapter_safe, raw_ap, adapter_root)
            if zip_bytes is not None:
                await tts.ensure_adapter_uploaded(safe_vid, zip_bytes)

        if reference_audio is not None:
            ref_b, ref_fn, ref_mime = reference_audio
            return await tts.clone_voice(
                model=model_id,
                text=prompt,
                reference_audio=ref_b,
                reference_filename=ref_fn,
                reference_mime=ref_mime,
                reference_text=ext["reference_text"],
                language=ext["language"],
                response_format=fmt,
                speed=ext["speed"],
                instruct=ext["instruct"],
                emotion=ext["emotion"],
                pinyin_overrides=ext["pinyin_overrides"],
                cfg_value=ext["cfg_value"],
                inference_timesteps=ext["inference_timesteps"],
                x_vector_only=ext["x_vector_only"],
                lora_voice_id=ext["lora_voice_id"],
                pause_ms=ext["pause_ms"],
            )
        if ext["voice_description"] and (
            params.get("mode") == "design" or not params.get("voice")
        ):
            return await tts.design_voice(
                model=model_id,
                text=prompt,
                voice_description=ext["voice_description"],
                language=ext["language"],
                response_format=fmt,
                speed=ext["speed"],
                cfg_value=ext["cfg_value"],
                inference_timesteps=ext["inference_timesteps"],
                pause_ms=ext["pause_ms"],
            )
        return await tts.synthesize_speech(
            model=model_id,
            text=prompt,
            voice=str(params.get("voice", "default")),
            language=ext["language"],
            response_format=fmt,
            speed=ext["speed"],
            instruct=ext["instruct"],
            emotion=ext["emotion"],
            pinyin_overrides=ext["pinyin_overrides"],
            cfg_value=ext["cfg_value"],
            inference_timesteps=ext["inference_timesteps"],
            lora_voice_id=ext["lora_voice_id"],
            lora_scale=ext["lora_scale"],
            pause_ms=ext["pause_ms"],
        )
    finally:
        await tts.aclose()


async def dispatch_chat_completion(
    *,
    driver_mode: str,
    model_id: str,
    runtime: RuntimeDTO,
    payload: dict[str, Any],
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Execute non-streaming OpenAI chat completion against mock or live LLM runtime."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Chat completion canceled")
    if driver_mode == "mock":
        mock = MockInference()
        return await mock.chat_completion(
            model_id=model_id,
            messages=list(payload.get("messages") or []),
            tools=payload.get("tools"),
            tool_choice=payload.get("tool_choice"),
            response_format=payload.get("response_format"),
            max_tokens=payload.get("max_completion_tokens") or payload.get("max_tokens"),
            temperature=payload.get("temperature"),
        )
    if runtime.llm_local_port is None:
        raise AppError(
            502,
            "runtime_port_missing",
            "Runtime LLM port is not assigned",
            error_type="server_error",
        )
    llm = LlmClient(port=runtime.llm_local_port, transport=llm_transport)
    try:
        return await llm.chat_completion(
            payload={**payload, "model": model_id, "stream": False},
            cancel_event=cancel_event,
        )
    finally:
        await llm.aclose()


async def dispatch_chat_completion_stream(
    *,
    driver_mode: str,
    model_id: str,
    runtime: RuntimeDTO,
    payload: dict[str, Any],
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cancel_event: asyncio.Event | None = None,
) -> AsyncGenerator[str, None]:
    """Stream OpenAI SSE chat completion chunks against mock or live LLM runtime."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Chat completion stream canceled")
    if driver_mode == "mock":
        mock = MockInference()
        async for chunk in mock.stream_chat_completion(
            model_id=model_id,
            messages=list(payload.get("messages") or []),
            tools=payload.get("tools"),
            tool_choice=payload.get("tool_choice"),
            response_format=payload.get("response_format"),
            max_tokens=payload.get("max_completion_tokens") or payload.get("max_tokens"),
            temperature=payload.get("temperature"),
            cancel_event=cancel_event,
        ):
            yield chunk
        return
    if runtime.llm_local_port is None:
        raise AppError(
            502,
            "runtime_port_missing",
            "Runtime LLM port is not assigned",
            error_type="server_error",
        )
    llm = LlmClient(port=runtime.llm_local_port, transport=llm_transport)
    try:
        async with contextlib.aclosing(
            llm.stream_chat_completion(
                payload={**payload, "model": model_id, "stream": True},
                cancel_event=cancel_event,
            )
        ) as stream:
            async for chunk in stream:
                yield chunk
    finally:
        await llm.aclose()
