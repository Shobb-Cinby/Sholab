"""Zero-CU deterministic synthetic media generators for mock inference mode."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import struct
import time
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def generate_mock_png(prompt: str = "", width: int = 64, height: int = 64) -> bytes:
    """Generate a valid deterministic RGB PNG image seeded from prompt."""
    br, bg, bb = hashlib.sha256(prompt.encode("utf-8")).digest()[:3]
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend((
                (br + x * 3 + y) & 0xFF, (bg + x + y * 3) & 0xFF, (bb + (x ^ y) * 2) & 0xFF,
            ))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(
        b"IDAT", zlib.compress(bytes(rows), level=6)
    ) + _png_chunk(b"IEND", b"")


def generate_mock_mp4(prompt: str = "", duration_sec: int = 5) -> bytes:
    """Generate a valid minimal ISO BMFF MP4 container seeded from prompt."""
    ftyp = _mp4_box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2mp42")
    matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    mvhd = (
        struct.pack(">4I", 0, 0, 0, 1000) + struct.pack(">I", max(1, duration_sec) * 1000)
        + struct.pack(">I", 0x00010000) + struct.pack(">H", 0x0100) + (b"\x00" * 10)
        + matrix + (b"\x00" * 24) + struct.pack(">I", 1)
    )
    seed = hashlib.sha256(prompt.encode("utf-8")).digest()
    return ftyp + _mp4_box(b"moov", _mp4_box(b"mvhd", mvhd)) + _mp4_box(b"mdat", (seed * 8)[:256])


def generate_mock_wav(text: str = "", duration_ms: int = 200, sample_rate: int = 16000) -> bytes:
    """Generate a valid RIFF/WAVE 16-bit mono PCM sine wave seeded from text."""
    freq = 220.0 + float(hashlib.sha256(text.encode("utf-8")).digest()[0] % 220)
    pcm = b"".join(
        struct.pack("<h", int(16000.0 * math.sin(2.0 * math.pi * freq * i / sample_rate)))
        for i in range(max(1, (sample_rate * duration_ms) // 1000))
    )
    dsz = len(pcm)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + dsz, b"WAVE", b"fmt ",
        16, 1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", dsz,
    )
    return hdr + pcm


def generate_mock_mp3(text: str = "") -> bytes:
    """Generate valid ID3 + MPEG-1 Layer 3 frame bytes seeded from text."""
    return b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00" + (
        hashlib.sha256(text.encode("utf-8")).digest() * 13
    )[:413]


class MockInference:
    """Zero-CU deterministic mock inference adapter."""

    async def generate_image(
        self, *, model_id: str, prompt: str, size: str = "1024x1024",
        input_image_bytes: bytes | None = None,
    ) -> tuple[bytes, str, str]:
        """Generate deterministic mock PNG bytes."""
        del model_id, size, input_image_bytes
        return generate_mock_png(prompt=prompt), "image/png", "generated.png"

    async def generate_video(
        self, *, model_id: str, prompt: str, duration_sec: int = 5,
        cancel_event: asyncio.Event | None = None,
        on_progress: Callable[[float], Awaitable[None]] | None = None,
    ) -> tuple[bytes, str, str]:
        """Generate deterministic mock MP4 bytes with cancellation and progress support."""
        del model_id
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock video generation canceled")
        await asyncio.sleep(0.02)
        if on_progress is not None:
            await on_progress(75.0)
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock video generation canceled")
        mp4 = generate_mock_mp4(prompt=prompt, duration_sec=duration_sec)
        return mp4, "video/mp4", "generated.mp4"

    async def synthesize_speech(
        self, *, model_id: str, text: str, voice: str = "default",
        response_format: Literal["wav", "mp3"] = "wav",
    ) -> tuple[bytes, str, str]:
        """Generate deterministic mock WAV or MP3 speech bytes."""
        del model_id, voice
        return (
            (generate_mock_mp3(text=text), "audio/mpeg", "speech.mp3")
            if response_format == "mp3"
            else (generate_mock_wav(text=text), "audio/wav", "speech.wav")
        )

    async def clone_voice(
        self, *, model_id: str, text: str, reference_audio: bytes,
        response_format: Literal["wav", "mp3"] = "wav",
    ) -> tuple[bytes, str, str]:
        """Generate deterministic mock WAV or MP3 cloned voice bytes."""
        del model_id, reference_audio
        return (
            (generate_mock_mp3(text=text), "audio/mpeg", "cloned.mp3")
            if response_format == "mp3"
            else (generate_mock_wav(text=text), "audio/wav", "cloned.wav")
        )

    async def design_voice(
        self, *, model_id: str, text: str, voice_description: str,
        response_format: Literal["wav", "mp3"] = "wav",
    ) -> tuple[bytes, str, str]:
        """Generate deterministic mock WAV or MP3 designed voice bytes."""
        seed = f"{model_id}:{voice_description}:{text}"
        return (
            (generate_mock_mp3(text=seed), "audio/mpeg", "designed.mp3")
            if response_format == "mp3"
            else (generate_mock_wav(text=seed), "audio/wav", "designed.wav")
        )

    @staticmethod
    def _summarize_messages(messages: list[dict[str, Any]]) -> tuple[str, int]:
        image_count = 0
        last_user_text = ""
        last_any_text = ""
        for msg in messages:
            role = str(msg.get("role", "")).lower()
            content = msg.get("content")
            msg_text = ""
            if isinstance(content, str):
                msg_text = content.strip()
            elif isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "").lower()
                    if ptype == "image_url" or "image_url" in part or ptype in (
                        "image", "input_image"
                    ):
                        image_count += 1
                    elif isinstance(part.get("text"), str) and str(part["text"]).strip():
                        parts.append(str(part["text"]).strip())
                msg_text = " ".join(parts)
            if msg_text:
                last_any_text = msg_text
                if role == "user":
                    last_user_text = msg_text
        return (last_user_text or last_any_text or "hello"), image_count

    @staticmethod
    def _select_mock_tool(
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        prompt: str,
    ) -> tuple[str, str] | None:
        if not tools or tool_choice == "none":
            return None
        chosen: dict[str, Any] | None = None
        if isinstance(tool_choice, dict):
            fn_spec = tool_choice.get("function")
            req_name = fn_spec.get("name") if isinstance(fn_spec, dict) else None
            if isinstance(req_name, str) and req_name:
                for tool in tools:
                    fn = tool.get("function")
                    if isinstance(fn, dict) and fn.get("name") == req_name:
                        chosen = fn
                        break
                if chosen is None:
                    chosen = {"name": req_name, "parameters": {}}
        if chosen is None:
            for tool in tools:
                if isinstance(fn := tool.get("function"), dict) and isinstance(
                    fn.get("name"), str
                ):
                    chosen = fn
                    break
        if chosen is None:
            return None
        name = str(chosen["name"])
        params = chosen.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        args: dict[str, Any] = {}
        if isinstance(props, dict):
            for prop_name, prop_schema in props.items():
                ptype = (
                    str(prop_schema.get("type", "string")).lower()
                    if isinstance(prop_schema, dict)
                    else "string"
                )
                if ptype in ("integer", "number"):
                    args[str(prop_name)] = 1
                elif ptype == "boolean":
                    args[str(prop_name)] = True
                elif ptype == "array":
                    args[str(prop_name)] = []
                elif ptype == "object":
                    args[str(prop_name)] = {}
                else:
                    args[str(prop_name)] = prompt[:64] or "mock"
        else:
            args["query"] = prompt[:64] or "mock"
        return name, json.dumps(args, ensure_ascii=False)

    async def chat_completion(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Generate a deterministic OpenAI-compatible mock chat completion response."""
        del max_tokens, temperature
        prompt_text, image_count = self._summarize_messages(messages)
        digest = hashlib.sha256(
            f"{model_id}|{prompt_text}|{image_count}".encode()
        ).hexdigest()
        completion_id = f"chatcmpl-{digest[:24]}"
        created = int(time.time())
        prompt_tokens = max(1, len(prompt_text.split()) + image_count * 64)

        selected_tool = self._select_mock_tool(tools, tool_choice, prompt_text)
        if selected_tool is not None:
            tool_name, tool_args = selected_tool
            completion_tokens = max(4, len(tool_args.split()) + 4)
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{digest[:16]}",
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": tool_args,
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        excerpt = prompt_text[:200]
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            reply = json.dumps(
                {"model": model_id, "reply": excerpt, "images": image_count},
                ensure_ascii=False,
            )
        elif image_count > 0:
            reply = (
                f"[mock:{model_id}] Received {image_count} inline image(s). "
                f"Response to: {excerpt}"
            )
        else:
            reply = f"[mock:{model_id}] {excerpt}"

        completion_tokens = max(1, len(reply.split()))
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def stream_chat_completion(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Stream deterministic OpenAI-compatible SSE chunks ending with data: [DONE]."""
        result = await self.chat_completion(
            model_id=model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        cid = str(result["id"])
        created = int(result["created"])
        choice = result["choices"][0]
        message = choice["message"]
        finish_reason = str(choice.get("finish_reason") or "stop")

        def _sse(delta: dict[str, Any], fin: str | None = None) -> str:
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
            }
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock LLM stream canceled")

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            indexed = [{"index": idx, **tc} for idx, tc in enumerate(tool_calls)]
            yield _sse({"role": "assistant", "tool_calls": indexed})
            await asyncio.sleep(0)
            yield _sse({}, finish_reason)
            yield "data: [DONE]\n\n"
            return

        yield _sse({"role": "assistant", "content": ""})
        content = str(message.get("content") or "")
        tokens = content.split(" ")
        for idx, tok in enumerate(tokens):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Mock LLM stream canceled")
            piece = tok if idx == 0 else f" {tok}"
            yield _sse({"content": piece})
            await asyncio.sleep(0)
        yield _sse({}, finish_reason)
        yield "data: [DONE]\n\n"
