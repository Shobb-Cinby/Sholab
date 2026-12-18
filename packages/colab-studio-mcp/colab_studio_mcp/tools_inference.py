"""Inference & workflow MCP tools (safe for scoped API keys and external agents)."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import time
import urllib.parse
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colab_studio_mcp.client import StudioApiClient, StudioClientError

ToolHandler = Callable[[StudioApiClient, dict[str, Any]], Awaitable[dict[str, Any]]]

_MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024
_ALLOWED_AUDIO_FORMATS = frozenset({"wav", "mp3"})
_ALLOWED_AUDIO_EXTS = frozenset({".wav", ".mp3"})
_ALLOWED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_ALLOWED_ARTIFACT_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".mp4",
        ".webm",
        ".mov",
        ".mkv",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a",
        ".json",
        ".txt",
        ".srt",
        ".vtt",
        ".bin",
    }
)


def _validate_single_segment_id(raw_id: str, *, field_name: str = "id") -> str:
    clean = raw_id.strip()
    if not clean:
        raise StudioClientError(400, "invalid_argument", f"'{field_name}' is required")
    if "/" in clean or "\\" in clean or ".." in clean:
        raise StudioClientError(
            400,
            "invalid_argument",
            f"Invalid {field_name}: path separators and '..' are forbidden",
        )
    return clean


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Typed MCP tool definition."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    read_only: bool = False


def _v1_path(suffix: str, runtime_id: str | None = None) -> str:
    clean_suffix = suffix if suffix.startswith("/") else f"/{suffix}"
    if runtime_id and runtime_id.strip():
        rid = urllib.parse.quote(runtime_id.strip(), safe="")
        return f"/instances/{rid}/v1{clean_suffix}"
    return f"/v1{clean_suffix}"


def _read_local_file(
    raw_path: str, *, default_mime: str, max_bytes: int | None = None
) -> tuple[str, bytes, str]:
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise StudioClientError(400, "file_not_found", f"File not found: {path}")
    if max_bytes is not None:
        size = path.stat().st_size
        if size > max_bytes:
            raise StudioClientError(
                400,
                "file_too_large",
                f"File exceeds {max_bytes // (1024 * 1024)}MB limit ({size} bytes): {path.name}",
            )
    data = path.read_bytes()
    if max_bytes is not None and len(data) > max_bytes:
        raise StudioClientError(
            400,
            "file_too_large",
            f"File exceeds {max_bytes // (1024 * 1024)}MB limit ({len(data)} bytes): {path.name}",
        )
    mime = mimetypes.guess_type(str(path))[0] or default_mime
    return path.name, data, mime


def _encode_local_image_data_url(image_path: str) -> str:
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise StudioClientError(400, "file_not_found", f"Image file not found: {path}")
    size = path.stat().st_size
    if size > _MAX_LOCAL_IMAGE_BYTES:
        raise StudioClientError(
            400,
            "file_too_large",
            f"Image file exceeds 20MB limit ({size} bytes): {path.name}",
        )
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > _MAX_LOCAL_IMAGE_BYTES:
        raise StudioClientError(
            400,
            "file_too_large",
            f"Image file exceeds 20MB limit ({len(raw_bytes)} bytes): {path.name}",
        )
    mime, _ = mimetypes.guess_type(str(path))
    if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        ext = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(ext, "image/png")
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


async def _list_models(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    data = await client.request_json("GET", _v1_path("/models", runtime_id), scope="v1")
    return data if isinstance(data, dict) else {"data": data}


async def _chat(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    model = str(args.get("model") or "").strip()
    if not model:
        raise StudioClientError(400, "invalid_argument", "'model' is required")
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    raw_messages = args.get("messages")
    messages: list[dict[str, Any]] = []
    if isinstance(args.get("system_prompt"), str) and args["system_prompt"].strip():
        messages.append({"role": "system", "content": args["system_prompt"].strip()})
    if isinstance(raw_messages, list) and raw_messages:
        messages.extend(dict(m) for m in raw_messages if isinstance(m, dict))
    elif isinstance(args.get("prompt"), str) and args["prompt"].strip():
        messages.append({"role": "user", "content": args["prompt"].strip()})
    if not messages:
        raise StudioClientError(
            400, "invalid_argument", "Either 'messages' or 'prompt' must be provided"
        )

    image_path = str(args.get("image_path") or "").strip()
    if image_path:
        data_url = await asyncio.to_thread(_encode_local_image_data_url, image_path)
        for idx in range(len(messages) - 1, -1, -1):
            if str(messages[idx].get("role") or "") == "user":
                cur_content = messages[idx].get("content")
                if isinstance(cur_content, list):
                    cur_content.append({"type": "image_url", "image_url": {"url": data_url}})
                else:
                    messages[idx]["content"] = [
                        {"type": "text", "text": str(cur_content or "")},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ]
                break

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    for key in (
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "seed",
        "response_format",
        "tools",
        "tool_choice",
    ):
        if args.get(key) is not None:
            payload[key] = args[key]

    res = await client.request_json(
        "POST", _v1_path("/chat/completions", runtime_id), scope="v1", json_body=payload
    )
    if not isinstance(res, dict):
        return {"raw": res}
    choices = res.get("choices")
    first_msg = choices[0].get("message", {}) if isinstance(choices, list) and choices else {}
    finish = (
        choices[0].get("finish_reason")
        if isinstance(choices, list) and choices
        else None
    )
    return {
        "model": res.get("model", model),
        "content": first_msg.get("content"),
        "tool_calls": first_msg.get("tool_calls"),
        "finish_reason": finish,
        "usage": res.get("usage"),
    }


async def _generate_image(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    model = str(args.get("model") or "").strip()
    prompt = str(args.get("prompt") or "").strip()
    if not model or not prompt:
        raise StudioClientError(400, "invalid_argument", "'model' and 'prompt' are required")
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "response_format": str(args.get("response_format") or "url"),
    }
    for key in (
        "negative_prompt",
        "size",
        "steps",
        "cfg",
        "seed",
        "n",
        "custom_workflow_json",
    ):
        if args.get(key) is not None:
            payload[key] = args[key]
    res = await client.request_json(
        "POST", _v1_path("/images/generations", runtime_id), scope="v1", json_body=payload
    )
    if not isinstance(res, dict):
        return {"raw": res}
    save_to = str(args.get("save_to") or "").strip() or None
    if save_to and isinstance(data_list := res.get("data"), list) and data_list:
        first = data_list[0]
        if isinstance(first, dict):
            if isinstance(b64_val := first.get("b64_json"), str):
                target = client.resolve_output_path(
                    save_to,
                    f"image_{uuid.uuid4().hex[:8]}.png",
                    allowed_extensions=_ALLOWED_IMAGE_EXTS,
                )
                await asyncio.to_thread(target.write_bytes, base64.b64decode(b64_val))
                res["saved_path"] = str(target)
            elif (
                isinstance(url_val := first.get("url"), str)
                and url_val.startswith("/v1/artifacts/")
            ):
                art_id = _validate_single_segment_id(
                    url_val.removeprefix("/v1/artifacts/"), field_name="artifact_id"
                )
                encoded_art = urllib.parse.quote(art_id, safe="")
                art_resp = await client.request_raw(
                    "GET", f"/v1/artifacts/{encoded_art}", scope="v1"
                )
                target = client.resolve_output_path(
                    save_to,
                    f"image_{uuid.uuid4().hex[:8]}.png",
                    allowed_extensions=_ALLOWED_IMAGE_EXTS,
                )
                await asyncio.to_thread(target.write_bytes, art_resp.content)
                res["saved_path"] = str(target)
    return res


async def _edit_image(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    model = str(args.get("model") or "").strip()
    prompt = str(args.get("prompt") or "").strip()
    raw_path = str(args.get("image_path") or "").strip()
    if not model or not prompt or not raw_path:
        raise StudioClientError(
            400, "invalid_argument", "'model', 'prompt', and 'image_path' are required"
        )
    fname, content, mime = await asyncio.to_thread(
        _read_local_file,
        raw_path,
        default_mime="image/png",
        max_bytes=_MAX_LOCAL_IMAGE_BYTES,
    )
    form_data = {
        "model": model,
        "prompt": prompt,
        "size": str(args.get("size") or "1024x1024"),
        "response_format": str(args.get("response_format") or "url"),
    }
    files = {"image": (fname, content, mime)}
    res = await client.request_json(
        "POST", "/v1/images/edits", scope="v1", data=form_data, files=files
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _generate_video(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    model = str(args.get("model") or "").strip()
    prompt = str(args.get("prompt") or "").strip()
    if not model or not prompt:
        raise StudioClientError(400, "invalid_argument", "'model' and 'prompt' are required")
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    payload: dict[str, Any] = {"model": model, "prompt": prompt}
    for key in ("duration_sec", "fps", "size", "seed", "custom_workflow_json"):
        if args.get(key) is not None:
            payload[key] = args[key]
    res = await client.request_json(
        "POST", _v1_path("/videos/generations", runtime_id), scope="v1", json_body=payload
    )
    if not isinstance(res, dict):
        return {"raw": res}
    wait = bool(args.get("wait", False))
    task_id = str(res.get("id") or res.get("task_id") or "").strip()
    if wait and task_id:
        safe_tid = urllib.parse.quote(
            _validate_single_segment_id(task_id, field_name="task_id"), safe=""
        )
        timeout_sec = float(args.get("timeout_sec") or 600.0)
        deadline = time.monotonic() + max(10.0, timeout_sec)
        while time.monotonic() < deadline:
            status_obj = await client.request_json("GET", f"/v1/videos/{safe_tid}", scope="v1")
            if isinstance(status_obj, dict):
                res = status_obj
                st = str(status_obj.get("status") or "").lower()
                if st in {"succeeded", "completed", "failed", "canceled"}:
                    break
            await asyncio.sleep(2.5)
    return res


async def _list_voices(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    params = {"model": str(args["model"]).strip()} if args.get("model") else None
    res = await client.request_json(
        "GET", _v1_path("/audio/voices", runtime_id), scope="v1", params=params
    )
    return res if isinstance(res, dict) else {"voices": res}


async def _synthesize_speech(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    text = str(args.get("text") or args.get("input") or "").strip()
    if not text:
        raise StudioClientError(400, "invalid_argument", "'text' is required")
    model = str(args.get("model") or "qwen3-tts").strip()
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    fmt = str(args.get("response_format") or "wav").strip().lower()
    if fmt not in _ALLOWED_AUDIO_FORMATS:
        raise StudioClientError(
            400,
            "invalid_argument",
            f"Unsupported audio response_format '{fmt}'; must be one of: wav, mp3",
        )
    payload: dict[str, Any] = {
        "model": model,
        "input": text,
        "voice": str(args.get("voice") or "Vivian"),
        "response_format": fmt,
    }
    for key in ("language", "speed", "instruct", "emotion", "pinyin_overrides"):
        if args.get(key) is not None:
            payload[key] = args[key]
    resp = await client.request_raw(
        "POST", _v1_path("/audio/speech", runtime_id), scope="v1", json_body=payload
    )
    target = client.resolve_output_path(
        str(args.get("save_to") or "").strip() or None,
        f"speech_{uuid.uuid4().hex[:8]}.{fmt}",
        allowed_extensions=_ALLOWED_AUDIO_EXTS,
    )
    await asyncio.to_thread(target.write_bytes, resp.content)
    return {
        "status": "ok",
        "model": model,
        "saved_path": str(target),
        "bytes": len(resp.content),
        "content_type": resp.headers.get("content-type", ""),
        "job_id": resp.headers.get("x-job-id"),
    }


async def _clone_voice(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    text = str(args.get("text") or args.get("input") or "").strip()
    raw_ref = str(args.get("reference_audio_path") or "").strip()
    if not text or not raw_ref:
        raise StudioClientError(
            400,
            "invalid_argument",
            "'text' and 'reference_audio_path' are required",
        )
    fname, content, mime = await asyncio.to_thread(
        _read_local_file, raw_ref, default_mime="audio/wav"
    )
    model = str(args.get("model") or "qwen3-tts").strip()
    runtime_id = str(args.get("runtime_id") or "").strip() or None
    fmt = str(args.get("response_format") or "wav").strip().lower()
    if fmt not in _ALLOWED_AUDIO_FORMATS:
        raise StudioClientError(
            400,
            "invalid_argument",
            f"Unsupported audio response_format '{fmt}'; must be one of: wav, mp3",
        )
    form: dict[str, Any] = {
        "input": text,
        "model": model,
        "response_format": fmt,
        "speed": str(args.get("speed") if args.get("speed") is not None else 1.0),
    }
    for key in ("language", "reference_text", "instruct", "emotion"):
        if args.get(key) is not None:
            form[key] = str(args[key])
    files = {"reference_audio": (fname, content, mime)}
    resp = await client.request_raw(
        "POST", _v1_path("/audio/clone", runtime_id), scope="v1", data=form, files=files
    )
    target = client.resolve_output_path(
        str(args.get("save_to") or "").strip() or None,
        f"clone_{uuid.uuid4().hex[:8]}.{fmt}",
        allowed_extensions=_ALLOWED_AUDIO_EXTS,
    )
    await asyncio.to_thread(target.write_bytes, resp.content)
    return {
        "status": "ok",
        "model": model,
        "saved_path": str(target),
        "bytes": len(resp.content),
        "job_id": resp.headers.get("x-job-id"),
    }


async def _list_workflows(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if args.get("category"):
        params["category"] = str(args["category"]).strip()
    if args.get("search"):
        params["search"] = str(args["search"]).strip()
    res = await client.request_json("GET", "/v1/workflows", scope="v1", params=params or None)
    return res if isinstance(res, dict) else {"items": res}


async def _upload_workflow_asset(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("file_path") or "").strip()
    if not raw_path:
        raise StudioClientError(400, "invalid_argument", "'file_path' is required")
    fname, content, mime = await asyncio.to_thread(
        _read_local_file, raw_path, default_mime="application/octet-stream"
    )
    data = {"title": str(args["title"]).strip()} if args.get("title") else None
    files = {"file": (fname, content, mime)}
    res = await client.request_json(
        "POST", "/v1/workflows/assets/upload", scope="v1", data=data, files=files
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _run_workflow(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    wf_id = str(args.get("workflow_id") or "").strip()
    if not wf_id:
        raise StudioClientError(400, "invalid_argument", "'workflow_id' is required")
    inputs = args.get("inputs") if isinstance(args.get("inputs"), dict) else {}
    res = await client.request_json(
        "POST",
        f"/v1/workflows/{urllib.parse.quote(wf_id, safe='')}/run",
        scope="v1",
        json_body={"inputs": inputs},
    )
    if not isinstance(res, dict):
        return {"raw": res}
    wait = bool(args.get("wait", True))
    run_id = str(res.get("id") or "").strip()
    if wait and run_id:
        timeout_sec = float(args.get("timeout_sec") or 600.0)
        deadline = time.monotonic() + max(10.0, timeout_sec)
        while time.monotonic() < deadline:
            cur = await client.request_json(
                "GET", f"/v1/workflows/runs/{urllib.parse.quote(run_id, safe='')}", scope="v1"
            )
            if isinstance(cur, dict):
                res = cur
                st = str(cur.get("status") or "").lower()
                if st in {"succeeded", "failed", "canceled"}:
                    break
            await asyncio.sleep(2.0)
    return res


async def _get_run_or_job(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    kind = str(args.get("kind") or "workflow_run").strip().lower()
    item_id = _validate_single_segment_id(str(args.get("id") or ""), field_name="id")
    encoded = urllib.parse.quote(item_id, safe="")
    if kind == "workflow_run":
        path = f"/v1/workflows/runs/{encoded}"
    elif kind == "video":
        path = f"/v1/videos/{encoded}"
    elif kind == "job":
        path = f"/v1/jobs/{encoded}"
    elif kind == "artifact":
        resp = await client.request_raw("GET", f"/v1/artifacts/{encoded}", scope="v1")
        cand_name = Path(item_id).name
        if not cand_name or Path(cand_name).suffix.lower() not in _ALLOWED_ARTIFACT_EXTS:
            cand_name = f"artifact_{uuid.uuid4().hex[:8]}.bin"
        target = client.resolve_output_path(
            str(args.get("download_to") or "").strip() or None,
            cand_name,
            allowed_extensions=_ALLOWED_ARTIFACT_EXTS,
        )
        await asyncio.to_thread(target.write_bytes, resp.content)
        return {"status": "ok", "saved_path": str(target), "bytes": len(resp.content)}
    else:
        raise StudioClientError(
            400,
            "invalid_argument",
            "kind must be one of: workflow_run, video, job, artifact",
        )
    res = await client.request_json("GET", path, scope="v1")
    return res if isinstance(res, dict) else {"raw": res}


def build_inference_tools() -> list[ToolSpec]:
    """Return all 12 scoped-API-key-safe inference and workflow MCP tools."""
    return [
        ToolSpec(
            name="studio_list_models",
            description="List currently ready/online models exposed by Colab Model Studio.",
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "runtime_id": {
                        "type": "string",
                        "description": "Optional runtime ID to inspect models on one instance.",
                    }
                },
            },
            handler=_list_models,
        ),
        ToolSpec(
            name="studio_chat",
            description=(
                "Send a chat or multimodal vision completion to a local Colab LLM/VLM "
                "(supports optional local image_path automatically encoded as inline base64)."
            ),
            input_schema={
                "type": "object",
                "required": ["model"],
                "properties": {
                    "model": {"type": "string", "description": "Online LLM/VLM model ID."},
                    "prompt": {"type": "string", "description": "Single-turn user prompt."},
                    "messages": {
                        "type": "array",
                        "description": "Full OpenAI messages array (overrides prompt).",
                        "items": {"type": "object"},
                    },
                    "system_prompt": {"type": "string"},
                    "runtime_id": {"type": "string"},
                    "image_path": {
                        "type": "string",
                        "description": "Optional local image file path for VLM vision input.",
                    },
                    "temperature": {"type": "number"},
                    "top_p": {"type": "number"},
                    "max_tokens": {"type": "integer"},
                    "stop": {
                        "description": "Stop sequence(s) where generation halts.",
                        "anyOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ],
                    },
                    "seed": {"type": "integer"},
                    "response_format": {
                        "type": "object",
                        "description": "Optional OpenAI response_format (e.g. json_object).",
                    },
                    "tools": {
                        "type": "array",
                        "description": "Optional OpenAI-compatible function/tool definitions.",
                        "items": {"type": "object"},
                    },
                    "tool_choice": {
                        "description": "Tool selection mode ('none', 'auto', 'required', or dict).",
                        "anyOf": [
                            {"type": "string"},
                            {"type": "object"},
                        ],
                    },
                },
            },
            handler=_chat,
        ),
        ToolSpec(
            name="studio_generate_image",
            description="Generate an image on an online ComfyUI model (or pinned runtime).",
            input_schema={
                "type": "object",
                "required": ["model", "prompt"],
                "properties": {
                    "model": {"type": "string"},
                    "prompt": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "size": {"type": "string", "default": "1024x1024"},
                    "steps": {"type": "integer"},
                    "cfg": {"type": "number"},
                    "seed": {"type": "integer"},
                    "runtime_id": {"type": "string"},
                    "response_format": {"type": "string", "enum": ["url", "b64_json"]},
                    "custom_workflow_json": {"type": "object"},
                    "save_to": {
                        "type": "string",
                        "description": "Optional local file path to save.",
                    },
                },
            },
            handler=_generate_image,
        ),
        ToolSpec(
            name="studio_edit_image",
            description="Edit a local image using an online image-editing model.",
            input_schema={
                "type": "object",
                "required": ["model", "prompt", "image_path"],
                "properties": {
                    "model": {"type": "string"},
                    "prompt": {"type": "string"},
                    "image_path": {"type": "string"},
                    "size": {"type": "string", "default": "1024x1024"},
                    "response_format": {"type": "string", "enum": ["url", "b64_json"]},
                },
            },
            handler=_edit_image,
        ),
        ToolSpec(
            name="studio_generate_video",
            description="Submit a video generation task on an online Colab video model.",
            input_schema={
                "type": "object",
                "required": ["model", "prompt"],
                "properties": {
                    "model": {"type": "string"},
                    "prompt": {"type": "string"},
                    "duration_sec": {"type": "integer"},
                    "fps": {"type": "integer"},
                    "size": {"type": "string"},
                    "seed": {"type": "integer"},
                    "runtime_id": {"type": "string"},
                    "wait": {"type": "boolean", "default": False},
                    "timeout_sec": {"type": "number", "default": 600},
                },
            },
            handler=_generate_video,
        ),
        ToolSpec(
            name="studio_list_voices",
            description="List available native voices and Voice Bank (voc_*) profiles.",
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "runtime_id": {"type": "string"},
                },
            },
            handler=_list_voices,
        ),
        ToolSpec(
            name="studio_synthesize_speech",
            description="Synthesize speech via an online TTS model and save the audio locally.",
            input_schema={
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                    "model": {"type": "string", "default": "qwen3-tts"},
                    "voice": {"type": "string", "default": "Vivian"},
                    "language": {"type": "string"},
                    "speed": {"type": "number", "default": 1.0},
                    "instruct": {"type": "string"},
                    "emotion": {"type": "string"},
                    "response_format": {"type": "string", "enum": ["wav", "mp3"], "default": "wav"},
                    "runtime_id": {"type": "string"},
                    "save_to": {"type": "string"},
                },
            },
            handler=_synthesize_speech,
        ),
        ToolSpec(
            name="studio_clone_voice",
            description="Zero-shot voice cloning from a local reference audio clip.",
            input_schema={
                "type": "object",
                "required": ["text", "reference_audio_path"],
                "properties": {
                    "text": {"type": "string"},
                    "reference_audio_path": {"type": "string"},
                    "reference_text": {"type": "string"},
                    "model": {"type": "string", "default": "qwen3-tts"},
                    "language": {"type": "string"},
                    "speed": {"type": "number", "default": 1.0},
                    "instruct": {"type": "string"},
                    "emotion": {"type": "string"},
                    "response_format": {"type": "string", "enum": ["wav", "mp3"], "default": "wav"},
                    "runtime_id": {"type": "string"},
                    "save_to": {"type": "string"},
                },
            },
            handler=_clone_voice,
        ),
        ToolSpec(
            name="studio_list_workflows",
            description="List published multi-model DAG workflows available in Colab Model Studio.",
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "search": {"type": "string"},
                },
            },
            handler=_list_workflows,
        ),
        ToolSpec(
            name="studio_upload_workflow_asset",
            description="Upload a local image/audio/video asset for use as a workflow input.",
            input_schema={
                "type": "object",
                "required": ["file_path"],
                "properties": {
                    "file_path": {"type": "string"},
                    "title": {"type": "string"},
                },
            },
            handler=_upload_workflow_asset,
        ),
        ToolSpec(
            name="studio_run_workflow",
            description=(
                "Run a cross-instance multi-model workflow DAG and optionally wait for completion."
            ),
            input_schema={
                "type": "object",
                "required": ["workflow_id"],
                "properties": {
                    "workflow_id": {"type": "string"},
                    "inputs": {"type": "object", "default": {}},
                    "wait": {"type": "boolean", "default": True},
                    "timeout_sec": {"type": "number", "default": 600},
                },
            },
            handler=_run_workflow,
        ),
        ToolSpec(
            name="studio_get_run_or_job",
            description="Inspect a workflow run, video task, job, or download an artifact.",
            read_only=True,
            input_schema={
                "type": "object",
                "required": ["kind", "id"],
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["workflow_run", "video", "job", "artifact"],
                    },
                    "id": {"type": "string"},
                    "download_to": {"type": "string"},
                },
            },
            handler=_get_run_or_job,
        ),
    ]
