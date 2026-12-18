"""OpenAI-compatible LLM HTTP client and inline-image SSRF guard."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import re
from collections.abc import AsyncGenerator, Awaitable
from typing import Any

import httpx

from app.errors import AppError, redact_secrets

_MAX_IMAGES_PER_REQUEST = 16
_MAX_TOTAL_IMAGE_MULTIPLIER = 4

_DATA_IMAGE_URI_RE: re.Pattern[str] = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_REMOTE_SCHEMES: tuple[str, ...] = ("http://", "https://", "file://", "ftp://", "s3://", "//")


async def _await_with_cancel[T](
    awaitable: Awaitable[T], cancel_event: asyncio.Event | None
) -> T:
    if cancel_event is None:
        return await awaitable
    if cancel_event.is_set():
        if hasattr(awaitable, "close") and callable(awaitable.close):
            awaitable.close()
        raise asyncio.CancelledError("LLM request canceled")

    async def _run() -> T:
        return await awaitable

    main_task: asyncio.Task[T] = asyncio.create_task(_run())
    wait_task: asyncio.Task[bool] = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {main_task, wait_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if wait_task in done and not main_task.done():
            main_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await main_task
            raise asyncio.CancelledError("LLM request canceled")
        return await main_task
    finally:
        if not wait_task.done():
            wait_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wait_task
        if not main_task.done():
            main_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await main_task


def _validate_single_image_url(raw_url: Any, *, max_upload_bytes: int) -> int:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise AppError(
            400,
            "invalid_image_url",
            "image_url must be a non-empty base64 data:image/... URI",
            param="messages",
        )
    cleaned = raw_url.strip()
    lowered = cleaned.lower()
    if lowered.startswith(_REMOTE_SCHEMES) or not lowered.startswith("data:"):
        raise AppError(
            400,
            "remote_url_forbidden",
            "Remote image_url is forbidden to prevent SSRF; "
            "only inline base64 data:image/(png|jpeg|jpg|webp|gif) URIs are allowed.",
            param="messages",
        )
    # Fast upper-bound reject BEFORE running regex / whitespace compaction on huge strings
    max_raw_chars = int(max_upload_bytes * 1.5) + 4096
    if len(cleaned) > max_raw_chars:
        raise AppError(
            413,
            "payload_too_large",
            f"Inline image exceeds maximum allowed size of {max_upload_bytes} bytes",
            param="messages",
        )
    match = _DATA_IMAGE_URI_RE.fullmatch(cleaned)
    if match is None:
        raise AppError(
            400,
            "invalid_image_url",
            "Unsupported data URI; only base64 data:image/(png|jpeg|jpg|webp|gif) is allowed.",
            param="messages",
        )
    b64_compact = re.sub(r"\s+", "", match.group(2))
    if not b64_compact:
        raise AppError(
            400, "invalid_image_url", "Inline image base64 payload is empty", param="messages"
        )
    est_bytes = (len(b64_compact) * 3) // 4
    if est_bytes > max_upload_bytes + 3:
        raise AppError(
            413,
            "payload_too_large",
            f"Inline image exceeds maximum allowed size of {max_upload_bytes} bytes",
            param="messages",
        )
    try:
        decoded = base64.b64decode(b64_compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AppError(
            400, "invalid_image_url", "Invalid base64 image payload", param="messages"
        ) from exc
    if not decoded:
        raise AppError(
            400, "invalid_image_url", "Inline image payload is empty", param="messages"
        )
    if len(decoded) > max_upload_bytes:
        raise AppError(
            413,
            "payload_too_large",
            f"Inline image exceeds maximum allowed size of {max_upload_bytes} bytes",
            param="messages",
        )
    return len(decoded)


def validate_chat_messages(messages: list[dict[str, Any]], *, max_upload_bytes: int) -> int:
    """Validate chat messages against SSRF image URLs and size limits; return inline image count."""
    image_count = 0
    total_decoded_bytes = 0
    max_total_bytes = max_upload_bytes * _MAX_TOTAL_IMAGE_MULTIPLIER
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = str(part.get("type") or "").lower()
            raw_url: Any = None
            has_img = False
            if part_type == "image_url" or "image_url" in part:
                raw_img = part.get("image_url")
                raw_url = raw_img.get("url") if isinstance(raw_img, dict) else raw_img
                has_img = True
            elif part_type in ("image", "input_image") and "url" in part:
                raw_url = part.get("url")
                has_img = True
            if has_img:
                image_count += 1
                if image_count > _MAX_IMAGES_PER_REQUEST:
                    raise AppError(
                        413,
                        "too_many_images",
                        f"Too many inline images in one request (max {_MAX_IMAGES_PER_REQUEST})",
                        param="messages",
                    )
                total_decoded_bytes += _validate_single_image_url(
                    raw_url, max_upload_bytes=max_upload_bytes
                )
                if total_decoded_bytes > max_total_bytes:
                    raise AppError(
                        413,
                        "payload_too_large",
                        f"Total inline image bytes exceed limit ({max_total_bytes} bytes)",
                        param="messages",
                    )
    return image_count


def extract_chat_prompt_summary(messages: list[dict[str, Any]], *, max_chars: int = 500) -> str:
    """Extract a concise prompt summary from chat messages without base64 blobs."""
    candidates = [m for m in messages if str(m.get("role", "")).lower() == "user"]
    target_list = candidates if candidates else messages
    for msg in reversed(target_list):
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()[:max_chars]
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    txt = str(part["text"]).strip()
                    if txt:
                        texts.append(txt)
            if texts:
                return " ".join(texts)[:max_chars]
    return ""


def _extract_upstream_error_detail(resp: httpx.Response, raw_body: bytes | None = None) -> str:
    """Extract a concise redacted detail string from an upstream HTTP error response."""
    raw = raw_body if raw_body is not None else resp.content
    text = raw.decode("utf-8", errors="replace").strip() if raw else ""
    detail = ""
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                raw_detail = parsed.get("detail")
                if isinstance(raw_detail, str) and raw_detail.strip():
                    detail = raw_detail.strip()
                elif isinstance(err_obj := parsed.get("error"), dict):
                    msg = err_obj.get("message")
                    if isinstance(msg, str) and msg.strip():
                        detail = msg.strip()
        except ValueError:
            pass
        if not detail:
            detail = " ".join(text.split())
    detail = redact_secrets(detail)[:400]
    status = resp.status_code
    reason = resp.reason_phrase or ""
    prefix = f"HTTP {status} {reason}".strip()
    return f"{prefix}: {detail}" if detail else prefix


class LlmClient:
    """Async HTTP client for upstream OpenAI-compatible LLM worker."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        port: int | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        self.base_url = (base_url or f"http://127.0.0.1:{port or 8191}").rstrip("/")
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(
                base_url=self.base_url, transport=transport, timeout=timeout_sec
            )
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        """Probe upstream LLM worker GET /health."""
        try:
            resp = await self._client.get(f"{self.base_url}/health")
            if resp.status_code >= 400:
                detail = _extract_upstream_error_detail(resp)
                raise AppError(
                    502,
                    "upstream_llm_error",
                    f"LLM health probe failed ({detail})",
                    error_type="server_error",
                )
            data = resp.json()
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError(
                502,
                "upstream_llm_error",
                f"LLM health probe failed: {redact_secrets(str(exc))}",
                error_type="server_error",
            ) from exc
        if not isinstance(data, dict):
            raise AppError(
                502,
                "upstream_llm_error",
                "LLM health probe returned non-object payload",
                error_type="server_error",
            )
        return data

    async def unload_models(
        self, *, model_id: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        """Gracefully unload resident LLM weights via POST /internal/unload."""
        payload: dict[str, Any] = {"force": force}
        if model_id is not None:
            payload["model"] = model_id
        try:
            resp = await self._client.post(
                f"{self.base_url}/internal/unload", json=payload, timeout=30.0
            )
            if resp.status_code == 404:
                raise AppError(
                    409,
                    "worker_unload_unsupported",
                    "当前在线的 llm_worker 版本不支持 /internal/unload；"
                    "请先重启一次 cell_llm（约 20 秒，权重已在本地 SSD 无需重下）再执行优雅卸载。",
                    error_type="conflict_error",
                )
            if resp.status_code == 409:
                detail = _extract_upstream_error_detail(resp)
                raise AppError(
                    409,
                    "runtime_busy",
                    f"LLM worker busy ({detail})",
                    error_type="conflict_error",
                )
            if resp.status_code >= 400:
                detail = _extract_upstream_error_detail(resp)
                raise AppError(
                    502,
                    "upstream_llm_error",
                    f"LLM unload failed ({detail})",
                    error_type="server_error",
                )
            data = resp.json()
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError(
                502,
                "upstream_llm_error",
                f"LLM unload failed: {redact_secrets(str(exc))}",
                error_type="server_error",
            ) from exc
        return data if isinstance(data, dict) else {"status": "ok"}

    async def warmup_models(
        self,
        models: list[str],
        *,
        model_specs: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
        background: bool = False,
    ) -> dict[str, Any]:
        """Reload/prewarm LLM models from local SSD into VRAM via POST /internal/warmup."""
        payload: dict[str, Any] = {"models": models, "background": background}
        if model_specs is not None:
            payload["model_specs"] = model_specs
        try:
            resp = await self._client.post(
                f"{self.base_url}/internal/warmup", json=payload, timeout=600.0
            )
            if resp.status_code >= 400:
                detail = _extract_upstream_error_detail(resp)
                raise AppError(
                    502,
                    "upstream_llm_error",
                    f"LLM warmup failed ({detail})",
                    error_type="server_error",
                )
            data = resp.json()
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError(
                502,
                "upstream_llm_error",
                f"LLM warmup failed: {redact_secrets(str(exc))}",
                error_type="server_error",
            ) from exc
        return data if isinstance(data, dict) else {"status": "ok"}

    async def chat_completion(
        self, *, payload: dict[str, Any], cancel_event: asyncio.Event | None = None
    ) -> dict[str, Any]:
        """Execute non-streaming POST /v1/chat/completions."""
        req_payload = {**payload, "stream": False}
        try:
            resp = await _await_with_cancel(
                self._client.post(f"{self.base_url}/v1/chat/completions", json=req_payload),
                cancel_event,
            )
            if resp.status_code >= 400:
                detail = _extract_upstream_error_detail(resp)
                raise AppError(
                    502,
                    "upstream_llm_error",
                    f"LLM chat completion failed ({detail})",
                    error_type="server_error",
                )
            data = resp.json()
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError(
                502,
                "upstream_llm_error",
                f"LLM chat completion failed: {redact_secrets(str(exc))}",
                error_type="server_error",
            ) from exc
        if not isinstance(data, dict):
            raise AppError(
                502,
                "upstream_llm_error",
                "LLM chat completion returned invalid JSON payload",
                error_type="server_error",
            )
        return data

    async def stream_chat_completion(
        self,
        *,
        payload: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream SSE chunks from POST /v1/chat/completions."""
        req_payload = {**payload, "stream": True}
        saw_done = False
        try:
            stream_cm = self._client.stream(
                "POST", f"{self.base_url}/v1/chat/completions", json=req_payload
            )
            resp = await _await_with_cancel(stream_cm.__aenter__(), cancel_event)
            try:
                if resp.status_code >= 400:
                    raw_err = await _await_with_cancel(resp.aread(), cancel_event)
                    detail = _extract_upstream_error_detail(resp, raw_body=raw_err)
                    raise AppError(
                        502,
                        "upstream_llm_error",
                        f"LLM streaming chat completion failed ({detail})",
                        error_type="server_error",
                    )
                lines_iter = resp.aiter_lines()
                while True:
                    try:
                        line = await _await_with_cancel(lines_iter.__anext__(), cancel_event)
                    except StopAsyncIteration:
                        break
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
                        continue
                    if stripped.startswith("data:"):
                        data_body = stripped.removeprefix("data:").strip()
                        if data_body == "[DONE]":
                            saw_done = True
                            yield "data: [DONE]\n\n"
                        else:
                            yield f"{stripped}\n\n"
            finally:
                await stream_cm.__aexit__(None, None, None)
        except AppError:
            raise
        except httpx.HTTPError as exc:
            raise AppError(
                502,
                "upstream_llm_error",
                f"LLM streaming chat completion failed: {redact_secrets(str(exc))}",
                error_type="server_error",
            ) from exc
        if not saw_done:
            yield "data: [DONE]\n\n"
