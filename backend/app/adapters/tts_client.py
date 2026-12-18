"""OpenAI-compatible multilingual TTS, voice-cloning, design, and LoRA HTTP client."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any, Literal

import httpx

from app.errors import AppError

_VOICE_SLUG_RE: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
_MAX_REMOTE_BUNDLE_BYTES = 512 * 1024 * 1024


def _validate_voice_slug(voice_id: str) -> str:
    cleaned = voice_id.strip()
    if not cleaned or ".." in cleaned or not _VOICE_SLUG_RE.fullmatch(cleaned):
        raise AppError(400, "invalid_voice_id", "Invalid voice_id format", param="voice_id")
    return cleaned


def _resolve_audio_mime(content_type: str | None, response_format: Literal["wav", "mp3"]) -> str:
    if content_type:
        cleaned = content_type.split(";", maxsplit=1)[0].strip().lower()
        if cleaned and cleaned != "application/octet-stream":
            return cleaned
    return "audio/mpeg" if response_format == "mp3" else "audio/wav"


class TtsClient:
    """Async HTTP client for upstream TTS synthesis, cloning, design, and LoRA fine-tuning."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        port: int | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        self.base_url = (base_url or f"http://127.0.0.1:{port or 8190}").rstrip("/")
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

    async def _post_audio(
        self, path: str, op: str, stem: str, fmt: Literal["wav", "mp3"], **kwargs: Any
    ) -> tuple[bytes, str, str]:
        try:
            resp = await self._client.post(f"{self.base_url}{path}", **kwargs)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300] if exc.response is not None else str(exc)
            raise AppError(
                502, "upstream_tts_error", f"{op} failed ({exc.response.status_code}): {detail}",
                error_type="server_error",
            ) from exc
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"{op} failed: {exc}", error_type="server_error"
            ) from exc
        if not resp.content:
            raise AppError(
                502, "upstream_tts_error", f"{op} returned empty audio payload",
                error_type="server_error",
            )
        mime = _resolve_audio_mime(resp.headers.get("content-type"), fmt)
        return resp.content, mime, f"{stem}.{fmt}"

    async def list_voices(self, *, model: str | None = None) -> list[dict[str, Any]]:
        """Query available native voices from the TTS worker."""
        params = {"model": model} if model else None
        try:
            resp = await self._client.get(f"{self.base_url}/v1/audio/voices", params=params)
            resp.raise_for_status()
            data = resp.json()
            voices = data.get("voices") if isinstance(data, dict) else None
            return [v for v in voices if isinstance(v, dict)] if isinstance(voices, list) else []
        except (httpx.HTTPError, ValueError):
            return []

    async def ensure_adapter_uploaded(self, voice_id: str, adapter_zip: bytes) -> None:
        """Upload LoRA adapter zip to the target TTS worker unless matching digest is cached."""
        safe_vid = _validate_voice_slug(voice_id)
        expected_sha = hashlib.sha256(adapter_zip).hexdigest()
        try:
            check = await self._client.get(f"{self.base_url}/internal/adapters", timeout=15.0)
            if check.status_code == 200:
                payload = check.json()
                existing = payload.get("adapters") if isinstance(payload, dict) else None
                digests = payload.get("digests") if isinstance(payload, dict) else None
                if isinstance(existing, list) and safe_vid in existing:
                    if not isinstance(digests, dict):
                        return
                    if str(digests.get(safe_vid) or "") == expected_sha:
                        return
        except (httpx.HTTPError, ValueError):
            pass
        try:
            resp = await self._client.post(
                f"{self.base_url}/internal/adapters/{safe_vid}",
                files={"adapter_zip": (f"{safe_vid}.zip", adapter_zip, "application/zip")},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to upload LoRA adapter '{safe_vid}': {exc}",
                error_type="server_error",
            ) from exc

    async def synthesize_speech(
        self,
        *,
        model: str,
        text: str,
        voice: str = "default",
        language: str | None = None,
        response_format: Literal["wav", "mp3"] = "wav",
        speed: float = 1.0,
        instruct: str | None = None,
        emotion: str | None = None,
        pinyin_overrides: dict[str, str] | None = None,
        cfg_value: float | None = None,
        inference_timesteps: int | None = None,
        lora_voice_id: str | None = None,
        lora_scale: float | None = None,
        pause_ms: int | None = None,
    ) -> tuple[bytes, str, str]:
        """Synthesize speech via POST /v1/audio/speech."""
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": response_format,
            "speed": speed,
        }
        for k, v in (
            ("language", language),
            ("instruct", instruct),
            ("emotion", emotion),
            ("pinyin_overrides", pinyin_overrides),
            ("cfg_value", cfg_value),
            ("inference_timesteps", inference_timesteps),
            ("lora_voice_id", lora_voice_id),
            ("lora_scale", lora_scale),
            ("pause_ms", pause_ms),
        ):
            if v is not None:
                payload[k] = v
        return await self._post_audio(
            "/v1/audio/speech", "TTS synthesis", "speech", response_format, json=payload
        )

    async def design_voice(
        self,
        *,
        model: str,
        text: str,
        voice_description: str,
        language: str | None = None,
        response_format: Literal["wav", "mp3"] = "wav",
        speed: float = 1.0,
        cfg_value: float | None = None,
        inference_timesteps: int | None = None,
        pause_ms: int | None = None,
    ) -> tuple[bytes, str, str]:
        """Synthesize a custom designed voice via POST /v1/audio/design."""
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "voice_description": voice_description,
            "response_format": response_format,
            "speed": speed,
        }
        for k, v in (
            ("language", language),
            ("cfg_value", cfg_value),
            ("inference_timesteps", inference_timesteps),
            ("pause_ms", pause_ms),
        ):
            if v is not None:
                payload[k] = v
        return await self._post_audio(
            "/v1/audio/design", "TTS voice design", "designed", response_format, json=payload
        )

    async def clone_voice(
        self,
        *,
        model: str,
        text: str,
        reference_audio: bytes,
        reference_filename: str = "ref.wav",
        reference_mime: str = "audio/wav",
        reference_text: str | None = None,
        language: str | None = None,
        response_format: Literal["wav", "mp3"] = "wav",
        speed: float = 1.0,
        instruct: str | None = None,
        emotion: str | None = None,
        pinyin_overrides: dict[str, str] | None = None,
        cfg_value: float | None = None,
        inference_timesteps: int | None = None,
        x_vector_only: bool | None = None,
        lora_voice_id: str | None = None,
        pause_ms: int | None = None,
    ) -> tuple[bytes, str, str]:
        """Clone voice via POST /v1/audio/clone multipart request."""
        form: dict[str, str] = {
            "model": model,
            "input": text,
            "response_format": response_format,
            "speed": str(speed),
        }
        for k, v in (
            ("reference_text", reference_text),
            ("language", language),
            ("instruct", instruct),
            ("emotion", emotion),
            ("lora_voice_id", lora_voice_id),
        ):
            if v is not None:
                form[k] = str(v)
        for k, num in (
            ("cfg_value", cfg_value),
            ("inference_timesteps", inference_timesteps),
            ("pause_ms", pause_ms),
        ):
            if num is not None:
                form[k] = str(num)
        if x_vector_only is not None:
            form["x_vector_only"] = "true" if x_vector_only else "false"
        if pinyin_overrides is not None:
            form["pinyin_overrides"] = json.dumps(pinyin_overrides, ensure_ascii=False)
        return await self._post_audio(
            "/v1/audio/clone",
            "TTS voice cloning",
            "cloned",
            response_format,
            files={"reference_audio": (reference_filename, reference_audio, reference_mime)},
            data=form,
        )

    async def start_finetune(
        self,
        *,
        voice_id: str,
        model: str,
        language: str,
        samples: list[tuple[str, bytes, str, str]],
        epochs: int,
        learning_rate: float,
        lora_rank: int,
        lora_alpha: int,
        auto_transcribe: bool,
    ) -> dict[str, Any]:
        """Upload dataset clips and launch background LoRA fine-tuning on the TTS worker."""
        manifest = [{"filename": fn, "text": txt} for fn, _b, _m, txt in samples]
        files = [("files", (fn, data, mime)) for fn, data, mime, _txt in samples]
        form = {
            "voice_id": voice_id,
            "model": model,
            "language": language,
            "dataset_manifest": json.dumps(manifest, ensure_ascii=False),
            "epochs": str(epochs),
            "learning_rate": str(learning_rate),
            "lora_rank": str(lora_rank),
            "lora_alpha": str(lora_alpha),
            "auto_transcribe": "true" if auto_transcribe else "false",
        }
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/audio/finetune", files=files, data=form
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to start TTS LoRA fine-tuning: {exc}",
                error_type="server_error",
            ) from exc

    async def _get_json_with_retry(self, path: str, *, op: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._client.get(f"{self.base_url}{path}", timeout=20.0)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else {}
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise AppError(
                        502, "upstream_tts_error", f"{op}: {exc}", error_type="server_error"
                    ) from exc
                last_exc = exc
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
            if attempt < 2:
                await asyncio.sleep(0.5 * (attempt + 1))
        raise AppError(
            502, "upstream_tts_error", f"{op}: {last_exc}", error_type="server_error"
        ) from last_exc

    async def _download_bounded(
        self, path: str, *, op: str, max_bytes: int = _MAX_REMOTE_BUNDLE_BYTES
    ) -> bytes:
        try:
            buf = bytearray()
            async with self._client.stream("GET", f"{self.base_url}{path}") as resp:
                resp.raise_for_status()
                cl = resp.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise AppError(
                        413, "payload_too_large", f"{op}: remote bundle exceeds size limit"
                    )
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise AppError(
                            413, "payload_too_large", f"{op}: remote bundle exceeds size limit"
                        )
            if not buf:
                raise AppError(
                    502, "upstream_tts_error", f"{op}: downloaded payload is empty",
                    error_type="server_error",
                )
            return bytes(buf)
        except AppError:
            raise
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"{op}: {exc}", error_type="server_error"
            ) from exc

    async def get_finetune_status(self, remote_job_id: str) -> dict[str, Any]:
        return await self._get_json_with_retry(
            f"/v1/audio/finetune/{_validate_voice_slug(remote_job_id)}",
            op="Failed to poll TTS fine-tuning status",
        )

    async def cancel_finetune(self, remote_job_id: str) -> dict[str, Any]:
        safe_id = _validate_voice_slug(remote_job_id)
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/audio/finetune/{safe_id}/cancel", timeout=20.0
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to cancel TTS fine-tuning: {exc}",
                error_type="server_error",
            ) from exc

    async def download_finetune_adapter(self, remote_job_id: str) -> bytes:
        return await self._download_bounded(
            f"/v1/audio/finetune/{_validate_voice_slug(remote_job_id)}/adapter",
            op="Failed to download LoRA adapter",
        )

    async def start_extract(
        self,
        *,
        separation_mode: str = "studio",
        dereverb: bool = True,
        language: str = "auto",
        num_speakers: int = 0,
        start_sec: float | None = None,
        end_sec: float | None = None,
        gdrive_relpath: str | None = None,
        media_file: tuple[str, bytes, str] | None = None,
        anchor_audio: tuple[str, bytes, str] | None = None,
    ) -> dict[str, Any]:
        """Launch vocal separation + speaker diarization job on the TTS GPU worker."""
        form: dict[str, str] = {
            "separation_mode": separation_mode,
            "dereverb": "true" if dereverb else "false",
            "language": language,
            "num_speakers": str(max(0, int(num_speakers))),
        }
        if start_sec is not None:
            form["start_sec"] = str(start_sec)
        if end_sec is not None:
            form["end_sec"] = str(end_sec)
        if gdrive_relpath:
            form["gdrive_relpath"] = gdrive_relpath
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        if media_file is not None:
            files.append(("media_file", media_file))
        if anchor_audio is not None:
            files.append(("anchor_audio", anchor_audio))
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/audio/extract",
                data=form,
                files=files or None,
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to start voice extraction job: {exc}",
                error_type="server_error",
            ) from exc

    async def get_extract_status(self, remote_job_id: str) -> dict[str, Any]:
        return await self._get_json_with_retry(
            f"/v1/audio/extract/{_validate_voice_slug(remote_job_id)}",
            op="Failed to poll voice extraction status",
        )

    async def cancel_extract(self, remote_job_id: str) -> dict[str, Any]:
        safe_id = _validate_voice_slug(remote_job_id)
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/audio/extract/{safe_id}/cancel", timeout=20.0
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except httpx.HTTPError as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to cancel voice extraction job: {exc}",
                error_type="server_error",
            ) from exc

    async def download_extract_result(self, remote_job_id: str) -> bytes:
        return await self._download_bounded(
            f"/v1/audio/extract/{_validate_voice_slug(remote_job_id)}/result",
            op="Failed to download voice extraction result",
        )

    async def unload_models(self, *, force: bool = False) -> dict[str, Any]:
        """Gracefully unload resident TTS engines via POST /internal/unload."""
        try:
            resp = await self._client.post(
                f"{self.base_url}/internal/unload", json={"force": force}, timeout=30.0
            )
            if resp.status_code == 404:
                raise AppError(
                    409,
                    "worker_unload_unsupported",
                    "当前在线的 tts_worker 版本不支持 /internal/unload，请先重启一次 cell_tts。",
                    error_type="conflict_error",
                )
            if resp.status_code == 409:
                raise AppError(
                    409,
                    "runtime_busy",
                    "TTS worker busy with active request(s); pass force=true to override",
                    error_type="conflict_error",
                )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {"status": "ok"}
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError(
                502, "upstream_tts_error", f"Failed to unload TTS models: {exc}",
                error_type="server_error",
            ) from exc
