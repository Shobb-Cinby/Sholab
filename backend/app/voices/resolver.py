"""Shared voice-profile resolution helper for Gateway, Voice Studio, and WorkflowRunner."""

from __future__ import annotations

import asyncio
from typing import Any, cast

from fastapi import FastAPI

from app.assets.store import StudioAssetStore, is_nsfw_admin
from app.auth.deps import AuthPrincipal
from app.errors import AppError
from app.schemas import VoiceProfileDTO
from app.voices.store import VoiceStore, sanitize_voice_default_params


def _strip_internal_tts_keys(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in raw.items()
        if not k.startswith("_") and k not in ("adapter_zip_path", "lora_voice_id")
    }


async def resolve_voice_profile_for_synthesis(
    app: FastAPI,
    *,
    voice_ref: str | None,
    params: dict[str, Any],
    reference_audio: tuple[bytes, str, str] | None = None,
    principal: AuthPrincipal | None = None,
) -> tuple[dict[str, Any], tuple[bytes, str, str] | None, VoiceProfileDTO | None]:
    """Expand a saved `voc_*` VoiceProfileDTO into synthesis params, ref audio, and LoRA path."""
    clean_params = _strip_internal_tts_keys(params)
    voice_store = cast(VoiceStore | None, getattr(app.state, "voice_store", None))
    if voice_store is None or not voice_ref:
        return clean_params, reference_audio, None
    profile = await voice_store.resolve_voice_for_synthesis(voice_ref)
    if profile is None:
        return clean_params, reference_audio, None

    merged: dict[str, Any] = {
        **sanitize_voice_default_params(profile.default_params),
        **clean_params,
    }
    if (
        (not merged.get("language") or str(merged.get("language")).lower() == "auto")
        and profile.language
        and profile.language.lower() != "auto"
    ):
        merged["language"] = profile.language

    if profile.lora_status == "ready":
        adapter_path = await voice_store.resolve_adapter_zip(profile.id)
        if adapter_path is not None:
            merged["lora_voice_id"] = profile.id
            merged["_adapter_zip_path"] = str(adapter_path)

    eff_ref = reference_audio
    if eff_ref is None and profile.reference_asset_id:
        asset_store = cast(StudioAssetStore | None, getattr(app.state, "studio_asset_store", None))
        if asset_store is not None:
            try:
                adto, apath = await asset_store.resolve_asset_file(profile.reference_asset_id)
            except AppError as exc:
                if exc.status_code == 404:
                    raise AppError(
                        400,
                        "voice_reference_asset_missing",
                        f"音色「{profile.name}」绑定的参考音频资产已不存在，请重新绑定参考音频。",
                        param="voice",
                    ) from exc
                raise
            if adto.is_nsfw and principal is not None and not is_nsfw_admin(principal):
                raise AppError(
                    403,
                    "permission_denied",
                    "Only administrators can access NSFW voice reference assets",
                    error_type="permission_error",
                )
            raw = await asyncio.to_thread(apath.read_bytes)
            eff_ref = (raw, adto.filename, adto.mime_type)
            if profile.reference_text and not merged.get("reference_text"):
                merged["reference_text"] = profile.reference_text

    if eff_ref is None and profile.voice_type == "designed" and profile.design_prompt:
        merged["mode"] = "design"
        merged.setdefault("voice_description", profile.design_prompt)
    elif profile.base_voice:
        merged["voice"] = profile.base_voice
    else:
        merged["voice"] = "default"

    return merged, eff_ref, profile
