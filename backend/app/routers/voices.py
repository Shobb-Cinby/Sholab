"""Admin Voice Bank, Voice Design Preview, and LoRA Fine-Tuning router."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

import httpx
from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app import schemas as s
from app.assets.classifier import detect_nsfw_signals
from app.assets.store import StudioAssetStore, is_nsfw_admin
from app.auth.deps import AuthPrincipal, require_permission
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.jobs.dispatch import dispatch_inference
from app.jobs.media_io import build_media_file_response
from app.jobs.queue import (
    resolve_ready_tts_runtime_for_app,
    touch_runtime_activity_for_app,
    track_runtime_inflight_for_app,
)
from app.voices.catalog import SUPPORTED_VOICE_LANGUAGES, list_native_voices
from app.voices.extractor import VoiceExtractManager
from app.voices.finetune import VoiceFinetuneManager
from app.voices.resolver import resolve_voice_profile_for_synthesis
from app.voices.store import VoiceStore

router = APIRouter(prefix="/api/admin/voices", tags=["voices"])
_OPT_MEDIA_UPLOAD = File(None)
_OPT_ANCHOR_UPLOAD = File(None)


def _voice_store(request: Request) -> VoiceStore:
    return cast(VoiceStore, request.app.state.voice_store)


def _finetune_mgr(request: Request) -> VoiceFinetuneManager:
    return cast(VoiceFinetuneManager, request.app.state.voice_finetune_manager)


def _extract_mgr(request: Request) -> VoiceExtractManager:
    return cast(VoiceExtractManager, request.app.state.voice_extract_manager)


def _asset_store(request: Request) -> StudioAssetStore:
    return cast(StudioAssetStore, request.app.state.studio_asset_store)


async def _collect_nsfw_extract_job_ids(
    db: Database, jobs: list[s.VoiceExtractJobDTO]
) -> set[str]:
    if not jobs:
        return set()
    voice_to_assets: dict[str, set[str]] = {}
    anchor_vids = sorted({j.anchor_voice_id for j in jobs if j.anchor_voice_id})
    asset_ids: set[str] = {j.source_asset_id for j in jobs if j.source_asset_id}
    async with db.connection() as conn:
        if anchor_vids:
            v_ph = ",".join("?" for _ in anchor_vids)
            v_cur = await conn.execute(
                f"SELECT id, reference_asset_id, preview_asset_id FROM studio_voices "
                f"WHERE id IN ({v_ph})",
                tuple(anchor_vids),
            )
            for vr in await v_cur.fetchall():
                vset = voice_to_assets.setdefault(str(vr["id"]), set())
                for col in ("reference_asset_id", "preview_asset_id"):
                    if vr[col]:
                        aid = str(vr[col])
                        vset.add(aid)
                        asset_ids.add(aid)
            await v_cur.close()
        nsfw_assets: set[str] = set()
        if asset_ids:
            ordered_aids = sorted(asset_ids)
            a_ph = ",".join("?" for _ in ordered_aids)
            a_cur = await conn.execute(
                f"SELECT id FROM studio_assets WHERE id IN ({a_ph}) AND is_nsfw = 1",
                tuple(ordered_aids),
            )
            nsfw_assets = {str(ar["id"]) for ar in await a_cur.fetchall()}
            await a_cur.close()

    flagged: set[str] = set()
    for j in jobs:
        if j.source_asset_id and j.source_asset_id in nsfw_assets:
            flagged.add(j.id)
            continue
        if j.anchor_voice_id and (voice_to_assets.get(j.anchor_voice_id, set()) & nsfw_assets):
            flagged.add(j.id)
            continue
        if detect_nsfw_signals(title=j.title)[0] or detect_nsfw_signals(title=j.source_label)[0]:
            flagged.add(j.id)
    return flagged


async def _assert_extract_job_nsfw_allowed(
    request: Request, job: s.VoiceExtractJobDTO, principal: AuthPrincipal
) -> None:
    if is_nsfw_admin(principal):
        return
    db = cast(Database, request.app.state.db)
    if job.id in await _collect_nsfw_extract_job_ids(db, [job]):
        raise AppError(
            403,
            "permission_denied",
            "Only administrators can access NSFW voice extraction jobs",
            error_type="permission_error",
        )


async def _validate_voice_linked_audio_assets(
    request: Request,
    principal: AuthPrincipal,
    *,
    reference_asset_id: str | None,
    preview_asset_id: str | None,
) -> None:
    store = _asset_store(request)
    if reference_asset_id:
        adto, _path = await store.resolve_asset_file(reference_asset_id, principal=principal)
        if adto.kind != "audio":
            raise AppError(
                400,
                "invalid_reference_asset",
                f"参考资产 '{reference_asset_id}' 不是音频文件 (kind={adto.kind})",
                param="reference_asset_id",
            )
    if preview_asset_id:
        pdto, _ppath = await store.resolve_asset_file(preview_asset_id, principal=principal)
        if pdto.kind != "audio":
            raise AppError(
                400,
                "invalid_preview_asset",
                f"试听资产 '{preview_asset_id}' 不是音频文件 (kind={pdto.kind})",
                param="preview_asset_id",
            )


async def _read_bounded_upload(upload: UploadFile, *, max_bytes: int, label: str) -> bytes:
    buf = bytearray()
    while chunk := await upload.read(65536):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise AppError(
                413, "payload_too_large",
                f"{label} 超过单次上传上限 ({max_bytes // (1024 * 1024)} MB)，"
                "请使用「浏览器本地提取轻量化音轨」或「Google Drive 路径直读」。",
            )
    return bytes(buf)


def register_lifespan(app: FastAPI) -> None:
    async def _startup(application: FastAPI) -> None:
        settings = cast(Settings, application.state.settings)
        db = cast(Database, application.state.db)
        event_bus = cast(EventBus, application.state.event_bus)
        extra = cast(dict[str, Any], getattr(application.state, "extra_deps", {}))
        if getattr(application.state, "studio_asset_store", None) is None:
            application.state.studio_asset_store = StudioAssetStore(
                db=db, settings=settings, clock=extra.get("asset_clock")
            )
        if getattr(application.state, "voice_store", None) is None:
            application.state.voice_store = VoiceStore(
                db=db,
                adapters_dir=settings.voice_adapters_dir,
                max_adapter_bytes=settings.voice_adapter_max_bytes,
                clock=extra.get("voice_clock"),
            )
        if getattr(application.state, "voice_finetune_manager", None) is None:
            mgr = VoiceFinetuneManager(
                app=application,
                db=db,
                settings=settings,
                event_bus=event_bus,
                voice_store=cast(VoiceStore, application.state.voice_store),
                asset_store=cast(StudioAssetStore, application.state.studio_asset_store),
                clock=extra.get("voice_clock"),
                tts_transport=cast(
                    httpx.AsyncBaseTransport | None, extra.get("tts_transport")
                ),
            )
            await mgr.recover_interrupted_jobs()
            application.state.voice_finetune_manager = mgr
        if getattr(application.state, "voice_extract_manager", None) is None:
            emgr = VoiceExtractManager(
                app=application,
                db=db,
                settings=settings,
                event_bus=event_bus,
                voice_store=cast(VoiceStore, application.state.voice_store),
                asset_store=cast(StudioAssetStore, application.state.studio_asset_store),
                clock=extra.get("voice_clock"),
                tts_transport=cast(
                    httpx.AsyncBaseTransport | None, extra.get("tts_transport")
                ),
            )
            await emgr.recover_interrupted_jobs()
            application.state.voice_extract_manager = emgr

    async def _shutdown(application: FastAPI) -> None:
        mgr = cast(
            VoiceFinetuneManager | None, getattr(application.state, "voice_finetune_manager", None)
        )
        if mgr is not None:
            await mgr.shutdown()
        emgr = cast(
            VoiceExtractManager | None, getattr(application.state, "voice_extract_manager", None)
        )
        if emgr is not None:
            await emgr.shutdown()

    cast(list[Callable[[FastAPI], Awaitable[None]]], app.state.startup_hooks).append(_startup)
    cast(list[Callable[[FastAPI], Awaitable[None]]], app.state.shutdown_hooks).append(_shutdown)


@router.get("", response_model=s.VoiceCatalogResponseDTO)
async def list_voices(
    request: Request,
    model_id: str | None = None,
    language: str | None = None,
    voice_type: s.VoiceType | None = None,
    q: str | None = None,
    _principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceCatalogResponseDTO:
    """List built-in multilingual native voices and saved custom voice profiles (read-only)."""
    custom = await _voice_store(request).list_voices(
        model_id=model_id, language=language, voice_type=voice_type, q=q
    )
    native = list_native_voices(model_id=model_id, language=language)
    return s.VoiceCatalogResponseDTO(
        native_voices=native,
        custom_voices=custom,
        languages=list(SUPPORTED_VOICE_LANGUAGES),
    )


@router.get("/finetune-jobs", response_model=list[s.VoiceFinetuneJobDTO])
async def list_finetune_jobs(
    request: Request,
    voice_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    _principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> list[s.VoiceFinetuneJobDTO]:
    """List voice LoRA fine-tuning jobs (read-only)."""
    return await _finetune_mgr(request).list_jobs(voice_id=voice_id, limit=limit)


@router.get("/finetune-jobs/{job_id}", response_model=s.VoiceFinetuneJobDTO)
async def get_finetune_job(
    job_id: str,
    request: Request,
    _principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceFinetuneJobDTO:
    job = await _finetune_mgr(request).get_job(job_id)
    if job is None:
        raise AppError(
            404, "finetune_job_not_found", f"Fine-tune job '{job_id}' not found",
            error_type="not_found_error",
        )
    return job


@router.post("/finetune-jobs/{job_id}/cancel", response_model=s.VoiceFinetuneJobDTO)
async def cancel_finetune_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceFinetuneJobDTO:
    return await _finetune_mgr(request).cancel_job(job_id, principal)


@router.get("/extract-jobs", response_model=list[s.VoiceExtractJobDTO])
async def list_extract_jobs(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> list[s.VoiceExtractJobDTO]:
    """List multi-speaker / movie voice extraction jobs (strictly read-only)."""
    items = await _extract_mgr(request).list_jobs(limit=limit)
    if is_nsfw_admin(principal) or not items:
        return items
    nsfw_ids = await _collect_nsfw_extract_job_ids(cast(Database, request.app.state.db), items)
    return [j for j in items if j.id not in nsfw_ids]


@router.post("/extract-jobs", response_model=s.VoiceExtractJobDTO, status_code=202)
async def create_extract_job(
    request: Request,
    title: str = Form(""),
    separation_mode: s.VoiceExtractSeparationMode = Form("studio"),
    dereverb: bool = Form(True),
    language: str = Form("auto"),
    num_speakers: int = Form(0),
    start_sec: float | None = Form(None),
    end_sec: float | None = Form(None),
    runtime_id: str | None = Form(None),
    source_asset_id: str | None = Form(None),
    gdrive_relpath: str | None = Form(None),
    anchor_voice_id: str | None = Form(None),
    media_file: UploadFile | None = _OPT_MEDIA_UPLOAD,
    anchor_audio: UploadFile | None = _OPT_ANCHOR_UPLOAD,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceExtractJobDTO:
    """Start multi-speaker / movie vocal separation, diarization & voiceprint extraction."""
    settings = cast(Settings, request.app.state.settings)
    media_upload: tuple[str, bytes, str] | None = None
    if media_file is not None and (media_file.filename or "").strip():
        raw = await _read_bounded_upload(
            media_file, max_bytes=settings.max_upload_bytes, label="媒体文件"
        )
        media_upload = (
            media_file.filename or "source.wav",
            raw,
            media_file.content_type or "application/octet-stream",
        )
    anchor_upload: tuple[str, bytes, str] | None = None
    if anchor_audio is not None and (anchor_audio.filename or "").strip():
        raw_anc = await _read_bounded_upload(
            anchor_audio, max_bytes=min(settings.max_upload_bytes, 30 * 1024 * 1024),
            label="声纹锚点音频",
        )
        anchor_upload = (
            anchor_audio.filename or "anchor.wav",
            raw_anc,
            anchor_audio.content_type or "audio/wav",
        )
    return await _extract_mgr(request).start_extract(
        principal=principal,
        title=title,
        separation_mode=separation_mode,
        dereverb=dereverb,
        language=language,
        num_speakers=num_speakers,
        start_sec=start_sec,
        end_sec=end_sec,
        runtime_id=(runtime_id or "").strip() or None,
        source_asset_id=(source_asset_id or "").strip() or None,
        gdrive_relpath=(gdrive_relpath or "").strip() or None,
        media_upload=media_upload,
        anchor_voice_id=(anchor_voice_id or "").strip() or None,
        anchor_upload=anchor_upload,
    )


@router.get("/extract-jobs/{job_id}", response_model=s.VoiceExtractJobDTO)
async def get_extract_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceExtractJobDTO:
    job = await _extract_mgr(request).get_job(job_id)
    if job is None:
        raise AppError(
            404, "extract_job_not_found", f"Extract job '{job_id}' not found",
            error_type="not_found_error",
        )
    await _assert_extract_job_nsfw_allowed(request, job, principal)
    return job


@router.post("/extract-jobs/{job_id}/cancel", response_model=s.VoiceExtractJobDTO)
async def cancel_extract_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceExtractJobDTO:
    if not is_nsfw_admin(principal) and (job := await _extract_mgr(request).get_job(job_id)):
        await _assert_extract_job_nsfw_allowed(request, job, principal)
    return await _extract_mgr(request).cancel_job(job_id, principal)


@router.delete("/extract-jobs/{job_id}", status_code=204)
async def delete_extract_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> Response:
    if not is_nsfw_admin(principal) and (job := await _extract_mgr(request).get_job(job_id)):
        await _assert_extract_job_nsfw_allowed(request, job, principal)
    await _extract_mgr(request).delete_job(job_id, principal)
    return Response(status_code=204)


@router.post("/extract-jobs/{job_id}/rematch", response_model=s.VoiceExtractJobDTO)
async def rematch_extract_job(
    job_id: str,
    request: Request,
    body: s.VoiceExtractRematchRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceExtractJobDTO:
    """Zero-GPU instant re-ranking of extracted segments against a chosen anchor segment."""
    if not is_nsfw_admin(principal) and (job := await _extract_mgr(request).get_job(job_id)):
        await _assert_extract_job_nsfw_allowed(request, job, principal)
    return await _extract_mgr(request).rematch_anchor(job_id, body, principal)


@router.post("/extract-jobs/{job_id}/commit", response_model=s.VoiceExtractCommitResponseDTO)
async def commit_extract_job(
    job_id: str,
    request: Request,
    body: s.VoiceExtractCommitRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceExtractCommitResponseDTO:
    """Commit selected clean segments as a cloned Voice Profile, LoRA dataset, or Studio Assets."""
    if not is_nsfw_admin(principal) and (job := await _extract_mgr(request).get_job(job_id)):
        await _assert_extract_job_nsfw_allowed(request, job, principal)
    return await _extract_mgr(request).commit_extraction(job_id, body, principal)


@router.get("/extract-jobs/{job_id}/segments/{seg_id}/audio")
async def get_extract_segment_audio(
    job_id: str,
    seg_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> FileResponse:
    """Stream extracted segment or full isolated vocals WAV (read-only, Range 206 supported)."""
    job = await _extract_mgr(request).get_job(job_id)
    if job is None:
        raise AppError(
            404, "extract_job_not_found", f"Extract job '{job_id}' not found",
            error_type="not_found_error",
        )
    await _assert_extract_job_nsfw_allowed(request, job, principal)
    path = await _extract_mgr(request).resolve_audio_file(job_id, seg_id)
    if path.is_symlink():
        raise AppError(
            403, "symlink_forbidden", "Symlink audio segment forbidden",
            error_type="permission_error",
        )
    return build_media_file_response(path, media_type="audio/wav", filename=path.name)


@router.post("/design-preview", response_model=s.VoiceDesignPreviewResponseDTO)
async def design_voice_preview(
    request: Request,
    body: s.VoiceDesignPreviewRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceDesignPreviewResponseDTO:
    """Run instant Voice Design synthesis and optionally lock the clip as a reusable Voice."""
    if principal.role == "viewer":
        raise AppError(
            403, "permission_denied", "Viewer role cannot create voice design previews",
            error_type="permission_error",
        )
    resolved = await resolve_ready_tts_runtime_for_app(
        request.app, model_id=body.model_id, runtime_id=body.runtime_id
    )
    if resolved is None:
        raise AppError(
            503,
            "tts_runtime_offline",
            f"模型 '{body.model_id}' 未就绪，请先在「算力池与实例」启动支持文生音色的 TTS 实例"
            "（推荐 Qwen3-TTS / VoxCPM2 / OmniVoice）。",
            error_type="service_unavailable_error",
        )
    runtime, eff_model = resolved
    await touch_runtime_activity_for_app(request.app, runtime.id)
    settings = cast(Settings, request.app.state.settings)
    db = cast(Database, request.app.state.db)
    extra = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    params: dict[str, Any] = {
        "mode": "design",
        "voice_description": body.voice_description.strip(),
        "language": body.language,
        "speed": body.speed,
        "response_format": body.response_format,
    }
    if body.cfg_value is not None:
        params["cfg_value"] = body.cfg_value
    if body.inference_timesteps is not None:
        params["inference_timesteps"] = body.inference_timesteps
    t0 = time.monotonic()
    with track_runtime_inflight_for_app(request.app, "tts", runtime.id):
        data, _mime, _fn = await dispatch_inference(
            driver_mode=settings.driver_mode,
            db=db,
            kind="audio",
            model_id=eff_model,
            runtime=runtime,
            prompt=body.text.strip(),
            params=params,
            tts_transport=cast(httpx.AsyncBaseTransport | None, extra.get("tts_transport")),
        )
    latency_ms = max(1, int((time.monotonic() - t0) * 1000))
    asset = await _asset_store(request).save_bytes(
        data,
        owner_user_id=principal.user_id,
        owner_username=principal.subject,
        title=f"文生音色试听 · {(body.voice_name or body.voice_description)[:28]}",
        category="voice_audio",
        tags=["voice_design", eff_model, body.language],
        source="playground_saved",
        metadata={
            "model_id": eff_model,
            "runtime_id": runtime.id,
            "voice_description": body.voice_description.strip(),
            "language": body.language,
        },
    )
    created_voice: s.VoiceProfileDTO | None = None
    if body.save_as_voice:
        vname = (body.voice_name or "").strip() or f"设计音色-{body.language.upper()}"
        created_voice = await _voice_store(request).create_voice(
            s.VoiceCreateRequest(
                name=vname[:120],
                description=body.voice_description.strip()[:600],
                voice_type="designed",
                model_id=eff_model,
                language=body.language,
                languages=[body.language] if body.language != "auto" else [],
                reference_asset_id=asset.id,
                reference_text=body.text.strip(),
                design_prompt=body.voice_description.strip(),
                default_params={"speed": body.speed},
                preview_asset_id=asset.id,
                tags=body.voice_tags or ["voice_design", body.language],
            ),
            principal,
        )
    return s.VoiceDesignPreviewResponseDTO(
        asset=asset,
        voice=created_voice,
        model_id=eff_model,
        runtime_id=runtime.id,
        latency_ms=latency_ms,
    )


@router.post("", response_model=s.VoiceProfileDTO, status_code=201)
async def create_voice(
    request: Request,
    body: s.VoiceCreateRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceProfileDTO:
    await _validate_voice_linked_audio_assets(
        request,
        principal,
        reference_asset_id=body.reference_asset_id,
        preview_asset_id=body.preview_asset_id,
    )
    return await _voice_store(request).create_voice(body, principal)


@router.get("/{voice_id}", response_model=s.VoiceProfileDTO)
async def get_voice(
    voice_id: str,
    request: Request,
    _principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceProfileDTO:
    voice = await _voice_store(request).get_voice(voice_id)
    if voice is None:
        raise AppError(
            404, "voice_not_found", f"Voice '{voice_id}' not found", error_type="not_found_error"
        )
    return voice


@router.patch("/{voice_id}", response_model=s.VoiceProfileDTO)
async def update_voice(
    voice_id: str,
    request: Request,
    body: s.VoiceUpdateRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceProfileDTO:
    await _validate_voice_linked_audio_assets(
        request,
        principal,
        reference_asset_id=body.reference_asset_id,
        preview_asset_id=body.preview_asset_id,
    )
    return await _voice_store(request).update_voice(voice_id, body, principal)


@router.delete("/{voice_id}", status_code=204)
async def delete_voice(
    voice_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> Response:
    await _voice_store(request).delete_voice(voice_id, principal)
    return Response(status_code=204)


@router.post("/{voice_id}/preview", response_model=s.VoicePreviewResponseDTO)
async def preview_voice(
    voice_id: str,
    request: Request,
    body: s.VoicePreviewRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoicePreviewResponseDTO:
    """Synthesize a quick audition clip using a saved custom voice profile."""
    if principal.role == "viewer":
        raise AppError(
            403, "permission_denied", "Viewer role cannot create voice audition previews",
            error_type="permission_error",
        )
    voice = await _voice_store(request).get_voice(voice_id)
    if voice is None:
        raise AppError(
            404, "voice_not_found", f"Voice '{voice_id}' not found", error_type="not_found_error"
        )
    if body.save_as_preview:
        await _voice_store(request).assert_writable(voice_id, principal)
    target_model = (body.model_id or voice.model_id or "auto").strip()
    resolved = await resolve_ready_tts_runtime_for_app(
        request.app, model_id=target_model, runtime_id=body.runtime_id
    )
    if resolved is None:
        raise AppError(
            503,
            "tts_runtime_offline",
            f"模型 '{target_model}' 未就绪，请先在「算力池与实例」启动 TTS 运行时。",
            error_type="service_unavailable_error",
        )
    runtime, eff_model = resolved
    await touch_runtime_activity_for_app(request.app, runtime.id)

    raw_params: dict[str, Any] = {"response_format": body.response_format}
    for k, v in (
        ("language", body.language),
        ("speed", body.speed),
        ("instruct", body.instruct),
        ("emotion", body.emotion),
        ("pinyin_overrides", body.pinyin_overrides),
        ("cfg_value", body.cfg_value),
        ("inference_timesteps", body.inference_timesteps),
        ("lora_scale", body.lora_scale),
    ):
        if v is not None:
            raw_params[k] = v
    eff_params, ref_audio, _prof = await resolve_voice_profile_for_synthesis(
        request.app, voice_ref=voice.id, params=raw_params, principal=principal
    )
    settings = cast(Settings, request.app.state.settings)
    db = cast(Database, request.app.state.db)
    extra = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    t0 = time.monotonic()
    with track_runtime_inflight_for_app(request.app, "tts", runtime.id):
        data, _mime, _fn = await dispatch_inference(
            driver_mode=settings.driver_mode,
            db=db,
            kind="audio",
            model_id=eff_model,
            runtime=runtime,
            prompt=body.text.strip(),
            params=eff_params,
            reference_audio=ref_audio,
            tts_transport=cast(httpx.AsyncBaseTransport | None, extra.get("tts_transport")),
            adapter_root=settings.voice_adapters_dir,
        )
    latency_ms = max(1, int((time.monotonic() - t0) * 1000))
    asset = await _asset_store(request).save_bytes(
        data,
        owner_user_id=principal.user_id,
        owner_username=principal.subject,
        title=f"音色试听 · {voice.name}",
        category="voice_audio",
        tags=["voice_preview", voice.id, eff_model],
        source="playground_saved",
        metadata={"voice_id": voice.id, "model_id": eff_model, "runtime_id": runtime.id},
    )
    if body.save_as_preview:
        await _voice_store(request).set_preview_asset(voice.id, asset.id, principal=principal)
    return s.VoicePreviewResponseDTO(
        asset=asset,
        voice_id=voice.id,
        model_id=eff_model,
        runtime_id=runtime.id,
        latency_ms=latency_ms,
    )


@router.post("/{voice_id}/finetune", response_model=s.VoiceFinetuneJobDTO, status_code=202)
async def start_voice_finetune(
    voice_id: str,
    request: Request,
    body: s.VoiceFinetuneCreateRequest,
    principal: AuthPrincipal = Depends(require_permission("playground:use")),
) -> s.VoiceFinetuneJobDTO:
    """Start an async Colab GPU LoRA fine-tuning job for a saved voice profile."""
    return await _finetune_mgr(request).start_finetune(voice_id, body, principal)
