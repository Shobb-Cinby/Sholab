"""Comprehensive tests for Voice Studio, Voice Bank, LoRA Fine-Tuning, Gateway & Voice Workflows."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.db.database import Database
from tests.conftest import (
    REPO_ROOT,
    assert_lf_line_endings,
    create_api_key,
    login_as,
    make_mp4,
    make_png,
    make_wav,
    poll_until_terminal,
    seed_ready_runtime,
    sqlite_data_version,
)


def _load_template_module(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


async def _upload_wav_asset(
    admin_client: httpx.AsyncClient,
    *,
    filename: str = "sample.wav",
    title: str = "Sample Voice Clip",
) -> dict[str, Any]:
    res = await admin_client.post(
        "/api/admin/assets/upload",
        data={"title": title, "category": "voice_audio"},
        files={"file": (filename, make_wav(256), "audio/wav")},
    )
    assert res.status_code == 201, res.text
    return dict(res.json())


async def _seed_llm_runtime(
    db: Database, *, runtime_id: str = "rt_llm_voice_test"
) -> str:
    """Seed a ready LLM runtime with llm_local_port set for multi-stage workflows."""
    await seed_ready_runtime(
        db,
        runtime_id=runtime_id,
        gpu_type="L4",
        models=["qwen3-8b-instruct"],
        instance_mode="single",
        comfy_port=None,
        tts_port=None,
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            "UPDATE runtimes SET llm_local_port = 39250 WHERE id = ?",
            (runtime_id,),
        )
    return runtime_id


# ---------------------------------------------------------------------------
# 1. Colab templates LF line endings, manifest resolution, Kokoro routing
# ---------------------------------------------------------------------------


def test_colab_tts_templates_lf_and_worker_helpers() -> None:
    """Verify LF line endings, multilingual Kokoro routing, manifest mapping & background warmup."""
    assert_lf_line_endings(
        [
            REPO_ROOT / "colab_templates" / "tts_worker.py",
            REPO_ROOT / "colab_templates" / "tts_finetune.py",
            REPO_ROOT / "colab_templates" / "bootstrap_gpu.py",
        ]
    )

    tw = _load_template_module("cms_test_tts_worker_v2", "colab_templates/tts_worker.py")
    assert tw._resolve_kokoro_voice_and_lang("ef_dora", "auto")[1] == "e"
    assert tw._resolve_kokoro_voice_and_lang("ff_siwis", "auto")[1] == "f"
    assert tw._resolve_kokoro_voice_and_lang("pf_dora", "auto")[1] == "p"
    assert tw._resolve_kokoro_voice_and_lang("zf_xiaoxiao", "auto")[1] == "z"
    assert tw._resolve_kokoro_voice_and_lang("af_heart", "auto")[1] == "a"
    assert tw._resolve_kokoro_voice_and_lang("default", "es") == ("ef_dora", "e")
    assert tw._resolve_kokoro_voice_and_lang("default", "fr") == ("ff_siwis", "f")
    assert tw._resolve_kokoro_voice_and_lang("default", "pt") == ("pf_dora", "p")

    # Manifest custom model ID resolution
    tw._register_manifest_specs(
        [
            {"id": "voxcpm2-2b-48khz-tts", "hf_repo": "openbmb/VoxCPM2"},
            {"id": "omnivoice-0.6b-fp16", "hf_repo": "k2-fsa/OmniVoice"},
        ]
    )
    assert tw._normalize_model("voxcpm2-2b-48khz-tts") == "voxcpm2"
    assert tw._normalize_model("omnivoice-0.6b-fp16") == "omnivoice"
    assert tw._normalize_model("qwen3-tts") == "qwen3-tts"
    assert tw._normalize_model("kokoro-82m") == "kokoro-82m"

    # Non-blocking background warmup returns 200 status=warming immediately
    client = TestClient(tw.app)
    resp = client.post(
        "/internal/warmup",
        json={"models": ["qwen3-tts"], "background": True},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] in ("warming", "ok")

    # Bootstrap TTS manifest parsing & backend inference
    bg = _load_template_module("cms_test_bootstrap_tts", "colab_templates/bootstrap_gpu.py")
    backends = bg._infer_tts_backends(
        ["qwen3-tts", "voxcpm2-2b-48khz-tts", "omnivoice-0.6b-fp16", "kokoro-82m"],
        [
            {"id": "voxcpm2-2b-48khz-tts", "hf_repo": "openbmb/VoxCPM2", "engine": "tts"},
            {"id": "omnivoice-0.6b-fp16", "hf_repo": "k2-fsa/OmniVoice", "engine": "tts"},
        ],
    )
    assert {"qwen3-tts", "voxcpm2", "omnivoice", "kokoro-82m"}.issubset(backends)


# ---------------------------------------------------------------------------
# 2. Voice Catalog & Read-Only GET Invariant
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_catalog_multilingual_and_readonly_gets(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """GET /api/admin/voices and GET /v1/audio/voices list EN/ES/DE/FR/PT & perform 0 DB writes."""
    api_key = await create_api_key(admin_client, name="voice-ro-key")
    db_path = app.state.settings.db_path

    # Warm catalog first so initial state is settled
    r0 = await admin_client.get("/api/admin/voices")
    assert r0.status_code == 200, r0.text
    catalog = r0.json()
    lang_codes = {item["code"] for item in catalog["languages"]}
    assert {"en", "es", "de", "fr", "pt", "zh", "ja", "ko"}.issubset(lang_codes)
    native_models = {nv["model"] for nv in catalog["native_voices"]}
    assert "qwen3-tts" in native_models
    assert "kokoro-82m" in native_models

    # Language filter check for Spanish (ES) and German (DE)
    r_es = await admin_client.get("/api/admin/voices?language=es")
    assert r_es.status_code == 200
    assert any(nv["id"] == "ef_dora" for nv in r_es.json()["native_voices"])
    r_de = await admin_client.get("/api/admin/voices?language=de")
    assert r_de.status_code == 200
    assert any(nv["model"] == "qwen3-tts" for nv in r_de.json()["native_voices"])
    assert not any(nv["model"] == "kokoro-82m" for nv in r_de.json()["native_voices"])

    # Strict read-only GET invariant
    before = sqlite_data_version(db_path)
    assert (await admin_client.get("/api/admin/voices")).status_code == 200
    assert (await admin_client.get("/api/admin/voices/finetune-jobs")).status_code == 200
    r_v1 = await admin_client.get(
        "/v1/audio/voices", headers={"Authorization": f"Bearer {api_key}"}
    )
    assert r_v1.status_code == 200
    assert len(r_v1.json()["voices"]) > 10
    after = sqlite_data_version(db_path)
    assert before == after, f"GET voice endpoints mutated SQLite: {before} -> {after}"


# ---------------------------------------------------------------------------
# 3. Voice Bank CRUD, Voice Design Preview, Audition Preview & RBAC
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_bank_crud_design_preview_and_rbac(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Verify CRUD, design-preview lock, audition preview, invalid asset rejection & RBAC."""
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_bank_01",
        gpu_type="T4",
        models=["qwen3-tts", "voxcpm2"],
        instance_mode="multi",
        comfy_port=None,
        tts_port=39211,
    )
    api_key = await create_api_key(admin_client, name="voice-rbac-key")

    # Bearer sk-colab-* must be rejected on /api/admin/voices
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as bearer_client:
        r_forbid = await bearer_client.get(
            "/api/admin/voices", headers={"Authorization": f"Bearer {api_key}"}
        )
        assert r_forbid.status_code == 403

    # Upload WAV and PNG assets
    wav_asset = await _upload_wav_asset(admin_client, filename="es_host.wav", title="ES Host")
    png_res = await admin_client.post(
        "/api/admin/assets/upload",
        data={"title": "Not Audio"},
        files={"file": ("not_audio.png", make_png(), "image/png")},
    )
    assert png_res.status_code == 201
    png_asset = png_res.json()

    # Non-audio reference asset must be rejected with 400
    r_bad_ref = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "Bad Ref Voice",
            "voice_type": "cloned",
            "model_id": "qwen3-tts",
            "reference_asset_id": png_asset["id"],
        },
    )
    assert r_bad_ref.status_code == 400

    # Create cloned voice
    r_create = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "Madrid Podcast Host",
            "description": "Warm Spanish voice",
            "voice_type": "cloned",
            "model_id": "qwen3-tts",
            "language": "es",
            "languages": ["es", "en"],
            "reference_asset_id": wav_asset["id"],
            "reference_text": "Hola amigos, bienvenidos al programa.",
            "default_params": {"speed": 1.05, "emotion": "warm"},
            "tags": ["es", "podcast"],
        },
    )
    assert r_create.status_code == 201, r_create.text
    voice = r_create.json()
    assert voice["id"].startswith("voc_")
    assert voice["voice_type"] == "cloned"
    assert voice["reference_asset_id"] == wav_asset["id"]

    # Read & Filter
    r_get = await admin_client.get(f"/api/admin/voices/{voice['id']}")
    assert r_get.status_code == 200
    assert r_get.json()["name"] == "Madrid Podcast Host"
    r_search = await admin_client.get("/api/admin/voices?q=Madrid&voice_type=cloned")
    assert r_search.status_code == 200
    assert any(v["id"] == voice["id"] for v in r_search.json()["custom_voices"])

    # Update
    r_patch = await admin_client.patch(
        f"/api/admin/voices/{voice['id']}",
        json={"description": "Updated studio host", "default_params": {"speed": 1.1}},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["description"] == "Updated studio host"
    assert r_patch.json()["default_params"]["speed"] == 1.1

    # Audition preview saves preview asset
    r_prev = await admin_client.post(
        f"/api/admin/voices/{voice['id']}/preview",
        json={"text": "Hola mundo en alta definición.", "language": "es", "save_as_preview": True},
    )
    assert r_prev.status_code == 200, r_prev.text
    prev_body = r_prev.json()
    assert prev_body["asset"]["kind"] == "audio"
    r_get2 = await admin_client.get(f"/api/admin/voices/{voice['id']}")
    assert r_get2.json()["preview_asset_id"] == prev_body["asset"]["id"]

    # Instant Voice Design preview + lock into Voice Bank
    r_des = await admin_client.post(
        "/api/admin/voices/design-preview",
        json={
            "model_id": "qwen3-tts",
            "text": "Guten Abend und herzlich willkommen.",
            "voice_description": "Articulate German baritone news anchor, calm studio tone",
            "language": "de",
            "speed": 1.0,
            "save_as_voice": True,
            "voice_name": "Berlin Anchor DE",
            "voice_tags": ["de", "news"],
        },
    )
    assert r_des.status_code == 200, r_des.text
    des_body = r_des.json()
    assert des_body["asset"]["kind"] == "audio"
    assert des_body["voice"] is not None
    assert des_body["voice"]["voice_type"] == "designed"
    assert des_body["voice"]["reference_asset_id"] == des_body["asset"]["id"]
    designed_id = des_body["voice"]["id"]

    # RBAC: viewer user can GET /api/admin/voices (with playground:use) but cannot mutate
    r_user = await admin_client.post(
        "/api/admin/users",
        json={
            "username": "voice_viewer",
            "password": "viewer-password-2026!",
            "role": "viewer",
            "permissions": ["fleet:read", "playground:use"],
        },
    )
    assert r_user.status_code == 201, r_user.text
    async with login_as(app, "voice_viewer", "viewer-password-2026!") as viewer_client:
        assert (await viewer_client.get("/api/admin/voices")).status_code == 200
        assert (
            await viewer_client.post(
                "/api/admin/voices",
                json={"name": "Blocked", "voice_type": "preset_alias", "model_id": "qwen3-tts"},
            )
        ).status_code == 403
        assert (
            await viewer_client.patch(
                f"/api/admin/voices/{voice['id']}", json={"name": "Nope"}
            )
        ).status_code == 403
        assert (await viewer_client.delete(f"/api/admin/voices/{voice['id']}")).status_code == 403
        assert (
            await viewer_client.post(
                f"/api/admin/voices/{voice['id']}/finetune",
                json={"model_id": "qwen3-tts", "samples": [{"asset_id": wav_asset["id"]}]},
            )
        ).status_code == 403

    # Delete both voices cleanly
    assert (await admin_client.delete(f"/api/admin/voices/{voice['id']}")).status_code == 204
    assert (await admin_client.delete(f"/api/admin/voices/{designed_id}")).status_code == 204
    assert (await admin_client.get(f"/api/admin/voices/{voice['id']}")).status_code == 404


# ---------------------------------------------------------------------------
# 4. OpenAI Audio Gateway (/v1/audio/{speech,clone,design,voices} & /instances/*)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_audio_speech_clone_design_and_instances(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Verify /v1/audio/{speech,clone,design} + saved voc_* resolution + SSRF guard + instances."""
    rt_id = await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_gw_01",
        gpu_type="L4",
        models=["qwen3-tts", "voxcpm2", "kokoro-82m"],
        instance_mode="multi",
        comfy_port=None,
        tts_port=39212,
    )
    api_key = await create_api_key(admin_client, name="voice-gw-key")
    headers = {"Authorization": f"Bearer {api_key}"}

    # Create a cloned Voice Profile to reference via voice="voc_*"
    wav_asset = await _upload_wav_asset(admin_client, filename="fr_ref.wav", title="FR Ref")
    v_res = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "Paris Narrator",
            "voice_type": "cloned",
            "model_id": "qwen3-tts",
            "language": "fr",
            "reference_asset_id": wav_asset["id"],
            "reference_text": "Bonjour tout le monde.",
        },
    )
    assert v_res.status_code == 201
    voc_id = v_res.json()["id"]

    # /v1/audio/speech with voc_* voice ID
    r_speech = await admin_client.post(
        "/v1/audio/speech",
        headers=headers,
        json={
            "model": "qwen3-tts",
            "input": "Bonsoir à tous, bienvenue dans notre studio multilingue.",
            "voice": voc_id,
            "language": "fr",
            "response_format": "wav",
            "speed": 1.0,
            "cfg_value": 2.0,
        },
    )
    assert r_speech.status_code == 200, r_speech.text
    assert r_speech.headers["content-type"].startswith("audio/wav")
    assert r_speech.content.startswith(b"RIFF")
    assert r_speech.headers.get("x-job-id")

    # /v1/audio/clone with multipart file + reference_text + language
    r_clone = await admin_client.post(
        "/v1/audio/clone",
        headers=headers,
        data={
            "model": "voxcpm2",
            "input": "Olá pessoal, esta é uma demonstração de clonagem de voz.",
            "language": "pt",
            "reference_text": "Olá, esta é a minha voz de referência.",
            "cfg_value": "2.2",
            "inference_timesteps": "10",
            "response_format": "wav",
        },
        files={"reference_audio": ("pt_ref.wav", make_wav(256), "audio/wav")},
    )
    assert r_clone.status_code == 200, r_clone.text
    assert r_clone.content.startswith(b"RIFF")

    # /v1/audio/clone SSRF guard on private IP audio_url
    r_ssrf = await admin_client.post(
        "/v1/audio/clone",
        headers=headers,
        data={
            "model": "qwen3-tts",
            "input": "test",
            "audio_url": "http://127.0.0.1:8080/internal.wav",
        },
    )
    assert r_ssrf.status_code == 400

    # /v1/audio/design
    r_design = await admin_client.post(
        "/v1/audio/design",
        headers=headers,
        json={
            "model": "qwen3-tts",
            "input": "Welcome to the multilingual voice broadcast.",
            "voice_description": "Crisp English female podcast host with warm energy",
            "language": "en",
            "response_format": "wav",
        },
    )
    assert r_design.status_code == 200, r_design.text
    assert r_design.content.startswith(b"RIFF")

    # Instance-scoped /instances/{id}/v1/audio/*
    r_iv = await admin_client.get(f"/instances/{rt_id}/v1/audio/voices", headers=headers)
    assert r_iv.status_code == 200
    assert any(v["id"] == voc_id for v in r_iv.json()["voices"])

    r_is = await admin_client.post(
        f"/instances/{rt_id}/v1/audio/speech",
        headers=headers,
        json={
            "model": "kokoro-82m", "input": "Hello world!", "voice": "af_heart", "language": "en"
        },
    )
    assert r_is.status_code == 200, r_is.text

    r_ic = await admin_client.post(
        f"/instances/{rt_id}/v1/audio/clone",
        headers=headers,
        data={"model": "qwen3-tts", "input": "Instance clone test", "language": "en"},
        files={"reference_audio": ("ref.wav", make_wav(128), "audio/wav")},
    )
    assert r_ic.status_code == 200, r_ic.text

    r_id = await admin_client.post(
        f"/instances/{rt_id}/v1/audio/design",
        headers=headers,
        json={
            "model": "qwen3-tts",
            "input": "Instance design test",
            "voice_description": "Deep calm narrator",
            "language": "en",
        },
    )
    assert r_id.status_code == 200, r_id.text


# ---------------------------------------------------------------------------
# 5. LoRA Fine-Tuning Full Lifecycle & Adapter Persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_lora_finetune_lifecycle_and_cleanup(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Start LoRA fine-tuning, wait until ready, verify adapter archive, speech & delete cleanup."""
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_lora_01",
        gpu_type="L4",
        models=["qwen3-tts"],
        instance_mode="single",
        comfy_port=None,
        tts_port=39213,
    )
    a1 = await _upload_wav_asset(admin_client, filename="clip1.wav", title="Clip 1")
    a2 = await _upload_wav_asset(admin_client, filename="clip2.wav", title="Clip 2")

    v_res = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "Brand Spokesperson LoRA",
            "voice_type": "cloned",
            "model_id": "qwen3-tts",
            "language": "en",
            "reference_asset_id": a1["id"],
        },
    )
    assert v_res.status_code == 201
    voice_id = v_res.json()["id"]

    # Launch LoRA fine-tune job
    r_ft = await admin_client.post(
        f"/api/admin/voices/{voice_id}/finetune",
        json={
            "model_id": "qwen3-tts",
            "language": "en",
            "samples": [
                {"asset_id": a1["id"], "text": "Hello from clip one."},
                {"asset_id": a2["id"], "text": "Welcome to clip two."},
            ],
            "epochs": 3,
            "learning_rate": 1e-4,
            "lora_rank": 16,
            "lora_alpha": 32,
            "auto_transcribe": False,
        },
    )
    assert r_ft.status_code == 202, r_ft.text
    job = r_ft.json()
    assert job["id"].startswith("vft_")
    assert job["voice_id"] == voice_id

    # Poll until completed
    final_job = await poll_until_terminal(
        admin_client, f"/api/admin/voices/finetune-jobs/{job['id']}", timeout_sec=10.0
    )
    assert final_job["status"] == "succeeded", final_job
    assert final_job["adapter_size_bytes"] > 0

    # Verify voice profile promoted to finetuned + ready with persisted .zip adapter
    r_v = await admin_client.get(f"/api/admin/voices/{voice_id}")
    assert r_v.status_code == 200
    v_after = r_v.json()
    assert v_after["voice_type"] == "finetuned"
    assert v_after["lora_status"] == "ready"
    assert v_after["lora_size_bytes"] > 0
    adapter_path = Path(app.state.settings.voice_adapters_dir) / f"{voice_id}.zip"
    assert adapter_path.is_file()

    # Synthesize speech using the LoRA voice via /v1/audio/speech
    r_sp = await admin_client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen3-tts",
            "input": "Testing the newly fine-tuned LoRA brand voice.",
            "voice": voice_id,
            "language": "en",
            "lora_scale": 1.15,
        },
    )
    assert r_sp.status_code == 200, r_sp.text
    assert r_sp.content.startswith(b"RIFF")

    # Deleting the voice removes the persisted adapter file
    assert (await admin_client.delete(f"/api/admin/voices/{voice_id}")).status_code == 204
    assert not adapter_path.exists()


# ---------------------------------------------------------------------------
# 6. Built-in Voice Workflows, Launch-Plan TTS Readiness & Multi-Mode Runner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_workflows_seeded_launch_plan_and_execution(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Verify all 6 built-in voice workflows, TTS launch plan, and end-to-end execution."""
    r_list = await admin_client.get("/api/admin/workflows")
    assert r_list.status_code == 200, r_list.text
    by_id = {w["id"]: w for w in r_list.json()["items"]}
    expected_ids = {
        "tpl-tts-multilingual-dub",
        "tpl-tts-voice-clone-dub",
        "tpl-tts-voice-design",
        "tpl-llm-to-multilingual-dub",
        "tpl-tts-dialogue-script",
        "tpl-video-redub-multilingual",
    }
    assert expected_ids.issubset(by_id.keys())
    assert by_id["tpl-tts-multilingual-dub"]["category"] == "audio"
    assert by_id["tpl-tts-multilingual-dub"]["needs_tts_runtime"] is True

    # Before any TTS runtime is ready -> launch plan reports missing TTS runtime + recommendation
    r_plan0 = await admin_client.post("/api/admin/workflows/tpl-tts-multilingual-dub/launch-plan")
    assert r_plan0.status_code == 200, r_plan0.text
    plan0 = r_plan0.json()
    assert plan0["needs_tts_runtime"] is True
    assert plan0["has_ready_tts_runtime"] is False
    assert plan0["all_ready"] is False
    assert len(plan0["recommended_launches"]) >= 1

    # Seed ready TTS + LLM runtimes
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_wf_01",
        gpu_type="T4",
        models=["qwen3-tts", "voxcpm2"],
        instance_mode="multi",
        comfy_port=None,
        tts_port=39214,
    )
    await _seed_llm_runtime(app.state.db, runtime_id="rt_llm_wf_01")

    r_plan1 = await admin_client.post("/api/admin/workflows/tpl-tts-multilingual-dub/launch-plan")
    assert r_plan1.status_code == 200
    plan1 = r_plan1.json()
    assert plan1["needs_tts_runtime"] is True
    assert plan1["has_ready_tts_runtime"] is True
    assert plan1["all_ready"] is True

    # Upload audio & video assets for clone & redub workflows
    wav_asset = await _upload_wav_asset(admin_client, filename="clone_src.wav", title="Clone Src")
    vid_res = await admin_client.post(
        "/api/admin/assets/upload",
        data={"title": "Source Clip"},
        files={"file": ("clip.mp4", make_mp4(), "video/mp4")},
    )
    assert vid_res.status_code == 201
    vid_asset = vid_res.json()

    # Create a custom voice to pass into dubbing & dialogue workflows
    v_res = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "Workflow Guest DE",
            "voice_type": "cloned",
            "model_id": "qwen3-tts",
            "language": "de",
            "reference_asset_id": wav_asset["id"],
        },
    )
    assert v_res.status_code == 201
    voc_id = v_res.json()["id"]

    # (a) Multilingual dubbing workflow with voc_*
    run1 = await admin_client.post(
        "/api/admin/workflows/tpl-tts-multilingual-dub/run",
        json={
            "inputs": {
                "text": "Hola mundo, probando el flujo de doblaje multilingüe.",
                "voice": voc_id,
                "language": "es",
                "speed": 1.0,
            }
        },
    )
    assert run1.status_code == 202, run1.text
    res1 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run1.json()['id']}", timeout_sec=10.0
    )
    assert res1["status"] == "succeeded", res1
    assert any(o.get("kind") == "audio" for o in res1["output_assets"])

    # (b) Voice clone dubbing workflow
    run2 = await admin_client.post(
        "/api/admin/workflows/tpl-tts-voice-clone-dub/run",
        json={
            "inputs": {
                "ref_audio": wav_asset["id"],
                "reference_text": "Original voice line.",
                "text": "Cloned French voice line.",
                "language": "fr",
            }
        },
    )
    assert run2.status_code == 202, run2.text
    res2 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run2.json()['id']}", timeout_sec=10.0
    )
    assert res2["status"] == "succeeded", res2

    # (c) Voice design workflow
    run3 = await admin_client.post(
        "/api/admin/workflows/tpl-tts-voice-design/run",
        json={
            "inputs": {
                "voice_description": "Warm Portuguese documentary narrator",
                "text": "Bem-vindos ao estúdio de voz.",
                "language": "pt",
            }
        },
    )
    assert run3.status_code == 202, run3.text
    res3 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run3.json()['id']}", timeout_sec=10.0
    )
    assert res3["status"] == "succeeded", res3

    # (d) Multi-speaker dialogue script workflow (uses concat_audio)
    run4 = await admin_client.post(
        "/api/admin/workflows/tpl-tts-dialogue-script/run",
        json={
            "inputs": {
                "script": "[Host] Welcome everyone!\n[Guest] Guten Tag, freut mich sehr!",
                "speaker_map": json.dumps({"Host": "Ryan", "Guest": voc_id}),
                "language": "auto",
                "pause_ms": 250,
            }
        },
    )
    assert run4.status_code == 202, run4.text
    res4 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run4.json()['id']}", timeout_sec=10.0
    )
    assert res4["status"] == "succeeded", res4
    assert any(o.get("kind") == "audio" for o in res4["output_assets"])

    # (e) Video redubbing workflow with mix_bgm
    run5 = await admin_client.post(
        "/api/admin/workflows/tpl-video-redub-multilingual/run",
        json={
            "inputs": {
                "video": vid_asset["id"],
                "text": "Introducing our next-generation voice pipeline.",
                "voice": "Ryan",
                "language": "en",
                "audio_mix_mode": "mix_bgm",
            }
        },
    )
    assert run5.status_code == 202, run5.text
    res5 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run5.json()['id']}", timeout_sec=10.0
    )
    assert res5["status"] == "succeeded", res5
    assert any(o.get("kind") == "video" for o in res5["output_assets"])

    # (f) LLM script -> multilingual TTS dubbing workflow
    run6 = await admin_client.post(
        "/api/admin/workflows/tpl-llm-to-multilingual-dub/run",
        json={
            "inputs": {
                "source_text": "欢迎来到全新的多语种配音工坊。",
                "target_language": "en",
                "voice": "Ryan",
                "tone": "energetic",
            }
        },
    )
    assert run6.status_code == 202, run6.text
    res6 = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{run6.json()['id']}", timeout_sec=10.0
    )
    assert res6["status"] == "succeeded", res6
    assert any(o.get("kind") == "audio" for o in res6["output_assets"])
