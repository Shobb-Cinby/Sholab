"""Tests for multi-speaker / movie voice extraction, rematching, local trim & LoRA export."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tests.conftest import (
    REPO_ROOT,
    assert_lf_line_endings,
    create_api_key,
    login_as,
    make_mp4,
    make_wav,
    poll_until_terminal,
    seed_ready_runtime,
    sqlite_data_version,
)


def _load_extract_module() -> Any:
    path = REPO_ROOT / "colab_templates" / "tts_extract.py"
    spec = importlib.util.spec_from_file_location("cms_test_tts_extract", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cms_test_tts_extract"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tts_extract_lf_clustering_scoring_and_path_security(tmp_path: Path) -> None:
    """Verify LF line endings, path containment, speaker clustering, quality scoring & VAD split."""
    assert_lf_line_endings([REPO_ROOT / "colab_templates" / "tts_extract.py"])
    mod = _load_extract_module()

    # Safe Google Drive path resolution + traversal rejection
    drive_root = tmp_path / "MyDrive"
    movie_dir = drive_root / "ColabStudio" / "workspace"
    movie_dir.mkdir(parents=True)
    ep = movie_dir / "sample_dialogue.mp4"
    ep.write_bytes(b"fake-mkv")
    bad_ext = movie_dir / "script.exe"
    bad_ext.write_bytes(b"bad")

    resolved = mod.resolve_safe_gdrive_path(
        "ColabStudio/workspace/sample_dialogue.mp4", allowed_roots=(drive_root,)
    )
    assert resolved == ep.resolve()

    with pytest.raises(ValueError):
        mod.resolve_safe_gdrive_path("../../etc/passwd", allowed_roots=(drive_root,))
    with pytest.raises(ValueError):
        mod.resolve_safe_gdrive_path(
            "ColabStudio/workspace/script.exe", allowed_roots=(drive_root,)
        )

    # Speaker clustering: 2 distinct speakers should cleanly split into 2 clusters
    embs = [
        [0.98, 0.15, 0.02, 0.01],
        [0.96, 0.22, 0.04, 0.02],
        [0.97, 0.18, 0.03, 0.01],
        [0.04, 0.05, 0.96, 0.21],
        [0.02, 0.03, 0.98, 0.16],
        [0.05, 0.04, 0.95, 0.24],
    ]
    labels, margins = mod.cluster_speaker_embeddings(embs)
    assert len(set(labels)) == 2
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]
    assert all(m > 0.2 for m in margins)

    # Single-speaker embeddings stay as 1 cluster
    single_labels, _ = mod.cluster_speaker_embeddings(embs[:3])
    assert set(single_labels) == {0}

    # Quality scoring & overlap flag
    q_clean, ov_clean = mod.score_segment_quality(
        duration_sec=6.0, snr_db=20.0, no_speech_prob=0.02, cluster_margin=0.30
    )
    q_noisy, ov_noisy = mod.score_segment_quality(
        duration_sec=4.0, snr_db=0.5, no_speech_prob=0.45, cluster_margin=0.02
    )
    assert q_clean >= 85.0 and ov_clean is False
    assert ov_noisy is True and q_noisy < q_clean

    # VAD refinement splits long segments & drops micro-fragments
    long_words = [
        {"word": f" w{i}", "start": float(i), "end": float(i) + 0.7} for i in range(18)
    ]
    refined = mod.refine_vad_segments(
        [
            {"start": 0.0, "end": 0.6, "text": "uh", "no_speech_prob": 0.1},
            {
                "start": 1.0, "end": 19.0, "text": "long",
                "no_speech_prob": 0.05, "words": long_words,
            },
        ]
    )
    assert len(refined) >= 2
    assert all((s["end"] - s["start"]) >= 1.2 for s in refined)


@pytest.mark.asyncio
async def test_voice_extract_gpu_pipeline_rematch_commit_clone_and_lora(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Full pipeline: upload -> GPU mock extract -> 0-DB GET -> rematch -> clone -> LoRA train."""
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_extract_01",
        gpu_type="L4",
        models=["qwen3-tts", "voxcpm2"],
        instance_mode="multi",
        comfy_port=None,
        tts_port=39220,
    )

    r_start = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={
            "title": "Movie Ep01 Scene",
            "separation_mode": "studio",
            "dereverb": "true",
            "language": "en",
            "num_speakers": "0",
        },
        files={"media_file": ("scene_ep01.wav", make_wav(512), "audio/wav")},
    )
    assert r_start.status_code == 202, r_start.text
    job = r_start.json()
    assert job["id"].startswith("vex_")

    done = await poll_until_terminal(
        admin_client, f"/api/admin/voices/extract-jobs/{job['id']}", timeout_sec=10.0
    )
    assert done["status"] == "succeeded", done
    assert len(done["speakers"]) == 2
    assert len(done["segments"]) == 4
    assert done["vocals_url"] is not None

    # Strictly read-only GET invariant across list, detail & segment audio
    db_path = app.state.settings.db_path
    before = sqlite_data_version(db_path)
    assert (await admin_client.get("/api/admin/voices/extract-jobs")).status_code == 200
    r_det = await admin_client.get(f"/api/admin/voices/extract-jobs/{job['id']}")
    assert r_det.status_code == 200
    r_aud = await admin_client.get(done["segments"][0]["audio_url"])
    assert r_aud.status_code == 200
    assert r_aud.content.startswith(b"RIFF")
    r_voc = await admin_client.get(done["vocals_url"])
    assert r_voc.status_code == 200
    assert r_voc.content.startswith(b"RIFF")
    after = sqlite_data_version(db_path)
    assert before == after, f"GET extraction endpoints wrote SQLite: {before} -> {after}"

    # Zero-GPU instant voiceprint rematch against SPEAKER_01 (seg_001)
    r_rematch = await admin_client.post(
        f"/api/admin/voices/extract-jobs/{job['id']}/rematch",
        json={"anchor_segment_id": "seg_001", "similarity_threshold": 0.70},
    )
    assert r_rematch.status_code == 200, r_rematch.text
    rematched = r_rematch.json()
    assert rematched["has_anchor"] is True
    assert rematched["speakers"][0]["speaker_id"] == "SPEAKER_01"
    seg1 = next(s for s in rematched["segments"] if s["id"] == "seg_001")
    assert seg1["anchor_similarity"] >= 0.99

    # Commit action 1: create_cloned_voice with edited transcript overrides
    r_clone = await admin_client.post(
        f"/api/admin/voices/extract-jobs/{job['id']}/commit",
        json={
            "action": "create_cloned_voice",
            "segment_ids": ["seg_000", "seg_002"],
            "text_overrides": [{"segment_id": "seg_000", "text": "Edited lead line one."}],
            "voice_name": "Hero Baritone EN",
            "model_id": "qwen3-tts",
            "language": "en",
        },
    )
    assert r_clone.status_code == 200, r_clone.text
    clone_res = r_clone.json()
    assert clone_res["voice"] is not None
    voc_id = clone_res["voice"]["id"]
    assert voc_id.startswith("voc_")
    assert "Edited lead line one." in clone_res["merged_text"]

    # Newly created cloned voice works immediately in OpenAI /v1/audio/speech
    r_sp = await admin_client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen3-tts",
            "input": "Speaking with the extracted movie character voice!",
            "voice": voc_id,
            "language": "en",
        },
    )
    assert r_sp.status_code == 200, r_sp.text
    assert r_sp.content.startswith(b"RIFF")

    # Commit action 2: export_lora_dataset -> feed directly into LoRA fine-tuning
    r_lora_exp = await admin_client.post(
        f"/api/admin/voices/extract-jobs/{job['id']}/commit",
        json={
            "action": "export_lora_dataset",
            "segment_ids": ["seg_000", "seg_002"],
            "target_voice_id": voc_id,
            "voice_name": "Hero Baritone EN",
        },
    )
    assert r_lora_exp.status_code == 200, r_lora_exp.text
    exp_body = r_lora_exp.json()
    assert len(exp_body["lora_samples"]) == 2
    assert exp_body["lora_samples"][0]["text"] == "Edited lead line one."

    r_ft = await admin_client.post(
        f"/api/admin/voices/{voc_id}/finetune",
        json={
            "model_id": "qwen3-tts",
            "language": "en",
            "samples": exp_body["lora_samples"],
            "epochs": 2,
            "auto_transcribe": False,
        },
    )
    assert r_ft.status_code == 202, r_ft.text
    ft_done = await poll_until_terminal(
        admin_client, f"/api/admin/voices/finetune-jobs/{r_ft.json()['id']}", timeout_sec=10.0
    )
    assert ft_done["status"] == "succeeded", ft_done


@pytest.mark.asyncio
async def test_voice_extract_local_trim_no_gpu_gdrive_rbac_and_workflow(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Verify no-GPU local_trim, GDrive path validation, RBAC 403s, delete & character workflow."""
    # Without any ready TTS GPU: studio mode -> 503; local_trim -> 202 + succeeds via VPS ffmpeg
    r_503 = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={"separation_mode": "studio"},
        files={"media_file": ("clip.wav", make_wav(2048), "audio/wav")},
    )
    assert r_503.status_code == 503

    r_local = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={
            "title": "Local VPS Trim Clip",
            "separation_mode": "local_trim",
            "start_sec": "0.0",
            "end_sec": "0.1",
            "language": "es",
        },
        files={"media_file": ("clip.wav", make_wav(4096), "audio/wav")},
    )
    assert r_local.status_code == 202, r_local.text
    local_done = await poll_until_terminal(
        admin_client, f"/api/admin/voices/extract-jobs/{r_local.json()['id']}", timeout_sec=10.0
    )
    assert local_done["status"] == "succeeded", local_done
    assert local_done["separation_engine"] == "vps_ffmpeg_local_trim"
    assert len(local_done["segments"]) == 1

    # GDrive path traversal rejected with 400; GDrive on local_trim rejected with 400
    r_trav = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={"separation_mode": "studio", "gdrive_relpath": "../etc/passwd"},
    )
    assert r_trav.status_code == 400
    r_lg = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={"separation_mode": "local_trim", "gdrive_relpath": "workspace/sample_dialogue.mp4"},
    )
    assert r_lg.status_code == 400

    # Seed ready TTS + LLM runtimes for GDrive path test + character dubbing workflow
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_tts_gd_01",
        gpu_type="L4",
        models=["qwen3-tts"],
        instance_mode="single",
        comfy_port=None,
        tts_port=39221,
    )
    await seed_ready_runtime(
        app.state.db,
        runtime_id="rt_llm_gd_01",
        gpu_type="L4",
        models=["qwen3-8b-instruct"],
        instance_mode="single",
        comfy_port=None,
        tts_port=None,
    )
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE runtimes SET llm_local_port = 39251 WHERE id = 'rt_llm_gd_01'"
        )

    r_gd = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={
            "title": "GDrive 4K Movie",
            "separation_mode": "fast",
            "gdrive_relpath": "ColabStudio/workspace/movies/sample_dialogue.mp4",
        },
    )
    assert r_gd.status_code == 202, r_gd.text
    gd_done = await poll_until_terminal(
        admin_client, f"/api/admin/voices/extract-jobs/{r_gd.json()['id']}", timeout_sec=10.0
    )
    assert gd_done["status"] == "succeeded"
    assert gd_done["source_kind"] == "gdrive"

    # RBAC: Bearer sk-colab-* rejected with 403; viewer blocked from mutations
    api_key = await create_api_key(admin_client, name="extract-rbac-key")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as bearer_client:
        assert (
            await bearer_client.get(
                "/api/admin/voices/extract-jobs",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        ).status_code == 403

    r_u = await admin_client.post(
        "/api/admin/users",
        json={
            "username": "extract_viewer",
            "password": "viewer-password-2026!",
            "role": "viewer",
            "permissions": ["fleet:read", "playground:use"],
        },
    )
    assert r_u.status_code == 201
    async with login_as(app, "extract_viewer", "viewer-password-2026!") as viewer:
        assert (await viewer.get("/api/admin/voices/extract-jobs")).status_code == 200
        assert (
            await viewer.post(
                "/api/admin/voices/extract-jobs",
                data={"separation_mode": "local_trim"},
                files={"media_file": ("a.wav", make_wav(256), "audio/wav")},
            )
        ).status_code == 403
        assert (
            await viewer.post(
                f"/api/admin/voices/extract-jobs/{gd_done['id']}/rematch",
                json={"anchor_segment_id": "seg_000"},
            )
        ).status_code == 403
        assert (
            await viewer.post(
                f"/api/admin/voices/extract-jobs/{gd_done['id']}/commit",
                json={"action": "save_clips_only", "segment_ids": ["seg_000"]},
            )
        ).status_code == 403
        assert (
            await viewer.delete(f"/api/admin/voices/extract-jobs/{gd_done['id']}")
        ).status_code == 403

    # Delete removes disk folder cleanly
    job_dir = Path(app.state.settings.voice_extracts_dir) / local_done["id"]
    assert job_dir.is_dir()
    assert (
        await admin_client.delete(f"/api/admin/voices/extract-jobs/{local_done['id']}")
    ).status_code == 204
    assert not job_dir.exists()

    # Verify new built-in character dubbing workflow executes cleanly
    vid = await admin_client.post(
        "/api/admin/assets/upload",
        data={"title": "Movie Scene"},
        files={"file": ("scene.mp4", make_mp4(), "video/mp4")},
    )
    assert vid.status_code == 201
    r_wf = await admin_client.post(
        "/api/admin/workflows/tpl-video-character-clone-dub/run",
        json={
            "inputs": {
                "video": vid.json()["id"],
                "source_text": "我们不能等到天亮，整座城市都在盯着我们。",
                "target_language": "es",
                "voice": "Ryan",
                "tone": "Tense baritone",
                "audio_mix_mode": "mix_bgm",
            }
        },
    )
    assert r_wf.status_code == 202, r_wf.text
    wf_done = await poll_until_terminal(
        admin_client, f"/api/admin/workflows/runs/{r_wf.json()['id']}", timeout_sec=10.0
    )
    assert wf_done["status"] == "succeeded", wf_done
    assert any(o.get("kind") == "video" for o in wf_done["output_assets"])
