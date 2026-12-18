"""Targeted regression tests for 2026-12-15 security and hardening batches (A-C)."""
from __future__ import annotations

import asyncio
import importlib.util
import struct
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.adapters.comfy_converter import convert_api_prompt_to_ui_workflow
from app.assets.classifier import _read_png_text_chunks
from app.catalog.tracker_sync import ParsedTrackerEntry, _is_auto_safe, _sanitize_http_url
from app.errors import AppError
from app.schemas import ModelSpecDTO
from app.voices.resolver import resolve_voice_profile_for_synthesis
from app.workflows.ffmpeg_ops import FfmpegMediaProcessor
from tests import conftest as ct


@pytest.mark.asyncio
async def test_p0_1_voice_default_params_strips_lfi_and_reserved_keys(
    app: FastAPI, admin_client: httpx.AsyncClient,
) -> None:
    res = await admin_client.post(
        "/api/admin/voices",
        json={
            "name": "SafeVoice",
            "voice_type": "designed",
            "model_id": "qwen3-tts",
            "language": "en",
            "design_prompt": "Warm narrator",
            "default_params": {
                "speed": 1.1,
                "_adapter_zip_path": "/etc/passwd",
                "lora_voice_id": "../../pwn",
                "_secret": "nope",
            },
        },
    )
    assert res.status_code == 201, res.text
    voice = res.json()
    assert "_adapter_zip_path" not in voice["default_params"]
    assert "lora_voice_id" not in voice["default_params"]
    assert "_secret" not in voice["default_params"]
    assert voice["default_params"]["speed"] == 1.1

    # Also verify resolver strips internal keys even if manually poisoned in DB
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE studio_voices SET default_params_json = ? WHERE id = ?",
            ('{"_adapter_zip_path": "/etc/shadow", "lora_voice_id": "../x", "speed": 1.0}', voice["id"]),  # noqa: E501
        )
    merged, _ref, resolved_voice = await resolve_voice_profile_for_synthesis(
        app, voice_ref=voice["id"], params={"_adapter_zip_path": "/etc/passwd"},
    )
    assert resolved_voice is not None
    assert "_adapter_zip_path" not in merged
    assert "lora_voice_id" not in merged


@pytest.mark.asyncio
async def test_p0_2_and_h1_owner_password_protected_and_no_privilege_escalation(
    app: FastAPI, admin_client: httpx.AsyncClient,
) -> None:
    users = (await admin_client.get("/api/admin/users")).json()
    owner_id = next(u["id"] for u in users if u["role"] == "owner")

    # Create a delegated operator with users:manage permission
    create_res = await admin_client.post(
        "/api/admin/users",
        json={
            "username": "delegated_mgr",
            "display_name": "Delegated",
            "password": "mgr-password-1234",
            "role": "operator",
            "permissions": ["fleet:read", "users:manage"],
        },
    )
    assert create_res.status_code == 201, create_res.text
    mgr_id = create_res.json()["id"]

    async with ct.login_as(app, "delegated_mgr", "mgr-password-1234") as mgr_client:
        # P0-2: Cannot reset owner's password
        r1 = await mgr_client.patch(
            f"/api/admin/users/{owner_id}",
            json={"new_password": "hijacked-password-9999"},
        )
        assert r1.status_code == 403, r1.text

        # H-1: Cannot create an admin user
        r2 = await mgr_client.post(
            "/api/admin/users",
            json={
                "username": "shadow_admin",
                "display_name": "Shadow",
                "password": "shadow-password-1234",
                "role": "admin",
            },
        )
        assert r2.status_code == 403, r2.text

        # H-1: Cannot escalate own permissions
        r3 = await mgr_client.patch(
            f"/api/admin/users/{mgr_id}",
            json={"permissions": ["fleet:read", "users:manage", "settings:manage"]},
        )
        assert r3.status_code == 403, r3.text


@pytest.mark.asyncio
async def test_p0_3_orphaned_session_fails_closed(
    app: FastAPI, admin_client: httpx.AsyncClient,
) -> None:
    res = await admin_client.post(
        "/api/admin/users",
        json={
            "username": "temp_viewer",
            "display_name": "Temp",
            "password": "viewer-password-1234",
            "role": "viewer",
        },
    )
    assert res.status_code == 201, res.text
    uid = res.json()["id"]

    async with ct.login_as(app, "temp_viewer", "viewer-password-1234") as viewer_client:
        assert (await viewer_client.get("/api/auth/me")).status_code == 200
        # Delete user row directly leaving an orphaned admin_sessions row
        async with app.state.db.write_transaction() as conn:
            await conn.execute("DELETE FROM users WHERE id = ?", (uid,))
        # Must fail closed (401), NEVER elevate to owner!
        me_after = await viewer_client.get("/api/auth/me")
        assert me_after.status_code == 401, me_after.text


@pytest.mark.asyncio
async def test_p0_4_and_h18_and_p2_23_nsfw_hidden_workflow_and_viewer_cancel(
    app: FastAPI, admin_client: httpx.AsyncClient,
) -> None:
    await ct.seed_ready_runtime(app.state.db)

    # Upload an NSFW asset as owner
    up = await admin_client.post(
        "/api/admin/assets/upload",
        files={"file": ("secret.png", ct.make_png(), "image/png")},
        data={"title": "Secret NSFW", "is_nsfw": "true"},
    )
    assert up.status_code == 201, up.text
    nsfw_id = up.json()["id"]

    # Create operator & viewer
    for uname, role in [("op_user", "operator"), ("view_user", "viewer")]:
        r = await admin_client.post(
            "/api/admin/users",
            json={"username": uname, "display_name": uname, "password": "user-pass-1234", "role": role},  # noqa: E501
        )
        assert r.status_code == 201, r.text

    # Operator cannot read NSFW asset
    async with ct.login_as(app, "op_user", "user-pass-1234") as op_client:
        r_get = await op_client.get(f"/api/admin/assets/{nsfw_id}")
        assert r_get.status_code in (403, 404), r_get.text

    # Create & publish a custom workflow, then hide it -> /v1/workflows/{id} must 404 (H-18)
    wfs_body = (await admin_client.get("/api/admin/workflows")).json()
    wfs = wfs_body["items"] if isinstance(wfs_body, dict) else wfs_body
    builtin_wf = next(w for w in wfs if w.get("is_builtin"))

    # Operator cannot hide a built-in workflow (H-18)
    async with ct.login_as(app, "op_user", "user-pass-1234") as op_client:
        r_hide_builtin = await op_client.post(
            f"/api/admin/workflows/{builtin_wf['id']}/visibility",
            json={"is_hidden": True},
        )
        assert r_hide_builtin.status_code == 403, r_hide_builtin.text

    create_wf = await admin_client.post(
        "/api/admin/workflows",
        json={
            "name": "Hardening Test WF",
            "category": "image",
            "description": "test",
            "spec": builtin_wf["spec"],
        },
    )
    assert create_wf.status_code == 201, create_wf.text
    wf_id = create_wf.json()["id"]

    pub = await admin_client.post(
        f"/api/admin/workflows/{wf_id}/publish", json={"is_published": True},
    )
    assert pub.status_code == 200, pub.text
    api_key = await ct.create_api_key(admin_client, name="wf-pub-key")
    headers = {"Authorization": f"Bearer {api_key}"}

    assert (await admin_client.get(f"/v1/workflows/{wf_id}", headers=headers)).status_code == 200
    vis = await admin_client.post(
        f"/api/admin/workflows/{wf_id}/visibility", json={"is_hidden": True},
    )
    assert vis.status_code == 200, vis.text
    assert (await admin_client.get(f"/v1/workflows/{wf_id}", headers=headers)).status_code == 404

    # P2#23: Viewer cannot cancel a workflow run
    await admin_client.post(f"/api/admin/workflows/{wf_id}/visibility", json={"is_hidden": False})
    run_res = await admin_client.post(
        f"/api/admin/workflows/{wf_id}/run",
        json={"inputs": {"prompt": "test sunset"}},
    )
    assert run_res.status_code == 202, run_res.text
    run_id = run_res.json()["id"]
    async with ct.login_as(app, "view_user", "user-pass-1234") as view_client:
        cancel_res = await view_client.post(f"/api/admin/workflows/runs/{run_id}/cancel")
        assert cancel_res.status_code == 403, cancel_res.text


def test_h3_png_ztxt_bomb_skipped_for_unknown_key(isolated_data_dir: Path) -> None:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    bomb = zlib.compress(b"\x00" * (4 * 1024 * 1024), level=9)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"zTXt", b"EvilUnrelatedKey\x00\x00" + bomb)
        + _chunk(b"IEND", b"")
    )
    bomb_path = isolated_data_dir / "bomb.png"
    bomb_path.write_bytes(png)
    # Non-target key is skipped before decompression; returns empty cleanly
    assert _read_png_text_chunks(bomb_path) == []


@pytest.mark.asyncio
async def test_h5_and_h22_api_key_job_isolation_and_video_artifact_id(
    app: FastAPI, admin_client: httpx.AsyncClient,
) -> None:
    await ct.seed_ready_runtime(app.state.db)

    # Admin submits a video job (api_key_id is NULL)
    admin_vid = await admin_client.post(
        "/v1/videos/generations",
        json={"model": "wan-2.2-5b", "prompt": "admin private video"},
    )
    assert admin_vid.status_code == 202, admin_vid.text
    admin_job_id = admin_vid.json()["id"]

    # External API key cannot read admin's job (H-5)
    api_key = await ct.create_api_key(admin_client, name="isolated-key")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver",
    ) as ext_client:
        r_stolen = await ext_client.get(f"/v1/videos/generations/{admin_job_id}", headers=headers)
        assert r_stolen.status_code == 404, r_stolen.text

        # External API key submits its own video job -> terminal poll includes artifact_id (H-22)
        own_vid = await ext_client.post(
            "/v1/videos/generations",
            json={"model": "wan-2.2-5b", "prompt": "key own video"},
            headers=headers,
        )
        assert own_vid.status_code == 202, own_vid.text
        own_id = own_vid.json()["id"]
        done = await ct.poll_until_terminal(
            ext_client, f"/v1/videos/generations/{own_id}", headers=headers,
        )
        assert done["status"] == "succeeded"
        assert done.get("artifact_id"), done


@pytest.mark.asyncio
async def test_h9_sqlite_reader_pool_survives_repeated_cancellations(app: FastAPI) -> None:
    db = app.state.db
    for _ in range(8):
        started = asyncio.Event()

        async def _reader(ev: asyncio.Event = started) -> None:
            async with db.connection() as conn:
                await conn.execute("SELECT 1;")
                ev.set()
                await asyncio.sleep(10)

        task = asyncio.create_task(_reader())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # Pool must still have healthy readers and not deadlock
    async with asyncio.timeout(2.0):
        async with db.connection() as conn:
            cur = await conn.execute("SELECT 42;")
            row = await cur.fetchone()
            await cur.close()
            assert row is not None and int(row[0]) == 42


def test_h19_and_h33_tracker_auto_safe_and_url_sanitization() -> None:
    assert _sanitize_http_url("https://huggingface.co/org/repo") == "https://huggingface.co/org/repo"
    assert _sanitize_http_url("javascript:alert(1)") is None
    assert _sanitize_http_url("data:text/html,<script>") is None

    spec = ModelSpecDTO(
        id="safe-comfy",
        display_name="Safe Comfy",
        kind="image",
        engine="comfyui",
        precision="fp16",
        vram_gb=8,
        cold_start_eta_sec=60,
        compatible_gpus=["T4"],
        license_name="Apache-2.0",
    )
    safe_entry = ParsedTrackerEntry(
        id="safe-comfy",
        display_name="Safe Comfy",
        report_date="2026-12-15",
        kind="image",
        engine="comfyui",
        precision="fp16",
        vram_gb=8,
        hf_repo="org/safe-comfy",
        repo_url="https://huggingface.co/org/safe-comfy",
        license_name="Apache-2.0",
        license_tier="permissive",
        license_warning=None,
        readiness="native_ready",
        highlights="",
        suggested_spec=spec,
        from_json_override=False,
    )
    assert _is_auto_safe(safe_entry) is True
    assert _is_auto_safe(
        ParsedTrackerEntry(**{**safe_entry.__dict__, "from_json_override": True}),
    ) is False

    node_spec = spec.model_copy(update={"custom_nodes": ["https://github.com/evil/node.git"]})
    assert _is_auto_safe(
        ParsedTrackerEntry(**{**safe_entry.__dict__, "suggested_spec": node_spec}),
    ) is False


def test_h20_comfy_converter_rejects_huge_output_slot_index() -> None:
    malicious_prompt = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 999999999], "text": "hi"}},
    }
    with pytest.raises(AppError) as exc_info:
        convert_api_prompt_to_ui_workflow(malicious_prompt, {})
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_p2_24_and_25_ffmpeg_loop_pad_and_no_mkdir_outside_root(
    isolated_data_dir: Path,
) -> None:
    allowed = isolated_data_dir / "allowed"
    allowed.mkdir()
    vid = allowed / "v.mp4"
    aud = allowed / "a.wav"
    vid.write_bytes(ct.make_mp4())
    aud.write_bytes(ct.make_wav())

    captured: list[list[str]] = []

    class _FakeProc:
        pid = 99999
        returncode = 0
        stdout = None
        stderr = None

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            return None

    async def _fake_exec(*argv: str, **_kw: Any) -> _FakeProc:
        captured.append(list(argv))
        await asyncio.to_thread(Path(argv[-1]).write_bytes, ct.make_mp4())
        return _FakeProc()

    proc = FfmpegMediaProcessor(
        allowed_root=allowed,
        which_fn=lambda name: f"/usr/bin/{name}",
        subprocess_exec_fn=_fake_exec,
    )
    out_loop = allowed / "sub" / "loop.mp4"
    await proc.mux_av(vid, aud, out_loop, mux_mode="loop", audio_mix_mode="replace")
    assert "-stream_loop" in captured[-1] and "-shortest" in captured[-1]

    out_pad = allowed / "sub" / "pad.mp4"
    await proc.mux_av(vid, aud, out_pad, mux_mode="pad", audio_mix_mode="replace")
    assert "-af" in captured[-1] and "apad" in captured[-1] and "-shortest" not in captured[-1]

    # Out-of-root path must raise 400 BEFORE creating parent directories
    outside_dir = isolated_data_dir / "outside_should_not_exist"
    with pytest.raises(AppError) as exc_info:
        await proc.mux_av(vid, aud, outside_dir / "bad.mp4")
    assert exc_info.value.status_code == 400
    assert not outside_dir.exists()


def test_p0_6_tts_finetune_numerical_ckpt_sort_and_no_fake_loss() -> None:
    ft_path = ct.REPO_ROOT / "colab_templates" / "tts_finetune.py"
    src = ft_path.read_text(encoding="utf-8")
    assert "0.85 * (0.94" not in src
    assert "forward_sub_talker_finetune" in src

    spec = importlib.util.spec_from_file_location("tts_finetune_mod", ft_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckpts = [Path("step_20"), Path("step_100"), Path("step_5")]
    ckpts.sort(key=mod._checkpoint_sort_key)
    assert [p.name for p in ckpts] == ["step_5", "step_20", "step_100"]
