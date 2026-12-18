"""Regression tests for Backend Core Engine audit fixes (P0-06, P1-13..14, P2-01..05)."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import struct
import sys
import threading
import zipfile
import zlib
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import aiosqlite
import conftest as cf
import httpx
import pytest
from fastapi import FastAPI

from app import schemas as s
from app.adapters.comfy_client import (
    ComfyClient,
    apply_comfy_param_bindings,
    build_comfy_workflow,
)
from app.assets.store import StudioAssetStore
from app.auth.crypto import sha256_hex
from app.auth.deps import AuthPrincipal
from app.db.database import Database, _stop_conn_nowait, utc_now_iso
from app.errors import AppError
from app.events import EventBus
from app.jobs.artifacts import ArtifactStore
from app.jobs.queue import JobQueue
from app.main import create_app
from app.voices.extractor import VoiceExtractManager
from app.voices.finetune import VoiceFinetuneManager
from app.voices.store import VoiceStore
from app.workflows.ffmpeg_ops import MockMediaProcessor, _video_has_audio_stream
from app.workflows.runner import WorkflowRunner
from app.workflows.store import WorkflowStore


def _owner_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="admin",
        subject=cf.TEST_ADMIN_USERNAME,
        user_id="usr_owner_test",
        role="owner",
        permissions=list(s.ALL_PERMISSIONS),
    )


def _operator_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="admin",
        subject="operator_user",
        user_id="usr_operator_test",
        role="operator",
        permissions=["fleet:read", "playground:use"],
    )


def _viewer_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="admin",
        subject="viewer_user",
        user_id="usr_viewer_test",
        role="viewer",
        permissions=["fleet:read", "playground:use"],
    )


def _build_spoofed_zip_bomb(filename: str, real_size: int, spoofed_size: int = 32) -> bytes:
    """Create a valid DEFLATE ZIP entry whose header file_size is spoofed to a tiny value."""
    raw_payload = b"Z" * real_size
    compressor = zlib.compressobj(level=9, wbits=-15)
    compressed = compressor.compress(raw_payload) + compressor.flush()
    crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
    fname_bytes = filename.encode("utf-8")

    local_header = struct.pack(
        "<4sHHHHHIIIHH",
        b"PK\x03\x04",
        20,  # version needed
        0,  # flags
        8,  # DEFLATE
        0,
        0,
        crc,
        len(compressed),
        spoofed_size,  # spoofed uncompressed size!
        len(fname_bytes),
        0,
    )
    central_offset = len(local_header) + len(fname_bytes) + len(compressed)
    central_header = struct.pack(
        "<4sHHHHHHIIIHHHHHII",
        b"PK\x01\x02",
        20,
        20,
        0,
        8,
        0,
        0,
        crc,
        len(compressed),
        spoofed_size,  # spoofed uncompressed size in central directory!
        len(fname_bytes),
        0,
        0,
        0,
        0,
        0,
        0,
    )
    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        1,
        1,
        len(central_header) + len(fname_bytes),
        central_offset,
        0,
    )
    return local_header + fname_bytes + compressed + central_header + fname_bytes + eocd


# ---------------------------------------------------------------------------
# 1. P0-06 & P1-13 (WorkflowRunner cancellation, viewer RBAC, _run_comfy principal, save_outputs)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_06_cancel_run_awaits_parallel_children_before_tmp_cleanup(
    isolated_data_dir: Path,
) -> None:
    both_started = asyncio.Event()
    started_nodes: list[str] = []
    tmp_exists_on_child_exit: dict[str, bool] = {}

    async def parallel_hook(run_id: str, node: s.WorkflowNodeDTO, _rt: Any) -> None:
        if node.id in ("vid_branch", "aud_branch"):
            tmp_dir = isolated_data_dir / ".tmp" / f"wf_{run_id}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            marker = tmp_dir / f"in_use_{node.id}.tmp"
            marker.write_bytes(b"active-ffmpeg-buffer")
            started_nodes.append(node.id)
            if len(started_nodes) >= 2:
                both_started.set()
            try:
                await asyncio.sleep(30.0)
            finally:
                # Yield once during cancellation cleanup to simulate async subprocess reap
                await asyncio.sleep(0.02)
                tmp_exists_on_child_exit[node.id] = tmp_dir.exists() and marker.is_file()

    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg, deps={"workflow_step_hook": parallel_hook})
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_vid",
            models=["wan-2.2-5b"],
            comfy_port=39211,
            tts_port=None,
        )
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_aud",
            models=["qwen3-tts"],
            comfy_port=None,
            tts_port=39212,
        )
        wstore = cast(WorkflowStore, app.state.workflow_store)
        runner = cast(WorkflowRunner, app.state.workflow_runner)
        astore = cast(StudioAssetStore, app.state.studio_asset_store)
        owner = _owner_principal()

        wf = await wstore.create_workflow(
            s.WorkflowCreateRequest(
                name="Parallel Cancel Test",
                category="video",
                spec=s.WorkflowSpecDTO(
                    nodes=[
                        s.WorkflowNodeDTO(
                            id="vid_branch",
                            type="generate_video",
                            label="Video",
                            model_id="wan-2.2-5b",
                            params={"prompt": "ocean waves", "duration_sec": 2},
                        ),
                        s.WorkflowNodeDTO(
                            id="aud_branch",
                            type="generate_audio",
                            label="Audio",
                            model_id="qwen3-tts",
                            params={"text": "hello ocean"},
                        ),
                        s.WorkflowNodeDTO(id="mux", type="av_mux", label="Mux"),
                    ],
                    edges=[
                        s.WorkflowEdgeDTO(
                            id="e1",
                            source="vid_branch",
                            target="mux",
                            target_handle="video",
                        ),
                        s.WorkflowEdgeDTO(
                            id="e2",
                            source="aud_branch",
                            target="mux",
                            target_handle="audio",
                        ),
                    ],
                ),
            ),
            owner,
        )

        run_dto = await runner.start_run(wf.id, s.WorkflowRunRequest(), owner)
        await asyncio.wait_for(both_started.wait(), timeout=3.0)
        parent_task = runner._active_tasks[run_dto.id]

        canceled = await runner.cancel_run(run_dto.id, owner)
        assert canceled.status == "canceled"
        await asyncio.wait_for(
            asyncio.gather(parent_task, return_exceptions=True), timeout=3.0
        )

        # Both parallel children MUST have exited BEFORE tmp_dir was removed in finally:
        assert tmp_exists_on_child_exit == {"vid_branch": True, "aud_branch": True}
        assert not (isolated_data_dir / ".tmp" / f"wf_{run_dto.id}").exists()
        assert run_dto.id not in runner._run_locks
        assert run_dto.id not in runner._active_tasks

        # Late _persist_steps call MUST NOT re-inject a dead _run_locks key
        step_map = {st.node_id: st for st in run_dto.steps}
        order = [st.node_id for st in run_dto.steps]
        assert await runner._persist_steps(run_dto.id, step_map, order) is False
        assert run_dto.id not in runner._run_locks

        # Zero orphan assets written
        quota = await astore.get_quota()
        assert quota.asset_count == 0


@pytest.mark.asyncio
async def test_p1_13_runner_viewer_rejected_comfy_principal_enforced_and_save_outputs_false(
    isolated_data_dir: Path,
) -> None:
    uploaded_to_comfy = False

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal uploaded_to_comfy
        if request.url.path == "/upload/image":
            uploaded_to_comfy = True
            return httpx.Response(200, json={"name": "uploaded.png"})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "pid_1"})
        if request.url.path == "/history/pid_1":
            return httpx.Response(
                200,
                json={
                    "pid_1": {
                        "outputs": {"9": {"images": [{"filename": "out.png"}]}},
                        "status": {"status_str": "success", "completed": True},
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(
                200, content=cf.make_png(), headers={"content-type": "image/png"}
            )
        return httpx.Response(404)

    comfy_transport = httpx.MockTransport(comfy_handler)
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(
        settings=cfg,
        deps={
            "comfy_transport": comfy_transport,
            "media_processor": MockMediaProcessor(allowed_root=isolated_data_dir),
        },
    )
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_all",
            models=["flux2-klein-4b", "wan-2.2-5b", "qwen3-tts"],
            comfy_port=39221,
            tts_port=39222,
        )
        wstore = cast(WorkflowStore, app.state.workflow_store)
        runner = cast(WorkflowRunner, app.state.workflow_runner)
        astore = cast(StudioAssetStore, app.state.studio_asset_store)
        owner = _owner_principal()
        operator = _operator_principal()
        viewer = _viewer_principal()

        # 1) Viewer role MUST be rejected with 403 directly in WorkflowRunner.start_run
        wf_mux = await wstore.create_workflow(
            s.WorkflowCreateRequest(
                name="AV Ephemeral Workflow",
                category="video",
                spec=s.WorkflowSpecDTO(
                    nodes=[
                        s.WorkflowNodeDTO(
                            id="v1",
                            type="generate_video",
                            label="Video",
                            model_id="wan-2.2-5b",
                            params={"prompt": "city night", "duration_sec": 2},
                        ),
                        s.WorkflowNodeDTO(
                            id="a1",
                            type="generate_audio",
                            label="Audio",
                            model_id="qwen3-tts",
                            params={"text": "narration"},
                        ),
                        s.WorkflowNodeDTO(id="m1", type="av_mux", label="Mux"),
                        s.WorkflowNodeDTO(id="out", type="output", label="Out"),
                    ],
                    edges=[
                        s.WorkflowEdgeDTO(
                            id="e1", source="v1", target="m1", target_handle="video"
                        ),
                        s.WorkflowEdgeDTO(
                            id="e2", source="a1", target="m1", target_handle="audio"
                        ),
                        s.WorkflowEdgeDTO(id="e3", source="m1", target="out"),
                    ],
                ),
            ),
            owner,
        )

        with pytest.raises(AppError) as viewer_exc:
            await runner.start_run(wf_mux.id, s.WorkflowRunRequest(), viewer)
        assert viewer_exc.value.status_code == 403
        assert viewer_exc.value.code == "permission_denied"

        # 2) save_outputs_to_assets=False (both via WorkflowRunRequest and wf.spec attribute)
        #    must execute multi-node DAG end-to-end while writing ZERO rows to studio_assets!
        run_no_save = await runner.start_run(
            wf_mux.id, s.WorkflowRunRequest(save_outputs_to_assets=False), owner
        )
        task_no_save = runner._active_tasks[run_no_save.id]
        await asyncio.wait_for(task_no_save, timeout=5.0)
        done_no_save = await runner.get_run(run_no_save.id, owner)
        assert done_no_save.status == "succeeded"
        assert done_no_save.output_asset_ids == []
        assert (await astore.get_quota()).asset_count == 0

        # Also honor wf.spec.save_outputs_to_assets = False when set on workflow spec
        orig_get = wstore.get_workflow

        async def _get_with_spec_flag(wid: str) -> s.WorkflowDTO | None:
            dto = await orig_get(wid)
            if dto is not None:
                object.__setattr__(dto.spec, "save_outputs_to_assets", False)
            return dto

        with patch.object(wstore, "get_workflow", side_effect=_get_with_spec_flag):
            run_spec_flag = await runner.start_run(
                wf_mux.id, s.WorkflowRunRequest(save_outputs_to_assets=True), owner
            )
            await asyncio.wait_for(runner._active_tasks[run_spec_flag.id], timeout=5.0)
        done_spec_flag = await runner.get_run(run_spec_flag.id, owner)
        assert done_spec_flag.status == "succeeded"
        assert done_spec_flag.output_asset_ids == []
        assert (await astore.get_quota()).asset_count == 0

        # 3) _run_comfy MUST pass principal into _load_tuple so operator cannot read NSFW asset
        nsfw_asset = await astore.save_bytes(
            cf.make_png(),
            owner_user_id=owner.user_id,
            owner_username=owner.subject,
            title="Restricted NSFW Input",
            is_nsfw=True,
        )
        comfy_graph: dict[str, Any] = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}},
            "2": {
                "class_type": "SaveImage",
                "inputs": {"images": ["1", 0], "filename_prefix": "out"},
            },
        }
        wf_comfy = await wstore.create_workflow(
            s.WorkflowCreateRequest(
                name="Comfy Principal Check",
                category="image",
                spec=s.WorkflowSpecDTO(
                    nodes=[
                        s.WorkflowNodeDTO(
                            id="in_img",
                            type="input_asset",
                            label="In",
                            params={"input_key": "src"},
                        ),
                        s.WorkflowNodeDTO(
                            id="comfy_step",
                            type="custom_comfy_api",
                            label="Comfy",
                            comfy_workflow_json=comfy_graph,
                            param_bindings={"1.image": "{{steps.in_img.filename}}"},
                        ),
                    ],
                    edges=[s.WorkflowEdgeDTO(id="ec1", source="in_img", target="comfy_step")],
                ),
            ),
            owner,
        )

        # Force real driver_mode on runner settings and feed NSFW asset via sctx into _run_comfy
        real_cfg = cfg.model_copy(update={"driver_mode": "real"})
        real_runner = WorkflowRunner(
            app=app,
            db=db,
            settings=real_cfg,
            event_bus=cast(EventBus, app.state.event_bus),
            workflow_store=wstore,
            asset_store=astore,
            media_processor=cast(MockMediaProcessor, app.state.media_processor),
            comfy_transport=comfy_transport,
        )
        rt_dto = (await runner._resolve_runtimes(wf_comfy, {}))["comfy_step"]
        real_runner._run_locks["wfr_direct_nsfw"] = asyncio.Lock()
        with pytest.raises(AppError) as nsfw_exc:
            await real_runner._run_comfy(
                "wfr_direct_nsfw",
                wf_comfy,
                wf_comfy.spec.nodes[1],
                wf_comfy.spec.edges,
                {},
                {"in_img": {"asset_id": nsfw_asset.id, "filename": nsfw_asset.filename}},
                rt_dto,
                operator,
                asyncio.Event(),
            )
        assert nsfw_exc.value.status_code == 403
        assert nsfw_exc.value.code == "permission_denied"
        assert uploaded_to_comfy is False


# ---------------------------------------------------------------------------
# 2. P1-14 (JobQueue API key sandbox, VoiceExtract ZIP bomb & delete race, Finetune cancel race)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_14_job_queue_enforces_api_key_scope_after_runtime_deleted(
    isolated_data_dir: Path,
) -> None:
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        queue = cast(JobQueue, app.state.job_queue)
        await queue.stop()  # Drive _run_single_job deterministically

        await cf.seed_ready_runtime(
            db, runtime_id="rt_team_a", models=["wan-2.2-5b"], comfy_port=39231, tts_port=None
        )
        await cf.seed_ready_runtime(
            db, runtime_id="rt_team_b", models=["wan-2.2-5b"], comfy_port=39232, tts_port=None
        )
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO api_keys (id, name, key_prefix, key_hash, rpm_limit, created_at, "
                "allowed_runtime_ids_json, allowed_models_json) VALUES (?,?,?,?,?,?,?,?)",
                (
                    "key_scoped_a",
                    "Team A Scoped",
                    "sk-colab-a",
                    sha256_hex("sk-colab-team-a-secret"),
                    60,
                    now,
                    json.dumps(["rt_team_a"]),
                    json.dumps(["wan-2.2-5b"]),
                ),
            )
            await conn.execute(
                "INSERT INTO api_keys (id, name, key_prefix, key_hash, rpm_limit, created_at, "
                "revoked_at) VALUES (?,?,?,?,?,?,?)",
                (
                    "key_revoked",
                    "Revoked Key",
                    "sk-colab-r",
                    sha256_hex("sk-colab-revoked-secret"),
                    60,
                    now,
                    now,
                ),
            )

        # Case 1: Pinned runtime rt_team_a is deleted while job is queued -> ON DELETE SET NULL
        # turns jobs.runtime_id into NULL; job MUST NOT escape onto rt_team_b!
        job_escape = await queue.create_job_record(
            kind="video",
            model_id="wan-2.2-5b",
            runtime_id="rt_team_a",
            api_key_id="key_scoped_a",
            prompt="confidential team A clip",
            params={"duration_sec": 2},
        )
        async with db.write_transaction() as conn:
            await conn.execute("DELETE FROM runtimes WHERE id = 'rt_team_a'")
        after_del = await queue.get_job(job_escape.id)
        assert after_del is not None and after_del.runtime_id is None

        await queue._run_single_job(job_escape.id)
        finished_escape = await queue.get_job(job_escape.id)
        assert finished_escape is not None
        assert finished_escape.status == "failed"
        assert finished_escape.error_code == "api_key_scope_denied"

        # Case 2: Revoked API key fails queued job before touching any runtime
        job_revoked = await queue.create_job_record(
            kind="video",
            model_id="wan-2.2-5b",
            runtime_id="rt_team_b",
            api_key_id="key_revoked",
            prompt="should not run",
            params={"duration_sec": 2},
        )
        await queue._run_single_job(job_revoked.id)
        finished_rev = await queue.get_job(job_revoked.id)
        assert finished_rev is not None
        assert finished_rev.status == "failed"
        assert finished_rev.error_code == "api_key_revoked"


@pytest.mark.asyncio
async def test_p1_14_voice_extractor_zip_bomb_and_delete_awaits_task(
    isolated_data_dir: Path,
) -> None:
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        extractor = cast(VoiceExtractManager, app.state.voice_extract_manager)
        owner = _owner_principal()

        # 1a) High-ratio DEFLATE ZIP bomb (<2KB compressed -> 2MB decompressed > 128KB cap)
        deflate_bomb_buf = io.BytesIO()
        with zipfile.ZipFile(deflate_bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("vocals.wav", b"\x00" * (2 * 1024 * 1024))
        assert len(deflate_bomb_buf.getvalue()) < 8192
        with pytest.raises(AppError) as bomb_exc:
            extractor._unpack_result_zip(
                "vex_bomb_test",
                deflate_bomb_buf.getvalue(),
                max_total_bytes=256 * 1024,
                max_file_bytes=128 * 1024,
            )
        assert bomb_exc.value.status_code == 413
        assert bomb_exc.value.code == "archive_too_large"
        assert not (cfg.voice_extracts_dir / "vex_bomb_test").exists()

        # 1b) Spoofed info.file_size=32 where zf.open streams 512KB: chunk counter MUST abort early
        read_chunks = 0

        class _FakeBombStream(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                nonlocal read_chunks
                data = super().read(size)
                if data:
                    read_chunks += 1
                return data

        spoofed_info = zipfile.ZipInfo("vocals.wav")
        spoofed_info.file_size = 32  # Spoofed tiny header size
        orig_zf = zipfile.ZipFile

        class _SpoofedZipFile:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def __enter__(self) -> _SpoofedZipFile:
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def infolist(self) -> list[zipfile.ZipInfo]:
                return [spoofed_info]

            def open(self, _info: zipfile.ZipInfo, _mode: str = "r") -> _FakeBombStream:
                return _FakeBombStream(b"A" * (512 * 1024))

        with (
            patch("app.voices.extractor.zipfile.ZipFile", new=_SpoofedZipFile),
            pytest.raises(AppError) as stream_bomb_exc,
        ):
            extractor._unpack_result_zip(
                "vex_stream_bomb",
                b"PK",
                max_total_bytes=256 * 1024,
                max_file_bytes=128 * 1024,
            )
        assert stream_bomb_exc.value.status_code == 413
        assert stream_bomb_exc.value.code == "archive_too_large"
        # Must abort at chunk 3 (3 * 64KB = 192KB > 128KB), NOT after reading all 512KB (8 chunks)!
        assert read_chunks == 3
        assert not (cfg.voice_extracts_dir / "vex_stream_bomb").exists()
        assert orig_zf is zipfile.ZipFile

        # 1c) Raw binary header size tampering rejected cleanly with 400 invalid_archive
        raw_tampered = _build_spoofed_zip_bomb("vocals.wav", real_size=512 * 1024, spoofed_size=32)
        with pytest.raises(AppError) as tampered_exc:
            extractor._unpack_result_zip("vex_tampered", raw_tampered)
        assert tampered_exc.value.status_code == 400
        assert tampered_exc.value.code == "invalid_archive"
        assert not (cfg.voice_extracts_dir / "vex_tampered").exists()

        # Valid small ZIP still unpacks cleanly via chunked streaming
        ok_buf = io.BytesIO()
        with zipfile.ZipFile(ok_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("result.json", json.dumps({"duration_sec": 3.5, "segments": []}))
            zf.writestr("vocals.wav", cf.make_wav(128))
            zf.writestr("segments/seg_000.wav", cf.make_wav(64))
        parsed = extractor._unpack_result_zip("vex_valid_test", ok_buf.getvalue())
        assert parsed["duration_sec"] == 3.5
        assert (cfg.voice_extracts_dir / "vex_valid_test" / "vocals.wav").is_file()
        assert (cfg.voice_extracts_dir / "vex_valid_test" / "segments" / "seg_000.wav").is_file()

        # 2) delete_job cancels and awaits active task BEFORE removing directory (no orphan WAVs)
        entered_extract = asyncio.Event()

        async def slow_mock_gpu(**kwargs: Any) -> None:
            jdir = extractor._job_dir(str(kwargs["job_id"]))
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "vocals.wav").write_bytes(cf.make_wav(64))
            entered_extract.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                await asyncio.sleep(0.02)
                raise

        db = cast(Database, app.state.db)
        await cf.seed_ready_runtime(
            db, runtime_id="rt_tts_ex", models=["qwen3-tts"], comfy_port=None, tts_port=39235
        )
        with patch.object(extractor, "_run_mock_gpu_job", side_effect=slow_mock_gpu):
            job = await extractor.start_extract(
                principal=owner,
                title="Delete Race Test",
                separation_mode="studio",
                dereverb=True,
                language="en",
                num_speakers=2,
                start_sec=None,
                end_sec=None,
                runtime_id="rt_tts_ex",
                source_asset_id=None,
                gdrive_relpath=None,
                media_upload=("clip.wav", cf.make_wav(256), "audio/wav"),
                anchor_voice_id=None,
                anchor_upload=None,
            )
            await asyncio.wait_for(entered_extract.wait(), timeout=2.0)
            bg_task = extractor._tasks[job.id]
            await extractor.delete_job(job.id, owner)
            assert bg_task.done()
            assert not (cfg.voice_extracts_dir / job.id).exists()
            assert await extractor.get_job(job.id) is None


@pytest.mark.asyncio
async def test_p1_14_voice_finetune_cancelled_cleanup_preserves_newer_job_status(
    isolated_data_dir: Path,
) -> None:
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        await cf.seed_ready_runtime(
            db, runtime_id="rt_tts_ft", models=["qwen3-tts"], comfy_port=None, tts_port=39236
        )
        astore = cast(StudioAssetStore, app.state.studio_asset_store)
        vstore = cast(VoiceStore, app.state.voice_store)
        ft_mgr = cast(VoiceFinetuneManager, app.state.voice_finetune_manager)
        owner = _owner_principal()

        sample_asset = await astore.save_bytes(
            cf.make_wav(512),
            owner_user_id=owner.user_id,
            owner_username=owner.subject,
            title="Finetune Sample",
        )
        voice = await vstore.create_voice(
            s.VoiceCreateRequest(
                name="Hero Voice",
                voice_type="cloned",
                model_id="qwen3-tts",
                reference_asset_id=sample_asset.id,
            ),
            owner,
        )
        req = s.VoiceFinetuneCreateRequest(
            model_id="qwen3-tts",
            runtime_id="rt_tts_ft",
            epochs=4,
            samples=[s.VoiceFinetuneSampleDTO(asset_id=sample_asset.id, text="hello world")],
        )

        job1_started = asyncio.Event()
        release_job1_cleanup = asyncio.Event()
        orig_mock = ft_mgr._run_mock_job
        call_idx = 0

        async def controlled_mock(**kwargs: Any) -> None:
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                job1_started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    # Wait until Job 2 has already started and set lora_status='training'
                    await release_job1_cleanup.wait()
                    raise
            else:
                await orig_mock(**kwargs)

        with patch.object(ft_mgr, "_run_mock_job", side_effect=controlled_mock):
            job1 = await ft_mgr.start_finetune(voice.id, req, owner)
            await asyncio.wait_for(job1_started.wait(), timeout=2.0)
            task1 = ft_mgr._tasks[job1.id]

            await ft_mgr.cancel_job(job1.id, owner)
            # Immediately launch Job 2 while Job 1's coroutine is still in cleanup
            job2 = await ft_mgr.start_finetune(voice.id, req, owner)
            v_mid = await vstore.get_voice(voice.id)
            assert v_mid is not None and v_mid.lora_status == "training"

            # Now let Job 1's except CancelledError cleanup execute!
            release_job1_cleanup.set()
            await asyncio.gather(task1, return_exceptions=True)

            # Job 1 cleanup MUST NOT have reset lora_status back to 'none'
            v_after_j1 = await vstore.get_voice(voice.id)
            assert v_after_j1 is not None and v_after_j1.lora_status in ("training", "ready")

            task2 = ft_mgr._tasks.get(job2.id)
            if task2 is not None:
                await asyncio.wait_for(task2, timeout=5.0)
            v_final = await vstore.get_voice(voice.id)
            assert v_final is not None and v_final.lora_status == "ready"


# ---------------------------------------------------------------------------
# 3. P2-01 (main.py lifespan cleanup on startup error & Database pool self-healing)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_01_lifespan_startup_hook_failure_runs_shutdown_and_closes_db(
    isolated_data_dir: Path,
) -> None:
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg)
    shutdown_called = False

    async def custom_shutdown(_application: FastAPI) -> None:
        nonlocal shutdown_called
        shutdown_called = True

    async def failing_startup(_application: FastAPI) -> None:
        raise RuntimeError("synthetic startup failure")

    app.state.shutdown_hooks.append(custom_shutdown)
    app.state.startup_hooks.append(failing_startup)

    with pytest.raises(RuntimeError, match="synthetic startup failure"):
        async with app.router.lifespan_context(app):
            pass

    assert shutdown_called is True
    db = cast(Database, app.state.db)
    assert db._writer_conn is None
    assert db._reader_conns == []


@pytest.mark.asyncio
async def test_p2_01_database_reader_eviction_replenishes_pool_and_writer_auto_reconnects(
    isolated_data_dir: Path,
) -> None:
    db = Database(isolated_data_dir / "pool_resilience.db", read_pool_size=1)
    await db.initialize()
    try:
        # 1) Park a second coroutine on _read_pool.get(), then break the sole active reader
        waiter_entered = asyncio.Event()

        async def waiting_reader() -> int:
            waiter_entered.set()
            async with db.connection() as rconn:
                cur = await rconn.execute("SELECT 42;")
                row = await cur.fetchone()
                await cur.close()
                assert row is not None
                return int(row[0])

        waiter_task: asyncio.Task[int] | None = None
        with pytest.raises(aiosqlite.ProgrammingError):
            async with db.connection() as c1:
                waiter_task = asyncio.create_task(waiting_reader())
                await waiter_entered.wait()
                await asyncio.sleep(0.02)
                _stop_conn_nowait(c1)
                raise aiosqlite.ProgrammingError("Cannot operate on a closed database")

        assert waiter_task is not None
        assert await asyncio.wait_for(waiter_task, timeout=2.0) == 42
        assert len(db._reader_conns) == 1

        # 2) Cancelled write_transaction shields rollback; broken _write_conn auto-reconnects
        async def cancelled_writer() -> None:
            async with db.write_transaction() as wconn:
                await wconn.execute(
                    "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("uncommitted_k", '"v"', utc_now_iso()),
                )
                await asyncio.sleep(10.0)

        wtask = asyncio.create_task(cancelled_writer())
        await asyncio.sleep(0.03)
        wtask.cancel()
        await asyncio.gather(wtask, return_exceptions=True)

        async with db.connection() as rconn:
            cur = await rconn.execute(
                "SELECT value_json FROM settings_kv WHERE key = 'uncommitted_k'"
            )
            assert await cur.fetchone() is None
            await cur.close()

        # Force writer breakage and verify transparent auto-reconnect on next write_transaction
        assert db._write_conn is not None
        _stop_conn_nowait(db._write_conn)
        async with db.write_transaction() as wconn2:
            await wconn2.execute(
                "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?)",
                ("recovered_k", '"ok"', utc_now_iso()),
            )
        assert db._write_conn is not None
        async with db.connection() as rconn2:
            cur = await rconn2.execute(
                "SELECT value_json FROM settings_kv WHERE key = 'recovered_k'"
            )
            rec_row = await cur.fetchone()
            await cur.close()
            assert rec_row is not None and str(rec_row[0]) == '"ok"'
    finally:
        await db.close()


def test_p2_01_database_gc_on_closing_loop_emits_zero_thread_exceptions(
    isolated_data_dir: Path,
) -> None:
    """Verify Database.__del__ / _stop_conns never raises Event loop is closed in worker thread."""
    thread_errors: list[BaseException] = []
    orig_excepthook = threading.excepthook

    def _hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            thread_errors.append(args.exc_value)
        orig_excepthook(args)

    threading.excepthook = _hook
    try:
        for idx in range(4):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            db: Database | None = Database(
                isolated_data_dir / f"gc_loop_{idx}.db", read_pool_size=2
            )
            assert db is not None
            loop.run_until_complete(db.initialize())
            threads = [
                t
                for c in (db._writer_conn, *db._reader_conns)
                if c is not None and (t := getattr(c, "_thread", None)) is not None
            ]
            # Trigger __del__ while loop is still current, then immediately close loop before
            # background worker threads get scheduled — reproduces exact P2-01 ① race!
            db = None
            gc.collect()
            loop.close()
            asyncio.set_event_loop(None)
            for t in threads:
                t.join(timeout=2.0)
                assert not t.is_alive()
        assert thread_errors == []
    finally:
        threading.excepthook = orig_excepthook


# ---------------------------------------------------------------------------
# 4. P2-04 (ComfyClient non-media poll_history, substring tokens, filename_prefix & ffprobe kill)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_04_comfy_poll_history_non_media_and_placeholder_hardening() -> None:
    # 1) Non-media / text-only ComfyUI workflow returns immediately when status.completed is True
    def non_media_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/history/pid_tagger":
            return httpx.Response(
                200,
                json={
                    "pid_tagger": {
                        "outputs": {"14": {"tags": ["1girl, solo, blue_eyes"]}},
                        "status": {"status_str": "success", "completed": True},
                    }
                },
            )
        return httpx.Response(404)

    client = ComfyClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(non_media_handler),
    )
    try:
        history = await asyncio.wait_for(
            client.poll_history("pid_tagger", poll_interval_sec=0.05, timeout_sec=5.0),
            timeout=1.0,
        )
        assert history["pid_tagger"]["status"]["completed"] is True
    finally:
        await client.aclose()

    # 2) Substring {{PROMPT}} substitution, typed exact {{SEED}}, and seed=None fallback
    custom_tpl: dict[str, Any] = {
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "masterpiece, best quality, {{PROMPT}}"},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "lowres, {{NEGATIVE_PROMPT}}"},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {"seed": "{{SEED}}", "steps": "{{STEPS}}", "cfg": "{{CFG}}"},
        },
        "4": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "studio_{{WIDTH}}x{{HEIGHT}}_{{SEED}}"},
        },
    }
    built = build_comfy_workflow(
        model_id="flux2-klein-4b",
        kind="image",
        prompt="a cat holding a {{SEED}} sign",
        params={
            "seed": None,
            "steps": None,
            "cfg": None,
            "negative_prompt": None,
            "width": None,
            "height": None,
        },
        custom_workflow=custom_tpl,
    )
    # Single-pass substitution must NOT re-expand '{{SEED}}' inside user's prompt text
    expected_txt = "masterpiece, best quality, a cat holding a {{SEED}} sign"
    assert built["1"]["inputs"]["text"] == expected_txt
    assert built["2"]["inputs"]["text"] == "lowres, "
    assert built["3"]["inputs"]["seed"] == 42 and isinstance(built["3"]["inputs"]["seed"], int)
    assert built["3"]["inputs"]["steps"] == 20 and isinstance(built["3"]["inputs"]["steps"], int)
    assert built["3"]["inputs"]["cfg"] == 7.0 and isinstance(built["3"]["inputs"]["cfg"], float)
    assert built["4"]["inputs"]["filename_prefix"] == "studio_1024x1024_42"

    # 3) filename_prefix traversal blocked by apply_comfy_param_bindings
    with pytest.raises(AppError) as bind_exc:
        apply_comfy_param_bindings(
            {"7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "out"}}},
            {"7.filename_prefix": "{{inputs.prefix}}"},
            {"inputs": {"prefix": "../escape/pwn"}},
        )
    assert bind_exc.value.status_code == 400
    assert bind_exc.value.code == "invalid_workflow_input"


@pytest.mark.asyncio
async def test_p2_04_ffprobe_subprocess_killed_on_cancellation(isolated_data_dir: Path) -> None:
    spawned_procs: list[asyncio.subprocess.Process] = []
    proc_started = asyncio.Event()
    real_exec = asyncio.create_subprocess_exec
    py_bin = sys.executable

    async def fake_ffprobe_exec(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        proc = await real_exec(py_bin, "-c", "import time; time.sleep(60)", **kwargs)
        spawned_procs.append(proc)
        proc_started.set()
        return proc

    dummy_video = isolated_data_dir / "dummy.mp4"
    dummy_video.write_bytes(cf.make_mp4())

    with patch(
        "app.workflows.ffmpeg_ops.asyncio.create_subprocess_exec",
        side_effect=fake_ffprobe_exec,
    ):
        probe_task = asyncio.create_task(
            _video_has_audio_stream(dummy_video, lambda name: "/usr/bin/ffprobe")
        )
        await asyncio.wait_for(proc_started.wait(), timeout=2.0)
        assert len(spawned_procs) == 1
        probe_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe_task

    assert spawned_procs[0].returncode is not None


# ---------------------------------------------------------------------------
# 5. P2-05 (JobQueue bounded concurrent dispatch & clean stop)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_05_job_queue_bounded_concurrent_dispatch_and_stop(
    isolated_data_dir: Path,
) -> None:
    cfg = cf.make_settings(isolated_data_dir)
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        default_queue = cast(JobQueue, app.state.job_queue)
        assert default_queue._max_concurrent_jobs == 4
        await default_queue.stop()

        for idx in range(1, 5):
            await cf.seed_ready_runtime(
                db,
                runtime_id=f"rt_conc_{idx}",
                models=["wan-2.2-5b"],
                comfy_port=39240 + idx,
                tts_port=None,
            )

        queue = JobQueue(
            app=app,
            db=db,
            settings=cfg,
            event_bus=cast(EventBus, app.state.event_bus),
            artifact_store=cast(ArtifactStore, app.state.artifact_store),
            max_concurrent_jobs=3,
        )

        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        active_now = 0
        peak_active = 0

        async def fake_dispatch(**kwargs: Any) -> tuple[bytes, str, str]:
            nonlocal active_now, peak_active
            active_now += 1
            peak_active = max(peak_active, active_now)
            try:
                if str(kwargs.get("prompt")) == "slow-blocker":
                    slow_started.set()
                    await release_slow.wait()
                else:
                    await asyncio.sleep(0.03)
                return cf.make_mp4(), "video/mp4", "out.mp4"
            finally:
                active_now -= 1

        with patch("app.jobs.queue.dispatch_inference", side_effect=fake_dispatch):
            await queue.start()
            slow_job = await queue.enqueue_job(
                kind="video",
                model_id="wan-2.2-5b",
                runtime_id="rt_conc_1",
                api_key_id=None,
                prompt="slow-blocker",
                params={"duration_sec": 2},
            )
            await asyncio.wait_for(slow_started.wait(), timeout=2.0)

            # Enqueue 3 fast jobs while slow_job is still running; they MUST NOT be head-of-line
            # blocked by slow_job, and peak concurrency MUST stay bounded by max_concurrent_jobs=3!
            fast_jobs = [
                await queue.enqueue_job(
                    kind="video",
                    model_id="wan-2.2-5b",
                    runtime_id=f"rt_conc_{i}",
                    api_key_id=None,
                    prompt=f"fast-{i}",
                    params={"duration_sec": 2},
                )
                for i in (2, 3, 4)
            ]

            deadline = asyncio.get_running_loop().time() + 2.0
            while asyncio.get_running_loop().time() < deadline:
                states = [await queue.get_job(j.id) for j in fast_jobs]
                if all(st is not None and st.status == "succeeded" for st in states):
                    break
                await asyncio.sleep(0.02)
            else:
                pytest.fail("Fast jobs were blocked by slow in-flight job!")

            assert 2 <= peak_active <= 3
            still_running = await queue.get_job(slow_job.id)
            assert still_running is not None and still_running.status == "running"

            # Stopping the queue must cleanly cancel and await remaining in-flight tasks
            await queue.stop()
            assert len(queue._in_flight) == 0
            assert len(queue._active_tasks) == 0
            stopped_slow = await queue.get_job(slow_job.id)
            assert stopped_slow is not None and stopped_slow.status == "canceled"
