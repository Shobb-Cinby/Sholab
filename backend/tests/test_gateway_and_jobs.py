"""Unit and ASGI integration tests for Slice S3 (Catalog, Adapters, Jobs, Gateway)."""

import asyncio
import base64
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi import UploadFile

from app.adapters import comfy_client as cc
from app.adapters import mock_inference as mi
from app.adapters.tts_client import TtsClient
from app.catalog import registry as reg
from app.catalog.hf_search import search_huggingface_models
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.jobs.artifacts import ArtifactStore, read_validated_upload, validate_slug_id
from app.main import create_app
from tests import conftest as ct


@asynccontextmanager
async def _no_writes(db):
    @asynccontextmanager
    async def _fail():
        raise AssertionError("DB write_transaction() invoked during GET!")
        yield
    with patch.object(db, "write_transaction", side_effect=_fail):
        yield
async def _req(c, m, u, code=200, err=None, h=None, **kw):
    r = await c.request(m, u, headers=h, **kw)
    assert r.status_code == code, f"{m} {u} -> {r.status_code}: {r.text}"
    assert err is None or r.json()["error"]["code"] == err
    return r
async def _g(c, u, h=None, code=200):
    return await _req(c, "GET", u, code, h=h)
async def _p(c, u, j=None, h=None, code=200, err=None, **kw):
    return await _req(c, "POST", u, code, err, h, json=j, **kw)
def _n(k, fn, sub="", t="output", **kw):
    return {k: [{"filename": fn, "subfolder": sub, "type": t, **kw}]}
def _m(m, p, **kw):
    return {"model": m, "prompt": p, **kw}
def _hf(rid, tag, dl, lk, gt, dt, tags):
    return {"id": rid, "pipeline_tag": tag, "downloads": dl, "likes": lk, "gated": gt,
            "lastModified": dt, "tags": tags}
def _raises(fn, *a, st=400, code=None):
    with pytest.raises(AppError) as e:
        fn(*a)
    assert e.value.status_code == st and (code is None or e.value.code == code)
async def test_catalog_profiles_licenses_and_vram_budget(admin_client):
    p = (await _g(admin_client, "/api/admin/catalog")).json()
    gpus = {g["gpu_type"]: g for g in p["gpus"]}
    assert set(gpus) == {"T4", "L4", "A100", "G4", "H100"}
    exp_g = {"T4": (15.0, 1.15, 2.0, False, False), "L4": (22.5, 1.94, 2.5, False, False),
             "A100": (40.0, 6.77, 4.0, True, True), "G4": (96.0, 10.05, 6.0, True, False),
             "H100": (80.0, 18.05, 6.0, True, True)}
    for k, (v, cu, hd, co, hc) in exp_g.items():
        g = gpus[k]
        assert (g["vram_gb"], g["cu_per_hour"], g["safety_headroom_gb"]) == (v, cu, hd)
        assert (g["supports_cohost"], g["high_cost"]) == (co, hc)
    assert (gpus["T4"]["default_cu_per_hour"], gpus["T4"]["cu_rate_source"]) == (1.15, "reference")
    models = {m["id"]: m for m in p["models"]}
    exp = {"qwen-image-2.1-int8", "qwen-image-2.1-gguf", "flux2-klein-4b", "flux2-dev-32b", "z-image-turbo", "chroma-base",  # noqa: E501
           "wan-2.2-5b", "wan-2.2-moe-27b", "minimax-h3-standard", "kokoro-82m", "qwen3-tts", "indextts2"}  # noqa: E501
    assert len(models) >= 12 and exp.issubset(models.keys())
    mm, idx = models["minimax-h3-standard"], models["indextts2"]
    assert mm["license_tier"] == "restricted" and mm["license_warning"]
    assert any(k in mm["license_warning"] for k in ("US", "EU", "MiniMax", "受限地区"))
    assert (idx["engine"], idx["license_tier"]) == ("tts", "non_commercial")
    assert reg.validate_launch_selection("T4", ["wan-2.2-5b"])[2] == 14.0
    assert reg.validate_launch_selection("L4", ["minimax-h3-standard"])[2] == 22.0
    _, sp, vr = reg.validate_launch_selection("G4", ["flux2-dev-32b", "wan-2.2-moe-27b", "qwen3-tts"])  # noqa: E501
    assert (len(sp), vr) == (3, 88.0)
    for g, ms, code in [("T4", [], None), ("G4", ["non-existent-model"], "unknown_model"), ("G4", ["kokoro-82m", "kokoro-82m"], "duplicate_models"),  # noqa: E501
                        ("T4", ["flux2-dev-32b"], "incompatible_gpu"), ("T4", ["kokoro-82m", "qwen3-tts"], "cohost_not_supported"),  # noqa: E501
                        ("A100", ["wan-2.2-moe-27b"], "vram_budget_exceeded"), ("A100", ["flux2-dev-32b", "kokoro-82m"], "vram_budget_exceeded")]:  # noqa: E501
        _raises(reg.validate_launch_selection, g, ms, code=code)
    assert reg.get_catalog().gpus[0].gpu_type == "T4"
    assert reg.get_gpu_profile("H100").vram_gb == 80.0
    assert reg.get_model_spec("kokoro-82m") is not None and reg.get_model_spec("missing") is None
async def test_comfyui_gifs_videos_images_extraction_and_clients():
    n1, n2 = _n("images", "preview_0001.png", "temp", "temp"), _n("gifs", "wan_out_0001.mp4", "video")  # noqa: E501
    ext = cc.extract_comfyui_outputs({"p": {"outputs": {"3": n1, "9": n2}}})
    assert [(i["media_kind"], i["filename"]) for i in ext] == [("gifs", "wan_out_0001.mp4"), ("images", "preview_0001.png")]  # noqa: E501
    outs = {"1": _n("audio", "narration.wav"), "2": _n("images", "frame.png"), "3": _n("gifs", "anim.webm"), "4": _n("videos", "master.mp4", "vid")}  # noqa: E501
    ext2 = cc.extract_comfyui_outputs({"outputs": outs})
    assert [i["media_kind"] for i in ext2] == ["videos", "gifs", "images", "audio"]
    assert [i["filename"] for i in ext2] == ["master.mp4", "anim.webm", "frame.png", "narration.wav"]  # noqa: E501
    polls, mp4, prog = 0, mi.generate_mock_mp4("comfy-transport-test"), []
    def ch(req):
        nonlocal polls
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "pid_abc123"})
        if req.url.path == "/history/pid_abc123":
            polls += 1
            b = {} if polls == 1 else {"pid_abc123": {"outputs": {"12": _n("gifs", "clip.mp4")}}}
            return httpx.Response(200, json=b)
        if req.url.path == "/view" and req.url.params["filename"] == "clip.mp4":
            return httpx.Response(200, content=mp4, headers={"Content-Type": "application/octet-stream"})  # noqa: E501
        return httpx.Response(404)
    comfy = cc.ComfyClient(port=39210, transport=httpx.MockTransport(ch))
    try:
        res = await comfy.generate(model_id="wan-2.2-5b", kind="video", prompt="waves",
                                   poll_interval_sec=0.01, on_progress=lambda p: asyncio.sleep(0, prog.append(p)))  # noqa: E501
        assert res == (mp4, "video/mp4", "clip.mp4") and 75.0 in prog
    finally:
        await comfy.aclose()
    wav = mi.generate_mock_wav("hello tts")
    def th(req):
        ok = req.url.path == "/v1/audio/speech" or (
            req.url.path == "/v1/audio/clone" and b"RIFF" in req.content)
        hdr = {"Content-Type": "audio/wav"}
        return httpx.Response(200, content=wav, headers=hdr) if ok else httpx.Response(404)
    tts = TtsClient(port=39211, transport=httpx.MockTransport(th))
    try:
        r1 = await tts.synthesize_speech(model="kokoro-82m", text="hi")
        r2 = await tts.clone_voice(model="indextts2", text="clone", reference_audio=wav)
        assert r1[:2] == (wav, "audio/wav") and r2[:2] == (wav, "audio/wav")
    finally:
        await tts.aclose()
async def test_offline_model_returns_503_with_zero_autospawn(app, admin_client):
    h = {"Authorization": f"Bearer {await ct.create_api_key(admin_client)}"}
    assert (await _g(admin_client, "/v1/models", h)).json() == {"object": "list", "data": []}
    for path, body in [("/v1/images/generations", _m("flux2-klein-4b", "lighthouse")),
                       ("/v1/videos/generations", _m("wan-2.2-5b", "sunset")),
                       ("/v1/audio/speech", {"model": "kokoro-82m", "input": "offline"}),
                       ("/instances/rt_offline_01/v1/images/generations", _m("flux2-klein-4b", "pin"))]:  # noqa: E501
        r = await _p(admin_client, path, body, h, 503, "model_not_running")
        assert "type" in r.json()["error"]
    async with app.state.db.connection() as conn:
        row = await (await conn.execute("SELECT COUNT(*) FROM runtimes;")).fetchone()
    assert row is not None and int(row[0]) == 0
async def test_end_to_end_mock_gateway_image_video_range206_and_tts(app, admin_client):
    db, old, c = app.state.db, "2026-01-01T00:00:00Z", admin_client
    f2, w5, q3, i2 = "flux2-klein-4b", "wan-2.2-5b", "qwen3-tts", "indextts2"
    rt = await ct.seed_ready_runtime(db, models=[f2, w5, q3, i2], last_activity_at=old)
    h = {"Authorization": f"Bearer {await ct.create_api_key(c)}"}
    assert {i["id"] for i in (await _g(c, "/v1/models", h)).json()["data"]} == {f2, w5, q3, i2}
    url = (await _p(c, "/v1/images/generations", _m(f2, "harbor", response_format="url"), h)).json()["data"][0]["url"]  # noqa: E501
    assert url.startswith("/v1/artifacts/art_")
    async with db.connection() as conn:
        q = "SELECT last_activity_at FROM runtimes WHERE id=?"
        row = await (await conn.execute(q, (rt,))).fetchone()
    assert row is not None and str(row["last_activity_at"]) > old
    ar, png_h = await _g(c, url, h), b"\x89PNG\r\n\x1a\n"
    assert ar.headers["content-type"].startswith("image/png") and ar.content.startswith(png_h)
    pr = await _p(c, f"/instances/{rt}/v1/images/generations", _m(f2, "pin", response_format="b64_json"), h)  # noqa: E501
    assert base64.b64decode(pr.json()["data"][0]["b64_json"]).startswith(png_h)
    pf = {"image": ("src.png", mi.generate_mock_png("src"), "image/png")}
    bad_f = {"image": ("e.png", b"NOT_AN_IMAGE_HEADER_123456", "image/png")}
    ssrf_d = _m(f2, "ssrf", image_url="http://169.254.169.254/latest/meta-data/")
    await _p(c, "/v1/images/edits", None, h, data=_m(f2, "night"), files=pf)
    await _p(c, "/v1/images/edits", None, h, 400, "remote_url_forbidden", data=ssrf_d, files=pf)
    await _p(c, "/v1/images/edits", None, h, 400, "unsupported_media_type", data=_m(f2, "b"), files=bad_f)  # noqa: E501
    t0 = time.perf_counter()
    vb = (await _p(c, "/v1/videos/generations", _m(w5, "mtn", duration_sec=5), h, 202)).json()
    jid = vb["id"]
    assert (time.perf_counter() - t0) < 0.5
    assert [vb[k] for k in ("job_id", "object", "status", "poll_url")] == [jid, "video.job", "queued", f"/v1/videos/generations/{jid}"]  # noqa: E501
    fin = await ct.poll_until_terminal(c, f"/v1/videos/generations/{jid}", headers=h)
    dl = f"/v1/videos/generations/{jid}/content"
    assert [fin[k] for k in ("status", "progress", "download_url", "video_url")] == ["succeeded", 100.0, dl, dl]  # noqa: E501
    assert (await _g(c, f"/v1/videos/{jid}", h)).json()["status"] == "succeeded"
    rr = await _g(c, dl, {**h, "Range": "bytes=0-15"}, 206)
    assert "content-range" in {k.lower() for k in rr.headers}
    assert len(rr.content) == 16 and rr.content[4:8] == b"ftyp"
    r_al = await _g(c, f"/v1/videos/{jid}/content", {**h, "Range": "bytes=4-7"}, 206)
    assert r_al.content == b"ftyp"
    tw = await _p(c, "/v1/audio/speech", {"model": q3, "input": "语音测试", "response_format": "wav"}, h)  # noqa: E501
    assert tw.headers["content-type"].startswith("audio/wav") and tw.content[:4] == b"RIFF"
    assert tw.content[8:12] == b"WAVE"
    tm = await _p(c, "/v1/audio/speech", {"model": q3, "input": "MP3", "response_format": "mp3"}, h)
    assert tm.headers["content-type"].startswith("audio/mpeg")
    wf = {"reference_audio": ("s.wav", mi.generate_mock_wav("ref"), "audio/wav")}
    cr = await _p(c, "/v1/audio/clone", None, h, data={"model": i2, "input": "克隆"}, files=wf)
    assert cr.headers["content-type"].startswith("audio/wav") and cr.content[:4] == b"RIFF"
    bf = {"reference_audio": ("f.wav", b"NOT_AUDIO_BYTES_AT_ALL", "audio/wav")}
    await _p(c, "/v1/audio/clone", None, h, 400, "unsupported_media_type", data={"model": i2, "input": "b"}, files=bf)  # noqa: E501
    jr = (await _g(c, "/api/admin/jobs?kind=video&status=succeeded")).json()["items"]
    adl = next(j["download_url"] for j in jr if j["id"] == jid)
    assert adl.startswith("/api/admin/artifacts/")
    assert (await _g(c, adl, {"Range": "bytes=0-7"}, 206)).content[4:8] == b"ftyp"
async def test_job_cancel_and_emergency_cancel_all(app, admin_client):
    await ct.seed_ready_runtime(app.state.db, models=["wan-2.2-5b"])
    jq = app.state.job_queue
    kw = {"kind": "video", "model_id": "wan-2.2-5b", "runtime_id": "rt_ready_test_01", "api_key_id": None, "params": {}}  # noqa: E501
    j1 = await jq.create_job_record(**kw, prompt="c1", status="queued")
    r_c = await _p(admin_client, f"/api/admin/jobs/{j1.id}/cancel")
    assert r_c.json()["status"] == "canceled"
    j2 = await jq.create_job_record(**kw, prompt="c2", status="running", progress=25.0)
    assert await jq.cancel_all_active_jobs() >= 1
    fj2 = await jq.get_job(j2.id, for_admin=True)
    assert fj2 is not None and fj2.status == "canceled"
async def test_upload_oversize_413_midstream_abort(isolated_data_dir: Path):
    chunks = 0
    class Inf:
        def read(self, size=-1):
            nonlocal chunks
            chunks += 1
            return b"\x89PNG\r\n\x1a\n" + (b"X" * (65536 - 8))
    with pytest.raises(AppError) as e:
        up = UploadFile(filename="huge.png", file=Inf())  # type: ignore[arg-type]
        await read_validated_upload(up, max_bytes=1024**2, allowed_kind="image", chunk_size=65536)
    assert (e.value.status_code, e.value.code, chunks) == (413, "payload_too_large", 17)
    capped = create_app(settings=ct.make_settings(isolated_data_dir, max_upload_bytes=1024 * 1024))
    async with capped.router.lifespan_context(capped):
        await ct.seed_ready_runtime(capped.state.db, models=["flux2-klein-4b"])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=capped), base_url="http://testserver") as ac:  # noqa: E501
            await _p(ac, "/api/auth/login", {"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD})  # noqa: E501
            big = mi.generate_mock_png("header") + (b"\x00" * (1024 * 1024 + 4096))
            f = {"image": ("big.png", big, "image/png")}
            await _p(ac, "/v1/images/edits", None, None, 413, "payload_too_large", data=_m("flux2-klein-4b", "big"), files=f)  # noqa: E501
async def test_path_traversal_and_symlink_rejection(app, admin_client):
    store: ArtifactStore = app.state.artifact_store
    for bad in ("../studio.db", "..\\studio.db", "art/../../etc/passwd", "short", "a" * 80):
        _raises(validate_slug_id, bad)
    _raises(store.resolve_contained_path, "../studio.db")
    for u in ("/v1/artifacts/..%2Fstudio.db", "/v1/artifacts/..%5Cstudio.db", "/v1/artifacts/sub/../studio.db",  # noqa: E501
              "/api/admin/artifacts/..%2Fstudio.db", "/api/admin/artifacts/sub/../studio.db"):
        await _g(admin_client, u, code=400)
    sec = store.root_dir.parent / "outside_secret.txt"
    sec.write_text("top-secret", encoding="utf-8")
    try:
        os.symlink(sec, store.root_dir / "art_symlink_escape_01.png")
    except OSError:
        pass
    else:
        with pytest.raises(AppError) as se:
            store.resolve_contained_path("art_symlink_escape_01.png")
        assert se.value.status_code in (400, 403)
async def test_artifact_24h_ttl_expiry_and_fifo_disk_eviction(isolated_data_dir: Path):
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    db = Database(isolated_data_dir / "ttl_fifo.db")
    await db.initialize()
    sql = ("INSERT INTO jobs (id, kind, model_id, status, progress, created_at) "
           "VALUES (?, 'image', 'flux2-klein-4b', 'succeeded', 100.0, ?)")
    async with db.write_transaction() as conn:
        for i in range(1, 5):
            await conn.execute(sql, (f"job_evict_test_00{i}", now.isoformat().replace("+00:00", "Z")))  # noqa: E501
    cfg = Settings(driver_mode="mock", data_dir=isolated_data_dir)
    assert (cfg.artifact_ttl_sec, cfg.artifact_max_bytes) == (86400, 2 * 1024**3)
    d_a = isolated_data_dir / "artifacts"
    store = ArtifactStore(db=db, root_dir=d_a, ttl_sec=86400, max_total_bytes=2000, clock=lambda: now)  # noqa: E501
    arts = []
    for i, ch in enumerate((b"A", b"B", b"C"), 1):
        arts.append(await store.store_bytes(job_id=f"job_evict_test_00{i}", data=ch * 800,
                                            filename=f"{i}.png", mime_type="image/png", artifact_id=f"art_fifo_0{i}"))  # noqa: E501
        now += timedelta(seconds=10)
    a1, a2, a3 = arts
    assert not (d_a / a1.storage_path).exists() and (d_a / a2.storage_path).is_file()
    assert (d_a / a3.storage_path).is_file()
    with pytest.raises(AppError) as ee:
        await store.get_artifact_for_read(a1.id)
    assert ee.value.status_code == 404
    now += timedelta(hours=24, seconds=5)
    with pytest.raises(AppError) as te:
        await store.get_artifact_for_read(a2.id)
    assert (te.value.status_code, te.value.code) == (404, "artifact_expired")
    assert await store.prune() == 2 and not (d_a / a2.storage_path).exists()
    assert not (d_a / a3.storage_path).exists()
async def test_zero_db_writes_on_all_get_endpoints_and_lf_endings(app, admin_client):
    db = app.state.db
    await ct.seed_ready_runtime(db, models=["flux2-klein-4b", "wan-2.2-5b"])
    h = {"Authorization": f"Bearer {await ct.create_api_key(admin_client)}"}
    ir = await _p(admin_client, "/v1/images/generations", _m("flux2-klein-4b", "get-check"), h)
    art_id = ir.json()["data"][0]["url"].rsplit("/", 1)[-1]
    jid = (await _p(admin_client, "/v1/videos/generations", _m("wan-2.2-5b", "vid"), h, 202)).json()["id"]  # noqa: E501
    await ct.poll_until_terminal(admin_client, f"/v1/videos/{jid}", headers=h)
    await asyncio.wait_for(app.state.job_queue._queue.join(), timeout=5.0)
    dbp = db.db_path
    before = ct.sqlite_data_version(dbp)
    async with _no_writes(db):
        checks = [("/api/admin/catalog", {}), ("/api/admin/jobs", {}), (f"/api/admin/artifacts/{art_id}", {"Range": "bytes=0-15"}),  # noqa: E501
                  ("/v1/models", h), (f"/v1/videos/generations/{jid}", h), (f"/v1/videos/{jid}", h),
                  (f"/v1/videos/generations/{jid}/content", {**h, "Range": "bytes=0-15"}), (f"/v1/videos/{jid}/content", h), (f"/v1/artifacts/{art_id}", h)]  # noqa: E501
        for p, hdr in checks:
            assert (await admin_client.get(p, headers=hdr)).status_code in (200, 206)
    assert ct.sqlite_data_version(dbp) == before
def test_s3_lf_line_endings():
    b = ct.REPO_ROOT / "backend/app"
    files = [*b.glob("catalog/*.py"), *b.glob("adapters/*.py"), *b.glob("jobs/*.py"), b / "routers/catalog.py",  # noqa: E501
             b / "routers/jobs.py", b / "routers/gateway.py", ct.REPO_ROOT / "backend/tests/test_gateway_and_jobs.py"]  # noqa: E501
    ct.assert_lf_line_endings(files)
async def test_single_and_multi_instance_mode_switching_and_dynamic_catalog_import(
    app, admin_client
):
    c, u = admin_client, "/api/admin/runtimes"
    b1 = {"gpu_type": "G4", "models": ["flux2-klein-4b", "kokoro-82m"], "instance_mode": "single"}
    await _p(c, u, b1, None, 400, "single_mode_requires_one_model")
    b2 = {"gpu_type": "T4", "models": ["qwen-image-2.1-gguf", "kokoro-82m"], "instance_mode": "multi"}  # noqa: E501
    rt = (await _p(c, u, b2, None, 201)).json()
    assert rt["instance_mode"] == "multi" and rt["comfy_local_port"] and rt["tts_local_port"]
    await _p(c, f"{u}/{rt['id']}/stop")
    b3 = {"gpu_type": "T4", "models": ["flux2-klein-4b", "qwen3-tts"], "instance_mode": "multi"}
    await _p(c, u, b3, None, 400, "vram_budget_exceeded")
    mod = {"id": "chatterbox-turbo-tts", "display_name": "Chatterbox Turbo TTS", "kind": "audio", "engine": "tts",  # noqa: E501
           "precision": "FP16", "vram_gb": 6.0, "cold_start_eta_sec": 40, "compatible_gpus": ["T4", "L4", "A100", "G4", "H100"],  # noqa: E501
           "license_name": "MIT", "license_tier": "permissive", "description": "MIT 协议高速零样本语音克隆",  # noqa: E501
           "default_params": {"response_format": "wav"}, "hf_repo": "ResembleAI/chatterbox-turbo", "release_date": "2026-11-28", "tags": ["open-weights", "tts"]}  # noqa: E501
    imp = (await _p(c, "/api/admin/catalog/import", {"models": [mod]})).json()
    assert imp["imported_count"] == 1 and "chatterbox-turbo-tts" in imp["model_ids"]
    async with _no_writes(app.state.db):
        cats = (await _g(c, "/api/admin/catalog")).json()["models"]
        ce = next(m for m in cats if m["id"] == "chatterbox-turbo-tts")
        assert (ce["source"], ce["hf_repo"]) == ("custom", "ResembleAI/chatterbox-turbo")
    b4 = {"gpu_type": "T4", "models": ["chatterbox-turbo-tts"], "instance_mode": "single"}
    rtc = (await _p(c, u, b4, None, 201)).json()
    assert rtc["instance_mode"] == "single"
    v1_m = (await _g(c, "/v1/models")).json()["data"]
    assert any(i["id"] == "chatterbox-turbo-tts" for i in v1_m)
    await _p(c, f"{u}/{rtc['id']}/stop")
    dr = (await _req(c, "DELETE", "/api/admin/catalog/models/chatterbox-turbo-tts")).json()
    assert not any(m["id"] == "chatterbox-turbo-tts" for m in dr["models"])
async def test_hf_fuzzy_search_inference_zero_db_writes_and_import(app, admin_client):
    sr = await search_huggingface_models("q")
    assert sr.query == "q" and sr.items == []
    rows = [
        _hf("Qwen/Qwen3-TTS-12Hz-1.7B-Base", None, 4101587, 623, None, "2026-11-20T09:15:00.000Z", ["safetensors", "qwen3_tts", "license:apache-2.0", "region:us"]),  # noqa: E501
        _hf("Wan-AI/Wan2.2-T2V-14B-GGUF", "text-to-video", 550000, 900, True, "2026-11-18T00:00:00Z", ["gguf", "text-to-video", "license:apache-2.0"]),  # noqa: E501
        _hf("black-forest-labs/FLUX.2-Klein-9B", "text-to-image", 310000, 420, False, "2026-11-10T12:00:00Z", ["diffusers", "license:other"]),  # noqa: E501
    ]
    tr = httpx.MockTransport(lambda _: httpx.Response(200, json=rows))
    async with httpx.AsyncClient(transport=tr) as mc:
        res = await search_huggingface_models("qwen3", kind="video", limit=5, client=mc)
    assert len(res.items) == 3 and res.items[0].repo_id == "Wan-AI/Wan2.2-T2V-14B-GGUF"
    assert res.items[0].gated is True
    s0 = res.items[0].suggested_spec
    assert (s0.kind, s0.precision, s0.license_tier) == ("video", "GGUF Q4", "restricted")
    th = next(i for i in res.items if i.repo_id == "Qwen/Qwen3-TTS-12Hz-1.7B-Base").suggested_spec
    assert (th.id, th.kind, th.engine, th.hf_repo, th.release_date, th.license_tier) == (
        "qwen3-tts-12hz-1.7b-base", "audio", "tts", "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "2026-11-20", "permissive")  # noqa: E501
    err_tr = httpx.MockTransport(lambda _: httpx.Response(503, json={"error": "Unavailable"}))
    async with httpx.AsyncClient(transport=err_tr) as bc:
        with pytest.raises(AppError) as e:
            await search_huggingface_models("qwen3", client=bc)
        assert (e.value.status_code, e.value.code) == (502, "hf_search_unavailable")
    async def _hook(q, *, kind=None, limit=8):
        async with httpx.AsyncClient(transport=tr) as mc:
            return await search_huggingface_models(q, kind=kind, limit=limit, client=mc)
    app.state.hf_search_fn = _hook
    db = app.state.db
    try:
        before = ct.sqlite_data_version(db.db_path)
        async with _no_writes(db):
            pl = (await _g(admin_client, "/api/admin/catalog/hf-search?q=qwen3&limit=5")).json()
            assert pl["query"] == "qwen3" and len(pl["items"]) == 3
        assert ct.sqlite_data_version(db.db_path) == before
    finally:
        app.state.hf_search_fn = None
    spec = next(i["suggested_spec"] for i in pl["items"] if i["repo_id"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base")  # noqa: E501
    imp_m = (await _p(admin_client, "/api/admin/catalog/import", {"models": [spec]})).json()
    assert spec["id"] in imp_m["model_ids"]
    cat_m = (await _g(admin_client, "/api/admin/catalog")).json()["models"]
    assert any(m["id"] == spec["id"] and m["hf_repo"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base" for m in cat_m)  # noqa: E501
    await _req(admin_client, "DELETE", f"/api/admin/catalog/models/{spec['id']}")


@pytest.mark.asyncio
async def test_hf_search_real_metadata_vram_and_llm_classification():
    seen_urls: list[str] = []
    rows = [
        {
            "id": "deepseek-ai/DeepSeek-V4.1-Flash",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "license:mit"],
            "downloads": 667300,
            "likes": 4900,
            "safetensors": {
                "parameters": {"BF16": 1976441856, "F32": 42307282, "F8_E4M3": 204015223296, "I8": 557171343360},  # noqa: E501
                "total": 763205315794,
            },
        },
        {
            "id": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "text-generation"],
            "downloads": 2700000,
            "likes": 631,
            "gguf": {"total": 196613849600, "totalFileSize": 110595290816},
        },
        {
            "id": "jesdga/DeepSeek-V4.1-Flash-1017-Basalt",
            "pipeline_tag": None,
            "tags": ["basalt", "moe", "license:mit"],
            "downloads": 707400,
            "likes": 27,
        },
        {
            "id": "Qwen/Qwen3-32B-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "license:apache-2.0"],
            "downloads": 120000,
            "likes": 500,
            "gguf": {"total": 32762123264, "totalFileSize": 19762149024},
        },
    ]

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, json=rows)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mc:
        res = await search_huggingface_models("DeepSeek-V4.1", limit=4, client=mc)

    assert seen_urls and "expand%5B%5D=safetensors" in seen_urls[0] and "expand%5B%5D=gguf" in seen_urls[0]  # noqa: E501
    assert "usedStorage" not in seen_urls[0]

    by_repo = {i.repo_id: i.suggested_spec for i in res.items}
    ds_fp = by_repo["deepseek-ai/DeepSeek-V4.1-Flash"]
    assert ds_fp.kind == "chat" and ds_fp.engine == "llm"
    assert ds_fp.vram_gb > 700.0 and ds_fp.compatible_gpus == ["G4"]

    ds_gguf = by_repo["ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"]
    assert ds_gguf.kind == "chat" and ds_gguf.engine == "llm"
    assert ds_gguf.vram_gb == pytest.approx(118.5) and ds_gguf.compatible_gpus == ["G4"]

    ds_basalt = by_repo["jesdga/DeepSeek-V4.1-Flash-1017-Basalt"]
    assert ds_basalt.kind == "chat" and ds_basalt.engine == "llm"

    qwen_gguf = by_repo["Qwen/Qwen3-32B-GGUF"]
    assert qwen_gguf.kind == "chat" and qwen_gguf.engine == "llm"
    assert qwen_gguf.vram_gb == pytest.approx(21.0) and "L4" in qwen_gguf.compatible_gpus


async def test_comfy_config_workflow_injection_and_reverse_proxy_isolation(app, admin_client):
    wf = cc.build_comfy_workflow
    fwf = wf(model_id="flux2-klein-4b", kind="image", prompt="a futuristic neon lantern", params={"size": "1024x1024", "steps": 8, "cfg": 1.0, "seed": 123}, template_name="flux2_klein_zimage.json")  # noqa: E501
    assert fwf["4"]["inputs"]["text"] == "a futuristic neon lantern" and fwf["8"]["inputs"]["steps"] == 8  # noqa: E501
    qwf = wf(model_id="qwen-image-2.1-gguf", kind="image", prompt="ink wash bamboo", params={}, template_name="qwen_image_2_1.json")  # noqa: E501
    assert "6" not in qwf and "8" not in qwf
    raw = {"3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0], "seed": 1, "steps": 12, "cfg": 5.0}}, "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "old prompt"}}, "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad"}}}  # noqa: E501
    inj = wf(model_id="custom-flux", kind="image", prompt="brand new dragon", params={"seed": 999, "steps": 30}, custom_workflow=raw)  # noqa: E501
    assert (inj["6"]["inputs"]["text"], inj["3"]["inputs"]["seed"], inj["3"]["inputs"]["steps"]) == ("brand new dragon", 999, 30)  # noqa: E501
    u_cfg = "/api/admin/catalog/models/flux2-klein-4b/comfy-config"
    bad_node = {"custom_nodes": [{"repo_url": "http://evil.local/node;rm -rf /"}], "hf_files": []}
    await _req(admin_client, "PUT", u_cfg, 400, "invalid_custom_node_url", json=bad_node)
    bad_hf = {"repo_id": "owner/repo", "filename": "../../etc/passwd", "target_subdir": "diffusion_models"}  # noqa: E501
    await _req(admin_client, "PUT", u_cfg, 400, "invalid_hf_filename", json={"custom_nodes": [], "hf_files": [bad_hf]})  # noqa: E501
    ok_body = {"comfy_workflow_json": raw, "custom_nodes": [{"repo_url": "https://github.com/city96/ComfyUI-GGUF"}], "hf_files": [{"repo_id": "black-forest-labs/FLUX.2-klein-4B", "filename": "flux2-klein-4b.safetensors", "target_subdir": "diffusion_models"}]}  # noqa: E501
    ok = (await _req(admin_client, "PUT", u_cfg, json=ok_body)).json()
    uf = next(m for m in ok["models"] if m["id"] == "flux2-klein-4b")
    assert uf["comfy_workflow_json"] == raw and uf["hf_files"][0]["filename"] == "flux2-klein-4b.safetensors"  # noqa: E501
    rt_id = await ct.seed_ready_runtime(app.state.db, models=["flux2-klein-4b"], comfy_port=39211)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as anon:  # noqa: E501
        await _g(anon, f"/comfyui/{rt_id}/", code=401)
        r_b = await anon.get(f"/comfyui/{rt_id}/", headers={"Authorization": "Bearer sk-colab-fakekey"})  # noqa: E501
        assert r_b.status_code in {401, 403}
    cookies = []
    html = '<html><head><title>ComfyUI</title></head><body><script src="/assets/index.js"></script></body></html>'  # noqa: E501
    def _ph(req):
        cookies.append(req.headers.get("cookie"))
        if req.url.path == "/":
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=html)  # noqa: E501
        return httpx.Response(200, json={"system": {"comfyui_version": "0.3.x"}})
    app.state.extra_deps["comfy_proxy_transport"] = httpx.MockTransport(_ph)
    try:
        rr = await admin_client.get(f"/comfyui/{rt_id}", follow_redirects=False)
        assert rr.status_code == 307 and rr.headers["location"] == f"/comfyui/{rt_id}/"
        async with _no_writes(app.state.db):
            rh = await _g(admin_client, f"/comfyui/{rt_id}/")
            assert f'<base href="/comfyui/{rt_id}/">' in rh.text
            assert f'src="/comfyui/{rt_id}/assets/index.js"' in rh.text
            assert f'var P = "/comfyui/{rt_id}"' in rh.text
            assert (await _g(admin_client, f"/comfyui/{rt_id}/system_stats")).json()["system"]["comfyui_version"] == "0.3.x"  # noqa: E501
        assert all(c is None for c in cookies)
    finally:
        app.state.extra_deps.pop("comfy_proxy_transport", None)
        await admin_client.delete("/api/admin/catalog/models/flux2-klein-4b")
async def test_gpu_rate_custom_update_reset_and_validation(admin_client):
    u = "/api/admin/catalog/gpu-rates"
    await _req(admin_client, "PUT", u, 400, json={"rates": {"A100": 0}})
    r1 = (await _req(admin_client, "PUT", u, json={"rates": {"A100": 5.37, "L4": 1.54}})).json()
    g = {x["gpu_type"]: x for x in r1["gpus"]}
    assert g["A100"]["cu_per_hour"] == pytest.approx(5.37) and g["A100"]["default_cu_per_hour"] == pytest.approx(6.77)  # noqa: E501
    assert g["A100"]["cu_rate_source"] == "custom" and g["A100"]["cu_rate_updated_at"] is not None
    assert g["L4"]["cu_per_hour"] == pytest.approx(1.54) and g["L4"]["cu_rate_source"] == "custom"
    assert g["T4"]["cu_rate_source"] == "reference"
    r2 = (await _req(admin_client, "PUT", u, json={"rates": {"A100": None}})).json()
    g2 = {x["gpu_type"]: x for x in r2["gpus"]}
    assert g2["A100"]["cu_per_hour"] == pytest.approx(6.77) and g2["A100"]["cu_rate_source"] == "reference"  # noqa: E501
    assert g2["L4"]["cu_per_hour"] == pytest.approx(1.54)
    # Independent A100-40GB vs A100-80GB variant rates must never overwrite each other
    r3 = (
        await _req(admin_client, "PUT", u, json={"rates": {"A100-40GB": 7.15, "A100-80GB": 10.88}})
    ).json()
    g3 = {x["gpu_type"]: x for x in r3["gpus"]}
    vars3 = {v["variant_id"]: v for v in g3["A100"]["variants"]}
    assert set(vars3) == {"A100-40GB", "A100-80GB"}
    assert vars3["A100-40GB"]["cu_per_hour"] == pytest.approx(7.15)
    assert vars3["A100-40GB"]["cu_rate_source"] == "custom"
    assert vars3["A100-80GB"]["cu_per_hour"] == pytest.approx(10.88)
    assert vars3["A100-80GB"]["default_cu_per_hour"] == pytest.approx(9.59)
    assert vars3["A100-80GB"]["cu_rate_source"] == "custom"
    # Resetting only A100-40GB keeps A100-80GB intact
    r4 = (await _req(admin_client, "PUT", u, json={"rates": {"A100-40GB": None}})).json()
    vars4 = {v["variant_id"]: v for v in {x["gpu_type"]: x for x in r4["gpus"]}["A100"]["variants"]}
    assert vars4["A100-40GB"]["cu_per_hour"] == pytest.approx(6.77)
    assert vars4["A100-40GB"]["cu_rate_source"] == "reference"
    assert vars4["A100-80GB"]["cu_per_hour"] == pytest.approx(10.88)
    await admin_client.put(u, json={"rates": {"L4": None, "A100-80GB": None}})


@pytest.mark.asyncio
async def test_openai_chat_completions_sync_stream_tools_vision_and_ssrf(app, admin_client):
    h = {"Authorization": f"Bearer {await ct.create_api_key(admin_client)}"}
    qwen_txt, qwen_vl = "qwen3-8b-instruct", "qwen2.5-vl-7b-instruct"
    base_msgs = [{"role": "user", "content": "Explain Colab GPU tunneling briefly."}]

    # a) Offline 503 with zero auto-spawn
    r_off = await _p(admin_client, "/v1/chat/completions", {"model": qwen_txt, "messages": base_msgs}, h, 503, "model_not_running")  # noqa: E501
    assert "type" in r_off.json()["error"]
    async with app.state.db.connection() as conn:
        cnt = await (await conn.execute("SELECT COUNT(*) FROM runtimes;")).fetchone()
    assert cnt is not None and int(cnt[0]) == 0

    # b) Launch ready runtime hosting both text & VLM models (non-null llm_local_port)
    rt = (await _p(admin_client, "/api/admin/runtimes", {"gpu_type": "G4", "models": [qwen_txt, qwen_vl], "instance_mode": "multi"}, code=201)).json()  # noqa: E501
    rt_id = rt["id"]
    assert rt["status"] == "ready" and rt["llm_local_port"] is not None

    # c) stream=False sync JSON + X-Job-Id + job record
    r_sync = await _p(admin_client, "/v1/chat/completions", {"model": qwen_txt, "messages": base_msgs, "stream": False}, h)  # noqa: E501
    b_sync = r_sync.json()
    assert b_sync["object"] == "chat.completion"
    assert str(b_sync["choices"][0]["message"]["content"]).strip()
    job_id = r_sync.headers.get("x-job-id")
    assert job_id
    jobs_sync = (await _g(admin_client, "/api/admin/jobs?kind=chat")).json()["items"]
    j_sync = next(j for j in jobs_sync if j["id"] == job_id)
    assert j_sync["kind"] == "chat" and j_sync["status"] == "succeeded"

    # d) stream=True SSE chunks ending with data: [DONE] + job succeeded
    chunks: list[dict] = []
    saw_done = False
    async with admin_client.stream("POST", "/v1/chat/completions", json={"model": qwen_txt, "messages": base_msgs, "stream": True}, headers=h) as s_resp:  # noqa: E501
        assert s_resp.status_code == 200
        assert s_resp.headers["content-type"].startswith("text/event-stream")
        s_job_id = s_resp.headers.get("x-job-id")
        assert s_job_id
        async for line in s_resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(payload))
    assert saw_done and len(chunks) >= 2
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    delta_text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks)
    assert delta_text.strip()
    jobs_stream = (await _g(admin_client, "/api/admin/jobs?kind=chat")).json()["items"]
    j_stream = next(j for j in jobs_stream if j["id"] == s_job_id)
    assert j_stream["kind"] == "chat" and j_stream["status"] == "succeeded"

    # e) tools -> tool_calls
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]  # noqa: E501
    r_tools = (await _p(admin_client, "/v1/chat/completions", {"model": qwen_txt, "messages": [{"role": "user", "content": "Weather in Tokyo?"}], "tools": tools}, h)).json()  # noqa: E501
    assert r_tools["choices"][0]["finish_reason"] == "tool_calls"
    assert r_tools["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"

    # f) Multimodal inline base64 accepted vs SSRF remote URL rejected
    b64_png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="  # noqa: E501
    vl_msgs = [{"role": "user", "content": [{"type": "text", "text": "Describe image"}, {"type": "image_url", "image_url": {"url": b64_png}}]}]  # noqa: E501
    r_vl = (await _p(admin_client, "/v1/chat/completions", {"model": qwen_vl, "messages": vl_msgs}, h)).json()  # noqa: E501
    assert r_vl["object"] == "chat.completion" and str(r_vl["choices"][0]["message"]["content"]).strip()  # noqa: E501
    ssrf_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://evil.example.com/ssrf.png"}}]}]  # noqa: E501
    await _p(admin_client, "/v1/chat/completions", {"model": qwen_vl, "messages": ssrf_msgs}, h, 400, "remote_url_forbidden")  # noqa: E501

    # g) Direct instance endpoint: 200 when ready, 503 when stopped
    r_pin = (await _p(admin_client, f"/instances/{rt_id}/v1/chat/completions", {"model": qwen_txt, "messages": base_msgs}, h)).json()  # noqa: E501
    assert r_pin["object"] == "chat.completion"

    # h) Pinned /instances/{rt_id}/v1/models (zero DB writes, ready -> models, stopped -> empty)
    async with _no_writes(app.state.db):
        r_pin_models = await _g(admin_client, f"/instances/{rt_id}/v1/models", h=h)
    pin_ids = [m["id"] for m in r_pin_models.json()["data"]]
    assert set(pin_ids) == {qwen_txt, qwen_vl}
    await _g(admin_client, "/instances/bad..id/v1/models", h=h, code=400)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as anon_client:
        await _g(anon_client, f"/instances/{rt_id}/v1/models", code=401)

    await _p(admin_client, f"/api/admin/runtimes/{rt_id}/stop")
    r_pin_stopped = await _g(admin_client, f"/instances/{rt_id}/v1/models", h=h)
    assert r_pin_stopped.json()["data"] == []
    await _p(admin_client, f"/instances/{rt_id}/v1/chat/completions", {"model": qwen_txt, "messages": base_msgs}, h, 503, "model_not_running")  # noqa: E501


@pytest.mark.asyncio
async def test_v1_scoped_cors_preflight_and_admin_isolation(admin_client):
    h_api = {"Authorization": f"Bearer {await ct.create_api_key(admin_client)}"}
    origin_hdr = {"Origin": "https://client.example.com"}

    for path in ("/v1/chat/completions", "/instances/rt_abc123/v1/models"):
        pref = await admin_client.options(
            path,
            headers={
                **origin_hdr,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert pref.status_code == 204
        assert pref.headers.get("access-control-allow-origin") == "*"
        assert "access-control-allow-credentials" not in {
            k.lower() for k in pref.headers
        }

    resp_v1 = await admin_client.get("/v1/models", headers={**h_api, **origin_hdr})
    assert resp_v1.status_code == 200
    assert resp_v1.headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-credentials" not in {
        k.lower() for k in resp_v1.headers
    }

    resp_admin = await admin_client.get("/api/admin/settings", headers=origin_hdr)
    assert resp_admin.status_code == 200
    assert "access-control-allow-origin" not in {
        k.lower() for k in resp_admin.headers
    }


@pytest.mark.asyncio
async def test_llm_client_preserves_upstream_error_detail_for_sync_and_stream() -> None:
    from app.adapters.llm_client import LlmClient

    err_tr = httpx.MockTransport(
        lambda _req: httpx.Response(
            503,
            json={"detail": "llama_cpp not installed: No module named 'llama_cpp'"},
        )
    )
    client = LlmClient(base_url="http://127.0.0.1:39200", transport=err_tr)
    try:
        with pytest.raises(AppError) as sync_exc:
            await client.chat_completion(
                payload={"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}]}
            )
        assert sync_exc.value.status_code == 502
        assert sync_exc.value.code == "upstream_llm_error"
        assert "HTTP 503" in sync_exc.value.message
        assert "No module named 'llama_cpp'" in sync_exc.value.message

        with pytest.raises(AppError) as stream_exc:
            async for _ in client.stream_chat_completion(
                payload={"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}]}
            ):
                pass
        assert stream_exc.value.status_code == 502
        assert stream_exc.value.code == "upstream_llm_error"
        assert "HTTP 503" in stream_exc.value.message
        assert "No module named 'llama_cpp'" in stream_exc.value.message
    finally:
        await client.aclose()

