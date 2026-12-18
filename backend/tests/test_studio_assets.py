"""Unit and ASGI integration tests for Persistent Studio Asset Library (Slice W2)."""
import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.assets.store import build_asset_content_url, resolve_contained_path, sniff_studio_media
from app.db.database import utc_now_iso
from app.errors import AppError
from app.main import create_app
from tests import conftest as ct

_URL = "/api/admin/assets"

def _tmp(d: Path) -> list[Path]:
    return [p for p in d.iterdir() if p.name.startswith(".tmp_")] if d.exists() else []

async def _up(ac, name, data, mime="image/png", **kw):
    return await ac.post(f"{_URL}/upload", files={"file": (name, data, mime)}, data=kw)

def _err(r, status, code):
    assert r.status_code == status and r.json()["error"]["code"] == code

@asynccontextmanager
async def _app_ac(data_dir, deps=None, **cfg_kw):
    cfg = ct.make_settings(data_dir, **cfg_kw)
    app = create_app(settings=cfg, deps=deps)
    async with (
        app.router.lifespan_context(app),
        ct.login_as(app, ct.TEST_ADMIN_USERNAME, ct.TEST_ADMIN_PASSWORD) as ac,
    ):
        yield app, cfg, ac

async def test_upload_all_seven_formats_and_listing_filters(app, admin_client):
    samples = [
        ("photo.png", ct.make_png(16, 12), "image", "image/png", ".png"),
        ("pic.jpeg", ct.make_jpeg(), "image", "image/jpeg", ".jpg"),
        ("banner.webp", ct.make_webp(), "image", "image/webp", ".webp"),
        ("voice.wav", ct.make_wav(), "audio", "audio/wav", ".wav"),
        ("song_id3.mp3", ct.make_mp3_id3(), "audio", "audio/mpeg", ".mp3"),
        ("song_sync.mp3", ct.make_mp3_frame_sync(), "audio", "audio/mpeg", ".mp3"),
        ("clip.mp4", ct.make_mp4(b"mp42"), "video", "video/mp4", ".mp4"),
        ("loop.webm", ct.make_webm(), "video", "video/webm", ".webm"),
    ]
    ids, total = [], 0
    for i, (nm, data, kind, mime, ext) in enumerate(samples):
        tags = f"batch, fmt_{ext[1:]}" if i % 2 == 0 else '["batch","odd"]'
        kw = {"title": f"A{i} {nm}", "tags": tags, "pinned": "true" if i == 0 else "false"}
        r = await _up(admin_client, nm, data, "application/octet-stream", **kw)
        d = r.json()
        assert r.status_code == 201 and d["id"].startswith("ast_") and d["kind"] == kind
        assert d["source"] == "upload" and d["mime_type"] == mime
        assert d["filename"] == f"{d['id']}{ext}" and nm not in d["filename"]
        assert d["size_bytes"] == len(data) and d["sha256"] == hashlib.sha256(data).hexdigest()
        assert d["content_url"] == f"{_URL}/{d['id']}/content"
        assert ext != ".png" or (d["width"], d["height"], d["pinned"]) == (16, 12, True)
        assert (app.state.settings.studio_assets_dir / d["filename"]).read_bytes() == data
        ids.append(d["id"])
        total += len(data)
    assert _tmp(app.state.settings.studio_assets_dir) == []
    body = (await admin_client.get(_URL)).json()
    q = body["quota"]
    assert body["total"] == len(samples) and len(body["items"]) == len(samples)
    assert (q["global_used_bytes"], q["used_bytes"]) == (total, total)
    assert (q["asset_count"], q["pinned_count"]) == (len(samples), 1)
    for p, n in [({"kind": "image"}, 3), ({"kind": "audio"}, 3), ({"kind": "video"}, 2)]:
        assert (await admin_client.get(_URL, params=p)).json()["total"] == n
    for p, exp, chk in [
        ({"pinned": "true"}, 1, lambda b: b["items"][0]["id"] == ids[0]),
        ({"tag": "fmt_png"}, 1, lambda b: b["items"][0]["id"] == ids[0]),
        ({"q": "loop.webm"}, 1, lambda b: b["items"][0]["kind"] == "video"),
        ({"limit": 2, "offset": 1}, len(samples), lambda b: len(b["items"]) == 2),
    ]:
        res = await admin_client.get(_URL, params=p)
        assert res.status_code == 200 and res.json()["total"] == exp and chk(res.json())
    ev = await app.state.event_bus.replay_since(0)
    assert len([e for e in ev if e.event_type == "asset.created"]) == len(samples)

async def test_reject_disguised_and_unsupported_media_formats(app, admin_client):
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    html = b"<!DOCTYPE html><html><body><script>xss()</script></body></html>"
    bad = [
        ("evil.png", svg, "image/png"), ("fake.png", html, "image/png"),
        ("script.mp3", b"console.log('not audio');", "audio/mpeg"),
        ("archive.webp", b"PK\x03\x04\x14\x00\x00\x00\x08\x00fakezip", "image/webp"),
        ("binary.mp4", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00fakepe", "video/mp4"),
        ("random.mp4", os.urandom(64), "video/mp4"),
        ("badbrand.mp4", ct.make_mp4(b"xxxx"), "video/mp4"),
        ("notwebm.webm", b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x88matroska", "video/webm"),
        ("badmpeg.mp3", b"\xff\xe0\xf0\x00invalid_sync", "audio/mpeg"),
        ("empty.png", b"", "image/png"),
    ]
    for name, content, mime in bad:
        _err(await _up(admin_client, name, content, mime), 400, "unsupported_media_type")
    assert _tmp(app.state.settings.studio_assets_dir) == []
    assert (await admin_client.get(_URL)).json()["total"] == 0

async def test_streaming_upload_413_mid_stream_abort_leaves_zero_tmp_files(isolated_data_dir):
    kw = {"max_upload_bytes": 128 * 1024, "studio_assets_max_bytes": 10 * 1024 * 1024}
    kw["studio_assets_user_quota_bytes"] = 10 * 1024 * 1024
    async with _app_ac(isolated_data_dir, **kw) as (app, cfg, ac):
        _err(await _up(ac, "huge.png", ct.make_png(extra_pad=300 * 1024)), 413, "payload_too_large")
        assert _tmp(cfg.studio_assets_dir) == [] and list(cfg.studio_assets_dir.iterdir()) == []
        class _Chunked:
            filename, chunks_read = "stream.png", 0
            async def read(self, size=-1):
                if self.chunks_read >= 20:
                    return b""
                self.chunks_read += 1
                head = ct.make_png() if self.chunks_read == 1 else b""
                return (head + b"\x00" * (64 * 1024))[: min(size, 64 * 1024)]
        up = _Chunked()
        with pytest.raises(AppError) as exc:
            await app.state.studio_asset_store.save_upload(up)
        assert (exc.value.status_code, exc.value.code) == (413, "payload_too_large")
        assert up.chunks_read == 3 and _tmp(cfg.studio_assets_dir) == []

async def test_atomic_507_quota_guard_including_concurrent_race(isolated_data_dir):
    payload = ct.make_png(extra_pad=18 * 1024)
    tight = len(payload) * 3 + 512
    kw = {"max_upload_bytes": 1024 * 1024, "studio_assets_max_bytes": tight}
    kw["studio_assets_user_quota_bytes"] = tight
    async with _app_ac(isolated_data_dir, **kw) as (_, cfg, ac):
        resps = await asyncio.gather(*[_up(ac, f"r{i}.png", payload) for i in range(10)])
        assert [r.status_code for r in resps].count(201) == 3
        assert [r.status_code for r in resps].count(507) == 7
        for r in [x for x in resps if x.status_code == 507]:
            _err(r, 507, "storage_quota_exceeded")
        assert _tmp(cfg.studio_assets_dir) == []
        files = list(cfg.studio_assets_dir.iterdir())
        total = sum(p.stat().st_size for p in files)
        assert len(files) == 3 and total == 3 * len(payload) <= tight
        lst = (await ac.get(_URL)).json()
        assert lst["total"] == 3 and lst["quota"]["global_used_bytes"] == total
        assert lst["quota"]["used_bytes"] == total

async def test_per_user_vs_global_quota_507(isolated_data_dir):
    payload = ct.make_png(extra_pad=10 * 1024)
    kw = {"max_upload_bytes": 1024 * 1024, "studio_assets_user_quota_bytes": len(payload) + 100}
    kw["studio_assets_max_bytes"] = len(payload) * 3
    async with _app_ac(isolated_data_dir, **kw) as (_, cfg, ac):
        assert (await _up(ac, "u1.png", payload)).status_code == 201
        _err(await _up(ac, "u2.png", payload), 507, "storage_quota_exceeded")
        assert _tmp(cfg.studio_assets_dir) == []

async def test_pinned_protection_rbac_and_bearer_isolation(app, admin_client):
    for u, pw, rl in [("op_assets", "op-pass-123", "operator"), ("viewer_assets", "vw", "viewer")]:
        pw = "viewer-password-123" if rl == "viewer" else pw
        r = await admin_client.post(
            "/api/admin/users", json={"username": u, "password": pw, "role": rl}
        )
        assert r.status_code == 201
    key = await ct.create_api_key(admin_client, name="w2-test-key", rpm_limit=120)
    png = ct.make_png(12, 12)
    adm = (await _up(admin_client, "hero.png", png, title="Hero Frame", pinned="true")).json()
    aid = adm["id"]
    _err(await admin_client.delete(f"{_URL}/{aid}"), 409, "asset_pinned")
    pch = await admin_client.patch(f"{_URL}/{aid}", json={"title": "Hero v2", "tags": ["hero"]})
    assert pch.status_code == 200 and pch.json()["title"] == "Hero v2"
    assert pch.json()["tags"] == ["hero"]
    async with ct.login_as(app, "viewer_assets", "viewer-password-123") as vc:
        for u in (_URL, f"{_URL}/{aid}", f"{_URL}/{aid}/content"):
            assert (await vc.get(u)).status_code == 200
        _err(await _up(vc, "v.png", png), 403, "permission_denied")
        for req in (
            vc.post(f"{_URL}/from-artifact/art_12345678"),
            vc.patch(f"{_URL}/{aid}", json={"title": "X"}),
            vc.delete(f"{_URL}/{aid}"),
        ):
            assert (await req).status_code == 403
    async with ct.login_as(app, "op_assets", "op-pass-123") as oc:
        assert (await oc.patch(f"{_URL}/{aid}", json={"title": "Nope"})).status_code == 403
        assert (await oc.delete(f"{_URL}/{aid}", params={"force": "true"})).status_code == 403
        op_id = (await _up(oc, "op.png", png, title="Op Asset", pinned="true")).json()["id"]
        _err(await oc.delete(f"{_URL}/{op_id}", params={"force": "true"}), 409, "asset_pinned")
        unpin = await oc.patch(f"{_URL}/{op_id}", json={"pinned": False})
        assert unpin.status_code == 200 and unpin.json()["pinned"] is False
        assert (await oc.delete(f"{_URL}/{op_id}")).status_code == 204
    disk = app.state.settings.studio_assets_dir / adm["filename"]
    assert disk.is_file()
    assert (await admin_client.delete(f"{_URL}/{aid}", params={"force": "true"})).status_code == 204
    assert not disk.exists() and (await admin_client.get(f"{_URL}/{aid}")).status_code == 404
    tp = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tp, base_url="http://testserver") as bc:
        hdr, f_up = {"Authorization": f"Bearer {key}"}, {"file": ("k.png", png, "image/png")}
        _err(await bc.get(_URL, headers=hdr), 403, "api_key_forbidden_on_admin")
        r_up = await bc.post(f"{_URL}/upload", headers=hdr, files=f_up)
        _err(r_up, 403, "api_key_forbidden_on_admin")
        assert (await bc.get(_URL)).status_code == 401

async def test_promote_from_artifact_survives_48h_ttl_prune(isolated_data_dir):
    clk = ct.VirtualClock(datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC))
    deps = {"artifact_clock": clk.now, "asset_clock": clk.now}
    async with _app_ac(isolated_data_dir, deps=deps, artifact_ttl_sec=86400) as (app, _, ac):
        sql = "INSERT INTO jobs (id,kind,model_id,status,prompt,created_at) "
        sql += "VALUES (?,'image','flux2-klein-4b','succeeded','sunset',?)"
        async with app.state.db.write_transaction() as conn:
            await conn.execute(sql, ("job_promote_test_01", utc_now_iso()))
        png, astore = ct.make_png(24, 24, extra_pad=1024), app.state.artifact_store
        art = await astore.store_bytes(
            job_id="job_promote_test_01", data=png,
            filename="sunset_render.png", mime_type="image/png",
        )
        pm = {"tags": "playground,saved", "pinned": "true"}
        promo = await ac.post(f"{_URL}/from-artifact/{art.id}", params=pm)
        assert promo.status_code == 201, promo.text
        p = promo.json()
        assert p["source"] == "playground_saved" and p["title"] == "sunset_render"
        assert p["sha256"] == art.sha256 and p["size_bytes"] == len(png)
        assert p["metadata"]["source_artifact_id"] == art.id
        assert p["metadata"]["source_job_id"] == "job_promote_test_01"
        clk.advance(48 * 3600)
        assert await astore.prune() == 1
        assert (await ac.get(f"/api/admin/artifacts/{art.id}")).status_code == 404
        assert (await ac.get(f"{_URL}/{p['id']}")).status_code == 200
        cr = await ac.get(f"{_URL}/{p['id']}/content")
        assert cr.status_code == 200 and cr.content == png
        assert cr.headers["x-content-type-options"] == "nosniff"

async def test_range_206_nosniff_traversal_symlink_and_zero_get_writes(app, admin_client):
    mp4 = ct.make_mp4(b"isom", extra_pad=4096)
    asset = (await _up(admin_client, "clip.mp4", mp4, "video/mp4", title="Range Clip")).json()
    aid, db = asset["id"], app.state.db
    ver = ct.sqlite_data_version(db.db_path)
    with patch.object(db, "write_transaction", side_effect=AssertionError("GET route wrote DB!")):
        assert (await admin_client.get(_URL)).status_code == 200
        assert (await admin_client.get(f"{_URL}/{aid}")).status_code == 200
        rf = await admin_client.get(f"{_URL}/{aid}/content")
        assert rf.status_code == 200 and rf.headers["x-content-type-options"] == "nosniff"
        assert rf.content == mp4
        rr = await admin_client.get(f"{_URL}/{aid}/content", headers={"Range": "bytes=0-15"})
        assert rr.status_code == 206 and rr.headers["x-content-type-options"] == "nosniff"
        assert rr.headers["content-range"] == f"bytes 0-15/{len(mp4)}" and rr.content == mp4[:16]
    assert ct.sqlite_data_version(db.db_path) == ver
    assert (await admin_client.get(f"{_URL}/..%2Fsecret/content")).status_code in {400, 404}
    _err(await admin_client.get(f"{_URL}/bad!id/content"), 400, "invalid_identifier")
    q_upd = "UPDATE studio_assets SET storage_path = ? WHERE id = ?"
    async with db.write_transaction() as conn:
        await conn.execute(q_upd, ("../outside.mp4", aid))
    _err(await admin_client.get(f"{_URL}/{aid}/content"), 400, "path_traversal_detected")
    async with db.write_transaction() as conn:
        await conn.execute(q_upd, (asset["filename"], aid))
    store, outside = app.state.studio_asset_store, app.state.settings.data_dir / "outside.mp4"
    await asyncio.to_thread(outside.write_bytes, mp4)
    try:
        os.symlink(outside, store.root_dir / "ast_symlinktest0001.mp4")
        with pytest.raises(AppError) as sym:
            resolve_contained_path(store.root_dir, "ast_symlinktest0001.mp4")
    except OSError:
        with patch.object(Path, "is_symlink", return_value=True), pytest.raises(AppError) as sym:
            resolve_contained_path(store.root_dir, asset["filename"])
    assert (sym.value.status_code, sym.value.code) == (403, "symlink_forbidden")

async def test_internal_save_bytes_and_save_file_move_for_workflows(app, isolated_data_dir):
    store = app.state.studio_asset_store
    kw = {"source": "workflow_output", "workflow_id": "wf_demo_01", "workflow_run_id": "wfr_01"}
    pfx = "/v1/workflows/assets"
    png_dto = await store.save_bytes(
        ct.make_png(32, 32), title="WF", step_id="s1", content_url_prefix=pfx, **kw
    )
    assert png_dto.kind == "image" and png_dto.source == "workflow_output"
    assert png_dto.workflow_run_id == "wfr_01"
    assert png_dto.content_url == build_asset_content_url(png_dto.id, prefix=pfx)
    mux_tmp, mp4_b = isolated_data_dir / "ffmpeg_out.mp4", ct.make_mp4(b"isom", extra_pad=512)
    await asyncio.to_thread(mux_tmp.write_bytes, mp4_b)
    mp4_dto = await store.save_file_move(mux_tmp, title="Mux", step_id="s2", duration_sec=4.5, **kw)
    assert mp4_dto.kind == "video" and mp4_dto.duration_sec == 4.5
    assert mp4_dto.sha256 == hashlib.sha256(mp4_b).hexdigest() and not mux_tmp.exists()
    run_assets = await store.list_assets(workflow_run_id="wfr_01")
    assert run_assets.total == 2 and {i.id for i in run_assets.items} == {png_dto.id, mp4_dto.id}
    assert sniff_studio_media(ct.make_wav()) == ("audio", "audio/wav", ".wav")

async def test_batch_delete_assets_respects_pinned_missing_and_force(admin_client):
    png = ct.make_png(24, 24)
    a1 = (await _up(admin_client, "b1.png", png, title="Batch 1")).json()["id"]
    a2 = (await _up(admin_client, "b2.png", png, title="Batch 2", pinned="true")).json()["id"]
    a3 = (await _up(admin_client, "b3.png", png, title="Batch 3")).json()["id"]
    r1 = await admin_client.post(
        f"{_URL}/batch-delete", json={"asset_ids": [a1, a2, a3, "ast_missing_999"], "force": False}
    )
    b1 = r1.json()
    assert r1.status_code == 200 and b1["deleted_ids"] == [a1, a3]
    assert {s["asset_id"]: s["code"] for s in b1["skipped"]} == {
        a2: "asset_pinned", "ast_missing_999": "asset_not_found"
    }
    assert (b1["quota"]["asset_count"], b1["quota"]["pinned_count"]) == (1, 1)
    r2 = await admin_client.post(f"{_URL}/batch-delete", json={"asset_ids": [a2], "force": True})
    b2 = r2.json()
    assert r2.status_code == 200 and b2["deleted_ids"] == [a2] and b2["skipped"] == []
    assert (b2["quota"]["asset_count"], b2["quota"]["used_bytes"]) == (0, 0)

def _make_png_with_text_chunk(key: str, text: str) -> bytes:
    """Inject a valid PNG tEXt chunk before IEND."""
    import struct
    import zlib

    base = ct.make_png(16, 16)
    payload = key.encode("latin-1") + b"\x00" + text.encode("utf-8")
    crc = zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(payload)) + b"tEXt" + payload + struct.pack(">I", crc)
    iend_pos = base.rfind(b"\x00\x00\x00\x00IEND")
    assert iend_pos > 8
    return base[:iend_pos] + chunk + base[iend_pos:]


async def test_asset_categories_batch_update_and_nsfw_rbac(app, admin_client):
    for u, pw, rl in [
        ("op_cat", "op-pass-1234", "operator"),
        ("vw_cat", "vw-pass-1234", "viewer"),
        ("adm_sub", "adm-pass-1234", "admin"),
    ]:
        r = await admin_client.post(
            "/api/admin/users", json={"username": u, "password": pw, "role": rl}
        )
        assert r.status_code == 201

    png = ct.make_png(16, 16)
    a_char = (
        await _up(admin_client, "c1.png", png, title="Knight", category="character")
    ).json()
    a_custom = (
        await _up(admin_client, "c2.png", png, title="Client Work", category="客户项目A")
    ).json()
    a_nsfw = (
        await _up(
            admin_client, "n1.png", png, title="Private Set", category="anime", is_nsfw="true"
        )
    ).json()
    assert a_char["category"] == "character" and a_char["is_nsfw"] is False
    assert a_custom["category"] == "客户项目A" and a_custom["is_nsfw"] is False
    assert a_nsfw["category"] == "anime" and a_nsfw["is_nsfw"] is True

    # Default listing hides NSFW even for admin, while exposing real nsfw_count to admin
    def_list = (await admin_client.get(_URL)).json()
    assert def_list["total"] == 2
    assert {i["id"] for i in def_list["items"]} == {a_char["id"], a_custom["id"]}
    assert def_list["quota"]["nsfw_count"] == 1
    assert def_list["category_counts"].get("character") == 1
    assert def_list["category_counts"].get("客户项目A") == 1
    assert def_list["category_counts"].get("anime", 0) == 0
    assert "客户项目A" in def_list["categories"] and "character" in def_list["categories"]

    # Admin can filter by category and switch nsfw=all / nsfw=only
    cat_list = (await admin_client.get(_URL, params={"category": "客户项目A"})).json()
    assert cat_list["total"] == 1 and cat_list["items"][0]["id"] == a_custom["id"]
    all_list = (await admin_client.get(_URL, params={"nsfw": "all"})).json()
    assert all_list["total"] == 3 and all_list["category_counts"].get("anime") == 1
    only_list = (await admin_client.get(_URL, params={"nsfw": "only"})).json()
    assert only_list["total"] == 1 and only_list["items"][0]["id"] == a_nsfw["id"]

    # Sub-account with role=admin can also view NSFW
    async with ct.login_as(app, "adm_sub", "adm-pass-1234") as sub_adm:
        assert (await sub_adm.get(_URL, params={"nsfw": "only"})).json()["total"] == 1
        assert (await sub_adm.get(f"{_URL}/{a_nsfw['id']}/content")).status_code == 200

    # Non-admin (operator & viewer) cannot view, enumerate, download, or mutate NSFW
    for uname, pw in [("op_cat", "op-pass-1234"), ("vw_cat", "vw-pass-1234")]:
        async with ct.login_as(app, uname, pw) as nc:
            sfw = (await nc.get(_URL)).json()
            assert sfw["total"] == 2 and sfw["quota"]["nsfw_count"] == 0
            assert sfw["quota"]["asset_count"] == 2
            _err(await nc.get(_URL, params={"nsfw": "all"}), 403, "permission_denied")
            _err(await nc.get(_URL, params={"nsfw": "only"}), 403, "permission_denied")
            _err(await nc.get(f"{_URL}/{a_nsfw['id']}"), 403, "permission_denied")
            _err(await nc.get(f"{_URL}/{a_nsfw['id']}/content"), 403, "permission_denied")
            _err(
                await nc.get(f"/v1/workflows/assets/{a_nsfw['id']}/content"),
                403,
                "permission_denied",
            )
            _err(await nc.post(f"{_URL}/scan-nsfw", json={}), 403, "permission_denied")

    # Operator can categorize own asset, but cannot set is_nsfw on upload/patch/batch-update
    async with ct.login_as(app, "op_cat", "op-pass-1234") as oc:
        _err(await _up(oc, "bad.png", png, is_nsfw="true"), 403, "permission_denied")
        _err(await _up(oc, "bad2.png", png, is_nsfw="false"), 403, "permission_denied")
        op_a = (await _up(oc, "op.png", png, title="Op Shot", category="scene")).json()
        assert op_a["category"] == "scene" and op_a["is_nsfw"] is False
        bu_ok = await oc.post(
            f"{_URL}/batch-update",
            json={"asset_ids": [op_a["id"], a_char["id"]], "category": "reference"},
        )
        assert bu_ok.status_code == 200
        assert bu_ok.json()["updated_ids"] == [op_a["id"]]
        assert bu_ok.json()["skipped"][0]["asset_id"] == a_char["id"]
        _err(
            await oc.patch(f"{_URL}/{op_a['id']}", json={"is_nsfw": True}),
            403,
            "permission_denied",
        )
        _err(
            await oc.post(
                f"{_URL}/batch-update", json={"asset_ids": [op_a["id"]], "is_nsfw": True}
            ),
            403,
            "permission_denied",
        )
        _err(await oc.delete(f"{_URL}/{a_nsfw['id']}"), 403, "permission_denied")

    # Admin batch-update category + NSFW
    bu_adm = await admin_client.post(
        f"{_URL}/batch-update",
        json={
            "asset_ids": [a_char["id"], a_custom["id"]],
            "category": "commercial",
            "is_nsfw": True,
        },
    )
    assert bu_adm.status_code == 200 and len(bu_adm.json()["updated_ids"]) == 2
    assert (await admin_client.get(_URL, params={"nsfw": "only"})).json()["total"] == 3


async def test_png_prompt_nsfw_classifier_excludes_negative_prompt_and_respects_manual_override(
    app, admin_client
):
    import json

    # SFW ComfyUI PNG whose NEGATIVE prompt contains 'nsfw, nude, explicit'
    sfw_graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "anime girl, sakura, school"}},
        "2": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Negative Prompt"},
            "inputs": {"text": "nsfw, nude, explicit, topless, bad anatomy"},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {"positive": ["1", 0], "negative": ["2", 0], "seed": 42},
        },
    }
    sfw_png = _make_png_with_text_chunk("prompt", json.dumps(sfw_graph))
    sfw_res = await _up(admin_client, "sfw_comfy.png", sfw_png, title="Cherry Portrait")
    assert sfw_res.status_code == 201 and sfw_res.json()["is_nsfw"] is False

    # Negated positive phrasing must also remain SFW
    negated_png = _make_png_with_text_chunk("parameters", "no nsfw, without nudity, forest sunrise")
    neg_res = await _up(admin_client, "negated.png", negated_png, title="Sunrise")
    assert neg_res.status_code == 201 and neg_res.json()["is_nsfw"] is False

    # Explicit positive ComfyUI prompt auto-flags on ingest
    nsfw_graph = {
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "1girl, completely nude, topless, studio lighting"},
        },
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres, blurry"}},
        "3": {
            "class_type": "KSampler",
            "inputs": {"positive": ["1", 0], "negative": ["2", 0], "seed": 7},
        },
    }
    nsfw_png = _make_png_with_text_chunk("prompt", json.dumps(nsfw_graph))
    nsfw_res = await _up(admin_client, "nsfw_comfy.png", nsfw_png, title="Comfy Render")
    assert nsfw_res.status_code == 201 and nsfw_res.json()["is_nsfw"] is True
    nsfw_id = nsfw_res.json()["id"]

    # Simulate legacy unflagged asset in DB, test dry_run scan then real scan
    leg_resp = await _up(admin_client, "leg.png", ct.make_png(), title="Old R18 Pack")
    legacy_id = leg_resp.json()["id"]
    # Auto-ingest already flagged it; force reset is_nsfw=0 without manual override to test scan
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE studio_assets SET is_nsfw = 0, metadata_json = '{}' WHERE id = ?",
            (legacy_id,),
        )
    dry = (await admin_client.post(f"{_URL}/scan-nsfw", json={"dry_run": True})).json()
    assert legacy_id in dry["flagged_ids"] and dry["dry_run"] is True
    assert (await admin_client.get(f"{_URL}/{legacy_id}")).json()["is_nsfw"] is False

    real = (await admin_client.post(f"{_URL}/scan-nsfw", json={"dry_run": False})).json()
    assert legacy_id in real["flagged_ids"] and real["dry_run"] is False
    assert (await admin_client.get(f"{_URL}/{legacy_id}")).json()["is_nsfw"] is True

    # Admin manually unmarks nsfw_id -> subsequent scan MUST skip it via manual override
    unmark = await admin_client.patch(f"{_URL}/{nsfw_id}", json={"is_nsfw": False})
    assert unmark.status_code == 200 and unmark.json()["is_nsfw"] is False
    rescan = (await admin_client.post(f"{_URL}/scan-nsfw", json={"dry_run": False})).json()
    assert nsfw_id not in rescan["flagged_ids"] and rescan["skipped_manual_count"] >= 1
    assert (await admin_client.get(f"{_URL}/{nsfw_id}")).json()["is_nsfw"] is False


def test_w2_files_use_lf_line_endings():
    ps = ("assets/__init__.py", "assets/classifier.py", "assets/store.py", "routers/assets.py")
    ct.assert_lf_line_endings(
        [ct.REPO_ROOT / "backend" / "app" / p for p in ps]
        + [ct.REPO_ROOT / "backend" / "tests" / "test_studio_assets.py"]
    )
