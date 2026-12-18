"""Regression tests for Backend API, Security, Auth/RBAC, Proxy & Streaming fixes.

Covers:
- P1-10: CF-Connecting-IP spoofing guard (`trust_cloudflare_headers`) & rightmost XFF validation
- P1-11: ComfyUI proxy bounded request streaming, 5x-% subpath decoding, header stripping,
         WS session/origin scheme check, and viewer mutation blocking
- P1-12: Unstarted generator & HEAD resource release across events, comfy_proxy, and gateway
- P1-13: Viewer workflow run block, fleet:read job prompt redaction & NSFW artifact guard,
         live SSE principal permission/role refresh, and voice extract NSFW + preview_asset_id
- P2-05: OpenAI error envelopes on `/instances/{id}/v1/*`, distinct `n > 1` image generations,
         and `/v1/audio/clone` parameter bounds
- P2-06: Secrets vault JSON control-char rejection & ConfigParser serialization, tracker_sync
         fenced-block stripping & `\\_` unescaping, and hf_search >96GB `["G4"]` GPU fallback
- P3-01: CSRF malformed Referer rejection & HTTPS->HTTP scheme-downgrade rejection
"""

from __future__ import annotations

import asyncio
import configparser
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.auth.secrets_vault import parse_and_normalize_rclone_gdrive_conf
from app.catalog.hf_search import infer_model_spec_from_hf
from app.catalog.tracker_sync import _extract_hf_repo_from_url, parse_tracker_markdown
from app.db.database import utc_now_iso
from app.main import create_app
from app.routers import events as events_router
from tests import conftest as ct


@pytest.mark.asyncio
async def test_p1_10_cloudflare_header_spoof_resistance_and_rightmost_xff(
    isolated_data_dir: Path,
) -> None:
    # 1) Default trust_cloudflare_headers=False ignores spoofed CF-Connecting-IP
    cfg_default = ct.make_settings(isolated_data_dir / "cf_off")
    assert cfg_default.trust_cloudflare_headers is False
    app_off = create_app(settings=cfg_default)
    async with (
        app_off.router.lifespan_context(app_off),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_off), base_url="http://testserver"
        ) as ac,
    ):
        for i in range(5):
            r = await ac.post(
                "/api/auth/login",
                json={"username": ct.TEST_ADMIN_USERNAME, "password": "wrong-password"},
                headers={
                    "CF-Connecting-IP": f"198.51.100.{i + 1}",
                    "X-Forwarded-For": f"10.0.0.{i + 1}, 203.0.113.55, 127.0.0.1",
                },
            )
            assert r.status_code == 401

        # 6th attempt from same real rightmost XFF (203.0.113.55) is blocked even with new CF IP
        blocked = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={
                "CF-Connecting-IP": "198.51.100.99",
                "X-Forwarded-For": "10.9.9.9, 203.0.113.55",
            },
        )
        assert blocked.status_code == 429

        # Victim IP 198.51.100.1 that attacker tried to frame via CF-Connecting-IP is NOT blocked
        victim_ok = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"X-Forwarded-For": "198.51.100.1"},
        )
        assert victim_ok.status_code == 200

        # Malformed X-Forwarded-For falls back safely to client peer host
        bad_xff = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"X-Forwarded-For": "not-an-ip-address, :::bad"},
        )
        assert bad_xff.status_code == 200

    # 2) Explicit trust_cloudflare_headers=True trusts valid CF-Connecting-IP, rejects garbage
    cfg_on = ct.make_settings(
        isolated_data_dir / "cf_on", trust_cloudflare_headers=True
    )
    app_on = create_app(settings=cfg_on)
    async with (
        app_on.router.lifespan_context(app_on),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_on), base_url="http://testserver"
        ) as ac,
    ):
        for _ in range(5):
            r = await ac.post(
                "/api/auth/login",
                json={"username": ct.TEST_ADMIN_USERNAME, "password": "wrong-password"},
                headers={
                    "CF-Connecting-IP": "198.51.100.77",
                    "X-Forwarded-For": "203.0.113.200",
                },
            )
            assert r.status_code == 401
        r_cf_blocked = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"CF-Connecting-IP": "198.51.100.77", "X-Forwarded-For": "203.0.113.201"},
        )
        assert r_cf_blocked.status_code == 429

        # Malformed CF-Connecting-IP falls back to X-Forwarded-For
        r_malformed_cf = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"CF-Connecting-IP": "spoofed-garbage", "X-Forwarded-For": "203.0.113.202"},
        )
        assert r_malformed_cf.status_code == 200


@pytest.mark.asyncio
async def test_p1_11_comfy_proxy_bounded_stream_5x_encoding_headers_and_viewer(
    isolated_data_dir: Path,
) -> None:
    captured_reqs: list[tuple[str, str, dict[str, str], bytes]] = []

    def _upstream(req: httpx.Request) -> httpx.Response:
        hdrs = {k.lower(): v for k, v in req.headers.items()}
        captured_reqs.append((req.method, str(req.url), hdrs, req.content))
        if req.url.path == "/":
            return httpx.Response(
                200,
                text="<html><head></head><body>Comfy</body></html>",
                headers={
                    "Content-Type": "text/html; charset=utf-8",
                    "Set-Cookie": "cms_session=evil_html_hijack; Path=/",
                },
            )
        return httpx.Response(
            200,
            json={"ok": True, "size": len(req.content)},
            headers={"Set-Cookie": "cms_session=evil_json_hijack; Path=/"},
        )

    cfg = ct.make_settings(isolated_data_dir / "p1_11", max_upload_bytes=2048)
    application = create_app(
        settings=cfg,
        deps={"comfy_proxy_transport": httpx.MockTransport(_upstream)},
    )
    async with (
        application.router.lifespan_context(application),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as ac,
    ):
        await ct.login_admin(ac)
        rid = await ct.seed_ready_runtime(application.state.db, runtime_id="rt_comfy_sec")

        # Create a viewer sub-account
        r_vw = await ac.post(
            "/api/admin/users",
            json={
                "username": "comfy_viewer",
                "display_name": "Viewer",
                "password": "viewer-password-1234",
                "role": "viewer",
            },
        )
        assert r_vw.status_code == 201

        # 1) 5x, 8x, 10x percent-encoded /cms_internal, residual %, ?, # all rejected 403
        sneaky_paths = [
            "%2525252563ms_internal/telemetry",
            "%25252525252563ms_internal/models/list",
            "%25252525252525252563ms_internal/telemetry",
            "api/%GG/bad",
            "view%3Ffilename=secret",
            "ws%23frag",
            "%252e%252e%252fcms_internal/telemetry",
        ]
        for sp in sneaky_paths:
            res_bad = await ac.get(f"/comfyui/{rid}/{sp}")
            assert res_bad.status_code == 403, f"Expected 403 for {sp}, got {res_bad.status_code}"
        assert len(captured_reqs) == 0

        # 2) Header stripping (Cookie & Authorization stripped out; upstream Set-Cookie stripped)
        res_html = await ac.get(
            f"/comfyui/{rid}/",
            headers={"Authorization": "Bearer secret-upstream-leak-test"},
        )
        assert res_html.status_code == 200
        assert "set-cookie" not in {k.lower() for k in res_html.headers}

        res_json = await ac.post(
            f"/comfyui/{rid}/prompt",
            content=b'{"prompt":{}}',
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-upstream-leak-test",
            },
        )
        assert res_json.status_code == 200
        assert "set-cookie" not in {k.lower() for k in res_json.headers}
        assert len(captured_reqs) == 2
        for _m, _u, fwd_hdrs, _body in captured_reqs:
            assert "cookie" not in fwd_hdrs
            assert "authorization" not in fwd_hdrs

        # 3) Bounded request streaming returns 413 for both Content-Length and chunked >2048B
        res_cl_413 = await ac.post(
            f"/comfyui/{rid}/upload/image",
            content=b"X" * 3000,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert res_cl_413.status_code == 413

        async def _chunked_oversize() -> AsyncIterator[bytes]:
            for _ in range(6):
                yield b"Y" * 512

        res_stream_413 = await ac.post(
            f"/comfyui/{rid}/upload/image",
            content=_chunked_oversize(),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert res_stream_413.status_code == 413

        # 4) Viewer role can GET ComfyUI endpoints, but all mutating methods are blocked 403
        async with ct.login_as(application, "comfy_viewer", "viewer-password-1234") as vw_client:
            assert (await vw_client.get(f"/comfyui/{rid}/system_stats")).status_code == 200
            for method, sub in [
                ("POST", "prompt"),
                ("POST", "upload/image"),
                ("POST", "free"),
                ("POST", "interrupt"),
                ("POST", "history"),
                ("DELETE", "api/userdata/workflows%2Ftest.json"),
            ]:
                r_mut = await vw_client.request(method, f"/comfyui/{rid}/{sub}", json={"a": 1})
                assert r_mut.status_code == 403, f"{method} {sub} -> {r_mut.status_code}"


def test_p1_11_ws_blocks_5x_encoding_orphaned_null_uid_and_http_downgrade(
    isolated_data_dir: Path,
) -> None:
    cfg = ct.make_settings(
        isolated_data_dir / "p1_11_ws",
        public_base_url="https://studio.example.com",
    )
    application = create_app(settings=cfg)
    with TestClient(application, base_url="https://studio.example.com") as tc:
        r_login = tc.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"Origin": "https://studio.example.com"},
        )
        assert r_login.status_code == 200
        admin_sess = tc.cookies.get("cms_session") or ""

        # Create & login a sub-account, then delete user row leaving user_id IS NULL orphan session
        r_u = tc.post(
            "/api/admin/users",
            json={
                "username": "orphan_ws_op",
                "password": "operator-password-123",
                "role": "operator",
            },
            headers={"Origin": "https://studio.example.com"},
        )
        assert r_u.status_code == 201
        op_uid = r_u.json()["id"]

        r_op_login = tc.post(
            "/api/auth/login",
            json={"username": "orphan_ws_op", "password": "operator-password-123"},
            headers={"Origin": "https://studio.example.com"},
        )
        assert r_op_login.status_code == 200
        orphan_sess = tc.cookies.get("cms_session") or ""
        tc.cookies.clear()

        now = utc_now_iso()
        with sqlite3.connect(application.state.db.db_path) as raw:
            raw.execute("PRAGMA foreign_keys=ON;")
            raw.execute(
                "INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,"
                "models_json,endpoint_id,comfy_local_port,idle_timeout_sec,hard_ceiling_sec,"
                "last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,"
                "vram_total_gb) VALUES ('rt_ws_sec','W','L4','L4',0,'ready',"
                "'[\"flux2-klein-4b\"]','ep',39218,1800,14400,?,?,?,1,1.94,8,22.5)",
                (now, now, now),
            )
            # Deleting user triggers ON DELETE SET NULL on admin_sessions.user_id
            raw.execute("DELETE FROM users WHERE id = ?", (op_uid,))
            raw.commit()

        # 1) Orphaned session (user_id IS NULL) MUST fail closed (4401), never elevate to owner
        with (
            pytest.raises(WebSocketDisconnect) as exc_orphan,
            tc.websocket_connect(
                "/comfyui/rt_ws_sec/ws",
                headers={
                    "Cookie": f"cms_session={orphan_sess}",
                    "Origin": "https://studio.example.com",
                },
            ),
        ):
            pass
        assert exc_orphan.value.code == 4401

        # 2) HTTP Origin downgrade against HTTPS deployment MUST fail closed (4401)
        with (
            pytest.raises(WebSocketDisconnect) as exc_downgrade,
            tc.websocket_connect(
                "/comfyui/rt_ws_sec/ws",
                headers={
                    "Cookie": f"cms_session={admin_sess}",
                    "Origin": "http://studio.example.com",
                },
            ),
        ):
            pass
        assert exc_downgrade.value.code == 4401

        # 3) 5x percent-encoded /cms_internal over WS MUST fail closed (4403)
        with (
            pytest.raises(WebSocketDisconnect) as exc_enc,
            tc.websocket_connect(
                "/comfyui/rt_ws_sec/%2525252563ms_internal/telemetry",
                headers={
                    "Cookie": f"cms_session={admin_sess}",
                    "Origin": "https://studio.example.com",
                },
            ),
        ):
            pass
        assert exc_enc.value.code == 4403


@pytest.mark.asyncio
async def test_p1_12_unstarted_stream_and_head_never_leak_resources(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    await ct.seed_ready_runtime(
        app.state.db,
        runtime_id="rt_leak_test",
        models=["flux2-klein-4b", "qwen3-8b-instruct"],
    )
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE runtimes SET llm_local_port = 39203 WHERE id = 'rt_leak_test'"
        )

    # 1) events.py: 12x HEAD /api/admin/events/stream must NOT leak subscriber count or 429
    for _ in range(12):
        r_head = await admin_client.head("/api/admin/events/stream")
        assert r_head.status_code == 200
    counts = getattr(app.state, "_sse_subject_counts", {})
    assert sum(counts.values()) == 0

    # Verify normal GET SSE still succeeds immediately after 12 HEAD requests
    async def _close_bus_soon() -> None:
        await asyncio.sleep(0.03)
        await app.state.event_bus.publish("runtime.ready", {"gpu": "L4"}, runtime_id="rt_leak_test")
        await asyncio.sleep(0.03)
        await app.state.event_bus.close()

    closer = asyncio.create_task(_close_bus_soon())
    r_sse = await admin_client.get("/api/admin/events/stream")
    await closer
    assert r_sse.status_code == 200
    assert sum(getattr(app.state, "_sse_subject_counts", {}).values()) == 0

    # 2) comfy_proxy.py: HEAD and early disconnect before body iteration still close upstream_resp
    closed_count = 0

    class _TrackableStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"stats":"ok"}'

        async def aclose(self) -> None:
            nonlocal closed_count
            closed_count += 1

    class _TrackingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                stream=_TrackableStream(),
            )

    app.state.extra_deps["comfy_proxy_transport"] = _TrackingTransport()
    try:
        r_proxy_head = await admin_client.head("/comfyui/rt_leak_test/system_stats")
        assert r_proxy_head.status_code == 200
        assert closed_count == 1

        # Simulate ASGI send failing on http.response.start (generator NEVER entered!)
        session_cookie = admin_client.cookies.get("cms_session") or ""
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/comfyui/rt_leak_test/system_stats",
            "raw_path": b"/comfyui/rt_leak_test/system_stats",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"cookie", f"cms_session={session_cookie}".encode()),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }

        async def _noop_receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _abort_on_start_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                raise OSError("client disconnected before response start")

        with pytest.raises(Exception):  # noqa: B017
            await app(scope, _noop_receive, _abort_on_start_send)
        assert closed_count == 2
    finally:
        app.state.extra_deps.pop("comfy_proxy_transport", None)

    # 3) gateway.py: unstarted chat stream (disconnect on response.start) releases job & inflight
    api_key = await ct.create_api_key(admin_client, name="stream-leak-key")
    chat_body = json.dumps({
        "model": "qwen3-8b-instruct",
        "stream": True,
        "messages": [{"role": "user", "content": "Hello stream"}],
    }).encode()
    body_sent = False

    async def _chat_receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": chat_body, "more_body": False}
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    chat_scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(chat_body)).encode()),
            (b"authorization", f"Bearer {api_key}".encode()),
        ],
        "client": ("127.0.0.1", 50001),
        "server": ("testserver", 80),
    }

    with pytest.raises(Exception):  # noqa: B017
        await app(chat_scope, _chat_receive, _abort_on_start_send)

    jq = app.state.job_queue
    chat_jobs = await jq.list_jobs(kind="chat", for_admin=True)
    assert len(chat_jobs) == 1
    assert chat_jobs[0].status == "canceled"
    assert chat_jobs[0].id not in jq._cancel_events
    rt_after = await app.state.runtime_manager.get_runtime("rt_leak_test")
    assert rt_after is not None and rt_after.inflight_requests == 0


@pytest.mark.asyncio
async def test_p1_13_rbac_viewer_workflow_jobs_redaction_sse_demotion_and_voices_nsfw(
    app: FastAPI, admin_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await ct.seed_ready_runtime(
        app.state.db,
        runtime_id="rt_rbac_01",
        models=["flux2-klein-4b", "qwen3-tts"],
    )

    # Create sub-accounts: viewer, fleet_only, operator, sub_admin
    accounts = [
        ("rbac_viewer", "viewer", None),
        ("rbac_fleet_only", "operator", ["fleet:read"]),
        ("rbac_operator", "operator", None),
        ("rbac_subadmin", "admin", None),
    ]
    user_ids: dict[str, str] = {}
    for uname, role, perms in accounts:
        payload: dict[str, Any] = {
            "username": uname,
            "display_name": uname,
            "password": "subaccount-pass-1234",
            "role": role,
        }
        if perms is not None:
            payload["permissions"] = perms
        ru = await admin_client.post("/api/admin/users", json=payload)
        assert ru.status_code == 201, ru.text
        user_ids[uname] = ru.json()["id"]

    # 1) workflows.py: viewer cannot run workflows via /api/admin or /v1 cookie auth
    wfs = (await admin_client.get("/api/admin/workflows")).json()["items"]
    wf = wfs[0]
    await admin_client.post(f"/api/admin/workflows/{wf['id']}/publish", json={"is_published": True})
    async with ct.login_as(app, "rbac_viewer", "subaccount-pass-1234") as vw:
        r_adm_run = await vw.post(
            f"/api/admin/workflows/{wf['id']}/run", json={"inputs": {"prompt": "hi"}}
        )
        assert r_adm_run.status_code == 403
        r_v1_run = await vw.post(
            f"/v1/workflows/{wf['id']}/run", json={"inputs": {"prompt": "hi"}}
        )
        assert r_v1_run.status_code == 403

    # 2) jobs.py: fleet:read-only gets redacted prompts & 403 on artifacts; operator 403 on NSFW
    sfw_gen = await admin_client.post(
        "/v1/images/generations",
        json={"model": "flux2-klein-4b", "prompt": "secret corporate architecture blueprint"},
    )
    assert sfw_gen.status_code == 200
    sfw_job_id = sfw_gen.json()["job_id"]
    sfw_art_id = sfw_gen.json()["data"][0]["url"].rsplit("/", 1)[-1]

    nsfw_gen = await admin_client.post(
        "/v1/images/generations",
        json={"model": "flux2-klein-4b", "prompt": "nsfw explicit nude bedroom portrait"},
    )
    assert nsfw_gen.status_code == 200
    nsfw_job_id = nsfw_gen.json()["job_id"]
    nsfw_art_id = nsfw_gen.json()["data"][0]["url"].rsplit("/", 1)[-1]

    async with ct.login_as(app, "rbac_fleet_only", "subaccount-pass-1234") as fl_client:
        r_jobs = await fl_client.get("/api/admin/jobs")
        assert r_jobs.status_code == 200
        assert "blueprint" not in r_jobs.text and "bedroom" not in r_jobs.text
        for item in r_jobs.json()["items"]:
            assert item["prompt"] == "[REDACTED]"
            assert item["download_url"] is None
            assert item["artifact_id"] is None
        r_detail = await fl_client.get(f"/api/admin/jobs/{sfw_job_id}")
        assert r_detail.status_code == 200 and r_detail.json()["prompt"] == "[REDACTED]"
        assert (await fl_client.get(f"/api/admin/artifacts/{sfw_art_id}")).status_code == 403

    async with ct.login_as(app, "rbac_operator", "subaccount-pass-1234") as op_client:
        assert (await op_client.get(f"/api/admin/artifacts/{sfw_art_id}")).status_code == 200
        assert (await op_client.get(f"/api/admin/artifacts/{nsfw_art_id}")).status_code == 403
        r_nsfw_detail = await op_client.get(f"/api/admin/jobs/{nsfw_job_id}")
        assert r_nsfw_detail.status_code == 200
        assert r_nsfw_detail.json()["prompt"] == "[REDACTED]"
        assert r_nsfw_detail.json()["download_url"] is None

    # 3) voices.py: NSFW vocal extraction isolation & preview_asset_id validation
    up_nsfw_wav = await admin_client.post(
        "/api/admin/assets/upload",
        files={"file": ("nsfw_clip.wav", ct.make_wav(8000), "audio/wav")},
        data={"title": "Private Audio", "is_nsfw": "true"},
    )
    assert up_nsfw_wav.status_code == 201
    nsfw_wav_id = up_nsfw_wav.json()["id"]

    up_sfw_wav = await admin_client.post(
        "/api/admin/assets/upload",
        files={"file": ("sfw_clip.wav", ct.make_wav(8000), "audio/wav")},
        data={"title": "Clean Audio"},
    )
    assert up_sfw_wav.status_code == 201
    sfw_wav_id = up_sfw_wav.json()["id"]

    up_png = await admin_client.post(
        "/api/admin/assets/upload",
        files={"file": ("cover.png", ct.make_png(), "image/png")},
        data={"title": "Cover Image"},
    )
    assert up_png.status_code == 201
    png_id = up_png.json()["id"]

    ext_res = await admin_client.post(
        "/api/admin/voices/extract-jobs",
        data={
            "title": "Dialogue Extract",
            "separation_mode": "studio",
            "source_asset_id": nsfw_wav_id,
        },
    )
    assert ext_res.status_code == 202, ext_res.text
    vex_id = ext_res.json()["id"]
    vex_done = await ct.poll_until_terminal(
        admin_client, f"/api/admin/voices/extract-jobs/{vex_id}"
    )
    assert vex_done["status"] == "succeeded" and vex_done["segments"]
    first_seg_id = vex_done["segments"][0]["id"]

    # Owner can download vocals & segment
    assert (
        await admin_client.get(f"/api/admin/voices/extract-jobs/{vex_id}/segments/vocals/audio")
    ).status_code == 200

    async with ct.login_as(app, "rbac_operator", "subaccount-pass-1234") as op_client:
        # NSFW extraction job hidden from operator list and blocked on detail/audio/commit
        op_ext_list = (await op_client.get("/api/admin/voices/extract-jobs")).json()
        assert all(j["id"] != vex_id for j in op_ext_list)
        assert (await op_client.get(f"/api/admin/voices/extract-jobs/{vex_id}")).status_code == 403
        assert (
            await op_client.get(f"/api/admin/voices/extract-jobs/{vex_id}/segments/vocals/audio")
        ).status_code == 403
        assert (
            await op_client.get(
                f"/api/admin/voices/extract-jobs/{vex_id}/segments/{first_seg_id}/audio"
            )
        ).status_code == 403
        assert (
            await op_client.post(
                f"/api/admin/voices/extract-jobs/{vex_id}/commit",
                json={"action": "save_clips_only", "segment_ids": [first_seg_id]},
            )
        ).status_code == 403

        # preview_asset_id validation on POST and PATCH /api/admin/voices
        r_missing_prev = await op_client.post(
            "/api/admin/voices",
            json={
                "name": "BadPrev1",
                "voice_type": "designed",
                "design_prompt": "Warm",
                "preview_asset_id": "ast_doesnotexist00",
            },
        )
        assert r_missing_prev.status_code == 404

        r_img_prev = await op_client.post(
            "/api/admin/voices",
            json={
                "name": "BadPrev2",
                "voice_type": "designed",
                "design_prompt": "Warm",
                "preview_asset_id": png_id,
            },
        )
        assert r_img_prev.status_code == 400
        assert r_img_prev.json()["error"]["code"] == "invalid_preview_asset"

        r_nsfw_prev = await op_client.post(
            "/api/admin/voices",
            json={
                "name": "BadPrev3",
                "voice_type": "designed",
                "design_prompt": "Warm",
                "preview_asset_id": nsfw_wav_id,
            },
        )
        assert r_nsfw_prev.status_code == 403

        r_good_voice = await op_client.post(
            "/api/admin/voices",
            json={
                "name": "GoodPrev",
                "voice_type": "designed",
                "design_prompt": "Warm",
                "preview_asset_id": sfw_wav_id,
            },
        )
        assert r_good_voice.status_code == 201
        vid = r_good_voice.json()["id"]
        assert (
            await op_client.patch(f"/api/admin/voices/{vid}", json={"preview_asset_id": png_id})
        ).status_code == 400
        assert (
            await op_client.patch(
                f"/api/admin/voices/{vid}", json={"preview_asset_id": nsfw_wav_id}
            )
        ).status_code == 403

    # 4) events.py: live principal refresh on open SSE stream after role/permission demotion
    monkeypatch.setattr(events_router, "_SESSION_RECHECK_INTERVAL_SEC", 0.02)
    bus = app.state.event_bus
    subadmin_id = user_ids["rbac_subadmin"]

    async with ct.login_as(app, "rbac_subadmin", "subaccount-pass-1234") as sa_client:
        async def _drive_demotion_events() -> None:
            await asyncio.sleep(0.03)
            # While still role=admin, receives NSFW asset event
            await bus.publish("asset.created", {"asset_id": "ast_pre", "is_nsfw": True})
            await asyncio.sleep(0.03)
            # Demote rbac_subadmin -> operator with ONLY fleet:read (revoking NSFW & keys:manage)
            await admin_client.patch(
                f"/api/admin/users/{subadmin_id}",
                json={"role": "operator", "permissions": ["fleet:read"]},
            )
            await asyncio.sleep(0.04)
            # Trigger refresh & verify demoted filtering live
            await bus.publish("asset.created", {"asset_id": "ast_post_nsfw", "is_nsfw": True})
            await bus.publish("api_key.created", {"id": "key_secret"})
            await bus.publish("asset.created", {"asset_id": "ast_post_sfw", "is_nsfw": False})
            await asyncio.sleep(0.03)
            await bus.close()

        driver_task = asyncio.create_task(_drive_demotion_events())
        sse_resp = await sa_client.get("/api/admin/events/stream")
        await driver_task
        assert sse_resp.status_code == 200
        assert "ast_pre" in sse_resp.text
        assert "ast_post_nsfw" not in sse_resp.text
        assert "key_secret" not in sse_resp.text
        assert "ast_post_sfw" in sse_resp.text


@pytest.mark.asyncio
async def test_p2_05_pinned_openai_error_envelopes_multi_image_n_and_clone_bounds(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    rid = await ct.seed_ready_runtime(
        app.state.db,
        runtime_id="rt_p205_test_01",
        models=["flux2-klein-4b", "indextts2"],
    )

    # 1) /instances/{id}/v1/* returns OpenAI envelope (with type, param, code) on 401, 422, 429
    r_401 = await admin_client.get(
        f"/instances/{rid}/v1/models",
        headers={"Authorization": "Bearer sk-colab-invalid-token"},
    )
    assert r_401.status_code == 401
    e_401 = r_401.json()["error"]
    assert {"message", "type", "param", "code"} <= set(e_401.keys())
    assert e_401["type"] == "authentication_error"

    low_rpm_res = await admin_client.post(
        "/api/admin/keys", json={"name": "rpm2-key", "rpm_limit": 2}
    )
    assert low_rpm_res.status_code == 201
    hdr = {"Authorization": f"Bearer {low_rpm_res.json()['plaintext_key']}"}

    # 1st POST consumes 1 RPM token in require_inference and fails Pydantic validation -> 422
    r_422 = await admin_client.post(
        f"/instances/{rid}/v1/images/generations",
        json={"model": "flux2-klein-4b"},  # missing required 'prompt'
        headers=hdr,
    )
    assert r_422.status_code == 422
    e_422 = r_422.json()["error"]
    assert e_422["type"] == "invalid_request_error"
    assert e_422["param"] == "prompt"
    assert e_422["code"] == "validation_error"

    # 2nd POST consumes 2nd RPM token -> 200; 3rd POST triggers 429 on /instances/{rid}/v1/...
    r_ok1 = await admin_client.post(
        f"/instances/{rid}/v1/images/generations",
        json={"model": "flux2-klein-4b", "prompt": "first"},
        headers=hdr,
    )
    assert r_ok1.status_code == 200
    r_429 = await admin_client.post(
        f"/instances/{rid}/v1/images/generations",
        json={"model": "flux2-klein-4b", "prompt": "second"},
        headers=hdr,
    )
    assert r_429.status_code == 429
    e_429 = r_429.json()["error"]
    assert {"message", "type", "param", "code"} <= set(e_429.keys())
    assert e_429["type"] == "rate_limit_error"

    # 2) /v1/images/generations with n=3 produces 3 distinct URLs and increments seed
    full_hdr = {"Authorization": f"Bearer {await ct.create_api_key(admin_client, 'n3-key')}"}
    r_n3_url = await admin_client.post(
        "/v1/images/generations",
        json={"model": "flux2-klein-4b", "prompt": "mountain lake", "n": 3, "seed": 500},
        headers=full_hdr,
    )
    assert r_n3_url.status_code == 200
    urls = [item["url"] for item in r_n3_url.json()["data"]]
    assert len(urls) == 3 and len(set(urls)) == 3

    r_n3_b64 = await admin_client.post(
        "/v1/images/generations",
        json={
            "model": "flux2-klein-4b",
            "prompt": "mountain lake",
            "n": 3,
            "seed": 700,
            "response_format": "b64_json",
        },
        headers=full_hdr,
    )
    assert r_n3_b64.status_code == 200
    b64s = [item["b64_json"] for item in r_n3_b64.json()["data"]]
    assert len(b64s) == 3 and len(set(b64s)) == 3

    all_img_jobs = await app.state.job_queue.list_jobs(kind="image", for_admin=True)
    seeds_recorded = sorted(
        j.params["seed"] for j in all_img_jobs if j.params.get("seed") in (500, 501, 502)
    )
    assert seeds_recorded == [500, 501, 502]

    # 3) /v1/audio/clone validates speed, inference_timesteps, cfg_value, pause_ms
    wav_bytes = ct.make_wav(256)
    invalid_clone_cases: list[dict[str, str]] = [
        {"speed": "0.0"},
        {"speed": "4.5"},
        {"speed": "nan"},
        {"speed": "inf"},
        {"inference_timesteps": "0"},
        {"inference_timesteps": "129"},
        {"cfg_value": "-0.1"},
        {"cfg_value": "20.5"},
        {"cfg_value": "nan"},
        {"pause_ms": "-5"},
        {"pause_ms": "10001"},
    ]
    for extra_fields in invalid_clone_cases:
        r_bad = await admin_client.post(
            "/v1/audio/clone",
            data={"model": "indextts2", "input": "hello", **extra_fields},
            files={"reference_audio": ("ref.wav", wav_bytes, "audio/wav")},
            headers=full_hdr,
        )
        assert r_bad.status_code in (400, 422), f"{extra_fields} -> {r_bad.status_code}"


@pytest.mark.asyncio
async def test_p2_06_secrets_vault_tracker_unescape_and_hf_search_large_vram(
    admin_client: httpx.AsyncClient,
) -> None:
    # 1) secrets_vault.py: reject \r, \n, \x00 in JSON keys/values; serialize INI via ConfigParser
    injected_oauth = json.dumps({
        "client_id": "cid-123.apps.googleusercontent.com\n[evil]\ntype = s3",
        "client_secret": "GOCSPX-valid",
        "refresh_token": "1//refresh",
    })
    with pytest.raises(ValueError, match="控制字符|换行"):
        parse_and_normalize_rclone_gdrive_conf(injected_oauth)

    nul_oauth = json.dumps({
        "client_id": "cid-123.apps.googleusercontent.com",
        "client_secret": "GOCSPX-valid\x00evil",
        "refresh_token": "1//refresh",
    })
    with pytest.raises(ValueError, match="空字符|控制字符"):
        parse_and_normalize_rclone_gdrive_conf(nul_oauth)

    injected_key_json = json.dumps({
        "client_id": "cid-123.apps.googleusercontent.com",
        "client_secret": "GOCSPX-valid",
        "refresh_token": "1//refresh",
        "bad\nkey": "val",
    })
    with pytest.raises(ValueError, match="控制字符"):
        parse_and_normalize_rclone_gdrive_conf(injected_key_json)

    injected_sa_root = json.dumps({
        "type": "service_account",
        "client_email": "sa@proj.iam.gserviceaccount.com",
        "private_key": "-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n",
        "root_folder_id": "folder123\r\n[injected]\ntype = local",
    })
    with pytest.raises(ValueError, match="控制字符|换行"):
        parse_and_normalize_rclone_gdrive_conf(injected_sa_root)

    # Valid SA JSON (with legitimate PEM \n in private_key) serializes cleanly via ConfigParser
    valid_sa = json.dumps({
        "type": "service_account",
        "client_email": "sa@proj.iam.gserviceaccount.com",
        "private_key": "-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n",
        "root_folder_id": "1AbCdEfGhIjKlMn",
    })
    norm_ini, remote, ready = parse_and_normalize_rclone_gdrive_conf(valid_sa)
    assert remote == "gdrive" and ready is True
    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(norm_ini)
    assert cp.sections() == ["gdrive"]
    assert cp.get("gdrive", "root_folder_id") == "1AbCdEfGhIjKlMn"

    # 2) tracker_sync.py: strip fenced code blocks and unescape \_ before extracting hf_repo
    md_doc = "\n".join([
        "# **2026-12-17 增量更新**",
        "",
        "```markdown",
        "| fake-fenced-model | [org/Fake_Model](https://huggingface.co/org/Fake_Model) "
        "| Image / FP16 / 8GB | MIT（无风险） | [即插即用] 示例模板勿解析 |",
        "```",
        "",
        "| wan21-t2v-14b | [Wan-AI/Wan2.1\\_T2V-14B]"
        "(https://huggingface.co/Wan-AI/Wan2.1\\_T2V-14B) "
        "| Video / BF16 / 24.0GB | Apache 2.0（无风险） | \\[即插即用·ComfyUI原生\\] 视频生成 |",
        "* **bare-escaped-slug** — Comfy-Org/Qwen\\_Image\\_Edit \\| Image / FP8 / 12GB "
        "\\| MIT（无风险） \\| 图像编辑",
    ])
    parsed_entries = parse_tracker_markdown(md_doc)
    by_id = {e.id: e for e in parsed_entries}
    assert "fake-fenced-model" not in by_id
    assert by_id["wan21-t2v-14b"].hf_repo == "Wan-AI/Wan2.1_T2V-14B"
    assert by_id["wan21-t2v-14b"].repo_url == "https://huggingface.co/Wan-AI/Wan2.1_T2V-14B"
    assert by_id["bare-escaped-slug"].hf_repo == "Comfy-Org/Qwen_Image_Edit"
    assert (
        _extract_hf_repo_from_url("https://huggingface.co/Wan-AI/Wan2.1\\_T2V-14B/tree/main")
        == "Wan-AI/Wan2.1_T2V-14B"
    )

    # 3) hf_search.py: >96GB model falls back to compatible_gpus=["G4"] and imports cleanly
    huge_item = infer_model_spec_from_hf({
        "id": "meta-org/Giant-405B-Instruct-BF16",
        "pipeline_tag": "text-generation",
        "safetensors": {"parameters": {"BF16": 405_000_000_000}},
        "tags": ["license:apache-2.0", "conversational"],
    })
    assert huge_item.suggested_spec.vram_gb > 96.0
    assert huge_item.suggested_spec.compatible_gpus == ["G4"]
    imp_res = await admin_client.post(
        "/api/admin/catalog/import",
        json={"models": [huge_item.suggested_spec.model_dump(mode="json")]},
    )
    assert imp_res.status_code == 200, imp_res.text


@pytest.mark.asyncio
async def test_p3_01_csrf_malformed_referer_and_https_scheme_downgrade_rejected(
    isolated_data_dir: Path,
) -> None:
    cfg = ct.make_settings(
        isolated_data_dir / "p3_01_https",
        public_base_url="https://studio.example.com",
    )
    application = create_app(settings=cfg)
    async with (
        application.router.lifespan_context(application),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application),
            base_url="http://studio.example.com",
        ) as ac,
    ):
        r_login = await ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={
                "X-Forwarded-Proto": "https",
                "Origin": "https://studio.example.com",
            },
        )
        assert r_login.status_code == 200
        # Forward the Secure session cookie explicitly as a reverse proxy (Caddy/Nginx) does
        sess_tok = r_login.cookies.get("cms_session")
        assert sess_tok
        proxy_base_hdrs = {
            "X-Forwarded-Proto": "https",
            "Cookie": f"cms_session={sess_tok}",
        }

        # 1) Malformed Referer or Origin headers MUST fail closed with 403 csrf_origin_mismatch
        for bad_hdrs in [
            {"Referer": "not-a-valid-url"},
            {"Referer": ""},
            {"Referer": "   "},
            {"Referer": "javascript:alert(1)"},
            {"Referer": "about:blank"},
            {"Referer": "https://user:pass@studio.example.com/fleet"},
            {"Origin": "null"},
            {"Origin": ""},
            {"Origin": "https://studio.example.com/unexpected-path"},
        ]:
            r_bad = await ac.patch(
                "/api/admin/settings",
                json={"max_concurrent_gpus": 4},
                headers={**proxy_base_hdrs, **bad_hdrs},
            )
            assert r_bad.status_code == 403, f"Expected 403 for {bad_hdrs}, got {r_bad.status_code}"
            assert r_bad.json()["error"]["code"] == "csrf_origin_mismatch"

        # 2) HTTP Origin or Referer scheme downgrade against HTTPS target MUST be rejected 403
        for downgrade_hdrs in [
            {"Origin": "http://studio.example.com"},
            {"Referer": "http://studio.example.com/fleet"},
            {"Origin": "http://127.0.0.1:39180"},
        ]:
            r_down = await ac.patch(
                "/api/admin/settings",
                json={"max_concurrent_gpus": 4},
                headers={**proxy_base_hdrs, **downgrade_hdrs},
            )
            assert r_down.status_code == 403, f"Expected 403 for {downgrade_hdrs}"
            assert r_down.json()["error"]["code"] == "csrf_origin_mismatch"

        # 3) Matching HTTPS Origin and Referer succeed cleanly
        r_ok_origin = await ac.patch(
            "/api/admin/settings",
            json={"max_concurrent_gpus": 4},
            headers={**proxy_base_hdrs, "Origin": "https://studio.example.com"},
        )
        assert r_ok_origin.status_code == 200

        r_ok_referer = await ac.patch(
            "/api/admin/settings",
            json={"max_concurrent_gpus": 5},
            headers={
                **proxy_base_hdrs,
                "Referer": "https://studio.example.com/keys?tab=system",
            },
        )
        assert r_ok_referer.status_code == 200

    # 4) Direct local loopback HTTP access (SSH tunnel :39180 / Vite dev :5173) still works
    #    even when public_base_url is https://..., while HTTP public-domain spoofing stays blocked.
    async with (
        application.router.lifespan_context(application),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application),
            base_url="http://127.0.0.1:39180",
        ) as local_ac,
    ):
        r_local_login = await local_ac.post(
            "/api/auth/login",
            json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD},
            headers={"Origin": "http://127.0.0.1:39180"},
        )
        assert r_local_login.status_code == 200
        local_tok = r_local_login.cookies.get("cms_session")
        assert local_tok

        for ok_local_origin in ("http://127.0.0.1:39180", "http://127.0.0.1:5173"):
            r_local_ok = await local_ac.patch(
                "/api/admin/settings",
                json={"max_concurrent_gpus": 5},
                headers={
                    "Cookie": f"cms_session={local_tok}",
                    "Origin": ok_local_origin,
                },
            )
            assert r_local_ok.status_code == 200, f"{ok_local_origin} -> {r_local_ok.text}"

        r_local_spoof = await local_ac.patch(
            "/api/admin/settings",
            json={"max_concurrent_gpus": 5},
            headers={
                "Cookie": f"cms_session={local_tok}",
                "Origin": "http://studio.example.com",
            },
        )
        assert r_local_spoof.status_code == 403
        assert r_local_spoof.json()["error"]["code"] == "csrf_origin_mismatch"
