"""Core platform, SQLite DB invariants, auth, keys, RBAC, secrets vault, errors, and SSE."""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import aiosqlite
import httpx
import pytest
from fastapi import Depends, FastAPI

from app.auth.crypto import generate_api_key, hash_password, sha256_hex, verify_password
from app.auth.deps import AuthPrincipal, require_inference
from app.db.database import utc_now_iso
from app.errors import AppError, SecretRedactionFilter, redact_secrets
from app.main import create_app
from tests import conftest as ct


async def _q(app: FastAPI, sql: str, args: tuple[Any, ...] = ()) -> Any:
    async with app.state.db.connection() as conn:
        cur = await conn.execute(sql, args)
        row = await cur.fetchone()
        await cur.close()
        return row

async def _req(c: httpx.AsyncClient, m: str, p: str, sc: int, **kw: Any) -> Any:
    r = await c.request(m, p, **kw)
    assert r.status_code == sc, r.text
    return r.json()

async def _l(c: httpx.AsyncClient, u: str, pw: str, sc: int, ip: str = "") -> Any:
    h = {"X-Forwarded-For": ip} if ip else None
    return await _req(c, "POST", "/api/auth/login", sc, json={"username": u, "password": pw}, headers=h)  # noqa: E501

async def _u(c: httpx.AsyncClient, u: str, role: str, pw: str) -> Any:
    return await _req(c, "POST", "/api/admin/users", 201, json={"username": u, "display_name": u, "password": pw, "role": role})  # noqa: E501

@pytest.mark.asyncio
async def test_db_pragmas_and_partial_unique_port_indexes(app: FastAPI) -> None:
    assert str((await _q(app, "PRAGMA journal_mode;"))[0]).lower() == "wal"
    assert int((await _q(app, "PRAGMA foreign_keys;"))[0]) == 1
    now = utc_now_iso()
    ins = "INSERT INTO runtimes (id, gpu_type, status, comfy_local_port, tts_local_port, last_activity_at, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"  # noqa: E501
    async with app.state.db.write_transaction() as conn:
        await conn.execute(ins, ("rt-1", "G4", "ready", 39200, 39201, now, now, now))
    for r in (("rt-2", "L4", "provisioning", 39200), ("rt-3", "T4", "bootstrapping", 39203)):
        with pytest.raises(aiosqlite.IntegrityError):
            async with app.state.db.write_transaction() as conn:
                await conn.execute(ins, (*r, 39202 if r[0] == "rt-2" else 39201, now, now, now))
    async with app.state.db.write_transaction() as conn:
        await conn.execute("UPDATE runtimes SET status='stopped', generation=generation+1 WHERE id='rt-1'")  # noqa: E501
        await conn.execute(ins, ("rt-4", "G4", "ready", 39200, 39201, now, now, now))
    assert int((await _q(app, "SELECT generation FROM runtimes WHERE id='rt-1'"))[0]) == 2

def test_crypto_scrypt_and_api_key_generation() -> None:
    h = hash_password("s3cr3t-pass!")
    assert h.startswith("scrypt$") and verify_password("s3cr3t-pass!", h)
    assert not verify_password("wrong", h) and not verify_password("x", "malformed")
    pt, pfx, kh = generate_api_key()
    assert pt.startswith("sk-colab-") and pfx == pt[:16] and kh == sha256_hex(pt) and pt not in kh

@pytest.mark.asyncio
async def test_admin_login_logout_me_and_rate_limit(client: httpx.AsyncClient) -> None:
    hz = await _req(client, "GET", "/healthz", 200)
    assert hz["status"] == "ok" and hz["db_ok"]
    for _ in range(5):
        await _l(client, ct.TEST_ADMIN_USERNAME, "bad", 401, "203.0.113.10")
    j_ok = {"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD}
    blk = await client.post("/api/auth/login", json=j_ok, headers={"X-Forwarded-For": "203.0.113.10"})  # noqa: E501
    assert blk.status_code == 429 and "Retry-After" in blk.headers
    assert (await _l(client, ct.TEST_ADMIN_USERNAME, ct.TEST_ADMIN_PASSWORD, 200, "203.0.113.20"))["authenticated"]  # noqa: E501
    assert (await _req(client, "GET", "/api/auth/me", 200))["username"] == ct.TEST_ADMIN_USERNAME
    orig = {"Origin": "http://testserver"}
    p = await _req(client, "PATCH", "/api/admin/settings", 200, json={"max_concurrent_gpus": 4, "default_idle_timeout_sec": 900}, headers=orig)  # noqa: E501
    assert (p["max_concurrent_gpus"], p["default_idle_timeout_sec"]) == (4, 900)
    await _req(client, "POST", "/api/auth/logout", 200, headers=orig)
    await _req(client, "GET", "/api/auth/me", 401)

@pytest.mark.asyncio
async def test_api_key_lifecycle_and_strict_admin_403_isolation(app: FastAPI, admin_client: httpx.AsyncClient) -> None:  # noqa: E501
    c, ku, su, inf = admin_client, "/api/admin/keys", "/api/admin/settings", "/v1/_test_infer"
    cr = await _req(c, "POST", ku, 201, json={"name": "prod-inference", "rpm_limit": 2})
    pt, kid = cr["plaintext_key"], cr["key"]["id"]
    assert pt.startswith("sk-colab-") and cr["key"]["is_active"]
    lst = await _req(c, "GET", ku, 200)
    assert len(lst) == 1 and "plaintext_key" not in lst[0] and "key_hash" not in lst[0]
    assert (await _q(app, "SELECT key_hash FROM api_keys WHERE id=?", (kid,)))[0] == sha256_hex(pt)
    hdrs = {"Authorization": f"Bearer {pt}"}
    for m, p in (("GET", ku), ("GET", su), ("PATCH", su), ("DELETE", f"{ku}/{kid}")):
        assert (await _req(c, m, p, 403, headers=hdrs, json={"max_concurrent_gpus": 2} if m == "PATCH" else None))["error"]["code"] == "api_key_forbidden_on_admin"  # noqa: E501
    assert (await _req(c, "PATCH", su, 403, json={"max_concurrent_gpus": 2}, headers={"Origin": "https://x.io"}))["error"]["code"] == "csrf_origin_mismatch"  # noqa: E501

    @app.api_route(inf, methods=["GET", "POST"])
    async def test_infer(p: AuthPrincipal = Depends(require_inference)) -> dict[str, str]:
        return {"kind": p.kind, "subject": p.subject}

    lu = "SELECT last_used_at FROM api_keys WHERE id=?"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as raw:  # noqa: E501
        assert (await _req(raw, "GET", inf, 200, headers=hdrs))["kind"] == "api_key"
        assert (await _q(app, lu, (kid,)))[0] is None
        for m in ("POST", "POST", "GET"):
            await _req(raw, m, inf, 200, headers=hdrs)
        assert (await _q(app, lu, (kid,)))[0] is not None
        e3 = (await _req(raw, "POST", inf, 429, headers=hdrs))["error"]
        assert e3["code"] == "rate_limit_exceeded" and "param" in e3
        assert (await _req(c, "GET", inf, 200))["kind"] == "admin"
        assert (await _req(c, "DELETE", f"{ku}/{kid}", 200))["is_active"] is False
        assert (await _req(raw, "GET", inf, 401, headers=hdrs))["error"]["code"] == "invalid_api_key"  # noqa: E501

@pytest.mark.asyncio
async def test_zero_db_writes_on_get_endpoints(app: FastAPI, admin_client: httpx.AsyncClient) -> None:  # noqa: E501
    tbls = ("users", "custom_models", "admin_sessions", "api_keys", "settings_kv", "runtimes")
    cnt = [int((await _q(app, f"SELECT COUNT(*) FROM {t};"))[0]) for t in tbls]
    ver = ct.sqlite_data_version(app.state.db.db_path)
    for path in ("/healthz", "/api/auth/me", "/api/admin/settings", "/api/admin/keys"):
        await _req(admin_client, "GET", path, 200)
    assert [int((await _q(app, f"SELECT COUNT(*) FROM {t};"))[0]) for t in tbls] == cnt
    assert ct.sqlite_data_version(app.state.db.db_path) == ver

@pytest.mark.asyncio
async def test_error_envelopes_and_secret_redaction(app: FastAPI) -> None:
    @app.get("/v1/_err")
    async def v1_err() -> None:
        raise AppError(400, "bad_model", "Bad sk-colab-supersecret12345", error_type="invalid_request_error", param="m")  # noqa: E501

    @app.get("/api/_err")
    async def api_err() -> None:
        raise AppError(409, "slot_full", "Bearer eyJhbGciOiJIUzI1NiJ9", details={"active": 3})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as ac:
        e1 = (await _req(ac, "GET", "/v1/_err", 400))["error"]
        e2 = (await _req(ac, "GET", "/api/_err", 409))["error"]
        assert (e1["type"], e1["param"], e1["code"]) == ("invalid_request_error", "m", "bad_model")
        assert "supersecret12345" not in e1["message"] and "eyJhbGci" not in e2["message"]
        assert e2["code"] == "slot_full" and e2["details"] == {"active": 3}
    red = redact_secrets('Bearer sk-colab-abc123XYZ Cookie: cms_session=tok_999 {"access_token":"ya29.a0_s","refresh_token":"1//0_r"}')  # noqa: E501
    assert all(x not in red for x in ("abc123XYZ", "tok_999", "ya29.a0_s", "1//0_r"))
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "Leaked %s %s", ("sk-colab-argsecret999", "cms_session=cookieval888"), None)  # noqa: E501
    assert SecretRedactionFilter().filter(rec)
    assert "argsecret999" not in rec.getMessage() and "cookieval888" not in rec.getMessage()

@pytest.mark.asyncio
async def test_event_bus_ring_buffer_and_sse_last_event_id_replay(app: FastAPI, admin_client: httpx.AsyncClient) -> None:  # noqa: E501
    bus = app.state.event_bus
    ev1 = await bus.publish("runtime.provisioning", {"gpu": "G4"}, runtime_id="r1")
    ev2 = await bus.publish("runtime.ready", {"gpu": "G4"}, runtime_id="r1")
    ev3 = await bus.publish("job.queued", {"model": "flux"}, job_id="j1")
    assert ev1.id < ev2.id < ev3.id and [e.id for e in await bus.replay_since(ev1.id)] == [ev2.id, ev3.id]  # noqa: E501

    async def _pub() -> None:
        await asyncio.sleep(0.05)
        await bus.publish("job.running", {"progress": 25}, job_id="j1")
        await asyncio.sleep(0.05)
        await bus.close()

    task = asyncio.create_task(_pub())
    resp = await admin_client.get("/api/admin/events/stream", headers={"Last-Event-ID": str(ev1.id)})  # noqa: E501
    await task
    assert resp.status_code == 200 and resp.headers.get("x-accel-buffering") == "no"
    evs = [{k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in b.splitlines() if ":" in ln)} for b in resp.text.replace("\r\n", "\n").strip().split("\n\n") if b.strip() and not b.startswith(":")]  # noqa: E501
    assert len(evs) == 3 and (evs[0]["id"], evs[0]["event"]) == (str(ev2.id), "runtime.ready")
    assert json.loads(evs[0]["data"])["runtime_id"] == "r1" and evs[1]["event"] == "job.queued"
    assert evs[2]["event"] == "job.running" and json.loads(evs[2]["data"])["payload"]["progress"] == 25  # noqa: E501

@pytest.mark.asyncio
async def test_cross_app_instance_isolation_zero_lock_leaks(isolated_data_dir: Path) -> None:
    def _mk(i: int) -> FastAPI:
        return create_app(settings=ct.make_settings(isolated_data_dir / f"a{i}", admin_password_hash=hash_password(f"p{i}"), session_secret=f"s{i}"))  # noqa: E501

    a1, a2 = _mk(1), _mk(2)
    for attr in ("db", "event_bus", "login_limiter", "key_rpm_limiter"):
        assert getattr(a1.state, attr) is not getattr(a2.state, attr)
    async with a1.router.lifespan_context(a1), a2.router.lifespan_context(a2):
        for _ in range(5):
            a1.state.login_limiter.record_failure("198.51.100.1")
        assert a1.state.login_limiter.is_blocked("198.51.100.1")[0]
        assert not a2.state.login_limiter.is_blocked("198.51.100.1")[0]
        await a1.state.event_bus.publish("test.ping", {"n": 1})
        assert len(await a1.state.event_bus.replay_since(0)) == 1 and len(await a2.state.event_bus.replay_since(0)) == 0  # noqa: E501
        await asyncio.sleep(0)

def test_repo_lf_line_endings_guard() -> None:
    t = [ct.REPO_ROOT / n for n in (".python-version", ".gitattributes", ".env.example", ".gitignore")]  # noqa: E501
    ct.assert_lf_line_endings(t + (sorted((ct.REPO_ROOT / "deploy").glob("*")) if (ct.REPO_ROOT / "deploy").is_dir() else []))  # noqa: E501

@pytest.mark.asyncio
async def test_user_subaccounts_rbac_permissions_and_password_change(app: FastAPI, admin_client: httpx.AsyncClient) -> None:  # noqa: E501
    c, uu = admin_client, "/api/admin/users"
    me = await _req(c, "GET", "/api/auth/me", 200)
    assert me["role"] == "owner" and "users:manage" in me["permissions"]
    op_p, vw_p, npw = "OpsPassword123!", "ViewPassword123!", "NewOpsPassword456!"
    op_u, vw_u = await _u(c, "ops_u", "operator", op_p), await _u(c, "vw_u", "viewer", vw_p)
    assert set(op_u["permissions"]) == {"fleet:read", "fleet:launch", "fleet:stop", "playground:use"}  # noqa: E501
    assert set(vw_u["permissions"]) == {"fleet:read", "playground:use"}
    lst = await c.get(uu)
    assert lst.status_code == 200 and "password_hash" not in lst.text
    oid = next(u["id"] for u in lst.json() if u["role"] == "owner")
    for m in ("PATCH", "DELETE"):
        await _req(c, m, f"{uu}/{oid}", 403, json={"is_active": False} if m == "PATCH" else None)
    rt_j = {"gpu_type": "T4", "models": ["qwen3-tts"]}
    async with ct.login_as(app, "vw_u", vw_p) as vw:
        assert (await _req(vw, "GET", "/api/auth/me", 200))["role"] == "viewer"
        for p, sc in (("/api/admin/runtimes", 200), ("/api/admin/catalog", 200), ("/api/admin/keys", 403), (uu, 403)):  # noqa: E501
            await _req(vw, "GET", p, sc)
        await _req(vw, "POST", "/api/admin/runtimes", 403, json=rt_j)
        await _req(vw, "PATCH", "/api/admin/settings", 403, json={"max_concurrent_gpus": 2})
    async with ct.login_as(app, "ops_u", op_p) as op, ct.login_as(app, "ops_u", op_p) as op2:
        rt = await _req(op, "POST", "/api/admin/runtimes", 201, json=rt_j)
        await _req(op, "POST", f"/api/admin/runtimes/{rt['id']}/stop", 200)
        for p in ("/api/admin/keys", uu):
            await _req(op, "GET", p, 403)
        for cur, sc in (("x", 400), (op_p, 200)):
            await _req(op, "POST", "/api/auth/change-password", sc, json={"current_password": cur, "new_password": npw})  # noqa: E501
        for cl, sc in ((op, 200), (op2, 401)):
            await _req(cl, "GET", "/api/auth/me", sc)
        for pw, sc in ((op_p, 401), (npw, 200)):
            await _l(op2, "ops_u", pw, sc)
        await _req(c, "PATCH", f"{uu}/{op_u['id']}", 200, json={"is_active": False})
        await _req(op, "GET", "/api/auth/me", 401)
        await _l(op2, "ops_u", npw, 401)
    await _req(c, "DELETE", f"{uu}/{vw_u['id']}", 200)

@pytest.mark.asyncio
async def test_runtime_secrets_vault_crud_and_zero_get_writes(admin_client: httpx.AsyncClient, app: FastAPI) -> None:  # noqa: E501
    before, url = ct.sqlite_data_version(app.state.db.db_path), "/api/admin/keys/secrets"
    g0 = await _req(admin_client, "GET", url, 200)
    k0 = (
        "hf_token_configured",
        "civitai_token_configured",
        "rclone_gdrive_configured",
        "rclone_gdrive_api_ready",
    )
    k1 = (
        "hf_token_masked",
        "civitai_token_masked",
        "rclone_gdrive_masked",
        "rclone_gdrive_remote",
        "updated_at",
    )
    assert g0 == (
        dict.fromkeys(k0, False) | dict.fromkeys(k1) | {"rclone_gdrive_auth_kind": "none"}
    )
    assert ct.sqlite_data_version(app.state.db.db_path) == before
    p1 = await admin_client.put(url, json={"hf_token": "hf_secret_1234567890", "civitai_token": "civ_secret_987654"})  # noqa: E501
    assert p1.status_code == 200 and "hf_secret_1234567890" not in p1.text and "civ_secret_987654" not in p1.text  # noqa: E501
    d1 = p1.json()
    assert d1["hf_token_configured"] and d1["civitai_token_configured"] and d1["hf_token_masked"] and d1["civitai_token_masked"] and d1["updated_at"]  # noqa: E501
    d2 = await _req(admin_client, "PUT", url, 200, json={"hf_token": None, "civitai_token": ""})
    assert d2["hf_token_configured"] and not d2["civitai_token_configured"] and d2["civitai_token_masked"] is None  # noqa: E501
    key = await ct.create_api_key(admin_client, name="vault-test")
    await _req(admin_client, "GET", url, 403, headers={"Authorization": f"Bearer {key}"})
    await _u(admin_client, "v_vw", "viewer", "ViewPassword123!")
    async with ct.login_as(app, "v_vw", "ViewPassword123!") as vw:
        await _req(vw, "GET", url, 403)


@pytest.mark.asyncio
async def test_write_transaction_recovers_from_dangling_writer_transaction(
    isolated_data_dir: Path,
) -> None:
    """write_transaction must rollback any dangling in_transaction instead of poisoning writer."""
    from app.db.database import Database

    db = Database(isolated_data_dir / "dangling_tx.db")
    await db.initialize()
    try:
        assert db._writer_conn is not None
        await db._writer_conn.execute("BEGIN IMMEDIATE;")
        assert db._writer_conn.in_transaction
        async with db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?)",
                ("tx_recovery_test", '"ok"', "2026-12-04T00:00:00Z"),
            )
        async with db.connection() as conn:
            cur = await conn.execute(
                "SELECT value_json FROM settings_kv WHERE key = ?", ("tx_recovery_test",)
            )
            row = await cur.fetchone()
            await cur.close()
        assert row is not None and row["value_json"] == '"ok"'
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_max_concurrent_gpus_default_five_and_adjustable_to_ten(
    isolated_data_dir: Path, admin_client: httpx.AsyncClient,
) -> None:
    """Default max_concurrent_gpus is 5 and settings PATCH allows 1..10."""
    from app.config import Settings

    cfg = Settings(driver_mode="mock", data_dir=isolated_data_dir)
    assert cfg.max_concurrent_gpus == 5
    su = "/api/admin/settings"
    p8 = await _req(admin_client, "PATCH", su, 200, json={"max_concurrent_gpus": 8})
    assert p8["max_concurrent_gpus"] == 8
    q8 = await _req(admin_client, "GET", "/api/admin/quota", 200)
    assert q8["max_concurrent_gpus"] == 8
    p10 = await _req(admin_client, "PATCH", su, 200, json={"max_concurrent_gpus": 10})
    assert p10["max_concurrent_gpus"] == 10
    await _req(admin_client, "PATCH", su, 422, json={"max_concurrent_gpus": 11})
    await _req(admin_client, "PATCH", su, 422, json={"max_concurrent_gpus": 0})
    a0 = await _req(admin_client, "GET", "/api/admin/assets?source=upload", 200)
    assert a0["total"] == 0 and a0["items"] == []


@pytest.mark.asyncio
async def test_api_key_expiration_delete_record_and_prune(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """TTL expiration enforces 401 api_key_expired with zero GET writes; inactive keys can delete/prune."""  # noqa: E501
    c, ku, inf = admin_client, "/api/admin/keys", "/v1/_test_infer_ttl"

    @app.api_route(inf, methods=["GET", "POST"])
    async def _test_infer_ttl(p: AuthPrincipal = Depends(require_inference)) -> dict[str, str]:
        return {"kind": p.kind, "subject": p.subject}

    # Invalid TTL rejected
    await _req(c, "POST", ku, 422, json={"name": "bad-ttl", "expires_in_hours": 0})
    await _req(c, "POST", ku, 422, json={"name": "huge-ttl", "expires_in_hours": 90000})

    # 1) Active permanent key, 2) Active TTL key, 3) Soon-expired key, 4) Revoked key
    k_perm = await _req(c, "POST", ku, 201, json={"name": "perm-key", "rpm_limit": 30})
    k_ttl = await _req(c, "POST", ku, 201, json={"name": "ttl-24h", "expires_in_hours": 24})
    k_exp = await _req(c, "POST", ku, 201, json={"name": "expired-key", "expires_in_hours": 1})
    k_rev = await _req(c, "POST", ku, 201, json={"name": "revoked-key", "rpm_limit": 60})
    assert k_perm["key"]["expires_at"] is None and k_perm["key"]["status"] == "active"
    assert k_ttl["key"]["expires_at"] is not None and k_ttl["key"]["status"] == "active"

    # Force k_exp into past and revoke k_rev
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "UPDATE api_keys SET expires_at = ? WHERE id = ?",
            ("2020-01-01T00:00:00Z", k_exp["key"]["id"]),
        )
    rev_dto = await _req(c, "DELETE", f"{ku}/{k_rev['key']['id']}", 200)
    assert rev_dto["status"] == "revoked" and rev_dto["is_active"] is False

    # GET list & GET inference with expired key must perform zero SQLite writes
    ver_before = ct.sqlite_data_version(app.state.db.db_path)
    items = {k["id"]: k for k in await _req(c, "GET", ku, 200)}
    assert items[k_perm["key"]["id"]]["status"] == "active"
    assert items[k_ttl["key"]["id"]]["status"] == "active"
    assert items[k_exp["key"]["id"]]["status"] == "expired"
    assert items[k_exp["key"]["id"]]["is_active"] is False
    assert items[k_rev["key"]["id"]]["status"] == "revoked"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as raw:
        exp_hdr = {"Authorization": f"Bearer {k_exp['plaintext_key']}"}
        ttl_hdr = {"Authorization": f"Bearer {k_ttl['plaintext_key']}"}
        assert (await _req(raw, "GET", inf, 401, headers=exp_hdr))["error"]["code"] == "api_key_expired"  # noqa: E501
        assert ct.sqlite_data_version(app.state.db.db_path) == ver_before
        assert (await _req(raw, "POST", inf, 401, headers=exp_hdr))["error"]["code"] == "api_key_expired"  # noqa: E501
        assert (await _req(raw, "GET", inf, 200, headers=ttl_hdr))["subject"] == "ttl-24h"
        # Bearer key still forbidden on new admin cleanup endpoints
        assert (
            await _req(c, "DELETE", f"{ku}/{k_rev['key']['id']}/record", 403, headers=ttl_hdr)
        )["error"]["code"] == "api_key_forbidden_on_admin"
        assert (
            await _req(c, "POST", f"{ku}/prune", 403, headers=ttl_hdr)
        )["error"]["code"] == "api_key_forbidden_on_admin"

    # Active key cannot be hard-deleted before revocation
    assert (
        await _req(c, "DELETE", f"{ku}/{k_perm['key']['id']}/record", 409)
    )["error"]["code"] == "key_still_active"

    # Single hard-delete works for revoked key and preserves referencing job via ON DELETE SET NULL
    now = utc_now_iso()
    async with app.state.db.write_transaction() as conn:
        await conn.execute(
            "INSERT INTO jobs (id, kind, model_id, api_key_id, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("job-key-fk", "chat", "qwen3-8b-instruct", k_rev["key"]["id"], "succeeded", now),
        )
    del_res = await _req(c, "DELETE", f"{ku}/{k_rev['key']['id']}/record", 200)
    assert del_res == {"deleted": True, "id": k_rev["key"]["id"]}
    assert (await _q(app, "SELECT api_key_id FROM jobs WHERE id=?", ("job-key-fk",)))[0] is None
    await _req(c, "DELETE", f"{ku}/{k_rev['key']['id']}/record", 404)

    # Prune removes remaining expired key without touching active keys
    prune1 = await _req(c, "POST", f"{ku}/prune", 200)
    assert prune1["deleted_count"] == 1 and prune1["deleted_ids"] == [k_exp["key"]["id"]]
    prune2 = await _req(c, "POST", f"{ku}/prune", 200)
    assert prune2 == {"deleted_count": 0, "deleted_ids": []}
    remaining_ids = {k["id"] for k in await _req(c, "GET", ku, 200)}
    assert remaining_ids == {k_perm["key"]["id"], k_ttl["key"]["id"]}


@pytest.mark.asyncio
async def test_secret_redaction_hardening_and_legacy_a100_rate_migration(
    isolated_data_dir: Path, admin_client: httpx.AsyncClient
) -> None:
    """Escaped JSON/PEM/422/traceback redaction & legacy A100=9.59 -> A100-80GB migration."""
    import json
    import logging
    import sys

    from app.catalog.registry import get_effective_gpu_profile
    from app.db.database import Database
    from app.errors import SecretRedactionFilter, redact_secrets

    # 1) Escaped JSON rclone_gdrive_conf & PEM private key redaction
    escaped_payload = json.dumps({
        "rclone_gdrive_conf": (
            '[gdrive]\ntype = drive\ntoken = {"access_token":"acc_secret_1",'
            '"refresh_token":"ref_secret_2"}\n'
        )
    })
    redacted_json = redact_secrets(escaped_payload)
    assert "acc_secret_1" not in redacted_json and "ref_secret_2" not in redacted_json

    pem = "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBgkqhkiG9w0\n-----END PRIVATE KEY-----"
    assert "MIIEvAIBADANBgkqhkiG9w0" not in redact_secrets(pem)

    # 2) SecretRedactionFilter redacts formatted args AND exc_info tracebacks
    flt = SecretRedactionFilter()
    try:
        raise RuntimeError("boom client_secret=SUPER_SECRET_XYZ")
    except RuntimeError:
        rec = logging.LogRecord(
            "t", logging.ERROR, __file__, 1, "failed %s", ("GOCSPX-abc12345",), sys.exc_info()
        )
    assert flt.filter(rec) is True
    assert "GOCSPX-abc12345" not in str(rec.msg)
    assert rec.exc_info is None and rec.exc_text is not None
    assert "SUPER_SECRET_XYZ" not in rec.exc_text

    # 2b) SecretRedactionFilter preserves uvicorn.access 5-tuple args for AccessFormatter
    from uvicorn.logging import AccessFormatter

    acc_rec = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:0", "GET", "/api/admin/quota?token=ya29.secret_tok_999", "1.1", 200),
        None,
    )
    assert flt.filter(acc_rec) is True
    assert isinstance(acc_rec.args, tuple) and len(acc_rec.args) == 5
    formatted_access = AccessFormatter().format(acc_rec)
    assert "ya29.secret_tok_999" not in formatted_access
    assert "/api/admin/quota" in formatted_access
    assert "200" in formatted_access

    # 3) HTTP 422 validation errors strip raw 'input' so secret payloads are never echoed back
    r422 = await admin_client.put(
        "/api/admin/keys/secrets",
        json={"rclone_gdrive_conf": ["GOCSPX-leak-in-422"]},
    )
    assert r422.status_code == 422
    assert "GOCSPX-leak-in-422" not in r422.text

    # 4) Legacy bare A100=9.59 calibrated rate migrates cleanly to A100-80GB, leaving A100-40GB=6.77
    db = Database(isolated_data_dir / "legacy_a100_rate.db")
    await db.initialize()
    try:
        async with db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?)",
                (
                    "gpu_cu_rates_v1",
                    json.dumps({
                        "A100": {
                            "cu_per_hour": 9.59,
                            "source": "calibrated",
                            "updated_at": "2026-12-02T00:00:00Z",
                        },
                        "L4": {
                            "cu_per_hour": 2.73,
                            "source": "calibrated",
                            "updated_at": "2026-12-05T00:00:00Z",
                        },
                    }),
                    "2026-12-05T00:00:00Z",
                ),
            )
    finally:
        await db.close()

    db2 = Database(isolated_data_dir / "legacy_a100_rate.db")
    await db2.initialize()
    try:
        prof = await get_effective_gpu_profile(db2, "A100")
        by_var = {v.variant_id: v for v in prof.variants}
        assert by_var["A100-80GB"].cu_per_hour == pytest.approx(9.59)
        assert by_var["A100-80GB"].cu_rate_source == "calibrated"
        assert by_var["A100-40GB"].cu_per_hour == pytest.approx(6.77)
        assert by_var["A100-40GB"].cu_rate_source == "reference"
    finally:
        await db2.close()



