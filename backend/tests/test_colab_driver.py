"""Unit & integration tests for Colab driver, port pool, manager, reaper, and router."""

import asyncio
import importlib.util
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from app.auth.crypto import generate_api_key
from app.colab import driver as cd
from app.colab import real_driver as rd
from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.errors import AppError
from app.main import create_app
from app.schemas import RuntimeLaunchRequest
from tests import conftest as ct

_WAN_REPO = "https://github.com/kijai/ComfyUI-WanVideoWrapper"
_HF_WAN = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
_MF = {
    "custom_nodes": [{"repo_url": _WAN_REPO, "install_requirements": True}],
    "hf_files": [{"repo_id": _HF_WAN, "filename": "split_files/diffusion_models/wan2.2.safetensors", "target_subdir": "diffusion_models"}],  # noqa: E501
}

@asynccontextmanager
async def _drv_app(data_dir: Path, *, driver: Any = None, clock: Any = None, jq: Any = None, **kw: Any) -> AsyncIterator[tuple[FastAPI, MockColabDriver]]:  # noqa: E501
    drv = driver or MockColabDriver()
    deps = {k: v for k, v in (("colab_driver", drv), ("clock", clock), ("job_queue", jq)) if v}
    app = create_app(settings=ct.make_settings(data_dir, **kw), deps=deps)
    async with app.router.lifespan_context(app):
        yield app, drv

@asynccontextmanager
async def _adm(data_dir: Path, *, driver: Any = None, **kw: Any) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI, MockColabDriver]]:  # noqa: E501
    async with _drv_app(data_dir, driver=driver, **kw) as (app, drv), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:  # noqa: E501
        await ct.login_admin(ac)
        yield ac, app, drv

async def _req(c: httpx.AsyncClient, m: str, p: str, sc: int, **kw: Any) -> Any:
    r = await c.request(m, p, **kw)
    assert r.status_code == sc, r.text
    return r.json()

async def _rt(c: httpx.AsyncClient, g: str, m: list[str], sc: int = 201, **kw: Any) -> Any:
    return await _req(c, "POST", "/api/admin/runtimes", sc, json={"gpu_type": g, "models": m, **kw})

async def _launch(mgr: RuntimeManager, gpu: str = "T4", m: list[str] | None = None, **kw: Any) -> Any:  # noqa: E501
    return await mgr.launch_runtime(RuntimeLaunchRequest(gpu_type=gpu, models=m or ["flux2-klein-4b"], **kw))  # noqa: E501

def _load_mod(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ct.REPO_ROOT / "colab_templates" / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def _real_drv(d: Path, key_name: str = "id_ed25519") -> rd.RealColabDriver:
    return rd.RealColabDriver(colab_cli_bin="/opt/venv/bin/colab", colab_config_path=d / "colab-cfg", ssh_key_path=d / key_name)  # noqa: E501

def test_parse_colab_sessions_handles_orphans_tables_and_json() -> None:
    tbl = "NAME ENDPOINT GPU CREATED\n---\nrt_001 m-s-active-001 NVIDIA L4 2026-11-28T10:00:00Z\n[?] m-s-orphan-999 Tesla T4 2026-11-28T09:15:00Z\n[?] m-s-orphan-888 NVIDIA RTX PRO 6000 Blackwell 2026-11-28T08:00:00Z\n"  # noqa: E501
    got = [(p.endpoint_id, p.session_name, p.gpu_type, p.is_orphan_marker) for p in cd.parse_colab_sessions(tbl)]  # noqa: E501
    assert got == [("m-s-active-001", "rt_001", "L4", False), ("m-s-orphan-999", None, "T4", True), ("m-s-orphan-888", None, "G4", True)]  # noqa: E501
    for s in ("No active sessions found.\n", "[colab] No active sessions found on server.\n", "[colab] No active sessions.\n"):  # noqa: E501
        assert cd.parse_colab_sessions(s) == []
    real = cd.parse_colab_sessions("[rt_01a220a6dadf_9bbe] m-s-real-123 | Hardware: T4 | Shape: Standard | Variant: GPU\n[?] m-s-orphan-456 | Hardware: L4 | Shape: Standard | Variant: GPU\n")  # noqa: E501
    assert (real[0].session_name, real[0].endpoint_id, real[0].gpu_type, real[0].is_orphan_marker) == ("rt_01a220a6dadf_9bbe", "m-s-real-123", "T4", False)  # noqa: E501
    assert real[1].endpoint_id == "m-s-orphan-456" and real[1].is_orphan_marker
    s_obj = {"endpoint_id": "m-s-j1", "name": "[?]", "gpu_type": "NVIDIA A100-SXM4-40GB", "created_at": "2026-11-28T11:00:00Z"}  # noqa: E501
    jp = cd.parse_colab_sessions(json.dumps({"sessions": [s_obj]}))
    assert len(jp) == 1 and (jp[0].endpoint_id, jp[0].gpu_type, jp[0].is_orphan_marker) == ("m-s-j1", "A100", True)  # noqa: E501

def test_parse_colab_usage_text_and_json() -> None:
    cases = (
        ("Compute Units Balance: 2,702.17 CU\nActive burn rate: 10.05 CU/hr\n", 2702.17, 10.05, None),  # noqa: E501
        ("Remaining: 2702.17 CU | 0.00 CU/hr", 2702.17, 0.0, None),
        (json.dumps({"balance_cu": 123.45, "active_burn_rate_cu_hr": 3.8}), 123.45, 3.8, None),
        ("Current balance: 2662.09 compute units\nUsage rate: 6.77/hr\nActive assignments: 1\n", 2662.09, 6.77, 1),  # noqa: E501
    )
    for txt, bal, rate, act in cases:
        i = cd.parse_colab_usage(txt)
        assert i.balance_cu == pytest.approx(bal) and i.active_burn_rate_cu_hr == pytest.approx(rate)  # noqa: E501
        if act is not None:
            assert i.active_assignments == act

def test_nvidia_smi_gpu_normalization() -> None:
    cases = (("Tesla T4", "T4"), ("NVIDIA L4", "L4"), ("NVIDIA A100-SXM4-40GB", "A100"), ("NVIDIA RTX PRO 6000 Blackwell", "G4"), ("NVIDIA H100 80GB HBM3", "H100"))  # noqa: E501
    for raw, norm in cases:
        assert cd.normalize_gpu_name_from_nvidia_smi(raw) == norm
    name, gpu_type, vram = rd.parse_nvidia_smi_output("NVIDIA L4, 23034 MiB\n")
    assert name == "NVIDIA L4" and gpu_type == "L4" and vram == pytest.approx(22.49, abs=0.05)

@pytest.mark.parametrize("bad_slug", ["", "ab", "rt;rm -rf /", "rt|cat /etc/passwd", "$(whoami)", "`id`", "rt && echo hi", "../etc/passwd", "rt with spaces", "rt\ninjection", "a" * 65])  # noqa: E501
def test_shell_metachar_rejection(bad_slug: str) -> None:
    with pytest.raises(AppError) as exc:
        cd.validate_slug(bad_slug)
    assert exc.value.status_code == 400 and exc.value.code == "invalid_identifier"
    drv = rd.RealColabDriver(colab_cli_bin="/usr/local/bin/colab", colab_config_path=Path("/var/lib/colab-studio/colab-config"))  # noqa: E501
    for fn in (lambda: drv.build_ssh_tunnel_argv(session_name=bad_slug, comfy_local_port=39200, tts_local_port=39201), lambda: drv.build_ssh_exec_argv(bad_slug, ["nvidia-smi"])):  # noqa: E501
        with pytest.raises(AppError):
            fn()

def test_validate_gpu_type_strict() -> None:
    for gpu in ("T4", "L4", "A100", "G4", "H100"):
        assert cd.validate_gpu_type(gpu) == gpu
    for bad in ("RTX4090", "V100", "T4;id", ""):
        with pytest.raises(AppError) as exc:
            cd.validate_gpu_type(bad)
        assert exc.value.status_code == 400

def test_real_driver_single_ssh_multi_forward_and_config_guards() -> None:
    for tmp_cfg in (Path("/tmp/colab-cfg"), Path("/tmp")):
        with pytest.raises(ValueError, match="/tmp"):
            rd.RealColabDriver(colab_config_path=tmp_cfg)
    cfg = Path("/var/lib/colab-studio/colab")
    drv = rd.RealColabDriver(colab_cli_bin="/opt/venv/bin/colab", colab_config_path=cfg, ssh_bin="/usr/bin/ssh")  # noqa: E501
    assert drv.build_colab_argv("sessions")[:6] == ["/opt/venv/bin/colab", "--auth", "adc", "--config", str(cfg), "sessions"]  # noqa: E501
    assert drv.build_env()["COLAB_CLI_REQUEST_TIMEOUT"] == "300"
    tun = drv.build_ssh_tunnel_argv(session_name="rt_123456_abcdef", comfy_local_port=39200, tts_local_port=39201)  # noqa: E501
    assert tun[0] == "/usr/bin/ssh" and "-N" in tun and "-i" in tun and tun.count("-L") == 2
    for opt in ("ServerAliveInterval=15", "ServerAliveCountMax=3", "ExitOnForwardFailure=yes", "127.0.0.1:39200:127.0.0.1:8188", "127.0.0.1:39201:127.0.0.1:8190"):  # noqa: E501
        assert opt in tun
    px = [a for a in tun if a.startswith("ProxyCommand=")]
    assert len(px) == 1 and "--auth adc --config" in px[0] and "ssh --proxy-mode -s rt_123456_abcdef -i" in px[0] and "--force" not in px[0]  # noqa: E501
    exe = drv.build_ssh_exec_argv("rt_123456_abcdef", ["nvidia-smi"])
    assert exe[:6] == ["/opt/venv/bin/colab", "--auth", "adc", "--config", str(cfg), "ssh"] and "--force" not in exe and "--" in exe  # noqa: E501

@pytest.mark.asyncio
async def test_ten_way_concurrent_launch_race_respects_cap_and_unique_ports(isolated_data_dir: Path) -> None:  # noqa: E501
    drv = MockColabDriver(provision_delay_sec=0.02, bootstrap_delay_sec=0.02)
    async with _adm(isolated_data_dir, driver=drv, max_concurrent_gpus=3) as (c, _, _):
        payload = {"gpu_type": "L4", "models": ["flux2-klein-4b"], "idle_timeout_sec": 1800}
        resps = await asyncio.gather(*(c.post("/api/admin/runtimes", json=payload) for _ in range(10)))  # noqa: E501
        created, conflicts = [r for r in resps if r.status_code == 201], [r for r in resps if r.status_code == 409]  # noqa: E501
        assert len(created) == 3 and len(conflicts) == 7
        assert all(r.json()["error"]["code"] == "max_concurrent_gpus_reached" for r in conflicts)
        ports = [r.json()["comfy_local_port"] for r in created]
        assert len(set(ports)) == 3 and all(39200 <= p <= 39249 for p in ports)
        assert all(r.json()["status"] == "ready" for r in created)

@pytest.mark.asyncio
async def test_port_pool_cohost_allocation_release_and_rollback(isolated_data_dir: Path) -> None:
    kw = {"max_concurrent_gpus": 3, "tunnel_port_start": 39200, "tunnel_port_end": 39201}
    async with _adm(isolated_data_dir, **kw) as (c, app, _):
        rt1 = await _rt(c, "G4", ["flux2-klein-4b", "kokoro-82m"])
        assert (rt1["comfy_local_port"], rt1["tts_local_port"]) == (39200, 39201)
        assert (await _rt(c, "T4", ["flux2-klein-4b"], sc=503))["error"]["code"] == "port_pool_exhausted"  # noqa: E501
        assert len((await _req(c, "GET", "/api/admin/runtimes", 200))["items"]) == 1
        db = cast(Database, app.state.db)
        with pytest.raises(sqlite3.IntegrityError):
            async with db.write_transaction() as conn:
                now = utc_now_iso()
                ins = "INSERT INTO runtimes (id, gpu_type, status, models_json, comfy_local_port, last_activity_at, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"  # noqa: E501
                await conn.execute(ins, ("rt_dup_port", "T4", "ready", "[]", 39200, now, now, now))
        st = await _req(c, "POST", f"/api/admin/runtimes/{rt1['id']}/stop", 200)
        assert (st["status"], st["comfy_local_port"], st["tts_local_port"]) == ("stopped", None, None)  # noqa: E501
        assert (await _rt(c, "T4", ["kokoro-82m"]))["tts_local_port"] == 39200

@pytest.mark.asyncio
async def test_stale_generation_fencing_ignores_outdated_callbacks(isolated_data_dir: Path) -> None:  # noqa: E501
    async with _drv_app(isolated_data_dir) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(mgr)
        assert (rt.status, rt.generation) == ("ready", 1)
        stopped = await mgr.stop_runtime(rt.id)
        assert stopped.status == "stopped" and stopped.generation > 1
        assert await mgr.apply_status_update(rt.id, expected_generation=1, new_status="ready") is False  # noqa: E501
        cur = await mgr.get_runtime(rt.id)
        assert cur is not None and (cur.status, cur.generation) == ("stopped", stopped.generation)

@pytest.mark.asyncio
async def test_gpu_tier_mismatch_auto_unassigns_unless_fallback_allowed(isolated_data_dir: Path) -> None:  # noqa: E501
    drv = MockColabDriver(inject_gpu_mismatch="T4")
    async with _adm(isolated_data_dir, driver=drv) as (c, _, _):
        assert (await _rt(c, "A100", ["flux2-klein-4b"], sc=409, allow_fallback=False))["error"]["code"] == "gpu_tier_mismatch"  # noqa: E501
        assert len(drv.unassigned_endpoints) == 1 and await drv.list_remote_sessions() == []
        q = await _req(c, "GET", "/api/admin/quota", 200)
        assert (q["active_gpu_count"], q["active_burn_rate_cu_hr"]) == (0, 0.0)
        r_ok = await _rt(c, "A100", ["flux2-klein-4b"], allow_fallback=True)
        assert (r_ok["requested_gpu_type"], r_ok["gpu_type"], r_ok["status"]) == ("A100", "T4", "ready")  # noqa: E501

@pytest.mark.asyncio
async def test_orphan_scan_reap_and_stop_exit0_fallback(isolated_data_dir: Path) -> None:
    orph = cd.RemoteSessionInfo("m-s-orphan-abc123", None, "L4", "2026-11-28T01:00:00Z", True, "[?] m-s-orphan-abc123 L4")  # noqa: E501
    drv = MockColabDriver(inject_orphan_session=orph, inject_stop_exit0_orphan=True)
    async with _adm(isolated_data_dir, driver=drv) as (c, _, _):
        g = await _req(c, "GET", "/api/admin/orphans", 200)
        assert g["orphan_count"] == 1 and g["orphans"][0]["endpoint_id"] == "m-s-orphan-abc123"
        assert (await _req(c, "POST", "/api/admin/orphans/scan", 200))["reaped_count"] == 0
        reap = await _req(c, "POST", "/api/admin/orphans/reap", 200)
        assert (reap["reaped_count"], reap["orphan_count"]) == (1, 0) and "m-s-orphan-abc123" in drv.unassigned_endpoints  # noqa: E501
        drv.add_orphan_session("m-s-orphan-alias99", gpu_type="T4")
        alias = await _req(c, "POST", "/api/admin/runtimes/reap-orphans", 200)
        assert (alias["reaped_count"], alias["orphan_count"]) == (1, 0)
        rt = await _rt(c, "T4", ["flux2-klein-4b"])
        ep = rt["endpoint_id"]
        assert (await _req(c, "DELETE", f"/api/admin/runtimes/{rt['id']}", 200))["status"] == "stopped"  # noqa: E501
        assert ep in drv.stopped_endpoints and ep in drv.unassigned_endpoints and await drv.list_remote_sessions() == []  # noqa: E501

@pytest.mark.asyncio
async def test_virtual_clock_idle_ttl_and_hard_ceiling_reaper(isolated_data_dir: Path) -> None:
    clock = ct.VirtualClock()
    kw = {"clock": clock, "default_idle_timeout_sec": 300, "hard_session_ceiling_sec": 900}
    async with _drv_app(isolated_data_dir, **kw) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt1 = await _launch(mgr, idle_timeout_sec=300)
        clock.advance(200)
        assert await mgr.reap_expired_runtimes() == []
        await mgr.touch_activity(rt1.id)
        clock.advance(200)
        assert await mgr.reap_expired_runtimes() == []
        clock.advance(105)
        assert await mgr.reap_expired_runtimes() == [rt1.id]
        assert (await mgr.get_runtime(rt1.id)).status == "stopped"  # type: ignore[union-attr]
        rt2 = await _launch(mgr, m=["kokoro-82m"], idle_timeout_sec=300)
        for _ in range(4):
            clock.advance(200)
            await mgr.touch_activity(rt2.id)
        assert await mgr.reap_expired_runtimes() == []
        clock.advance(105)
        assert await mgr.reap_expired_runtimes() == [rt2.id]
        assert (await mgr.get_runtime(rt2.id)).status == "stopped"  # type: ignore[union-attr]

@pytest.mark.asyncio
async def test_emergency_stop_all_verifies_zero_burn_and_cancels_jobs(isolated_data_dir: Path) -> None:  # noqa: E501
    canceled = False
    class StubJobQueue:
        async def cancel_all_active_jobs(self) -> int:
            nonlocal canceled
            canceled = True
            return 1
    drv = MockColabDriver(inject_stop_exit0_orphan=True)
    async with _adm(isolated_data_dir, driver=drv, jq=StubJobQueue()) as (c, app, _):
        r1 = await _rt(c, "T4", ["flux2-klein-4b"])
        await _rt(c, "L4", ["qwen3-tts"])
        drv.add_orphan_session("m-s-orphan-emerg", gpu_type="A100")
        db = cast(Database, app.state.db)
        async with db.write_transaction() as conn:
            ins = "INSERT INTO jobs (id, kind, model_id, runtime_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?)"  # noqa: E501
            await conn.execute(ins, ("job_emerg_1", "video", "wan-2.2-5b", r1["id"], "queued", utc_now_iso()))  # noqa: E501
        b = await _req(c, "POST", "/api/admin/emergency-stop", 200)
        assert canceled and b["stopped_count"] == 2 and (b["orphan_count"], b["verified_zero_burn"]) == (0, True)  # noqa: E501
        assert b["remaining_burn_rate_cu_hr"] == 0.0 and b["active_burn_rate_cu_hr"] == 0.0
        async with db.connection() as conn:
            cur = await conn.execute("SELECT status FROM jobs WHERE id = 'job_emerg_1'")
            row = await cur.fetchone()
            await cur.close()
            assert row is not None and row["status"] == "canceled"
        drv.inject_nonzero_usage_after_stop = 3.8
        w = await _req(c, "POST", "/api/admin/emergency-stop", 200)
        assert w["verified_zero_burn"] is False and w["remaining_burn_rate_cu_hr"] == pytest.approx(3.8)  # noqa: E501

@pytest.mark.asyncio
async def test_admin_auth_s3_helpers_and_zero_db_writes_on_get(app: FastAPI, client: httpx.AsyncClient) -> None:  # noqa: E501
    for m, p in (("GET", "/api/admin/runtimes"), ("GET", "/api/admin/quota"), ("GET", "/api/admin/orphans"), ("POST", "/api/admin/emergency-stop")):  # noqa: E501
        await _req(client, m, p, 401)
    key, _, _ = generate_api_key()
    hdrs = {"Authorization": f"Bearer {key}"}
    for m, p in (("GET", "/api/admin/runtimes"), ("GET", "/api/admin/quota"), ("POST", "/api/admin/emergency-stop")):  # noqa: E501
        await _req(client, m, p, 403, headers=hdrs)
    await ct.login_admin(client)
    rt_id = (await _rt(client, "G4", ["flux2-klein-4b", "kokoro-82m"]))["id"]
    mgr = cast(RuntimeManager, app.state.runtime_manager)
    res, pin = await mgr.resolve_ready_runtime("flux2-klein-4b"), await mgr.resolve_ready_runtime("kokoro-82m", runtime_id=rt_id)  # noqa: E501
    assert res is not None and res.id == rt_id and pin is not None and pin.id == rt_id
    assert await mgr.resolve_ready_runtime("nonexistent-model") is None
    assert {m for m, _ in await mgr.list_ready_models()} == {"flux2-klein-4b", "kokoro-82m"}
    db, writes = cast(Database, app.state.db), 0
    orig_tx = db.write_transaction
    def _spy() -> Any:
        nonlocal writes
        writes += 1
        return orig_tx()
    db.write_transaction = _spy  # type: ignore[method-assign]
    try:
        for p in ("/api/admin/runtimes", "/api/admin/quota", "/api/admin/orphans"):
            await _req(client, "GET", p, 200)
        assert await mgr.resolve_ready_runtime("flux2-klein-4b") is not None
        assert len(await mgr.list_ready_models()) == 2 and writes == 0
    finally:
        db.write_transaction = orig_tx  # type: ignore[method-assign]

def test_colab_templates_lf_line_endings_and_valid_json() -> None:
    t = ct.REPO_ROOT / "colab_templates"
    wfs = ("qwen_image_2_1.json", "minimax_h3.json", "wan_2_2.json", "flux2_klein_zimage.json")
    files = [t / "bootstrap_gpu.py", t / "tts_worker.py", *(t / "comfy_workflows" / w for w in wfs)]
    for p in files:
        assert p.is_file(), f"Missing: {p}"
    ct.assert_lf_line_endings(files)
    for wf in files[2:]:
        data = json.loads(wf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) >= 2
        assert all(isinstance(k, str) and isinstance(v, dict) and "class_type" in v and "inputs" in v for k, v in data.items())  # noqa: E501

@pytest.mark.asyncio
async def test_keep_alive_policies_skip_idle_and_ceiling_reap(isolated_data_dir: Path) -> None:
    clock = ct.VirtualClock()
    kw = {"clock": clock, "default_idle_timeout_sec": 300, "hard_session_ceiling_sec": 900}
    async with _drv_app(isolated_data_dir, **kw) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        r_idle = await _launch(mgr, idle_timeout_sec=300, keep_alive_policy="idle_reap")
        r_stk = await _launch(mgr, m=["qwen3-tts"], idle_timeout_sec=300, keep_alive_policy="manual_sticky")  # noqa: E501
        r_auto = await _launch(mgr, gpu="L4", m=["wan-2.2-5b"], idle_timeout_sec=300, keep_alive_policy="auto_respawn")  # noqa: E501
        assert r_idle.idle_remaining_sec is not None and r_stk.idle_remaining_sec is None and r_auto.idle_remaining_sec is None  # noqa: E501
        clock.advance(2000)
        assert await mgr.reap_expired_runtimes() == [r_idle.id]
        for rid, st in ((r_idle.id, "stopped"), (r_stk.id, "ready"), (r_auto.id, "ready")):
            assert (await mgr.get_runtime(rid)).status == st  # type: ignore[union-attr]

@pytest.mark.asyncio
async def test_tier1_ssh_tunnel_auto_reconnect_without_respawn(isolated_data_dir: Path) -> None:
    async with _drv_app(isolated_data_dir) as (app, drv):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(mgr, m=["qwen3-tts"], keep_alive_policy="manual_sticky")
        assert rt.endpoint_id is not None and rt.tts_local_port is not None
        drv.drop_tunnel(rt.endpoint_id)
        assert rt.endpoint_id not in drv.active_tunnels and rt.endpoint_id in drv.remote_sessions
        heal = await mgr.check_and_heal_runtimes()
        assert (heal["reconnected"], heal["respawned"], heal["halted"]) == ([rt.id], [], []) and rt.endpoint_id in drv.active_tunnels  # noqa: E501
        after = await mgr.get_runtime(rt.id)
        assert after is not None and (after.status, after.endpoint_id, after.tts_local_port, after.respawn_count) == ("ready", rt.endpoint_id, rt.tts_local_port, 0)  # noqa: E501

@pytest.mark.asyncio
async def test_tier2_auto_respawn_and_safety_circuit_breakers(isolated_data_dir: Path) -> None:
    drv = MockColabDriver(balance_cu=500.0)
    async with _drv_app(isolated_data_dir, driver=drv, max_concurrent_gpus=5) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        async def _halt(rt_id: str, ep: str, err_sub: str) -> None:
            drv.kill_remote_session(ep)
            assert (await mgr.check_and_heal_runtimes())["halted"] == [rt_id]
            cur = await mgr.get_runtime(rt_id)
            assert cur is not None and cur.status == "error" and cur.tts_local_port is None and err_sub in (cur.error_message or "")  # noqa: E501
        r_stk = await _launch(mgr, keep_alive_policy="manual_sticky")
        drv.kill_remote_session(r_stk.endpoint_id or "")
        assert (await mgr.check_and_heal_runtimes())["stopped"] == [r_stk.id]
        assert (await mgr.get_runtime(r_stk.id)).status == "stopped"  # type: ignore[union-attr]
        kw_ar = {"keep_alive_policy": "auto_respawn", "min_balance_cu_floor": 200.0}
        r_auto = await _launch(mgr, m=["qwen3-tts"], max_daily_respawns=1, **kw_ar)
        ep1, p1 = r_auto.endpoint_id or "", r_auto.tts_local_port
        drv.kill_remote_session(ep1)
        assert (await mgr.check_and_heal_runtimes())["respawned"] == [r_auto.id]
        a1 = await mgr.get_runtime(r_auto.id)
        assert a1 is not None and (a1.status, a1.respawn_count, a1.tts_local_port) == ("ready", 1, p1) and a1.endpoint_id not in (None, ep1)  # noqa: E501
        await _halt(r_auto.id, a1.endpoint_id or "", "max_daily_respawns_reached")
        r_low = await _launch(mgr, m=["kokoro-82m"], max_daily_respawns=3, **kw_ar)
        drv.balance_cu = 150.0
        await _halt(r_low.id, r_low.endpoint_id or "", "min_balance_cu_floor_reached")
        drv.balance_cu = 500.0
        r_f3 = await _launch(mgr, m=["kokoro-82m"], max_daily_respawns=3, **kw_ar)
        drv.kill_remote_session(r_f3.endpoint_id or "")
        drv.inject_provision_error = "quota_busy"
        for n in (1, 2):
            await mgr.check_and_heal_runtimes()
            mid = await mgr.get_runtime(r_f3.id)
            assert mid is not None and (mid.status, mid.consecutive_failures) == ("provisioning", n)
        assert (await mgr.check_and_heal_runtimes())["halted"] == [r_f3.id]
        af3 = await mgr.get_runtime(r_f3.id)
        assert af3 is not None and (af3.status, af3.consecutive_failures, af3.tts_local_port) == ("error", 3, None) and "consecutive_failures_limit" in (af3.error_message or "")  # noqa: E501

@pytest.mark.asyncio
async def test_bootstrap_warmup_flag_and_tts_worker_warmup_route(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    async with _drv_app(isolated_data_dir) as (app, drv):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        await _launch(mgr, m=["qwen3-tts"], warmup_models=True)
        await _launch(mgr, m=["qwen3-tts"], warmup_models=False)
        assert [c["warmup_models"] for c in drv.bootstrap_calls] == [True, False]
    t_dir = ct.REPO_ROOT / "colab_templates"
    ct.assert_lf_line_endings([t_dir / "bootstrap_gpu.py", t_dir / "tts_worker.py"])
    parsed = _load_mod("bootstrap_gpu_mod", "bootstrap_gpu.py").parse_args(["--daemon", "--warmup", "--models", "qwen3-tts"])  # noqa: E501
    assert parsed.daemon and parsed.warmup
    w_mod, warmed = _load_mod("tts_worker_mod", "tts_worker.py"), []
    def _fake_load(variant: str = "custom_voice") -> object:
        warmed.append(variant)
        return w_mod._MODEL_CACHE.setdefault(f"qwen3-tts:{variant}", object())
    monkeypatch.setattr(w_mod, "_load_qwen3_tts", _fake_load)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=w_mod.create_app()), base_url="http://tts.local") as c:  # noqa: E501
        d = await _req(c, "POST", "/internal/warmup", 200, json={"models": ["qwen3-tts"]})
        assert d["status"] == "ok" and "qwen3-tts:custom_voice" in d["warmed"] and "qwen3-tts:custom_voice" in d["loaded_models"] and warmed == ["custom_voice"]  # noqa: E501

@pytest.mark.asyncio
async def test_idempotent_sqlite_migration_adds_keep_alive_columns(tmp_path: Path) -> None:
    cols_def = "id TEXT PRIMARY KEY, label TEXT, gpu_type TEXT NOT NULL, requested_gpu_type TEXT, high_mem INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, models_json TEXT NOT NULL DEFAULT '[]', endpoint_id TEXT, comfy_local_port INTEGER, tts_local_port INTEGER, idle_timeout_sec INTEGER NOT NULL DEFAULT 1800, hard_ceiling_sec INTEGER NOT NULL DEFAULT 14400, last_activity_at TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, stopped_at TEXT, error_message TEXT, generation INTEGER NOT NULL DEFAULT 1, cu_per_hour REAL NOT NULL DEFAULT 0.0, vram_used_gb REAL NOT NULL DEFAULT 0.0, vram_total_gb REAL NOT NULL DEFAULT 0.0"  # noqa: E501
    async with aiosqlite.connect(tmp_path / "legacy.db") as conn:
        await conn.execute(f"CREATE TABLE runtimes ({cols_def});")
        for _ in range(2):
            await run_migrations(conn)
        await conn.commit()
        cur = await conn.execute("PRAGMA table_info(runtimes)")
        cols = {str(r[1]) for r in await cur.fetchall()}
        await cur.close()
        assert {"keep_alive_policy", "warmup_models", "respawn_count", "consecutive_failures", "max_daily_respawns", "min_balance_cu_floor", "provision_retry_mode", "provision_max_retries", "provision_retry_interval_sec", "ready_at"} <= cols  # noqa: E501

@pytest.mark.asyncio
async def test_comfy_manifest_bootstrap_and_custom_nodes_dry_run(isolated_data_dir: Path) -> None:
    spec = {"id": "custom-wan-wf", "display_name": "Custom Wan Workflow", "kind": "video", "engine": "comfyui", "precision": "FP16", "vram_gb": 12.0, "cold_start_eta_sec": 90, "compatible_gpus": ["T4", "L4", "A100", "G4", "H100"], "license_name": "Apache 2.0", "license_tier": "permissive", **_MF}  # noqa: E501
    async with _drv_app(isolated_data_dir) as (app, drv):
        async with app.state.db.write_transaction() as conn:
            await conn.execute("INSERT INTO custom_models (id, spec_json, source, updated_at) VALUES (?, ?, 'custom', '2026-11-28T00:00:00Z')", ("custom-wan-wf", json.dumps(spec)))  # noqa: E501
        rt = await _launch(app.state.runtime_manager, m=["custom-wan-wf"])
        assert rt.status == "ready" and len(drv.bootstrap_calls) == 1
        mf = drv.bootstrap_calls[0]["comfy_manifest"]
        assert mf is not None and mf["custom_nodes"][0]["repo_url"] == _WAN_REPO and mf["hf_files"][0]["target_subdir"] == "diffusion_models"  # noqa: E501

def test_bootstrap_gpu_comfy_manifest_dry_run_sync(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: E501
    mod = _load_mod("bootstrap_gpu_comfy_test", "bootstrap_gpu.py")
    mf_file = tmp_path / "comfy_manifest.json"
    mf_file.write_text(json.dumps(_MF), encoding="utf-8")
    capsys.readouterr()
    assert mod.main(["--dry-run", "--models", "custom-wan-wf", "--engines", "comfyui", "--comfy-manifest", str(mf_file)]) == 0  # noqa: E501
    out = capsys.readouterr().out
    for exp in ("ComfyUI-Manager.git", "ComfyUI-VideoHelperSuite.git", "ComfyUI-GGUF.git", "ComfyUI-WanVideoWrapper", f"hf_download repo={_HF_WAN}", "--enable-cors-header"):  # noqa: E501
        assert exp in out
    assert b"\r" not in (ct.REPO_ROOT / "colab_templates" / "bootstrap_gpu.py").read_bytes()

@pytest.mark.asyncio
async def test_real_driver_provision_cleans_up_remote_on_verify_failure(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    drv = _real_drv(isolated_data_dir, "id_ed25519_colab")
    (isolated_data_dir / "id_ed25519_colab").write_text("priv", encoding="utf-8")
    (isolated_data_dir / "id_ed25519_colab.pub").write_text("pub", encoding="utf-8")
    stop_calls: list[tuple[str, str | None]] = []
    unassign_calls: list[str] = []
    async def fake_exec(argv: list[str], *, timeout_sec: float | None = None) -> tuple[int, str, str]:  # noqa: E501
        _ = timeout_sec
        return (0, "Assigned m-s-clean-999", "") if "new" in argv else ((2, "", "simulated ssh verify error") if "ssh" in argv else (0, "", ""))  # noqa: E501
    async def fake_stop(*, endpoint_id: str, session_name: str | None = None) -> None:
        stop_calls.append((endpoint_id, session_name))
    async def fake_unassign(endpoint_id: str) -> bool:
        unassign_calls.append(endpoint_id)
        return True
    monkeypatch.setattr(drv, "_run_exec", fake_exec)
    monkeypatch.setattr(drv, "stop", fake_stop)
    monkeypatch.setattr(drv, "unassign_endpoint", fake_unassign)
    with pytest.raises(cd.DriverError, match="gpu_verification_failed|nvidia-smi"):
        await drv.provision(runtime_id="rt_cleanup_1", session_name="rt_cleanup_1", gpu_type="L4")
    assert stop_calls == [("m-s-clean-999", "rt_cleanup_1")] and unassign_calls == ["m-s-clean-999"]

@pytest.mark.asyncio
async def test_runtime_comfy_url_record_delete_prune_and_hf_repo_manifest(isolated_data_dir: Path) -> None:  # noqa: E501
    async with _adm(isolated_data_dir, public_base_url="https://studio.example.com") as (c, _, drv):
        m = {"id": "noobai-xl-vpred-1.0", "display_name": "noobai-XL-Vpred-1.0", "kind": "image", "engine": "comfyui", "precision": "BF16 / FP16", "vram_gb": 12.0, "cold_start_eta_sec": 75, "compatible_gpus": ["T4", "L4", "A100", "G4", "H100"], "license_name": "other", "license_tier": "non_commercial", "hf_repo": "Laxhar/noobai-XL-Vpred-1.0"}  # noqa: E501
        await _req(c, "POST", "/api/admin/catalog/import", 200, json={"models": [m]})
        rt = await _rt(c, "L4", ["noobai-xl-vpred-1.0"])
        rid = rt["id"]
        assert rt["comfy_url"] == f"https://studio.example.com/comfyui/{rid}/" and len(drv.bootstrap_calls) == 1  # noqa: E501
        assert drv.bootstrap_calls[0]["comfy_manifest"]["hf_repos"] == [{"repo_id": "Laxhar/noobai-XL-Vpred-1.0", "kind": "image"}]  # noqa: E501
        await _req(c, "DELETE", f"/api/admin/runtimes/{rid}/record", 409)
        assert (await _req(c, "POST", f"/api/admin/runtimes/{rid}/stop", 200))["comfy_url"] is None  # noqa: E501
        assert (await _req(c, "DELETE", f"/api/admin/runtimes/{rid}/record", 200))["deleted"] is True  # noqa: E501
        assert (await _req(c, "GET", "/api/admin/runtimes", 200))["items"] == []
        rid2 = (await _rt(c, "L4", ["flux2-klein-4b"]))["id"]
        await _req(c, "POST", f"/api/admin/runtimes/{rid2}/stop", 200)
        pr = await _req(c, "POST", "/api/admin/runtimes/prune", 200)
        assert (pr["deleted_count"], pr["deleted_runtime_ids"]) == (1, [rid2])

@pytest.mark.asyncio
async def test_real_driver_provision_omits_high_mem_on_single_shape_gpus_and_retries_fallback(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    drv = _real_drv(isolated_data_dir)
    new_argvs: list[list[str]] = []
    nvidia_map = {"G4": "NVIDIA RTX PRO 6000 Blackwell, 97887 MiB\n", "H100": "NVIDIA H100 80GB HBM3, 81559 MiB\n", "L4": "NVIDIA L4, 23034 MiB\n", "T4": "Tesla T4, 15360 MiB\n", "A100": "NVIDIA A100-SXM4-40GB, 40960 MiB\n"}  # noqa: E501
    cur_gpu, reject_a100 = ["G4"], [True]
    async def fake_exec(argv: list[str], *, timeout_sec: float = 300.0) -> tuple[int, str, str]:
        del timeout_sec
        if "new" in argv:
            new_argvs.append(list(argv))
            if cur_gpu[0] == "A100" and "--high-mem" in argv and reject_a100[0]:
                reject_a100[0] = False
                return (1, "", "[colab] Backend rejected accelerator 'A100'.")
            return (0, "Created runtime m-s-test123456\n", "")
        return (0, nvidia_map[cur_gpu[0]], "") if "nvidia-smi" in argv else (0, "", "")
    monkeypatch.setattr(drv, "_ensure_ssh_key", lambda: asyncio.sleep(0))
    monkeypatch.setattr(drv, "_run_exec", fake_exec)
    for gpu in ("G4", "H100", "L4"):
        cur_gpu[0] = gpu
        new_argvs.clear()
        s = f"rt_{gpu.lower()}_t"
        h = await drv.provision(runtime_id=s, session_name=s, gpu_type=gpu, high_mem=True)  # type: ignore[arg-type]
        assert h.gpu_type == gpu and len(new_argvs) == 1 and "--high-mem" not in new_argvs[0]
    for gpu, exp_hm, exp_n in (("T4", True, 1), ("A100", False, 2)):
        cur_gpu[0] = gpu
        new_argvs.clear()
        s = f"rt_{gpu.lower()}_hm"
        h = await drv.provision(runtime_id=s, session_name=s, gpu_type=gpu, high_mem=True)  # type: ignore[arg-type]
        assert (h.gpu_type, h.high_mem, len(new_argvs)) == (gpu, exp_hm, exp_n) and "--high-mem" in new_argvs[0]  # noqa: E501
        if exp_n == 2:
            assert "--high-mem" not in new_argvs[1]

def test_summarize_colab_cli_error_handles_rich_503_and_other_failures() -> None:
    box = "╭──── Traceback (most recent call last) ────╮\n│ stack │\n╰───────────────────────────────────────────╯\n"  # noqa: E501
    r503 = box + "ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?accelerator=G4: Service Unavailable"  # noqa: E501
    m503 = rd.summarize_colab_cli_error(r503, rc=1, requested_gpu="G4")
    assert "HTTP 503" in m503 and "G4" in m503 and "╭" not in m503
    assert "上限" in rd.summarize_colab_cli_error("TooManyAssignmentsError: too many assignments", rc=1, requested_gpu="L4")  # noqa: E501
    assert rd.summarize_colab_cli_error(box + "RuntimeError: custom upstream glitch", rc=1, requested_gpu="T4") == "colab new failed (rc=1): RuntimeError: custom upstream glitch"  # noqa: E501

@pytest.mark.asyncio
async def test_live_burn_rate_priority_and_auto_calibration(isolated_data_dir: Path) -> None:
    from app.catalog.registry import get_effective_gpu_profile, save_gpu_rate_override
    async with _drv_app(isolated_data_dir) as (app, drv):
        mgr: RuntimeManager = app.state.runtime_manager
        db = app.state.db
        rt = await _launch(mgr, gpu="A100")
        assert rt.cu_per_hour == pytest.approx(6.77)
        async def _fake_usage() -> cd.RemoteUsageInfo:
            return cd.RemoteUsageInfo(balance_cu=2500.0, active_burn_rate_cu_hr=5.37, active_assignments=1)  # noqa: E501
        drv.get_usage = _fake_usage  # type: ignore[method-assign]
        assert (await mgr.get_quota_usage()).active_burn_rate_cu_hr == pytest.approx(5.37)
        assert await mgr._try_calibrate_live_gpu_rate(rt.id, "A100", expected_generation=rt.generation, force=True) == pytest.approx(5.37)  # noqa: E501
        upd = await mgr.get_runtime(rt.id)
        assert upd is not None and upd.cu_per_hour == pytest.approx(5.37)
        prof = await get_effective_gpu_profile(db, "A100")
        assert prof.cu_per_hour == pytest.approx(5.37) and prof.cu_rate_source == "calibrated" and prof.default_cu_per_hour == pytest.approx(6.77)  # noqa: E501
        await save_gpu_rate_override(db, "A100", 7.25, source="custom")
        await mgr._try_calibrate_live_gpu_rate(rt.id, "A100", expected_generation=rt.generation, force=True)  # noqa: E501
        prof_c = await get_effective_gpu_profile(db, "A100")
        assert prof_c.cu_per_hour == pytest.approx(7.25) and prof_c.cu_rate_source == "custom"


@pytest.mark.asyncio
async def test_three_engine_cohost_ports_ssh_tunnel_and_bootstrap_llm_port(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    # a) 3-engine co-host on G4 allocates 3 distinct non-null ports within port_pool range
    async with _drv_app(isolated_data_dir) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(mgr, gpu="G4", m=["flux2-klein-4b", "kokoro-82m", "qwen3-8b-instruct"], instance_mode="multi")  # noqa: E501
        assert rt.status == "ready"
        ports = (rt.comfy_local_port, rt.tts_local_port, rt.llm_local_port)
        assert all(p is not None for p in ports)
        assert len(set(ports)) == 3
        p_start, p_end = app.state.settings.tunnel_port_start, app.state.settings.tunnel_port_end
        assert all(p_start <= cast(int, p) <= p_end for p in ports)

    # b) RealColabDriver.build_ssh_tunnel_argv with all 3 ports and with llm_local_port alone
    drv = _real_drv(isolated_data_dir)
    tun3 = drv.build_ssh_tunnel_argv(session_name="rt_three_01", comfy_local_port=39200, tts_local_port=39201, llm_local_port=39202)  # noqa: E501
    assert tun3.count("-L") == 3
    for fwd in ("127.0.0.1:39200:127.0.0.1:8188", "127.0.0.1:39201:127.0.0.1:8190", "127.0.0.1:39202:127.0.0.1:8191"):  # noqa: E501
        assert fwd in tun3
    tun_llm = drv.build_ssh_tunnel_argv(session_name="rt_llm_only", comfy_local_port=None, tts_local_port=None, llm_local_port=39205)  # noqa: E501
    assert tun_llm.count("-L") == 1 and "127.0.0.1:39205:127.0.0.1:8191" in tun_llm

    # c) RealColabDriver.bootstrap uploads llm_worker.py + --llm-port 8191 iff "llm" in engines; #1002 omits --high-mem on G4  # noqa: E501
    recorded: list[list[str]] = []
    async def fake_exec(argv: list[str], *, timeout_sec: float | None = None) -> tuple[int, str, str]:  # noqa: E501
        del timeout_sec
        recorded.append(list(argv))
        if "new" in argv:
            return (0, "Created runtime m-s-g4test123\n", "")
        if "nvidia-smi" in argv:
            return (0, "NVIDIA RTX PRO 6000 Blackwell, 97887 MiB\n", "")
        return (0, "", "")
    monkeypatch.setattr(drv, "_ensure_ssh_key", lambda: asyncio.sleep(0))
    monkeypatch.setattr(drv, "_run_exec", fake_exec)
    handle = await drv.provision(runtime_id="rt_g4_cohost", session_name="rt_g4_cohost", gpu_type="G4", high_mem=True)  # noqa: E501
    new_cmd = next(a for a in recorded if "new" in a)
    assert "--high-mem" not in new_cmd

    recorded.clear()
    await drv.bootstrap(handle, models=["flux2-klein-4b", "kokoro-82m", "qwen3-8b-instruct"], engines={"comfyui", "tts", "llm"})  # noqa: E501
    uploads = [a for a in recorded if "upload" in a]
    assert any(a[-1] == "/content/llm_worker.py" for a in uploads)
    ssh_cmd = next(a for a in recorded if "ssh" in a)
    llm_idx = ssh_cmd.index("--llm-port")
    assert ssh_cmd[llm_idx + 1] == "8191"

    recorded.clear()
    await drv.bootstrap(handle, models=["flux2-klein-4b"], engines={"comfyui"})
    uploads_no_llm = [a for a in recorded if "upload" in a]
    assert not any(a[-1] == "/content/llm_worker.py" for a in uploads_no_llm)
    ssh_cmd_no_llm = next(a for a in recorded if "ssh" in a)
    assert "--llm-port" not in ssh_cmd_no_llm


def test_bootstrap_gpu_patch_openai_chat_seed_idempotent(tmp_path: Path) -> None:
    mod = _load_mod("bootstrap_gpu_patch_test", "bootstrap_gpu.py")
    assert mod.patch_comfy_custom_nodes(str(tmp_path)) is False

    target = tmp_path / "custom_nodes" / "ComfyUI-OpenAI-API" / "openai_chat_completion.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    src = (
        "class OpenAIChatCompletion:\n"
        "    @classmethod\n"
        "    def INPUT_TYPES(cls):\n"
        "        return {\n"
        '            "required": {\n'
        '                "text_prompt": ("STRING", {"multiline": True, "forceInput": True}),\n'
        '                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),\n'
        "            }\n"
        "        }\n"
    )
    target.write_text(src, encoding="utf-8", newline="\n")

    assert mod.patch_comfy_custom_nodes(str(tmp_path), dry_run=True) is False
    assert target.read_text(encoding="utf-8") == src

    assert mod.patch_comfy_custom_nodes(str(tmp_path)) is True
    patched = target.read_text(encoding="utf-8")
    assert '"control_after_generate": True' in patched
    compile(patched, str(target), "exec")

    assert mod.patch_comfy_custom_nodes(str(tmp_path)) is False
    assert target.read_text(encoding="utf-8") == patched


@pytest.mark.asyncio
async def test_llm_manifest_cuda_bootstrap_and_worker_contract(
    isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fastapi.testclient import TestClient

    from app.catalog.registry import get_catalog

    # a) RuntimeManager passes LLM model specs inside comfy_manifest for LLM runtimes
    async with _drv_app(isolated_data_dir) as (app, drv):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(mgr, gpu="L4", m=["qwen3-32b-gguf"], instance_mode="single")
        assert rt.status == "ready"
        mf = drv.bootstrap_calls[0]["comfy_manifest"]
        assert isinstance(mf, dict) and mf["models"] == [{
            "id": "qwen3-32b-gguf",
            "engine": "llm",
            "hf_repo": "Qwen/Qwen3-32B-GGUF",
            "format": "gguf",
        }]

    # b) RealColabDriver.bootstrap uploads manifest & passes --comfy-manifest for engines={"llm"}
    drv_real = _real_drv(isolated_data_dir)
    recorded: list[list[str]] = []

    async def fake_exec(argv: list[str], *, timeout_sec: float | None = None) -> tuple[int, str, str]:  # noqa: E501
        del timeout_sec
        recorded.append(list(argv))
        return (0, "", "")

    monkeypatch.setattr(drv_real, "_ensure_ssh_key", lambda: asyncio.sleep(0))
    monkeypatch.setattr(drv_real, "_run_exec", fake_exec)
    handle = cd.RuntimeHandle(
        endpoint_id="m-s-llmtest01", gpu_type="L4", requested_gpu_type="L4",
        high_mem=False, vram_total_gb=22.5, session_name="rt_llm_mf",
    )
    await drv_real.bootstrap(
        handle,
        models=["qwen3-32b-gguf"],
        engines={"llm"},
        comfy_manifest={"models": [{"id": "qwen3-32b-gguf", "engine": "llm", "format": "gguf"}]},
    )
    uploads = [a for a in recorded if "upload" in a]
    assert any(a[-1] == "/content/comfy_manifest.json" for a in uploads)
    ssh_cmd = next(a for a in recorded if "ssh" in a)
    assert "--comfy-manifest" in ssh_cmd

    # c) bootstrap_gpu uses uv-safe CUDA wheel flags (cu130 on CUDA 13, cu124 on CUDA 12) & passes --manifest  # noqa: E501
    boot = _load_mod("bootstrap_gpu_llm_test", "bootstrap_gpu.py")
    monkeypatch.setattr(boot, "_detect_cuda_major", lambda: 13)
    monkeypatch.setattr(boot.shutil, "which", lambda name: "/usr/local/bin/uv" if name == "uv" else None)  # noqa: E501
    boot.setup_llm_worker_deps(["qwen3-32b-gguf"], dry_run=True)
    out_uv = capsys.readouterr().out
    assert "--prefer-binary" not in out_uv
    assert "--only-binary llama-cpp-python" in out_uv
    assert "--index-strategy unsafe-best-match" in out_uv
    assert boot.LLAMA_CPP_CU130_INDEX in out_uv

    monkeypatch.setattr(boot, "_detect_cuda_major", lambda: 12)
    monkeypatch.setattr(boot.shutil, "which", lambda _name: None)
    boot.setup_llm_worker_deps(["qwen3-32b-gguf"], dry_run=True)
    out_pip = capsys.readouterr().out
    assert "--prefer-binary" in out_pip and "--only-binary llama-cpp-python" in out_pip
    assert boot.LLAMA_CPP_CU124_INDEX in out_pip

    cmd = boot.build_llm_worker_command("/content/llm_worker.py", 8191, "/content/comfy_manifest.json")  # noqa: E501
    assert cmd[-2:] == ["--manifest", "/content/comfy_manifest.json"]

    # d) llm_worker BUILTIN_LLM_REPOS matches catalog_data.json & GGUF selector skips mmproj
    worker = _load_mod("llm_worker_contract_test", "llm_worker.py")
    cat_llms = {m.id: m for m in get_catalog().models if m.engine == "llm"}
    assert set(worker.BUILTIN_LLM_REPOS) == set(cat_llms)
    for mid, spec in cat_llms.items():
        assert worker.BUILTIN_LLM_REPOS[mid] == spec.hf_repo
        if mid.endswith("-gguf"):
            assert "gguf" in (spec.hf_repo or "").lower()

    class _FakeHfApi:
        def __init__(self, files: list[str]) -> None:
            self._files = files

        def list_repo_files(self, *, repo_id: str) -> list[str]:
            del repo_id
            return list(self._files)

    fake_hub = type(sys)("huggingface_hub")
    fake_hub.HfApi = lambda: _FakeHfApi(["mmproj-model-f16-27B.gguf", "gemma-3-27b-it-q4_0.gguf"])  # type: ignore[attr-defined]  # noqa: E501
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert worker._select_gguf_file("google/gemma-3-27b-it-qat-q4_0-gguf", None) == "gemma-3-27b-it-q4_0.gguf"  # noqa: E501

    fake_hub.HfApi = lambda: _FakeHfApi(["model.safetensors"])  # type: ignore[attr-defined]
    with pytest.raises(worker.HTTPException) as exc_info:
        worker._load_or_get_model("deepseek-r1-distill-32b-gguf")
    assert exc_info.value.status_code == 503

    # e) Tool call parsing & message preservation & GGUF parameter passthrough
    msgs = worker._text_only_messages([
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": '{"temp":20}'},
    ])
    assert msgs[0]["tool_calls"] == [{"id": "c1"}] and msgs[1]["tool_call_id"] == "c1"

    content, calls = worker._parse_tool_calls_from_text(
        'Checking now.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',  # noqa: E501
        [{"type": "function", "function": {"name": "get_weather"}}],
    )
    assert content == "Checking now." and calls is not None
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"}

    seen_kwargs: list[dict[str, Any]] = []

    class _FakeLlama:
        def create_chat_completion(self, **kw: Any) -> Any:
            seen_kwargs.append(kw)
            if kw.get("stream"):
                return iter([
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1"}]}, "finish_reason": None}]},  # noqa: E501
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ])
            return {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],  # noqa: E501
            }

    worker._cache_put("qwen3-32b-gguf", {"backend": "gguf", "model": _FakeLlama(), "repo_id": "Qwen/Qwen3-32B-GGUF"})  # noqa: E501
    tc = TestClient(worker.create_app())
    r_models = tc.get("/v1/models")
    assert r_models.status_code == 200 and "qwen3-32b-gguf" in [x["id"] for x in r_models.json()["data"]]  # noqa: E501

    tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
    r_sync = tc.post("/v1/chat/completions", json={
        "model": "qwen3-32b-gguf",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "tool_choice": "auto",
        "response_format": {"type": "json_object"},
        "stop": ["END"],
        "seed": 42,
    })
    assert r_sync.status_code == 200
    assert seen_kwargs[0]["tools"] == tools and seen_kwargs[0]["seed"] == 42
    assert seen_kwargs[0]["stop"] == ["END"] and seen_kwargs[0]["response_format"] == {"type": "json_object"}  # noqa: E501

    r_stream = tc.post("/v1/chat/completions", json={
        "model": "qwen3-32b-gguf",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "stream": True,
    })
    assert r_stream.status_code == 200 and '"tool_calls"' in r_stream.text
    worker._MODEL_CACHE.clear()


def test_classify_colab_cli_error_and_real_driver_env(isolated_data_dir: Path) -> None:
    drv = _real_drv(isolated_data_dir)
    env = drv.build_env()
    assert env["COLAB_CLI_ASSIGN_RETRIES"] == "0" and env["COLAB_CLI_RETRY_BACKOFF"] == "0"
    for msg in ("Service Unavailable 503", "HTTP 502 Bad Gateway", "Gateway Timeout 504", "TooManyAssignmentsError", "429 Too Many Requests", "Read timed out"):  # noqa: E501
        assert rd.classify_colab_cli_error(msg, rc=1, requested_gpu="A100")[2] is True
    for msg in ("Backend rejected accelerator 'G4'", "invalid_grant", "401 Unauthorized", "RuntimeError: unknown"):  # noqa: E501
        assert rd.classify_colab_cli_error(msg, rc=1, requested_gpu="G4")[2] is False


@pytest.mark.asyncio
async def test_provision_fixed_count_retry_exhaustion_and_fail_fast(isolated_data_dir: Path) -> None:  # noqa: E501
    from app.events import EventBus
    settings = ct.make_settings(isolated_data_dir)
    db = Database(settings.db_path)
    await db.initialize()
    try:
        eb = EventBus(db)
        drv_ok = MockColabDriver(inject_provision_errors=[
            cd.DriverError("provision_upstream_unavailable", "HTTP 503", retryable=True),
            cd.DriverError("provision_network_timeout", "Read timed out", retryable=True),
        ])
        mgr_ok = RuntimeManager(db=db, settings=settings, event_bus=eb, driver=drv_ok, inline_lifecycle=True, provision_retry_sleep_scale=0.0)  # noqa: E501
        rt = await _launch(mgr_ok, provision_retry_mode="fixed_count", provision_max_retries=3, provision_retry_interval_sec=10)  # noqa: E501
        assert rt.status == "ready" and drv_ok.provision_attempts == 3
        assert (rt.provision_attempt, rt.provision_next_retry_at, rt.provision_last_error) == (0, None, None)  # noqa: E501
        async with db.connection() as conn:
            cur = await conn.execute("SELECT COUNT(*) FROM events WHERE runtime_id = ? AND event_type = 'runtime.provision_retrying'", (rt.id,))  # noqa: E501
            row = await cur.fetchone()
            await cur.close()
        assert row is not None and int(row[0]) == 2

        drv_ex = MockColabDriver(inject_provision_errors=[
            cd.DriverError("provision_upstream_unavailable", "HTTP 503", retryable=True) for _ in range(3)  # noqa: E501
        ])
        mgr_ex = RuntimeManager(db=db, settings=settings, event_bus=eb, driver=drv_ex, inline_lifecycle=True, provision_retry_sleep_scale=0.0)  # noqa: E501
        with pytest.raises(AppError):
            await _launch(mgr_ex, provision_retry_mode="fixed_count", provision_max_retries=2, provision_retry_interval_sec=10)  # noqa: E501
        assert drv_ex.provision_attempts == 3
        failed = next(r for r in await mgr_ex.list_runtimes() if r.id != rt.id)
        assert failed.status == "error" and "已自动重试 2 次" in (failed.error_message or "") and failed.comfy_local_port is None  # noqa: E501

        drv_ff = MockColabDriver(inject_provision_errors=[
            cd.DriverError("provision_auth_failed", "invalid_grant", retryable=False) for _ in range(3)  # noqa: E501
        ])
        mgr_ff = RuntimeManager(db=db, settings=settings, event_bus=eb, driver=drv_ff, inline_lifecycle=True, provision_retry_sleep_scale=0.0)  # noqa: E501
        with pytest.raises(AppError):
            await _launch(mgr_ff, provision_retry_mode="fixed_count", provision_max_retries=5, provision_retry_interval_sec=10)  # noqa: E501
        assert drv_ff.provision_attempts == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_provision_until_success_cancel_and_reaper_safety(isolated_data_dir: Path) -> None:
    from app.events import EventBus
    clk = ct.VirtualClock()
    settings = ct.make_settings(isolated_data_dir, hard_session_ceiling_sec=900, default_idle_timeout_sec=300)  # noqa: E501
    db = Database(settings.db_path)
    await db.initialize()
    try:
        eb = EventBus(db)
        drv = MockColabDriver(inject_provision_errors=[
            cd.DriverError("provision_upstream_unavailable", "HTTP 503", retryable=True) for _ in range(5)  # noqa: E501
        ])
        mgr = RuntimeManager(db=db, settings=settings, event_bus=eb, driver=drv, clock=clk, inline_lifecycle=False, provision_retry_sleep_scale=0.005)  # noqa: E501
        rt = await _launch(mgr, idle_timeout_sec=300, provision_retry_mode="until_success", provision_max_retries=1, provision_retry_interval_sec=10)  # noqa: E501
        clk.advance(2000)
        assert await mgr.reap_expired_runtimes() == []
        t = mgr._lifecycle_tasks.get(rt.id)
        if t is not None:
            await asyncio.wait_for(t, timeout=3.0)
        ready_rt = await mgr.get_runtime(rt.id)
        assert ready_rt is not None and ready_rt.status == "ready" and drv.provision_attempts == 6
        assert await mgr.reap_expired_runtimes() == []
        await mgr.shutdown()

        drv_cancel = MockColabDriver(inject_provision_error=cd.DriverError("provision_upstream_unavailable", "503", retryable=True))  # noqa: E501
        mgr2 = RuntimeManager(db=db, settings=settings, event_bus=eb, driver=drv_cancel, clock=clk, inline_lifecycle=False, provision_retry_sleep_scale=0.01)  # noqa: E501
        rt2 = await _launch(mgr2, provision_retry_mode="until_success", provision_retry_interval_sec=10)  # noqa: E501
        for _ in range(40):
            cur = await mgr2.get_runtime(rt2.id)
            if cur is not None and cur.provision_attempt >= 1:
                break
            await asyncio.sleep(0.01)
        stopped = await mgr2.stop_runtime(rt2.id)
        assert stopped.status == "stopped" and stopped.comfy_local_port is None and stopped.provision_attempt == 0  # noqa: E501
        assert rt2.id not in mgr2._lifecycle_tasks
        await mgr2.shutdown()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_admin_settings_provision_retry_defaults_inherited_by_launch(isolated_data_dir: Path) -> None:  # noqa: E501
    async with _adm(isolated_data_dir) as (c, _, _):
        s0 = await _req(c, "GET", "/api/admin/settings", 200)
        assert (s0["default_provision_retry_mode"], s0["default_provision_max_retries"], s0["default_provision_retry_interval_sec"]) == ("fixed_count", 10, 15)  # noqa: E501
        hdr = {"Origin": "http://testserver"}
        s1 = await _req(c, "PATCH", "/api/admin/settings", 200, json={"default_provision_retry_mode": "until_success", "default_provision_max_retries": 25, "default_provision_retry_interval_sec": 12}, headers=hdr)  # noqa: E501
        assert (s1["default_provision_retry_mode"], s1["default_provision_max_retries"], s1["default_provision_retry_interval_sec"]) == ("until_success", 25, 12)  # noqa: E501
        me = await _req(c, "GET", "/api/auth/me", 200)
        assert me["settings"]["default_provision_retry_mode"] == "until_success"
        rt = await _rt(c, "L4", ["flux2-klein-4b"])
        assert (rt["provision_retry_mode"], rt["provision_max_retries"], rt["provision_retry_interval_sec"]) == ("until_success", 25, 12)  # noqa: E501


def test_cli_shim_suppresses_origin_header_only_for_colab_ssh(isolated_data_dir: Path) -> None:
    drv = _real_drv(isolated_data_dir)
    captured: list[bytes] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    stop_flag = threading.Event()

    def _serve() -> None:
        srv.settimeout(0.5)
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                captured.append(buf)
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        probe_script = (
            "import sys, websocket\n"
            "ws = websocket.WebSocket()\n"
            "try:\n"
            "    ws.connect(sys.argv[1])\n"
            "except Exception:\n"
            "    pass\n"
        )
        base_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(isolated_data_dir)}
        shim_env = {**drv.build_env(), "HOME": str(isolated_data_dir)}
        for run_env, path_q in (
            (base_env, "/colab/ssh?token=t"),
            (shim_env, "/colab/ssh?token=t"),
            (shim_env, "/api/kernels/k1/channels"),
        ):
            subprocess.run(
                [sys.executable, "-c", probe_script, f"ws://127.0.0.1:{port}{path_q}"],
                env=run_env,
                check=True,
                timeout=10,
            )
    finally:
        stop_flag.set()
        srv.close()
        th.join(timeout=2.0)

    assert len(captured) == 3
    hdrs = [raw.decode("latin1").lower() for raw in captured]
    assert "\r\norigin:" in hdrs[0]
    assert "\r\norigin:" not in hdrs[1]
    assert "\r\norigin:" in hdrs[2]


@pytest.mark.asyncio
async def test_real_driver_provision_falls_back_to_kernel_on_ssh_403_and_enforces_tier_check(
    isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drv = _real_drv(isolated_data_dir, "id_ed25519_colab")
    (isolated_data_dir / "id_ed25519_colab").write_text("priv", encoding="utf-8")
    (isolated_data_dir / "id_ed25519_colab.pub").write_text("pub", encoding="utf-8")
    stop_calls: list[tuple[str, str | None]] = []
    unassign_calls: list[str] = []
    kernel_output_holder: dict[str, list[cd.KernelCellOutput]] = {
        "outputs": [
            cd.KernelCellOutput(
                output_type="stream",
                stream="stdout",
                text="NVIDIA A100-SXM4-40GB, 40960 MiB\n",
            )
        ]
    }

    async def fake_exec(
        argv: list[str], *, timeout_sec: float | None = None
    ) -> tuple[int, str, str]:
        _ = timeout_sec
        if "new" in argv:
            return (0, "Assigned gpu-a100-s-fb1", "")
        if "ssh" in argv:
            return (255, "", "[colab] Forbidden (HTTP 403): access refused")
        return (0, "", "")

    async def fake_kernel_cell(
        handle: cd.RuntimeHandle, code: str, **kw: Any
    ) -> list[cd.KernelCellOutput]:
        _ = handle, code, kw
        return list(kernel_output_holder["outputs"])

    async def fake_stop(*, endpoint_id: str, session_name: str | None = None) -> None:
        stop_calls.append((endpoint_id, session_name))

    async def fake_unassign(endpoint_id: str) -> bool:
        unassign_calls.append(endpoint_id)
        return True

    monkeypatch.setattr(drv, "_run_exec", fake_exec)
    monkeypatch.setattr(drv, "execute_kernel_cell", fake_kernel_cell)
    monkeypatch.setattr(drv, "stop", fake_stop)
    monkeypatch.setattr(drv, "unassign_endpoint", fake_unassign)

    handle = await drv.provision(runtime_id="rt_fb1", session_name="rt_fb1", gpu_type="A100")
    assert handle.gpu_type == "A100" and handle.ssh_available is False
    assert handle.vram_total_gb == 40.0
    assert stop_calls == [] and unassign_calls == []

    kernel_output_holder["outputs"] = [
        cd.KernelCellOutput(output_type="stream", stream="stdout", text="Tesla T4, 15360 MiB\n")
    ]
    with pytest.raises(cd.GpuMismatchError):
        await drv.provision(
            runtime_id="rt_fb2", session_name="rt_fb2", gpu_type="A100", allow_fallback=False
        )
    assert stop_calls == [("gpu-a100-s-fb1", "rt_fb2")] and unassign_calls == ["gpu-a100-s-fb1"]

    stop_calls.clear()
    unassign_calls.clear()
    kernel_output_holder["outputs"] = [
        cd.KernelCellOutput(output_type="error", ename="RuntimeError", evalue="kernel down")
    ]
    with pytest.raises(cd.DriverError, match="gpu_verification_failed|nvidia-smi"):
        await drv.provision(runtime_id="rt_fb3", session_name="rt_fb3", gpu_type="A100")
    assert stop_calls == [("gpu-a100-s-fb1", "rt_fb3")] and unassign_calls == ["gpu-a100-s-fb1"]


@pytest.mark.asyncio
async def test_manager_launch_preserves_runtime_when_provision_degrades_to_kernel_only(
    isolated_data_dir: Path,
) -> None:
    class _KernelOnlyMockDriver(MockColabDriver):
        async def provision(self, **kw: Any) -> cd.RuntimeHandle:
            h = await super().provision(**kw)
            h.ssh_available = False
            return h

    drv = _KernelOnlyMockDriver()
    async with _adm(isolated_data_dir, driver=drv) as (c, _, _):
        rt_nb = await _req(
            c,
            "POST",
            "/api/admin/runtimes",
            201,
            json={"gpu_type": "A100", "models": [], "launch_mode": "notebook"},
        )
        rt_std = await _rt(c, "L4", ["flux2-klein-4b"])

        for rt in (rt_nb, rt_std):
            assert rt["status"] == "ready"
            assert rt["ssh_available"] is False
            assert rt["comfy_local_port"] is None
            assert rt["comfy_url"] is None

        assert drv.stopped_endpoints == []
        assert drv.unassigned_endpoints == []
        assert drv.active_tunnels == {}
        assert drv.bootstrap_calls == []
        assert len(drv.staged_files) == 2

        nb_state = await _req(c, "GET", f"/api/admin/runtimes/{rt_std['id']}/notebook", 200)
        assert len(nb_state["cells"]) >= 4

        conn = sqlite3.connect(isolated_data_dir / "studio.db")
        try:
            row = conn.execute(
                "SELECT event_type FROM events "
                "WHERE runtime_id = ? AND event_type = 'runtime.ssh_degraded'",
                (rt_std["id"],),
            ).fetchone()
            assert row is not None and row[0] == "runtime.ssh_degraded"
        finally:
            conn.close()


@pytest.mark.asyncio
async def test_real_driver_run_exec_kills_child_process_group_on_timeout(
    isolated_data_dir: Path, tmp_path: Path
) -> None:
    """Timeout in _run_exec must kill grandchildren holding stdout open without pipe deadlock."""
    drv = _real_drv(isolated_data_dir)
    pid_file = tmp_path / "grandchild.pid"
    spawn_script = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "time.sleep(30)"
    )
    t0 = asyncio.get_running_loop().time()
    with pytest.raises(cd.DriverError) as exc_info:
        await drv._run_exec([sys.executable, "-c", spawn_script], timeout_sec=0.5)
    elapsed = asyncio.get_running_loop().time() - t0
    assert exc_info.value.code == "cli_timeout"
    assert elapsed < 4.0
    if pid_file.is_file():
        gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
        await asyncio.sleep(0.1)
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)


def test_llm_worker_gguf_context_flash_attn_mtp_filter_and_sse_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GGUF loader sets flash_attn/Q8_0 KV, falls back n_ctx on OOM, skips MTP, sets SSE."""
    from fastapi.testclient import TestClient

    worker = _load_mod("llm_worker_ctx_fa_test", "llm_worker.py")

    # 1) _select_gguf_file must exclude mmproj and MTP/mtp-* auxiliary files
    class _FakeHfApi:
        def __init__(self, files: list[str]) -> None:
            self._files = files

        def list_repo_files(self, *, repo_id: str) -> list[str]:
            del repo_id
            return list(self._files)

    fake_hub = type(sys)("huggingface_hub")
    fake_hub.HfApi = lambda: _FakeHfApi([  # type: ignore[attr-defined]
        "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
        "mtp-gemma-4-26B-A4B-it.gguf",
        "mmproj-BF16.gguf",
        "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    ])
    fake_hub.hf_hub_download = lambda **kw: f"/tmp/{kw['filename']}"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert (
        worker._select_gguf_file("unsloth/gemma-4-26B-A4B-it-qat-GGUF", None)
        == "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
    )

    # 2) _load_gguf_model passes flash_attn=True + Q8_0 KV cache and steps down n_ctx on OOM
    init_calls: list[dict[str, Any]] = []
    closed_models: list[str] = []

    class _FakeLlama:
        def __init__(
            self,
            *,
            model_path: str,
            n_gpu_layers: int = -1,
            n_ctx: int = 512,
            n_batch: int = 512,
            flash_attn: bool = False,
            swa_full: bool | None = None,
            type_k: int | None = None,
            type_v: int | None = None,
            verbose: bool = False,
        ) -> None:
            init_calls.append({
                "model_path": model_path,
                "n_gpu_layers": n_gpu_layers,
                "n_ctx": n_ctx,
                "n_batch": n_batch,
                "flash_attn": flash_attn,
                "swa_full": swa_full,
                "type_k": type_k,
                "type_v": type_v,
                "verbose": verbose,
            })
            if n_ctx > 98304:
                raise ValueError("Failed to create llama_context: CUDA OOM")
            self.model_path = model_path

        def close(self) -> None:
            closed_models.append(self.model_path)

        def create_chat_completion(self, **kw: Any) -> Any:
            if kw.get("stream"):
                return iter([
                    {"choices": [{"delta": {"content": "你好"}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ])
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    fake_llama_mod = type(sys)("llama_cpp")
    fake_llama_mod.Llama = _FakeLlama  # type: ignore[attr-defined]
    fake_llama_mod.GGML_TYPE_Q8_0 = 8  # type: ignore[attr-defined]
    fake_llama_mod.GGML_TYPE_F16 = 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_mod)
    monkeypatch.delenv("SKIP_FLASH_ATTN", raising=False)
    monkeypatch.delenv("LLM_FLASH_ATTN", raising=False)
    monkeypatch.delenv("LLM_N_CTX", raising=False)

    worker._register_model_specs([{
        "id": "gemma-4-26b-a4b-it-gguf",
        "hf_repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "format": "gguf",
        "gguf_file": "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        "n_ctx": 131072,
        "flash_attn": True,
        "kv_cache_type": "q8_0",
    }])
    # Pre-populate cache with an old model to verify eviction happens BEFORE new model allocation
    worker._cache_put("old-model", {"backend": "gguf", "model": _FakeLlama(model_path="/tmp/old.gguf", n_ctx=8192)})  # noqa: E501
    init_calls.clear()

    entry = worker._load_or_get_model("gemma-4-26b-a4b-it-gguf")
    assert closed_models == ["/tmp/old.gguf"]
    assert [c["n_ctx"] for c in init_calls] == [131072, 98304]
    assert init_calls[0]["flash_attn"] is True
    assert init_calls[0]["swa_full"] is False
    assert init_calls[0]["type_k"] == 8 and init_calls[0]["type_v"] == 8
    assert entry["n_ctx"] == 98304 and entry["flash_attn"] is True and entry["type_k"] == "q8_0"

    # 3) /health reports model_runtime and streaming response includes anti-buffering headers
    with TestClient(worker.create_app()) as tc:
        h = tc.get("/health").json()
        assert h["model_runtime"]["gemma-4-26b-a4b-it-gguf"]["n_ctx"] == 98304
        assert h["model_runtime"]["gemma-4-26b-a4b-it-gguf"]["flash_attn"] is True
        res = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-26b-a4b-it-gguf",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert res.status_code == 200
        assert res.headers.get("cache-control") == "no-cache"
        assert res.headers.get("x-accel-buffering") == "no"
        assert "data: [DONE]" in res.text

    # 4) Mid-stream disconnect must release _GEN_LOCK and decrement _ACTIVE_REQUESTS
    import asyncio as _asyncio

    class _SlowLlama(_FakeLlama):
        def create_chat_completion(self, **kw: Any) -> Any:
            if kw.get("stream"):
                def _slow_gen() -> Any:
                    for i in range(50):
                        yield {"choices": [{"delta": {"content": f"t{i}"}, "finish_reason": None}]}
                    yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                return _slow_gen()
            return super().create_chat_completion(**kw)

    worker._cache_put("gemma-4-26b-a4b-it-gguf", {"backend": "gguf", "model": _SlowLlama(model_path="/tmp/slow.gguf", n_ctx=8192)})  # noqa: E501
    app_inst = worker.create_app()

    async def _test_abort() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_inst), base_url="http://testserver"
        ) as ac:
            async with ac.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "gemma-4-26b-a4b-it-gguf",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        break
            await _asyncio.sleep(0.35)
            assert not worker._GEN_LOCK.locked()
            assert worker._ACTIVE_REQUESTS == 0
            follow = await ac.post(
                "/v1/chat/completions",
                json={
                    "model": "gemma-4-26b-a4b-it-gguf",
                    "messages": [{"role": "user", "content": "ok"}],
                    "stream": False,
                },
            )
            assert follow.status_code == 200

    _asyncio.run(_test_abort())


@pytest.mark.asyncio
async def test_manifest_forwards_llm_context_and_flash_attn_params(
    isolated_data_dir: Path,
) -> None:
    """_build_comfy_manifest must forward n_ctx, flash_attn, kv_cache_type into manifest.models."""
    async with _adm(isolated_data_dir) as (c, app, _):
        await _req(
            c,
            "POST",
            "/api/admin/catalog/import",
            200,
            json={
                "models": [{
                    "id": "gemma-4-26b-a4b-it-gguf",
                    "display_name": "Gemma 4 26B-A4B IT (GGUF)",
                    "kind": "chat",
                    "engine": "llm",
                    "precision": "GGUF UD-Q4_K_M",
                    "vram_gb": 17.5,
                    "cold_start_eta_sec": 75,
                    "compatible_gpus": ["L4", "A100", "G4", "H100"],
                    "license_name": "apache-2.0",
                    "license_tier": "permissive",
                    "hf_repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
                    "default_params": {
                        "temperature": 0.7,
                        "max_tokens": 2048,
                        "n_ctx": 131072,
                        "flash_attn": True,
                        "kv_cache_type": "q8_0",
                    },
                }]
            },
        )
        manifest = await app.state.runtime_manager._build_comfy_manifest(
            ["gemma-4-26b-a4b-it-gguf"]
        )
        assert manifest is not None
        llm_entry = manifest["models"][0]
        assert llm_entry["hf_repo"] == "unsloth/gemma-4-26B-A4B-it-GGUF"
        assert llm_entry["n_ctx"] == 131072
        assert llm_entry["flash_attn"] is True
        assert llm_entry["kv_cache_type"] == "q8_0"


def test_parse_colab_usage_and_sessions_ignore_cli_update_banner() -> None:
    """Unsolicited `[colab] ... available: 0.8.1` update banners must never hijack balance_cu."""
    banner = (
        "\n[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "[colab] Run 'colab update' to update.\n"
        '[colab] To silence this check, set "enable_update_check": false in '
        "~/.config/colab-cli/settings.json\n\n"
    )
    live_stdout = (
        f"{banner}Current balance: 500.00 compute units\n"
        "Usage rate: 0.00/hr\nActive assignments: 0\n"
    )
    parsed = cd.parse_colab_usage(live_stdout)
    assert parsed.balance_cu == pytest.approx(500.00)
    assert parsed.active_burn_rate_cu_hr == pytest.approx(0.0)
    assert parsed.active_assignments == 0

    no_prefix = (
        "A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "Current balance: 500.00 compute units\nUsage rate: 6.77/hr\n"
    )
    parsed2 = cd.parse_colab_usage(no_prefix)
    assert parsed2.balance_cu == pytest.approx(500.00)
    assert parsed2.active_burn_rate_cu_hr == pytest.approx(6.77)

    zero_bal = cd.parse_colab_usage(f"{banner}Current balance: 0.00 compute units\nUsage rate: 0.00/hr\n")  # noqa: E501
    assert zero_bal.balance_cu == pytest.approx(0.0)

    banner_json = cd.parse_colab_usage(f'{banner}{{"currentBalance": 420.5, "consumptionRateHourly": 1.94, "assignmentsCount": 1}}')  # noqa: E501
    assert banner_json.balance_cu == pytest.approx(420.5)
    assert banner_json.active_burn_rate_cu_hr == pytest.approx(1.94)
    assert banner_json.active_assignments == 1

    sess_json = cd.parse_colab_sessions(
        f'{banner}{{"sessions": [{{"endpoint_id": "gpu-l4-s-abc123", "gpu_type": "L4"}}]}}'
    )
    assert len(sess_json) == 1 and sess_json[0].endpoint_id == "gpu-l4-s-abc123"


def test_parse_colab_whoami_extracts_email_and_handles_missing() -> None:
    out = (
        "Auth provider: adc\n"
        "Email:         alice@example.com\n"
        "Expires in:    59m\n"
        "Scopes:\n  - https://www.googleapis.com/auth/colaboratory\n"
    )
    info = cd.parse_colab_whoami(out)
    assert info.email == "alice@example.com"
    assert info.auth_provider == "adc"
    assert info.authenticated is True
    assert info.detail == "expires_in=59m"

    missing = cd.parse_colab_whoami(
        "Auth provider: adc\nEmail: <unavailable: token has no userinfo.email scope>\n"
    )
    assert missing.email is None and missing.auth_provider == "adc"


@pytest.mark.asyncio
async def test_manual_quota_refresh_endpoint_updates_account_status_and_errors(
    isolated_data_dir: Path,
) -> None:
    drv = MockColabDriver(balance_cu=1500.25, account_email="first@example.com")
    async with _adm(isolated_data_dir, driver=drv) as (c, app, _):
        # Bearer API keys are strictly forbidden on /api/admin/quota/refresh
        key, _, _ = generate_api_key()
        await _req(
            c, "POST", "/api/admin/quota/refresh", 403,
            headers={"Authorization": f"Bearer {key}"},
        )

        # Normal GET /api/admin/quota does 0 DB writes and skips get_account_info on poll
        db_path = app.state.settings.db_path
        b0 = ct.sqlite_data_version(db_path)
        q0 = await _req(c, "GET", "/api/admin/quota", 200)
        assert ct.sqlite_data_version(db_path) == b0
        assert q0["balance_cu"] == pytest.approx(1500.25)
        assert q0["account_status"] == "mock"
        assert drv.account_info_calls == 0

        # Manual refresh queries live usage + whoami, updates email, and publishes quota.updated
        drv.balance_cu = 500.00
        drv.account_email = "second@example.com"
        hdr = {"Origin": "http://testserver"}
        q1 = await _req(c, "POST", "/api/admin/quota/refresh", 200, headers=hdr)
        assert drv.account_info_calls == 1
        assert q1["balance_cu"] == pytest.approx(500.00)
        assert q1["account_email"] == "second@example.com"
        assert q1["account_status"] == "mock"
        assert q1["account_error"] is None
        recent_evts = await app.state.event_bus.replay_since(0)
        assert any(
            ev.event_type == "quota.updated"
            and ev.payload.get("account_email") == "second@example.com"
            for ev in recent_evts
        )

        # Subsequent GET poll reuses cached account_email with 0 DB writes and 0 extra whoami calls
        b1 = ct.sqlite_data_version(db_path)
        q2 = await _req(c, "GET", "/api/admin/quota", 200)
        assert ct.sqlite_data_version(db_path) == b1
        assert q2["account_email"] == "second@example.com"
        assert drv.account_info_calls == 1

        # Auth failure surfaces account_status="auth_error" and clears stale email
        drv.inject_usage_error = cd.DriverError(
            "account_auth_failed", "colab usage failed (rc=1): invalid_grant: Token expired"
        )
        q_err = await _req(c, "POST", "/api/admin/quota/refresh", 200, headers=hdr)
        assert q_err["account_status"] == "auth_error"
        assert q_err["balance_cu"] is None
        assert q_err["account_email"] is None
        assert q_err["account_error"] is not None and "ADC" in q_err["account_error"]

        # Recovery after re-auth restores email and balance immediately on manual refresh
        drv.inject_usage_error = None
        drv.account_email = "recovered@example.com"
        q_ok = await _req(c, "POST", "/api/admin/quota/refresh", 200, headers=hdr)
        assert q_ok["account_status"] == "mock"
        assert q_ok["account_email"] == "recovered@example.com"
        assert q_ok["balance_cu"] == pytest.approx(500.00)
        assert q_ok["account_error"] is None


@pytest.mark.asyncio
async def test_tier1_ssh_429_backoff_tier2_escalation_and_unassign_on_halt(
    isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime, timedelta

    class _StepClock:
        def __init__(self) -> None:
            self.cur = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)

        def now(self) -> datetime:
            return self.cur

        def advance(self, seconds: float) -> None:
            self.cur += timedelta(seconds=seconds)

    clk = _StepClock()
    drv = MockColabDriver(balance_cu=1200.0)
    async with _drv_app(isolated_data_dir, driver=drv, clock=clk, max_concurrent_gpus=5) as (
        app,
        _,
    ):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(
            mgr,
            gpu="L4",
            m=["qwen3-8b-instruct"],
            keep_alive_policy="auto_respawn",
            max_daily_respawns=1,
            min_balance_cu_floor=200.0,
        )
        ep1 = rt.endpoint_id or ""
        drv.drop_tunnel(ep1)

        orig_open = drv.open_tunnel
        fail_429 = True
        open_attempts = 0

        async def _flaky_open(handle: Any, **kw: Any) -> Any:
            nonlocal open_attempts
            if fail_429 and handle.endpoint_id == ep1:
                open_attempts += 1
                raise cd.DriverError(
                    "tunnel_failed",
                    "SSH tunnel exited prematurely (rc=255): [colab] Already-active SSH session "
                    "(HTTP 429): another `colab ssh` is connected to this runtime.",
                )
            return await orig_open(handle, **kw)

        monkeypatch.setattr(drv, "open_tunnel", _flaky_open)

        # Attempt 1 fails with HTTP 429 -> sets 30s cooldown, DB consecutive_failures stays 0
        h1 = await mgr.check_and_heal_runtimes()
        assert h1 == {"reconnected": [], "respawned": [], "halted": [], "stopped": []}
        assert open_attempts == 1
        mid1 = await mgr.get_runtime(rt.id)
        assert mid1 is not None and mid1.status == "ready" and mid1.consecutive_failures == 0

        # Calling again 10s later skips attempt due to 429 cooldown
        clk.advance(10)
        await mgr.check_and_heal_runtimes()
        assert open_attempts == 1

        # Advance past 30s cooldown -> Attempt 2 fails, DB consecutive_failures still 0
        clk.advance(25)
        await mgr.check_and_heal_runtimes()
        assert open_attempts == 2
        mid2 = await mgr.get_runtime(rt.id)
        assert mid2 is not None and mid2.status == "ready" and mid2.consecutive_failures == 0

        # Advance past 45s cooldown -> Attempt 3 exhausts Tier-1 and escalates cleanly to Tier-2
        clk.advance(50)
        h3 = await mgr.check_and_heal_runtimes()
        assert open_attempts == 3
        assert h3["respawned"] == [rt.id] and h3["halted"] == []
        after = await mgr.get_runtime(rt.id)
        assert after is not None and after.status == "ready" and after.respawn_count == 1
        assert after.endpoint_id is not None and after.endpoint_id != ep1
        assert ep1 in drv.unassigned_endpoints

        # Now drop tunnel on the respawned ep2 and force Tier-1 exhaustion again;
        # because max_daily_respawns=1 is reached, Tier-2 MUST halt AND unassign ep2 (no orphan!).
        ep2 = after.endpoint_id
        drv.drop_tunnel(ep2)

        async def _always_fail(handle: Any, **kw: Any) -> Any:
            if handle.endpoint_id == ep2:
                raise cd.DriverError("tunnel_failed", "ssh broken")
            return await orig_open(handle, **kw)

        monkeypatch.setattr(drv, "open_tunnel", _always_fail)
        await mgr.check_and_heal_runtimes()
        await mgr.check_and_heal_runtimes()
        h_halt = await mgr.check_and_heal_runtimes()
        assert h_halt["halted"] == [rt.id]
        assert ep2 in drv.unassigned_endpoints and ep2 not in drv.remote_sessions
        halted = await mgr.get_runtime(rt.id)
        assert halted is not None and halted.status == "error"
        assert "max_daily_respawns_reached" in (halted.error_message or "")


@pytest.mark.asyncio
async def test_tier2_respawn_honors_until_success_and_standalone_comfy_preserves_llm(
    isolated_data_dir: Path,
) -> None:
    drv = MockColabDriver(balance_cu=1200.0)
    async with _drv_app(isolated_data_dir, driver=drv, max_concurrent_gpus=5) as (app, _):
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        mgr._provision_retry_sleep_scale = 0.0
        rt = await _launch(
            mgr,
            gpu="L4",
            m=["qwen3-8b-instruct"],
            keep_alive_policy="auto_respawn",
            max_daily_respawns=3,
            provision_retry_mode="until_success",
            provision_retry_interval_sec=5,
        )
        ep1 = rt.endpoint_id or ""
        drv.kill_remote_session(ep1)
        drv.provision_attempts = 0
        drv.inject_provision_errors = [
            cd.DriverError("provision_failed", "HTTP 503 pool busy", retryable=True),
            cd.DriverError("provision_failed", "HTTP 503 pool busy", retryable=True),
        ]
        heal = await mgr.check_and_heal_runtimes()
        assert heal["respawned"] == [rt.id] and heal["halted"] == []
        assert drv.provision_attempts == 3
        after = await mgr.get_runtime(rt.id)
        assert after is not None and after.status == "ready" and after.respawn_count == 1
        assert after.consecutive_failures == 0

        # Verify standalone_comfy runtime with an attached LLM model keeps llm engine on respawn
        rt_c = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="A100",
                models=[],
                instance_mode="standalone_comfy",
                keep_alive_policy="auto_respawn",
                max_daily_respawns=3,
            )
        )
        async with cast(Database, app.state.db).write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET models_json = ? WHERE id = ?",
                (json.dumps(["qwen3-8b-instruct"]), rt_c.id),
            )
        drv.kill_remote_session(rt_c.endpoint_id or "")
        drv.bootstrap_calls.clear()
        heal_c = await mgr.check_and_heal_runtimes()
        assert heal_c["respawned"] == [rt_c.id]
        after_c = await mgr.get_runtime(rt_c.id)
        assert after_c is not None and after_c.status == "ready"
        assert after_c.comfy_local_port is not None and after_c.llm_local_port is not None
        assert drv.bootstrap_calls[-1]["engines"] == {"comfyui", "llm"}


@pytest.mark.asyncio
async def test_phase2_llama_server_manifest_bootstrap_and_proxy_worker(
    isolated_data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from fastapi.testclient import TestClient

    qwen_custom = {
        "id": "qwen3-35b-a3b-gsq-rco-test",
        "display_name": "Qwen3-35B-A3B GSQ-RCO Test",
        "kind": "chat",
        "engine": "llm",
        "precision": "GSQ-RCO IQ3_S",
        "vram_gb": 16.5,
        "cold_start_eta_sec": 90,
        "compatible_gpus": ["L4", "A100"],
        "license_name": "apache-2.0",
        "license_tier": "permissive",
        "hf_repo": "example-org/Qwen3-35B-A3B-GSQ-RCO-GGUF",
        "default_params": {
            "backend": "llama_server",
            "llama_server_release": "b13069",
            "gguf_file": "Qwen3-35B-A3B-Instruct-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "ple_file": "ngram/Qwen3-35B-A3B-ngram-Q8_0.gguf",
            "mmproj_file": "mmproj-Qwen3-35B-A3B-BF16.gguf",
            "n_ctx": 65536,
            "flash_attn": True,
            "kv_cache_type": "q8_0",
            "tensor_overrides": ["per_layer_token_embd=CPU"],
            "reasoning_off": True,
            "extra_args": ["--n-predict", "-1", "--lazy-mode", "on"],
        },
    }
    async with _adm(isolated_data_dir) as (c, app, drv):
        await _req(c, "POST", "/api/admin/catalog/import", 200, json={"models": [qwen_custom]})
        mgr = cast(RuntimeManager, app.state.runtime_manager)
        rt = await _launch(mgr, gpu="L4", m=["qwen3-35b-a3b-gsq-rco-test"], instance_mode="single")
        assert rt.status == "ready"
        mf = drv.bootstrap_calls[-1]["comfy_manifest"]
        assert isinstance(mf, dict) and len(mf["models"]) == 1
        m0 = mf["models"][0]
        assert m0["backend"] == "llama_server"
        assert m0["ple_file"] == "ngram/Qwen3-35B-A3B-ngram-Q8_0.gguf"
        assert m0["mmproj_file"] == "mmproj-Qwen3-35B-A3B-BF16.gguf"
        assert m0["tensor_overrides"] == ["per_layer_token_embd=CPU"]
        assert m0["reasoning_off"] is True
        assert m0["extra_args"] == ["--n-predict", "-1", "--lazy-mode", "on"]

    # Verify bootstrap_gpu dry-run selects llama-server & skips llama-cpp-python
    mf_path = tmp_path / "manifest.json"
    mf_path.write_text(json.dumps({"models": [m0]}), encoding="utf-8")
    b_mod = _load_mod("bootstrap_gpu_p2_mod", "bootstrap_gpu.py")
    capsys.readouterr()
    rc = b_mod.main([
        "--stage", "llm", "--models", "qwen3-35b-a3b-gsq-rco-test",
        "--comfy-manifest", str(mf_path), "--dry-run",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "llama-server (b13069)" in out
    assert "llama-cpp-python" not in out

    # Verify llm_worker command builder & split-shard symlink staging
    w_mod = _load_mod("llm_worker_p2_mod", "llm_worker.py")
    cmd = w_mod._build_llama_server_command(
        server_bin=Path("/usr/local/bin/llama-server"),
        model_path=Path("/content/s1-00001-of-00002.gguf"),
        model_id="qwen3-35b-a3b-gsq-rco-test",
        internal_port=8291,
        cfg=w_mod._resolve_gguf_runtime_config(m0),
        spec=m0,
        mmproj_path=Path("/content/mmproj.gguf"),
    )
    assert "--mmproj" in cmd and "/content/mmproj.gguf" in cmd
    assert "-ot" in cmd and "per_layer_token_embd=CPU" in cmd
    assert "--reasoning" in cmd and "off" in cmd and "--lazy-mode" in cmd

    # Verify split-shard symlink creation
    s1 = tmp_path / "Qwen3-35B-A3B-Instruct-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    ple = tmp_path / "Qwen3-35B-A3B-ngram-Q8_0.gguf"
    mm = tmp_path / "mmproj-Qwen3-35B-A3B-BF16.gguf"
    for f in (s1, ple, mm):
        f.write_bytes(b"x" * 1_100_000)
    gguf_cache = tmp_path / "cache" / "gguf"
    gguf_cache.mkdir(parents=True)
    for f in (s1, ple, mm):
        (gguf_cache / f.name).symlink_to(f)
    staged_m, ple_cli, staged_mm = w_mod._prepare_llama_server_files(
        "qwen4-test",
        m0["hf_repo"],
        m0["gguf_file"],
        str(tmp_path / "cache"),
        m0,
    )
    assert ple_cli is None
    assert staged_m.name == s1.name
    expected_s2 = staged_m.parent / s1.name.replace("00001-of-00002", "00002-of-00002")
    assert expected_s2.is_symlink() and expected_s2.resolve() == ple.resolve()
    assert staged_mm is not None and staged_mm.resolve() == mm.resolve()

    # Verify llm_worker thin proxy (sync JSON + multimodal passthrough + SSE streaming)
    received_payloads: list[dict[str, Any]] = []

    class _MockLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(req_body)
            if req_body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                c1 = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"content": "hello "}, "finish_reason": None}
                    ],
                }
                c2 = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"content": "qwen4"}, "finish_reason": "stop"}
                    ],
                }
                self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode())
                self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                out_obj = {
                    "id": "chatcmpl-sync",
                    "object": "chat.completion",
                    "model": "upstream-alias",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok-from-llama-server"},
                        "finish_reason": "stop",
                    }],
                }
                raw = json.dumps(out_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    srv_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        class _FakeProc:
            def poll(self) -> None:
                return None

            def terminate(self) -> None:
                pass

            def wait(self, timeout: float | None = None) -> int:
                _ = timeout
                return 0

        w_mod._MODEL_CACHE.clear()
        w_mod._MODEL_SPECS.clear()
        w_mod._register_model_specs([m0])
        w_mod._cache_put(
            "qwen3-35b-a3b-gsq-rco-test",
            {
                "backend": "llama_server",
                "proc": _FakeProc(),
                "internal_port": srv_port,
                "gguf_file": m0["gguf_file"],
                "ple_file": m0["ple_file"],
                "mmproj_file": m0["mmproj_file"],
                "n_ctx": 65536,
            },
        )
        tc = TestClient(w_mod.create_app())
        r_h = tc.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["model_runtime"]["qwen3-35b-a3b-gsq-rco-test"]["backend"] == "llama_server"  # noqa: E501
        r_tel = tc.get("/cms_internal/telemetry")
        assert r_tel.status_code == 200 and r_tel.json()["source"] == "llm_worker"

        # Sync JSON with multimodal image_url preserved verbatim
        mm_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "describe"},
            ],
        }]
        r_sync = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen3-35b-a3b-gsq-rco-test", "messages": mm_msgs, "stream": False},
        )
        assert r_sync.status_code == 200
        assert r_sync.json()["choices"][0]["message"]["content"] == "ok-from-llama-server"
        assert r_sync.json()["model"] == "qwen3-35b-a3b-gsq-rco-test"
        assert isinstance(received_payloads[0]["messages"][0]["content"], list)

        # SSE stream
        r_sse = tc.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-35b-a3b-gsq-rco-test",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert r_sse.status_code == 200
        assert "hello " in r_sse.text and "qwen4" in r_sse.text and "[DONE]" in r_sse.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_bootstrap_stage_llm_notebook_manifest_fallback_and_aux_lora_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Notebook cell_llm omits --models; bootstrap must infer LLM IDs from comfy_manifest.json."""
    b_mod = _load_mod("bootstrap_gpu_nb_llm_fallback", "bootstrap_gpu.py")
    w_mod = _load_mod("llm_worker_aux_lora_filter", "llm_worker.py")

    # 1) LoRA GGUFs must be treated as aux files, never selected as primary base GGUF
    assert w_mod._is_aux_gguf("Qwen3-32B-Instruct-LoRA.gguf") is True
    assert w_mod._is_aux_gguf("Qwen3-32B-Instruct-Repair-LoRA.gguf") is True
    assert w_mod._is_aux_gguf("Qwen3-32B-Instruct-AD-IQ3_S-00001-of-00002.gguf") is False

    # 2) --stage llm without --models must read GGUF model from manifest (so llama-cpp-python installs)  # noqa: E501
    mf_gguf = tmp_path / "manifest_gguf.json"
    mf_gguf.write_text(
        json.dumps({
            "models": [{
                "id": "qwen3-custom-gguf",
                "engine": "llm",
                "hf_repo": "example-org/Qwen3-32B-Custom-GGUF",
                "format": "gguf",
            }]
        }),
        encoding="utf-8",
    )
    capsys.readouterr()
    rc = b_mod.main(["--stage", "llm", "--comfy-manifest", str(mf_gguf), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "llama-cpp-python" in out

    # 3) --stage llm --daemon --warmup without --models reuses running worker & warms manifest model
    mf_ls = tmp_path / "manifest_llama_server.json"
    mf_ls.write_text(
        json.dumps({
            "models": [{
                "id": "qwen3-32b-custom-gguf",
                "engine": "llm",
                "hf_repo": "example-org/Qwen3-32B-Custom-GGUF",
                "format": "gguf",
                "backend": "llama_server",
                "llama_server_release": "b13069",
            }]
        }),
        encoding="utf-8",
    )
    warmed_calls: list[tuple[int, list[str]]] = []
    spawned: list[list[str]] = []
    monkeypatch.setattr(b_mod, "setup_llm_worker_deps", lambda *a, **kw: None)
    monkeypatch.setattr(b_mod, "_http_probe_ok", lambda _url, **_kw: True)
    monkeypatch.setattr(
        b_mod,
        "_spawn_process",
        lambda cmd, *_a, **_kw: spawned.append(cmd) or None,
    )

    def _fake_warmup(
        port: int,
        models: list[str],
        _log: Path,
        **_kw: Any,
    ) -> bool:
        warmed_calls.append((port, list(models)))
        return True

    monkeypatch.setattr(b_mod, "_warmup_worker_models", _fake_warmup)
    rc2 = b_mod.main([
        "--stage", "llm", "--daemon", "--llm-port", "8191", "--warmup",
        "--comfy-manifest", str(mf_ls),
    ])
    assert rc2 == 0
    assert spawned == []  # did not spawn a colliding uvicorn on already-healthy port
    assert warmed_calls == [(8191, ["qwen3-32b-custom-gguf"])]


def test_llm_worker_dereferences_and_repairs_gdrive_gguf_pointer_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llm_worker must follow Drive FUSE 79-byte ../../blobs/... text stubs to real GGUF files."""
    import types

    w_mod = _load_mod("llm_worker_gguf_stub_test", "llm_worker.py")

    cache_dir = tmp_path / "hf_cache"
    real_blob = cache_dir / "blobs" / "ce" / "ce31f415_real_gguf"
    real_blob.parent.mkdir(parents=True)
    real_blob.write_bytes(b"GGUF" + b"\x00" * 8192)

    repo_dir = cache_dir / "models--example-org--Qwen3-32B-Custom-GGUF"
    repo_blobs = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / "dbc6fe05"
    repo_blobs.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    # Simulate Drive FUSE storing HF 1.x blob symlink as a 79-byte regular text file
    stub_blob = repo_blobs / "62aff77b_stub"
    stub_rel = "../../blobs/ce/ce31f415_real_gguf"
    stub_blob.write_text(stub_rel, encoding="utf-8")
    snap_file = snap_dir / "Qwen3-32B-Custom-IQ3_S-00001-of-00002.gguf"
    snap_file.symlink_to("../../blobs/62aff77b_stub")

    fake_hub = types.SimpleNamespace(
        hf_hub_download=lambda **_kw: str(snap_file),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    resolved = w_mod._locate_or_download_gguf_asset(
        "example-org/Qwen3-32B-Custom-GGUF",
        "Qwen3-32B-Custom-IQ3_S-00001-of-00002.gguf",
        str(cache_dir),
    )
    assert resolved == real_blob.resolve()
    # Self-healed regular text stub back into a real symlink
    assert stub_blob.is_symlink() and stub_blob.resolve() == real_blob.resolve()

    # Broken stub whose target blob is missing must purge stub and retry with force_download=True
    broken_stub = repo_blobs / "deadbeef_broken"
    broken_stub.write_text("../../blobs/ff/missing_blob", encoding="utf-8")
    broken_snap = snap_dir / "mmproj-Qwen3-32B-BF16.gguf"
    broken_snap.symlink_to("../../blobs/deadbeef_broken")
    repaired_file = tmp_path / "mmproj_repaired.gguf"
    repaired_file.write_bytes(b"GGUF" + b"\x00" * 8192)
    dl_calls: list[dict[str, Any]] = []

    def _fake_download(**kw: Any) -> str:
        dl_calls.append(dict(kw))
        return str(repaired_file if kw.get("force_download") else broken_snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        hf_hub_download=_fake_download,
    ))
    resolved_mm = w_mod._locate_or_download_gguf_asset(
        "example-org/Qwen3-32B-Custom-GGUF",
        "mmproj-Qwen3-32B-BF16.gguf",
        str(cache_dir),
    )
    assert resolved_mm == repaired_file.resolve()
    assert len(dl_calls) == 2 and dl_calls[1].get("force_download") is True
    assert not broken_stub.exists()

    # Staging a Google Drive FUSE GGUF shard copies it to local SSD so mmap does not stall
    fake_drive = tmp_path / "drive"
    drive_shard = fake_drive / "MyDrive" / "cms-cache" / "hf_cache" / "blobs" / "9f" / "ple.gguf"
    drive_shard.parent.mkdir(parents=True)
    drive_shard.write_bytes(b"GGUF" + b"p" * 8192)
    local_ssd = tmp_path / "local_llm_models"
    monkeypatch.setenv("CMS_GDRIVE_ROOT", str(fake_drive))
    staged = w_mod._stage_gdrive_gguf_to_local_ssd(
        drive_shard, basename="ple-00002-of-00002.gguf", local_dir=local_ssd
    )
    assert staged == local_ssd / "ple-00002-of-00002.gguf"
    assert staged.is_file() and not staged.is_symlink()
    assert staged.read_bytes() == drive_shard.read_bytes()


@pytest.mark.asyncio
async def test_a100_40gb_vs_80gb_variant_pricing_and_delta_calibration(
    isolated_data_dir: Path,
) -> None:
    """A100 40GB and 80GB must detect actual hardware, price independently, and delta-calibrate."""
    from app.catalog.registry import get_effective_gpu_profile, save_gpu_rate_override
    from app.colab.driver import RemoteUsageInfo, resolve_gpu_variant

    assert resolve_gpu_variant("A100", vram_total_gb=40.0, gpu_model_name="NVIDIA A100-SXM4-40GB") == "A100-40GB"  # noqa: E501
    assert resolve_gpu_variant("A100", vram_total_gb=80.0, gpu_model_name="NVIDIA A100-SXM4-80GB") == "A100-80GB"  # noqa: E501
    assert resolve_gpu_variant("A100", vram_total_gb=0.0, gpu_model_name="") == "A100"
    assert resolve_gpu_variant("L4", vram_total_gb=22.5, gpu_model_name="NVIDIA L4") == "L4"

    async with _drv_app(isolated_data_dir) as (app, drv):
        mgr: RuntimeManager = app.state.runtime_manager
        db = app.state.db
        # 1) Colab randomly routes A100 request -> A100-SXM4-80GB (80 GB)
        drv.inject_gpu_vram_gb = 80.0
        drv.inject_gpu_model_name = "NVIDIA A100-SXM4-80GB"
        rt80 = await _launch(mgr, gpu="A100")
        assert rt80.gpu_type == "A100"
        assert rt80.gpu_variant == "A100-80GB"
        assert rt80.gpu_model_name == "NVIDIA A100-SXM4-80GB"
        assert rt80.vram_total_gb == pytest.approx(80.0)
        assert rt80.cu_per_hour == pytest.approx(9.59)

        # Solo calibration updates A100-80GB without touching A100-40GB
        async def _usage_solo_80() -> RemoteUsageInfo:
            return RemoteUsageInfo(
                balance_cu=990.0, active_burn_rate_cu_hr=10.42, active_assignments=1
            )

        drv.get_usage = _usage_solo_80  # type: ignore[method-assign]
        cal80 = await mgr._try_calibrate_live_gpu_rate(
            rt80.id, "A100", expected_generation=rt80.generation, force=True
        )
        assert cal80 == pytest.approx(10.42)
        prof_after_80 = await get_effective_gpu_profile(db, "A100")
        vars_after_80 = {v.variant_id: v for v in prof_after_80.variants}
        assert vars_after_80["A100-80GB"].cu_per_hour == pytest.approx(10.42)
        assert vars_after_80["A100-80GB"].cu_rate_source == "calibrated"
        assert vars_after_80["A100-40GB"].cu_per_hour == pytest.approx(6.77)
        assert vars_after_80["A100-40GB"].cu_rate_source == "reference"
        await mgr.stop_runtime(rt80.id)

        # 2) Multi-runtime delta calibration: L4 (known 2.73) + newly routed A100-40GB
        await save_gpu_rate_override(db, "L4", 2.73, source="calibrated")
        drv.inject_gpu_vram_gb = None
        drv.inject_gpu_model_name = None
        rt_l4 = await _launch(mgr, gpu="L4")
        assert rt_l4.cu_per_hour == pytest.approx(2.73)

        drv.inject_gpu_vram_gb = 40.0
        drv.inject_gpu_model_name = "NVIDIA A100-SXM4-40GB"
        rt40 = await _launch(mgr, gpu="A100")
        assert rt40.gpu_variant == "A100-40GB"
        assert rt40.vram_total_gb == pytest.approx(40.0)
        assert rt40.cu_per_hour == pytest.approx(6.77)

        async def _usage_dual() -> RemoteUsageInfo:
            # 2.73 (L4) + 7.15 (A100-40GB) = 9.88
            return RemoteUsageInfo(
                balance_cu=980.0, active_burn_rate_cu_hr=9.88, active_assignments=2
            )

        drv.get_usage = _usage_dual  # type: ignore[method-assign]
        cal40 = await mgr._try_calibrate_live_gpu_rate(
            rt40.id, "A100", expected_generation=rt40.generation, force=True
        )
        assert cal40 == pytest.approx(7.15)
        rt40_fresh = await mgr.get_runtime(rt40.id)
        assert rt40_fresh is not None and rt40_fresh.cu_per_hour == pytest.approx(7.15)
        prof_both = await get_effective_gpu_profile(db, "A100")
        vars_both = {v.variant_id: v for v in prof_both.variants}
        assert vars_both["A100-40GB"].cu_per_hour == pytest.approx(7.15)
        assert vars_both["A100-80GB"].cu_per_hour == pytest.approx(10.42)

        # 3) Telemetry VRAM reconciliation upgrades a stale 40GB row when real VRAM is 80GB
        await mgr._reconcile_runtime_variant_from_vram(
            runtime_id=rt40.id,
            gpu_type="A100",
            current_variant="A100-40GB",
            gpu_model_name="NVIDIA A100-SXM4-80GB",
            generation=rt40.generation,
            observed_vram_gb=80.0,
        )
        reconciled = await mgr.get_runtime(rt40.id)
        assert reconciled is not None
        assert reconciled.gpu_variant == "A100-80GB"
        assert reconciled.vram_total_gb == pytest.approx(80.0)


def test_worker_vram_adaptive_comfy_highvram_and_llama_server_offload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bootstrap_gpu & llm_worker must adapt --highvram, batch/ctx, and CPU offload to real VRAM."""
    b_mod = _load_mod("bootstrap_gpu_vram_adapt_test", "bootstrap_gpu.py")
    w_mod = _load_mod("llm_worker_vram_adapt_test", "llm_worker.py")

    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    p_a100_40 = b_mod.GpuProfile(
        "A100", "NVIDIA A100-SXM4-40GB", 8, 0, "bf16", "sdpa", False, True, None, 40.0
    )
    p_a100_80 = b_mod.GpuProfile(
        "A100", "NVIDIA A100-SXM4-80GB", 8, 0, "bf16", "sdpa", False, True, None, 80.0
    )
    p_l4 = b_mod.GpuProfile("L4", "NVIDIA L4", 8, 9, "bf16", "sdpa", False, True, None, 22.5)
    assert b_mod.resolve_gpu_variant(p_a100_40) == "A100-40GB"
    assert b_mod.resolve_gpu_variant(p_a100_80) == "A100-80GB"
    assert b_mod.resolve_gpu_variant(p_l4) == "L4"

    env80 = b_mod.configure_environment(p_a100_80, dry_run=True)
    assert env80["GPU_VARIANT"] == "A100-80GB" and env80["GPU_VRAM_GB"] == "80.0"

    assert "--highvram" in b_mod.build_comfyui_command(p_a100_80, str(comfy_dir), 8188, standalone=True)  # noqa: E501
    assert "--highvram" in b_mod.build_comfyui_command(p_a100_40, str(comfy_dir), 8188, standalone=True)  # noqa: E501
    assert "--highvram" not in b_mod.build_comfyui_command(p_a100_80, str(comfy_dir), 8188, standalone=False)  # noqa: E501
    assert "--highvram" not in b_mod.build_comfyui_command(p_l4, str(comfy_dir), 8188, standalone=True)  # noqa: E501

    monkeypatch.delenv("LLM_N_CTX", raising=False)
    monkeypatch.delenv("LLM_N_BATCH", raising=False)
    monkeypatch.delenv("LLM_ADAPTIVE_VRAM", raising=False)
    dummy_model = tmp_path / "qwen4-00001-of-00002.gguf"
    dummy_model.write_bytes(b"GGUF")
    spec: dict[str, Any] = {"tensor_overrides": ["per_layer_token_embd=CPU"], "reasoning_off": True}
    base_cfg = w_mod._resolve_gguf_runtime_config(spec)

    # L4 (22.5 GB) with 32 GB model: keeps CPU offload & default batch/ctx
    cfg_l4, ots_l4, meta_l4 = w_mod._adapt_llama_server_params_for_vram(
        base_cfg, spec, model_path=dummy_model, vram_gb=22.5, model_footprint_gb=32.0
    )
    assert ots_l4 == ["per_layer_token_embd=CPU"]
    assert cfg_l4["n_ctx"] == 16384 and cfg_l4["n_batch"] == 512
    assert meta_l4["dropped_cpu_offloads"] == []

    # A100-40GB (40 GB) with 32 GB model: keeps CPU offload (40 < 32+12), boosts n_batch=1024
    cfg_40, ots_40, _ = w_mod._adapt_llama_server_params_for_vram(
        base_cfg, spec, model_path=dummy_model, vram_gb=40.0, model_footprint_gb=32.0
    )
    assert ots_40 == ["per_layer_token_embd=CPU"]
    assert cfg_40["n_batch"] == 1024 and cfg_40["n_ctx"] == 16384

    # A100-80GB (80 GB) with 32 GB model: drops CPU offload (full VRAM!), boosts n_ctx/n_batch
    cfg_80, ots_80, meta_80 = w_mod._adapt_llama_server_params_for_vram(
        base_cfg, spec, model_path=dummy_model, vram_gb=80.0, model_footprint_gb=32.0
    )
    assert ots_80 == []
    assert meta_80["dropped_cpu_offloads"] == ["per_layer_token_embd=CPU"]
    assert cfg_80["n_ctx"] == 65536 and cfg_80["n_batch"] == 2048
    cmd_80 = w_mod._build_llama_server_command(
        server_bin=Path("/usr/local/bin/llama-server"),
        model_path=dummy_model,
        model_id="qwen4-35b",
        internal_port=8291,
        cfg=cfg_80,
        spec=spec,
        tensor_overrides=ots_80,
    )
    assert "-ot" not in cmd_80
    assert "--batch-size" in cmd_80 and "2048" in cmd_80
    assert "--ctx-size" in cmd_80 and "65536" in cmd_80

    # Explicit opt-out via force_tensor_overrides keeps CPU offload even on A100-80GB
    spec_force = {**spec, "force_tensor_overrides": True}
    _, ots_force, _ = w_mod._adapt_llama_server_params_for_vram(
        base_cfg, spec_force, model_path=dummy_model, vram_gb=80.0, model_footprint_gb=32.0
    )
    assert ots_force == ["per_layer_token_embd=CPU"]


@pytest.mark.asyncio
async def test_auto_respawn_after_24h_survives_reaper_during_provisioning_and_bootstrapping(
    isolated_data_dir: Path,
) -> None:
    """24h-killed auto_respawn & >ceiling until_success must survive reaper in bootstrapping."""
    from app.events import EventBus

    class GatedBootstrapDriver(MockColabDriver):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.gate_next_bootstrap = False
            self.bootstrap_entered = asyncio.Event()
            self.bootstrap_release = asyncio.Event()

        async def bootstrap(self, handle: Any, **kwargs: Any) -> None:
            if self.gate_next_bootstrap:
                self.gate_next_bootstrap = False
                self.bootstrap_entered.set()
                await self.bootstrap_release.wait()
            await super().bootstrap(handle, **kwargs)

    clk = ct.VirtualClock()
    settings = ct.make_settings(
        isolated_data_dir,
        hard_session_ceiling_sec=900,
        default_idle_timeout_sec=300,
        max_concurrent_gpus=5,
    )
    db = Database(settings.db_path)
    await db.initialize()
    try:
        eb = EventBus(db)
        drv = GatedBootstrapDriver(balance_cu=500.0)
        mgr = RuntimeManager(
            db=db,
            settings=settings,
            event_bus=eb,
            driver=drv,
            clock=clk,
            inline_lifecycle=False,
            provision_retry_sleep_scale=0.005,
        )

        # 1) Launch auto_respawn runtime with fixed_count and GDrive enabled -> wait ready
        rt = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="L4",
                models=["flux2-klein-4b"],
                keep_alive_policy="auto_respawn",
                max_daily_respawns=10,
                provision_retry_mode="fixed_count",
                gdrive_enabled=True,
            )
        )
        t0 = mgr._lifecycle_tasks.get(rt.id)
        if t0 is not None:
            await asyncio.wait_for(t0, timeout=3.0)
        ready0 = await mgr.get_runtime(rt.id)
        assert ready0 is not None and ready0.status == "ready"
        assert ready0.endpoint_id is not None and ready0.drive_mount_status == "mounted"
        old_ep = ready0.endpoint_id

        # 2) Simulate 24h runtime (86400s >> 900s hard_ceiling), then Colab kills VM
        clk.advance(86400)
        assert await mgr.reap_expired_runtimes() == []
        await drv.stop(endpoint_id=old_ep)

        # Gate next bootstrap so we run reaper deterministically while status == 'bootstrapping'
        drv.gate_next_bootstrap = True
        heal = await mgr.check_and_heal_runtimes()
        assert heal["respawned"] == [rt.id]
        await asyncio.wait_for(drv.bootstrap_entered.wait(), timeout=3.0)

        mid = await mgr.get_runtime(rt.id)
        assert mid is not None and mid.status == "bootstrapping"
        assert mid.endpoint_id is not None and mid.endpoint_id != old_ep
        assert mid.respawn_count == 1
        assert mid.startup_progress is not None
        async with db.connection() as conn:
            cur = await conn.execute("SELECT ready_at FROM runtimes WHERE id = ?", (rt.id,))
            mid_row = await cur.fetchone()
            await cur.close()
        assert mid_row is not None and mid_row["ready_at"] is None

        # Reaper tick 15s into bootstrapping MUST NOT kill based on 24h-old created_at!
        clk.advance(15)
        assert await mgr.reap_expired_runtimes() == []

        # Release bootstrap -> reaches ready cleanly on the new endpoint
        drv.bootstrap_release.set()
        t1 = mgr._lifecycle_tasks.get(rt.id)
        if t1 is not None:
            await asyncio.wait_for(t1, timeout=3.0)
        ready1 = await mgr.get_runtime(rt.id)
        assert ready1 is not None and ready1.status == "ready"
        assert ready1.endpoint_id == mid.endpoint_id
        async with db.connection() as conn:
            cur = await conn.execute("SELECT ready_at FROM runtimes WHERE id = ?", (rt.id,))
            ready_row = await cur.fetchone()
            await cur.close()
        assert ready_row is not None and ready_row["ready_at"] is not None

        # 3) Pending Tier-2 auto_respawn retry (provisioning + consecutive_failures > 0)
        #    must NOT be killed by reaper before check_and_heal_runtimes runs
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET status = 'provisioning', endpoint_id = NULL, "
                "consecutive_failures = 1 WHERE id = ?",
                (rt.id,),
            )
        clk.advance(1200)
        assert await mgr.reap_expired_runtimes() == []
        await mgr.stop_runtime(rt.id)

        # 4) until_success waits > hard_ceiling (2000s > 900s), then enters bootstrapping:
        #    reaper must NOT kill it right after snagging GPU, but MUST reap if stuck >=900s!
        drv.inject_provision_errors = [
            cd.DriverError("provision_upstream_unavailable", "503", retryable=True)
            for _ in range(3)
        ]
        drv.bootstrap_entered.clear()
        drv.bootstrap_release.clear()
        drv.gate_next_bootstrap = True
        rt2 = await _launch(
            mgr,
            idle_timeout_sec=300,
            provision_retry_mode="until_success",
            provision_max_retries=1,
            provision_retry_interval_sec=10,
        )
        clk.advance(2000)
        assert await mgr.reap_expired_runtimes() == []
        await asyncio.wait_for(drv.bootstrap_entered.wait(), timeout=3.0)

        # 15s into bootstrapping after 2000s wait -> MUST survive!
        clk.advance(15)
        assert await mgr.reap_expired_runtimes() == []

        # Genuinely stuck in bootstrapping for >= hard_ceiling (905s >= 900s) -> MUST reap!
        clk.advance(905)
        assert await mgr.reap_expired_runtimes() == [rt2.id]
        drv.bootstrap_release.set()
        stopped2 = await mgr.get_runtime(rt2.id)
        assert stopped2 is not None and stopped2.status == "stopped"

        await mgr.shutdown()
    finally:
        await db.close()











