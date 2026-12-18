"""Tests for Slice W1: Standalone Clean ComfyUI Mode (`standalone_comfy`)."""
import importlib.util
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.catalog import registry as reg
from app.colab import driver, mock_driver, real_driver
from app.db.database import utc_now_iso
from app.errors import AppError
from app.main import create_app
from tests import conftest as ct

_RT, _SA, _FLUX = "/api/admin/runtimes", "standalone_comfy", "flux2-klein-4b"

@asynccontextmanager
async def _app_ac(cfg, **deps):
    app = create_app(settings=cfg, deps=deps or None)
    async with app.router.lifespan_context(app), ct.login_as(
        app, ct.TEST_ADMIN_USERNAME, ct.TEST_ADMIN_PASSWORD
    ) as ac:
        yield app, ac

async def _p(ac, **kw):
    return await ac.post(_RT, json=kw)

def _kp(d):
    k = d / "id_ed25519_colab"
    k.write_text("p")
    (d / "id_ed25519_colab.pub").write_text("p")
    return k

async def test_standalone_comfy_launch_lifecycle_and_dto(admin_client, app):
    r = await _p(admin_client, gpu_type="L4", models=[], instance_mode=_SA, warmup_models=True)
    d, c = r.json(), app.state.colab_driver.bootstrap_calls[0]
    assert r.status_code == 201 and d["status"] == "ready" and d["instance_mode"] == _SA
    assert not d["models"] and not d["warmup_models"] and d["vram_used_gb"] == 0.0
    assert d["tts_local_port"] is None and 39200 <= d["comfy_local_port"] <= 39249
    assert d["comfy_url"].endswith(f"/comfyui/{d['id']}/") and d["telemetry"]["source"] == "mock"
    assert d["telemetry"]["vram_total_gb"] > 0 and not c["models"] and c["engines"] == {"comfyui"}
    items = (await admin_client.get(_RT)).json()["items"]
    assert not c["warmup_models"] and not c["comfy_manifest"] and len(items) == 1
    assert items[0]["instance_mode"] == _SA and not items[0]["models"]
    assert items[0]["comfy_url"] == d["comfy_url"]

async def test_validation_rejects_empty_models_for_single_multi_and_nonempty_for_standalone(
    admin_client, app
):
    for m in ("single", "multi", None):
        kw = {"gpu_type": "L4", "models": []} | ({"instance_mode": m} if m else {})
        assert (await _p(admin_client, **kw)).status_code in (400, 422)
        with pytest.raises(AppError) as e:
            reg.validate_launch_selection("L4", [], instance_mode=m)
        assert (e.value.status_code, e.value.code) == (400, "empty_model_selection")
    bad = {"gpu_type": "L4", "models": [_FLUX], "instance_mode": _SA}
    assert (await _p(admin_client, **bad)).status_code == 422
    db = app.state.db
    assert reg.validate_launch_selection("L4", [], instance_mode=_SA)[1:] == ([], 0.0)
    r_db = await reg.validate_launch_selection_with_db(db, "T4", [], instance_mode=_SA)
    assert r_db[1:] == ([], 0.0)
    with pytest.raises(AppError) as e1:
        reg.validate_launch_selection("L4", [_FLUX], instance_mode=_SA)
    with pytest.raises(AppError) as e2:
        await reg.validate_launch_selection_with_db(db, "L4", [_FLUX], instance_mode=_SA)
    assert (e1.value.status_code, e1.value.code) == (400, "standalone_comfy_forbids_models")
    assert (e2.value.status_code, e2.value.code) == (400, "standalone_comfy_forbids_models")

async def test_real_driver_bootstrap_omits_models_when_empty_and_never_uses_force(
    isolated_data_dir,
):
    k, tpl = _kp(isolated_data_dir), ct.REPO_ROOT / "colab_templates"
    drv = real_driver.RealColabDriver(
        colab_cli_bin="/opt/venv/bin/colab", colab_config_path=isolated_data_dir / "cfg",
        ssh_key_path=k, templates_dir=tpl,
    )
    argvs: list[list[str]] = []
    drv._run_exec = AsyncMock(side_effect=lambda a, **_: argvs.append(list(a)) or (0, "ok", ""))
    h = driver.RuntimeHandle(
        endpoint_id="m-s-standalone-001", gpu_type="L4", requested_gpu_type="L4",
        session_name="rt_standalone_001",
    )
    for models in ([], [_FLUX]):
        argvs.clear()
        await drv.bootstrap(h, models=models, engines={"comfyui"}, warmup_models=False)
        last = argvs[-1]
        assert len(argvs) >= 2 and "--warmup" not in last and all("--force" not in a for a in argvs)
        assert last[last.index("--engines") + 1] == "comfyui"
        assert (last[last.index("--models") + 1] == _FLUX) if models else ("--models" not in last)

def test_bootstrap_gpu_strict_lf_and_empty_models_parse_and_dry_run(capsys):
    p = ct.REPO_ROOT / "colab_templates" / "bootstrap_gpu.py"
    ct.assert_lf_line_endings([p])
    spec = importlib.util.spec_from_file_location("bootstrap_gpu_standalone_test", p)
    sys.modules[spec.name] = mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for argv in (["--engines", "comfyui", "--daemon"], ["--models", "--engines", "comfyui"]):
        parsed = mod.parse_args(argv)
        assert not parsed.models and parsed.engines == ["comfyui"]
        assert "--daemon" not in argv or parsed.daemon is True
    assert mod.main(["--engines", "comfyui", "--daemon", "--dry-run"]) == 0
    out = capsys.readouterr().out
    kws = ("ComfyUI-Manager", "ComfyUI-VideoHelperSuite", "ComfyUI-GGUF", "bridge_install")
    assert all(k in out for k in kws)

async def test_resolve_ready_comfy_runtime_prefers_standalone_with_zero_db_writes(
    admin_client, app
):
    tts_id = (await _p(admin_client, gpu_type="T4", models=["kokoro-82m"])).json()["id"]
    s_id = (await _p(admin_client, gpu_type="T4", models=[_FLUX])).json()["id"]
    sa_id = (await _p(admin_client, gpu_type="L4", models=[], instance_mode=_SA)).json()["id"]
    mgr = app.state.runtime_manager
    await mgr.touch_activity(s_id)
    with patch.object(app.state.db, "write_transaction", side_effect=AssertionError):
        pref = await mgr.resolve_ready_comfy_runtime()
        exp = await mgr.resolve_ready_comfy_runtime(runtime_id=s_id)
        assert pref and (pref.id, pref.instance_mode) == (sa_id, _SA) and exp and exp.id == s_id
        assert await mgr.resolve_ready_comfy_runtime(runtime_id=tts_id) is None
    assert (await admin_client.post(f"{_RT}/{sa_id}/stop")).status_code == 200
    assert (await mgr.resolve_ready_comfy_runtime()).id == s_id

async def test_auto_respawn_preserves_standalone_comfy_without_empty_model_error(test_settings):
    drv = mock_driver.MockColabDriver()
    async with _app_ac(test_settings, colab_driver=drv) as (app, ac):
        kw = {"gpu_type": "L4", "models": [], "instance_mode": _SA, "min_balance_cu_floor": 100.0}
        r = await _p(ac, **kw, keep_alive_policy="auto_respawn", max_daily_respawns=3)
        rid, old_ep = r.json()["id"], r.json()["endpoint_id"]
        assert r.status_code == 201 and old_ep and drv.remote_sessions.pop(old_ep, None)
        mgr = app.state.runtime_manager
        heal = await mgr.check_and_heal_runtimes()
        assert heal["respawned"] == [rid] and heal["halted"] == []
        for t in list(mgr._lifecycle_tasks.values()):
            await t
        a = await mgr.get_runtime(rid)
        assert a and a.status == "ready" and a.instance_mode == _SA and not a.models
        assert not a.warmup_models and a.respawn_count == 1 and a.endpoint_id != old_ep
        assert a.comfy_local_port and a.tts_local_port is None and len(drv.bootstrap_calls) == 2
        rc = drv.bootstrap_calls[-1]
        assert not rc["models"] and rc["engines"] == {"comfyui"} and not rc["warmup_models"]

async def test_emergency_stop_cancels_workflow_runs_and_invokes_runner_callback(test_settings):
    runner = SimpleNamespace(cancel_all_active_runs=AsyncMock(return_value=1))
    drv = mock_driver.MockColabDriver()
    async with _app_ac(test_settings, colab_driver=drv, workflow_runner=runner) as (app, ac):
        assert (await _p(ac, gpu_type="T4", models=[], instance_mode=_SA)).status_code == 201
        db, now, spec = app.state.db, utc_now_iso(), '{"nodes":[],"edges":[],"inputs":[],"tags":[]}'
        c1 = "id,name,description,category,version,is_builtin,is_published,owner_username,"
        c1 += "spec_json,created_at,updated_at"
        c2 = "id,workflow_id,workflow_name,workflow_version,status,spec_snapshot_json,created_at"
        q1 = f"INSERT INTO workflows ({c1}) VALUES ('wf_e','T','','general',1,0,0,'admin',?,?,?)"
        q2 = f"INSERT INTO workflow_runs ({c2}) VALUES ('wfr_1','wf_e','T',1,'running',?,?)"
        async with db.write_transaction() as c:
            await c.execute(q1, (spec, now, now))
            await c.execute(q2, (spec, now))
        em = await ac.post("/api/admin/emergency-stop")
        assert em.status_code == 200 and runner.cancel_all_active_runs.await_count == 1
        assert em.json()["verified_zero_burn"]
        sql = "SELECT status,error_code,finished_at FROM workflow_runs WHERE id='wfr_1'"
        async with db.connection() as c, c.execute(sql) as cur:
            row = await cur.fetchone()
            assert row and (row["status"], row["error_code"]) == ("canceled", "emergency_stop")
            assert row["finished_at"] is not None
