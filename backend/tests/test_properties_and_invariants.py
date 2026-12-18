"""Property tests, system invariants, counterexample regressions, and SQLite pool benchmark."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import sqlite3
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI, UploadFile
from fastapi.exceptions import RequestValidationError
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.schemas as s
import tests.conftest as ct
import tests.prop_engine as pe
from app.adapters.comfy_client import _prune_empty_load_images, apply_comfy_param_bindings
from app.adapters.workflow_analyzer import analyze_comfy_workflow
from app.assets.store import StudioAssetStore
from app.catalog.registry import get_gpu_profile, validate_launch_selection
from app.colab.driver import RemoteUsageInfo, RuntimeHandle
from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.colab.port_pool import PortPool
from app.colab.real_driver import RealColabDriver
from app.db.database import Database, utc_now_iso
from app.errors import AppError, register_error_handlers
from app.events import EventBus
from app.jobs.artifacts import ArtifactStore
from app.jobs.queue import JobQueue
from app.main import create_app
from app.workflows.store import validate_workflow_spec


def _load_bridge_module() -> Any:
    p = ct.REPO_ROOT / "colab_templates" / "cms_studio_bridge.py"
    spec = importlib.util.spec_from_file_location("cms_studio_bridge_test", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_prop_engine_shrinking_and_state_machine_delta_shrink(monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    seen: list[list[int]] = []
    pair_g = pe.integers(1, 5).flatmap(lambda n: pe.tuples(pe.just(n), pe.lists(pe.integers(0, 9), min_size=n, max_size=n)))  # noqa: E501
    meta_g = pe.dicts(pe.text("abc", min_size=1, max_size=3), pe.one_of(pe.booleans(), pe.sampled_from(["x"])))  # noqa: E501
    @pe.property_test(examples=20, pair=pair_g, meta=meta_g)
    def _gen_check(pair: tuple[int, list[int]], meta: dict[str, Any]) -> None:
        assert len(pair[1]) == pair[0] and isinstance(meta, dict)
        seen.append(pair[1])
    monkeypatch.setenv("CMS_PROP_SEED", "20261201")
    _gen_check()
    snap = list(seen)
    seen.clear()
    _gen_check()
    assert seen == snap
    monkeypatch.delenv("CMS_PROP_SEED", raising=False)
    with pytest.raises(AssertionError) as exc_info:
        @pe.property_test(examples=80, xs=pe.lists(pe.integers(0, 50), min_size=0, max_size=8))
        def _shrink_list(xs: list[int]) -> None: assert not (len(xs) >= 2 and sum(xs) >= 12)  # noqa: E704
        _shrink_list()
    assert "CMS_PROP_SEED=" in "\n".join(getattr(exc_info.value, "__notes__", []))
    class _ToySM(pe.RuleBasedStateMachine):
        def __init__(self) -> None: self.armed, self.total = False, 0  # noqa: E704
        @pe.rule()
        def arm(self) -> None: self.armed = True  # noqa: E704
        @pe.rule(delta=pe.integers(1, 40))
        def bump(self, delta: int) -> None:
            if self.armed: self.total += delta  # noqa: E701
        @pe.rule()
        def noise(self) -> None: pass  # noqa: E704
        @pe.invariant
        def _lt_ten(self) -> None: assert self.total < 10  # noqa: E704
    with pytest.raises(AssertionError) as sm_exc:
        _ToySM.run(steps=25, runs=15)
    sm_notes = "\n".join(getattr(sm_exc.value, "__notes__", []))
    assert "('arm', {})" in sm_notes and "('bump', {'delta': 10})" in sm_notes

@pe.property_test(examples=80, gpu_type=pe.sampled_from(["T4", "L4", "A100", "G4", "H100"]), high_mem=pe.booleans(), suffix=pe.text("abcdefghij0123456789", min_size=2, max_size=8))  # noqa: E501
async def test_prop_hist_01(isolated_data_dir: Path, gpu_type: s.GpuType, high_mem: bool, suffix: str) -> None:  # noqa: E501
    cfg = isolated_data_dir / "colab_cfg" / "colab.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("{}", encoding="utf-8")
    drv = RealColabDriver(colab_cli_bin="colab", ssh_bin="ssh", colab_config_path=cfg, ssh_key_path=isolated_data_dir / "ssh" / "id_ed25519", templates_dir=ct.REPO_ROOT / "colab_templates")  # noqa: E501
    cmds: list[list[str]] = []
    nv = {"T4": "Tesla T4, 15360", "L4": "NVIDIA L4, 23034", "A100": "NVIDIA A100-SXM4-40GB, 40960", "G4": "NVIDIA RTX PRO 6000 Blackwell Server Edition, 98304", "H100": "NVIDIA H100 80GB HBM3, 81920"}  # noqa: E501
    async def _exec(argv: list[str], **_kw: Any) -> tuple[int, str, str]:
        cmds.append(argv)
        return (0, f"Endpoint: m-s-{suffix}\n", "") if "new" in argv else (0, nv[gpu_type], "")
    with patch.object(drv, "_run_exec", side_effect=_exec), patch.object(drv, "_ensure_ssh_key", return_value=isolated_data_dir / "id_ed25519"):  # noqa: E501
        await drv.provision(runtime_id=f"rt_{suffix}", session_name=f"s_{suffix}", gpu_type=gpu_type, high_mem=high_mem)  # noqa: E501
    if gpu_type in {"L4", "G4", "H100"}:
        assert "--high-mem" not in cmds[0] and "shape=hm" not in " ".join(cmds[0])
    else:
        assert ("--high-mem" in cmds[0]) is high_mem

@pe.property_test(examples=80, specs=pe.lists(pe.tuples(pe.sampled_from(["CheckpointLoaderSimple", "UNETLoader", "LoraLoader", "VAELoader"]), pe.text("abcdefghijklmnop0123_", min_size=2, max_size=8), pe.sampled_from([0, 1, 2])), min_size=1, max_size=6))  # noqa: E501
def test_prop_hist_02(specs: list[tuple[str, str, int]]) -> None:
    flat: list[dict[str, Any]] = []
    b: tuple[list[dict[str, Any]], ...] = ([], [], [])
    for idx, (ntype, stem, bucket) in enumerate(specs):
        node = {"id": idx + 1, "type": ntype, "widgets_values": [f"{stem}_{idx}.safetensors"]}
        flat.append(node)
        b[bucket].append(node)
    nested = {"nodes": b[0], "definitions": {"subgraphs": [{"id": "sg1", "nodes": b[1], "definitions": {"subgraphs": [{"id": "sg2", "nodes": b[2]}]}}]}}  # noqa: E501
    rf = analyze_comfy_workflow(runtime_id="rt1", workflow_json={"nodes": flat}, installed_folders={})  # noqa: E501
    rn = analyze_comfy_workflow(runtime_id="rt1", workflow_json=nested, installed_folders={})
    assert {(x.filename, x.target_subdir) for x in rn.requirements} == {(x.filename, x.target_subdir) for x in rf.requirements}  # noqa: E501

@pe.property_test(examples=25, rm_m=pe.sampled_from(["empty", "start_only", "noncallable", "async"]), jq_m=pe.sampled_from(["empty", "start_only", "noncallable", "async"]), wr_m=pe.sampled_from(["empty", "start_only", "noncallable", "async"]))  # noqa: E501
async def test_prop_hist_03(isolated_data_dir: Path, rm_m: str, jq_m: str, wr_m: str) -> None:
    def _stub(mode: str) -> Any:
        st = type("_S", (), {})()
        async def _noop() -> None: return None  # noqa: E704
        if mode == "noncallable":
            for a in ("start", "shutdown", "stop", "close"): setattr(st, a, 123)  # noqa: E701
        elif mode == "start_only":
            st.start = _noop
        elif mode == "async":
            for a in ("start", "shutdown", "stop"): setattr(st, a, _noop)  # noqa: E701
        return st
    deps = {"runtime_manager": _stub(rm_m), "job_queue": _stub(jq_m), "workflow_runner": _stub(wr_m)}  # noqa: E501
    app = create_app(settings=ct.make_settings(isolated_data_dir / f"s_{time.monotonic_ns()}"), deps=deps)  # noqa: E501
    async with app.router.lifespan_context(app):
        pass

def test_prop_hist_04() -> None:
    mini = FastAPI()
    register_error_handlers(mini)
    @mini.get("/v")
    async def _v(msg: str) -> None:
        ctx = {"error": ValueError(msg), "p": Path("/tmp/x"), "raw": b"bytes", "tags": {"a", "b"}}
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "f"), "msg": msg, "input": b"r", "ctx": ctx}])  # noqa: E501
    with TestClient(mini, raise_server_exceptions=False) as tc:
        @pe.property_test(examples=80, msg=pe.text(min_size=1, max_size=24))
        def _check(msg: str) -> None:
            r = tc.get("/v", params={"msg": msg})
            assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
        _check()

@pytest.mark.asyncio
async def test_prop_hist_05(app: FastAPI) -> None:
    await ct.seed_ready_runtime(app.state.db, models=["flux2-klein-4b", "kokoro-82m"])
    tr = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as adm:
        await ct.login_admin(adm)
        api_key = await ct.create_api_key(adm, "csrf-prop-key", rpm_limit=5000)
        sess = adm.cookies.get("cms_session") or ""
        modes = ["cookie_cross_origin", "cookie_cross_site", "cookie_same_origin", "bearer_cross"]
        @pe.property_test(examples=80, mode=pe.sampled_from(modes), sfx=pe.text("abcdef0123", min_size=2, max_size=8))  # noqa: E501
        async def _check(mode: str, sfx: str) -> None:
            evil, body = f"https://evil-{sfx}.example", {"model": "kokoro-82m", "input": "hi"}
            if mode == "bearer_cross":
                hdr = {"Authorization": f"Bearer {api_key}", "Origin": evil, "Sec-Fetch-Site": "cross-site"}  # noqa: E501
                async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as bc:
                    assert (await bc.post("/v1/audio/speech", json=body, headers=hdr)).status_code == 200  # noqa: E501
            else:
                hdrs = {"Origin": evil} if mode == "cookie_cross_origin" else ({"Sec-Fetch-Site": "cross-site"} if mode == "cookie_cross_site" else {"Origin": "http://testserver"})  # noqa: E501
                hdrs["Cookie"] = f"cms_session={sess}"
                async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as cc:
                    r = await cc.post("/v1/audio/speech", json=body, headers=hdrs)
                assert r.status_code == (200 if mode == "cookie_same_origin" else 403)
        await _check()

@pytest.mark.asyncio
async def test_prop_hist_06(isolated_data_dir: Path) -> None:
    settings = ct.make_settings(isolated_data_dir)
    db = Database(settings.db_path)
    await db.initialize()
    try:
        await ct.seed_ready_runtime(db, runtime_id="rt_burn_01", gpu_type="H100")
        drv = MockColabDriver()
        mgr = RuntimeManager(settings=settings, db=db, event_bus=EventBus(db), driver=drv, clock=ct.VirtualClock())  # noqa: E501
        @pe.property_test(examples=80, live_cents=pe.integers(0, 2500), zero_assign=pe.booleans(), bal=pe.integers(50, 900))  # noqa: E501
        async def _check(live_cents: int, zero_assign: bool, bal: int) -> None:
            rate = round(live_cents / 100.0, 2)
            assigns = 0 if (rate == 0.0 or zero_assign) else 1
            u = RemoteUsageInfo(balance_cu=float(bal), active_burn_rate_cu_hr=rate, active_assignments=assigns)  # noqa: E501
            with patch.object(drv, "get_usage", return_value=u):
                b0 = ct.sqlite_data_version(settings.db_path)
                dto = await mgr.get_quota_usage()
                assert ct.sqlite_data_version(settings.db_path) == b0
            if rate > 0.0 or assigns == 0:
                assert dto.active_burn_rate_cu_hr == rate
        await _check()
    finally:
        await db.close()

@pe.property_test(examples=80, empty_cnt=pe.integers(1, 3), filled_cnt=pe.integers(0, 2), has_latent=pe.booleans(), consumer_cnt=pe.integers(1, 4))  # noqa: E501
def test_prop_hist_07(empty_cnt: int, filled_cnt: int, has_latent: bool, consumer_cnt: int) -> None:
    graph: dict[str, Any] = {"vae0": {"class_type": "VAELoader", "inputs": {"vae_name": "ae"}}}
    if has_latent:
        graph["1"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": 512, "height": 512}}
    for i in range(empty_cnt):
        graph[f"el_{i}"] = {"class_type": "LoadImage", "inputs": {"image": "  "}}
        graph[f"ev_{i}"] = {"class_type": "VAEEncode", "inputs": {"pixels": [f"el_{i}", 0], "vae": ["vae0", 0]}}  # noqa: E501
    for j in range(filled_cnt):
        graph[f"fl_{j}"] = {"class_type": "LoadImage", "inputs": {"image": f"ref_{j}.png"}}
    for c in range(consumer_cnt):
        graph[f"ks_{c}"] = {"class_type": "KSampler", "inputs": {"latent_image": [f"ev_{c % empty_cnt}", 0], "opt": [f"el_{c % empty_cnt}", 0], "s": 20}}  # noqa: E501
    _prune_empty_load_images(graph)
    rem = set(graph.keys())
    assert all(f"el_{i}" not in rem and f"ev_{i}" not in rem for i in range(empty_cnt))
    assert all(f"fl_{j}" in rem for j in range(filled_cnt))
    for node in graph.values():
        for val in node.get("inputs", {}).values():
            if isinstance(val, list) and val: assert str(val[0]) in rem  # noqa: E701

@pe.property_test(examples=80, bad_target=pe.sampled_from(["2.model", "2.positive", "2.class_type", "2._meta", "1.class_type", "bad"]), scalar_val=pe.one_of(pe.integers(1, 50), pe.text("abcd", min_size=1, max_size=6)))  # noqa: E501
def test_prop_hist_08(bad_target: str, scalar_val: Any) -> None:
    tpl = {
        "1": {"class_type": "CheckpointLoaderSimple", "_meta": {"t": "C"}, "inputs": {"ckpt": "m"}},
        "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["1", 1], "s": 8}},  # noqa: E501
    }
    snap = json.dumps(tpl, sort_keys=True)
    with pytest.raises(AppError) as exc:
        apply_comfy_param_bindings(tpl, {bad_target: "{{inputs.x}}"}, {"inputs": {"x": scalar_val}})
    assert exc.value.status_code == 400 and json.dumps(tpl, sort_keys=True) == snap
    node = s.WorkflowNodeDTO(id="n1", type="custom_comfy_api", label="C", comfy_workflow_json=tpl, param_bindings={bad_target: "{{inputs.x}}"})  # noqa: E501
    with pytest.raises(AppError):
        validate_workflow_spec(s.WorkflowSpecDTO(nodes=[node], edges=[]))

@pytest.mark.asyncio
async def test_prop_hist_09(isolated_data_dir: Path) -> None:
    settings = ct.make_settings(isolated_data_dir, max_upload_bytes=1024)
    db = Database(settings.db_path)
    await db.initialize()
    store, adir = StudioAssetStore(db=db, settings=settings), settings.studio_assets_dir
    try:
        @pe.property_test(examples=80, ext=pe.sampled_from([".png", ".jpg", ".webp", ".wav", ".mp3", ".mp4", ".webm"]), garbage=pe.text("GHIJKLMNOPQRSTUVWXYZ0123456789", min_size=16, max_size=64), over_kb=pe.integers(2, 5), test_413=pe.booleans())  # noqa: E501
        async def _check(ext: str, garbage: str, over_kb: int, test_413: bool) -> None:
            payload = ct.make_png(extra_pad=over_kb * 1024) if test_413 else garbage.encode("ascii")
            up = UploadFile(filename="big.png" if test_413 else f"u{ext}", file=io.BytesIO(payload))
            with pytest.raises(AppError) as exc:
                await store.save_upload(up, title="t", tags=[])
            if test_413:
                assert (exc.value.status_code, exc.value.code) == (413, "payload_too_large")
            else:
                assert exc.value.status_code in (400, 415) and exc.value.code == "unsupported_media_type"  # noqa: E501
            assert ([p for p in adir.rglob("*") if p.name.startswith(".tmp")] if adir.exists() else []) == []  # noqa: E501
        await _check()
    finally:
        await db.close()

@pytest.mark.asyncio
async def test_prop_hist_10(isolated_data_dir: Path) -> None:
    stub_static = isolated_data_dir / "static"
    await asyncio.to_thread(stub_static.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        (stub_static / "index.html").write_text,
        "<!doctype html><html><body>spa</body></html>\n",
        "utf-8",
    )
    application = create_app(
        settings=ct.make_settings(isolated_data_dir),
        deps={"static_dir": stub_static},
    )
    async with application.router.lifespan_context(application):
        tr = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as ac:
            assert "<!doctype html>" in (await ac.get("/workflows/editor")).text.lower()
            @pe.property_test(examples=80, prefix=pe.sampled_from(["/api", "/v1", "/comfyui", "/instances"]), tail=pe.text("abcdefghijklmnopqrstuvwxyz0123456789_-/", min_size=1, max_size=20))  # noqa: E501
            async def _check(prefix: str, tail: str) -> None:
                res = await ac.get(f"{prefix}/{tail.lstrip('/')}")
                assert "<!doctype html>" not in res.text.lower()
                assert not res.headers.get("content-type", "").startswith("text/html")
            await _check()

@pytest.mark.asyncio
async def test_prop_hist_11(isolated_data_dir: Path) -> None:
    cfg = isolated_data_dir / "cfg" / "colab.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("{}", encoding="utf-8")
    rdrv = RealColabDriver(colab_cli_bin="colab", ssh_bin="ssh", colab_config_path=cfg, ssh_key_path=isolated_data_dir / "ssh" / "id_ed25519", templates_dir=ct.REPO_ROOT / "colab_templates")  # noqa: E501
    ssh_cmds: list[list[str]] = []
    async def _rec(argv: list[str], **_kw: Any) -> tuple[int, str, str]:
        ssh_cmds.append(argv)
        return (0, "ok", "")
    with patch.object(rdrv, "_run_exec", side_effect=_rec), patch.object(rdrv, "_ensure_ssh_key", return_value=isolated_data_dir / "k"), patch.object(rdrv, "_upload_file", return_value=None), patch.object(rdrv, "_upload_temp_json", return_value=None):  # noqa: E501
        @pe.property_test(examples=80, warmup=pe.booleans(), with_tts=pe.booleans())
        async def _check_argv(warmup: bool, with_tts: bool) -> None:
            ssh_cmds.clear()
            h = RuntimeHandle(endpoint_id="ep_01", gpu_type="L4", requested_gpu_type="L4", high_mem=False, vram_total_gb=22.5, session_name="sess_01")  # noqa: E501
            await rdrv.bootstrap(h, models=[], engines={"comfyui", "tts"} if with_tts else {"comfyui"}, warmup_models=warmup)  # noqa: E501
            assert all("--models" not in " ".join(c) for c in ssh_cmds)
        await _check_argv()
    settings = ct.make_settings(isolated_data_dir)
    db, mdrv = Database(settings.db_path), MockColabDriver()
    await db.initialize()
    mgr = RuntimeManager(settings=settings, db=db, event_bus=EventBus(db), driver=mdrv, clock=ct.VirtualClock())  # noqa: E501
    try:
        dto = await mgr.launch_runtime(s.RuntimeLaunchRequest(gpu_type="L4", models=[], instance_mode="standalone_comfy", keep_alive_policy="auto_respawn", max_daily_respawns=5))  # noqa: E501
        for _ in range(3):
            for _ in range(50):
                if (cur := await mgr.get_runtime(dto.id)) and cur.status == "ready": break  # noqa: E701
                await asyncio.sleep(0.01)
            cur = await mgr.get_runtime(dto.id)
            assert cur is not None and cur.status == "ready" and cur.endpoint_id is not None
            assert cur.instance_mode == "standalone_comfy" and cur.models == []
            await mdrv.stop(endpoint_id=cur.endpoint_id)
            await mgr.check_and_heal_runtimes()
    finally:
        await mgr.shutdown()
        await db.close()

@pe.property_test(examples=80, gpu_type=pe.sampled_from(["T4", "L4", "A100", "G4", "H100"]), vrams_tenths=pe.lists(pe.integers(20, 450), min_size=1, max_size=4))  # noqa: E501
def test_prop_hist_12(gpu_type: s.GpuType, vrams_tenths: list[int]) -> None:
    gpu = get_gpu_profile(gpu_type)
    custom = {f"c-{i}": s.ModelSpecDTO(id=f"c-{i}", display_name=f"C {i}", kind="image", engine="comfyui", precision="bf16", vram_gb=round(vt / 10.0, 2), cold_start_eta_sec=10, compatible_gpus=[gpu_type], license_name="MIT", license_tier="permissive", description="p") for i, vt in enumerate(vrams_tenths)}  # noqa: E501
    mids = list(custom.keys())
    total = round(sum(c.vram_gb for c in custom.values()), 3)
    budget = gpu.vram_gb if len(mids) == 1 else round(gpu.vram_gb - gpu.safety_headroom_gb, 3)
    mode = "single" if len(mids) == 1 else "multi"
    if total > budget:
        with pytest.raises(AppError) as exc:
            validate_launch_selection(gpu_type, mids, instance_mode=mode, custom_models=custom)
        assert exc.value.code == "vram_budget_exceeded"
    else:
        assert validate_launch_selection(gpu_type, mids, instance_mode=mode, custom_models=custom)[2] == total  # noqa: E501

@pytest.mark.asyncio
async def test_inv_01(app: FastAPI) -> None:
    tr = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as adm:
        await ct.login_admin(adm)
        real_key = await ct.create_api_key(adm, "inv01-key")
    subs = {"{runtime_id}": "rt_1", "{job_id}": "job_1", "{key_id}": "key_1", "{user_id}": "usr_1", "{model_id}": "flux2-klein-4b", "{asset_id}": "ast_1", "{artifact_id}": "art_1", "{workflow_id}": "tpl-t2i-compare", "{run_id}": "wfr_1"}  # noqa: E501
    routes: list[tuple[str, str]] = []
    for raw_path, methods_map in app.openapi()["paths"].items():
        if raw_path.startswith("/api/admin"):
            p = raw_path
            for k, v in subs.items(): p = p.replace(k, v)  # noqa: E701
            routes.extend((m.upper(), p) for m in sorted(methods_map) if m.upper() in {"GET", "POST", "PUT", "PATCH", "DELETE"})  # noqa: E501
    assert len(routes) >= 20
    async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as ac:
        for method, path in routes:
            assert (await ac.request(method, path, headers={"Authorization": f"Bearer {real_key}"})).status_code == 403  # noqa: E501
        tok_g = pe.one_of(pe.just(real_key), pe.text("abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=4, max_size=28).map(lambda x: f"sk-colab-{x}"))  # noqa: E501
        @pe.property_test(examples=80, idx=pe.integers(0, len(routes) - 1), tok=tok_g)
        async def _fuzz(idx: int, tok: str) -> None:
            m, p = routes[idx]
            assert (await ac.request(m, p, headers={"Authorization": f"Bearer {tok}"})).status_code == 403  # noqa: E501
        await _fuzz()

@pe.property_test(examples=80, n_cnt=pe.integers(2, 7), pairs=pe.lists(pe.tuples(pe.integers(0, 6), pe.integers(0, 6)), min_size=1, max_size=10), plant_cycle=pe.booleans())  # noqa: E501
def test_inv_02(n_cnt: int, pairs: list[tuple[int, int]], plant_cycle: bool) -> None:
    nids = [f"n{i}" for i in range(n_cnt)]
    nodes = [s.WorkflowNodeDTO(id=u, type="prompt_transform", label=u, params={"mode": "passthru"}) for u in nids]  # noqa: E501
    seen_e, edges = set(), []
    adj: dict[str, list[str]] = {u: [] for u in nids}
    indeg: dict[str, int] = dict.fromkeys(nids, 0)
    def _add(u: str, v: str) -> None:
        if (u, v) not in seen_e:
            seen_e.add((u, v))
            edges.append(s.WorkflowEdgeDTO(id=f"e{len(edges)}", source=u, target=v))
            adj[u].append(v)
            indeg[v] += 1
    for a, b in pairs:
        ui, vi = a % n_cnt, b % n_cnt
        if not plant_cycle:
            if ui == vi: continue  # noqa: E701
            ui, vi = min(ui, vi), max(ui, vi)
        _add(nids[ui], nids[vi])
    if plant_cycle and not any(u == v for u, v in seen_e):
        _add(nids[-1], nids[0])
        _add(nids[0], nids[-1])
    q, vis, deg = [k for k, d in indeg.items() if d == 0], 0, dict(indeg)
    while q:
        vis += 1
        for nxt in adj[q.pop()]:
            deg[nxt] -= 1
            if deg[nxt] == 0: q.append(nxt)  # noqa: E701
    spec = s.WorkflowSpecDTO(nodes=nodes, edges=edges)
    if vis == n_cnt:
        validate_workflow_spec(spec)
    else:
        with pytest.raises(AppError):
            validate_workflow_spec(spec)

@pytest.mark.asyncio
async def test_inv_03(isolated_data_dir: Path) -> None:
    class FencingSM(pe.RuleBasedStateMachine):
        async def setup(self) -> None:
            self.settings = ct.make_settings(isolated_data_dir / f"gf_{time.monotonic_ns()}")
            self.db = Database(self.settings.db_path)
            await self.db.initialize()
            self.mgr = RuntimeManager(settings=self.settings, db=self.db, event_bus=EventBus(self.db), driver=MockColabDriver(), clock=ct.VirtualClock())  # noqa: E501
            await ct.seed_ready_runtime(self.db, runtime_id="rt_f", comfy_port=39210, tts_port=39211)  # noqa: E501
            self.gen, self.exp_status, self.exp_ep = 1, "ready", "ep_rt_f"
        async def teardown(self) -> None: await self.db.close()  # noqa: E704
        @pe.rule(st=pe.sampled_from(["bootstrapping", "ready"]))
        async def advance_gen(self, st: str) -> None:
            ep = f"ep_{self.gen + 1}"
            if await self.mgr.apply_status_update("rt_f", expected_generation=self.gen, new_status=st, endpoint_id=ep, bump_generation=True):  # type: ignore[arg-type]  # noqa: E501
                self.gen, self.exp_status, self.exp_ep = self.gen + 1, st, ep
        @pe.rule(lag=pe.integers(1, 5), bad=pe.sampled_from(["error", "stopped"]))
        async def stale_cb(self, lag: int, bad: str) -> None:
            if (sg := max(0, self.gen - lag)) < self.gen:
                assert not await self.mgr.apply_status_update("rt_f", expected_generation=sg, new_status=bad, endpoint_id="ep_stale", clear_ports=True)  # type: ignore[arg-type]  # noqa: E501
        @pe.invariant
        async def check_row(self) -> None:
            dto = await self.mgr.get_runtime("rt_f")
            assert dto is not None and (dto.generation, dto.status, dto.endpoint_id, dto.comfy_local_port) == (self.gen, self.exp_status, self.exp_ep, 39210)  # noqa: E501
    await FencingSM.run_async(steps=25, runs=30)

def test_inv_04(isolated_data_dir: Path) -> None:
    application = create_app(settings=ct.make_settings(isolated_data_dir))
    creds = {"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD}
    with TestClient(application) as tc:
        assert tc.post("/api/auth/login", json=creds).status_code == 200
        admin_sess = tc.cookies.get("cms_session") or ""
        r_usr = tc.post("/api/admin/users", headers={"Origin": "http://testserver"}, json={"username": "op_ws", "password": "operator-password-123", "role": "operator"})  # noqa: E501
        uid = r_usr.json()["id"]
        assert tc.post("/api/auth/login", json={"username": "op_ws", "password": "operator-password-123"}).status_code == 200  # noqa: E501
        op_sess = tc.cookies.get("cms_session") or ""
        tc.cookies.clear()
        now = utc_now_iso()
        with sqlite3.connect(application.state.db.db_path) as raw:
            raw.execute("INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,models_json,endpoint_id,comfy_local_port,idle_timeout_sec,hard_ceiling_sec,last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,vram_total_gb) VALUES ('rt_ws','W','L4','L4',0,'ready','[\"flux2-klein-4b\"]','ep',39215,1800,14400,?,?,?,1,1.94,8,22.5)", (now, now, now))  # noqa: E501
            raw.execute("UPDATE users SET is_active = 0 WHERE id = ?", (uid,))
            raw.commit()
        with pytest.raises(WebSocketDisconnect), tc.websocket_connect("/comfyui/rt_ws/ws", headers={"Cookie": f"cms_session={op_sess}"}):  # noqa: E501
            pass
        for origin in ("https://evil.example", "http://localhost:9999", "https://testserver"):
            with pytest.raises(WebSocketDisconnect), tc.websocket_connect("/comfyui/rt_ws/ws", headers={"Cookie": f"cms_session={admin_sess}", "Origin": origin}):  # noqa: E501
                pass
        with sqlite3.connect(application.state.db.db_path) as raw:
            raw.execute("UPDATE admin_sessions SET revoked_at = ?", (utc_now_iso(),))
            raw.commit()
        with pytest.raises(WebSocketDisconnect), tc.websocket_connect("/comfyui/rt_ws/ws", headers={"Cookie": f"cms_session={admin_sess}"}):  # noqa: E501
            pass

def test_inv_05(isolated_data_dir: Path) -> None:
    hits = 0
    def _spy(_req: httpx.Request) -> httpx.Response:
        nonlocal hits
        hits += 1
        return httpx.Response(200, json={"ok": True})
    application = create_app(settings=ct.make_settings(isolated_data_dir), deps={"comfy_proxy_transport": httpx.MockTransport(_spy)})  # noqa: E501
    with TestClient(application) as tc:
        assert tc.post("/api/auth/login", json={"username": ct.TEST_ADMIN_USERNAME, "password": ct.TEST_ADMIN_PASSWORD}).status_code == 200  # noqa: E501
        sess, now = tc.cookies.get("cms_session") or "", utc_now_iso()
        with sqlite3.connect(application.state.db.db_path) as raw:
            raw.execute("INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,models_json,endpoint_id,comfy_local_port,idle_timeout_sec,hard_ceiling_sec,last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,vram_total_gb) VALUES ('rt_p5','P','L4','L4',0,'ready','[\"flux2-klein-4b\"]','ep',39216,1800,14400,?,?,?,1,1.94,8,22.5)", (now, now, now))  # noqa: E501
            raw.commit()
        for sub in ("./cms_internal/telemetry", "a/../cms_internal/models/list", "%2e/cms_internal/x", "%2e%2e/cms_internal/x", "x/%2e%2e/CMS_INTERNAL/y", "cms_internal\\telemetry"):  # noqa: E501
            assert tc.get(f"/comfyui/rt_p5/{sub}").status_code == 403
            with pytest.raises(WebSocketDisconnect), tc.websocket_connect(f"/comfyui/rt_p5/{sub}", headers={"Cookie": f"cms_session={sess}"}):  # noqa: E501
                pass
        @pe.property_test(examples=80, pfx=pe.sampled_from(["./", "%2e/", "sub/../", "sub/%2e%2e/", "..%2f", "\\", ""]), case=pe.sampled_from(["cms_internal", "CMS_INTERNAL", "Cms_Internal"]), leaf=pe.sampled_from(["telemetry", "models/list", "models/download"]))  # noqa: E501
        def _fuzz(pfx: str, case: str, leaf: str) -> None:
            assert tc.get(f"/comfyui/rt_p5/{pfx}{case}/{leaf}").status_code == 403
        _fuzz()
        assert hits == 0

@pytest.mark.asyncio
async def test_inv_06(isolated_data_dir: Path) -> None:
    term = {"succeeded", "failed", "canceled"}
    class JobStateMachine(pe.RuleBasedStateMachine):
        async def setup(self) -> None:
            self.settings = ct.make_settings(isolated_data_dir / f"jsm_{time.monotonic_ns()}")
            self.db = Database(self.settings.db_path)
            await self.db.initialize()
            await ct.seed_ready_runtime(self.db, runtime_id="rt1")
            self.art = ArtifactStore(db=self.db, root_dir=self.settings.artifacts_dir, ttl_sec=self.settings.artifact_ttl_sec, max_total_bytes=self.settings.artifact_max_bytes)  # noqa: E501
            self.jq = JobQueue(settings=self.settings, db=self.db, event_bus=EventBus(self.db), artifact_store=self.art, app=FastAPI())  # noqa: E501
            self.jobs: list[str] = []
            self.locked: dict[str, str] = {}
        async def teardown(self) -> None: await self.db.close()  # noqa: E704
        async def _pick(self, slot: int) -> str:
            if not self.jobs: await self.enqueue()  # noqa: E701
            return self.jobs[slot % len(self.jobs)]
        @pe.rule()
        async def enqueue(self) -> None:
            dto = await self.jq.create_job_record(kind="image", model_id="flux2-klein-4b", runtime_id="rt1", api_key_id=None, prompt="p", params={})  # noqa: E501
            self.jobs.append(dto.id)
        @pe.rule(slot=pe.integers(0, 4))
        async def start(self, slot: int) -> None:
            jid = await self._pick(slot)
            async with self.db.write_transaction() as conn:
                await conn.execute("UPDATE jobs SET status='running', started_at=? WHERE id=? AND status='queued'", (utc_now_iso(), jid))  # noqa: E501
        @pe.rule(slot=pe.integers(0, 4))
        async def cancel(self, slot: int) -> None:
            jid = await self._pick(slot)
            self.locked.setdefault(jid, (await self.jq.cancel_job(jid)).status)
        @pe.rule(slot=pe.integers(0, 4))
        async def complete_with_bytes(self, slot: int) -> None:
            jid = await self._pick(slot)
            dto, _ = await self.jq.complete_job_with_bytes(job_id=jid, data=ct.make_png(), filename="o.png", mime_type="image/png")  # noqa: E501
            if dto.status in term: self.locked.setdefault(jid, dto.status)  # noqa: E701
        @pe.rule(slot=pe.integers(0, 4))
        async def fail(self, slot: int) -> None:
            jid = await self._pick(slot)
            dto = await self.jq.fail_job(job_id=jid, error_code="err", error_message="boom")
            if dto.status in term: self.locked.setdefault(jid, dto.status)  # noqa: E701
        @pe.invariant
        async def check_absorbing(self) -> None:
            for jid, exp in self.locked.items():
                cur = await self.jq.get_job(jid, for_admin=True)
                assert cur is not None and cur.status == exp
                if exp in {"canceled", "failed"}: assert cur.artifact_id is None  # noqa: E701
            adir = self.settings.artifacts_dir
            files = [p for p in adir.rglob("*") if p.is_file()] if adir.exists() else []
            async with self.db.connection() as conn:
                c = await conn.execute("SELECT COUNT(*) FROM artifacts")
                row = await c.fetchone()
                await c.close()
            assert len(files) == int(row[0])
    await JobStateMachine.run_async(steps=25, runs=30)

@pytest.mark.asyncio
async def test_inv_07(isolated_data_dir: Path) -> None:
    class RuntimeHealStateMachine(pe.RuleBasedStateMachine):
        async def setup(self) -> None:
            self.settings = ct.make_settings(isolated_data_dir / f"rh_{time.monotonic_ns()}")
            self.db = Database(self.settings.db_path)
            await self.db.initialize()
            self.clock, self.drv = ct.VirtualClock(), MockColabDriver()
            self.mgr = RuntimeManager(settings=self.settings, db=self.db, event_bus=EventBus(self.db), driver=self.drv, clock=self.clock)  # noqa: E501
            spec = s.ModelSpecDTO(id="custom-eph", display_name="Eph", kind="image", engine="comfyui", precision="bf16", vram_gb=6.0, cold_start_eta_sec=10, compatible_gpus=["L4"], license_name="MIT", license_tier="permissive", description="t")  # noqa: E501
            async with self.db.write_transaction() as conn:
                await conn.execute("INSERT INTO custom_models (id,spec_json,source,updated_at) VALUES (?,?,'custom',?)", ("custom-eph", spec.model_dump_json(), utc_now_iso()))  # noqa: E501
            dto = await self.mgr.launch_runtime(s.RuntimeLaunchRequest(gpu_type="L4", models=["custom-eph"], instance_mode="single", keep_alive_policy="auto_respawn", max_daily_respawns=2))  # noqa: E501
            self.rid = dto.id
            await self._drain()
        async def teardown(self) -> None:
            await self.mgr.shutdown()
            await self.db.close()
        async def _drain(self) -> None:
            for t in list(self.mgr._lifecycle_tasks.values()):
                with contextlib.suppress(Exception): await asyncio.wait_for(t, timeout=2.0)  # noqa: E701
        @pe.rule()
        async def drop_and_heal(self) -> None:
            if (cur := await self.mgr.get_runtime(self.rid)) and cur.endpoint_id:
                await self.drv.stop(endpoint_id=cur.endpoint_id)
            await self.mgr.check_and_heal_runtimes()
            await self._drain()
        @pe.rule()
        async def delete_model_and_heal(self) -> None:
            async with self.db.write_transaction() as conn:
                await conn.execute("DELETE FROM custom_models WHERE id = 'custom-eph'")
            await self.drop_and_heal()
        @pe.rule()
        async def advance_24h_and_reap(self) -> None:
            self.clock.advance(86500.0)
            await self.mgr.check_and_heal_runtimes()
            await self._drain()
            await self.mgr.reap_expired_runtimes()
        @pe.invariant
        async def check_clean(self) -> None:
            await self._drain()
            dto = await self.mgr.get_runtime(self.rid)
            assert dto is not None
            if dto.status == "provisioning": assert dto.consecutive_failures > 0  # noqa: E701
            if dto.status in {"error", "stopped"}:
                assert dto.comfy_local_port is None and dto.tts_local_port is None
                async with self.db.write_transaction() as c:
                    assert len(await self.mgr.port_pool.get_in_use_ports_in_tx(c)) == 0
    await RuntimeHealStateMachine.run_async(steps=25, runs=30)
    s2 = ct.make_settings(isolated_data_dir / "roll24")
    db2, clk, drv2 = Database(s2.db_path), ct.VirtualClock(), MockColabDriver()
    await db2.initialize()
    mgr2 = RuntimeManager(settings=s2, db=db2, event_bus=EventBus(db2), driver=drv2, clock=clk)
    try:
        rt = await mgr2.launch_runtime(s.RuntimeLaunchRequest(gpu_type="L4", models=["flux2-klein-4b"], keep_alive_policy="auto_respawn", max_daily_respawns=2))  # noqa: E501
        for _ in range(2):
            for _ in range(40):
                if (c := await mgr2.get_runtime(rt.id)) and c.status == "ready": break  # noqa: E701
                await asyncio.sleep(0.01)
            c = await mgr2.get_runtime(rt.id)
            assert c is not None and c.endpoint_id is not None
            await drv2.stop(endpoint_id=c.endpoint_id)
            await mgr2.check_and_heal_runtimes()
        for _ in range(40):
            if (c := await mgr2.get_runtime(rt.id)) and c.status == "ready": break  # noqa: E701
            await asyncio.sleep(0.01)
        assert (await mgr2.get_runtime(rt.id)).respawn_count == 2  # type: ignore[union-attr]
        clk.advance(86405.0)
        c3 = await mgr2.get_runtime(rt.id)
        assert c3 is not None and c3.endpoint_id is not None
        await drv2.stop(endpoint_id=c3.endpoint_id)
        await mgr2.check_and_heal_runtimes()
        for _ in range(40):
            if (c4 := await mgr2.get_runtime(rt.id)) and c4.status == "ready": break  # noqa: E701
            await asyncio.sleep(0.01)
        c4 = await mgr2.get_runtime(rt.id)
        assert c4 is not None and c4.status == "ready" and c4.respawn_count == 1
    finally:
        await mgr2.shutdown()
        await db2.close()

@pytest.mark.asyncio
async def test_inv_08(app: FastAPI) -> None:
    db: Database = app.state.db
    await ct.seed_ready_runtime(db, models=["flux2-klein-4b", "wan-2.2-5b", "kokoro-82m"])
    async with db.connection() as rconn:
        cur = await rconn.execute("PRAGMA query_only;")
        assert int((await cur.fetchone())[0]) == 1
        await cur.close()
    tr = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as adm:
        await ct.login_admin(adm)
        key_5 = await ct.create_api_key(adm, "five-rpm", rpm_limit=5)
        async with db.connection() as kconn:
            kcur = await kconn.execute("SELECT id FROM api_keys WHERE name = 'five-rpm' LIMIT 1")
            krow = await kcur.fetchone()
            await kcur.close()
            key_5_id = str(krow["id"]) if krow is not None else None
        job = await app.state.job_queue.create_job_record(kind="video", model_id="wan-2.2-5b", runtime_id="rt_ready_test_01", api_key_id=key_5_id, prompt="poll", params={})  # noqa: E501
        snap0, bh = ct.sqlite_data_version(db.db_path), {"Authorization": f"Bearer {key_5}"}
        for _ in range(100):
            assert (await adm.get(f"/v1/videos/{job.id}", headers=bh)).status_code == 200
        assert ct.sqlite_data_version(db.db_path) == snap0
        targets = [("/v1/models", True), (f"/v1/videos/{job.id}", True), ("/api/admin/catalog", False), ("/api/admin/runtimes", False), ("/api/admin/keys/secrets", False)]  # noqa: E501
        @pe.property_test(examples=80, m=pe.sampled_from(["GET", "HEAD", "OPTIONS"]), tgt=pe.sampled_from(targets))  # noqa: E501
        async def _fuzz(m: str, tgt: tuple[str, bool]) -> None:
            b = ct.sqlite_data_version(db.db_path)
            assert (await adm.request(m, tgt[0], headers=bh if tgt[1] else None)).status_code < 500
            assert ct.sqlite_data_version(db.db_path) == b
        await _fuzz()

_PORT_COLS = ("comfy_local_port", "tts_local_port", "llm_local_port")
_ACTIVE_RT_STATUSES = ("provisioning", "bootstrapping", "ready", "stopping")


def _insert_rt_sql() -> str:
    return (
        "INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,models_json,"
        "comfy_local_port,tts_local_port,llm_local_port,idle_timeout_sec,hard_ceiling_sec,"
        "last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,vram_total_gb) "
        "VALUES (?,'T','G4','G4',0,?,'[]',?,?,?,1800,14400,?,?,?,1,10.05,0,96.0)"
    )


async def _assert_active_ports_pairwise_disjoint(db: Database) -> list[int]:
    ph = ",".join("?" for _ in _ACTIVE_RT_STATUSES)
    async with db.connection() as conn:
        cur = await conn.execute(
            f"SELECT comfy_local_port, tts_local_port, llm_local_port "
            f"FROM runtimes WHERE status IN ({ph})",
            _ACTIVE_RT_STATUSES,
        )
        rows = await cur.fetchall()
        await cur.close()
    ports = [int(r[col]) for r in rows for col in _PORT_COLS if r[col] is not None]
    assert len(ports) == len(set(ports)), f"Active port collision detected: {ports}"
    return ports


@pytest.mark.asyncio
async def test_inv_09(isolated_data_dir: Path) -> None:
    db = Database(ct.make_settings(isolated_data_dir).db_path)
    await db.initialize()
    try:
        now = utc_now_iso()
        sql = _insert_rt_sql()
        base_ports = (39220, 39221, 39222)
        async with db.write_transaction() as c:
            await c.execute(sql, ("rt_base", "ready", *base_ports, now, now, now))

        # (a) Intra-row collisions on INSERT & UPDATE for all active statuses and 3 column pairs.
        intra_pairs = ((0, 1), (0, 2), (1, 2))
        for st in _ACTIVE_RT_STATUSES:
            for i, j in intra_pairs:
                ports: list[int | None] = [39230, 39231, 39232]
                ports[j] = ports[i]
                rid = f"rt_intra_{st}_{i}_{j}"
                with pytest.raises(sqlite3.IntegrityError):
                    async with db.write_transaction() as c:
                        await c.execute(sql, (rid, st, *ports, now, now, now))
                async with db.write_transaction() as c:
                    await c.execute(sql, (rid, "stopped", 39230, 39231, 39232, now, now, now))
                try:
                    with pytest.raises(sqlite3.IntegrityError):
                        async with db.write_transaction() as c:
                            await c.execute(
                                f"UPDATE runtimes SET status=?, {_PORT_COLS[j]}=? WHERE id=?",
                                (st, 39230 + i, rid),
                            )
                finally:
                    async with db.write_transaction() as c:
                        await c.execute("DELETE FROM runtimes WHERE id=?", (rid,))

        # (b) Cross-row collisions across all 9 (target_col, base_col) pairs on INSERT & UPDATE.
        for dst_idx, dst_col in enumerate(_PORT_COLS):
            for src_idx, src_val in enumerate(base_ports):
                ins_ports: list[int | None] = [None, None, None]
                ins_ports[dst_idx] = src_val
                rid = f"rt_cross_{dst_idx}_{src_idx}"
                with pytest.raises(sqlite3.IntegrityError):
                    async with db.write_transaction() as c:
                        await c.execute(sql, (rid, "ready", *ins_ports, now, now, now))
                async with db.write_transaction() as c:
                    await c.execute(sql, (rid, "stopped", 39235, 39236, 39237, now, now, now))
                try:
                    with pytest.raises(sqlite3.IntegrityError):
                        async with db.write_transaction() as c:
                            await c.execute(
                                f"UPDATE runtimes SET status='ready', {dst_col}=? WHERE id=?",
                                (src_val, rid),
                            )
                finally:
                    async with db.write_transaction() as c:
                        await c.execute("DELETE FROM runtimes WHERE id=?", (rid,))

        # (c) Stopped/error runtimes holding ports must not block active reuse or PortPool.
        pool = PortPool(db, port_start=39220, port_end=39229)
        for dead_st, idx in (("stopped", 1), ("error", 2)):
            dead_id = f"rt_dead_{dead_st}"
            dead_ports = (39223 + idx * 3, 39224 + idx * 3, 39225 + idx * 3)
            async with db.write_transaction() as c:
                await c.execute(sql, (dead_id, dead_st, *dead_ports, now, now, now))
            reuse_id = f"rt_reuse_{dead_st}"
            async with db.write_transaction() as c:
                await c.execute(
                    sql, (reuse_id, "provisioning", dead_ports[2], dead_ports[0], dead_ports[1],
                          now, now, now),
                )
            async with db.write_transaction() as c:
                allocated = await pool.allocate_engine_ports_in_tx(
                    c, need_comfy=True, need_tts=True, need_llm=True
                )
            assert len(set(allocated)) == 3 and all(p not in dead_ports for p in allocated)
            async with db.write_transaction() as c:
                await c.execute("DELETE FROM runtimes WHERE id IN (?, ?)", (dead_id, reuse_id))
        await _assert_active_ports_pairwise_disjoint(db)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_inv_09_three_column_port_state_property(isolated_data_dir: Path) -> None:
    db = Database(ct.make_settings(isolated_data_dir).db_path)
    await db.initialize()
    pool = PortPool(db, port_start=39200, port_end=39249)
    sql = _insert_rt_sql()
    op_strat = pe.tuples(
        pe.sampled_from(["alloc_ins", "toggle_status", "upd_port", "inject_intra", "inject_cross"]),
        pe.sampled_from(_ACTIVE_RT_STATUSES),
        pe.integers(0, 7),
        pe.integers(0, 2),
        pe.integers(0, 2),
        pe.integers(39200, 39249),
    )

    @pe.property_test(
        examples=50,
        ops=pe.lists(op_strat, min_size=6, max_size=16),
    )
    async def _run_sequence(ops: list[tuple[str, str, int, int, int, int]]) -> None:
        async with db.write_transaction() as c:
            await c.execute("DELETE FROM runtimes")
        tracked: list[str] = []
        seq = 0
        for kind, act_st, mask, c1, c2, rand_port in ops:
            now = utc_now_iso()
            if kind == "alloc_ins":
                nc, nt, nl = bool(mask & 1), bool(mask & 2), bool(mask & 4)
                if not (nc or nt or nl):
                    nc = True
                rid = f"rt_p_{seq}"
                seq += 1
                async with db.write_transaction() as c:
                    ports = await pool.allocate_engine_ports_in_tx(
                        c, need_comfy=nc, need_tts=nt, need_llm=nl
                    )
                    await c.execute(sql, (rid, act_st, *ports, now, now, now))
                tracked.append(rid)
            elif kind == "toggle_status" and tracked:
                rid = tracked[mask % len(tracked)]
                target_st = "stopped" if (mask & 1) else ("error" if (mask & 2) else act_st)
                try:
                    async with db.write_transaction() as c:
                        await c.execute(
                            "UPDATE runtimes SET status=?, updated_at=? WHERE id=?",
                            (target_st, now, rid),
                        )
                except sqlite3.IntegrityError:
                    assert target_st in _ACTIVE_RT_STATUSES
            elif kind == "upd_port" and tracked:
                rid = tracked[mask % len(tracked)]
                col = _PORT_COLS[c1]
                active_ports = set(await _assert_active_ports_pairwise_disjoint(db))
                async with db.connection() as rconn:
                    cur = await rconn.execute("SELECT status FROM runtimes WHERE id=?", (rid,))
                    rrow = await cur.fetchone()
                    await cur.close()
                is_active = rrow is not None and rrow["status"] in _ACTIVE_RT_STATUSES
                if is_active and rand_port in active_ports:
                    try:
                        async with db.write_transaction() as c:
                            await c.execute(
                                f"UPDATE runtimes SET {col}=? WHERE id=?", (rand_port, rid)
                            )
                    except sqlite3.IntegrityError:
                        pass
                else:
                    async with db.write_transaction() as c:
                        await c.execute(f"UPDATE runtimes SET {col}=? WHERE id=?", (rand_port, rid))
            elif kind == "inject_intra":
                col_a, col_b = c1, (c1 + 1 + (c2 % 2)) % 3
                p_list: list[int | None] = [39240, 39241, 39242]
                p_list[col_b] = p_list[col_a]
                with pytest.raises(sqlite3.IntegrityError):
                    async with db.write_transaction() as c:
                        await c.execute(sql, (f"rt_bad_{seq}", act_st, *p_list, now, now, now))
                seq += 1
            elif kind == "inject_cross":
                active_ports = await _assert_active_ports_pairwise_disjoint(db)
                if active_ports:
                    clash_port = active_ports[mask % len(active_ports)]
                    p_list = [None, None, None]
                    p_list[c1] = clash_port
                    with pytest.raises(sqlite3.IntegrityError):
                        async with db.write_transaction() as c:
                            await c.execute(sql, (f"rt_x_{seq}", act_st, *p_list, now, now, now))
                    seq += 1
            await _assert_active_ports_pairwise_disjoint(db)

    try:
        await _run_sequence()
    finally:
        await db.close()

@pytest.mark.asyncio
async def test_inv_10(isolated_data_dir: Path) -> None:
    settings = ct.make_settings(isolated_data_dir)
    db = Database(settings.db_path)
    await db.initialize()
    astore = StudioAssetStore(db=db, settings=settings)
    jstore = ArtifactStore(db=db, root_dir=settings.artifacts_dir, ttl_sec=settings.artifact_ttl_sec, max_total_bytes=settings.artifact_max_bytes)  # noqa: E501
    try:
        @asynccontextmanager
        async def _boom_tx() -> Any:
            raise RuntimeError("simulated_db_commit_failure")
            yield  # pragma: no cover
        with patch.object(db, "write_transaction", side_effect=_boom_tx):
            with pytest.raises(RuntimeError, match="simulated_db_commit_failure"):
                await astore.save_bytes(ct.make_png(), title="x", source="upload")
            with pytest.raises(RuntimeError, match="simulated_db_commit_failure"):
                await jstore.store_bytes(job_id="job_tx_fail", data=ct.make_png(), filename="x.png", mime_type="image/png")  # noqa: E501
        for d in (settings.studio_assets_dir, settings.artifacts_dir):
            assert ([p for p in d.rglob("*") if p.is_file()] if d.exists() else []) == []
    finally:
        await db.close()
    bridge = _load_bridge_module()
    kinds = ["loopback", "rfc10", "rfc172", "rfc192", "link_local", "cgnat", "v6_local"]
    @pe.property_test(examples=80, kind=pe.sampled_from(kinds), a=pe.integers(0, 255), b=pe.integers(1, 254))  # noqa: E501
    def _fuzz_ssrf(kind: str, a: int, b: int) -> None:
        ip = {"loopback": f"127.{a}.{b}.1", "rfc10": f"10.{a}.{b}.1", "rfc172": f"172.{16 + (a % 16)}.{b}.1", "rfc192": f"192.168.{a}.{b}", "link_local": f"169.254.{a}.{b}", "cgnat": f"100.{64 + (a % 64)}.{b}.1", "v6_local": "::1" if a % 2 == 0 else "fe80::1"}[kind]  # noqa: E501
        with patch.object(bridge.socket, "getaddrinfo", return_value=[(2, 1, 6, "", (ip, 443))]), pytest.raises(ValueError):  # noqa: E501
            bridge.validate_and_resolve_public_url("https://models.example.org/w.safetensors")
    _fuzz_ssrf()
    calls = 0
    def _rebind_dns(_host: str, port: int, **_kw: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        return [(2, 1, 6, "", ("93.184.216.34" if calls == 1 else "127.0.0.1", port))]
    dialed: list[tuple[tuple[str, int], str]] = []
    ctx = MagicMock()
    ctx.wrap_socket.side_effect = lambda sk, server_hostname=None: dialed.append((sk, server_hostname)) or MagicMock()  # noqa: E501
    with patch.object(bridge.socket, "getaddrinfo", side_effect=_rebind_dns), patch.object(bridge.socket, "create_connection", side_effect=lambda addr, *_a: addr):  # noqa: E501
        _, host, port, pinned = bridge.validate_and_resolve_public_url("https://huggingface.co/m.safetensors")  # noqa: E501
        bridge._PinnedHTTPSConnection(host, port=port, pinned_ip=pinned, original_host=host, context=ctx).connect()  # noqa: E501
        assert dialed == [(("93.184.216.34", 443), "huggingface.co")] and calls == 1
        req = urllib.request.Request("https://huggingface.co/m.safetensors")
        with pytest.raises(ValueError):
            bridge.PinnedRedirectHandler().redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data")  # noqa: E501

@pytest.mark.asyncio
async def test_sqlite_persistent_pool_speedup_and_readonly_guard(isolated_data_dir: Path) -> None:
    db = Database(isolated_data_dir / "pool_bench.db")
    await db.initialize()
    try:
        async with db.write_transaction() as wconn:
            await wconn.execute("INSERT INTO settings_kv (key,value_json,updated_at) VALUES ('b','{\"ok\":1}',?)", (utc_now_iso(),))  # noqa: E501
        with pytest.raises((sqlite3.OperationalError, sqlite3.DatabaseError)):
            async with db.connection() as rconn:
                await rconn.execute("INSERT INTO settings_kv (key,value_json,updated_at) VALUES ('x','{}','now')")  # noqa: E501
        async with db.connection() as rconn:
            c = await rconn.execute("SELECT value_json FROM settings_kv WHERE key = 'b'")
            await c.fetchone()
            await c.close()
        t0 = time.perf_counter()
        for _ in range(200):
            async with db.connection() as rconn:
                c = await rconn.execute("SELECT value_json FROM settings_kv WHERE key = 'b'")
                row = await c.fetchone()
                await c.close()
                assert row is not None and row[0] == '{"ok":1}'
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0, f"Expected 200 pooled reads < 100ms, got {elapsed_ms:.2f}ms"
    finally:
        await db.close()
