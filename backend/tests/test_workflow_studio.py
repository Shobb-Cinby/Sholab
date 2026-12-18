"""Comprehensive unit and ASGI integration tests for Slice W3 (General Workflow Studio)."""

from __future__ import annotations

import asyncio
import copy
import json
import math
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI

import tests.conftest as cf
from app.adapters.comfy_client import apply_comfy_param_bindings
from app.adapters.mock_inference import generate_mock_png
from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.errors import AppError
from app.main import create_app
from app.schemas import RuntimeLaunchRequest, WorkflowNodeDTO

AW, VW = "/api/admin/workflows", "/v1/workflows"
T_CMP, T_AV, T_COMFY = "tpl-t2i-compare", "tpl-av-narrated-short", "tpl-custom-comfy-api"

def _err(r: httpx.Response, status: int, code: str) -> None:
    assert r.status_code == status and r.json()["error"]["code"] == code

def _app(d: Path, deps: Any = None, **kw: Any) -> FastAPI:
    return create_app(settings=cf.make_settings(d, **kw), deps=deps)

def _adm(app: FastAPI) -> Any:
    return cf.login_as(app, cf.TEST_ADMIN_USERNAME, cf.TEST_ADMIN_PASSWORD)

async def _seed(app: FastAPI, rid: str, models: list[str] | None = None, **kw: Any) -> None:
    await cf.seed_ready_runtime(cast(Database, app.state.db), runtime_id=rid, models=models, **kw)

async def _pub(ac: httpx.AsyncClient, wid: str = T_CMP) -> dict[str, Any]:
    r = await ac.post(f"{AW}/{wid}/publish", json={"is_published": True})
    assert r.status_code == 200
    return r.json()  # type: ignore[no-any-return]

async def _up_png(ac: httpx.AsyncClient, url: str = "/api/admin/assets/upload", **kw: Any) -> str:
    r = await ac.post(url, files={"file": ("r.png", generate_mock_png("r"), "image/png")}, **kw)
    assert r.status_code == 201, r.text
    return str(r.json()["id"])

async def _run_ok(ac: httpx.AsyncClient, path: str, inp: dict[str, Any],
                  hdrs: dict[str, str] | None = None) -> dict[str, Any]:
    r = await ac.post(path, headers=hdrs, json={"inputs": inp})
    assert r.status_code == 202, r.text
    done = await cf.poll_until_terminal(ac, r.json()["poll_url"], headers=hdrs)
    assert done["status"] == "succeeded", done
    return done

async def _mk_user(ac: httpx.AsyncClient, u: str, p: str, rl: str) -> None:
    r = await ac.post("/api/admin/users", json={"username": u, "password": p, "role": rl})
    assert r.status_code == 201

async def _assert_immutable(ac: httpx.AsyncClient, wid: str = T_CMP) -> None:
    for req in (ac.put(f"{AW}/{wid}", json={"name": "Tampered"}), ac.delete(f"{AW}/{wid}")):
        _err(await req, 403, "builtin_workflow_immutable")

@pytest.mark.asyncio
async def test_builtin_templates_seeded_immutable_clone_and_dag_validation(
    admin_client: httpx.AsyncClient) -> None:
    ac = admin_client
    by_id = {w["id"]: w for w in (await ac.get(AW)).json()["items"]}
    exp = {T_CMP, "tpl-i2i-remix", "tpl-t2i-to-i2v", T_AV, T_COMFY}
    assert exp.issubset(by_id)
    assert all(by_id[t]["is_builtin"] and not by_id[t]["is_published"] for t in exp)
    await _assert_immutable(ac)
    cl = (await ac.post(AW, json={"name": "克隆", "clone_from_id": T_CMP})).json()
    assert not cl["is_builtin"] and cl["version"] == 1
    assert cl["required_models"] == ["flux2-klein-4b"]
    upd = await ac.put(f"{AW}/{cl['id']}", json={"name": "v2", "description": "u"})
    assert upd.status_code == 200 and upd.json()["version"] == 2 and upd.json()["name"] == "v2"
    assert (await ac.delete(f"{AW}/{cl['id']}")).status_code == 204
    nd = lambda i, t: {"id": i, "type": t, "label": i}  # noqa: E731
    ed = lambda i, s, t: {"id": i, "source": s, "target": t}  # noqa: E731
    cyc_s = {"nodes": [nd("a", "input_text"), nd("b", "output")],
             "edges": [ed("1", "a", "b"), ed("2", "b", "a")]}
    _err(await ac.post(AW, json={"name": "Cyc", "spec": cyc_s}), 400, "workflow_cycle_detected")
    c_wf = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "hi", "clip": ["4", 1]}}}
    bn = {"id": "c", "type": "custom_comfy_api", "label": "C", "comfy_workflow_json": c_wf,
          "param_bindings": {"6.clip": "{{inputs.prompt}}"}}
    bad = await ac.post(AW, json={"name": "Bad", "spec": {"nodes": [bn], "edges": []}})
    _err(bad, 400, "invalid_param_binding")

@pytest.mark.asyncio
async def test_launch_plan_and_av_narrated_short_produces_4_persistent_assets(
    app: FastAPI, admin_client: httpx.AsyncClient) -> None:
    ac, av_m = admin_client, {"flux2-klein-4b", "wan-2.2-5b", "kokoro-82m"}
    p_off = (await ac.post(f"{AW}/{T_AV}/launch-plan")).json()
    assert not p_off["all_ready"] and set(p_off["missing_models"]) == av_m
    rec = p_off["recommended_launches"]
    assert len(rec) == 1 and rec[0]["instance_mode"] == "multi" and set(rec[0]["models"]) == av_m
    p_c = (await ac.post(f"{AW}/{T_COMFY}/launch-plan")).json()
    assert p_c["needs_comfy_runtime"]
    assert p_c["recommended_launches"][0]["instance_mode"] == "standalone_comfy"
    await _seed(app, "rt_av", list(av_m))
    p_on = (await ac.post(f"{AW}/{T_AV}/launch-plan")).json()
    assert p_on["all_ready"] and p_on["recommended_launches"] == []
    inp = {"visual_prompt": "s", "motion_prompt": "o", "narration_text": "Hi.", "duration_sec": 4}
    done = await _run_ok(ac, f"{AW}/{T_AV}/run", inp)
    rid = done["id"]
    assert done["progress"] == 100.0 and len(done["output_asset_ids"]) == 1
    assert done["output_assets"][0]["kind"] == "video"
    items = (await ac.get("/api/admin/assets", params={"workflow_run_id": rid})).json()["items"]
    by_s = {a["step_id"]: a for a in items}
    assert {k: v["kind"] for k, v in by_s.items()} == {
        "keyframe": "image", "silent_video": "video", "voiceover": "audio", "final_mux": "video"}
    dl = await ac.get(by_s["final_mux"]["content_url"])
    assert dl.status_code == 200 and dl.headers.get("x-content-type-options") == "nosniff"
    assert dl.content[4:8] == b"ftyp"
    assert not (cast(Settings, app.state.settings).data_dir / ".tmp" / f"wf_{rid}").exists()

@pytest.mark.asyncio
async def test_compare_and_i2i_remix_templates(
    app: FastAPI, admin_client: httpx.AsyncClient) -> None:
    ac = admin_client
    await _seed(app, "rt_cmp", ["flux2-klein-4b"])
    cmp_d = await _run_ok(ac, f"{AW}/{T_CMP}/run", {"prompt": "vase", "seed": 100})
    st = {s["node_id"]: s for s in cmp_d["steps"]}
    assert st["img_a"]["asset_id"] != st["img_b"]["asset_id"]
    assert set(st["cmp"]["compare_asset_ids"]) == {st["img_a"]["asset_id"], st["img_b"]["asset_id"]}
    ref_id = await _up_png(ac, data={"title": "Reference Image"})
    rm_d = await _run_ok(ac, f"{AW}/tpl-i2i-remix/run", {"ref_image": ref_id, "prompt": "oil"})
    rs = {s["node_id"]: s for s in rm_d["steps"]}
    assert rs["cmp"]["compare_asset_ids"] == [ref_id, rs["remix"]["asset_id"]]

def test_apply_comfy_param_bindings_security_guards() -> None:
    tpl: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "default", "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 42, "cfg": 7.0, "positive": ["6", 0]}},
        "10": {"class_type": "LoadImage", "inputs": {"image": "init.png"}}}
    snap = copy.deepcopy(tpl)
    b_map = {"6.text": "{{inputs.prompt}}", "3.cfg": "{{inputs.cfg}}", "10.image": "{{inputs.img}}"}
    inp = {"prompt": "clean", "cfg": 3.5, "img": "up.png", "4.ckpt_name": "evil.safetensors"}
    b = apply_comfy_param_bindings(tpl, b_map, {"inputs": inp})
    assert tpl == snap and b["6"]["inputs"]["text"] == "clean" and b["3"]["inputs"]["cfg"] == 3.5
    assert b["10"]["inputs"]["image"] == "up.png"
    assert b["4"]["inputs"]["ckpt_name"] == "base.safetensors"
    bad = [
        ("6.text", "prompt", ["99", 0]), ("6.text", "prompt", "A" * 16001),
        ("3.cfg", "cfg", math.nan), ("3.cfg", "cfg", math.inf), ("3.cfg", "cfg", -math.inf),
        ("10.image", "img", "../secret.png"), ("10.image", "img", "sub/file.png"),
        ("10.image", "img", "sub\\file.png"), ("10.image", "img", "bad\x00.png")]
    for bk, ik, val in bad:
        with pytest.raises(AppError) as exc:
            apply_comfy_param_bindings(tpl, {bk: f"{{{{inputs.{ik}}}}}"}, {"inputs": {ik: val}})
        assert exc.value.status_code == 400 and exc.value.code == "invalid_workflow_input"

@pytest.mark.asyncio
async def test_custom_comfy_api_api_guard_and_real_transport_execution(
    isolated_data_dir: Path) -> None:
    uploads, prompts = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/upload/image":
            uploads.append(p)
            return httpx.Response(200, json={"name": "uploaded_ref_123.png"})
        if p == "/prompt":
            prompts.append(json.loads(req.content.decode("utf-8"))["prompt"])
            return httpx.Response(200, json={"prompt_id": "pmt_real_01"})
        img = {"filename": "out.png", "subfolder": "", "type": "output"}
        if p == "/history/pmt_real_01":
            return httpx.Response(200, json={"pmt_real_01": {"outputs": {"9": {"images": [img]}}}})
        if p == "/view":
            hdr = {"content-type": "image/png"}
            return httpx.Response(200, content=generate_mock_png("real"), headers=hdr)
        return httpx.Response(404)

    deps = {"comfy_transport": httpx.MockTransport(handler)}
    app = _app(isolated_data_dir, deps, driver_mode="real")
    async with app.router.lifespan_context(app):
        await _seed(app, "rt_sa", [], gpu_type="L4", instance_mode="standalone_comfy",
                    comfy_port=39221, tts_port=None)
        async with _adm(app) as ac:
            _err(await ac.post(f"{AW}/{T_COMFY}/run", json={"inputs": {"prompt": ["99", 0]}}),
                 400, "invalid_workflow_input")
            ref_id = await _up_png(ac)
            await _run_ok(ac, f"{AW}/{T_COMFY}/run", {"prompt": "neon cyber", "ref_image": ref_id})
            assert len(uploads) == 1 and len(prompts) == 1
            assert prompts[0]["6"]["inputs"]["text"] == "neon cyber"

@pytest.mark.asyncio
async def test_activity_heartbeat_prevents_idle_reap_during_long_step(
    isolated_data_dir: Path) -> None:
    clock, started, allow = cf.VirtualClock(), asyncio.Event(), asyncio.Event()

    async def slow_hook(_run_id: str, node: WorkflowNodeDTO, _rt: Any) -> None:
        if node.id == "img_a":
            started.set()
            await allow.wait()

    deps = {"clock": clock, "colab_driver": MockColabDriver(), "inline_lifecycle": True,
            "workflow_step_hook": slow_hook}
    app = _app(isolated_data_dir, deps, workflow_heartbeat_sec=0.05, default_idle_timeout_sec=120)
    async with app.router.lifespan_context(app):
        rm = cast(RuntimeManager, app.state.runtime_manager)
        rt = await rm.launch_runtime(RuntimeLaunchRequest(
            gpu_type="T4", models=["flux2-klein-4b"], idle_timeout_sec=120))
        async with _adm(app) as ac:
            r = await ac.post(f"{AW}/{T_CMP}/run", json={"inputs": {"prompt": "hb"}})
            assert r.status_code == 202
            await asyncio.wait_for(started.wait(), timeout=2.0)
            for _ in range(3):
                clock.advance(50.0)
                await asyncio.sleep(0.08)
                await rm.reap_expired_runtimes()
                assert (await rm.get_runtime(rt.id)).status == "ready"
            allow.set()
            assert (await cf.poll_until_terminal(ac, r.json()["poll_url"]))["status"] == "succeeded"

@pytest.mark.asyncio
async def test_crash_recovery_reconciles_stale_runs_and_sweeps_tmp(
    isolated_data_dir: Path) -> None:
    app1 = _app(isolated_data_dir)
    async with app1.router.lifespan_context(app1), _adm(app1) as ac:
        await _pub(ac)
    now = utc_now_iso()
    sql = ("INSERT INTO workflow_runs (id, workflow_id, workflow_name, workflow_version, "
           "triggered_by_kind, triggered_by_subject, status, progress, inputs_json, "
           "spec_snapshot_json, steps_json, output_asset_ids_json, created_at, started_at) VALUES "
           "('wfr_crashed_001', 'tpl-t2i-compare', '文生图双路对比', 1, 'admin', 'admin', "
           "'running', 50.0, '{}', '{}', '[]', '[]', ?, ?)")
    async with Database(cf.make_settings(isolated_data_dir).db_path).write_transaction() as conn:
        await conn.execute(sql, (now, now))
    stale = isolated_data_dir / ".tmp" / "wf_crashed_001"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "orphan.mp4").write_bytes(b"stale")
    app2 = _app(isolated_data_dir)
    async with app2.router.lifespan_context(app2):
        assert not stale.exists()
        async with _adm(app2) as ac:
            r = (await ac.get(f"{AW}/runs/wfr_crashed_001")).json()
            assert r["status"] == "failed" and r["error_code"] == "server_restarted"
            assert r["finished_at"]
            assert (await ac.get(f"{AW}/{T_CMP}")).json()["is_published"] is True

@pytest.mark.asyncio
async def test_v1_production_api_security_isolation_and_zero_get_writes(
    isolated_data_dir: Path) -> None:
    driver, prov_calls = MockColabDriver(), 0
    orig_prov = driver.provision

    async def tracked_prov(*a: Any, **kw: Any) -> Any:
        nonlocal prov_calls
        prov_calls += 1
        return await orig_prov(*a, **kw)

    driver.provision = tracked_prov  # type: ignore[method-assign]
    app = _app(isolated_data_dir, {"colab_driver": driver})
    async with app.router.lifespan_context(app), _adm(app) as ac:
        db = cast(Database, app.state.db)
        ka, kb = await cf.create_api_key(ac, "k-a"), await cf.create_api_key(ac, "k-b")
        ha, hb = {"Authorization": f"Bearer {ka}"}, {"Authorization": f"Bearer {kb}"}
        await _mk_user(ac, "wf_v", "viewer-password-123", "viewer")
        await _mk_user(ac, "wf_op", "operator-password-123", "operator")
        tr = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=tr, base_url="http://testserver") as raw:
            assert (await raw.get(AW, headers=ha)).status_code == 403
            assert (await raw.get(VW, headers=ha)).json()["items"] == []
            r404 = await raw.post(f"{VW}/{T_CMP}/run", headers=ha, json={"inputs": {"prompt": "x"}})
            assert r404.status_code == 404
            async with cf.login_as(app, "wf_v", "viewer-password-123") as vc:
                rv = await vc.post(AW, json={"name": "F", "clone_from_id": T_CMP})
                assert rv.status_code == 403
            async with cf.login_as(app, "wf_op", "operator-password-123") as oc:
                ro = await oc.post(f"{AW}/{T_CMP}/publish", json={"is_published": True})
                assert ro.status_code == 403
            pub = await ac.post(f"{AW}/{T_CMP}/publish", json={"is_published": True})
            assert pub.json()["is_published"]
            off = await raw.post(f"{VW}/{T_CMP}/run", headers=ha, json={"inputs": {"prompt": "o"}})
            _err(off, 503, "workflow_runtime_offline")
            assert prov_calls == 0
            csrf = await ac.post(f"{VW}/{T_CMP}/run", headers={"Origin": "https://evil.example"},
                                 json={"inputs": {"prompt": "c"}})
            _err(csrf, 403, "csrf_origin_mismatch")
            await cf.seed_ready_runtime(db, runtime_id="rt_prod", models=["flux2-klein-4b"])
            done = await _run_ok(raw, f"{VW}/{T_CMP}/run", {"prompt": "prod"}, hdrs=ha)
            rid, oid = done["id"], done["output_asset_ids"][0]
            assert done["poll_url"] == f"{VW}/runs/{rid}"
            assert done["output_assets"][0]["content_url"] == f"{VW}/assets/{oid}/content"
            rng = await raw.get(f"{VW}/assets/{oid}/content", headers={**ha, "Range": "bytes=0-15"})
            assert rng.status_code == 206 and len(rng.content) == 16
            assert rng.headers.get("x-content-type-options") == "nosniff"
            for ep, m in [(f"{VW}/runs/{rid}", "get"), (f"{VW}/runs/{rid}/cancel", "post"),
                          (f"{VW}/assets/{oid}/content", "get")]:
                assert (await getattr(raw, m)(ep, headers=hb)).status_code == 404
            assert (await raw.get(f"{VW}/{T_CMP}", headers=ha)).status_code == 200
            assert (await raw.get(f"{VW}/tpl-i2i-remix", headers=ha)).status_code == 404
            up_id = await _up_png(raw, f"{VW}/assets/upload", headers=ha, data={"title": "KeyA"})
            assert (await raw.get(f"{VW}/assets/{up_id}/content", headers=ha)).status_code == 200
            assert (await raw.get(f"{VW}/assets/{up_id}/content", headers=hb)).status_code == 404
            with patch.object(db, "write_transaction", wraps=db.write_transaction) as spy:
                for req in (ac.get(AW), ac.get(f"{AW}/{T_CMP}"), ac.get(f"{AW}/runs"),
                            ac.get(f"{AW}/runs/{rid}"), ac.post(f"{AW}/{T_CMP}/launch-plan"),
                            raw.get(VW, headers=ha), raw.get(f"{VW}/{T_CMP}", headers=ha),
                            raw.get(f"{VW}/runs/{rid}", headers=ha),
                            raw.get(f"{VW}/assets/{oid}/content", headers=ha)):
                    assert (await req).status_code == 200
            assert spy.call_count == 0

@pytest.mark.asyncio
async def test_cancel_workflow_run_prevents_overwrite(isolated_data_dir: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def hold(_run_id: str, node: WorkflowNodeDTO, _rt: Any) -> None:
        if node.id == "img_a":
            started.set()
            await release.wait()

    app = _app(isolated_data_dir, {"workflow_step_hook": hold})
    async with app.router.lifespan_context(app):
        await _seed(app, "rt_c", ["flux2-klein-4b"])
        async with _adm(app) as ac:
            r = await ac.post(f"{AW}/{T_CMP}/run", json={"inputs": {"prompt": "x"}})
            rid = r.json()["id"]
            await asyncio.wait_for(started.wait(), timeout=2.0)
            c_res = await ac.post(f"{AW}/runs/{rid}/cancel")
            assert c_res.status_code == 200 and c_res.json()["status"] == "canceled"
            release.set()
            await asyncio.sleep(0.1)
            assert (await ac.get(f"{AW}/runs/{rid}")).json()["status"] == "canceled"

@pytest.mark.asyncio
async def test_builtin_ai_prompt_templates_seed_and_run_on_standalone_comfy(
    isolated_data_dir: Path) -> None:
    app = _app(isolated_data_dir)
    async with app.router.lifespan_context(app):
        await _seed(app, "rt_sa_ai", [], instance_mode="standalone_comfy")
        async with _adm(app) as ac:
            by_id = {w["id"]: w for w in (await ac.get(AW)).json()["items"]}
            for tid in ("tpl-ai-tipo-expand", "tpl-ai-ref-recreate", "tpl-ai-qwen-enhance"):
                w = by_id[tid]
                assert w["is_builtin"] and w["needs_comfy_runtime"] and w["required_models"] == []
            await _run_ok(ac, f"{AW}/tpl-ai-tipo-expand/run", {"tags": "alpine cabin, golden hour"})
            ref_id = await _up_png(ac, data={"title": "AI Ref"})
            done_r = await _run_ok(ac, f"{AW}/tpl-ai-ref-recreate/run",
                                   {"ref_image": ref_id, "seed": 77})
            assert ref_id in done_r["output_asset_ids"] and len(done_r["output_asset_ids"]) == 2
            gen_id = next(aid for aid in done_r["output_asset_ids"] if aid != ref_id)
            del_r = await ac.post("/api/admin/assets/batch-delete",
                                  json={"asset_ids": [gen_id], "force": False})
            assert del_r.json()["deleted_ids"] == [gen_id]
            rf = (await ac.get(f"{AW}/runs/{done_r['id']}")).json()
            assert gen_id not in rf["output_asset_ids"]
            assert [a["id"] for a in rf["output_assets"]] == [ref_id]
            assert all(st["asset_id"] != gen_id and (
                not st["asset_url"] or gen_id not in st["asset_url"]) for st in rf["steps"])
            await _run_ok(ac, f"{AW}/tpl-ai-qwen-enhance/run", {"idea": "晨雾中的高山湖泊与木屋"})

@pytest.mark.asyncio
async def test_workflow_visibility_toggle_and_include_hidden(
    admin_client: httpx.AsyncClient, app: FastAPI) -> None:
    ac = admin_client
    hide = await ac.post(f"{AW}/{T_CMP}/visibility", json={"is_hidden": True})
    assert hide.status_code == 200 and hide.json()["is_hidden"] is True
    await _assert_immutable(ac)
    assert T_CMP not in {w["id"] for w in (await ac.get(AW)).json()["items"]}
    all_w = {w["id"]: w for w in (await ac.get(f"{AW}?include_hidden=true")).json()["items"]}
    assert all_w[T_CMP]["is_hidden"] is True
    show = await ac.post(f"{AW}/{T_CMP}/visibility", json={"is_hidden": False})
    assert show.status_code == 200 and show.json()["is_hidden"] is False
    assert T_CMP in {w["id"] for w in (await ac.get(AW)).json()["items"]}
    await _mk_user(ac, "vis_v", "viewer-password-123", "viewer")
    async with cf.login_as(app, "vis_v", "viewer-password-123") as vc:
        r = await vc.post(f"{AW}/{T_CMP}/visibility", json={"is_hidden": True})
        assert r.status_code == 403

@pytest.mark.asyncio
async def test_workflow_generate_text_chained_into_generate_image(
    app: FastAPI, admin_client: httpx.AsyncClient) -> None:
    ac = admin_client
    await _seed(
        app, "rt_llm_img", ["qwen3-8b-instruct", "flux2-klein-4b"],
        gpu_type="G4", instance_mode="multi",
    )
    spec = {
        "inputs": [{"key": "topic", "label": "Topic", "type": "text", "required": True}],
        "nodes": [
            {
                "id": "llm_step",
                "type": "generate_text",
                "label": "LLM Prompt Expander",
                "model_id": "qwen3-8b-instruct",
                "params": {
                    "system_prompt": "Expand into visual prompt",
                    "prompt": "Scene about {{inputs.topic}}",
                    "temperature": 0.6,
                    "max_tokens": 256,
                },
            },
            {
                "id": "img_step",
                "type": "generate_image",
                "label": "Image Generator",
                "model_id": "flux2-klein-4b",
                "params": {
                    "prompt": "Masterpiece: {{steps.llm_step.text}}",
                    "size": "1024x1024",
                },
            },
            {"id": "out_step", "type": "output", "label": "Output"},
        ],
        "edges": [
            {"id": "e1", "source": "llm_step", "target": "img_step"},
            {"id": "e2", "source": "img_step", "target": "out_step"},
        ],
    }
    created = await ac.post(AW, json={"name": "LLM to Image", "spec": spec})
    assert created.status_code == 201, created.text
    wf_id = created.json()["id"]
    llm_replies: list[str] = []
    img_prompts: list[str] = []
    import app.workflows.runner as wf_runner

    orig_chat = wf_runner.dispatch_chat_completion
    orig_infer = wf_runner.dispatch_inference

    async def spy_chat(*args: Any, **kwargs: Any) -> dict[str, Any]:
        resp = await orig_chat(*args, **kwargs)
        llm_replies.append(str(resp["choices"][0]["message"]["content"]))
        return resp

    async def spy_infer(*args: Any, **kwargs: Any) -> tuple[bytes, str, str]:
        img_prompts.append(str(kwargs.get("prompt", "")))
        return await orig_infer(*args, **kwargs)

    with (
        patch.object(wf_runner, "dispatch_chat_completion", side_effect=spy_chat),
        patch.object(wf_runner, "dispatch_inference", side_effect=spy_infer),
    ):
        done = await _run_ok(ac, f"{AW}/{wf_id}/run", {"topic": "floating crystal city"})
    st = {s["node_id"]: s for s in done["steps"]}
    assert st["llm_step"]["status"] == "succeeded"
    assert st["img_step"]["status"] == "succeeded"
    assert len(done["output_assets"]) == 1
    assert done["output_assets"][0]["kind"] == "image"
    assert done["output_assets"][0]["id"] == st["img_step"]["asset_id"]
    assert len(llm_replies) == 1 and len(llm_replies[0].strip()) > 0
    assert len(img_prompts) == 1
    resolved_prompt = img_prompts[0]
    assert "{{steps.llm_step.text}}" not in resolved_prompt
    assert resolved_prompt == f"Masterpiece: {llm_replies[0]}"
    dl = await ac.get(done["output_assets"][0]["content_url"])
    assert dl.status_code == 200
    assert dl.content == generate_mock_png(f"{resolved_prompt}|seed=42|node=img_step")


@pytest.mark.asyncio
async def test_multi_comfy_least_busy_parallel_split_and_mru_packing(
    isolated_data_dir: Path,
) -> None:
    app = _app(isolated_data_dir)
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        # Seed 2 standalone ComfyUI L4 runtimes; rt_hot has newer last_activity_at
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_comfy_hot",
            models=[],
            gpu_type="L4",
            instance_mode="standalone_comfy",
            comfy_port=18188,
            tts_port=None,
            last_activity_at="2026-12-08T12:00:10Z",
        )
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_comfy_warm",
            models=[],
            gpu_type="L4",
            instance_mode="standalone_comfy",
            comfy_port=18189,
            tts_port=None,
            last_activity_at="2026-12-08T12:00:00Z",
        )

        entered_first = asyncio.Event()
        release_first = asyncio.Event()
        observed_runtimes: list[str] = []

        async def _barrier_hook(_run_id: str, node: WorkflowNodeDTO, rt: Any) -> None:
            if node.type == "custom_comfy_api" and rt is not None:
                observed_runtimes.append(str(rt.id))
                if len(observed_runtimes) == 1:
                    entered_first.set()
                    await release_first.wait()

        app.state.workflow_runner._step_hook = _barrier_hook
        async with _adm(app) as ac:
            r1 = await ac.post(f"{AW}/{T_COMFY}/run", json={"inputs": {"prompt": "shot A"}})
            assert r1.status_code == 202
            await asyncio.wait_for(entered_first.wait(), timeout=5.0)

            # While Run 1 is holding rt_comfy_hot, Run 2 MUST spill to rt_comfy_warm in parallel!
            r2 = await ac.post(f"{AW}/{T_COMFY}/run", json={"inputs": {"prompt": "shot B"}})
            assert r2.status_code == 202
            done2 = await cf.poll_until_terminal(ac, r2.json()["poll_url"])
            assert done2["status"] == "succeeded"

            release_first.set()
            done1 = await cf.poll_until_terminal(ac, r1.json()["poll_url"])
            assert done1["status"] == "succeeded"
            assert set(observed_runtimes) == {"rt_comfy_hot", "rt_comfy_warm"}

            # After both complete (inflight=0), sequential single runs pack onto MRU hot machine
            observed_runtimes.clear()
            app.state.workflow_runner._step_hook = None
            d3 = await _run_ok(ac, f"{AW}/{T_COMFY}/run", {"prompt": "low traffic 1"})
            d4 = await _run_ok(ac, f"{AW}/{T_COMFY}/run", {"prompt": "low traffic 2"})
            rt3 = next(s["runtime_id"] for s in d3["steps"] if s["node_id"] == "comfy_step")
            rt4 = next(s["runtime_id"] for s in d4["steps"] if s["node_id"] == "comfy_step")
            assert rt3 == rt4


@pytest.mark.asyncio
async def test_decoupled_generate_text_auto_llm_strip_reasoning_and_vision(
    isolated_data_dir: Path,
) -> None:
    app = _app(isolated_data_dir)
    async with app.router.lifespan_context(app):
        db = cast(Database, app.state.db)
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_l4_llm",
            models=["qwen3-8b-instruct"],
            gpu_type="L4",
            instance_mode="single",
            comfy_port=None,
            tts_port=None,
        )
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET llm_local_port = 19191 WHERE id = 'rt_l4_llm'"
            )
        await cf.seed_ready_runtime(
            db,
            runtime_id="rt_l4_comfy",
            models=[],
            gpu_type="L4",
            instance_mode="standalone_comfy",
            comfy_port=19188,
            tts_port=None,
        )
        async with _adm(app) as ac:
            ref_id = await _up_png(ac)
            spec = {
                "inputs": [
                    {"key": "ref_image", "label": "Ref", "type": "asset_image", "required": True},
                    {"key": "prompt", "label": "Prompt", "type": "text", "required": True},
                ],
                "nodes": [
                    {
                        "id": "ref_in",
                        "type": "input_asset",
                        "label": "Ref Image",
                        "params": {"input_key": "ref_image", "asset_kind": "image"},
                    },
                    {
                        "id": "txt_in",
                        "type": "input_text",
                        "label": "Instruction",
                        "params": {"input_key": "prompt"},
                    },
                    {
                        "id": "llm_expand",
                        "type": "generate_text",
                        "label": "Auto VLM Expand",
                        "model_id": "auto",
                        "params": {
                            "system_prompt": "You are a structured visual prompt compiler.",
                            "pre_prompt": "Translate literally:",
                            "prompt": "{{inputs.prompt}}",
                            "strip_reasoning": True,
                            "max_tokens": 256,
                        },
                    },
                    {
                        "id": "comfy_render",
                        "type": "custom_comfy_api",
                        "label": "Comfy Render",
                        "comfy_workflow_json": {
                            "6": {
                                "class_type": "CLIPTextEncode",
                                "inputs": {"text": "placeholder"},
                            },
                            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "out"}},
                        },
                        "param_bindings": {"6.text": "{{steps.llm_expand.text}}"},
                    },
                    {"id": "out", "type": "output", "label": "Out"},
                ],
                "edges": [
                    {
                        "id": "e1", "source": "ref_in", "source_handle": "output",
                        "target": "llm_expand", "target_handle": "image",
                    },
                    {
                        "id": "e2", "source": "txt_in", "source_handle": "output",
                        "target": "llm_expand", "target_handle": "prompt",
                    },
                    {
                        "id": "e3", "source": "llm_expand", "source_handle": "output",
                        "target": "comfy_render", "target_handle": "prompt",
                    },
                    {
                        "id": "e4", "source": "comfy_render", "source_handle": "output",
                        "target": "out", "target_handle": "input",
                    },
                ],
            }
            created = await ac.post(AW, json={"name": "Decoupled Auto VLM", "spec": spec})
            assert created.status_code == 201, created.text
            wf_data = created.json()
            assert wf_data["required_models"] == []
            assert wf_data["needs_llm_runtime"] is True
            assert wf_data["needs_comfy_runtime"] is True

            plan = (await ac.post(f"{AW}/{wf_data['id']}/launch-plan")).json()
            assert plan["all_ready"] is True
            assert plan["needs_llm_runtime"] is True and plan["has_ready_llm_runtime"] is True

            captured_chat: list[dict[str, Any]] = []
            captured_comfy: list[dict[str, Any]] = []
            import app.workflows.runner as wf_runner

            async def _fake_chat(*args: Any, **kwargs: Any) -> dict[str, Any]:
                _ = args
                captured_chat.append(kwargs)
                return {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "<think>internal thought</think>\n1girl, solo, silver hair",
                        },
                        "finish_reason": "stop",
                    }],
                }

            orig_apply = wf_runner.apply_comfy_param_bindings

            def _spy_apply(graph: dict[str, Any], bindings: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:  # noqa: E501
                res = orig_apply(graph, bindings, ctx)
                captured_comfy.append(res)
                return res

            with (
                patch.object(wf_runner, "dispatch_chat_completion", side_effect=_fake_chat),
                patch.object(wf_runner, "apply_comfy_param_bindings", side_effect=_spy_apply),
            ):
                done = await _run_ok(
                    ac, f"{AW}/{wf_data['id']}/run",
                    {"ref_image": ref_id, "prompt": "换到夕阳天台全身"},
                )

            st = {s["node_id"]: s for s in done["steps"]}
            assert st["llm_expand"]["runtime_id"] == "rt_l4_llm"
            assert st["llm_expand"]["model_id"] == "qwen3-8b-instruct"
            assert st["comfy_render"]["runtime_id"] == "rt_l4_comfy"
            assert len(captured_chat) == 1
            assert captured_chat[0]["model_id"] == "qwen3-8b-instruct"
            u_msg = captured_chat[0]["payload"]["messages"][1]
            assert isinstance(u_msg["content"], list)
            assert u_msg["content"][0]["type"] == "image_url"
            assert u_msg["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
            assert "Translate literally:\n换到夕阳天台全身" in u_msg["content"][1]["text"]
            assert captured_comfy[-1]["6"]["inputs"]["text"] == "1girl, solo, silver hair"


def test_w3_workflow_files_have_lf_line_endings() -> None:
    wf, rt = cf.REPO_ROOT / "backend" / "app" / "workflows", cf.REPO_ROOT / "backend"
    cf.assert_lf_line_endings([wf / "__init__.py", wf / "templates.py", wf / "store.py",
                               wf / "runner.py", rt / "app/routers/workflows.py",
                               rt / "tests/test_workflow_studio.py"])
