"""Tests for built-in ComfyUI bridge, live telemetry, proxy guard, and workflow analyzer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from app.adapters.model_resolver import ModelSourceResolver
from app.adapters.workflow_analyzer import analyze_comfy_workflow, parse_hf_resolve_url
from app.colab.manager import RuntimeManager
from app.db.database import Database, utc_now_iso
from app.schemas import InstalledModelFileDTO as IM
from app.schemas import WorkflowModelRequirementDTO as WR
from tests.conftest import REPO_ROOT, assert_lf_line_endings

HF = "https://huggingface.co"
QW_R, NB_R = "Comfy-Org/Qwen-Image_ComfyUI", "Comfy-Org/z_image_turbo"
VAE_P = "split_files/vae/qwen_image_vae.safetensors"
VAE_U = f"{HF}/{QW_R}/resolve/main/{VAE_P}"
_req = lambda fn, sub, **kw: WR(filename=fn, target_subdir=sub, **kw)  # noqa: E731
_f = lambda fn, sz=1000: IM(filename=fn, size_bytes=sz)  # noqa: E731
_m = lambda n, d, u: {"name": n, "directory": d, "url": u}  # noqa: E731
_api = lambda cls, **kw: {"class_type": cls, "inputs": kw}  # noqa: E731
_nd = lambda i, t, w, ms=None: {  # noqa: E731
    "id": i, "type": t, "widgets_values": w, **({"properties": {"models": ms}} if ms else {})}
_an = lambda wf, inst, **kw: analyze_comfy_workflow(  # noqa: E731
    runtime_id="rt", workflow_json=wf, installed_folders=inst, **kw)

def _chk(r: Any, *exp: Any) -> dict[str, Any]:
    assert (r.format, r.total_required, r.installed_count, r.missing_count) == exp
    return {x.filename: x for x in r.requirements}

async def _rt(ac: httpx.AsyncClient, lbl: str) -> dict[str, Any]:
    b = {"gpu_type": "L4", "models": ["qwen-image-2.1-int8"], "label": lbl}
    r = await ac.post("/api/admin/runtimes", json=b)
    assert r.status_code == 201
    return r.json()  # type: ignore[no-any-return]

def test_bootstrap_bridge_source_valid_syntax_and_lf(tmp_path: Path) -> None:
    boot = REPO_ROOT / "colab_templates" / "bootstrap_gpu.py"
    bridge = REPO_ROOT / "colab_templates" / "cms_studio_bridge.py"
    assert_lf_line_endings([boot])
    compile(boot.read_text("utf-8"), str(boot), "exec")
    spec = importlib.util.spec_from_file_location("bootstrap_gpu_test", boot)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if bridge.is_file():
        assert_lf_line_endings([bridge])
        compile(bridge.read_text("utf-8"), str(bridge), "exec")
    elif src := getattr(mod, "CMS_STUDIO_BRIDGE_SOURCE", ""):
        assert "\r" not in src
        compile(src, "CMS_STUDIO_BRIDGE_SOURCE", "exec")
    init = mod.install_cms_studio_bridge(str(tmp_path / "ComfyUI"))
    assert init.is_file()
    assert_lf_line_endings([init])
    bsrc = init.read_text("utf-8")
    compile(bsrc, str(init), "exec")
    for p in ("telemetry", "models/list", "models/download"):
        assert f"/cms_internal/{p}" in bsrc

def test_parse_hf_resolve_url_and_analyze_workflow_formats() -> None:
    assert parse_hf_resolve_url(f"{VAE_U}?download=true") == (QW_R, VAE_P)
    q, v, c = "qwen_image_2.1_int8.safetensors", "qwen_image_vae.safetensors", "sig.safetensors"
    n1 = _nd(1, "UNETLoader", [q], [_m(q, "unet", f"{HF}/Comfy-Org/Qwen/resolve/main/{q}")])
    n2 = _nd(2, "VAELoader", [v], [_m(v, "vae", VAE_U)])
    ru = _an({"nodes": [n1, n2, _nd(3, "CLIPVisionLoader", [c])]},
             {"diffusion_models": [_f(q, 12_000_000_000)], "vae": [], "clip_vision": []},
             disk_free_gb=64.0)
    bn = _chk(ru, "ui_graph", 3, 1, 2)
    assert bn[q].installed and bn[q].installed_in == "diffusion_models"
    assert not bn[v].installed and bn[v].repo_id == QW_R and bn[v].repo_filename == VAE_P
    assert bn[c].target_subdir == "clip_vision"
    api = {"4": _api("CheckpointLoaderSimple", ckpt_name="NoobAI-XL.safetensors"),
           "10": _api("LoraLoaderModelOnly", lora_name="style.safetensors")}
    ra = _an(api, {"checkpoints": [_f("noobai-xl.safetensors")], "loras": []})
    _chk(ra, "api_prompt", 2, 1, 1)

@pytest.mark.asyncio
async def test_comfy_proxy_blocks_cms_internal_routes(admin_client: httpx.AsyncClient) -> None:
    rid = (await _rt(admin_client, "pg"))["id"]
    for p in (
        "cms_internal/telemetry",
        "cms_internal/models/list",
        "cms_internal",
        "api/cms_internal/telemetry",
        "api/cms_internal/models/download",
        "api/cms_internal/models/stage-local",
        "api/cms_internal/outputs/list",
    ):
        assert (await admin_client.get(f"/comfyui/{rid}/{p}")).status_code == 403

@pytest.mark.asyncio
async def test_telemetry_fallback_parser_and_runtime_dto_telemetry(
    admin_client: httpx.AsyncClient, app: Any) -> None:
    g, c, db = 1024**3, admin_client, app.state.db
    st = {"system": {"ram_total": 32 * g, "ram_free": 20 * g},
          "devices": [{"vram_total": 24 * g, "vram_free": 18 * g}]}
    fb = RuntimeManager.parse_comfy_system_stats(st, collected_at="2026-11-29T12:00:00Z")
    assert fb and fb.source == "comfy_system_stats"
    assert (fb.vram_total_gb, fb.vram_used_gb) == (24.0, 6.0)
    assert (fb.ram_total_gb, fb.ram_used_gb) == (32.0, 12.0)
    dto = await _rt(c, "tc")
    t = dto["telemetry"]
    assert t["source"] == "mock" and t["ram_total_gb"] > 0 and t["disk_total_gb"] > 0
    assert t["cpu_cores"] >= 1
    with patch.object(db, "write_transaction", wraps=db.write_transaction) as spy:
        assert (await c.get("/api/admin/runtimes")).json()["items"][0]["telemetry"]
        assert (await c.get(f"/api/admin/runtimes/{dto['id']}/comfy-models")).status_code == 200
    assert spy.call_count == 0

@pytest.mark.asyncio
async def test_comfy_models_analyze_hot_download_and_security_guards(
    admin_client: httpx.AsyncClient) -> None:
    c, mid = admin_client, "qwen-image-2.1-int8"
    rid = (await _rt(c, "dl"))["id"]
    wf = {"1": _api("UNETLoader", unet_name="qwen_image_2.1_int8.safetensors"),
          "2": _api("VAELoader", vae_name="qwen_image_vae.safetensors")}
    base = f"/api/admin/runtimes/{rid}/comfy-models"
    res = (await c.post(f"{base}/analyze-workflow", json={"workflow_json": wf})).json()
    assert (res["installed_count"], res["missing_count"]) == (1, 1)
    for bad in ({"filename": "v.safetensors", "target_subdir": "vae", "url": "http://127.0.0.1:8188/s"},
                {"filename": "../evil.safetensors", "target_subdir": "vae", "repo_id": QW_R}):
        assert (await c.post(f"{base}/download", json={"items": [bad]})).status_code == 400
    it = {"filename": "qwen_image_vae.safetensors", "target_subdir": "vae", "url": VAE_U}
    ok = await c.post(f"{base}/download", json={"items": [it], "save_to_model_id": mid})
    assert ok.status_code == 202 and ok.json()["saved_to_model_id"] == mid
    assert ok.json()["tasks"][0]["status"] == "completed"
    re = (await c.post(f"{base}/analyze-workflow", json={"workflow_json": wf})).json()
    assert (re["missing_count"], re["installed_count"]) == (0, 2)
    cats = (await c.get("/api/admin/catalog")).json()["models"]
    assert any(f["filename"] == VAE_P for f in next(m for m in cats if m["id"] == mid)["hf_files"])

def test_analyze_workflow_supports_comfyui_subgraphs_and_markdown_hints() -> None:
    sg, nb = "200c18f2-7c51-4b4a-bf17-293f2f691b1b", f"{HF}/{NB_R}/resolve/main/split_files"
    zt = f"{HF}/Comfy-Org/z_image_turbo/resolve/main/split_files"
    f1, f2 = "z_image_turbo_bf16.safetensors", "gemma_3_4b_it_bf16.safetensors"
    f3, f4, f5 = "jina_clip_v2_bf16.safetensors", "ae.safetensors", "extra_lora.safetensors"
    named = {"unet_name": f1, "clip_name1": f2, "clip_name2": f3, "vae_name": f4, "lora_name": f5}
    dm = "diffusion_models"
    s_nodes = [
        _nd(30, "UNETLoader", [f1, "default"], [_m(f1, dm, f"{nb}/{dm}/{f1}")]),
        _nd(26, "VAELoader", [f4], [_m(f4, "vae", f"{zt}/vae/{f4}")]),
        _nd(34, "DualCLIPLoader", [f2, f3, "lumina2"], [
            _m(f2, "text_encoders", f"{nb}/text_encoders/{f2}"),
            _m(f3, "text_encoders", f"{nb}/text_encoders/{f3}")])]
    note = {"id": 37, "type": "MarkdownNote", "widgets_values": [f"- [{f5}]({nb}/loras/{f5})"]}
    wf = {"nodes": [note, {"id": 41, "type": sg, "widgets_values_named": named}],
          "definitions": {"subgraphs": [{"id": sg, "name": "NB", "nodes": s_nodes}]}}
    bn = _chk(_an(wf, {"vae": [_f(f4, 335_000_000)]}, disk_free_gb=233.4), "ui_graph", 5, 1, 4)
    assert bn[f1].target_subdir == "diffusion_models" and bn[f1].repo_id == NB_R
    assert bn[f2].target_subdir == "text_encoders" and bn[f3].target_subdir == "text_encoders"
    assert bn[f4].installed and bn[f4].repo_id == "Comfy-Org/z_image_turbo"
    assert bn[f5].target_subdir == "loras" and bn[f5].repo_id == NB_R
    assert bn[f5].source_origin == "workflow"

def test_ultralytics_and_sam_target_subdirs_not_misclassified_as_upscale() -> None:
    u, ub = "UltralyticsDetectorProvider", "ultralytics/bbox"
    items = [(u, "bbox/face_yolov8m.pt"), (u, "segm/person_yolov8m-seg.pt"), (u, "hand_yolov8s.pt"),
             ("SAMLoader", "sam_vit_b_01ec64.pth"), ("UpscaleModelLoader", "4x-AnimeSharp.pth")]
    wf = {str(i): _api(c, model_name=m) for i, (c, m) in enumerate(items, 1)}
    bn = {r.filename: r for r in _an(wf, {ub: [_f("hand_yolov8s.pt")]}).requirements}
    for fn, sub, ok in [
        ("face_yolov8m.pt", ub, False), ("hand_yolov8s.pt", ub, True),
        ("person_yolov8m-seg.pt", "ultralytics/segm", False),
        ("sam_vit_b_01ec64.pth", "sams", False), ("4x-AnimeSharp.pth", "upscale_models", False)]:
        assert bn[fn].target_subdir == sub and bn[fn].installed is ok

@pytest.mark.asyncio
async def test_four_tier_model_source_resolver_priority_and_cache(isolated_data_dir: Path) -> None:
    db = Database(isolated_data_dir / "resolver.db")
    await db.initialize()
    wp = "weights/custom_saved.safetensors"
    spec_j = (
        '{"id":"my-custom-anim","display_name":"My","kind":"image","engine":"comfyui",'
        '"precision":"BF16","vram_gb":12,"cold_start_eta_sec":60,"compatible_gpus":["G4"],'
        '"license_name":"Apache","hf_files":[{"repo_id":"myorg/custom-pack","filename":'
        f'"{wp}","target_subdir":"diffusion_models","local_name":"custom_saved.safetensors"}}]}}'
    )
    sql = "INSERT INTO custom_models (id, spec_json, source, updated_at) VALUES (?, ?, 'custom', ?)"
    async with db.write_transaction() as conn:
        await conn.execute(sql, ("my-custom-anim", spec_j, utc_now_iso()))
    cm_fetches, fn_cm, fn_civ = 0, "cm_indexed_vae.safetensors", "civitai_only_lora.safetensors"
    cm_u, civ_u = f"{HF}/cmorg/vae/resolve/main/{fn_cm}", "https://civitai.com/api/download/models/999888"
    hf_r, hf_f = "hforg/unet-repo", "split/hf_found_unet.safetensors"
    hf_hit = [{"id": hf_r, "gated": False, "siblings": [{"rfilename": hf_f}]}]
    civ_hit = {"items": [{"modelVersions": [{"files": [{"name": fn_civ, "downloadUrl": civ_u}]}]}]}
    cm_hit = {"models": [{"filename": fn_cm, "url": cm_u, "save_path": "vae"}]}

    def _mock(req: httpx.Request) -> httpx.Response:
        nonlocal cm_fetches
        u, q = str(req.url), req.url.params.get("search", "") or req.url.params.get("query", "")
        if "model-list.json" in u:
            cm_fetches += 1
            return httpx.Response(200, json=cm_hit)
        if "huggingface.co/api/models" in u:
            return httpx.Response(200, json=hf_hit if "hf_found_unet" in q else [])
        if "civitai.com/api/v1/models" in u:
            return httpx.Response(200, json=civ_hit if "civitai_only_lora" in q else {"items": []})
        return httpx.Response(404)

    res = ModelSourceResolver(enable_online_lookup=True, http_transport=httpx.MockTransport(_mock))
    wai, priv = "flux2_dev_fp8.safetensors", "unregistered_local_checkpoint_v1.safetensors"
    ov = f"{HF}/custom/override/resolve/main/{wai}"
    an_r, an_f = "Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b.safetensors"
    cases = [
        (wai, "diffusion_models", "custom/override", wai, "workflow", ov),
        ("custom_saved.safetensors", "diffusion_models", "myorg/custom-pack", wp, "catalog", None),
        ("qwen_3_4b.safetensors", "text_encoders", an_r, an_f, "builtin_index", None),
        ("ae.safetensors", "vae", "Comfy-Org/z_image_turbo",
         "split_files/vae/ae.safetensors", "builtin_index", None),
        ("face_yolov8m.pt", "ultralytics/bbox", "Bingsu/adetailer", None, "builtin_index", None),
        (fn_cm, "vae", "cmorg/vae", None, "comfy_manager", None),
        ("hf_found_unet.safetensors", "diffusion_models", hf_r, hf_f, "huggingface", None),
        (fn_civ, "loras", None, None, "civitai", civ_u),
        (priv, "checkpoints", None, None, None, None)]
    r0 = _req(wai, "diffusion_models", url=ov, repo_id="custom/override", repo_filename=wai,
              source_origin="workflow")
    bn = {r.filename: r for r in await res.enrich_requirements(
        [r0, *(_req(f, s) for f, s, *_ in cases[1:])], db=db)}
    for fn, _, rid, rfn, orig, url in cases:
        assert (bn[fn].repo_id, bn[fn].source_origin) == (rid, orig)
        assert (not rfn or bn[fn].repo_filename == rfn) and (
            not url and fn != priv or bn[fn].url == url)
    await res.enrich_requirements([_req(fn_cm, "vae")], db=db)
    assert cm_fetches == 1


@pytest.mark.asyncio
async def test_comfy_proxy_encodes_userdata_file_subpaths(
    admin_client: httpx.AsyncClient, app: Any,
) -> None:
    rid = (await _rt(admin_client, "ud"))["id"]
    captured: list[bytes] = []

    def _spy(req: httpx.Request) -> httpx.Response:
        captured.append(req.url.raw_path)
        return httpx.Response(200, json={"ok": True})

    app.state.extra_deps["comfy_proxy_transport"] = httpx.MockTransport(_spy)
    try:
        r1 = await admin_client.get(
            f"/comfyui/{rid}/api/userdata/workflows%2FFlux2-Director-Pipeline.json"
        )
        assert r1.status_code == 200
        r2 = await admin_client.post(
            f"/comfyui/{rid}/api/userdata/workflows/sub/中文 测试.json",
            json={"nodes": []},
        )
        assert r2.status_code == 200
        r3 = await admin_client.post(
            f"/comfyui/{rid}/api/userdata/workflows%2Fold.json/move/workflows%2Fnew.json",
        )
        assert r3.status_code == 200
        r4 = await admin_client.get(f"/comfyui/{rid}/api/userdata?dir=workflows")
        assert r4.status_code == 200
        r5 = await admin_client.get(f"/comfyui/{rid}/api/userdata/..%2Fsecret.json")
        assert r5.status_code == 403
    finally:
        app.state.extra_deps.pop("comfy_proxy_transport", None)

    assert captured == [
        b"/api/userdata/workflows%2FFlux2-Director-Pipeline.json",
        b"/api/userdata/workflows%2Fsub%2F%E4%B8%AD%E6%96%87%20%E6%B5%8B%E8%AF%95.json",
        b"/api/userdata/workflows%2Fold.json/move/workflows%2Fnew.json",
        b"/api/userdata?dir=workflows",
    ]


@pytest.mark.asyncio
async def test_comfy_proxy_registry_forwards_and_rewrites_html(
    admin_client: httpx.AsyncClient, app: Any,
) -> None:
    from app.routers.comfy_proxy import _rewrite_comfy_html

    rid = (await _rt(admin_client, "reg"))["id"]
    rewritten = _rewrite_comfy_html("<html><head><title>x</title></head><body></body></html>", rid)
    assert "api\\.comfy\\.org" in rewritten
    assert "/_cms_registry" in rewritten

    captured: list[tuple[str, str, dict[str, str], bytes]] = []

    def _spy(req: httpx.Request) -> httpx.Response:
        captured.append((
            req.method,
            str(req.url),
            {k.lower(): v for k, v in req.headers.items()},
            req.content,
        ))
        return httpx.Response(
            200,
            json={"ok": True, "url": str(req.url)},
            headers={"set-cookie": "upstream=ignored; Path=/"},
        )

    app.state.extra_deps["comfy_registry_transport"] = httpx.MockTransport(_spy)
    try:
        r1 = await admin_client.get(
            f"/comfyui/{rid}/_cms_registry/nodes/comfyui-impact-pack/versions"
            "?statuses=NodeVersionStatusActive",
            headers={"Authorization": "Bearer secret", "Origin": "https://studio.example"},
        )
        assert r1.status_code == 200
        assert "set-cookie" not in {k.lower() for k in r1.headers}

        r2 = await admin_client.post(
            f"/comfyui/{rid}/_cms_registry/bulk/nodes/versions",
            json={"node_versions": [{"node_id": "comfyui-impact-pack", "version": "9.4.0"}]},
        )
        assert r2.status_code == 200

        r3 = await admin_client.get(f"/comfyui/{rid}/_cms_registry/..%2Fcms_internal/telemetry")
        assert r3.status_code == 403

        r4 = await admin_client.delete(f"/comfyui/{rid}/_cms_registry/nodes/comfyui-impact-pack")
        assert r4.status_code == 405
    finally:
        app.state.extra_deps.pop("comfy_registry_transport", None)

    assert len(captured) == 2
    assert captured[0][0] == "GET"
    assert captured[0][1] == (
        "https://api.comfy.org/nodes/comfyui-impact-pack/versions?statuses=NodeVersionStatusActive"
    )
    assert "cookie" not in captured[0][2]
    assert "authorization" not in captured[0][2]
    assert "origin" not in captured[0][2]
    assert captured[1][0] == "POST"
    assert captured[1][1] == "https://api.comfy.org/bulk/nodes/versions"
    assert b"comfyui-impact-pack" in captured[1][3]


@pytest.mark.asyncio
async def test_llm_and_tts_workers_expose_telemetry_and_manager_probes_them(
    isolated_data_dir: Path,
) -> None:
    from fastapi.testclient import TestClient

    from app.colab.mock_driver import MockColabDriver
    from app.config import Settings
    from app.events import EventBus
    from app.schemas import RuntimeLaunchRequest, RuntimeTelemetryDTO

    for mod_name, fname, expected_src in (
        ("llm_worker_telem_test", "llm_worker.py", "llm_worker"),
        ("tts_worker_telem_test", "tts_worker.py", "tts_worker"),
    ):
        src_path = REPO_ROOT / "colab_templates" / fname
        assert_lf_line_endings([src_path])
        spec = importlib.util.spec_from_file_location(mod_name, src_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        tc = TestClient(mod.create_app())
        r = tc.get("/cms_internal/telemetry")
        assert r.status_code == 200
        dto = RuntimeTelemetryDTO.model_validate(r.json())
        assert dto.source == expected_src and dto.cpu_cores and dto.cpu_cores >= 1
        if fname == "llm_worker.py":
            mod._cache_put("qwen3-8b-instruct", {"backend": "transformers", "model": object()})
            w = tc.post(
                "/internal/warmup",
                json={"models": ["qwen3-8b-instruct"], "background": True},
            )
            assert w.status_code == 200 and w.json()["status"] == "warming"

    probed_urls: list[str] = []

    def _mock_worker_http(req: httpx.Request) -> httpx.Response:
        probed_urls.append(str(req.url))
        if req.url.path == "/cms_internal/telemetry":
            return httpx.Response(
                200,
                json={
                    "gpu_util_pct": 64.0,
                    "vram_used_gb": 16.5,
                    "vram_total_gb": 22.5,
                    "gpu_temp_c": 58.0,
                    "gpu_power_w": 55.2,
                    "ram_used_gb": 12.1,
                    "ram_total_gb": 53.0,
                    "cpu_util_pct": 21.5,
                    "cpu_cores": 12,
                    "disk_used_gb": 48.0,
                    "disk_total_gb": 112.6,
                    "disk_free_gb": 64.6,
                    "queue_running": 1,
                    "queue_pending": 0,
                    "collected_at": "2026-12-04T10:00:00Z",
                },
            )
        return httpx.Response(404)

    db = Database(isolated_data_dir / "llm_telem.db")
    await db.initialize()
    try:
        settings = Settings(data_dir=isolated_data_dir, driver_mode="mock")
        mgr = RuntimeManager(
            db=db,
            settings=settings,
            event_bus=EventBus(db),
            driver=MockColabDriver(),
            inline_lifecycle=True,
            comfy_http_transport=httpx.MockTransport(_mock_worker_http),
        )
        llm_rt = await mgr.launch_runtime(
            RuntimeLaunchRequest(gpu_type="L4", models=["qwen3-8b-instruct"])
        )
        tts_rt = await mgr.launch_runtime(
            RuntimeLaunchRequest(gpu_type="T4", models=["kokoro-82m"])
        )
        assert llm_rt.comfy_local_port is None and llm_rt.llm_local_port is not None
        assert tts_rt.comfy_local_port is None and tts_rt.tts_local_port is not None

        await mgr.refresh_telemetry_once()
        llm_after = await mgr.get_runtime(llm_rt.id)
        tts_after = await mgr.get_runtime(tts_rt.id)
        assert llm_after and llm_after.telemetry is not None
        assert llm_after.telemetry.source == "llm_worker"
        assert llm_after.telemetry.vram_used_gb == 16.5
        assert llm_after.telemetry.ram_total_gb == 53.0
        assert llm_after.telemetry.disk_free_gb == 64.6
        assert tts_after and tts_after.telemetry is not None
        assert tts_after.telemetry.source == "tts_worker"
        assert any(f":{llm_rt.llm_local_port}/cms_internal/telemetry" in u for u in probed_urls)
        assert any(f":{tts_rt.tts_local_port}/cms_internal/telemetry" in u for u in probed_urls)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_comfy_models_gdrive_vs_local_storage_and_stage_local(
    admin_client: httpx.AsyncClient,
    app: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import types

    bridge_path = REPO_ROOT / "colab_templates" / "cms_studio_bridge.py"
    assert_lf_line_endings([bridge_path])
    spec = importlib.util.spec_from_file_location("cms_bridge_stage_test", bridge_path)
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bridge
    spec.loader.exec_module(bridge)

    gdrive_root = tmp_path / "drive"
    gdrive_models = gdrive_root / "MyDrive" / "ColabStudio" / "models"
    (gdrive_models / "diffusion_models").mkdir(parents=True)
    (gdrive_models / "vae").mkdir(parents=True)
    (gdrive_models / "diffusion_models" / "flux2_dev_fp8.safetensors").write_bytes(b"A" * 2048)
    (gdrive_models / "vae" / "qwen_image_vae.safetensors").write_bytes(b"V" * 1024)

    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("# stub\n", encoding="utf-8")
    (comfy_dir / "models").symlink_to(gdrive_models)
    local_models = tmp_path / "local_models"

    monkeypatch.setenv("CMS_GDRIVE_ROOT", str(gdrive_root))
    monkeypatch.setenv("CMS_LOCAL_MODELS_DIR", str(local_models))
    fake_fp = types.ModuleType("folder_paths")
    fake_fp.base_path = str(comfy_dir)  # type: ignore[attr-defined]
    fake_fp.folder_names_and_paths = {  # type: ignore[attr-defined]
        "diffusion_models": ([str(comfy_dir / "models" / "diffusion_models")], {".safetensors"}),
        "vae": ([str(comfy_dir / "models" / "vae")], {".safetensors"}),
    }
    fake_fp.filename_list_cache = {"diffusion_models": ["old"]}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    # Pre-stage only VAE locally; UNet stays GDrive-only
    (local_models / "vae").mkdir(parents=True)
    (local_models / "vae" / "qwen_image_vae.safetensors").write_bytes(b"V" * 1024)
    folders_before = bridge._collect_installed_folders()
    unet_b = folders_before["diffusion_models"][0]
    vae_b = folders_before["vae"][0]
    assert unet_b["storage_location"] == "gdrive" and unet_b["gdrive_backed"] is True
    assert vae_b["storage_location"] == "local" and vae_b["gdrive_backed"] is True

    # Stage UNet from GDrive to local SSD via worker and verify folder_paths priority
    bridge._DOWNLOAD_TASKS["stg_test1"] = {
        "task_id": "stg_test1",
        "filename": "flux2_dev_fp8.safetensors",
        "target_subdir": "diffusion_models",
        "source": "gdrive_stage",
        "status": "queued",
        "downloaded_bytes": 0,
        "total_bytes": 2048,
        "progress": 0.0,
    }
    bridge._run_stage_local_worker("stg_test1", "diffusion_models", "flux2_dev_fp8.safetensors")
    assert bridge._DOWNLOAD_TASKS["stg_test1"]["status"] == "completed"
    staged_unet = local_models / "diffusion_models" / "flux2_dev_fp8.safetensors"
    assert staged_unet.read_bytes() == b"A" * 2048
    assert fake_fp.folder_names_and_paths["diffusion_models"][0][0] == str(  # type: ignore[attr-defined]
        local_models / "diffusion_models"
    )
    assert fake_fp.filename_list_cache == {}  # type: ignore[attr-defined]
    folders_after = bridge._collect_installed_folders()
    assert folders_after["diffusion_models"][0]["storage_location"] == "local"

    # End-to-end API test: analyze-workflow reports local_count vs gdrive_only_count & stage-local
    rid = (await _rt(admin_client, "stg"))["id"]
    staged_set: set[str] = set()

    def _bridge_http(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/cms_internal/models/list":
            unet_loc = "local" if "flux2_dev_fp8.safetensors" in staged_set else "gdrive"
            return httpx.Response(
                200,
                json={
                    "models_on_gdrive": True,
                    "disk_free_gb": 180.5,
                    "models_disk_gb": 6.2,
                    "folders": {
                        "diffusion_models": [{
                            "filename": "flux2_dev_fp8.safetensors",
                            "size_bytes": 4_182_235_888,
                            "storage_location": unet_loc,
                            "gdrive_backed": True,
                        }],
                        "vae": [{
                            "filename": "qwen_image_vae.safetensors",
                            "size_bytes": 253_806_246,
                            "storage_location": "local",
                            "gdrive_backed": True,
                        }],
                    },
                    "downloads": [],
                },
            )
        if req.url.path == "/cms_internal/models/stage-local":
            body = json.loads(req.content.decode("utf-8"))
            staged_set.add(body["filename"])
            return httpx.Response(
                202,
                json={
                    "task_id": "stg_live1",
                    "filename": body["filename"],
                    "target_subdir": body["target_subdir"],
                    "source": "gdrive_stage",
                    "status": "completed",
                    "downloaded_bytes": 4_182_235_888,
                    "total_bytes": 4_182_235_888,
                    "progress": 100.0,
                },
            )
        return httpx.Response(404)

    app.state.runtime_manager._comfy_http_transport = httpx.MockTransport(_bridge_http)
    try:
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2_dev_fp8.safetensors"}},
            "2": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "missing_clip.safetensors"}},
        }
        r1 = await admin_client.post(
            f"/api/admin/runtimes/{rid}/comfy-models/analyze-workflow",
            json={"workflow_json": wf},
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["models_on_gdrive"] is True
        assert (d1["local_count"], d1["gdrive_only_count"], d1["missing_count"]) == (1, 1, 1)
        by_fn = {r["filename"]: r for r in d1["requirements"]}
        assert by_fn["flux2_dev_fp8.safetensors"]["storage_location"] == "gdrive"
        assert by_fn["qwen_image_vae.safetensors"]["storage_location"] == "local"
        assert by_fn["missing_clip.safetensors"]["storage_location"] == "missing"

        r_stg = await admin_client.post(
            f"/api/admin/runtimes/{rid}/comfy-models/stage-local",
            json={"items": [{
                "filename": "flux2_dev_fp8.safetensors",
                "target_subdir": "diffusion_models",
            }]},
        )
        assert r_stg.status_code == 202, r_stg.text
        assert r_stg.json()["tasks"][0]["source"] == "gdrive_stage"

        r2 = await admin_client.post(
            f"/api/admin/runtimes/{rid}/comfy-models/analyze-workflow",
            json={"workflow_json": wf},
        )
        d2 = r2.json()
        assert (d2["local_count"], d2["gdrive_only_count"], d2["missing_count"]) == (2, 0, 1)
    finally:
        app.state.runtime_manager._comfy_http_transport = None


@pytest.mark.asyncio
async def test_background_removal_analyzer_resolver_and_switch_pruning() -> None:
    from app.adapters.comfy_client import apply_comfy_param_bindings, prune_inactive_comfy_switches
    from app.adapters.model_resolver import ModelSourceResolver

    wf = {
        "46": {"class_type": "FaceDetailer", "inputs": {}},
        "50": {
            "class_type": "LoadBackgroundRemovalModel",
            "inputs": {"bg_removal_name": "birefnet_matting.safetensors"},
        },
        "51": {
            "class_type": "RemoveBackground",
            "inputs": {"bg_removal_model": ["50", 0], "image": ["46", 0], "resolution": 1024},
        },
        "52": {"class_type": "InvertMask", "inputs": {"mask": ["51", 0]}},
        "53": {
            "class_type": "JoinImageWithAlpha",
            "inputs": {"image": ["46", 0], "alpha": ["52", 0]},
        },
        "54": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": False, "on_false": ["46", 0], "on_true": ["53", 0]},
        },
        "11": {
            "class_type": "SaveImage",
            "inputs": {"images": ["54", 0], "filename_prefix": "Studio_Pro_Ref"},
        },
    }
    res = analyze_comfy_workflow(runtime_id="rt_bg", workflow_json=wf, installed_folders={})
    assert len(res.requirements) == 1
    req = res.requirements[0]
    assert req.filename == "birefnet_matting.safetensors"
    assert req.target_subdir == "background_removal"
    enriched = await ModelSourceResolver(enable_online_lookup=False).enrich_requirements(
        res.requirements
    )
    assert enriched[0].source_origin == "builtin_index"
    assert enriched[0].repo_id == "ZhengPeng7/BiRefNet-matting"
    assert enriched[0].repo_filename == "model.safetensors"

    g_off = prune_inactive_comfy_switches(
        apply_comfy_param_bindings(
            wf, {"54.switch": "{{inputs.enable_transparent_png}}"},
            {"inputs": {"enable_transparent_png": False}},
        )
    )
    assert set(g_off.keys()) == {"46", "11"}
    assert g_off["11"]["inputs"]["images"] == ["46", 0]

    g_on = prune_inactive_comfy_switches(
        apply_comfy_param_bindings(
            wf, {"54.switch": "{{inputs.enable_transparent_png}}"},
            {"inputs": {"enable_transparent_png": True}},
        )
    )
    assert set(g_on.keys()) == {"46", "50", "51", "52", "53", "11"}
    assert g_on["11"]["inputs"]["images"] == ["53", 0]



