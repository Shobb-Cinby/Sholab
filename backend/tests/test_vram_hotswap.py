"""Tests for graceful VRAM unload, LLM warmup, dynamic runtime models, and safe Python exec."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.colab.manager import RuntimeManager
from app.main import create_app
from tests.conftest import (
    REPO_ROOT,
    TEST_ADMIN_PASSWORD,
    TEST_ADMIN_USERNAME,
    create_api_key,
    login_admin,
    make_settings,
)


def _load_template_module(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_llm_worker_internal_unload_and_busy_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_template_module("_test_llm_worker_unload", "colab_templates/llm_worker.py")
    closed: list[str] = []

    def _fake_close() -> None:
        closed.append("closed")

    monkeypatch.setattr(
        mod, "_read_gpu_metrics", lambda: {"vram_used_gb": 0.4, "vram_total_gb": 22.5}
    )
    monkeypatch.setattr(mod, "_empty_cuda_cache", lambda: None)
    with mod._CACHE_LOCK:
        mod._MODEL_CACHE.clear()
        mod._MODEL_CACHE["qwen4-test"] = {
            "backend": "llama_server",
            "close": _fake_close,
            "_refs": 0,
        }
    with mod._METRICS_LOCK:
        mod._ACTIVE_REQUESTS = 1

    client = TestClient(mod.create_app())
    busy_resp = client.post("/internal/unload", json={"force": False})
    assert busy_resp.status_code == 409

    with mod._METRICS_LOCK:
        mod._ACTIVE_REQUESTS = 0
    ok_resp = client.post("/internal/unload", json={"force": False})
    assert ok_resp.status_code == 200, ok_resp.text
    body = ok_resp.json()
    assert body["status"] == "ok"
    assert body["unloaded"] == ["qwen4-test"]
    assert body["loaded_models"] == []
    assert body["vram_used_gb"] == 0.4
    assert closed == ["closed"]


def test_tts_worker_internal_unload_and_busy_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_template_module("_test_tts_worker_unload", "colab_templates/tts_worker.py")
    monkeypatch.setattr(
        mod, "_read_gpu_metrics", lambda: {"vram_used_gb": 0.2, "vram_total_gb": 15.0}
    )
    monkeypatch.setattr(mod, "_empty_cuda_cache", lambda: None)
    with mod._CACHE_LOCK:
        mod._MODEL_CACHE.clear()
        mod._MODEL_CACHE["qwen3-tts"] = object()
    with mod._METRICS_LOCK:
        mod._ACTIVE_REQUESTS = 1

    client = TestClient(mod.create_app())
    assert client.post("/internal/unload", json={"force": False}).status_code == 409

    with mod._METRICS_LOCK:
        mod._ACTIVE_REQUESTS = 0
    resp = client.post("/internal/unload", json={"force": False})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["unloaded"] == ["qwen3-tts"]
    assert body["loaded_models"] == []


@pytest.mark.asyncio
async def test_backend_vram_unload_warmup_models_patch_and_safe_exec(tmp_path: Path) -> None:
    calls: list[tuple[str, str, Any]] = []

    def _mock_worker_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = request.content.decode("utf-8", errors="replace")
        calls.append((request.method, f"{request.url.port}{path}", body))
        if path == "/internal/unload":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "unloaded": ["qwen3-8b-instruct"],
                    "loaded_models": [],
                    "vram_used_gb": 0.5,
                    "vram_total_gb": 22.49,
                },
            )
        if path == "/internal/warmup":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "warmed": ["qwen3-8b-instruct"],
                    "loaded_models": ["qwen3-8b-instruct"],
                },
            )
        if path == "/free":
            return httpx.Response(200, content=b"")
        if path == "/cms_internal/telemetry":
            return httpx.Response(
                200,
                json={
                    "gpu_util_pct": 0.0,
                    "vram_used_gb": 0.5,
                    "vram_total_gb": 22.49,
                    "disk_free_gb": 48.0,
                    "disk_total_gb": 112.0,
                    "source": "llm_worker",
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    settings = make_settings(tmp_path / "data")
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        rm: RuntimeManager = app.state.runtime_manager
        rm._comfy_http_transport = httpx.MockTransport(_mock_worker_handler)
        await login_admin(client)
        api_key = await create_api_key(client, name="test-hotswap-key")

        # Launch a notebook-mode L4 LLM runtime
        launch = await client.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["qwen3-8b-instruct"],
                "launch_mode": "notebook",
                "instance_mode": "single",
            },
        )
        assert launch.status_code == 201, launch.text
        rt_id = str(launch.json()["id"])

        # Wait briefly for mock launch to reach ready
        rt_obj: dict[str, Any] = {}
        for _ in range(50):
            lst = await client.get("/api/admin/runtimes")
            items = lst.json()["items"]
            rt_obj = next(x for x in items if x["id"] == rt_id)
            if rt_obj["status"] == "ready":
                break
            import asyncio

            await asyncio.sleep(0.05)
        assert rt_obj["status"] == "ready"
        assert rt_obj["llm_local_port"] is not None

        # Busy guard: simulate inflight LLM request
        with rm.track_inflight("llm", rt_id):
            busy = await client.post(
                f"/api/admin/runtimes/{rt_id}/vram/unload",
                json={"engine": "llm", "force": False},
            )
            assert busy.status_code == 409
            assert busy.json()["error"]["code"] == "runtime_busy"

        # Graceful LLM VRAM unload succeeds and updates telemetry
        unloaded = await client.post(
            f"/api/admin/runtimes/{rt_id}/vram/unload",
            json={"engine": "llm", "force": False},
        )
        assert unloaded.status_code == 200, unloaded.text
        u_body = unloaded.json()
        assert u_body["unloaded_engines"] == ["llm"]
        assert u_body["unloaded_models"] == ["qwen3-8b-instruct"]
        assert u_body["vram_after_gb"] == 0.5

        # Dynamically register a ComfyUI model via PATCH /models
        bad_patch = await client.patch(
            f"/api/admin/runtimes/{rt_id}/models",
            json={"add_models": ["nonexistent-model-xyz"]},
        )
        assert bad_patch.status_code == 400

        good_patch = await client.patch(
            f"/api/admin/runtimes/{rt_id}/models",
            json={"add_models": ["flux2-klein-4b"]},
        )
        assert good_patch.status_code == 200, good_patch.text
        assert "flux2-klein-4b" in good_patch.json()["models"]

        # Warmup LLM back from local SSD
        warmed = await client.post(
            f"/api/admin/runtimes/{rt_id}/llm/warmup",
            json={"models": ["qwen3-8b-instruct"], "background": False},
        )
        assert warmed.status_code == 200, warmed.text
        assert warmed.json()["loaded_models"] == ["qwen3-8b-instruct"]

        # Safe Python exec blocks rclone / cloudflared with 400
        blocked = await client.post(
            f"/api/admin/runtimes/{rt_id}/exec-safe-python",
            json={"code": "!rclone copy gdrive:a /content/a"},
        )
        assert blocked.status_code == 400
        assert blocked.json()["error"]["code"] == "colab_watchdog_policy_blocked"

        # Safe Python exec runs legitimate code via cell_custom
        safe_res = await client.post(
            f"/api/admin/runtimes/{rt_id}/exec-safe-python",
            json={"code": "print('scavenge ok')", "sync_outputs": False},
        )
        assert safe_res.status_code == 200, safe_res.text
        assert safe_res.json()["execution"]["status"] == "succeeded"

        # Confirm Bearer API key still receives 403 on new admin endpoints (INV|AUTH)
        forbid = await client.post(
            f"/api/admin/runtimes/{rt_id}/vram/unload",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"engine": "llm"},
        )
        assert forbid.status_code == 403
        assert forbid.json()["error"]["code"] == "api_key_forbidden_on_admin"

        # Silence unused warning check
        assert TEST_ADMIN_USERNAME and TEST_ADMIN_PASSWORD


@pytest.mark.asyncio
async def test_legacy_llm_worker_404_returns_clear_conflict_error(tmp_path: Path) -> None:
    def _legacy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/unload":
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(200, json={"vram_used_gb": 19.0, "vram_total_gb": 22.5})

    settings = make_settings(tmp_path / "data")
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        app.state.runtime_manager._comfy_http_transport = httpx.MockTransport(_legacy_handler)
        await login_admin(client)
        launch = await client.post(
            "/api/admin/runtimes",
            json={"gpu_type": "L4", "models": ["qwen3-8b-instruct"], "launch_mode": "notebook"},
        )
        rt_id = str(launch.json()["id"])
        for _ in range(50):
            items = (await client.get("/api/admin/runtimes")).json()["items"]
            if next(x for x in items if x["id"] == rt_id)["status"] == "ready":
                break
            import asyncio

            await asyncio.sleep(0.05)

        res = await client.post(
            f"/api/admin/runtimes/{rt_id}/vram/unload", json={"engine": "llm"}
        )
        assert res.status_code == 409
        assert res.json()["error"]["code"] == "worker_unload_unsupported"


@pytest.mark.asyncio
async def test_warmup_runtime_llm_preserves_custom_gguf_specs_after_unload(
    tmp_path: Path,
) -> None:
    warmup_payloads: list[dict[str, Any]] = []

    def _worker_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/internal/unload":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "unloaded": ["custom-vlm-gguf-test"],
                    "loaded_models": [],
                    "vram_used_gb": 0.4,
                    "vram_total_gb": 22.5,
                },
            )
        if path == "/internal/warmup":
            parsed = json.loads(request.content.decode("utf-8"))
            warmup_payloads.append(parsed)
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "warmed": ["custom-vlm-gguf-test"],
                    "loaded_models": ["custom-vlm-gguf-test"],
                },
            )
        if path == "/cms_internal/telemetry":
            return httpx.Response(
                200,
                json={
                    "gpu_util_pct": 1.0,
                    "vram_used_gb": 12.4,
                    "vram_total_gb": 22.5,
                    "disk_free_gb": 60.0,
                    "disk_total_gb": 112.0,
                    "source": "llm_worker",
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    custom_gguf = {
        "id": "custom-vlm-gguf-test",
        "display_name": "Custom VLM GGUF Test",
        "kind": "chat",
        "engine": "llm",
        "precision": "Q4_K_M GGUF",
        "vram_gb": 12.0,
        "cold_start_eta_sec": 60,
        "compatible_gpus": ["L4", "A100"],
        "license_name": "apache-2.0",
        "license_tier": "permissive",
        "hf_repo": "example-org/Custom-VLM-GGUF",
        "default_params": {
            "backend": "llama_server",
            "gguf_file": "Custom-VLM-Q4_K_M.gguf",
            "mmproj_file": "mmproj-Custom-VLM-f16.gguf",
            "n_ctx": 32768,
            "kv_cache_type": "q8_0",
            "flash_attn": True,
        },
    }

    settings = make_settings(tmp_path / "data")
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        rm: RuntimeManager = app.state.runtime_manager
        rm._comfy_http_transport = httpx.MockTransport(_worker_handler)
        await login_admin(client)

        imp = await client.post("/api/admin/catalog/import", json={"models": [custom_gguf]})
        assert imp.status_code == 200, imp.text

        launch = await client.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["custom-vlm-gguf-test"],
                "launch_mode": "notebook",
                "instance_mode": "single",
            },
        )
        assert launch.status_code == 201, launch.text
        rt_id = str(launch.json()["id"])

        for _ in range(50):
            items = (await client.get("/api/admin/runtimes")).json()["items"]
            if next(x for x in items if x["id"] == rt_id)["status"] == "ready":
                break
            import asyncio

            await asyncio.sleep(0.05)

        unloaded = await client.post(
            f"/api/admin/runtimes/{rt_id}/vram/unload",
            json={"engine": "llm", "force": False},
        )
        assert unloaded.status_code == 200, unloaded.text

        warmed = await client.post(
            f"/api/admin/runtimes/{rt_id}/llm/warmup",
            json={"models": ["custom-vlm-gguf-test"], "background": False},
        )
        assert warmed.status_code == 200, warmed.text
        assert len(warmup_payloads) == 1
        sent = warmup_payloads[0]
        assert sent["models"] == ["custom-vlm-gguf-test"]
        specs = sent.get("model_specs")
        assert isinstance(specs, list) and len(specs) == 1
        sp0 = specs[0]
        assert sp0["id"] == "custom-vlm-gguf-test"
        assert sp0["gguf_file"] == "Custom-VLM-Q4_K_M.gguf"
        assert sp0["mmproj_file"] == "mmproj-Custom-VLM-f16.gguf"
        assert sp0["n_ctx"] == 32768
        assert sp0["kv_cache_type"] == "q8_0"
        assert sp0["flash_attn"] is True
