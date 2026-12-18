"""End-to-end tests for zero-dependency colab-studio-mcp (inference + admin modes)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.main import create_app
from app.mcp.client import StudioApiClient, StudioMcpConfig
from app.mcp.server import McpServer
from tests.conftest import (
    TEST_ADMIN_PASSWORD,
    TEST_ADMIN_USERNAME,
    create_api_key,
    login_admin,
    make_settings,
)


def test_admin_mode_rejects_non_loopback_url_by_default() -> None:
    with pytest.raises(ValueError, match="loopback"):
        StudioMcpConfig(
            base_url="https://studio.example.com",
            mode="admin",
            admin_username="admin",
            admin_password="secret",
        )
    cfg = StudioMcpConfig(
        base_url="https://studio.example.com",
        mode="admin",
        admin_username="admin",
        admin_password="secret",
        allow_remote_admin=True,
    )
    assert cfg.allow_remote_admin is True


def _decode_tool_result(resp: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    assert resp is not None and "result" in resp
    res = resp["result"]
    is_err = bool(res.get("isError"))
    text = str(res["content"][0]["text"])
    return is_err, json.loads(text)


@pytest.mark.asyncio
async def test_mcp_inference_and_admin_modes_end_to_end(tmp_path: Path) -> None:
    settings = make_settings(tmp_path / "data")
    app = create_app(settings=settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39180") as ac:
            await login_admin(ac)
            api_key = await create_api_key(ac, name="mcp-inference-key")
            launch = await ac.post(
                "/api/admin/runtimes",
                json={
                    "gpu_type": "L4",
                    "models": ["qwen3-8b-instruct"],
                    "launch_mode": "notebook",
                    "instance_mode": "single",
                    "gdrive_enabled": True,
                },
            )
            assert launch.status_code == 201, launch.text
            rt_id = str(launch.json()["id"])
            for _ in range(50):
                items = (await ac.get("/api/admin/runtimes")).json()["items"]
                if next(x for x in items if x["id"] == rt_id)["status"] == "ready":
                    break
                await asyncio.sleep(0.05)

        # --- 1) Inference mode: strictly 12 tools, scoped API key only ---
        inf_cfg = StudioMcpConfig(
            base_url="http://127.0.0.1:39180",
            mode="inference",
            api_key=api_key,
            output_dir=tmp_path / "out_inf",
        )
        inf_server = McpServer(StudioApiClient(inf_cfg, transport=httpx.ASGITransport(app=app)))
        try:
            init_resp = await inf_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26"},
                }
            )
            assert init_resp is not None
            assert init_resp["result"]["protocolVersion"] == "2025-03-26"
            assert await inf_server.handle_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            ) is None

            list_resp = await inf_server.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            )
            assert list_resp is not None
            inf_names = {t["name"] for t in list_resp["result"]["tools"]}
            assert len(inf_names) == 12
            assert "studio_list_models" in inf_names
            assert "studio_chat" in inf_names
            assert "studio_list_runtimes" not in inf_names
            assert "studio_run_safe_python" not in inf_names

            # Inference tools work with scoped API key
            is_err, models_out = _decode_tool_result(
                await inf_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "studio_list_models", "arguments": {}},
                    }
                )
            )
            assert not is_err
            assert any(m["id"] == "qwen3-8b-instruct" for m in models_out.get("data", []))

            is_err, chat_out = _decode_tool_result(
                await inf_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_chat",
                            "arguments": {"model": "qwen3-8b-instruct", "prompt": "Say hello"},
                        },
                    }
                )
            )
            assert not is_err
            assert isinstance(chat_out.get("content"), str) and len(chat_out["content"]) > 0

            # Calling an admin tool in inference mode fails cleanly with unknown_tool
            is_err, blocked_admin = _decode_tool_result(
                await inf_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_unload_vram",
                            "arguments": {"runtime_id": rt_id},
                        },
                    }
                )
            )
            assert is_err
            assert blocked_admin["error"] == "unknown_tool"
        finally:
            await inf_server.client.aclose()

        # --- 2) Admin mode: full fleet + VRAM hot-swap + Watchdog-guarded Python exec ---
        adm_cfg = StudioMcpConfig(
            base_url="http://127.0.0.1:39180",
            mode="admin",
            admin_username=TEST_ADMIN_USERNAME,
            admin_password=TEST_ADMIN_PASSWORD,
            output_dir=tmp_path / "out_adm",
        )
        adm_server = McpServer(StudioApiClient(adm_cfg, transport=httpx.ASGITransport(app=app)))
        try:
            list_resp = await adm_server.handle_message(
                {"jsonrpc": "2.0", "id": 10, "method": "tools/list"}
            )
            assert list_resp is not None
            adm_names = {t["name"] for t in list_resp["result"]["tools"]}
            assert len(adm_names) == 30
            assert "studio_switch_workload" in adm_names
            assert "studio_run_safe_python" in adm_names
            assert "studio_sync_drive_now" in adm_names
            assert "studio_mount_drive" in adm_names
            assert "studio_save_checkpoint" in adm_names
            assert "studio_load_checkpoint" in adm_names

            # List runtimes with live telemetry
            is_err, rt_out = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_list_runtimes",
                            "arguments": {"only_active": True},
                        },
                    }
                )
            )
            assert not is_err
            assert rt_out["count"] == 1
            assert rt_out["runtimes"][0]["id"] == rt_id

            # Guardrail blocks rclone / cloudflared before executing
            is_err, guard_out = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_run_safe_python",
                            "arguments": {
                                "runtime_id": rt_id,
                                "code": "!cloudflared tunnel --url http://127.0.0.1:8188",
                            },
                        },
                    }
                )
            )
            assert is_err
            assert guard_out["error"] == "colab_watchdog_policy_blocked"

            # Safe Python succeeds
            is_err, py_out = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_run_safe_python",
                            "arguments": {
                                "runtime_id": rt_id,
                                "code": "print(2 + 2)",
                                "sync_outputs": False,
                            },
                        },
                    }
                )
            )
            assert not is_err
            assert py_out["execution"]["status"] == "succeeded"

            # Hot-swap LLM -> ComfyUI (flushes Drive, unloads LLM, runs cell_comfyui)
            is_err, swap_comfy = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_switch_workload",
                            "arguments": {
                                "runtime_id": rt_id,
                                "target": "comfyui",
                                "models": ["flux2-klein-4b"],
                            },
                        },
                    }
                )
            )
            assert not is_err, swap_comfy
            assert swap_comfy["ports"]["comfyui"] is not None
            assert swap_comfy["ports"]["llm"] is not None
            assert "flux2-klein-4b" in swap_comfy["models"]
            step_names = [s["step"] for s in swap_comfy["steps"]]
            assert "sync_drive_before_swap" in step_names
            assert "unload_llm" in step_names
            assert "start_comfyui_cell" in step_names

            # GDrive immediate flush & checkpoint save/load + unsafe task_id guard
            is_err, sync_out = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 16,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_sync_drive_now",
                            "arguments": {"runtime_id": rt_id, "include_models": False},
                        },
                    }
                )
            )
            assert not is_err, sync_out
            assert sync_out["synced"] is True

            is_err, bad_ckpt = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 17,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_save_checkpoint",
                            "arguments": {
                                "runtime_id": rt_id,
                                "task_id": "../escape",
                                "state": {"step": 1},
                            },
                        },
                    }
                )
            )
            assert is_err and bad_ckpt["error"] == "invalid_argument"

            is_err, save_ckpt = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 18,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_save_checkpoint",
                            "arguments": {
                                "runtime_id": rt_id,
                                "task_id": "batch_job_01",
                                "state": {"completed": 42, "total": 100},
                                "sync_to_drive": True,
                            },
                        },
                    }
                )
            )
            assert not is_err, save_ckpt
            assert save_ckpt["drive_sync"]["synced"] is True

            is_err, load_ckpt = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 19,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_load_checkpoint",
                            "arguments": {"runtime_id": rt_id, "task_id": "batch_job_01"},
                        },
                    }
                )
            )
            assert not is_err, load_ckpt
            assert load_ckpt["task_id"] == "batch_job_01"

            # Hot-swap ComfyUI -> LLM (unloads ComfyUI, warms LLM from local SSD)
            is_err, swap_llm = _decode_tool_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 15,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_switch_workload",
                            "arguments": {
                                "runtime_id": rt_id,
                                "target": "llm",
                                "models": ["qwen3-8b-instruct"],
                            },
                        },
                    }
                )
            )
            assert not is_err, swap_llm
            step_names2 = [s["step"] for s in swap_llm["steps"]]
            assert "unload_comfyui" in step_names2
            assert "warmup_llm_from_local_ssd" in step_names2
            assert "start_llm_cell" not in step_names2
        finally:
            await adm_server.client.aclose()


@pytest.mark.asyncio
async def test_mcp_admin_mode_handles_secure_cookie_over_loopback_http(tmp_path: Path) -> None:
    """Production Studio sets Secure cookies behind TLS proxies; loopback MCP must still auth."""
    settings = make_settings(tmp_path / "data", cookie_secure=True)
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        cfg = StudioMcpConfig(
            base_url="http://127.0.0.1:39180",
            mode="admin",
            admin_username=TEST_ADMIN_USERNAME,
            admin_password=TEST_ADMIN_PASSWORD,
        )
        server = McpServer(StudioApiClient(cfg, transport=httpx.ASGITransport(app=app)))
        try:
            is_err, out = _decode_tool_result(
                await server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "studio_list_runtimes", "arguments": {}},
                    }
                )
            )
            assert not is_err, out
            assert "runtimes" in out
        finally:
            await server.client.aclose()


def test_settings_auto_appends_public_base_url_origin_to_allowed_origins(tmp_path: Path) -> None:
    s = make_settings(tmp_path / "data", public_base_url="https://studio.example.com/subpath")
    assert "https://studio.example.com" in s.allowed_origins
