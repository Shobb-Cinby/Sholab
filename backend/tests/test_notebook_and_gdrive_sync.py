"""End-to-end tests for S10: Notebook launch, live script, orphan kernel fallback, and sync."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import time
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI, Query, Response

from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.db.database import Database
from app.main import create_app
from app.notebooks.store import BUILTIN_NOTEBOOK_ID
from tests import conftest as ct


@asynccontextmanager
async def _adm(
    data_dir: Path,
    *,
    driver: MockColabDriver | None = None,
    comfy_http_transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI, MockColabDriver]]:
    drv = driver or MockColabDriver()
    deps: dict[str, Any] = {"colab_driver": drv, "inline_lifecycle": True}
    settings = ct.make_settings(data_dir)
    app = create_app(settings=settings, deps=deps)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as c,
    ):
        if comfy_http_transport is not None:
            app.state.runtime_manager._comfy_http_transport = comfy_http_transport
        await ct.login_admin(c)
        yield c, app, drv


def _load_template(name: str, mod_name: str) -> Any:
    path = ct.REPO_ROOT / "colab_templates" / name
    ct.assert_lf_line_endings([path])
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.asyncio
async def test_notebook_crud_ipynb_roundtrip_and_inv08_readonly_gets(
    isolated_data_dir: Path,
) -> None:
    async with _adm(isolated_data_dir) as (ac, app, _):
        listed = await ac.get("/api/admin/notebooks")
        assert listed.status_code == 200
        items = listed.json()["items"]
        assert any(n["id"] == BUILTIN_NOTEBOOK_ID and n["is_builtin"] for n in items)

        # Built-in template cannot be deleted
        del_builtin = await ac.delete(f"/api/admin/notebooks/{BUILTIN_NOTEBOOK_ID}")
        assert del_builtin.status_code == 409

        # Invalid GDrive folder rejected with 400
        bad = await ac.post(
            "/api/admin/notebooks",
            json={"name": "Bad", "gdrive_folder": "../escape"},
        )
        assert bad.status_code == 400
        bad2 = await ac.post(
            "/api/admin/notebooks",
            json={"name": "Bad2", "gdrive_folder": "/leading/slash"},
        )
        assert bad2.status_code == 400

        # Create -> export .ipynb -> import .ipynb round-trip
        created = await ac.post(
            "/api/admin/notebooks",
            json={
                "name": "Custom Flux Flow",
                "gdrive_folder": "Studio/Flux2026",
                "gdrive_sync_dirs": ["outputs", "workspace", "comfy_user"],
                "clone_from_id": BUILTIN_NOTEBOOK_ID,
            },
        )
        assert created.status_code == 201, created.text
        nb_id = created.json()["id"]

        exported = await ac.get(f"/api/admin/notebooks/{nb_id}/export-ipynb")
        assert exported.status_code == 200
        ipynb_doc = exported.json()
        assert ipynb_doc["nbformat"] == 4
        assert len(ipynb_doc["cells"]) == len(created.json()["cells"])

        imported = await ac.post(
            "/api/admin/notebooks/import-ipynb",
            json={
                "name": "Reimported Flux",
                "ipynb": ipynb_doc,
                "gdrive_folder": "Studio/Flux2026",
            },
        )
        assert imported.status_code == 201
        assert [c["id"] for c in imported.json()["cells"]] == [
            c["id"] for c in created.json()["cells"]
        ]

        # Launch minimal notebook runtime for INV-08 check
        rt_res = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "notebook_id": nb_id,
                "gdrive_enabled": False,
                "sync_outputs_to_vps": True,
                "notebook_cells": [
                    {
                        "id": "cell_hello",
                        "title": "Hello",
                        "cell_type": "code",
                        "kind": "custom",
                        "enabled": True,
                        "code": "print('hi')\n",
                    }
                ],
            },
        )
        assert rt_res.status_code == 201, rt_res.text
        rid = rt_res.json()["id"]

        db: Database = app.state.db
        with patch.object(db, "write_transaction", wraps=db.write_transaction) as spy:
            assert (await ac.get("/api/admin/notebooks")).status_code == 200
            assert (await ac.get(f"/api/admin/notebooks/{nb_id}")).status_code == 200
            assert (await ac.get(f"/api/admin/runtimes/{rid}/notebook")).status_code == 200
            assert (await ac.get(f"/api/admin/runtimes/{rid}/outputs")).status_code == 200
        assert spy.call_count == 0


@pytest.mark.asyncio
async def test_notebook_selective_launch_live_edit_run_and_dynamic_tunnel_upgrade(
    isolated_data_dir: Path,
) -> None:
    drv = MockColabDriver(inject_cell_errors={"RAISE_NOW": "boom cell error"})
    async with _adm(isolated_data_dir, driver=drv) as (ac, app, _):
        # Launch notebook with empty models and only custom cell enabled -> no tunnel initially
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "A100",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": False,
                "notebook_cells": [
                    {
                        "id": "cell_setup",
                        "title": "Init",
                        "cell_type": "code",
                        "kind": "custom",
                        "enabled": True,
                        "code": "print('step-1')\n",
                    },
                    {
                        "id": "cell_comfy",
                        "title": "Start ComfyUI",
                        "cell_type": "code",
                        "kind": "comfyui",
                        "enabled": False,
                        "code": "print('start comfy')\n",
                    },
                ],
            },
        )
        assert r.status_code == 201, r.text
        rt = r.json()
        rid = rt["id"]
        assert rt["status"] == "ready"
        assert rt["launch_mode"] == "notebook"
        assert rt["comfy_local_port"] is None
        assert rt["colab_web_url"].startswith("https://colab.research.google.com/")
        assert len(drv.staged_files) == 1
        assert len(drv.executed_cells) == 1
        assert drv.active_tunnels == {}

        # Live edit & run single cell with code_override + save_before_run
        c_run = await ac.post(
            f"/api/admin/runtimes/{rid}/notebook/cells/cell_setup/run",
            json={"code_override": "print('edited-live')\n", "save_before_run": True},
        )
        assert c_run.status_code == 200, c_run.text
        assert c_run.json()["status"] == "succeeded"
        nb_after = (await ac.get(f"/api/admin/runtimes/{rid}/notebook")).json()
        assert nb_after["cells"][0]["code"] == "print('edited-live')\n"

        # Now run ComfyUI cell on demand -> dynamically allocates comfy_local_port + opens tunnel!
        comfy_run = await ac.post(
            f"/api/admin/runtimes/{rid}/notebook/cells/cell_comfy/run",
            json={},
        )
        assert comfy_run.status_code == 200, comfy_run.text
        assert comfy_run.json()["status"] == "succeeded"
        rt_after = next(
            x for x in (await ac.get("/api/admin/runtimes")).json()["items"] if x["id"] == rid
        )
        assert rt_after["comfy_local_port"] is not None
        assert rt["endpoint_id"] in drv.active_tunnels

        # Verify cell SSE events were emitted
        async with app.state.db.connection() as conn:
            cur = await conn.execute(
                "SELECT event_type FROM events WHERE runtime_id = ?", (rid,)
            )
            ev_types = {str(row["event_type"]) for row in await cur.fetchall()}
            await cur.close()
        assert {"runtime.cell_started", "runtime.cell_output", "runtime.cell_finished"} <= ev_types
        assert "runtime.tunnel_reconnected" in ev_types

        # Batch run stops on error when cell triggers RAISE_NOW
        put_err = await ac.put(
            f"/api/admin/runtimes/{rid}/notebook",
            json={
                "cells": [
                    *nb_after["cells"],
                    {
                        "id": "cell_fail",
                        "title": "Fail Cell",
                        "cell_type": "code",
                        "kind": "custom",
                        "enabled": True,
                        "code": "RAISE_NOW\n",
                    },
                    {
                        "id": "cell_skip",
                        "title": "After Fail",
                        "cell_type": "code",
                        "kind": "custom",
                        "enabled": True,
                        "code": "print('should-not-run')\n",
                    },
                ]
            },
        )
        assert put_err.status_code == 200
        batch = await ac.post(
            f"/api/admin/runtimes/{rid}/notebook/run-selected",
            json={"stop_on_error": True},
        )
        assert batch.status_code == 200
        run_ids = [x["cell_id"] for x in batch.json()]
        assert "cell_fail" in run_ids
        assert "cell_skip" not in run_ids


@pytest.mark.asyncio
async def test_gdrive_oauth_nonblocking_confirm_and_bootstrap_6dir_symlinks(
    isolated_data_dir: Path, tmp_path: Path
) -> None:
    auth_url = "https://accounts.google.com/o/oauth2/mock-consent"
    drv = MockColabDriver(inject_drive_auth_url=auth_url)
    async with _adm(isolated_data_dir, driver=drv) as (ac, _app, _):
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": True,
                "gdrive_folder": "MyAI/ComfyProject",
                "gdrive_sync_dirs": [
                    "outputs", "workspace", "comfy_user", "models", "hf_cache", "custom_nodes"
                ],
                "notebook_cells": [
                    {
                        "id": "cell_gdrive",
                        "title": "Drive",
                        "cell_type": "code",
                        "kind": "gdrive_mount",
                        "enabled": True,
                        "code": "print('drive cell')\n",
                    }
                ],
            },
        )
        assert r.status_code == 201, r.text
        rt = r.json()
        rid = rt["id"]
        assert rt["status"] == "ready"
        assert rt["drive_mount_status"] == "auth_required"
        assert rt["drive_auth_url"] == auth_url

        # Confirm OAuth asynchronously unblocks waiting thread & completes symlink setup
        conf = await ac.post(f"/api/admin/runtimes/{rid}/drive/confirm-auth")
        assert conf.status_code == 200, conf.text
        assert conf.json()["drive_mount_status"] == "mounted"
        assert rt["endpoint_id"] in drv.mounted_drives
        assert any(
            c["endpoint_id"] == rt["endpoint_id"] and "MyAI/ComfyProject" in c["code"]
            for c in drv.executed_cells
        )

    # Test bootstrap_gpu.py 6-dir GDrive merge + symlink + --stage secrets preservation
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_s10_test")
    mydrive = tmp_path / "drive" / "MyDrive"
    content = tmp_path / "content"
    comfy = content / "ComfyUI"
    hf = content / "hf_cache"
    mydrive.mkdir(parents=True)
    (comfy / "models" / "loras").mkdir(parents=True)
    (comfy / "models" / "loras" / "style.safetensors").write_bytes(b"weights")
    (comfy / "output").mkdir(parents=True)
    (comfy / "output" / "img1.png").write_bytes(b"pngdata")
    (content / "outputs").mkdir(parents=True)
    (content / "workspace").mkdir(parents=True)
    (content / "workspace" / "note.txt").write_text("hello", encoding="utf-8")

    gd_root = boot.configure_gdrive_cache(
        None,
        str(comfy),
        gdrive_folder="ProjectS10/Run1",
        sync_dirs=list(boot.ALL_GDRIVE_SYNC_DIRS),
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert gd_root == mydrive / "ProjectS10" / "Run1"
    for p in (
        content / "outputs",
        content / "workspace",
        comfy / "output",
        comfy / "user",
        comfy / "models",
        hf,
        comfy / "custom_nodes",
    ):
        assert p.is_symlink(), f"Expected symlink at {p}"
    assert (gd_root / "models" / "loras" / "style.safetensors").read_bytes() == b"weights"
    assert (gd_root / "outputs" / "img1.png").read_bytes() == b"pngdata"
    assert (gd_root / "workspace" / "note.txt").read_text(encoding="utf-8") == "hello"

    sec = tmp_path / "secrets.json"
    sec.write_text('{"HF_TOKEN": "hf_test_secret_123"}', encoding="utf-8")
    boot.load_secrets_file(str(sec), unlink=False)
    assert sec.is_file()
    boot.load_secrets_file(str(sec), unlink=True)
    assert not sec.exists()


@pytest.mark.asyncio
async def test_cms_studio_bridge_outputs_proxy_403_and_realtime_sync_dedup_quota(
    isolated_data_dir: Path, tmp_path: Path
) -> None:
    bridge = _load_template("cms_studio_bridge.py", "cms_studio_bridge_s10_test")

    # Build symlinked ComfyUI/output and /content/outputs pointing to same GDrive dir (dedup test)
    comfy_root = tmp_path / "ComfyUI"
    content_outputs = tmp_path / "content" / "outputs"
    gdrive_out = tmp_path / "content" / "drive" / "MyDrive" / "MyStudio" / "outputs"
    comfy_root.mkdir(parents=True)
    content_outputs.parent.mkdir(parents=True)
    gdrive_out.mkdir(parents=True)
    (comfy_root / "output").symlink_to(gdrive_out)
    content_outputs.symlink_to(gdrive_out)

    img_file = gdrive_out / "ComfyUI_0001.png"
    img_file.write_bytes(ct.make_png())
    old_ts = time.time() - 10.0
    os.utime(img_file, (old_ts, old_ts))
    # Ignored files: dotfile, .part, and freshly written (<1.5s)
    (gdrive_out / ".hidden.png").write_bytes(ct.make_png())
    (gdrive_out / "wip.png.part").write_bytes(b"123")
    (gdrive_out / "fresh.png").write_bytes(ct.make_png())

    with (
        patch.object(bridge, "_comfy_root", return_value=comfy_root),
        patch.object(
            bridge, "_output_roots", return_value=[("comfy_output", comfy_root / "output")]
        ),
    ):
        assert bridge._resolve_safe_output_path("../etc/passwd") is None
        assert bridge._resolve_safe_output_path("/abs/path.png") is None
        assert bridge._resolve_safe_output_path("comfy_output/ComfyUI_0001.png") is not None

    # Deduplication across symlinked roots + settle check
    items = bridge._collect_output_items(
        limit=50,
        min_age_sec=1.5,
        content_outputs_dir=content_outputs,
    )
    # Note: comfy_root wasn't patched inside default _output_roots call, verify direct call cleanly
    with patch.object(bridge, "_comfy_root", return_value=comfy_root):
        items = bridge._collect_output_items(
            limit=50,
            min_age_sec=1.5,
            content_outputs_dir=content_outputs,
        )
    assert [i["filename"] for i in items] == ["ComfyUI_0001.png"]

    # Build lightweight FastAPI transport simulating ComfyUI cms_internal outputs endpoints
    png_bytes = ct.make_png(16, 12, extra_pad=256)
    mock_bridge_app = FastAPI()

    @mock_bridge_app.get("/cms_internal/outputs/list")
    async def _list_out() -> dict[str, Any]:
        return {
            "items": [
                {
                    "rel_path": "comfy_output/ComfyUI_0001.png",
                    "filename": "ComfyUI_0001.png",
                    "size_bytes": len(png_bytes),
                    "mtime": 1700000000.5,
                    "mime_type": "image/png",
                    "gdrive_path": "MyDrive/MyStudio/outputs/ComfyUI_0001.png",
                }
            ],
            "roots": ["comfy_output"],
        }

    @mock_bridge_app.get("/cms_internal/outputs/file")
    async def _get_out(path: str = Query(...)) -> Response:
        assert path == "comfy_output/ComfyUI_0001.png"
        return Response(content=png_bytes, media_type="image/png")

    bridge_transport = httpx.ASGITransport(app=mock_bridge_app)
    async with _adm(isolated_data_dir, comfy_http_transport=bridge_transport) as (ac, app, _):
        rt = (
            await ac.post(
                "/api/admin/runtimes",
                json={
                    "gpu_type": "L4",
                    "models": ["qwen-image-2.1-int8"],
                    "gdrive_enabled": False,
                    "sync_outputs_to_vps": True,
                },
            )
        ).json()
        rid = rt["id"]

        # INV-05: /comfyui/{rid}/cms_internal/outputs/* blocked with 403
        for p in ("cms_internal/outputs/list", "cms_internal/outputs/file?path=x"):
            assert (await ac.get(f"/comfyui/{rid}/{p}")).status_code == 403

        # Trigger output sync -> pulls png into StudioAssetStore with source="runtime_output"
        s1 = await ac.post(f"/api/admin/runtimes/{rid}/outputs/sync-now")
        assert s1.status_code == 200, s1.text
        assert s1.json()["synced_count"] == 1
        assert s1.json()["items"][0]["gdrive_path"] == "MyDrive/MyStudio/outputs/ComfyUI_0001.png"

        # Dedup check: second sync pulls 0 duplicates
        s2 = await ac.post(f"/api/admin/runtimes/{rid}/outputs/sync-now")
        assert s2.status_code == 200
        assert s2.json()["synced_count"] == 0

        # Asset appears in Asset Library with source="runtime_output"
        assets = (await ac.get("/api/admin/assets")).json()["items"]
        synced_assets = [a for a in assets if a["source"] == "runtime_output"]
        assert len(synced_assets) == 1
        assert synced_assets[0]["width"] == 16 and synced_assets[0]["height"] == 12

        # INV-10/Quota 507 handling: exceeds quota emits warning instead of crashing
        mgr: RuntimeManager = app.state.runtime_manager
        mgr._synced_output_keys[rid].clear()
        with patch.object(
            app.state.studio_asset_store,
            "save_file_move",
            side_effect=ct.create_app.__globals__["AppError"](
                507, "storage_quota_exceeded", "Quota full"
            )
            if "AppError" in ct.create_app.__globals__
            else __import__("app.errors", fromlist=["AppError"]).AppError(
                507, "storage_quota_exceeded", "Quota full"
            ),
        ):
            res_q = await mgr.sync_runtime_outputs_once(runtime_id=rid)
            assert res_q == []
        async with app.state.db.connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM events WHERE event_type = 'runtime.output_sync_warning' "
                "AND runtime_id = ?",
                (rid,),
            )
            warn_rows = list(await cur.fetchall())
            await cur.close()
        assert len(warn_rows) == 1
        assert json.loads(warn_rows[0]["payload_json"])["code"] == "storage_quota_exceeded"


@pytest.mark.asyncio
async def test_orphan_adoption_notebook_kernel_fallback_and_live_editing(
    isolated_data_dir: Path,
) -> None:
    ep_web = "gpu-a100-s-web01-nosshtest01"
    ep_attach = "gpu-l4-s-usc1a0-attachnb02"
    drv = MockColabDriver(inject_ssh_unavailable=True)
    drv.add_orphan_session(ep_web, gpu_type="A100", is_orphan_marker=True)

    async with _adm(isolated_data_dir, driver=drv) as (ac, app, _):
        # 1) Standard adopt fails on HTTP 404 /colab/ssh, NEVER destroys remote orphan
        bad_std = await ac.post(
            f"/api/admin/orphans/{ep_web}/adopt",
            json={"launch_mode": "standard", "attach_only": True, "engines": ["comfyui"]},
        )
        assert bad_std.status_code >= 400
        assert bad_std.json()["error"]["code"] == "adopt_ssh_unsupported"
        assert drv.stopped_endpoints == []
        assert drv.unassigned_endpoints == []
        assert ep_web in drv.remote_sessions

        # 2) Notebook adopt succeeds via kernel fallback (ssh_available=False, no dead SSH ports)
        ok_nb = await ac.post(
            f"/api/admin/orphans/{ep_web}/adopt",
            json={
                "label": "网页端孤儿笔记本接管",
                "launch_mode": "notebook",
                "notebook_id": BUILTIN_NOTEBOOK_ID,
                "gdrive_enabled": True,
                "gdrive_folder": "OrphanSaved/A100",
                "sync_outputs_to_vps": True,
                "run_cells_on_adopt": False,
            },
        )
        assert ok_nb.status_code == 201, ok_nb.text
        rt = ok_nb.json()
        rid = rt["id"]
        assert rt["status"] == "ready"
        assert rt["launch_mode"] == "notebook"
        assert rt["ssh_available"] is False
        assert rt["comfy_local_port"] is None
        assert rt["tts_local_port"] is None
        assert rt["llm_local_port"] is None
        assert rt["drive_mount_status"] == "mounted"
        assert ep_web in drv.mounted_drives

        # 3) User modifies script & executes directly on adopted orphan kernel
        nb_state = (await ac.get(f"/api/admin/runtimes/{rid}/notebook")).json()
        custom_cell = next(c for c in nb_state["cells"] if c["id"] == "cell_custom")
        custom_cell["code"] = "print('live-edited-orphan-script')\n"
        upd = await ac.put(
            f"/api/admin/runtimes/{rid}/notebook",
            json={"cells": nb_state["cells"]},
        )
        assert upd.status_code == 200

        run_res = await ac.post(
            f"/api/admin/runtimes/{rid}/notebook/cells/cell_custom/run",
            json={"code_override": "print('orphan-run-2')\n", "save_before_run": True},
        )
        assert run_res.status_code == 200, run_res.text
        assert run_res.json()["status"] == "succeeded"
        assert any(
            c["endpoint_id"] == ep_web and "orphan-run-2" in c["code"] for c in drv.executed_cells
        )

        # 4) Even without ComfyUI SSH tunnel, kernel/ContentsClient fallback syncs outputs to VPS!
        drv.remote_output_files[ep_web] = {"content/outputs/orphan_art.png": ct.make_png(10, 10)}
        synced = await ac.post(f"/api/admin/runtimes/{rid}/outputs/sync-now")
        assert synced.status_code == 200, synced.text
        assert synced.json()["synced_count"] == 1
        assert synced.json()["items"][0]["filename"] == "orphan_art.png"

        # 5) Self-healing check keeps kernel-only orphan ready without opening SSH tunnels
        mgr: RuntimeManager = app.state.runtime_manager
        heal = await mgr.check_and_heal_runtimes()
        assert rid not in heal["stopped"]
        after_heal = await mgr.get_runtime(rid)
        assert after_heal is not None and after_heal.status == "ready"
        assert ep_web not in drv.active_tunnels

        # 6) attach_only=True orphan (when SSH is available) also supports notebook editing
        drv.inject_ssh_unavailable = False
        drv.add_orphan_session(ep_attach, gpu_type="L4", is_orphan_marker=True)
        att = await ac.post(
            f"/api/admin/orphans/{ep_attach}/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert att.status_code == 201
        att_id = att.json()["id"]
        att_nb = await ac.get(f"/api/admin/runtimes/{att_id}/notebook")
        assert att_nb.status_code == 200 and len(att_nb.json()["cells"]) >= 6
        att_run = await ac.post(
            f"/api/admin/runtimes/{att_id}/notebook/cells/cell_custom/run",
            json={"code_override": "print('attach-only-edited')\n", "save_before_run": True},
        )
        assert att_run.status_code == 200 and att_run.json()["status"] == "succeeded"


def test_cms_bridge_realpath_extensions_and_bootstrap_enable_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot_path = ct.REPO_ROOT / "colab_templates" / "bootstrap_gpu.py"
    bridge_path = ct.REPO_ROOT / "colab_templates" / "cms_studio_bridge.py"
    assert b"\r" not in boot_path.read_bytes()
    assert b"\r" not in bridge_path.read_bytes()

    bridge = _load_template("cms_studio_bridge.py", "cms_studio_bridge_s102_test")
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_s102_test")

    gdrive_nodes = tmp_path / "gdrive" / "custom_nodes"
    web_real = gdrive_nodes / "MyNode" / "web"
    web_real.mkdir(parents=True)
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("# stub\n", encoding="utf-8")
    (comfy / "requirements.txt").write_text("aiohttp\n", encoding="utf-8")
    (comfy / "manager_requirements.txt").write_text("comfyui_manager==4.5\n", encoding="utf-8")
    (comfy / "custom_nodes").symlink_to(gdrive_nodes)

    fake_nodes = types.ModuleType("nodes")
    sym_web = str(comfy / "custom_nodes" / "MyNode" / "web")
    fake_nodes.EXTENSION_WEB_DIRS = {"MyNode": sym_web}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)

    seen_dirs: list[str] = []

    class _FakePromptServer:
        def add_routes(self) -> None:
            seen_dirs.append(fake_nodes.EXTENSION_WEB_DIRS["MyNode"])  # type: ignore[attr-defined]

    bridge._install_extension_web_dir_hook(_FakePromptServer)
    # Simulate a second node registered after bridge import, before PromptServer.add_routes()
    web_real2 = gdrive_nodes / "LateNode" / "js"
    web_real2.mkdir(parents=True)
    fake_nodes.EXTENSION_WEB_DIRS["LateNode"] = str(  # type: ignore[attr-defined]
        comfy / "custom_nodes" / "LateNode" / "js"
    )
    _FakePromptServer().add_routes()

    assert seen_dirs == [os.path.realpath(sym_web)]
    assert fake_nodes.EXTENSION_WEB_DIRS["MyNode"] == os.path.realpath(str(web_real))  # type: ignore[attr-defined]
    assert fake_nodes.EXTENSION_WEB_DIRS["LateNode"] == os.path.realpath(str(web_real2))  # type: ignore[attr-defined]

    profile = boot.GpuProfile("A100", "NVIDIA A100", 8, 0, "bf16", "sdpa", False, True, None)
    cmd_v4 = boot.build_comfyui_command(profile, str(comfy), 8188)
    assert "--enable-manager" in cmd_v4

    legacy_comfy = tmp_path / "ComfyUI_Legacy"
    legacy_comfy.mkdir()
    cmd_legacy = boot.build_comfyui_command(profile, str(legacy_comfy), 8188)
    assert "--enable-manager" not in cmd_legacy

    assert boot.setup_comfyui(str(comfy), dry_run=True) == comfy / "main.py"

    # Legacy folder bridge should be replaced by single-file cms_studio_bridge.py
    legacy_bridge_dir = comfy / "custom_nodes" / "cms_studio_bridge"
    legacy_bridge_dir.mkdir(parents=True, exist_ok=True)
    (legacy_bridge_dir / "__init__.py").write_text("# old\n", encoding="utf-8")
    bridge_file = boot.install_cms_studio_bridge(str(comfy))
    assert bridge_file == comfy / "custom_nodes" / "cms_studio_bridge.py"
    assert bridge_file.is_file()
    assert not legacy_bridge_dir.exists()

    # Single-file bridge _comfy_root resolves ComfyUI root even without folder_paths
    single_bridge = _load_template("cms_studio_bridge.py", "cms_studio_bridge_single_root_test")
    monkeypatch.setattr(single_bridge, "__file__", str(bridge_file))
    monkeypatch.setitem(sys.modules, "folder_paths", types.ModuleType("folder_paths"))
    assert single_bridge._comfy_root() == comfy

    # Drive-persisted custom nodes must get filtered requirements installed on fresh VM boot,
    # while built-in manager (--enable-manager) skips legacy custom_nodes/ComfyUI-Manager.
    impact_dir = gdrive_nodes / "comfyui-impact-pack"
    impact_dir.mkdir(parents=True)
    (impact_dir / "requirements.txt").write_text(
        "torch>=2.0\npiexif\n# comment\n", encoding="utf-8"
    )
    subpack_dir = gdrive_nodes / "comfyui-impact-subpack"
    subpack_dir.mkdir(parents=True)
    (subpack_dir / "requirements.txt").write_text("ultralytics>=8.3.162\n", encoding="utf-8")
    disabled_dir = gdrive_nodes / "old-node.disabled"
    disabled_dir.mkdir(parents=True)
    (disabled_dir / "requirements.txt").write_text("should-not-install\n", encoding="utf-8")
    legacy_mgr_dir = gdrive_nodes / "ComfyUI-Manager"
    legacy_mgr_dir.mkdir(parents=True)
    (legacy_mgr_dir / "requirements.txt").write_text("legacy-mgr-dep\n", encoding="utf-8")

    exec_calls: list[list[str]] = []
    installed_pkgs: list[str] = []

    def _fake_run_cmd(
        argv: list[str], *, dry_run: bool = False, check: bool = True, env: Any = None
    ) -> int:
        _ = (dry_run, check, env)
        exec_calls.append(list(argv))
        if "-r" in argv:
            req_path = Path(argv[argv.index("-r") + 1])
            if req_path.is_file():
                lines = req_path.read_text(encoding="utf-8").splitlines()
                installed_pkgs.extend(ln.strip() for ln in lines if ln.strip())
        return 0

    monkeypatch.setattr(boot, "_run_cmd", _fake_run_cmd)
    boot.install_comfy_custom_nodes(str(comfy), [], dry_run=False)
    assert not any("ComfyUI-Manager.git" in " ".join(c) for c in exec_calls)
    assert "piexif" in installed_pkgs
    assert "ultralytics>=8.3.162" in installed_pkgs
    assert "torch>=2.0" not in installed_pkgs
    assert "should-not-install" not in installed_pkgs
    assert "legacy-mgr-dep" not in installed_pkgs


@pytest.mark.asyncio
async def test_drive_confirm_auth_succeeds_while_runtime_is_bootstrapping(
    isolated_data_dir: Path,
) -> None:
    """Confirming Google Drive OAuth must not 409 when the runtime is still bootstrapping."""
    boot_started = asyncio.Event()
    release_boot = asyncio.Event()
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?client_id=test-boot-drive"

    class _SlowBootstrapDriver(MockColabDriver):
        async def bootstrap(self, handle: Any, **kw: Any) -> None:
            boot_started.set()
            await release_boot.wait()
            await super().bootstrap(handle, **kw)

    drv = _SlowBootstrapDriver(inject_drive_auth_url=auth_url)
    app = create_app(
        settings=ct.make_settings(isolated_data_dir),
        deps={"colab_driver": drv, "inline_lifecycle": False},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        await ct.login_admin(ac)

        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["qwen3-8b-instruct"],
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio/LLM",
            },
        )
        assert r.status_code == 201, r.text
        rid = r.json()["id"]

        await asyncio.wait_for(boot_started.wait(), timeout=5.0)
        cur = None
        for _ in range(30):
            lst = (await ac.get("/api/admin/runtimes")).json()["items"]
            cur = next((x for x in lst if x["id"] == rid), None)
            if (
                cur
                and cur["status"] == "bootstrapping"
                and cur["drive_mount_status"] == "auth_required"
            ):
                break
            await asyncio.sleep(0.05)
        assert cur is not None
        assert cur["status"] == "bootstrapping"
        assert cur["drive_mount_status"] == "auth_required"

        conf = await ac.post(f"/api/admin/runtimes/{rid}/drive/confirm-auth")
        assert conf.status_code == 200, conf.text
        assert conf.json()["drive_mount_status"] == "mounted"

        release_boot.set()
        for _ in range(40):
            lst = (await ac.get("/api/admin/runtimes")).json()["items"]
            cur = next((x for x in lst if x["id"] == rid), None)
            if cur and cur["status"] == "ready":
                break
            await asyncio.sleep(0.05)
        assert cur is not None and cur["status"] == "ready"


@pytest.mark.asyncio
async def test_gdrive_output_sync_skips_historical_survives_restart_deletion_and_dedups_sha256(
    isolated_data_dir: Path,
) -> None:
    """Historical GDrive files are baselined, restarts/deletions never resurrect, SHA-256 dedups."""
    from app.colab.driver import RemoteOutputFileInfo, RuntimeHandle

    now_ts = time.time()
    old_png = ct.make_png(10, 10, extra_pad=11)
    new_png = ct.make_png(12, 12, extra_pad=22)
    fresh_png = ct.make_png(14, 14, extra_pad=33)

    class _TimedOutputDriver(MockColabDriver):
        def __init__(self) -> None:
            super().__init__()
            self.timed_items: dict[str, list[tuple[str, bytes, float]]] = {}
            self.download_calls: list[str] = []

        async def list_remote_outputs(
            self, handle: RuntimeHandle, *, limit: int = 200
        ) -> list[RemoteOutputFileInfo]:
            out: list[RemoteOutputFileInfo] = []
            for rel_p, data, mt in self.timed_items.get(handle.endpoint_id, []):
                out.append(
                    RemoteOutputFileInfo(
                        rel_path=rel_p,
                        filename=Path(rel_p).name,
                        size_bytes=len(data),
                        mtime=mt,
                        mime_type="image/png",
                    )
                )
            return out[:limit]

        async def download_remote_output(
            self, handle: RuntimeHandle, remote_path: str, local_dest: Path
        ) -> None:
            self.download_calls.append(remote_path)
            for rel_p, data, _mt in self.timed_items.get(handle.endpoint_id, []):
                if rel_p == remote_path:
                    await asyncio.to_thread(local_dest.parent.mkdir, parents=True, exist_ok=True)
                    await asyncio.to_thread(local_dest.write_bytes, data)
                    return
            raise AssertionError(f"Unexpected download path: {remote_path}")

    drv = _TimedOutputDriver()
    # 1) Launch runtime with GDrive outputs enabled; remote has historical + newly generated files
    #    both exposed via dual symlink roots (content/ComfyUI/output & content/outputs).
    async with _adm(isolated_data_dir, driver=drv) as (ac, app, _):
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["qwen3-8b-instruct"],
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "gdrive_sync_dirs": ["outputs", "models"],
                "sync_outputs_to_vps": True,
            },
        )
        assert r.status_code == 201, r.text
        rt1 = r.json()
        rid1, ep1 = rt1["id"], rt1["endpoint_id"]
        drv.timed_items[ep1] = [
            ("content/ComfyUI/output/old_01.png", old_png, now_ts - 7200.0),
            ("content/outputs/old_01.png", old_png, now_ts - 7200.0),
            ("content/ComfyUI/output/new_01.png", new_png, now_ts + 5.0),
            ("content/outputs/new_01.png", new_png, now_ts + 5.0),
        ]

        s1 = await ac.post(f"/api/admin/runtimes/{rid1}/outputs/sync-now")
        assert s1.status_code == 200, s1.text
        assert s1.json()["synced_count"] == 1
        assert s1.json()["items"][0]["filename"] == "new_01.png"
        assert s1.json()["items"][0]["gdrive_path"] == "MyDrive/ColabStudio/outputs/new_01.png"
        # Historical file was never downloaded; dual-symlink new_01 was downloaded only once!
        assert len(drv.download_calls) == 1

        assets1 = (await ac.get("/api/admin/assets")).json()["items"]
        assert len(assets1) == 1
        asset1_id = assets1[0]["id"]

        async with app.state.db.connection() as conn:
            cur = await conn.execute(
                "SELECT scope_key, status FROM runtime_synced_outputs ORDER BY scope_key"
            )
            ledger = {str(row["scope_key"]): str(row["status"]) for row in await cur.fetchall()}
            await cur.close()
        assert ledger["gdrive:MyDrive/ColabStudio/outputs/old_01.png"] == "baseline"
        assert ledger["gdrive:MyDrive/ColabStudio/outputs/new_01.png"] == "synced"

    # 2) Simulate backend service restart on the same SQLite DB -> 0 files re-downloaded!
    drv.download_calls.clear()
    async with _adm(isolated_data_dir, driver=drv) as (ac, _app, _):
        s_restart = await ac.post(f"/api/admin/runtimes/{rid1}/outputs/sync-now")
        assert s_restart.status_code == 200, s_restart.text
        assert s_restart.json()["synced_count"] == 0
        assert drv.download_calls == []
        assert len((await ac.get("/api/admin/assets")).json()["items"]) == 1

        # 3) User deletes asset from VPS Asset Library -> still must NEVER resurrect!
        del_res = await ac.delete(f"/api/admin/assets/{asset1_id}")
        assert del_res.status_code in (200, 204), del_res.text
        assert len((await ac.get("/api/admin/assets")).json()["items"]) == 0

    # 4) Restart again & boot a brand-new runtime mounting the same GDrive folder -> 0 resurrected!
    drv.download_calls.clear()
    async with _adm(isolated_data_dir, driver=drv) as (ac, app, _):
        r2 = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["qwen3-8b-instruct"],
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "gdrive_sync_dirs": ["outputs", "models"],
                "sync_outputs_to_vps": True,
            },
        )
        assert r2.status_code == 201, r2.text
        rt2 = r2.json()
        rid2, ep2 = rt2["id"], rt2["endpoint_id"]
        drv.timed_items[ep2] = [
            ("content/ComfyUI/output/old_01.png", old_png, now_ts - 7200.0),
            ("content/outputs/new_01.png", new_png, now_ts + 5.0),
        ]
        s2 = await ac.post(f"/api/admin/runtimes/{rid2}/outputs/sync-now")
        assert s2.status_code == 200, s2.text
        assert s2.json()["synced_count"] == 0
        assert drv.download_calls == []
        assert len((await ac.get("/api/admin/assets")).json()["items"]) == 0

        # 5) Brand-new file syncs once; another filename with identical bytes dedups via SHA-256!
        drv.timed_items[ep2].extend([
            ("content/outputs/fresh_01.png", fresh_png, now_ts + 10.0),
            ("content/outputs/fresh_01_copy.png", fresh_png, now_ts + 12.0),
        ])
        s3 = await ac.post(f"/api/admin/runtimes/{rid2}/outputs/sync-now")
        assert s3.status_code == 200, s3.text
        assert s3.json()["synced_count"] == 1
        assert s3.json()["items"][0]["filename"] == "fresh_01.png"
        assert len((await ac.get("/api/admin/assets")).json()["items"]) == 1

        async with app.state.db.connection() as conn:
            cur = await conn.execute(
                "SELECT status FROM runtime_synced_outputs "
                "WHERE scope_key = 'gdrive:MyDrive/ColabStudio/outputs/fresh_01_copy.png'"
            )
            dup_row = await cur.fetchone()
            await cur.close()
        assert dup_row is not None and str(dup_row["status"]) == "dedup_reused"


def test_real_driver_list_remote_outputs_dedups_symlink_roots_and_sorts_newest_first(
    isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ContentsClient fallback must deduplicate mirrored symlink roots and sort newest-first."""
    from app.colab.driver import RuntimeHandle
    from app.colab.real_driver import RealColabDriver

    shared_entries = [
        {
            "name": "A_oldest.png",
            "type": "file",
            "size": 1024,
            "last_modified": "2026-12-04T10:00:00Z",
        },
        {
            "name": "B_middle.png",
            "type": "file",
            "size": 2048,
            "last_modified": "2026-12-08T10:00:00Z",
        },
        {
            "name": "Z_newest.png",
            "type": "file",
            "size": 4096,
            "last_modified": "2026-12-09T09:00:00Z",
        },
    ]

    class _FakeContentsClient:
        def __init__(self, _session: Any) -> None:
            pass

        def list_dir(self, path: str) -> dict[str, Any]:
            if path in ("content/ComfyUI/output", "content/outputs"):
                return {"type": "directory", "content": list(shared_entries)}
            raise FileNotFoundError(path)

    fake_mod = types.ModuleType("colab_cli.contents")
    fake_mod.ContentsClient = _FakeContentsClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "colab_cli.contents", fake_mod)

    drv = RealColabDriver(
        colab_config_path=isolated_data_dir / "colab-cfg",
        ssh_key_path=isolated_data_dir / "id_ed25519",
    )
    monkeypatch.setattr(drv, "_get_or_restore_session_sync", lambda _h: object())

    handle = RuntimeHandle(
        endpoint_id="gpu-l4-s-test-0001",
        gpu_type="L4",
        requested_gpu_type="L4",
        high_mem=False,
        vram_total_gb=24.0,
        session_name="rt_test_symlink",
    )
    items = drv._list_remote_outputs_sync(handle, limit=2)
    assert [i.filename for i in items] == ["Z_newest.png", "B_middle.png"]

    all_items = drv._list_remote_outputs_sync(handle, limit=50)
    assert [i.filename for i in all_items] == ["Z_newest.png", "B_middle.png", "A_oldest.png"]


@pytest.mark.asyncio
async def test_confirm_drive_auth_switches_to_mounting_immediately_under_kernel_lock(
    isolated_data_dir: Path,
) -> None:
    """Confirming Drive auth during a slow cell_env flips to mounting promptly (no 45s hang)."""
    auth_url = "https://accounts.google.com/o/oauth2/mock-locked-consent"
    cell_started = asyncio.Event()
    release_cell = asyncio.Event()

    class _SlowCellDriver(MockColabDriver):
        async def execute_kernel_cell(
            self, handle: Any, code: str, **kw: Any
        ) -> list[Any]:
            if "cell_env_marker" in code:
                cell_started.set()
                await release_cell.wait()
            return await super().execute_kernel_cell(handle, code, **kw)

    drv = _SlowCellDriver(inject_drive_auth_url=auth_url)
    app = create_app(
        settings=ct.make_settings(isolated_data_dir),
        deps={"colab_driver": drv, "inline_lifecycle": False},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        await ct.login_admin(ac)
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "notebook_cells": [
                    {
                        "id": "cell_env",
                        "title": "基础环境初始化",
                        "cell_type": "code",
                        "kind": "env_setup",
                        "enabled": True,
                        "code": "print('cell_env_marker')\n",
                    }
                ],
            },
        )
        assert r.status_code == 201, r.text
        rid = r.json()["id"]

        await asyncio.wait_for(cell_started.wait(), timeout=5.0)
        # Wait until auth_required is persisted
        cur = None
        for _ in range(40):
            lst = (await ac.get("/api/admin/runtimes")).json()["items"]
            cur = next((x for x in lst if x["id"] == rid), None)
            if cur and cur["drive_mount_status"] == "auth_required":
                break
            await asyncio.sleep(0.05)
        assert cur is not None and cur["drive_mount_status"] == "auth_required"

        # Shorten confirm wait timeout only if needed, or verify prompt mounting flip (<7s)
        t0 = time.monotonic()
        conf = await ac.post(f"/api/admin/runtimes/{rid}/drive/confirm-auth")
        elapsed = time.monotonic() - t0
        assert conf.status_code == 200, conf.text
        assert elapsed < 10.0, f"confirm-auth blocked too long: {elapsed:.2f}s"
        assert conf.json()["drive_mount_status"] == "mounting"
        assert conf.json()["drive_auth_url"] is None

        # Verify runtime.drive_mounting event was persisted for SSE clients
        events = await app.state.event_bus.replay_since(0, limit=200)
        assert any(
            e.event_type == "runtime.drive_mounting" and e.runtime_id == rid
            for e in events
        )

        # Unblock cell_env -> symlinks finish and status transitions to mounted
        release_cell.set()
        for _ in range(60):
            lst = (await ac.get("/api/admin/runtimes")).json()["items"]
            cur = next((x for x in lst if x["id"] == rid), None)
            if cur and cur["drive_mount_status"] == "mounted" and cur["status"] == "ready":
                break
            await asyncio.sleep(0.05)
        assert cur is not None
        assert cur["drive_mount_status"] == "mounted"
        assert cur["status"] == "ready"


@pytest.mark.asyncio
async def test_startup_progress_details_across_provisioning_and_bootstrapping(
    isolated_data_dir: Path,
) -> None:
    """Runtimes expose structured startup_progress details in provisioning and bootstrapping."""
    prov_entered = asyncio.Event()
    release_prov = asyncio.Event()
    boot_entered = asyncio.Event()
    release_boot = asyncio.Event()

    class _PhasedProgressDriver(MockColabDriver):
        async def provision(self, **kw: Any) -> Any:
            cb = kw.get("on_progress")
            if cb is not None:
                cb("allocating_gpu", "正在向 Google Colab 申请分配 L4 GPU", "session=test")
            prov_entered.set()
            await release_prov.wait()
            if cb is not None:
                cb("verifying_gpu", "已分配端点，校验 GPU 型号", "nvidia-smi")
            return await super().provision(**kw)

        async def bootstrap(self, handle: Any, **kw: Any) -> None:
            cb = kw.get("on_progress")
            if cb is not None:
                cb(
                    "staging_files",
                    "正在上传运行脚本：bootstrap_gpu.py",
                    "/content/bootstrap_gpu.py",
                )
                cb("downloading_models", "下载/校验模型权重与推理引擎", "downloading qwen3-8b.gguf")
            boot_entered.set()
            await release_boot.wait()
            await super().bootstrap(handle, **kw)

    drv = _PhasedProgressDriver()
    app = create_app(
        settings=ct.make_settings(isolated_data_dir),
        deps={"colab_driver": drv, "inline_lifecycle": False},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        await ct.login_admin(ac)
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": ["qwen3-8b-instruct"],
                "gdrive_enabled": False,
            },
        )
        assert r.status_code == 201, r.text
        rid = r.json()["id"]

        await asyncio.wait_for(prov_entered.wait(), timeout=5.0)
        lst = (await ac.get("/api/admin/runtimes")).json()["items"]
        rt = next(x for x in lst if x["id"] == rid)
        assert rt["status"] == "provisioning"
        prog = rt["startup_progress"]
        assert prog is not None
        assert prog["phase"] == "allocating_gpu"
        assert prog["step_total"] >= 3
        assert prog["steps"][0]["status"] == "active"

        release_prov.set()
        await asyncio.wait_for(boot_entered.wait(), timeout=5.0)
        lst = (await ac.get("/api/admin/runtimes")).json()["items"]
        rt = next(x for x in lst if x["id"] == rid)
        assert rt["status"] == "bootstrapping"
        prog = rt["startup_progress"]
        assert prog is not None
        assert prog["phase"] == "downloading_models"
        assert prog["steps"][0]["status"] == "done"
        assert any("downloading qwen3-8b.gguf" in ln for ln in prog["recent_logs"])

        release_boot.set()
        for _ in range(60):
            lst = (await ac.get("/api/admin/runtimes")).json()["items"]
            rt = next(x for x in lst if x["id"] == rid)
            if rt["status"] == "ready":
                break
            await asyncio.sleep(0.05)
        assert rt["status"] == "ready"
        assert rt["startup_progress"] is None


def test_real_driver_parse_bootstrap_progress_line() -> None:
    from app.colab.real_driver import RealColabDriver

    p1 = RealColabDriver.parse_bootstrap_progress_line(
        "\x1b[32m[bootstrap] arch=sm_89 gpu='NVIDIA L4'\x1b[0m"
    )
    assert p1 is not None and p1[0] == "bootstrapping_env" and "GPU 架构" in p1[1]

    p2 = RealColabDriver.parse_bootstrap_progress_line(
        "[bootstrap] hf_download repo=unsloth/qwen file=model.gguf -> /content/models"
    )
    assert p2 is not None and p2[0] == "downloading_models"

    p3 = RealColabDriver.parse_bootstrap_progress_line(
        "[bootstrap] exec: uv pip install --only-binary=:all: llama-cpp-python"
    )
    assert p3 is not None and p3[0] == "bootstrapping_env" and "依赖" in p3[1]

    p4 = RealColabDriver.parse_bootstrap_progress_line(
        " 45%|█████     | 45/100 [00:12<00:14, 3.2it/s]"
    )
    assert p4 is None

    p5 = RealColabDriver.parse_bootstrap_progress_line(
        "Using HF_TOKEN=hf_SecretToken1234567890abcdef"
    )
    assert p5 is not None and "hf_SecretToken1234567890abcdef" not in p5[2]


@pytest.mark.asyncio
async def test_startup_recovers_interrupted_provisioning_and_bootstrapping_safely(
    isolated_data_dir: Path,
) -> None:
    """Service restart recovers orphaned provisioning/bootstrapping without destroying remote VM."""
    from app.db.database import Database, utc_now_iso

    settings = ct.make_settings(isolated_data_dir)
    db = Database(settings.db_path)
    await db.initialize()
    now = utc_now_iso()
    ep_boot = "gpu-l4-s-interrupted-0001"
    ep_ready = "gpu-l4-s-healthy-0002"
    ins = (
        "INSERT INTO runtimes (id, label, gpu_type, requested_gpu_type, high_mem, status, "
        "models_json, endpoint_id, comfy_local_port, tts_local_port, llm_local_port, "
        "idle_timeout_sec, hard_ceiling_sec, last_activity_at, created_at, updated_at, "
        "generation, cu_per_hour, vram_used_gb, vram_total_gb, keep_alive_policy, "
        "consecutive_failures) "
        "VALUES (?, ?, 'L4', 'L4', 0, ?, '[]', ?, ?, NULL, NULL, 1800, 14400, ?, ?, ?, 1, "
        "1.94, 0.0, 22.5, ?, ?)"
    )
    async with db.write_transaction() as conn:
        await conn.execute(
            ins,
            ("rt_zombie_prov", "comfyui-1-1", "provisioning", None, 39201, now, now, now,
             "manual_sticky", 0),
        )
        await conn.execute(
            ins,
            ("rt_zombie_boot", "boot-cut", "bootstrapping", ep_boot, 39202, now, now, now,
             "idle_reap", 0),
        )
        await conn.execute(
            ins,
            ("rt_respawn_wait", "respawn-me", "provisioning", None, 39203, now, now, now,
             "auto_respawn", 1),
        )
        await conn.execute(
            ins,
            ("rt_ready_ok", "healthy", "ready", ep_ready, 39204, now, now, now,
             "manual_sticky", 0),
        )
    await db.close()

    drv = MockColabDriver()
    drv.add_orphan_session(ep_boot, gpu_type="L4", is_orphan_marker=False)
    drv.add_orphan_session(ep_ready, gpu_type="L4", is_orphan_marker=False)
    app = create_app(
        settings=settings,
        deps={"colab_driver": drv, "inline_lifecycle": False},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        await ct.login_admin(ac)
        items = {
            x["id"]: x for x in (await ac.get("/api/admin/runtimes")).json()["items"]
        }
        assert items["rt_zombie_prov"]["status"] == "error"
        assert items["rt_zombie_prov"]["comfy_local_port"] is None
        assert "服务重启" in (items["rt_zombie_prov"]["error_message"] or "")

        assert items["rt_zombie_boot"]["status"] == "error"
        assert items["rt_zombie_boot"]["comfy_local_port"] is None
        assert ep_boot in (items["rt_zombie_boot"]["error_message"] or "")

        # Tier-2 auto_respawn pending retry and healthy ready runtime stay untouched
        assert items["rt_respawn_wait"]["status"] == "provisioning"
        assert items["rt_ready_ok"]["status"] == "ready"

        # Safety invariant: never stop or unassign remote VMs on startup recovery
        assert drv.stopped_endpoints == []
        assert drv.unassigned_endpoints == []

        # Interrupted bootstrapping endpoint is immediately visible as an adoptable orphan
        orphans = (await ac.get("/api/admin/orphans")).json()["orphans"]
        assert any(o["endpoint_id"] == ep_boot for o in orphans)
        assert not any(o["endpoint_id"] == ep_ready for o in orphans)


def test_gdrive_custom_nodes_case_insensitive_merge_dedup_and_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case-variant local clones must not duplicate Drive nodes; patch is case-insensitive."""
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_ci_dedup_test")
    mydrive = tmp_path / "drive" / "MyDrive"
    content = tmp_path / "content"
    comfy = content / "ComfyUI"
    hf = content / "hf_cache"

    # Drive already holds Registry-installed lowercase Comfyui-OpenAI-API (1.1.0)
    drive_nodes = mydrive / "ColabStudio" / "custom_nodes"
    drive_openai = drive_nodes / "Comfyui-OpenAI-API"
    drive_openai.mkdir(parents=True)
    (drive_openai / "marker.txt").write_text("registry-1.1.0", encoding="utf-8")
    (drive_openai / "openai_chat_completion.py").write_text(
        'INPUTS = {"seed": ("INT", {"default": 0, "min": 0})}\n',
        encoding="utf-8",
    )

    # Local ephemeral ComfyUI (booted before Drive mounted) has uppercase git ComfyUI-OpenAI-API
    # plus a unique node that does not exist on Drive yet.
    local_nodes = comfy / "custom_nodes"
    (local_nodes / "ComfyUI-OpenAI-API").mkdir(parents=True)
    (local_nodes / "ComfyUI-OpenAI-API" / "marker.txt").write_text("git-old", encoding="utf-8")
    (local_nodes / "ComfyUI-BrandNew").mkdir(parents=True)
    (local_nodes / "ComfyUI-BrandNew" / "init.py").write_text("ok = True\n", encoding="utf-8")
    (comfy / "manager_requirements.txt").write_text("comfyui-manager\n", encoding="utf-8")

    gd_root = boot.configure_gdrive_cache(
        None,
        str(comfy),
        gdrive_folder="ColabStudio",
        sync_dirs=["custom_nodes"],
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert gd_root == mydrive / "ColabStudio"
    assert (comfy / "custom_nodes").is_symlink()

    # Drive must NOT get a duplicate uppercase ComfyUI-OpenAI-API directory
    names = sorted(p.name for p in drive_nodes.iterdir())
    assert "Comfyui-OpenAI-API" in names
    assert "ComfyUI-OpenAI-API" not in names
    assert "ComfyUI-BrandNew" in names
    assert (drive_openai / "marker.txt").read_text(encoding="utf-8") == "registry-1.1.0"

    # install_comfy_custom_nodes must NOT clone bgreene2/ComfyUI-OpenAI-API again
    exec_calls: list[list[str]] = []

    def _fake_run_cmd(
        argv: list[str], *, dry_run: bool = False, check: bool = True, env: Any = None
    ) -> int:
        _ = (dry_run, check, env)
        exec_calls.append(list(argv))
        return 0

    monkeypatch.setattr(boot, "_run_cmd", _fake_run_cmd)
    boot.install_comfy_custom_nodes(str(comfy), [], dry_run=False)
    assert not any("ComfyUI-OpenAI-API.git" in " ".join(c) for c in exec_calls)

    # Case-insensitive seed patch must have patched Comfyui-OpenAI-API/openai_chat_completion.py
    patched_src = (drive_openai / "openai_chat_completion.py").read_text(encoding="utf-8")
    assert '"control_after_generate": True' in patched_src


def test_stage_gdrive_link_installs_persisted_deps_and_restarts_running_comfyui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Late --stage gdrive-link must install Drive node deps, install bridge, and reload ComfyUI."""
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_late_link_test")
    mydrive = tmp_path / "drive" / "MyDrive"
    content = tmp_path / "content"
    comfy = content / "ComfyUI"
    hf = content / "hf_cache"

    (comfy / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)
    (comfy / "main.py").write_text("# fake comfyui\n", encoding="utf-8")
    (comfy / "manager_requirements.txt").write_text("comfyui-manager\n", encoding="utf-8")

    drive_nodes = mydrive / "ColabStudio" / "custom_nodes"
    (drive_nodes / "comfyui-impact-pack").mkdir(parents=True)
    (drive_nodes / "comfyui-impact-pack" / "requirements.txt").write_text(
        "piexif\ntorch>=2.0\n", encoding="utf-8"
    )
    (drive_nodes / "comfyui-impact-subpack").mkdir(parents=True)
    (drive_nodes / "comfyui-impact-subpack" / "requirements.txt").write_text(
        "ultralytics>=8.3.162\n", encoding="utf-8"
    )
    # Legacy bridge folder on Drive should be cleaned up and replaced with single-file bridge
    (drive_nodes / "cms_studio_bridge").mkdir(parents=True)
    (drive_nodes / "cms_studio_bridge" / "__init__.py").write_text("# old\n", encoding="utf-8")

    installed_pkgs: list[str] = []
    restart_calls: list[int] = []
    running_pid = 12345

    def _fake_run_cmd(
        argv: list[str], *, dry_run: bool = False, check: bool = True, env: Any = None
    ) -> int:
        _ = (dry_run, check, env)
        if "-r" in argv:
            req_path = Path(argv[argv.index("-r") + 1])
            if req_path.is_file():
                installed_pkgs.extend(
                    ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                )
        return 0

    def _fake_find_procs(
        comfy_dir: str, port: int, *, proc_root: Path = Path("/proc")
    ) -> list[tuple[int, list[str], dict[str, str]]]:
        _ = (comfy_dir, port, proc_root)
        return [(running_pid, [sys.executable, str(comfy / "main.py"), "--port", "8188"], {})]

    def _fake_restart(
        comfy_dir: str,
        port: int,
        *,
        procs_info: list[tuple[int, list[str], dict[str, str]]],
        log_path: Path = Path("/content/comfyui.log"),
        timeout_sec: float = 180.0,
    ) -> int:
        nonlocal running_pid
        _ = (comfy_dir, port, procs_info, log_path, timeout_sec)
        running_pid = 67890 + len(restart_calls)
        restart_calls.append(running_pid)
        return running_pid

    monkeypatch.setattr(boot, "_run_cmd", _fake_run_cmd)
    monkeypatch.setattr(boot, "_find_running_comfyui_procs", _fake_find_procs)
    monkeypatch.setattr(boot, "_restart_comfyui_daemon", _fake_restart)
    monkeypatch.setattr(boot, "_spawn_gdrive_sync_daemon", lambda **_kw: None)
    monkeypatch.setenv("CMS_GDRIVE_SYNC_CONFIG", str(tmp_path / "sync_cfg.json"))

    # First run: pulls custom_nodes locally (zero FUSE symlink), installs deps & bridge, restarts
    args = boot.parse_args(
        [
            "--stage",
            "gdrive-link",
            "--comfy-dir",
            str(comfy),
            "--gdrive-folder",
            "ColabStudio",
            "--gdrive-sync-dirs",
            "custom_nodes,comfy_user,models",
        ]
    )
    rc = boot.sync_gdrive_and_reload_comfy(
        args,
        ["custom_nodes", "comfy_user", "models"],
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert rc == 0
    assert (comfy / "custom_nodes").is_dir() and not (comfy / "custom_nodes").is_symlink()
    assert (comfy / "custom_nodes" / "comfyui-impact-pack").is_dir()
    assert (comfy / "custom_nodes" / "comfyui-impact-subpack").is_dir()
    assert "piexif" in installed_pkgs
    assert "ultralytics>=8.3.162" in installed_pkgs
    assert "torch>=2.0" not in installed_pkgs
    assert (comfy / "custom_nodes" / "cms_studio_bridge.py").is_file()
    assert not (comfy / "custom_nodes" / "cms_studio_bridge").exists()
    assert restart_calls == [67890]

    # Second run with same running PID & already-linked dirs: idempotent, no extra restart
    rc2 = boot.sync_gdrive_and_reload_comfy(
        args,
        ["custom_nodes", "comfy_user", "models"],
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert rc2 == 0
    assert restart_calls == [67890]

    # Explicit --restart-comfy forces a clean restart
    args_force = boot.parse_args(
        [
            "--stage",
            "gdrive-link",
            "--restart-comfy",
            "--comfy-dir",
            str(comfy),
            "--gdrive-folder",
            "ColabStudio",
            "--gdrive-sync-dirs",
            "custom_nodes,comfy_user,models",
        ]
    )
    rc3 = boot.sync_gdrive_and_reload_comfy(
        args_force,
        ["custom_nodes", "comfy_user", "models"],
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert rc3 == 0
    assert restart_calls == [67890, 67891]


@pytest.mark.asyncio
async def test_gdrive_link_kernel_error_surfaces_warning_in_event(
    isolated_data_dir: Path,
) -> None:
    """A failing gdrive-link kernel cell must surface a warning rather than silently succeeding."""
    drv = MockColabDriver(inject_cell_errors={"gdrive-link": "uv pip install failed"})
    app = create_app(
        settings=ct.make_settings(isolated_data_dir),
        deps={"colab_driver": drv, "inline_lifecycle": True},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        await ct.login_admin(ac)
        r = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "instance_mode": "standalone_comfy",
                "models": [],
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
            },
        )
        assert r.status_code == 201, r.text
        rid = r.json()["id"]

        # Wait briefly for background _mount_worker to finish and publish runtime.drive_mounted
        mounted_ev = None
        for _ in range(30):
            async with app.state.db.connection() as conn:
                cur = await conn.execute(
                    "SELECT payload_json FROM events "
                    "WHERE runtime_id = ? AND event_type = 'runtime.drive_mounted' "
                    "ORDER BY id DESC LIMIT 1",
                    (rid,),
                )
                row = await cur.fetchone()
            if row is not None:
                mounted_ev = json.loads(str(row["payload_json"]))
                break
            await asyncio.sleep(0.05)
        assert mounted_ev is not None
        assert "uv pip install failed" in str(mounted_ev.get("warning") or "")


def test_staged_gdrive_preserves_custom_folder_and_merge_copies_on_symlink_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staged env/llm/tts runs without --gdrive-folder must not hijack MyDrive/ColabStudio."""
    from app.notebooks.store import build_default_notebook_cells

    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_preserve_gdrive_test")
    mydrive = tmp_path / "drive" / "MyDrive"
    content = tmp_path / "content"
    comfy = content / "ComfyUI"
    hf = content / "hf_cache"
    mydrive.mkdir(parents=True)
    comfy.mkdir(parents=True)
    hf.mkdir(parents=True)

    # 1) Initial gdrive-link binds /content/hf_cache -> MyDrive/ColabStudio/hf_cache
    first_root = boot.configure_gdrive_cache(
        None,
        str(comfy),
        gdrive_folder="ColabStudio",
        sync_dirs=["hf_cache", "workspace"],
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert first_root == mydrive / "ColabStudio"
    assert hf.is_symlink() and hf.resolve() == (mydrive / "ColabStudio" / "hf_cache").resolve()

    # 2) Subsequent --stage env|llm|tts call with gdrive_folder=None must preserve ColabStudio
    preserved_root = boot.configure_gdrive_cache(
        None,
        str(comfy),
        gdrive_folder=None,
        sync_dirs=None,
        mydrive_root=str(mydrive),
        content_root=str(content),
        hf_home=str(hf),
    )
    assert preserved_root == mydrive / "ColabStudio"
    assert hf.is_symlink() and hf.resolve() == (mydrive / "ColabStudio" / "hf_cache").resolve()
    assert not (mydrive / "cms-cache").exists()
    assert not (comfy / "models").is_symlink()

    # 3) _merge_dir_contents falls back to copy2 when symlink_to raises OSError on Drive FUSE
    src_dir = tmp_path / "local_models"
    dst_dir = tmp_path / "drive_models"
    blob_file = tmp_path / "real_weight.safetensors"
    blob_file.write_bytes(b"real-weight-bytes")
    src_dir.mkdir()
    (src_dir / "model.safetensors").symlink_to(blob_file)

    orig_symlink_to = Path.symlink_to

    def _fail_on_dst(self: Path, target: Any, *args: Any, **kwargs: Any) -> None:
        if self.parent == dst_dir:
            raise OSError("Operation not supported on FUSE")
        orig_symlink_to(self, target, *args, **kwargs)

    monkeypatch.setattr(Path, "symlink_to", _fail_on_dst)
    boot._merge_dir_contents(src_dir, dst_dir)
    assert (dst_dir / "model.safetensors").read_bytes() == b"real-weight-bytes"
    assert not (src_dir / "model.safetensors").exists()

    # 4) Default notebook cells pass --gdrive-folder on env, comfyui, llm, and tts cells
    cells = {
        c.id: c.code
        for c in build_default_notebook_cells(
            gdrive_folder="CustomStudio", sync_dirs=["hf_cache", "outputs"]
        )
    }
    for cid in ("cell_gdrive", "cell_env", "cell_comfyui", "cell_llm", "cell_tts"):
        assert "--gdrive-folder" in cells[cid], f"{cid} missing --gdrive-folder"
        assert "CustomStudio" in cells[cid], f"{cid} missing CustomStudio folder"
    assert "--secrets-file" in cells["cell_gdrive"]


@pytest.mark.asyncio
async def test_rclone_gdrive_vault_validation_redaction_and_zero_click_mount(
    isolated_data_dir: Path,
) -> None:
    """rclone_gdrive_conf enables zero-click GDrive mount and falls back when cleared."""
    from app.errors import redact_secrets

    secret_refresh = "1//0gTEST_REFRESH_TOKEN_SECRET_VALUE_987654"
    secret_client = "GOCSPX-TestSecretClientKey123456"
    raw_legacy_tok = json.dumps({
        "access_token": "ya29.test_access_token_xyz",
        "token_type": "Bearer",
        "refresh_token": secret_refresh,
        "expiry": "2026-12-31T00:00:00Z",
    })
    custom_json_tok = json.dumps({
        "client_id": "123456.apps.googleusercontent.com",
        "client_secret": secret_client,
        "access_token": "ya29.test_access_token_xyz",
        "token_type": "Bearer",
        "refresh_token": secret_refresh,
        "expiry": "2026-12-31T00:00:00Z",
    })
    custom_ini = (
        "[my_drive]\n"
        "type = drive\n"
        "client_id = 123456.apps.googleusercontent.com\n"
        f"client_secret = {secret_client}\n"
        "scope = drive\n"
        f"token = {raw_legacy_tok}\n"
    )

    redacted = redact_secrets(f"client_secret = {secret_client}\ntoken={secret_refresh}")
    assert secret_client not in redacted and secret_refresh not in redacted

    drv = MockColabDriver(inject_drive_auth_url="https://accounts.google.com/o/oauth2/mock")
    async with _adm(isolated_data_dir, driver=drv) as (c, app, _d):
        # 1) Reject malformed configs AND legacy default-client tokens lacking client_id/secret
        bad = await c.put(
            "/api/admin/keys/secrets", json={"rclone_gdrive_conf": "[s3]\ntype = s3\n"}
        )
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_rclone_config"
        bad_json = await c.put("/api/admin/keys/secrets", json={"rclone_gdrive_conf": '{"foo":1}'})
        assert bad_json.status_code == 400
        bad_legacy = await c.put(
            "/api/admin/keys/secrets", json={"rclone_gdrive_conf": raw_legacy_tok}
        )
        assert bad_legacy.status_code == 400
        assert "client_id" in bad_legacy.json()["error"]["message"]

        # 2) Custom OAuth JSON wraps cleanly into [gdrive] and marks Direct Drive API v3 ready
        r_json = await c.put(
            "/api/admin/keys/secrets",
            json={"hf_token": "hf_testtoken12345678", "rclone_gdrive_conf": custom_json_tok},
        )
        assert r_json.status_code == 200
        body_j = r_json.json()
        assert body_j["rclone_gdrive_configured"] is True
        assert body_j["rclone_gdrive_api_ready"] is True
        assert body_j["rclone_gdrive_auth_kind"] == "oauth_custom"
        assert body_j["rclone_gdrive_remote"] == "gdrive"
        assert secret_refresh not in str(body_j) and "ya29.test" not in str(body_j)

        # 3) Full INI with custom client_id / client_secret
        r_ini = await c.put("/api/admin/keys/secrets", json={"rclone_gdrive_conf": custom_ini})
        assert r_ini.status_code == 200
        body_i = r_ini.json()
        assert body_i["rclone_gdrive_remote"] == "my_drive"
        assert body_i["rclone_gdrive_api_ready"] is True
        assert "自定义 OAuth Client" in (body_i["rclone_gdrive_masked"] or "")
        assert secret_client not in str(body_i) and secret_refresh not in str(body_i)

        # 4) Launching with gdrive_enabled=True skips Colab native OAuth and uses pure-Python API
        r_rt = await c.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "instance_mode": "standalone_comfy",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
            },
        )
        assert r_rt.status_code == 201
        rt1 = r_rt.json()
        assert rt1["drive_mount_status"] == "mounted"
        assert rt1["drive_auth_url"] is None
        assert drv.mounted_drives == []  # zero native Colab OAuth mount calls!
        assert any(s.get("has_secrets") for s in drv.staged_files)
        assert any(
            "--stage', 'gdrive-link'" in cell["code"] and "--secrets-file" in cell["code"]
            for cell in drv.executed_cells
        )

        # 4b) Pre-existing legacy default-client vault entry NEVER runs rclone; auto-falls back
        #     to official Colab native Drive mount (colab_native_sync cold warehouse).
        from app.auth.secrets_vault import RUNTIME_SECRETS_KEY, _encrypt_payload

        legacy_enc = _encrypt_payload(
            {
                "hf_token": "hf_testtoken12345678",
                "rclone_gdrive_conf": (
                    f"[gdrive]\ntype = drive\nscope = drive\ntoken = {raw_legacy_tok}\n"
                ),
            },
            app.state.settings.session_secret,
        )
        async with app.state.db.write_transaction() as conn:
            await conn.execute(
                "UPDATE settings_kv SET value_json = ? WHERE key = ?",
                (legacy_enc, RUNTIME_SECRETS_KEY),
            )
        r_sec_leg = await c.get("/api/admin/keys/secrets")
        assert r_sec_leg.status_code == 200
        leg_body = r_sec_leg.json()
        assert leg_body["rclone_gdrive_configured"] is True
        assert leg_body["rclone_gdrive_api_ready"] is False
        assert leg_body["rclone_gdrive_auth_kind"] == "legacy_rclone_default"
        assert "旧版默认 OAuth Client" in (leg_body["rclone_gdrive_masked"] or "")

        r_rt_leg = await c.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "T4",
                "models": [],
                "instance_mode": "standalone_comfy",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
            },
        )
        assert r_rt_leg.status_code == 201
        rt_leg = r_rt_leg.json()
        assert rt_leg["drive_mount_status"] == "auth_required"
        assert rt_leg["drive_auth_url"] == "https://accounts.google.com/o/oauth2/mock"

        # 5) Clearing rclone_gdrive_conf preserves hf_token and uses Colab native cold warehouse
        r_clr = await c.put("/api/admin/keys/secrets", json={"rclone_gdrive_conf": ""})
        assert r_clr.status_code == 200
        clr_body = r_clr.json()
        assert clr_body["rclone_gdrive_configured"] is False
        assert clr_body["rclone_gdrive_api_ready"] is False
        assert clr_body["hf_token_configured"] is True

        r_rt2 = await c.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "T4",
                "models": [],
                "instance_mode": "standalone_comfy",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
            },
        )
        assert r_rt2.status_code == 201
        rt2 = r_rt2.json()
        assert rt2["drive_mount_status"] == "auth_required"
        assert rt2["drive_auth_url"] == "https://accounts.google.com/o/oauth2/mock"

        r_conf = await c.post(f"/api/admin/runtimes/{rt2['id']}/drive/confirm-auth")
        assert r_conf.status_code == 200, r_conf.text
        assert r_conf.json()["drive_mount_status"] == "mounted"
        assert rt2["endpoint_id"] in drv.mounted_drives


def test_bootstrap_gpu_zero_fuse_rclone_sync_organized_hf_backup_and_no_fuse_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure-Python Drive API v3 + Colab native cold-warehouse E2E: ZERO rclone binary,
    ZERO subprocess in cms_gdrive_sync, real HTTP Drive v3 resumable upload & range download,
    OAuth2 refresh, organized HF auto-backup, cold/hot discovery, tar snapshot safety, daemon."""
    import http.server
    import io as _io
    import re as _re
    import stat
    import tarfile
    import threading
    from urllib import parse as _uparse

    gds = _load_template("cms_gdrive_sync.py", "cms_gdrive_sync")
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_drive_api_test")
    bridge = _load_template("cms_studio_bridge.py", "cms_studio_bridge_drive_api_test")
    llm_w = _load_template("llm_worker.py", "llm_worker_drive_api_test")

    # 0) Hard invariants: ZERO rclone binary download, ZERO subprocess in cms_gdrive_sync, ZERO FUSE
    assert not hasattr(gds, "subprocess")
    assert not hasattr(gds, "run_rclone")
    assert not hasattr(boot, "_ensure_rclone_binary")
    assert not hasattr(boot, "_ensure_fusermount_helper")
    assert not hasattr(boot, "_run_rclone_mount_daemon")
    assert not hasattr(boot, "ensure_rclone_gdrive_mounted")

    # 1) load_secrets_file exports HF_TOKEN but NEVER leaks RCLONE_GDRIVE_CONF into os.environ
    sec_file = tmp_path / "secrets.json"
    sample_ini = (
        "[gdrive]\n"
        "type = drive\n"
        "client_id = cid_test.apps.googleusercontent.com\n"
        "client_secret = GOCSPX-test-secret\n"
        'token = {"access_token":"ya29.abc","refresh_token":"1//xyz"}\n'
    )
    sec_file.write_text(
        json.dumps({"hf_token": "hf_abc123456789", "rclone_gdrive_conf": sample_ini}),
        encoding="utf-8",
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("RCLONE_GDRIVE_CONF", raising=False)
    monkeypatch.delenv("rclone_gdrive_conf", raising=False)
    returned_conf = boot.load_secrets_file(str(sec_file), unlink=False)
    assert os.environ.get("HF_TOKEN") == "hf_abc123456789"
    assert returned_conf == sample_ini.strip()
    assert "RCLONE_GDRIVE_CONF" not in os.environ and "rclone_gdrive_conf" not in os.environ
    assert stat.S_IMODE(sec_file.stat().st_mode) == 0o600
    boot._strip_rclone_secret_from_file(str(sec_file))
    assert json.loads(sec_file.read_text(encoding="utf-8")) == {"hf_token": "hf_abc123456789"}

    # 2) Organized Google Drive folder taxonomy (NO flat pileups!)
    assert gds.build_comfy_model_relpath(
        "diffusion_models", "qwen_img.safetensors", repo_id="Comfy-Org/Qwen-Image_ComfyUI"
    ) == "models/comfyui/diffusion_models/Comfy-Org/Qwen-Image_ComfyUI/qwen_img.safetensors"
    assert gds.build_comfy_model_relpath(
        "loras", "style.safetensors", source_url="https://civitai.com/api/download/models/123"
    ) == "models/comfyui/loras/_direct/civitai.com/style.safetensors"
    assert gds.build_llm_gguf_relpath(
        "unsloth/gemma-4-26B-A4B-it-GGUF", "Q4_K_M/gemma-4-00001-of-00002.gguf"
    ) == "models/llm/gguf/unsloth/gemma-4-26B-A4B-it-GGUF/Q4_K_M/gemma-4-00001-of-00002.gguf"
    assert gds.build_llm_transformers_relpath("Qwen/Qwen2.5-VL-7B-Instruct") == (
        "models/llm/transformers/Qwen/Qwen2.5-VL-7B-Instruct"
    )
    assert gds.build_tts_repo_relpath("Qwen/Qwen3-TTS-12Hz-1.7B-Base") == (
        "models/tts/Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    )
    assert gds.build_voice_finetune_relpath("voc_alice", "ft_001") == (
        "training/voice_finetune/voc_alice/ft_001"
    )
    assert gds.remote_target({"remote_root": "gdrive:ColabStudio"}, "models/llm") == (
        "gdrive:ColabStudio/models/llm"
    )
    assert gds.remote_target({"remote_root": "gdrive:"}, "models/llm") == "gdrive:models/llm"

    # 3) Credential capability inspection & legacy default client rejection
    assert gds.inspect_credentials_capability(sample_ini)["can_use_direct_api"] is True
    legacy_ini = (
        "[gdrive]\ntype = drive\n"
        'token = {"access_token":"ya29.old","refresh_token":"1//old"}\n'
    )
    assert gds.inspect_credentials_capability(legacy_ini)["auth_kind"] == "legacy_rclone_default"
    with pytest.raises(gds.GDriveLegacyClientError):
        boot.setup_gdrive_sync(
            gdrive_folder="ColabStudio",
            mydrive_root=str(tmp_path / "no_drive_mount"),
            rclone_conf_text=legacy_ini,
            conf_path=tmp_path / "legacy.conf",
            config_path=tmp_path / "legacy_cfg.json",
            pull_state=False,
            start_daemon=False,
        )

    # 4) Real in-process HTTP Google Drive API v3 server (OAuth2 refresh + folders + resumable 308)
    state_lock = threading.Lock()
    next_id = [100]
    nodes: dict[str, dict[str, Any]] = {
        "root": {"id": "root", "name": "MyDrive", "mimeType": gds.FOLDER_MIME, "parent": None},
    }
    blobs: dict[str, bytes] = {}
    upload_sessions: dict[str, dict[str, Any]] = {}
    token_refreshes = [0]
    chunk_308_count = [0]

    def _new_id(prefix: str) -> str:
        next_id[0] += 1
        return f"{prefix}_{next_id[0]}"

    def _seed_folder(parent_id: str, name: str) -> str:
        for nd in nodes.values():
            if (
                nd["parent"] == parent_id
                and nd["name"] == name
                and nd["mimeType"] == gds.FOLDER_MIME
            ):
                return str(nd["id"])
        fid = _new_id("fld")
        nodes[fid] = {
            "id": fid, "name": name, "mimeType": gds.FOLDER_MIME, "parent": parent_id,
            "modifiedTime": "2026-12-15T10:00:00Z",
        }
        return fid

    def _seed_file(path_parts: list[str], data: bytes) -> str:
        cur = "root"
        for seg in path_parts[:-1]:
            cur = _seed_folder(cur, seg)
        fid = _new_id("fil")
        nodes[fid] = {
            "id": fid,
            "name": path_parts[-1],
            "mimeType": "application/octet-stream",
            "parent": cur,
            "size": str(len(data)),
            "modifiedTime": "2026-12-15T10:00:00Z",
        }
        blobs[fid] = data
        return fid

    def _resolve_tree_path(rel_parts: list[str]) -> bytes | None:
        cur = "root"
        for seg in rel_parts[:-1]:
            nxt = next(
                (
                    nd["id"]
                    for nd in nodes.values()
                    if nd["parent"] == cur
                    and nd["name"] == seg
                    and nd["mimeType"] == gds.FOLDER_MIME
                ),
                None,
            )
            if nxt is None:
                return None
            cur = str(nxt)
        leaf = next(
            (
                nd["id"]
                for nd in nodes.values()
                if nd["parent"] == cur and nd["name"] == rel_parts[-1]
                and nd["mimeType"] != gds.FOLDER_MIME
            ),
            None,
        )
        return blobs.get(str(leaf)) if leaf else None

    # Pre-seed organized + legacy models + workspace file on Drive
    _seed_file(
        ["ColabStudio", "models", "comfyui", "checkpoints", "OrgA", "RepoA",
         "organized_ckpt.safetensors"],
        b"ORG_CKPT" * 1024,
    )
    _seed_file(
        ["ColabStudio", "models", "checkpoints", "legacy_ckpt.safetensors"],
        b"LEG_CKPT" * 512,
    )
    _seed_file(
        ["ColabStudio", "models", "checkpoints", "organized_ckpt.safetensors"],
        b"OLD_FLAT" * 128,
    )
    _seed_file(
        ["ColabStudio", "models", "comfyui", "ultralytics", "bbox", "OrgB", "Det",
         "face_yolov8m.pt"],
        b"YOLO" * 256,
    )
    _seed_file(
        ["ColabStudio", "models", "llm", "gguf", "unsloth", "gemma-4-26B", "gemma.gguf"],
        b"GGUF" + b"\x00" * 1_100_000,
    )
    _seed_file(
        ["ColabStudio", "workspace", "notes.txt"],
        b"hello from drive v3",
    )

    class _DriveV3Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(
            self,
            code: int,
            payload: dict[str, Any],
            extra_hdrs: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_hdrs:
                for k, v in extra_hdrs.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != "Bearer ya29.fresh_mock_token":
                self._send_json(401, {"error": {"code": 401, "message": "Invalid Credentials"}})
                return False
            return True

        def do_POST(self) -> None:  # noqa: N802
            parsed = _uparse.urlsplit(self.path)
            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""
            if parsed.path == "/oauth2/token":
                form = _uparse.parse_qs(body.decode("utf-8"))
                assert form.get("client_id") == ["cid_test.apps.googleusercontent.com"]
                assert form.get("client_secret") == ["GOCSPX-test-secret"]
                assert form.get("refresh_token") == ["1//refresh_real_v3"]
                with state_lock:
                    token_refreshes[0] += 1
                self._send_json(
                    200,
                    {
                        "access_token": "ya29.fresh_mock_token",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                    },
                )
                return
            if not self._check_auth():
                return
            if parsed.path == "/drive/v3/files":
                meta = json.loads(body.decode("utf-8"))
                parent = (meta.get("parents") or ["root"])[0]
                with state_lock:
                    fid = _seed_folder(str(parent), str(meta["name"]))
                self._send_json(200, {"id": fid, "name": meta["name"]})
                return
            if parsed.path == "/upload/drive/v3/files":
                meta = json.loads(body.decode("utf-8"))
                sid = _new_id("up")
                with state_lock:
                    upload_sessions[sid] = {
                        "name": str(meta["name"]),
                        "parent": str((meta.get("parents") or ["root"])[0]),
                        "target_id": None,
                        "buf": bytearray(),
                        "total": int(self.headers.get("X-Upload-Content-Length") or "0"),
                    }
                loc = f"http://127.0.0.1:{srv.server_port}/upload_session/{sid}"
                self._send_json(200, {}, {"Location": loc})
                return
            self._send_json(404, {"error": "not found"})

        def do_PATCH(self) -> None:  # noqa: N802
            parsed = _uparse.urlsplit(self.path)
            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""
            if not self._check_auth():
                return
            if parsed.path.startswith("/upload/drive/v3/files/"):
                fid = parsed.path.rsplit("/", 1)[-1]
                meta = json.loads(body.decode("utf-8")) if body else {}
                sid = _new_id("up")
                with state_lock:
                    existing = nodes[fid]
                    upload_sessions[sid] = {
                        "name": str(meta.get("name") or existing["name"]),
                        "parent": str(existing["parent"]),
                        "target_id": fid,
                        "buf": bytearray(),
                        "total": int(self.headers.get("X-Upload-Content-Length") or "0"),
                    }
                loc = f"http://127.0.0.1:{srv.server_port}/upload_session/{sid}"
                self._send_json(200, {}, {"Location": loc})
                return
            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:  # noqa: N802
            parsed = _uparse.urlsplit(self.path)
            cl = int(self.headers.get("Content-Length") or "0")
            chunk = self.rfile.read(cl) if cl > 0 else b""
            if not parsed.path.startswith("/upload_session/"):
                self._send_json(404, {"error": "not found"})
                return
            sid = parsed.path.rsplit("/", 1)[-1]
            with state_lock:
                sess = upload_sessions[sid]
                cr = self.headers.get("Content-Range") or ""
                if cr.startswith("bytes */"):
                    cur_len = len(sess["buf"])
                    self.send_response(308)
                    if cur_len > 0:
                        self.send_header("Range", f"bytes=0-{cur_len - 1}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                m = _re.match(r"bytes (\d+)-(\d+)/(\d+)", cr)
                if m:
                    start, end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    sess["buf"][start : end + 1] = chunk
                    if end + 1 < total:
                        chunk_308_count[0] += 1
                        self.send_response(308)
                        self.send_header("Range", f"bytes=0-{end}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                else:
                    sess["buf"] = bytearray(chunk)
                fid = sess["target_id"] or _new_id("fil")
                data_bytes = bytes(sess["buf"])
                nodes[fid] = {
                    "id": fid,
                    "name": sess["name"],
                    "mimeType": "application/octet-stream",
                    "parent": sess["parent"],
                    "size": str(len(data_bytes)),
                    "modifiedTime": "2026-12-15T12:00:00Z",
                }
                blobs[fid] = data_bytes
                upload_sessions.pop(sid, None)
            self._send_json(200, {"id": fid, "size": str(len(data_bytes))})

        def do_GET(self) -> None:  # noqa: N802
            parsed = _uparse.urlsplit(self.path)
            qs = _uparse.parse_qs(parsed.query)
            if not self._check_auth():
                return
            if parsed.path == "/drive/v3/files":
                q = (qs.get("q") or [""])[0]
                pm = _re.search(r"'([^']+)' in parents", q)
                parent_id = pm.group(1) if pm else None
                nm = _re.search(r"name = '([^']+)'", q)
                want_name = nm.group(1) if nm else None
                want_folder = f"mimeType = '{gds.FOLDER_MIME}'" in q
                want_not_folder = f"mimeType != '{gds.FOLDER_MIME}'" in q
                with state_lock:
                    matched = []
                    for nd in nodes.values():
                        if parent_id is not None and nd["parent"] != parent_id:
                            continue
                        if want_name is not None and nd["name"] != want_name:
                            continue
                        if want_folder and nd["mimeType"] != gds.FOLDER_MIME:
                            continue
                        if want_not_folder and nd["mimeType"] == gds.FOLDER_MIME:
                            continue
                        matched.append(dict(nd))
                self._send_json(200, {"files": matched})
                return
            if parsed.path.startswith("/drive/v3/files/"):
                fid = parsed.path.rsplit("/", 1)[-1]
                with state_lock:
                    nd = nodes.get(fid)
                    blob = blobs.get(fid)
                if nd is None:
                    self._send_json(404, {"error": "not found"})
                    return
                if (qs.get("alt") or [""])[0] == "media" and blob is not None:
                    rng = self.headers.get("Range") or ""
                    rm = _re.match(r"bytes=(\d+)-", rng)
                    if rm:
                        off = int(rm.group(1))
                        part = blob[off:]
                        self.send_response(206)
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(blob)))
                        self.end_headers()
                        self.wfile.write(blob)
                    return
                self._send_json(200, nd)
                return
            self._send_json(404, {"error": "not found"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DriveV3Handler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}"
        conf_ini = (
            "[gdrive]\n"
            "type = drive\n"
            "client_id = cid_test.apps.googleusercontent.com\n"
            "client_secret = GOCSPX-test-secret\n"
            f"api_base_url = {base_url}/drive/v3\n"
            f"upload_base_url = {base_url}/upload/drive/v3\n"
            f"token_uri = {base_url}/oauth2/token\n"
            'token = {"access_token":"ya29.expired","refresh_token":"1//refresh_real_v3",'
            '"expiry":"2020-01-01T00:00:00Z"}\n'
        )
        conf_path = tmp_path / "cms" / "gdrive_auth.conf"
        cfg_json = tmp_path / "cms_gdrive_sync.json"
        content_dir = tmp_path / "content"
        comfy_dir = content_dir / "ComfyUI"
        queue_dir = tmp_path / "backup_queue"
        status_json = tmp_path / "sync_status.json"

        monkeypatch.setenv("CMS_GDRIVE_SYNC_CONFIG", str(cfg_json))
        monkeypatch.setenv("CMS_GDRIVE_BACKUP_QUEUE_DIR", str(queue_dir))
        monkeypatch.setenv("CMS_MIN_FREE_SSD_GB", "0")
        monkeypatch.setattr(gds, "UPLOAD_CHUNK_BYTES", 256 * 1024)

        cfg = boot.setup_gdrive_sync(
            gdrive_folder="ColabStudio",
            comfy_dir=str(comfy_dir),
            content_root=str(content_dir),
            mydrive_root=str(tmp_path / "no_native_mount"),
            rclone_conf_text=conf_ini,
            conf_path=conf_path,
            config_path=cfg_json,
            pull_state=True,
            start_daemon=False,
        )
        assert cfg is not None and cfg["mode"] == "gdrive_api"
        assert token_refreshes[0] >= 1
        assert stat.S_IMODE(conf_path.stat().st_mode) == 0o600
        assert cfg_json.is_file()
        raw_cfg_txt = cfg_json.read_text(encoding="utf-8")
        assert "refresh_real_v3" not in raw_cfg_txt and "GOCSPX-test-secret" not in raw_cfg_txt
        # pull_startup_state pulled workspace/notes.txt via Drive API v3
        assert (content_dir / "workspace" / "notes.txt").read_bytes() == b"hello from drive v3"

        # 5) Cold model discovery merges organized + legacy and prefers organized path
        gds.invalidate_comfy_models_cache()
        cold = gds.list_comfy_drive_models(cfg, force_refresh=True)
        ckpts = {item["filename"]: item for item in cold["checkpoints"]}
        assert ckpts["organized_ckpt.safetensors"]["gdrive_relpath"] == (
            "models/comfyui/checkpoints/OrgA/RepoA/organized_ckpt.safetensors"
        )
        assert ckpts["legacy_ckpt.safetensors"]["gdrive_relpath"] == (
            "models/checkpoints/legacy_ckpt.safetensors"
        )
        assert cold["ultralytics/bbox"][0]["filename"] == "face_yolov8m.pt"

        # 6) cms_studio_bridge lists Drive cold models alongside local SSD & stages via Drive API v3
        monkeypatch.setattr(bridge, "_comfy_root", lambda: comfy_dir)
        monkeypatch.setattr(bridge, "_local_models_root", lambda: content_dir / "local_models")
        folders = bridge._collect_installed_folders()
        ckpt_rows = {f["filename"]: f for f in folders["checkpoints"]}
        assert ckpt_rows["organized_ckpt.safetensors"]["storage_location"] == "gdrive"
        assert ckpt_rows["organized_ckpt.safetensors"]["gdrive_backed"] is True
        bridge._DOWNLOAD_TASKS["stg_test1"] = {
            "task_id": "stg_test1", "filename": "organized_ckpt.safetensors",
            "target_subdir": "checkpoints", "source": "gdrive_stage", "status": "queued",
        }
        bridge._run_stage_local_worker(
            "stg_test1",
            "checkpoints",
            "organized_ckpt.safetensors",
            gdrive_relpath="models/comfyui/checkpoints/OrgA/RepoA/organized_ckpt.safetensors",
            remote_size=len(b"ORG_CKPT" * 1024),
        )
        assert bridge._DOWNLOAD_TASKS["stg_test1"]["status"] == "completed"
        assert (
            content_dir / "local_models" / "checkpoints" / "organized_ckpt.safetensors"
        ).read_bytes() == b"ORG_CKPT" * 1024

        # 7) HF download auto-queues organized Google Drive backup (>256KB to exercise 308 chunks!)
        fake_hf_file = tmp_path / "hf_blob.safetensors"
        fake_hf_bytes = b"WEIGHT_DATA_" * 30_000  # ~360 KB -> 2 chunks (308 + 200)
        fake_hf_file.write_bytes(fake_hf_bytes)
        fake_hf_mod = types.SimpleNamespace(
            hf_hub_download=lambda repo_id, filename, **_kw: str(fake_hf_file)
        )
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)
        boot.download_comfy_hf_files(
            str(comfy_dir),
            [
                {
                    "repo_id": "Comfy-Org/Flux3",
                    "filename": "split/flux3.safetensors",
                    "target_subdir": "diffusion_models",
                }
            ],
        )
        pulled_gguf = llm_w._locate_or_download_gguf_asset(
            "unsloth/gemma-4-26B", "gemma.gguf", str(tmp_path / "hf_cache")
        )
        assert pulled_gguf.is_file() and pulled_gguf.stat().st_size == 1_100_004
        new_gguf = llm_w._locate_or_download_gguf_asset(
            "example-org/Qwen3-35B-GGUF", "Q4/qwen3-00001-of-00002.gguf", str(tmp_path / "hf_cache")
        )
        assert new_gguf.is_file()

        # 8) Background sync daemon drains queued HF model backups via real Drive API v3 resumable
        (content_dir / "outputs").mkdir(parents=True, exist_ok=True)
        out_img = content_dir / "outputs" / "img1.png"
        out_img.write_bytes(b"\x89PNG\r\n\x1a\nhello")
        os.utime(out_img, (time.time() - 10, time.time() - 10))
        rc_daemon = boot.run_gdrive_sync_daemon(
            comfy_dir=str(comfy_dir),
            content_root=str(content_dir),
            interval_sec=0.1,
            config_path=cfg_json,
            status_path=status_json,
            queue_dir=queue_dir,
            lock_path=tmp_path / "daemon.lock",
            max_cycles=1,
        )
        assert rc_daemon == 0
        assert list(queue_dir.glob("bk_*.json")) == []
        assert chunk_308_count[0] >= 2  # proved real 308 Resume Incomplete chunked uploads!
        st = gds.read_sync_status(
            config_path=cfg_json, status_path=status_json, queue_dir=queue_dir
        )
        assert st["mode"] == "gdrive_api"
        assert st["completed_model_backups"] == 2
        assert _resolve_tree_path([
            "ColabStudio", "models", "comfyui", "diffusion_models",
            "Comfy-Org", "Flux3", "flux3.safetensors",
        ]) == fake_hf_bytes
        assert _resolve_tree_path([
            "ColabStudio", "models", "llm", "gguf",
            "example-org", "Qwen3-35B-GGUF", "Q4", "qwen3-00001-of-00002.gguf",
        ]) == fake_hf_bytes
        assert (
            _resolve_tree_path(["ColabStudio", "outputs", "img1.png"]) == b"\x89PNG\r\n\x1a\nhello"
        )

        # 9) Safe tar.gz extraction rejects path traversal members
        bad_tar = tmp_path / "bad.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as tf:
            good_src = tmp_path / "good_node.py"
            good_src.write_text("# ok\n", encoding="utf-8")
            tf.add(good_src, arcname="NodeA/good_node.py")
            ti = tarfile.TarInfo(name="../escaped.py")
            ti.size = 4
            tf.addfile(ti, _io.BytesIO(b"evil"))
        extract_dst = tmp_path / "extracted_nodes"
        gds._safe_extract_tar_gz(bad_tar, extract_dst)
        assert (extract_dst / "NodeA" / "good_node.py").is_file()
        assert not (tmp_path / "escaped.py").exists()
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.asyncio
async def test_notebook_rclone_single_stage_preserves_secrets_and_recovers_mid_bootstrap_vm_loss(
    isolated_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notebook rclone mount stages once (preserving HF_TOKEN), skips duplicate default cell_gdrive,
    and auto-recovers when Google Colab reclaims a VM mid-bootstrap."""
    from app.colab.driver import DriverError, KernelCellOutput, RuntimeHandle
    from app.notebooks.store import build_default_notebook_cells

    class _TrackingAndDropDriver(MockColabDriver):
        def __init__(self, *, drop_first_kernel_vm: bool = False) -> None:
            super().__init__()
            self.drop_first_kernel_vm = drop_first_kernel_vm
            self.dropped_endpoints: list[str] = []
            self.staged_secret_keys: list[set[str]] = []

        async def stage_runtime_files(
            self,
            handle: RuntimeHandle,
            *,
            engines: set[str],
            comfy_manifest: dict[str, Any] | None = None,
            runtime_secrets: dict[str, str] | None = None,
            notebook_ipynb: dict[str, Any] | None = None,
            on_progress: Any = None,
        ) -> None:
            self.staged_secret_keys.append(set((runtime_secrets or {}).keys()))
            await super().stage_runtime_files(
                handle,
                engines=engines,
                comfy_manifest=comfy_manifest,
                runtime_secrets=runtime_secrets,
                notebook_ipynb=notebook_ipynb,
                on_progress=on_progress,
            )

        async def execute_kernel_cell(
            self,
            handle: RuntimeHandle,
            code: str,
            *,
            on_output: Any = None,
            timeout_sec: float = 600.0,
        ) -> list[KernelCellOutput]:
            if (
                self.drop_first_kernel_vm
                and not self.dropped_endpoints
                and "'gdrive-link'" in code
            ):
                # Simulate Google Colab reclaiming the VM mid-rclone-mount
                self.remote_sessions.pop(handle.endpoint_id, None)
                self.dropped_endpoints.append(handle.endpoint_id)
                raise DriverError(
                    "kernel_execution_failed",
                    "Colab 内核执行脚本失败: Connection was lost.",
                    endpoint_id=handle.endpoint_id,
                )
            return await super().execute_kernel_cell(
                handle, code, on_output=on_output, timeout_sec=timeout_sec
            )

    rclone_tok = json.dumps({
        "client_id": "nb_test.apps.googleusercontent.com",
        "client_secret": "GOCSPX-TestSecretNB123456",
        "access_token": "ya29.test_access_nb",
        "token_type": "Bearer",
        "refresh_token": "1//0gTEST_REFRESH_NB_123456",
        "expiry": "2026-12-31T00:00:00Z",
    })
    default_cells = [
        c.model_dump(mode="json")
        for c in build_default_notebook_cells(
            gdrive_folder="ColabStudio", enable_comfy=False, enable_llm=True, enable_tts=False
        )
    ]

    # 1) Happy path: notebook + rclone stages ONCE, preserves HF_TOKEN + rclone_gdrive_conf,
    #    streams via Popen, and skips redundant second execution of default cell_gdrive.
    drv1 = _TrackingAndDropDriver(drop_first_kernel_vm=False)
    async with _adm(isolated_data_dir / "nb_single_stage", driver=drv1) as (ac, _app, _):
        put_sec = await ac.put(
            "/api/admin/keys/secrets",
            json={"hf_token": "hf_keep_me_secret_999", "rclone_gdrive_conf": rclone_tok},
        )
        assert put_sec.status_code == 200
        resp = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "notebook_cells": default_cells,
            },
        )
        assert resp.status_code == 201, resp.text
        rt = resp.json()
        assert rt["status"] == "ready"
        assert rt["drive_mount_status"] == "mounted"
        assert len(drv1.staged_files) == 1
        assert {"hf_token", "rclone_gdrive_conf"}.issubset(drv1.staged_secret_keys[0])
        gdrive_execs = [c for c in drv1.executed_cells if "'gdrive-link'" in c["code"]]
        assert len(gdrive_execs) == 1
        assert "subprocess.Popen(" in gdrive_execs[0]["code"]

    # 2) Mid-bootstrap VM reclamation + auto_respawn -> auto-recovers on a fresh 2nd VM!
    drv2 = _TrackingAndDropDriver(drop_first_kernel_vm=True)
    async with _adm(isolated_data_dir / "nb_recover", driver=drv2) as (ac, app, _):
        app.state.runtime_manager._provision_retry_sleep_scale = 0.0
        put_sec = await ac.put(
            "/api/admin/keys/secrets",
            json={"hf_token": "hf_keep_me_secret_999", "rclone_gdrive_conf": rclone_tok},
        )
        assert put_sec.status_code == 200
        resp = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "keep_alive_policy": "auto_respawn",
                "provision_retry_mode": "until_success",
                "notebook_cells": default_cells,
            },
        )
        assert resp.status_code == 201, resp.text
        rt2 = resp.json()
        assert rt2["status"] == "ready"
        assert rt2["drive_mount_status"] == "mounted"
        assert len(drv2.dropped_endpoints) == 1
        assert rt2["endpoint_id"] != drv2.dropped_endpoints[0]
        assert len(drv2.staged_files) == 2  # once on dropped VM, once on fresh recovered VM

    # 3) Mid-bootstrap VM reclamation without auto-recovery -> clear remote_session_lost message
    #    (not misleading Cell 1 or rclone vault config error).
    drv3 = _TrackingAndDropDriver(drop_first_kernel_vm=True)
    async with _adm(isolated_data_dir / "nb_no_recover", driver=drv3) as (ac, _app, _):
        put_sec = await ac.put(
            "/api/admin/keys/secrets",
            json={"rclone_gdrive_conf": rclone_tok},
        )
        assert put_sec.status_code == 200
        resp = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "launch_mode": "notebook",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
                "keep_alive_policy": "idle_reap",
                "provision_retry_mode": "fixed_count",
                "notebook_cells": default_cells,
            },
        )
        assert resp.status_code == 502
        err = resp.json()["error"]
        assert err["code"] == "remote_session_lost"
        assert "上游回收或断开" in err["message"]
        assert "启动笔记本 Cell" not in err["message"]
        assert "密钥保险箱" not in err["message"]

    # 4) Drive sync-now endpoint + graceful pre-stop gdrive-flush + zero-FUSE source guard
    drv4 = _TrackingAndDropDriver(drop_first_kernel_vm=False)
    async with _adm(isolated_data_dir / "drive_sync_now", driver=drv4) as (ac, app, _):
        put_sec = await ac.put(
            "/api/admin/keys/secrets",
            json={"rclone_gdrive_conf": rclone_tok},
        )
        assert put_sec.status_code == 200
        resp = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "L4",
                "models": [],
                "instance_mode": "standalone_comfy",
                "gdrive_enabled": True,
                "gdrive_folder": "ColabStudio",
            },
        )
        assert resp.status_code == 201, resp.text
        rt4 = resp.json()
        # Manual sync-now succeeds and reports gdrive_api mode
        sync_resp = await ac.post(
            f"/api/admin/runtimes/{rt4['id']}/drive/sync-now",
            json={"include_models": False},
        )
        assert sync_resp.status_code == 200, sync_resp.text
        sb = sync_resp.json()
        assert sb["mode"] == "gdrive_api"
        assert sb["synced"] is True
        assert sb["gdrive_folder"] == "ColabStudio"
        # Graceful stop triggers bounded pre-stop gdrive-flush before tearing down VM
        stop_resp = await ac.post(f"/api/admin/runtimes/{rt4['id']}/stop")
        assert stop_resp.status_code == 200
        assert any("'gdrive-flush'" in c["code"] for c in drv4.executed_cells)
        # Runtime with gdrive_enabled=False rejects drive/sync-now with 400
        resp_no_gd = await ac.post(
            "/api/admin/runtimes",
            json={
                "gpu_type": "T4",
                "models": [],
                "instance_mode": "standalone_comfy",
                "gdrive_enabled": False,
            },
        )
        assert resp_no_gd.status_code == 201
        bad_sync = await ac.post(
            f"/api/admin/runtimes/{resp_no_gd.json()['id']}/drive/sync-now"
        )
        assert bad_sync.status_code == 400
        assert bad_sync.json()["error"]["code"] == "gdrive_not_enabled"


def test_zero_fuse_source_guard_tts_checkpoint_sync_and_extract_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ZERO rclone/FUSE binary invocations in colab_templates, Colab native cold-warehouse
    mode (colab_native_sync), TTS finetune checkpoint sync, HF symlink-deref repo backup,
    and tts_extract Drive pull."""
    templates_dir = Path(__file__).resolve().parents[2] / "colab_templates"
    # 1) Static guard: NEVER invoke rclone binary or fusermount anywhere in colab_templates code
    import ast as _ast

    for fname in (
        "bootstrap_gpu.py",
        "cms_gdrive_sync.py",
        "cms_studio_bridge.py",
        "llm_worker.py",
        "tts_worker.py",
        "tts_finetune.py",
        "tts_extract.py",
    ):
        src = (templates_dir / fname).read_text(encoding="utf-8")
        tree = _ast.parse(src)
        if (
            tree.body
            and isinstance(tree.body[0], _ast.Expr)
            and isinstance(tree.body[0].value, _ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            code_only = "\n".join(src.splitlines()[tree.body[0].end_lineno or 0 :])
        else:
            code_only = src
        assert "fusermount" not in code_only, f"Forbidden fusermount found in {fname}"
        assert "downloads.rclone.org" not in code_only, f"Forbidden rclone download in {fname}"
        assert "/usr/local/bin/rclone" not in code_only, f"Forbidden rclone binary in {fname}"
        assert '["rclone"' not in code_only and "'rclone', 'mount'" not in code_only

    gds = _load_template("cms_gdrive_sync.py", "cms_gdrive_sync")
    boot = _load_template("bootstrap_gpu.py", "bootstrap_gpu_native_sync_test")
    ft = _load_template("tts_finetune.py", "tts_finetune_gdrive_test")
    ext = _load_template("tts_extract.py", "tts_extract_gdrive_test")

    # 2) Colab native cold-warehouse mode (colab_native_sync) works WITHOUT custom OAuth client!
    mydrive = tmp_path / "drive" / "MyDrive"
    drive_studio = mydrive / "ColabStudio"
    (drive_studio / "movies").mkdir(parents=True)
    (drive_studio / "movies" / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    (drive_studio / "training" / "voice_finetune" / "voc_demo" / "ft_99" / "checkpoints").mkdir(
        parents=True
    )
    (
        drive_studio / "training" / "voice_finetune" / "voc_demo" / "ft_99"
        / "checkpoints" / "latest_ckpt.json"
    ).write_text('{"step":42}', encoding="utf-8")

    content_dir = tmp_path / "content"
    comfy_dir = content_dir / "ComfyUI"
    cfg_json = tmp_path / "cms_gdrive_sync.json"
    qdir = tmp_path / "queue"
    monkeypatch.setenv("CMS_GDRIVE_SYNC_CONFIG", str(cfg_json))
    monkeypatch.setenv("CMS_GDRIVE_BACKUP_QUEUE_DIR", str(qdir))
    monkeypatch.setenv("CMS_MIN_FREE_SSD_GB", "0")

    native_cfg = boot.setup_gdrive_sync(
        gdrive_folder="ColabStudio",
        comfy_dir=str(comfy_dir),
        content_root=str(content_dir),
        mydrive_root=str(mydrive),
        rclone_conf_text=None,
        config_path=cfg_json,
        pull_state=True,
        start_daemon=False,
    )
    assert native_cfg is not None and native_cfg["mode"] == "colab_native_sync"
    # Models stay on local NVMe SSD (NOT symlinked onto FUSE DriveFS!)
    assert not (comfy_dir / "models").is_symlink()

    # 3) tts_finetune checkpoint push & pull use organized training/voice_finetune/<voice>/<job>
    job_dir = content_dir / "training" / "voice_finetune" / "ft_99"
    (job_dir / "out" / "_work" / "checkpoints").mkdir(parents=True)
    (job_dir / "status.json").write_text('{"status":"training"}', encoding="utf-8")
    pub_dir = content_dir / "workspace" / "voice_loras" / "voc_demo"
    pub_dir.mkdir(parents=True)
    (pub_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert ft._sync_job_progress_to_drive(
        job_dir, voice_id="voc_demo", job_id="ft_99", publish_dir=pub_dir
    )
    assert (
        drive_studio / "training" / "voice_finetune" / "voc_demo" / "ft_99" / "status.json"
    ).is_file()
    assert (
        drive_studio / "workspace" / "voice_loras" / "voc_demo" / "adapter_config.json"
    ).is_file()

    logs: list[str] = []
    assert ft._pull_job_checkpoints_from_drive(
        job_dir, voice_id="voc_demo", job_id="ft_99", log_lines=logs
    )
    assert any("pulled previous Drive training checkpoints" in ln for ln in logs)
    assert (job_dir / "checkpoints" / "latest_ckpt.json").is_file()

    # 4) HF TTS repo snapshot backup dereferences HF blob symlinks into models/tts/<owner>/<repo>
    blobs_dir = tmp_path / "hf_cache" / "hub" / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base" / "blobs"
    snap_dir = (
        tmp_path / "hf_cache" / "hub" / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"
        / "snapshots" / "rev1"
    )
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    real_blob = blobs_dir / "sha256_cfg"
    real_blob.write_text('{"model_type":"qwen3_tts"}', encoding="utf-8")
    (snap_dir / "config.json").symlink_to(real_blob)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    tid = gds.enqueue_hf_repo_backup("Qwen/Qwen3-TTS-12Hz-1.7B-Base", category="tts")
    assert tid is not None
    res = gds.process_backup_task(gds.load_sync_config(), qdir / f"{tid}.json")
    assert res["status"] == "completed"
    backed_cfg = (
        drive_studio / "models" / "tts" / "Qwen" / "Qwen3-TTS-12Hz-1.7B-Base" / "config.json"
    )
    assert backed_cfg.is_file() and not backed_cfg.is_symlink()
    assert backed_cfg.read_text(encoding="utf-8") == '{"model_type":"qwen3_tts"}'

    # 5) tts_extract resolves Google Drive relative media path via cold-warehouse copy
    pulled_media = ext.resolve_safe_gdrive_path(
        "MyDrive/ColabStudio/movies/clip.mp4", allowed_roots=(tmp_path / "no_mount",)
    )
    assert pulled_media.is_file() and pulled_media.suffix == ".mp4"


@pytest.mark.asyncio
async def test_gdrive_oneclick_oauth_pkce_flow_and_security_guards(
    isolated_data_dir: Path,
) -> None:
    """1-click Web OAuth (/gdrive-oauth/start + /callback): PKCE S256, open-redirect guard,
    single-use state replay rejection, encrypted vault write, and zero secret leak in URL."""
    from urllib.parse import parse_qs, urlsplit

    exchanged_forms: list[dict[str, str]] = []

    def _mock_token_handler(request: httpx.Request) -> httpx.Response:
        parsed = {k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()}
        exchanged_forms.append(parsed)
        return httpx.Response(
            200,
            json={
                "access_token": "ya29.oneclick_access_tok",
                "expires_in": 3600,
                "refresh_token": "1//0gONECLICK_REFRESH_SECRET_999",
                "token_type": "Bearer",
            },
        )

    drv = MockColabDriver()
    async with _adm(isolated_data_dir / "gdrive_oauth_web", driver=drv) as (ac, app, _):
        app.state.gdrive_oauth_http_transport = httpx.MockTransport(_mock_token_handler)

        # 1) Reject mismatched host / bad path redirect URIs (prevents open-redirect hijack)
        bad_host = await ac.post(
            "/api/admin/keys/gdrive-oauth/start",
            json={
                "client_id": "12345.apps.googleusercontent.com",
                "client_secret": "GOCSPX-WebSecret12345",
                "redirect_uri": "https://evil.example/api/admin/keys/gdrive-oauth/callback",
            },
        )
        assert bad_host.status_code == 400
        assert bad_host.json()["error"]["code"] == "invalid_redirect_uri"

        bad_path = await ac.post(
            "/api/admin/keys/gdrive-oauth/start",
            json={
                "client_id": "12345.apps.googleusercontent.com",
                "client_secret": "GOCSPX-WebSecret12345",
                "redirect_uri": "http://testserver/wrong/callback",
            },
        )
        assert bad_path.status_code == 400

        # 2) Valid start returns Google OAuth URL with PKCE S256, offline access & consent prompt
        start_resp = await ac.post(
            "/api/admin/keys/gdrive-oauth/start",
            json={
                "client_id": "12345.apps.googleusercontent.com",
                "client_secret": "GOCSPX-WebSecret12345",
                "redirect_uri": "http://testserver/api/admin/keys/gdrive-oauth/callback",
            },
        )
        assert start_resp.status_code == 200, start_resp.text
        sbody = start_resp.json()
        q = parse_qs(urlsplit(sbody["auth_url"]).query)
        assert q["client_id"] == ["12345.apps.googleusercontent.com"]
        assert q["access_type"] == ["offline"]
        assert q["prompt"] == ["consent"]
        assert q["code_challenge_method"] == ["S256"]
        assert "GOCSPX-WebSecret12345" not in sbody["auth_url"]
        state_val = q["state"][0]

        # 3) Callback exchanges code + PKCE verifier, saves encrypted vault, redirects cleanly
        cb_resp = await ac.get(
            "/api/admin/keys/gdrive-oauth/callback",
            params={"state": state_val, "code": "4/0AY0e-mock-auth-code"},
            follow_redirects=False,
        )
        assert cb_resp.status_code == 302
        loc = cb_resp.headers["location"]
        assert loc == "/connect?gdrive_oauth=success"
        assert "ONECLICK_REFRESH" not in loc and "GOCSPX" not in loc
        assert len(exchanged_forms) == 1
        assert exchanged_forms[0]["code"] == "4/0AY0e-mock-auth-code"
        assert exchanged_forms[0]["code_verifier"]

        # 4) Vault now reports Direct Drive API v3 ready without leaking tokens
        sec = await ac.get("/api/admin/keys/secrets")
        assert sec.status_code == 200
        sec_body = sec.json()
        assert sec_body["rclone_gdrive_configured"] is True
        assert sec_body["rclone_gdrive_api_ready"] is True
        assert sec_body["rclone_gdrive_auth_kind"] == "oauth_custom"
        assert "ONECLICK_REFRESH" not in str(sec_body)
        assert "GOCSPX-WebSecret12345" not in str(sec_body)

        # 5) Replaying the same state is rejected cleanly (single-use state)
        replay = await ac.get(
            "/api/admin/keys/gdrive-oauth/callback",
            params={"state": state_val, "code": "4/0AY0e-mock-auth-code"},
            follow_redirects=False,
        )
        assert replay.status_code == 302
        assert "gdrive_oauth=error" in replay.headers["location"]









