"""Tests & property checks for modern Colab endpoint parsing and orphan session adoption."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.colab import driver as cd
from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.db.database import Database, utc_now_iso
from app.main import create_app
from app.schemas import OrphanAdoptRequest
from tests import conftest as ct
from tests import prop_engine as pe


@asynccontextmanager
async def _adm(
    data_dir: Path, *, driver: MockColabDriver | None = None
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI, MockColabDriver]]:
    drv = driver or MockColabDriver()
    app = create_app(
        settings=ct.make_settings(data_dir),
        deps={"colab_driver": drv, "inline_lifecycle": True},
    )
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as c,
    ):
        await ct.login_admin(c)
        yield c, app, drv


def test_parse_colab_sessions_modern_endpoint_formats() -> None:
    stdout = "\n".join(
        [
            "[rt_01a234e144a9_25d4854270df2645] gpu-a100-s-usc1f0-26ml97urwa4a1 | Hardware: A100 | Shape: Standard | Variant: GPU",  # noqa: E501
            "[?] gpu-a100-s-use1b0-rvzxjtdesrqa | Hardware: A100 | Shape: Standard | Variant: GPU",
            "[?] m-s-legacy123abc | Hardware: L4 | Shape: Standard | Variant: GPU",
        ]
    )
    parsed = cd.parse_colab_sessions(stdout)
    assert len(parsed) == 3

    tracked, web_orphan, legacy = parsed
    assert tracked.session_name == "rt_01a234e144a9_25d4854270df2645"
    assert tracked.endpoint_id == "gpu-a100-s-usc1f0-26ml97urwa4a1"
    assert tracked.gpu_type == "A100"
    assert not tracked.is_orphan_marker

    assert web_orphan.session_name is None
    assert web_orphan.endpoint_id == "gpu-a100-s-use1b0-rvzxjtdesrqa"
    assert web_orphan.gpu_type == "A100"
    assert web_orphan.is_orphan_marker

    assert legacy.endpoint_id == "m-s-legacy123abc"
    assert legacy.gpu_type == "L4"
    assert legacy.is_orphan_marker


@pe.property_test(
    examples=60,
    seed=20261202,
    kind=pe.sampled_from(["gpu", "tpu", "cpu"]),
    acc=pe.sampled_from(["t4", "l4", "a100", "g4", "h100"]),
    zone=pe.sampled_from(["usc1f0", "use1b0", "usw2a1", "eu1c0"]),
    suffix=pe.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=6, max_size=14),
    is_orphan=pe.booleans(),
)
def test_prop_modern_colab_endpoint_roundtrip(
    kind: str, acc: str, zone: str, suffix: str, is_orphan: bool
) -> None:
    ep = f"{kind}-{acc}-s-{zone}-{suffix}"
    prefix = "[?]" if is_orphan else "[rt_prop_01]"
    gpu_label = acc.upper() if kind == "gpu" else "CPU"
    line = f"{prefix} {ep} | Hardware: {gpu_label} | Shape: Standard | Variant: {kind.upper()}"
    parsed = cd.parse_colab_sessions(line)
    assert len(parsed) == 1
    assert parsed[0].endpoint_id == ep
    assert parsed[0].is_orphan_marker is is_orphan
    assert parsed[0].session_name == (None if is_orphan else "rt_prop_01")


@pytest.mark.asyncio
async def test_adopt_orphan_full_bootstrap_and_attach_only(isolated_data_dir: Path) -> None:
    ep_full = "gpu-a100-s-use1b0-rvzxjtdesrqa"
    ep_attach = "gpu-l4-s-usc1a0-attachonly01"
    drv = MockColabDriver()
    drv.add_orphan_session(ep_full, gpu_type="A100", is_orphan_marker=True)
    drv.add_orphan_session(ep_attach, gpu_type="L4", is_orphan_marker=True)

    async with _adm(isolated_data_dir, driver=drv) as (ac, _app, _):
        r1 = await ac.post(
            f"/api/admin/orphans/{ep_full}/adopt",
            json={"label": "网页 A100 接管", "models": ["flux2-klein-4b"], "attach_only": False},
        )
        assert r1.status_code == 201, r1.text
        d1 = r1.json()
        assert d1["status"] == "ready"
        assert d1["endpoint_id"] == ep_full
        assert d1["gpu_type"] == "A100"
        assert d1["comfy_local_port"] is not None
        assert len(drv.bootstrap_calls) == 1
        assert drv.bootstrap_calls[0]["endpoint_id"] == ep_full

        r2 = await ac.post(
            f"/api/admin/orphans/{ep_attach}/adopt",
            json={
                "label": "仅挂载L4",
                "engines": ["comfyui", "tts"],
                "attach_only": True,
            },
        )
        assert r2.status_code == 201, r2.text
        d2 = r2.json()
        assert d2["status"] == "ready"
        assert d2["endpoint_id"] == ep_attach
        assert d2["comfy_local_port"] is not None
        assert d2["tts_local_port"] is not None
        assert len(drv.bootstrap_calls) == 1  # attach_only skipped bootstrap

        orph = await ac.get("/api/admin/orphans")
        assert orph.status_code == 200
        assert orph.json()["orphan_count"] == 0


@pytest.mark.asyncio
async def test_adopt_failure_never_destroys_remote_session(isolated_data_dir: Path) -> None:
    ep = "gpu-a100-s-use1b0-keepalive99"
    drv = MockColabDriver(inject_adopt_error="already-active-session (429)")
    drv.add_orphan_session(ep, gpu_type="A100", is_orphan_marker=True)

    async with _adm(isolated_data_dir, driver=drv) as (ac, _app, _):
        res = await ac.post(
            f"/api/admin/orphans/{ep}/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert res.status_code >= 400
        assert drv.stopped_endpoints == []
        assert drv.unassigned_endpoints == []
        assert ep in drv.remote_sessions
        assert drv.remote_sessions[ep].is_orphan_marker

        orph = await ac.get("/api/admin/orphans")
        assert orph.status_code == 200
        assert [o["endpoint_id"] for o in orph.json()["orphans"]] == [ep]


@pytest.mark.asyncio
async def test_adopt_bootstrap_or_tunnel_failure_keeps_remote_vm(isolated_data_dir: Path) -> None:
    ep = "gpu-a100-s-use1b0-bootfail88"

    class _FailTunnelDriver(MockColabDriver):
        async def open_tunnel(self, handle: Any, **kwargs: Any) -> Any:
            raise RuntimeError("transient tunnel drop")

    drv = _FailTunnelDriver()
    drv.add_orphan_session(ep, gpu_type="A100", is_orphan_marker=True)

    async with _adm(isolated_data_dir, driver=drv) as (ac, _app, _):
        res = await ac.post(
            f"/api/admin/orphans/{ep}/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert res.status_code == 500
        assert drv.stopped_endpoints == []
        assert drv.unassigned_endpoints == []
        assert len(drv.removed_local_sessions) == 1
        assert ep in drv.remote_sessions
        assert drv.remote_sessions[ep].is_orphan_marker

        rts = await ac.get("/api/admin/runtimes")
        assert rts.status_code == 200
        err_row = rts.json()["items"][0]
        assert err_row["status"] == "error"
        assert err_row["endpoint_id"] is None
        assert err_row["comfy_local_port"] is None


@pytest.mark.asyncio
async def test_adopt_conflict_not_found_and_viewer_rbac(isolated_data_dir: Path) -> None:
    ep = "gpu-a100-s-usc1f0-dupcheck01"
    drv = MockColabDriver()
    drv.add_orphan_session(ep, gpu_type="A100", is_orphan_marker=True)

    async with _adm(isolated_data_dir, driver=drv) as (ac, app, _):
        missing = await ac.post(
            "/api/admin/orphans/gpu-a100-s-usc1f0-missing/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert missing.status_code == 404

        ok = await ac.post(
            f"/api/admin/orphans/{ep}/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert ok.status_code == 201

        dup = await ac.post(
            f"/api/admin/orphans/{ep}/adopt",
            json={"attach_only": True, "engines": ["comfyui"]},
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "runtime_already_tracked"

        u_res = await ac.post(
            "/api/admin/users",
            json={"username": "viewer1", "password": "viewer-password-123", "role": "viewer"},
        )
        assert u_res.status_code == 201
        async with ct.login_as(app, "viewer1", "viewer-password-123") as vc:
            forbidden = await vc.post(
                f"/api/admin/orphans/{ep}/adopt",
                json={"attach_only": True, "engines": ["comfyui"]},
            )
            assert forbidden.status_code == 403


@pytest.mark.asyncio
async def test_legacy_endpoint_backfill_and_orphan_matching(isolated_data_dir: Path) -> None:
    legacy_rid = "rt_legacy_a100_0001"
    real_ep = "gpu-a100-s-usc1f0-26ml97urwa4a1"
    drv = MockColabDriver()
    drv.remote_sessions[real_ep] = cd.RemoteSessionInfo(
        endpoint_id=real_ep,
        session_name=legacy_rid,
        gpu_type="A100",
        created_at=utc_now_iso(),
        is_orphan_marker=False,
    )
    drv.active_tunnels[real_ep] = cd.TunnelHandle(
        endpoint_id=real_ep, comfy_local_port=39201, pid=55555
    )

    async with _adm(isolated_data_dir, driver=drv) as (_ac, app, _):
        db: Database = app.state.db
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,"
                "models_json,endpoint_id,comfy_local_port,idle_timeout_sec,hard_ceiling_sec,"
                "last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,"
                "vram_total_gb,keep_alive_policy,instance_mode) "
                "VALUES (?,?,?,?,0,'ready',?,?,?,1800,14400,?,?,?,1,6.77,0.0,40.0,'idle_reap','standalone_comfy')",  # noqa: E501
                (legacy_rid, "legacy", "A100", "A100", "[]", legacy_rid, 39201, now, now, now),
            )

        mgr: RuntimeManager = app.state.runtime_manager
        # Should NOT report legacy tracked runtime as orphan since session_name matches.
        assert await mgr.detect_orphans_readonly() == []

        await asyncio.sleep(0.01)
        await mgr.check_and_heal_runtimes()
        dto = await mgr.get_runtime(legacy_rid)
        assert dto is not None
        assert dto.endpoint_id == real_ep

        # Ensure schema model accepts all expected fields cleanly
        req = OrphanAdoptRequest(label="x", attach_only=True, engines=["comfyui", "llm"])
        assert req.attach_only is True
