"""Regression tests for Colab Fleet Orchestration & Standalone MCP audit fixes."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import os
import socket
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.colab import watchdog_guard as backend_watchdog
from app.colab.driver import (
    DriverError,
    RemoteSessionInfo,
    RuntimeHandle,
    TunnelHandle,
)
from app.colab.manager import RuntimeManager, _is_non_public_ip
from app.colab.mock_driver import MockColabDriver
from app.colab.real_driver import RealColabDriver
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.main import create_app
from app.schemas import NotebookCellRunRequest, RuntimeLaunchRequest
from colab_studio_mcp import guardrails as mcp_guardrails
from colab_studio_mcp.cli import load_env_file
from colab_studio_mcp.client import StudioApiClient, StudioMcpConfig
from colab_studio_mcp.server import McpServer
from tests.conftest import (
    TEST_ADMIN_PASSWORD,
    TEST_ADMIN_USERNAME,
    VirtualClock,
    create_api_key,
    login_admin,
    make_settings,
)


def _decode_mcp_result(resp: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    assert resp is not None and "result" in resp
    res = resp["result"]
    return bool(res.get("isError")), json.loads(str(res["content"][0]["text"]))


def _write_fake_proc_entry(
    proc_root: Path, pid: int, argv: list[str], *, state: str = "S"
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "cmdline").write_bytes(b"\x00".join(a.encode("utf-8") for a in argv) + b"\x00")
    (pdir / "stat").write_text(f"{pid} (ssh) {state} 1 {pid} {pid}\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_p0_01_tunnel_persistence_proc_adoption_and_loopback_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = Path("/var/lib/colab-studio-test/colab_cfg_p0_01")
    key_path = tmp_path / "id_ed25519_test"
    rdrv = RealColabDriver(
        colab_cli_bin="/opt/venv/bin/colab",
        colab_config_path=cfg_dir,
        ssh_bin="/usr/bin/ssh",
        ssh_key_path=key_path,
    )

    # 1) Missing in-memory TunnelHandle probes already-listening loopback port instead of failing
    handle = RuntimeHandle(
        endpoint_id="m-s-live123",
        gpu_type="L4",
        requested_gpu_type="L4",
        session_name="rt_live_001",
    )

    async def _fake_list_sessions() -> list[RemoteSessionInfo]:
        return [RemoteSessionInfo(endpoint_id="m-s-live123", session_name="rt_live_001")]

    async def _fake_probe(
        *,
        comfy_local_port: int | None,
        tts_local_port: int | None,
        llm_local_port: int | None = None,
    ) -> bool:
        return comfy_local_port == 39211 and tts_local_port is None and llm_local_port == 39212

    monkeypatch.setattr(rdrv, "list_remote_sessions", _fake_list_sessions)
    monkeypatch.setattr(rdrv, "_probe_tunnel_ready", _fake_probe)
    st = await rdrv.check_health_detailed(
        handle,
        None,
        comfy_local_port=39211,
        tts_local_port=None,
        llm_local_port=39212,
    )
    assert st.remote_alive is True
    assert st.tunnel_alive is True

    # 2) /proc cmdline matching adopts matching ssh -N and rejects recycled non-ssh PIDs
    fake_proc = tmp_path / "fake_proc"
    argv = rdrv.build_ssh_tunnel_argv(
        session_name="rt_live_001",
        comfy_local_port=39211,
        tts_local_port=None,
        llm_local_port=39212,
    )
    _write_fake_proc_entry(fake_proc, 42420, argv)
    _write_fake_proc_entry(fake_proc, 42421, ["/usr/bin/python3", "worker.py"])

    assert rdrv.verify_persisted_tunnel_pid(
        pid=42420, session_name="rt_live_001", proc_root=fake_proc
    )
    assert not rdrv.verify_persisted_tunnel_pid(
        pid=42421, session_name="rt_live_001", proc_root=fake_proc
    )
    adopted = rdrv.find_orphan_ssh_tunnel(
        endpoint_id="m-s-live123",
        session_name="rt_live_001",
        comfy_local_port=39211,
        tts_local_port=None,
        llm_local_port=39212,
        proc_root=fake_proc,
    )
    assert adopted is not None
    assert adopted.pid == 42420
    assert adopted.comfy_local_port == 39211
    assert adopted.llm_local_port == 39212

    # 3) RuntimeManager writes tunnel_pids.json and adopts active tunnel across ungraceful restart
    settings = make_settings(tmp_path / "studio_data")
    db = Database(settings.db_path)
    await db.initialize()
    mdrv = MockColabDriver()
    mgr1 = RuntimeManager(
        db=db,
        settings=settings,
        event_bus=EventBus(db),
        driver=mdrv,
        inline_lifecycle=True,
    )
    try:
        rt = await mgr1.launch_runtime(
            RuntimeLaunchRequest(gpu_type="L4", models=["qwen3-8b-instruct"])
        )
        assert rt.status == "ready"
        state_file = settings.data_dir / "tunnel_pids.json"
        assert state_file.is_file()
        persisted = json.loads(state_file.read_text(encoding="utf-8"))
        assert rt.id in persisted
        assert persisted[rt.id]["llm_local_port"] == rt.llm_local_port

        # Simulate ungraceful crash (do NOT call mgr1.shutdown(), start mgr2 on same data_dir & db)
        mgr2 = RuntimeManager(
            db=db,
            settings=settings,
            event_bus=EventBus(db),
            driver=mdrv,
            inline_lifecycle=True,
        )
        await mgr2._reconcile_persisted_tunnels()
        assert rt.id in mgr2._tunnels
        heal = await mgr2.check_and_heal_runtimes()
        assert heal == {"reconnected": [], "respawned": [], "halted": [], "stopped": []}
        assert mdrv.closed_tunnels == []
        await mgr2.shutdown()
    finally:
        await db.close()


def test_p0_02_proxy_command_appends_internal_cmd_mode(tmp_path: Path) -> None:
    cfg_dir = Path("/var/lib/colab-studio-test/colab_cfg_p0_02")
    rdrv = RealColabDriver(
        colab_cli_bin="/opt/venv/bin/colab",
        colab_config_path=cfg_dir,
        ssh_bin="/usr/bin/ssh",
        ssh_key_path=tmp_path / "id_ed25519",
    )
    proxy_cmd = rdrv.build_proxy_command("rt_session_01")
    assert proxy_cmd.endswith("--colab-internal-mode cmd")
    tun_argv = rdrv.build_ssh_tunnel_argv(
        session_name="rt_session_01",
        comfy_local_port=39200,
        tts_local_port=None,
        llm_local_port=None,
    )
    proxy_opts = [arg for arg in tun_argv if arg.startswith("ProxyCommand=")]
    assert len(proxy_opts) == 1
    assert "--colab-internal-mode cmd" in proxy_opts[0]


def test_p1_01_session_token_refresh_handles_datetime_naive_and_aware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = Path("/var/lib/colab-studio-test/colab_cfg_p1_01")
    rdrv = RealColabDriver(
        colab_cli_bin="/opt/venv/bin/colab",
        colab_config_path=cfg_dir,
        ssh_bin="/usr/bin/ssh",
    )
    handle = RuntimeHandle(
        endpoint_id="m-s-tok123",
        gpu_type="L4",
        requested_gpu_type="L4",
        session_name="rt_tok_01",
    )
    sessions_box: dict[str, Any] = {}
    refresh_calls: list[str] = []

    class _FakeStore:
        def __init__(self, _path: str) -> None:
            pass

        def get(self, name: str) -> Any:
            return sessions_box.get(name)

    def _fake_refresh(*, endpoint_id: str, session_name: str) -> dict[str, Any]:
        refresh_calls.append(f"{session_name}:{endpoint_id}")
        sessions_box[session_name] = SimpleNamespace(
            name=session_name,
            endpoint=endpoint_id,
            token="fresh-token",
            token_expires_at=datetime.now(UTC) + timedelta(minutes=55),
        )
        return {"endpoint_id": endpoint_id, "accelerator": "L4", "high_mem": False}

    import importlib

    real_import = importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        if name == "colab_cli.state":
            return SimpleNamespace(StateStore=_FakeStore)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _patched_import)
    monkeypatch.setattr(rdrv, "_register_adopted_assignment_sync", _fake_refresh)

    # Naive datetime expired 10 minutes ago -> must refresh
    sessions_box["rt_tok_01"] = SimpleNamespace(
        name="rt_tok_01",
        endpoint="m-s-tok123",
        token="stale-naive",
        token_expires_at=(datetime.now(UTC) - timedelta(minutes=10)).replace(tzinfo=None),
    )
    s1 = rdrv._get_or_restore_session_sync(handle)
    assert s1.token == "fresh-token"
    assert len(refresh_calls) == 1

    # Aware datetime 45 minutes in the future -> must NOT refresh
    s2 = rdrv._get_or_restore_session_sync(handle)
    assert s2.token == "fresh-token"
    assert len(refresh_calls) == 1

    # Aware datetime expiring in 120s (<= 300s threshold) -> must refresh
    sessions_box["rt_tok_01"] = SimpleNamespace(
        name="rt_tok_01",
        endpoint="m-s-tok123",
        token="near-expiry-aware",
        token_expires_at=datetime.now(UTC) + timedelta(seconds=120),
    )
    s3 = rdrv._get_or_restore_session_sync(handle)
    assert s3.token == "fresh-token"
    assert len(refresh_calls) == 2


@pytest.mark.asyncio
async def test_p1_03_tunnel_upgrade_lock_generation_fence_and_rollback_restore(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path / "data")
    db = Database(settings.db_path)
    await db.initialize()
    mdrv = MockColabDriver()
    mgr = RuntimeManager(
        db=db,
        settings=settings,
        event_bus=EventBus(db),
        driver=mdrv,
        inline_lifecycle=True,
    )
    try:
        rt = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="L4",
                models=["qwen3-8b-instruct"],
                launch_mode="notebook",
                instance_mode="single",
            )
        )
        assert rt.status == "ready"
        assert rt.llm_local_port is not None
        assert rt.comfy_local_port is None
        orig_llm_port = rt.llm_local_port

        # 1) Failed tunnel upgrade rolls back DB ports AND reopens original LLM tunnel
        orig_open = mdrv.open_tunnel
        fail_comfy_upgrade = True

        async def _fail_on_comfy_open(
            handle: RuntimeHandle,
            *,
            comfy_local_port: int | None,
            tts_local_port: int | None,
            llm_local_port: int | None = None,
            on_progress: Any = None,
        ) -> TunnelHandle:
            if fail_comfy_upgrade and comfy_local_port is not None:
                raise DriverError("tunnel_timeout", "ComfyUI port 8188 did not respond")
            return await orig_open(
                handle,
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
                on_progress=on_progress,
            )

        mdrv.open_tunnel = _fail_on_comfy_open  # type: ignore[method-assign]
        cell_res = await mgr.run_runtime_notebook_cell(
            rt.id, "cell_comfyui", NotebookCellRunRequest(save_before_run=False)
        )
        assert cell_res.status == "succeeded"
        after_fail = await mgr.get_runtime(rt.id)
        assert after_fail is not None
        assert after_fail.comfy_local_port is None
        assert after_fail.llm_local_port == orig_llm_port
        restored_tun = mgr._tunnels.get(rt.id)
        assert restored_tun is not None
        assert restored_tun.llm_local_port == orig_llm_port
        assert restored_tun.comfy_local_port is None

        # 2) Concurrent check_and_heal_runtimes waits on shared tunnel lock during slow upgrade
        fail_comfy_upgrade = False
        upgrade_entered = asyncio.Event()
        release_upgrade = asyncio.Event()
        open_calls = 0

        async def _gated_open(
            handle: RuntimeHandle,
            *,
            comfy_local_port: int | None,
            tts_local_port: int | None,
            llm_local_port: int | None = None,
            on_progress: Any = None,
        ) -> TunnelHandle:
            nonlocal open_calls
            open_calls += 1
            if comfy_local_port is not None:
                upgrade_entered.set()
                await release_upgrade.wait()
            return await orig_open(
                handle,
                comfy_local_port=comfy_local_port,
                tts_local_port=tts_local_port,
                llm_local_port=llm_local_port,
                on_progress=on_progress,
            )

        mdrv.open_tunnel = _gated_open  # type: ignore[method-assign]
        upgrade_task = asyncio.create_task(
            mgr.run_runtime_notebook_cell(
                rt.id, "cell_comfyui", NotebookCellRunRequest(save_before_run=False)
            )
        )
        await asyncio.wait_for(upgrade_entered.wait(), timeout=2.0)
        heal_task = asyncio.create_task(mgr.check_and_heal_runtimes())
        await asyncio.sleep(0.05)
        # Heal must block on the per-runtime tunnel lock and NOT spawn a second open_tunnel
        assert open_calls == 1
        release_upgrade.set()
        await asyncio.gather(upgrade_task, heal_task)
        assert open_calls == 1
        upgraded = await mgr.get_runtime(rt.id)
        assert upgraded is not None
        assert upgraded.comfy_local_port is not None
        assert upgraded.llm_local_port == orig_llm_port
    finally:
        await mgr.shutdown()
        await db.close()


@pytest.mark.asyncio
async def test_p1_04_provision_cancel_teardown_and_stop_runtime_without_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Cancelling RealColabDriver.provision mid-`colab new` cleans up remote session
    cfg_dir = Path("/var/lib/colab-studio-test/colab_cfg_p1_04")
    rdrv = RealColabDriver(
        colab_cli_bin="/opt/venv/bin/colab",
        colab_config_path=cfg_dir,
        ssh_bin="/usr/bin/ssh",
    )
    new_started = asyncio.Event()
    teardown_calls: list[tuple[str, str]] = []

    async def _blocking_exec(
        argv: list[str], *, timeout_sec: float | None = None, on_line: Any = None
    ) -> tuple[int, str, str]:
        _ = (timeout_sec, on_line)
        if "new" in argv:
            new_started.set()
            await asyncio.sleep(30.0)
        return (0, "", "")

    async def _fake_list_sessions() -> list[RemoteSessionInfo]:
        return [RemoteSessionInfo(endpoint_id="m-s-ghost999", session_name="rt_cancel_01")]

    async def _fake_teardown(ep: str, sess: str) -> None:
        teardown_calls.append((ep, sess))

    monkeypatch.setattr(rdrv, "_run_exec", _blocking_exec)
    monkeypatch.setattr(rdrv, "list_remote_sessions", _fake_list_sessions)
    monkeypatch.setattr(rdrv, "_teardown_remote", _fake_teardown)

    prov_task = asyncio.create_task(
        rdrv.provision(
            runtime_id="rt_cancel_01",
            session_name="rt_cancel_01",
            gpu_type="L4",
        )
    )
    await asyncio.wait_for(new_started.wait(), timeout=2.0)
    prov_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await prov_task
    assert teardown_calls == [("m-s-ghost999", "rt_cancel_01")]

    # 2) stop_runtime when DB endpoint_id is still NULL finds remote session by session_name
    settings = make_settings(tmp_path / "studio_data")
    db = Database(settings.db_path)
    await db.initialize()
    gate_prov = asyncio.Event()

    class _SlowProvisionDriver(MockColabDriver):
        async def provision(self, **kwargs: Any) -> RuntimeHandle:
            sname = str(kwargs["session_name"])
            self.remote_sessions["m-s-late-alloc"] = RemoteSessionInfo(
                endpoint_id="m-s-late-alloc",
                session_name=sname,
                gpu_type="L4",
            )
            gate_prov.set()
            await asyncio.sleep(30.0)
            return await super().provision(**kwargs)

    sdrv = _SlowProvisionDriver()
    mgr = RuntimeManager(
        db=db,
        settings=settings,
        event_bus=EventBus(db),
        driver=sdrv,
        inline_lifecycle=False,
    )
    try:
        launched = await mgr.launch_runtime(
            RuntimeLaunchRequest(gpu_type="L4", models=["qwen3-8b-instruct"])
        )
        await asyncio.wait_for(gate_prov.wait(), timeout=2.0)
        assert launched.endpoint_id is None
        stopped = await mgr.stop_runtime(launched.id)
        assert stopped.status == "stopped"
        assert "m-s-late-alloc" in sdrv.stopped_endpoints
        assert "m-s-late-alloc" not in sdrv.remote_sessions
        assert launched.id in sdrv.removed_local_sessions
    finally:
        await mgr.shutdown()
        await db.close()


def test_p1_08_ssrf_blocks_nat64_multicast_and_reserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for blocked_ip in (
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::a9fe:a9fe",
        "::ffff:169.254.169.254",
        "ff05::2",
        "100.64.0.1",
        "127.0.0.1",
        "169.254.169.254",
    ):
        assert _is_non_public_ip(ipaddress.ip_address(blocked_ip)) is True

    for public_ip in ("8.8.8.8", "2606:4700:4700::1111"):
        assert _is_non_public_ip(ipaddress.ip_address(public_ip)) is False

    with pytest.raises(AppError) as exc_lit:
        RuntimeManager._validate_public_https_url("https://[64:ff9b::a9fe:a9fe]/weights.gguf")
    assert exc_lit.value.status_code == 400

    with pytest.raises(AppError) as exc_mc:
        RuntimeManager._validate_public_https_url("https://[ff05::2]/weights.gguf")
    assert exc_mc.value.status_code == 400

    def _fake_getaddrinfo(
        host: str, port: int, type: int = 0  # noqa: A002
    ) -> list[Any]:
        _ = (host, port, type)
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("64:ff9b::a9fe:a9fe", 443, 0, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    with pytest.raises(AppError) as exc_dns:
        RuntimeManager._validate_public_https_url("https://nat64-bypass.example.com/model.gguf")
    assert exc_dns.value.status_code == 400


def test_p1_09_watchdog_and_mcp_guardrails_strict_parity_and_bypasses() -> None:
    assert [(r[0], r[1].pattern, r[2]) for r in backend_watchdog._RULES] == [
        (r[0], r[1].pattern, r[2]) for r in mcp_guardrails._RULES
    ]
    assert (
        backend_watchdog._SHELL_OR_EXEC_CONTEXT_RE.pattern
        == mcp_guardrails._SHELL_OR_EXEC_CONTEXT_RE.pattern
    )
    assert backend_watchdog._EXEC_SINK_RE.pattern == mcp_guardrails._EXEC_SINK_RE.pattern
    assert (
        backend_watchdog._QUOTED_RCLONE_CMD_RE.pattern
        == mcp_guardrails._QUOTED_RCLONE_CMD_RE.pattern
    )

    blocked_samples = [
        ('cmd = "rclone copy gdrive:a /content/a"\nos.system(cmd)', "prohibited_rclone"),
        (
            "args = ['rclone', 'sync', 'a', 'b']\nimport subprocess\nsubprocess.Popen(args)",
            "prohibited_rclone",
        ),
        ("cmd = '/usr/bin/rclone --version'", "prohibited_rclone"),
        ("!ssh -R 8080:127.0.0.1:8188 user@203.0.113.10", "prohibited_external_tunnel"),
        ("!autossh -M 0 -fNR 8080:127.0.0.1:8188 user@203.0.113.10", "prohibited_external_tunnel"),
        (
            'import subprocess\nsubprocess.run(["ssh", "-N", "-R", "8080:127.0.0.1:8188", "u@h"])',
            "prohibited_external_tunnel",
        ),
        (
            "!ssh -o RemoteForward=8080:127.0.0.1:8188 user@203.0.113.10",
            "prohibited_external_tunnel",
        ),
    ]
    for code, expected_rule in blocked_samples:
        b_res = backend_watchdog.check_colab_code_safety(code)
        m_res = mcp_guardrails.check_colab_code_safety(code)
        assert not b_res.allowed and not m_res.allowed, f"Failed blocking: {code}"
        assert [v.rule for v in b_res.violations] == [v.rule for v in m_res.violations]
        assert any(v.rule == expected_rule for v in b_res.violations)

    allowed_samples = [
        "rclone_enabled = False\nprint('pure python drive api v3')",
        "!ssh -L 127.0.0.1:18080:127.0.0.1:8080 user@203.0.113.10",
    ]
    for code in allowed_samples:
        assert backend_watchdog.check_colab_code_safety(code).allowed
        assert mcp_guardrails.check_colab_code_safety(code).allowed


@pytest.mark.asyncio
async def test_p1_09_mcp_path_confinement_artifact_encoding_and_checkpoints(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "mcp_out"
    seen_paths: list[str] = []
    exec_mode = "ok_save"

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.raw_path.decode("ascii"))
        path = request.url.path
        if path == "/api/auth/login":
            return httpx.Response(
                200,
                headers={"set-cookie": "cms_session=tok123; HttpOnly; SameSite=Lax"},
                json={"authenticated": True},
            )
        if path.startswith("/v1/artifacts/"):
            return httpx.Response(200, content=b"PNGDATA")
        if path == "/v1/audio/speech":
            return httpx.Response(200, content=b"RIFFWAVE")
        if path.endswith("/exec-safe-python"):
            if exec_mode == "fail_save":
                return httpx.Response(
                    200,
                    json={
                        "runtime_id": "rt_001",
                        "execution": {
                            "id": "ex1",
                            "runtime_id": "rt_001",
                            "cell_id": "cell_custom",
                            "status": "failed",
                            "error_message": "OSError: No space left on device",
                            "outputs": [],
                            "started_at": "2026-01-01T00:00:00Z",
                        },
                    },
                )
            if exec_mode == "load_collision":
                tricky_state = {
                    "step": 7,
                    "note": "contains __CMS_CKPT_END__ and __CMS_CKPT_BEGIN__ markers!",
                }
                payload = {"found": True, "path": "/content/state/t1.json", "state": tricky_state}
                b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
                return httpx.Response(
                    200,
                    json={
                        "runtime_id": "rt_001",
                        "execution": {
                            "id": "ex2",
                            "runtime_id": "rt_001",
                            "cell_id": "cell_custom",
                            "status": "succeeded",
                            "outputs": [
                                {
                                    "output_type": "stream",
                                    "name": "stdout",
                                    "text": f"__CMS_CKPT_BEGIN__{b64}__CMS_CKPT_END__\n",
                                }
                            ],
                            "started_at": "2026-01-01T00:00:00Z",
                        },
                    },
                )
            if exec_mode == "load_exec_err":
                return httpx.Response(
                    200,
                    json={
                        "runtime_id": "rt_001",
                        "execution": {
                            "id": "ex3",
                            "runtime_id": "rt_001",
                            "cell_id": "cell_custom",
                            "status": "succeeded",
                            "outputs": [
                                {
                                    "output_type": "error",
                                    "ename": "JSONDecodeError",
                                    "evalue": "Expecting value",
                                }
                            ],
                            "started_at": "2026-01-01T00:00:00Z",
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "runtime_id": "rt_001",
                    "execution": {
                        "id": "ex0",
                        "runtime_id": "rt_001",
                        "cell_id": "cell_custom",
                        "status": "succeeded",
                        "outputs": [
                            {"output_type": "stream", "name": "stdout", "text": "saved:ok:12\n"}
                        ],
                        "started_at": "2026-01-01T00:00:00Z",
                    },
                },
            )
        return httpx.Response(200, json={"synced": True})

    cfg = StudioMcpConfig(
        base_url="http://127.0.0.1:39180",
        mode="admin",
        admin_username="admin",
        admin_password="secret",
        output_dir=out_dir,
    )
    api_client = StudioApiClient(cfg, transport=httpx.MockTransport(_handler))
    server = McpServer(api_client)
    try:
        # 1) resolve_output_path rejects escaping paths with ValueError
        for bad_save in ("../escape.wav", "/etc/passwd", str(tmp_path / "outside.wav"), "."):
            with pytest.raises(ValueError):
                api_client.resolve_output_path(bad_save, "ok.wav")
        inside = api_client.resolve_output_path("nested/clip.wav", "ok.wav")
        assert inside.is_relative_to(out_dir.resolve())

        # 2) Audio format whitelist blocks arbitrary extensions
        is_err, bad_fmt = _decode_mcp_result(
            await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "studio_synthesize_speech",
                        "arguments": {"text": "hi", "response_format": "sh"},
                    },
                }
            )
        )
        assert is_err and bad_fmt["error"] == "invalid_argument"

        # 3) Artifact traversal blocked & special chars URL-encoded
        for traversal_id in ("../api/admin/runtimes", "a/b", "a..b"):
            is_err, trav = _decode_mcp_result(
                await server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_get_run_or_job",
                            "arguments": {"kind": "artifact", "id": traversal_id},
                        },
                    }
                )
            )
            assert is_err and trav["error"] == "invalid_argument"

        seen_paths.clear()
        is_err, ok_art = _decode_mcp_result(
            await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "studio_get_run_or_job",
                        "arguments": {"kind": "artifact", "id": "art#1?x=2.png"},
                    },
                }
            )
        )
        assert not is_err, ok_art
        assert "/v1/artifacts/art%231%3Fx%3D2.png" in seen_paths

        # 4) Checkpoint save failure raises error instead of returning status='ok'
        exec_mode = "fail_save"
        is_err, fail_save = _decode_mcp_result(
            await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "studio_save_checkpoint",
                        "arguments": {
                            "runtime_id": "rt_001",
                            "task_id": "job1",
                            "state": {"k": 1},
                        },
                    },
                }
            )
        )
        assert is_err and fail_save["error"] == "checkpoint_save_failed"

        # 5) Checkpoint load decodes Base64 payload containing sentinel strings without collision
        exec_mode = "load_collision"
        is_err, ok_load = _decode_mcp_result(
            await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "studio_load_checkpoint",
                        "arguments": {"runtime_id": "rt_001", "task_id": "job1"},
                    },
                }
            )
        )
        assert not is_err, ok_load
        assert ok_load["found"] is True
        assert "__CMS_CKPT_END__" in ok_load["state"]["note"]

        # 6) Checkpoint load execution error is NOT confused with found=False
        exec_mode = "load_exec_err"
        is_err, err_load = _decode_mcp_result(
            await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "studio_load_checkpoint",
                        "arguments": {"runtime_id": "rt_001", "task_id": "job1"},
                    },
                }
            )
        )
        assert is_err and err_load["error"] == "checkpoint_load_failed"
    finally:
        await api_client.aclose()


@pytest.mark.asyncio
async def test_p2_03_inflight_activity_lifecycle_cb_zero_respawns_and_pgid_sigkill(
    tmp_path: Path,
) -> None:
    clk = VirtualClock()
    settings = make_settings(tmp_path / "data", default_idle_timeout_sec=300)
    db = Database(settings.db_path)
    await db.initialize()
    mdrv = MockColabDriver()
    mgr = RuntimeManager(
        db=db,
        settings=settings,
        event_bus=EventBus(db),
        driver=mdrv,
        clock=clk,
        inline_lifecycle=True,
    )
    try:
        # 1) Long-running request exiting track_inflight refreshes last_activity_at
        rt = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="L4",
                models=["qwen3-8b-instruct"],
                keep_alive_policy="idle_reap",
                idle_timeout_sec=300,
            )
        )
        with mgr.track_inflight("llm", rt.id):
            clk.advance(450)  # Exceeds 300s idle_timeout_sec while request is actively running
        # Immediately after exit, idle_sec must be ~0s, NOT 450s!
        assert await mgr.reap_expired_runtimes() == []
        clk.advance(305)
        assert await mgr.reap_expired_runtimes() == [rt.id]

        # 2) _spawn_lifecycle_task done_callback checks task identity before popping
        ev1 = asyncio.Event()
        ev2 = asyncio.Event()
        mgr._spawn_lifecycle_task("rt_cb_test", "t1", ev1.wait())  # type: ignore[arg-type]
        t1 = mgr._lifecycle_tasks["rt_cb_test"]
        mgr._spawn_lifecycle_task("rt_cb_test", "t2", ev2.wait())  # type: ignore[arg-type]
        t2 = mgr._lifecycle_tasks["rt_cb_test"]
        ev1.set()
        await t1
        await asyncio.sleep(0)
        assert mgr._lifecycle_tasks.get("rt_cb_test") is t2
        ev2.set()
        await t2
        await asyncio.sleep(0)
        assert "rt_cb_test" not in mgr._lifecycle_tasks

        # 3) max_daily_respawns == 0 is honored on startup recovery and check_and_heal_runtimes
        rt_zero = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="L4",
                models=["qwen3-8b-instruct"],
                keep_alive_policy="auto_respawn",
                max_daily_respawns=0,
            )
        )
        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE runtimes SET status = 'bootstrapping' WHERE id = ?",
                (rt_zero.id,),
            )
        recovered = await mgr._recover_interrupted_startup_runtimes()
        assert rt_zero.id in recovered
        rec_dto = await mgr.get_runtime(rt_zero.id)
        assert rec_dto is not None and rec_dto.status == "error"

        # Also check direct provisioning row with max_daily_respawns == 0 in check_and_heal_runtimes
        rt_zero2 = await mgr.launch_runtime(
            RuntimeLaunchRequest(
                gpu_type="L4",
                models=["qwen3-8b-instruct"],
                keep_alive_policy="auto_respawn",
                max_daily_respawns=0,
            )
        )
        mdrv.kill_remote_session(rt_zero2.endpoint_id or "")
        heal = await mgr.check_and_heal_runtimes()
        assert heal["halted"] == [rt_zero2.id]
        h_dto = await mgr.get_runtime(rt_zero2.id)
        assert h_dto is not None and "max_daily_respawns_reached" in (h_dto.error_message or "")
    finally:
        await mgr.shutdown()
        await db.close()

    # 4) RealColabDriver.close_tunnel escalates to SIGKILL on stubborn pgid child
    if os.name == "posix":
        rdrv = RealColabDriver(
            colab_cli_bin="/opt/venv/bin/colab",
            colab_config_path=Path("/var/lib/colab-studio-test/colab_cfg_p2_03"),
            ssh_bin="/usr/bin/ssh",
        )
        stubborn = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "sys.stdout.write('ready\\n'); sys.stdout.flush(); time.sleep(30)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        assert stubborn.stdout is not None
        line = await asyncio.wait_for(stubborn.stdout.readline(), timeout=3.0)
        assert line.strip() == b"ready"
        assert stubborn.pid is not None
        pgid = os.getpgid(stubborn.pid)
        tun = TunnelHandle(
            endpoint_id="m-s-sigkill",
            comfy_local_port=39240,
            pid=stubborn.pid,
            pgid=pgid,
            process=stubborn,
        )
        await rdrv.close_tunnel(tun)
        assert not rdrv._is_pgid_alive(pgid)


@pytest.mark.asyncio
async def test_p2_07_mcp_cli_client_chat_schema_image_cap_and_workload_model_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) --env-file matching quote stripping + 0600 warning on stderr (zero stdout pollution)
    env_file = tmp_path / "mcp.env"
    env_file.write_text(
        'MCP_TEST_PAIR="quoted\'inner"\n'
        "MCP_TEST_UNMATCHED='leading_only\n"
        'MCP_TEST_EXPORT=export_val"\n',
        encoding="utf-8",
    )
    if os.name == "posix":
        os.chmod(env_file, 0o644)
    for k in ("MCP_TEST_PAIR", "MCP_TEST_UNMATCHED", "MCP_TEST_EXPORT"):
        monkeypatch.delenv(k, raising=False)

    with pytest.warns(UserWarning, match="wider than 0o600"):
        load_env_file(str(env_file))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "wider than 0o600" in captured.err
    assert os.environ["MCP_TEST_PAIR"] == "quoted'inner"
    assert os.environ["MCP_TEST_UNMATCHED"] == "'leading_only"
    assert os.environ["MCP_TEST_EXPORT"] == 'export_val"'

    # 2) Loopback empty-cookie deletion & asyncio.Lock deduplication of concurrent 401 re-login
    login_count = 0
    step_phase = "expire_once"

    async def _cookie_handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_count, step_phase
        if request.url.path == "/api/auth/login":
            login_count += 1
            await asyncio.sleep(0.03)
            return httpx.Response(
                200,
                headers={"set-cookie": f"cms_session=tok_{login_count}; HttpOnly"},
                json={"authenticated": True},
            )
        cookie_hdr = request.headers.get("cookie", "")
        if step_phase == "expire_once" and "tok_1" in cookie_hdr:
            return httpx.Response(
                401,
                headers={"set-cookie": "cms_session=; Max-Age=0; HttpOnly"},
                json={"error": {"code": "unauthorized", "message": "expired"}},
            )
        return httpx.Response(200, json={"items": []})

    ccfg = StudioMcpConfig(
        base_url="http://127.0.0.1:39180",
        mode="admin",
        admin_username="admin",
        admin_password="secret",
    )
    cclient = StudioApiClient(ccfg, transport=httpx.MockTransport(_cookie_handler))
    try:
        # Initial concurrent requests share a single login
        await asyncio.gather(
            *(cclient.request_json("GET", "/api/admin/runtimes", scope="admin") for _ in range(5))
        )
        # First batch saw tok_1 -> 401 (cookie deleted) -> deduplicated single re-login to tok_2!
        assert login_count == 2
        assert cclient._loopback_cookies.get("cms_session") == "tok_2"
    finally:
        await cclient.aclose()

    # 3) studio_chat schema exposes tools/tool_choice/top_p/stop, 20MB image cap, and workload sync
    settings = make_settings(tmp_path / "studio_data")
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39180") as ac:
            await login_admin(ac)
            api_key = await create_api_key(ac, name="p2-07-key")
            launch = await ac.post(
                "/api/admin/runtimes",
                json={
                    "gpu_type": "L4",
                    "models": ["qwen3-8b-instruct"],
                    "launch_mode": "notebook",
                    "instance_mode": "single",
                },
            )
            assert launch.status_code == 201
            rt_id = str(launch.json()["id"])
            for _ in range(50):
                items = (await ac.get("/api/admin/runtimes")).json()["items"]
                if next(x for x in items if x["id"] == rt_id)["status"] == "ready":
                    break
                await asyncio.sleep(0.05)

        adm_server = McpServer(
            StudioApiClient(
                StudioMcpConfig(
                    base_url="http://127.0.0.1:39180",
                    mode="admin",
                    admin_username=TEST_ADMIN_USERNAME,
                    admin_password=TEST_ADMIN_PASSWORD,
                    output_dir=tmp_path / "mcp_out",
                ),
                transport=httpx.ASGITransport(app=app),
            )
        )
        inf_server = McpServer(
            StudioApiClient(
                StudioMcpConfig(
                    base_url="http://127.0.0.1:39180",
                    mode="inference",
                    api_key=api_key,
                    output_dir=tmp_path / "mcp_inf_out",
                ),
                transport=httpx.ASGITransport(app=app),
            )
        )
        try:
            list_resp = await inf_server.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            )
            assert list_resp is not None
            chat_spec = next(
                t for t in list_resp["result"]["tools"] if t["name"] == "studio_chat"
            )
            chat_props = chat_spec["inputSchema"]["properties"]
            for expected_field in ("tools", "tool_choice", "top_p", "stop"):
                assert expected_field in chat_props

            # >20MB local image rejected cleanly with file_too_large
            huge_img = tmp_path / "huge.png"
            huge_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * (20 * 1024 * 1024 + 64))
            is_err, big_err = _decode_mcp_result(
                await inf_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "studio_chat",
                            "arguments": {
                                "model": "qwen3-8b-instruct",
                                "prompt": "describe",
                                "image_path": str(huge_img),
                            },
                        },
                    }
                )
            )
            assert is_err and big_err["error"] == "file_too_large"

            # Switching workload LLM -> ComfyUI removes old LLM model from active routing
            is_err, swapped = _decode_mcp_result(
                await adm_server.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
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
            assert not is_err, swapped
            assert "flux2-klein-4b" in swapped["models"]
            assert "qwen3-8b-instruct" not in swapped["models"]
        finally:
            await inf_server.client.aclose()
            await adm_server.client.aclose()
