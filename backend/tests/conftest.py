"""Shared pytest fixtures and helpers for Colab Model Studio backend tests."""
from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import struct
import uuid
import zlib
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from app.auth.crypto import hash_password
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_RUNS_ROOT = REPO_ROOT / ".tmp" / "test_runs"
TEST_ADMIN_USERNAME = "admin"
TEST_ADMIN_PASSWORD = "test-admin-password-2026"
def assert_lf_line_endings(paths: list[Path]) -> None:
    offenders = [str(p) for p in paths if p.is_file() and b"\r" in p.read_bytes()]
    assert not offenders, f"Found CRLF/CR line endings in files: {offenders}"
def sqlite_data_version(db_path: Path) -> tuple[int, int, int]:
    with sqlite3.connect(db_path) as conn:
        pc = int(conn.execute("PRAGMA page_count;").fetchone()[0])
        dv = int(conn.execute("PRAGMA data_version;").fetchone()[0])
    wal = db_path.with_name(f"{db_path.name}-wal")
    return (pc, dv, wal.stat().st_size if wal.exists() else 0)
class VirtualClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now, self._mono = start or datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC), 1000.0
    def now(self) -> datetime: return self._now  # noqa: E704
    def monotonic(self) -> float: return self._mono  # noqa: E704
    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        self._mono += seconds
def make_settings(data_dir: Path, **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "driver_mode": "mock", "data_dir": data_dir, "admin_username": TEST_ADMIN_USERNAME,
        "admin_password_hash": hash_password(TEST_ADMIN_PASSWORD), "cookie_secure": False,
        "session_secret": "test-session-secret-0123456789abcdef", "max_concurrent_gpus": 3,
        "default_idle_timeout_sec": 1800, "hard_session_ceiling_sec": 14400,
    }
    params.update(overrides)
    return Settings(**params)
async def seed_ready_runtime(
    db: Database, *, runtime_id: str = "rt_ready_test_01", gpu_type: str = "G4",
    models: list[str] | None = None, instance_mode: str = "multi",
    comfy_port: int | None = 39201, tts_port: int | None = 39202, idle_timeout_sec: int = 1800,
    last_activity_at: str | None = None, keep_alive_policy: str = "idle_reap", status: str = "ready",  # noqa: E501
) -> str:
    mounted = models if models is not None else ["flux2-klein-4b", "wan-2.2-5b", "qwen3-tts"]
    now = utc_now_iso()
    sql = (
        "INSERT INTO runtimes (id,label,gpu_type,requested_gpu_type,high_mem,status,models_json,"
        "endpoint_id,comfy_local_port,tts_local_port,idle_timeout_sec,hard_ceiling_sec,"
        "last_activity_at,created_at,updated_at,generation,cu_per_hour,vram_used_gb,"
        "vram_total_gb,keep_alive_policy,instance_mode) "
        "VALUES (?,?,?,?,0,?,?,?,?,?,?,14400,?,?,?,1,10.05,26.0,96.0,?,?)"
    )
    args = (
        runtime_id, f"Test {runtime_id}", gpu_type, gpu_type, status, json.dumps(mounted),
        f"ep_{runtime_id}", comfy_port, tts_port, idle_timeout_sec, last_activity_at or now,
        now, now, keep_alive_policy, instance_mode,
    )
    async with db.write_transaction() as conn:
        await conn.execute(sql, args)
    return runtime_id
async def create_api_key(admin_client: httpx.AsyncClient, name: str = "test-key", rpm_limit: int = 240) -> str:  # noqa: E501
    res = await admin_client.post("/api/admin/keys", json={"name": name, "rpm_limit": rpm_limit})
    assert res.status_code == 201, res.text
    return str(res.json()["plaintext_key"])
async def login_admin(client: httpx.AsyncClient) -> httpx.AsyncClient:
    res = await client.post("/api/auth/login", json={"username": TEST_ADMIN_USERNAME, "password": TEST_ADMIN_PASSWORD})  # noqa: E501
    assert res.status_code == 200, res.text
    return client
@asynccontextmanager
async def login_as(app: FastAPI, username: str, password: str) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:  # noqa: E501
        res = await ac.post("/api/auth/login", json={"username": username, "password": password})
        assert res.status_code == 200, res.text
        yield ac
async def poll_until_terminal(client: httpx.AsyncClient, poll_url: str, *, headers: dict[str, str] | None = None, timeout_sec: float = 5.0) -> dict[str, Any]:  # noqa: E501
    deadline = asyncio.get_running_loop().time() + timeout_sec
    while asyncio.get_running_loop().time() < deadline:
        res = await client.get(poll_url, headers=headers)
        assert res.status_code == 200, res.text
        body = cast(dict[str, Any], res.json())
        if body["status"] in ("succeeded", "failed", "canceled"): return body  # noqa: E701
        await asyncio.sleep(0.02)
    raise AssertionError(f"Resource at {poll_url} did not finish within {timeout_sec}s")
def make_png(width: int = 8, height: int = 6, extra_pad: int = 0) -> bytes:
    def _ck(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"".join(b"\x00" + (b"\x11\x22\x33" * width) for _ in range(height)))
    pad = _ck(b"tEXt", b"pad\x00" + (b"A" * extra_pad)) if extra_pad > 0 else b""
    return b"\x89PNG\r\n\x1a\n" + _ck(b"IHDR", ihdr) + _ck(b"IDAT", idat) + pad + _ck(b"IEND", b"")
def make_jpeg(extra_pad: int = 32) -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + (b"\x00" * extra_pad) + b"\xff\xd9"  # noqa: E501
def make_webp(extra_pad: int = 24) -> bytes:
    body = b"VP8 " + struct.pack("<I", extra_pad) + (b"\x00" * extra_pad)
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body
def make_wav(sample_bytes: int = 64) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    return b"RIFF" + struct.pack("<I", 20 + len(fmt) + sample_bytes) + b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", sample_bytes) + (b"\x00" * sample_bytes)  # noqa: E501
def make_mp3_id3(extra_pad: int = 64) -> bytes:
    return b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00" + (b"\x00" * extra_pad)
def make_mp3_frame_sync(extra_pad: int = 64) -> bytes:
    return b"\xff\xfb\x90\x64" + (b"\x00" * extra_pad)
def make_mp4(brand: bytes = b"isom", extra_pad: int = 32) -> bytes:
    return struct.pack(">I", 20) + b"ftyp" + brand + b"\x00\x00\x02\x00" + brand + struct.pack(">I", 8 + extra_pad) + b"mdat" + (b"\x00" * extra_pad)  # noqa: E501
def make_webm(extra_pad: int = 32) -> bytes:
    return b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm\x42\x87\x81\x02" + (b"\x00" * extra_pad)  # noqa: E501

@pytest.fixture
def isolated_data_dir() -> Iterator[Path]:
    run_dir = TEST_RUNS_ROOT / f"run_{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try: yield run_dir  # noqa: E701
    finally: shutil.rmtree(run_dir, ignore_errors=True)  # noqa: E701

@pytest.fixture
def test_settings(isolated_data_dir: Path) -> Settings: return make_settings(isolated_data_dir)  # noqa: E704

@pytest.fixture
def app_factory(test_settings: Settings) -> Any:
    return lambda settings=None, deps=None: create_app(settings=settings or test_settings, deps=deps)  # noqa: E501

@pytest_asyncio.fixture
async def app(test_settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings=test_settings)
    async with application.router.lifespan_context(application): yield application  # noqa: E701

@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac: yield ac  # noqa: E501,E701

@pytest_asyncio.fixture
async def admin_client(client: httpx.AsyncClient) -> httpx.AsyncClient: return await login_admin(client)  # noqa: E501,E704
