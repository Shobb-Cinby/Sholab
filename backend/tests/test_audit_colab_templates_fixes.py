"""Regression tests for Colab template & GPU worker audit fixes (P0-03..05, P1-05..08, P2-02)."""

from __future__ import annotations

import errno
import http.client
import http.server
import importlib.util
import io
import json
import math
import os
import queue
import re
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any
from urllib import parse as uparse
from urllib import request as ureq

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.conftest import REPO_ROOT, assert_lf_line_endings, make_wav


def _load_template_mod(mod_name: str, filename: str) -> Any:
    path = REPO_ROOT / "colab_templates" / filename
    assert_lf_line_endings([path])
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_ieee_float32_wav(
    samples_stereo: list[tuple[float, float]],
    *,
    sample_rate: int = 24000,
    extensible: bool = False,
) -> bytes:
    """Build a valid IEEE Float32 RIFF WAV (format_tag=3 or 0xFFFE Extensible)."""
    channels = 2
    bps = 4
    block_align = channels * bps
    byte_rate = sample_rate * block_align
    flat = [val for pair in samples_stereo for val in pair]
    pcm_bytes = struct.pack(f"<{len(flat)}f", *flat)
    if extensible:
        subformat_guid = (
            struct.pack("<H", 3) + b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        )
        fmt_payload = (
            struct.pack(
                "<HHIIHHHHI",
                0xFFFE,
                channels,
                sample_rate,
                byte_rate,
                block_align,
                32,
                22,
                32,
                0x3,
            )
            + subformat_guid
        )
    else:
        fmt_payload = struct.pack(
            "<HHIIHH", 3, channels, sample_rate, byte_rate, block_align, 32
        )
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
    data_chunk = b"data" + struct.pack("<I", len(pcm_bytes)) + pcm_bytes
    riff_body = b"WAVE" + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def _make_pcm24_wav(samples_mono: list[float], *, sample_rate: int = 24000) -> bytes:
    """Build a valid 24-bit signed little-endian PCM WAV (format_tag=1, bits=24)."""
    raw = bytearray(len(samples_mono) * 3)
    for idx, sample in enumerate(samples_mono):
        clipped = max(-1.0, min(0.9999998, float(sample)))
        s_int = int(round(clipped * 8388608.0))
        u_int = s_int + 0x1000000 if s_int < 0 else s_int
        off = idx * 3
        raw[off] = u_int & 0xFF
        raw[off + 1] = (u_int >> 8) & 0xFF
        raw[off + 2] = (u_int >> 16) & 0xFF
    channels = 1
    block_align = 3
    byte_rate = sample_rate * block_align
    fmt_payload = struct.pack("<HHIIHH", 1, channels, sample_rate, byte_rate, block_align, 24)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
    data_chunk = b"data" + struct.pack("<I", len(raw)) + bytes(raw)
    riff_body = b"WAVE" + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


# ---------------------------------------------------------------------------
# 1. P0-03: Premature HTTP EOF detection & Range resume / .part cleanup
# ---------------------------------------------------------------------------


def test_p0_03_gdrive_sync_resumes_range_on_premature_eof_and_aborts_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gds = _load_template_mod("cms_audit_gds_p003", "cms_gdrive_sync.py")
    monkeypatch.setenv("CMS_MIN_FREE_SSD_GB", "0")
    monkeypatch.setattr(gds.time, "sleep", lambda _s: None)

    full_payload = (b"SAFE_TENSOR_BLOCK_" * 16000)[:262144]
    calls: list[str] = []
    always_truncate = [False]

    class _TruncatingDriveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range") or ""
            calls.append(rng)
            if always_truncate[0]:
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload[:32768])
                self.wfile.flush()
                self.close_connection = True
                return
            if not rng:
                # First response claims full Content-Length but drops TCP after 100 KiB
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload[:102400])
                self.wfile.flush()
                self.close_connection = True
                return
            m = re.match(r"bytes=(\d+)-", rng)
            assert m is not None
            offset = int(m.group(1))
            rest = full_payload[offset:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            self.wfile.write(rest)
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TruncatingDriveHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        creds = {
            "auth_type": "oauth2",
            "access_token": "ya29.static_tok",
            "expiry_epoch": time.time() + 3600.0,
            "api_base_url": f"http://127.0.0.1:{srv.server_port}/drive/v3",
            "upload_base_url": f"http://127.0.0.1:{srv.server_port}/upload/drive/v3",
        }
        backend = gds.GoogleDriveAPIv3Backend(creds, base_folder_id="root_id")

        dest_ok = tmp_path / "resumed_model.safetensors"
        backend.download_file_by_id("fid_resumable", dest_ok, expected_size=len(full_payload))
        assert dest_ok.read_bytes() == full_payload
        assert calls == ["", "bytes=102400-"]

        # Persistent premature EOF must raise IncompleteRead, never commit partial weights
        always_truncate[0] = True
        dest_bad = tmp_path / "never_commit.safetensors"
        with pytest.raises(http.client.IncompleteRead):
            backend.download_file_by_id("fid_broken", dest_bad, expected_size=0)
        assert not dest_bad.exists()
        assert list(tmp_path.glob("*.part")) == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_p0_03_bridge_download_worker_rejects_premature_eof_and_skips_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = _load_template_mod("cms_audit_bridge_p003", "cms_studio_bridge.py")
    monkeypatch.setattr(bridge, "_comfy_root", lambda: tmp_path / "ComfyUI")
    monkeypatch.setenv("CMS_BRIDGE_MIN_FREE_BYTES", "0")

    backups_called: list[str] = []
    fake_gds = types.SimpleNamespace(
        enqueue_comfy_model_backup=lambda *_a, **_kw: backups_called.append("called")
    )
    monkeypatch.setattr(bridge, "_load_gdrive_sync_mod", lambda: fake_gds)

    class _ShortEOFHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "65536")
            self.end_headers()
            self.wfile.write(b"X" * 16384)
            self.wfile.flush()
            self.close_connection = True

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ShortEOFHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://models.example.test:{srv.server_port}/weights.safetensors"
        monkeypatch.setattr(
            bridge,
            "validate_and_resolve_public_url_candidates",
            lambda u: (u, "models.example.test", srv.server_port, ("127.0.0.1",)),
        )
        tid = "dl_eof_test"
        bridge._DOWNLOAD_TASKS[tid] = {
            "task_id": tid,
            "filename": "weights.safetensors",
            "target_subdir": "checkpoints",
            "status": "queued",
        }
        bridge._run_download_worker(tid, "checkpoints", "weights.safetensors", None, None, url)

        task = bridge._DOWNLOAD_TASKS[tid]
        assert task["status"] == "failed"
        assert "Incomplete download: 16384/65536 bytes" in str(task["error"])
        assert backups_called == []
        ckpt_dir = tmp_path / "ComfyUI" / "models" / "checkpoints"
        assert not (ckpt_dir / "weights.safetensors").exists()
        assert list(ckpt_dir.glob("*.part")) == []
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 2. P0-04 & P2-02: Cross-process flock, backup claim dedup, orderBy,
#    truncation mid-upload, recursive custom_nodes sig, 401/410 & missing expiry
# ---------------------------------------------------------------------------


def test_p0_04_cross_process_flock_backup_claim_orderby_and_upload_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gds = _load_template_mod("cms_audit_gds_p004", "cms_gdrive_sync.py")
    sync_lock = tmp_path / "sync.lock"
    meta_lock = tmp_path / "meta.lock"
    monkeypatch.setenv("CMS_GDRIVE_SYNC_LOCK_PATH", str(sync_lock))
    monkeypatch.setenv("CMS_GDRIVE_META_LOCK_PATH", str(meta_lock))
    monkeypatch.setenv("CMS_MIN_FREE_SSD_GB", "0")

    # 1) Cross-process fcntl.flock blocks push_hot_dirs when held by another OS process
    holder_code = (
        "import fcntl, sys, time\n"
        f"f = open({str(sync_lock)!r}, 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        "sys.stdout.write('LOCKED\\n'); sys.stdout.flush()\n"
        "time.sleep(2.0)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "LOCKED"
        with pytest.raises(TimeoutError), gds.gdrive_sync_lock(sync_lock, timeout_sec=0.2):
            pass
    finally:
        holder.kill()
        holder.wait(timeout=3)

    # 2) Per-backup-job atomic claim prevents concurrent 20GB duplicate upload
    qdir = tmp_path / "queue"
    qdir.mkdir()
    weight_file = tmp_path / "big_weight.safetensors"
    weight_file.write_bytes(b"W" * 4096)
    task_file = qdir / "bk_concurrent01.json"
    task_file.write_text(
        json.dumps(
            {
                "task_id": "bk_concurrent01",
                "kind": "file",
                "local_path": str(weight_file),
                "remote_relpath": "models/comfyui/checkpoints/Org/Repo/big_weight.safetensors",
            }
        ),
        encoding="utf-8",
    )

    upload_started = threading.Event()
    allow_finish = threading.Event()
    upload_count = 0

    class _SlowUploadBackend:
        def upload_file(self, *_args: Any, **_kwargs: Any) -> bool:
            nonlocal upload_count
            upload_count += 1
            upload_started.set()
            allow_finish.wait(timeout=5.0)
            return True

    monkeypatch.setattr(gds, "get_backend", lambda _cfg: _SlowUploadBackend())
    res_first: dict[str, Any] = {}

    def _worker1() -> None:
        res_first.update(gds.process_backup_task({"mode": "gdrive_api"}, task_file))

    t1 = threading.Thread(target=_worker1)
    t1.start()
    assert upload_started.wait(timeout=3.0)

    # Second concurrent consumer (e.g. manual flush) must skip in_progress job immediately
    res_second = gds.process_backup_task({"mode": "gdrive_api"}, task_file)
    assert res_second["status"] == "in_progress"
    allow_finish.set()
    t1.join(timeout=3.0)
    assert res_first["status"] == "completed"
    assert upload_count == 1
    assert not task_file.exists()

    # 3) _find_child sends orderBy="modifiedTime desc" & upload_file aborts on mid-upload truncation
    seen_orderby: list[str] = []
    mut_src = tmp_path / "mutating_ckpt.pt"
    mut_src.write_bytes(b"A" * (600 * 1024))

    class _OrderAndTruncHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            return

        def _json(
            self, code: int, body: dict[str, Any], hdrs: dict[str, str] | None = None
        ) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (hdrs or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            qs = uparse.parse_qs(uparse.urlsplit(self.path).query)
            if "orderBy" in qs:
                seen_orderby.append(qs["orderBy"][0])
            self._json(200, {"files": []})

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or "0")
            if cl:
                self.rfile.read(cl)
            if self.path.startswith("/upload/"):
                loc = f"http://127.0.0.1:{srv.server_port}/up_sess/1"
                self._json(200, {}, {"Location": loc})
            else:
                self._json(200, {"id": "folder_1"})

        def do_PUT(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or "0")
            if cl:
                self.rfile.read(cl)
            # Truncate local file after first 256 KiB chunk arrives!
            mut_src.write_bytes(b"SHORT")
            self.send_response(308)
            self.send_header("Range", f"bytes=0-{cl - 1}")
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OrderAndTruncHandler)
    st = threading.Thread(target=srv.serve_forever, daemon=True)
    st.start()
    try:
        real_backend = gds.GoogleDriveAPIv3Backend(
            {
                "auth_type": "oauth2",
                "access_token": "ya29.tok",
                "expiry_epoch": time.time() + 3600.0,
                "api_base_url": f"http://127.0.0.1:{srv.server_port}/drive/v3",
                "upload_base_url": f"http://127.0.0.1:{srv.server_port}/upload/drive/v3",
            },
            base_folder_id="root_fid",
        )
        with pytest.raises(RuntimeError, match="size changed|truncated"):
            real_backend.upload_file(
                mut_src,
                "training/ckpt.pt",
                skip_if_same_size=False,
                chunk_bytes=256 * 1024,
            )
        assert "modifiedTime desc" in seen_orderby
    finally:
        srv.shutdown()
        srv.server_close()


def test_p2_02_custom_nodes_recursive_signature_and_upload_401_410_missing_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gds = _load_template_mod("cms_audit_gds_p202", "cms_gdrive_sync.py")
    monkeypatch.setenv("CMS_GDRIVE_SYNC_LOCK_PATH", str(tmp_path / "s.lock"))
    monkeypatch.setenv("CMS_GDRIVE_META_LOCK_PATH", str(tmp_path / "m.lock"))

    # 1) Recursive _custom_nodes_signature detects nested file edits even if top dir mtime unchanged
    nodes_dir = tmp_path / "custom_nodes"
    sub_dir = nodes_dir / "MyCustomPack" / "subpkg"
    sub_dir.mkdir(parents=True)
    nested_py = sub_dir / "node_impl.py"
    nested_py.write_text("x = 1\n", encoding="utf-8")
    top_pack = nodes_dir / "MyCustomPack"
    fixed_ts = 1_700_000_000
    os.utime(top_pack, (fixed_ts, fixed_ts))
    sig1 = gds._custom_nodes_signature(nodes_dir)
    assert sig1

    # Ignored dirs (.git, __pycache__, .venv) must NOT perturb signature
    for ignored in (".git", "__pycache__", ".venv"):
        ig_dir = top_pack / ignored
        ig_dir.mkdir()
        (ig_dir / "junk.bin").write_bytes(b"ignored")
    os.utime(top_pack, (fixed_ts, fixed_ts))
    assert gds._custom_nodes_signature(nodes_dir) == sig1

    # Editing nested file changes signature even when top-level directory mtime stays fixed!
    nested_py.write_text("x = 222\n", encoding="utf-8")
    os.utime(top_pack, (fixed_ts, fixed_ts))
    sig2 = gds._custom_nodes_signature(nodes_dir)
    assert sig2 != sig1

    # 2) Missing expiry refreshes immediately + upload_file recovers from 401 and 410 mid-upload
    payload = b"01234567" * (80 * 1024)  # 640 KiB -> 3 chunks at 256 KiB
    src_file = tmp_path / "lora_2026.safetensors"
    src_file.write_bytes(payload)

    token_gen = [0]
    sessions: dict[str, bytearray] = {}
    session_counter = [0]
    injected_401 = [False]
    injected_410 = [False]
    committed: dict[str, bytes] = {}

    class _ResumableRecoveryHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            return

        def _json(
            self, code: int, body: dict[str, Any], hdrs: dict[str, str] | None = None
        ) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (hdrs or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _expected_bearer(self) -> str:
            return f"Bearer ya29.fresh_{token_gen[0]}"

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or "0")
            if cl:
                self.rfile.read(cl)
            if self.path == "/oauth2/token":
                token_gen[0] += 1
                self._json(
                    200,
                    {"access_token": f"ya29.fresh_{token_gen[0]}", "expires_in": 3600},
                )
                return
            if token_gen[0] == 0 or self.headers.get("Authorization") != self._expected_bearer():
                self._json(401, {"error": "expired"})
                return
            if self.path.startswith("/upload/"):
                session_counter[0] += 1
                sid = f"s_{session_counter[0]}"
                sessions[sid] = bytearray()
                loc = f"http://127.0.0.1:{srv.server_port}/upload_session/{sid}"
                self._json(200, {}, {"Location": loc})
                return
            self._json(200, {"id": "sub_fid"})

        def do_GET(self) -> None:  # noqa: N802
            if token_gen[0] == 0 or self.headers.get("Authorization") != self._expected_bearer():
                self._json(401, {"error": "expired"})
                return
            self._json(200, {"files": []})

        def do_PUT(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or "0")
            chunk = self.rfile.read(cl) if cl else b""
            sid = self.path.rsplit("/", 1)[-1]
            if self.headers.get("Authorization") != self._expected_bearer():
                self._json(401, {"error": "token_expired"})
                return
            cr = self.headers.get("Content-Range") or ""
            if cr.startswith("bytes */"):
                buf = sessions.get(sid)
                if buf is None:
                    self._json(410, {"error": "gone"})
                    return
                self.send_response(308)
                if len(buf) > 0:
                    self.send_header("Range", f"bytes=0-{len(buf) - 1}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            m = re.match(r"bytes (\d+)-(\d+)/(\d+)", cr)
            assert m is not None
            start, end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if start > 0 and not injected_401[0]:
                injected_401[0] = True
                # Simulate token expiring mid-upload
                token_gen[0] += 99
                self._json(401, {"error": "mid_upload_401"})
                return
            if start > 0 and not injected_410[0]:
                injected_410[0] = True
                sessions.pop(sid, None)
                self._json(410, {"error": "upload_session_expired"})
                return
            buf = sessions[sid]
            buf[start : end + 1] = chunk
            if end + 1 < total:
                self.send_response(308)
                self.send_header("Range", f"bytes=0-{end}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            committed["file"] = bytes(buf)
            self._json(200, {"id": "final_fid", "size": str(len(buf))})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ResumableRecoveryHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        # Note: expiry_epoch is 0.0 (missing expiry in token JSON) -> must refresh immediately!
        creds = {
            "auth_type": "oauth2",
            "client_id": "cid.apps.googleusercontent.com",
            "client_secret": "csec_test",
            "refresh_token": "1//refresh_tok",
            "access_token": "ya29.stale_without_expiry",
            "expiry_epoch": 0.0,
            "token_uri": f"{base}/oauth2/token",
            "api_base_url": f"{base}/drive/v3",
            "upload_base_url": f"{base}/upload/drive/v3",
        }
        backend = gds.GoogleDriveAPIv3Backend(creds, base_folder_id="root_fid")
        ok = backend.upload_file(
            src_file, "models/loras/lora_2026.safetensors", chunk_bytes=256 * 1024
        )
        assert ok is True
        assert committed.get("file") == payload
        assert injected_401[0] is True
        assert injected_410[0] is True
        assert session_counter[0] == 2
        assert token_gen[0] >= 2
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. P0-05: tts_worker _GPU_LOCK + _UNLOAD_GEN prewarm abort & 409 GPU mutex
# ---------------------------------------------------------------------------


def test_p0_05_tts_worker_prewarm_unload_gen_and_subprocess_gpu_mutex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tw = _load_template_mod("cms_audit_tts_p005", "tts_worker.py")
    monkeypatch.setenv("CMS_VOICE_FINETUNE_DIR", str(tmp_path / "ft"))
    monkeypatch.setenv("CMS_VOICE_EXTRACT_DIR", str(tmp_path / "ex"))
    monkeypatch.setenv("CMS_VOICE_LORAS_DIR", str(tmp_path / "loras"))
    monkeypatch.setattr(tw, "_empty_cuda_cache", lambda: None)
    monkeypatch.setattr(
        tw, "_read_gpu_metrics", lambda: {"vram_used_gb": 0.1, "vram_total_gb": 24.0}
    )

    # 1) Background prewarm acquires _GPU_LOCK and aborts when /internal/unload bumps _UNLOAD_GEN
    in_warmup = threading.Event()
    release_warmup = threading.Event()
    warm_calls: list[str] = []

    def _controlled_warmup(model_id: str) -> str:
        assert tw._GPU_LOCK._is_owned() is not False  # RLock is held by prewarm thread!
        warm_calls.append(model_id)
        in_warmup.set()
        release_warmup.wait(timeout=5.0)
        tw._MODEL_CACHE[model_id] = object()
        return model_id

    monkeypatch.setattr(tw, "_warmup_model", _controlled_warmup)
    monkeypatch.setattr(
        tw, "_synthesize_kokoro", lambda *_a, **_kw: make_wav(256)
    )

    app = tw.create_app()
    client = TestClient(app)

    start_gen = tw._get_unload_gen()
    bg_thread = threading.Thread(
        target=tw._prewarm_background,
        args=(["qwen3-tts", "voxcpm2"], start_gen),
        daemon=True,
    )
    bg_thread.start()
    assert in_warmup.wait(timeout=3.0)

    # Unload runs in another thread; bumps _UNLOAD_GEN and waits for _GPU_LOCK
    unload_res: list[int] = []

    def _call_unload() -> None:
        r = client.post("/internal/unload", json={"force": False})
        unload_res.append(r.status_code)

    ut = threading.Thread(target=_call_unload)
    ut.start()
    time.sleep(0.05)  # allow unload to bump _UNLOAD_GEN while warmup holds _GPU_LOCK
    release_warmup.set()
    bg_thread.join(timeout=3.0)
    ut.join(timeout=3.0)

    assert unload_res == [200]
    # Second model ("voxcpm2") must NEVER have been warmed, and cache must remain completely empty!
    assert warm_calls == ["qwen3-tts"]
    assert list(tw._MODEL_CACHE.keys()) == []

    # 2) Active _FINETUNE_PROCS / _EXTRACT_PROCS enforce 409 runtime_busy on GPU endpoints
    class _AliveProc:
        pid = 999991

        def poll(self) -> int | None:
            return None

    sf = tmp_path / "status.json"
    sf.write_text('{"status":"training"}', encoding="utf-8")
    with tw._FINETUNE_LOCK:
        tw._FINETUNE_PROCS["ft_busy1"] = (_AliveProc(), sf)  # type: ignore[assignment]
    try:
        r_sp = client.post(
            "/v1/audio/speech",
            json={"model": "kokoro-82m", "input": "hello", "voice": "af_heart"},
        )
        assert r_sp.status_code == 409
        assert r_sp.json()["detail"]["code"] == "runtime_busy"

        r_cl = client.post(
            "/v1/audio/clone",
            data={"model": "qwen3-tts", "input": "hello"},
            files={"reference_audio": ("ref.wav", make_wav(256), "audio/wav")},
        )
        assert r_cl.status_code == 409
        assert r_cl.json()["detail"]["code"] == "runtime_busy"

        r_ft2 = client.post(
            "/v1/audio/finetune",
            data={
                "voice_id": "voc_1",
                "model": "qwen3-tts",
                "dataset_manifest": json.dumps([{"filename": "a.wav", "text": "hi"}]),
            },
            files=[("files", ("a.wav", make_wav(256), "audio/wav"))],
        )
        assert r_ft2.status_code == 409
        assert r_ft2.json()["detail"]["code"] == "runtime_busy"

        r_ex = client.post(
            "/v1/audio/extract",
            data={"separation_mode": "fast"},
            files={"media_file": ("m.wav", make_wav(256), "audio/wav")},
        )
        assert r_ex.status_code == 409
        assert r_ex.json()["detail"]["code"] == "runtime_busy"
    finally:
        with tw._FINETUNE_LOCK:
            tw._FINETUNE_PROCS.clear()

    # Once subprocess is gone, speech synthesis succeeds (200)
    r_ok = client.post(
        "/v1/audio/speech",
        json={"model": "kokoro-82m", "input": "hello", "voice": "af_heart"},
    )
    assert r_ok.status_code == 200


# ---------------------------------------------------------------------------
# 4. P1-05: llm_worker PR_SET_PDEATHSIG, stale PID reap, dead-child health check,
#    and _stream_hf StoppingCriteria + thread.join() before lease release
# ---------------------------------------------------------------------------


def test_p1_05_llm_worker_pdeathsig_stale_pid_reap_and_dead_child_health_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lw = _load_template_mod("cms_audit_llm_p105", "llm_worker.py")
    pid_dir = tmp_path / "llama_pids"
    monkeypatch.setenv("LLM_LLAMA_SERVER_PID_DIR", str(pid_dir))

    # 1) Real Linux PR_SET_PDEATHSIG via immortal spawner survives short thread exit
    #    and dies immediately when parent process receives SIGKILL!
    if sys.platform.startswith("linux"):
        lw_file = str(REPO_ROOT / "colab_templates" / "llm_worker.py")
        parent_script = (
            "import importlib.util, os, subprocess, sys, threading, time\n"
            f"spec = importlib.util.spec_from_file_location('lw', {lw_file!r})\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "child_holder = []\n"
            "def short_warmup_thread():\n"
            "    pre = mod._make_pdeathsig_preexec(os.getpid())\n"
            "    p = mod._run_on_immortal_spawner(\n"
            "        lambda: subprocess.Popen(\n"
            "            ['sleep', '60'], start_new_session=True, preexec_fn=pre\n"
            "        )\n"
            "    )\n"
            "    child_holder.append(p.pid)\n"
            "t = threading.Thread(target=short_warmup_thread); t.start(); t.join()\n"
            "time.sleep(0.25)\n"
            "sys.stdout.write(f'{child_holder[0]}\\n'); sys.stdout.flush()\n"
            "time.sleep(60)\n"
        )
        parent_proc = subprocess.Popen(
            [sys.executable, "-c", parent_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_pid = 0
        try:
            assert parent_proc.stdout is not None
            child_pid = int(parent_proc.stdout.readline().strip())
            # Child MUST still be alive after short_warmup_thread exited!
            assert lw._is_pid_alive(child_pid) is True
            # Now SIGKILL the parent llm_worker process -> kernel kills child automatically!
            os.kill(parent_proc.pid, signal.SIGKILL)
            parent_proc.wait(timeout=3.0)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and lw._is_pid_alive(child_pid):
                time.sleep(0.05)
            assert lw._is_pid_alive(child_pid) is False
        finally:
            if parent_proc.poll() is None:
                parent_proc.kill()
                parent_proc.wait(timeout=2.0)
            if child_pid > 1 and lw._is_pid_alive(child_pid):
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)

    # 2) Stale PID file cleanup reaps orphan processes from dead owner_pid
    orphan = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; time.sleep(60)", "llama-server-mock"],
        start_new_session=True,
    )
    try:
        pid_dir.mkdir(parents=True, exist_ok=True)
        (pid_dir / f"{orphan.pid}.json").write_text(
            json.dumps(
                {
                    "pid": orphan.pid,
                    "internal_port": 18199,
                    "owner_pid": 99999999,
                    "server_bin": "llama-server-mock",
                }
            ),
            encoding="utf-8",
        )
        reaped = lw._cleanup_stale_llama_servers()
        orphan.wait(timeout=3.0)
        assert orphan.pid in reaped
        assert not (pid_dir / f"{orphan.pid}.json").exists()
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait(timeout=2.0)

    # 3) Dead child never passes /health via a stale listener on the port
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_gguf = tmp_path / "m.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    monkeypatch.setattr(lw, "_find_llama_server_bin", lambda _s: (fake_bin, tmp_path))
    monkeypatch.setattr(
        lw, "_prepare_llama_server_files", lambda *_a, **_kw: (fake_gguf, None, None)
    )
    monkeypatch.setattr(lw, "_is_local_port_occupied", lambda _p: False)

    class _DyingProc:
        pid = 888881
        returncode = 1
        calls = 0

        def poll(self) -> int | None:
            # Alive before urlopen, dead by the time /health returns 200!
            self.calls += 1
            return None if self.calls == 1 else 1

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(lw, "_run_on_immortal_spawner", lambda _fn: _DyingProc())
    monkeypatch.setattr(lw.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp())
    with pytest.raises(lw.HTTPException) as exc_info:
        lw._load_llama_server_model("test-m", "org/repo", "m.gguf", str(tmp_path), {})
    assert exc_info.value.status_code == 503
    assert "exited early" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_p1_05_llm_worker_stream_hf_stopping_criteria_and_join_before_lease_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lw = _load_template_mod("cms_audit_llm_stream_p105", "llm_worker.py")

    class _FakeTextIteratorStreamer:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.text_queue: queue.Queue[str | None] = queue.Queue()

        def put(self, text: str) -> None:
            self.text_queue.put(text)

        def end(self) -> None:
            self.text_queue.put(None)

        def __iter__(self) -> _FakeTextIteratorStreamer:
            return self

        def __next__(self) -> str:
            item = self.text_queue.get()
            if item is None:
                raise StopIteration
            return item

    class _FakeStoppingCriteria:
        pass

    class _FakeStoppingCriteriaList(list):  # type: ignore[type-arg]
        def is_stopped(self) -> bool:
            return any(bool(c(None, None)) for c in self)

    fake_tf = types.SimpleNamespace(
        TextIteratorStreamer=_FakeTextIteratorStreamer,
        StoppingCriteria=_FakeStoppingCriteria,
        StoppingCriteriaList=_FakeStoppingCriteriaList,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(lw, "_torch", lambda: None)

    timeline: list[str] = []
    saw_stopping_criteria = threading.Event()
    first_token_emitted = threading.Event()

    class _FakeIds:
        shape = (1, 4)

    class _FakeTokenizer:
        def apply_chat_template(self, messages: Any, **_kw: Any) -> str:
            return str(messages)

        def __call__(self, _prompt: str, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": _FakeIds()}

    class _FakeHfModel:
        def generate(self, **kwargs: Any) -> None:
            sc = kwargs.get("stopping_criteria")
            assert isinstance(sc, _FakeStoppingCriteriaList)
            saw_stopping_criteria.set()
            streamer: _FakeTextIteratorStreamer = kwargs["streamer"]
            for idx in range(200):
                if sc.is_stopped():
                    break
                streamer.put(f"tok{idx} ")
                first_token_emitted.set()
                time.sleep(0.02)
            # Simulate final CUDA kernel Tail before generate() returns
            time.sleep(0.08)
            timeline.append("generate_exited")

    orig_release = lw._release_entry
    orig_track = lw._track_active_request

    def _spy_release(entry: dict[str, Any] | None) -> None:
        timeline.append("entry_released")
        orig_release(entry)

    def _spy_track(delta: int) -> None:
        orig_track(delta)
        if delta < 0:
            timeline.append("active_decremented")

    monkeypatch.setattr(lw, "_release_entry", _spy_release)
    monkeypatch.setattr(lw, "_track_active_request", _spy_track)

    entry: dict[str, Any] = {
        "backend": "transformers",
        "model": _FakeHfModel(),
        "tokenizer": _FakeTokenizer(),
        "repo_id": "Qwen/Qwen3-8B",
        "_refs": 0,
    }
    with lw._CACHE_LOCK:
        lw._MODEL_CACHE.clear()
        lw._MODEL_CACHE["qwen3-8b-instruct"] = entry

    app = lw.create_app()
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "qwen3-8b-instruct",
                "messages": [{"role": "user", "content": "stream test"}],
                "stream": True,
            },
        ) as resp,
    ):
        assert resp.status_code == 200
        chunks_read = 0
        async for line in resp.aiter_lines():
            if line.startswith("data:"):
                chunks_read += 1
                if chunks_read >= 2:
                    # Disconnect mid-stream while model.generate() is actively running!
                    break

    assert saw_stopping_criteria.is_set()
    # CRITICAL INVARIANT: model.generate() MUST exit BEFORE entry lease & active counter release!
    assert timeline == ["generate_exited", "entry_released", "active_decremented"]
    assert entry["_refs"] == 0
    assert lw._ACTIVE_REQUESTS == 0


# ---------------------------------------------------------------------------
# 5. P1-06: Float32 & 24-bit WAV SNR estimation + finetune prefix & SIGKILL
# ---------------------------------------------------------------------------


def test_p1_06_tts_extract_float32_and_24bit_wav_snr_and_finetune_dedup_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ext = _load_template_mod("cms_audit_extract_p106", "tts_extract.py")
    tw = _load_template_mod("cms_audit_tts_p106", "tts_worker.py")

    # 1) Float32 WAV (format_tag=3), Extensible Float32 (0xFFFE), and 24-bit PCM (sampwidth=3)
    sr = 4000
    n_frames = sr * 2
    vocal_sig = [
        0.5 * math.sin(2.0 * math.pi * 440.0 * (i / sr)) for i in range(n_frames)
    ]
    noise_sig = [
        0.05 * math.cos(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n_frames)
    ]
    mix_sig = [v + n for v, n in zip(vocal_sig, noise_sig, strict=True)]
    stereo_vocals = [(v, v) for v in vocal_sig]

    f32_vocals = tmp_path / "vocals_f32.wav"
    f32_vocals.write_bytes(_make_ieee_float32_wav(stereo_vocals, sample_rate=sr))
    ext_vocals = tmp_path / "vocals_ext_f32.wav"
    ext_vocals.write_bytes(
        _make_ieee_float32_wav(stereo_vocals, sample_rate=sr, extensible=True)
    )
    pcm24_mix = tmp_path / "mix_pcm24.wav"
    pcm24_mix.write_bytes(_make_pcm24_wav(mix_sig, sample_rate=sr))
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"CORRUPT_NOT_RIFF")

    # Force pure-Python fallback by hiding soundfile
    monkeypatch.setitem(sys.modules, "soundfile", None)

    v_arr, v_sr = ext._read_wav_mono(f32_vocals)
    assert v_sr == sr and v_arr.shape == (n_frames,)
    assert all(
        abs(float(v_arr[i]) - vocal_sig[i]) < 1e-5 for i in range(100)
    )

    m_arr, m_sr = ext._read_wav_mono(pcm24_mix)
    assert m_sr == sr and m_arr.shape == (n_frames,)
    assert all(
        abs(float(m_arr[i]) - mix_sig[i]) < 1e-4 for i in range(100)
    )

    snr_f32 = ext._estimate_snr_db_from_files(pcm24_mix, f32_vocals, 0.2, 1.5)
    assert 15.0 <= snr_f32 <= 25.0  # 0.5 vs 0.05 amplitude -> ~20 dB SNR!

    snr_ext = ext._estimate_snr_db_from_files(pcm24_mix, ext_vocals, 0.2, 1.5)
    assert 15.0 <= snr_ext <= 25.0

    # Also verify soundfile.read(..., dtype="float32") is preferred when installed
    sf_calls: list[str] = []

    def _fake_sf_read(
        p: str,
        start: int = 0,
        stop: int = n_frames,
        dtype: str = "float32",
        always_2d: bool = True,
    ) -> tuple[list[list[float]], int]:
        _ = always_2d
        sf_calls.append(f"{Path(p).name}:{dtype}")
        src = vocal_sig[start:stop] if "vocals" in p else mix_sig[start:stop]
        return [[v, v] for v in src], sr

    fake_sf = types.SimpleNamespace(
        info=lambda _p: types.SimpleNamespace(samplerate=sr, frames=n_frames),
        read=_fake_sf_read,
    )
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    snr_via_sf = ext._estimate_snr_db_from_files(pcm24_mix, f32_vocals, 0.2, 1.5)
    assert 15.0 <= snr_via_sf <= 25.0
    assert sf_calls == ["mix_pcm24.wav:float32", "vocals_f32.wav:float32"]

    # Corrupt file must fall back to 12.0 dB instead of crashing job at 72%
    monkeypatch.setitem(sys.modules, "soundfile", None)
    assert ext._estimate_snr_db_from_files(pcm24_mix, corrupt_wav, 0.0, 1.0) == 12.0

    # 2) Duplicate basenames in finetune upload are prefixed 0000_ / 0001_ without overwriting
    ft_root = tmp_path / "ft_jobs"
    monkeypatch.setenv("CMS_VOICE_FINETUNE_DIR", str(ft_root))
    monkeypatch.setenv("CMS_VOICE_LORAS_DIR", str(tmp_path / "loras"))
    monkeypatch.setenv("TTS_CANCEL_GRACE_SEC", "0.15")

    captured_ds_dirs: list[Path] = []

    def _fake_spawn_ft(**kwargs: Any) -> dict[str, Any]:
        captured_ds_dirs.append(Path(kwargs["dataset_dir"]))
        return {"job_id": kwargs["job_id"], "status": "queued"}

    monkeypatch.setattr(tw, "_spawn_finetune_process", _fake_spawn_ft)
    client = TestClient(tw.create_app())

    clip_a = b"RIFF_CLIP_A_PAYLOAD"
    clip_b = b"RIFF_CLIP_B_PAYLOAD"
    r_up = client.post(
        "/v1/audio/finetune",
        data={
            "voice_id": "voc_dup_test",
            "model": "qwen3-tts",
            "dataset_manifest": json.dumps(
                [
                    {"filename": "recording.wav", "text": "First utterance"},
                    {"filename": "recording.wav", "text": "Second utterance"},
                ]
            ),
        },
        files=[
            ("files", ("recording.wav", clip_a, "audio/wav")),
            ("files", ("recording.wav", clip_b, "audio/wav")),
        ],
    )
    assert r_up.status_code == 200, r_up.text
    assert len(captured_ds_dirs) == 1
    ds_dir = captured_ds_dirs[0]
    assert (ds_dir / "0000_recording.wav").read_bytes() == clip_a
    assert (ds_dir / "0001_recording.wav").read_bytes() == clip_b
    saved_manifest = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    assert [row["filename"] for row in saved_manifest] == [
        "0000_recording.wav",
        "0001_recording.wav",
    ]
    assert [row["text"] for row in saved_manifest] == ["First utterance", "Second utterance"]

    # 3) Finetune cancel escalates to SIGKILL when child ignores SIGTERM
    stubborn = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "sys.stdout.write('READY\\n'); sys.stdout.flush()\n"
            "time.sleep(60)\n",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert stubborn.stdout is not None
        assert stubborn.stdout.readline().strip() == b"READY"
        jid = "ft_stubborn01"
        jdir = ft_root / jid
        jdir.mkdir(parents=True, exist_ok=True)
        sf = jdir / "status.json"
        sf.write_text(json.dumps({"job_id": jid, "status": "training"}), encoding="utf-8")
        with tw._FINETUNE_LOCK:
            tw._FINETUNE_PROCS[jid] = (stubborn, sf)
        r_cancel = client.post(f"/v1/audio/finetune/{jid}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "canceled"
        assert stubborn.poll() is not None  # Killed via SIGKILL escalation!
    finally:
        if stubborn.poll() is None:
            stubborn.kill()
            stubborn.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. P1-07: bootstrap_gpu 0600 secrets cache migration & _merge_dir_contents
# ---------------------------------------------------------------------------


def test_p1_07_bootstrap_staged_secrets_0600_cache_and_merge_dir_preserves_newer_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _load_template_mod("cms_audit_boot_p107", "bootstrap_gpu.py")

    # 1) Immediate chmod 0600 + staged migration unlinks /content/cms_runtime_secrets.json
    #    while preserving tokens for later --stage invocations!
    staged_secrets = tmp_path / "cms_runtime_secrets.json"
    cache_file = tmp_path / "secure_cms" / "runtime_env_secrets.json"
    auth_conf = tmp_path / "secure_cms" / "gdrive_auth.conf"
    monkeypatch.setenv("CMS_RUNTIME_SECRETS_CACHE", str(cache_file))
    monkeypatch.setenv("CMS_GDRIVE_AUTH_CONF_PATH", str(auth_conf))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)

    drive_ini = (
        "[gdrive]\ntype = drive\nclient_id = cid\n"
        'client_secret = sec\ntoken = {"refresh_token":"r"}\n'
    )
    staged_secrets.write_text(
        json.dumps(
            {
                "hf_token": "hf_stage_secret_token_123",
                "civitai_token": "civ_stage_secret_456",
                "rclone_gdrive_conf": drive_ini,
            }
        ),
        encoding="utf-8",
    )
    os.chmod(staged_secrets, 0o644)

    # Direct unlink=False without migration immediately enforces 0600
    boot.load_secrets_file(str(staged_secrets), unlink=False, migrate_to_cache=False)
    assert stat.S_IMODE(staged_secrets.stat().st_mode) == 0o600

    # Staged mode (e.g. --stage env) migrates into 0600 cache and unlinks staged_secrets!
    conf1 = boot.load_secrets_file(str(staged_secrets), unlink=False, migrate_to_cache=True)
    assert not staged_secrets.exists()
    assert cache_file.is_file()
    assert stat.S_IMODE(cache_file.stat().st_mode) == 0o600
    assert auth_conf.is_file()
    assert stat.S_IMODE(auth_conf.stat().st_mode) == 0o600
    assert conf1 == drive_ini.strip()

    # Later stage (e.g. --stage llm) runs in a new process with empty env and no secrets_file
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.delenv("hf_token", raising=False)
    monkeypatch.delenv("civitai_token", raising=False)
    conf2 = boot.load_secrets_file(None, unlink=False, migrate_to_cache=True)
    assert os.environ.get("HF_TOKEN") == "hf_stage_secret_token_123"
    assert os.environ.get("CIVITAI_TOKEN") == "civ_stage_secret_456"
    assert conf2 == drive_ini.strip()

    # 2) _merge_dir_contents preserves newer local files instead of unlinking them
    local_ws = tmp_path / "local_workspace"
    drive_ws = tmp_path / "drive_workspace"
    local_ws.mkdir()
    drive_ws.mkdir()

    # File A: local is newer than Drive -> local work MUST win
    drive_a = drive_ws / "workflow_draft.json"
    local_a = local_ws / "workflow_draft.json"
    drive_a.write_text('{"version": 1}', encoding="utf-8")
    local_a.write_text('{"version": 2, "local_edits": true}', encoding="utf-8")
    os.utime(drive_a, (1_700_000_100, 1_700_000_100))
    os.utime(local_a, (1_700_000_500, 1_700_000_500))

    # File B: Drive is newer than local -> Drive copy MUST be kept
    drive_b = drive_ws / "cloud_notes.txt"
    local_b = local_ws / "cloud_notes.txt"
    drive_b.write_text("newer on drive", encoding="utf-8")
    local_b.write_text("stale local", encoding="utf-8")
    os.utime(local_b, (1_700_000_100, 1_700_000_100))
    os.utime(drive_b, (1_700_000_600, 1_700_000_600))

    boot._merge_dir_contents(local_ws, drive_ws)
    assert json.loads(drive_a.read_text(encoding="utf-8")) == {"version": 2, "local_edits": True}
    assert drive_b.read_text(encoding="utf-8") == "newer on drive"


# ---------------------------------------------------------------------------
# 7. P1-08 (bridge): NAT64 SSRF, AI_ADDRCONFIG + IPv6 fallback, redirect auth
#    stripping on HTTPS->HTTP downgrade, and /cms_internal/models/download 507
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_08_bridge_nat64_ssrf_ipv6_fallback_redirect_auth_strip_and_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = _load_template_mod("cms_audit_bridge_p108", "cms_studio_bridge.py")

    # 1) NAT64, multicast, and IPv4-mapped metadata addresses are blocked
    for blocked_ip in (
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::a9fe:a9fe",
        "::ffff:169.254.169.254",
        "ff02::1",
        "224.0.0.1",
    ):
        family = socket.AF_INET6 if ":" in blocked_ip else socket.AF_INET
        monkeypatch.setattr(
            bridge.socket,
            "getaddrinfo",
            lambda _h, p, _f=family, _ip=blocked_ip, **_kw: [
                (_f, socket.SOCK_STREAM, 6, "", (_ip, p))
            ],
        )
        with pytest.raises(ValueError, match="Blocked non-public address"):
            bridge.validate_and_resolve_public_url("https://cdn.example.org/model.safetensors")

    # 2) AI_ADDRCONFIG is passed to getaddrinfo, and ENETUNREACH on first AAAA falls back to IPv4
    seen_flags: list[int] = []

    def _dual_stack_dns(_host: str, port: int, **kwargs: Any) -> list[Any]:
        seen_flags.append(int(kwargs.get("flags", 0)))
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700::6810:85e5", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
        ]

    dial_attempts: list[tuple[str, int]] = []

    def _ipv4_only_connect(addr: tuple[str, int], *_args: Any) -> Any:
        dial_attempts.append(addr)
        if ":" in addr[0]:
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        return types.SimpleNamespace( peer=addr )

    monkeypatch.setattr(bridge.socket, "getaddrinfo", _dual_stack_dns)
    monkeypatch.setattr(bridge.socket, "create_connection", _ipv4_only_connect)

    _, host, port, candidates = bridge.validate_and_resolve_public_url_candidates(
        "https://huggingface.co/org/repo/resolve/main/m.safetensors"
    )
    assert seen_flags == [int(getattr(socket, "AI_ADDRCONFIG", 0))]
    assert candidates == ("2606:4700::6810:85e5", "93.184.216.34")

    fake_ssl_ctx = types.SimpleNamespace(
        wrap_socket=lambda sock, server_hostname=None: (sock, server_hostname)
    )
    conn = bridge._PinnedHTTPSConnection(
        host, port=port, pinned_ip=candidates, original_host=host, context=fake_ssl_ctx
    )
    conn.connect()
    assert dial_attempts == [("2606:4700::6810:85e5", 443), ("93.184.216.34", 443)]

    # 3) PinnedRedirectHandler strips Authorization on HTTPS->HTTP same-host downgrade & port change
    handler = bridge.PinnedRedirectHandler()

    def _make_authed_req(url: str) -> ureq.Request:
        r = ureq.Request(url)
        r.add_header("Authorization", "Bearer hf_top_secret_token")
        return r

    # Same-host HTTPS -> HTTP downgrade MUST strip Authorization!
    downgraded = handler.redirect_request(
        _make_authed_req("https://huggingface.co/file"),
        io.BytesIO(),
        302,
        "Found",
        {},
        "http://huggingface.co/file",
    )
    assert downgraded is not None
    assert not downgraded.has_header("Authorization")
    assert all(k.lower() != "authorization" for k in downgraded.headers)
    assert all(k.lower() != "authorization" for k in downgraded.unredirected_hdrs)

    # Same-host port change MUST strip Authorization!
    port_changed = handler.redirect_request(
        _make_authed_req("https://huggingface.co/file"),
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://huggingface.co:8443/file",
    )
    assert port_changed is not None
    assert all(k.lower() != "authorization" for k in port_changed.headers)

    # Same-origin HTTPS -> HTTPS redirect preserves Authorization
    same_origin = handler.redirect_request(
        _make_authed_req("https://huggingface.co/a"),
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://huggingface.co/b",
    )
    assert same_origin is not None
    assert same_origin.get_header("Authorization") == "Bearer hf_top_secret_token"

    # 4) /cms_internal/models/download checks shutil.disk_usage and fails 507 when space is low
    monkeypatch.setattr(bridge, "_comfy_root", lambda: tmp_path / "ComfyUI")
    monkeypatch.setattr(
        bridge.shutil,
        "disk_usage",
        lambda _p: os.stat_result((0, 0, 0, 0, 0, 0, 0, 0, 0, 0))  # fallback unused
        if False
        else types.SimpleNamespace(total=100 * 1024**3, used=999 * 1024**2, free=64 * 1024 * 1024),
    )

    registered_routes: dict[tuple[str, str], Any] = {}

    class _FakeRouteTable:
        def get(self, path: str) -> Any:
            def _dec(fn: Any) -> Any:
                registered_routes[("GET", path)] = fn
                return fn

            return _dec

        def post(self, path: str) -> Any:
            def _dec(fn: Any) -> Any:
                registered_routes[("POST", path)] = fn
                return fn

            return _dec

    fake_web = types.SimpleNamespace(
        json_response=lambda data, status=200: types.SimpleNamespace(status=status, data=data)
    )
    fake_server_mod = types.SimpleNamespace(
        PromptServer=types.SimpleNamespace(
            instance=types.SimpleNamespace(routes=_FakeRouteTable(), prompt_queue=None),
            add_routes=lambda self: None,
        )
    )
    monkeypatch.setitem(sys.modules, "aiohttp", types.SimpleNamespace(web=fake_web))
    monkeypatch.setitem(sys.modules, "server", fake_server_mod)
    bridge._ROUTES_REGISTERED = False
    bridge._register_routes()

    dl_handler = registered_routes[("POST", "/cms_internal/models/download")]

    class _FakeReq:
        async def json(self) -> dict[str, Any]:
            return {
                "target_subdir": "checkpoints",
                "filename": "big.safetensors",
                "repo_id": "Org/Repo",
            }

    resp = await dl_handler(_FakeReq())
    assert resp.status == 507
    assert "Insufficient local SSD space" in resp.data["error"]
