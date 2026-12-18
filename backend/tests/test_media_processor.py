"""Unit tests for FfmpegMediaProcessor and MockMediaProcessor (Slice W3)."""

import asyncio
from pathlib import Path

import pytest

from app.adapters import mock_inference as mi
from app.errors import AppError
from app.workflows import ffmpeg_ops as ff
from tests import conftest as ct


@pytest.fixture
def env(isolated_data_dir: Path):
    d = isolated_data_dir
    v, a = d / "studio_assets/ast_vid_001.mp4", d / "studio_assets/ast_aud_001.wav"
    out = d / ".tmp/wf_test/out_mux_001.mp4"
    for p in (v, out):
        p.parent.mkdir(parents=True, exist_ok=True)
    v.write_bytes(mi.generate_mock_mp4("video-seed"))
    a.write_bytes(mi.generate_mock_wav("audio-seed"))
    class _FakeProcess:
        def __init__(self, rc=0, err=b"", delay=0.0, out_p=None):
            self.returncode, self._a, self.killed = None, (rc, err, delay, out_p), False
            self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
            self._done, self._task = asyncio.Event(), asyncio.create_task(self._run())
        async def _run(self):
            rc, err, delay, out_p = self._a
            await asyncio.sleep(delay)
            err and self.stderr.feed_data(err)
            out_p and out_p[0].write_bytes(out_p[1])
            self.returncode = rc if self.returncode is None else self.returncode
            self.stdout.feed_eof(), self.stderr.feed_eof(), self._done.set()
        def kill(self):
            self.killed, self.returncode = True, -9
            self.stdout.feed_eof(), self.stderr.feed_eof(), self._done.set(), self._task.cancel()
        async def wait(self):
            await self._done.wait()
            return int(self.returncode or 0)
    def mk(fn=None, t=5.0):
        w = lambda n: f"/usr/bin/{n}"  # noqa: E731
        return ff.FfmpegMediaProcessor(d, timeout_sec=t, which_fn=w, subprocess_exec_fn=fn)
    async def fail(exc_t, st=None, code=None, **kw):
        procs, p, dst, ev = [], kw.pop("p", None), kw.pop("dst", out), kw.pop("ev", None)
        async def _exec(*args, **_):
            await asyncio.to_thread(Path(str(args[-1])).write_bytes, b"partial")
            procs.append(_FakeProcess(**{k: kw[k] for k in ("rc", "err", "delay") if k in kw}))
            return procs[-1]
        with pytest.raises(exc_t) as exc:
            await (p or mk(_exec, kw.get("t", 5.0))).mux_av(v, a, dst, cancel_event=ev)
        assert p is not None or not out.exists()
        assert st is None or (exc.value.status_code, exc.value.code) == (st, code)
        return exc.value, (procs[0] if procs else None)
    return d, v, a, out, mk, fail, _FakeProcess

async def test_ffmpeg_argv_hardening_and_success(env):
    _, v, a, out, mk, _, fake_cls = env
    cap = []
    async def fake_exec(*args, **kw):
        cap.append((args, kw))
        return fake_cls(out_p=(Path(str(args[-1])), mi.generate_mock_mp4("muxed-ok")))
    proc = mk(fake_exec)
    assert isinstance(proc, ff.MediaProcessor) and proc.is_available()
    assert await proc.mux_av(v, a, out, mux_mode="shortest") == out.resolve()
    assert out.is_file() and out.read_bytes()[4:8] == b"ftyp"
    argv, kw = cap[0]
    assert kw["stdin"] == asyncio.subprocess.DEVNULL and "shell" not in kw
    assert argv[:5] == ("/usr/bin/ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error")
    assert argv[5:10] == ("-protocol_whitelist", "file", "-threads", "2", "-y")
    assert {"-shortest", "-movflags", "+faststart", str(v.resolve()), str(a.resolve())} <= set(argv)
    assert str(out.resolve()) == argv[-1]
    await proc.mux_av(v, a, out.parent / "out_mux_002.mp4", mux_mode="pad")
    assert "-shortest" not in cap[1][0]

async def test_ffmpeg_missing_binary_returns_503(env):
    proc = ff.FfmpegMediaProcessor(env[0], ffmpeg_bin="nonexistent-ffmpeg", which_fn=lambda _: None)
    assert not proc.is_available()
    await env[5](AppError, 503, "ffmpeg_unavailable", p=proc)
async def test_ffmpeg_timeout_kills_process_and_cleans_partial_output(env):
    assert (await env[5](AppError, 504, "ffmpeg_timeout", delay=5.0, t=0.08))[1].killed
async def test_ffmpeg_nonzero_exit_bounds_stderr_and_cleans_output(env):
    n = ff.MAX_FFMPEG_STDERR_BYTES
    e, _ = await env[5](AppError, 502, "ffmpeg_failed", rc=1, err=b"ERR:" + b"X" * (n * 3))
    assert len(e.message.encode()) <= n + 256
async def test_ffmpeg_cancel_kills_process_and_cleans_output(env):
    ev = asyncio.Event()
    asyncio.create_task(asyncio.sleep(0.04)).add_done_callback(lambda _: ev.set())
    assert (await env[5](asyncio.CancelledError, delay=5.0, ev=ev))[1].killed
async def test_ffmpeg_rejects_traversal_and_leading_dash_paths(env):
    d, _, _, out, mk, fail, _ = env
    p = mk()
    await fail(AppError, 400, "invalid_media_path", p=p, dst=out.parent / "-evil.mp4")
    await fail(AppError, 400, "path_traversal_detected", p=p, dst=d.parent / "escape_outside.mp4")
async def test_mock_media_processor_behavior(env):
    d, v, a, out, _, fail, _ = env
    m = ff.MockMediaProcessor(allowed_root=d)
    assert m.is_available() and await m.mux_av(v, a, out) == out
    assert out.is_file() and out.read_bytes()[4:8] == b"ftyp" and len(m.mux_calls) == 1
    u = ff.MockMediaProcessor(allowed_root=d, available=False)
    assert not u.is_available() and await fail(AppError, 503, "ffmpeg_unavailable", p=u)
def test_w3_media_processor_lf_line_endings():
    b = ct.REPO_ROOT / "backend"
    ct.assert_lf_line_endings([b / "app/workflows/ffmpeg_ops.py", b / "tests/test_media_processor.py"])  # noqa: E501
