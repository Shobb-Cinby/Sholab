"""FFmpeg media processor protocol, hardened subprocess implementation, and mock processor."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from app.adapters.mock_inference import generate_mock_mp4, generate_mock_wav
from app.assets.store import resolve_contained_path
from app.errors import AppError

MAX_FFMPEG_STDERR_BYTES = 8192
MuxMode = Literal["shortest", "pad", "loop"]
AudioMixMode = Literal["replace", "mix_bgm"]
SubprocessExecFn = Callable[..., Awaitable[asyncio.subprocess.Process]]
WhichFn = Callable[[str], str | None]


@runtime_checkable
class MediaProcessor(Protocol):
    def is_available(self) -> bool: ...
    async def mux_av(
        self, video_path: Path, audio_path: Path, out_path: Path,
        *, mux_mode: MuxMode = "shortest", audio_mix_mode: AudioMixMode = "replace",
        bgm_volume: float = 0.25, cancel_event: asyncio.Event | None = None,
    ) -> Path: ...
    async def concat_audio(
        self, clip_paths: list[Path], out_path: Path,
        *, pause_ms: int = 250, normalize: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> Path: ...


def _unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def _unavail() -> AppError:
    msg = "服务端未安装 ffmpeg，无法执行音画合成"
    return AppError(503, "ffmpeg_unavailable", msg, error_type="service_unavailable_error")


def _err502(msg: str) -> AppError:
    return AppError(502, "ffmpeg_failed", msg, error_type="server_error")


def _validate_path(path: Path, root_dir: Path, *, label: str, must_exist: bool) -> Path:
    raw = str(path)
    if not raw or raw.startswith("-") or path.name.startswith("-"):
        raise AppError(400, "invalid_media_path", f"Unsafe {label} path (leading dash forbidden)")
    root, parent = root_dir.resolve(), path.parent
    if path.is_symlink():
        raise AppError(403, "symlink_forbidden", f"Symlink {label}", error_type="permission_error")
    cur = parent
    while True:
        if (cur_res := cur.resolve()) == root:
            break
        if cur.is_symlink():
            raise AppError(
                403, "symlink_forbidden", f"Symlink {label}", error_type="permission_error"
            )
        if not cur_res.is_relative_to(root) or cur.parent == cur:
            raise AppError(400, "path_traversal_detected", f"{label} escapes workspace")
        cur = cur.parent
    safe = resolve_contained_path(parent, path.name)
    if not safe.is_relative_to(root):
        raise AppError(400, "path_traversal_detected", f"{label} escapes workspace")
    if must_exist and not safe.is_file():
        raise AppError(404, "media_file_missing", f"{label} missing", error_type="not_found_error")
    return safe


_MAX_CONCAT_CLIPS = 100


async def _video_has_audio_stream(video_path: Path, which_fn: WhichFn) -> bool:
    """Return True if video_path contains an audio stream (fail-open True if ffprobe absent)."""
    ffprobe = which_fn("ffprobe")
    if not ffprobe:
        return True
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video_path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        return proc.returncode == 0 and b"audio" in out
    except Exception:
        return True
    finally:
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(BaseException):
                await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=5.0))


def _mux_paths(root: Path, v: Path, a: Path, o: Path) -> tuple[Path, Path, Path]:
    return (
        _validate_path(v, root, label="video_path", must_exist=True),
        _validate_path(a, root, label="audio_path", must_exist=True),
        _validate_path(o, root, label="out_path", must_exist=False),
    )


async def _read_bounded(stream: asyncio.StreamReader | None, *, max_bytes: int) -> bytes:
    if stream is None:
        return b""
    buf = bytearray()
    while chunk := await stream.read(4096):
        if (rem := max_bytes - len(buf)) > 0:
            buf.extend(chunk[:rem])
    return bytes(buf)


class FfmpegMediaProcessor:
    """Hardened FFmpeg AV muxing processor with instance-scoped concurrency semaphore."""

    def __init__(
        self, allowed_root: Path, *, ffmpeg_bin: str = "ffmpeg", max_concurrency: int = 1,
        timeout_sec: float = 120.0, which_fn: WhichFn | None = None,
        subprocess_exec_fn: SubprocessExecFn | None = None,
    ) -> None:
        self._allowed_root, self._ffmpeg_bin = allowed_root, ffmpeg_bin
        self._timeout_sec = max(0.05, float(timeout_sec))
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._which_fn: WhichFn = which_fn or shutil.which
        self._exec_fn: SubprocessExecFn = subprocess_exec_fn or asyncio.create_subprocess_exec

    def is_available(self) -> bool:
        return self._which_fn(self._ffmpeg_bin) is not None

    async def mux_av(
        self, video_path: Path, audio_path: Path, out_path: Path,
        *, mux_mode: MuxMode = "shortest", audio_mix_mode: AudioMixMode = "replace",
        bgm_volume: float = 0.25, cancel_event: asyncio.Event | None = None,
    ) -> Path:
        if (rbin := self._which_fn(self._ffmpeg_bin)) is None:
            raise _unavail()
        sv, sa, so = _mux_paths(self._allowed_root, video_path, audio_path, out_path)
        await asyncio.to_thread(so.parent.mkdir, parents=True, exist_ok=True)
        eff_mix: AudioMixMode = audio_mix_mode
        if (
            eff_mix == "mix_bgm"
            and self._exec_fn is asyncio.create_subprocess_exec
            and not await _video_has_audio_stream(sv, self._which_fn)
        ):
            eff_mix = "replace"
        video_in_args = (
            ["-stream_loop", "-1", "-i", str(sv)] if mux_mode == "loop" else ["-i", str(sv)]
        )
        end_args = ["-shortest"] if mux_mode in ("shortest", "loop") else []
        if eff_mix == "mix_bgm":
            vol = max(0.05, min(1.5, float(bgm_volume)))
            flt = (
                f"[0:a]volume={vol:.2f}[bg];[1:a]volume=1.0[vo];"
                "[bg][vo]amix=inputs=2:duration=longest:dropout_transition=2[aout]"
            )
            argv = [
                rbin, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist",
                "file", "-threads", "2", "-y", *video_in_args, "-i", str(sa),
                "-filter_complex", flt, "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart",
                *end_args, str(so),
            ]
        else:
            pad_args = ["-af", "apad"] if mux_mode == "pad" else []
            argv = [
                rbin, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist",
                "file", "-threads", "2", "-y", *video_in_args, "-i", str(sa), "-map", "0:v:0",
                "-map", "1:a:0", *pad_args, "-c:v", "copy", "-c:a", "aac",
                "-movflags", "+faststart", *end_args, str(so),
            ]
        return await self._run_ffmpeg(argv, so, label="音画合成", cancel_event=cancel_event)

    async def concat_audio(
        self, clip_paths: list[Path], out_path: Path,
        *, pause_ms: int = 250, normalize: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> Path:
        if (rbin := self._which_fn(self._ffmpeg_bin)) is None:
            raise _unavail()
        if not clip_paths:
            raise AppError(400, "invalid_media_input", "Audio clip list must not be empty")
        if len(clip_paths) > _MAX_CONCAT_CLIPS:
            raise AppError(
                400,
                "invalid_media_input",
                f"Too many audio clips to concatenate (max {_MAX_CONCAT_CLIPS})",
            )
        safe_clips = [
            _validate_path(p, self._allowed_root, label=f"clip_{i}", must_exist=True)
            for i, p in enumerate(clip_paths)
        ]
        so = _validate_path(out_path, self._allowed_root, label="out_path", must_exist=False)
        await asyncio.to_thread(so.parent.mkdir, parents=True, exist_ok=True)
        argv: list[str] = [
            rbin, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
            "-threads", "2", "-y",
        ]
        for sc in safe_clips:
            argv.extend(["-i", str(sc)])
        gap_sec = max(0.0, min(5.0, float(pause_ms) / 1000.0))
        flt_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx in range(len(safe_clips)):
            has_gap = gap_sec > 0 and idx < len(safe_clips) - 1
            pad = f",apad=pad_dur={gap_sec:.3f}" if has_gap else ""
            flt_parts.append(
                f"[{idx}:a]aresample=24000,aformat=channel_layouts=mono{pad}[a{idx}]"
            )
            concat_inputs.append(f"[a{idx}]")
        norm_clause = ",loudnorm=I=-16:TP=-1.5:LRA=11" if normalize else ""
        flt_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(safe_clips)}:v=0:a=1{norm_clause}[aout]"
        )
        is_mp3 = so.suffix.lower() == ".mp3"
        codec_args = ["-c:a", "libmp3lame", "-q:a", "2"] if is_mp3 else ["-c:a", "pcm_s16le"]
        argv.extend([
            "-filter_complex", ";".join(flt_parts), "-map", "[aout]", *codec_args, str(so)
        ])
        return await self._run_ffmpeg(argv, so, label="多轨音频拼接", cancel_event=cancel_event)

    async def _run_ffmpeg(
        self, argv: list[str], so: Path, *, label: str, cancel_event: asyncio.Event | None
    ) -> Path:
        async with self._semaphore:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError(f"FFmpeg {label} canceled before start")
            try:
                proc = await self._exec_fn(
                    *argv, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                raise _unavail() from exc
            except OSError as exc:
                raise _err502(f"Failed to launch ffmpeg: {exc}") from exc
            out_t = asyncio.create_task(_read_bounded(proc.stdout, max_bytes=1024))
            err_t = asyncio.create_task(
                _read_bounded(proc.stderr, max_bytes=MAX_FFMPEG_STDERR_BYTES)
            )
            wait_t = asyncio.create_task(proc.wait())
            can_t = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
            try:
                waitables: set[asyncio.Task[Any]] = {wait_t}
                if can_t is not None:
                    waitables.add(can_t)
                done, _ = await asyncio.wait(
                    waitables, timeout=self._timeout_sec, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    await self._terminate(proc)
                    await asyncio.to_thread(_unlink, so)
                    msg = f"FFmpeg {label}超时 ({self._timeout_sec}s)"
                    raise AppError(504, "ffmpeg_timeout", msg, error_type="server_error")
                if can_t is not None and can_t in done and wait_t not in done:
                    await self._terminate(proc)
                    await asyncio.to_thread(_unlink, so)
                    raise asyncio.CancelledError(f"FFmpeg {label} canceled")
                rc, err_b = await wait_t, await err_t
                await out_t
            except BaseException:
                if proc.returncode is None:
                    await self._terminate(proc)
                await asyncio.to_thread(_unlink, so)
                raise
            finally:
                for t in (can_t, out_t, err_t, wait_t):
                    if t is not None and not t.done():
                        t.cancel()
                        with contextlib.suppress(BaseException):
                            await t
            if rc != 0:
                await asyncio.to_thread(_unlink, so)
                err = err_b.decode("utf-8", errors="replace").strip() or "unknown error"
                raise _err502(f"FFmpeg {label}失败 (exit={rc}): {err}")
            exists_nonempty = await asyncio.to_thread(
                lambda: so.is_file() and so.stat().st_size > 0
            )
            if not exists_nonempty:
                await asyncio.to_thread(_unlink, so)
                raise _err502(f"FFmpeg 未生成有效的{label}输出文件")
            return so

    @staticmethod
    async def _terminate(proc: asyncio.subprocess.Process) -> None:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(proc.wait(), timeout=5.0)


class MockMediaProcessor:
    """Deterministic zero-dependency mock media processor for tests and mock driver mode."""

    def __init__(
        self, *, allowed_root: Path | None = None, available: bool = True, delay_sec: float = 0.0,
        fault: Exception | None = None,
        on_mux_hook: Callable[[Path, Path, Path], Awaitable[None]] | None = None,
    ) -> None:
        self._allowed_root, self._available = allowed_root, available
        self._delay_sec = max(0.0, float(delay_sec))
        self._fault, self._on_mux_hook = fault, on_mux_hook
        self.mux_calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return self._available

    async def mux_av(
        self, video_path: Path, audio_path: Path, out_path: Path,
        *, mux_mode: MuxMode = "shortest", audio_mix_mode: AudioMixMode = "replace",
        bgm_volume: float = 0.25, cancel_event: asyncio.Event | None = None,
    ) -> Path:
        if not self._available:
            raise _unavail()
        if self._allowed_root is not None:
            _mux_paths(self._allowed_root, video_path, audio_path, out_path)
        await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock AV mux canceled")
        if self._delay_sec > 0:
            elapsed, step = 0.0, min(0.02, self._delay_sec)
            while elapsed < self._delay_sec:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Mock AV mux canceled")
                await asyncio.sleep(min(step, self._delay_sec - elapsed))
                elapsed += step
        if self._on_mux_hook is not None:
            await self._on_mux_hook(video_path, audio_path, out_path)
        if self._fault is not None:
            raise self._fault
        self.mux_calls.append({
            "video_path": str(video_path), "audio_path": str(audio_path),
            "out_path": str(out_path), "mux_mode": mux_mode,
            "audio_mix_mode": audio_mix_mode, "bgm_volume": bgm_volume,
        })
        mp4 = generate_mock_mp4(prompt=f"mux:{video_path.name}:{audio_path.name}:{mux_mode}")
        await asyncio.to_thread(out_path.write_bytes, mp4)
        return out_path

    async def concat_audio(
        self, clip_paths: list[Path], out_path: Path,
        *, pause_ms: int = 250, normalize: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> Path:
        if not self._available:
            raise _unavail()
        if not clip_paths:
            raise AppError(400, "invalid_media_input", "Audio clip list must not be empty")
        if len(clip_paths) > _MAX_CONCAT_CLIPS:
            raise AppError(
                400,
                "invalid_media_input",
                f"Too many audio clips to concatenate (max {_MAX_CONCAT_CLIPS})",
            )
        if self._allowed_root is not None:
            for i, p in enumerate(clip_paths):
                _validate_path(p, self._allowed_root, label=f"clip_{i}", must_exist=True)
            _validate_path(out_path, self._allowed_root, label="out_path", must_exist=False)
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Mock audio concat canceled")
        await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
        seed = "|".join(p.name for p in clip_paths) + f":{pause_ms}:{int(normalize)}"
        wav = generate_mock_wav(text=seed, duration_ms=max(200, len(clip_paths) * 150))
        await asyncio.to_thread(out_path.write_bytes, wav)
        return out_path
