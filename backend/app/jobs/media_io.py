"""Shared media file storage kernel: streaming 64 KiB I/O, sniffing, SHA-256, Range 206."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import struct
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal

from fastapi import UploadFile
from fastapi.responses import FileResponse

from app.errors import AppError
from app.schemas import AssetKind

UPLOAD_CHUNK_BYTES = 64 * 1024
SNIFF_HEADER_BYTES = 64
SLUG_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")

_MP4_BRANDS: frozenset[bytes] = frozenset(
    {b"isom", b"iso2", b"mp41", b"mp42", b"avc1", b"M4V ", b"qt  ", b"dash", b"msnv"}
)
_MIME_TO_EXT: dict[str, str] = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/webp": ".webp",
    "image/gif": ".gif", "video/mp4": ".mp4", "video/webm": ".webm", "audio/wav": ".wav",
    "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
    "audio/ogg": ".ogg", "audio/flac": ".flac", "audio/mp4": ".mp4",
}
_ALLOWED_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".webp", ".mp4", ".webm", ".gif", ".wav", ".mp3", ".ogg", ".flac", ".bin"}
)


def format_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def validate_slug_id(value: str, field_name: str = "artifact_id") -> str:
    if not SLUG_PATTERN.fullmatch(value):
        raise AppError(400, "invalid_identifier", f"Invalid {field_name}", param=field_name)
    return value


def safe_unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def resolve_contained_path(
    root_dir: Path, storage_path: str, *, reject_dot_prefix: bool = False, label: str = "artifact"
) -> Path:
    if (
        not storage_path or "/" in storage_path or "\\" in storage_path or ".." in storage_path
        or (reject_dot_prefix and storage_path.startswith(".")) or Path(storage_path).is_absolute()
    ):
        raise AppError(400, "path_traversal_detected", f"Invalid {label} storage path")
    root_resolved, candidate = root_dir.resolve(), root_dir / storage_path
    if candidate.is_symlink():
        raise AppError(
            403, "symlink_forbidden", f"Symlink {label}s are forbidden",
            error_type="permission_error",
        )
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise AppError(400, "path_traversal_detected", f"{label.capitalize()} path escapes root")
    return resolved


def sniff_image_mime(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def sniff_audio_mime(data: bytes) -> str | None:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "audio/mp4"
    return None


def sniff_studio_media(header: bytes) -> tuple[AssetKind, str, str]:
    """Strictly sniff one of the 7 supported studio media formats from magic bytes."""
    if not header:
        raise AppError(
            400, "unsupported_media_type", "Uploaded file is empty or unsupported format"
        )
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("image", "image/png", ".png")
    if header.startswith(b"\xff\xd8\xff"):
        return ("image", "image/jpeg", ".jpg")
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ("image", "image/webp", ".webp")
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return ("audio", "audio/wav", ".wav")
    if header.startswith(b"ID3") or (
        len(header) >= 3 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
        and (header[1] & 0x18) != 0x08 and (header[1] & 0x06) != 0x00
        and (header[2] & 0xF0) != 0xF0
    ):
        return ("audio", "audio/mpeg", ".mp3")
    if len(header) >= 12 and header[4:8] == b"ftyp" and header[8:12] in _MP4_BRANDS:
        return ("video", "video/mp4", ".mp4")
    if header.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in header[:64].lower():
        return ("video", "video/webm", ".webm")
    raise AppError(
        400, "unsupported_media_type",
        "Unsupported media format; allowed formats are PNG, JPEG, WebP, WAV, MP3, MP4, WebM",
    )


def sniff_png_dimensions(header: bytes) -> tuple[int | None, int | None]:
    if len(header) >= 24 and header.startswith(b"\x89PNG\r\n\x1a\n") and header[12:16] == b"IHDR":
        w, h = struct.unpack(">II", header[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    return None, None


def choose_extension(mime_type: str, filename: str) -> str:
    norm = mime_type.split(";", 1)[0].strip().lower()
    if norm in _MIME_TO_EXT:
        return _MIME_TO_EXT[norm]
    suffix = Path(filename).suffix.lower()
    return ".jpg" if suffix == ".jpeg" else (suffix if suffix in _ALLOWED_EXTS else ".bin")


def _open_wb(path: Path) -> BinaryIO:
    return path.open("wb")


def _write_chunk(fh: BinaryIO, data: bytes) -> None:
    fh.write(data)


def _close_fh(fh: BinaryIO) -> None:
    fh.flush()
    fh.close()


async def read_validated_upload(
    upload: UploadFile, *, max_bytes: int, allowed_kind: Literal["image", "audio"],
    chunk_size: int = UPLOAD_CHUNK_BYTES,
) -> tuple[bytes, str]:
    buf = bytearray()
    while chunk := await upload.read(chunk_size):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise AppError(
                413, "payload_too_large", f"Upload exceeds maximum allowed size of {max_bytes}"
            )
    if not buf:
        raise AppError(400, "empty_upload", "Uploaded file is empty")
    raw = bytes(buf)
    mime = sniff_image_mime(raw) if allowed_kind == "image" else sniff_audio_mime(raw)
    if mime is None:
        raise AppError(
            400, "unsupported_media_type", f"Uploaded file is not a valid {allowed_kind} format"
        )
    return raw, mime


async def stream_upload_to_tempfile(
    upload: UploadFile, root_dir: Path, *, max_bytes: int, chunk_size: int = UPLOAD_CHUNK_BYTES
) -> tuple[Path, int, str, bytes]:
    await asyncio.to_thread(root_dir.mkdir, parents=True, exist_ok=True)
    tmp_path = root_dir / f".tmp_{uuid.uuid4().hex}"
    fh = await asyncio.to_thread(_open_wb, tmp_path)
    hasher, header, size_bytes, closed = hashlib.sha256(), bytearray(), 0, False
    try:
        while chunk := await upload.read(chunk_size):
            size_bytes += len(chunk)
            if size_bytes > max_bytes:
                raise AppError(
                    413, "payload_too_large", f"Upload exceeds maximum allowed size of {max_bytes}"
                )
            if len(header) < SNIFF_HEADER_BYTES:
                header.extend(chunk[: SNIFF_HEADER_BYTES - len(header)])
            hasher.update(chunk)
            await asyncio.to_thread(_write_chunk, fh, chunk)
        await asyncio.to_thread(_close_fh, fh)
        closed = True
        return tmp_path, size_bytes, hasher.hexdigest(), bytes(header)
    except BaseException:
        if not closed:
            with contextlib.suppress(OSError):
                _close_fh(fh)
        safe_unlink(tmp_path)
        raise


def write_bytes_to_tempfile(
    root_dir: Path, data: bytes, *, prefix: str = ".tmp_"
) -> tuple[Path, str, bytes]:
    root_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = root_dir / f"{prefix}{uuid.uuid4().hex}"
    try:
        tmp_path.write_bytes(data)
    except BaseException:
        safe_unlink(tmp_path)
        raise
    return tmp_path, hashlib.sha256(data).hexdigest(), data[:SNIFF_HEADER_BYTES]


def copy_file_streaming(src: Path, dst: Path) -> tuple[int, str, bytes]:
    hasher, header, total = hashlib.sha256(), bytearray(), 0
    with src.open("rb") as rfh, dst.open("wb") as wfh:
        while chunk := rfh.read(UPLOAD_CHUNK_BYTES):
            total += len(chunk)
            if len(header) < SNIFF_HEADER_BYTES:
                header.extend(chunk[: SNIFF_HEADER_BYTES - len(header)])
            hasher.update(chunk)
            wfh.write(chunk)
    return total, hasher.hexdigest(), bytes(header)


def scan_file_streaming(path: Path) -> tuple[int, str, bytes]:
    hasher, header, total = hashlib.sha256(), bytearray(), 0
    with path.open("rb") as rfh:
        while chunk := rfh.read(UPLOAD_CHUNK_BYTES):
            total += len(chunk)
            if len(header) < SNIFF_HEADER_BYTES:
                header.extend(chunk[: SNIFF_HEADER_BYTES - len(header)])
            hasher.update(chunk)
    return total, hasher.hexdigest(), bytes(header)


def stage_file_move(src_path: Path, tmp_path: Path) -> tuple[int, str, bytes, bool]:
    try:
        os.replace(src_path, tmp_path)
        return *scan_file_streaming(tmp_path), False
    except OSError:
        return *copy_file_streaming(src_path, tmp_path), True


async def commit_staged_file[T](
    tmp_path: Path, target: Path, db_commit: Callable[[], Awaitable[T]]
) -> T:
    """Atomically move tmp_path -> target and run db_commit; preserve any pre-existing target."""
    backup_path: Path | None = None

    def _stage_replace() -> Path | None:
        bak: Path | None = None
        if target.exists():
            bak = target.parent / f".bak_{uuid.uuid4().hex}"
            target.replace(bak)
        tmp_path.replace(target)
        return bak

    def _restore_backup(bak: Path | None) -> None:
        if bak is not None and bak.exists():
            with contextlib.suppress(OSError):
                bak.replace(target)
        else:
            safe_unlink(target)

    try:
        backup_path = await asyncio.to_thread(_stage_replace)
    except BaseException:
        safe_unlink(tmp_path)
        if backup_path is not None:
            _restore_backup(backup_path)
        raise
    try:
        result = await db_commit()
    except BaseException:
        _restore_backup(backup_path)
        raise
    if backup_path is not None:
        safe_unlink(backup_path)
    return result


def build_media_file_response(path: Path, *, media_type: str, filename: str) -> FileResponse:
    return FileResponse(
        path, media_type=media_type, filename=filename,
        headers={"X-Content-Type-Options": "nosniff", "Accept-Ranges": "bytes"},
    )
