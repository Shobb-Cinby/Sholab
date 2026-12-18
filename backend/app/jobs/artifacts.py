"""Artifact storage backed by shared media_io kernel with TTL and FIFO size pruning."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite

from app.db.database import Database
from app.errors import AppError
from app.jobs.media_io import (
    SLUG_PATTERN,
    choose_extension,
    commit_staged_file,
    format_utc_iso,
    read_validated_upload,
    resolve_contained_path,
    safe_unlink,
    sniff_audio_mime,
    sniff_image_mime,
    validate_slug_id,
    write_bytes_to_tempfile,
)
from app.schemas import ArtifactDTO

__all__ = [
    "ArtifactStore", "SLUG_PATTERN", "read_validated_upload",
    "sniff_audio_mime", "sniff_image_mime", "validate_slug_id",
]


def _row_to_artifact_dto(row: aiosqlite.Row) -> ArtifactDTO:
    return ArtifactDTO(
        id=str(row["id"]), job_id=str(row["job_id"]), filename=str(row["filename"]),
        mime_type=str(row["mime_type"]), size_bytes=int(row["size_bytes"]),
        sha256=str(row["sha256"]), storage_path=str(row["storage_path"]),
        created_at=str(row["created_at"]), expires_at=str(row["expires_at"]),
    )


class ArtifactStore:
    """Instance-scoped artifact file and metadata store with TTL and FIFO size pruning."""

    def __init__(
        self, db: Database, root_dir: Path, *, ttl_sec: int = 86400,
        max_total_bytes: int = 2 * 1024**3, clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.db, self.root_dir = db, root_dir
        self.ttl_sec, self.max_total_bytes = ttl_sec, max_total_bytes
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

    def resolve_contained_path(self, relative_name: str) -> Path:
        return resolve_contained_path(self.root_dir, relative_name, label="artifact")

    async def store_bytes(
        self, *, job_id: str, data: bytes, filename: str, mime_type: str,
        artifact_id: str | None = None,
    ) -> ArtifactDTO:
        """Persist artifact bytes atomically to disk and SQLite (zero orphans on DB error)."""
        valid_job_id = validate_slug_id(job_id, "job_id")
        aid = validate_slug_id(artifact_id or f"art_{uuid.uuid4().hex[:24]}", "artifact_id")
        storage_name = f"{aid}{choose_extension(mime_type, filename)}"
        target = self.resolve_contained_path(storage_name)
        tmp_path, sha256, _ = await asyncio.to_thread(
            write_bytes_to_tempfile, self.root_dir, data, prefix=f".tmp_{aid}_"
        )
        size_bytes, now = len(data), self._clock()
        created_at = format_utc_iso(now)
        expires_at = format_utc_iso(now + timedelta(seconds=self.ttl_sec))
        safe_filename = Path(filename).name or storage_name

        async def _insert_row() -> None:
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    "INSERT INTO artifacts (id, job_id, filename, mime_type, size_bytes, "
                    "sha256, storage_path, created_at, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        aid, valid_job_id, safe_filename, mime_type, size_bytes,
                        sha256, storage_name, created_at, expires_at,
                    ),
                )

        await commit_staged_file(tmp_path, target, _insert_row)
        await self.prune(now=now, protect_id=aid)
        return ArtifactDTO(
            id=aid, job_id=valid_job_id, filename=safe_filename, mime_type=mime_type,
            size_bytes=size_bytes, sha256=sha256, storage_path=storage_name,
            created_at=created_at, expires_at=expires_at,
        )

    async def delete_artifact(self, artifact_id: str, storage_path: str | None = None) -> None:
        valid_id, resolved = validate_slug_id(artifact_id, "artifact_id"), storage_path
        async with self.db.write_transaction() as conn:
            if resolved is None:
                cur = await conn.execute(
                    "SELECT storage_path FROM artifacts WHERE id = ? LIMIT 1", (valid_id,)
                )
                row = await cur.fetchone()
                await cur.close()
                if row is not None:
                    resolved = str(row["storage_path"])
            await conn.execute("DELETE FROM artifacts WHERE id = ?", (valid_id,))
        if resolved:
            with contextlib.suppress(AppError):
                safe_unlink(self.resolve_contained_path(resolved))

    async def prune(self, *, now: datetime | None = None, protect_id: str | None = None) -> int:
        now_iso, pruned = format_utc_iso(now or self._clock()), 0
        paths: list[str] = []
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id, storage_path FROM artifacts WHERE expires_at <= ?", (now_iso,)
            )
            expired = list(await cur.fetchall())
            await cur.close()
            if expired:
                exp_ids = [str(r["id"]) for r in expired if str(r["id"]) != protect_id]
                paths.extend(
                    str(r["storage_path"]) for r in expired if str(r["id"]) != protect_id
                )
                if exp_ids:
                    ph = ",".join("?" for _ in exp_ids)
                    await conn.execute(f"DELETE FROM artifacts WHERE id IN ({ph})", tuple(exp_ids))
                    pruned += len(exp_ids)

            cur = await conn.execute(
                "SELECT id, size_bytes, storage_path FROM artifacts "
                "ORDER BY created_at ASC, rowid ASC"
            )
            remaining = list(await cur.fetchall())
            await cur.close()
            total = sum(int(r["size_bytes"]) for r in remaining)
            evict_ids: list[str] = []
            for r in remaining:
                if total <= self.max_total_bytes:
                    break
                if protect_id is not None and str(r["id"]) == protect_id:
                    continue
                evict_ids.append(str(r["id"]))
                paths.append(str(r["storage_path"]))
                total -= int(r["size_bytes"])
            if evict_ids:
                ph = ",".join("?" for _ in evict_ids)
                await conn.execute(f"DELETE FROM artifacts WHERE id IN ({ph})", tuple(evict_ids))
                pruned += len(evict_ids)

        for name in paths:
            with contextlib.suppress(AppError):
                await asyncio.to_thread(safe_unlink, self.resolve_contained_path(name))
        return pruned

    async def get_artifact_for_read(
        self, artifact_id: str, *, now: datetime | None = None
    ) -> tuple[ArtifactDTO, Path]:
        valid_id, now_iso = validate_slug_id(artifact_id, "artifact_id"), format_utc_iso(
            now or self._clock()
        )
        async with self.db.connection() as conn:
            cur = await conn.execute("SELECT * FROM artifacts WHERE id = ? LIMIT 1", (valid_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(
                404, "artifact_not_found", "Artifact not found", error_type="not_found_error"
            )
        if str(row["expires_at"]) <= now_iso:
            raise AppError(
                404, "artifact_expired", "Artifact has expired", error_type="not_found_error"
            )
        path = self.resolve_contained_path(str(row["storage_path"]))
        if not path.is_file():
            raise AppError(
                404, "artifact_missing", "Artifact file missing", error_type="not_found_error"
            )
        return _row_to_artifact_dto(row), path
