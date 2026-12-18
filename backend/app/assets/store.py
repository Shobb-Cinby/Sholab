"""Instance-scoped persistent Studio Asset store backed by shared media_io kernel."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import aiosqlite
from fastapi import UploadFile

from app.assets.classifier import detect_nsfw_signals, normalize_category
from app.auth.deps import AuthPrincipal
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.jobs.artifacts import ArtifactStore, validate_slug_id
from app.jobs.media_io import (
    SNIFF_HEADER_BYTES,
    UPLOAD_CHUNK_BYTES,
    copy_file_streaming,
    format_utc_iso,
    safe_unlink,
    scan_file_streaming,
    sniff_png_dimensions,
    sniff_studio_media,
    stream_upload_to_tempfile,
    write_bytes_to_tempfile,
)
from app.jobs.media_io import resolve_contained_path as _resolve_contained_path
from app.schemas import (
    ASSET_PRESET_CATEGORIES,
    AssetKind,
    AssetSource,
    NsfwVisibility,
    StudioAssetBatchDeleteSkippedDTO,
    StudioAssetDTO,
    StudioAssetListResponseDTO,
    StudioAssetNsfwScanMatchDTO,
    StudioAssetNsfwScanResponseDTO,
    StudioAssetPatchRequest,
    StudioAssetQuotaDTO,
)

MAX_TAG_COUNT, MAX_TAG_LENGTH, MAX_TITLE_LENGTH = 20, 40, 160
_SEL_ASSET = "SELECT * FROM studio_assets WHERE id = ? LIMIT 1"

__all__ = [
    "SNIFF_HEADER_BYTES", "UPLOAD_CHUNK_BYTES", "StudioAssetStore",
    "build_asset_content_url", "is_nsfw_admin", "normalize_category",
    "normalize_tags", "parse_tags_form", "resolve_contained_path", "sniff_studio_media",
]


def resolve_contained_path(root_dir: Path, storage_path: str) -> Path:
    return _resolve_contained_path(
        root_dir, storage_path, reject_dot_prefix=True, label="studio asset"
    )


def build_asset_content_url(asset_id: str, *, prefix: str = "/api/admin/assets") -> str:
    return f"{prefix.rstrip('/')}/{asset_id}/content"


def normalize_tags(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tags:
        if not (item := raw.strip()[:MAX_TAG_LENGTH]):
            continue
        if (key := item.lower()) not in seen:
            seen.add(key)
            cleaned.append(item)
            if len(cleaned) >= MAX_TAG_COUNT:
                break
    return cleaned


def parse_tags_form(raw: str) -> list[str]:
    if not (stripped := raw.strip()):
        return []
    if stripped.startswith("["):
        with contextlib.suppress(json.JSONDecodeError):
            if isinstance(parsed := json.loads(stripped), list):
                return normalize_tags([str(item) for item in parsed])
    return normalize_tags(stripped.split(","))


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _stage_file_move_validated(src_path: Path, tmp_path: Path) -> tuple[int, str, bytes, bool]:
    try:
        size_bytes, sha256_hex, header = scan_file_streaming(src_path)
    except OSError as exc:
        raise AppError(
            404, "asset_source_missing", f"Source file could not be read: {exc}",
            error_type="not_found_error",
        ) from exc
    sniff_studio_media(header)
    try:
        os.replace(src_path, tmp_path)
        return size_bytes, sha256_hex, header, False
    except OSError:
        size_bytes, sha256_hex, header = copy_file_streaming(src_path, tmp_path)
        return size_bytes, sha256_hex, header, True


def _row_to_asset_dto(
    row: aiosqlite.Row, *, content_url_prefix: str = "/api/admin/assets"
) -> StudioAssetDTO:
    aid = str(row["id"])
    tags: list[str] = []
    with contextlib.suppress(json.JSONDecodeError):
        if isinstance(raw_t := json.loads(str(row["tags_json"])), list):
            tags = [str(t) for t in raw_t]
    metadata: dict[str, Any] = {}
    with contextlib.suppress(json.JSONDecodeError):
        if isinstance(raw_m := json.loads(str(row["metadata_json"])), dict):
            metadata = raw_m
    def _opt(k: str) -> str | None:
        return str(row[k]) if row[k] is not None else None

    return StudioAssetDTO(
        id=aid, kind=cast(AssetKind, str(row["kind"])),
        source=cast(AssetSource, str(row["source"])), title=str(row["title"]),
        filename=str(row["filename"]), mime_type=str(row["mime_type"]),
        size_bytes=int(row["size_bytes"]), sha256=str(row["sha256"]),
        width=int(row["width"]) if row["width"] is not None else None,
        height=int(row["height"]) if row["height"] is not None else None,
        duration_sec=float(row["duration_sec"]) if row["duration_sec"] is not None else None,
        pinned=bool(row["pinned"]),
        category=normalize_category(str(row["category"]) if row["category"] is not None else None),
        is_nsfw=bool(row["is_nsfw"]),
        tags=tags, metadata=metadata,
        workflow_id=_opt("workflow_id"), workflow_run_id=_opt("workflow_run_id"),
        step_id=_opt("step_id"), owner_user_id=_opt("owner_user_id"),
        owner_username=str(row["owner_username"]),
        content_url=build_asset_content_url(aid, prefix=content_url_prefix),
        created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
    )


def _is_actor_asset_owner(row: aiosqlite.Row, actor: AuthPrincipal) -> bool:
    row_oid = str(row["owner_user_id"]) if row["owner_user_id"] is not None else None
    if row_oid is not None and actor.user_id is not None:
        return row_oid == actor.user_id
    return str(row["owner_username"]) == actor.subject


def _actor_has_admin_manage(actor: AuthPrincipal) -> bool:
    return actor.role == "owner" or "settings:manage" in actor.permissions


def is_nsfw_admin(actor: AuthPrincipal) -> bool:
    """Only owner and admin roles may view, mark, unmark, or scan NSFW assets."""
    return actor.kind == "admin" and actor.role in ("owner", "admin")


class StudioAssetStore:
    """Instance-scoped persistent Studio Asset store (zero module-level state/locks)."""

    def __init__(
        self, db: Database, settings: Settings, *, clock: Callable[[], datetime] | None = None
    ) -> None:
        self.db = db
        self.settings = settings
        self.root_dir: Path = settings.studio_assets_dir
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

    def resolve_contained_path(self, storage_path: str) -> Path:
        return resolve_contained_path(self.root_dir, storage_path)

    async def _query_quota(
        self,
        conn: aiosqlite.Connection,
        *,
        owner_user_id: str | None,
        owner_username: str,
        include_nsfw_counts: bool = True,
    ) -> StudioAssetQuotaDTO:
        g_cur = await conn.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) AS global_used, "
            "COUNT(*) AS asset_count, "
            "COALESCE(SUM(CASE WHEN pinned = 1 THEN 1 ELSE 0 END), 0) AS pinned_count, "
            "COALESCE(SUM(CASE WHEN is_nsfw = 0 THEN 1 ELSE 0 END), 0) AS sfw_count, "
            "COALESCE(SUM(CASE WHEN is_nsfw = 0 AND pinned = 1 THEN 1 ELSE 0 END), 0) "
            "AS sfw_pinned_count, "
            "COALESCE(SUM(CASE WHEN is_nsfw = 1 THEN 1 ELSE 0 END), 0) AS nsfw_count "
            "FROM studio_assets"
        )
        g_row = await g_cur.fetchone()
        await g_cur.close()
        sql = (
            "SELECT COALESCE(SUM(size_bytes), 0) AS used FROM studio_assets WHERE owner_user_id = ?"
            if owner_user_id is not None
            else "SELECT COALESCE(SUM(size_bytes), 0) AS used FROM studio_assets "
            "WHERE owner_user_id IS NULL AND owner_username = ?"
        )
        u_cur = await conn.execute(sql, (owner_user_id or owner_username,))
        u_row = await u_cur.fetchone()
        await u_cur.close()
        if g_row is None:
            asset_cnt, pinned_cnt, nsfw_cnt, global_used = 0, 0, 0, 0
        elif include_nsfw_counts:
            asset_cnt = int(g_row["asset_count"])
            pinned_cnt = int(g_row["pinned_count"])
            nsfw_cnt = int(g_row["nsfw_count"])
            global_used = int(g_row["global_used"])
        else:
            asset_cnt = int(g_row["sfw_count"])
            pinned_cnt = int(g_row["sfw_pinned_count"])
            nsfw_cnt = 0
            global_used = int(g_row["global_used"])
        return StudioAssetQuotaDTO(
            used_bytes=int(u_row["used"]) if u_row else 0,
            quota_bytes=self.settings.studio_assets_user_quota_bytes,
            global_used_bytes=global_used,
            global_max_bytes=self.settings.studio_assets_max_bytes,
            asset_count=asset_cnt,
            pinned_count=pinned_cnt,
            nsfw_count=nsfw_cnt,
        )

    async def _commit_tmp_file(
        self,
        *,
        tmp_path: Path,
        kind: AssetKind,
        mime_type: str,
        ext: str,
        size_bytes: int,
        sha256_hex: str,
        source: AssetSource,
        title: str,
        tags: list[str],
        pinned: bool,
        metadata: dict[str, Any],
        owner_user_id: str | None,
        owner_username: str,
        category: str = "uncategorized",
        is_nsfw: bool | None = None,
        workflow_id: str | None = None,
        workflow_run_id: str | None = None,
        step_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_sec: float | None = None,
        content_url_prefix: str = "/api/admin/assets",
        dedup_by_sha256: bool = False,
        on_duplicate_reused: Callable[[str], None] | None = None,
    ) -> StudioAssetDTO:
        """Atomically enforce quotas, insert DB row, and move tmp file; zero orphans on DB fail."""
        asset_id = f"ast_{uuid.uuid4().hex[:16]}"
        storage_name = f"{asset_id}{ext}"
        final_path = self.resolve_contained_path(storage_name)
        now_iso = format_utc_iso(self._clock())
        clean_title = title.strip()[:MAX_TITLE_LENGTH]
        clean_tags = normalize_tags(tags)
        clean_category = normalize_category(category)
        meta = dict(metadata)
        if is_nsfw is not None:
            resolved_nsfw = bool(is_nsfw)
            meta["nsfw_manual_override"] = True
        else:
            flagged, terms, hit_src = await asyncio.to_thread(
                detect_nsfw_signals,
                title=clean_title,
                tags=clean_tags,
                metadata=meta,
                file_path=tmp_path,
                is_png=(ext == ".png"),
            )
            resolved_nsfw = flagged
            if flagged:
                meta["nsfw_auto_terms"] = terms
                meta["nsfw_auto_source"] = hit_src
        tags_json = json.dumps(clean_tags, ensure_ascii=False, separators=(",", ":"))
        metadata_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))

        moved_to_final = False
        try:
            async with self.db.write_transaction() as conn:
                if dedup_by_sha256:
                    dup_cur = await conn.execute(
                        "SELECT * FROM studio_assets WHERE source = ? AND sha256 = ? "
                        "ORDER BY created_at ASC LIMIT 1",
                        (source, sha256_hex),
                    )
                    dup_row = await dup_cur.fetchone()
                    await dup_cur.close()
                    if dup_row is not None:
                        existing_dto = _row_to_asset_dto(
                            dup_row, content_url_prefix=content_url_prefix
                        )
                        if on_duplicate_reused is not None:
                            on_duplicate_reused(existing_dto.id)
                        return existing_dto
                q = await self._query_quota(
                    conn, owner_user_id=owner_user_id, owner_username=owner_username
                )
                if q.global_used_bytes + size_bytes > self.settings.studio_assets_max_bytes:
                    raise AppError(
                        507, "storage_quota_exceeded",
                        "Global studio asset storage quota exceeded",
                        details={
                            "global_used_bytes": q.global_used_bytes,
                            "global_max_bytes": self.settings.studio_assets_max_bytes,
                            "requested_bytes": size_bytes,
                        },
                    )
                if q.used_bytes + size_bytes > self.settings.studio_assets_user_quota_bytes:
                    raise AppError(
                        507, "storage_quota_exceeded", "User studio asset storage quota exceeded",
                        details={
                            "used_bytes": q.used_bytes,
                            "quota_bytes": self.settings.studio_assets_user_quota_bytes,
                            "requested_bytes": size_bytes,
                        },
                    )
                await conn.execute(
                    "INSERT INTO studio_assets ("
                    "id, kind, source, title, filename, mime_type, size_bytes, sha256, "
                    "storage_path, width, height, duration_sec, pinned, category, is_nsfw, "
                    "tags_json, metadata_json, workflow_id, workflow_run_id, step_id, "
                    "owner_user_id, owner_username, created_at, updated_at) "
                    "VALUES (" + ",".join("?" * 24) + ")",
                    (
                        asset_id, kind, source, clean_title, storage_name, mime_type, size_bytes,
                        sha256_hex, storage_name, width, height, duration_sec, int(pinned),
                        clean_category, int(resolved_nsfw), tags_json, metadata_json, workflow_id,
                        workflow_run_id, step_id, owner_user_id, owner_username, now_iso, now_iso,
                    ),
                )
                os.replace(tmp_path, final_path)
                moved_to_final = True
        except BaseException:
            if moved_to_final:
                final_path.unlink(missing_ok=True)
            raise
        finally:
            if not moved_to_final:
                safe_unlink(tmp_path)

        return StudioAssetDTO(
            id=asset_id, kind=kind, source=source, title=clean_title, filename=storage_name,
            mime_type=mime_type, size_bytes=size_bytes, sha256=sha256_hex, width=width,
            height=height, duration_sec=duration_sec, pinned=pinned, category=clean_category,
            is_nsfw=resolved_nsfw, tags=clean_tags, metadata=meta, workflow_id=workflow_id,
            workflow_run_id=workflow_run_id, step_id=step_id, owner_user_id=owner_user_id,
            owner_username=owner_username,
            content_url=build_asset_content_url(asset_id, prefix=content_url_prefix),
            created_at=now_iso, updated_at=now_iso,
        )

    async def save_upload(
        self, upload: UploadFile, *, owner_user_id: str | None = None,
        owner_username: str = "admin", title: str = "", tags: list[str] | None = None,
        pinned: bool = False, category: str = "uncategorized", is_nsfw: bool | None = None,
        source: AssetSource = "upload", metadata: dict[str, Any] | None = None,
        workflow_id: str | None = None, workflow_run_id: str | None = None,
        step_id: str | None = None, content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetDTO:
        tmp_path, total, sha256_hex, header = await stream_upload_to_tempfile(
            upload, self.root_dir, max_bytes=self.settings.max_upload_bytes
        )
        try:
            kind, mime, ext = sniff_studio_media(header)
            w, h = sniff_png_dimensions(header)
            meta: dict[str, Any] = dict(metadata) if metadata else {}
            if upload.filename and (orig := Path(upload.filename).name[:200]):
                meta.setdefault("original_filename", orig)
            return await self._commit_tmp_file(
                tmp_path=tmp_path, kind=kind, mime_type=mime, ext=ext, size_bytes=total,
                sha256_hex=sha256_hex, source=source, title=title, tags=tags or [],
                pinned=pinned, category=category, is_nsfw=is_nsfw, metadata=meta,
                owner_user_id=owner_user_id, owner_username=owner_username,
                workflow_id=workflow_id, workflow_run_id=workflow_run_id, step_id=step_id,
                width=w, height=h, content_url_prefix=content_url_prefix,
            )
        except BaseException:
            safe_unlink(tmp_path)
            raise

    async def save_bytes(
        self, data: bytes, *, owner_user_id: str | None = None, owner_username: str = "admin",
        title: str = "", tags: list[str] | None = None, pinned: bool = False,
        category: str = "uncategorized", is_nsfw: bool | None = None,
        source: AssetSource = "workflow_output", metadata: dict[str, Any] | None = None,
        workflow_id: str | None = None, workflow_run_id: str | None = None,
        step_id: str | None = None, width: int | None = None, height: int | None = None,
        duration_sec: float | None = None, content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetDTO:
        header = data[:SNIFF_HEADER_BYTES]
        kind, mime, ext = sniff_studio_media(header)
        sw, sh = sniff_png_dimensions(header)
        tmp_path, sha256_hex, _ = await asyncio.to_thread(
            write_bytes_to_tempfile, self.root_dir, data
        )
        try:
            return await self._commit_tmp_file(
                tmp_path=tmp_path, kind=kind, mime_type=mime, ext=ext, size_bytes=len(data),
                sha256_hex=sha256_hex, source=source, title=title, tags=tags or [],
                pinned=pinned, category=category, is_nsfw=is_nsfw,
                metadata=dict(metadata) if metadata else {},
                owner_user_id=owner_user_id, owner_username=owner_username,
                workflow_id=workflow_id, workflow_run_id=workflow_run_id, step_id=step_id,
                width=width if width is not None else sw,
                height=height if height is not None else sh,
                duration_sec=duration_sec, content_url_prefix=content_url_prefix,
            )
        except BaseException:
            safe_unlink(tmp_path)
            raise

    async def save_file_move(
        self, src_path: Path, *, owner_user_id: str | None = None, owner_username: str = "admin",
        title: str = "", tags: list[str] | None = None, pinned: bool = False,
        category: str = "uncategorized", is_nsfw: bool | None = None,
        source: AssetSource = "workflow_output", metadata: dict[str, Any] | None = None,
        workflow_id: str | None = None, workflow_run_id: str | None = None,
        step_id: str | None = None, width: int | None = None, height: int | None = None,
        duration_sec: float | None = None, content_url_prefix: str = "/api/admin/assets",
        dedup_by_sha256: bool = False,
        on_duplicate_reused: Callable[[str], None] | None = None,
    ) -> StudioAssetDTO:
        await asyncio.to_thread(self.root_dir.mkdir, parents=True, exist_ok=True)
        tmp_path = self.root_dir / f".tmp_{uuid.uuid4().hex}"
        try:
            size, sha256_hex, header, copied = await asyncio.to_thread(
                _stage_file_move_validated, src_path, tmp_path
            )
            kind, mime, ext = sniff_studio_media(header)
            sw, sh = sniff_png_dimensions(header)
            dto = await self._commit_tmp_file(
                tmp_path=tmp_path, kind=kind, mime_type=mime, ext=ext, size_bytes=size,
                sha256_hex=sha256_hex, source=source, title=title, tags=tags or [],
                pinned=pinned, category=category, is_nsfw=is_nsfw,
                metadata=dict(metadata) if metadata else {},
                owner_user_id=owner_user_id, owner_username=owner_username,
                workflow_id=workflow_id, workflow_run_id=workflow_run_id, step_id=step_id,
                width=width if width is not None else sw,
                height=height if height is not None else sh,
                duration_sec=duration_sec, content_url_prefix=content_url_prefix,
                dedup_by_sha256=dedup_by_sha256, on_duplicate_reused=on_duplicate_reused,
            )
            if copied:
                await asyncio.to_thread(safe_unlink, src_path)
            return dto
        except BaseException:
            safe_unlink(tmp_path)
            raise

    async def promote_from_artifact(
        self, artifact_id: str, artifact_store: ArtifactStore, *,
        owner_user_id: str | None = None, owner_username: str = "admin",
        title: str | None = None, tags: list[str] | None = None, pinned: bool = False,
        category: str = "uncategorized", is_nsfw: bool | None = None,
        content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetDTO:
        art, art_path = await artifact_store.get_artifact_for_read(artifact_id)
        await asyncio.to_thread(self.root_dir.mkdir, parents=True, exist_ok=True)
        tmp_path = self.root_dir / f".tmp_{uuid.uuid4().hex}"
        try:
            size, sha256_hex, header = await asyncio.to_thread(
                copy_file_streaming, art_path, tmp_path
            )
            kind, mime, ext = sniff_studio_media(header)
            w, h = sniff_png_dimensions(header)
            resolved_title = (
                title.strip()[:MAX_TITLE_LENGTH]
                if title is not None
                else Path(art.filename).stem[:MAX_TITLE_LENGTH]
            )
            return await self._commit_tmp_file(
                tmp_path=tmp_path, kind=kind, mime_type=mime, ext=ext, size_bytes=size,
                sha256_hex=sha256_hex, source="playground_saved", title=resolved_title,
                tags=tags or [], pinned=pinned, category=category, is_nsfw=is_nsfw,
                metadata={
                    "source_artifact_id": art.id, "source_job_id": art.job_id,
                    "original_filename": art.filename,
                },
                owner_user_id=owner_user_id, owner_username=owner_username,
                width=w, height=h, content_url_prefix=content_url_prefix,
            )
        except BaseException:
            safe_unlink(tmp_path)
            raise

    async def list_assets(
        self, *, kind: AssetKind | None = None, source: AssetSource | None = None,
        category: str | None = None, nsfw: NsfwVisibility = "hide",
        pinned: bool | None = None, tag: str | None = None, q: str | None = None,
        workflow_run_id: str | None = None, owner_user_id: str | None = None,
        quota_owner_user_id: str | None = None, quota_owner_username: str = "admin",
        include_nsfw_quota: bool = False, limit: int = 50, offset: int = 0,
        content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetListResponseDTO:
        clauses: list[str] = []
        params: list[Any] = []
        nsfw_clause: str | None = None
        if nsfw == "hide":
            nsfw_clause = "is_nsfw = 0"
        elif nsfw == "only":
            nsfw_clause = "is_nsfw = 1"
        if nsfw_clause is not None:
            clauses.append(nsfw_clause)
        norm_cat = (
            normalize_category(category)
            if category is not None and category.strip()
            else None
        )
        for col, val in (
            ("kind = ?", kind), ("source = ?", source), ("category = ?", norm_cat),
            ("pinned = ?", int(pinned) if pinned is not None else None),
            ("workflow_run_id = ?", workflow_run_id), ("owner_user_id = ?", owner_user_id),
        ):
            if val is not None:
                clauses.append(col)
                params.append(val)
        if tag is not None and tag.strip():
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(studio_assets.tags_json) "
                "WHERE LOWER(value) = LOWER(?))"
            )
            params.append(tag.strip())
        if q is not None and q.strip():
            like = f"%{_escape_like(q.strip().lower())}%"
            clauses.append(
                "(LOWER(title) LIKE ? ESCAPE '\\' OR LOWER(filename) LIKE ? ESCAPE '\\' "
                "OR LOWER(tags_json) LIKE ? ESCAPE '\\' OR LOWER(category) LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like, like])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cat_where_sql = f"WHERE {nsfw_clause}" if nsfw_clause else ""

        async with self.db.connection() as conn:
            cnt_cur = await conn.execute(
                f"SELECT COUNT(*) AS cnt FROM studio_assets {where_sql}", tuple(params)
            )
            cnt_row = await cnt_cur.fetchone()
            await cnt_cur.close()
            total = int(cnt_row["cnt"]) if cnt_row else 0
            list_cur = await conn.execute(
                f"SELECT * FROM studio_assets {where_sql} "
                "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                tuple([*params, limit, offset]),
            )
            rows = await list_cur.fetchall()
            await list_cur.close()
            cat_cur = await conn.execute(
                f"SELECT category, COUNT(*) AS cnt FROM studio_assets {cat_where_sql} "
                "GROUP BY category"
            )
            cat_rows = await cat_cur.fetchall()
            await cat_cur.close()
            category_counts: dict[str, int] = {}
            for cr in cat_rows:
                raw_cat = str(cr["category"]) if cr["category"] is not None else None
                cname = normalize_category(raw_cat)
                category_counts[cname] = category_counts.get(cname, 0) + int(cr["cnt"])
            preset_set = set(ASSET_PRESET_CATEGORIES)
            custom_cats = sorted(c for c in category_counts if c not in preset_set)
            categories = [*ASSET_PRESET_CATEGORIES, *custom_cats]
            quota = await self._query_quota(
                conn,
                owner_user_id=(
                    quota_owner_user_id if quota_owner_user_id is not None else owner_user_id
                ),
                owner_username=quota_owner_username,
                include_nsfw_counts=include_nsfw_quota,
            )
        return StudioAssetListResponseDTO(
            items=[_row_to_asset_dto(r, content_url_prefix=content_url_prefix) for r in rows],
            total=total,
            quota=quota,
            categories=categories,
            category_counts=category_counts,
        )

    async def get_asset(
        self,
        asset_id: str,
        *,
        content_url_prefix: str = "/api/admin/assets",
        principal: AuthPrincipal | None = None,
    ) -> StudioAssetDTO | None:
        valid_id = validate_slug_id(asset_id, "asset_id")
        async with self.db.connection() as conn:
            cur = await conn.execute(_SEL_ASSET, (valid_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            return None
        dto = _row_to_asset_dto(row, content_url_prefix=content_url_prefix)
        if dto.is_nsfw and principal is not None and not is_nsfw_admin(principal):
            raise AppError(
                403,
                "permission_denied",
                "Only administrators can access NSFW assets",
                error_type="permission_error",
            )
        return dto

    async def resolve_asset_file(
        self,
        asset_id: str,
        *,
        content_url_prefix: str = "/api/admin/assets",
        principal: AuthPrincipal | None = None,
    ) -> tuple[StudioAssetDTO, Path]:
        valid_id = validate_slug_id(asset_id, "asset_id")
        async with self.db.connection() as conn:
            cur = await conn.execute(_SEL_ASSET, (valid_id,))
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(
                404, "asset_not_found", "Studio asset not found", error_type="not_found_error"
            )
        dto = _row_to_asset_dto(row, content_url_prefix=content_url_prefix)
        if dto.is_nsfw and principal is not None and not is_nsfw_admin(principal):
            raise AppError(
                403,
                "permission_denied",
                "Only administrators can access NSFW assets",
                error_type="permission_error",
            )
        path = self.resolve_contained_path(str(row["storage_path"]))
        if not path.is_file():
            raise AppError(
                404, "asset_missing", "Studio asset file missing", error_type="not_found_error"
            )
        return dto, path

    async def patch_asset(
        self, asset_id: str, patch: StudioAssetPatchRequest, actor_principal: AuthPrincipal,
        *, content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetDTO:
        valid_id = validate_slug_id(asset_id, "asset_id")
        if actor_principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot modify studio assets",
                error_type="permission_error",
            )
        can_nsfw = is_nsfw_admin(actor_principal)
        if patch.is_nsfw is not None and not can_nsfw:
            raise AppError(
                403, "permission_denied",
                "Only administrators can change NSFW classification",
                error_type="permission_error",
            )
        now_iso = format_utc_iso(self._clock())
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(_SEL_ASSET, (valid_id,))
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    404, "asset_not_found", "Studio asset not found", error_type="not_found_error"
                )
            if bool(row["is_nsfw"]) and not can_nsfw:
                raise AppError(
                    403, "permission_denied", "Only administrators can modify NSFW assets",
                    error_type="permission_error",
                )
            if not (
                _is_actor_asset_owner(row, actor_principal)
                or _actor_has_admin_manage(actor_principal)
            ):
                raise AppError(
                    403, "permission_denied",
                    "Only the asset owner or an administrator can modify this asset",
                    error_type="permission_error",
                )
            next_title = (
                patch.title.strip()[:MAX_TITLE_LENGTH]
                if patch.title is not None else str(row["title"])
            )
            next_pinned = int(patch.pinned) if patch.pinned is not None else int(row["pinned"])
            raw_cur_cat = str(row["category"]) if row["category"] is not None else None
            next_category = (
                normalize_category(patch.category)
                if patch.category is not None
                else normalize_category(raw_cur_cat)
            )
            next_nsfw = int(patch.is_nsfw) if patch.is_nsfw is not None else int(row["is_nsfw"])
            next_tags = (
                json.dumps(normalize_tags(patch.tags), ensure_ascii=False, separators=(",", ":"))
                if patch.tags is not None else str(row["tags_json"])
            )
            next_meta_json = str(row["metadata_json"])
            if patch.is_nsfw is not None:
                meta_obj: dict[str, Any] = {}
                with contextlib.suppress(json.JSONDecodeError):
                    if isinstance(raw_m := json.loads(next_meta_json), dict):
                        meta_obj = raw_m
                meta_obj["nsfw_manual_override"] = True
                if not patch.is_nsfw:
                    meta_obj.pop("nsfw_auto_terms", None)
                    meta_obj.pop("nsfw_auto_source", None)
                next_meta_json = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":"))
            await conn.execute(
                "UPDATE studio_assets SET title = ?, pinned = ?, category = ?, is_nsfw = ?, "
                "tags_json = ?, metadata_json = ?, updated_at = ? WHERE id = ?",
                (
                    next_title, next_pinned, next_category, next_nsfw,
                    next_tags, next_meta_json, now_iso, valid_id,
                ),
            )
            sel = await conn.execute(_SEL_ASSET, (valid_id,))
            updated = await sel.fetchone()
            await sel.close()
        assert updated is not None
        return _row_to_asset_dto(updated, content_url_prefix=content_url_prefix)

    async def delete_asset(
        self, asset_id: str, actor_principal: AuthPrincipal, *, force: bool = False,
        content_url_prefix: str = "/api/admin/assets",
    ) -> StudioAssetDTO:
        valid_id = validate_slug_id(asset_id, "asset_id")
        if actor_principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot delete studio assets",
                error_type="permission_error",
            )
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(_SEL_ASSET, (valid_id,))
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    404, "asset_not_found", "Studio asset not found", error_type="not_found_error"
                )
            if bool(row["is_nsfw"]) and not is_nsfw_admin(actor_principal):
                raise AppError(
                    403, "permission_denied", "Only administrators can delete NSFW assets",
                    error_type="permission_error",
                )
            has_manage = _actor_has_admin_manage(actor_principal)
            if not (_is_actor_asset_owner(row, actor_principal) or has_manage):
                raise AppError(
                    403, "permission_denied",
                    "Only the asset owner or an administrator can delete this asset",
                    error_type="permission_error",
                )
            if bool(row["pinned"]) and not (force and has_manage):
                raise AppError(
                    409, "asset_pinned",
                    "Pinned studio asset cannot be deleted without force=true by an admin",
                    error_type="conflict_error",
                )
            dto = _row_to_asset_dto(row, content_url_prefix=content_url_prefix)
            storage_name = str(row["storage_path"])
            await conn.execute("DELETE FROM studio_assets WHERE id = ?", (valid_id,))
        with contextlib.suppress(AppError):
            await asyncio.to_thread(safe_unlink, self.resolve_contained_path(storage_name))
        return dto

    async def get_quota(
        self,
        *,
        quota_owner_user_id: str | None = None,
        quota_owner_username: str = "admin",
        include_nsfw_counts: bool = True,
    ) -> StudioAssetQuotaDTO:
        async with self.db.connection() as conn:
            return await self._query_quota(
                conn,
                owner_user_id=quota_owner_user_id,
                owner_username=quota_owner_username,
                include_nsfw_counts=include_nsfw_counts,
            )

    async def batch_update_assets(
        self,
        asset_ids: list[str],
        actor_principal: AuthPrincipal,
        *,
        category: str | None = None,
        is_nsfw: bool | None = None,
        content_url_prefix: str = "/api/admin/assets",
    ) -> tuple[list[StudioAssetDTO], list[StudioAssetBatchDeleteSkippedDTO], StudioAssetQuotaDTO]:
        if actor_principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot modify studio assets",
                error_type="permission_error",
            )
        can_nsfw = is_nsfw_admin(actor_principal)
        if is_nsfw is not None and not can_nsfw:
            raise AppError(
                403, "permission_denied",
                "Only administrators can change NSFW classification",
                error_type="permission_error",
            )
        if category is None and is_nsfw is None:
            raise AppError(
                400, "empty_batch_update",
                "At least one of category or is_nsfw must be provided",
                error_type="invalid_request_error",
            )
        patch = StudioAssetPatchRequest(category=category, is_nsfw=is_nsfw)
        updated: list[StudioAssetDTO] = []
        skipped: list[StudioAssetBatchDeleteSkippedDTO] = []
        for aid in dict.fromkeys(s for r in asset_ids if (s := str(r).strip())):
            try:
                updated.append(
                    await self.patch_asset(
                        aid, patch, actor_principal, content_url_prefix=content_url_prefix
                    )
                )
            except AppError as exc:
                skipped.append(
                    StudioAssetBatchDeleteSkippedDTO(
                        asset_id=aid, code=exc.code, message=exc.message
                    )
                )
        quota = await self.get_quota(
            quota_owner_user_id=actor_principal.user_id,
            quota_owner_username=actor_principal.subject,
            include_nsfw_counts=can_nsfw,
        )
        return updated, skipped, quota

    async def scan_nsfw_assets(
        self,
        actor_principal: AuthPrincipal,
        *,
        dry_run: bool = False,
        include_already_marked: bool = False,
    ) -> StudioAssetNsfwScanResponseDTO:
        if not is_nsfw_admin(actor_principal):
            raise AppError(
                403, "permission_denied", "Only administrators can run NSFW scans",
                error_type="permission_error",
            )
        sql = (
            "SELECT * FROM studio_assets ORDER BY created_at DESC"
            if include_already_marked
            else "SELECT * FROM studio_assets WHERE is_nsfw = 0 ORDER BY created_at DESC"
        )
        async with self.db.connection() as conn:
            cur = await conn.execute(sql)
            rows = await cur.fetchall()
            await cur.close()

        scanned_count = 0
        skipped_manual_count = 0
        matches: list[StudioAssetNsfwScanMatchDTO] = []
        to_mark: list[tuple[str, list[str], str]] = []

        for row in rows:
            aid = str(row["id"])
            already_nsfw = bool(row["is_nsfw"])
            meta: dict[str, Any] = {}
            with contextlib.suppress(json.JSONDecodeError):
                if isinstance(raw_m := json.loads(str(row["metadata_json"])), dict):
                    meta = raw_m
            if not already_nsfw and meta.get("nsfw_manual_override") is True:
                skipped_manual_count += 1
                continue
            scanned_count += 1
            tags: list[str] = []
            with contextlib.suppress(json.JSONDecodeError):
                if isinstance(raw_t := json.loads(str(row["tags_json"])), list):
                    tags = [str(t) for t in raw_t]
            file_path: Path | None = None
            with contextlib.suppress(AppError):
                file_path = self.resolve_contained_path(str(row["storage_path"]))
            flagged, terms, hit_src = await asyncio.to_thread(
                detect_nsfw_signals,
                title=str(row["title"]),
                tags=tags,
                metadata=meta,
                file_path=file_path,
                is_png=(str(row["mime_type"]) == "image/png"),
            )
            if flagged:
                matches.append(
                    StudioAssetNsfwScanMatchDTO(
                        asset_id=aid,
                        title=str(row["title"]) or str(row["filename"]),
                        matched_terms=terms,
                        source=hit_src or "rules",
                        already_nsfw=already_nsfw,
                    )
                )
                if not already_nsfw:
                    to_mark.append((aid, terms, hit_src or "rules"))

        flagged_ids: list[str] = [aid for aid, _, _ in to_mark]
        if to_mark and not dry_run:
            now_iso = format_utc_iso(self._clock())
            actually_flagged: list[str] = []
            async with self.db.write_transaction() as conn:
                for aid, terms, hit_src in to_mark:
                    cur = await conn.execute(
                        "SELECT is_nsfw, metadata_json FROM studio_assets WHERE id = ? LIMIT 1",
                        (aid,),
                    )
                    fresh = await cur.fetchone()
                    await cur.close()
                    if fresh is None or bool(fresh["is_nsfw"]):
                        continue
                    fresh_meta: dict[str, Any] = {}
                    with contextlib.suppress(json.JSONDecodeError):
                        if isinstance(raw_fm := json.loads(str(fresh["metadata_json"])), dict):
                            fresh_meta = raw_fm
                    if fresh_meta.get("nsfw_manual_override") is True:
                        skipped_manual_count += 1
                        continue
                    fresh_meta["nsfw_auto_terms"] = terms
                    fresh_meta["nsfw_auto_source"] = hit_src
                    await conn.execute(
                        "UPDATE studio_assets SET is_nsfw = 1, metadata_json = ?, updated_at = ? "
                        "WHERE id = ?",
                        (
                            json.dumps(fresh_meta, ensure_ascii=False, separators=(",", ":")),
                            now_iso,
                            aid,
                        ),
                    )
                    actually_flagged.append(aid)
            flagged_ids = actually_flagged
        return StudioAssetNsfwScanResponseDTO(
            scanned_count=scanned_count,
            flagged_ids=flagged_ids,
            skipped_manual_count=skipped_manual_count,
            dry_run=dry_run,
            matches=matches,
        )

    async def batch_delete_assets(
        self, asset_ids: list[str], actor_principal: AuthPrincipal, *, force: bool = False,
        content_url_prefix: str = "/api/admin/assets",
    ) -> tuple[list[StudioAssetDTO], list[StudioAssetBatchDeleteSkippedDTO], StudioAssetQuotaDTO]:
        if actor_principal.role == "viewer":
            raise AppError(
                403, "permission_denied", "Viewer role cannot delete studio assets",
                error_type="permission_error",
            )
        deleted: list[StudioAssetDTO] = []
        skipped: list[StudioAssetBatchDeleteSkippedDTO] = []
        for aid in dict.fromkeys(s for r in asset_ids if (s := str(r).strip())):
            try:
                deleted.append(
                    await self.delete_asset(
                        aid, actor_principal, force=force, content_url_prefix=content_url_prefix
                    )
                )
            except AppError as exc:
                skipped.append(
                    StudioAssetBatchDeleteSkippedDTO(
                        asset_id=aid, code=exc.code, message=exc.message
                    )
                )
        quota = await self.get_quota(
            quota_owner_user_id=actor_principal.user_id,
            quota_owner_username=actor_principal.subject,
            include_nsfw_counts=is_nsfw_admin(actor_principal),
        )
        return deleted, skipped, quota
