"""Instance-scoped SQLite VoiceStore for persistent custom voices and LoRA adapters."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import aiosqlite

from app import schemas as s
from app.assets.store import build_asset_content_url, resolve_contained_path
from app.auth.deps import AuthPrincipal
from app.db.database import Database
from app.errors import AppError
from app.jobs.artifacts import validate_slug_id


def _iso(dt: datetime) -> str:
    u = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return u.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _esc(t: str) -> str:
    return t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_str_list(raw: Any) -> list[str]:
    if not raw:
        return []
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    return []


_RESERVED_PARAM_KEYS: frozenset[str] = frozenset({
    "lora_voice_id",
    "adapter_zip_path",
    "_adapter_zip_path",
    "reference_audio",
})


def sanitize_voice_default_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Strip internal/reserved keys (including all underscore-prefixed keys) from voice params."""
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v
        for k, v in raw.items()
        if isinstance(k, str)
        and k.strip()
        and not k.startswith("_")
        and k not in _RESERVED_PARAM_KEYS
    }


def _parse_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(str(raw))
        if isinstance(parsed, dict):
            return sanitize_voice_default_params(parsed)
    return {}


def _clean_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    for raw in tags:
        if (c := raw.strip()[:40]) and c not in out:
            out.append(c)
        if len(out) >= 20:
            break
    return out


def _has_manage(principal: AuthPrincipal) -> bool:
    return principal.role == "owner" or "settings:manage" in principal.permissions


def _assert_non_viewer(principal: AuthPrincipal, action: str) -> None:
    if principal.role == "viewer":
        raise AppError(
            403, "permission_denied", f"Viewer role cannot {action}", error_type="permission_error"
        )


def _assert_writable(row: aiosqlite.Row, principal: AuthPrincipal) -> None:
    _assert_non_viewer(principal, "modify voices")
    oid = str(row["owner_user_id"]) if row["owner_user_id"] is not None else None
    own = (
        oid == principal.user_id
        if oid and principal.user_id
        else str(row["owner_username"]) == principal.subject
    )
    if not (own or _has_manage(principal)):
        raise AppError(
            403,
            "permission_denied",
            "Only owner or admin can modify this voice profile",
            error_type="permission_error",
        )


def _row_to_voice_dto(row: aiosqlite.Row) -> s.VoiceProfileDTO:
    ref_aid = str(row["reference_asset_id"]) if row["reference_asset_id"] else None
    prev_aid = str(row["preview_asset_id"]) if row["preview_asset_id"] else None
    return s.VoiceProfileDTO(
        id=str(row["id"]),
        name=str(row["name"]),
        description=str(row["description"] or ""),
        voice_type=cast(s.VoiceType, str(row["voice_type"])),
        model_id=str(row["model_id"]),
        base_voice=str(row["base_voice"]) if row["base_voice"] else None,
        language=str(row["language"] or "auto"),
        languages=_parse_str_list(row["languages_json"]),
        reference_asset_id=ref_aid,
        reference_asset_url=build_asset_content_url(ref_aid) if ref_aid else None,
        reference_text=str(row["reference_text"]) if row["reference_text"] is not None else None,
        design_prompt=str(row["design_prompt"]) if row["design_prompt"] is not None else None,
        default_params=_parse_dict(row["default_params_json"]),
        lora_status=cast(s.VoiceLoraStatus, str(row["lora_status"] or "none")),
        lora_size_bytes=int(row["lora_size_bytes"] or 0),
        lora_gdrive_relpath=str(row["lora_gdrive_relpath"]) if row["lora_gdrive_relpath"] else None,
        preview_asset_id=prev_aid,
        preview_asset_url=build_asset_content_url(prev_aid) if prev_aid else None,
        tags=_parse_str_list(row["tags_json"]),
        owner_user_id=str(row["owner_user_id"]) if row["owner_user_id"] else None,
        owner_username=str(row["owner_username"] or "admin"),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


class VoiceStore:
    """Instance-scoped SQLite store for custom voices and persistent LoRA adapter bundles."""

    def __init__(
        self,
        db: Database,
        adapters_dir: Path,
        *,
        max_adapter_bytes: int = 512 * 1024**2,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.db = db
        self.adapters_dir = adapters_dir
        self.max_adapter_bytes = max_adapter_bytes
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

    async def list_voices(
        self,
        *,
        model_id: str | None = None,
        language: str | None = None,
        voice_type: s.VoiceType | None = None,
        q: str | None = None,
    ) -> list[s.VoiceProfileDTO]:
        """List saved voice profiles (strictly read-only)."""
        wh, args = [], []
        if model_id and model_id.strip():
            wh.append("model_id = ?")
            args.append(model_id.strip())
        if voice_type:
            wh.append("voice_type = ?")
            args.append(voice_type)
        if q and (needle := q.strip()):
            pat = f"%{_esc(needle)}%"
            wh.append("(name LIKE ? ESCAPE '\\' OR description LIKE ? ESCAPE '\\' "
                      "OR tags_json LIKE ? ESCAPE '\\')")
            args.extend([pat, pat, pat])
        sql = "SELECT * FROM studio_voices"
        if wh:
            sql += " WHERE " + " AND ".join(wh)
        sql += " ORDER BY updated_at DESC, id ASC"
        async with self.db.connection() as conn:
            cur = await conn.execute(sql, tuple(args))
            rows = await cur.fetchall()
            await cur.close()
        items = [_row_to_voice_dto(r) for r in rows]
        if language and (lang := language.strip().lower()) and lang != "auto":
            items = [
                v for v in items
                if v.language.lower() in (lang, "auto")
                or any(x.lower() == lang for x in v.languages)
            ]
        return items

    async def get_voice(self, voice_id: str) -> s.VoiceProfileDTO | None:
        """Fetch one voice profile by ID (strictly read-only)."""
        validate_slug_id(voice_id, "voice_id")
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        return _row_to_voice_dto(row) if row is not None else None

    async def resolve_voice_for_synthesis(self, voice_ref: str | None) -> s.VoiceProfileDTO | None:
        """Resolve a custom voice profile if `voice_ref` matches a saved studio_voices.id."""
        cleaned = (voice_ref or "").strip()
        if not cleaned or not cleaned.startswith("voc_"):
            return None
        try:
            return await self.get_voice(cleaned)
        except AppError:
            return None

    async def create_voice(
        self, req: s.VoiceCreateRequest, principal: AuthPrincipal
    ) -> s.VoiceProfileDTO:
        _assert_non_viewer(principal, "create voice profiles")
        if req.voice_type == "cloned" and not req.reference_asset_id:
            raise AppError(
                400,
                "missing_reference_asset",
                "克隆音色必须绑定参考音频资产 (reference_asset_id)",
                param="reference_asset_id",
            )
        if req.voice_type == "designed" and not (req.design_prompt or "").strip():
            raise AppError(
                400,
                "missing_design_prompt",
                "文生音色必须填写音色描述 (design_prompt)",
                param="design_prompt",
            )
        if req.reference_asset_id:
            validate_slug_id(req.reference_asset_id, "reference_asset_id")
        if req.preview_asset_id:
            validate_slug_id(req.preview_asset_id, "preview_asset_id")
        vid = f"voc_{uuid.uuid4().hex[:14]}"
        now = _iso(self._clock())
        langs = _clean_tags(req.languages) or ([req.language] if req.language != "auto" else [])
        tags = _clean_tags(req.tags)
        async with self.db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO studio_voices (id, name, description, voice_type, model_id, "
                "base_voice, language, languages_json, reference_asset_id, reference_text, "
                "design_prompt, default_params_json, lora_storage_path, lora_gdrive_relpath, "
                "lora_size_bytes, lora_status, preview_asset_id, tags_json, owner_user_id, "
                "owner_username, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,0,'none',?,?,?,?,?,?)",
                (
                    vid, req.name.strip(), req.description.strip(), req.voice_type,
                    req.model_id.strip(), req.base_voice.strip() if req.base_voice else None,
                    req.language.strip() or "auto",
                    json.dumps(langs, ensure_ascii=False, separators=(",", ":")),
                    req.reference_asset_id, req.reference_text, req.design_prompt,
                    json.dumps(
                        sanitize_voice_default_params(req.default_params),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    req.preview_asset_id or req.reference_asset_id,
                    json.dumps(tags, ensure_ascii=False, separators=(",", ":")),
                    principal.user_id, principal.subject, now, now,
                ),
            )
            cur = await conn.execute("SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (vid,))
            row = await cur.fetchone()
            await cur.close()
        assert row is not None
        return _row_to_voice_dto(row)

    async def update_voice(
        self, voice_id: str, req: s.VoiceUpdateRequest, principal: AuthPrincipal
    ) -> s.VoiceProfileDTO:
        validate_slug_id(voice_id, "voice_id")
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    404, "voice_not_found", f"Voice '{voice_id}' not found",
                    error_type="not_found_error",
                )
            _assert_writable(row, principal)
            updates: list[str] = ["updated_at = ?"]
            params: list[Any] = [now]
            if req.name is not None:
                updates.append("name = ?")
                params.append(req.name.strip())
            if req.description is not None:
                updates.append("description = ?")
                params.append(req.description.strip())
            if req.model_id is not None:
                updates.append("model_id = ?")
                params.append(req.model_id.strip())
            if req.base_voice is not None:
                updates.append("base_voice = ?")
                params.append(req.base_voice.strip() or None)
            if req.language is not None:
                updates.append("language = ?")
                params.append(req.language.strip() or "auto")
            if req.languages is not None:
                updates.append("languages_json = ?")
                clean_langs = _clean_tags(req.languages)
                updates_val = json.dumps(clean_langs, ensure_ascii=False, separators=(",", ":"))
                params.append(updates_val)
            if req.reference_asset_id is not None:
                if req.reference_asset_id:
                    validate_slug_id(req.reference_asset_id, "reference_asset_id")
                updates.append("reference_asset_id = ?")
                params.append(req.reference_asset_id or None)
            if req.reference_text is not None:
                updates.append("reference_text = ?")
                params.append(req.reference_text)
            if req.design_prompt is not None:
                updates.append("design_prompt = ?")
                params.append(req.design_prompt)
            if req.default_params is not None:
                updates.append("default_params_json = ?")
                params.append(
                    json.dumps(
                        sanitize_voice_default_params(req.default_params),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            if req.preview_asset_id is not None:
                if req.preview_asset_id:
                    validate_slug_id(req.preview_asset_id, "preview_asset_id")
                updates.append("preview_asset_id = ?")
                params.append(req.preview_asset_id or None)
            if req.tags is not None:
                updates.append("tags_json = ?")
                params.append(
                    json.dumps(_clean_tags(req.tags), ensure_ascii=False, separators=(",", ":"))
                )
            params.append(voice_id)
            await conn.execute(
                f"UPDATE studio_voices SET {', '.join(updates)} WHERE id = ?", tuple(params)
            )
            cur2 = await conn.execute(
                "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
            )
            updated = await cur2.fetchone()
            await cur2.close()
        assert updated is not None
        return _row_to_voice_dto(updated)

    async def assert_writable(self, voice_id: str, principal: AuthPrincipal) -> s.VoiceProfileDTO:
        """Verify voice exists and caller is allowed to modify it (owner or settings:manage)."""
        validate_slug_id(voice_id, "voice_id")
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            raise AppError(
                404, "voice_not_found", f"Voice '{voice_id}' not found",
                error_type="not_found_error",
            )
        _assert_writable(row, principal)
        return _row_to_voice_dto(row)

    async def set_preview_asset(
        self, voice_id: str, asset_id: str, principal: AuthPrincipal | None = None
    ) -> None:
        validate_slug_id(voice_id, "voice_id")
        validate_slug_id(asset_id, "asset_id")
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            if principal is not None:
                cur = await conn.execute(
                    "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
                )
                row = await cur.fetchone()
                await cur.close()
                if row is None:
                    raise AppError(
                        404, "voice_not_found", f"Voice '{voice_id}' not found",
                        error_type="not_found_error",
                    )
                _assert_writable(row, principal)
            await conn.execute(
                "UPDATE studio_voices SET preview_asset_id = ?, updated_at = ? WHERE id = ?",
                (asset_id, now, voice_id),
            )

    async def set_lora_status(
        self,
        voice_id: str,
        *,
        lora_status: s.VoiceLoraStatus,
        model_id: str | None = None,
        lora_storage_path: str | None = None,
        lora_gdrive_relpath: str | None = None,
        lora_size_bytes: int | None = None,
        promote_to_finetuned: bool = False,
    ) -> None:
        validate_slug_id(voice_id, "voice_id")
        now = _iso(self._clock())
        cols = ["lora_status = ?", "updated_at = ?"]
        vals: list[Any] = [lora_status, now]
        if model_id is not None:
            cols.append("model_id = ?")
            vals.append(model_id)
        if lora_storage_path is not None:
            cols.append("lora_storage_path = ?")
            vals.append(lora_storage_path)
        if lora_gdrive_relpath is not None:
            cols.append("lora_gdrive_relpath = ?")
            vals.append(lora_gdrive_relpath)
        if lora_size_bytes is not None:
            cols.append("lora_size_bytes = ?")
            vals.append(int(lora_size_bytes))
        if promote_to_finetuned:
            cols.append("voice_type = 'finetuned'")
        vals.append(voice_id)
        async with self.db.write_transaction() as conn:
            await conn.execute(
                f"UPDATE studio_voices SET {', '.join(cols)} WHERE id = ?", tuple(vals)
            )

    async def save_adapter_zip(self, voice_id: str, payload: bytes) -> tuple[str, int]:
        """Atomically persist a fine-tuned LoRA adapter zip archive on VPS."""
        validate_slug_id(voice_id, "voice_id")
        if not payload:
            raise AppError(400, "empty_adapter", "LoRA adapter payload is empty")
        if len(payload) > self.max_adapter_bytes:
            raise AppError(413, "adapter_too_large", "LoRA adapter exceeds configured size limit")
        await asyncio.to_thread(self.adapters_dir.mkdir, parents=True, exist_ok=True)
        rel_name = f"{voice_id}.zip"
        target = resolve_contained_path(self.adapters_dir, rel_name)
        tmp = resolve_contained_path(
            self.adapters_dir, f"tmp_{voice_id}_{uuid.uuid4().hex[:8]}.zip.part"
        )

        def _write() -> None:
            try:
                tmp.write_bytes(payload)
                tmp.replace(target)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)
                raise

        await asyncio.to_thread(_write)
        return rel_name, len(payload)

    async def resolve_adapter_zip(self, voice_id: str) -> Path | None:
        """Return local path to archived LoRA adapter zip if ready and present (read-only)."""
        validate_slug_id(voice_id, "voice_id")
        async with self.db.connection() as conn:
            cur = await conn.execute(
                "SELECT lora_status, lora_storage_path FROM studio_voices WHERE id = ? LIMIT 1",
                (voice_id,),
            )
            row = await cur.fetchone()
            await cur.close()
        if row is None or str(row["lora_status"]) != "ready" or not row["lora_storage_path"]:
            return None
        path = resolve_contained_path(self.adapters_dir, str(row["lora_storage_path"]))
        return path if await asyncio.to_thread(path.is_file) else None

    async def delete_voice(self, voice_id: str, principal: AuthPrincipal) -> None:
        validate_slug_id(voice_id, "voice_id")
        adapter_rel: str | None = None
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM studio_voices WHERE id = ? LIMIT 1", (voice_id,)
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    404, "voice_not_found", f"Voice '{voice_id}' not found",
                    error_type="not_found_error",
                )
            _assert_writable(row, principal)
            ft_cur = await conn.execute(
                "SELECT id FROM voice_finetune_jobs "
                "WHERE voice_id = ? AND status NOT IN ('succeeded', 'failed', 'canceled') LIMIT 1",
                (voice_id,),
            )
            active_ft = await ft_cur.fetchone()
            await ft_cur.close()
            if active_ft is not None:
                raise AppError(
                    409,
                    "voice_finetune_active",
                    "该音色存在进行中的 LoRA 微调任务，请先取消微调后再删除音色。",
                    error_type="conflict_error",
                )
            adapter_rel = str(row["lora_storage_path"]) if row["lora_storage_path"] else None
            await conn.execute("DELETE FROM studio_voices WHERE id = ?", (voice_id,))
        if adapter_rel:
            with contextlib.suppress(Exception):
                ap = resolve_contained_path(self.adapters_dir, adapter_rel)
                await asyncio.to_thread(ap.unlink, missing_ok=True)
