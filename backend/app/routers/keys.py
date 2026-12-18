"""Admin API key and runtime secret vault management router."""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import urlencode, urlsplit

import aiosqlite
import httpx
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import RedirectResponse

from app import schemas as S
from app.auth.crypto import generate_api_key
from app.auth.deps import (
    AuthPrincipal,
    db_fetch_all,
    parse_scope_ids_json,
    publish_event,
    require_any_permission,
    require_permission,
)
from app.auth.secrets_vault import get_runtime_secrets_summary, update_runtime_secrets
from app.db.database import Database, is_iso_expired, utc_now_iso
from app.errors import AppError, redact_secrets

router = APIRouter(prefix="/api/admin/keys", tags=["keys"])

_KEY_COLS = (
    "id, name, key_prefix, rpm_limit, created_at, last_used_at, expires_at, revoked_at, "
    "allowed_runtime_ids_json, allowed_models_json, allowed_workflows_json"
)


def _dump_scope_ids(ids: list[str] | None) -> str | None:
    if ids is None:
        return None
    return json.dumps(ids, separators=(",", ":"), ensure_ascii=False)


def _is_scoped(
    runtime_ids: list[str] | None,
    models: list[str] | None,
    workflows: list[str] | None,
) -> bool:
    return runtime_ids is not None or models is not None or workflows is not None


class RuntimeSecretsUpdateRequest(S.StudioModel):
    """Request body for updating encrypted runtime provider tokens."""

    hf_token: str | None = None
    civitai_token: str | None = None
    rclone_gdrive_conf: str | None = None


def _session_secret(request: Request) -> str:
    if direct := getattr(request.app.state, "session_secret", ""):
        return str(direct)
    return str(getattr(getattr(request.app.state, "settings", None), "session_secret", "") or "")


def _compute_status(
    revoked_at: str | None, expires_at: str | None, *, now: datetime
) -> S.ApiKeyStatus:
    if revoked_at is not None:
        return "revoked"
    if is_iso_expired(expires_at, now=now):
        return "expired"
    return "active"


def _to_dto(
    row: aiosqlite.Row,
    *,
    revoked_at_override: str | None = None,
    now: datetime | None = None,
) -> S.ApiKeyDTO:
    revoked_raw = revoked_at_override if revoked_at_override is not None else row["revoked_at"]
    revoked_str = str(revoked_raw) if revoked_raw is not None else None
    expires_raw = row["expires_at"]
    expires_str = str(expires_raw) if expires_raw is not None else None
    ref_now = now if now is not None else datetime.now(UTC)
    status = _compute_status(revoked_str, expires_str, now=ref_now)
    allowed_runtime_ids = parse_scope_ids_json(row["allowed_runtime_ids_json"])
    allowed_models = parse_scope_ids_json(row["allowed_models_json"])
    allowed_workflows = parse_scope_ids_json(row["allowed_workflows_json"])
    return S.ApiKeyDTO(
        id=str(row["id"]), name=str(row["name"]), key_prefix=str(row["key_prefix"]),
        rpm_limit=int(row["rpm_limit"]), created_at=str(row["created_at"]),
        last_used_at=str(row["last_used_at"]) if row["last_used_at"] is not None else None,
        expires_at=expires_str, revoked_at=revoked_str, status=status, is_active=status == "active",
        allowed_runtime_ids=allowed_runtime_ids,
        allowed_models=allowed_models,
        allowed_workflows=allowed_workflows,
        is_scoped=_is_scoped(allowed_runtime_ids, allowed_models, allowed_workflows),
    )


@router.get("/secrets")
async def get_runtime_secrets(
    request: Request,
    _: AuthPrincipal = Depends(require_any_permission("keys:manage", "settings:manage")),
) -> dict[str, Any]:
    """Return masked runtime secret status without writing to the database."""
    return await get_runtime_secrets_summary(
        cast(Database, request.app.state.db), _session_secret(request)
    )


@router.put("/secrets")
async def put_runtime_secrets(
    body: RuntimeSecretsUpdateRequest, request: Request,
    _: AuthPrincipal = Depends(require_any_permission("keys:manage", "settings:manage")),
) -> dict[str, Any]:
    """Update encrypted runtime secrets and emit a redacted secrets.updated event."""
    try:
        summary = await update_runtime_secrets(
            cast(Database, request.app.state.db), _session_secret(request),
            hf_token=body.hf_token,
            civitai_token=body.civitai_token,
            rclone_gdrive_conf=body.rclone_gdrive_conf,
        )
    except ValueError as exc:
        raise AppError(
            status_code=400,
            code="invalid_rclone_config",
            message=str(exc),
            param="rclone_gdrive_conf",
        ) from exc
    await publish_event(
        request, "secrets.updated",
        {
            k: summary[k]
            for k in (
                "hf_token_configured",
                "civitai_token_configured",
                "rclone_gdrive_configured",
                "updated_at",
            )
        },
    )
    return summary


_GDRIVE_OAUTH_CALLBACK_PATH = "/api/admin/keys/gdrive-oauth/callback"
_GDRIVE_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GDRIVE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GDRIVE_OAUTH_SCOPE = "https://www.googleapis.com/auth/drive"
_GDRIVE_OAUTH_TTL_SEC = 600
_GDRIVE_OAUTH_MAX_PENDING = 32


def _pending_oauth_store(request: Request) -> dict[str, dict[str, Any]]:
    store = getattr(request.app.state, "gdrive_oauth_pending", None)
    if not isinstance(store, dict):
        store = {}
        request.app.state.gdrive_oauth_pending = store
    now = time.monotonic()
    expired = [k for k, v in store.items() if float(v.get("expires_at") or 0.0) <= now]
    for k in expired:
        store.pop(k, None)
    return store


def _validate_oauth_redirect_uri(request: Request, raw_uri: str) -> str:
    uri = raw_uri.strip()
    parts = urlsplit(uri)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise AppError(400, "invalid_redirect_uri", "回调地址必须是有效的 http(s) URL。")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise AppError(400, "invalid_redirect_uri", "回调地址不能包含查询参数、锚点或用户信息。")
    if parts.path != _GDRIVE_OAUTH_CALLBACK_PATH:
        raise AppError(
            400,
            "invalid_redirect_uri",
            f"回调路径必须为 {_GDRIVE_OAUTH_CALLBACK_PATH}。",
        )
    allowed_hosts = {
        h.strip().lower()
        for h in (
            request.url.netloc,
            request.headers.get("x-forwarded-host", "").split(",")[0],
            request.headers.get("host", ""),
        )
        if h and h.strip()
    }
    if parts.netloc.lower() not in allowed_hosts:
        raise AppError(
            400,
            "invalid_redirect_uri",
            "回调地址域名必须与当前访问的控制台站点一致。",
        )
    return uri


def _pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _principal_owner_key(principal: AuthPrincipal) -> str:
    return str(principal.user_id or principal.subject or "admin")


@router.post("/gdrive-oauth/start", response_model=S.GDriveOAuthStartResponseDTO)
async def start_gdrive_oauth(
    body: S.GDriveOAuthStartRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_any_permission("keys:manage", "settings:manage")),
) -> S.GDriveOAuthStartResponseDTO:
    """Initiate a PKCE-protected 1-click Google Drive OAuth 2.0 Web flow."""
    client_id = body.client_id.strip()
    client_secret = body.client_secret.strip()
    if not client_id or not client_secret:
        raise AppError(400, "invalid_rclone_config", "请填写完整的 Client ID 与 Client Secret。")
    redirect_uri = _validate_oauth_redirect_uri(request, body.redirect_uri)
    root_folder_id = (body.root_folder_id or "").strip() or None

    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = _pkce_s256(verifier)

    store = _pending_oauth_store(request)
    if len(store) >= _GDRIVE_OAUTH_MAX_PENDING:
        oldest = min(store.items(), key=lambda kv: float(kv[1].get("expires_at") or 0.0))[0]
        store.pop(oldest, None)
    store[state] = {
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "root_folder_id": root_folder_id,
        "code_verifier": verifier,
        "owner_key": _principal_owner_key(principal),
        "expires_at": time.monotonic() + _GDRIVE_OAUTH_TTL_SEC,
    }
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": _GDRIVE_OAUTH_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    return S.GDriveOAuthStartResponseDTO(
        auth_url=f"{_GDRIVE_OAUTH_AUTH_URL}?{urlencode(params)}",
        redirect_uri=redirect_uri,
        expires_in_sec=_GDRIVE_OAUTH_TTL_SEC,
    )


@router.get("/gdrive-oauth/callback")
async def gdrive_oauth_callback(
    request: Request,
    state: str = Query(default=""),
    code: str = Query(default=""),
    error: str = Query(default=""),
    principal: AuthPrincipal = Depends(require_any_permission("keys:manage", "settings:manage")),
) -> RedirectResponse:
    """Exchange Google OAuth authorization code for a permanent refresh_token and save to vault."""
    def _err_redirect(reason: str) -> RedirectResponse:
        safe = redact_secrets(reason).strip()[:160]
        return RedirectResponse(
            url=f"/connect?{urlencode({'gdrive_oauth': 'error', 'reason': safe})}",
            status_code=302,
        )

    store = _pending_oauth_store(request)
    pending = store.pop(state.strip(), None) if state.strip() else None
    if pending is None:
        return _err_redirect("授权会话已过期或无效，请回到连接页重新点击一键授权。")
    if pending.get("owner_key") != _principal_owner_key(principal):
        return _err_redirect("当前登录账号与发起授权的账号不一致，已拒绝写入。")
    if error:
        return _err_redirect(f"Google 授权未完成：{error}")
    if not code.strip():
        return _err_redirect("Google 回调缺少授权码（code），请重试。")

    token_url = str(
        getattr(request.app.state, "gdrive_oauth_token_url", "") or _GDRIVE_OAUTH_TOKEN_URL
    )
    transport = getattr(request.app.state, "gdrive_oauth_http_transport", None)
    try:
        async with httpx.AsyncClient(timeout=20.0, transport=transport) as client:
            resp = await client.post(
                token_url,
                data={
                    "code": code.strip(),
                    "client_id": str(pending["client_id"]),
                    "client_secret": str(pending["client_secret"]),
                    "redirect_uri": str(pending["redirect_uri"]),
                    "code_verifier": str(pending["code_verifier"]),
                    "grant_type": "authorization_code",
                },
                headers={"Accept": "application/json"},
            )
    except Exception as exc:
        return _err_redirect(f"请求 Google Token 接口失败：{exc}")

    if resp.status_code != 200:
        detail = ""
        try:
            err_body = resp.json()
            if isinstance(err_body, dict):
                detail = str(
                    err_body.get("error_description") or err_body.get("error") or ""
                ).strip()
        except Exception:
            detail = resp.text.strip()[:120]
        return _err_redirect(
            f"换取 Google OAuth Token 失败 (HTTP {resp.status_code})"
            + (f"：{detail}" if detail else "")
        )

    try:
        tok_data = resp.json()
    except Exception:
        return _err_redirect("Google Token 接口返回了无效 JSON。")
    if not isinstance(tok_data, dict):
        return _err_redirect("Google Token 接口返回结构异常。")

    refresh_token = str(tok_data.get("refresh_token") or "").strip()
    access_token = str(tok_data.get("access_token") or "").strip()
    if not refresh_token:
        return _err_redirect(
            "Google 未返回 refresh_token：请确认已将 OAuth 应用设为 Production，或先在 Google "
            "账号权限页移除旧授权后重试。"
        )
    expires_in = int(tok_data.get("expires_in") or 3600)
    expiry_iso = (
        datetime.now(UTC) + timedelta(seconds=max(60, expires_in))
    ).isoformat().replace("+00:00", "Z")
    payload_obj: dict[str, Any] = {
        "client_id": str(pending["client_id"]),
        "client_secret": str(pending["client_secret"]),
        "access_token": access_token,
        "token_type": str(tok_data.get("token_type") or "Bearer"),
        "refresh_token": refresh_token,
        "expiry": expiry_iso,
    }
    if pending.get("root_folder_id"):
        payload_obj["root_folder_id"] = str(pending["root_folder_id"])

    summary = await update_runtime_secrets(
        cast(Database, request.app.state.db),
        _session_secret(request),
        rclone_gdrive_conf=json.dumps(payload_obj, separators=(",", ":"), ensure_ascii=False),
    )
    await publish_event(
        request,
        "secrets.updated",
        {
            k: summary[k]
            for k in (
                "hf_token_configured",
                "civitai_token_configured",
                "rclone_gdrive_configured",
                "updated_at",
            )
        },
    )
    return RedirectResponse(url="/connect?gdrive_oauth=success", status_code=302)


@router.get("", response_model=list[S.ApiKeyDTO])
async def list_api_keys(
    request: Request, _: AuthPrincipal = Depends(require_permission("keys:manage"))
) -> list[S.ApiKeyDTO]:
    """List all API keys without exposing hashes, plaintext secrets, or mutating SQLite."""
    rows = await db_fetch_all(
        cast(Database, request.app.state.db),
        f"SELECT {_KEY_COLS} FROM api_keys ORDER BY created_at DESC",
    )
    now_dt = datetime.now(UTC)
    return [_to_dto(row, now=now_dt) for row in rows]


@router.post("", response_model=S.ApiKeyCreateResponseDTO, status_code=201)
async def create_api_key(
    body: S.ApiKeyCreateRequest, request: Request,
    _: AuthPrincipal = Depends(require_permission("keys:manage")),
) -> S.ApiKeyCreateResponseDTO:
    """Create an inference API key with optional TTL and runtime/model/workflow scopes."""
    db = cast(Database, request.app.state.db)
    plaintext_key, key_prefix, key_hash = generate_api_key()
    now_dt = datetime.now(UTC)
    key_id = str(uuid.uuid4())
    created_at = now_dt.isoformat().replace("+00:00", "Z")
    expires_at = (
        (now_dt + timedelta(hours=body.expires_in_hours)).isoformat().replace("+00:00", "Z")
        if body.expires_in_hours is not None
        else None
    )
    allowed_rids = body.allowed_runtime_ids
    allowed_models = body.allowed_models
    allowed_workflows = body.allowed_workflows
    scoped = _is_scoped(allowed_rids, allowed_models, allowed_workflows)
    async with db.write_transaction() as conn:
        await conn.execute(
            "INSERT INTO api_keys "
            "(id, name, key_prefix, key_hash, rpm_limit, created_at, expires_at, "
            "allowed_runtime_ids_json, allowed_models_json, allowed_workflows_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key_id, body.name, key_prefix, key_hash, body.rpm_limit, created_at, expires_at,
                _dump_scope_ids(allowed_rids),
                _dump_scope_ids(allowed_models),
                _dump_scope_ids(allowed_workflows),
            ),
        )
    await publish_event(
        request, "api_key.created",
        {
            "id": key_id,
            "name": body.name,
            "key_prefix": key_prefix,
            "expires_at": expires_at,
            "is_scoped": scoped,
        },
    )
    dto = S.ApiKeyDTO(
        id=key_id, name=body.name, key_prefix=key_prefix, rpm_limit=body.rpm_limit,
        created_at=created_at, last_used_at=None, expires_at=expires_at,
        revoked_at=None, status="active", is_active=True,
        allowed_runtime_ids=allowed_rids,
        allowed_models=allowed_models,
        allowed_workflows=allowed_workflows,
        is_scoped=scoped,
    )
    return S.ApiKeyCreateResponseDTO(key=dto, plaintext_key=plaintext_key)


@router.patch("/{key_id}", response_model=S.ApiKeyDTO)
async def update_api_key(
    key_id: str,
    body: S.ApiKeyUpdateRequest,
    request: Request,
    _: AuthPrincipal = Depends(require_permission("keys:manage")),
) -> S.ApiKeyDTO:
    """Update an existing non-revoked API key's metadata, TTL, or access scope allow-lists."""
    db = cast(Database, request.app.state.db)
    fields = body.model_fields_set
    if "name" in fields and (body.name is None or not body.name.strip()):
        raise AppError(400, "invalid_key_name", "密钥名称不能为空。", param="name")
    if "rpm_limit" in fields and body.rpm_limit is None:
        raise AppError(400, "invalid_rpm_limit", "限流 (RPM) 不能为空。", param="rpm_limit")

    now_dt = datetime.now(UTC)
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            f"SELECT {_KEY_COLS} FROM api_keys WHERE id = ? LIMIT 1", (key_id,)
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            raise AppError(404, "not_found", "API key not found", error_type="not_found_error")
        if row["revoked_at"] is not None:
            raise AppError(
                409, "key_revoked",
                "已吊销的 API 密钥不可修改权限，请新建密钥。",
                error_type="conflict_error",
            )
        next_name = body.name.strip() if ("name" in fields and body.name is not None) else str(row["name"])  # noqa: E501
        next_rpm = int(body.rpm_limit) if ("rpm_limit" in fields and body.rpm_limit is not None) else int(row["rpm_limit"])  # noqa: E501
        if "expires_in_hours" in fields:
            next_expires: str | None = (
                (now_dt + timedelta(hours=body.expires_in_hours))
                .isoformat()
                .replace("+00:00", "Z")
                if body.expires_in_hours is not None
                else None
            )
        else:
            next_expires = str(row["expires_at"]) if row["expires_at"] is not None else None
        next_rids_json = (
            _dump_scope_ids(body.allowed_runtime_ids)
            if "allowed_runtime_ids" in fields
            else row["allowed_runtime_ids_json"]
        )
        next_models_json = (
            _dump_scope_ids(body.allowed_models)
            if "allowed_models" in fields
            else row["allowed_models_json"]
        )
        next_workflows_json = (
            _dump_scope_ids(body.allowed_workflows)
            if "allowed_workflows" in fields
            else row["allowed_workflows_json"]
        )
        await conn.execute(
            "UPDATE api_keys SET name = ?, rpm_limit = ?, expires_at = ?, "
            "allowed_runtime_ids_json = ?, allowed_models_json = ?, allowed_workflows_json = ? "
            "WHERE id = ?",
            (
                next_name, next_rpm, next_expires,
                next_rids_json, next_models_json, next_workflows_json, key_id,
            ),
        )
        cur2 = await conn.execute(
            f"SELECT {_KEY_COLS} FROM api_keys WHERE id = ? LIMIT 1", (key_id,)
        )
        updated_row = await cur2.fetchone()
        await cur2.close()
    assert updated_row is not None
    dto = _to_dto(updated_row, now=now_dt)
    await publish_event(
        request, "api_key.updated",
        {
            "id": dto.id,
            "name": dto.name,
            "key_prefix": dto.key_prefix,
            "expires_at": dto.expires_at,
            "is_scoped": dto.is_scoped,
        },
    )
    return dto


@router.post("/prune", response_model=S.ApiKeyPruneResponseDTO)
async def prune_inactive_api_keys(
    request: Request, _: AuthPrincipal = Depends(require_permission("keys:manage"))
) -> S.ApiKeyPruneResponseDTO:
    """Permanently remove all revoked or expired API key records."""
    db = cast(Database, request.app.state.db)
    now_dt = datetime.now(UTC)
    deleted_ids: list[str] = []
    async with db.write_transaction() as conn:
        cur = await conn.execute("SELECT id, revoked_at, expires_at FROM api_keys")
        rows = await cur.fetchall()
        await cur.close()
        for row in rows:
            rev = str(row["revoked_at"]) if row["revoked_at"] is not None else None
            exp = str(row["expires_at"]) if row["expires_at"] is not None else None
            if _compute_status(rev, exp, now=now_dt) != "active":
                deleted_ids.append(str(row["id"]))
        if deleted_ids:
            placeholders = ",".join("?" for _ in deleted_ids)
            await conn.execute(
                f"DELETE FROM api_keys WHERE id IN ({placeholders})", tuple(deleted_ids)
            )
    if deleted_ids:
        await publish_event(
            request, "api_key.pruned",
            {"deleted_count": len(deleted_ids), "deleted_ids": deleted_ids},
        )
    return S.ApiKeyPruneResponseDTO(deleted_count=len(deleted_ids), deleted_ids=deleted_ids)


@router.delete("/{key_id}/record", response_model=S.ApiKeyDeleteResponseDTO)
async def delete_api_key_record(
    key_id: str, request: Request, _: AuthPrincipal = Depends(require_permission("keys:manage"))
) -> S.ApiKeyDeleteResponseDTO:
    """Permanently delete a single revoked or expired API key record."""
    db = cast(Database, request.app.state.db)
    now_dt = datetime.now(UTC)
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            f"SELECT {_KEY_COLS} FROM api_keys WHERE id = ? LIMIT 1", (key_id,)
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            raise AppError(404, "not_found", "API key not found", error_type="not_found_error")
        rev = str(row["revoked_at"]) if row["revoked_at"] is not None else None
        exp = str(row["expires_at"]) if row["expires_at"] is not None else None
        if _compute_status(rev, exp, now=now_dt) == "active":
            raise AppError(
                409, "key_still_active",
                "只能删除已吊销或已过期的 API 密钥记录，请先吊销该密钥。",
                error_type="conflict_error",
            )
        await conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
    await publish_event(
        request, "api_key.deleted",
        {"id": key_id, "name": str(row["name"]), "key_prefix": str(row["key_prefix"])},
    )
    return S.ApiKeyDeleteResponseDTO(deleted=True, id=key_id)


@router.delete("/{key_id}", response_model=S.ApiKeyDTO)
async def revoke_api_key(
    key_id: str, request: Request, _: AuthPrincipal = Depends(require_permission("keys:manage"))
) -> S.ApiKeyDTO:
    """Revoke an existing API key by setting revoked_at."""
    db = cast(Database, request.app.state.db)
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            f"SELECT {_KEY_COLS} FROM api_keys WHERE id = ? LIMIT 1",
            (key_id,),
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            raise AppError(404, "not_found", "API key not found", error_type="not_found_error")
        revoked_at = str(row["revoked_at"] or utc_now_iso())
        if row["revoked_at"] is None:
            await conn.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ?", (revoked_at, key_id)
            )
    await publish_event(
        request, "api_key.revoked",
        {"id": key_id, "name": str(row["name"]), "key_prefix": str(row["key_prefix"])},
    )
    return _to_dto(row, revoked_at_override=revoked_at)
