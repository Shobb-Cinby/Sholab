"""Authentication, health check, and admin settings router."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import cast

from fastapi import APIRouter, Depends, Request, Response

from app import __version__
from app import schemas as S
from app.auth import crypto
from app.auth.deps import (
    AuthPrincipal,
    db_exec,
    db_fetch_all,
    db_fetch_one,
    is_trusted_proxy_client,
    parse_permissions_json,
    publish_event,
    require_admin,
    require_permission,
    trusted_forwarded_proto,
)
from app.auth.rate_limit import LoginRateLimiter
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.errors import AppError

router = APIRouter(tags=["auth"])
_INT_KEYS: tuple[str, ...] = (
    "max_concurrent_gpus",
    "default_idle_timeout_sec",
    "hard_session_ceiling_sec",
    "default_provision_max_retries",
    "default_provision_retry_interval_sec",
)
_STR_RETRY_MODE_KEY = "default_provision_retry_mode"
_ALL_SETTINGS_KEYS: tuple[str, ...] = (*_INT_KEYS, _STR_RETRY_MODE_KEY)

def _parse_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cand = raw.strip()
    if not cand:
        return None
    if cand.startswith("[") and cand.endswith("]"):
        cand = cand[1:-1]
    try:
        return ipaddress.ip_address(cand)
    except ValueError:
        return None


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client is not None and request.client.host else "unknown"
    if not is_trusted_proxy_client(request):
        return peer
    settings = cast(Settings | None, getattr(request.app.state, "settings", None))
    if settings is not None and settings.trust_cloudflare_headers:
        cf_raw = request.headers.get("cf-connecting-ip", "").strip()
        if (cf_ip := _parse_ip(cf_raw)) is not None and not cf_ip.is_loopback:
            return str(cf_ip)
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        for hop in reversed(hops):
            if (ip_obj := _parse_ip(hop)) is not None and not ip_obj.is_loopback:
                return str(ip_obj)
    return peer


def _cookie_secure(request: Request, settings: Settings) -> bool:
    return bool(
        settings.cookie_secure
        or request.url.scheme == "https"
        or trusted_forwarded_proto(request) == "https"
    )

async def load_effective_settings(db: Database, settings: Settings) -> S.AdminSettingsDTO:
    """Load effective admin settings by merging settings_kv overrides onto static config."""
    vals: dict[str, int] = {k: int(getattr(settings, k)) for k in _INT_KEYS}
    retry_mode: S.ProvisionRetryMode = settings.default_provision_retry_mode
    ph = ",".join("?" for _ in _ALL_SETTINGS_KEYS)
    for row in await db_fetch_all(
        db, f"SELECT key, value_json FROM settings_kv WHERE key IN ({ph})", _ALL_SETTINGS_KEYS
    ):
        key = str(row["key"])
        try:
            parsed = json.loads(str(row["value_json"]))
        except json.JSONDecodeError:
            continue
        if key in vals and isinstance(parsed, int) and not isinstance(parsed, bool):
            vals[key] = parsed
        elif key == _STR_RETRY_MODE_KEY and parsed in ("fixed_count", "until_success"):
            retry_mode = cast(S.ProvisionRetryMode, parsed)
    return S.AdminSettingsDTO(
        max_concurrent_gpus=vals["max_concurrent_gpus"],
        default_idle_timeout_sec=vals["default_idle_timeout_sec"],
        hard_session_ceiling_sec=vals["hard_session_ceiling_sec"],
        default_provision_retry_mode=retry_mode,
        default_provision_max_retries=max(0, min(500, vals["default_provision_max_retries"])),
        default_provision_retry_interval_sec=max(
            5, min(120, vals["default_provision_retry_interval_sec"])
        ),
        driver_mode=settings.driver_mode,
        public_base_url=settings.public_base_url,
    )

def _me_dto(
    username: str, user_id: str | None, display_name: str | None,
    role: S.UserRole, permissions: list[S.Permission], effective: S.AdminSettingsDTO,
) -> S.AdminMeDTO:
    return S.AdminMeDTO(
        authenticated=True, username=username, user_id=user_id,
        display_name=display_name, role=role, permissions=permissions, settings=effective,
    )

@router.get("/healthz", response_model=S.HealthzDTO)
async def healthz(request: Request) -> S.HealthzDTO:
    """Return service health with a strictly read-only database probe."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    return S.HealthzDTO(
        status="ok", driver_mode=settings.driver_mode,
        db_ok=await db.check_health(), version=__version__,
    )

@router.post("/api/auth/login", response_model=S.AdminMeDTO)
async def login(body: S.LoginRequest, request: Request, response: Response) -> S.AdminMeDTO:
    """Authenticate an account from `users` (with bootstrap owner fallback) and set cookie."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    limiter = cast(LoginRateLimiter, request.app.state.login_limiter)
    admin_pw_hash = cast(str, request.app.state.admin_password_hash)
    ip = _client_ip(request)
    blocked, retry_after = limiter.is_blocked(ip)
    if blocked:
        raise AppError(
            429, "rate_limit_exceeded", "Too many failed login attempts",
            error_type="rate_limit_error", headers={"Retry-After": str(retry_after)},
        )
    user_row = await db_fetch_one(
        db, "SELECT * FROM users WHERE username = ? LIMIT 1", (body.username,)
    )
    user_id: str | None = None
    display_name: str | None = None
    role: S.UserRole = "owner"
    permissions = list(S.ALL_PERMISSIONS)
    login_subject, ok = settings.admin_username, False
    if user_row is not None:
        stored_hash = str(user_row["password_hash"])
        pw_ok = await asyncio.to_thread(crypto.verify_password, body.password, stored_hash)
        if bool(user_row["is_active"]) and pw_ok:
            ok = True
            user_id, login_subject = str(user_row["id"]), str(user_row["username"])
            display_name = str(user_row["display_name"]) if user_row["display_name"] else None
            role = cast(S.UserRole, str(user_row["role"]))
            permissions = parse_permissions_json(str(user_row["permissions_json"]), role=role)
    else:
        name_ok = crypto.constant_time_equals(body.username, settings.admin_username)
        pw_ok = await asyncio.to_thread(crypto.verify_password, body.password, admin_pw_hash)
        ok = name_ok and pw_ok
    if not ok:
        limiter.record_failure(ip)
        raise AppError(
            401, "invalid_credentials", "Invalid username or password",
            error_type="authentication_error",
        )
    raw_token, token_hash = crypto.generate_session_token()
    now = datetime.now(UTC)
    created_at = now.isoformat().replace("+00:00", "Z")
    expires_at = (
        (now + timedelta(seconds=settings.session_ttl_sec)).isoformat().replace("+00:00", "Z")
    )
    revoked_cutoff = (now - timedelta(days=7)).isoformat().replace("+00:00", "Z")
    async with db.write_transaction() as conn:
        if user_id is not None:
            cur = await conn.execute(
                "SELECT id, username, display_name, role, permissions_json, is_active "
                "FROM users WHERE id = ? LIMIT 1",
                (user_id,),
            )
            fresh = await cur.fetchone()
            await cur.close()
            if fresh is None or not bool(fresh["is_active"]):
                raise AppError(
                    401, "invalid_credentials", "Invalid username or password",
                    error_type="authentication_error",
                )
            login_subject = str(fresh["username"])
            display_name = str(fresh["display_name"]) if fresh["display_name"] else None
            role = cast(S.UserRole, str(fresh["role"]))
            permissions = parse_permissions_json(str(fresh["permissions_json"]), role=role)
        else:
            cur = await conn.execute(
                "SELECT id, is_active FROM users WHERE username = ? LIMIT 1", (login_subject,)
            )
            boot_row = await cur.fetchone()
            await cur.close()
            if boot_row is not None:
                if not bool(boot_row["is_active"]):
                    raise AppError(
                        401, "invalid_credentials", "Invalid username or password",
                        error_type="authentication_error",
                    )
                user_id = str(boot_row["id"])
        await conn.execute(
            "DELETE FROM admin_sessions WHERE expires_at <= ? "
            "OR (revoked_at IS NOT NULL AND revoked_at <= ?)",
            (created_at, revoked_cutoff),
        )
        await conn.execute(
            "INSERT INTO admin_sessions (id, token_hash, username, user_id, ip_address, "
            "user_agent, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), token_hash, login_subject, user_id, ip,
             request.headers.get("user-agent"), created_at, expires_at),
        )
        if user_id is not None:
            await conn.execute("UPDATE users SET last_login_at=? WHERE id=?", (created_at, user_id))
    limiter.reset(ip)
    is_secure = _cookie_secure(request, settings)
    response.set_cookie(
        key=settings.cookie_name, value=raw_token, httponly=True,
        samesite="lax", secure=is_secure, path="/", max_age=settings.session_ttl_sec,
    )
    eff = await load_effective_settings(db, settings)
    return _me_dto(login_subject, user_id, display_name, role, permissions, eff)

@router.post("/api/auth/logout")
async def logout(
    request: Request, response: Response, _: AuthPrincipal = Depends(require_admin)
) -> dict[str, bool]:
    """Revoke the current admin session and clear the session cookie."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    if raw_token := request.cookies.get(settings.cookie_name):
        sql = "UPDATE admin_sessions SET revoked_at=? WHERE token_hash=? AND revoked_at IS NULL"
        await db_exec(db, sql, (utc_now_iso(), crypto.sha256_hex(raw_token)))
    response.delete_cookie(
        key=settings.cookie_name, path="/", httponly=True,
        samesite="lax", secure=_cookie_secure(request, settings),
    )
    return {"ok": True}

@router.get("/api/auth/me", response_model=S.AdminMeDTO)
async def auth_me(
    request: Request, principal: AuthPrincipal = Depends(require_admin)
) -> S.AdminMeDTO:
    """Return current authenticated user profile, permissions, and effective settings."""
    eff = await load_effective_settings(
        cast(Database, request.app.state.db), cast(Settings, request.app.state.settings)
    )
    return _me_dto(
        principal.subject, principal.user_id, principal.display_name,
        principal.role, principal.permissions, eff,
    )

@router.post("/api/auth/change-password")
async def change_password(
    body: S.ChangePasswordRequest, request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, bool]:
    """Allow the logged-in user to change their own password and revoke other sessions."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    col, val = (
        ("id", principal.user_id)
        if principal.user_id is not None else ("username", principal.subject)
    )
    row = await db_fetch_one(
        db, f"SELECT id, username, password_hash FROM users WHERE {col} = ? LIMIT 1", (val,)
    )
    if row is None or not await asyncio.to_thread(
        crypto.verify_password, body.current_password, str(row["password_hash"])
    ):
        raise AppError(400, "invalid_current_password", "当前密码不正确", param="current_password")
    new_hash = await asyncio.to_thread(crypto.hash_password, body.new_password)
    now_iso = utc_now_iso()
    target_user_id, target_username = str(row["id"]), str(row["username"])
    raw_token = request.cookies.get(settings.cookie_name) or ""
    cur_hash = crypto.sha256_hex(raw_token) if raw_token else ""
    async with db.write_transaction() as conn:
        await conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now_iso, target_user_id),
        )
        await conn.execute(
            "UPDATE admin_sessions SET revoked_at = ? "
            "WHERE revoked_at IS NULL AND token_hash != ? AND (user_id = ? OR username = ?)",
            (now_iso, cur_hash, target_user_id, target_username),
        )
    await publish_event(
        request, "user.password_changed", {"user_id": target_user_id, "username": target_username}
    )
    return {"ok": True}

@router.get("/api/admin/settings", response_model=S.AdminSettingsDTO)
async def get_admin_settings(
    request: Request, _: AuthPrincipal = Depends(require_admin)
) -> S.AdminSettingsDTO:
    """Return effective admin settings (read-only)."""
    st, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    return await load_effective_settings(db, st)

@router.patch("/api/admin/settings", response_model=S.AdminSettingsDTO)
async def patch_admin_settings(
    body: S.AdminSettingsPatchRequest, request: Request,
    _: AuthPrincipal = Depends(require_permission("settings:manage")),
) -> S.AdminSettingsDTO:
    """Persist partial admin settings overrides and publish a settings.updated event."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    updates = {
        k: v for k, v in body.model_dump(exclude_none=True).items() if k in _ALL_SETTINGS_KEYS
    }
    if updates:
        now_iso = utc_now_iso()
        async with db.write_transaction() as conn:
            for key, val in updates.items():
                await conn.execute(
                    "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, "
                    "updated_at = excluded.updated_at",
                    (key, json.dumps(val), now_iso),
                )
        await publish_event(request, "settings.updated", updates)
    return await load_effective_settings(db, settings)
