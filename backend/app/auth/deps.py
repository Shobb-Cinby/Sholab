"""FastAPI authentication and CSRF dependencies for admin and inference routes."""
from __future__ import annotations

import json
from collections.abc import Callable, Coroutine
from typing import Any, Literal, cast
from urllib.parse import urlparse

import aiosqlite
from fastapi import Depends, Request
from pydantic import Field

from app.auth.crypto import sha256_hex
from app.auth.rate_limit import KeyRpmLimiter
from app.config import Settings
from app.db.database import Database, is_iso_expired, utc_now_iso
from app.errors import AppError
from app.events import EventBus
from app.schemas import ALL_PERMISSIONS, Permission, StudioModel, UserRole

_SAFE_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
_TRUSTED_PROXY_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})
_VALID_PERMS: frozenset[str] = frozenset(ALL_PERMISSIONS)
_VALID_ROLES: frozenset[str] = frozenset({"owner", "admin", "operator", "viewer"})


def is_trusted_proxy_client(request: Request) -> bool:
    """Return True only when the direct TCP peer is a local trusted reverse proxy."""
    host = request.client.host if request.client is not None and request.client.host else ""
    return host in _TRUSTED_PROXY_HOSTS


def trusted_forwarded_proto(request: Request) -> str | None:
    """Return the rightmost valid X-Forwarded-Proto scheme when behind a trusted proxy."""
    if not is_trusted_proxy_client(request):
        return None
    raw = request.headers.get("x-forwarded-proto", "")
    if not raw:
        return None
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    for proto in reversed(parts):
        if proto in ("http", "https"):
            return proto
    return None

class AuthPrincipal(StudioModel):
    """Authenticated caller identity attached by auth dependencies."""

    kind: Literal["admin", "api_key"]
    subject: str
    user_id: str | None = None
    display_name: str | None = None
    role: UserRole = "owner"
    permissions: list[Permission] = Field(default_factory=lambda: list(ALL_PERMISSIONS))
    api_key_id: str | None = None
    rpm_limit: int | None = None
    allowed_runtime_ids: list[str] | None = None
    allowed_models: list[str] | None = None
    allowed_workflows: list[str] | None = None


def parse_scope_ids_json(raw: Any) -> list[str] | None:
    """Decode nullable JSON scope allow-list; fail-closed ([]) on malformed non-null data."""
    if raw is None:
        return None
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        return []
    if parsed is None:
        return None
    if not isinstance(parsed, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if isinstance(item, str):
            val = item.strip()
            if val and val not in seen:
                seen.add(val)
                out.append(val)
    return out


def effective_allowed_runtime_ids(principal: AuthPrincipal) -> list[str] | None:
    """Return runtime allow-list for API key callers, or None for unrestricted / admin callers."""
    if principal.kind != "api_key":
        return None
    return principal.allowed_runtime_ids


def is_runtime_allowed(principal: AuthPrincipal, runtime_id: str) -> bool:
    if principal.kind != "api_key" or principal.allowed_runtime_ids is None:
        return True
    return runtime_id in principal.allowed_runtime_ids


def is_model_allowed(principal: AuthPrincipal, model_id: str) -> bool:
    if principal.kind != "api_key" or principal.allowed_models is None:
        return True
    return model_id in principal.allowed_models


def is_workflow_allowed(principal: AuthPrincipal, workflow_id: str) -> bool:
    if principal.kind != "api_key" or principal.allowed_workflows is None:
        return True
    return workflow_id in principal.allowed_workflows


def assert_runtime_allowed(principal: AuthPrincipal, runtime_id: str) -> None:
    if not is_runtime_allowed(principal, runtime_id):
        raise _forbid(
            "api_key_scope_denied",
            f"API key is not permitted to access runtime '{runtime_id}'",
        )


def assert_model_allowed(principal: AuthPrincipal, model_id: str) -> None:
    if not is_model_allowed(principal, model_id):
        raise AppError(
            403,
            "api_key_scope_denied",
            f"API key is not permitted to access model '{model_id}'",
            error_type="permission_error",
            param="model",
        )


def assert_workflow_allowed(principal: AuthPrincipal, workflow_id: str) -> None:
    if not is_workflow_allowed(principal, workflow_id):
        raise _forbid(
            "api_key_scope_denied",
            f"API key is not permitted to access workflow '{workflow_id}'",
        )


def assert_workflow_asset_upload_allowed(principal: AuthPrincipal) -> None:
    if (
        principal.kind == "api_key"
        and principal.allowed_workflows is not None
        and len(principal.allowed_workflows) == 0
    ):
        raise _forbid(
            "api_key_scope_denied",
            "API key is not permitted to access workflow endpoints",
        )

def parse_permissions_json(raw: str | None, *, role: UserRole) -> list[Permission]:
    """Decode stored permissions JSON; owner always receives all permissions."""
    if role == "owner":
        return list(ALL_PERMISSIONS)
    try:
        parsed = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    allowed = {str(x) for x in parsed if str(x) in _VALID_PERMS}
    return [p for p in ALL_PERMISSIONS if p in allowed]

async def db_fetch_one(
    db: Database, sql: str, params: tuple[Any, ...] = ()
) -> aiosqlite.Row | None:
    """Execute a read-only SELECT and return one row."""
    async with db.connection() as conn:
        cur = await conn.execute(sql, params)
        row = await cur.fetchone()
        await cur.close()
        return row

async def db_fetch_all(db: Database, sql: str, params: tuple[Any, ...] = ()) -> list[aiosqlite.Row]:
    """Execute a read-only SELECT and return all rows."""
    async with db.connection() as conn:
        cur = await conn.execute(sql, params)
        rows = await cur.fetchall()
        await cur.close()
        return list(rows)

async def db_exec(db: Database, sql: str, params: tuple[Any, ...] = ()) -> None:
    """Execute a single write statement inside a write transaction."""
    async with db.write_transaction() as conn:
        await conn.execute(sql, params)

async def publish_event(request: Request, event_type: str, payload: dict[str, Any]) -> None:
    """Publish an event to app.state.event_bus if present (safe for stubbed tests)."""
    bus = getattr(request.app.state, "event_bus", None)
    if bus is not None and callable(getattr(bus, "publish", None)):
        await cast(EventBus, bus).publish(event_type, payload)

def _bearer(request: Request) -> str | None:
    parts = request.headers.get("authorization", "").split(" ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else None

def _unauth(msg: str, code: str = "unauthorized") -> AppError:
    return AppError(401, code, msg, error_type="authentication_error")

def _forbid(code: str, msg: str) -> AppError:
    return AppError(403, code, msg, error_type="permission_error")

async def _resolve_session_principal(db: Database, raw_token: str) -> AuthPrincipal:
    sess = await db_fetch_one(
        db,
        "SELECT id, username, user_id, expires_at FROM admin_sessions "
        "WHERE token_hash = ? AND revoked_at IS NULL LIMIT 1",
        (sha256_hex(raw_token),),
    )
    exp_raw = str(sess["expires_at"]).strip() if sess is not None and sess["expires_at"] else ""
    if sess is None or not exp_raw or is_iso_expired(exp_raw):
        raise _unauth("Invalid or expired admin session")
    uid = sess["user_id"]
    if uid:
        user = await db_fetch_one(db, "SELECT * FROM users WHERE id = ? LIMIT 1", (str(uid),))
    else:
        user = await db_fetch_one(
            db, "SELECT * FROM users WHERE username = ? LIMIT 1", (str(sess["username"]),)
        )
        if user is not None and str(user["role"]) != "owner":
            raise _unauth("Invalid or orphaned admin session")
    if user is None:
        raise _unauth("Invalid or orphaned admin session")
    if not bool(user["is_active"]):
        raise _unauth("User account is disabled")
    raw_role = str(user["role"])
    role: UserRole = cast(UserRole, raw_role if raw_role in _VALID_ROLES else "viewer")
    return AuthPrincipal(
        kind="admin", subject=str(user["username"]), user_id=str(user["id"]),
        display_name=str(user["display_name"]) if user["display_name"] else None,
        role=role, permissions=parse_permissions_json(str(user["permissions_json"]), role=role),
    )


async def is_session_token_active(db: Database, raw_token: str) -> bool:
    """Return True iff raw_token maps to a live, unrevoked session for an active user."""
    try:
        await _resolve_session_principal(db, raw_token)
        return True
    except AppError:
        return False


def _strip_default_origin_port(netloc: str, scheme: str) -> str:
    low = netloc.lower()
    if (scheme == "http" and low.endswith(":80")) or (scheme == "https" and low.endswith(":443")):
        return low.rsplit(":", 1)[0]
    return low


def _parse_http_origin(raw: str, *, allow_path: bool) -> tuple[str, str] | None:
    cleaned = raw.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    p = urlparse(cleaned)
    scheme = p.scheme.lower()
    if scheme not in ("http", "https") or not p.netloc or not p.hostname:
        return None
    if p.username is not None or p.password is not None:
        return None
    if not allow_path and (p.path not in ("", "/") or p.params or p.query or p.fragment):
        return None
    return scheme, f"{scheme}://{_strip_default_origin_port(p.netloc, scheme)}"


def _enforce_csrf(request: Request, settings: Settings) -> None:
    if request.method.upper() in _SAFE_METHODS:
        return
    sec_fetch = request.headers.get("sec-fetch-site")
    if sec_fetch is not None and sec_fetch.strip().lower() == "cross-site":
        raise _forbid("csrf_origin_mismatch", "Cross-site request blocked by CSRF policy")
    raw_origin = request.headers.get("origin")
    raw_referer = request.headers.get("referer")
    if raw_origin is not None:
        parsed_origin = _parse_http_origin(raw_origin, allow_path=False)
        if parsed_origin is None:
            raise _forbid("csrf_origin_mismatch", "Malformed or disallowed Origin header")
        origin_scheme, origin_val = parsed_origin
    elif raw_referer is not None:
        parsed_ref = _parse_http_origin(raw_referer, allow_path=True)
        if parsed_ref is None:
            raise _forbid("csrf_origin_mismatch", "Malformed Referer header blocked by CSRF policy")
        origin_scheme, origin_val = parsed_ref
    else:
        return

    fwd_proto = trusted_forwarded_proto(request)
    req_scheme = fwd_proto if fwd_proto is not None else request.url.scheme.lower()
    req_host_raw = request.headers.get("host", "").strip()
    req_hostname = (urlparse(f"//{req_host_raw}").hostname or "").lower() if req_host_raw else ""
    is_local_loopback_http = req_scheme == "http" and req_hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    pub_parsed = _parse_http_origin(settings.public_base_url, allow_path=True)
    is_https_target = req_scheme == "https" or (
        not is_local_loopback_http and pub_parsed is not None and pub_parsed[0] == "https"
    )
    if is_https_target and origin_scheme != "https":
        raise _forbid(
            "csrf_origin_mismatch", "HTTP Origin/Referer scheme downgrade blocked by CSRF policy"
        )

    allowed: set[str] = set()
    for item in settings.allowed_origins:
        if (po := _parse_http_origin(item, allow_path=False)) is not None and (
            not is_https_target or po[0] == "https"
        ):
            allowed.add(po[1])
    if host := request.headers.get("host", "").strip():
        host_scheme = "https" if is_https_target else req_scheme
        if (ho := _parse_http_origin(f"{host_scheme}://{host}", allow_path=False)) is not None:
            allowed.add(ho[1])
    if origin_val not in allowed:
        raise _forbid("csrf_origin_mismatch", "Origin not allowed by CSRF policy")

async def require_admin(request: Request) -> AuthPrincipal:
    """Require an active admin session cookie and enforce CSRF on mutating methods."""
    if (bearer := _bearer(request)) is not None and bearer.startswith("sk-colab-"):
        raise _forbid(
            "api_key_forbidden_on_admin", "Inference API keys are forbidden on admin routes"
        )
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    if not (raw_token := request.cookies.get(settings.cookie_name)):
        raise _unauth("Admin authentication required")
    principal = await _resolve_session_principal(db, raw_token)
    _enforce_csrf(request, settings)
    return principal

def require_any_permission(*perms: Permission) -> Callable[..., Coroutine[Any, Any, AuthPrincipal]]:
    """Dependency requiring an active panel session and at least one listed RBAC permission."""

    async def _check(principal: AuthPrincipal = Depends(require_admin)) -> AuthPrincipal:
        if principal.role != "owner" and not any(p in principal.permissions for p in perms):
            raise _forbid("permission_denied", f"Missing required permission: {' or '.join(perms)}")
        return principal

    return _check

def require_permission(perm: Permission) -> Callable[..., Coroutine[Any, Any, AuthPrincipal]]:
    """Dependency requiring both an active panel session and a specific RBAC permission."""
    return require_any_permission(perm)

async def require_inference(request: Request) -> AuthPrincipal:
    """Authenticate an inference request via Bearer API key or admin session cookie."""
    settings, db = cast(Settings, request.app.state.settings), cast(Database, request.app.state.db)
    if (bearer := _bearer(request)) is not None:
        if not bearer:
            raise _unauth("Invalid API key", code="invalid_api_key")
        row = await db_fetch_one(
            db, "SELECT id, name, rpm_limit, expires_at, "
            "allowed_runtime_ids_json, allowed_models_json, allowed_workflows_json "
            "FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL LIMIT 1",
            (sha256_hex(bearer),),
        )
        if row is None:
            raise _unauth("Invalid API key", code="invalid_api_key")
        if is_iso_expired(str(row["expires_at"]) if row["expires_at"] is not None else None):
            raise _unauth("API key has expired", code="api_key_expired")
        key_id, rpm_limit = str(row["id"]), int(row["rpm_limit"])
        allowed_runtime_ids = parse_scope_ids_json(row["allowed_runtime_ids_json"])
        allowed_models = parse_scope_ids_json(row["allowed_models_json"])
        allowed_workflows = parse_scope_ids_json(row["allowed_workflows_json"])
        if request.method.upper() not in _SAFE_METHODS:
            limiter = cast(KeyRpmLimiter, request.app.state.key_rpm_limiter)
            allowed, retry_after = limiter.check_and_consume(key_id, rpm_limit)
            if not allowed:
                raise AppError(
                    429, "rate_limit_exceeded", "API key rate limit exceeded",
                    error_type="rate_limit_error", headers={"Retry-After": str(retry_after)},
                )
            await db_exec(
                db, "UPDATE api_keys SET last_used_at = ? WHERE id = ?", (utc_now_iso(), key_id)
            )
        else:
            read_limiter = getattr(request.app.state, "key_read_rpm_limiter", None)
            if isinstance(read_limiter, KeyRpmLimiter):
                read_limit = max(300, rpm_limit * 20)
                allowed, retry_after = read_limiter.check_and_consume(key_id, read_limit)
                if not allowed:
                    raise AppError(
                        429, "rate_limit_exceeded", "API key read rate limit exceeded",
                        error_type="rate_limit_error", headers={"Retry-After": str(retry_after)},
                    )
        return AuthPrincipal(
            kind="api_key", subject=str(row["name"]), api_key_id=key_id, rpm_limit=rpm_limit,
            allowed_runtime_ids=allowed_runtime_ids,
            allowed_models=allowed_models,
            allowed_workflows=allowed_workflows,
        )
    if raw_token := request.cookies.get(settings.cookie_name):
        _enforce_csrf(request, settings)
        principal = await _resolve_session_principal(db, raw_token)
        if principal.role != "owner" and "playground:use" not in principal.permissions:
            raise _forbid("permission_denied", "Missing required permission: playground:use")
        return principal
    raise _unauth("Authentication required")
