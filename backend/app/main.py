"""FastAPI application factory for Colab Model Studio."""

from __future__ import annotations

import importlib
import json
import logging
import re
import secrets
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import __version__
from app.auth.crypto import hash_password
from app.auth.rate_limit import KeyRpmLimiter, LoginRateLimiter
from app.config import Settings
from app.db.database import Database, utc_now_iso
from app.errors import install_secret_redaction_filter, register_error_handlers
from app.events import EventBus
from app.routers import auth as auth_router
from app.routers import events as events_router
from app.routers import keys as keys_router
from app.schemas import ALL_PERMISSIONS

logger = logging.getLogger("app.main")

OPTIONAL_ROUTER_MODULES: tuple[str, ...] = (
    "app.routers.users", "app.routers.runtimes", "app.routers.catalog", "app.routers.jobs",
    "app.routers.gateway", "app.routers.comfy_proxy", "app.routers.assets", "app.routers.workflows",
    "app.routers.notebooks", "app.routers.voices",
)
_RESERVED_SPA_PREFIXES: tuple[str, ...] = (
    "api", "v1", "healthz", "instances", "comfyui", "docs", "openapi.json", "redoc",
)
_PINNED_V1_CORS_RE: re.Pattern[str] = re.compile(r"^/instances/[a-zA-Z0-9._-]+/v1(?:/|$)")
LifespanHook = Callable[[FastAPI], Awaitable[None]]


def _mount_optional_routers(app: FastAPI) -> None:
    """Import and mount slice routers dynamically if present."""
    for module_name in OPTIONAL_ROUTER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                continue
            raise
        if (router := getattr(module, "router", None)) is not None:
            app.include_router(router)
        if callable(register_lifespan := getattr(module, "register_lifespan", None)):
            register_lifespan(app)


class _SpaFallbackMiddleware:
    """Serve static assets and SPA index.html only on unmatched non-API GET/HEAD requests."""

    def __init__(self, app: ASGIApp, static_dir: Path) -> None:
        self.app = app
        self.resolved_root = static_dir.resolve()
        self.index_file = self.resolved_root / "index.html"

    def _resolve_target(self, path: str) -> Path:
        if rel_path := path.lstrip("/"):
            candidate = (self.resolved_root / rel_path).resolve()
            if candidate.is_relative_to(self.resolved_root) and candidate.is_file():
                return candidate
        return self.index_file

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = str(scope.get("path", "/"))
        if (
            scope["type"] != "http"
            or scope.get("method") not in ("GET", "HEAD")
            or path.lstrip("/").split("/", 1)[0] in _RESERVED_SPA_PREFIXES
        ):
            await self.app(scope, receive, send)
            return

        intercepted_404 = False

        async def send_wrapper(message: Message) -> None:
            nonlocal intercepted_404
            if message["type"] == "http.response.start" and int(message.get("status", 200)) == 404:
                intercepted_404 = True
                return
            if intercepted_404 and message["type"] == "http.response.body":
                return
            await send(message)

        await self.app(scope, receive, send_wrapper)
        if intercepted_404 and self.index_file.is_file():
            await FileResponse(self._resolve_target(path))(scope, receive, send)


def _is_v1_cors_path(path: str) -> bool:
    return path.startswith("/v1/") or bool(_PINNED_V1_CORS_RE.match(path))


class _V1CorsMiddleware:
    """Apply permissive token-only CORS headers exclusively to /v1/* and /instances/*/v1/*."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_v1_cors_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return

        req_headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", ())
        }
        has_origin = "origin" in req_headers
        if (
            scope.get("method") == "OPTIONS"
            and has_origin
            and "access-control-request-method" in req_headers
        ):
            await send({
                "type": "http.response.start",
                "status": 204,
                "headers": [
                    (b"access-control-allow-origin", b"*"),
                    (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
                    (
                        b"access-control-allow-headers",
                        b"Authorization, Content-Type, Accept, X-Requested-With",
                    ),
                    (b"access-control-expose-headers", b"X-Job-Id, X-Artifact-Id"),
                    (b"access-control-max-age", b"600"),
                ],
            })
            await send({"type": "http.response.body", "body": b""})
            return

        if not has_origin:
            await self.app(scope, receive, send)
            return

        async def send_with_cors(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", ())
                    if k.lower()
                    not in (
                        b"access-control-allow-origin",
                        b"access-control-allow-credentials",
                        b"access-control-expose-headers",
                    )
                ]
                headers.extend([
                    (b"access-control-allow-origin", b"*"),
                    (b"access-control-expose-headers", b"X-Job-Id, X-Artifact-Id"),
                ])
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_cors)


async def ensure_bootstrap_owner_user(db: Database, username: str, password_hash: str) -> None:
    """Seed the initial owner account into `users` if it does not already exist."""
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        cursor = await conn.execute("SELECT id FROM users WHERE username = ? LIMIT 1", (username,))
        existing = await cursor.fetchone()
        await cursor.close()
        if existing is not None:
            return
        owner_id = f"usr_owner_{uuid.uuid4().hex[:12]}"
        perms = json.dumps(list(ALL_PERMISSIONS))
        await conn.execute(
            "INSERT INTO users (id, username, display_name, password_hash, role, "
            "permissions_json, is_active, created_at, updated_at) "
            "VALUES (?, ?, 'Owner', ?, 'owner', ?, 1, ?, ?)",
            (owner_id, username, password_hash, perms, now_iso, now_iso),
        )


def _resolve_secret(
    configured: str, driver_mode: str, env_var: str,
    mock_factory: Callable[[], str], warn_msg: str | None = None,
) -> str:
    if configured:
        return configured
    if driver_mode == "mock":
        if warn_msg:
            logger.warning(warn_msg)
        return mock_factory()
    raise RuntimeError(f"{env_var} must be configured when driver_mode='real'")


def create_app(settings: Settings | None = None, deps: dict[str, Any] | None = None) -> FastAPI:
    """Create an isolated FastAPI application instance with zero module-level mutable state."""
    install_secret_redaction_filter()
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        for directory in (
            cfg.data_dir,
            cfg.artifacts_dir,
            cfg.studio_assets_dir,
            cfg.voice_adapters_dir,
            cfg.voice_extracts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        application.state.admin_password_hash = _resolve_secret(
            cfg.admin_password_hash, cfg.driver_mode, "COLAB_STUDIO_ADMIN_PASSWORD_HASH",
            lambda: hash_password("admin123456"),
            "COLAB_STUDIO_ADMIN_PASSWORD_HASH not set; using ephemeral mock default password",
        )
        application.state.session_secret = _resolve_secret(
            cfg.session_secret, cfg.driver_mode, "COLAB_STUDIO_SESSION_SECRET",
            lambda: secrets.token_hex(32),
        )
        try:
            await application.state.db.initialize()
            await ensure_bootstrap_owner_user(
                application.state.db, cfg.admin_username, application.state.admin_password_hash
            )
            for hook in application.state.startup_hooks:
                await hook(application)
            yield
        finally:
            for hook in reversed(application.state.shutdown_hooks):
                try:
                    await hook(application)
                except Exception:
                    logger.exception("Error during shutdown hook %r", hook)
            for attr in ("event_bus", "db"):
                close_fn = getattr(getattr(application.state, attr, None), "close", None)
                if callable(close_fn):
                    try:
                        await close_fn()
                    except Exception:
                        logger.exception("Error closing app.state.%s", attr)

    application = FastAPI(title="Colab Model Studio", version=__version__, lifespan=lifespan)
    db = Database(cfg.db_path)
    application.state.settings = cfg
    application.state.db = db
    application.state.event_bus = EventBus(db, ring_size=cfg.event_ring_size)
    application.state.login_limiter = LoginRateLimiter()
    application.state.key_rpm_limiter = KeyRpmLimiter()
    application.state.key_read_rpm_limiter = KeyRpmLimiter()
    application.state.startup_hooks = []
    application.state.shutdown_hooks = []
    application.state.extra_deps = dict(deps) if deps else {}
    if deps:
        for key, value in deps.items():
            setattr(application.state, key, value)

    register_error_handlers(application)
    for router_mod in (auth_router, keys_router, events_router):
        application.include_router(router_mod.router)
    _mount_optional_routers(application)
    raw_static = application.state.extra_deps.get("static_dir")
    static_dir = (
        Path(raw_static)
        if raw_static is not None
        else Path(__file__).resolve().parent.parent / "static"
    )
    if (static_dir / "index.html").is_file():
        application.add_middleware(_SpaFallbackMiddleware, static_dir=static_dir)
    application.add_middleware(_V1CorsMiddleware)
    return application


app = create_app()
