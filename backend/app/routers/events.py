"""Server-Sent Events (SSE) stream router for admin dashboard updates."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

from fastapi import APIRouter, Depends, Query, Request
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from app.auth.deps import AuthPrincipal, _resolve_session_principal, require_permission
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.events import EventBus
from app.schemas import EventRecordDTO, Permission

router = APIRouter(prefix="/api/admin/events", tags=["events"])

_MAX_STREAMS_PER_SUBJECT = 8
_SESSION_RECHECK_INTERVAL_SEC = 15.0


class _ManagedEventSourceResponse(EventSourceResponse):
    """EventSourceResponse guaranteeing subscriber slot release even when unstarted."""

    def __init__(
        self,
        content: Any,
        *,
        on_cleanup: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        self._on_cleanup = on_cleanup
        super().__init__(content, background=BackgroundTask(on_cleanup), **kwargs)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await asyncio.shield(aclose())
            self._on_cleanup()


def _has_perm(principal: AuthPrincipal, perm: Permission) -> bool:
    return principal.role == "owner" or perm in principal.permissions


def _is_nsfw_privileged(principal: AuthPrincipal) -> bool:
    return principal.kind == "admin" and principal.role in ("owner", "admin")


def _filter_event_for_principal(
    ev: EventRecordDTO, principal: AuthPrincipal
) -> EventRecordDTO | None:
    """Enforce per-event RBAC & NSFW isolation before sending over SSE."""
    etype = ev.event_type
    if etype.startswith("user.") and not _has_perm(principal, "users:manage"):
        return None
    if (etype.startswith("api_key.") or etype.startswith("secrets.")) and not _has_perm(
        principal, "keys:manage"
    ):
        return None
    if etype == "settings.updated" and not _has_perm(principal, "settings:manage"):
        return None
    if (
        (etype.startswith("asset.") or etype == "runtime.output_synced")
        and ev.payload.get("is_nsfw") is True
        and not _is_nsfw_privileged(principal)
    ):
        return None
    if etype.startswith("job.") and not _has_perm(principal, "playground:use"):
        # Strip sensitive prompts / params / download URLs for fleet:read-only subscribers
        safe_keys = {
            "id", "job_id", "kind", "model_id", "runtime_id", "status", "progress",
            "created_at", "started_at", "finished_at", "error_code",
        }
        redacted = {k: v for k, v in ev.payload.items() if k in safe_keys}
        return ev.model_copy(update={"payload": redacted})
    return ev


def _parse_last_event_id(request: Request, query_last_event_id: int | None) -> int | None:
    if (header_val := request.headers.get("last-event-id")) is not None:
        try:
            return int(header_val.strip())
        except ValueError:
            pass
    return query_last_event_id


def _subject_counts(request: Request) -> dict[str, int]:
    counts = getattr(request.app.state, "_sse_subject_counts", None)
    if not isinstance(counts, dict):
        counts = {}
        request.app.state._sse_subject_counts = counts
    return cast(dict[str, int], counts)


@router.get("/stream")
@router.head("/stream", include_in_schema=False)
async def stream_events(
    request: Request,
    last_event_id: int | None = Query(default=None),
    principal: AuthPrincipal = Depends(require_permission("fleet:read")),
) -> EventSourceResponse:
    """Stream real-time and replayed admin events over SSE with per-event RBAC filtering."""
    event_bus = cast(EventBus, request.app.state.event_bus)
    db = cast(Database, request.app.state.db)
    settings = cast(Settings, request.app.state.settings)
    raw_token = request.cookies.get(settings.cookie_name) or ""
    effective_last_id = _parse_last_event_id(request, last_event_id)

    if event_bus.subscriber_count >= event_bus.max_subscribers:
        raise AppError(
            429, "too_many_sse_subscribers", "Too many concurrent event stream subscribers",
            error_type="rate_limit_error",
        )
    sub_key = principal.user_id or principal.subject
    counts = _subject_counts(request)
    if counts.get(sub_key, 0) >= _MAX_STREAMS_PER_SUBJECT:
        raise AppError(
            429, "too_many_sse_subscribers", "Too many concurrent event streams for this account",
            error_type="rate_limit_error",
        )
    counts[sub_key] = counts.get(sub_key, 0) + 1
    cleaned_up = False

    def _release_sub_slot() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        rem = counts.get(sub_key, 1) - 1
        if rem <= 0:
            counts.pop(sub_key, None)
        else:
            counts[sub_key] = rem

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        last_check = time.monotonic()
        current_principal = principal

        async def _refresh_principal() -> bool:
            nonlocal current_principal, last_check
            if not raw_token:
                last_check = time.monotonic()
                return True
            try:
                fresh = await _resolve_session_principal(db, raw_token)
            except AppError:
                return False
            if not _has_perm(fresh, "fleet:read"):
                return False
            current_principal = fresh
            last_check = time.monotonic()
            return True

        async def _check_alive() -> bool:
            if await request.is_disconnected():
                return False
            return await _refresh_principal()

        try:
            async with contextlib.aclosing(
                event_bus.subscribe(
                    last_event_id=effective_last_id,
                    on_idle=_check_alive,
                    idle_interval_sec=_SESSION_RECHECK_INTERVAL_SEC,
                )
            ) as stream:
                async for ev in stream:
                    if await request.is_disconnected():
                        break
                    now_m = time.monotonic()
                    if (now_m - last_check) >= _SESSION_RECHECK_INTERVAL_SEC and not (
                        await _refresh_principal()
                    ):
                        break
                    filtered = _filter_event_for_principal(ev, current_principal)
                    if filtered is None:
                        continue
                    yield {
                        "id": str(filtered.id),
                        "event": filtered.event_type,
                        "data": filtered.model_dump_json(),
                    }
        except asyncio.CancelledError:
            return
        finally:
            _release_sub_slot()

    return _ManagedEventSourceResponse(
        event_generator(),
        on_cleanup=_release_sub_slot,
        ping=12,
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )
