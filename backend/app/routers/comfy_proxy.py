"""Authenticated HTTP + WebSocket reverse proxy to Colab ComfyUI instances."""

from __future__ import annotations

import asyncio
import contextlib
import json
import posixpath
import re
import urllib.parse
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, cast

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from starlette.background import BackgroundTask
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import WebSocketException

from app.auth.deps import AuthPrincipal, _resolve_session_principal, require_permission
from app.config import Settings
from app.db.database import Database
from app.errors import AppError
from app.jobs.artifacts import validate_slug_id
from app.jobs.queue import touch_runtime_activity_for_app

router = APIRouter(tags=["comfyui-proxy"])
_PLAYGROUND_USE = Depends(require_permission("playground:use"))
_MAX_HTML_BYTES = 16 * 1024 * 1024
_MAX_REGISTRY_BODY_BYTES = 8 * 1024 * 1024
_MAX_SUBPATH_DECODE_PASSES = 8
_SAFE_PROXY_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
_TRUSTED_WS_PROXY_HOSTS: frozenset[str] = frozenset(
    {"127.0.0.1", "::1", "localhost", "testclient"}
)
_HOP_BY_HOP: frozenset[str] = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "host", "cookie", "content-length", "content-encoding",
    "accept-encoding",
})
_COMFY_REQ_STRIP: frozenset[str] = _HOP_BY_HOP | frozenset({"authorization"})
_COMFY_RESP_STRIP: frozenset[str] = _HOP_BY_HOP | frozenset({"set-cookie"})
_COMFY_REGISTRY_UPSTREAM = "https://api.comfy.org"
_COMFY_REGISTRY_PREFIX = "_cms_registry"
_REGISTRY_REQ_STRIP: frozenset[str] = _HOP_BY_HOP | frozenset({
    "authorization", "origin", "referer", "x-forwarded-for", "x-forwarded-host",
    "x-forwarded-proto", "x-real-ip",
})
_REGISTRY_RESP_STRIP: frozenset[str] = _HOP_BY_HOP | frozenset({"set-cookie"})
_ROOT_ATTR_RE: re.Pattern[str] = re.compile(
    r'(\b(?:href|src|action)=["\'])/(?!comfyui/|/)', re.IGNORECASE
)


class _ManagedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing upstream cleanup even if never iterated."""

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        on_cleanup: Callable[[], Awaitable[None]],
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
                    await asyncio.shield(cast(Callable[[], Awaitable[Any]], aclose)())
            with contextlib.suppress(Exception):
                await asyncio.shield(self._on_cleanup())


def _err(status: int, code: str, msg: str, err_type: str) -> AppError:
    return AppError(status_code=status, code=code, message=msg, error_type=err_type)


def _forbidden() -> AppError:
    return AppError(
        status_code=403, code="forbidden_internal_route", error_type="permission_error",
        message="禁止通过代理直接访问内部遥测与模型管理接口",
    )


def _has_forbidden_subpath_chars(value: str) -> bool:
    if "\x00" in value or "\\" in value or "?" in value or "#" in value:
        return True
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return True
    return ".." in value.split("/")


def _normalize_and_check_subpath(subpath: str) -> str:
    """Iteratively URL-decode until fixed point, reject residual %/traversal, block cms_internal."""
    decoded = subpath
    reached_fixed_point = False
    for _ in range(_MAX_SUBPATH_DECODE_PASSES):
        if _has_forbidden_subpath_chars(decoded):
            raise _forbidden()
        nxt = urllib.parse.unquote(decoded)
        if nxt == decoded:
            reached_fixed_point = True
            break
        decoded = nxt
    if (
        not reached_fixed_point
        or "%" in decoded
        or _has_forbidden_subpath_chars(decoded)
    ):
        raise _forbidden()
    norm = posixpath.normpath("/" + decoded.lstrip("/")).lstrip("/")
    norm = "" if norm == "." else norm
    parts = [seg.lower() for seg in norm.split("/") if seg]
    if "cms_internal" in parts or ".." in parts:
        raise _forbidden()
    return norm


def _check_content_length_cap(request: Request, max_bytes: int) -> int | None:
    raw_cl = request.headers.get("content-length")
    if raw_cl is None or not raw_cl.strip():
        return None
    try:
        cl = int(raw_cl.strip())
    except ValueError as exc:
        raise _err(
            400, "invalid_content_length", "无效的 Content-Length 请求头", "invalid_request_error"
        ) from exc
    if cl < 0:
        raise _err(
            400, "invalid_content_length", "无效的 Content-Length 请求头", "invalid_request_error"
        )
    if cl > max_bytes:
        raise _err(
            413,
            "payload_too_large",
            f"代理请求体超过单次大小上限 ({max_bytes} bytes)",
            "invalid_request_error",
        )
    return cl


async def _stream_bounded_request_body(
    request: Request, *, max_bytes: int
) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise _err(
                413,
                "payload_too_large",
                f"代理请求体超过单次大小上限 ({max_bytes} bytes)",
                "invalid_request_error",
            )
        yield chunk


def _encode_comfy_upstream_subpath(norm_subpath: str) -> str:
    """Re-encode ComfyUI /userdata/{file} and /userdata/{file}/move/{dest} single-segment paths."""
    for prefix in ("api/userdata/", "userdata/"):
        if norm_subpath.startswith(prefix):
            rest = norm_subpath[len(prefix) :]
            if not rest:
                return norm_subpath
            if "/move/" in rest:
                src, dst = rest.split("/move/", 1)
                if src and dst:
                    q_src = urllib.parse.quote(src, safe="")
                    q_dst = urllib.parse.quote(dst, safe="")
                    return f"{prefix}{q_src}/move/{q_dst}"
            return f"{prefix}{urllib.parse.quote(rest, safe='')}"
    return urllib.parse.quote(norm_subpath, safe="/:@!$&'()*+,;=-._~")

def register_lifespan(app: FastAPI) -> None:
    """Register startup/shutdown hooks for the shared ComfyUI proxy httpx.AsyncClient."""

    async def _startup(application: FastAPI) -> None:
        application.state.comfy_proxy_http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=32, max_connections=128),
            timeout=120.0, follow_redirects=False,
        )

    async def _shutdown(application: FastAPI) -> None:
        client = getattr(application.state, "comfy_proxy_http_client", None)
        aclose = getattr(client, "aclose", None)
        if callable(aclose):
            await cast(Callable[[], Awaitable[Any]], aclose)()

    for attr, fn in (("startup_hooks", _startup), ("shutdown_hooks", _shutdown)):
        hooks = getattr(app.state, attr, None)
        if isinstance(hooks, list):
            hooks.append(fn)

def _rewrite_comfy_html(html: str, runtime_id: str) -> str:
    """Inject <base> and fetch/XHR/WS prefix shim under /comfyui/<runtime_id>/."""
    prefix = f"/comfyui/{runtime_id}"
    shim = (
        f'<base href="{prefix}/">\n<script>\n(function(){{var P = {json.dumps(prefix)};\n'
        "function rw(u){if(typeof u!=='string')return u;\n"
        "if(u.startsWith('/')&&!u.startsWith('//')&&u!==P&&!u.startsWith(P+'/'))return P+u;\n"
        "if(/^https:\\/\\/api\\.comfy\\.org(?:\\/|\\?|$)/i.test(u)){"
        "try{var r=new URL(u);if(r.origin==='https://api.comfy.org')"
        "return P+'/_cms_registry'+r.pathname+r.search;}catch(_){}}\n"
        "if(/^wss?:\\/\\//i.test(u)){try{var p=new URL(u);if(p.host===location.host&&!p.pathname."
        "startsWith(P+'/')){p.pathname=P+p.pathname;return p.toString();}}catch(_){}}return u;}\n"
        "var f=window.fetch;if(f)window.fetch=function(i,n){if(typeof i==='string')return f.call("
        "this,rw(i),n);if(typeof URL!=='undefined'&&i instanceof URL)return f.call("
        "this,rw(i.href),n);if(i&&typeof i.url==='string'){var u=rw(i.url);if(u!==i.url&&typeof "
        "Request!=='undefined')return f.call(this,new Request(u,i),n);}return f.call(this,i,n);};\n"
        "var o=XMLHttpRequest.prototype.open;XMLHttpRequest.prototype.open=function(){var a=[]."
        "slice.call(arguments);var t=a[1];a[1]=rw(typeof t==='string'?t:(t&&typeof t.href==="
        "'string'?t.href:t));return o.apply(this,a);};var W=window.WebSocket;if(W){"
        "window.WebSocket=function(u,p){return p!==undefined?new W(rw(u),p):new W(rw(u));};"
        "window.WebSocket.prototype=W.prototype;['CONNECTING','OPEN','CLOSING','CLOSED'].forEach("
        "function(k){window.WebSocket[k]=W[k];});}})();\n</script>"
    )
    rewritten = _ROOT_ATTR_RE.sub(rf"\1{prefix}/", html)
    if re.search(r"<head\b[^>]*>", rewritten, flags=re.IGNORECASE):
        return re.sub(
            r"(<head\b[^>]*>)", lambda m: f"{m.group(1)}\n{shim}",
            rewritten, count=1, flags=re.IGNORECASE,
        )
    return f"{shim}\n{rewritten}"

async def _lookup_ready_comfy_port(db: Database, settings: Settings, runtime_id: str) -> int:
    """Read-only lookup verifying runtime exists, is ready, and has a loopback ComfyUI port."""
    validate_slug_id(runtime_id, "runtime_id")
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT status, comfy_local_port FROM runtimes WHERE id = ? LIMIT 1", (runtime_id,)
        )
        row = await cur.fetchone()
        await cur.close()
    if row is None:
        raise _err(404, "runtime_not_found", f"未找到 GPU 实例 '{runtime_id}'", "not_found_error")
    if str(row["status"]) != "ready" or row["comfy_local_port"] is None:
        raise _err(
            503, "comfyui_not_ready",
            "该 GPU 实例的 ComfyUI 尚未就绪或未挂载生图/视频模型", "service_unavailable_error",
        )
    port = int(row["comfy_local_port"])
    if not (settings.tunnel_port_start <= port <= settings.tunnel_port_end):
        raise _err(
            400, "invalid_tunnel_port", "ComfyUI 隧道端口超出允许范围", "invalid_request_error"
        )
    return port

def _strip_default_port(netloc: str, scheme: str) -> str:
    low = netloc.lower()
    if (scheme == "http" and low.endswith(":80")) or (scheme == "https" and low.endswith(":443")):
        return low.rsplit(":", 1)[0]
    return low

def _trusted_ws_forwarded_proto(websocket: WebSocket) -> str | None:
    host = websocket.client.host if websocket.client is not None and websocket.client.host else ""
    if host not in _TRUSTED_WS_PROXY_HOSTS:
        return None
    raw = websocket.headers.get("x-forwarded-proto", "")
    if not raw:
        return None
    for part in reversed([p.strip().lower() for p in raw.split(",") if p.strip()]):
        if part in ("http", "https"):
            return part
    return None


def _check_ws_origin(websocket: WebSocket) -> bool:
    """Reject cross-origin or scheme-downgraded browser WebSocket upgrades (CSWSH)."""
    raw_origin = websocket.headers.get("origin")
    if raw_origin is None:
        return True
    origin = raw_origin.strip()
    if not origin or any(ord(ch) < 32 or ord(ch) == 127 for ch in origin):
        return False
    parsed = urllib.parse.urlsplit(origin)
    scheme = parsed.scheme.lower()
    req_host = (websocket.headers.get("host") or "").strip().lower()
    if scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname or not req_host:
        return False
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        return False
    xf = _trusted_ws_forwarded_proto(websocket)
    req_scheme = (
        xf
        if xf is not None
        else ("https" if websocket.url.scheme.lower() in ("wss", "https") else "http")
    )
    req_hostname = (urllib.parse.urlsplit(f"//{req_host}").hostname or "").lower()
    is_local_loopback_http = req_scheme == "http" and req_hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    settings = cast(Settings | None, getattr(websocket.app.state, "settings", None))
    if settings is not None and not is_local_loopback_http:
        pub = urllib.parse.urlsplit(settings.public_base_url.strip())
        if pub.scheme.lower() == "https":
            req_scheme = "https"
    if scheme != req_scheme:
        return False
    return _strip_default_port(parsed.netloc, scheme) == _strip_default_port(req_host, req_scheme)


async def _authenticate_ws_playground(websocket: WebSocket) -> AuthPrincipal | None:
    """Validate Origin, cms_session cookie, active user, and playground:use permission."""
    if not _check_ws_origin(websocket):
        return None
    settings = cast(Settings, websocket.app.state.settings)
    token = websocket.cookies.get(settings.cookie_name)
    if not token:
        return None
    db = cast(Database, websocket.app.state.db)
    try:
        principal = await _resolve_session_principal(db, token)
    except AppError:
        return None
    if principal.role != "owner" and "playground:use" not in principal.permissions:
        return None
    return principal


def _acquire_client(
    app: Any, transport: httpx.AsyncBaseTransport | None
) -> tuple[httpx.AsyncClient, bool]:
    if transport is not None:
        return httpx.AsyncClient(transport=transport, timeout=120.0, follow_redirects=False), True
    shared = getattr(app.state, "comfy_proxy_http_client", None)
    if isinstance(shared, httpx.AsyncClient):
        return shared, False
    return httpx.AsyncClient(
        limits=httpx.Limits(max_keepalive_connections=32, max_connections=128),
        timeout=120.0, follow_redirects=False,
    ), True


@router.get("/comfyui/{runtime_id}")
async def redirect_comfy_root(
    runtime_id: str, _: AuthPrincipal = _PLAYGROUND_USE
) -> RedirectResponse:
    validate_slug_id(runtime_id, "runtime_id")
    return RedirectResponse(url=f"/comfyui/{runtime_id}/", status_code=307)


@router.api_route(
    f"/comfyui/{{runtime_id}}/{_COMFY_REGISTRY_PREFIX}",
    methods=["GET", "HEAD", "POST", "OPTIONS"],
)
@router.api_route(
    f"/comfyui/{{runtime_id}}/{_COMFY_REGISTRY_PREFIX}/{{subpath:path}}",
    methods=["GET", "HEAD", "POST", "OPTIONS"],
)
async def proxy_comfy_registry(
    runtime_id: str,
    request: Request,
    subpath: str = "",
    _: AuthPrincipal = _PLAYGROUND_USE,
) -> Response:
    """Server-side proxy for Comfy Node Registry (https://api.comfy.org) API calls."""
    validate_slug_id(runtime_id, "runtime_id")
    norm_subpath = _normalize_and_check_subpath(subpath)
    method = request.method.upper()
    if method == "OPTIONS":
        return Response(status_code=204)
    settings = cast(Settings, request.app.state.settings)
    max_body = min(settings.max_upload_bytes, _MAX_REGISTRY_BODY_BYTES)
    known_cl = (
        _check_content_length_cap(request, max_body) if method not in _SAFE_PROXY_METHODS else 0
    )
    deps = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    transport = cast(
        httpx.AsyncBaseTransport | None,
        deps.get("comfy_registry_transport"),
    )
    if settings.driver_mode == "mock" and transport is None:
        return Response(content=b'{"nodes":[]}', status_code=200, media_type="application/json")
    encoded_path = urllib.parse.quote(norm_subpath, safe="/:@!$&'()*+,;=-._~")
    q = f"?{request.url.query}" if request.url.query else ""
    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _REGISTRY_REQ_STRIP
    }
    fwd_headers["accept-encoding"] = "identity"
    req_content: bytes | AsyncIterator[bytes] = (
        b""
        if (method in _SAFE_PROXY_METHODS or known_cl == 0)
        else _stream_bounded_request_body(request, max_bytes=max_body)
    )
    client, owns_client = _acquire_client(request.app, transport)
    try:
        req = client.build_request(
            method,
            f"{_COMFY_REGISTRY_UPSTREAM}/{encoded_path}{q}",
            headers=fwd_headers,
            content=req_content,
            timeout=30.0,
        )
        upstream_resp = await client.send(req, stream=True)
    except AppError:
        if owns_client:
            await client.aclose()
        raise
    except httpx.HTTPError as exc:
        if owns_client:
            await client.aclose()
        raise _err(
            502, "comfy_registry_unreachable",
            f"无法连接 Comfy 节点注册表 (api.comfy.org): {exc}", "server_error",
        ) from exc

    resp_headers = {
        k: v for k, v in upstream_resp.headers.items() if k.lower() not in _REGISTRY_RESP_STRIP
    }
    content_type = upstream_resp.headers.get("content-type", "")
    cleaned_up = False

    async def _cleanup_registry() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        try:
            await upstream_resp.aclose()
        finally:
            if owns_client:
                await client.aclose()

    if method == "HEAD":
        await _cleanup_registry()
        return Response(
            content=b"",
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )

    async def _iter_registry() -> AsyncIterator[bytes]:
        try:
            if upstream_resp.is_stream_consumed:
                if upstream_resp.content:
                    yield upstream_resp.content
            else:
                async for chunk in upstream_resp.aiter_bytes(65536):
                    yield chunk
        finally:
            await _cleanup_registry()

    return _ManagedStreamingResponse(
        _iter_registry(),
        on_cleanup=_cleanup_registry,
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=content_type or None,
    )


@router.api_route(
    "/comfyui/{runtime_id}/{subpath:path}",
    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def proxy_comfy_http(
    runtime_id: str, subpath: str, request: Request, principal: AuthPrincipal = _PLAYGROUND_USE
) -> Response:
    """Reverse-proxy authenticated HTTP requests to the runtime's loopback ComfyUI."""
    norm_subpath = _normalize_and_check_subpath(subpath)
    if (
        norm_subpath == _COMFY_REGISTRY_PREFIX
        or norm_subpath.startswith(f"{_COMFY_REGISTRY_PREFIX}/")
    ):
        raise _err(
            405, "method_not_allowed",
            "节点注册表代理仅允许 GET/HEAD/POST 请求", "invalid_request_error",
        )
    method = request.method.upper()
    if method not in _SAFE_PROXY_METHODS and principal.role == "viewer":
        raise _err(
            403,
            "permission_denied",
            "只读账号 (viewer) 无法在 ComfyUI 中提交执行或修改节点/文件",
            "permission_error",
        )
    settings = cast(Settings, request.app.state.settings)
    known_cl = (
        _check_content_length_cap(request, settings.max_upload_bytes)
        if method not in _SAFE_PROXY_METHODS
        else 0
    )
    port = await _lookup_ready_comfy_port(
        cast(Database, request.app.state.db), settings, runtime_id
    )
    deps = cast(dict[str, Any], getattr(request.app.state, "extra_deps", {}))
    transport = cast(
        httpx.AsyncBaseTransport | None,
        deps.get("comfy_proxy_transport") or deps.get("comfy_transport"),
    )
    if settings.driver_mode == "mock" and transport is None:
        return HTMLResponse(
            status_code=200,
            content=(
                "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>ComfyUI "
                "Mock Proxy</title></head><body style='font-family:sans-serif;padding:2rem;"
                "line-height:1.6'><h2>ComfyUI 本地反向代理占位页 (mock 模式)</h2><p>实例 <code>"
                f"{runtime_id}</code> 已绑定本地端口 <code>127.0.0.1:{port}</code>。</p><p>当前"
                "后端运行于 <code>COLAB_STUDIO_DRIVER_MODE=mock</code>，在生产 <code>real</code>"
                " 模式下此处会映射远端 Colab GPU 上的真实 ComfyUI 节点编辑器。</p></body></html>"
            ),
        )
    if method not in _SAFE_PROXY_METHODS:
        await touch_runtime_activity_for_app(request.app, runtime_id)
    q = f"?{request.url.query}" if request.url.query else ""
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in _COMFY_REQ_STRIP}
    fwd_headers["accept-encoding"] = "identity"
    req_content: bytes | AsyncIterator[bytes] = (
        b""
        if (method in _SAFE_PROXY_METHODS or known_cl == 0)
        else _stream_bounded_request_body(request, max_bytes=settings.max_upload_bytes)
    )
    client, owns_client = _acquire_client(request.app, transport)
    upstream_subpath = _encode_comfy_upstream_subpath(norm_subpath)
    try:
        req = client.build_request(
            method, f"http://127.0.0.1:{port}/{upstream_subpath}{q}",
            headers=fwd_headers, content=req_content,
        )
        upstream_resp = await client.send(req, stream=True)
    except AppError:
        if owns_client:
            await client.aclose()
        raise
    except httpx.HTTPError as exc:
        if owns_client:
            await client.aclose()
        raise _err(
            502, "comfyui_proxy_unreachable",
            f"无法连接该实例的 ComfyUI 隧道端口 ({port}): {exc}", "server_error",
        ) from exc

    resp_headers = {
        k: v for k, v in upstream_resp.headers.items() if k.lower() not in _COMFY_RESP_STRIP
    }
    content_type = upstream_resp.headers.get("content-type", "")
    cleaned_up = False

    async def _cleanup_upstream() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        try:
            await upstream_resp.aclose()
        finally:
            if owns_client:
                await client.aclose()

    if method == "HEAD":
        await _cleanup_upstream()
        return Response(
            content=b"",
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )

    if "text/html" in content_type.lower():
        try:
            raw = upstream_resp.content if upstream_resp.is_stream_consumed else b""
            if not upstream_resp.is_stream_consumed:
                chunks, total = [], 0
                async for chunk in upstream_resp.aiter_bytes(65536):
                    total += len(chunk)
                    if total > _MAX_HTML_BYTES:
                        raise _err(
                            502, "comfyui_html_too_large",
                            "ComfyUI 返回的 HTML 页面过大", "server_error",
                        )
                    chunks.append(chunk)
                raw = b"".join(chunks)
        finally:
            await _cleanup_upstream()
        html_out = _rewrite_comfy_html(raw.decode("utf-8", errors="replace"), runtime_id)
        return Response(
            content=html_out.encode("utf-8"), status_code=upstream_resp.status_code,
            headers=resp_headers, media_type=content_type or None,
        )

    async def _iter_stream() -> AsyncIterator[bytes]:
        try:
            if upstream_resp.is_stream_consumed:
                if upstream_resp.content:
                    yield upstream_resp.content
            else:
                async for chunk in upstream_resp.aiter_bytes(65536):
                    yield chunk
        finally:
            await _cleanup_upstream()

    return _ManagedStreamingResponse(
        _iter_stream(),
        on_cleanup=_cleanup_upstream,
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=content_type or None,
    )


@router.websocket("/comfyui/{runtime_id}/{subpath:path}")
async def proxy_comfy_websocket(websocket: WebSocket, runtime_id: str, subpath: str) -> None:
    """Bidirectional authenticated WebSocket tunnel for ComfyUI live execution events."""
    try:
        norm_subpath = _normalize_and_check_subpath(subpath)
    except AppError:
        await websocket.close(code=4403)
        return
    principal = await _authenticate_ws_playground(websocket)
    if principal is None:
        await websocket.close(code=4401)
        return
    if principal.role == "viewer" and norm_subpath not in ("", "ws"):
        await websocket.close(code=4403)
        return
    try:
        port = await _lookup_ready_comfy_port(
            cast(Database, websocket.app.state.db),
            cast(Settings, websocket.app.state.settings), runtime_id,
        )
    except AppError:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    encoded_ws_subpath = _encode_comfy_upstream_subpath(norm_subpath)
    target = f"/{encoded_ws_subpath}" if encoded_ws_subpath else "/ws"
    q = f"?{websocket.url.query}" if websocket.url.query else ""
    is_viewer = principal.role == "viewer"
    try:
        async with ws_connect(f"ws://127.0.0.1:{port}{target}{q}", max_size=32 * 1024 * 1024) as ws:
            async def _c2u() -> None:
                with contextlib.suppress(WebSocketDisconnect):
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if is_viewer:
                            continue
                        data = msg.get("text") if msg.get("text") is not None else msg.get("bytes")
                        if data is not None:
                            await ws.send(data)

            async def _u2c() -> None:
                async for payload in ws:
                    if isinstance(payload, bytes):
                        await websocket.send_bytes(payload)
                    else:
                        await websocket.send_text(payload)

            done, pending = await asyncio.wait(
                [asyncio.create_task(_c2u()), asyncio.create_task(_u2c())],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            with contextlib.suppress(Exception):
                await asyncio.gather(*pending, return_exceptions=True)
            for d in done:
                with contextlib.suppress(Exception):
                    d.result()
    except (OSError, WebSocketException):
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
