"""Async HTTP client and two-tier auth manager for Colab Model Studio MCP."""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Collection
from dataclasses import dataclass
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from colab_studio_mcp.guardrails import redact_secrets

McpMode = Literal["inference", "admin"]

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class StudioClientError(RuntimeError):
    """Structured error raised when a Studio API request fails."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = redact_secrets(message)
        super().__init__(f"[{status_code} {code}] {self.message}")


@dataclass(frozen=True, slots=True)
class StudioMcpConfig:
    """Configuration for ``colab-studio-mcp`` loaded from CLI args & environment."""

    base_url: str = "http://127.0.0.1:39180"
    mode: McpMode = "inference"
    api_key: str | None = None
    admin_username: str | None = None
    admin_password: str | None = None
    allow_remote_admin: bool = False
    output_dir: Path = Path(tempfile.gettempdir()) / "colab-studio-mcp-outputs"
    timeout_sec: float = 300.0
    min_disk_free_gb: float = 6.0

    def __post_init__(self) -> None:
        clean_url = self.base_url.strip().rstrip("/")
        parsed = urlparse(clean_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid COLAB_STUDIO_URL: '{self.base_url}'")
        if (
            self.mode == "admin"
            and not self.allow_remote_admin
            and parsed.hostname.lower() not in _LOOPBACK_HOSTS
        ):
            raise ValueError(
                "Admin MCP mode requires a loopback base_url (127.0.0.1 / localhost) "
                "unless --allow-remote-admin or COLAB_STUDIO_ALLOW_REMOTE_ADMIN=1 is set."
            )

    @classmethod
    def from_env(
        cls,
        *,
        mode: McpMode | None = None,
        base_url: str | None = None,
        output_dir: str | None = None,
        allow_remote_admin: bool | None = None,
        timeout_sec: float | None = None,
    ) -> StudioMcpConfig:
        raw_mode = (mode or os.environ.get("COLAB_STUDIO_MCP_MODE", "inference")).strip().lower()
        eff_mode: McpMode = "admin" if raw_mode == "admin" else "inference"
        eff_url = (
            base_url or os.environ.get("COLAB_STUDIO_URL") or "http://127.0.0.1:39180"
        ).strip().rstrip("/")
        eff_out = Path(
            output_dir
            or os.environ.get("COLAB_STUDIO_MCP_OUTPUT_DIR")
            or str(Path(tempfile.gettempdir()) / "colab-studio-mcp-outputs")
        )
        env_remote = os.environ.get("COLAB_STUDIO_ALLOW_REMOTE_ADMIN", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        eff_remote = env_remote if allow_remote_admin is None else allow_remote_admin
        eff_timeout = (
            timeout_sec
            if timeout_sec is not None
            else float(os.environ.get("COLAB_STUDIO_MCP_TIMEOUT_SEC", "300"))
        )
        eff_disk = float(os.environ.get("COLAB_STUDIO_MIN_DISK_FREE_GB", "6.0"))
        return cls(
            base_url=eff_url,
            mode=eff_mode,
            api_key=(os.environ.get("COLAB_STUDIO_API_KEY") or "").strip() or None,
            admin_username=(os.environ.get("COLAB_STUDIO_ADMIN_USERNAME") or "").strip() or None,
            admin_password=(os.environ.get("COLAB_STUDIO_ADMIN_PASSWORD") or "").strip() or None,
            allow_remote_admin=eff_remote,
            output_dir=eff_out,
            timeout_sec=max(5.0, eff_timeout),
            min_disk_free_gb=max(1.0, eff_disk),
        )


def _parse_error_detail(resp: httpx.Response) -> tuple[str, str]:
    code = f"http_{resp.status_code}"
    msg = resp.text.strip()[:500] or f"HTTP {resp.status_code}"
    try:
        body = resp.json()
    except ValueError:
        return code, redact_secrets(msg)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or code)
            msg = str(err.get("message") or msg)
        elif isinstance(body.get("detail"), str):
            msg = str(body["detail"])
    return code, redact_secrets(msg)


class StudioApiClient:
    """Two-tier authenticated HTTP client talking to Colab Model Studio."""

    def __init__(
        self,
        config: StudioMcpConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._base_url = config.base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            transport=transport,
            timeout=config.timeout_sec,
            follow_redirects=False,
        )
        self._admin_logged_in = False
        self._auth_generation = 0
        self._auth_lock = asyncio.Lock()
        self._loopback_cookies: dict[str, str] = {}
        parsed = urlparse(self._base_url)
        self._is_loopback_http = (
            parsed.scheme == "http"
            and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _capture_loopback_cookies(self, resp: httpx.Response) -> None:
        set_cookies = resp.headers.get_list("set-cookie")
        if not set_cookies:
            return
        for raw_header in set_cookies:
            jar: SimpleCookie = SimpleCookie()
            jar.load(raw_header)
            for name, morsel in jar.items():
                max_age_raw = str(morsel["max-age"] or "").strip()
                expired = False
                if max_age_raw:
                    try:
                        expired = int(max_age_raw) <= 0
                    except ValueError:
                        expired = False
                if not morsel.value or expired:
                    if self._is_loopback_http:
                        self._loopback_cookies.pop(name, None)
                    self._client.cookies.delete(name)
                elif self._is_loopback_http:
                    self._loopback_cookies[name] = morsel.value
        if self._is_loopback_http and not self._loopback_cookies:
            self._admin_logged_in = False

    async def _ensure_admin_session(
        self,
        *,
        force_relogin: bool = False,
        seen_generation: int | None = None,
    ) -> None:
        if self.config.mode != "admin":
            raise StudioClientError(
                403,
                "admin_mode_disabled",
                "Admin endpoints are disabled in inference MCP mode.",
            )
        if self._admin_logged_in and not force_relogin:
            return
        if not self.config.admin_username or not self.config.admin_password:
            raise StudioClientError(
                401,
                "admin_credentials_missing",
                "Admin MCP mode requires COLAB_STUDIO_ADMIN_USERNAME and "
                "COLAB_STUDIO_ADMIN_PASSWORD environment variables.",
            )
        async with self._auth_lock:
            if self._admin_logged_in:
                if not force_relogin:
                    return
                if seen_generation is not None and self._auth_generation != seen_generation:
                    return
            resp = await self._client.post(
                "/api/auth/login",
                json={
                    "username": self.config.admin_username,
                    "password": self.config.admin_password,
                },
                timeout=20.0,
            )
            if resp.status_code >= 400:
                code, msg = _parse_error_detail(resp)
                self._admin_logged_in = False
                self._loopback_cookies.clear()
                raise StudioClientError(resp.status_code, code, f"Admin login failed: {msg}")
            self._loopback_cookies.clear()
            self._capture_loopback_cookies(resp)
            self._admin_logged_in = True
            self._auth_generation += 1

    async def _prepare_headers(
        self, scope: Literal["v1", "admin"], extra_headers: dict[str, str] | None = None
    ) -> dict[str, str]:
        headers = dict(extra_headers or {})
        if scope == "admin":
            await self._ensure_admin_session()
            if self._is_loopback_http and self._loopback_cookies and "Cookie" not in headers:
                headers["Cookie"] = "; ".join(
                    f"{k}={v}" for k, v in self._loopback_cookies.items()
                )
            return headers
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
            return headers
        if self.config.mode == "admin":
            await self._ensure_admin_session()
            if self._is_loopback_http and self._loopback_cookies and "Cookie" not in headers:
                headers["Cookie"] = "; ".join(
                    f"{k}={v}" for k, v in self._loopback_cookies.items()
                )
            return headers
        raise StudioClientError(
            401,
            "api_key_missing",
            "Inference MCP mode requires COLAB_STUDIO_API_KEY.",
        )

    async def request_raw(
        self,
        method: str,
        path: str,
        *,
        scope: Literal["v1", "admin"] = "v1",
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        headers: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> httpx.Response:
        req_headers = await self._prepare_headers(scope, headers)
        seen_gen = self._auth_generation
        use_cookie_auth = scope == "admin" or (
            scope == "v1" and not self.config.api_key and self.config.mode == "admin"
        )
        eff_timeout = timeout_sec or self.config.timeout_sec
        resp = await self._client.request(
            method.upper(),
            path,
            params=params,
            json=json_body,
            data=data,
            files=files,
            headers=req_headers,
            timeout=eff_timeout,
        )
        self._capture_loopback_cookies(resp)
        if resp.status_code == 401 and use_cookie_auth:
            await self._ensure_admin_session(force_relogin=True, seen_generation=seen_gen)
            req_headers = await self._prepare_headers(scope, headers)
            resp = await self._client.request(
                method.upper(),
                path,
                params=params,
                json=json_body,
                data=data,
                files=files,
                headers=req_headers,
                timeout=eff_timeout,
            )
            self._capture_loopback_cookies(resp)
        if resp.status_code >= 400:
            code, msg = _parse_error_detail(resp)
            raise StudioClientError(resp.status_code, code, msg)
        return resp

    async def request_json(
        self,
        method: str,
        path: str,
        *,
        scope: Literal["v1", "admin"] = "v1",
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        timeout_sec: float | None = None,
    ) -> Any:
        resp = await self.request_raw(
            method,
            path,
            scope=scope,
            params=params,
            json_body=json_body,
            data=data,
            files=files,
            timeout_sec=timeout_sec,
        )
        if resp.status_code == 204 or not resp.content.strip():
            return {"status": "ok"}
        try:
            return resp.json()
        except ValueError as exc:
            raise StudioClientError(
                502,
                "invalid_json_response",
                f"Expected JSON from {path}, got non-JSON response",
            ) from exc

    def resolve_output_path(
        self,
        save_to: str | None,
        default_filename: str,
        *,
        allowed_extensions: Collection[str] | None = None,
    ) -> Path:
        base_dir = self.config.output_dir.expanduser().resolve()
        safe_default = Path(default_filename).name
        if not safe_default or safe_default in {".", ".."}:
            raise ValueError(f"Invalid default output filename: {default_filename!r}")
        norm_exts = (
            {e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions}
            if allowed_extensions is not None
            else None
        )
        if save_to and save_to.strip():
            raw_target = Path(save_to.strip()).expanduser()
            candidate = (
                raw_target.resolve()
                if raw_target.is_absolute()
                else (base_dir / raw_target).resolve()
            )
            if (
                candidate == base_dir
                or not candidate.is_relative_to(base_dir)
                or (candidate.exists() and candidate.is_dir())
            ):
                raise ValueError(
                    f"Output path '{save_to}' must resolve to a file inside '{base_dir}'"
                )
            if norm_exts is not None and candidate.suffix.lower() not in norm_exts:
                allowed_str = ", ".join(sorted(norm_exts))
                raise ValueError(
                    f"Output path '{save_to}' extension must be one of: {allowed_str}"
                )
            candidate.parent.mkdir(parents=True, exist_ok=True)
            return candidate
        base_dir.mkdir(parents=True, exist_ok=True)
        target = (base_dir / safe_default).resolve()
        if target == base_dir or not target.is_relative_to(base_dir):
            raise ValueError(f"Default output filename '{default_filename}' escapes '{base_dir}'")
        if norm_exts is not None and target.suffix.lower() not in norm_exts:
            allowed_str = ", ".join(sorted(norm_exts))
            raise ValueError(
                f"Output filename '{safe_default}' extension must be one of: {allowed_str}"
            )
        return target
