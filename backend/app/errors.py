"""Application error envelopes and global secret log redaction."""
from __future__ import annotations

import logging  # noqa: E401
import re
import traceback
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-colab-[A-Za-z0-9_\-]+"), "sk-colab-[REDACTED]"),
    (re.compile(r"hf_[A-Za-z0-9]{8,}"), "hf_[REDACTED]"),
    (re.compile(
        r"((?:--?(?:civitai[-_]token|hf[-_]token)|CIVITAI_TOKEN|HF_TOKEN)\s*[=:]\s*"
        r"|--(?:civitai-token|hf-token)\s+)[^\s,;\"']+", re.I,
    ), r"\1[REDACTED]"),
    (re.compile(r"(Authorization\s*:\s*(?:Bearer|Basic)\s+)[^\s,;\"']+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(\bBearer\s+)[A-Za-z0-9_\-\.]{16,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"((?:Set-)?Cookie\s*:\s*)[^\r\n]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(cms_session=)[^;\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"ya29\.[A-Za-z0-9_\-\.]+"), "[REDACTED_GOOGLE_TOKEN]"),
    (re.compile(r"1//[A-Za-z0-9_\-\.]+"), "[REDACTED_GOOGLE_REFRESH]"),
    (re.compile(r"GOCSPX-[A-Za-z0-9_\-]+"), "GOCSPX-[REDACTED]"),
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"(token\s*=\s*\{)[^\r\n]+(\})", re.I),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"((?:client_secret|rclone_gdrive_conf|service_account_credentials|private_key)"
            r"\s*[=:]\s*)[^\r\n]+",
            re.I,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'((?:\\?")(?:refresh_token|access_token|client_secret|id_token|hf_token|'
            r'civitai_token|rclone_gdrive_conf|service_account_credentials|private_key)'
            r'(?:\\?")\s*:\s*(?:\\?"))'
            r'(?:\\.|[^"\\])*'
            r'((?:\\?"))',
            re.I,
        ),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"('(?:refresh_token|access_token|client_secret|id_token|hf_token|"
            r"civitai_token|rclone_gdrive_conf|service_account_credentials|private_key)'"
            r"\s*:\s*')(?:\\.|[^'\\])*(')",
            re.I,
        ),
        r"\1[REDACTED]\2",
    ),
)
_HTTP_ERROR_MAP: dict[int, tuple[str, str]] = {
    401: ("authentication_error", "unauthorized"), 403: ("permission_error", "forbidden"),
    404: ("not_found_error", "not_found"), 429: ("rate_limit_error", "rate_limit_exceeded"),
}
_OPENAI_ENVELOPE_PATH_RE: re.Pattern[str] = re.compile(
    r"^(?:/v1(?:/|$)|/instances/[^/]+/v1(?:/|$))"
)


def is_openai_envelope_path(path: str) -> bool:
    """Return True when request path uses the OpenAI /v1/* error envelope."""
    return bool(_OPENAI_ENVELOPE_PATH_RE.match(path))

def redact_secrets(text: str) -> str:
    """Strip sensitive tokens, cookies, and API keys from any log string."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text

def _redact_nested(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {k: _redact_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_nested(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_nested(item) for item in value)
    return value


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts secrets from formatted messages and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            # Preserve uvicorn AccessFormatter's 5-tuple args contract while redacting strings.
            if isinstance(record.msg, str):
                record.msg = redact_secrets(record.msg)
            record.args = tuple(
                redact_secrets(a) if isinstance(a, str) else a for a in record.args
            )
        else:
            try:
                rendered = record.getMessage()
                record.msg = redact_secrets(rendered)
                record.args = ()
            except Exception:
                if isinstance(record.msg, str):
                    record.msg = redact_secrets(record.msg)
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        redact_secrets(a) if isinstance(a, str) else a for a in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        k: redact_secrets(v) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
        if record.exc_info:
            formatted = "".join(traceback.format_exception(*record.exc_info))
            record.exc_text = redact_secrets(formatted)
            record.exc_info = None
        elif isinstance(record.exc_text, str):
            record.exc_text = redact_secrets(record.exc_text)
        return True

def install_secret_redaction_filter() -> None:
    """Attach SecretRedactionFilter idempotently to root and server loggers."""
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi", "app"):
        logger = logging.getLogger(name)
        for target in (logger, *logger.handlers):
            if not any(isinstance(f, SecretRedactionFilter) for f in target.filters):
                target.addFilter(SecretRedactionFilter())

class AppError(Exception):
    """Structured domain/HTTP error rendered in OpenAI or Studio API envelope."""

    def __init__(
        self, status_code: int, code: str, message: str, *,
        error_type: str = "invalid_request_error", param: str | None = None,
        details: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message
        self.error_type, self.param, self.details = error_type, param, details
        self.headers = headers or {}

def _build_error_payload(
    request: Request, *, code: str, message: str,
    error_type: str = "invalid_request_error", param: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    safe = redact_secrets(message)
    if is_openai_envelope_path(request.url.path):
        return {"error": {"message": safe, "type": error_type, "param": param, "code": code}}
    body: dict[str, Any] = {"code": code, "message": safe}
    if details is not None:
        body["details"] = _redact_nested(details)
    return {"error": body}

def register_error_handlers(app: FastAPI) -> None:
    """Register unified exception handlers for /v1/* and /api/* routes."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        content = _build_error_payload(
            request, code=exc.code, message=exc.message,
            error_type=exc.error_type, param=exc.param, details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        param = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or None
        raw_errors = jsonable_encoder(exc.errors(), custom_encoder={Exception: lambda e: str(e)})
        safe_errors = [
            {k: v for k, v in err.items() if k != "input"} if isinstance(err, dict) else err
            for err in raw_errors
        ]
        content = _build_error_payload(
            request, code="validation_error",
            message=str(first.get("msg", "Invalid request parameters")),
            param=param, details={"errors": safe_errors},
        )
        return JSONResponse(status_code=422, content=content)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        error_type, code = _HTTP_ERROR_MAP.get(
            exc.status_code, ("invalid_request_error", f"http_{exc.status_code}")
        )
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed"
        content = _build_error_payload(request, code=code, message=msg, error_type=error_type)
        hdrs = dict(exc.headers) if exc.headers else None
        return JSONResponse(status_code=exc.status_code, content=content, headers=hdrs)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("app.errors").exception(
            "Unhandled error on %s %s: %s",
            request.method, request.url.path, redact_secrets(str(exc)),
        )
        content = _build_error_payload(
            request, code="internal_server_error",
            message="An internal server error occurred", error_type="server_error",
        )
        return JSONResponse(status_code=500, content=content)
