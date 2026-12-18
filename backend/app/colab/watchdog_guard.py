"""Deterministic static guardrail blocking Colab Watchdog ban triggers.

Google Colab actively terminates VMs (and risks account abuse flags) when running
``rclone``, user-space FUSE mounts, third-party reverse tunnels, or crypto miners.
This module provides pure-stdlib, deterministic code inspection used by both
Studio admin remote-execution guards and the ``colab-studio-mcp`` server.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.errors import AppError


@dataclass(frozen=True, slots=True)
class WatchdogViolation:
    """Single matched Colab Watchdog policy violation."""

    rule: str
    token: str
    line_no: int
    snippet: str
    suggestion: str


@dataclass(frozen=True, slots=True)
class WatchdogCheckResult:
    """Outcome of static Colab Watchdog code safety analysis."""

    allowed: bool
    violations: tuple[WatchdogViolation, ...]


_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prohibited_rclone",
        re.compile(
            r"(?i)(?:\brclone(?:\.exe)?\b|downloads\.rclone\.org|rclone\.org/install)",
        ),
        "Colab Watchdog 会主动查杀运行中的 rclone 进程；请改用 Studio 内置纯 Python Google Drive "
        "REST API v3 同步接口（cms_gdrive_sync / sync-now / studio_sync_drive_now）。",
    ),
    (
        "prohibited_userspace_fuse",
        re.compile(
            r"(?i)(?:\bfusermount3?\b|\bfuse3\b|\bsshfs\b|\bgcsfuse\b|\bs3fs\b"
            r"|\bgoogle-drive-ocamlfuse\b|\bapt(?:-get)?\s+install\b[^\n]*\bfuse\b)",
        ),
        "Colab 禁止用户态 FUSE 挂载；请直接在本地 NVMe SSD（/content/）读写并走 "
        "Drive API v3 同步。",
    ),
    (
        "prohibited_external_tunnel",
        re.compile(
            r"(?i)(?:\bcloudflared\b|\bngrok\b|\bpyngrok\b|\bfrpc\b|\bfrps\b"
            r"|\blocaltunnel\b|\blt\s+--port\b|\bbore\s+local\b|\btailscaled?\b"
            r"|\bzerotier(?:-one|-cli)?\b|\bchisel\b|\bserveo\.net\b"
            r"|\blocalhost\.run\b|\bpinggy\.io\b|\bpagekite\b|\bplayit\.gg\b"
            r"|trycloudflare\.com|ngrok-free\.app"
            r"|\b(?:auto)?ssh\b[^\n]*(?:[\s'\"](?-i:-(?:[fNnTtvq46gC]*)R)(?:\b|\d|['\"])"
            r"|-o\s*RemoteForward\b))",
        ),
        "禁止在 Colab VM 内启动第三方公网穿透隧道或反向 SSH 隧道（易触发封号）；请复用 Studio "
        "自带的官方回环 SSH 隧道。",
    ),
    (
        "prohibited_crypto_miner",
        re.compile(
            r"(?i)(?:\bxmrig\b|\blolminer\b|\bnbminer\b|\bgminer\b|\bethminer\b"
            r"|\bphoenixminer\b|\bt-rex\b|stratum\+tcp://|stratum\+ssl://)",
        ),
        "Colab 严格禁止加密货币挖矿相关进程或连接。",
    ),
)

_SHELL_OR_EXEC_CONTEXT_RE = re.compile(
    r"(?i)(?:^\s*[!%]|subprocess|os\.system|os\.popen|os\.exec\w*|os\.spawn\w*"
    r"|pty\.spawn|create_subprocess|shutil\.which|curl\b|wget\b|pip\s+install"
    r"|apt(?:-get)?\b|bash\b|sh\s+-c|http://|https://)"
)

_EXEC_SINK_RE = re.compile(
    r"(?i)(?:subprocess|os\.system|os\.popen|os\.exec\w*|os\.spawn\w*"
    r"|pty\.spawn|create_subprocess|\bPopen\b|\bshlex\.split\b)"
)

_QUOTED_RCLONE_CMD_RE = re.compile(
    r"""(?i)['"](?:\s*(?:sudo\s+|nohup\s+|env\s+)*(?:[\w./-]+/)?rclone(?:\.exe)?"""
    r"""(?:\s+[^\n'"]*)?|[^\n'"]*(?:/rclone(?:\.exe)?\b|\brclone(?:\.exe)?\s+"""
    r"""(?:-[A-Za-z-]|copy|sync|move|mount|serve|ls\w*|check|bisync|cat|config"""
    r"""|delete\w*|mkdir|purge|rc\w*|touch|version|about|authorize|tree|size"""
    r"""|md5sum|sha1sum|hashsum)\b)[^\n'"]*)['"]"""
)


def _strip_python_comment(line: str) -> str:
    """Strip trailing Python '#' comments outside quotes while preserving shell '!' magics."""
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return ""
    if stripped.startswith(("!", "%")):
        return line
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None:
            return line[:idx]
    return line


def check_colab_code_safety(code: str) -> WatchdogCheckResult:
    """Inspect Python/shell code for known Colab Watchdog ban triggers."""
    violations: list[WatchdogViolation] = []
    seen: set[tuple[str, int]] = set()
    stripped_lines = [
        (line_no, _strip_python_comment(raw_line).strip())
        for line_no, raw_line in enumerate(code.splitlines(), start=1)
    ]
    has_exec_sink = any(_EXEC_SINK_RE.search(eff) for _, eff in stripped_lines if eff)
    for line_no, effective in stripped_lines:
        if not effective:
            continue
        for rule_name, pattern, suggestion in _RULES:
            match = pattern.search(effective)
            if match is None:
                continue
            token = match.group(0)
            # Avoid false positives on benign variable names like `rclone_enabled = False`
            # while blocking variable-split quoted `rclone` commands and exec sinks.
            if (
                rule_name == "prohibited_rclone"
                and token.lower().startswith("rclone")
                and not has_exec_sink
                and not _SHELL_OR_EXEC_CONTEXT_RE.search(effective)
                and not _QUOTED_RCLONE_CMD_RE.search(effective)
            ):
                continue
            key = (rule_name, line_no)
            if key in seen:
                continue
            seen.add(key)
            violations.append(
                WatchdogViolation(
                    rule=rule_name,
                    token=token,
                    line_no=line_no,
                    snippet=effective[:160],
                    suggestion=suggestion,
                )
            )
    return WatchdogCheckResult(allowed=not violations, violations=tuple(violations))


def assert_colab_code_safe(code: str) -> None:
    """Raise ``AppError(400)`` if code matches any Colab Watchdog ban trigger."""
    result = check_colab_code_safety(code)
    if result.allowed:
        return
    first = result.violations[0]
    summary = "; ".join(
        f"L{v.line_no} [{v.rule}: {v.token}]" for v in result.violations[:5]
    )
    raise AppError(
        status_code=400,
        code="colab_watchdog_policy_blocked",
        message=(
            f"代码被 Colab 防风控护栏拦截（{summary}）。{first.suggestion}"
        ),
        param="code",
        error_type="invalid_request_error",
    )
