"""Standalone MCP (Model Context Protocol) server for Colab Model Studio."""

from __future__ import annotations

from colab_studio_mcp.client import McpMode, StudioApiClient, StudioClientError, StudioMcpConfig
from colab_studio_mcp.guardrails import (
    WatchdogCheckResult,
    WatchdogViolation,
    check_colab_code_safety,
    redact_secrets,
)
from colab_studio_mcp.server import McpServer, create_mcp_server

__version__ = "0.1.0"

__all__ = [
    "McpMode",
    "McpServer",
    "StudioApiClient",
    "StudioClientError",
    "StudioMcpConfig",
    "WatchdogCheckResult",
    "WatchdogViolation",
    "__version__",
    "check_colab_code_safety",
    "create_mcp_server",
    "redact_secrets",
]
