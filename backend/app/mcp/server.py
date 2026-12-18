"""Re-export shim delegating to standalone ``colab_studio_mcp.server``."""

from __future__ import annotations

from colab_studio_mcp.server import (
    DEFAULT_PROTOCOL_VERSION,
    SERVER_NAME,
    SERVER_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    McpServer,
    create_mcp_server,
)

__all__ = [
    "DEFAULT_PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "McpServer",
    "create_mcp_server",
]
