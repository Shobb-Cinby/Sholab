"""Backward-compatible re-export shim for standalone ``colab_studio_mcp`` package."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[3] / "packages" / "colab-studio-mcp"
if _PKG_ROOT.is_dir() and str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from colab_studio_mcp.client import (  # noqa: E402
    McpMode,
    StudioApiClient,
    StudioClientError,
    StudioMcpConfig,
)
from colab_studio_mcp.server import McpServer, create_mcp_server  # noqa: E402

__all__ = [
    "McpMode",
    "McpServer",
    "StudioApiClient",
    "StudioClientError",
    "StudioMcpConfig",
    "create_mcp_server",
]
