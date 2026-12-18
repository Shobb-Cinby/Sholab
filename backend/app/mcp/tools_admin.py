"""Re-export shim delegating to standalone ``colab_studio_mcp.tools_admin``."""

from __future__ import annotations

from colab_studio_mcp.tools_admin import build_admin_tools

__all__ = ["build_admin_tools"]
