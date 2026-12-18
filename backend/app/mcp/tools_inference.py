"""Re-export shim delegating to standalone ``colab_studio_mcp.tools_inference``."""

from __future__ import annotations

from colab_studio_mcp.tools_inference import ToolHandler, ToolSpec, build_inference_tools

__all__ = ["ToolHandler", "ToolSpec", "build_inference_tools"]
