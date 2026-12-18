#!/usr/bin/env python3
"""Monorepo wrapper launching standalone ``packages/colab-studio-mcp`` over stdio."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MCP_PKG_DIR = ROOT_DIR / "packages" / "colab-studio-mcp"
if str(MCP_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_PKG_DIR))

from colab_studio_mcp.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
