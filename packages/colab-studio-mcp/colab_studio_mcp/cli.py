#!/usr/bin/env python3
"""Standalone CLI entrypoint for ``colab-studio-mcp`` (JSON-RPC 2.0 over stdio)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import warnings
from pathlib import Path

from colab_studio_mcp.client import McpMode, StudioMcpConfig
from colab_studio_mcp.server import create_mcp_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="colab-studio-mcp",
        description="Run Colab Model Studio MCP server over stdio (JSON-RPC 2.0).",
    )
    parser.add_argument(
        "--mode",
        choices=("inference", "admin"),
        default=None,
        help="Tool exposure mode: 'inference' (scoped API key) or 'admin' (fleet + hot-swap).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Colab Model Studio base URL (default: COLAB_STUDIO_URL or http://127.0.0.1:39180).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for saving downloaded audio/image/artifact files.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="HTTP request timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional 0600 key=value file to load credentials from without exposing them in args.",
    )
    parser.add_argument(
        "--allow-remote-admin",
        action="store_true",
        default=None,
        help="Allow non-loopback base URL in admin mode (use only over trusted VPN/TLS).",
    )
    return parser.parse_args(argv)


def _strip_matching_outer_quotes(raw_val: str) -> str:
    if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ('"', "'"):
        return raw_val[1:-1]
    return raw_val


def load_env_file(path_str: str | None) -> None:
    if not path_str:
        return
    p = Path(path_str).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"MCP env file not found: {p}")
    if os.name == "posix":
        try:
            mode_bits = p.stat().st_mode & 0o777
        except OSError:
            mode_bits = 0
        if mode_bits & 0o077:
            msg = (
                f"MCP env file '{p}' has permissions {oct(mode_bits)} wider than 0o600; "
                "run 'chmod 600' to protect credentials."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            sys.stderr.write(f"[colab-studio-mcp] warning: {msg}\n")
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = _strip_matching_outer_quotes(v.strip())
        if key and key not in os.environ:
            os.environ[key] = val


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    load_env_file(args.env_file)
    mode: McpMode | None = args.mode
    config = StudioMcpConfig.from_env(
        mode=mode,
        base_url=args.base_url,
        output_dir=args.output_dir,
        allow_remote_admin=args.allow_remote_admin,
        timeout_sec=args.timeout_sec,
    )
    server = create_mcp_server(config)
    asyncio.run(server.serve_stdio())


if __name__ == "__main__":
    main()
