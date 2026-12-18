"""Zero-dependency MCP JSON-RPC 2.0 stdio server for Colab Model Studio."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from colab_studio_mcp.client import StudioApiClient, StudioClientError, StudioMcpConfig
from colab_studio_mcp.guardrails import redact_secrets
from colab_studio_mcp.tools_admin import build_admin_tools
from colab_studio_mcp.tools_inference import ToolSpec, build_inference_tools

SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "colab-studio-mcp"
SERVER_VERSION = "0.1.0"


class McpServer:
    """Async MCP JSON-RPC 2.0 request dispatcher and stdio loop."""

    def __init__(self, client: StudioApiClient) -> None:
        self.client = client
        tools: list[ToolSpec] = list(build_inference_tools())
        if client.config.mode == "admin":
            tools.extend(build_admin_tools())
        self._tools: dict[str, ToolSpec] = {t.name: t for t in tools}

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    async def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 message; return None for notifications."""
        msg_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params")
        param_dict = params if isinstance(params, dict) else {}

        # Notifications carry no id and expect no reply.
        if msg_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            req_ver = str(param_dict.get("protocolVersion") or "").strip()
            chosen_ver = (
                req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": chosen_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            listed = [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema,
                    "annotations": {"readOnlyHint": t.read_only},
                }
                for t in self._tools.values()
            ]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": listed}}

        if method == "tools/call":
            tool_name = str(param_dict.get("name") or "").strip()
            raw_args = param_dict.get("arguments")
            tool_args = raw_args if isinstance(raw_args, dict) else {}
            spec = self._tools.get(tool_name)
            if spec is None:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": "unknown_tool",
                                        "tool": tool_name,
                                        "mode": self.client.config.mode,
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }
            try:
                out = await spec.handler(self.client, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}
                        ],
                        "isError": False,
                    },
                }
            except StudioClientError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": exc.code,
                                        "status_code": exc.status_code,
                                        "message": exc.message,
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": "internal_tool_error",
                                        "message": redact_secrets(str(exc)),
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }

        if msg_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def serve_stdio(self) -> None:
        """Run newline-delimited JSON-RPC 2.0 MCP loop over stdin/stdout."""
        loop = asyncio.get_running_loop()

        def _read_line() -> str:
            return sys.stdin.readline()

        try:
            while True:
                raw_line = await loop.run_in_executor(None, _read_line)
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError as exc:
                    err_resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue
                if not isinstance(msg, dict):
                    continue
                resp = await self.handle_message(msg)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
        finally:
            await self.client.aclose()


def create_mcp_server(config: StudioMcpConfig) -> McpServer:
    """Create a configured ``McpServer`` instance."""
    return McpServer(StudioApiClient(config))
