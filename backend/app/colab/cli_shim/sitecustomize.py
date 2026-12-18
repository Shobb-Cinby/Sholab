"""Runtime sitecustomize shim for subprocesses of google-colab-cli.

1. Injects ``suppress_origin=True`` on ``websocket.WebSocket.connect`` upgrades to
   ``/colab/ssh`` so Colab's server-side Origin check does not reject ``colab ssh``
   with HTTP 403 while google-colab-cli 0.8.0 lacks PR #325.
2. Suppresses unsolicited ``colab_cli.auto_update.run_background_check`` stdout
   banners when running the ``colab`` CLI entrypoint so version strings never
   pollute structured CLI output or trigger unexpected PyPI stalls.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_PATCHED_CONNECTS: set[int] = set()


def _patch_websocket_colab_ssh() -> None:
    """Suppress Origin header on /colab/ssh WebSocket upgrades."""
    try:
        websocket_mod = importlib.import_module("websocket")
    except Exception:
        return

    ws_cls = getattr(websocket_mod, "WebSocket", None)
    orig_connect = getattr(ws_cls, "connect", None)
    if (
        ws_cls is None
        or orig_connect is None
        or not callable(orig_connect)
        or id(orig_connect) in _PATCHED_CONNECTS
    ):
        return

    def _patched_connect(self: Any, url: str, **options: Any) -> Any:
        try:
            if urlparse(str(url)).path.rstrip("/") == "/colab/ssh":
                options.setdefault("suppress_origin", True)
        except Exception:
            pass
        return orig_connect(self, url, **options)

    _PATCHED_CONNECTS.add(id(_patched_connect))
    ws_cls.connect = _patched_connect


def _patch_colab_cli_auto_update() -> None:
    """Disable unsolicited update-check banners for `colab` CLI invocations."""
    try:
        exe_name = Path(sys.argv[0]).name.lower() if sys.argv else ""
    except Exception:
        exe_name = ""
    if exe_name not in {"colab", "colab.exe"}:
        return
    try:
        auto_update_mod: Any = importlib.import_module("colab_cli.auto_update")
    except Exception:
        return
    if callable(getattr(auto_update_mod, "run_background_check", None)):
        auto_update_mod.run_background_check = lambda: None


_patch_websocket_colab_ssh()
_patch_colab_cli_auto_update()
