#!/usr/bin/env python3
"""Verify frontend TypeScript API DTOs stay aligned with FastAPI OpenAPI schemas.

Zero extra third-party dependencies: loads the FastAPI OpenAPI document directly
from ``app.main.create_app()`` and parses ``export interface <Name>`` blocks from
``frontend/src/types/api/*.ts``.

Usage:
    PYTHONPATH=backend .venv/bin/python scripts/check_api_contract.py
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
TS_API_DIR = ROOT_DIR / "frontend" / "src" / "types" / "api"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Core DTOs that MUST exist in both OpenAPI and frontend/src/types/api/*.ts
REQUIRED_CONTRACTS: tuple[str, ...] = (
    "AdminMeDTO",
    "AdminSettingsDTO",
    "AdminSettingsPatchRequest",
    "ApiKeyDTO",
    "CatalogResponseDTO",
    "GpuProfileDTO",
    "JobDTO",
    "ModelSpecDTO",
    "QuotaUsageDTO",
    "RuntimeDTO",
    "RuntimeLaunchRequest",
    "RuntimeNotebookDTO",
    "RuntimeNotebookStateDTO",
    "RuntimeTelemetryDTO",
    "StudioAssetDTO",
    "StudioAssetListResponseDTO",
    "TrackerFeedItemDTO",
    "TrackerFeedResponseDTO",
    "UserDTO",
    "NativeVoiceDTO",
    "VoiceCatalogResponseDTO",
    "VoiceFinetuneJobDTO",
    "VoiceProfileDTO",
    "WorkflowDTO",
    "WorkflowLaunchPlanDTO",
    "WorkflowRunDTO",
    "WorkflowStepRunDTO",
)

_INTERFACE_HEADER_RE = re.compile(r"export\s+interface\s+([A-Za-z0-9_]+)\s*\{")
_FIELD_RE = re.compile(r"(?:^|[;\n])\s*(?:readonly\s+)?([A-Za-z_][A-Za-z0-9_]*)\??\s*:")


def _extract_ts_interfaces(api_dir: Path) -> dict[str, set[str]]:
    """Parse top-level exported TypeScript interface fields from api/*.ts."""
    interfaces: dict[str, set[str]] = {}
    for ts_file in sorted(api_dir.glob("*.ts")):
        text = ts_file.read_text(encoding="utf-8")
        pos = 0
        while True:
            match = _INTERFACE_HEADER_RE.search(text, pos)
            if not match:
                break
            name = match.group(1)
            brace_start = match.end() - 1
            depth = 0
            idx = brace_start
            while idx < len(text):
                ch = text[idx]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                idx += 1
            body = text[brace_start + 1 : idx]
            # Strip nested inline object blocks so only top-level interface keys are captured
            top_level_chars: list[str] = []
            nested = 0
            for ch in body:
                if ch == "{":
                    nested += 1
                elif ch == "}":
                    nested = max(0, nested - 1)
                elif nested == 0:
                    top_level_chars.append(ch)
            flat_body = "".join(top_level_chars)
            fields = {m.group(1) for m in _FIELD_RE.finditer(flat_body)}
            interfaces[name] = fields
            pos = idx + 1
    return interfaces


def _load_openapi_schemas() -> dict[str, set[str]]:
    from app.main import create_app

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        app = create_app()
        spec = app.openapi()

    raw_schemas = spec.get("components", {}).get("schemas", {})
    result: dict[str, set[str]] = {}
    for name, schema in raw_schemas.items():
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            result[str(name)] = {str(k) for k in schema["properties"]}
    return result


def main() -> int:
    if not TS_API_DIR.is_dir():
        print(f"ERROR: TypeScript API dir not found: {TS_API_DIR}", file=sys.stderr)
        return 2

    openapi_schemas = _load_openapi_schemas()
    ts_interfaces = _extract_ts_interfaces(TS_API_DIR)

    errors: list[str] = []
    checked_count = 0

    for req_name in REQUIRED_CONTRACTS:
        if req_name not in openapi_schemas:
            errors.append(
                f"MISSING_OPENAPI: required schema '{req_name}' absent from FastAPI OpenAPI"
            )
        if req_name not in ts_interfaces:
            errors.append(
                f"MISSING_TS: required interface '{req_name}' absent from {TS_API_DIR}"
            )

    shared_names = sorted(set(openapi_schemas) & set(ts_interfaces))
    for name in shared_names:
        checked_count += 1
        backend_fields = openapi_schemas[name]
        ts_fields = ts_interfaces[name]
        missing_in_ts = sorted(backend_fields - ts_fields)
        if missing_in_ts:
            joined = ", ".join(missing_in_ts)
            errors.append(f"DRIFT [{name}]: backend fields missing in TS -> {joined}")

    if errors:
        print(
            f"API contract check FAILED ({len(errors)} issue(s), "
            f"checked {checked_count} shared DTOs):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"API contract check PASSED: {checked_count} shared DTOs verified "
        f"({len(REQUIRED_CONTRACTS)} required baseline schemas present, 0 missing backend fields)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
