"""Domain-agnostic built-in P0 workflow templates loaded from JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from app.schemas import WorkflowCategory, WorkflowSpecDTO


@dataclass(frozen=True, slots=True)
class BuiltinWorkflowTemplate:
    """Immutable definition for a built-in seeded workflow template."""

    id: str
    name: str
    description: str
    category: WorkflowCategory
    spec: WorkflowSpecDTO


def _load_templates() -> tuple[BuiltinWorkflowTemplate, ...]:
    data_path = Path(__file__).with_name("templates_data.json")
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("templates_data.json must contain a JSON array")
    templates: list[BuiltinWorkflowTemplate] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each template entry must be a JSON object")
        templates.append(
            BuiltinWorkflowTemplate(
                id=str(item["id"]),
                name=str(item["name"]),
                description=str(item["description"]),
                category=cast(WorkflowCategory, str(item["category"])),
                spec=WorkflowSpecDTO.model_validate(item["spec"]),
            )
        )
    return tuple(templates)


BUILTIN_WORKFLOW_TEMPLATES: tuple[BuiltinWorkflowTemplate, ...] = _load_templates()
