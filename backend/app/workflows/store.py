"""Instance-scoped WorkflowStore: DAG validation, built-in seeding, and SQLite CRUD."""

from __future__ import annotations

import graphlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

import aiosqlite

from app import schemas as s
from app.auth.deps import AuthPrincipal
from app.catalog.registry import validate_comfy_workflow_json
from app.db.database import Database
from app.errors import AppError
from app.jobs.artifacts import validate_slug_id
from app.workflows.templates import BUILTIN_WORKFLOW_TEMPLATES

MAX_WORKFLOW_NODES, MAX_WORKFLOW_EDGES = 50, 150
_FORBIDDEN: frozenset[str] = frozenset({"class_type", "_meta"})
_MEDIA_KEYS: frozenset[str] = frozenset({"image", "video", "audio", "file"})


def _iso(dt: datetime) -> str:
    u = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return u.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _esc(t: str) -> str:
    return t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _sj(spec: s.WorkflowSpecDTO) -> str:
    return json.dumps(spec.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))


def _e400(code: str, msg: str, param: str = "spec.nodes") -> AppError:
    return AppError(400, code, msg, param=param)


def _e403(code: str, msg: str) -> AppError:
    return AppError(403, code, msg, error_type="permission_error")


def extract_workflow_requirements(spec: s.WorkflowSpecDTO) -> tuple[list[str], bool, bool, bool]:
    seen: set[str] = set()
    models: list[str] = []
    comfy = False
    llm = False
    tts = False
    for n in spec.nodes:
        if n.type == "custom_comfy_api":
            comfy = True
        if n.type == "generate_text":
            llm = True
        if n.type == "generate_audio":
            tts = True
        raw_mid = (n.model_id or "").strip()
        is_auto_node = n.type in ("generate_text", "generate_audio") and raw_mid.lower() == "auto"
        if raw_mid and not is_auto_node and raw_mid not in seen:
            seen.add(raw_mid)
            models.append(raw_mid)
    return models, comfy, llm, tts


def extract_requirements(spec: s.WorkflowSpecDTO) -> tuple[list[str], bool]:
    models, comfy, _llm, _tts = extract_workflow_requirements(spec)
    return models, comfy


def validate_workflow_spec(spec: s.WorkflowSpecDTO) -> None:
    if not (1 <= len(spec.nodes) <= MAX_WORKFLOW_NODES):
        raise AppError(400, "invalid_workflow_spec", f"Nodes must be 1..{MAX_WORKFLOW_NODES}")
    if len(spec.edges) > MAX_WORKFLOW_EDGES:
        raise AppError(400, "invalid_workflow_spec", f"Edges exceed {MAX_WORKFLOW_EDGES}")
    nmap: dict[str, Any] = {}
    for n in spec.nodes:
        if n.id in nmap:
            raise _e400("duplicate_node_id", f"Duplicate workflow node ID: '{n.id}'")
        nmap[n.id] = n
    seen_in: set[str] = set()
    for f in spec.inputs:
        if f.key in seen_in:
            raise _e400("duplicate_input_key", f"Duplicate key: '{f.key}'", "spec.inputs")
        seen_in.add(f.key)
    seen_e: set[str] = set()
    sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
    for nid in nmap:
        sorter.add(nid)
    for e in spec.edges:
        if e.id in seen_e:
            raise _e400("duplicate_edge_id", f"Duplicate edge ID: '{e.id}'", "spec.edges")
        seen_e.add(e.id)
        if e.source not in nmap or e.target not in nmap:
            raise _e400("invalid_workflow_edge", f"Edge '{e.id}' unknown node", "spec.edges")
        if e.source == e.target:
            raise AppError(
                400, "workflow_cycle_detected", f"Self-loop on '{e.source}'",
                param="spec.edges", details={"cycle": [e.source, e.source]},
            )
        sorter.add(e.target, e.source)
    try:
        sorter.prepare()
    except graphlib.CycleError as exc:
        cyc = list(exc.args[1]) if len(exc.args) > 1 else []
        raise AppError(
            400, "workflow_cycle_detected", "工作流图存在循环依赖，必须为有向无环图 (DAG)",
            param="spec.edges", details={"cycle": cyc},
        ) from exc
    for node in spec.nodes:
        if node.type != "custom_comfy_api":
            continue
        if node.comfy_workflow_json is not None:
            validate_comfy_workflow_json(node.comfy_workflow_json)
        for bk, be in node.param_bindings.items():
            if "." not in bk:
                raise _e400("invalid_param_binding", f"'{bk}' must use '<node_id>.<input>'")
            cid, ikey = bk.split(".", 1)
            if not cid or not ikey or ikey in _FORBIDDEN:
                raise _e400("invalid_param_binding", f"'{bk}' targets forbidden field")
            if node.comfy_workflow_json is not None:
                cn = node.comfy_workflow_json.get(cid)
                if not isinstance(cn, dict) or not isinstance(cn.get("inputs"), dict):
                    raise _e400("invalid_param_binding", f"Missing ComfyUI node '{cid}'")
                ci = cn["inputs"]
                if ikey not in ci:
                    raise _e400("invalid_param_binding", f"Missing '{ikey}' on '{cid}'")
                low = be.strip().lower()
                is_ph = ikey in _MEDIA_KEYS and "{{" in low and "}}" in low
                if isinstance(ci[ikey], list) and not is_ph:
                    raise _e400("invalid_param_binding", f"Cannot overwrite wire '{bk}'")


def _has_manage(a: AuthPrincipal) -> bool:
    return a.role == "owner" or "settings:manage" in a.permissions


def _assert_writable(row: aiosqlite.Row, a: AuthPrincipal) -> None:
    oid = str(row["owner_user_id"]) if row["owner_user_id"] is not None else None
    own = oid == a.user_id if oid and a.user_id else str(row["owner_username"]) == a.subject
    if not (own or _has_manage(a)):
        raise _e403("permission_denied", "Only owner or admin can modify this workflow")


def _non_viewer(a: AuthPrincipal, act: str) -> None:
    if a.role == "viewer":
        raise _e403("permission_denied", f"Viewer role cannot {act}")


def _to_dto(row: aiosqlite.Row) -> s.WorkflowDTO:
    spec = s.WorkflowSpecDTO.model_validate_json(str(row["spec_json"]))
    req_m, comfy, llm, tts = extract_workflow_requirements(spec)
    hid = bool(row["is_hidden"]) if "is_hidden" in row.keys() else False  # noqa: SIM118
    return s.WorkflowDTO(
        id=str(row["id"]), name=str(row["name"]), description=str(row["description"]),
        category=cast(s.WorkflowCategory, str(row["category"])), version=int(row["version"]),
        is_builtin=bool(row["is_builtin"]), is_published=bool(row["is_published"]), is_hidden=hid,
        owner_user_id=str(row["owner_user_id"]) if row["owner_user_id"] is not None else None,
        owner_username=str(row["owner_username"]), spec=spec, required_models=req_m,
        needs_comfy_runtime=comfy, needs_llm_runtime=llm, needs_tts_runtime=tts,
        created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
    )


async def _row_or_404(conn: aiosqlite.Connection, wid: str) -> aiosqlite.Row:
    cur = await conn.execute("SELECT * FROM workflows WHERE id = ? LIMIT 1", (wid,))
    row = await cur.fetchone()
    await cur.close()
    if row is None:
        raise AppError(
            404, "workflow_not_found", "Workflow not found", error_type="not_found_error"
        )
    return row


class WorkflowStore:
    """Instance-scoped SQLite store for General Workflow definitions (zero module-level locks)."""

    def __init__(self, db: Database, *, clock: Callable[[], datetime] | None = None) -> None:
        self.db = db
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

    async def seed_builtins(self) -> None:
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            for t in BUILTIN_WORKFLOW_TEMPLATES:
                validate_workflow_spec(t.spec)
                sj = _sj(t.spec)
                cur = await conn.execute("SELECT id FROM workflows WHERE id=? LIMIT 1", (t.id,))
                exists = await cur.fetchone() is not None
                await cur.close()
                if not exists:
                    await conn.execute(
                        "INSERT INTO workflows (id,name,description,category,version,is_builtin,"
                        "is_published,owner_user_id,owner_username,spec_json,created_at,updated_at)"
                        " VALUES (?,?,?,?,1,1,0,NULL,'system',?,?,?)",
                        (t.id, t.name, t.description, t.category, sj, now, now),
                    )
                else:
                    await conn.execute(
                        "UPDATE workflows SET name=?,description=?,category=?,is_builtin=1,"
                        "owner_username='system',spec_json=?,updated_at=? WHERE id=?",
                        (t.name, t.description, t.category, sj, now, t.id),
                    )

    async def list_workflows(
        self, *, category: s.WorkflowCategory | None = None, search: str | None = None,
        published_only: bool = False, include_hidden: bool = False,
    ) -> list[s.WorkflowDTO]:
        clauses: list[str] = []
        params: list[Any] = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if published_only:
            clauses.append("is_published = 1")
        if search is not None and search.strip():
            like = f"%{_esc(search.strip().lower())}%"
            clauses.append(
                "(LOWER(name) LIKE ? ESCAPE '\\' OR LOWER(description) LIKE ? ESCAPE '\\' "
                "OR LOWER(id) LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM workflows {where} ORDER BY is_builtin DESC, updated_at DESC, id ASC"
        async with self.db.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
            await cur.close()
        items = [_to_dto(r) for r in rows]
        return items if include_hidden else [i for i in items if not i.is_hidden]

    async def get_workflow(self, workflow_id: str) -> s.WorkflowDTO | None:
        vid = validate_slug_id(workflow_id, "workflow_id")
        async with self.db.connection() as conn:
            cur = await conn.execute("SELECT * FROM workflows WHERE id = ? LIMIT 1", (vid,))
            row = await cur.fetchone()
            await cur.close()
        return _to_dto(row) if row is not None else None

    async def create_workflow(
        self, req: s.WorkflowCreateRequest, actor: AuthPrincipal
    ) -> s.WorkflowDTO:
        _non_viewer(actor, "create workflows")
        spec, desc, cat = req.spec, req.description, req.category
        if req.clone_from_id is not None:
            if (src := await self.get_workflow(req.clone_from_id)) is None:
                msg = f"Source workflow '{req.clone_from_id}' not found"
                raise AppError(404, "workflow_not_found", msg, error_type="not_found_error")
            spec, desc = spec or src.spec.model_copy(deep=True), desc or src.description
            if cat == "general" and src.category != "general":
                cat = src.category
        if spec is None:
            raise _e400("missing_workflow_spec", "Provide 'spec' or 'clone_from_id'", "spec")
        validate_workflow_spec(spec)
        wid, now = f"wf_{uuid.uuid4().hex[:16]}", _iso(self._clock())
        async with self.db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO workflows (id,name,description,category,version,is_builtin,"
                "is_published,owner_user_id,owner_username,spec_json,created_at,updated_at) "
                "VALUES (?,?,?,?,1,0,0,?,?,?,?,?)",
                (wid, req.name.strip(), desc.strip(), cat, actor.user_id, actor.subject,
                 _sj(spec), now, now),
            )
            row = await _row_or_404(conn, wid)
        return _to_dto(row)

    async def update_workflow(
        self, workflow_id: str, req: s.WorkflowUpdateRequest, actor: AuthPrincipal
    ) -> s.WorkflowDTO:
        vid = validate_slug_id(workflow_id, "workflow_id")
        _non_viewer(actor, "update workflows")
        if req.spec is not None:
            validate_workflow_spec(req.spec)
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            row = await _row_or_404(conn, vid)
            if bool(row["is_builtin"]):
                raise _e403("builtin_workflow_immutable", "内置工作流模板不可直接修改，请先克隆")
            _assert_writable(row, actor)
            d = req.description.strip() if req.description is not None else str(row["description"])
            sj = _sj(req.spec) if req.spec is not None else str(row["spec_json"])
            await conn.execute(
                "UPDATE workflows SET name=?,description=?,category=?,version=?,spec_json=?,"
                "updated_at=? WHERE id=?",
                (req.name.strip() if req.name is not None else str(row["name"]), d,
                 req.category if req.category is not None else str(row["category"]),
                 int(row["version"]) + 1, sj, now, vid),
            )
            updated = await _row_or_404(conn, vid)
        return _to_dto(updated)

    async def delete_workflow(self, workflow_id: str, actor: AuthPrincipal) -> s.WorkflowDTO:
        vid = validate_slug_id(workflow_id, "workflow_id")
        _non_viewer(actor, "delete workflows")
        async with self.db.write_transaction() as conn:
            row = await _row_or_404(conn, vid)
            if bool(row["is_builtin"]):
                raise _e403("builtin_workflow_immutable", "内置工作流模板不可删除")
            _assert_writable(row, actor)
            dto = _to_dto(row)
            await conn.execute("DELETE FROM workflows WHERE id = ?", (vid,))
        return dto

    async def set_published(
        self, workflow_id: str, is_published: bool, actor: AuthPrincipal
    ) -> s.WorkflowDTO:
        vid = validate_slug_id(workflow_id, "workflow_id")
        if not _has_manage(actor):
            raise _e403("permission_denied", "Missing required permission: settings:manage")
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            await _row_or_404(conn, vid)
            await conn.execute(
                "UPDATE workflows SET is_published=?, updated_at=? WHERE id=?",
                (int(is_published), now, vid),
            )
            updated = await _row_or_404(conn, vid)
        return _to_dto(updated)

    async def set_visibility(
        self, workflow_id: str, is_hidden: bool, actor: AuthPrincipal
    ) -> s.WorkflowDTO:
        vid = validate_slug_id(workflow_id, "workflow_id")
        _non_viewer(actor, "change workflow visibility")
        now = _iso(self._clock())
        async with self.db.write_transaction() as conn:
            row = await _row_or_404(conn, vid)
            if bool(row["is_builtin"]):
                if not _has_manage(actor):
                    raise AppError(
                        403,
                        "permission_denied",
                        "Only administrators can change built-in workflow visibility",
                        error_type="permission_error",
                    )
            else:
                _assert_writable(row, actor)
            cur = await conn.execute("PRAGMA table_info(workflows)")
            cols = {str(c["name"]) for c in await cur.fetchall()}
            await cur.close()
            if "is_hidden" not in cols:
                await conn.execute(
                    "ALTER TABLE workflows ADD COLUMN is_hidden INTEGER NOT NULL DEFAULT 0"
                )
            await conn.execute(
                "UPDATE workflows SET is_hidden=?, updated_at=? WHERE id=?",
                (int(is_hidden), now, vid),
            )
            updated = await _row_or_404(conn, vid)
        return _to_dto(updated)
