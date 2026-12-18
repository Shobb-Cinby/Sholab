"""Instance-scoped notebook template store, GDrive path guard, and nbformat 4.5 converter."""

from __future__ import annotations

import contextlib
import json
import re
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, cast

import aiosqlite

from app.auth.deps import AuthPrincipal
from app.db.database import Database
from app.errors import AppError
from app.schemas import (
    DEFAULT_GDRIVE_SYNC_DIRS,
    GDriveSyncDir,
    NotebookCellDTO,
    NotebookCellExecutionDTO,
    NotebookCellKind,
    NotebookCellOutputDTO,
    NotebookCellType,
    NotebookCreateRequest,
    NotebookImportIpynbRequest,
    NotebookUpdateRequest,
    RuntimeNotebookDTO,
)

BUILTIN_NOTEBOOK_ID = "nb_builtin_studio_default"
_VALID_SYNC_DIRS_SET: frozenset[str] = frozenset(DEFAULT_GDRIVE_SYNC_DIRS)
_ALLOWED_GDRIVE_RE = re.compile(r"^[a-zA-Z0-9._\-\u4e00-\u9fff /]+$")
_FORBIDDEN_CTRL_RE = re.compile(r"[\r\n\x00\\]")
_CELL_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _format_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def validate_gdrive_folder(raw: str) -> str:
    """Validate and normalize a relative Google Drive subfolder path under MyDrive."""
    if not isinstance(raw, str):
        raise AppError(
            400,
            "invalid_gdrive_folder",
            "Google Drive 文件夹路径必须是字符串",
            param="gdrive_folder",
        )
    cleaned = raw.strip()
    if (
        not cleaned
        or _FORBIDDEN_CTRL_RE.search(cleaned)
        or cleaned.startswith("/")
        or cleaned.endswith("/")
        or not _ALLOWED_GDRIVE_RE.fullmatch(cleaned)
    ):
        raise AppError(
            400,
            "invalid_gdrive_folder",
            "Google Drive 文件夹路径非法：仅允许 MyDrive 下的相对路径（禁止前导 /、\\ 或 ..）",
            param="gdrive_folder",
        )
    parts = [seg.strip() for seg in cleaned.split("/") if seg.strip()]
    if not parts or any(seg in {".", ".."} or ".." in seg for seg in parts):
        raise AppError(
            400,
            "invalid_gdrive_folder",
            "Google Drive 文件夹路径不能包含 . 或 .. 路径段",
            param="gdrive_folder",
        )
    normalized = "/".join(parts)
    if len(normalized) > 180:
        raise AppError(
            400,
            "invalid_gdrive_folder",
            "Google Drive 文件夹路径长度不能超过 180 个字符",
            param="gdrive_folder",
        )
    return normalized


def normalize_sync_dirs(raw: Sequence[str] | None) -> list[GDriveSyncDir]:
    if raw is None:
        return list(DEFAULT_GDRIVE_SYNC_DIRS)
    seen: set[str] = set()
    res: list[GDriveSyncDir] = []
    for item in raw:
        val = str(item).strip()
        if val in _VALID_SYNC_DIRS_SET and val not in seen:
            seen.add(val)
            res.append(cast(GDriveSyncDir, val))
    return res


def build_default_notebook_cells(
    *,
    gdrive_folder: str = "ColabStudio",
    sync_dirs: Sequence[str] | None = None,
    enable_comfy: bool = True,
    enable_llm: bool = False,
    enable_tts: bool = False,
) -> list[NotebookCellDTO]:
    """Build the default 6-cell modular startup & live-scripting notebook."""
    safe_folder = validate_gdrive_folder(gdrive_folder)
    dirs = normalize_sync_dirs(sync_dirs)
    dirs_csv = ",".join(dirs)

    gdrive_code = (
        "import json, os, subprocess, sys\n"
        f"GDRIVE_FOLDER = {safe_folder!r}\n"
        f"SYNC_DIRS = {dirs_csv!r}\n"
        "has_drive_sync = (\n"
        "    os.path.isfile('/content/cms_runtime_secrets.json')\n"
        "    or os.path.isfile(os.path.expanduser('~/.config/cms/gdrive_auth.conf'))\n"
        "    or os.path.isfile('/content/cms_gdrive_sync.json')\n"
        ")\n"
        "if os.path.isdir('/content/drive/MyDrive') or has_drive_sync:\n"
        "    cmd = [\n"
        "        sys.executable, '/content/bootstrap_gpu.py',\n"
        "        '--stage', 'gdrive-link',\n"
        "        '--gdrive-folder', GDRIVE_FOLDER,\n"
        "        '--gdrive-sync-dirs', SYNC_DIRS,\n"
        "    ]\n"
        "    if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
        "        cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
        "    subprocess.run(cmd, check=True)\n"
        "    mode = 'colab_native'\n"
        "    if os.path.isfile('/content/cms_gdrive_sync.json'):\n"
        "        with open('/content/cms_gdrive_sync.json', encoding='utf-8') as _f:\n"
        "            mode = str(json.load(_f).get('mode') or 'gdrive_api')\n"
        "    print(f'[cell_gdrive] Connected MyDrive/{GDRIVE_FOLDER} ({SYNC_DIRS}, mode={mode})')\n"
        "else:\n"
        "    print('[cell_gdrive] Google Drive not configured/mounted; skipping')\n"
    )
    gdrive_cond = (
        "if os.path.isdir('/content/drive/MyDrive') "
        "or os.path.isfile('/content/cms_gdrive_sync.json'):\n"
    )
    env_code = (
        "import os, subprocess, sys\n"
        f"GDRIVE_FOLDER = {safe_folder!r}\n"
        f"SYNC_DIRS = {dirs_csv!r}\n"
        "cmd = [sys.executable, '/content/bootstrap_gpu.py', '--stage', 'env']\n"
        + gdrive_cond
        + "    cmd.extend(['--gdrive-folder', GDRIVE_FOLDER, '--gdrive-sync-dirs', SYNC_DIRS])\n"
        "if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
        "    cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
        "subprocess.run(cmd, check=True)\n"
    )
    comfy_code = (
        "import os, subprocess, sys\n"
        f"GDRIVE_FOLDER = {safe_folder!r}\n"
        f"SYNC_DIRS = {dirs_csv!r}\n"
        "cmd = [\n"
        "    sys.executable, '/content/bootstrap_gpu.py',\n"
        "    '--stage', 'comfyui', '--daemon', '--comfy-port', '8188',\n"
        "]\n"
        + gdrive_cond
        + "    cmd.extend(['--gdrive-folder', GDRIVE_FOLDER, '--gdrive-sync-dirs', SYNC_DIRS])\n"
        "if os.path.isfile('/content/comfy_manifest.json'):\n"
        "    cmd.extend(['--comfy-manifest', '/content/comfy_manifest.json'])\n"
        "if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
        "    cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
        "subprocess.run(cmd, check=True)\n"
    )
    llm_code = (
        "import os, subprocess, sys\n"
        f"GDRIVE_FOLDER = {safe_folder!r}\n"
        f"SYNC_DIRS = {dirs_csv!r}\n"
        "cmd = [\n"
        "    sys.executable, '/content/bootstrap_gpu.py',\n"
        "    '--stage', 'llm', '--daemon', '--llm-port', '8191', '--warmup',\n"
        "]\n"
        + gdrive_cond
        + "    cmd.extend(['--gdrive-folder', GDRIVE_FOLDER, '--gdrive-sync-dirs', SYNC_DIRS])\n"
        "if os.path.isfile('/content/comfy_manifest.json'):\n"
        "    cmd.extend(['--comfy-manifest', '/content/comfy_manifest.json'])\n"
        "if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
        "    cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
        "subprocess.run(cmd, check=True)\n"
    )
    tts_code = (
        "import os, subprocess, sys\n"
        f"GDRIVE_FOLDER = {safe_folder!r}\n"
        f"SYNC_DIRS = {dirs_csv!r}\n"
        "cmd = [\n"
        "    sys.executable, '/content/bootstrap_gpu.py',\n"
        "    '--stage', 'tts', '--daemon', '--tts-port', '8190', '--warmup',\n"
        "]\n"
        + gdrive_cond
        + "    cmd.extend(['--gdrive-folder', GDRIVE_FOLDER, '--gdrive-sync-dirs', SYNC_DIRS])\n"
        "if os.path.isfile('/content/comfy_manifest.json'):\n"
        "    cmd.extend(['--comfy-manifest', '/content/comfy_manifest.json'])\n"
        "if os.path.isfile('/content/cms_runtime_secrets.json'):\n"
        "    cmd.extend(['--secrets-file', '/content/cms_runtime_secrets.json'])\n"
        "subprocess.run(cmd, check=True)\n"
    )
    custom_code = (
        "import os\n"
        "os.makedirs('/content/outputs', exist_ok=True)\n"
        "os.makedirs('/content/workspace', exist_ok=True)\n"
        "print('Workspace:', os.path.realpath('/content/workspace'))\n"
        "print('Outputs:', os.path.realpath('/content/outputs'))\n"
    )

    return [
        NotebookCellDTO(
            id="cell_gdrive",
            title="1. 连接 Google Drive 冷热仓库（无 FUSE / 自动同步）",
            cell_type="code",
            kind="gdrive_mount",
            enabled=True,
            code=gdrive_code,
        ),
        NotebookCellDTO(
            id="cell_env",
            title="2. 基础 GPU 环境与依赖初始化",
            cell_type="code",
            kind="env_setup",
            enabled=True,
            code=env_code,
        ),
        NotebookCellDTO(
            id="cell_comfyui",
            title="3. 启动 ComfyUI 画布与缺模同步桥 (:8188)",
            cell_type="code",
            kind="comfyui",
            enabled=enable_comfy,
            code=comfy_code,
        ),
        NotebookCellDTO(
            id="cell_llm",
            title="4. 启动 OpenAI LLM/VLM 服务 (:8191)",
            cell_type="code",
            kind="llm",
            enabled=enable_llm,
            code=llm_code,
        ),
        NotebookCellDTO(
            id="cell_tts",
            title="5. 启动常驻语音 TTS 服务 (:8190)",
            cell_type="code",
            kind="tts",
            enabled=enable_tts,
            code=tts_code,
        ),
        NotebookCellDTO(
            id="cell_custom",
            title="6. 自定义 Python / 工作区脚本",
            cell_type="code",
            kind="custom",
            enabled=False,
            code=custom_code,
        ),
    ]


def notebook_to_ipynb(
    name: str,
    cells: Sequence[NotebookCellDTO],
    *,
    gdrive_folder: str = "ColabStudio",
    gdrive_sync_dirs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Serialize NotebookCellDTOs into a standard nbformat 4.5 .ipynb document."""
    nb_cells: list[dict[str, Any]] = []
    for cell in cells:
        lines = cell.code.splitlines(keepends=True) if cell.code else []
        entry: dict[str, Any] = {
            "id": cell.id,
            "cell_type": cell.cell_type,
            "metadata": {
                "cms": {
                    "id": cell.id,
                    "title": cell.title,
                    "kind": cell.kind,
                    "enabled": cell.enabled,
                }
            },
            "source": lines,
        }
        if cell.cell_type == "code":
            entry["execution_count"] = None
            entry["outputs"] = []
        nb_cells.append(entry)

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "colab": {"name": f"{name}.ipynb"},
            "colab_model_studio": {
                "gdrive_folder": gdrive_folder,
                "gdrive_sync_dirs": normalize_sync_dirs(gdrive_sync_dirs),
            },
        },
        "cells": nb_cells,
    }


def ipynb_to_cells(payload: dict[str, Any]) -> list[NotebookCellDTO]:
    """Parse an uploaded .ipynb JSON payload into validated NotebookCellDTO objects."""
    if not isinstance(payload, dict) or not isinstance(raw_cells := payload.get("cells"), list):
        raise AppError(400, "invalid_ipynb", "无效的 .ipynb 文件：缺少 cells 数组", param="ipynb")
    if not raw_cells:
        raise AppError(400, "invalid_ipynb", ".ipynb 文件至少需要包含 1 个 Cell", param="ipynb")

    cells: list[NotebookCellDTO] = []
    used_ids: set[str] = set()
    valid_kinds: set[str] = {"gdrive_mount", "env_setup", "comfyui", "llm", "tts", "custom"}
    for idx, raw in enumerate(raw_cells[:80], start=1):
        if not isinstance(raw, dict):
            continue
        raw_ct = str(raw.get("cell_type") or "code").strip().lower()
        cell_type: NotebookCellType = "markdown" if raw_ct == "markdown" else "code"
        src = raw.get("source", "")
        code = "".join(str(x) for x in src) if isinstance(src, list) else str(src or "")

        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        cms_raw = meta.get("cms") if isinstance(meta, dict) else None
        cms_meta = cms_raw if isinstance(cms_raw, dict) else {}

        cand_id = str(cms_meta.get("id") or raw.get("id") or f"cell_{idx:02d}")
        clean_id = _CELL_ID_SANITIZE_RE.sub("_", cand_id).strip("_-")[:64] or f"cell_{idx:02d}"
        if clean_id in used_ids:
            clean_id = f"{clean_id[:56]}_{idx:02d}"
        used_ids.add(clean_id)

        raw_kind = str(cms_meta.get("kind") or "custom").strip()
        kind: NotebookCellKind = (
            cast(NotebookCellKind, raw_kind) if raw_kind in valid_kinds else "custom"
        )
        enabled = bool(cms_meta["enabled"]) if "enabled" in cms_meta else (cell_type == "code")
        title = str(cms_meta.get("title") or f"Cell {idx}").strip()[:120] or f"Cell {idx}"
        cells.append(
            NotebookCellDTO(
                id=clean_id,
                title=title,
                cell_type=cell_type,
                kind=kind,
                enabled=enabled,
                code=code,
            )
        )

    if not cells:
        raise AppError(400, "invalid_ipynb", "未能从 .ipynb 解析出有效 Cell", param="ipynb")
    return cells


def _parse_cells_json(raw: Any) -> list[NotebookCellDTO]:
    try:
        parsed = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    out: list[NotebookCellDTO] = []
    for item in parsed:
        if isinstance(item, dict):
            with contextlib.suppress(Exception):
                out.append(NotebookCellDTO.model_validate(item))
    return out


def _parse_sync_dirs_json(raw: Any) -> list[GDriveSyncDir]:
    try:
        parsed = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return list(DEFAULT_GDRIVE_SYNC_DIRS)
    return normalize_sync_dirs(parsed if isinstance(parsed, list) else None)


def _row_to_notebook_dto(row: aiosqlite.Row) -> RuntimeNotebookDTO:
    return RuntimeNotebookDTO(
        id=str(row["id"]),
        name=str(row["name"]),
        description=str(row["description"] or ""),
        is_builtin=bool(row["is_builtin"]),
        gdrive_enabled=bool(row["gdrive_enabled"]),
        gdrive_folder=str(row["gdrive_folder"] or "ColabStudio"),
        gdrive_sync_dirs=_parse_sync_dirs_json(row["gdrive_sync_dirs_json"]),
        sync_outputs_to_vps=bool(row["sync_outputs_to_vps"]),
        cells=_parse_cells_json(row["cells_json"]),
        owner_user_id=str(row["owner_user_id"]) if row["owner_user_id"] else None,
        owner_username=str(row["owner_username"] or "system"),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_cell_run_dto(row: aiosqlite.Row) -> NotebookCellExecutionDTO:
    outputs: list[NotebookCellOutputDTO] = []
    with contextlib.suppress(json.JSONDecodeError):
        raw_out = json.loads(str(row["outputs_json"] or "[]"))
        if isinstance(raw_out, list):
            for item in raw_out:
                if isinstance(item, dict):
                    with contextlib.suppress(Exception):
                        outputs.append(NotebookCellOutputDTO.model_validate(item))
    raw_kind = str(row["cell_kind"] or "custom")
    valid_kinds = {"gdrive_mount", "env_setup", "comfyui", "llm", "tts", "custom"}
    kind: NotebookCellKind = (
        cast(NotebookCellKind, raw_kind) if raw_kind in valid_kinds else "custom"
    )
    raw_status = str(row["status"] or "succeeded")
    status: Literal["running", "succeeded", "failed", "canceled"] = (
        cast(Literal["running", "succeeded", "failed", "canceled"], raw_status)
        if raw_status in {"running", "succeeded", "failed", "canceled"}
        else "failed"
    )
    return NotebookCellExecutionDTO(
        id=str(row["id"]),
        runtime_id=str(row["runtime_id"]),
        cell_id=str(row["cell_id"]),
        cell_title=str(row["cell_title"] or ""),
        cell_kind=kind,
        status=status,
        outputs=outputs,
        error_message=str(row["error_message"]) if row["error_message"] else None,
        started_at=str(row["started_at"]),
        finished_at=str(row["finished_at"]) if row["finished_at"] else None,
    )


class NotebookStore:
    """Instance-scoped SQLite persistence for runtime notebooks and cell run history."""

    def __init__(self, db: Database, *, clock: Callable[[], datetime] | None = None) -> None:
        self._db = db
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

    async def ensure_builtin_templates(self) -> None:
        now_iso = _format_iso(self._clock())
        default_cells = build_default_notebook_cells()
        cells_json = json.dumps(
            [c.model_dump(mode="json") for c in default_cells],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        sync_json = json.dumps(list(DEFAULT_GDRIVE_SYNC_DIRS), separators=(",", ":"))
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id, gdrive_folder, gdrive_sync_dirs_json, cells_json "
                "FROM runtime_notebooks WHERE id = ? LIMIT 1",
                (BUILTIN_NOTEBOOK_ID,),
            )
            exists = await cur.fetchone()
            await cur.close()
            if exists is not None:
                folder = validate_gdrive_folder(str(exists["gdrive_folder"] or "ColabStudio"))
                try:
                    raw_dirs = json.loads(str(exists["gdrive_sync_dirs_json"] or "[]"))
                except ValueError:
                    raw_dirs = list(DEFAULT_GDRIVE_SYNC_DIRS)
                prev_cells = _parse_cells_json(exists["cells_json"])
                prev_by_id = {c.id: c for c in prev_cells}
                refreshed = build_default_notebook_cells(
                    gdrive_folder=folder,
                    sync_dirs=raw_dirs if isinstance(raw_dirs, list) else None,
                    enable_comfy=(
                        prev_by_id["cell_comfyui"].enabled
                        if "cell_comfyui" in prev_by_id
                        else True
                    ),
                    enable_llm=(
                        prev_by_id["cell_llm"].enabled if "cell_llm" in prev_by_id else False
                    ),
                    enable_tts=(
                        prev_by_id["cell_tts"].enabled if "cell_tts" in prev_by_id else False
                    ),
                )
                merged_cells: list[NotebookCellDTO] = []
                builtin_ids = {c.id for c in refreshed}
                for cell in refreshed:
                    prev = prev_by_id.get(cell.id)
                    if cell.id == "cell_custom" and prev is not None:
                        merged_cells.append(prev)
                    elif prev is not None and cell.id in {"cell_gdrive", "cell_env"}:
                        merged_cells.append(cell.model_copy(update={"enabled": prev.enabled}))
                    else:
                        merged_cells.append(cell)
                for prev in prev_cells:
                    if prev.id not in builtin_ids:
                        merged_cells.append(prev)
                refreshed_json = json.dumps(
                    [c.model_dump(mode="json") for c in merged_cells],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                await conn.execute(
                    "UPDATE runtime_notebooks SET cells_json = ?, updated_at = ? "
                    "WHERE id = ? AND is_builtin = 1",
                    (refreshed_json, now_iso, BUILTIN_NOTEBOOK_ID),
                )
                return
            await conn.execute(
                "INSERT INTO runtime_notebooks ("
                "id, name, description, is_builtin, gdrive_enabled, gdrive_folder, "
                "gdrive_sync_dirs_json, sync_outputs_to_vps, cells_json, owner_user_id, "
                "owner_username, created_at, updated_at"
                ") VALUES (?, ?, ?, 1, 1, 'ColabStudio', ?, 1, ?, NULL, 'system', ?, ?)",
                (
                    BUILTIN_NOTEBOOK_ID,
                    "默认智能笔记本（GDrive + ComfyUI + 自定义脚本）",
                    "按 Cell 顺序模块化启动：支持自定义 Google Drive 目录持久化、"
                    "可选 ComfyUI/LLM/TTS、在线实时改脚本单格运行，"
                    "以及 ComfyUI 产出自动同步至 VPS 资产库。",
                    sync_json,
                    cells_json,
                    now_iso,
                    now_iso,
                ),
            )

    async def list_notebooks(self) -> list[RuntimeNotebookDTO]:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM runtime_notebooks ORDER BY is_builtin DESC, updated_at DESC, id ASC"
            )
            rows = list(await cur.fetchall())
            await cur.close()
        return [_row_to_notebook_dto(r) for r in rows]

    async def get_notebook(self, notebook_id: str) -> RuntimeNotebookDTO | None:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM runtime_notebooks WHERE id = ? LIMIT 1",
                (notebook_id,),
            )
            row = await cur.fetchone()
            await cur.close()
        return _row_to_notebook_dto(row) if row is not None else None

    async def create_notebook(
        self,
        req: NotebookCreateRequest,
        *,
        owner_user_id: str | None = None,
        owner_username: str = "admin",
    ) -> RuntimeNotebookDTO:
        folder = validate_gdrive_folder(req.gdrive_folder)
        sync_dirs = normalize_sync_dirs(req.gdrive_sync_dirs)
        cells: list[NotebookCellDTO]
        if req.cells is not None:
            cells = list(req.cells)
        elif req.clone_from_id:
            src = await self.get_notebook(req.clone_from_id)
            if src is None:
                raise AppError(
                    404,
                    "notebook_not_found",
                    f"源笔记本 '{req.clone_from_id}' 不存在",
                    error_type="not_found_error",
                )
            cells = list(src.cells)
        else:
            cells = build_default_notebook_cells(gdrive_folder=folder, sync_dirs=sync_dirs)

        nb_id = f"nb_{uuid.uuid4().hex[:14]}"
        now_iso = _format_iso(self._clock())
        cells_json = json.dumps(
            [c.model_dump(mode="json") for c in cells],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        sync_json = json.dumps(sync_dirs, separators=(",", ":"))
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO runtime_notebooks ("
                "id, name, description, is_builtin, gdrive_enabled, gdrive_folder, "
                "gdrive_sync_dirs_json, sync_outputs_to_vps, cells_json, owner_user_id, "
                "owner_username, created_at, updated_at"
                ") VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    nb_id,
                    req.name.strip(),
                    req.description.strip(),
                    int(req.gdrive_enabled),
                    folder,
                    sync_json,
                    int(req.sync_outputs_to_vps),
                    cells_json,
                    owner_user_id,
                    owner_username,
                    now_iso,
                    now_iso,
                ),
            )
            cur = await conn.execute(
                "SELECT * FROM runtime_notebooks WHERE id = ? LIMIT 1", (nb_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        assert row is not None
        return _row_to_notebook_dto(row)

    @staticmethod
    def _assert_template_writable(row: aiosqlite.Row, principal: AuthPrincipal | None) -> None:
        if principal is None:
            return
        is_mgr = principal.role in ("owner", "admin") or "settings:manage" in principal.permissions
        if bool(row["is_builtin"]) and not is_mgr:
            raise AppError(
                403,
                "permission_denied",
                "仅管理员可修改系统内置笔记本模板，请另存为自定义模板后编辑。",
                error_type="permission_error",
            )
        if not is_mgr:
            owner_uid = row["owner_user_id"]
            owner_name = str(row["owner_username"] or "")
            same_owner = (
                (owner_uid is not None and principal.user_id == str(owner_uid))
                or (owner_uid is None and owner_name == principal.subject)
            )
            if not same_owner:
                raise AppError(
                    403,
                    "permission_denied",
                    "仅创建者或管理员可修改或删除此笔记本模板。",
                    error_type="permission_error",
                )

    async def update_notebook(
        self,
        notebook_id: str,
        req: NotebookUpdateRequest,
        *,
        principal: AuthPrincipal | None = None,
    ) -> RuntimeNotebookDTO:
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM runtime_notebooks WHERE id = ? LIMIT 1", (notebook_id,)
            )
            existing = await cur.fetchone()
            await cur.close()
            if existing is None:
                raise AppError(
                    404,
                    "notebook_not_found",
                    f"笔记本 '{notebook_id}' 不存在",
                    error_type="not_found_error",
                )
            self._assert_template_writable(existing, principal)

            sets: list[str] = ["updated_at = ?"]
            params: list[Any] = [_format_iso(self._clock())]
            if req.name is not None:
                sets.append("name = ?")
                params.append(req.name.strip())
            if req.description is not None:
                sets.append("description = ?")
                params.append(req.description.strip())
            if req.gdrive_enabled is not None:
                sets.append("gdrive_enabled = ?")
                params.append(int(req.gdrive_enabled))
            if req.gdrive_folder is not None:
                sets.append("gdrive_folder = ?")
                params.append(validate_gdrive_folder(req.gdrive_folder))
            if req.gdrive_sync_dirs is not None:
                sets.append("gdrive_sync_dirs_json = ?")
                params.append(
                    json.dumps(normalize_sync_dirs(req.gdrive_sync_dirs), separators=(",", ":"))
                )
            if req.sync_outputs_to_vps is not None:
                sets.append("sync_outputs_to_vps = ?")
                params.append(int(req.sync_outputs_to_vps))
            if req.cells is not None:
                sets.append("cells_json = ?")
                params.append(
                    json.dumps(
                        [c.model_dump(mode="json") for c in req.cells],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )

            params.append(notebook_id)
            await conn.execute(
                f"UPDATE runtime_notebooks SET {', '.join(sets)} WHERE id = ?", params
            )
            cur2 = await conn.execute(
                "SELECT * FROM runtime_notebooks WHERE id = ? LIMIT 1", (notebook_id,)
            )
            updated = await cur2.fetchone()
            await cur2.close()
        assert updated is not None
        return _row_to_notebook_dto(updated)

    async def delete_notebook(
        self, notebook_id: str, *, principal: AuthPrincipal | None = None
    ) -> dict[str, Any]:
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT is_builtin, owner_user_id, owner_username "
                "FROM runtime_notebooks WHERE id = ? LIMIT 1",
                (notebook_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    404,
                    "notebook_not_found",
                    f"笔记本 '{notebook_id}' 不存在",
                    error_type="not_found_error",
                )
            if bool(row["is_builtin"]):
                raise AppError(
                    409,
                    "builtin_notebook_protected",
                    "系统内置笔记本模板不可删除，可克隆后自定义编辑。",
                    error_type="conflict_error",
                )
            self._assert_template_writable(row, principal)
            await conn.execute("DELETE FROM runtime_notebooks WHERE id = ?", (notebook_id,))
        return {"deleted": True, "notebook_id": notebook_id}

    async def import_ipynb(
        self,
        req: NotebookImportIpynbRequest,
        *,
        owner_user_id: str | None = None,
        owner_username: str = "admin",
    ) -> RuntimeNotebookDTO:
        cells = ipynb_to_cells(req.ipynb)
        return await self.create_notebook(
            NotebookCreateRequest(
                name=req.name,
                description=req.description,
                gdrive_enabled=req.gdrive_enabled,
                gdrive_folder=req.gdrive_folder,
                gdrive_sync_dirs=req.gdrive_sync_dirs,
                sync_outputs_to_vps=req.sync_outputs_to_vps,
                cells=cells,
            ),
            owner_user_id=owner_user_id,
            owner_username=owner_username,
        )

    async def record_cell_run_start(
        self,
        *,
        runtime_id: str,
        cell: NotebookCellDTO,
        code_snapshot: str,
    ) -> NotebookCellExecutionDTO:
        run_id = f"crun_{uuid.uuid4().hex[:14]}"
        started_at = _format_iso(self._clock())
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO notebook_cell_runs ("
                "id, runtime_id, cell_id, cell_title, cell_kind, status, "
                "code_snapshot, outputs_json, error_message, started_at, finished_at"
                ") VALUES (?, ?, ?, ?, ?, 'running', ?, '[]', NULL, ?, NULL)",
                (run_id, runtime_id, cell.id, cell.title, cell.kind, code_snapshot, started_at),
            )
        return NotebookCellExecutionDTO(
            id=run_id,
            runtime_id=runtime_id,
            cell_id=cell.id,
            cell_title=cell.title,
            cell_kind=cell.kind,
            status="running",
            outputs=[],
            started_at=started_at,
        )

    async def record_cell_run_finish(
        self,
        run_id: str,
        *,
        status: Literal["succeeded", "failed", "canceled"],
        outputs: Sequence[NotebookCellOutputDTO],
        error_message: str | None = None,
    ) -> NotebookCellExecutionDTO | None:
        finished_at = _format_iso(self._clock())
        outputs_json = json.dumps(
            [o.model_dump(mode="json") for o in outputs[-120:]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE notebook_cell_runs SET status = ?, outputs_json = ?, "
                "error_message = ?, finished_at = ? WHERE id = ?",
                (status, outputs_json, error_message, finished_at, run_id),
            )
            cur = await conn.execute(
                "SELECT * FROM notebook_cell_runs WHERE id = ? LIMIT 1", (run_id,)
            )
            row = await cur.fetchone()
            await cur.close()
        return _row_to_cell_run_dto(row) if row is not None else None

    async def list_recent_cell_runs(
        self, runtime_id: str, *, limit: int = 30
    ) -> list[NotebookCellExecutionDTO]:
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM notebook_cell_runs WHERE runtime_id = ? "
                "ORDER BY started_at DESC LIMIT ?",
                (runtime_id, max(1, min(100, int(limit)))),
            )
            rows = list(await cur.fetchall())
            await cur.close()
        return [_row_to_cell_run_dto(r) for r in rows]
