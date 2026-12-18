"""Static GPU profiles, model specifications, and launch VRAM validation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from app import schemas as s
from app.db.database import utc_now_iso
from app.errors import AppError

if TYPE_CHECKING:
    from app.db.database import Database

MODEL_ID_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9._-]{2,64}$")
_HF_REPO_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
_SAFE_NODE_URL_PATTERN: re.Pattern[str] = re.compile(
    r"^https://(github\.com|huggingface\.co)/[a-zA-Z0-9._/-]+(?:\.git)?$"
)
GPU_CU_RATES_SETTINGS_KEY = "gpu_cu_rates_v1"
_MIN_CU_HR, _MAX_CU_HR = 0.01, 500.0
_CATALOG_DATA_PATH = Path(__file__).with_name("catalog_data.json")
_SELECT_RATES_SQL = "SELECT value_json FROM settings_kv WHERE key = ? LIMIT 1"

def _bad_req(
    code: str, message: str, param: str, details: dict[str, Any] | None = None
) -> NoReturn:
    raise AppError(status_code=400, code=code, message=message, param=param, details=details)

def _load_catalog_data() -> tuple[
    dict[str, list[s.GpuType]], tuple[s.GpuProfileDTO, ...], tuple[s.ModelSpecDTO, ...]
]:
    raw = json.loads(_CATALOG_DATA_PATH.read_text(encoding="utf-8"))
    groups = {k: [cast(s.GpuType, g) for g in v] for k, v in raw["gpu_groups"].items()}
    gpus = tuple(s.GpuProfileDTO.model_validate(item) for item in raw["gpus"])
    models = tuple(
        s.ModelSpecDTO.model_validate(
            {**e, "compatible_gpus": list(groups[e["compatible_gpus"]])}
            if isinstance(e.get("compatible_gpus"), str) else e
        )
        for e in raw["models"]
    )
    return groups, gpus, models

_GPU_GROUPS, GPU_PROFILES, MODEL_SPECS = _load_catalog_data()
ALL_GPUS: list[s.GpuType] = list(_GPU_GROUPS["ALL_GPUS"])
MID_AND_HIGH_GPUS: list[s.GpuType] = list(_GPU_GROUPS["MID_AND_HIGH_GPUS"])
HIGH_VRAM_GPUS: list[s.GpuType] = list(_GPU_GROUPS["HIGH_VRAM_GPUS"])
_GPU_BY_TYPE: dict[s.GpuType, s.GpuProfileDTO] = {g.gpu_type: g for g in GPU_PROFILES}
_GPU_VARIANT_BY_ID: dict[s.GpuRateKey, tuple[s.GpuProfileDTO, s.GpuVariantProfileDTO]] = {
    v.variant_id: (g, v) for g in GPU_PROFILES for v in g.variants
}
_VALID_RATE_KEYS: frozenset[str] = frozenset(_GPU_BY_TYPE) | frozenset(_GPU_VARIANT_BY_ID)
_MODEL_BY_ID: dict[str, s.ModelSpecDTO] = {m.id: m for m in MODEL_SPECS}


def _canonical_rate_key(rate_key: s.GpuRateKey) -> s.GpuRateKey:
    """Map legacy base A100 rate key onto canonical A100-40GB while preserving variant isolation."""
    if rate_key == "A100" and "A100-40GB" in _GPU_VARIANT_BY_ID:
        return "A100-40GB"
    return rate_key


def _ensure_valid_rate_key(rate_key: str) -> s.GpuRateKey:
    if rate_key not in _VALID_RATE_KEYS:
        _bad_req("invalid_gpu_type", f"Unsupported GPU rate key: {rate_key}", "rates")
    return cast(s.GpuRateKey, rate_key)


def get_default_gpu_rate(rate_key: s.GpuRateKey) -> float:
    """Return built-in 2026 reference CU/hr rate for a GPU tier or concrete hardware variant."""
    canon = _canonical_rate_key(rate_key)
    if canon in _GPU_VARIANT_BY_ID:
        _, var = _GPU_VARIANT_BY_ID[canon]
        return float(
            var.default_cu_per_hour if var.default_cu_per_hour is not None else var.cu_per_hour
        )
    prof = get_gpu_profile(cast(s.GpuType, rate_key))
    return float(
        prof.default_cu_per_hour if prof.default_cu_per_hour is not None else prof.cu_per_hour
    )

def get_catalog() -> s.CatalogResponseDTO:
    """Return full GPU and model catalog."""
    return s.CatalogResponseDTO(
        gpus=[g.model_copy(deep=True) for g in GPU_PROFILES],
        models=[m.model_copy(deep=True) for m in MODEL_SPECS],
    )

def get_gpu_profile(gpu_type: s.GpuType) -> s.GpuProfileDTO:
    """Return profile for gpu_type or raise HTTP 400 AppError."""
    profile = _GPU_BY_TYPE.get(gpu_type)
    if profile is None:
        _bad_req("invalid_gpu_type", f"Unsupported GPU type: {gpu_type}", "gpu_type")
    return profile.model_copy(deep=True)

def get_model_spec(model_id: str) -> s.ModelSpecDTO | None:
    """Return built-in model specification by ID, or None if not in built-in catalog."""
    spec = _MODEL_BY_ID.get(model_id)
    return spec.model_copy(deep=True) if spec is not None else None

async def list_custom_models(db: Database) -> dict[str, s.ModelSpecDTO]:
    """Load custom/imported models from SQLite (strictly read-only)."""
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT id, spec_json FROM custom_models ORDER BY updated_at ASC, id ASC"
        )
        rows = await cur.fetchall()
        await cur.close()
    custom: dict[str, s.ModelSpecDTO] = {}
    for row in rows:
        try:
            spec = s.ModelSpecDTO.model_validate_json(str(row["spec_json"]))
            custom[spec.id] = spec.model_copy(update={"source": "custom"})
        except Exception:
            continue
    return custom

def _validate_gpu_cu_rate(rate_key: s.GpuRateKey, raw_rate: float) -> float:
    if isinstance(raw_rate, bool) or not math.isfinite(raw_rate):
        _bad_req("invalid_gpu_rate", f"GPU '{rate_key}' 费率必须是有效数字", "rates")
    rate = round(float(raw_rate), 2)
    if not (_MIN_CU_HR <= rate <= _MAX_CU_HR):
        _bad_req(
            "invalid_gpu_rate",
            f"GPU '{rate_key}' 费率必须在 {_MIN_CU_HR:.2f}–{_MAX_CU_HR:.0f} CU/hr 之间",
            "rates",
        )
    return rate

def _parse_gpu_rate_overrides_json(
    raw_value: str | None,
) -> dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]]:
    if not raw_value:
        return {}
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    overrides: dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]] = {}
    for raw_gpu, entry in parsed.items():
        if raw_gpu not in _VALID_RATE_KEYS or not isinstance(entry, dict):
            continue
        rr = entry.get("cu_per_hour")
        if isinstance(rr, bool) or not isinstance(rr, (int, float)) or not math.isfinite(float(rr)):
            continue
        rate = round(float(rr), 2)
        if not (_MIN_CU_HR <= rate <= _MAX_CU_HR):
            continue
        raw_src = entry.get("source")
        src: s.GpuRateSource = (
            cast(s.GpuRateSource, raw_src) if raw_src in {"calibrated", "custom"} else "custom"
        )
        upd = entry.get("updated_at")
        overrides[cast(s.GpuRateKey, raw_gpu)] = (
            rate, src, str(upd) if isinstance(upd, str) and upd else None
        )
    return overrides

async def _fetch_rate_overrides(
    conn: Any,
) -> dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]]:
    cur = await conn.execute(_SELECT_RATES_SQL, (GPU_CU_RATES_SETTINGS_KEY,))
    row = await cur.fetchone()
    await cur.close()
    return _parse_gpu_rate_overrides_json(str(row["value_json"]) if row is not None else None)

async def load_gpu_rate_overrides(
    db: Database,
) -> dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]]:
    """Load persisted calibrated/custom GPU CU/hr overrides (strictly read-only)."""
    async with db.connection() as conn:
        return await _fetch_rate_overrides(conn)

def _lookup_rate_override(
    overrides: dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]],
    rate_key: s.GpuRateKey,
) -> tuple[float, s.GpuRateSource, str | None] | None:
    if rate_key in overrides:
        return overrides[rate_key]
    if rate_key == "A100":
        return overrides.get("A100-40GB")
    return None

def _apply_variant_rate_override(
    variant: s.GpuVariantProfileDTO,
    entry: tuple[float, s.GpuRateSource, str | None] | None,
) -> s.GpuVariantProfileDTO:
    dr = (
        variant.default_cu_per_hour
        if variant.default_cu_per_hour is not None
        else variant.cu_per_hour
    )
    if entry is None:
        upd: dict[str, Any] = {
            "default_cu_per_hour": dr, "cu_rate_source": "reference", "cu_rate_updated_at": None,
        }
    else:
        upd = {
            "default_cu_per_hour": dr, "cu_per_hour": entry[0],
            "cu_rate_source": entry[1], "cu_rate_updated_at": entry[2],
        }
    return variant.model_copy(deep=True, update=upd)

def _apply_gpu_rate_override(
    base: s.GpuProfileDTO,
    overrides: dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]],
) -> s.GpuProfileDTO:
    dr = base.default_cu_per_hour if base.default_cu_per_hour is not None else base.cu_per_hour
    updated_variants = [
        _apply_variant_rate_override(v, _lookup_rate_override(overrides, v.variant_id))
        for v in base.variants
    ]
    entry = _lookup_rate_override(overrides, base.gpu_type)
    if entry is None:
        upd: dict[str, Any] = {
            "default_cu_per_hour": dr, "cu_rate_source": "reference", "cu_rate_updated_at": None,
            "variants": updated_variants,
        }
    else:
        upd = {
            "default_cu_per_hour": dr, "cu_per_hour": entry[0],
            "cu_rate_source": entry[1], "cu_rate_updated_at": entry[2],
            "variants": updated_variants,
        }
    return base.model_copy(deep=True, update=upd)

async def get_effective_gpu_profiles(db: Database) -> list[s.GpuProfileDTO]:
    """Return GPU profiles overlaid with calibrated/custom CU/hr rates (strictly read-only)."""
    overrides = await load_gpu_rate_overrides(db)
    return [_apply_gpu_rate_override(b, overrides) for b in GPU_PROFILES]

async def get_effective_gpu_profile(db: Database, gpu_type: s.GpuType) -> s.GpuProfileDTO:
    """Return one effective GPU profile overlaid with persisted CU/hr rate (read-only)."""
    base = get_gpu_profile(gpu_type)
    return _apply_gpu_rate_override(base, await load_gpu_rate_overrides(db))

async def get_effective_gpu_variant_profile(
    db: Database,
    gpu_type: s.GpuType,
    *,
    gpu_variant: str | None = None,
) -> tuple[s.GpuRateKey, float, float]:
    """Return ``(variant_key, cu_per_hour, vram_gb)`` for the concrete allocated GPU variant."""
    profile = await get_effective_gpu_profile(db, gpu_type)
    if gpu_variant:
        for var in profile.variants:
            if var.variant_id == gpu_variant:
                return var.variant_id, float(var.cu_per_hour), float(var.vram_gb)
    return cast(s.GpuRateKey, profile.gpu_type), float(profile.cu_per_hour), float(profile.vram_gb)

async def _persist_rate_overrides(
    conn: Any, existing: dict[s.GpuRateKey, tuple[float, s.GpuRateSource, str | None]], now_iso: str
) -> None:
    payload = json.dumps(
        {g: {"cu_per_hour": v[0], "source": v[1], "updated_at": v[2]} for g, v in existing.items()},
        separators=(",", ":"),
    )
    sql = (
        "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, "
        "updated_at = excluded.updated_at"
    )
    await conn.execute(sql, (GPU_CU_RATES_SETTINGS_KEY, payload, now_iso))

async def save_gpu_rate_override(
    db: Database, rate_key: s.GpuRateKey, cu_per_hour: float | None, *,
    source: Literal["calibrated", "custom"], only_if_not_custom: bool = False,
) -> bool:
    """Persist or clear one GPU/variant CU/hr rate in settings_kv; returns True if value changed."""
    canon = _canonical_rate_key(_ensure_valid_rate_key(rate_key))
    validated = _validate_gpu_cu_rate(canon, cu_per_hour) if cu_per_hour is not None else None
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        existing = await _fetch_rate_overrides(conn)
        cur = _lookup_rate_override(existing, canon)
        if only_if_not_custom and cur is not None and cur[1] == "custom":
            return False
        if validated is None:
            removed = existing.pop(canon, None) is not None
            if canon == "A100-40GB":
                removed = (existing.pop("A100", None) is not None) or removed
            if not removed:
                return False
        else:
            if cur is not None and abs(cur[0] - validated) < 0.005 and cur[1] == source:
                if canon == "A100-40GB" and "A100" in existing and canon not in existing:
                    existing.pop("A100", None)
                    existing[canon] = (validated, source, now_iso)
                    await _persist_rate_overrides(conn, existing, now_iso)
                return False
            if canon == "A100-40GB":
                existing.pop("A100", None)
            existing[canon] = (validated, source, now_iso)
        await _persist_rate_overrides(conn, existing, now_iso)
    return True

async def update_gpu_rates(
    db: Database, rates: dict[s.GpuRateKey, float | None]
) -> s.CatalogResponseDTO:
    """Batch-update or reset GPU/variant CU/hr custom rates and return the refreshed catalog."""
    validated: dict[s.GpuRateKey, float | None] = {}
    for raw_key, v in rates.items():
        canon = _canonical_rate_key(_ensure_valid_rate_key(raw_key))
        validated[canon] = _validate_gpu_cu_rate(canon, v) if v is not None else None
    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        existing = await _fetch_rate_overrides(conn)
        for canon, clean_val in validated.items():
            if canon == "A100-40GB":
                existing.pop("A100", None)
            if clean_val is None:
                existing.pop(canon, None)
            else:
                existing[canon] = (clean_val, "custom", now_iso)
        await _persist_rate_overrides(conn, existing, now_iso)
    return await get_effective_catalog(db)

async def get_effective_catalog(db: Database) -> s.CatalogResponseDTO:
    """Merge built-in models and GPU rate overrides from SQLite (strictly read-only)."""
    custom = await list_custom_models(db)
    gpus = await get_effective_gpu_profiles(db)
    merged: dict[str, s.ModelSpecDTO] = {m.id: m.model_copy(deep=True) for m in MODEL_SPECS}
    merged.update(custom)
    return s.CatalogResponseDTO(gpus=gpus, models=list(merged.values()))

def _check_vram_budget(gpu: s.GpuProfileDTO, specs: list[s.ModelSpecDTO]) -> float:
    total_vram = round(sum(item.vram_gb for item in specs), 3)
    gt = gpu.gpu_type
    if len(specs) > 1:
        max_budget = round(gpu.vram_gb - gpu.safety_headroom_gb, 3)
        if total_vram > max_budget:
            _bad_req(
                "vram_budget_exceeded",
                f"Selected co-host models require {total_vram:.1f} GB VRAM, exceeding {gt} "
                f"usable co-host budget of {max_budget:.1f} GB ({gpu.vram_gb:.1f} GB - "
                f"{gpu.safety_headroom_gb:.1f} GB safety headroom)",
                "models",
                {
                    "gpu_type": gt, "vram_required_gb": total_vram,
                    "vram_budget_gb": max_budget, "vram_total_gb": gpu.vram_gb,
                    "safety_headroom_gb": gpu.safety_headroom_gb,
                },
            )
    elif total_vram > gpu.vram_gb:
        _bad_req(
            "vram_budget_exceeded",
            f"Model '{specs[0].id}' requires {total_vram:.1f} GB VRAM, exceeding {gt} "
            f"capacity of {gpu.vram_gb:.1f} GB",
            "models",
            {
                "gpu_type": gt, "vram_required_gb": total_vram,
                "vram_budget_gb": gpu.vram_gb, "vram_total_gb": gpu.vram_gb,
            },
        )
    return total_vram

def validate_launch_selection(
    gpu_type: s.GpuType, model_ids: list[str], *,
    instance_mode: s.InstanceMode | None = None,
    custom_models: dict[str, s.ModelSpecDTO] | None = None,
) -> tuple[s.GpuProfileDTO, list[s.ModelSpecDTO], float]:
    """Validate GPU/model compatibility, single/multi/standalone_comfy mode, and VRAM budget."""
    if instance_mode == "standalone_comfy":
        if model_ids:
            _bad_req(
                "standalone_comfy_forbids_models",
                "纯净 ComfyUI 模式下不允许预设目录模型，请将 models 置空",
                "models", {"instance_mode": "standalone_comfy", "model_count": len(model_ids)},
            )
        return get_gpu_profile(gpu_type), [], 0.0
    if not model_ids:
        _bad_req(
            "empty_model_selection", "At least one model must be selected for launch", "models"
        )
    if len(set(model_ids)) != len(model_ids):
        _bad_req(
            "duplicate_models",
            "Duplicate model IDs are not permitted in a launch selection",
            "models",
        )
    if instance_mode == "single" and len(model_ids) > 1:
        _bad_req(
            "single_mode_requires_one_model",
            "单模型模式下每次仅允许挂载 1 个模型；如需混部请切换为多模型模式",
            "models", {"instance_mode": "single", "model_count": len(model_ids)},
        )
    gpu = get_gpu_profile(gpu_type)
    specs: list[s.ModelSpecDTO] = []
    for raw_id in model_ids:
        mid = raw_id.strip()
        cspec = custom_models.get(mid) if custom_models is not None else None
        spec = cspec.model_copy(deep=True) if cspec is not None else get_model_spec(mid)
        if spec is None:
            _bad_req("unknown_model", f"Unknown model ID: '{mid}'", "models")
        if gpu_type not in spec.compatible_gpus:
            _bad_req(
                "incompatible_gpu", f"Model '{spec.id}' is not compatible with GPU '{gpu_type}'",
                "models", {"model_id": spec.id, "gpu_type": gpu_type},
            )
        specs.append(spec)
    if len(specs) > 1 and instance_mode != "multi" and not gpu.supports_cohost:
        _bad_req(
            "cohost_not_supported", f"GPU '{gpu_type}' does not support co-hosting multiple models",
            "models", {"gpu_type": gpu_type, "model_count": len(specs)},
        )
    return gpu, specs, _check_vram_budget(gpu, specs)

async def validate_launch_selection_with_db(
    db: Database, gpu_type: s.GpuType, model_ids: list[str], *,
    instance_mode: s.InstanceMode | None = None,
) -> tuple[s.GpuProfileDTO, list[s.ModelSpecDTO], float]:
    """Validate GPU/model selection against built-in + custom SQLite models and effective rates."""
    custom = None if instance_mode == "standalone_comfy" else await list_custom_models(db)
    _gpu, specs, total_vram = validate_launch_selection(
        gpu_type, model_ids, instance_mode=instance_mode, custom_models=custom
    )
    return await get_effective_gpu_profile(db, gpu_type), specs, total_vram

def validate_comfy_workflow_json(workflow: dict[str, object] | None) -> dict[str, object] | None:
    """Validate an uploaded ComfyUI Export (API) JSON prompt graph."""
    if workflow is None:
        return None
    p = "comfy_workflow_json"
    if not workflow:
        _bad_req("invalid_comfy_workflow", "ComfyUI 工作流 JSON 不能为空（恢复默认请传 null）", p)
    if len(workflow) > 250:
        _bad_req("invalid_comfy_workflow", "ComfyUI 工作流节点数超过上限 (250)", p)
    for nid, node in workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            _bad_req(
                "invalid_comfy_workflow",
                f"工作流节点 '{nid}' 缺少 class_type；请使用 ComfyUI Save/Export (API) 格式", p,
            )
    return workflow

def validate_custom_nodes(nodes: list[s.ComfyNodeSpecDTO]) -> list[s.ComfyNodeSpecDTO]:
    """Validate custom node git repository URLs to block shell injection or non-HTTPS sources."""
    validated: list[s.ComfyNodeSpecDTO] = []
    for item in nodes:
        url = item.repo_url.strip()
        if ".." in url or not _SAFE_NODE_URL_PATTERN.fullmatch(url):
            _bad_req(
                "invalid_custom_node_url",
                f"不支持的节点地址 '{item.repo_url}'；仅允许 github.com 或 huggingface.co",
                "custom_nodes",
            )
        name = item.name.strip() if isinstance(item.name, str) and item.name.strip() else None
        if name is not None and (".." in name or "/" in name or "\\" in name):
            _bad_req("invalid_custom_node_name", f"非法节点目录名 '{name}'", "custom_nodes")
        validated.append(item.model_copy(update={"repo_url": url, "name": name}))
    return validated

def validate_hf_files(files: list[s.HfWeightFileDTO]) -> list[s.HfWeightFileDTO]:
    """Validate Hugging Face weight file download specs against path traversal."""
    validated: list[s.HfWeightFileDTO] = []
    for item in files:
        repo = item.repo_id.strip()
        if ".." in repo or not _HF_REPO_PATTERN.fullmatch(repo):
            _bad_req(
                "invalid_hf_repo", f"非法 HF 仓库 '{item.repo_id}'，应为 owner/repo", "hf_files"
            )
        fname = item.filename.strip()
        if not fname or fname.startswith(("/", "\\")) or ".." in fname.split("/") or "\\" in fname:
            _bad_req("invalid_hf_filename", f"非法权重文件路径 '{item.filename}'", "hf_files")
        raw_ln = item.local_name
        lname = raw_ln.strip() if isinstance(raw_ln, str) and raw_ln.strip() else None
        if lname is not None and (lname.startswith(("/", "\\")) or ".." in lname or "/" in lname):
            _bad_req("invalid_hf_filename", f"非法本地保存文件名 '{lname}'", "hf_files")
        upd = {"repo_id": repo, "filename": fname, "local_name": lname}
        validated.append(item.model_copy(update=upd))
    return validated

def validate_custom_model_spec(spec: s.ModelSpecDTO) -> s.ModelSpecDTO:
    """Normalize and validate an imported/custom model spec before persistence."""
    cid = spec.id.strip()
    if not MODEL_ID_PATTERN.fullmatch(cid):
        _bad_req(
            "invalid_model_id", f"Invalid model id '{spec.id}': ^[a-zA-Z0-9._-]{{2,64}}$", "models"
        )
    if spec.vram_gb <= 0:
        _bad_req("invalid_vram", f"Model '{cid}' vram_gb must be > 0", "models")
    if not spec.compatible_gpus:
        _bad_req("invalid_compatible_gpus", f"Model '{cid}' must specify compatible GPUs", "models")
    return spec.model_copy(
        update={
            "id": cid, "source": "custom",
            "comfy_workflow_json": validate_comfy_workflow_json(spec.comfy_workflow_json),
            "custom_nodes": validate_custom_nodes(spec.custom_nodes),
            "hf_files": validate_hf_files(spec.hf_files),
        }
    )

def serialize_model_spec(spec: s.ModelSpecDTO) -> str:
    """Serialize validated custom ModelSpecDTO to compact JSON."""
    return json.dumps(spec.model_dump(mode="json"), separators=(",", ":"))
