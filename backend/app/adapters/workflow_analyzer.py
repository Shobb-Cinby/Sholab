"""ComfyUI workflow dependency analyzer supporting UI Graph JSON and API Prompt JSON."""

from __future__ import annotations

import re
import urllib.parse
from pathlib import PurePosixPath
from typing import Any, Literal, cast

from app.errors import AppError
from app.schemas import (
    ComfyModelSubdir,
    InstalledModelFileDTO,
    WorkflowAnalyzeResponseDTO,
    WorkflowModelRequirementDTO,
)

_ALLOWED_SUBDIRS: tuple[ComfyModelSubdir, ...] = (
    "checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
    "controlnet", "upscale_models", "audio_encoders", "clip_vision",
    "ultralytics/bbox", "ultralytics/segm", "sams", "background_removal",
)
_SUBDIR_SET: frozenset[str] = frozenset(_ALLOWED_SUBDIRS)
_SUBDIR_ALIASES: dict[str, tuple[str, ...]] = {
    "diffusion_models": ("diffusion_models", "unet"), "unet": ("unet", "diffusion_models"),
    "text_encoders": ("text_encoders", "clip"), "clip": ("clip", "text_encoders"),
}
_WEIGHT_EXTENSIONS = (".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin", ".sft", ".onnx")
_UI_NODE_TYPE_SUBDIR: dict[str, ComfyModelSubdir] = {
    "CheckpointLoaderSimple": "checkpoints", "CheckpointLoader": "checkpoints",
    "CheckpointLoaderNF4": "checkpoints", "unCLIPCheckpointLoader": "checkpoints",
    "UNETLoader": "diffusion_models", "UnetLoaderGGUF": "diffusion_models",
    "UnetLoaderGGUFAdvanced": "diffusion_models",
    "DiffusionModelLoader": "diffusion_models", "ModelLoader": "diffusion_models",
    "VAELoader": "vae", "CLIPLoader": "text_encoders", "CLIPLoaderGGUF": "text_encoders",
    "DualCLIPLoader": "text_encoders", "DualCLIPLoaderGGUF": "text_encoders",
    "TripleCLIPLoader": "text_encoders", "TripleCLIPLoaderGGUF": "text_encoders",
    "QuadrupleCLIPLoader": "text_encoders", "QuadrupleCLIPLoaderGGUF": "text_encoders",
    "LoraLoader": "loras", "LoraLoaderModelOnly": "loras",
    "Power Lora Loader (rgthree)": "loras",
    "ControlNetLoader": "controlnet",
    "DiffControlNetLoader": "controlnet", "ControlNetLoaderAdvanced": "controlnet",
    "LLLiteLoader": "controlnet",
    "UpscaleModelLoader": "upscale_models", "CLIPVisionLoader": "clip_vision",
    "AudioEncoderLoader": "audio_encoders", "UltralyticsDetectorProvider": "ultralytics/bbox",
    "SAMLoader": "sams", "LoadBackgroundRemovalModel": "background_removal",
    "RMBG": "background_removal", "AILab_RMBG": "background_removal",
    "BiRefNetModelLoader": "background_removal", "BiRefNet_Hugo": "background_removal",
}
_API_INPUT_SUBDIR: dict[str, ComfyModelSubdir] = {
    "ckpt_name": "checkpoints", "checkpoint_name": "checkpoints",
    "unet_name": "diffusion_models", "diffusion_model": "diffusion_models",
    "diffusion_model_name": "diffusion_models", "gguf_name": "diffusion_models",
    "vae_name": "vae", "clip_name": "text_encoders", "clip_name1": "text_encoders",
    "clip_name2": "text_encoders", "clip_name3": "text_encoders", "clip_name4": "text_encoders",
    "text_encoder": "text_encoders", "text_encoder_1": "text_encoders",
    "text_encoder_2": "text_encoders", "t5_name": "text_encoders", "lora_name": "loras",
    "lora_01": "loras", "lora_02": "loras", "lora_03": "loras",
    "lora_1": "loras", "lora_2": "loras", "lora_3": "loras", "lora_4": "loras",
    "lora_name_1": "loras", "lora_name_2": "loras", "lora_name_3": "loras",
    "control_net_name": "controlnet",
    "clip_vision_name": "clip_vision", "audio_encoder_name": "audio_encoders",
    "bg_removal_name": "background_removal",
}
_HF_RESOLVE_RE = re.compile(
    r"^https?://huggingface\.co/([a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+)/(?:resolve|blob)/[^/]+/(.+)$"
)
_INLINE_HF_URL_RE = re.compile(
    r"https?://huggingface\.co/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+/(?:resolve|blob)/[^\s)\"'>]+"
)
_SUBDIR_ALIAS_MAP: dict[str, ComfyModelSubdir] = {
    "checkpoint": "checkpoints", "diffusion_model": "diffusion_models", "lora": "loras",
    "clip_l": "text_encoders", "text_encoder": "text_encoders", "upscale": "upscale_models",
    "controlnets": "controlnet", "sam": "sams", "bg_removal": "background_removal",
}


def parse_hf_resolve_url(url: str | None) -> tuple[str, str] | None:
    """Extract (repo_id, repo_filename) from a Hugging Face resolve/blob URL."""
    if not url or not isinstance(url, str):
        return None
    match = _HF_RESOLVE_RE.fullmatch(url.strip().split("?", 1)[0].split("#", 1)[0])
    if not match:
        return None
    repo_id = match.group(1)
    repo_filename = urllib.parse.unquote(match.group(2)).lstrip("/")
    if not repo_id or not repo_filename or ".." in repo_filename.split("/"):
        return None
    return repo_id, repo_filename


def _normalize_subdir(raw: Any, default: ComfyModelSubdir = "diffusion_models") -> ComfyModelSubdir:
    cleaned = str(raw or "").strip().lower().replace("\\", "/").strip("/")
    if cleaned in _SUBDIR_SET:
        return cast(ComfyModelSubdir, cleaned)
    for suffix, target in (
        ("ultralytics/bbox", "ultralytics/bbox"), ("bbox", "ultralytics/bbox"),
        ("ultralytics/segm", "ultralytics/segm"), ("segm", "ultralytics/segm"),
        ("/sams", "sams"), ("sams", "sams"),
    ):
        if cleaned == suffix or (len(suffix) > 4 and cleaned.endswith(suffix)):
            return cast(ComfyModelSubdir, target)
    if "/" in cleaned:
        cleaned = cleaned.split("/")[-1]
    return cast(ComfyModelSubdir, cleaned) if cleaned in _SUBDIR_SET else _SUBDIR_ALIAS_MAP.get(
        cleaned, default
    )


def _infer_model_name_subdir(
    node_type: str, raw_val: Any, *, fallback: ComfyModelSubdir = "upscale_models"
) -> ComfyModelSubdir:
    raw_str = str(raw_val or "").strip().lower().replace("\\", "/")
    node_low = node_type.strip().lower()
    if "ultralytics" in node_low or raw_str.startswith(("bbox/", "segm/")):
        return "ultralytics/segm" if (
            raw_str.startswith("segm/") or "-seg." in raw_str or "_seg." in raw_str
        ) else "ultralytics/bbox"
    if "samloader" in node_low or raw_str.startswith("sam_"):
        return "sams"
    if (
        "rmbg" in node_low
        or "birefnet" in node_low
        or "background_removal" in node_low
        or "birefnet" in raw_str
        or "rmbg" in raw_str
    ):
        return "background_removal"
    return _UI_NODE_TYPE_SUBDIR.get(node_type) or fallback


def _looks_like_weight_filename(val: Any) -> str | None:
    if not isinstance(val, str) or not val.strip():
        return None
    name = PurePosixPath(val.strip().replace("\\", "/")).name
    return name if name and not name.startswith(".") and ".." not in name and name.lower().endswith(
        _WEIGHT_EXTENSIONS
    ) else None


def _merge_requirement(
    acc: dict[tuple[str, str], WorkflowModelRequirementDTO], *,
    filename: str, target_subdir: ComfyModelSubdir, node_type: str, url: str | None = None,
) -> None:
    grp = (
        "diffusion_models" if target_subdir in {"diffusion_models", "unet"}
        else "text_encoders" if target_subdir in {"text_encoders", "clip"} else target_subdir
    )
    key = (grp, filename.lower())
    parsed_hf = parse_hf_resolve_url(url)
    repo_id, repo_filename = (parsed_hf[0], parsed_hf[1]) if parsed_hf else (None, None)
    cleaned_url = url.strip() if isinstance(url, str) and url.strip() else None
    if (existing := acc.get(key)) is None:
        src: Literal["workflow"] | None = "workflow" if (cleaned_url or repo_id) else None
        acc[key] = WorkflowModelRequirementDTO(
            filename=filename, target_subdir=target_subdir,
            node_types=[node_type] if node_type else [], url=cleaned_url, repo_id=repo_id,
            repo_filename=repo_filename, source_origin=src,
        )
        return
    if node_type and node_type not in existing.node_types:
        existing.node_types.append(node_type)
    if not existing.url and cleaned_url:
        existing.url, existing.source_origin = cleaned_url, existing.source_origin or "workflow"
    if not existing.repo_id and repo_id:
        existing.repo_id, existing.repo_filename = repo_id, repo_filename
        existing.source_origin = existing.source_origin or "workflow"


def _is_node_disabled(node: dict[str, Any]) -> bool:
    """Return True for LiteGraph muted (mode=2) or bypassed (mode=4) nodes."""
    return node.get("mode") in (2, 4)


def _collect_ui_graph_nodes(workflow_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect active UI graph nodes across root graph and ComfyUI Subgraphs."""
    subgraph_index: dict[str, dict[str, Any]] = {}

    def _index_subgraphs(graph_obj: dict[str, Any], depth: int) -> None:
        if depth > 8:
            return
        defs = graph_obj.get("definitions")
        for lst in (
            defs.get("subgraphs") if isinstance(defs, dict) else None,
            graph_obj.get("subgraphs"),
        ):
            for sg in lst if isinstance(lst, list) else ():
                if not isinstance(sg, dict):
                    continue
                if sid := str(sg.get("id") or ""):
                    subgraph_index[sid] = sg
                _index_subgraphs(sg, depth + 1)

    _index_subgraphs(workflow_json, 0)

    def _has_subgraph_ref(graph_obj: dict[str, Any], depth: int) -> bool:
        if depth > 8 or not subgraph_index:
            return False
        nodes = graph_obj.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if isinstance(node, dict) and str(node.get("type") or "") in subgraph_index:
                    return True
        defs = graph_obj.get("definitions")
        for lst in (
            defs.get("subgraphs") if isinstance(defs, dict) else None,
            graph_obj.get("subgraphs"),
        ):
            for sg in lst if isinstance(lst, list) else ():
                if isinstance(sg, dict) and _has_subgraph_ref(sg, depth + 1):
                    return True
        return False

    uses_explicit_refs = _has_subgraph_ref(workflow_json, 0)
    collected: list[dict[str, Any]] = []
    visited: set[str] = set()

    def _walk(graph_obj: dict[str, Any], depth: int) -> None:
        if depth > 8:
            return
        nodes = graph_obj.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict) or _is_node_disabled(node):
                    continue
                collected.append(node)
                ntype = str(node.get("type") or "")
                if (
                    uses_explicit_refs
                    and ntype
                    and ntype in subgraph_index
                    and ntype not in visited
                ):
                    visited.add(ntype)
                    _walk(subgraph_index[ntype], depth + 1)
        if not uses_explicit_refs:
            defs = graph_obj.get("definitions")
            for lst in (
                defs.get("subgraphs") if isinstance(defs, dict) else None,
                graph_obj.get("subgraphs"),
            ):
                for sg in lst if isinstance(lst, list) else ():
                    if isinstance(sg, dict):
                        _walk(sg, depth + 1)

    _walk(workflow_json, 0)
    return collected


def _extract_markdown_url_hints(nodes: list[dict[str, Any]]) -> dict[str, str]:
    hints: dict[str, str] = {}
    for node in nodes:
        ntype = str(node.get("type") or "").strip().lower()
        if "note" not in ntype and "markdown" not in ntype:
            continue
        for box in (node.get("widgets_values"), node.get("widgets_values_named")):
            vals = box if isinstance(box, list) else box.values() if isinstance(box, dict) else ()
            for text in (v for v in vals if isinstance(v, str)):
                for raw_url in _INLINE_HF_URL_RE.findall(text):
                    if (p := parse_hf_resolve_url(raw_url)) and _looks_like_weight_filename(
                        base := PurePosixPath(p[1]).name
                    ):
                        hints.setdefault(base.lower(), raw_url.split("?", 1)[0])
    return hints


def _extract_named_inputs(
    reqs: dict[tuple[str, str], WorkflowModelRequirementDTO], mapping: dict[str, Any], ntype: str
) -> None:
    for k, v in mapping.items():
        kl = str(k).strip().lower()
        if isinstance(v, dict) and v.get("on") is True and "lora" in v:
            if fname := _looks_like_weight_filename(v.get("lora")):
                _merge_requirement(reqs, filename=fname, target_subdir="loras", node_type=ntype)
            continue
        sub = _API_INPUT_SUBDIR.get(kl) or (
            _infer_model_name_subdir(ntype, v) if kl == "model_name" else None
        )
        if sub is None and re.fullmatch(r"lora(?:_name)?_\d+", kl):
            sub = "loras"
        if sub is not None and (fname := _looks_like_weight_filename(v)):
            _merge_requirement(reqs, filename=fname, target_subdir=sub, node_type=ntype)


def _analyze_ui_nodes(
    all_nodes: list[dict[str, Any]], reqs: dict[tuple[str, str], WorkflowModelRequirementDTO]
) -> None:
    hints = _extract_markdown_url_hints(all_nodes)
    for node in all_nodes:
        if _is_node_disabled(node):
            continue
        ntype = str(node.get("type") or node.get("title") or "").strip()
        default_sub = _UI_NODE_TYPE_SUBDIR.get(ntype, "diffusion_models")
        props = node.get("properties")
        for entry in (props.get("models") if isinstance(props, dict) else None) or ():
            if not isinstance(entry, dict):
                continue
            fname = _looks_like_weight_filename(entry.get("name")) or (
                str(entry.get("name") or "").strip() or None
            )
            if isinstance(fname, str) and any(s in fname for s in ("/", "\\", "..")):
                fname = PurePosixPath(fname.replace("\\", "/")).name
            if fname and ".." not in fname:
                url = entry.get("url")
                _merge_requirement(
                    reqs, filename=fname,
                    target_subdir=_normalize_subdir(entry.get("directory"), default=default_sub),
                    node_type=ntype or "WorkflowModel", url=url if isinstance(url, str) else None,
                )
        widgets = node.get("widgets_values")
        if isinstance(widgets, list):
            for val in widgets:
                if isinstance(val, dict) and val.get("on") is True and "lora" in val:
                    if fname := _looks_like_weight_filename(val.get("lora")):
                        _merge_requirement(
                            reqs, filename=fname, target_subdir="loras",
                            node_type=ntype or "PowerLoraLoader",
                        )
                    continue
                if ntype in _UI_NODE_TYPE_SUBDIR and (fname := _looks_like_weight_filename(val)):
                    sub = _infer_model_name_subdir(ntype, val) if ntype in {
                        "UltralyticsDetectorProvider", "SAMLoader"
                    } else _UI_NODE_TYPE_SUBDIR[ntype]
                    _merge_requirement(reqs, filename=fname, target_subdir=sub, node_type=ntype)
        elif isinstance(widgets, dict):
            _extract_named_inputs(reqs, widgets, ntype or "WorkflowNode")
        if isinstance(named := node.get("widgets_values_named"), dict):
            _extract_named_inputs(reqs, named, ntype or "Subgraph")
    for req in reqs.values():
        if not req.url and hints and (hurl := hints.get(req.filename.lower())):
            req.url, req.source_origin = hurl, req.source_origin or "workflow"
            if (parsed := parse_hf_resolve_url(hurl)) and not req.repo_id:
                req.repo_id, req.repo_filename = parsed


def analyze_comfy_workflow(
    *, runtime_id: str, workflow_json: dict[str, Any],
    installed_folders: dict[str, list[InstalledModelFileDTO]],
    disk_free_gb: float | None = None,
    models_on_gdrive: bool = False,
) -> WorkflowAnalyzeResponseDTO:
    """Parse ComfyUI UI graph (including Subgraphs) or API prompt JSON and diff installed models."""
    if not isinstance(workflow_json, dict) or not workflow_json:
        raise AppError(
            status_code=400, code="invalid_workflow_json",
            message="请提供有效的 ComfyUI 工作流 JSON 对象。", param="workflow_json",
        )
    reqs: dict[tuple[str, str], WorkflowModelRequirementDTO] = {}
    fmt: Literal["ui_graph", "api_prompt"]
    if isinstance(workflow_json.get("nodes"), list):
        fmt = "ui_graph"
        _analyze_ui_nodes(_collect_ui_graph_nodes(workflow_json), reqs)
    else:
        fmt, has_api = "api_prompt", False
        for node_val in workflow_json.values():
            if (
                isinstance(node_val, dict)
                and (ct := str(node_val.get("class_type") or "").strip())
                and isinstance(inputs := node_val.get("inputs"), dict)
            ):
                has_api = True
                _extract_named_inputs(reqs, inputs, ct)
        if not has_api:
            raise AppError(
                400, "unrecognized_workflow_format",
                "未能识别该 JSON 为 ComfyUI 工作流（既非前端导出 JSON，也非 API Prompt）。",
                param="workflow_json",
            )
    lookup: dict[str, dict[str, tuple[str, InstalledModelFileDTO]]] = {}
    for sub, entries in installed_folders.items():
        bucket: dict[str, tuple[str, InstalledModelFileDTO]] = {}
        for it in entries:
            bname = PurePosixPath(it.filename.replace("\\", "/")).name.lower()
            if not bname:
                continue
            prev = bucket.get(bname)
            if prev is None or (
                prev[1].storage_location != "local" and it.storage_location == "local"
            ):
                bucket[bname] = (sub, it)
        lookup[sub] = bucket
    items: list[WorkflowModelRequirementDTO] = []
    for req in reqs.values():
        match: tuple[str, InstalledModelFileDTO] | None = None
        for cand in _SUBDIR_ALIASES.get(req.target_subdir, (req.target_subdir,)):
            if (found := lookup.get(cand, {}).get(req.filename.lower())) is not None:
                if match is None or (
                    match[1].storage_location != "local" and found[1].storage_location == "local"
                ):
                    match = found
                if match[1].storage_location == "local":
                    break
        if match is not None:
            matched_sub, entry = match
            items.append(req.model_copy(update={
                "installed": True,
                "installed_in": matched_sub,
                "storage_location": entry.storage_location,
                "size_bytes": entry.size_bytes if entry.size_bytes > 0 else None,
            }))
        else:
            items.append(req.model_copy(update={
                "installed": False,
                "installed_in": None,
                "storage_location": "missing",
                "size_bytes": None,
            }))
    storage_order = {"missing": 0, "gdrive": 1, "local": 2}
    items.sort(
        key=lambda r: (storage_order[r.storage_location], r.target_subdir, r.filename.lower())
    )
    local_cnt = sum(1 for i in items if i.storage_location == "local")
    gdrive_cnt = sum(1 for i in items if i.storage_location == "gdrive")
    inst_cnt = local_cnt + gdrive_cnt
    return WorkflowAnalyzeResponseDTO(
        runtime_id=runtime_id, format=fmt, total_required=len(items),
        installed_count=inst_cnt, local_count=local_cnt, gdrive_only_count=gdrive_cnt,
        missing_count=len(items) - inst_cnt, models_on_gdrive=models_on_gdrive,
        disk_free_gb=disk_free_gb, requirements=items,
    )
