"""Convert ComfyUI API-format prompt graphs into LiteGraph UI workflow JSON."""

from __future__ import annotations

import copy
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, cast

from app.errors import AppError

_WIDGET_TYPES: frozenset[str] = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})
_FORBIDDEN_FILENAME_RE: re.Pattern[str] = re.compile(r'[:\\/*?"<>|\x00-\x1f]+')
_MULTI_SPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_MAX_STEM_LEN = 80


def _as_dict(val: Any) -> dict[str, Any]:
    return cast(dict[str, Any], val) if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


@dataclass(frozen=True, slots=True)
class ComfyUiConversionResult:
    workflow_json: dict[str, Any]
    node_count: int
    link_count: int
    missing_nodes: list[str]
    warnings: list[str]


def _clean_stem(raw: str) -> str:
    cleaned = raw.replace("..", " ")
    cleaned = _FORBIDDEN_FILENAME_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip(" ._-")
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5].strip(" ._-")
    return cleaned[:_MAX_STEM_LEN].strip(" ._-")


def sanitize_comfy_workflow_filename(raw_name: str | None, fallback_stem: str = "workflow") -> str:
    """Produce a safe single-segment `.json` filename for ComfyUI userdata/workflows/."""
    stem = _clean_stem(raw_name or "") or _clean_stem(fallback_stem) or "workflow"
    return f"{stem}.json"


_MAX_OUTPUT_SLOT_INDEX = 128


def _parse_link(val: Any, id_map: dict[str, int]) -> tuple[str, int] | None:
    if (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and not isinstance(val[0], bool)
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
        and val[1] >= 0
    ):
        if val[1] > _MAX_OUTPUT_SLOT_INDEX:
            raise AppError(
                400,
                "invalid_comfy_workflow",
                f"ComfyUI link output slot index {val[1]} exceeds safe limit "
                f"({_MAX_OUTPUT_SLOT_INDEX})",
            )
        src_key = str(val[0])
        if src_key in id_map:
            return src_key, int(val[1])
    return None


def _default_widget_value(type_spec: Any, type_name: str, cfg: dict[str, Any]) -> Any:
    if "default" in cfg and cfg["default"] is not None:
        return copy.deepcopy(cfg["default"])
    if isinstance(type_spec, list) and type_spec:
        return copy.deepcopy(type_spec[0])
    if type_name == "COMBO":
        opts = cfg.get("options")
        if isinstance(opts, list) and opts:
            return copy.deepcopy(opts[0])
        return ""
    if type_name == "BOOLEAN":
        return False
    if type_name == "INT":
        return int(cfg.get("min", 0)) if isinstance(cfg.get("min"), int) else 0
    if type_name == "FLOAT":
        return float(cfg.get("min", 0.0)) if isinstance(cfg.get("min"), (int, float)) else 0.0
    return ""


def _build_id_map(keys: list[str]) -> dict[str, int]:
    id_map: dict[str, int] = {}
    used: set[int] = set()
    for key in keys:
        if key.isdigit() and (num := int(key)) > 0 and num not in used:
            id_map[key] = num
            used.add(num)
    next_id = max(used, default=0) + 1
    for key in keys:
        if key not in id_map:
            while next_id in used:
                next_id += 1
            id_map[key] = next_id
            used.add(next_id)
            next_id += 1
    return id_map


def _topological_layers(
    keys: list[str], valid_nodes: dict[str, dict[str, Any]], id_map: dict[str, int]
) -> tuple[list[str], dict[str, int]]:
    preds: dict[str, set[str]] = {k: set() for k in keys}
    succs: dict[str, list[str]] = {k: [] for k in keys}
    for dst in keys:
        for val in valid_nodes[dst]["inputs"].values():
            if (link := _parse_link(val, id_map)) is not None and link[0] != dst:
                src = link[0]
                if src not in preds[dst]:
                    preds[dst].add(src)
                    succs[src].append(dst)

    indeg: dict[str, int] = {k: len(preds[k]) for k in keys}
    depth: dict[str, int] = {k: 0 for k in keys}
    queue: deque[str] = deque(k for k in keys if indeg[k] == 0)
    ordered: list[str] = []
    while queue:
        cur = queue.popleft()
        ordered.append(cur)
        for nxt in succs[cur]:
            depth[nxt] = max(depth[nxt], depth[cur] + 1)
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(ordered) < len(keys):
        seen = set(ordered)
        for k in keys:
            if k not in seen:
                parent_depths = [depth[p] + 1 for p in preds[k] if p in seen]
                depth[k] = max(parent_depths, default=0)
                ordered.append(k)
                seen.add(k)
    return ordered, depth


def convert_api_prompt_to_ui_workflow(
    api_prompt: dict[str, Any], object_info: dict[str, Any]
) -> ComfyUiConversionResult:
    """Convert a ComfyUI API prompt dict to a LiteGraph v0.4 UI workflow dict."""
    valid_nodes: dict[str, dict[str, Any]] = {}
    for raw_k, raw_v in api_prompt.items():
        if (
            isinstance(raw_v, dict)
            and isinstance(raw_v.get("class_type"), str)
            and raw_v["class_type"].strip()
            and isinstance(raw_v.get("inputs"), dict)
        ):
            valid_nodes[str(raw_k)] = raw_v

    if not valid_nodes:
        raise AppError(
            status_code=400,
            code="invalid_comfy_workflow",
            message="ComfyUI API JSON 不包含有效节点",
        )

    keys = list(valid_nodes.keys())
    id_map = _build_id_map(keys)
    ordered_keys, depth_map = _topological_layers(keys, valid_nodes, id_map)

    max_out_slot: dict[str, int] = defaultdict(lambda: -1)
    for dst_key in keys:
        for val in valid_nodes[dst_key]["inputs"].values():
            if (link := _parse_link(val, id_map)) is not None:
                src_key, src_slot = link
                max_out_slot[src_key] = max(max_out_slot[src_key], src_slot)

    missing_nodes: list[str] = []
    missing_seen: set[str] = set()
    warnings: list[str] = []
    pending_links: list[tuple[int, str, int, int, int, str]] = []
    ui_nodes_by_key: dict[str, dict[str, Any]] = {}
    next_link_id = 1

    for order_idx, key in enumerate(ordered_keys):
        node_raw = valid_nodes[key]
        class_type = str(node_raw["class_type"]).strip()
        api_inputs = dict(node_raw["inputs"])
        ui_id = id_map[key]
        info = object_info.get(class_type)

        node_inputs: list[dict[str, Any]] = []
        widgets_values: list[Any] = []
        node_outputs: list[dict[str, Any]] = []

        if isinstance(info, dict):
            input_block = _as_dict(info.get("input"))
            req_map = _as_dict(input_block.get("required"))
            opt_map = _as_dict(input_block.get("optional"))
            ord_block = _as_dict(info.get("input_order"))
            raw_req_ord = ord_block.get("required")
            raw_opt_ord = ord_block.get("optional")
            req_order = _as_list(raw_req_ord) if isinstance(raw_req_ord, list) else list(req_map.keys())  # noqa: E501
            opt_order = _as_list(raw_opt_ord) if isinstance(raw_opt_ord, list) else list(opt_map.keys())  # noqa: E501

            seen_in_names: set[str] = set()
            has_force_input = False
            implicit_seeds: list[str] = []

            for is_opt, order_list, spec_map in (
                (False, req_order, req_map),
                (True, opt_order, opt_map),
            ):
                for in_name in order_list:
                    if (
                        not isinstance(in_name, str)
                        or in_name not in spec_map
                        or in_name in seen_in_names
                    ):
                        continue
                    seen_in_names.add(in_name)
                    spec = spec_map[in_name]
                    if not isinstance(spec, (list, tuple)) or not spec:
                        continue
                    raw_t = spec[0]
                    cfg = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    is_list_combo = isinstance(raw_t, list)
                    type_name = "COMBO" if is_list_combo else (str(raw_t) if isinstance(raw_t, str) else "*")  # noqa: E501
                    force_input = bool(cfg.get("forceInput", False))
                    if force_input:
                        has_force_input = True
                    is_widget = (is_list_combo or type_name in _WIDGET_TYPES) and not force_input

                    has_api_val = in_name in api_inputs
                    parsed_link = _parse_link(api_inputs.get(in_name), id_map) if has_api_val else None  # noqa: E501
                    link_id: int | None = None
                    if parsed_link is not None:
                        link_id = next_link_id
                        next_link_id += 1
                        dst_slot = len(node_inputs)
                        pending_links.append(
                            (link_id, parsed_link[0], parsed_link[1], ui_id, dst_slot, type_name)
                        )

                    if not is_widget:
                        slot_obj: dict[str, Any] = {
                            "name": in_name,
                            "type": type_name,
                            "link": link_id,
                        }
                        if is_opt:
                            slot_obj["shape"] = 7
                        node_inputs.append(slot_obj)
                    else:
                        if has_api_val and parsed_link is None:
                            wval = copy.deepcopy(api_inputs[in_name])
                        else:
                            wval = _default_widget_value(raw_t, type_name, cfg)
                        widgets_values.append(wval)
                        if parsed_link is not None:
                            w_slot: dict[str, Any] = {
                                "name": in_name,
                                "type": type_name,
                                "widget": {"name": in_name},
                                "link": link_id,
                            }
                            if is_opt:
                                w_slot["shape"] = 7
                            node_inputs.append(w_slot)

                        cag = cfg.get("control_after_generate")
                        if cag is True or isinstance(cag, str) or (
                            cag is not False and type_name == "INT" and in_name in ("seed", "noise_seed")  # noqa: E501
                        ):
                            widgets_values.append("fixed")
                            if cag is None and in_name in ("seed", "noise_seed"):
                                implicit_seeds.append(in_name)

            if has_force_input and implicit_seeds:
                warnings.append(
                    f"节点 {class_type} (#{ui_id}) 同时包含 forceInput 与隐式 "
                    f"{', '.join(implicit_seeds)}，若未修补节点源码在网页端连续重载可能发生参数移位"
                )

            for extra_k, extra_v in api_inputs.items():
                if extra_k not in seen_in_names and (
                    extra_link := _parse_link(extra_v, id_map)
                ) is not None:
                    link_id = next_link_id
                    next_link_id += 1
                    dst_slot = len(node_inputs)
                    pending_links.append(
                        (link_id, extra_link[0], extra_link[1], ui_id, dst_slot, "*")
                    )
                    node_inputs.append({"name": extra_k, "type": "*", "link": link_id})

            out_types = _as_list(info.get("output"))
            out_names = _as_list(info.get("output_name"))
            out_total = max(len(out_types), max_out_slot[key] + 1)
            for sidx in range(out_total):
                if sidx < len(out_types):
                    raw_ot = out_types[sidx]
                    otype = "COMBO" if isinstance(raw_ot, list) else str(raw_ot)
                else:
                    otype = "*"
                oname = (
                    str(out_names[sidx])
                    if sidx < len(out_names) and out_names[sidx]
                    else otype
                )
                node_outputs.append({
                    "name": oname,
                    "type": otype,
                    "links": [],
                    "slot_index": sidx,
                })
        else:
            if class_type not in missing_seen:
                missing_seen.add(class_type)
                missing_nodes.append(class_type)
            for in_name, in_val in api_inputs.items():
                if (parsed_link := _parse_link(in_val, id_map)) is not None:
                    link_id = next_link_id
                    next_link_id += 1
                    dst_slot = len(node_inputs)
                    pending_links.append(
                        (link_id, parsed_link[0], parsed_link[1], ui_id, dst_slot, "*")
                    )
                    node_inputs.append({"name": in_name, "type": "*", "link": link_id})
                else:
                    widgets_values.append(copy.deepcopy(in_val))
                    if (
                        in_name in ("seed", "noise_seed")
                        and isinstance(in_val, int)
                        and not isinstance(in_val, bool)
                    ):
                        widgets_values.append("fixed")
            out_total = max(1 if max_out_slot[key] >= 0 else 0, max_out_slot[key] + 1)
            for sidx in range(out_total):
                node_outputs.append({
                    "name": f"OUT_{sidx}",
                    "type": "*",
                    "links": [],
                    "slot_index": sidx,
                })

        ui_node: dict[str, Any] = {
            "id": ui_id,
            "type": class_type,
            "pos": [60, 60],
            "size": [320, 120],
            "flags": {},
            "order": order_idx,
            "mode": 0,
            "inputs": node_inputs,
            "outputs": node_outputs,
            "properties": {"Node name for S&R": class_type},
            "widgets_values": widgets_values,
        }
        meta = node_raw.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("title"), str) and meta["title"].strip():
            ui_node["title"] = meta["title"].strip()
        ui_nodes_by_key[key] = ui_node

    ui_links: list[list[Any]] = []
    for link_id, src_key, src_slot, dst_id, dst_slot, dst_type in pending_links:
        src_node = ui_nodes_by_key[src_key]
        src_outs: list[dict[str, Any]] = src_node["outputs"]
        while len(src_outs) <= src_slot:
            sidx = len(src_outs)
            src_outs.append({"name": dst_type, "type": dst_type, "links": [], "slot_index": sidx})
        src_out = src_outs[src_slot]
        src_out["links"].append(link_id)
        link_type = str(src_out.get("type") or dst_type or "*")
        if link_type == "*" and dst_type != "*":
            link_type = dst_type
        ui_links.append([link_id, src_node["id"], src_slot, dst_id, dst_slot, link_type])

    for ui_node in ui_nodes_by_key.values():
        for out_slot in ui_node["outputs"]:
            if not out_slot["links"]:
                out_slot["links"] = None

    # Layout nodes cleanly left-to-right by DAG depth column
    cols: dict[int, list[str]] = defaultdict(list)
    for key in ordered_keys:
        cols[depth_map[key]].append(key)

    col_x = 60
    for depth in sorted(cols.keys()):
        col_keys = cols[depth]
        col_w = 340
        cur_y = 60
        for key in col_keys:
            nd = ui_nodes_by_key[key]
            wv_count = len(nd["widgets_values"])
            slot_count = max(len(nd["inputs"]), len(nd["outputs"]))
            has_long_text = any(
                isinstance(v, str) and (len(v) > 80 or "\n" in v)
                for v in nd["widgets_values"]
            )
            width = 380 if has_long_text else 320
            height = max(82, 54 + slot_count * 22 + wv_count * 28 + (70 if has_long_text else 0))
            height = min(height, 760)
            nd["pos"] = [col_x, cur_y]
            nd["size"] = [width, height]
            col_w = max(col_w, width)
            cur_y += height + 48
        col_x += col_w + 80

    ordered_ui_nodes = [ui_nodes_by_key[k] for k in ordered_keys]
    last_node_id = max((int(n["id"]) for n in ordered_ui_nodes), default=0)
    last_link_id = max((int(lk[0]) for lk in ui_links), default=0)

    workflow_json: dict[str, Any] = {
        "last_node_id": last_node_id,
        "last_link_id": last_link_id,
        "nodes": ordered_ui_nodes,
        "links": ui_links,
        "groups": [],
        "config": {},
        "extra": {"ds": {"scale": 0.75, "offset": [0, 0]}},
        "version": 0.4,
    }
    return ComfyUiConversionResult(
        workflow_json=workflow_json,
        node_count=len(ordered_ui_nodes),
        link_count=len(ui_links),
        missing_nodes=missing_nodes,
        warnings=warnings,
    )
