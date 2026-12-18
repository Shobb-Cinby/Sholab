"""ComfyUI HTTP adapter, workflow builder, and output extractor."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import math
import re
import time
import urllib.parse
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, TypeGuard

import httpx

from app.errors import AppError

UpstreamTransport = httpx.AsyncBaseTransport
COMFY_MEDIA_KEYS: tuple[str, ...] = ("videos", "gifs", "images", "audio")
_MIME_BY_EXT: dict[str, str] = {
    ".mp4": "video/mp4", ".webm": "video/webm", ".gif": "image/gif", ".png": "image/png",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".wav": "audio/wav", ".mp3": "audio/mpeg",
}
_WORKFLOW_TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "colab_templates" / "comfy_workflows"
_MAX_BINDING_STR_LEN = 16000
_PLACEHOLDER_TOKEN_RE: re.Pattern[str] = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")
_TPL_PLACEHOLDER_RE: re.Pattern[str] = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")
_FORBIDDEN_BINDING_FIELDS: frozenset[str] = frozenset({"class_type", "_meta"})
_FILENAME_KEYS: frozenset[str] = frozenset({
    "ckpt_name", "unet_name", "vae_name", "lora_name", "clip_name",
    "model_name", "image", "file", "video", "audio", "filename_prefix",
})


def _bind_err(msg: str, param: str) -> AppError:
    return AppError(status_code=400, code="invalid_workflow_input", message=msg, param=param)


def _err(msg: str, status: int = 502, code: str = "upstream_error") -> AppError:
    return AppError(status, code, msg, error_type="server_error")


def _validate_binding_scalar(bkey: str, ikey: str, value: Any) -> Any:
    if isinstance(value, (list, dict)):
        raise _bind_err(f"Binding '{bkey}' does not allow list or object values", bkey)
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _bind_err(f"Binding '{bkey}' requires a finite number", bkey)
        return value
    if not isinstance(value, str):
        raise _bind_err(f"Binding '{bkey}' received unsupported value type", bkey)
    if len(value) > _MAX_BINDING_STR_LEN:
        raise _bind_err(f"Binding '{bkey}' exceeds max length {_MAX_BINDING_STR_LEN}", bkey)
    if ikey in _FILENAME_KEYS and any(b in value for b in ("\x00", "..", "/", "\\")):
        raise _bind_err(f"Binding '{bkey}' contains forbidden path characters", bkey)
    return value


def _resolve_binding_expression(bkey: str, expr: str, values: dict[str, Any]) -> tuple[bool, Any]:
    def _get(p: str) -> tuple[bool, Any]:
        if p in values:
            return True, values[p]
        cur: Any = values
        for seg in p.split("."):
            if not isinstance(cur, dict) or seg not in cur:
                return False, None
            cur = cur[seg]
        return True, cur

    for key in (bkey, expr):
        if key in values:
            return (values[key] is not None), values[key]
    if (exact := _PLACEHOLDER_TOKEN_RE.fullmatch(expr.strip())) is not None:
        found, val = _get(exact.group(1))
        return (found and val is not None), (val if found and val is not None else None)
    if not (matches := list(_PLACEHOLDER_TOKEN_RE.finditer(expr))):
        return True, expr
    parts: list[str] = []
    last = 0
    for m in matches:
        found, val = _get(m.group(1))
        if not found or val is None:
            return False, None
        parts.extend((expr[last : m.start()], str(_validate_binding_scalar(bkey, "", val))))
        last = m.end()
    return True, "".join([*parts, expr[last:]])


def apply_comfy_param_bindings(
    template: dict[str, Any], bindings: dict[str, str], resolved_values: dict[str, Any]
) -> dict[str, Any]:
    """Deep-copy a ComfyUI API graph and apply only author-declared scalar bindings safely."""
    graph = copy.deepcopy(template)
    for bkey, bexpr in bindings.items():
        if "." not in bkey:
            raise _bind_err(f"Invalid ComfyUI binding key '{bkey}': expected '<id>.<in>'", bkey)
        nid, ikey = bkey.split(".", 1)
        if not nid or not ikey or ikey in _FORBIDDEN_BINDING_FIELDS:
            raise _bind_err(f"Forbidden ComfyUI binding target '{bkey}'", bkey)
        node = graph.get(nid)
        if not isinstance(node, dict) or not isinstance(inputs := node.get("inputs"), dict):
            raise _bind_err(f"ComfyUI node '{nid}' does not exist or has no inputs", bkey)
        if ikey not in inputs:
            raise _bind_err(f"ComfyUI input '{ikey}' does not exist on node '{nid}'", bkey)
        if isinstance(inputs[ikey], list) and ikey not in {"image", "video", "audio", "file"}:
            raise _bind_err(f"Binding '{bkey}' cannot overwrite a ComfyUI node wire link", bkey)
        has_val, raw_val = _resolve_binding_expression(bkey, bexpr, resolved_values)
        if has_val:
            inputs[ikey] = _validate_binding_scalar(bkey, ikey, raw_val)
    return graph


def _is_comfy_link(value: Any) -> TypeGuard[list[Any]]:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def prune_inactive_comfy_switches(graph: dict[str, Any]) -> dict[str, Any]:
    """Fold statically resolved ComfySwitchNode switches and prune only their inactive branch."""
    out = copy.deepcopy(graph)
    inactive_candidates: set[str] = set()
    changed = True
    while changed:
        changed = False
        for nid in list(out.keys()):
            node = out.get(nid)
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            if ct not in {"ComfySwitchNode", "ComfySoftSwitchNode"}:
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict) or not isinstance(inputs.get("switch"), bool):
                continue
            sw = bool(inputs["switch"])
            active_key, inactive_key = ("on_true", "on_false") if sw else ("on_false", "on_true")
            active_val = inputs.get(active_key)
            if not _is_comfy_link(active_val):
                continue
            inactive_val = inputs.get(inactive_key)
            if _is_comfy_link(inactive_val):
                inactive_candidates.add(str(inactive_val[0]))
            for other in out.values():
                if not isinstance(other, dict) or not isinstance(other.get("inputs"), dict):
                    continue
                oinps = other["inputs"]
                for k, v in list(oinps.items()):
                    if _is_comfy_link(v) and v[0] == nid and v[1] == 0:
                        oinps[k] = list(active_val)
            del out[nid]
            changed = True

    if not inactive_candidates:
        return out

    # Iteratively prune nodes originating from the inactive branch that have zero remaining users.
    pruned = True
    while pruned:
        pruned = False
        referenced: set[str] = set()
        for node in out.values():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            for v in node["inputs"].values():
                if _is_comfy_link(v):
                    referenced.add(str(v[0]))
        for cid in list(inactive_candidates):
            if cid not in out or cid in referenced:
                continue
            dead_node = out.pop(cid)
            inactive_candidates.discard(cid)
            pruned = True
            if isinstance(dead_node, dict) and isinstance(dead_node.get("inputs"), dict):
                for v in dead_node["inputs"].values():
                    if _is_comfy_link(v):
                        inactive_candidates.add(str(v[0]))
    return out


def extract_comfyui_outputs(history_payload: dict[str, Any]) -> list[dict[str, str]]:
    """Extract media outputs in bucket priority order: videos, gifs, images, audio."""
    node_maps = (
        [outputs] if isinstance(outputs := history_payload.get("outputs"), dict)
        else [
            v["outputs"] for v in history_payload.values()
            if isinstance(v, dict) and isinstance(v.get("outputs"), dict)
        ] or [history_payload]
    )
    return [
        {
            "filename": str(e["filename"]).strip(), "subfolder": str(e.get("subfolder") or ""),
            "type": str(e.get("type") or "output"), "media_kind": bucket,
            "format": str(e.get("format", "")),
        }
        for bucket in COMFY_MEDIA_KEYS for nmap in node_maps for ndata in nmap.values()
        if isinstance(ndata, dict) and isinstance(entries := ndata.get(bucket), list)
        for e in entries if isinstance(e, dict) and str(e.get("filename") or "").strip()
    ]


def _parse_dimensions(params: dict[str, Any], kind: Literal["image", "video"]) -> tuple[int, int]:
    dw, dh = (1024, 1024) if kind == "image" else (832, 480)
    if isinstance(sz := params.get("size"), str) and "x" in sz.lower():
        p = sz.lower().split("x", maxsplit=1)
        with contextlib.suppress(ValueError):
            return max(64, int(p[0])), max(64, int(p[1]))
    raw_w, raw_h = params.get("width"), params.get("height")
    w = int(raw_w) if raw_w is not None else dw
    h = int(raw_h) if raw_h is not None else dh
    return max(64, w), max(64, h)


def _substitute_placeholders(node: Any, replacements: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        return {k: _substitute_placeholders(v, replacements) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute_placeholders(item, replacements) for item in node]
    if not isinstance(node, str):
        return node
    if node in replacements:
        return replacements[node]
    if "{{" not in node:
        return node
    if (exact := _TPL_PLACEHOLDER_RE.fullmatch(node)) is not None:
        canon = f"{{{{{exact.group(1)}}}}}"
        if canon in replacements:
            return replacements[canon]

    def _replace_token(match: re.Match[str]) -> str:
        canon = f"{{{{{match.group(1)}}}}}"
        if canon not in replacements:
            return match.group(0)
        val = replacements[canon]
        return "" if val is None else str(val)

    return _TPL_PLACEHOLDER_RE.sub(_replace_token, node)


def _resolve_template_path(model_id: str, template_name: str | None = None) -> Path | None:
    if not _WORKFLOW_TEMPLATE_DIR.is_dir():
        return None
    if template_name and (p := _WORKFLOW_TEMPLATE_DIR / Path(template_name).name).is_file():
        return p
    norm = re.sub(r"[^a-zA-Z0-9]+", "_", model_id).strip("_").lower()
    return next((p for c in (f"{model_id}.json", f"{norm}.json")
                 if (p := _WORKFLOW_TEMPLATE_DIR / c).is_file()), None)


def _prune_empty_load_images(graph: dict[str, Any]) -> None:
    """Prune empty LoadImage (+ dependent VAEEncode) nodes and rewire to Empty*Latent*."""
    empty_loads = {
        str(nid) for nid, n in graph.items() if isinstance(n, dict)
        and n.get("class_type") == "LoadImage"
        and not str((n.get("inputs") or {}).get("image") or "").strip()
    }
    if not empty_loads:
        return
    pruned_vaes = {
        str(nid) for nid, n in graph.items() if isinstance(n, dict)
        and n.get("class_type") == "VAEEncode"
        and isinstance(px := (n.get("inputs") or {}).get("pixels"), list)
        and px and str(px[0]) in empty_loads
    }
    empty_latent_id = next(
        (str(nid) for nid, n in graph.items() if isinstance(n, dict)
         and str(n.get("class_type") or "").startswith("Empty")
         and "Latent" in str(n.get("class_type") or "")), None,
    )
    pruned_ids = empty_loads | pruned_vaes
    for nid, node in graph.items():
        if str(nid) in pruned_ids or not isinstance(node, dict) or not isinstance(
            inputs := node.get("inputs"), dict
        ):
            continue
        for k, val in list(inputs.items()):
            if isinstance(val, list) and val and (tid := str(val[0])) in pruned_ids:
                if tid in pruned_vaes and empty_latent_id is not None:
                    inputs[k] = [empty_latent_id, 0]
                else:
                    del inputs[k]
    for nid in pruned_ids:
        graph.pop(nid, None)


def _inject_raw_api_workflow_params(
    graph: dict[str, Any], *, prompt: str, negative_prompt: str,
    params: dict[str, Any], input_image_name: str | None,
) -> None:
    pos_ids, neg_ids = set(), set()
    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(ins := node.get("inputs"), dict):
            continue
        if node.get("class_type") not in {
            "KSampler", "KSamplerAdvanced", "SamplerCustom", "FluxGuidance"
        }:
            continue
        if isinstance(pos := ins.get("positive") or ins.get("conditioning"), list) and pos and (
            isinstance(pos[0], str) and isinstance(tgt := graph.get(pos[0]), dict)
        ):
            if tgt.get("class_type") == "CLIPTextEncode":
                pos_ids.add(pos[0])
            elif tgt.get("class_type") == "FluxGuidance":
                cond = (tgt.get("inputs") or {}).get("conditioning")
                if isinstance(cond, list) and cond and isinstance(cond[0], str):
                    pos_ids.add(cond[0])
        if (
            isinstance(neg := ins.get("negative"), list) and neg and isinstance(neg[0], str)
            and isinstance(tgt := graph.get(neg[0]), dict)
            and tgt.get("class_type") == "CLIPTextEncode"
        ):
            neg_ids.add(neg[0])
    if not pos_ids:
        for nid, node in graph.items():
            if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode" and (
                str(nid) not in neg_ids
            ):
                pos_ids.add(str(nid))
                break
    for ids, txt in ((pos_ids, prompt), (neg_ids, negative_prompt)):
        for nid in ids if txt else ():
            if isinstance(n := graph.get(nid), dict) and isinstance(n.get("inputs"), dict):
                n["inputs"]["text"] = txt
    seed, steps, cfg = params.get("seed"), params.get("steps"), params.get("cfg")
    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(ins := node.get("inputs"), dict):
            continue
        for k, val, fn in (("seed", seed, int), ("noise_seed", seed, int),
                           ("steps", steps, int), ("cfg", cfg, float)):
            if val is not None and k in ins:
                ins[k] = fn(val)
        if input_image_name and node.get("class_type") == "LoadImage":
            ins["image"] = input_image_name


def _build_fallback_workflow(
    *, model_id: str, kind: Literal["image", "video"], prompt: str, negative_prompt: str,
    width: int, height: int, seed: int, steps: int, cfg: float,
    frames: int, fps: int, input_image_name: str | None,
) -> dict[str, Any]:
    prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", model_id).strip("_") or "comfy_output"
    lat_in: dict[str, Any] = {
        "width": width, "height": height, "batch_size": 1,
        **({"length": frames} if kind == "video" else {}),
    }

    def _n(ct: str, **ins: Any) -> dict[str, Any]:
        return {"class_type": ct, "inputs": ins}

    return {
        "1": _n("CheckpointLoaderSimple", ckpt_name=f"{model_id}.safetensors"),
        "2": _n("CLIPTextEncode", text=prompt, clip=["1", 1]),
        "3": _n("CLIPTextEncode", text=negative_prompt, clip=["1", 1]),
        "4": _n("EmptyLatentImage" if kind == "image" else "EmptyHunyuanLatentVideo", **lat_in),
        "5": _n("KSampler", model=["1", 0], positive=["2", 0], negative=["3", 0],
                latent_image=["4", 0], seed=seed, steps=steps, cfg=cfg,
                sampler_name="euler", scheduler="simple", denoise=1.0),
        "6": _n("VAEDecode", samples=["5", 0], vae=["1", 2]),
        **({"10": _n("LoadImage", image=input_image_name, upload="image")}
           if input_image_name else {}),
        **(
            {"7": _n("CreateVideo", images=["6", 0], fps=fps),
             "8": _n("SaveVideo", video=["7", 0], filename_prefix=prefix,
                     format="mp4", codec="h264")}
            if kind == "video"
            else {"7": _n("SaveImage", images=["6", 0], filename_prefix=prefix)}
        ),
    }


def build_comfy_workflow(
    *, model_id: str, kind: Literal["image", "video"], prompt: str, params: dict[str, Any],
    input_image_name: str | None = None, template_name: str | None = None,
    custom_workflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a parameterized ComfyUI API-format workflow dictionary."""
    w, h = _parse_dimensions(params, kind)
    raw_neg = params.get("negative_prompt")
    neg = str(raw_neg) if raw_neg is not None else ""
    raw_seed = params.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 42
    raw_steps = params.get("steps")
    steps = int(raw_steps) if raw_steps is not None else 20
    raw_cfg = params.get("cfg")
    cfg = float(raw_cfg) if raw_cfg is not None else 7.0
    raw_fps = params.get("fps")
    fps = int(raw_fps) if raw_fps is not None else 16
    raw_dur = params.get("duration_sec")
    dur = int(raw_dur) if raw_dur is not None else 5
    raw_frames = params.get("frames")
    frames = int(raw_frames) if raw_frames is not None else max(1, dur * fps)
    end_img = str(params.get("end_image_name") or params.get("end_image_path") or "")
    repls: dict[str, Any] = {
        "{{PROMPT}}": prompt, "{{NEGATIVE_PROMPT}}": neg, "{{WIDTH}}": w, "{{HEIGHT}}": h,
        "{{SEED}}": seed, "{{STEPS}}": steps, "{{CFG}}": cfg, "{{FRAMES}}": frames, "{{FPS}}": fps,
        "{{IMAGE_PATH}}": input_image_name or "", "{{END_IMAGE_PATH}}": end_img,
    }
    raw_tpl: dict[str, Any] | None = (
        copy.deepcopy(ov) if isinstance(ov := params.get("workflow_json"), dict) and ov
        else copy.deepcopy(custom_workflow) if isinstance(custom_workflow, dict) and custom_workflow
        else (
            loaded if (tp := _resolve_template_path(model_id, template_name)) is not None
            and isinstance(loaded := json.loads(tp.read_text(encoding="utf-8")), dict) else None
        )
    )
    if raw_tpl is not None and isinstance(
        sub := _substitute_placeholders(copy.deepcopy(raw_tpl), repls), dict
    ):
        has_prompt_ph = any(
            f"{{{{{m.group(1)}}}}}" == "{{PROMPT}}"
            for m in _TPL_PLACEHOLDER_RE.finditer(json.dumps(raw_tpl))
        )
        if not has_prompt_ph:
            _inject_raw_api_workflow_params(sub, prompt=prompt, negative_prompt=neg,
                                            params=params, input_image_name=input_image_name)
        _prune_empty_load_images(sub)
        return sub
    return _build_fallback_workflow(
        model_id=model_id, kind=kind, prompt=prompt, negative_prompt=neg, width=w, height=h,
        seed=seed, steps=steps, cfg=cfg, frames=frames, fps=fps, input_image_name=input_image_name,
    )


def _iter_history_statuses(payload: dict[str, Any], prompt_id: str) -> list[dict[str, Any]]:
    p_entry = payload.get(prompt_id)
    cands: list[Any] = [
        payload.get("status"),
        p_entry.get("status") if isinstance(p_entry, dict) else None,
    ]
    cands.extend(v.get("status") for v in payload.values() if isinstance(v, dict) and "status" in v)
    return [st for st in cands if isinstance(st, dict)]


def _extract_execution_error(payload: dict[str, Any], prompt_id: str) -> str | None:
    if isinstance(err := payload.get("error"), str) and err:
        return err
    return next(
        (f"ComfyUI execution failed: {st.get('messages') or 'unknown error'}"
         for st in _iter_history_statuses(payload, prompt_id)
         if st.get("status_str") == "error"),
        None,
    )


def _is_history_completed(payload: dict[str, Any], prompt_id: str) -> bool:
    return any(
        st.get("completed") is True or st.get("status_str") == "success"
        for st in _iter_history_statuses(payload, prompt_id)
    )


class ComfyClient:
    """Async HTTP client for ComfyUI prompt submission, polling, and media retrieval."""

    def __init__(
        self, base_url: str | None = None, *, port: int | None = None,
        client: httpx.AsyncClient | None = None, transport: UpstreamTransport | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = (base_url or f"http://127.0.0.1:{port or 8188}").rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url, transport=transport, timeout=timeout_sec
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def _req_json(self, method: str, path: str, op: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = await self._client.request(method, f"{self.base_url}{path}", **kwargs)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise _err(f"ComfyUI {op} failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise _err(f"ComfyUI {op} returned non-object payload")
        return payload

    async def _upload(
        self, raw: bytes, fn: str, mime: str, op: str, data: dict[str, str] | None = None
    ) -> str:
        p = await self._req_json(
            "POST", "/upload/image", op, files={"image": (fn, raw, mime)}, data=data
        )
        if not isinstance(name := p.get("name"), str) or not name.strip():
            raise _err(f"ComfyUI {op} response missing 'name'")
        return name

    async def upload_image(
        self, image_bytes: bytes, filename: str = "input.png", mime_type: str = "image/png"
    ) -> str:
        """Upload an input image to ComfyUI and return the stored filename."""
        return await self._upload(image_bytes, filename, mime_type, "image upload")

    async def upload_media(
        self, media_bytes: bytes, filename: str = "input.bin",
        mime_type: str = "application/octet-stream", *, media_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        """Upload media (image/video/audio) into ComfyUI input folder via /upload/image."""
        data = {"type": media_type, "overwrite": "true" if overwrite else "false"}
        return await self._upload(media_bytes, filename, mime_type, "media upload", data)

    async def submit_prompt(self, workflow: dict[str, Any], client_id: str | None = None) -> str:
        """Submit a workflow graph to ComfyUI and return its prompt_id."""
        p = await self._req_json(
            "POST", "/prompt", "prompt submission",
            json={"prompt": workflow, "client_id": client_id or "colab-studio"},
        )
        if not isinstance(pid := p.get("prompt_id"), str) or not pid.strip():
            raise _err("ComfyUI prompt submission response missing 'prompt_id'")
        return pid

    async def get_object_info(self) -> dict[str, Any]:
        """Fetch ComfyUI /object_info node schema dictionary."""
        return await self._req_json("GET", "/object_info", "object_info fetch")

    async def free_memory(
        self, *, unload_models: bool = True, free_memory: bool = True
    ) -> dict[str, Any]:
        """Request ComfyUI to release GPU VRAM via native POST /free."""
        try:
            resp = await self._client.post(
                f"{self.base_url}/free",
                json={"unload_models": unload_models, "free_memory": free_memory},
                timeout=30.0,
            )
            resp.raise_for_status()
            if resp.content and resp.content.strip():
                try:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    pass
        except httpx.HTTPError as exc:
            raise _err(f"ComfyUI memory free failed: {exc}") from exc
        return {"status": "ok", "unload_models": unload_models, "free_memory": free_memory}

    async def save_userdata_workflow(
        self, filename: str, workflow_json: dict[str, Any], *, overwrite: bool = True
    ) -> dict[str, Any] | str:
        """Upload a UI workflow JSON file to ComfyUI userdata/workflows/<filename>."""
        encoded = urllib.parse.quote(f"workflows/{filename}", safe="")
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/userdata/{encoded}",
                params={"overwrite": "true" if overwrite else "false", "full_info": "true"},
                content=json.dumps(workflow_json, ensure_ascii=False, indent=2).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code == 409:
                raise AppError(
                    status_code=409,
                    code="workflow_already_exists",
                    message=(
                        f"目标 ComfyUI 实例已存在同名工作流 '{filename}'，请勾选覆盖或更换文件名"
                    ),
                    error_type="conflict_error",
                )
            resp.raise_for_status()
            payload = resp.json()
        except AppError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise _err(f"ComfyUI workflow userdata upload failed: {exc}") from exc
        if not isinstance(payload, (dict, str)):
            raise _err("ComfyUI workflow userdata upload returned unexpected payload")
        return payload

    async def poll_history(
        self, prompt_id: str, *, poll_interval_sec: float = 0.25, timeout_sec: float = 300.0,
        cancel_event: asyncio.Event | None = None,
        on_progress: Callable[[float], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Poll ComfyUI /history/{prompt_id} until outputs appear, error, cancel, or timeout."""
        deadline, progress_emitted = time.monotonic() + timeout_sec, False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    with contextlib.suppress(httpx.HTTPError):
                        await self._client.post(f"{self.base_url}/interrupt")
                    raise asyncio.CancelledError("ComfyUI generation canceled")
                payload = await self._req_json("GET", f"/history/{prompt_id}", "history poll")
                if (exec_err := _extract_execution_error(payload, prompt_id)) is not None:
                    raise _err(exec_err, code="upstream_comfy_execution_error")
                if extract_comfyui_outputs(payload) or _is_history_completed(payload, prompt_id):
                    return payload
                if on_progress is not None and not progress_emitted:
                    progress_emitted = True
                    await on_progress(75.0)
                if (rem := deadline - time.monotonic()) <= 0:
                    raise _err(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s",
                               status=504, code="upstream_comfy_timeout")
                await asyncio.sleep(min(poll_interval_sec, rem))
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await asyncio.shield(self._client.post(f"{self.base_url}/interrupt"))
            raise

    async def fetch_output(self, item: dict[str, str]) -> tuple[bytes, str, str]:
        """Download a rendered media item from ComfyUI /view."""
        fname = item["filename"]
        try:
            resp = await self._client.get(f"{self.base_url}/view", params={
                "filename": fname, "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            })
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise _err(f"ComfyUI output download failed: {exc}") from exc
        if not resp.content:
            raise _err(f"ComfyUI returned empty output for {fname}")
        ct = (resp.headers.get("content-type") or "").split(";", maxsplit=1)[0].strip().lower()
        mime = ct if ct and ct != "application/octet-stream" else _MIME_BY_EXT.get(
            Path(fname).suffix.lower(), "application/octet-stream"
        )
        return resp.content, mime, fname

    async def generate(
        self, *, model_id: str, kind: Literal["image", "video"], prompt: str,
        params: dict[str, Any] | None = None, input_image: tuple[bytes, str, str] | None = None,
        template_name: str | None = None, custom_workflow: dict[str, Any] | None = None,
        poll_interval_sec: float = 0.25, timeout_sec: float = 300.0,
        cancel_event: asyncio.Event | None = None,
        on_progress: Callable[[float], Awaitable[None]] | None = None,
    ) -> tuple[bytes, str, str]:
        """Run full ComfyUI generation pipeline and return (bytes, mime_type, filename)."""
        img = await self.upload_image(*input_image) if input_image is not None else None
        wf = build_comfy_workflow(
            model_id=model_id, kind=kind, prompt=prompt, params=params or {},
            input_image_name=img, template_name=template_name, custom_workflow=custom_workflow,
        )
        history = await self.poll_history(
            await self.submit_prompt(wf), poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec, cancel_event=cancel_event, on_progress=on_progress,
        )
        if not (outputs := extract_comfyui_outputs(history)):
            raise _err("ComfyUI completed without media outputs")
        return await self.fetch_output(outputs[0])
