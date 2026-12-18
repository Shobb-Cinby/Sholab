"""4-tier async model download source resolver for ComfyUI workflow dependencies."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

import httpx

from app.adapters.workflow_analyzer import parse_hf_resolve_url
from app.schemas import WorkflowModelRequirementDTO, WorkflowModelSourceOrigin

if TYPE_CHECKING:
    from app.db.database import Database

logger = logging.getLogger("app.adapters.model_resolver")
_COMFY_MANAGER_LIST_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/Comfy-Org/ComfyUI-Manager/main/model-list.json",
    "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/model-list.json",
)
_HF_API_MODELS_URL = "https://huggingface.co/api/models"
_CIVITAI_API_MODELS_URL = "https://civitai.com/api/v1/models"
_CM_TTL_SEC = 6 * 3600.0
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "metadata.google.internal"})
_GENERIC_FILENAMES = frozenset({
    "model.safetensors",
    "model.ckpt",
    "model.pt",
    "model.pth",
    "model.bin",
    "pytorch_model.bin",
    "diffusion_pytorch_model.safetensors",
    "diffusion_pytorch_model.bin",
    "diffusion_pytorch_model.fp16.safetensors",
    "weights.safetensors",
    "weights.pt",
})
_MAX_RESOLVER_JSON_BYTES = 16 * 1024 * 1024
_MAX_RESOLVER_REDIRECTS = 5


@dataclass(frozen=True, slots=True)
class ResolvedModelSource:
    """Resolved download metadata for a single ComfyUI weight filename."""

    origin: WorkflowModelSourceOrigin
    url: str | None = None
    repo_id: str | None = None
    repo_filename: str | None = None
    note: str | None = None


def _hf_resolve_url(repo_id: str, repo_filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/" + urllib.parse.quote(
        repo_filename.lstrip("/"), safe="/"
    )


def _normalize_stem(filename: str) -> tuple[str, str]:
    base = PurePosixPath(filename.replace("\\", "/")).name
    suffix = PurePosixPath(base).suffix.lower()
    return _NON_ALNUM_RE.sub("", (base[: -len(suffix)] if suffix else base).lower()), suffix


def _is_safe_public_https(url: str | None) -> bool:
    if not url or not isinstance(url, str):
        return False
    p = urllib.parse.urlsplit(url.strip())
    host = (p.hostname or "").strip().lower().rstrip(".")
    if p.scheme.lower() != "https" or not host or host in _BLOCKED_HOSTS:
        return False
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        pass
    if host.endswith((".local", ".internal", ".localhost")):
        return False
    return "." in host


async def _safe_get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, str] | None = None,
    max_bytes: int = _MAX_RESOLVER_JSON_BYTES,
) -> Any | None:
    """GET JSON with strict HTTPS public-host validation on every redirect hop & byte cap."""
    current_url = url
    cur_params: dict[str, str] | None = params
    for _ in range(_MAX_RESOLVER_REDIRECTS + 1):
        if not _is_safe_public_https(current_url):
            return None
        async with client.stream("GET", current_url, params=cur_params) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    return None
                current_url = urllib.parse.urljoin(current_url, loc)
                cur_params = None
                continue
            if resp.status_code != 200:
                return None
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None
            buf = bytearray()
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    return None
            return json.loads(buf.decode("utf-8", errors="replace"))
    return None


def _bhf(repo_id: str, repo_filename: str, note: str | None = None) -> ResolvedModelSource:
    return ResolvedModelSource(
        "builtin_index", _hf_resolve_url(repo_id, repo_filename), repo_id, repo_filename, note
    )


_QWEN_IMG = "Comfy-Org/Qwen-Image_ComfyUI"
_Z_IMG = "Comfy-Org/z_image_turbo"
_ADETAILER_FILES = (
    "face_yolov8m.pt", "face_yolov8n.pt", "face_yolov8n_v2.pt", "face_yolov8s.pt",
    "face_yolov9c.pt", "hand_yolov8n.pt", "hand_yolov8s.pt", "hand_yolov9c.pt",
    "person_yolov8m-seg.pt", "person_yolov8n-seg.pt", "person_yolov8s-seg.pt",
    "deepfashion2_yolov8s-seg.pt",
)
_SIMPLE_BUILTINS: tuple[tuple[str, str, str], ...] = (
    ("qwen_2.5_vl_7b_fp8_scaled.safetensors", _QWEN_IMG,
     "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    ("qwen_3_4b.safetensors", _Z_IMG, "split_files/text_encoders/qwen_3_4b.safetensors"),
    ("qwen_image_vae.safetensors", _QWEN_IMG, "split_files/vae/qwen_image_vae.safetensors"),
    ("z_image_turbo_bf16.safetensors", _Z_IMG,
     "split_files/diffusion_models/z_image_turbo_bf16.safetensors"),
    ("4x-ultrasharp.pth", "Kim2091/UltraSharp", "4x-UltraSharp.pth"),
)
_NOTE_BUILTINS: tuple[tuple[str, str, str, str], ...] = (
    ("xinsir-controlnet-openpose-sdxl-1.0.safetensors", "xinsir/controlnet-openpose-sdxl-1.0",
     "diffusion_pytorch_model.safetensors",
     "匹配 xinsir/controlnet-openpose-sdxl-1.0 的主权重文件"),
    ("birefnet_matting.safetensors", "ZhengPeng7/BiRefNet-matting",
     "model.safetensors",
     "BiRefNet-matting 原生精细透明底抠图权重（下载后保存至 models/background_removal）"),
    ("birefnet.safetensors", "ZhengPeng7/BiRefNet",
     "model.safetensors",
     "BiRefNet 通用背景移除权重（下载后保存至 models/background_removal）"),
    ("ae.safetensors", _Z_IMG,
     "split_files/vae/ae.safetensors",
     "Comfy-Org 官方免登录公开镜像（与 FLUX.1 ae.safetensors 完全一致）"),
)
_BUILTIN_WEIGHT_INDEX: dict[str, ResolvedModelSource] = {
    **{k: _bhf(r, f) for k, r, f in _SIMPLE_BUILTINS},
    **{k: _bhf(r, f, n) for k, r, f, n in _NOTE_BUILTINS},
    **{f: _bhf("Bingsu/adetailer", f) for f in _ADETAILER_FILES},
}


class ModelSourceResolver:
    """Instance-scoped 4-tier resolver with TTL cache and injectable HTTP transport."""

    def __init__(
        self, *, enable_online_lookup: bool = True,
        http_transport: httpx.AsyncBaseTransport | None = None, timeout_sec: float = 6.0,
    ) -> None:
        self._enable_online_lookup = enable_online_lookup
        self._http_transport = http_transport
        self._timeout_sec = timeout_sec
        self._cm_cache: dict[str, ResolvedModelSource] | None = None
        self._cm_cached_at: float = 0.0
        self._cm_lock: asyncio.Lock | None = None

    def _get_cm_lock(self) -> asyncio.Lock:
        if self._cm_lock is None:
            self._cm_lock = asyncio.Lock()
        return self._cm_lock

    async def _load_catalog_index(self, db: Database | None) -> dict[str, ResolvedModelSource]:
        if db is None:
            return {}
        try:
            from app.catalog.registry import get_effective_catalog

            catalog = await get_effective_catalog(db)
        except Exception as exc:
            logger.debug("Catalog index lookup skipped: %s", exc)
            return {}
        index: dict[str, ResolvedModelSource] = {}
        for model in catalog.models:
            for wf in model.hf_files:
                t = wf.local_name.strip() if isinstance(
                    wf.local_name, str
                ) and wf.local_name.strip() else PurePosixPath(wf.filename.replace("\\", "/")).name
                if (key := t.lower()) and key not in index:
                    index[key] = ResolvedModelSource(
                        origin="catalog", url=_hf_resolve_url(wf.repo_id, wf.filename),
                        repo_id=wf.repo_id, repo_filename=wf.filename,
                        note=f"来自本地目录模型「{model.display_name}」已保存权重配置",
                    )
        return index

    async def _get_comfy_manager_index(
        self, client: httpx.AsyncClient
    ) -> dict[str, ResolvedModelSource]:
        if self._cm_cache is not None and (time.monotonic() - self._cm_cached_at) < _CM_TTL_SEC:
            return self._cm_cache
        async with self._get_cm_lock():
            if self._cm_cache is not None and (time.monotonic() - self._cm_cached_at) < _CM_TTL_SEC:
                return self._cm_cache
            parsed: dict[str, ResolvedModelSource] = {}
            for list_url in _COMFY_MANAGER_LIST_URLS:
                try:
                    payload = await _safe_get_json(client, list_url)
                    models = payload.get("models") if isinstance(payload, dict) else None
                    if not isinstance(models, list) or not models:
                        continue
                    for entry in models:
                        if not isinstance(entry, dict):
                            continue
                        rfn = str(entry.get("filename") or "").strip()
                        rurl = str(entry.get("url") or "").strip()
                        if not rfn or not _is_safe_public_https(rurl):
                            continue
                        bkey = PurePosixPath(rfn.replace("\\", "/")).name.lower()
                        if bkey and bkey not in parsed:
                            hf = parse_hf_resolve_url(rurl)
                            parsed[bkey] = ResolvedModelSource(
                                origin="comfy_manager",
                                url=_hf_resolve_url(hf[0], hf[1]) if hf else rurl,
                                repo_id=hf[0] if hf else None, repo_filename=hf[1] if hf else None,
                            )
                    if parsed:
                        self._cm_cache, self._cm_cached_at = parsed, time.monotonic()
                        return parsed
                except Exception as exc:
                    logger.debug("ComfyUI-Manager list fetch failed for %s: %s", list_url, exc)
            return self._cm_cache or {}

    async def _search_huggingface(
        self, client: httpx.AsyncClient, filename: str
    ) -> ResolvedModelSource | None:
        t_low, (t_norm, t_ext) = filename.lower(), _normalize_stem(filename)
        if len(t_norm) < 3 or t_low in _GENERIC_FILENAMES:
            return None
        stem_raw = PurePosixPath(filename).stem
        spaced = re.sub(r"[_-]+", " ", stem_raw).strip()
        queries = [stem_raw] + ([spaced] if spaced and spaced != stem_raw else [])
        best_fuzzy: ResolvedModelSource | None = None
        for q in queries:
            try:
                items = await _safe_get_json(
                    client,
                    _HF_API_MODELS_URL,
                    params={"search": q, "limit": "8", "full": "true"},
                )
            except Exception as exc:
                logger.debug("HF search failed for %s (%s): %s", filename, q, exc)
                continue
            for item in items if isinstance(items, list) else ():
                if not isinstance(item, dict):
                    continue
                rid, sibs = str(item.get("id") or "").strip(), item.get("siblings")
                if not rid or "/" not in rid or item.get("gated") or not isinstance(sibs, list):
                    continue
                for sib in sibs:
                    rfn = str(sib.get("rfilename") or "").strip() if isinstance(sib, dict) else ""
                    if not rfn or ".." in rfn.split("/"):
                        continue
                    sbase = PurePosixPath(rfn.replace("\\", "/")).name
                    if sbase.lower() == t_low:
                        return ResolvedModelSource(
                            origin="huggingface", url=_hf_resolve_url(rid, rfn),
                            repo_id=rid, repo_filename=rfn,
                        )
                    if best_fuzzy is None and _normalize_stem(sbase) == (t_norm, t_ext):
                        best_fuzzy = ResolvedModelSource(
                            origin="huggingface", url=_hf_resolve_url(rid, rfn), repo_id=rid,
                            repo_filename=rfn, note=f"按规范化文件名匹配到 {rid}/{rfn}",
                        )
            if best_fuzzy is not None:
                return best_fuzzy
        return best_fuzzy

    async def _search_civitai(
        self, client: httpx.AsyncClient, filename: str
    ) -> ResolvedModelSource | None:
        t_low, (t_norm, t_ext) = filename.lower(), _normalize_stem(filename)
        if len(t_norm) < 3 or t_low in _GENERIC_FILENAMES:
            return None
        try:
            payload = await _safe_get_json(
                client,
                _CIVITAI_API_MODELS_URL,
                params={"query": PurePosixPath(filename).stem, "limit": "5"},
            )
        except Exception as exc:
            logger.debug("Civitai search failed for %s: %s", filename, exc)
            return None
        items = payload.get("items") if isinstance(payload, dict) else None
        best_fuzzy: ResolvedModelSource | None = None
        for item in items if isinstance(items, list) else ():
            for ver in (item.get("modelVersions") if isinstance(item, dict) else None) or ():
                for fobj in (ver.get("files") if isinstance(ver, dict) else None) or ():
                    if not isinstance(fobj, dict):
                        continue
                    fname = str(fobj.get("name") or "").strip()
                    dl_url = str(fobj.get("downloadUrl") or "").strip()
                    if not fname or not _is_safe_public_https(dl_url):
                        continue
                    if fname.lower() == t_low:
                        return ResolvedModelSource(
                            origin="civitai", url=dl_url,
                            note="Civitai 自动匹配（部分受限模型需在链接后追加 ?token=<API_KEY>）",
                        )
                    if best_fuzzy is None and _normalize_stem(fname) == (t_norm, t_ext):
                        best_fuzzy = ResolvedModelSource(
                            origin="civitai", url=dl_url,
                            note=f"Civitai 近似匹配 {fname}（部分受限模型需追加 ?token=）",
                        )
        return best_fuzzy

    @staticmethod
    def _apply_source(
        req: WorkflowModelRequirementDTO, r: ResolvedModelSource
    ) -> WorkflowModelRequirementDTO:
        return req.model_copy(update={
            "url": r.url, "repo_id": r.repo_id, "repo_filename": r.repo_filename,
            "source_origin": r.origin, "source_note": r.note,
        })

    async def enrich_requirements(
        self, requirements: list[WorkflowModelRequirementDTO], *, db: Database | None = None,
    ) -> list[WorkflowModelRequirementDTO]:
        """Fill missing download sources using the 4-tier lookup pipeline (strictly read-only)."""
        unresolved = [i for i, r in enumerate(requirements) if not r.url and not r.repo_id]
        if not unresolved:
            return requirements
        cat_idx, enriched, still = await self._load_catalog_index(db), list(requirements), []
        for idx in unresolved:
            key = enriched[idx].filename.lower()
            if (hit := cat_idx.get(key) or _BUILTIN_WEIGHT_INDEX.get(key)) is not None:
                enriched[idx] = self._apply_source(enriched[idx], hit)
            else:
                still.append(idx)
        if not still or not self._enable_online_lookup:
            return enriched
        async with httpx.AsyncClient(
            transport=self._http_transport, timeout=self._timeout_sec,
            follow_redirects=False, headers={"User-Agent": "ColabModelStudio/1.0"},
        ) as client:
            cm_idx, need = await self._get_comfy_manager_index(client), []
            for idx in still:
                if (cm_hit := cm_idx.get(enriched[idx].filename.lower())) is not None:
                    enriched[idx] = self._apply_source(enriched[idx], cm_hit)
                else:
                    need.append(idx)
            if not need:
                return enriched
            sem = asyncio.Semaphore(4)

            async def _one(idx: int) -> tuple[int, ResolvedModelSource | None]:
                async with sem:
                    fn = enriched[idx].filename
                    res = await self._search_huggingface(client, fn)
                    return idx, res or await self._search_civitai(client, fn)

            for item in await asyncio.gather(*(_one(i) for i in need[:12]), return_exceptions=True):
                if not isinstance(item, BaseException) and item[1] is not None:
                    enriched[item[0]] = self._apply_source(enriched[item[0]], item[1])
        return enriched
