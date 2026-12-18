"""Read-only Hugging Face Hub fuzzy search and ModelSpecDTO inference helpers."""

from __future__ import annotations

import re
from typing import Any, Literal

import httpx

from app import schemas as s
from app.catalog.registry import GPU_PROFILES, MODEL_ID_PATTERN
from app.errors import AppError

HF_MODELS_API_URL = "https://huggingface.co/api/models"
_AUDIO_TAGS = frozenset({"text-to-speech", "text-to-audio", "audio-to-audio"})
_VIDEO_TAGS = frozenset({"text-to-video", "image-to-video", "video-to-video"})
_IMAGE_TAGS = frozenset({"text-to-image", "image-to-image", "inpainting"})
_CHAT_TAGS = frozenset({
    "text-generation", "conversational", "image-text-to-text",
    "visual-question-answering", "any-to-any",
})
_AUDIO_HINTS = (
    "tts", "text-to-speech", "voice-cloning", "kokoro", "qwen3_tts", "qwen3-tts",
    "indextts", "chatterbox", "f5-tts", "cosyvoice", "fish-speech", "spark-tts",
    "orpheus", "xtts", "bark",
)
_VIDEO_HINTS = (
    "text-to-video", "image-to-video", "video-generation", "wan2", "wan-2",
    "hunyuanvideo", "ltx-video", "ltx2", "cogvideo", "mochi", "skyreels",
    "minimax-h3", "seedance", "kling",
)
_IMAGE_HINTS = (
    "qwen-image", "flux", "sdxl", "text-to-image", "image-to-image", "diffusers",
)
_CHAT_HINTS = (
    "instruct", "qwen3", "qwen2.5-vl", "deepseek-r1", "deepseek", "qwen",
    "gemma-3", "gemma", "llama-3", "llama", "mistral", "mixtral", "phi-4",
    "glm", "chat", "llm", "-vl-", "coder", "reasoning", "vlm",
)
_DTYPE_BYTES: dict[str, float] = {
    "F64": 8.0, "I64": 8.0,
    "F32": 4.0, "I32": 4.0, "U32": 4.0,
    "BF16": 2.0, "F16": 2.0, "I16": 2.0, "U16": 2.0,
    "F8_E4M3": 1.0, "F8_E5M2": 1.0, "FP8": 1.0, "I8": 1.0, "U8": 1.0,
    "I4": 0.5, "U4": 0.5, "F4": 0.5, "FP4": 0.5, "NF4": 0.5, "INT4": 0.5,
}
_DEFAULT_VRAM_BY_KIND: dict[s.JobKind, float] = {
    "audio": 6.0,
    "video": 16.0,
    "image": 12.0,
    "chat": 12.0,
}
_PARAM_B_RE: re.Pattern[str] = re.compile(
    r"(?:^|[^a-z0-9])(\d+(?:\.\d+)?)\s*b(?:[^a-z0-9]|$)", re.IGNORECASE
)
_SKIP_TAG_PREFIXES = ("license:", "region:", "arxiv:", "base_model:", "dataset:")


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.lower())).strip(".-_")
    return slug[:64].rstrip(".-_") if len(slug) > 64 else slug


def slugify_hf_model_id(repo_id: str) -> str:
    """Derive a valid ModelSpecDTO id matching MODEL_ID_PATTERN from an HF repo id."""
    cleaned = repo_id.strip()
    candidate = _sanitize_slug(cleaned.split("/", 1)[1] if "/" in cleaned else cleaned)
    if MODEL_ID_PATTERN.fullmatch(candidate):
        return candidate
    fallback = _sanitize_slug(cleaned.replace("/", "-"))
    return fallback if MODEL_ID_PATTERN.fullmatch(fallback) else "hf-model"


def _infer_kind_and_engine(
    repo_id: str, pipeline_tag: str | None, tags: list[str]
) -> tuple[s.JobKind, Literal["comfyui", "tts", "llm"]]:
    tag_norm = (pipeline_tag or "").strip().lower()
    if tag_norm in _AUDIO_TAGS:
        return "audio", "tts"
    if tag_norm in _VIDEO_TAGS:
        return "video", "comfyui"
    if tag_norm in _IMAGE_TAGS:
        return "image", "comfyui"
    if tag_norm in _CHAT_TAGS:
        return "chat", "llm"
    hay = " ".join([repo_id.lower(), tag_norm, *(t.lower() for t in tags)])
    if any(h in hay for h in _AUDIO_HINTS):
        return "audio", "tts"
    if any(h in hay for h in _VIDEO_HINTS):
        return "video", "comfyui"
    if any(h in hay for h in _IMAGE_HINTS):
        return "image", "comfyui"
    if any(h in hay for h in _CHAT_HINTS):
        return "chat", "llm"
    return "image", "comfyui"


def _infer_precision(repo_id: str, tags: list[str]) -> str:
    hay = " ".join([repo_id.lower(), *(t.lower() for t in tags)])
    for needles, label in (
        (("gguf", "q4"), "GGUF Q4"), (("fp8",), "FP8"),
        (("int8",), "INT8"), (("int4", "awq", "gptq"), "INT4"),
    ):
        if any(n in hay for n in needles):
            return label
    return "FP16" if "fp16" in hay else "BF16 / FP16"


def _round_vram_gb(gb: float) -> float:
    return float(min(2000.0, max(1.0, round(gb * 2.0) / 2.0)))


def _infer_vram_gb(
    raw: dict[str, Any], repo_id: str, kind: s.JobKind, precision: str
) -> float:
    st = raw.get("safetensors")
    if isinstance(st, dict):
        params = st.get("parameters")
        if isinstance(params, dict) and params:
            total_bytes = sum(
                float(cnt) * _DTYPE_BYTES.get(str(dt).upper(), 2.0)
                for dt, cnt in params.items()
                if isinstance(cnt, (int, float)) and cnt > 0
            )
            if total_bytes > 0:
                return _round_vram_gb((total_bytes / (1024**3)) * 1.15)
    gguf = raw.get("gguf")
    if isinstance(gguf, dict):
        tfs = gguf.get("totalFileSize")
        if isinstance(tfs, (int, float)) and tfs > 0:
            return _round_vram_gb((float(tfs) / (1024**3)) * 1.15)
        gtot = gguf.get("total")
        if isinstance(gtot, (int, float)) and gtot > 0:
            return _round_vram_gb((float(gtot) / 1e9) * 0.65)
    factor = 0.65 if precision in {"GGUF Q4", "INT4"} else (
        1.1 if precision in {"FP8", "INT8"} else 2.1
    )
    if isinstance(st, dict):
        st_tot = st.get("total")
        if isinstance(st_tot, (int, float)) and st_tot > 0:
            return _round_vram_gb((float(st_tot) / 1e9) * factor)
    if match := _PARAM_B_RE.search(repo_id):
        return _round_vram_gb(max(2.0, float(match.group(1)) * factor))
    return _DEFAULT_VRAM_BY_KIND[kind]


_HF_PERMISSIVE_RE: re.Pattern[str] = re.compile(
    r"\b(?:apache|mit|bsd|mpl|cc0|unlicense)\b", re.IGNORECASE
)
_HF_NC_RE: re.Pattern[str] = re.compile(
    r"(?:\bnc\b|non-commercial|non_commercial|research|by-nc)", re.IGNORECASE
)


def _infer_license(
    tags: list[str], *, gated: bool
) -> tuple[str, Literal["permissive", "non_commercial", "restricted"], str | None]:
    lic = "Check Repo License"
    for tag in tags:
        if tag.lower().startswith("license:"):
            lic = tag.split(":", 1)[1].strip() or lic
            break
    low = lic.lower()
    if gated:
        return (
            lic, "restricted",
            "该 Hugging Face 仓库为 Gated 受限模型，下载前需在 Colab 环境中配置有效 "
            "HF_TOKEN 并同意仓库许可协议。",
        )
    if _HF_PERMISSIVE_RE.search(low):
        return lic, "permissive", None
    if _HF_NC_RE.search(low):
        return lic, "non_commercial", f"仓库声明许可为 {lic}，部署或商用前请确认授权条款。"
    return (
        lic,
        "restricted",
        f"仓库许可协议为 {lic}（未自动识别为宽松商用协议），部署或商用前请核查仓库 LICENSE。",
    )


def infer_model_spec_from_hf(raw: dict[str, Any]) -> s.HfModelSearchItemDTO:
    """Convert a Hugging Face Hub /api/models entry into an editable ModelSpecDTO draft."""
    repo_id = str(raw.get("id") or raw.get("modelId") or "").strip()
    ptag_raw = raw.get("pipeline_tag")
    ptag = ptag_raw.strip() or None if isinstance(ptag_raw, str) else None
    rt = raw.get("tags")
    all_tags = [str(t).strip() for t in rt if str(t).strip()] if isinstance(rt, list) else []
    gated = bool(raw.get("gated")) and str(raw.get("gated")).lower() != "false"
    lm_raw = raw.get("lastModified")
    last_mod = lm_raw.strip() or None if isinstance(lm_raw, str) else None

    kind, engine = _infer_kind_and_engine(repo_id, ptag, all_tags)
    prec = _infer_precision(repo_id, all_tags)
    vram = _infer_vram_gb(raw, repo_id, kind, prec)
    lic_name, lic_tier, lic_warn = _infer_license(all_tags, gated=gated)
    mid = slugify_hf_model_id(repo_id)
    compat: list[s.GpuType] = [g.gpu_type for g in GPU_PROFILES if g.vram_gb >= vram] or ["G4"]
    defaults: dict[s.JobKind, tuple[int, dict[str, Any]]] = {
        "audio": (45, {"voice": "default", "response_format": "wav"}),
        "video": (105, {"duration_sec": 5, "fps": 16, "size": "832x480"}),
        "image": (75, {"width": 1024, "height": 1024, "steps": 24}),
        "chat": (65, {"temperature": 0.7, "max_tokens": 1024}),
    }
    eta, dparams = defaults[kind]
    clean_tags = [t for t in all_tags if not t.lower().startswith(_SKIP_TAG_PREFIXES)][:8]
    rel = last_mod[:10] if last_mod and re.match(r"^\d{4}-\d{2}-\d{2}", last_mod) else None

    return s.HfModelSearchItemDTO(
        repo_id=repo_id, pipeline_tag=ptag,
        downloads=int(raw.get("downloads") or 0), likes=int(raw.get("likes") or 0),
        gated=gated, last_modified=last_mod, tags=clean_tags,
        suggested_spec=s.ModelSpecDTO(
            id=mid, display_name=(repo_id.split("/", 1)[1] if "/" in repo_id else repo_id) or mid,
            kind=kind, engine=engine, precision=prec, vram_gb=vram, cold_start_eta_sec=eta,
            compatible_gpus=compat, license_name=lic_name, license_tier=lic_tier,
            license_warning=lic_warn, description=f"Hugging Face 仓库 {repo_id}",
            default_params=dparams, source="custom", hf_repo=repo_id,
            release_date=rel, tags=clean_tags,
        ),
    )


async def search_huggingface_models(
    query: str, *, kind: s.JobKind | None = None, limit: int = 8,
    client: httpx.AsyncClient | None = None,
) -> s.HfModelSearchResponseDTO:
    """Fuzzy-search Hugging Face Hub models by keyword without mutating local state."""
    cleaned, clamped = query.strip(), min(max(int(limit), 1), 15)
    if len(cleaned) < 2:
        return s.HfModelSearchResponseDTO(query=cleaned, items=[])
    params: list[tuple[str, str | int | float | bool | None]] = [
        ("search", cleaned),
        ("limit", clamped * 2 if kind is not None else clamped),
        ("sort", "downloads"),
        ("direction", "-1"),
        *[
            ("expand[]", field)
            for field in (
                "safetensors", "gguf", "tags", "pipeline_tag",
                "downloads", "likes", "gated", "lastModified",
            )
        ],
    ]
    headers = {"User-Agent": "colab-model-studio/0.1"}
    try:
        if client is not None:
            resp = await client.get(HF_MODELS_API_URL, params=params, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=8.0) as owned:
                resp = await owned.get(HF_MODELS_API_URL, params=params, headers=headers)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise ValueError("Expected list response from Hugging Face API")
    except (httpx.HTTPError, ValueError) as exc:
        raise AppError(
            status_code=502, code="hf_search_unavailable",
            message="Hugging Face 模型搜索暂时不可用，请稍后重试或手动填写仓库名",
            error_type="upstream_error",
        ) from exc

    converted = [
        infer_model_spec_from_hf(entry) for entry in payload
        if isinstance(entry, dict) and str(entry.get("id") or entry.get("modelId") or "").strip()
    ]
    if kind is not None:
        converted = [
            *(i for i in converted if i.suggested_spec.kind == kind),
            *(i for i in converted if i.suggested_spec.kind != kind),
        ]
    return s.HfModelSearchResponseDTO(query=cleaned, items=converted[:clamped])
