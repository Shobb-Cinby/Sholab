"""Daily Google Doc tracker sync service (public link-read Markdown export)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast
from urllib.parse import urljoin, urlparse

import httpx

from app import schemas as s
from app.catalog import registry as reg
from app.db.database import Database, utc_now_iso
from app.errors import AppError
from app.events import EventBus

logger = logging.getLogger("app.catalog.tracker_sync")

TRACKER_CONFIG_KEY = "gdrive_tracker_sync_v1"
DEFAULT_TRACKER_DOC_ID = ""


def _default_tracker_config() -> s.TrackerSyncConfigDTO:
    env_doc = os.environ.get("COLAB_STUDIO_DEFAULT_TRACKER_DOC_ID", "").strip()
    doc_id = env_doc or DEFAULT_TRACKER_DOC_ID
    return s.TrackerSyncConfigDTO(enabled=bool(doc_id), doc_id=doc_id)
_DOC_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]{10,120}$")
_DOC_URL_RE: re.Pattern[str] = re.compile(
    r"https?://docs\.google\.com/document/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,120})"
)
_DATE_HEADING_RE: re.Pattern[str] = re.compile(
    r"^#{1,3}\s*(?:\*\*)?(\d{4}-\d{2}-\d{2})\b"
)
_MD_LINK_RE: re.Pattern[str] = re.compile(
    r"\[((?:\\.|[^\]])+)\]\((https?://(?:\\.|[^)\s])+)\)"
)
_HF_URL_REPO_RE: re.Pattern[str] = re.compile(
    r"https?://huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)"
)
_FENCED_CODE_BLOCK_RE: re.Pattern[str] = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_HF_RESERVED_TOP_SEGMENTS: frozenset[str] = frozenset(
    {"spaces", "datasets", "collections", "papers", "docs", "models"}
)
_PERMISSIVE_WORD_RE: re.Pattern[str] = re.compile(r"\b(?:apache|mit|bsd)\b", re.IGNORECASE)
_NEGATED_NO_RISK_RE: re.Pattern[str] = re.compile(r"(?:并非|不是|非|并不)无风险")
_VRAM_GB_RE: re.Pattern[str] = re.compile(r"(\d+(?:\.\d+)?)\s*G(?:i)?B", re.IGNORECASE)
_JSON_FENCE_RE: re.Pattern[str] = re.compile(r"```json\s*([\s\S]*?)```", re.IGNORECASE)
_UNESCAPE_RE: re.Pattern[str] = re.compile(r"\\([_\[\]\+\-\*\|\<\>\$\(\)])")
_BULLET_LINE_RE: re.Pattern[str] = re.compile(
    r"^\s*[\*\-]\s+(?:\*\*)?([A-Za-z0-9._-]{2,64})(?:\*\*)?\s*(?:—|--|-)\s*(.+)$"
)
_MAX_EXPORT_BYTES = 2 * 1024 * 1024
_MAX_REDIRECT_HOPS = 5

FetchMarkdownFn = Callable[[str], Awaitable[str]]

_UPSERT_CUSTOM_MODEL_SQL = (
    "INSERT INTO custom_models (id, spec_json, source, updated_at) VALUES (?, ?, 'custom', ?) "
    "ON CONFLICT(id) DO UPDATE SET "
    "spec_json = excluded.spec_json, source = 'custom', updated_at = excluded.updated_at"
)


@dataclass(frozen=True)
class ParsedTrackerEntry:
    id: str
    report_date: str
    display_name: str
    hf_repo: str | None
    repo_url: str | None
    kind: s.JobKind
    engine: Literal["comfyui", "tts", "llm"]
    precision: str
    vram_gb: float
    license_name: str
    license_tier: Literal["permissive", "non_commercial", "restricted"]
    license_warning: str | None
    readiness: s.TrackerReadiness
    highlights: str
    suggested_spec: s.ModelSpecDTO
    from_json_override: bool = False


def normalize_doc_id(raw: str) -> str:
    """Accept either a bare Google Doc ID or a full docs.google.com URL."""
    val = raw.strip()
    m = _DOC_URL_RE.search(val)
    candidate = m.group(1) if m else val
    if not _DOC_ID_RE.fullmatch(candidate):
        raise AppError(
            status_code=400,
            code="invalid_tracker_doc_id",
            message="无效的 Google Doc ID 或文档链接，请粘贴文档 ID 或 docs.google.com 链接。",
            param="doc_id",
        )
    return candidate


def _is_allowed_export_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        return False
    return host == "docs.google.com" or host.endswith(".googleusercontent.com")


async def fetch_public_google_doc_markdown(doc_id: str) -> str:
    """Fetch a link-readable Google Doc as Markdown with strict host & streaming size checks."""
    clean_id = normalize_doc_id(doc_id)
    url = f"https://docs.google.com/document/d/{clean_id}/export?format=md"
    headers = {"User-Agent": "ColabModelStudio-TrackerSync/1.0"}
    raw_bytes = b""
    status_code: int | None = None
    ctype = ""
    async with httpx.AsyncClient(follow_redirects=False, timeout=25.0) as client:
        current_url = url
        for _ in range(_MAX_REDIRECT_HOPS + 1):
            if not _is_allowed_export_url(current_url):
                host = (urlparse(current_url).hostname or "").lower()
                if "accounts.google.com" in host:
                    raise AppError(
                        status_code=502,
                        code="tracker_doc_not_public",
                        message=(
                            "Google Doc 未开启「知道链接的任何人可查看」只读权限"
                            "（请求被重定向至 Google 登录页）。"
                        ),
                    )
                raise AppError(
                    status_code=502,
                    code="tracker_redirect_blocked",
                    message=f"已拦截非 Google Docs 导出域的重定向：{host or current_url}",
                )
            try:
                async with client.stream("GET", current_url, headers=headers) as resp:
                    status_code = resp.status_code
                    if status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            break
                        current_url = urljoin(current_url, loc)
                        continue
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if status_code == 200:
                        cl = resp.headers.get("content-length")
                        if cl and cl.isdigit() and int(cl) > _MAX_EXPORT_BYTES:
                            raise AppError(
                                status_code=502,
                                code="tracker_doc_too_large",
                                message=(
                                    "Google Doc 导出体积超过上限"
                                    f"（{_MAX_EXPORT_BYTES // (1024 * 1024)} MB）。"
                                ),
                            )
                        buf = bytearray()
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            buf.extend(chunk)
                            if len(buf) > _MAX_EXPORT_BYTES:
                                raise AppError(
                                    status_code=502,
                                    code="tracker_doc_too_large",
                                    message=(
                                        "Google Doc 导出体积超过上限"
                                        f"（{_MAX_EXPORT_BYTES // (1024 * 1024)} MB）。"
                                    ),
                                )
                        raw_bytes = bytes(buf)
                    break
            except AppError:
                raise
            except httpx.HTTPError as exc:
                raise AppError(
                    status_code=502,
                    code="tracker_fetch_failed",
                    message=f"拉取 Google Doc 失败：{exc}",
                ) from exc

    if status_code is None:
        raise AppError(status_code=502, code="tracker_fetch_failed", message="拉取 Google Doc 失败")
    if status_code in (401, 403):
        raise AppError(
            status_code=502,
            code="tracker_doc_not_public",
            message="Google Doc 拒绝匿名访问（401/403），请确认已开启「知道链接的任何人可查看」。",
        )
    if status_code == 404:
        raise AppError(
            status_code=404,
            code="tracker_doc_not_found",
            message=f"未找到 Google Doc（{clean_id}），请检查文档 ID 是否正确。",
        )
    if status_code != 200:
        raise AppError(
            status_code=502,
            code="tracker_fetch_failed",
            message=f"Google Doc 导出返回异常状态码 HTTP {status_code}。",
        )
    text = raw_bytes.decode("utf-8", errors="replace")
    stripped = text.lstrip().lower()
    if "text/html" in ctype or stripped.startswith(("<!doctype html", "<html")):
        raise AppError(
            status_code=502,
            code="tracker_doc_not_public",
            message="Google Doc 返回了 HTML 登录/权限页而非 Markdown，请确认已开启链接只读共享。",
        )
    return text


def _unescape_md(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) >= 4:
        cleaned = cleaned[2:-2].strip()
    return _UNESCAPE_RE.sub(r"\1", cleaned).strip()


def _split_md_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in body:
        if escaped:
            buf.append("\\")
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if escaped:
        buf.append("\\")
    cells.append("".join(buf).strip())
    return cells


def _infer_kind_engine(raw_type: str) -> tuple[s.JobKind, Literal["comfyui", "tts", "llm"]]:
    low = raw_type.lower()
    if any(k in low for k in ("chat", "llm", "vlm")):
        return "chat", "llm"
    if "video" in low:
        return "video", "comfyui"
    if any(k in low for k in ("audio", "tts", "speech")):
        return "audio", "tts"
    return "image", "comfyui"


def _infer_vram_gb(text: str, kind: s.JobKind) -> float:
    m = _VRAM_GB_RE.search(text)
    if m:
        val = round(float(m.group(1)), 2)
        return max(0.3, min(val, 96.0))
    return {"audio": 3.0, "image": 10.0, "video": 20.0, "chat": 18.0}[kind]


def _compatible_gpus_for_vram(vram_gb: float) -> list[s.GpuType]:
    gpus: list[s.GpuType] = [
        g.gpu_type for g in reg.GPU_PROFILES if g.vram_gb >= vram_gb
    ]
    return gpus or ["G4"]


def _infer_license(
    raw_license: str,
) -> tuple[str, Literal["permissive", "non_commercial", "restricted"], str | None]:
    clean = _unescape_md(raw_license)
    if not clean:
        return "Unknown", "restricted", "文档未标明协议条款，部署或商用前请核查仓库 LICENSE。"
    has_negated_no_risk = bool(_NEGATED_NO_RISK_RE.search(clean))
    # Strip negated risk phrases before scanning for restriction cues
    low = (
        clean.lower()
        .replace("无地域限制", "")
        .replace("无地域禁令", "")
        .replace("免 gated", "")
        .replace("免gated", "")
    )
    if not has_negated_no_risk:
        low = low.replace("无风险", "")
    short_name = clean.split("（", 1)[0].split("(", 1)[0].strip() or clean[:48]
    restricted_cues = (
        "受限", "地域", "美西受限", "gated", "agpl", "dinov3", "community",
        "minimax", "vidu", "krea", "kommunity", "授权", "tontaube", "restricted",
    )
    nc_cues = (
        "非商用", "non-commercial", "noncommercial", "by-nc", "qwen research",
        "circlestone", "tokenai", "nvidia", "one-way",
    )

    if has_negated_no_risk or any(c in low for c in restricted_cues):
        return short_name, "restricted", clean
    if any(c in low for c in nc_cues):
        return short_name, "non_commercial", clean
    if _PERMISSIVE_WORD_RE.search(low) or ("无风险" in clean and not has_negated_no_risk):
        return short_name, "permissive", None
    return short_name, "restricted", clean


def _infer_readiness(
    highlights: str, engine: Literal["comfyui", "tts", "llm"]
) -> s.TrackerReadiness:
    low = highlights.lower()
    if "需装comfyui节点" in low or "需装节点" in highlights or "非即插即用" in highlights:
        return "needs_custom_node"
    if any(
        k in low
        for k in ("需notebook", "需后端", "llama-server", "strata", "sana管线", "needs-adapter")
    ):
        return "needs_adapter"
    if engine != "comfyui":
        return "needs_adapter"
    if "即插即用" in highlights or "native-ready" in low:
        return "native_ready"
    native_cues = (
        "零自定义节点", "免自定义节点", "免插件",
        "原生 ComfyUI", "直接用 UNETLoader", "放入 models/",
    )
    if any(k in highlights for k in native_cues):
        return "native_ready"
    if any(k in highlights for k in ("自定义节点", "节点", "补丁", "LoRA")):
        return "needs_custom_node"
    return "unknown"


def _default_params_for(
    kind: s.JobKind,
    *,
    highlights: str = "",
    hf_repo: str | None = None,
    model_id: str = "",
) -> dict[str, Any]:
    if kind == "chat":
        params: dict[str, Any] = {"temperature": 0.7, "max_tokens": 2048, "n_ctx": 32768}
        low_hl = highlights.lower()
        low_id = f"{model_id} {hf_repo or ''} {highlights}".lower()
        if ("llama-server" in low_hl or "llama_server" in low_hl) and "gguf" in low_id:
            params["backend"] = "llama_server"
            params["llama_server_release"] = "b13069"
            params["flash_attn"] = True
            params["kv_cache_type"] = "q8_0"
            if any(
                k in low_hl
                for k in ("per_layer_token_embd", "n-gram", "ngram", "engram", "ple")
            ):
                params["tensor_overrides"] = ["per_layer_token_embd=CPU"]
                params["extra_args"] = ["--n-predict", "-1", "--lazy-mode", "on"]
        return params
    if kind == "video":
        return {"duration_sec": 5, "fps": 24, "size": "1280x720"}
    if kind == "audio":
        return {"voice": "default", "response_format": "wav"}
    return {"size": "1024x1024", "steps": 20, "cfg": 3.5}


def _cold_start_eta(vram_gb: float) -> int:
    if vram_gb <= 3.0:
        return 30
    if vram_gb <= 10.0:
        return 60
    if vram_gb <= 22.0:
        return 95
    return 140


def _extract_embedded_json_specs(md_text: str) -> dict[str, s.ModelSpecDTO]:
    specs: dict[str, s.ModelSpecDTO] = {}
    for m in _JSON_FENCE_RE.finditer(md_text):
        try:
            parsed = json.loads(m.group(1).strip())
        except Exception:
            continue
        raw_list: list[Any]
        if isinstance(parsed, list):
            raw_list = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("models"), list):
            raw_list = parsed["models"]
        else:
            continue
        for item in raw_list:
            try:
                spec = reg.validate_custom_model_spec(s.ModelSpecDTO.model_validate(item))
                specs[spec.id] = spec
            except Exception:
                continue
    return specs


def _sanitize_http_url(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    cleaned = _UNESCAPE_RE.sub(r"\1", url.strip())
    if any(ch.isspace() or ch == "\\" or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return cleaned
    return None


def _extract_hf_repo_from_url(url: str | None) -> str | None:
    if not url:
        return None
    unescaped = _UNESCAPE_RE.sub(r"\1", url.strip())
    hf_m = _HF_URL_REPO_RE.search(unescaped)
    if not hf_m:
        return None
    cand = hf_m.group(1)
    top = cand.split("/", 1)[0].lower()
    if top in _HF_RESERVED_TOP_SEGMENTS:
        return None
    return cand


def _build_entry(
    *,
    raw_id: str,
    repo_cell: str,
    meta_cell: str,
    license_cell: str,
    highlights_cell: str,
    report_date: str,
    json_overrides: dict[str, s.ModelSpecDTO],
) -> ParsedTrackerEntry | None:
    model_id = _unescape_md(raw_id)
    if not reg.MODEL_ID_PATTERN.fullmatch(model_id):
        return None

    clean_repo_cell = _FENCED_CODE_BLOCK_RE.sub("", repo_cell)
    repo_url: str | None = None
    hf_repo: str | None = None
    display_label = _unescape_md(clean_repo_cell)
    link_m = _MD_LINK_RE.search(clean_repo_cell)
    if link_m:
        display_label = _unescape_md(link_m.group(1))
        repo_url = _sanitize_http_url(link_m.group(2))
        hf_repo = _extract_hf_repo_from_url(repo_url)
    elif "/" in display_label and " " not in display_label:
        top_seg = display_label.split("/", 1)[0].lower()
        if top_seg not in _HF_RESERVED_TOP_SEGMENTS:
            hf_repo = display_label
            repo_url = f"https://huggingface.co/{hf_repo}"

    meta_parts = [_unescape_md(p) for p in meta_cell.split("/")]
    type_part = meta_parts[0] if meta_parts else "Image"
    precision = meta_parts[1] if len(meta_parts) >= 2 and meta_parts[1] else "BF16"
    kind, engine = _infer_kind_engine(type_part)
    vram_gb = _infer_vram_gb(meta_cell, kind)
    license_name, license_tier, license_warning = _infer_license(license_cell)
    highlights = _unescape_md(highlights_cell)
    readiness = _infer_readiness(highlights, engine)

    if model_id in json_overrides:
        spec = json_overrides[model_id]
        fallback_url = f"https://huggingface.co/{spec.hf_repo}" if spec.hf_repo else None
        # Keep the stricter license tier between Markdown table and embedded JSON block
        tier_rank = {"restricted": 0, "non_commercial": 1, "permissive": 2}
        eff_tier = (
            license_tier
            if tier_rank[license_tier] < tier_rank[spec.license_tier]
            else spec.license_tier
        )
        eff_readiness: s.TrackerReadiness = (
            "needs_custom_node"
            if spec.custom_nodes
            else ("needs_adapter" if spec.engine != "comfyui" else readiness)
        )
        return ParsedTrackerEntry(
            id=spec.id,
            report_date=report_date,
            display_name=spec.display_name,
            hf_repo=spec.hf_repo or hf_repo,
            repo_url=_sanitize_http_url(repo_url or fallback_url),
            kind=spec.kind,
            engine=spec.engine,
            precision=spec.precision,
            vram_gb=spec.vram_gb,
            license_name=spec.license_name,
            license_tier=eff_tier,
            license_warning=spec.license_warning or license_warning,
            readiness=eff_readiness,
            highlights=highlights or spec.description,
            suggested_spec=spec,
            from_json_override=True,
        )

    display_name = (
        display_label.split("/")[-1] if "/" in display_label else (display_label or model_id)
    )
    tags = ["gdrive-tracker", kind, readiness.replace("_", "-")]
    if license_tier == "permissive":
        tags.append("permissive")
    if vram_gb <= 6.0:
        tags.append("co-host")

    fallback_desc = f"同步自 Google Doc 追踪日志（{report_date}）：{display_label}"
    spec = reg.validate_custom_model_spec(
        s.ModelSpecDTO(
            id=model_id,
            display_name=display_name,
            kind=kind,
            engine=engine,
            precision=precision,
            vram_gb=vram_gb,
            cold_start_eta_sec=_cold_start_eta(vram_gb),
            compatible_gpus=_compatible_gpus_for_vram(vram_gb),
            license_name=license_name,
            license_tier=license_tier,
            license_warning=license_warning,
            description=highlights or fallback_desc,
            default_params=_default_params_for(
                kind, highlights=highlights, hf_repo=hf_repo, model_id=model_id
            ),
            source="custom",
            hf_repo=hf_repo,
            release_date=report_date,
            tags=tags,
        )
    )
    return ParsedTrackerEntry(
        id=model_id,
        report_date=report_date,
        display_name=display_name,
        hf_repo=hf_repo,
        repo_url=repo_url,
        kind=kind,
        engine=engine,
        precision=precision,
        vram_gb=vram_gb,
        license_name=license_name,
        license_tier=license_tier,
        license_warning=license_warning,
        readiness=readiness,
        highlights=highlights,
        suggested_spec=spec,
    )


def parse_tracker_markdown(md_text: str) -> list[ParsedTrackerEntry]:
    """Parse dated Markdown tables, legacy bullet rows, and optional JSON blocks."""
    json_overrides = _extract_embedded_json_specs(md_text)
    stripped_md = _FENCED_CODE_BLOCK_RE.sub("", md_text)
    entries: list[ParsedTrackerEntry] = []
    seen_ids: set[str] = set()
    current_date: str | None = None

    for raw_line in stripped_md.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        date_m = _DATE_HEADING_RE.match(line)
        if date_m:
            current_date = date_m.group(1)
            continue
        if current_date is None:
            continue

        if line.startswith("|"):
            cells = _split_md_row(line)
            if len(cells) < 4:
                continue
            c0 = _unescape_md(cells[0])
            if not c0 or c0 == "模型 ID" or set(c0) <= {":", "-", " "}:
                continue
            highlights_cell = cells[4] if len(cells) >= 5 else ""
            entry = _build_entry(
                raw_id=cells[0],
                repo_cell=cells[1],
                meta_cell=cells[2],
                license_cell=cells[3],
                highlights_cell=highlights_cell,
                report_date=current_date,
                json_overrides=json_overrides,
            )
            if entry is not None and entry.id not in seen_ids:
                seen_ids.add(entry.id)
                entries.append(entry)
            continue

        bm = _BULLET_LINE_RE.match(line)
        if bm:
            raw_id = bm.group(1)
            rest = bm.group(2)
            parts = [p.strip() for p in re.split(r"\\?\|", rest)]
            if len(parts) < 3:
                continue
            entry = _build_entry(
                raw_id=raw_id,
                repo_cell=parts[0],
                meta_cell=parts[1],
                license_cell=parts[2],
                highlights_cell=parts[3] if len(parts) >= 4 else "",
                report_date=current_date,
                json_overrides=json_overrides,
            )
            if entry is not None and entry.id not in seen_ids:
                seen_ids.add(entry.id)
                entries.append(entry)

    return entries


def _is_auto_safe(entry: ParsedTrackerEntry) -> bool:
    if entry.from_json_override:
        return False
    if entry.engine != "comfyui":
        return False
    if entry.suggested_spec.custom_nodes:
        return False
    if entry.suggested_spec.default_params.get("llama_server_release"):
        return False
    return entry.license_tier == "permissive" and entry.readiness == "native_ready"


class GDriveTrackerService:
    """Manages daily public-link Google Doc polling, parsing, and catalog staging."""

    def __init__(
        self,
        db: Database,
        event_bus: EventBus,
        *,
        fetch_fn: FetchMarkdownFn | None = None,
        poll_interval_sec: float = 600.0,
    ) -> None:
        self._db = db
        self._bus = event_bus
        self._fetch_fn: FetchMarkdownFn = fetch_fn or fetch_public_google_doc_markdown
        self._poll_interval_sec = poll_interval_sec
        self._sync_lock: asyncio.Lock | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    def _lock(self) -> asyncio.Lock:
        if self._sync_lock is None:
            self._sync_lock = asyncio.Lock()
        return self._sync_lock

    async def load_config(self) -> s.TrackerSyncConfigDTO:
        """Read tracker config from settings_kv (strictly read-only)."""
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT value_json FROM settings_kv WHERE key = ? LIMIT 1",
                (TRACKER_CONFIG_KEY,),
            )
            row = await cur.fetchone()
            await cur.close()
        if row is None:
            return _default_tracker_config()
        try:
            return s.TrackerSyncConfigDTO.model_validate_json(str(row["value_json"]))
        except Exception:
            return _default_tracker_config()

    async def _save_config_in_conn(
        self, conn: Any, cfg: s.TrackerSyncConfigDTO, now_iso: str
    ) -> None:
        payload = json.dumps(cfg.model_dump(mode="json"), separators=(",", ":"))
        await conn.execute(
            "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, "
            "updated_at = excluded.updated_at",
            (TRACKER_CONFIG_KEY, payload, now_iso),
        )

    async def _load_config_in_conn(self, conn: Any) -> s.TrackerSyncConfigDTO:
        cur = await conn.execute(
            "SELECT value_json FROM settings_kv WHERE key = ? LIMIT 1", (TRACKER_CONFIG_KEY,)
        )
        row = await cur.fetchone()
        await cur.close()
        if row is not None:
            try:
                parsed = json.loads(str(row["value_json"]))
                if isinstance(parsed, dict):
                    return s.TrackerSyncConfigDTO.model_validate(parsed)
            except Exception:
                pass
        return _default_tracker_config()

    async def update_config(
        self, patch: s.TrackerSyncConfigUpdateRequest
    ) -> s.TrackerSyncConfigDTO:
        async with self._db.write_transaction() as conn:
            current = await self._load_config_in_conn(conn)
            updates: dict[str, Any] = {}
            if patch.enabled is not None:
                updates["enabled"] = patch.enabled
            if patch.doc_id is not None:
                clean_id = normalize_doc_id(patch.doc_id)
                updates["doc_id"] = clean_id
                if clean_id != current.doc_id:
                    updates["last_content_sha256"] = None
                    updates["last_error"] = None
            if patch.sync_hour_utc is not None:
                updates["sync_hour_utc"] = patch.sync_hour_utc
            if patch.auto_import_policy is not None:
                updates["auto_import_policy"] = patch.auto_import_policy
            next_cfg = current.model_copy(update=updates)
            await self._save_config_in_conn(conn, next_cfg, utc_now_iso())
        return next_cfg

    def _row_to_item(self, row: Any, catalog_ids: set[str]) -> s.TrackerFeedItemDTO:
        spec = s.ModelSpecDTO.model_validate_json(str(row["spec_json"]))
        mid = str(row["id"])
        raw_status = str(row["status"])
        status: s.TrackerItemStatus = (
            cast(s.TrackerItemStatus, raw_status)
            if raw_status in ("new", "imported", "dismissed")
            else "new"
        )
        raw_readiness = str(row["readiness"])
        readiness: s.TrackerReadiness = (
            cast(s.TrackerReadiness, raw_readiness)
            if raw_readiness in ("native_ready", "needs_custom_node", "needs_adapter", "unknown")
            else "unknown"
        )
        raw_tier = str(row["license_tier"])
        tier: Literal["permissive", "non_commercial", "restricted"] = (
            cast(Literal["permissive", "non_commercial", "restricted"], raw_tier)
            if raw_tier in ("permissive", "non_commercial", "restricted")
            else "restricted"
        )
        raw_kind = str(row["kind"])
        kind: s.JobKind = (
            cast(s.JobKind, raw_kind)
            if raw_kind in ("image", "video", "audio", "chat")
            else "image"
        )
        raw_engine = str(row["engine"])
        engine: Literal["comfyui", "tts", "llm"] = (
            cast(Literal["comfyui", "tts", "llm"], raw_engine)
            if raw_engine in ("comfyui", "tts", "llm")
            else "comfyui"
        )
        return s.TrackerFeedItemDTO(
            id=mid,
            report_date=str(row["report_date"]),
            display_name=str(row["display_name"]),
            hf_repo=str(row["hf_repo"]) if row["hf_repo"] is not None else None,
            repo_url=_sanitize_http_url(
                str(row["repo_url"]) if row["repo_url"] is not None else None
            ),
            kind=kind,
            engine=engine,
            precision=str(row["precision"]),
            vram_gb=float(row["vram_gb"]),
            license_name=str(row["license_name"]),
            license_tier=tier,
            license_warning=(
                str(row["license_warning"]) if row["license_warning"] is not None else None
            ),
            readiness=readiness,
            highlights=str(row["highlights"] or ""),
            status=status,
            in_catalog=mid in catalog_ids,
            first_seen_at=str(row["first_seen_at"]),
            last_seen_at=str(row["last_seen_at"]),
            imported_at=str(row["imported_at"]) if row["imported_at"] is not None else None,
            suggested_spec=spec,
        )

    async def get_feed(self, *, limit: int = 120) -> s.TrackerFeedResponseDTO:
        """Return tracker config and parsed items (strictly read-only)."""
        cfg = await self.load_config()
        catalog = await reg.get_effective_catalog(self._db)
        catalog_ids = {m.id for m in catalog.models}
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM tracker_feed_items "
                "ORDER BY report_date DESC, first_seen_at DESC, id ASC LIMIT ?",
                (limit,),
            )
            rows = await cur.fetchall()
            await cur.close()
        items = [self._row_to_item(r, catalog_ids) for r in rows]
        counts = {
            "total": len(items),
            "new": sum(1 for i in items if i.status == "new" and not i.in_catalog),
            "imported": sum(1 for i in items if i.in_catalog),
            "dismissed": sum(1 for i in items if i.status == "dismissed"),
            "safe_native": sum(
                1
                for i in items
                if i.license_tier == "permissive"
                and i.readiness == "native_ready"
                and i.engine == "comfyui"
                and not i.suggested_spec.custom_nodes
            ),
        }
        return s.TrackerFeedResponseDTO(config=cfg, items=items, counts=counts)

    async def sync_once(
        self, *, force: bool = False, actor: str = "scheduler"
    ) -> s.TrackerSyncResultDTO:
        """Fetch, parse, stage, and apply auto-import policy for the configured Google Doc."""
        async with self._lock():
            cfg = await self.load_config()
            fetched_doc_id = cfg.doc_id.strip()
            if not fetched_doc_id:
                raise AppError(
                    400,
                    "tracker_doc_not_configured",
                    "尚未配置 Google Doc 追踪文档 ID，请先在设置中填写公开文档链接或 ID。",
                    param="doc_id",
                )
            now_iso = utc_now_iso()
            try:
                md_text = await self._fetch_fn(fetched_doc_id)
            except AppError as exc:
                async with self._db.write_transaction() as conn:
                    latest = await self._load_config_in_conn(conn)
                    if latest.doc_id == fetched_doc_id:
                        err_cfg = latest.model_copy(update={"last_error": exc.message})
                        await self._save_config_in_conn(conn, err_cfg, now_iso)
                raise
            except Exception as exc:
                msg = f"同步 Google Doc 异常：{exc}"
                async with self._db.write_transaction() as conn:
                    latest = await self._load_config_in_conn(conn)
                    if latest.doc_id == fetched_doc_id:
                        err_cfg = latest.model_copy(update={"last_error": msg})
                        await self._save_config_in_conn(conn, err_cfg, now_iso)
                raise AppError(status_code=502, code="tracker_sync_failed", message=msg) from exc

            digest = hashlib.sha256(md_text.encode("utf-8")).hexdigest()
            async with self._db.connection() as conn:
                cur = await conn.execute("SELECT COUNT(*) FROM tracker_feed_items")
                row = await cur.fetchone()
                await cur.close()
                existing_count = int(row[0]) if row is not None else 0

            if not force and cfg.last_content_sha256 == digest and existing_count > 0:
                async with self._db.write_transaction() as conn:
                    latest = await self._load_config_in_conn(conn)
                    if latest.doc_id == fetched_doc_id:
                        next_cfg = latest.model_copy(
                            update={"last_synced_at": now_iso, "last_error": None}
                        )
                        await self._save_config_in_conn(conn, next_cfg, now_iso)
                    else:
                        next_cfg = latest
                return s.TrackerSyncResultDTO(
                    unchanged=True,
                    total_parsed=next_cfg.last_total_parsed,
                    new_count=0,
                    auto_imported_ids=[],
                    config=next_cfg,
                    catalog=await reg.get_effective_catalog(self._db),
                )

            parsed = parse_tracker_markdown(md_text)
            effective_catalog = await reg.get_effective_catalog(self._db)
            existing_catalog_ids = {m.id for m in effective_catalog.models}

            new_count = 0
            auto_imported_ids: list[str] = []
            async with self._db.write_transaction() as conn:
                latest_cfg = await self._load_config_in_conn(conn)
                active_policy = latest_cfg.auto_import_policy
                cur = await conn.execute("SELECT id, status, imported_at FROM tracker_feed_items")
                fetched = await cur.fetchall()
                await cur.close()
                prev_rows = {str(r["id"]): (str(r["status"]), r["imported_at"]) for r in fetched}

                for entry in parsed:
                    prev = prev_rows.get(entry.id)
                    if prev is None:
                        new_count += 1
                    prev_status = prev[0] if prev is not None else "new"
                    prev_imported_at = (
                        str(prev[1]) if prev is not None and prev[1] is not None else None
                    )
                    in_cat = entry.id in existing_catalog_ids
                    should_auto = (
                        not in_cat
                        and prev_status != "dismissed"
                        and (
                            active_policy == "auto_all"
                            or (active_policy == "auto_safe_only" and _is_auto_safe(entry))
                        )
                    )
                    next_status = prev_status
                    next_imported_at = prev_imported_at
                    if should_auto:
                        await conn.execute(
                            _UPSERT_CUSTOM_MODEL_SQL,
                            (entry.id, reg.serialize_model_spec(entry.suggested_spec), now_iso),
                        )
                        existing_catalog_ids.add(entry.id)
                        auto_imported_ids.append(entry.id)
                        next_status = "imported"
                        next_imported_at = now_iso
                    elif in_cat and prev_status == "new":
                        next_status = "imported"
                        next_imported_at = prev_imported_at or now_iso

                    await conn.execute(
                        "INSERT INTO tracker_feed_items ("
                        "id, report_date, display_name, hf_repo, repo_url, kind, engine, "
                        "precision, vram_gb, license_name, license_tier, license_warning, "
                        "readiness, highlights, spec_json, status, first_seen_at, last_seen_at, "
                        "imported_at) VALUES ("
                        "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET "
                        "report_date = excluded.report_date, display_name = excluded.display_name, "
                        "hf_repo = excluded.hf_repo, repo_url = excluded.repo_url, "
                        "kind = excluded.kind, engine = excluded.engine, "
                        "precision = excluded.precision, vram_gb = excluded.vram_gb, "
                        "license_name = excluded.license_name, "
                        "license_tier = excluded.license_tier, "
                        "license_warning = excluded.license_warning, "
                        "readiness = excluded.readiness, "
                        "highlights = excluded.highlights, spec_json = excluded.spec_json, "
                        "status = excluded.status, last_seen_at = excluded.last_seen_at, "
                        "imported_at = COALESCE("
                        "excluded.imported_at, tracker_feed_items.imported_at)",
                        (
                            entry.id, entry.report_date, entry.display_name, entry.hf_repo,
                            entry.repo_url, entry.kind, entry.engine, entry.precision,
                            entry.vram_gb, entry.license_name, entry.license_tier,
                            entry.license_warning, entry.readiness, entry.highlights,
                            reg.serialize_model_spec(entry.suggested_spec),
                            next_status, now_iso, now_iso, next_imported_at,
                        ),
                    )

                if latest_cfg.doc_id == fetched_doc_id:
                    next_cfg = latest_cfg.model_copy(
                        update={
                            "last_synced_at": now_iso,
                            "last_content_sha256": digest,
                            "last_error": None,
                            "last_total_parsed": len(parsed),
                            "last_new_count": new_count,
                            "last_auto_imported_count": len(auto_imported_ids),
                        }
                    )
                    await self._save_config_in_conn(conn, next_cfg, now_iso)
                else:
                    next_cfg = latest_cfg

            refreshed_catalog = await reg.get_effective_catalog(self._db)
            await self._bus.publish(
                "catalog.tracker_synced",
                {
                    "actor": actor,
                    "total_parsed": len(parsed),
                    "new_count": new_count,
                    "auto_imported_count": len(auto_imported_ids),
                    "auto_imported_ids": auto_imported_ids,
                },
            )
            if auto_imported_ids:
                await self._bus.publish(
                    "catalog.updated",
                    {
                        "action": "tracker_auto_import",
                        "imported_count": len(auto_imported_ids),
                        "model_ids": auto_imported_ids,
                        "actor": actor,
                    },
                )
            return s.TrackerSyncResultDTO(
                unchanged=False,
                total_parsed=len(parsed),
                new_count=new_count,
                auto_imported_ids=auto_imported_ids,
                config=next_cfg,
                catalog=refreshed_catalog,
            )

    async def import_feed_item(
        self, model_id: str, *, actor: str
    ) -> s.TrackerItemActionResponseDTO:
        """Promote one staged tracker item into custom_models."""
        now_iso = utc_now_iso()
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM tracker_feed_items WHERE id = ? LIMIT 1", (model_id,)
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    status_code=404,
                    code="tracker_item_not_found",
                    message=f"未找到追踪候选模型 '{model_id}'",
                    error_type="not_found_error",
                )
            spec = reg.validate_custom_model_spec(
                s.ModelSpecDTO.model_validate_json(str(row["spec_json"]))
            )
            await conn.execute(
                _UPSERT_CUSTOM_MODEL_SQL,
                (spec.id, reg.serialize_model_spec(spec), now_iso),
            )
            await conn.execute(
                "UPDATE tracker_feed_items SET status = 'imported', imported_at = ?, "
                "last_seen_at = ? WHERE id = ?",
                (now_iso, now_iso, spec.id),
            )
            cur2 = await conn.execute(
                "SELECT * FROM tracker_feed_items WHERE id = ? LIMIT 1", (spec.id,)
            )
            updated_row = await cur2.fetchone()
            await cur2.close()

        catalog = await reg.get_effective_catalog(self._db)
        await self._bus.publish(
            "catalog.updated",
            {
                "action": "tracker_import",
                "imported_count": 1,
                "model_ids": [model_id],
                "actor": actor,
            },
        )
        return s.TrackerItemActionResponseDTO(
            item=self._row_to_item(updated_row, {m.id for m in catalog.models}),
            catalog=catalog,
        )

    async def set_feed_item_status(
        self, model_id: str, status: Literal["new", "dismissed"]
    ) -> s.TrackerItemActionResponseDTO:
        """Mark a staged item as dismissed or restore it to new."""
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "UPDATE tracker_feed_items SET status = ? WHERE id = ?", (status, model_id)
            )
            changed = cur.rowcount
            await cur.close()
            if changed <= 0:
                raise AppError(
                    status_code=404,
                    code="tracker_item_not_found",
                    message=f"未找到追踪候选模型 '{model_id}'",
                    error_type="not_found_error",
                )
            cur2 = await conn.execute(
                "SELECT * FROM tracker_feed_items WHERE id = ? LIMIT 1", (model_id,)
            )
            updated_row = await cur2.fetchone()
            await cur2.close()

        catalog = await reg.get_effective_catalog(self._db)
        return s.TrackerItemActionResponseDTO(
            item=self._row_to_item(updated_row, {m.id for m in catalog.models}),
            catalog=None,
        )

    def _is_due_now(self, cfg: s.TrackerSyncConfigDTO, now_utc: datetime) -> bool:
        if not cfg.enabled:
            return False
        if cfg.last_synced_at is None:
            return True
        try:
            last_dt = datetime.fromisoformat(cfg.last_synced_at.replace("Z", "+00:00"))
        except ValueError:
            return True
        return last_dt.date() < now_utc.date() and now_utc.hour >= cfg.sync_hour_utc

    async def _scheduler_loop(self) -> None:
        stop_ev = self._stop_event
        assert stop_ev is not None
        # Initial slight delay so service startup completes cleanly before first check.
        try:
            await asyncio.wait_for(stop_ev.wait(), timeout=min(15.0, self._poll_interval_sec))
            return
        except TimeoutError:
            pass
        while not stop_ev.is_set():
            try:
                cfg = await self.load_config()
                if self._is_due_now(cfg, datetime.now(UTC)):
                    res = await self.sync_once(force=False, actor="daily_scheduler")
                    logger.info(
                        "Daily tracker sync done: unchanged=%s parsed=%d new=%d auto=%d",
                        res.unchanged, res.total_parsed, res.new_count, len(res.auto_imported_ids),
                    )
            except Exception as exc:
                logger.warning("Daily Google Doc tracker sync tick failed: %s", exc)
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=self._poll_interval_sec)
            except TimeoutError:
                continue

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._scheduler_loop(), name="gdrive-tracker-sync")

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
