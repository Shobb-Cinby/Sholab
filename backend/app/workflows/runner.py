"""Async WorkflowRunner: DAG parallel execution, heartbeats, crash recovery, and launch plan."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import graphlib
import json
import logging
import math
import re
import shutil
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import aiosqlite
import httpx
from fastapi import FastAPI

from app import schemas as s
from app.adapters.comfy_client import (
    ComfyClient,
    apply_comfy_param_bindings,
    extract_comfyui_outputs,
    prune_inactive_comfy_switches,
)
from app.adapters.mock_inference import generate_mock_mp4, generate_mock_png, generate_mock_wav
from app.assets.store import StudioAssetStore, build_asset_content_url, is_nsfw_admin
from app.auth.deps import (
    AuthPrincipal,
    assert_workflow_allowed,
    effective_allowed_runtime_ids,
)
from app.catalog.registry import get_effective_catalog
from app.config import Settings
from app.db.database import Database
from app.errors import AppError, redact_secrets
from app.events import EventBus
from app.jobs.artifacts import validate_slug_id
from app.jobs.dispatch import dispatch_chat_completion, dispatch_inference
from app.jobs.media_io import SNIFF_HEADER_BYTES, scan_file_streaming, sniff_studio_media
from app.jobs.queue import (
    reserve_ready_comfy_runtime_for_app,
    reserve_ready_llm_runtime_for_app,
    reserve_ready_runtime_for_app,
    reserve_ready_tts_runtime_for_app,
    resolve_ready_comfy_runtime_for_app,
    resolve_ready_llm_runtime_for_app,
    resolve_ready_runtime_for_app,
    resolve_ready_tts_runtime_for_app,
    touch_runtime_activity_for_app,
)
from app.voices.resolver import resolve_voice_profile_for_synthesis
from app.workflows.ffmpeg_ops import AudioMixMode, MediaProcessor, MuxMode
from app.workflows.store import WorkflowStore

logger = logging.getLogger("app.workflows.runner")
_EXPR_RE: re.Pattern[str] = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")
StepHookFn = Callable[[str, s.WorkflowNodeDTO, s.RuntimeDTO | None], Awaitable[None]]


def _is_auto_llm_model(model_id: str | None) -> bool:
    raw = (model_id or "").strip()
    return (not raw) or raw.lower() == "auto"


def _is_auto_tts_model(model_id: str | None) -> bool:
    raw = (model_id or "").strip()
    return (not raw) or raw.lower() == "auto"


def _parse_dialogue_script(raw_script: str) -> list[tuple[str, str]]:
    """Parse `[Speaker] line` or `Speaker: line` dialogue scripts into (speaker, text) turns."""
    turns: list[tuple[str, str]] = []
    bracket_re = re.compile(r"^\[([^\[\]]{1,40})\]\s*[:：]?\s*(.+)$")
    colon_re = re.compile(r"^([^\s:：\[\]]{1,32})\s*[:：]\s*(.+)$")
    for raw_line in raw_script.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if (m := bracket_re.match(line)) or (m := colon_re.match(line)):
            turns.append((m.group(1).strip(), m.group(2).strip()))
        else:
            turns.append(("default", line))
    return turns


def _parse_speaker_map(raw: Any) -> dict[str, str]:
    if isinstance(raw, dict):
        return {
            str(k).strip(): str(v).strip()
            for k, v in raw.items()
            if str(k).strip() and str(v).strip()
        }
    if isinstance(raw, str) and raw.strip():
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {
                    str(k).strip(): str(v).strip()
                    for k, v in parsed.items()
                    if str(k).strip() and str(v).strip()
                }
        out: dict[str, str] = {}
        for part in re.split(r"[\n,;]+", raw):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() and v.strip():
                    out[k.strip()] = v.strip()
        return out
    return {}


def _strip_reasoning_text(
    text: str,
    *,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
) -> str:
    if not text:
        return ""
    cleaned = text
    if open_tag and close_tag:
        pat = re.compile(re.escape(open_tag) + r".*?" + re.escape(close_tag), re.DOTALL | re.I)
        cleaned = pat.sub("", cleaned)
        # Also handle templates where <think> was injected into the prompt prefix
        # so the completion begins mid-thought and ends with </think>.
        if close_tag.lower() in cleaned.lower():
            idx = cleaned.lower().rfind(close_tag.lower())
            cleaned = cleaned[idx + len(close_tag) :]
        if open_tag.lower() in cleaned.lower():
            idx = cleaned.lower().find(open_tag.lower())
            cleaned = cleaned[:idx]
    return cleaned.strip()


def _iso(dt: datetime) -> str:
    u = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return u.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _to_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _err(status: int, code: str, msg: str, **kw: Any) -> AppError:
    return AppError(status, code, msg, **kw)


def _e404(code: str, msg: str, **kw: Any) -> AppError:
    return AppError(404, code, msg, error_type="not_found_error", **kw)


def _lookup(ctx: dict[str, Any], path: str) -> tuple[bool, Any]:
    if path in ctx:
        return True, ctx[path]
    cur: Any = ctx
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _rval(raw: Any, ctx: dict[str, Any]) -> Any:
    if not isinstance(raw, str):
        return raw
    if (ex := _EXPR_RE.fullmatch(raw.strip())) is not None:
        ok, v = _lookup(ctx, ex.group(1))
        return v if ok else None
    if "{{" not in raw:
        return raw
    return _EXPR_RE.sub(
        lambda m: "" if not (r := _lookup(ctx, m.group(1)))[0] or r[1] is None else str(r[1]),
        raw,
    )


def _sweep_tmp(tmp_root: Path) -> int:
    if not tmp_root.is_dir():
        return 0
    n = 0
    for c in tmp_root.iterdir():
        if c.is_dir() and c.name.startswith("wf_"):
            shutil.rmtree(c, ignore_errors=True)
            n += 1
    return n


def _topo_order(spec: s.WorkflowSpecDTO) -> list[s.WorkflowNodeDTO]:
    nmap = {n.id: n for n in spec.nodes}
    srt: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
    for n in spec.nodes:
        srt.add(n.id)
    for e in spec.edges:
        srt.add(e.target, e.source)
    return [nmap[nid] for nid in srt.static_order() if nid in nmap]


def _transform_prompt(text: str, mode: str) -> tuple[str, dict[str, Any]]:
    clean = text.strip()
    if mode == "danbooru_tipo":
        tags = [p.strip() for p in re.split(r"[,，\n]+", clean) if p.strip()]
        base = [
            "masterpiece", "best quality", "highres", "detailed lighting", "cinematic composition"
        ]
        seen: set[str] = set()
        merged: list[str] = []
        for t in [*tags, *base]:
            if (k := t.lower()) not in seen:
                seen.add(k)
                merged.append(t)
        return ", ".join(merged), {"mode": "danbooru_tipo", "model": "KBlueLeaf/TIPO-500M-ft"}
    if mode == "natural_cinematic":
        if not clean:
            return "", {"mode": "natural_cinematic"}
        out = (
            f"{clean}, captured on 35mm anamorphic lens with volumetric rim lighting, "
            "shallow depth of field, and balanced cinematic composition."
        )
        return out, {"mode": "natural_cinematic"}
    return clean, {"mode": "passthru"}


def _pack_missing(
    missing_specs: list[s.ModelSpecDTO], gpus: list[s.GpuProfileDTO],
    *, needs_comfy: bool, has_comfy: bool,
) -> tuple[list[s.WorkflowRecommendedLaunchDTO], list[str]]:
    recs: list[s.WorkflowRecommendedLaunchDTO] = []
    warnings: list[str] = []
    rem = sorted(missing_specs, key=lambda m: -m.vram_gb)
    cohost = sorted(
        [g for g in gpus if g.supports_cohost],
        key=lambda g: (g.cu_per_hour, -(g.vram_gb - g.safety_headroom_gb)),
    )

    def _add1(sp: s.ModelSpecDTO) -> None:
        cands = [g for g in gpus if g.gpu_type in sp.compatible_gpus and sp.vram_gb <= g.vram_gb]
        if not cands:
            warnings.append(f"模型 '{sp.id}' 没有匹配的可用 GPU 规格")
            return
        g = min(cands, key=lambda x: (x.cu_per_hour, x.vram_gb))
        recs.append(s.WorkflowRecommendedLaunchDTO(
            gpu_type=g.gpu_type, instance_mode="single", models=[sp.id], label=f"WF-{sp.id}",
            estimated_vram_gb=round(sp.vram_gb, 2), cu_per_hour=g.cu_per_hour,
            reason=f"单模型运行 {sp.display_name} ({sp.vram_gb:.1f} GB VRAM)",
        ))

    while rem:
        if len(rem) == 1:
            _add1(rem.pop(0))
            continue
        bg: s.GpuProfileDTO | None = None
        bb: list[s.ModelSpecDTO] = []
        for g in cohost:
            use = round(g.vram_gb - g.safety_headroom_gb, 3)
            bnd, used = [], 0.0
            for sp in rem:
                if g.gpu_type in sp.compatible_gpus and round(used + sp.vram_gb, 3) <= use:
                    bnd.append(sp)
                    used = round(used + sp.vram_gb, 3)
            better = bg is not None and g.cu_per_hour < bg.cu_per_hour
            if len(bnd) >= 2 and (len(bnd) > len(bb) or (len(bnd) == len(bb) and better)):
                bg, bb = g, bnd
                if len(bnd) == len(rem):
                    break
        if bg is not None and len(bb) >= 2:
            bids = {m.id for m in bb}
            rem = [m for m in rem if m.id not in bids]
            tv = round(sum(m.vram_gb for m in bb), 2)
            ugb = bg.vram_gb - bg.safety_headroom_gb
            recs.append(s.WorkflowRecommendedLaunchDTO(
                gpu_type=bg.gpu_type, instance_mode="multi", models=[m.id for m in bb],
                label=f"WF-CoHost-{bg.gpu_type}", estimated_vram_gb=tv, cu_per_hour=bg.cu_per_hour,
                reason=f"{bg.gpu_type} 同驻混部 {len(bb)} 个模型 ({tv:.1f}/{ugb:.1f} GB)",
            ))
        else:
            _add1(rem.pop(0))

    if needs_comfy and not has_comfy:
        by_id = {m.id: m for m in missing_specs}
        has_c = any(
            any(by_id.get(m) is not None and by_id[m].engine == "comfyui" for m in r.models)
            for r in recs
        )
        pref = next((g for g in gpus if g.gpu_type == "L4"), None) or (gpus[0] if gpus else None)
        if not has_c and pref is not None:
            recs.append(s.WorkflowRecommendedLaunchDTO(
                gpu_type=pref.gpu_type, instance_mode="standalone_comfy", models=[],
                label="WF-Standalone-ComfyUI", estimated_vram_gb=0.0, cu_per_hour=pref.cu_per_hour,
                reason="工作流包含自定义 ComfyUI API 节点，需要运行中的 ComfyUI 实例",
            ))
    return recs, warnings


class WorkflowRunner:
    """Instance-scoped async DAG executor for general multi-modal workflows."""

    def __init__(
        self, *, app: FastAPI, db: Database, settings: Settings, event_bus: EventBus,
        workflow_store: WorkflowStore, asset_store: StudioAssetStore,
        media_processor: MediaProcessor, clock: Callable[[], datetime] | None = None,
        comfy_transport: httpx.AsyncBaseTransport | None = None,
        tts_transport: httpx.AsyncBaseTransport | None = None,
        llm_transport: httpx.AsyncBaseTransport | None = None,
        step_hook: StepHookFn | None = None,
    ) -> None:
        self._app, self._db, self._settings = app, db, settings
        self._event_bus, self._store, self._asset_store = event_bus, workflow_store, asset_store
        self._media_processor = media_processor
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self._comfy_transport, self._tts_transport = comfy_transport, tts_transport
        self._llm_transport = llm_transport
        self._step_hook = step_hook
        self._sems: dict[str, asyncio.Semaphore] = {}
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_prompts: dict[str, list[tuple[int, str]]] = {}
        self._run_locks: dict[str, asyncio.Lock] = {}
        self._stopped = False

    def _now(self) -> str:
        return _iso(self._clock())

    def _sem(self, key: str) -> asyncio.Semaphore:
        return self._sems.setdefault(key, asyncio.Semaphore(1))

    async def start(self) -> None:
        self._stopped = False
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "UPDATE workflow_runs SET status='failed', error_code='server_restarted', "
                "error_message='Workflow run interrupted by server restart', "
                "finished_at=COALESCE(finished_at, ?) WHERE status IN ('queued', 'running')",
                (self._now(),),
            )
        await asyncio.to_thread(_sweep_tmp, self._settings.data_dir / ".tmp")

    async def shutdown(self) -> None:
        self._stopped = True
        await self.cancel_all_active_runs(reason="Canceled by server shutdown")

    async def cancel_all_active_runs(self, reason: str = "Canceled by emergency stop") -> int:
        for ev in self._cancel_events.values():
            ev.set()
        for rid in list(self._active_prompts):
            await self._cancel_comfy(rid)
        tasks = list(self._active_tasks.values())
        for t in tasks:
            if not t.done():
                t.cancel()
        now, canceled = self._now(), []
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "SELECT id, steps_json FROM workflow_runs WHERE status IN ('queued', 'running')"
            )
            rows = await cur.fetchall()
            await cur.close()
            for row in rows:
                rid = str(row["id"])
                canceled.append(rid)
                sj = self._mark_canceled(str(row["steps_json"]), now)
                await conn.execute(
                    "UPDATE workflow_runs SET status='canceled',steps_json=?,error_code='canceled',"
                    "error_message=?,finished_at=? WHERE id=? AND status IN ('queued','running')",
                    (sj, reason, now, rid),
                )
        for t in tasks:
            with contextlib.suppress(BaseException):
                await t
        self._active_tasks.clear()
        for rid in canceled:
            await self._event_bus.publish(
                "workflow_run.canceled", {"run_id": rid, "status": "canceled", "reason": reason}
            )
        return len(canceled)

    @staticmethod
    def _mark_canceled(steps_json: str, now_iso: str) -> str:
        try:
            raw = json.loads(steps_json)
        except json.JSONDecodeError:
            return steps_json
        if not isinstance(raw, list):
            return steps_json
        for item in raw:
            if isinstance(item, dict) and item.get("status") in ("pending", "running"):
                item["status"], item["finished_at"] = "canceled", now_iso
        return _to_json(raw)

    async def compute_launch_plan(self, workflow_id: str) -> s.WorkflowLaunchPlanDTO:
        if (wf := await self._store.get_workflow(workflow_id)) is None:
            raise _e404("workflow_not_found", "Workflow not found")
        cat = await get_effective_catalog(self._db)
        by_id = {m.id: m for m in cat.models}
        ready, missing, mspecs, warns = [], [], [], []
        for mid in wf.required_models:
            if await resolve_ready_runtime_for_app(self._app, mid) is not None:
                ready.append(mid)
            else:
                missing.append(mid)
                if (sp := by_id.get(mid)) is not None:
                    mspecs.append(sp)
                else:
                    warns.append(f"模型 '{mid}' 不在目录中，请先在模型目录导入或手动部署")
        comfy_ok = await resolve_ready_comfy_runtime_for_app(self._app) is not None
        llm_ok = (
            await resolve_ready_llm_runtime_for_app(self._app) is not None
            if wf.needs_llm_runtime
            else True
        )
        tts_ok = (
            await resolve_ready_tts_runtime_for_app(self._app) is not None
            if wf.needs_tts_runtime
            else True
        )
        all_ok = (
            (not missing)
            and (not wf.needs_comfy_runtime or comfy_ok)
            and (not wf.needs_llm_runtime or llm_ok)
            and (not wf.needs_tts_runtime or tts_ok)
        )
        recs: list[s.WorkflowRecommendedLaunchDTO] = []
        if not all_ok:
            recs, pw = _pack_missing(
                mspecs, cat.gpus, needs_comfy=wf.needs_comfy_runtime, has_comfy=comfy_ok
            )
            warns.extend(pw)
            if wf.needs_llm_runtime and not llm_ok:
                has_llm_rec = any(
                    any(by_id.get(m) is not None and by_id[m].engine == "llm" for m in r.models)
                    for r in recs
                )
                if not has_llm_rec:
                    pref_llm = next(
                        (m for m in cat.models if m.engine == "llm" and m.source == "custom"),
                        None,
                    ) or next((m for m in cat.models if m.engine == "llm"), None)
                    pref_gpu = None
                    if pref_llm is not None:
                        compat_gpus = [
                            g for g in cat.gpus
                            if g.gpu_type in pref_llm.compatible_gpus
                            and pref_llm.vram_gb <= g.vram_gb
                        ]
                        pref_gpu = (
                            next((g for g in compat_gpus if g.gpu_type == "L4"), None)
                            or (
                                min(compat_gpus, key=lambda g: (g.cu_per_hour, g.vram_gb))
                                if compat_gpus
                                else None
                            )
                        )
                    if pref_llm is not None and pref_gpu is not None:
                        recs.append(s.WorkflowRecommendedLaunchDTO(
                            gpu_type=pref_gpu.gpu_type,
                            instance_mode="single",
                            models=[pref_llm.id],
                            label=f"WF-LLM-{pref_llm.id}",
                            estimated_vram_gb=round(pref_llm.vram_gb, 2),
                            cu_per_hour=pref_gpu.cu_per_hour,
                            reason="工作流包含自动路由 LLM 节点，需要运行中的 LLM 实例",
                        ))
            if wf.needs_tts_runtime and not tts_ok:
                has_tts_rec = any(
                    any(by_id.get(m) is not None and by_id[m].engine == "tts" for m in r.models)
                    for r in recs
                )
                if not has_tts_rec:
                    pref_tts = (
                        by_id.get("qwen3-tts")
                        or by_id.get("voxcpm2")
                        or next((m for m in cat.models if m.engine == "tts"), None)
                    )
                    pref_gpu = None
                    if pref_tts is not None:
                        compat_gpus = [
                            g for g in cat.gpus
                            if g.gpu_type in pref_tts.compatible_gpus
                            and pref_tts.vram_gb <= g.vram_gb
                        ]
                        pref_gpu = (
                            next((g for g in compat_gpus if g.gpu_type == "T4"), None)
                            or (
                                min(compat_gpus, key=lambda g: (g.cu_per_hour, g.vram_gb))
                                if compat_gpus
                                else None
                            )
                        )
                    if pref_tts is not None and pref_gpu is not None:
                        recs.append(s.WorkflowRecommendedLaunchDTO(
                            gpu_type=pref_gpu.gpu_type,
                            instance_mode="single",
                            models=[pref_tts.id],
                            label=f"WF-TTS-{pref_tts.id}",
                            estimated_vram_gb=round(pref_tts.vram_gb, 2),
                            cu_per_hour=pref_gpu.cu_per_hour,
                            reason="工作流包含自动路由语音合成节点，需要运行中的多语种 TTS 实例",
                        ))
        needs_ffmpeg = any(
            n.type == "av_mux"
            or (n.type == "generate_audio" and str(n.params.get("mode") or "").lower() == "script")
            for n in wf.spec.nodes
        )
        if needs_ffmpeg and not self._media_processor.is_available():
            warns.append("服务端未检测到 ffmpeg，音画合成 / 多角色剧本拼接节点将无法执行")
        return s.WorkflowLaunchPlanDTO(
            workflow_id=wf.id, all_ready=all_ok, ready_models=ready, missing_models=missing,
            needs_comfy_runtime=wf.needs_comfy_runtime, has_ready_comfy_runtime=comfy_ok,
            needs_llm_runtime=wf.needs_llm_runtime, has_ready_llm_runtime=llm_ok,
            needs_tts_runtime=wf.needs_tts_runtime, has_ready_tts_runtime=tts_ok,
            recommended_launches=recs, warnings=warns,
        )

    async def _assert_asset_accessible(
        self, asset: s.StudioAssetDTO, principal: AuthPrincipal
    ) -> None:
        if asset.is_nsfw and not is_nsfw_admin(principal):
            raise _err(
                403,
                "permission_denied",
                "Only administrators can access NSFW assets",
                error_type="permission_error",
            )
        if principal.kind == "api_key":
            await self.verify_public_asset_access(asset, principal)

    async def _validate_inputs(
        self, wf: s.WorkflowDTO, raw_in: dict[str, Any], principal: AuthPrincipal
    ) -> dict[str, Any]:
        res: dict[str, Any] = dict(raw_in)
        for f in wf.spec.inputs:
            v = res.get(f.key)
            empty = isinstance(v, str) and not v.strip()
            str_types = ("text", "asset_image", "asset_audio", "asset_video")
            if v is None or (empty and f.type in str_types):
                if f.default is not None:
                    v = res[f.key] = f.default
                elif f.required:
                    raise _err(400, "invalid_workflow_input", f"Missing: '{f.key}'", param=f.key)
                else:
                    continue
            if f.type in ("text", "select"):
                if isinstance(v, (list, dict)) or not isinstance(v, str):
                    raise _err(400, "invalid_workflow_input", f"'{f.key}' must be str", param=f.key)
                if f.type == "select" and f.options and v not in f.options:
                    msg = f"'{f.key}' not in {f.options}"
                    raise _err(400, "invalid_workflow_input", msg, param=f.key)
            elif f.type == "number":
                if v is None or isinstance(v, (bool, list, dict)):
                    raise _err(400, "invalid_workflow_input", f"'{f.key}' not finite", param=f.key)
                try:
                    num = float(v)
                except (TypeError, ValueError) as exc:
                    msg = f"'{f.key}' must be num"
                    raise _err(400, "invalid_workflow_input", msg, param=f.key) from exc
                if not math.isfinite(num):
                    raise _err(400, "invalid_workflow_input", f"'{f.key}' not finite", param=f.key)
                res[f.key] = int(num) if isinstance(v, int) else num
            elif f.type == "boolean" and not isinstance(v, bool):
                raise _err(400, "invalid_workflow_input", f"'{f.key}' must be bool", param=f.key)
            elif f.type in ("asset_image", "asset_audio", "asset_video"):
                if not isinstance(v, str):
                    raise _err(400, "invalid_workflow_input", f"'{f.key}' not str", param=f.key)
                if (asset := await self._asset_store.get_asset(v)) is None:
                    raise _e404("asset_not_found", f"Asset '{v}' not found", param=f.key)
                await self._assert_asset_accessible(asset, principal)
                if asset.kind != (exp := f.type.split("_", 1)[1]):
                    msg = f"'{f.key}' expects '{exp}', got '{asset.kind}'"
                    raise _err(400, "invalid_workflow_input", msg, param=f.key)
        for node in wf.spec.nodes:
            if (
                node.type == "custom_comfy_api" and node.comfy_workflow_json is not None
                and (in_only := {k: v for k, v in node.param_bindings.items() if "steps." not in v})
            ):
                apply_comfy_param_bindings(node.comfy_workflow_json, in_only, {"inputs": res})
        return res

    async def _resolve_runtimes(
        self,
        wf: s.WorkflowDTO,
        overrides: dict[str, str],
        *,
        allowed_runtime_ids: Collection[str] | None = None,
    ) -> dict[str, s.RuntimeDTO]:
        allowed_set = set(allowed_runtime_ids) if allowed_runtime_ids is not None else None
        if allowed_set is not None:
            for ovr_rid in overrides.values():
                if ovr_rid and ovr_rid not in allowed_set:
                    raise _err(
                        403,
                        "api_key_scope_denied",
                        f"API key is not permitted to access runtime '{ovr_rid}'",
                        error_type="permission_error",
                    )
        res: dict[str, s.RuntimeDTO] = {}
        miss_m, miss_c, miss_l, miss_t = [], False, False, False
        denied_by_scope = False
        for n in wf.spec.nodes:
            ovr = overrides.get(n.id) or n.runtime_id
            needs_gpu = n.type in (
                "generate_text", "generate_audio", "generate_image",
                "generate_video", "custom_comfy_api",
            )
            if needs_gpu and allowed_set is not None:
                if not allowed_set:
                    raise _err(
                        403,
                        "api_key_scope_denied",
                        "API key is not permitted to access any runtime",
                        error_type="permission_error",
                    )
                if ovr and ovr not in allowed_set:
                    raise _err(
                        403,
                        "api_key_scope_denied",
                        f"API key is not permitted to access runtime '{ovr}'",
                        error_type="permission_error",
                    )
            if n.type == "generate_text":
                if _is_auto_llm_model(n.model_id):
                    pair = await resolve_ready_llm_runtime_for_app(
                        self._app, None, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if pair is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_llm_runtime_for_app(
                                self._app, None, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        miss_l = True
                    else:
                        res[n.id] = pair[0]
                else:
                    assert n.model_id is not None
                    rt = await resolve_ready_runtime_for_app(
                        self._app, n.model_id, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if rt is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_runtime_for_app(
                                self._app, n.model_id, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        if n.model_id not in miss_m:
                            miss_m.append(n.model_id)
                    else:
                        res[n.id] = rt
            elif n.type == "generate_audio":
                if _is_auto_tts_model(n.model_id):
                    pair = await resolve_ready_tts_runtime_for_app(
                        self._app, None, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if pair is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_tts_runtime_for_app(
                                self._app, None, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        miss_t = True
                    else:
                        res[n.id] = pair[0]
                else:
                    assert n.model_id is not None
                    rt = await resolve_ready_runtime_for_app(
                        self._app, n.model_id, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if rt is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_runtime_for_app(
                                self._app, n.model_id, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        if n.model_id not in miss_m:
                            miss_m.append(n.model_id)
                    else:
                        res[n.id] = rt
            elif n.type in ("generate_image", "generate_video"):
                if not n.model_id:
                    raise _err(400, "invalid_workflow_spec", f"Node '{n.id}' requires model_id")
                rt = await resolve_ready_runtime_for_app(
                    self._app, n.model_id, runtime_id=ovr, allowed_runtime_ids=allowed_set
                )
                if rt is None:
                    if (
                        allowed_set is not None
                        and await resolve_ready_runtime_for_app(
                            self._app, n.model_id, runtime_id=ovr
                        )
                        is not None
                    ):
                        denied_by_scope = True
                    if n.model_id not in miss_m:
                        miss_m.append(n.model_id)
                else:
                    res[n.id] = rt
            elif n.type == "custom_comfy_api":
                if n.model_id:
                    rt = await resolve_ready_runtime_for_app(
                        self._app, n.model_id, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if rt is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_runtime_for_app(
                                self._app, n.model_id, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        if n.model_id not in miss_m:
                            miss_m.append(n.model_id)
                    else:
                        res[n.id] = rt
                else:
                    rt = await resolve_ready_comfy_runtime_for_app(
                        self._app, runtime_id=ovr, allowed_runtime_ids=allowed_set
                    )
                    if rt is None:
                        if (
                            allowed_set is not None
                            and await resolve_ready_comfy_runtime_for_app(
                                self._app, runtime_id=ovr
                            )
                            is not None
                        ):
                            denied_by_scope = True
                        miss_c = True
                    else:
                        res[n.id] = rt
            if (
                n.type == "av_mux"
                or (
                    n.type == "generate_audio"
                    and str(n.params.get("mode") or "").lower() == "script"
                )
            ) and not self._media_processor.is_available():
                msg = "服务端未安装 ffmpeg，无法执行音画合成或多轨音频拼接"
                raise _err(503, "ffmpeg_unavailable", msg, error_type="service_unavailable_error")
        if denied_by_scope:
            raise _err(
                403,
                "api_key_scope_denied",
                "API key is not permitted to access the ready GPU runtime(s) required by this workflow",  # noqa: E501
                error_type="permission_error",
            )
        if miss_m or miss_c or miss_l or miss_t:
            parts = [
                *miss_m,
                *(["comfyui_runtime"] if miss_c else []),
                *(["llm_runtime"] if miss_l else []),
                *(["tts_runtime"] if miss_t else []),
            ]
            msg = f"工作流所需 GPU 运行时未就绪，缺少: {', '.join(parts)}。请先启动实例。"
            raise _err(
                503, "workflow_runtime_offline", msg, error_type="service_unavailable_error",
                details={
                    "missing_models": miss_m,
                    "needs_comfy_runtime": miss_c,
                    "needs_llm_runtime": miss_l,
                    "needs_tts_runtime": miss_t,
                },
            )
        return res

    async def start_run(
        self, workflow_id: str, req: s.WorkflowRunRequest, principal: AuthPrincipal,
        *, public_api: bool = False,
    ) -> s.WorkflowRunDTO:
        if principal.role == "viewer":
            raise _err(
                403,
                "permission_denied",
                "Viewer role cannot run workflows",
                error_type="permission_error",
            )
        if public_api:
            assert_workflow_allowed(principal, workflow_id)
        wf = await self._store.get_workflow(workflow_id)
        if wf is None or (public_api and (not wf.is_published or wf.is_hidden)):
            raise _e404("workflow_not_found", "Workflow not found")
        if len(self._active_tasks) >= (max_r := self._settings.max_concurrent_workflow_runs):
            msg = f"Max runs ({max_r})"
            raise _err(429, "too_many_workflow_runs", msg, error_type="rate_limit_error")
        rin = await self._validate_inputs(wf, req.inputs, principal)
        allowed_rids = effective_allowed_runtime_ids(principal)
        rrt = await self._resolve_runtimes(
            wf, req.runtime_overrides, allowed_runtime_ids=allowed_rids
        )
        save_outputs = bool(req.save_outputs_to_assets) and bool(
            getattr(wf.spec, "save_outputs_to_assets", True)
        )
        steps = [
            s.WorkflowStepRunDTO(
                node_id=n.id, node_type=n.type, label=n.label, status="pending",
                model_id=n.model_id, runtime_id=rrt[n.id].id if n.id in rrt else None,
            )
            for n in _topo_order(wf.spec)
        ]
        rid, ts = f"wfr_{uuid.uuid4().hex[:16]}", self._now()
        async with self._db.write_transaction() as conn:
            await conn.execute(
                "INSERT INTO workflow_runs (id,workflow_id,workflow_name,workflow_version,"
                "triggered_by_kind,triggered_by_subject,owner_user_id,api_key_id,status,"
                "progress,inputs_json,spec_snapshot_json,steps_json,output_asset_ids_json,"
                "created_at) VALUES (?,?,?,?,?,?,?,?,'queued',0.0,?,?,?,'[]',?)",
                (
                    rid, wf.id, wf.name, wf.version, principal.kind, principal.subject,
                    principal.user_id, principal.api_key_id, _to_json(rin),
                    _to_json(wf.spec.model_dump(mode="json")),
                    _to_json([st.model_dump(mode="json") for st in steps]), ts,
                ),
            )
        ce = asyncio.Event()
        self._cancel_events[rid], self._active_prompts[rid] = ce, []
        self._run_locks[rid] = asyncio.Lock()
        pinned_overrides = {
            n.id: ovr
            for n in wf.spec.nodes
            if (ovr := req.runtime_overrides.get(n.id) or n.runtime_id)
        }
        self._active_tasks[rid] = asyncio.create_task(
            self._execute_run(
                rid, wf, rin, rrt, pinned_overrides, principal, steps, ce,
                save_outputs=save_outputs,
            ),
            name=f"workflow-run-{rid}",
        )
        pfx = "/v1/workflows/runs" if public_api else "/api/admin/workflows/runs"
        await self._event_bus.publish(
            "workflow_run.started",
            {
                "run_id": rid, "workflow_id": wf.id, "workflow_name": wf.name,
                "status": "queued", "actor": principal.subject,
            },
        )
        return s.WorkflowRunDTO(
            id=rid, workflow_id=wf.id, workflow_name=wf.name, workflow_version=wf.version,
            triggered_by_kind=principal.kind, triggered_by_subject=principal.subject,
            status="queued", progress=0.0, inputs=rin, steps=steps,
            output_asset_ids=[], output_assets=[], poll_url=f"{pfx}/{rid}", created_at=ts,
        )

    @asynccontextmanager
    async def _heartbeat(self, rt: s.RuntimeDTO) -> AsyncIterator[None]:
        hb_s = float(self._settings.workflow_heartbeat_sec)
        iv = min(hb_s, max(0.05, float(rt.idle_timeout_sec) / 3.0))
        stop_ev = asyncio.Event()
        await touch_runtime_activity_for_app(self._app, rt.id)

        async def _beat() -> None:
            while not stop_ev.is_set():
                try:
                    await asyncio.wait_for(stop_ev.wait(), timeout=iv)
                    break
                except TimeoutError:
                    with contextlib.suppress(Exception):
                        await touch_runtime_activity_for_app(self._app, rt.id)

        hb = asyncio.create_task(_beat(), name=f"wf-hb-{rt.id}")
        try:
            yield
        finally:
            stop_ev.set()
            hb.cancel()
            with contextlib.suppress(BaseException):
                await hb

    async def _cancel_comfy(self, run_id: str) -> None:
        prompts = list(self._active_prompts.get(run_id, []))
        if not prompts or self._settings.driver_mode == "mock":
            return
        for port, pid in prompts:
            base = f"http://127.0.0.1:{port}"
            async with httpx.AsyncClient(
                base_url=base, transport=self._comfy_transport, timeout=5.0
            ) as client:
                with contextlib.suppress(httpx.HTTPError):
                    await client.post(f"{base}/queue", json={"delete": [pid]})
                with contextlib.suppress(httpx.HTTPError):
                    await client.post(f"{base}/interrupt")

    async def _persist_steps(
        self, run_id: str, steps_by_id: dict[str, s.WorkflowStepRunDTO], step_order: list[str],
        *, changed: s.WorkflowStepRunDTO | None = None,
    ) -> bool:
        lock = self._run_locks.get(run_id)
        if lock is None:
            return False
        async with lock:
            if run_id not in self._run_locks:
                return False
            ordered = [steps_by_id[nid] for nid in step_order]
            done_cnt = sum(1 for st in ordered if st.status == "succeeded")
            pct = round((done_cnt / max(1, len(ordered))) * 100.0, 1)
            sj = _to_json([st.model_dump(mode="json") for st in ordered])
            async with self._db.write_transaction() as conn:
                cur = await conn.execute(
                    "UPDATE workflow_runs SET steps_json=?, progress=? "
                    "WHERE id=? AND status IN ('queued', 'running')",
                    (sj, pct, run_id),
                )
                updated = cur.rowcount > 0
                await cur.close()
        if updated and changed is not None:
            await self._event_bus.publish(
                "workflow_run.step_updated",
                {"run_id": run_id, "progress": pct, "step": changed.model_dump(mode="json")},
                runtime_id=changed.runtime_id,
            )
        return updated

    async def _execute_run(
        self, run_id: str, wf: s.WorkflowDTO, rin: dict[str, Any],
        rrt: dict[str, s.RuntimeDTO], pinned_overrides: dict[str, str],
        principal: AuthPrincipal, initial_steps: list[s.WorkflowStepRunDTO],
        cancel_event: asyncio.Event, *, save_outputs: bool = True,
    ) -> None:
        tmp_dir = self._settings.data_dir / ".tmp" / f"wf_{run_id}"
        self._run_locks.setdefault(run_id, asyncio.Lock())
        order = [st.node_id for st in initial_steps]
        s_map = {st.node_id: st.model_copy(deep=True) for st in initial_steps}
        n_map = {n.id: n for n in wf.spec.nodes}
        e_in: dict[str, list[s.WorkflowEdgeDTO]] = {n.id: [] for n in wf.spec.nodes}
        for e in wf.spec.edges:
            e_in[e.target].append(e)
        sctx: dict[str, dict[str, Any]] = {}
        gen_ids: list[str] = []
        out_ids: list[str] = []
        in_flight: dict[asyncio.Task[Any], str] = {}

        async def _cancel_and_drain_in_flight() -> None:
            if not in_flight:
                return
            cancel_event.set()
            for t in list(in_flight):
                t.cancel()
            with contextlib.suppress(Exception):
                await asyncio.shield(self._cancel_comfy(run_id))
            pending = list(in_flight.keys())
            while any(not t.done() for t in pending):
                try:
                    await asyncio.gather(*pending, return_exceptions=True)
                except asyncio.CancelledError:
                    for t in pending:
                        if not t.done():
                            t.cancel()
            in_flight.clear()

        try:
            if cancel_event.is_set():
                await self._fin(run_id, s_map, order, "canceled", "canceled", "Run canceled")
                return
            async with self._db.write_transaction() as conn:
                cur = await conn.execute(
                    "UPDATE workflow_runs SET status='running', started_at=COALESCE(started_at, ?) "
                    "WHERE id=? AND status='queued'",
                    (self._now(), run_id),
                )
                started = cur.rowcount > 0
                await cur.close()
            if not started:
                return
            sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
            for n in wf.spec.nodes:
                sorter.add(n.id)
            for e in wf.spec.edges:
                sorter.add(e.target, e.source)
            sorter.prepare()

            first_err: BaseException | None = None
            while sorter.is_active() or in_flight:
                if cancel_event.is_set():
                    await _cancel_and_drain_in_flight()
                    raise asyncio.CancelledError("Workflow run canceled")
                if first_err is None:
                    for nid in sorter.get_ready():
                        t = asyncio.create_task(
                            self._exec_node(
                                run_id, wf, n_map[nid], e_in[nid], rin, rrt.get(nid),
                                pinned_overrides.get(nid), principal,
                                s_map, order, sctx, gen_ids, out_ids, tmp_dir, cancel_event,
                                save_outputs=save_outputs,
                            ),
                            name=f"wf-{run_id}-{nid}",
                        )
                        in_flight[t] = nid
                if not in_flight:
                    break
                done, _ = await asyncio.wait(in_flight.keys(), return_when=asyncio.FIRST_COMPLETED)
                for ft in done:
                    nid = in_flight.pop(ft)
                    try:
                        ft.result()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
                            cancel_event.set()
                            with contextlib.suppress(Exception):
                                await self._cancel_comfy(run_id)
                        for ot in list(in_flight):
                            ot.cancel()
                    else:
                        sorter.done(nid)
                if first_err is not None and not in_flight:
                    raise first_err

            if cancel_event.is_set():
                await _cancel_and_drain_in_flight()
                await self._fin(run_id, s_map, order, "canceled", "canceled", "Run canceled")
                return
            finals = [] if not save_outputs else list(dict.fromkeys(out_ids or gen_ids))
            sj = _to_json([s_map[nid].model_dump(mode="json") for nid in order])
            async with self._db.write_transaction() as conn:
                cur = await conn.execute(
                    "UPDATE workflow_runs SET status='succeeded',progress=100.0,steps_json=?,"
                    "output_asset_ids_json=?,finished_at=?,error_code=NULL,error_message=NULL "
                    "WHERE id=? AND status IN ('queued','running')",
                    (sj, _to_json(finals), self._now(), run_id),
                )
                done_ok = cur.rowcount > 0
                await cur.close()
            if done_ok:
                pl = {
                    "run_id": run_id, "workflow_id": wf.id,
                    "status": "succeeded", "output_asset_ids": finals,
                }
                await self._event_bus.publish("workflow_run.completed", pl)
        except asyncio.CancelledError:
            await _cancel_and_drain_in_flight()
            await self._fin(run_id, s_map, order, "canceled", "canceled", "Workflow run canceled")
            if self._stopped:
                raise
        except AppError as exc:
            await _cancel_and_drain_in_flight()
            await self._fin(run_id, s_map, order, "failed", exc.code, redact_secrets(exc.message))
        except Exception as exc:
            await _cancel_and_drain_in_flight()
            logger.exception("Workflow run %s failed unexpectedly", run_id)
            msg = redact_secrets(str(exc)) or "Workflow execution failed"
            await self._fin(run_id, s_map, order, "failed", "workflow_execution_failed", msg)
        finally:
            for t in list(in_flight):
                t.cancel()
            if in_flight:
                await _cancel_and_drain_in_flight()
            self._active_tasks.pop(run_id, None)
            self._cancel_events.pop(run_id, None)
            self._active_prompts.pop(run_id, None)
            self._run_locks.pop(run_id, None)
            if tmp_dir.exists():
                await asyncio.to_thread(shutil.rmtree, tmp_dir, True)

    async def _fin(
        self, run_id: str, s_map: dict[str, s.WorkflowStepRunDTO], order: list[str],
        status: Literal["canceled", "failed"], code: str, message: str,
    ) -> None:
        now = self._now()
        for st in s_map.values():
            if status == "canceled" and st.status in ("pending", "running"):
                st.status, st.finished_at = "canceled", now
            elif status == "failed" and st.status == "pending":
                st.status, st.finished_at = "skipped", now
        sj = _to_json([s_map[nid].model_dump(mode="json") for nid in order])
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                "UPDATE workflow_runs SET status=?,steps_json=?,error_code=?,error_message=?,"
                "finished_at=COALESCE(finished_at,?) WHERE id=? AND status IN ('queued','running')",
                (status, sj, code, message, now, run_id),
            )
            upd = cur.rowcount > 0
            await cur.close()
        if upd:
            pl: dict[str, Any] = {"run_id": run_id, "status": status}
            if status == "failed":
                pl.update({"error_code": code, "error_message": message})
            await self._event_bus.publish(f"workflow_run.{status}", pl)

    async def _exec_node(
        self, run_id: str, wf: s.WorkflowDTO, node: s.WorkflowNodeDTO,
        edges_in: list[s.WorkflowEdgeDTO], rin: dict[str, Any], rt: s.RuntimeDTO | None,
        pinned_runtime_id: str | None, principal: AuthPrincipal,
        s_map: dict[str, s.WorkflowStepRunDTO], order: list[str],
        sctx: dict[str, dict[str, Any]], gen_ids: list[str], out_ids: list[str],
        tmp_dir: Path, ce: asyncio.Event, *, save_outputs: bool = True,
    ) -> None:
        step = s_map[node.id]
        step.status, step.started_at, step.progress = "running", self._now(), 10.0
        await self._persist_steps(run_id, s_map, order, changed=step)
        ectx: dict[str, Any] = {"inputs": rin, "steps": sctx}
        allowed_rids = effective_allowed_runtime_ids(principal)
        try:
            if node.type == "input_text":
                key = str(node.params.get("input_key") or node.id)
                sctx[node.id] = {"text": str(rin.get(key, ""))}
            elif node.type == "input_asset":
                raw = rin.get(str(node.params.get("input_key") or node.id))
                if isinstance(raw, str) and raw.strip():
                    adto, ap = await self._asset_store.resolve_asset_file(raw.strip())
                    await self._assert_asset_accessible(adto, principal)
                    step.asset_id, step.asset_kind = adto.id, adto.kind
                    step.asset_url = build_asset_content_url(adto.id)
                    sctx[node.id] = {
                        "asset_id": adto.id, "asset_kind": adto.kind, "asset_url": step.asset_url,
                        "path": str(ap), "filename": adto.filename, "mime_type": adto.mime_type,
                    }
                else:
                    sctx[node.id] = {}
            elif node.type == "prompt_transform":
                rp = _rval(node.params.get("prompt") or node.params.get("text"), ectx)
                in_t = str(rp) if rp is not None else self._up_text(edges_in, sctx)
                txt, meta = _transform_prompt(in_t, str(node.params.get("mode", "passthru")))
                sctx[node.id] = {"text": txt, **meta}
            elif node.type == "generate_text":
                if _is_auto_llm_model(node.model_id):
                    async with reserve_ready_llm_runtime_for_app(
                        self._app,
                        model_id=None,
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    ) as pair:
                        if pair is None:
                            raise _err(
                                503, "workflow_runtime_offline",
                                "工作流 LLM 运行时未就绪或已离线",
                                error_type="service_unavailable_error",
                            )
                        eff_rt, eff_mid = pair
                        if step.runtime_id != eff_rt.id or step.model_id != eff_mid:
                            step.runtime_id, step.model_id = eff_rt.id, eff_mid
                            await self._persist_steps(run_id, s_map, order, changed=step)
                        text = await self._run_text(
                            run_id, node, edges_in, ectx, sctx, eff_rt, eff_mid, principal, ce
                        )
                        sctx[node.id] = {
                            "text": text, "output": text,
                            "model_id": eff_mid, "runtime_id": eff_rt.id,
                        }
                else:
                    assert node.model_id is not None
                    async with reserve_ready_runtime_for_app(
                        self._app,
                        node.model_id,
                        engine="llm",
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    ) as llm_rt:
                        chosen_llm = llm_rt
                        if chosen_llm is None:
                            raise _err(
                                503, "workflow_runtime_offline",
                                f"模型 '{node.model_id}' 运行时未就绪或已离线",
                                error_type="service_unavailable_error",
                            )
                        if step.runtime_id != chosen_llm.id:
                            step.runtime_id = chosen_llm.id
                            await self._persist_steps(run_id, s_map, order, changed=step)
                        text = await self._run_text(
                            run_id, node, edges_in, ectx, sctx, chosen_llm, node.model_id,
                            principal, ce,
                        )
                        sctx[node.id] = {
                            "text": text, "output": text,
                            "model_id": node.model_id, "runtime_id": chosen_llm.id,
                        }
            elif node.type == "generate_audio":
                if _is_auto_tts_model(node.model_id):
                    async with reserve_ready_tts_runtime_for_app(
                        self._app,
                        model_id=None,
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    ) as pair:
                        if pair is None:
                            raise _err(
                                503, "workflow_runtime_offline",
                                "工作流 TTS 运行时未就绪或已离线",
                                error_type="service_unavailable_error",
                            )
                        eff_rt, eff_mid = pair
                        if step.runtime_id != eff_rt.id or step.model_id != eff_mid:
                            step.runtime_id, step.model_id = eff_rt.id, eff_mid
                            await self._persist_steps(run_id, s_map, order, changed=step)
                        step_asset = await self._run_audio(
                            run_id, wf, node, edges_in, ectx, sctx, eff_rt, eff_mid,
                            principal, tmp_dir, ce,
                            step=step, gen_ids=gen_ids, save_outputs=save_outputs,
                        )
                        if step_asset is not None:
                            self._attach_asset(step, sctx, gen_ids, step_asset)
                else:
                    assert node.model_id is not None
                    async with reserve_ready_runtime_for_app(
                        self._app,
                        node.model_id,
                        engine="tts",
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    ) as tts_rt:
                        chosen_tts = tts_rt
                        if chosen_tts is None:
                            raise _err(
                                503, "workflow_runtime_offline",
                                f"模型 '{node.model_id}' 运行时未就绪或已离线",
                                error_type="service_unavailable_error",
                            )
                        if step.runtime_id != chosen_tts.id:
                            step.runtime_id = chosen_tts.id
                            await self._persist_steps(run_id, s_map, order, changed=step)
                        step_asset = await self._run_audio(
                            run_id, wf, node, edges_in, ectx, sctx, chosen_tts, node.model_id,
                            principal, tmp_dir, ce,
                            step=step, gen_ids=gen_ids, save_outputs=save_outputs,
                        )
                        if step_asset is not None:
                            self._attach_asset(step, sctx, gen_ids, step_asset)
            elif node.type in ("generate_image", "generate_video"):
                assert node.model_id is not None
                async with reserve_ready_runtime_for_app(
                    self._app,
                    node.model_id,
                    engine="comfy",
                    runtime_id=pinned_runtime_id,
                    allowed_runtime_ids=allowed_rids,
                ) as media_rt:
                    chosen_rt = media_rt
                    if chosen_rt is None:
                        raise _err(
                            503, "workflow_runtime_offline",
                            f"模型 '{node.model_id}' 运行时未就绪或已离线",
                            error_type="service_unavailable_error",
                        )
                    if step.runtime_id != chosen_rt.id:
                        step.runtime_id = chosen_rt.id
                        await self._persist_steps(run_id, s_map, order, changed=step)
                    step_asset = await self._run_media(
                        run_id, wf, node, edges_in, ectx, sctx, chosen_rt, principal, ce,
                        tmp_dir=tmp_dir, step=step, gen_ids=gen_ids, save_outputs=save_outputs,
                    )
                    if step_asset is not None:
                        self._attach_asset(step, sctx, gen_ids, step_asset)
            elif node.type == "custom_comfy_api":
                if node.model_id:
                    cm = reserve_ready_runtime_for_app(
                        self._app,
                        node.model_id,
                        engine="comfy",
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    )
                else:
                    cm = reserve_ready_comfy_runtime_for_app(
                        self._app,
                        runtime_id=pinned_runtime_id,
                        allowed_runtime_ids=allowed_rids,
                    )
                async with cm as comfy_rt:
                    chosen_rt = comfy_rt
                    if chosen_rt is None:
                        raise _err(
                            503, "workflow_runtime_offline",
                            "工作流 ComfyUI 运行时未就绪或已离线",
                            error_type="service_unavailable_error",
                        )
                    if step.runtime_id != chosen_rt.id:
                        step.runtime_id = chosen_rt.id
                        await self._persist_steps(run_id, s_map, order, changed=step)
                    step_asset = await self._run_comfy(
                        run_id, wf, node, edges_in, rin, sctx, chosen_rt, principal, ce,
                        tmp_dir=tmp_dir, step=step, gen_ids=gen_ids, save_outputs=save_outputs,
                    )
                    if step_asset is not None:
                        self._attach_asset(step, sctx, gen_ids, step_asset)
            elif node.type == "av_mux":
                step_asset = await self._run_mux(
                    run_id, wf, node, edges_in, ectx, sctx, principal, tmp_dir, ce,
                    step=step, gen_ids=gen_ids, save_outputs=save_outputs,
                )
                if step_asset is not None:
                    self._attach_asset(step, sctx, gen_ids, step_asset)
            elif node.type in ("compare", "output"):
                cids = (
                    []
                    if not save_outputs
                    else self._up_ids(edges_in, sctx, prefer_compare=(node.type == "output"))
                )
                if node.type == "compare":
                    step.compare_asset_ids = cids
                    sctx[node.id] = {"compare_asset_ids": cids, "asset_ids": cids}
                else:
                    out_ids.extend(cids)
                    sctx[node.id] = {"asset_ids": cids}
                if cids:
                    step.asset_id, step.asset_url = cids[-1], build_asset_content_url(cids[-1])
            step.status, step.progress, step.finished_at = "succeeded", 100.0, self._now()
            await self._persist_steps(run_id, s_map, order, changed=step)
        except asyncio.CancelledError:
            step.status, step.finished_at = "canceled", self._now()
            await self._persist_steps(run_id, s_map, order, changed=step)
            raise
        except Exception as exc:
            step.status, step.finished_at = "failed", self._now()
            step.error_code = exc.code if isinstance(exc, AppError) else "step_execution_failed"
            raw_msg = exc.message if isinstance(exc, AppError) else str(exc)
            step.error_message = redact_secrets(raw_msg) or "Step failed"
            await self._persist_steps(run_id, s_map, order, changed=step)
            raise

    @staticmethod
    def _up_ids(
        edges_in: list[s.WorkflowEdgeDTO], sctx: dict[str, dict[str, Any]], *, prefer_compare: bool
    ) -> list[str]:
        res: list[str] = []
        for e in edges_in:
            up = sctx.get(e.source, {})
            if prefer_compare:
                ulist = up.get("compare_asset_ids") or up.get("asset_ids")
            else:
                ulist = up.get("compare_asset_ids")
            aid = up.get("asset_id")
            if not prefer_compare and isinstance(aid, str) and aid and aid not in res:
                res.append(aid)
            if isinstance(ulist, list):
                for x in ulist:
                    if isinstance(x, str) and x and x not in res:
                        res.append(x)
            if prefer_compare and isinstance(aid, str) and aid and aid not in res:
                res.append(aid)
        return res

    @staticmethod
    def _attach_asset(
        step: s.WorkflowStepRunDTO, sctx: dict[str, dict[str, Any]],
        gen_ids: list[str], adto: s.StudioAssetDTO,
    ) -> None:
        if adto.id in gen_ids and step.asset_id == adto.id:
            return
        step.asset_id, step.asset_kind, step.asset_url = adto.id, adto.kind, adto.content_url
        gen_ids.append(adto.id)
        sctx[step.node_id] = {
            "asset_id": adto.id, "asset_kind": adto.kind, "asset_url": adto.content_url,
            "filename": adto.filename, "mime_type": adto.mime_type,
        }

    async def _rollback_orphan_asset_if_canceled(
        self, run_id: str, adto: s.StudioAssetDTO, principal: AuthPrincipal, ce: asyncio.Event
    ) -> None:
        is_canceled = ce.is_set() or run_id not in self._run_locks
        if not is_canceled:
            async with self._db.connection() as conn:
                cur = await conn.execute(
                    "SELECT status FROM workflow_runs WHERE id = ? LIMIT 1", (run_id,)
                )
                row = await cur.fetchone()
                await cur.close()
            if row is None or str(row["status"]) not in ("queued", "running"):
                is_canceled = True
        if is_canceled:
            with contextlib.suppress(Exception):
                await self._asset_store.delete_asset(adto.id, principal, force=True)
            raise asyncio.CancelledError("Workflow step canceled during asset commit")

    async def _finalize_step_bytes(
        self,
        *,
        run_id: str,
        node: s.WorkflowNodeDTO,
        wf: s.WorkflowDTO,
        data: bytes,
        principal: AuthPrincipal,
        tmp_dir: Path,
        ce: asyncio.Event,
        save_outputs: bool,
        step: s.WorkflowStepRunDTO | None,
        sctx: dict[str, dict[str, Any]],
        gen_ids: list[str] | None,
        tags: list[str],
        metadata: dict[str, Any],
        category: str = "uncategorized",
        duration_sec: float | None = None,
    ) -> s.StudioAssetDTO | None:
        if ce.is_set() or run_id not in self._run_locks:
            raise asyncio.CancelledError("Workflow step canceled before asset write")
        if not save_outputs:
            kind, mime_type, ext = sniff_studio_media(data[:SNIFF_HEADER_BYTES])
            await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
            ephem_path = tmp_dir / f"ephem_{node.id}_{uuid.uuid4().hex[:8]}{ext}"
            await asyncio.to_thread(ephem_path.write_bytes, data)
            if ce.is_set() or run_id not in self._run_locks:
                raise asyncio.CancelledError("Workflow step canceled after ephemeral stage")
            if step is not None:
                step.asset_kind = kind
            sctx[node.id] = {
                "ephemeral_path": str(ephem_path),
                "asset_kind": kind,
                "filename": ephem_path.name,
                "mime_type": mime_type,
            }
            return None
        adto = await self._asset_store.save_bytes(
            data,
            owner_user_id=principal.user_id,
            owner_username=principal.subject,
            title=f"{wf.name} · {node.label}",
            category=category,
            tags=tags,
            source="workflow_output",
            metadata=metadata,
            workflow_id=wf.id,
            workflow_run_id=run_id,
            step_id=node.id,
            duration_sec=duration_sec,
        )
        await self._rollback_orphan_asset_if_canceled(run_id, adto, principal, ce)
        if step is not None and gen_ids is not None:
            self._attach_asset(step, sctx, gen_ids, adto)
        return adto

    async def _finalize_step_file(
        self,
        *,
        run_id: str,
        node: s.WorkflowNodeDTO,
        wf: s.WorkflowDTO,
        src_path: Path,
        principal: AuthPrincipal,
        ce: asyncio.Event,
        save_outputs: bool,
        step: s.WorkflowStepRunDTO | None,
        sctx: dict[str, dict[str, Any]],
        gen_ids: list[str] | None,
        tags: list[str],
        metadata: dict[str, Any],
        category: str = "uncategorized",
    ) -> s.StudioAssetDTO | None:
        if ce.is_set() or run_id not in self._run_locks:
            raise asyncio.CancelledError("Workflow step canceled before asset write")
        if not save_outputs:
            _sz, _sha, hdr = await asyncio.to_thread(scan_file_streaming, src_path)
            kind, mime_type, _ext = sniff_studio_media(hdr)
            if step is not None:
                step.asset_kind = kind
            sctx[node.id] = {
                "ephemeral_path": str(src_path),
                "asset_kind": kind,
                "filename": src_path.name,
                "mime_type": mime_type,
            }
            return None
        adto = await self._asset_store.save_file_move(
            src_path,
            owner_user_id=principal.user_id,
            owner_username=principal.subject,
            title=f"{wf.name} · {node.label}",
            category=category,
            tags=tags,
            source="workflow_output",
            metadata=metadata,
            workflow_id=wf.id,
            workflow_run_id=run_id,
            step_id=node.id,
        )
        await self._rollback_orphan_asset_if_canceled(run_id, adto, principal, ce)
        if step is not None and gen_ids is not None:
            self._attach_asset(step, sctx, gen_ids, adto)
        return adto

    def _up_text(
        self, edges_in: list[s.WorkflowEdgeDTO], sctx: dict[str, dict[str, Any]],
        handles: tuple[str, ...] = ("prompt", "text"),
    ) -> str:
        for h in handles:
            for e in edges_in:
                txt = sctx.get(e.source, {}).get("text")
                if e.target_handle == h and isinstance(txt, str) and txt:
                    return txt
        for e in edges_in:
            txt = sctx.get(e.source, {}).get("text")
            if isinstance(txt, str) and txt:
                return txt
        return ""

    def _up_asset_id(
        self, edges_in: list[s.WorkflowEdgeDTO], sctx: dict[str, dict[str, Any]],
        *, handle: str | None = None, kind: s.AssetKind | None = None,
    ) -> str | None:
        if handle is not None:
            for e in edges_in:
                aid = sctx.get(e.source, {}).get("asset_id")
                if e.target_handle == handle and isinstance(aid, str) and aid:
                    return aid
        for e in edges_in:
            up = sctx.get(e.source, {})
            aid = up.get("asset_id")
            if isinstance(aid, str) and aid and (kind is None or up.get("asset_kind") == kind):
                return aid
        return None

    async def _resolve_upstream_media(
        self,
        edges_in: list[s.WorkflowEdgeDTO],
        sctx: dict[str, dict[str, Any]],
        *,
        handle: str | None = None,
        kind: s.AssetKind | None = None,
        principal: AuthPrincipal,
    ) -> tuple[Path, str, str, str | None] | None:
        async def _extract(up: dict[str, Any]) -> tuple[Path, str, str, str | None] | None:
            aid = up.get("asset_id")
            if isinstance(aid, str) and aid:
                dto, path = await self._asset_store.resolve_asset_file(aid)
                await self._assert_asset_accessible(dto, principal)
                return path, dto.filename, dto.mime_type, dto.id
            ephem = up.get("ephemeral_path")
            if isinstance(ephem, str) and ephem:
                ep = Path(ephem)
                return (
                    ep,
                    str(up.get("filename") or ep.name),
                    str(up.get("mime_type") or "application/octet-stream"),
                    None,
                )
            return None

        if handle is not None:
            for e in edges_in:
                if e.target_handle == handle:
                    res = await _extract(sctx.get(e.source, {}))
                    if res is not None:
                        return res
        for e in edges_in:
            up = sctx.get(e.source, {})
            if kind is None or up.get("asset_kind") == kind:
                res = await _extract(up)
                if res is not None:
                    return res
        return None

    async def _load_tuple(
        self, asset_id: str, *, principal: AuthPrincipal | None = None
    ) -> tuple[bytes, str, str]:
        dto, path = await self._asset_store.resolve_asset_file(asset_id)
        if principal is not None:
            await self._assert_asset_accessible(dto, principal)
        return await asyncio.to_thread(path.read_bytes), dto.filename, dto.mime_type

    async def _run_text(
        self, run_id: str, node: s.WorkflowNodeDTO, edges_in: list[s.WorkflowEdgeDTO],
        ectx: dict[str, Any], sctx: dict[str, dict[str, Any]], rt: s.RuntimeDTO,
        model_id: str, principal: AuthPrincipal, ce: asyncio.Event,
    ) -> str:
        raw_p = _rval(node.params.get("prompt") or node.params.get("text"), ectx)
        prompt = str(raw_p) if raw_p else self._up_text(edges_in, sctx)
        raw_pre = _rval(node.params.get("pre_prompt"), ectx)
        if isinstance(raw_pre, str) and raw_pre.strip():
            prompt = f"{raw_pre.strip()}\n{prompt}" if prompt.strip() else raw_pre.strip()
        raw_sys = _rval(node.params.get("system_prompt"), ectx)
        sys_prompt = str(raw_sys) if raw_sys is not None else ""
        messages: list[dict[str, Any]] = []
        if sys_prompt.strip():
            messages.append({"role": "system", "content": sys_prompt})
        up_img = await self._resolve_upstream_media(
            edges_in, sctx, handle="image", kind="image", principal=principal
        )
        if up_img is not None:
            img_path, _fn, img_mime, _aid = up_img
            img_bytes = await asyncio.to_thread(img_path.read_bytes)
            b64 = base64.b64encode(img_bytes).decode("ascii")
            user_content: str | list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": f"data:{img_mime};base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            user_content = prompt
        messages.append({"role": "user", "content": user_content})
        payload: dict[str, Any] = {"messages": messages}
        for key in ("temperature", "max_tokens", "top_p", "seed"):
            if key in node.params and (val := _rval(node.params[key], ectx)) is not None:
                payload[key] = val
        extra_deps = cast(dict[str, Any], getattr(self._app.state, "extra_deps", {}) or {})
        eff_llm_transport = self._llm_transport or cast(
            httpx.AsyncBaseTransport | None, extra_deps.get("llm_transport")
        )
        async with self._sem(f"llm:{rt.id}"), self._heartbeat(rt):
            if self._step_hook is not None:
                await self._step_hook(run_id, node, rt)
            if ce.is_set():
                raise asyncio.CancelledError("Workflow generate_text step canceled")
            resp = await dispatch_chat_completion(
                driver_mode=self._settings.driver_mode,
                model_id=model_id,
                runtime=rt,
                payload=payload,
                llm_transport=eff_llm_transport,
                cancel_event=ce,
            )
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            msg = "LLM response missing choices"
            raise _err(502, "upstream_llm_error", msg, error_type="server_error")
        first = choices[0]
        choice_msg = first.get("message") if isinstance(first, dict) else None
        content = choice_msg.get("content") if isinstance(choice_msg, dict) else None
        if content is None:
            return ""
        text_out = content if isinstance(content, str) else str(content)
        strip_raw = node.params.get("strip_reasoning", True)
        if strip_raw is not False and str(strip_raw).strip().lower() not in ("false", "0", "no"):
            open_tag = str(node.params.get("reasoning_tag_open") or "<think>")
            close_tag = str(node.params.get("reasoning_tag_close") or "</think>")
            text_out = _strip_reasoning_text(text_out, open_tag=open_tag, close_tag=close_tag)
        return text_out

    async def _run_audio(
        self, run_id: str, wf: s.WorkflowDTO, node: s.WorkflowNodeDTO,
        edges_in: list[s.WorkflowEdgeDTO], ectx: dict[str, Any],
        sctx: dict[str, dict[str, Any]], rt: s.RuntimeDTO, model_id: str,
        principal: AuthPrincipal, tmp_dir: Path, ce: asyncio.Event,
        *, step: s.WorkflowStepRunDTO | None = None, gen_ids: list[str] | None = None,
        save_outputs: bool = True,
    ) -> s.StudioAssetDTO | None:
        raw_p = _rval(node.params.get("text") or node.params.get("prompt"), ectx)
        prompt = str(raw_p) if raw_p else self._up_text(edges_in, sctx)

        def _pick(keys: tuple[str, ...]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k in keys:
                if k in node.params and (v := _rval(node.params[k], ectx)) not in (None, ""):
                    out[k] = v
            return out

        mode = str(_rval(node.params.get("mode"), ectx) or "speech").strip().lower()
        voice = str(_rval(node.params.get("voice"), ectx) or "default").strip() or "default"
        raw_fmt = str(_rval(node.params.get("response_format"), ectx) or "wav").lower()
        fmt = "mp3" if raw_fmt == "mp3" else "wav"
        base_params: dict[str, Any] = {
            "voice": voice,
            "response_format": fmt,
            **_pick((
                "language", "speed", "instruct", "emotion", "pinyin_overrides",
                "reference_text", "voice_description", "cfg_value",
                "inference_timesteps", "lora_scale", "pause_ms",
            )),
        }
        if mode == "design":
            base_params["mode"] = "design"

        ref_aud: tuple[bytes, str, str] | None = None
        up_aud = await self._resolve_upstream_media(
            edges_in, sctx, handle="audio", kind="audio", principal=principal
        )
        if up_aud is not None:
            aud_path, aud_fn, aud_mime, _ = up_aud
            ref_aud = (await asyncio.to_thread(aud_path.read_bytes), aud_fn, aud_mime)
        else:
            raw_ref_aid = _rval(node.params.get("reference_asset_id"), ectx)
            if isinstance(raw_ref_aid, str) and raw_ref_aid.strip():
                ref_aud = await self._load_tuple(raw_ref_aid.strip(), principal=principal)

        if mode == "script":
            turns = _parse_dialogue_script(prompt)
            if not turns:
                raise _err(400, "invalid_workflow_input", "多角色剧本配音文本不能为空")
            spk_map = _parse_speaker_map(_rval(node.params.get("speaker_map"), ectx))
            raw_pause = base_params.get("pause_ms")
            pause_ms = int(raw_pause) if raw_pause is not None else 260
            await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
            clip_paths: list[Path] = []
            async with self._sem(f"tts:{rt.id}"), self._heartbeat(rt):
                if self._step_hook is not None:
                    await self._step_hook(run_id, node, rt)
                for idx, (speaker, line_text) in enumerate(turns):
                    if ce.is_set():
                        raise asyncio.CancelledError("Workflow script audio step canceled")
                    mapped_voice = spk_map.get(speaker) or (
                        voice if speaker == "default" else speaker
                    )
                    turn_params = {**base_params, "voice": mapped_voice, "response_format": "wav"}
                    eff_params, turn_ref, _prof = await resolve_voice_profile_for_synthesis(
                        self._app,
                        voice_ref=mapped_voice,
                        params=turn_params,
                        reference_audio=ref_aud,
                        principal=principal,
                    )
                    seg_bytes, _m, _f = await dispatch_inference(
                        driver_mode=self._settings.driver_mode, db=self._db, kind="audio",
                        model_id=model_id, runtime=rt, prompt=line_text, params=eff_params,
                        reference_audio=turn_ref,
                        mock_prompt_override=f"{mapped_voice}:{line_text}",
                        comfy_transport=self._comfy_transport, tts_transport=self._tts_transport,
                        cancel_event=ce, adapter_root=self._settings.voice_adapters_dir,
                    )
                    cpath = tmp_dir / f"turn_{idx:03d}_{uuid.uuid4().hex[:6]}.wav"
                    await asyncio.to_thread(cpath.write_bytes, seg_bytes)
                    clip_paths.append(cpath)
            stitched = await self._media_processor.concat_audio(
                clip_paths,
                tmp_dir / f"script_{uuid.uuid4().hex[:8]}.{fmt}",
                pause_ms=pause_ms,
                normalize=True,
                cancel_event=ce,
            )
            return await self._finalize_step_file(
                run_id=run_id,
                node=node,
                wf=wf,
                src_path=stitched,
                principal=principal,
                ce=ce,
                save_outputs=save_outputs,
                step=step,
                sctx=sctx,
                gen_ids=gen_ids,
                category="voice_audio",
                tags=["workflow", wf.category, node.id, "dialogue_script"],
                metadata={"model_id": model_id, "runtime_id": rt.id, "turns": len(turns)},
            )

        eff_params, eff_ref, _profile = await resolve_voice_profile_for_synthesis(
            self._app,
            voice_ref=voice,
            params=base_params,
            reference_audio=ref_aud,
            principal=principal,
        )
        meta: dict[str, Any] = {
            "model_id": model_id, "runtime_id": rt.id, "voice": voice, "mode": mode,
            "language": eff_params.get("language", "auto"),
        }
        async with self._sem(f"tts:{rt.id}"), self._heartbeat(rt):
            if self._step_hook is not None:
                await self._step_hook(run_id, node, rt)
            if ce.is_set():
                raise asyncio.CancelledError("Workflow audio step canceled")
            data, _m, _f = await dispatch_inference(
                driver_mode=self._settings.driver_mode, db=self._db, kind="audio",
                model_id=model_id, runtime=rt, prompt=prompt, params=eff_params,
                reference_audio=eff_ref, comfy_transport=self._comfy_transport,
                tts_transport=self._tts_transport, cancel_event=ce,
                adapter_root=self._settings.voice_adapters_dir,
            )
        return await self._finalize_step_bytes(
            run_id=run_id,
            node=node,
            wf=wf,
            data=data,
            principal=principal,
            tmp_dir=tmp_dir,
            ce=ce,
            save_outputs=save_outputs,
            step=step,
            sctx=sctx,
            gen_ids=gen_ids,
            category="voice_audio",
            tags=["workflow", wf.category, node.id],
            metadata=meta,
        )

    async def _run_media(
        self, run_id: str, wf: s.WorkflowDTO, node: s.WorkflowNodeDTO,
        edges_in: list[s.WorkflowEdgeDTO], ectx: dict[str, Any],
        sctx: dict[str, dict[str, Any]], rt: s.RuntimeDTO,
        principal: AuthPrincipal, ce: asyncio.Event,
        *, tmp_dir: Path | None = None, step: s.WorkflowStepRunDTO | None = None,
        gen_ids: list[str] | None = None, save_outputs: bool = True,
    ) -> s.StudioAssetDTO | None:
        assert node.model_id is not None
        eff_tmp = tmp_dir or (self._settings.data_dir / ".tmp" / f"wf_{run_id}")
        in_img: tuple[bytes, str, str] | None = None
        ref_aud: tuple[bytes, str, str] | None = None
        mock_ovr: str | None = None
        dur_sec: float | None = None
        src = node.params.get("text") if node.type == "generate_audio" else None
        raw_p = _rval(src or node.params.get("prompt"), ectx)
        prompt = str(raw_p) if raw_p else self._up_text(edges_in, sctx)

        def _pick(keys: tuple[str, ...]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k in keys:
                if k in node.params and (v := _rval(node.params[k], ectx)) is not None:
                    out[k] = v
            return out

        if node.type == "generate_image":
            kind: s.JobKind = "image"
            skey = rt.id
            rs = _rval(node.params.get("seed"), ectx)
            seed = (int(rs) if rs is not None else 42) + int(node.params.get("seed_offset", 0))
            sz = str(_rval(node.params.get("size"), ectx) or "1024x1024")
            extra_p = _pick(("steps", "cfg", "denoise", "negative_prompt"))
            params: dict[str, Any] = {"size": sz, "seed": seed, **extra_p}
            up_img = await self._resolve_upstream_media(
                edges_in, sctx, handle="image", kind="image", principal=principal
            )
            if up_img is not None:
                ip, ifn, imime, _ = up_img
                in_img = (await asyncio.to_thread(ip.read_bytes), ifn, imime)
            mock_ovr = f"{prompt}|seed={seed}|node={node.id}"
            meta: dict[str, Any] = {"model_id": node.model_id, "runtime_id": rt.id, "seed": seed}
        elif node.type == "generate_video":
            kind, skey = "video", rt.id
            rd = _rval(node.params.get("duration_sec"), ectx)
            dur = int(rd) if rd is not None else 5
            dur_sec = float(dur)
            extra_v = _pick(("fps", "size", "seed", "steps", "cfg", "negative_prompt"))
            params = {"duration_sec": dur, **extra_v}
            up_kf = await self._resolve_upstream_media(
                edges_in, sctx, handle="image", kind="image", principal=principal
            )
            kf: str | None = None
            if up_kf is not None:
                kp, kfn, kmime, kf = up_kf
                in_img = (await asyncio.to_thread(kp.read_bytes), kfn, kmime)
            mock_ovr = f"{prompt}|kf={kf or (up_kf[1] if up_kf else '')}"
            meta = {"model_id": node.model_id, "runtime_id": rt.id, "keyframe_asset_id": kf}
        else:
            kind, skey = "audio", f"tts:{rt.id}"
            voice = str(_rval(node.params.get("voice"), ectx) or "default")
            fmt = str(_rval(node.params.get("response_format"), ectx) or "wav")
            params = {
                "voice": voice, "response_format": "mp3" if fmt.lower() == "mp3" else "wav",
                **_pick(("speed", "instruct", "emotion", "pinyin_overrides")),
            }
            up_aud = await self._resolve_upstream_media(
                edges_in, sctx, handle="audio", kind="audio", principal=principal
            )
            if up_aud is not None:
                ap, afn, amime, _ = up_aud
                ref_aud = (await asyncio.to_thread(ap.read_bytes), afn, amime)
            meta = {"model_id": node.model_id, "runtime_id": rt.id, "voice": voice}

        async with self._sem(skey), self._heartbeat(rt):
            if self._step_hook is not None:
                await self._step_hook(run_id, node, rt)
            if ce.is_set():
                raise asyncio.CancelledError(f"Workflow {kind} step canceled")
            data, _m, _f = await dispatch_inference(
                driver_mode=self._settings.driver_mode, db=self._db, kind=kind,
                model_id=node.model_id, runtime=rt, prompt=prompt, params=params,
                input_image=in_img, reference_audio=ref_aud, mock_prompt_override=mock_ovr,
                comfy_transport=self._comfy_transport, tts_transport=self._tts_transport,
                cancel_event=ce, adapter_root=self._settings.voice_adapters_dir,
            )
        return await self._finalize_step_bytes(
            run_id=run_id,
            node=node,
            wf=wf,
            data=data,
            principal=principal,
            tmp_dir=eff_tmp,
            ce=ce,
            save_outputs=save_outputs,
            step=step,
            sctx=sctx,
            gen_ids=gen_ids,
            tags=["workflow", wf.category, node.id],
            metadata=meta,
            duration_sec=dur_sec,
        )

    async def _run_comfy(
        self, run_id: str, wf: s.WorkflowDTO, node: s.WorkflowNodeDTO,
        edges_in: list[s.WorkflowEdgeDTO], rin: dict[str, Any], sctx: dict[str, dict[str, Any]],
        rt: s.RuntimeDTO, principal: AuthPrincipal, ce: asyncio.Event,
        *, tmp_dir: Path | None = None, step: s.WorkflowStepRunDTO | None = None,
        gen_ids: list[str] | None = None, save_outputs: bool = True,
    ) -> s.StudioAssetDTO | None:
        if not isinstance(node.comfy_workflow_json, dict) or not node.comfy_workflow_json:
            msg = f"Node '{node.id}' requires comfy_workflow_json"
            raise _err(400, "invalid_comfy_workflow", msg)
        eff_tmp = tmp_dir or (self._settings.data_dir / ".tmp" / f"wf_{run_id}")
        async with self._sem(rt.id), self._heartbeat(rt):
            if self._step_hook is not None:
                await self._step_hook(run_id, node, rt)
            if ce.is_set():
                raise asyncio.CancelledError("Workflow custom_comfy_api step canceled")
            bsteps = {k: dict(v) for k, v in sctx.items()}
            bctx = {"inputs": dict(rin), "steps": bsteps}
            if self._settings.driver_mode == "mock":
                for e in edges_in:
                    if up := bsteps.get(e.source):
                        if isinstance(up.get("asset_id"), str) and up["asset_id"]:
                            dto, _ = await self._asset_store.resolve_asset_file(str(up["asset_id"]))
                            await self._assert_asset_accessible(dto, principal)
                            up["filename"] = str(up.get("filename") or f"{up['asset_id']}.png")
                        elif isinstance(up.get("ephemeral_path"), str) and up["ephemeral_path"]:
                            ep_name = Path(str(up["ephemeral_path"])).name
                            up["filename"] = str(up.get("filename") or ep_name)
                graph = prune_inactive_comfy_switches(
                    apply_comfy_param_bindings(
                        node.comfy_workflow_json, node.param_bindings, bctx
                    )
                )
                seed = json.dumps(graph, sort_keys=True, ensure_ascii=False)
                ctypes = {
                    str(n.get("class_type") or "") for n in graph.values() if isinstance(n, dict)
                }
                if "SaveVideo" in ctypes or "VHS_VideoCombine" in ctypes:
                    data = generate_mock_mp4(prompt=seed)
                elif "SaveAudio" in ctypes:
                    data = generate_mock_wav(text=seed)
                else:
                    data = generate_mock_png(prompt=seed)
            else:
                if rt.comfy_local_port is None:
                    msg = "Runtime ComfyUI port missing"
                    raise _err(502, "runtime_port_missing", msg, error_type="server_error")
                client = ComfyClient(port=rt.comfy_local_port, transport=self._comfy_transport)
                pid: str | None = None
                try:
                    for e in edges_in:
                        if up := bsteps.get(e.source):
                            if isinstance(up.get("asset_id"), str) and up["asset_id"]:
                                mb, mn, mm = await self._load_tuple(
                                    str(up["asset_id"]), principal=principal
                                )
                                up["filename"] = await client.upload_media(
                                    mb, filename=mn, mime_type=mm
                                )
                            elif isinstance(up.get("ephemeral_path"), str) and up["ephemeral_path"]:
                                ep = Path(str(up["ephemeral_path"]))
                                mb = await asyncio.to_thread(ep.read_bytes)
                                mn = str(up.get("filename") or ep.name)
                                mm = str(up.get("mime_type") or "application/octet-stream")
                                up["filename"] = await client.upload_media(
                                    mb, filename=mn, mime_type=mm
                                )
                    graph = prune_inactive_comfy_switches(
                        apply_comfy_param_bindings(
                            node.comfy_workflow_json, node.param_bindings, bctx
                        )
                    )
                    pid = await client.submit_prompt(graph)
                    self._active_prompts.setdefault(run_id, []).append((rt.comfy_local_port, pid))
                    outs = extract_comfyui_outputs(await client.poll_history(pid, cancel_event=ce))
                    if not outs:
                        msg = "ComfyUI no outputs"
                        raise _err(502, "upstream_comfy_error", msg, error_type="server_error")
                    data, _m, _f = await client.fetch_output(outs[0])
                finally:
                    if pid is not None and run_id in self._active_prompts:
                        with contextlib.suppress(ValueError):
                            self._active_prompts[run_id].remove((rt.comfy_local_port, pid))
                    await client.aclose()
        return await self._finalize_step_bytes(
            run_id=run_id,
            node=node,
            wf=wf,
            data=data,
            principal=principal,
            tmp_dir=eff_tmp,
            ce=ce,
            save_outputs=save_outputs,
            step=step,
            sctx=sctx,
            gen_ids=gen_ids,
            tags=["workflow", wf.category, node.id, "comfy_api"],
            metadata={"runtime_id": rt.id, "node_type": "custom_comfy_api"},
        )

    async def _run_mux(
        self, run_id: str, wf: s.WorkflowDTO, node: s.WorkflowNodeDTO,
        edges_in: list[s.WorkflowEdgeDTO], ectx: dict[str, Any], sctx: dict[str, dict[str, Any]],
        principal: AuthPrincipal, tmp_dir: Path, ce: asyncio.Event,
        *, step: s.WorkflowStepRunDTO | None = None, gen_ids: list[str] | None = None,
        save_outputs: bool = True,
    ) -> s.StudioAssetDTO | None:
        up_vid = await self._resolve_upstream_media(
            edges_in, sctx, handle="video", kind="video", principal=principal
        )
        up_aud = await self._resolve_upstream_media(
            edges_in, sctx, handle="audio", kind="audio", principal=principal
        )
        if up_vid is None or up_aud is None:
            msg = f"Node '{node.id}' (av_mux) requires video and audio"
            raise _err(400, "invalid_workflow_input", msg)
        vp, _vfn, _vmime, vid = up_vid
        ap, _afn, _amime, aid = up_aud
        await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
        rm = str(_rval(node.params.get("mux_mode"), ectx) or "shortest")
        mode: MuxMode = cast(MuxMode, rm) if rm in ("shortest", "pad", "loop") else "shortest"
        am_raw = str(_rval(node.params.get("audio_mix_mode"), ectx) or "replace")
        amix: AudioMixMode = "mix_bgm" if am_raw == "mix_bgm" else "replace"
        bv_raw = _rval(node.params.get("bgm_volume"), ectx)
        bgm_vol = float(bv_raw) if bv_raw is not None else 0.25
        muxed = await self._media_processor.mux_av(
            vp, ap, tmp_dir / f"{uuid.uuid4().hex}.mp4",
            mux_mode=mode, audio_mix_mode=amix, bgm_volume=bgm_vol, cancel_event=ce,
        )
        return await self._finalize_step_file(
            run_id=run_id,
            node=node,
            wf=wf,
            src_path=muxed,
            principal=principal,
            ce=ce,
            save_outputs=save_outputs,
            step=step,
            sctx=sctx,
            gen_ids=gen_ids,
            tags=["workflow", wf.category, node.id, "av_mux"],
            metadata={
                "video_asset_id": vid, "audio_asset_id": aid,
                "mux_mode": mode, "audio_mix_mode": amix,
            },
        )

    async def _hydrate(
        self,
        row: aiosqlite.Row,
        *,
        public_api: bool = False,
        principal: AuthPrincipal | None = None,
    ) -> s.WorkflowRunDTO:
        rid = str(row["id"])
        pfx = "/v1/workflows/assets" if public_api else "/api/admin/assets"
        poll = ("/v1/workflows/runs" if public_api else "/api/admin/workflows/runs") + f"/{rid}"
        try:
            rin = json.loads(str(row["inputs_json"]))
            in_d: dict[str, Any] = rin if isinstance(rin, dict) else {}
        except json.JSONDecodeError:
            in_d = {}
        cache: dict[str, s.StudioAssetDTO | None] = {}

        async def _lk(aid: str) -> s.StudioAssetDTO | None:
            if aid not in cache:
                try:
                    found = await self._asset_store.get_asset(aid, content_url_prefix=pfx)
                    if found is not None and principal is not None:
                        await self._assert_asset_accessible(found, principal)
                    cache[aid] = found
                except AppError:
                    cache[aid] = None
            return cache[aid]

        steps: list[s.WorkflowStepRunDTO] = []
        try:
            if isinstance(rs := json.loads(str(row["steps_json"])), list):
                for item in rs:
                    sdto = s.WorkflowStepRunDTO.model_validate(item)
                    upd: dict[str, Any] = {}
                    if sdto.asset_id:
                        if await _lk(sdto.asset_id) is not None:
                            upd["asset_url"] = build_asset_content_url(sdto.asset_id, prefix=pfx)
                        else:
                            upd["asset_id"], upd["asset_url"] = None, None
                    if sdto.compare_asset_ids:
                        upd["compare_asset_ids"] = [
                            c for c in sdto.compare_asset_ids if await _lk(c) is not None
                        ]
                    steps.append(sdto.model_copy(update=upd) if upd else sdto)
        except Exception:
            steps = []
        try:
            raw_o = json.loads(str(row["output_asset_ids_json"]))
            raw_ids = [str(x) for x in raw_o] if isinstance(raw_o, list) else []
        except json.JSONDecodeError:
            raw_ids = []
        oids, oassets = [], []
        for aid in raw_ids:
            if (a := await _lk(aid)) is not None:
                oids.append(aid)
                oassets.append(a)
        return s.WorkflowRunDTO(
            id=rid, workflow_id=str(row["workflow_id"]), workflow_name=str(row["workflow_name"]),
            workflow_version=int(row["workflow_version"]),
            triggered_by_kind="api_key" if str(row["triggered_by_kind"]) == "api_key" else "admin",
            triggered_by_subject=str(row["triggered_by_subject"]),
            status=cast(s.WorkflowRunStatus, str(row["status"])), progress=float(row["progress"]),
            inputs=in_d, steps=steps, output_asset_ids=oids, output_assets=oassets, poll_url=poll,
            error_code=str(row["error_code"]) if row["error_code"] is not None else None,
            error_message=str(row["error_message"]) if row["error_message"] is not None else None,
            created_at=str(row["created_at"]),
            started_at=str(row["started_at"]) if row["started_at"] is not None else None,
            finished_at=str(row["finished_at"]) if row["finished_at"] is not None else None,
        )

    async def _run_row(
        self, conn: aiosqlite.Connection, rid: str, principal: AuthPrincipal, *, public_api: bool
    ) -> aiosqlite.Row:
        cur = await conn.execute("SELECT * FROM workflow_runs WHERE id = ? LIMIT 1", (rid,))
        row = await cur.fetchone()
        await cur.close()
        bad_key = (
            public_api and principal.kind == "api_key"
            and str(row["api_key_id"] or "") != str(principal.api_key_id or "")
        ) if row is not None else False
        if row is None or bad_key:
            raise _e404("workflow_run_not_found", "Workflow run not found")
        return row

    async def list_runs(
        self, *, workflow_id: str | None = None, status: s.WorkflowRunStatus | None = None,
        limit: int = 50, offset: int = 0, principal: AuthPrincipal | None = None,
    ) -> list[s.WorkflowRunDTO]:
        clauses: list[str] = []
        params: list[Any] = []
        if workflow_id is not None:
            clauses.append("workflow_id = ?")
            params.append(validate_slug_id(workflow_id, "workflow_id"))
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM workflow_runs {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?"
        )
        async with self._db.connection() as conn:
            cur = await conn.execute(sql, tuple([*params, limit, offset]))
            rows = await cur.fetchall()
            await cur.close()
        return [await self._hydrate(row, public_api=False, principal=principal) for row in rows]

    async def get_run(
        self, run_id: str, principal: AuthPrincipal, *, public_api: bool = False
    ) -> s.WorkflowRunDTO:
        vid = validate_slug_id(run_id, "run_id")
        async with self._db.connection() as conn:
            row = await self._run_row(conn, vid, principal, public_api=public_api)
        return await self._hydrate(row, public_api=public_api, principal=principal)

    async def cancel_run(
        self, run_id: str, principal: AuthPrincipal, *, public_api: bool = False
    ) -> s.WorkflowRunDTO:
        vid = validate_slug_id(run_id, "run_id")
        if principal.kind == "admin" and principal.role == "viewer":
            raise _err(
                403,
                "permission_denied",
                "Viewer role cannot cancel workflow runs",
                error_type="permission_error",
            )
        async with self._db.connection() as conn:
            row0 = await self._run_row(conn, vid, principal, public_api=public_api)
            if principal.kind == "admin" and principal.role not in ("owner", "admin") and (
                "settings:manage" not in principal.permissions
            ):
                owner_uid = row0["owner_user_id"]
                owner_subj = str(row0["triggered_by_subject"] or "")
                same_owner = (
                    (owner_uid is not None and principal.user_id == str(owner_uid))
                    or (owner_uid is None and owner_subj == principal.subject)
                )
                if not same_owner:
                    raise _err(
                        403,
                        "permission_denied",
                        "Only the run owner or an administrator can cancel this workflow run",
                        error_type="permission_error",
                    )
        if (ce := self._cancel_events.get(vid)) is not None:
            ce.set()
        await self._cancel_comfy(vid)
        if (task := self._active_tasks.get(vid)) is not None and not task.done():
            task.cancel()
        now, did_cancel = self._now(), False
        async with self._db.write_transaction() as conn:
            row = await self._run_row(conn, vid, principal, public_api=public_api)
            if str(row["status"]) in ("queued", "running"):
                sj = self._mark_canceled(str(row["steps_json"]), now)
                upd = await conn.execute(
                    "UPDATE workflow_runs SET status='canceled',steps_json=?,error_code='canceled',"
                    "error_message='Workflow run canceled',finished_at=? "
                    "WHERE id=? AND status IN ('queued','running')",
                    (sj, now, vid),
                )
                did_cancel = upd.rowcount > 0
                await upd.close()
                row = await self._run_row(conn, vid, principal, public_api=public_api)
        if did_cancel:
            await self._event_bus.publish(
                "workflow_run.canceled",
                {"run_id": vid, "status": "canceled", "actor": principal.subject},
            )
        return await self._hydrate(row, public_api=public_api, principal=principal)

    async def verify_public_asset_access(
        self, asset: s.StudioAssetDTO, principal: AuthPrincipal
    ) -> None:
        if principal.kind != "api_key":
            return
        if asset.workflow_run_id is None:
            ok = str(asset.metadata.get("api_key_id") or "")
            if ok and ok == str(principal.api_key_id or ""):
                return
            raise _e404("asset_not_found", "Studio asset not found")
        async with self._db.connection() as conn:
            cur = await conn.execute(
                "SELECT api_key_id FROM workflow_runs WHERE id = ? LIMIT 1",
                (asset.workflow_run_id,),
            )
            row = await cur.fetchone()
            await cur.close()
        if row is None or str(row["api_key_id"] or "") != str(principal.api_key_id or ""):
            raise _e404("asset_not_found", "Studio asset not found")
