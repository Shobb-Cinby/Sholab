"""Admin-only fleet orchestration, VRAM hot-swap, and guarded Colab scavenging MCP tools."""

from __future__ import annotations

import base64
import json
import re
import urllib.parse
from typing import Any

from colab_studio_mcp.client import StudioApiClient, StudioClientError
from colab_studio_mcp.guardrails import check_colab_code_safety
from colab_studio_mcp.tools_inference import ToolSpec

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_CKPT_BEGIN = "__CMS_CKPT_BEGIN__"
_CKPT_END = "__CMS_CKPT_END__"


def _validate_task_id(raw: str) -> str:
    clean = raw.strip()
    if not _TASK_ID_RE.fullmatch(clean) or ".." in clean:
        raise StudioClientError(
            400,
            "invalid_argument",
            "'task_id' must be 1-64 chars of [A-Za-z0-9._-] without '..'",
        )
    return clean


def _extract_exec_stdout(exec_res: dict[str, Any]) -> str:
    execution = exec_res.get("execution")
    if not isinstance(execution, dict):
        return ""
    outputs = execution.get("outputs")
    if not isinstance(outputs, list):
        return ""
    chunks: list[str] = []
    for item in outputs:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            chunks.append(item["text"])
    return "".join(chunks)


def _assert_exec_succeeded(
    exec_res: Any, *, error_code: str, action_label: str
) -> dict[str, Any]:
    if not isinstance(exec_res, dict) or not isinstance(
        execution := exec_res.get("execution"), dict
    ):
        raise StudioClientError(
            502,
            error_code,
            f"{action_label} returned an invalid execution response",
        )
    status = str(execution.get("status") or "").strip().lower()
    err_msg = str(execution.get("error_message") or "").strip()
    outputs = execution.get("outputs")
    err_outputs: list[str] = []
    if isinstance(outputs, list):
        for item in outputs:
            if isinstance(item, dict) and str(item.get("output_type") or "") == "error":
                ename = str(item.get("ename") or "Error").strip()
                evalue = str(item.get("evalue") or "").strip()
                err_outputs.append(f"{ename}: {evalue}".strip(": "))
    if status != "succeeded" or err_msg or err_outputs:
        detail = err_msg or "; ".join(err_outputs) or f"execution status={status or 'unknown'}"
        raise StudioClientError(502, error_code, f"{action_label} failed: {detail}")
    return execution


def _quote_id(val: str, name: str) -> str:
    clean = val.strip()
    if not clean:
        raise StudioClientError(400, "invalid_argument", f"'{name}' is required")
    return urllib.parse.quote(clean, safe="")


async def _find_runtime(client: StudioApiClient, runtime_id: str) -> dict[str, Any]:
    res = await client.request_json("GET", "/api/admin/runtimes", scope="admin")
    items = res.get("items", []) if isinstance(res, dict) else []
    for item in items:
        if isinstance(item, dict) and str(item.get("id")) == runtime_id:
            return item
    raise StudioClientError(404, "runtime_not_found", f"Runtime '{runtime_id}' not found")


async def _list_runtimes(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    res = await client.request_json("GET", "/api/admin/runtimes", scope="admin")
    items = res.get("items", []) if isinstance(res, dict) else []
    only_active = bool(args.get("only_active", False))
    summary: list[dict[str, Any]] = []
    for rt in items:
        if not isinstance(rt, dict):
            continue
        status = str(rt.get("status") or "")
        if only_active and status in {"stopped", "error"}:
            continue
        raw_telem = rt.get("telemetry")
        telem: dict[str, Any] = raw_telem if isinstance(raw_telem, dict) else {}
        v_used = telem.get("vram_used_gb", rt.get("vram_used_gb"))
        v_tot = telem.get("vram_total_gb", rt.get("vram_total_gb"))
        v_free = (
            round(float(v_tot) - float(v_used), 2)
            if isinstance(v_used, (int, float)) and isinstance(v_tot, (int, float))
            else None
        )
        summary.append(
            {
                "id": rt.get("id"),
                "label": rt.get("label"),
                "status": status,
                "gpu_type": rt.get("gpu_type"),
                "gpu_model_name": rt.get("gpu_model_name"),
                "launch_mode": rt.get("launch_mode"),
                "instance_mode": rt.get("instance_mode"),
                "keep_alive_policy": rt.get("keep_alive_policy"),
                "models": rt.get("models") or [],
                "ports": {
                    "llm": rt.get("llm_local_port"),
                    "comfyui": rt.get("comfy_local_port"),
                    "tts": rt.get("tts_local_port"),
                },
                "inflight_requests": rt.get("inflight_requests", 0),
                "cu_per_hour": rt.get("cu_per_hour"),
                "gdrive_enabled": rt.get("gdrive_enabled"),
                "ssh_available": rt.get("ssh_available"),
                "telemetry": {
                    "vram_used_gb": v_used,
                    "vram_total_gb": v_tot,
                    "vram_free_gb": v_free,
                    "gpu_util_pct": telem.get("gpu_util_pct"),
                    "ram_used_gb": telem.get("ram_used_gb"),
                    "ram_total_gb": telem.get("ram_total_gb"),
                    "cpu_util_pct": telem.get("cpu_util_pct"),
                    "cpu_cores": telem.get("cpu_cores"),
                    "disk_free_gb": telem.get("disk_free_gb"),
                    "disk_total_gb": telem.get("disk_total_gb"),
                },
                "last_activity_at": rt.get("last_activity_at"),
            }
        )
    return {"count": len(summary), "runtimes": summary}


async def _get_quota(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    refresh = bool(args.get("refresh", False))
    method = "POST" if refresh else "GET"
    path = "/api/admin/quota/refresh" if refresh else "/api/admin/quota"
    res = await client.request_json(method, path, scope="admin")
    return res if isinstance(res, dict) else {"raw": res}


async def _launch_runtime(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    gpu_type = str(args.get("gpu_type") or "").strip()
    if not gpu_type:
        raise StudioClientError(400, "invalid_argument", "'gpu_type' is required")
    payload: dict[str, Any] = {
        "gpu_type": gpu_type,
        "models": args.get("models") or [],
    }
    for key in (
        "label",
        "instance_mode",
        "launch_mode",
        "keep_alive_policy",
        "idle_timeout_sec",
        "max_daily_respawns",
        "min_balance_cu_floor",
        "provision_retry_mode",
        "provision_max_retries",
        "provision_retry_interval_sec",
        "allow_fallback",
        "warmup_models",
        "notebook_id",
        "gdrive_enabled",
        "gdrive_folder",
        "gdrive_sync_dirs",
        "sync_outputs_to_vps",
        "high_mem",
    ):
        if args.get(key) is not None:
            payload[key] = args[key]
    res = await client.request_json("POST", "/api/admin/runtimes", scope="admin", json_body=payload)
    return res if isinstance(res, dict) else {"raw": res}


async def _stop_runtime(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    res = await client.request_json("POST", f"/api/admin/runtimes/{rid}/stop", scope="admin")
    return res if isinstance(res, dict) else {"raw": res}


async def _unload_vram(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    payload: dict[str, Any] = {
        "engine": str(args.get("engine") or "all"),
        "force": bool(args.get("force", False)),
    }
    if args.get("model_id"):
        payload["model_id"] = str(args["model_id"]).strip()
    res = await client.request_json(
        "POST", f"/api/admin/runtimes/{rid}/vram/unload", scope="admin", json_body=payload
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _warmup_llm(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    payload: dict[str, Any] = {
        "models": list(args.get("models") or []),
        "background": bool(args.get("background", False)),
    }
    res = await client.request_json(
        "POST", f"/api/admin/runtimes/{rid}/llm/warmup", scope="admin", json_body=payload
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _update_runtime_models(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    payload: dict[str, Any] = {}
    if args.get("set_models") is not None:
        payload["set_models"] = list(args["set_models"])
    if args.get("add_models") is not None:
        payload["add_models"] = list(args["add_models"])
    if args.get("remove_models") is not None:
        payload["remove_models"] = list(args["remove_models"])
    res = await client.request_json(
        "PATCH", f"/api/admin/runtimes/{rid}/models", scope="admin", json_body=payload
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _switch_workload(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    """High-level safe workload switcher on an existing ready Colab runtime."""
    raw_rid = str(args.get("runtime_id") or "").strip()
    rid = _quote_id(raw_rid, "runtime_id")
    target = str(args.get("target") or "").strip().lower()
    if target not in {"comfyui", "llm", "tts"}:
        raise StudioClientError(
            400, "invalid_argument", "target must be one of: comfyui, llm, tts"
        )
    force = bool(args.get("force", False))
    models = [str(m).strip() for m in (args.get("models") or []) if str(m).strip()]
    timeout_sec = float(args.get("timeout_sec") or 900.0)

    rt = await _find_runtime(client, raw_rid)
    if str(rt.get("status") or "") != "ready":
        raise StudioClientError(
            409,
            "runtime_not_ready",
            f"Runtime '{raw_rid}' is '{rt.get('status')}', expected 'ready'",
        )
    inflight = int(rt.get("inflight_requests") or 0)
    if inflight > 0 and not force:
        raise StudioClientError(
            409,
            "runtime_busy",
            f"Runtime '{raw_rid}' has {inflight} active request(s); pass force=true to override.",
        )

    raw_telem2 = rt.get("telemetry")
    telem: dict[str, Any] = raw_telem2 if isinstance(raw_telem2, dict) else {}
    disk_free = telem.get("disk_free_gb")
    if (
        target in {"comfyui", "tts"}
        and isinstance(disk_free, (int, float))
        and float(disk_free) < client.config.min_disk_free_gb
        and not force
    ):
        raise StudioClientError(
            409,
            "insufficient_disk_space",
            f"Runtime '{raw_rid}' disk_free_gb={disk_free:.2f}GB < "
            f"guardrail {client.config.min_disk_free_gb:.1f}GB. Free space or pass force=true.",
        )

    steps: list[dict[str, Any]] = []
    port_key_map = {
        "llm": "llm_local_port",
        "comfyui": "comfy_local_port",
        "tts": "tts_local_port",
    }
    cell_id_map = {"comfyui": "cell_comfyui", "llm": "cell_llm", "tts": "cell_tts"}

    # 0) Best-effort GDrive checkpoint flush before hot-swapping GPU workloads.
    if bool(args.get("sync_drive_before_swap", True)) and bool(rt.get("gdrive_enabled")):
        try:
            sync_res = await client.request_json(
                "POST",
                f"/api/admin/runtimes/{rid}/drive/sync-now",
                scope="admin",
                json_body={"include_models": False},
                timeout_sec=120.0,
            )
            steps.append({"step": "sync_drive_before_swap", "result": sync_res})
        except StudioClientError as exc:
            steps.append(
                {
                    "step": "sync_drive_before_swap",
                    "skipped": True,
                    "warning": f"{exc.code}: {exc.message}",
                }
            )

    # 1) Gracefully unload conflicting heavy GPU engines currently attached.
    unloaded_other_models: set[str] = set()
    for other_eng in ("llm", "comfyui", "tts"):
        if other_eng == target:
            continue
        if rt.get(port_key_map[other_eng]) is not None:
            unload_res = await client.request_json(
                "POST",
                f"/api/admin/runtimes/{rid}/vram/unload",
                scope="admin",
                json_body={"engine": other_eng, "force": force},
            )
            steps.append({"step": f"unload_{other_eng}", "result": unload_res})
            if isinstance(unload_res, dict) and isinstance(
                raw_um := unload_res.get("unloaded_models"), list
            ):
                unloaded_other_models.update(str(m).strip() for m in raw_um if str(m).strip())

    # 2) Start target engine via built-in notebook cell ONLY if its tunnel port isn't open yet
    #    (avoids redundant SSH tunnel teardown/reconnect cycles).
    target_port = rt.get(port_key_map[target])
    if target_port is None:
        cell_id = cell_id_map[target]
        cell_res = await client.request_json(
            "POST",
            f"/api/admin/runtimes/{rid}/notebook/cells/{cell_id}/run",
            scope="admin",
            json_body={"save_before_run": False, "timeout_sec": timeout_sec},
            timeout_sec=timeout_sec + 30.0,
        )
        steps.append({"step": f"start_{target}_cell", "cell_id": cell_id, "result": cell_res})
        if isinstance(cell_res, dict) and str(cell_res.get("status") or "") != "succeeded":
            raise StudioClientError(
                502,
                "workload_cell_failed",
                f"Starting {target} via {cell_id} ended with status={cell_res.get('status')}",
            )
    elif target == "llm":
        warm_res = await client.request_json(
            "POST",
            f"/api/admin/runtimes/{rid}/llm/warmup",
            scope="admin",
            json_body={"models": models, "background": False},
            timeout_sec=600.0,
        )
        steps.append({"step": "warmup_llm_from_local_ssd", "result": warm_res})

    # 3) Sync active model routing: prune conflicting engine models (especially unloaded LLMs so
    #    gateway requests cannot trigger background lazy-load VRAM collisions) and register target.
    replace_models = bool(args.get("replace_models", True))
    cur_models = [str(m).strip() for m in (rt.get("models") or []) if str(m).strip()]
    stale_models: list[str] = []
    if replace_models and cur_models:
        catalog_engines: dict[str, str] = {}
        try:
            cat_res = await client.request_json("GET", "/api/admin/catalog", scope="admin")
            if isinstance(cat_res, dict) and isinstance(cat_list := cat_res.get("models"), list):
                for item in cat_list:
                    if isinstance(item, dict) and item.get("id") and item.get("engine"):
                        catalog_engines[str(item["id"])] = str(item["engine"]).lower()
        except StudioClientError:
            catalog_engines = {}
        requested_set = set(models)
        for mid in cur_models:
            if mid in requested_set:
                continue
            eng = catalog_engines.get(mid)
            if mid in unloaded_other_models or (eng is not None and eng != target):
                stale_models.append(mid)

    patch_body: dict[str, Any] = {}
    if models:
        patch_body["add_models"] = models
    if stale_models:
        patch_body["remove_models"] = stale_models
    if patch_body:
        upd = await client.request_json(
            "PATCH",
            f"/api/admin/runtimes/{rid}/models",
            scope="admin",
            json_body=patch_body,
        )
        reg_models = upd.get("models") if isinstance(upd, dict) else models
        steps.append(
            {
                "step": "register_models",
                "models": reg_models,
                "removed_models": stale_models,
            }
        )

    after_rt = await _find_runtime(client, raw_rid)
    raw_after = after_rt.get("telemetry")
    after_telem: dict[str, Any] = raw_after if isinstance(raw_after, dict) else {}
    return {
        "status": "ok",
        "runtime_id": raw_rid,
        "target": target,
        "ports": {
            "llm": after_rt.get("llm_local_port"),
            "comfyui": after_rt.get("comfy_local_port"),
            "tts": after_rt.get("tts_local_port"),
        },
        "models": after_rt.get("models") or [],
        "vram_used_gb": after_telem.get("vram_used_gb", after_rt.get("vram_used_gb")),
        "vram_total_gb": after_telem.get("vram_total_gb", after_rt.get("vram_total_gb")),
        "steps": steps,
    }


async def _list_comfy_models(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    res = await client.request_json("GET", f"/api/admin/runtimes/{rid}/comfy-models", scope="admin")
    return res if isinstance(res, dict) else {"raw": res}


async def _analyze_and_stage_comfy_models(
    client: StudioApiClient, args: dict[str, Any]
) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    workflow_json = args.get("workflow_json")
    if not isinstance(workflow_json, dict):
        raise StudioClientError(400, "invalid_argument", "'workflow_json' object is required")
    analysis = await client.request_json(
        "POST",
        f"/api/admin/runtimes/{rid}/comfy-models/analyze-workflow",
        scope="admin",
        json_body={"workflow_json": workflow_json},
    )
    out: dict[str, Any] = {"analysis": analysis}
    if not isinstance(analysis, dict):
        return out
    missing = analysis.get("missing") or []
    if not missing:
        return out

    if bool(args.get("stage_from_gdrive", True)):
        stage_items = [
            {"filename": m["filename"], "target_subdir": m.get("target_subdir", "checkpoints")}
            for m in missing
            if isinstance(m, dict) and m.get("in_gdrive") and m.get("filename")
        ]
        if stage_items:
            out["staged_from_gdrive"] = await client.request_json(
                "POST",
                f"/api/admin/runtimes/{rid}/comfy-models/stage-local",
                scope="admin",
                json_body={"items": stage_items},
            )
    if bool(args.get("download_missing", False)):
        dl_items = [
            {
                "filename": m["filename"],
                "target_subdir": m.get("target_subdir", "checkpoints"),
                "download_url": m.get("suggested_url"),
                "repo_id": m.get("suggested_repo_id"),
            }
            for m in missing
            if isinstance(m, dict)
            and not m.get("in_gdrive")
            and (m.get("suggested_url") or m.get("suggested_repo_id"))
        ]
        if dl_items:
            out["download_tasks"] = await client.request_json(
                "POST",
                f"/api/admin/runtimes/{rid}/comfy-models/download",
                scope="admin",
                json_body={"items": dl_items},
            )
    return out


async def _get_runtime_notebook(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    res = await client.request_json("GET", f"/api/admin/runtimes/{rid}/notebook", scope="admin")
    return res if isinstance(res, dict) else {"raw": res}


async def _run_safe_python(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    code = str(args.get("code") or "")
    if not code.strip():
        raise StudioClientError(400, "invalid_argument", "'code' is required")
    # Local defense-in-depth guardrail BEFORE even transmitting to Studio
    check = check_colab_code_safety(code)
    if not check.allowed:
        first = check.violations[0]
        summary = "; ".join(f"L{v.line_no} [{v.rule}: {v.token}]" for v in check.violations[:5])
        raise StudioClientError(
            400,
            "colab_watchdog_policy_blocked",
            f"Blocked by Colab Watchdog static guardrail ({summary}). {first.suggestion}",
        )
    timeout_sec = float(args.get("timeout_sec") or 180.0)
    payload: dict[str, Any] = {
        "code": code,
        "cell_id": str(args.get("cell_id") or "cell_custom"),
        "timeout_sec": timeout_sec,
        "save_cell": bool(args.get("save_cell", False)),
        "sync_outputs": bool(args.get("sync_outputs", True)),
    }
    res = await client.request_json(
        "POST",
        f"/api/admin/runtimes/{rid}/exec-safe-python",
        scope="admin",
        json_body=payload,
        timeout_sec=timeout_sec + 30.0,
    )
    out: dict[str, Any] = res if isinstance(res, dict) else {"raw": res}
    if bool(args.get("sync_drive", False)):
        exec_obj = out.get("execution")
        if isinstance(exec_obj, dict) and str(exec_obj.get("status") or "") == "succeeded":
            out["drive_sync"] = await client.request_json(
                "POST",
                f"/api/admin/runtimes/{rid}/drive/sync-now",
                scope="admin",
                json_body={"include_models": False},
                timeout_sec=120.0,
            )
    return out


async def _mount_drive(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    payload: dict[str, Any] = {}
    if args.get("gdrive_folder"):
        payload["gdrive_folder"] = str(args["gdrive_folder"]).strip()
    if isinstance(args.get("gdrive_sync_dirs"), list):
        payload["gdrive_sync_dirs"] = [
            str(d).strip() for d in args["gdrive_sync_dirs"] if str(d).strip()
        ]
    res = await client.request_json(
        "POST", f"/api/admin/runtimes/{rid}/drive/mount", scope="admin", json_body=payload
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _sync_drive_now(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    include_models = bool(args.get("include_models", False))
    res = await client.request_json(
        "POST",
        f"/api/admin/runtimes/{rid}/drive/sync-now",
        scope="admin",
        json_body={"include_models": include_models},
        timeout_sec=300.0 if include_models else 120.0,
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _save_checkpoint(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    task_id = _validate_task_id(str(args.get("task_id") or ""))
    state_obj = args.get("state")
    if not isinstance(state_obj, dict):
        raise StudioClientError(400, "invalid_argument", "'state' JSON object is required")
    b64_payload = base64.b64encode(
        json.dumps(state_obj, ensure_ascii=False, indent=2).encode("utf-8")
    ).decode("ascii")
    code = (
        "import base64, os\n"
        "from pathlib import Path\n"
        "root = Path('/content/state/agent_checkpoints') if Path('/content').is_dir() "
        "else Path('/tmp/cms_state/agent_checkpoints')\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        f"dst = root / '{task_id}.json'\n"
        "tmp = dst.with_suffix('.json.tmp')\n"
        f"raw = base64.b64decode('{b64_payload}')\n"
        "tmp.write_bytes(raw)\n"
        "os.replace(tmp, dst)\n"
        "print(f'saved:{dst}:{len(raw)}')\n"
    )
    exec_res = await client.request_json(
        "POST",
        f"/api/admin/runtimes/{rid}/exec-safe-python",
        scope="admin",
        json_body={
            "code": code,
            "cell_id": "cell_custom",
            "timeout_sec": 60.0,
            "save_cell": False,
            "sync_outputs": False,
        },
        timeout_sec=90.0,
    )
    execution = _assert_exec_succeeded(
        exec_res,
        error_code="checkpoint_save_failed",
        action_label=f"Saving checkpoint '{task_id}'",
    )
    stdout = _extract_exec_stdout(exec_res)
    if "saved:" not in stdout and not stdout.lstrip().startswith("[mock-kernel]"):
        raise StudioClientError(
            502,
            "checkpoint_save_failed",
            f"Saving checkpoint '{task_id}' exited without write confirmation",
        )
    out: dict[str, Any] = {
        "status": "ok",
        "runtime_id": str(args.get("runtime_id") or "").strip(),
        "task_id": task_id,
        "checkpoint_relpath": f"state/agent_checkpoints/{task_id}.json",
        "execution": execution,
    }
    if bool(args.get("sync_to_drive", True)):
        out["drive_sync"] = await client.request_json(
            "POST",
            f"/api/admin/runtimes/{rid}/drive/sync-now",
            scope="admin",
            json_body={"include_models": False},
            timeout_sec=120.0,
        )
    return out


async def _load_checkpoint(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    task_id = _validate_task_id(str(args.get("task_id") or ""))
    code = (
        "import base64, json\n"
        "from pathlib import Path\n"
        "root = Path('/content/state/agent_checkpoints') if Path('/content').is_dir() "
        "else Path('/tmp/cms_state/agent_checkpoints')\n"
        f"dst = root / '{task_id}.json'\n"
        "if not dst.is_file() and Path('/content/cms_gdrive_sync.py').is_file():\n"
        "    import importlib.util\n"
        "    spec = importlib.util.spec_from_file_location(\n"
        "        'cms_gdrive_sync', '/content/cms_gdrive_sync.py'\n"
        "    )\n"
        "    if spec and spec.loader:\n"
        "        mod = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(mod)\n"
        "        cfg = mod.load_sync_config()\n"
        "        if cfg is not None:\n"
        "            mod.pull_startup_state(cfg)\n"
        "if dst.is_file():\n"
        "    data = json.loads(dst.read_text(encoding='utf-8'))\n"
        "    payload = {'found': True, 'path': str(dst), 'state': data}\n"
        "else:\n"
        "    payload = {'found': False, 'path': str(dst), 'state': None}\n"
        "encoded = base64.b64encode(\n"
        "    json.dumps(payload, ensure_ascii=False).encode('utf-8')\n"
        ").decode('ascii')\n"
        f"print('{_CKPT_BEGIN}' + encoded + '{_CKPT_END}')\n"
    )
    exec_res = await client.request_json(
        "POST",
        f"/api/admin/runtimes/{rid}/exec-safe-python",
        scope="admin",
        json_body={
            "code": code,
            "cell_id": "cell_custom",
            "timeout_sec": 90.0,
            "save_cell": False,
            "sync_outputs": False,
        },
        timeout_sec=120.0,
    )
    execution = _assert_exec_succeeded(
        exec_res,
        error_code="checkpoint_load_failed",
        action_label=f"Loading checkpoint '{task_id}'",
    )
    stdout = _extract_exec_stdout(exec_res)
    if _CKPT_BEGIN in stdout and _CKPT_END in stdout:
        raw_token = stdout.split(_CKPT_BEGIN, 1)[1].split(_CKPT_END, 1)[0].strip()
        try:
            decoded_bytes = base64.b64decode(raw_token.encode("ascii"), validate=True)
            loaded = json.loads(decoded_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise StudioClientError(
                502,
                "checkpoint_load_failed",
                f"Malformed checkpoint payload for '{task_id}': {exc}",
            ) from exc
        if not isinstance(loaded, dict):
            raise StudioClientError(
                502,
                "checkpoint_load_failed",
                f"Expected JSON object in checkpoint payload for '{task_id}'",
            )
        return {
            "runtime_id": str(args.get("runtime_id") or "").strip(),
            "task_id": task_id,
            **loaded,
        }
    if stdout.lstrip().startswith("[mock-kernel]"):
        return {
            "runtime_id": str(args.get("runtime_id") or "").strip(),
            "task_id": task_id,
            "found": False,
            "state": None,
            "execution": execution,
        }
    raise StudioClientError(
        502,
        "checkpoint_load_failed",
        f"Loading checkpoint '{task_id}' returned no checkpoint sentinel output",
    )


async def _list_assets(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key in ("source", "category", "limit", "offset", "media_type"):
        if args.get(key) is not None:
            params[key] = args[key]
    res = await client.request_json(
        "GET", "/api/admin/assets", scope="admin", params=params or None
    )
    return res if isinstance(res, dict) else {"raw": res}


async def _sync_runtime_outputs(client: StudioApiClient, args: dict[str, Any]) -> dict[str, Any]:
    rid = _quote_id(str(args.get("runtime_id") or ""), "runtime_id")
    res = await client.request_json(
        "POST", f"/api/admin/runtimes/{rid}/outputs/sync-now", scope="admin"
    )
    return res if isinstance(res, dict) else {"raw": res}


def build_admin_tools() -> list[ToolSpec]:
    """Return all 14 admin-only fleet, VRAM hot-swap, and guarded Colab execution tools."""
    return [
        ToolSpec(
            name="studio_list_runtimes",
            description=(
                "List Colab GPU runtimes with live VRAM, CPU, RAM, disk_free_gb, "
                "inflight_requests, CU/hr burn rate, attached ports, and models."
            ),
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "only_active": {"type": "boolean", "default": False},
                },
            },
            handler=_list_runtimes,
        ),
        ToolSpec(
            name="studio_get_quota",
            description="Check Google Colab CU balance and account status.",
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "default": False},
                },
            },
            handler=_get_quota,
        ),
        ToolSpec(
            name="studio_launch_runtime",
            description=(
                "Provision a Colab GPU runtime on demand, supporting auto-snag retries "
                "(provision_retry_mode='until_success'|'fixed_count'), 7x24 auto_respawn "
                "with CU floor protection, and unattended pure-Python Google Drive persistence."
            ),
            input_schema={
                "type": "object",
                "required": ["gpu_type"],
                "properties": {
                    "gpu_type": {"type": "string", "enum": ["T4", "L4", "A100", "G4", "H100"]},
                    "models": {"type": "array", "items": {"type": "string"}},
                    "label": {"type": "string"},
                    "instance_mode": {
                        "type": "string",
                        "enum": ["single", "multi", "standalone_comfy"],
                    },
                    "launch_mode": {"type": "string", "enum": ["standard", "notebook"]},
                    "keep_alive_policy": {
                        "type": "string",
                        "enum": ["idle_reap", "manual_sticky", "auto_respawn"],
                    },
                    "idle_timeout_sec": {"type": "integer", "minimum": 60, "maximum": 14400},
                    "max_daily_respawns": {"type": "integer", "minimum": 0, "maximum": 10},
                    "min_balance_cu_floor": {"type": "number", "minimum": 0},
                    "provision_retry_mode": {
                        "type": "string",
                        "enum": ["fixed_count", "until_success"],
                    },
                    "provision_max_retries": {"type": "integer", "minimum": 0, "maximum": 500},
                    "provision_retry_interval_sec": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 120,
                    },
                    "allow_fallback": {"type": "boolean"},
                    "warmup_models": {"type": "boolean"},
                    "high_mem": {"type": "boolean"},
                    "notebook_id": {"type": "string"},
                    "gdrive_enabled": {"type": "boolean"},
                    "gdrive_folder": {"type": "string"},
                    "gdrive_sync_dirs": {"type": "array", "items": {"type": "string"}},
                    "sync_outputs_to_vps": {"type": "boolean"},
                },
            },
            handler=_launch_runtime,
        ),
        ToolSpec(
            name="studio_stop_runtime",
            description="Stop and release a Colab GPU runtime to stop CU burn.",
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {"runtime_id": {"type": "string"}},
            },
            handler=_stop_runtime,
        ),
        ToolSpec(
            name="studio_unload_vram",
            description=(
                "Gracefully unload GPU VRAM for llm/comfyui/tts/all on a ready runtime while "
                "keeping the Colab VM, telemetry, and local NVMe SSD weights intact."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "engine": {
                        "type": "string",
                        "enum": ["llm", "comfyui", "tts", "all"],
                        "default": "all",
                    },
                    "model_id": {"type": "string"},
                    "force": {"type": "boolean", "default": False},
                },
            },
            handler=_unload_vram,
        ),
        ToolSpec(
            name="studio_warmup_llm",
            description="Reload LLM weights from local NVMe SSD back into VRAM on a ready runtime.",
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "models": {"type": "array", "items": {"type": "string"}},
                    "background": {"type": "boolean", "default": False},
                },
            },
            handler=_warmup_llm,
        ),
        ToolSpec(
            name="studio_update_runtime_models",
            description="Add, remove, or replace registered catalog models on an active runtime.",
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "add_models": {"type": "array", "items": {"type": "string"}},
                    "remove_models": {"type": "array", "items": {"type": "string"}},
                    "set_models": {"type": "array", "items": {"type": "string"}},
                },
            },
            handler=_update_runtime_models,
        ),
        ToolSpec(
            name="studio_switch_workload",
            description=(
                "Safely hot-swap an idle Colab runtime between llm, comfyui, and tts: checks "
                "inflight requests & disk headroom, gracefully frees conflicting VRAM, starts "
                "the target engine once (preserving existing SSH tunnel), and registers models."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id", "target"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "target": {"type": "string", "enum": ["comfyui", "llm", "tts"]},
                    "models": {"type": "array", "items": {"type": "string"}},
                    "replace_models": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Remove active models belonging to unloaded conflicting engines "
                            "(e.g. LLM models when switching to ComfyUI/TTS) from routing."
                        ),
                    },
                    "sync_drive_before_swap": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Flush Colab workspace/outputs/state to Google Drive before swapping."
                        ),
                    },
                    "force": {"type": "boolean", "default": False},
                    "timeout_sec": {"type": "number", "default": 900},
                },
            },
            handler=_switch_workload,
        ),
        ToolSpec(
            name="studio_list_comfy_models",
            description="List installed ComfyUI weights and GDrive-cached models on a runtime.",
            read_only=True,
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {"runtime_id": {"type": "string"}},
            },
            handler=_list_comfy_models,
        ),
        ToolSpec(
            name="studio_analyze_and_stage_comfy_models",
            description=(
                "Analyze a ComfyUI workflow for missing weights and stage available ones from "
                "Google Drive API v3 (zero rclone) onto local NVMe SSD."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id", "workflow_json"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "workflow_json": {"type": "object"},
                    "stage_from_gdrive": {"type": "boolean", "default": True},
                    "download_missing": {"type": "boolean", "default": False},
                },
            },
            handler=_analyze_and_stage_comfy_models,
        ),
        ToolSpec(
            name="studio_get_runtime_notebook",
            description="Inspect all notebook cells and GDrive sync state on a Colab runtime.",
            read_only=True,
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {"runtime_id": {"type": "string"}},
            },
            handler=_get_runtime_notebook,
        ),
        ToolSpec(
            name="studio_run_safe_python",
            description=(
                "Execute custom Python on an idle Colab runtime's CPU/RAM/GPU via cell_custom "
                "(strictly guarded against rclone/FUSE/external tunnels) and optionally sync "
                "/content/outputs back to the VPS Asset Library."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id", "code"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "code": {"type": "string"},
                    "cell_id": {"type": "string", "default": "cell_custom"},
                    "timeout_sec": {"type": "number", "default": 180},
                    "save_cell": {"type": "boolean", "default": False},
                    "sync_outputs": {"type": "boolean", "default": True},
                    "sync_drive": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Immediately flush workspace/outputs/training/state to Google Drive "
                            "after execution succeeds."
                        ),
                    },
                },
            },
            handler=_run_safe_python,
        ),
        ToolSpec(
            name="studio_mount_drive",
            description=(
                "Attach or initialize pure-Python Google Drive API v3 cold/hot warehouse "
                "(zero rclone / zero FUSE) on a ready Colab runtime."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "gdrive_folder": {"type": "string"},
                    "gdrive_sync_dirs": {"type": "array", "items": {"type": "string"}},
                },
            },
            handler=_mount_drive,
        ),
        ToolSpec(
            name="studio_sync_drive_now",
            description=(
                "Immediately flush Colab NVMe hot dirs (outputs, workspace, training, state, "
                "comfy_user, and optionally models) to Google Drive via pure-Python Drive API v3."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "include_models": {
                        "type": "boolean",
                        "default": False,
                        "description": "Also flush queued Hugging Face / GGUF model backups.",
                    },
                },
            },
            handler=_sync_drive_now,
        ),
        ToolSpec(
            name="studio_save_checkpoint",
            description=(
                "Atomically persist a structured task progress JSON checkpoint under "
                "/content/state/agent_checkpoints/<task_id>.json and flush it to Google Drive "
                "so multi-step jobs survive Colab VM restarts or auto_respawn."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id", "task_id", "state"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "task_id": {
                        "type": "string",
                        "description": "Safe checkpoint slug ([A-Za-z0-9._-], max 64 chars).",
                    },
                    "state": {
                        "type": "object",
                        "description": "Arbitrary JSON progress object to persist.",
                    },
                    "sync_to_drive": {"type": "boolean", "default": True},
                },
            },
            handler=_save_checkpoint,
        ),
        ToolSpec(
            name="studio_load_checkpoint",
            description=(
                "Load a persisted task progress JSON checkpoint from Colab state "
                "(auto-pulling from Google Drive API v3 cold storage after a VM respawn)."
            ),
            read_only=True,
            input_schema={
                "type": "object",
                "required": ["runtime_id", "task_id"],
                "properties": {
                    "runtime_id": {"type": "string"},
                    "task_id": {"type": "string"},
                },
            },
            handler=_load_checkpoint,
        ),
        ToolSpec(
            name="studio_list_assets",
            description="Browse generated and synced assets in the VPS Studio Asset Library.",
            read_only=True,
            input_schema={
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "category": {"type": "string"},
                    "media_type": {"type": "string"},
                    "limit": {"type": "integer", "default": 20},
                    "offset": {"type": "integer", "default": 0},
                },
            },
            handler=_list_assets,
        ),
        ToolSpec(
            name="studio_sync_runtime_outputs",
            description=(
                "Immediately pull new /content/outputs files from a Colab runtime into VPS assets."
            ),
            input_schema={
                "type": "object",
                "required": ["runtime_id"],
                "properties": {"runtime_id": {"type": "string"}},
            },
            handler=_sync_runtime_outputs,
        ),
    ]
