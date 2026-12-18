"""Admin router and lifespan wiring for Colab GPU runtimes, quota, orphans, and emergency stop."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any, cast

from fastapi import APIRouter, Depends, FastAPI, Request

from app import schemas
from app.auth.deps import AuthPrincipal, require_permission
from app.colab.driver import Clock, ColabDriver, SystemClock
from app.colab.manager import RuntimeManager
from app.colab.mock_driver import MockColabDriver
from app.colab.real_driver import RealColabDriver
from app.config import Settings
from app.db.database import Database
from app.events import EventBus

router = APIRouter(prefix="/api/admin", tags=["runtimes"])
_READ = Depends(require_permission("fleet:read"))
_LAUNCH = Depends(require_permission("fleet:launch"))
_STOP = Depends(require_permission("fleet:stop"))

class RuntimeListResponse(schemas.StudioModel):
    items: list[schemas.RuntimeDTO]

class OrphanListResponse(schemas.StudioModel):
    orphans: list[schemas.OrphanSessionDTO]
    orphan_count: int

class OrphanActionResponse(schemas.StudioModel):
    orphans: list[schemas.OrphanSessionDTO]
    orphan_count: int
    reaped_count: int
    message: str

class RuntimePruneResponse(schemas.StudioModel):
    deleted_count: int
    deleted_runtime_ids: list[str]

class RuntimeDeleteRecordResponse(schemas.StudioModel):
    deleted: bool
    runtime_id: str

class EmergencyStopResponse(schemas.StudioModel):
    stopped_count: int
    stopped_runtime_ids: list[str]
    active_burn_rate_cu_hr: float
    remaining_burn_rate_cu_hr: float
    orphans: list[schemas.OrphanSessionDTO]
    orphan_count: int
    verified_zero_burn: bool
    message: str

def _mgr(request: Request) -> RuntimeManager:
    return cast(RuntimeManager, request.app.state.runtime_manager)

def register_lifespan(app: FastAPI) -> None:
    """Register startup & shutdown hooks attaching app.state.runtime_manager cleanly."""

    async def _startup(application: FastAPI) -> None:
        settings = cast(Settings, application.state.settings)
        existing_driver = getattr(application.state, "colab_driver", None)
        driver: ColabDriver = (
            cast(ColabDriver, existing_driver) if existing_driver is not None
            else RealColabDriver(
                colab_cli_bin=settings.colab_cli_bin,
                colab_config_path=settings.colab_config_path,
            ) if settings.driver_mode == "real" else MockColabDriver()
        )
        clock_obj = getattr(application.state, "clock", None)
        clock: Clock = cast(Clock, clock_obj) if clock_obj is not None else SystemClock()
        inline_raw = getattr(application.state, "inline_lifecycle", None)
        inline_lifecycle = bool(inline_raw) if inline_raw is not None else None

        async def _cancel_jobs() -> int:
            total = 0
            for attr, method in (
                ("job_queue", "cancel_all_active_jobs"),
                ("workflow_runner", "cancel_all_active_runs"),
            ):
                fn = getattr(getattr(application.state, attr, None), method, None)
                if callable(fn):
                    res = await cast(Callable[[], Awaitable[Any]], fn)()
                    if isinstance(res, int):
                        total += res
            return total

        existing_mgr = getattr(application.state, "runtime_manager", None)
        if isinstance(existing_mgr, RuntimeManager):
            manager = existing_mgr
        else:
            kwargs: dict[str, Any] = {
                "db": cast(Database, application.state.db), "settings": settings,
                "event_bus": cast(EventBus, application.state.event_bus), "driver": driver,
                "clock": clock, "cancel_jobs_callback": _cancel_jobs,
                "inline_lifecycle": inline_lifecycle,
                "asset_store_getter": lambda: getattr(
                    application.state, "studio_asset_store", None
                ),
                "notebook_store_getter": lambda: getattr(
                    application.state, "notebook_store", None
                ),
            }
            if "session_secret" in inspect.signature(RuntimeManager.__init__).parameters:
                secret = getattr(application.state, "session_secret", "") or settings.session_secret
                kwargs["session_secret"] = str(secret)
            manager = RuntimeManager(**kwargs)
            application.state.runtime_manager = manager
        application.state.colab_driver = driver
        await manager.start()

    async def _shutdown(application: FastAPI) -> None:
        manager = getattr(application.state, "runtime_manager", None)
        if isinstance(manager, RuntimeManager):
            await manager.shutdown()

    for attr, fn in (("startup_hooks", _startup), ("shutdown_hooks", _shutdown)):
        hooks = getattr(app.state, attr, None)
        if isinstance(hooks, list):
            hooks.append(fn)

@router.get("/runtimes", response_model=RuntimeListResponse)
async def list_runtimes(request: Request, _: AuthPrincipal = _READ) -> RuntimeListResponse:
    return RuntimeListResponse(items=await _mgr(request).list_runtimes())

@router.post("/runtimes", status_code=201, response_model=schemas.RuntimeDTO)
async def launch_runtime(
    body: schemas.RuntimeLaunchRequest, request: Request, _: AuthPrincipal = _LAUNCH
) -> schemas.RuntimeDTO:
    return await _mgr(request).launch_runtime(body)

@router.post("/runtimes/{runtime_id}/stop", response_model=schemas.RuntimeDTO)
async def stop_runtime_post(
    runtime_id: str, request: Request, _: AuthPrincipal = _STOP
) -> schemas.RuntimeDTO:
    return await _mgr(request).stop_runtime(runtime_id, reason="admin_requested")

@router.delete("/runtimes/{runtime_id}", response_model=schemas.RuntimeDTO)
async def stop_runtime_delete(
    runtime_id: str, request: Request, _: AuthPrincipal = _STOP
) -> schemas.RuntimeDTO:
    return await _mgr(request).stop_runtime(runtime_id, reason="admin_requested")

@router.post("/runtimes/prune", response_model=RuntimePruneResponse)
async def prune_inactive_runtimes(
    request: Request, _: AuthPrincipal = _STOP
) -> RuntimePruneResponse:
    return RuntimePruneResponse.model_validate(await _mgr(request).prune_inactive_runtimes())

@router.delete("/runtimes/{runtime_id}/record", response_model=RuntimeDeleteRecordResponse)
async def delete_runtime_record(
    runtime_id: str, request: Request, _: AuthPrincipal = _STOP
) -> RuntimeDeleteRecordResponse:
    return RuntimeDeleteRecordResponse.model_validate(
        await _mgr(request).delete_runtime_record(runtime_id)
    )

@router.get("/runtimes/{runtime_id}/comfy-models", response_model=schemas.RuntimeComfyModelsDTO)
async def get_runtime_comfy_models(
    runtime_id: str, request: Request, _: AuthPrincipal = _READ
) -> schemas.RuntimeComfyModelsDTO:
    return await _mgr(request).get_runtime_comfy_models(runtime_id)

@router.post(
    "/runtimes/{runtime_id}/comfy-models/analyze-workflow",
    response_model=schemas.WorkflowAnalyzeResponseDTO,
)
async def analyze_runtime_comfy_workflow(
    runtime_id: str, body: schemas.WorkflowAnalyzeRequest, request: Request,
    _: AuthPrincipal = _READ,
) -> schemas.WorkflowAnalyzeResponseDTO:
    return await _mgr(request).analyze_runtime_workflow(runtime_id, body.workflow_json)

@router.post(
    "/runtimes/{runtime_id}/comfy-models/download",
    status_code=202, response_model=schemas.RuntimeModelDownloadResponseDTO,
)
async def download_runtime_comfy_models(
    runtime_id: str, body: schemas.RuntimeModelDownloadRequest, request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeModelDownloadResponseDTO:
    return await _mgr(request).trigger_runtime_model_downloads(runtime_id, body)


@router.post(
    "/runtimes/{runtime_id}/comfy-models/stage-local",
    status_code=202, response_model=schemas.RuntimeModelStageResponseDTO,
)
async def stage_runtime_comfy_models_local(
    runtime_id: str, body: schemas.RuntimeModelStageRequest, request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeModelStageResponseDTO:
    return await _mgr(request).stage_runtime_models_to_local(runtime_id, body)


@router.post(
    "/runtimes/{runtime_id}/vram/unload",
    response_model=schemas.RuntimeVramUnloadResponseDTO,
)
async def unload_runtime_vram(
    runtime_id: str,
    body: schemas.RuntimeVramUnloadRequest,
    request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeVramUnloadResponseDTO:
    return await _mgr(request).unload_runtime_vram(runtime_id, body)


@router.post(
    "/runtimes/{runtime_id}/llm/warmup",
    response_model=schemas.RuntimeLlmWarmupResponseDTO,
)
async def warmup_runtime_llm(
    runtime_id: str,
    body: schemas.RuntimeLlmWarmupRequest,
    request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeLlmWarmupResponseDTO:
    return await _mgr(request).warmup_runtime_llm(runtime_id, body)


@router.patch(
    "/runtimes/{runtime_id}/models",
    response_model=schemas.RuntimeDTO,
)
async def update_runtime_models(
    runtime_id: str,
    body: schemas.RuntimeModelsPatchRequest,
    request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeDTO:
    return await _mgr(request).update_runtime_models(runtime_id, body)


@router.post(
    "/runtimes/{runtime_id}/exec-safe-python",
    response_model=schemas.RuntimeSafeExecResponseDTO,
)
async def exec_safe_python_on_runtime(
    runtime_id: str,
    body: schemas.RuntimeSafeExecRequest,
    request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeSafeExecResponseDTO:
    return await _mgr(request).exec_safe_python_on_runtime(runtime_id, body)

@router.get("/quota", response_model=schemas.QuotaUsageDTO)
async def get_quota(request: Request, _: AuthPrincipal = _READ) -> schemas.QuotaUsageDTO:
    return await _mgr(request).get_quota_usage()


@router.post("/quota/refresh", response_model=schemas.QuotaUsageDTO)
async def refresh_quota(request: Request, _: AuthPrincipal = _READ) -> schemas.QuotaUsageDTO:
    return await _mgr(request).get_quota_usage(refresh_account=True)

@router.get("/orphans", response_model=OrphanListResponse)
async def list_orphans(request: Request, _: AuthPrincipal = _READ) -> OrphanListResponse:
    orphans = await _mgr(request).detect_orphans_readonly()
    return OrphanListResponse(orphans=orphans, orphan_count=len(orphans))

@router.post("/orphans/scan", response_model=OrphanActionResponse)
async def scan_orphans(request: Request, _: AuthPrincipal = _READ) -> OrphanActionResponse:
    orphans, _reaped = await _mgr(request).scan_orphans(reap=False)
    msg = (
        f"Detected {len(orphans)} orphan remote session(s)." if orphans
        else "No orphan remote sessions detected."
    )
    return OrphanActionResponse(
        orphans=orphans, orphan_count=len(orphans), reaped_count=0, message=msg
    )

@router.post("/orphans/reap", response_model=OrphanActionResponse)
@router.post("/runtimes/reap-orphans", response_model=OrphanActionResponse)
async def reap_orphans(request: Request, _: AuthPrincipal = _STOP) -> OrphanActionResponse:
    orphans, reaped = await _mgr(request).scan_orphans(reap=True)
    rem = sum(1 for i in orphans if not i.reaped)
    msg = (
        f"Reaped {reaped} orphan session(s); {rem} remaining." if orphans
        else "No orphan remote sessions to reap."
    )
    return OrphanActionResponse(orphans=orphans, orphan_count=rem, reaped_count=reaped, message=msg)

@router.post("/orphans/{endpoint_id}/adopt", status_code=201, response_model=schemas.RuntimeDTO)
async def adopt_orphan(
    endpoint_id: str,
    body: schemas.OrphanAdoptRequest,
    request: Request,
    _: AuthPrincipal = _LAUNCH,
) -> schemas.RuntimeDTO:
    return await _mgr(request).adopt_orphan(endpoint_id, body)


@router.post("/emergency-stop", response_model=EmergencyStopResponse)
async def emergency_stop(request: Request, _: AuthPrincipal = _STOP) -> EmergencyStopResponse:
    return EmergencyStopResponse.model_validate(await _mgr(request).emergency_stop_all())
