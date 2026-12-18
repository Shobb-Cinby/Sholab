"""Frozen shared Pydantic v2 DTOs and enums for Colab Model Studio."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

GpuType = Literal["T4", "L4", "A100", "G4", "H100"]
GpuRateKey = Literal["T4", "L4", "A100", "A100-40GB", "A100-80GB", "G4", "H100"]
RuntimeStatus = Literal["provisioning", "bootstrapping", "ready", "stopping", "stopped", "error"]
JobKind = Literal["image", "video", "audio", "chat"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "canceled"]
ApiKeyStatus = Literal["active", "expired", "revoked"]
KeepAlivePolicy = Literal["idle_reap", "manual_sticky", "auto_respawn"]
ProvisionRetryMode = Literal["fixed_count", "until_success"]
InstanceMode = Literal["single", "multi", "standalone_comfy"]
LaunchMode = Literal["standard", "notebook"]
NotebookCellType = Literal["code", "markdown"]
NotebookCellKind = Literal["gdrive_mount", "env_setup", "comfyui", "llm", "tts", "custom"]
GDriveSyncDir = Literal[
    "outputs", "workspace", "comfy_user", "models", "hf_cache", "custom_nodes"
]
DriveMountStatus = Literal[
    "disabled", "pending", "mounting", "auth_required", "mounted", "error"
]
DriveSyncMode = Literal["gdrive_api", "colab_native_sync", "colab_native", "disabled"]
DEFAULT_GDRIVE_SYNC_DIRS: tuple[GDriveSyncDir, ...] = (
    "outputs", "workspace", "comfy_user", "models", "hf_cache", "custom_nodes",
)
ComfyModelSubdir = Literal[
    "checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
    "controlnet", "upscale_models", "audio_encoders", "clip_vision",
    "ultralytics/bbox", "ultralytics/segm", "sams", "background_removal",
]
WorkflowModelSourceOrigin = Literal[
    "workflow", "catalog", "builtin_index", "comfy_manager", "huggingface", "civitai"
]
UserRole = Literal["owner", "admin", "operator", "viewer"]
SubAccountRole = Literal["admin", "operator", "viewer"]
Permission = Literal[
    "fleet:read", "fleet:launch", "fleet:stop", "playground:use",
    "keys:manage", "settings:manage", "users:manage",
]
ALL_PERMISSIONS: tuple[Permission, ...] = (
    "fleet:read", "fleet:launch", "fleet:stop", "playground:use",
    "keys:manage", "settings:manage", "users:manage",
)
ROLE_DEFAULT_PERMISSIONS: dict[UserRole, tuple[Permission, ...]] = {
    "owner": ALL_PERMISSIONS,
    "admin": ALL_PERMISSIONS,
    "operator": ("fleet:read", "fleet:launch", "fleet:stop", "playground:use"),
    "viewer": ("fleet:read", "playground:use"),
}
ACTIVE_RUNTIME_STATUSES: tuple[RuntimeStatus, ...] = (
    "provisioning", "bootstrapping", "ready", "stopping",
)


class StudioModel(BaseModel):
    """Base DTO with ORM/row attribute support."""

    model_config = ConfigDict(from_attributes=True)


class RuntimeTelemetryDTO(StudioModel):
    gpu_util_pct: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_power_limit_w: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    cpu_util_pct: float | None = None
    cpu_cores: int | None = None
    disk_used_gb: float | None = None
    disk_total_gb: float | None = None
    disk_free_gb: float | None = None
    models_disk_gb: float | None = None
    queue_running: int = 0
    queue_pending: int = 0
    source: Literal["bridge", "comfy_system_stats", "llm_worker", "tts_worker", "mock"] = "bridge"
    collected_at: str


StartupStepStatus = Literal["pending", "active", "done", "warning", "error"]


class RuntimeStartupStepDTO(StudioModel):
    key: str
    label: str
    status: StartupStepStatus = "pending"
    detail: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class RuntimeProgressDTO(StudioModel):
    phase: str
    label: str
    detail: str | None = None
    step_index: int = 0
    step_total: int = 0
    started_at: str
    updated_at: str
    recent_logs: list[str] = Field(default_factory=list)
    steps: list[RuntimeStartupStepDTO] = Field(default_factory=list)


class RuntimeDTO(StudioModel):
    id: str
    label: str | None = None
    gpu_type: GpuType
    gpu_variant: str | None = None
    gpu_model_name: str | None = None
    requested_gpu_type: GpuType | None = None
    high_mem: bool = False
    status: RuntimeStatus
    models: list[str] = Field(default_factory=list)
    endpoint_id: str | None = None
    comfy_local_port: int | None = None
    tts_local_port: int | None = None
    llm_local_port: int | None = None
    idle_timeout_sec: int = 1800
    hard_ceiling_sec: int = 14400
    last_activity_at: str
    created_at: str
    updated_at: str
    stopped_at: str | None = None
    error_message: str | None = None
    generation: int = 1
    cu_per_hour: float = 0.0
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    idle_remaining_sec: int | None = None
    direct_endpoint_url: str | None = None
    comfy_url: str | None = None
    keep_alive_policy: KeepAlivePolicy = "idle_reap"
    warmup_models: bool = True
    respawn_count: int = 0
    consecutive_failures: int = 0
    max_daily_respawns: int = 3
    min_balance_cu_floor: float = 200.0
    instance_mode: InstanceMode = "single"
    provision_retry_mode: ProvisionRetryMode = "fixed_count"
    provision_max_retries: int = 10
    provision_retry_interval_sec: int = 15
    provision_attempt: int = 0
    provision_next_retry_at: str | None = None
    provision_last_error: str | None = None
    launch_mode: LaunchMode = "standard"
    notebook_id: str | None = None
    gdrive_enabled: bool = False
    gdrive_folder: str = "ColabStudio"
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True
    drive_mount_status: DriveMountStatus = "disabled"
    drive_auth_url: str | None = None
    drive_error_message: str | None = None
    colab_web_url: str | None = None
    synced_output_count: int = 0
    ssh_available: bool = True
    inflight_requests: int = 0
    telemetry: RuntimeTelemetryDTO | None = None
    startup_progress: RuntimeProgressDTO | None = None


class NotebookCellDTO(StudioModel):
    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    title: str = Field(..., min_length=1, max_length=120)
    cell_type: NotebookCellType = "code"
    kind: NotebookCellKind = "custom"
    enabled: bool = True
    code: str = ""


class RuntimeLaunchRequest(StudioModel):
    gpu_type: GpuType
    models: list[str] = Field(default_factory=list)
    label: str | None = None
    idle_timeout_sec: int = Field(default=1800, ge=60, le=14400)
    high_mem: bool = False
    allow_fallback: bool = False
    keep_alive_policy: KeepAlivePolicy = "idle_reap"
    warmup_models: bool = True
    max_daily_respawns: int = Field(default=3, ge=0, le=10)
    min_balance_cu_floor: float = Field(default=200.0, ge=0.0, le=100000.0)
    instance_mode: InstanceMode | None = None
    provision_retry_mode: ProvisionRetryMode | None = None
    provision_max_retries: int | None = Field(default=None, ge=0, le=500)
    provision_retry_interval_sec: int | None = Field(default=None, ge=5, le=120)
    launch_mode: LaunchMode = "standard"
    notebook_id: str | None = Field(default=None, max_length=64)
    notebook_cells: list[NotebookCellDTO] | None = None
    gdrive_enabled: bool = False
    gdrive_folder: str = Field(default="ColabStudio", max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True

    @model_validator(mode="after")
    def _validate_mode_and_models(self) -> RuntimeLaunchRequest:
        if self.instance_mode == "standalone_comfy":
            if self.models:
                raise ValueError("standalone_comfy mode requires an empty models list")
            self.warmup_models = False
        elif self.launch_mode != "notebook" and not self.models:
            raise ValueError(
                "At least one model must be selected unless instance_mode='standalone_comfy'"
            )
        return self


AccountStatus = Literal["ok", "auth_error", "error", "mock"]


class QuotaUsageDTO(StudioModel):
    balance_cu: float | None = None
    active_burn_rate_cu_hr: float = 0.0
    active_gpu_count: int = 0
    max_concurrent_gpus: int = 5
    orphan_count: int = 0
    driver_mode: Literal["mock", "real"] = "mock"
    updated_at: str
    account_status: AccountStatus = "ok"
    account_email: str | None = None
    account_error: str | None = None
    active_assignments: int | None = None


class OrphanSessionDTO(StudioModel):
    endpoint_id: str
    gpu_type: str | None = None
    created_at: str | None = None
    reason: str = "untracked_remote_session"
    reaped: bool = False


class OrphanAdoptRequest(StudioModel):
    label: str | None = Field(default=None, max_length=120)
    models: list[str] = Field(default_factory=list, max_length=16)
    engines: list[Literal["comfyui", "tts", "llm"]] = Field(default_factory=list, max_length=3)
    attach_only: bool = False
    warmup_models: bool = True
    idle_timeout_sec: int = Field(default=1800, ge=60, le=14400)
    keep_alive_policy: KeepAlivePolicy = "idle_reap"
    max_daily_respawns: int = Field(default=3, ge=0, le=20)
    min_balance_cu_floor: float = Field(default=200.0, ge=0.0, le=100000.0)
    launch_mode: LaunchMode = "standard"
    notebook_id: str | None = Field(default=None, max_length=64)
    notebook_cells: list[NotebookCellDTO] | None = None
    gdrive_enabled: bool = False
    gdrive_folder: str = Field(default="ColabStudio", max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True
    run_cells_on_adopt: bool = False


GpuRateSource = Literal["reference", "calibrated", "custom"]


class GpuVariantProfileDTO(StudioModel):
    variant_id: GpuRateKey
    display_name: str
    vram_gb: float
    safety_headroom_gb: float = 4.0
    cu_per_hour: float
    default_cu_per_hour: float | None = None
    cu_rate_source: GpuRateSource = "reference"
    cu_rate_updated_at: str | None = None


class GpuProfileDTO(StudioModel):
    gpu_type: GpuType
    display_name: str
    vram_gb: float
    safety_headroom_gb: float = 4.0
    cu_per_hour: float
    default_cu_per_hour: float | None = None
    cu_rate_source: GpuRateSource = "reference"
    cu_rate_updated_at: str | None = None
    supports_cohost: bool = False
    high_cost: bool = False
    notes: str = ""
    variants: list[GpuVariantProfileDTO] = Field(default_factory=list)


class GpuRatesUpdateRequest(StudioModel):
    rates: dict[GpuRateKey, float | None] = Field(..., min_length=1)


class HfWeightFileDTO(StudioModel):
    repo_id: str = Field(..., min_length=3, max_length=200)
    filename: str = Field(..., min_length=1, max_length=300)
    target_subdir: ComfyModelSubdir = "diffusion_models"
    local_name: str | None = Field(default=None, max_length=200)


class ComfyNodeSpecDTO(StudioModel):
    repo_url: str = Field(..., min_length=12, max_length=300)
    name: str | None = Field(default=None, max_length=120)
    install_requirements: bool = True


class ModelSpecDTO(StudioModel):
    id: str
    display_name: str
    kind: JobKind
    engine: Literal["comfyui", "tts", "llm"] = "comfyui"
    precision: str
    vram_gb: float
    cold_start_eta_sec: int
    compatible_gpus: list[GpuType]
    license_name: str
    license_tier: Literal["permissive", "non_commercial", "restricted"] = "permissive"
    license_warning: str | None = None
    description: str = ""
    default_params: dict[str, Any] = Field(default_factory=dict)
    source: Literal["builtin", "custom"] = "builtin"
    hf_repo: str | None = None
    release_date: str | None = None
    tags: list[str] = Field(default_factory=list)
    comfy_workflow_template: str | None = None
    comfy_workflow_json: dict[str, Any] | None = None
    hf_files: list[HfWeightFileDTO] = Field(default_factory=list)
    custom_nodes: list[ComfyNodeSpecDTO] = Field(default_factory=list)


class ModelComfyConfigRequest(StudioModel):
    comfy_workflow_json: dict[str, Any] | None = None
    custom_nodes: list[ComfyNodeSpecDTO] = Field(default_factory=list, max_length=30)
    hf_files: list[HfWeightFileDTO] = Field(default_factory=list, max_length=30)


class CatalogResponseDTO(StudioModel):
    gpus: list[GpuProfileDTO]
    models: list[ModelSpecDTO]


class CatalogImportRequest(StudioModel):
    models: list[ModelSpecDTO] = Field(..., min_length=1, max_length=100)


class CatalogImportResponseDTO(StudioModel):
    imported_count: int
    model_ids: list[str]
    catalog: CatalogResponseDTO


TrackerAutoImportPolicy = Literal["manual_review", "auto_safe_only", "auto_all"]
TrackerReadiness = Literal["native_ready", "needs_custom_node", "needs_adapter", "unknown"]
TrackerItemStatus = Literal["new", "imported", "dismissed"]


class TrackerSyncConfigDTO(StudioModel):
    enabled: bool = False
    doc_id: str = ""
    sync_hour_utc: int = Field(default=1, ge=0, le=23)
    auto_import_policy: TrackerAutoImportPolicy = "auto_safe_only"
    last_synced_at: str | None = None
    last_content_sha256: str | None = None
    last_error: str | None = None
    last_total_parsed: int = 0
    last_new_count: int = 0
    last_auto_imported_count: int = 0


class TrackerSyncConfigUpdateRequest(StudioModel):
    enabled: bool | None = None
    doc_id: str | None = Field(default=None, min_length=10, max_length=300)
    sync_hour_utc: int | None = Field(default=None, ge=0, le=23)
    auto_import_policy: TrackerAutoImportPolicy | None = None


class TrackerFeedItemDTO(StudioModel):
    id: str
    report_date: str
    display_name: str
    hf_repo: str | None = None
    repo_url: str | None = None
    kind: JobKind
    engine: Literal["comfyui", "tts", "llm"]
    precision: str
    vram_gb: float
    license_name: str
    license_tier: Literal["permissive", "non_commercial", "restricted"]
    license_warning: str | None = None
    readiness: TrackerReadiness = "unknown"
    highlights: str = ""
    status: TrackerItemStatus = "new"
    in_catalog: bool = False
    first_seen_at: str
    last_seen_at: str
    imported_at: str | None = None
    suggested_spec: ModelSpecDTO


class TrackerFeedResponseDTO(StudioModel):
    config: TrackerSyncConfigDTO
    items: list[TrackerFeedItemDTO] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class TrackerSyncResultDTO(StudioModel):
    unchanged: bool = False
    total_parsed: int = 0
    new_count: int = 0
    auto_imported_ids: list[str] = Field(default_factory=list)
    config: TrackerSyncConfigDTO
    catalog: CatalogResponseDTO


class TrackerItemActionResponseDTO(StudioModel):
    item: TrackerFeedItemDTO
    catalog: CatalogResponseDTO | None = None


class HfModelSearchItemDTO(StudioModel):
    repo_id: str
    pipeline_tag: str | None = None
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    last_modified: str | None = None
    tags: list[str] = Field(default_factory=list)
    suggested_spec: ModelSpecDTO


class HfModelSearchResponseDTO(StudioModel):
    query: str
    items: list[HfModelSearchItemDTO] = Field(default_factory=list)


def _normalize_scope_id_list(v: list[str] | None) -> list[str] | None:
    if v is None:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw in v:
        item = raw.strip()
        if not item:
            raise ValueError("Scope ID entries must not be empty")
        if len(item) > 128 or any(ch.isspace() or ord(ch) < 32 for ch in item):
            raise ValueError(f"Invalid scope ID: {item!r}")
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class ApiKeyDTO(StudioModel):
    id: str
    name: str
    key_prefix: str
    rpm_limit: int
    created_at: str
    last_used_at: str | None = None
    expires_at: str | None = None
    revoked_at: str | None = None
    status: ApiKeyStatus = "active"
    is_active: bool = True
    allowed_runtime_ids: list[str] | None = None
    allowed_models: list[str] | None = None
    allowed_workflows: list[str] | None = None
    is_scoped: bool = False


class ApiKeyCreateRequest(StudioModel):
    name: str = Field(..., min_length=1, max_length=100)
    rpm_limit: int = Field(default=60, ge=1, le=6000)
    expires_in_hours: int | None = Field(default=None, ge=1, le=87600)
    allowed_runtime_ids: list[str] | None = Field(default=None, max_length=200)
    allowed_models: list[str] | None = Field(default=None, max_length=200)
    allowed_workflows: list[str] | None = Field(default=None, max_length=200)

    @field_validator("allowed_runtime_ids", "allowed_models", "allowed_workflows")
    @classmethod
    def _validate_scope_lists(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_scope_id_list(v)


class ApiKeyUpdateRequest(StudioModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    rpm_limit: int | None = Field(default=None, ge=1, le=6000)
    expires_in_hours: int | None = Field(default=None, ge=1, le=87600)
    allowed_runtime_ids: list[str] | None = Field(default=None, max_length=200)
    allowed_models: list[str] | None = Field(default=None, max_length=200)
    allowed_workflows: list[str] | None = Field(default=None, max_length=200)

    @field_validator("allowed_runtime_ids", "allowed_models", "allowed_workflows")
    @classmethod
    def _validate_scope_lists(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_scope_id_list(v)


class ApiKeyCreateResponseDTO(StudioModel):
    key: ApiKeyDTO
    plaintext_key: str


class ApiKeyDeleteResponseDTO(StudioModel):
    deleted: bool
    id: str


class ApiKeyPruneResponseDTO(StudioModel):
    deleted_count: int
    deleted_ids: list[str]


class JobDTO(StudioModel):
    id: str
    kind: JobKind
    model_id: str
    runtime_id: str | None = None
    api_key_id: str | None = None
    status: JobStatus
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    prompt: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    artifact_id: str | None = None
    download_url: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class ArtifactDTO(StudioModel):
    id: str
    job_id: str
    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    storage_path: str
    created_at: str
    expires_at: str


class AdminSettingsDTO(StudioModel):
    max_concurrent_gpus: int = Field(..., ge=1, le=10)
    default_idle_timeout_sec: int = Field(..., ge=60, le=14400)
    hard_session_ceiling_sec: int = Field(..., ge=300, le=43200)
    default_provision_retry_mode: ProvisionRetryMode = "fixed_count"
    default_provision_max_retries: int = Field(default=10, ge=0, le=500)
    default_provision_retry_interval_sec: int = Field(default=15, ge=5, le=120)
    driver_mode: Literal["mock", "real"] = "mock"
    public_base_url: str = "http://127.0.0.1:39180"


class AdminSettingsPatchRequest(StudioModel):
    max_concurrent_gpus: int | None = Field(default=None, ge=1, le=10)
    default_idle_timeout_sec: int | None = Field(default=None, ge=60, le=14400)
    hard_session_ceiling_sec: int | None = Field(default=None, ge=300, le=43200)
    default_provision_retry_mode: ProvisionRetryMode | None = None
    default_provision_max_retries: int | None = Field(default=None, ge=0, le=500)
    default_provision_retry_interval_sec: int | None = Field(default=None, ge=5, le=120)


class LoginRequest(StudioModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class AdminMeDTO(StudioModel):
    authenticated: bool
    username: str
    user_id: str | None = None
    display_name: str | None = None
    role: UserRole = "owner"
    permissions: list[Permission] = Field(default_factory=lambda: list(ALL_PERMISSIONS))
    settings: AdminSettingsDTO


class UserDTO(StudioModel):
    id: str
    username: str
    display_name: str | None = None
    role: UserRole
    permissions: list[Permission] = Field(default_factory=list)
    is_active: bool = True
    created_at: str
    updated_at: str
    last_login_at: str | None = None


class UserCreateRequest(StudioModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]{3,64}$")
    display_name: str | None = Field(default=None, max_length=100)
    password: str = Field(..., min_length=8, max_length=256)
    role: SubAccountRole = "operator"
    permissions: list[Permission] | None = None


class UserUpdateRequest(StudioModel):
    display_name: str | None = Field(default=None, max_length=100)
    role: SubAccountRole | None = None
    permissions: list[Permission] | None = None
    is_active: bool | None = None
    new_password: str | None = Field(default=None, min_length=8, max_length=256)


class ChangePasswordRequest(StudioModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)


class HealthzDTO(StudioModel):
    status: Literal["ok"] = "ok"
    driver_mode: Literal["mock", "real"]
    db_ok: bool
    version: str


class EventRecordDTO(StudioModel):
    id: int
    event_type: str
    runtime_id: str | None = None
    job_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


InstalledModelStorageLocation = Literal["local", "gdrive"]
ModelStorageLocation = Literal["local", "gdrive", "missing"]


class InstalledModelFileDTO(StudioModel):
    filename: str
    size_bytes: int = 0
    storage_location: InstalledModelStorageLocation = "local"
    gdrive_backed: bool = False


class ComfyDownloadTaskDTO(StudioModel):
    task_id: str
    filename: str
    target_subdir: ComfyModelSubdir
    source: Literal["huggingface", "url", "gdrive_stage"]
    status: Literal["queued", "downloading", "completed", "failed"]
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    progress: float = 0.0
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class RuntimeComfyModelsDTO(StudioModel):
    runtime_id: str
    bridge_available: bool = True
    models_on_gdrive: bool = False
    disk_free_gb: float | None = None
    models_disk_gb: float | None = None
    folders: dict[str, list[InstalledModelFileDTO]] = Field(default_factory=dict)
    downloads: list[ComfyDownloadTaskDTO] = Field(default_factory=list)


class WorkflowModelRequirementDTO(StudioModel):
    filename: str
    target_subdir: ComfyModelSubdir
    node_types: list[str] = Field(default_factory=list)
    url: str | None = None
    repo_id: str | None = None
    repo_filename: str | None = None
    source_origin: WorkflowModelSourceOrigin | None = None
    source_note: str | None = None
    installed: bool = False
    installed_in: str | None = None
    storage_location: ModelStorageLocation = "missing"
    size_bytes: int | None = None


class WorkflowAnalyzeRequest(StudioModel):
    workflow_json: dict[str, Any] = Field(
        ..., description="ComfyUI UI graph JSON or API prompt JSON."
    )


class WorkflowAnalyzeResponseDTO(StudioModel):
    runtime_id: str
    format: Literal["ui_graph", "api_prompt"]
    total_required: int = 0
    installed_count: int = 0
    local_count: int = 0
    gdrive_only_count: int = 0
    missing_count: int = 0
    models_on_gdrive: bool = False
    disk_free_gb: float | None = None
    requirements: list[WorkflowModelRequirementDTO] = Field(default_factory=list)


class RuntimeModelDownloadItemRequest(StudioModel):
    filename: str = Field(..., min_length=1, max_length=240)
    target_subdir: ComfyModelSubdir = "diffusion_models"
    repo_id: str | None = Field(default=None, max_length=200)
    repo_filename: str | None = Field(default=None, max_length=300)
    url: str | None = Field(default=None, max_length=2000)


class RuntimeModelDownloadRequest(StudioModel):
    items: list[RuntimeModelDownloadItemRequest] = Field(..., min_length=1, max_length=20)
    save_to_model_id: str | None = Field(default=None, max_length=64)


class RuntimeModelDownloadResponseDTO(StudioModel):
    runtime_id: str
    tasks: list[ComfyDownloadTaskDTO] = Field(default_factory=list)
    saved_to_model_id: str | None = None


class RuntimeModelStageItemRequest(StudioModel):
    filename: str = Field(..., min_length=1, max_length=240)
    target_subdir: ComfyModelSubdir = "diffusion_models"


class RuntimeModelStageRequest(StudioModel):
    items: list[RuntimeModelStageItemRequest] = Field(..., min_length=1, max_length=20)


class RuntimeModelStageResponseDTO(StudioModel):
    runtime_id: str
    tasks: list[ComfyDownloadTaskDTO] = Field(default_factory=list)


# General Workflow Studio & Persistent Studio Asset Library DTOs
WorkflowCategory = Literal[
    "compare", "image", "video", "audio", "av_pipeline", "comfy_api", "general"
]
WorkflowNodeType = Literal[
    "input_text", "input_asset", "prompt_transform", "generate_text", "generate_image",
    "generate_video", "generate_audio", "custom_comfy_api", "av_mux", "compare", "output",
]
WorkflowInputType = Literal[
    "text", "number", "select", "boolean", "asset_image", "asset_audio", "asset_video"
]
WorkflowRunStatus = Literal["queued", "running", "succeeded", "failed", "canceled"]
WorkflowStepStatus = Literal["pending", "running", "succeeded", "failed", "canceled", "skipped"]
AssetKind = Literal["image", "video", "audio"]
AssetSource = Literal["upload", "workflow_output", "playground_saved", "runtime_output"]
NsfwVisibility = Literal["hide", "all", "only"]
ASSET_PRESET_CATEGORIES: tuple[str, ...] = (
    "uncategorized",
    "character",
    "scene",
    "anime",
    "reference",
    "video_clip",
    "voice_audio",
    "commercial",
)


class StudioAssetDTO(StudioModel):
    id: str
    kind: AssetKind
    source: AssetSource = "upload"
    title: str = ""
    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    pinned: bool = False
    category: str = "uncategorized"
    is_nsfw: bool = False
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    workflow_id: str | None = None
    workflow_run_id: str | None = None
    step_id: str | None = None
    owner_user_id: str | None = None
    owner_username: str = "admin"
    content_url: str
    created_at: str
    updated_at: str


class StudioAssetPatchRequest(StudioModel):
    title: str | None = Field(default=None, max_length=160)
    pinned: bool | None = None
    category: str | None = Field(default=None, max_length=32)
    is_nsfw: bool | None = None
    tags: list[str] | None = Field(default=None, max_length=20)


class StudioAssetBatchDeleteRequest(StudioModel):
    asset_ids: list[str] = Field(..., min_length=1, max_length=200)
    force: bool = False


class StudioAssetBatchUpdateRequest(StudioModel):
    asset_ids: list[str] = Field(..., min_length=1, max_length=200)
    category: str | None = Field(default=None, max_length=32)
    is_nsfw: bool | None = None


class StudioAssetBatchDeleteSkippedDTO(StudioModel):
    asset_id: str
    code: str
    message: str


class StudioAssetQuotaDTO(StudioModel):
    used_bytes: int = 0
    quota_bytes: int = 0
    global_used_bytes: int = 0
    global_max_bytes: int = 0
    asset_count: int = 0
    pinned_count: int = 0
    nsfw_count: int = 0


class StudioAssetBatchDeleteResponseDTO(StudioModel):
    deleted_ids: list[str] = Field(default_factory=list)
    skipped: list[StudioAssetBatchDeleteSkippedDTO] = Field(default_factory=list)
    quota: StudioAssetQuotaDTO


class StudioAssetBatchUpdateResponseDTO(StudioModel):
    updated_ids: list[str] = Field(default_factory=list)
    skipped: list[StudioAssetBatchDeleteSkippedDTO] = Field(default_factory=list)
    quota: StudioAssetQuotaDTO


class StudioAssetNsfwScanRequest(StudioModel):
    dry_run: bool = False
    include_already_marked: bool = False


class StudioAssetNsfwScanMatchDTO(StudioModel):
    asset_id: str
    title: str
    matched_terms: list[str] = Field(default_factory=list)
    source: str
    already_nsfw: bool = False


class StudioAssetNsfwScanResponseDTO(StudioModel):
    scanned_count: int = 0
    flagged_ids: list[str] = Field(default_factory=list)
    skipped_manual_count: int = 0
    dry_run: bool = False
    matches: list[StudioAssetNsfwScanMatchDTO] = Field(default_factory=list)


class StudioAssetListResponseDTO(StudioModel):
    items: list[StudioAssetDTO] = Field(default_factory=list)
    total: int = 0
    quota: StudioAssetQuotaDTO
    categories: list[str] = Field(default_factory=list)
    category_counts: dict[str, int] = Field(default_factory=dict)


class WorkflowNodePositionDTO(StudioModel):
    x: float = 0.0
    y: float = 0.0


class WorkflowNodeDTO(StudioModel):
    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    type: WorkflowNodeType
    label: str = Field(..., min_length=1, max_length=120)
    position: WorkflowNodePositionDTO = Field(default_factory=WorkflowNodePositionDTO)
    model_id: str | None = Field(default=None, max_length=64)
    runtime_id: str | None = Field(default=None, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    comfy_workflow_json: dict[str, Any] | None = None
    param_bindings: dict[str, str] = Field(default_factory=dict)


class WorkflowEdgeDTO(StudioModel):
    id: str = Field(..., min_length=1, max_length=80)
    source: str = Field(..., min_length=1, max_length=64)
    source_handle: str = "output"
    target: str = Field(..., min_length=1, max_length=64)
    target_handle: str = "input"


class WorkflowInputFieldDTO(StudioModel):
    key: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_]{1,64}$")
    label: str = Field(..., min_length=1, max_length=120)
    type: WorkflowInputType = "text"
    required: bool = True
    default: Any = None
    placeholder: str | None = None
    options: list[str] = Field(default_factory=list)


class WorkflowSpecDTO(StudioModel):
    nodes: list[WorkflowNodeDTO] = Field(..., min_length=1, max_length=50)
    edges: list[WorkflowEdgeDTO] = Field(default_factory=list, max_length=150)
    inputs: list[WorkflowInputFieldDTO] = Field(default_factory=list, max_length=40)
    tags: list[str] = Field(default_factory=list, max_length=16)


class WorkflowDTO(StudioModel):
    id: str
    name: str
    description: str = ""
    category: WorkflowCategory = "general"
    version: int = 1
    is_builtin: bool = False
    is_published: bool = False
    is_hidden: bool = False
    owner_user_id: str | None = None
    owner_username: str = "system"
    spec: WorkflowSpecDTO
    required_models: list[str] = Field(default_factory=list)
    needs_comfy_runtime: bool = False
    needs_llm_runtime: bool = False
    needs_tts_runtime: bool = False
    created_at: str
    updated_at: str


class WorkflowCreateRequest(StudioModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    category: WorkflowCategory = "general"
    spec: WorkflowSpecDTO | None = None
    clone_from_id: str | None = Field(default=None, max_length=64)


class WorkflowUpdateRequest(StudioModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=600)
    category: WorkflowCategory | None = None
    spec: WorkflowSpecDTO | None = None


class WorkflowPublishRequest(StudioModel):
    is_published: bool


class WorkflowVisibilityRequest(StudioModel):
    is_hidden: bool


class WorkflowRunRequest(StudioModel):
    inputs: dict[str, Any] = Field(default_factory=dict)
    runtime_overrides: dict[str, str] = Field(default_factory=dict)
    save_outputs_to_assets: bool = True


class WorkflowStepRunDTO(StudioModel):
    node_id: str
    node_type: WorkflowNodeType
    label: str
    status: WorkflowStepStatus = "pending"
    model_id: str | None = None
    runtime_id: str | None = None
    asset_id: str | None = None
    asset_kind: AssetKind | None = None
    asset_url: str | None = None
    compare_asset_ids: list[str] = Field(default_factory=list)
    progress: float = 0.0
    error_code: str | None = None
    error_message: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class WorkflowRunDTO(StudioModel):
    id: str
    workflow_id: str
    workflow_name: str
    workflow_version: int = 1
    triggered_by_kind: Literal["admin", "api_key"] = "admin"
    triggered_by_subject: str = "admin"
    status: WorkflowRunStatus
    progress: float = 0.0
    inputs: dict[str, Any] = Field(default_factory=dict)
    steps: list[WorkflowStepRunDTO] = Field(default_factory=list)
    output_asset_ids: list[str] = Field(default_factory=list)
    output_assets: list[StudioAssetDTO] = Field(default_factory=list)
    poll_url: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class WorkflowRecommendedLaunchDTO(StudioModel):
    gpu_type: GpuType
    instance_mode: InstanceMode
    models: list[str] = Field(default_factory=list)
    label: str
    estimated_vram_gb: float = 0.0
    cu_per_hour: float = 0.0
    reason: str = ""


class WorkflowLaunchPlanDTO(StudioModel):
    workflow_id: str
    all_ready: bool = False
    ready_models: list[str] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    needs_comfy_runtime: bool = False
    has_ready_comfy_runtime: bool = False
    needs_llm_runtime: bool = False
    has_ready_llm_runtime: bool = False
    needs_tts_runtime: bool = False
    has_ready_tts_runtime: bool = False
    recommended_launches: list[WorkflowRecommendedLaunchDTO] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# OpenAI-Compatible Chat Completions DTOs
class ChatMessageDTO(StudioModel):
    model_config = ConfigDict(from_attributes=True, extra="allow")

    role: str = Field(..., min_length=1, max_length=32)
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(StudioModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")

    model: str = Field(..., min_length=1, max_length=128)
    messages: list[ChatMessageDTO] = Field(..., min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=131072)
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None


class ChatCompletionFunctionCallDTO(StudioModel):
    name: str
    arguments: str


class ChatCompletionToolCallDTO(StudioModel):
    id: str
    type: Literal["function"] = "function"
    function: ChatCompletionFunctionCallDTO


class ChatCompletionMessageDTO(StudioModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ChatCompletionToolCallDTO] | None = None


class ChatCompletionChoiceDTO(StudioModel):
    index: int = 0
    message: ChatCompletionMessageDTO
    finish_reason: str | None = "stop"


class ChatCompletionUsageDTO(StudioModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponseDTO(StudioModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoiceDTO]
    usage: ChatCompletionUsageDTO = Field(default_factory=ChatCompletionUsageDTO)


class ChatCompletionDeltaDTO(StudioModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionChunkChoiceDTO(StudioModel):
    index: int = 0
    delta: ChatCompletionDeltaDTO = Field(default_factory=ChatCompletionDeltaDTO)
    finish_reason: str | None = None


class ChatCompletionChunkDTO(StudioModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoiceDTO]


class WorkflowPushToComfyRequest(StudioModel):
    runtime_id: str = Field(..., min_length=1, max_length=64)
    node_id: str | None = Field(default=None, max_length=64)
    filename: str | None = Field(default=None, max_length=120)
    overwrite: bool = True
    apply_inputs: bool = True
    inputs: dict[str, Any] = Field(default_factory=dict)
    comfy_workflow_json: dict[str, Any] | None = None
    param_bindings: dict[str, str] | None = None


class WorkflowPushToComfyResponseDTO(StudioModel):
    runtime_id: str
    runtime_label: str = ""
    node_id: str
    filename: str
    workflow_path: str
    comfy_url: str
    node_count: int
    link_count: int
    missing_nodes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# Interactive Multi-Cell Notebook & GDrive Persistence DTOs
class NotebookCellOutputDTO(StudioModel):
    output_type: Literal["stream", "display_data", "execute_result", "error"] = "stream"
    name: str | None = None
    text: str = ""
    image_data_url: str | None = None
    ename: str | None = None
    evalue: str | None = None
    traceback: list[str] = Field(default_factory=list)


class NotebookCellExecutionDTO(StudioModel):
    id: str
    runtime_id: str
    cell_id: str
    cell_title: str = ""
    cell_kind: NotebookCellKind = "custom"
    status: Literal["running", "succeeded", "failed", "canceled"]
    outputs: list[NotebookCellOutputDTO] = Field(default_factory=list)
    error_message: str | None = None
    started_at: str
    finished_at: str | None = None


class RuntimeNotebookDTO(StudioModel):
    id: str
    name: str
    description: str = ""
    is_builtin: bool = False
    gdrive_enabled: bool = True
    gdrive_folder: str = "ColabStudio"
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True
    cells: list[NotebookCellDTO] = Field(default_factory=list)
    owner_user_id: str | None = None
    owner_username: str = "system"
    created_at: str
    updated_at: str


class NotebookCreateRequest(StudioModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    gdrive_enabled: bool = True
    gdrive_folder: str = Field(default="ColabStudio", max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True
    cells: list[NotebookCellDTO] | None = None
    clone_from_id: str | None = Field(default=None, max_length=64)


class NotebookUpdateRequest(StudioModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=600)
    gdrive_enabled: bool | None = None
    gdrive_folder: str | None = Field(default=None, max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] | None = None
    sync_outputs_to_vps: bool | None = None
    cells: list[NotebookCellDTO] | None = None


class NotebookImportIpynbRequest(StudioModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    ipynb: dict[str, Any]
    gdrive_enabled: bool = True
    gdrive_folder: str = Field(default="ColabStudio", max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(
        default_factory=lambda: list(DEFAULT_GDRIVE_SYNC_DIRS)
    )
    sync_outputs_to_vps: bool = True


class RuntimeNotebookStateDTO(StudioModel):
    runtime_id: str
    notebook_id: str | None = None
    launch_mode: LaunchMode = "standard"
    gdrive_enabled: bool = False
    gdrive_folder: str = "ColabStudio"
    gdrive_sync_dirs: list[GDriveSyncDir] = Field(default_factory=list)
    sync_outputs_to_vps: bool = True
    drive_mount_status: DriveMountStatus = "disabled"
    drive_auth_url: str | None = None
    colab_web_url: str | None = None
    cells: list[NotebookCellDTO] = Field(default_factory=list)
    recent_runs: list[NotebookCellExecutionDTO] = Field(default_factory=list)


class RuntimeNotebookUpdateRequest(StudioModel):
    cells: list[NotebookCellDTO] | None = None
    gdrive_enabled: bool | None = None
    gdrive_folder: str | None = Field(default=None, max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] | None = None
    sync_outputs_to_vps: bool | None = None


class NotebookCellRunRequest(StudioModel):
    code_override: str | None = None
    save_before_run: bool = True
    timeout_sec: int = Field(default=600, ge=10, le=3600)


class NotebookRunSelectedRequest(StudioModel):
    cell_ids: list[str] | None = None
    stop_on_error: bool = True
    timeout_sec: int = Field(default=600, ge=10, le=3600)


class RuntimeDriveMountRequest(StudioModel):
    gdrive_folder: str | None = Field(default=None, max_length=180)
    gdrive_sync_dirs: list[GDriveSyncDir] | None = None


class RuntimeDriveSyncRequest(StudioModel):
    include_models: bool = False


class GDriveOAuthStartRequest(StudioModel):
    client_id: str = Field(min_length=8, max_length=256)
    client_secret: str = Field(min_length=6, max_length=256)
    redirect_uri: str = Field(min_length=12, max_length=512)
    root_folder_id: str | None = Field(default=None, max_length=160)


class GDriveOAuthStartResponseDTO(StudioModel):
    auth_url: str
    redirect_uri: str
    expires_in_sec: int = 600


class RuntimeDriveSyncResponseDTO(StudioModel):
    runtime_id: str
    mode: DriveSyncMode = "disabled"
    synced: bool = False
    gdrive_folder: str = "ColabStudio"
    synced_dirs: list[str] = Field(default_factory=list)
    pending_model_backups: int = 0
    completed_model_backups: int = 0
    message: str = ""
    synced_at: str


class RuntimeOutputItemDTO(StudioModel):
    rel_path: str
    filename: str
    size_bytes: int
    mtime: float
    mime_type: str = "application/octet-stream"
    source_root: Literal["comfy", "workspace"] = "comfy"
    gdrive_path: str | None = None
    synced_asset_id: str | None = None
    synced_asset_url: str | None = None


class RuntimeOutputsResponseDTO(StudioModel):
    runtime_id: str
    gdrive_enabled: bool = False
    gdrive_folder: str = "ColabStudio"
    sync_outputs_to_vps: bool = True
    items: list[RuntimeOutputItemDTO] = Field(default_factory=list)
    synced_count: int = 0


# Multilingual Voice Bank, Voice Design & LoRA Fine-Tuning DTOs
VoiceType = Literal["cloned", "designed", "finetuned", "preset_alias"]
VoiceLoraStatus = Literal["none", "training", "ready", "failed"]
VoiceFinetuneStatus = Literal[
    "queued", "preparing", "training", "uploading", "succeeded", "failed", "canceled"
]


class VoiceLanguageDTO(StudioModel):
    code: str
    label: str
    native_label: str


class NativeVoiceDTO(StudioModel):
    id: str
    model: str
    name: str
    language: str = "auto"
    gender: str = "neutral"
    description: str = ""
    languages: list[str] = Field(default_factory=list)


class VoiceProfileDTO(StudioModel):
    id: str
    name: str
    description: str = ""
    voice_type: VoiceType = "cloned"
    model_id: str = "qwen3-tts"
    base_voice: str | None = None
    language: str = "auto"
    languages: list[str] = Field(default_factory=list)
    reference_asset_id: str | None = None
    reference_asset_url: str | None = None
    reference_text: str | None = None
    design_prompt: str | None = None
    default_params: dict[str, Any] = Field(default_factory=dict)
    lora_status: VoiceLoraStatus = "none"
    lora_size_bytes: int = 0
    lora_gdrive_relpath: str | None = None
    preview_asset_id: str | None = None
    preview_asset_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    owner_user_id: str | None = None
    owner_username: str = "admin"
    created_at: str
    updated_at: str


class VoiceCatalogResponseDTO(StudioModel):
    native_voices: list[NativeVoiceDTO] = Field(default_factory=list)
    custom_voices: list[VoiceProfileDTO] = Field(default_factory=list)
    languages: list[VoiceLanguageDTO] = Field(default_factory=list)


class VoiceCreateRequest(StudioModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    voice_type: VoiceType = "cloned"
    model_id: str = Field(default="qwen3-tts", min_length=1, max_length=64)
    base_voice: str | None = Field(default=None, max_length=128)
    language: str = Field(default="auto", max_length=32)
    languages: list[str] = Field(default_factory=list, max_length=20)
    reference_asset_id: str | None = Field(default=None, max_length=64)
    reference_text: str | None = Field(default=None, max_length=4000)
    design_prompt: str | None = Field(default=None, max_length=2000)
    default_params: dict[str, Any] = Field(default_factory=dict)
    preview_asset_id: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=20)


class VoiceUpdateRequest(StudioModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=600)
    model_id: str | None = Field(default=None, min_length=1, max_length=64)
    base_voice: str | None = Field(default=None, max_length=128)
    language: str | None = Field(default=None, max_length=32)
    languages: list[str] | None = Field(default=None, max_length=20)
    reference_asset_id: str | None = Field(default=None, max_length=64)
    reference_text: str | None = Field(default=None, max_length=4000)
    design_prompt: str | None = Field(default=None, max_length=2000)
    default_params: dict[str, Any] | None = None
    preview_asset_id: str | None = Field(default=None, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=20)


class VoiceDesignPreviewRequest(StudioModel):
    model_id: str = Field(default="qwen3-tts", min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=4000)
    voice_description: str = Field(..., min_length=2, max_length=2000)
    language: str = Field(default="auto", max_length=32)
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    response_format: Literal["wav", "mp3"] = "wav"
    runtime_id: str | None = Field(default=None, max_length=64)
    save_as_voice: bool = False
    voice_name: str | None = Field(default=None, max_length=120)
    voice_tags: list[str] = Field(default_factory=list, max_length=20)


class VoiceDesignPreviewResponseDTO(StudioModel):
    asset: StudioAssetDTO
    voice: VoiceProfileDTO | None = None
    model_id: str
    runtime_id: str
    latency_ms: int = 0


class VoicePreviewRequest(StudioModel):
    text: str = Field(..., min_length=1, max_length=4000)
    model_id: str | None = Field(default=None, max_length=64)
    language: str | None = Field(default=None, max_length=32)
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    instruct: str | None = Field(default=None, max_length=2000)
    emotion: str | None = Field(default=None, max_length=200)
    pinyin_overrides: dict[str, str] | None = None
    cfg_value: float | None = Field(default=None, ge=0.5, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=4, le=100)
    lora_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    response_format: Literal["wav", "mp3"] = "wav"
    runtime_id: str | None = Field(default=None, max_length=64)
    save_as_preview: bool = False


class VoicePreviewResponseDTO(StudioModel):
    asset: StudioAssetDTO
    voice_id: str
    model_id: str
    runtime_id: str
    latency_ms: int = 0


class VoiceFinetuneSampleDTO(StudioModel):
    asset_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(default="", max_length=4000)


class VoiceFinetuneCreateRequest(StudioModel):
    model_id: str = Field(default="qwen3-tts", min_length=1, max_length=64)
    runtime_id: str | None = Field(default=None, max_length=64)
    language: str = Field(default="auto", max_length=32)
    samples: list[VoiceFinetuneSampleDTO] = Field(..., min_length=1, max_length=100)
    epochs: int = Field(default=8, ge=1, le=50)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-2)
    lora_rank: int = Field(default=16, ge=4, le=64)
    lora_alpha: int = Field(default=32, ge=4, le=128)
    auto_transcribe: bool = True


class VoiceFinetuneJobDTO(StudioModel):
    id: str
    voice_id: str
    voice_name: str = ""
    model_id: str
    runtime_id: str | None = None
    remote_job_id: str | None = None
    status: VoiceFinetuneStatus
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    current_step: int = 0
    total_steps: int = 0
    loss: float | None = None
    sample_count: int = 0
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    logs_tail: str = ""
    adapter_size_bytes: int = 0
    error_message: str | None = None
    owner_user_id: str | None = None
    owner_username: str = "admin"
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str


VoiceExtractSeparationMode = Literal["studio", "fast", "none", "local_trim"]
VoiceExtractSourceKind = Literal["upload", "asset", "gdrive"]
VoiceExtractStatus = Literal[
    "queued",
    "extracting_audio",
    "separating_vocals",
    "transcribing",
    "diarizing",
    "packaging",
    "succeeded",
    "failed",
    "canceled",
]
VoiceExtractCommitAction = Literal["create_cloned_voice", "export_lora_dataset", "save_clips_only"]


class VoiceExtractSpeakerDTO(StudioModel):
    speaker_id: str
    label: str
    segment_count: int = 0
    total_duration_sec: float = 0.0
    avg_quality_score: float = 0.0
    avg_anchor_similarity: float | None = None
    sample_segment_id: str = ""
    sample_text: str = ""


class VoiceExtractSegmentDTO(StudioModel):
    id: str
    speaker_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str = ""
    language: str = "auto"
    quality_score: float = 0.0
    snr_db: float = 0.0
    suspected_overlap: bool = False
    anchor_similarity: float | None = None
    audio_url: str


class VoiceExtractJobDTO(StudioModel):
    id: str
    title: str = ""
    source_kind: VoiceExtractSourceKind = "upload"
    source_label: str = ""
    source_asset_id: str | None = None
    gdrive_relpath: str | None = None
    separation_mode: VoiceExtractSeparationMode = "studio"
    dereverb: bool = True
    language: str = "auto"
    detected_language: str | None = None
    num_speakers: int = 0
    start_sec: float | None = None
    end_sec: float | None = None
    anchor_voice_id: str | None = None
    runtime_id: str | None = None
    remote_job_id: str | None = None
    status: VoiceExtractStatus
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    duration_sec: float = 0.0
    separation_engine: str = ""
    embedding_engine: str = ""
    has_anchor: bool = False
    vocals_url: str | None = None
    speakers: list[VoiceExtractSpeakerDTO] = Field(default_factory=list)
    segments: list[VoiceExtractSegmentDTO] = Field(default_factory=list)
    logs_tail: str = ""
    error_message: str | None = None
    owner_user_id: str | None = None
    owner_username: str = "admin"
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str


class VoiceExtractRematchRequest(StudioModel):
    anchor_segment_id: str | None = Field(default=None, max_length=64)
    similarity_threshold: float = Field(default=0.68, ge=0.1, le=0.99)


class VoiceExtractSegmentOverrideDTO(StudioModel):
    segment_id: str = Field(..., min_length=1, max_length=64)
    text: str | None = Field(default=None, max_length=4000)


class VoiceExtractCommitRequest(StudioModel):
    action: VoiceExtractCommitAction = "create_cloned_voice"
    segment_ids: list[str] = Field(default_factory=list, max_length=200)
    speaker_id: str | None = Field(default=None, max_length=64)
    text_overrides: list[VoiceExtractSegmentOverrideDTO] = Field(default_factory=list)
    voice_name: str | None = Field(default=None, max_length=120)
    voice_description: str = Field(default="", max_length=600)
    target_voice_id: str | None = Field(default=None, max_length=64)
    model_id: str = Field(default="qwen3-tts", min_length=1, max_length=64)
    language: str = Field(default="auto", max_length=32)
    tags: list[str] = Field(default_factory=list, max_length=20)
    include_full_vocals: bool = False
    max_clone_duration_sec: float = Field(default=14.0, ge=3.0, le=30.0)


class VoiceExtractCommitResponseDTO(StudioModel):
    action: VoiceExtractCommitAction
    voice: VoiceProfileDTO | None = None
    assets: list[StudioAssetDTO] = Field(default_factory=list)
    lora_samples: list[VoiceFinetuneSampleDTO] = Field(default_factory=list)
    merged_text: str = ""
    total_duration_sec: float = 0.0


VramUnloadEngine = Literal["llm", "comfyui", "tts", "all"]


class RuntimeVramUnloadRequest(StudioModel):
    engine: VramUnloadEngine = "all"
    model_id: str | None = Field(default=None, max_length=128)
    force: bool = False


class RuntimeVramUnloadResponseDTO(StudioModel):
    runtime_id: str
    unloaded_engines: list[str] = Field(default_factory=list)
    unloaded_models: list[str] = Field(default_factory=list)
    vram_before_gb: float | None = None
    vram_after_gb: float | None = None
    vram_total_gb: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RuntimeLlmWarmupRequest(StudioModel):
    models: list[str] = Field(default_factory=list, max_length=8)
    background: bool = False


class RuntimeLlmWarmupResponseDTO(StudioModel):
    runtime_id: str
    status: str
    models: list[str] = Field(default_factory=list)
    loaded_models: list[str] = Field(default_factory=list)
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None


class RuntimeModelsPatchRequest(StudioModel):
    add_models: list[str] = Field(default_factory=list, max_length=32)
    remove_models: list[str] = Field(default_factory=list, max_length=32)
    set_models: list[str] | None = Field(default=None, max_length=32)


class RuntimeSafeExecRequest(StudioModel):
    code: str = Field(..., min_length=1, max_length=65536)
    cell_id: str = Field(default="cell_custom", min_length=1, max_length=64)
    timeout_sec: float = Field(default=180.0, ge=5.0, le=3600.0)
    save_cell: bool = False
    sync_outputs: bool = False


class RuntimeSafeExecResponseDTO(StudioModel):
    runtime_id: str
    execution: NotebookCellExecutionDTO
    synced_outputs: list[RuntimeOutputItemDTO] = Field(default_factory=list)
