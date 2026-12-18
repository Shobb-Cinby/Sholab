/** Runtime, telemetry, quota, orphan, Comfy weights, and Notebook DTOs. */
import type {
  AccountStatus,
  ComfyModelSubdir,
  DriveMountStatus,
  GDriveSyncDir,
  GpuType,
  InstanceMode,
  KeepAlivePolicy,
  LaunchMode,
  NotebookCellKind,
  NotebookCellType,
  ProvisionRetryMode,
  RuntimeStatus,
  StartupStepStatus,
  WorkflowModelSourceOrigin,
} from './common';

export interface RuntimeTelemetryDTO {
  gpu_util_pct?: number | null;
  vram_used_gb?: number | null;
  vram_total_gb?: number | null;
  gpu_temp_c?: number | null;
  gpu_power_w?: number | null;
  gpu_power_limit_w?: number | null;
  ram_used_gb?: number | null;
  ram_total_gb?: number | null;
  cpu_util_pct?: number | null;
  cpu_cores?: number | null;
  disk_used_gb?: number | null;
  disk_total_gb?: number | null;
  disk_free_gb?: number | null;
  models_disk_gb?: number | null;
  queue_running: number;
  queue_pending: number;
  source: 'bridge' | 'comfy_system_stats' | 'llm_worker' | 'tts_worker' | 'mock';
  collected_at: string;
}

export interface RuntimeStartupStepDTO {
  key: string;
  label: string;
  status: StartupStepStatus;
  detail?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface RuntimeProgressDTO {
  phase: string;
  label: string;
  detail?: string | null;
  step_index: number;
  step_total: number;
  started_at: string;
  updated_at: string;
  recent_logs: string[];
  steps: RuntimeStartupStepDTO[];
}

export interface RuntimeDTO {
  id: string;
  label: string | null;
  gpu_type: GpuType;
  gpu_variant?: string | null;
  gpu_model_name?: string | null;
  requested_gpu_type: GpuType | null;
  high_mem: boolean;
  status: RuntimeStatus;
  models: string[];
  endpoint_id: string | null;
  comfy_local_port: number | null;
  tts_local_port: number | null;
  llm_local_port?: number | null;
  idle_timeout_sec: number;
  hard_ceiling_sec: number;
  last_activity_at: string;
  created_at: string;
  updated_at: string;
  stopped_at: string | null;
  error_message: string | null;
  generation: number;
  cu_per_hour: number;
  vram_used_gb: number;
  vram_total_gb: number;
  idle_remaining_sec: number | null;
  direct_endpoint_url: string | null;
  comfy_url?: string | null;
  keep_alive_policy: KeepAlivePolicy;
  warmup_models: boolean;
  respawn_count: number;
  consecutive_failures: number;
  max_daily_respawns: number;
  min_balance_cu_floor: number;
  instance_mode: InstanceMode;
  provision_retry_mode?: ProvisionRetryMode;
  provision_max_retries?: number;
  provision_retry_interval_sec?: number;
  provision_attempt?: number;
  provision_next_retry_at?: string | null;
  provision_last_error?: string | null;
  launch_mode?: LaunchMode;
  notebook_id?: string | null;
  gdrive_enabled?: boolean;
  gdrive_folder?: string;
  gdrive_sync_dirs?: GDriveSyncDir[];
  sync_outputs_to_vps?: boolean;
  drive_mount_status?: DriveMountStatus;
  drive_auth_url?: string | null;
  drive_error_message?: string | null;
  colab_web_url?: string | null;
  synced_output_count?: number;
  ssh_available?: boolean;
  inflight_requests?: number;
  telemetry?: RuntimeTelemetryDTO | null;
  startup_progress?: RuntimeProgressDTO | null;
}

export interface NotebookCellDTO {
  id: string;
  title: string;
  cell_type: NotebookCellType;
  kind: NotebookCellKind;
  enabled: boolean;
  code: string;
}

export interface RuntimeLaunchRequest {
  gpu_type: GpuType;
  models: string[];
  label?: string | null;
  idle_timeout_sec?: number;
  high_mem?: boolean;
  allow_fallback?: boolean;
  keep_alive_policy?: KeepAlivePolicy;
  warmup_models?: boolean;
  max_daily_respawns?: number;
  min_balance_cu_floor?: number;
  instance_mode?: InstanceMode | null;
  provision_retry_mode?: ProvisionRetryMode;
  provision_max_retries?: number;
  provision_retry_interval_sec?: number;
  launch_mode?: LaunchMode;
  notebook_id?: string | null;
  notebook_cells?: NotebookCellDTO[] | null;
  gdrive_enabled?: boolean;
  gdrive_folder?: string;
  gdrive_sync_dirs?: GDriveSyncDir[];
  sync_outputs_to_vps?: boolean;
}

export interface QuotaUsageDTO {
  balance_cu: number | null;
  active_burn_rate_cu_hr: number;
  active_gpu_count: number;
  max_concurrent_gpus: number;
  orphan_count: number;
  driver_mode: 'mock' | 'real';
  updated_at: string;
  account_status?: AccountStatus;
  account_email?: string | null;
  account_error?: string | null;
  active_assignments?: number | null;
}

export interface OrphanSessionDTO {
  endpoint_id: string;
  gpu_type: string | null;
  created_at: string | null;
  reason: string;
  reaped: boolean;
}

export interface OrphanAdoptRequest {
  label?: string | null;
  models?: string[];
  engines?: Array<'comfyui' | 'tts' | 'llm'>;
  attach_only?: boolean;
  warmup_models?: boolean;
  idle_timeout_sec?: number;
  keep_alive_policy?: KeepAlivePolicy;
  max_daily_respawns?: number;
  min_balance_cu_floor?: number;
  launch_mode?: LaunchMode;
  notebook_id?: string | null;
  notebook_cells?: NotebookCellDTO[] | null;
  gdrive_enabled?: boolean;
  gdrive_folder?: string;
  gdrive_sync_dirs?: GDriveSyncDir[];
  sync_outputs_to_vps?: boolean;
  run_cells_on_adopt?: boolean;
}

export interface RuntimePruneResponseDTO {
  deleted_count: number;
  deleted_runtime_ids: string[];
}

export interface EmergencyStopResultDTO {
  stopped_count?: number;
  stopped_runtime_ids?: string[];
  active_burn_rate_cu_hr?: number;
  remaining_burn_rate_cu_hr?: number;
  orphans?: OrphanSessionDTO[];
  orphan_count?: number;
  verified_zero_burn?: boolean;
  message?: string;
}

export interface OrphanScanResultDTO {
  orphans: OrphanSessionDTO[];
  reaped_count?: number;
  orphan_count?: number;
  message?: string;
}

export type InstalledModelStorageLocation = 'local' | 'gdrive';
export type ModelStorageLocation = 'local' | 'gdrive' | 'missing';

export interface InstalledModelFileDTO {
  filename: string;
  size_bytes: number;
  storage_location?: InstalledModelStorageLocation;
  gdrive_backed?: boolean;
}

export interface ComfyDownloadTaskDTO {
  task_id: string;
  filename: string;
  target_subdir: ComfyModelSubdir;
  source: 'huggingface' | 'url' | 'gdrive_stage';
  status: 'queued' | 'downloading' | 'completed' | 'failed';
  downloaded_bytes: number;
  total_bytes?: number | null;
  progress: number;
  error?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface RuntimeComfyModelsDTO {
  runtime_id: string;
  bridge_available: boolean;
  models_on_gdrive?: boolean;
  disk_free_gb?: number | null;
  models_disk_gb?: number | null;
  folders: Record<string, InstalledModelFileDTO[]>;
  downloads: ComfyDownloadTaskDTO[];
}

export interface WorkflowModelRequirementDTO {
  filename: string;
  target_subdir: ComfyModelSubdir;
  node_types: string[];
  url?: string | null;
  repo_id?: string | null;
  repo_filename?: string | null;
  source_origin?: WorkflowModelSourceOrigin | null;
  source_note?: string | null;
  installed: boolean;
  installed_in?: string | null;
  storage_location?: ModelStorageLocation;
  size_bytes?: number | null;
}

export interface WorkflowAnalyzeResponseDTO {
  runtime_id: string;
  format: 'ui_graph' | 'api_prompt';
  total_required: number;
  installed_count: number;
  local_count?: number;
  gdrive_only_count?: number;
  missing_count: number;
  models_on_gdrive?: boolean;
  disk_free_gb?: number | null;
  requirements: WorkflowModelRequirementDTO[];
}

export interface RuntimeModelDownloadItemRequest {
  filename: string;
  target_subdir: ComfyModelSubdir;
  repo_id?: string | null;
  repo_filename?: string | null;
  url?: string | null;
}

export interface RuntimeModelDownloadRequest {
  items: RuntimeModelDownloadItemRequest[];
  save_to_model_id?: string | null;
}

export interface RuntimeModelDownloadResponseDTO {
  runtime_id: string;
  tasks: ComfyDownloadTaskDTO[];
  saved_to_model_id?: string | null;
}

export interface RuntimeModelStageItemRequest {
  filename: string;
  target_subdir: ComfyModelSubdir;
}

export interface RuntimeModelStageRequest {
  items: RuntimeModelStageItemRequest[];
}

export interface RuntimeModelStageResponseDTO {
  runtime_id: string;
  tasks: ComfyDownloadTaskDTO[];
}

export interface NotebookCellOutputDTO {
  output_type: 'stream' | 'display_data' | 'execute_result' | 'error';
  name?: string | null;
  text: string;
  image_data_url?: string | null;
  ename?: string | null;
  evalue?: string | null;
  traceback: string[];
}

export interface NotebookCellExecutionDTO {
  id: string;
  runtime_id: string;
  cell_id: string;
  cell_title: string;
  cell_kind: NotebookCellKind;
  status: 'running' | 'succeeded' | 'failed' | 'canceled';
  outputs: NotebookCellOutputDTO[];
  error_message?: string | null;
  started_at: string;
  finished_at?: string | null;
}

export interface RuntimeNotebookDTO {
  id: string;
  name: string;
  description: string;
  is_builtin: boolean;
  gdrive_enabled: boolean;
  gdrive_folder: string;
  gdrive_sync_dirs: GDriveSyncDir[];
  sync_outputs_to_vps: boolean;
  cells: NotebookCellDTO[];
  owner_user_id?: string | null;
  owner_username: string;
  created_at: string;
  updated_at: string;
}

export interface NotebookCreateRequest {
  name: string;
  description?: string;
  gdrive_enabled?: boolean;
  gdrive_folder?: string;
  gdrive_sync_dirs?: GDriveSyncDir[];
  sync_outputs_to_vps?: boolean;
  cells?: NotebookCellDTO[] | null;
  clone_from_id?: string | null;
}

export interface NotebookUpdateRequest {
  name?: string | null;
  description?: string | null;
  gdrive_enabled?: boolean | null;
  gdrive_folder?: string | null;
  gdrive_sync_dirs?: GDriveSyncDir[] | null;
  sync_outputs_to_vps?: boolean | null;
  cells?: NotebookCellDTO[] | null;
}

export interface NotebookImportIpynbRequest {
  name: string;
  description?: string;
  ipynb: Record<string, unknown>;
  gdrive_enabled?: boolean;
  gdrive_folder?: string;
  gdrive_sync_dirs?: GDriveSyncDir[];
  sync_outputs_to_vps?: boolean;
}

export interface RuntimeNotebookStateDTO {
  runtime_id: string;
  notebook_id?: string | null;
  launch_mode: LaunchMode;
  gdrive_enabled: boolean;
  gdrive_folder: string;
  gdrive_sync_dirs: GDriveSyncDir[];
  sync_outputs_to_vps: boolean;
  drive_mount_status: DriveMountStatus;
  drive_auth_url?: string | null;
  colab_web_url?: string | null;
  cells: NotebookCellDTO[];
  recent_runs: NotebookCellExecutionDTO[];
}

export interface RuntimeNotebookUpdateRequest {
  cells?: NotebookCellDTO[] | null;
  gdrive_enabled?: boolean | null;
  gdrive_folder?: string | null;
  gdrive_sync_dirs?: GDriveSyncDir[] | null;
  sync_outputs_to_vps?: boolean | null;
}

export interface NotebookCellRunRequest {
  code_override?: string | null;
  save_before_run?: boolean;
  timeout_sec?: number;
}

export interface NotebookRunSelectedRequest {
  cell_ids?: string[] | null;
  stop_on_error?: boolean;
  timeout_sec?: number;
}

export type DriveSyncMode = 'gdrive_api' | 'colab_native_sync' | 'colab_native' | 'disabled';

export interface RuntimeDriveMountRequest {
  gdrive_folder?: string | null;
  gdrive_sync_dirs?: GDriveSyncDir[] | null;
}

export interface RuntimeDriveSyncRequest {
  include_models?: boolean;
}

export interface RuntimeDriveSyncResponseDTO {
  runtime_id: string;
  mode: DriveSyncMode;
  synced: boolean;
  gdrive_folder: string;
  synced_dirs: string[];
  pending_model_backups: number;
  completed_model_backups: number;
  message: string;
  synced_at: string;
}

export interface RuntimeOutputItemDTO {
  rel_path: string;
  filename: string;
  size_bytes: number;
  mtime: number;
  mime_type: string;
  source_root: 'comfy' | 'workspace';
  gdrive_path?: string | null;
  synced_asset_id?: string | null;
  synced_asset_url?: string | null;
}

export interface RuntimeOutputsResponseDTO {
  runtime_id: string;
  gdrive_enabled: boolean;
  gdrive_folder: string;
  sync_outputs_to_vps: boolean;
  items: RuntimeOutputItemDTO[];
  synced_count: number;
}

export interface SyncOutputsNowResponseDTO {
  runtime_id: string;
  synced_count: number;
  items: RuntimeOutputItemDTO[];
}
