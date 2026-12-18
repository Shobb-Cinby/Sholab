/** Shared primitive unions, RBAC constants, auth/user/settings, and event DTOs. */

export type GpuType = 'T4' | 'L4' | 'A100' | 'G4' | 'H100';
export type GpuRateKey = 'T4' | 'L4' | 'A100' | 'A100-40GB' | 'A100-80GB' | 'G4' | 'H100';
export type RuntimeStatus = 'provisioning' | 'bootstrapping' | 'ready' | 'stopping' | 'stopped' | 'error';
export type JobKind = 'image' | 'video' | 'audio' | 'chat';
export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'canceled';
export type KeepAlivePolicy = 'idle_reap' | 'manual_sticky' | 'auto_respawn';
export type ProvisionRetryMode = 'fixed_count' | 'until_success';
export type InstanceMode = 'single' | 'multi' | 'standalone_comfy';
export type LaunchMode = 'standard' | 'notebook';
export type NotebookCellType = 'code' | 'markdown';
export type NotebookCellKind = 'gdrive_mount' | 'env_setup' | 'comfyui' | 'llm' | 'tts' | 'custom';
export type GDriveSyncDir = 'outputs' | 'workspace' | 'comfy_user' | 'models' | 'hf_cache' | 'custom_nodes';
export type DriveMountStatus = 'disabled' | 'pending' | 'mounting' | 'auth_required' | 'mounted' | 'error';
export type StartupStepStatus = 'pending' | 'active' | 'done' | 'warning' | 'error';
export const DEFAULT_GDRIVE_SYNC_DIRS: readonly GDriveSyncDir[] = [
  'outputs', 'workspace', 'comfy_user', 'models', 'hf_cache', 'custom_nodes',
];
export type UserRole = 'owner' | 'admin' | 'operator' | 'viewer';
export type SubAccountRole = 'admin' | 'operator' | 'viewer';
export type GpuRateSource = 'reference' | 'calibrated' | 'custom';
export type AccountStatus = 'ok' | 'auth_error' | 'error' | 'mock';
export type AssetKind = 'image' | 'video' | 'audio';
export type AssetSource = 'upload' | 'workflow_output' | 'playground_saved' | 'runtime_output';

export type ComfyModelSubdir =
  | 'checkpoints' | 'diffusion_models' | 'unet' | 'text_encoders' | 'clip'
  | 'vae' | 'loras' | 'controlnet' | 'upscale_models' | 'audio_encoders'
  | 'clip_vision' | 'ultralytics/bbox' | 'ultralytics/segm' | 'sams'
  | 'background_removal';

export type WorkflowModelSourceOrigin =
  | 'workflow' | 'catalog' | 'builtin_index' | 'comfy_manager' | 'huggingface' | 'civitai';

export type Permission =
  | 'fleet:read' | 'fleet:launch' | 'fleet:stop'
  | 'playground:use' | 'keys:manage' | 'settings:manage' | 'users:manage';

export const ALL_PERMISSIONS: Permission[] = [
  'fleet:read', 'fleet:launch', 'fleet:stop', 'playground:use',
  'keys:manage', 'settings:manage', 'users:manage',
];

export const PERMISSION_LABELS: Record<Permission, string> = {
  'fleet:read': '查看实例与任务',
  'fleet:launch': '启动 GPU 实例',
  'fleet:stop': '停止实例与急救',
  'playground:use': '使用快速演练场',
  'keys:manage': '管理 API 密钥',
  'settings:manage': '系统配置与模型导入',
  'users:manage': '子账号与权限管理',
};

export const ROLE_DEFAULT_PERMISSIONS: Record<SubAccountRole, Permission[]> = {
  admin: [...ALL_PERMISSIONS],
  operator: ['fleet:read', 'fleet:launch', 'fleet:stop', 'playground:use'],
  viewer: ['fleet:read', 'playground:use'],
};

export interface RuntimeSecretsStatusDTO {
  hf_token_configured: boolean;
  hf_token_masked: string | null;
  civitai_token_configured: boolean;
  civitai_token_masked: string | null;
  rclone_gdrive_configured?: boolean;
  rclone_gdrive_masked?: string | null;
  rclone_gdrive_remote?: string | null;
  rclone_gdrive_api_ready?: boolean;
  rclone_gdrive_auth_kind?: string | null;
  updated_at: string | null;
}

export interface RuntimeSecretsUpdateRequest {
  hf_token?: string | null;
  civitai_token?: string | null;
  rclone_gdrive_conf?: string | null;
}

export interface GDriveOAuthStartRequest {
  client_id: string;
  client_secret: string;
  redirect_uri: string;
  root_folder_id?: string | null;
}

export interface GDriveOAuthStartResponseDTO {
  auth_url: string;
  redirect_uri: string;
  expires_in_sec: number;
}

export interface AdminSettingsDTO {
  max_concurrent_gpus: number;
  default_idle_timeout_sec: number;
  hard_session_ceiling_sec: number;
  default_provision_retry_mode?: ProvisionRetryMode;
  default_provision_max_retries?: number;
  default_provision_retry_interval_sec?: number;
  driver_mode: 'mock' | 'real';
  public_base_url: string;
}

export interface AdminSettingsPatchRequest {
  max_concurrent_gpus?: number;
  default_idle_timeout_sec?: number;
  hard_session_ceiling_sec?: number;
  default_provision_retry_mode?: ProvisionRetryMode;
  default_provision_max_retries?: number;
  default_provision_retry_interval_sec?: number;
}

export interface LoginRequest { username: string; password: string; }

export interface AdminMeDTO {
  authenticated: boolean;
  username: string;
  user_id?: string | null;
  display_name?: string | null;
  role: UserRole;
  permissions: Permission[];
  settings: AdminSettingsDTO;
}

export interface UserDTO {
  id: string;
  username: string;
  display_name: string | null;
  role: UserRole;
  permissions: Permission[];
  is_active: boolean;
  created_at: string;
  updated_at: string;
  last_login_at: string | null;
}

export interface UserCreateRequest {
  username: string;
  display_name?: string | null;
  password: string;
  role: SubAccountRole;
  permissions?: Permission[];
}

export interface UserUpdateRequest {
  display_name?: string | null;
  role?: SubAccountRole;
  permissions?: Permission[];
  is_active?: boolean;
  new_password?: string;
}

export interface ChangePasswordRequest { current_password: string; new_password: string; }

export interface EventRecordDTO {
  id: number;
  event_type: string;
  runtime_id: string | null;
  job_id: string | null;
  payload: Record<string, unknown>;
  created_at: string;
}
