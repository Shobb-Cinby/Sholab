/** Workflow Studio and Persistent Studio Asset Library DTOs. */
import type { AssetKind, AssetSource, GpuType, InstanceMode } from './common';

export type WorkflowCategory = 'compare' | 'image' | 'video' | 'audio' | 'av_pipeline' | 'comfy_api' | 'general';

export type WorkflowNodeType =
  | 'input_text' | 'input_asset' | 'prompt_transform' | 'generate_text'
  | 'generate_image' | 'generate_video' | 'generate_audio'
  | 'custom_comfy_api' | 'av_mux' | 'compare' | 'output';

export type WorkflowInputType =
  | 'text' | 'number' | 'select' | 'boolean' | 'asset_image' | 'asset_audio' | 'asset_video';

export type WorkflowRunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'canceled';
export type WorkflowStepStatus = 'pending' | 'running' | 'succeeded' | 'failed' | 'canceled' | 'skipped';
export type NsfwVisibility = 'hide' | 'all' | 'only';

export const ASSET_PRESET_CATEGORIES = [
  'uncategorized',
  'character',
  'scene',
  'anime',
  'reference',
  'video_clip',
  'voice_audio',
  'commercial',
] as const;

export const ASSET_CATEGORY_LABELS: Record<string, string> = {
  uncategorized: '未分类',
  character: '角色 / 人像',
  scene: '场景 / 背景',
  anime: '二次元 / 动画',
  reference: '参考素材',
  video_clip: '视频片段',
  voice_audio: '语音 / 音效',
  commercial: '成品归档',
};

export interface StudioAssetDTO {
  id: string;
  kind: AssetKind;
  source: AssetSource;
  title: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  sha256: string;
  width?: number | null;
  height?: number | null;
  duration_sec?: number | null;
  pinned: boolean;
  category: string;
  is_nsfw: boolean;
  tags: string[];
  metadata: Record<string, unknown>;
  workflow_id?: string | null;
  workflow_run_id?: string | null;
  step_id?: string | null;
  owner_user_id?: string | null;
  owner_username: string;
  content_url: string;
  created_at: string;
  updated_at: string;
}

export interface StudioAssetPatchRequest {
  title?: string | null;
  pinned?: boolean | null;
  category?: string | null;
  is_nsfw?: boolean | null;
  tags?: string[] | null;
}
export interface StudioAssetBatchDeleteRequest { asset_ids: string[]; force?: boolean; }
export interface StudioAssetBatchUpdateRequest {
  asset_ids: string[];
  category?: string | null;
  is_nsfw?: boolean | null;
}
export interface StudioAssetBatchDeleteSkippedDTO { asset_id: string; code: string; message: string; }

export interface StudioAssetQuotaDTO {
  used_bytes: number;
  quota_bytes: number;
  global_used_bytes: number;
  global_max_bytes: number;
  asset_count: number;
  pinned_count: number;
  nsfw_count: number;
}

export interface StudioAssetBatchDeleteResponseDTO {
  deleted_ids: string[];
  skipped: StudioAssetBatchDeleteSkippedDTO[];
  quota: StudioAssetQuotaDTO;
}

export interface StudioAssetBatchUpdateResponseDTO {
  updated_ids: string[];
  skipped: StudioAssetBatchDeleteSkippedDTO[];
  quota: StudioAssetQuotaDTO;
}

export interface StudioAssetNsfwScanRequest {
  dry_run?: boolean;
  include_already_marked?: boolean;
}

export interface StudioAssetNsfwScanMatchDTO {
  asset_id: string;
  title: string;
  matched_terms: string[];
  source: string;
  already_nsfw: boolean;
}

export interface StudioAssetNsfwScanResponseDTO {
  scanned_count: number;
  flagged_ids: string[];
  skipped_manual_count: number;
  dry_run: boolean;
  matches: StudioAssetNsfwScanMatchDTO[];
}

export interface StudioAssetListResponseDTO {
  items: StudioAssetDTO[];
  total: number;
  quota: StudioAssetQuotaDTO;
  categories: string[];
  category_counts: Record<string, number>;
}
export interface WorkflowNodePositionDTO { x: number; y: number; }

export interface WorkflowNodeDTO {
  id: string;
  type: WorkflowNodeType;
  label: string;
  position: WorkflowNodePositionDTO;
  model_id?: string | null;
  runtime_id?: string | null;
  params: Record<string, unknown>;
  comfy_workflow_json?: Record<string, unknown> | null;
  param_bindings: Record<string, string>;
}

export interface WorkflowEdgeDTO {
  id: string;
  source: string;
  source_handle: string;
  target: string;
  target_handle: string;
}

export interface WorkflowInputFieldDTO {
  key: string;
  label: string;
  type: WorkflowInputType;
  required: boolean;
  default?: unknown;
  placeholder?: string | null;
  options: string[];
}

export interface WorkflowSpecDTO {
  nodes: WorkflowNodeDTO[];
  edges: WorkflowEdgeDTO[];
  inputs: WorkflowInputFieldDTO[];
  tags: string[];
}

export interface WorkflowDTO {
  id: string;
  name: string;
  description: string;
  category: WorkflowCategory;
  version: number;
  is_builtin: boolean;
  is_published: boolean;
  is_hidden?: boolean;
  owner_user_id?: string | null;
  owner_username: string;
  spec: WorkflowSpecDTO;
  required_models: string[];
  needs_comfy_runtime: boolean;
  needs_llm_runtime?: boolean;
  needs_tts_runtime?: boolean;
  created_at: string;
  updated_at: string;
}

export interface WorkflowCreateRequest {
  name: string;
  description?: string;
  category?: WorkflowCategory;
  spec?: WorkflowSpecDTO | null;
  clone_from_id?: string | null;
}

export interface WorkflowUpdateRequest {
  name?: string | null;
  description?: string | null;
  category?: WorkflowCategory | null;
  spec?: WorkflowSpecDTO | null;
}

export interface WorkflowRunRequest {
  inputs?: Record<string, unknown>;
  runtime_overrides?: Record<string, string>;
  save_outputs_to_assets?: boolean;
}

export interface WorkflowStepRunDTO {
  node_id: string;
  node_type: WorkflowNodeType;
  label: string;
  status: WorkflowStepStatus;
  model_id?: string | null;
  runtime_id?: string | null;
  asset_id?: string | null;
  asset_kind?: AssetKind | null;
  asset_url?: string | null;
  compare_asset_ids: string[];
  progress: number;
  error_code?: string | null;
  error_message?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface WorkflowRunDTO {
  id: string;
  workflow_id: string;
  workflow_name: string;
  workflow_version: number;
  triggered_by_kind: 'admin' | 'api_key';
  triggered_by_subject: string;
  status: WorkflowRunStatus;
  progress: number;
  inputs: Record<string, unknown>;
  steps: WorkflowStepRunDTO[];
  output_asset_ids: string[];
  output_assets: StudioAssetDTO[];
  poll_url?: string | null;
  error_code?: string | null;
  error_message?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface WorkflowRecommendedLaunchDTO {
  gpu_type: GpuType;
  instance_mode: InstanceMode;
  models: string[];
  label: string;
  estimated_vram_gb: number;
  cu_per_hour: number;
  reason: string;
}

export interface WorkflowLaunchPlanDTO {
  workflow_id: string;
  all_ready: boolean;
  ready_models: string[];
  missing_models: string[];
  needs_comfy_runtime: boolean;
  has_ready_comfy_runtime: boolean;
  needs_llm_runtime?: boolean;
  has_ready_llm_runtime?: boolean;
  needs_tts_runtime?: boolean;
  has_ready_tts_runtime?: boolean;
  recommended_launches: WorkflowRecommendedLaunchDTO[];
  warnings: string[];
}

export interface WorkflowPushToComfyRequest {
  runtime_id: string;
  node_id?: string | null;
  filename?: string | null;
  overwrite?: boolean;
  apply_inputs?: boolean;
  inputs?: Record<string, unknown>;
  comfy_workflow_json?: Record<string, unknown> | null;
  param_bindings?: Record<string, string> | null;
}

export interface WorkflowPushToComfyResponseDTO {
  runtime_id: string;
  runtime_label: string;
  node_id: string;
  filename: string;
  workflow_path: string;
  comfy_url: string;
  node_count: number;
  link_count: number;
  missing_nodes: string[];
  warnings: string[];
}
