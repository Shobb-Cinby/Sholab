/** Model catalog, GPU profiles, Tracker sync, and HuggingFace search DTOs. */
import type { ComfyModelSubdir, GpuRateKey, GpuRateSource, GpuType, JobKind } from './common';

export interface GpuVariantProfileDTO {
  variant_id: GpuRateKey;
  display_name: string;
  vram_gb: number;
  safety_headroom_gb: number;
  cu_per_hour: number;
  default_cu_per_hour?: number | null;
  cu_rate_source?: GpuRateSource;
  cu_rate_updated_at?: string | null;
}

export interface GpuProfileDTO {
  gpu_type: GpuType;
  display_name: string;
  vram_gb: number;
  safety_headroom_gb: number;
  cu_per_hour: number;
  default_cu_per_hour?: number | null;
  cu_rate_source?: GpuRateSource;
  cu_rate_updated_at?: string | null;
  supports_cohost: boolean;
  high_cost: boolean;
  notes: string;
  variants?: GpuVariantProfileDTO[];
}

export interface HfWeightFileDTO {
  repo_id: string;
  filename: string;
  target_subdir: ComfyModelSubdir;
  local_name?: string | null;
}

export interface ComfyNodeSpecDTO {
  repo_url: string;
  name?: string | null;
  install_requirements?: boolean;
}

export interface ModelSpecDTO {
  id: string;
  display_name: string;
  kind: JobKind;
  engine: 'comfyui' | 'tts' | 'llm';
  precision: string;
  vram_gb: number;
  cold_start_eta_sec: number;
  compatible_gpus: GpuType[];
  license_name: string;
  license_tier: 'permissive' | 'non_commercial' | 'restricted';
  license_warning: string | null;
  description: string;
  default_params: Record<string, unknown>;
  source?: 'builtin' | 'custom';
  hf_repo?: string | null;
  release_date?: string | null;
  tags?: string[];
  comfy_workflow_template?: string | null;
  comfy_workflow_json?: Record<string, unknown> | null;
  hf_files?: HfWeightFileDTO[];
  custom_nodes?: ComfyNodeSpecDTO[];
}

export interface ModelComfyConfigRequest {
  comfy_workflow_json?: Record<string, unknown> | null;
  custom_nodes: ComfyNodeSpecDTO[];
  hf_files: HfWeightFileDTO[];
}

export interface CatalogResponseDTO { gpus: GpuProfileDTO[]; models: ModelSpecDTO[]; }
export interface CatalogImportResponseDTO { imported_count: number; model_ids: string[]; catalog: CatalogResponseDTO; }

export type TrackerAutoImportPolicy = 'manual_review' | 'auto_safe_only' | 'auto_all';
export type TrackerReadiness = 'native_ready' | 'needs_custom_node' | 'needs_adapter' | 'unknown';
export type TrackerItemStatus = 'new' | 'imported' | 'dismissed';

export interface TrackerSyncConfigDTO {
  enabled: boolean;
  doc_id: string;
  sync_hour_utc: number;
  auto_import_policy: TrackerAutoImportPolicy;
  last_synced_at: string | null;
  last_content_sha256: string | null;
  last_error: string | null;
  last_total_parsed: number;
  last_new_count: number;
  last_auto_imported_count: number;
}

export interface TrackerSyncConfigUpdateRequest {
  enabled?: boolean;
  doc_id?: string;
  sync_hour_utc?: number;
  auto_import_policy?: TrackerAutoImportPolicy;
}

export interface TrackerFeedItemDTO {
  id: string;
  report_date: string;
  display_name: string;
  hf_repo: string | null;
  repo_url: string | null;
  kind: JobKind;
  engine: 'comfyui' | 'tts' | 'llm';
  precision: string;
  vram_gb: number;
  license_name: string;
  license_tier: 'permissive' | 'non_commercial' | 'restricted';
  license_warning: string | null;
  readiness: TrackerReadiness;
  highlights: string;
  status: TrackerItemStatus;
  in_catalog: boolean;
  first_seen_at: string;
  last_seen_at: string;
  imported_at: string | null;
  suggested_spec: ModelSpecDTO;
}

export interface TrackerFeedResponseDTO {
  config: TrackerSyncConfigDTO;
  items: TrackerFeedItemDTO[];
  counts: Record<string, number>;
}

export interface TrackerSyncResultDTO {
  unchanged: boolean;
  total_parsed: number;
  new_count: number;
  auto_imported_ids: string[];
  config: TrackerSyncConfigDTO;
  catalog: CatalogResponseDTO;
}

export interface TrackerItemActionResponseDTO {
  item: TrackerFeedItemDTO;
  catalog: CatalogResponseDTO | null;
}

export interface HfModelSearchItemDTO {
  repo_id: string;
  pipeline_tag: string | null;
  downloads: number;
  likes: number;
  gated: boolean;
  last_modified: string | null;
  tags: string[];
  suggested_spec: ModelSpecDTO;
}

export interface HfModelSearchResponseDTO { query: string; items: HfModelSearchItemDTO[]; }
