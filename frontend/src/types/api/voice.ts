/** Multilingual Voice Bank, Voice Design, and LoRA Fine-Tuning DTOs. */
import type { StudioAssetDTO } from './studio';

export type VoiceType = 'cloned' | 'designed' | 'finetuned' | 'preset_alias';
export type VoiceLoraStatus = 'none' | 'training' | 'ready' | 'failed';
export type VoiceFinetuneStatus =
  | 'queued' | 'preparing' | 'training' | 'uploading' | 'succeeded' | 'failed' | 'canceled';

export interface VoiceLanguageDTO {
  code: string;
  label: string;
  native_label: string;
}

export interface NativeVoiceDTO {
  id: string;
  model: string;
  name: string;
  language: string;
  gender: string;
  description: string;
  languages: string[];
}

export interface VoiceProfileDTO {
  id: string;
  name: string;
  description: string;
  voice_type: VoiceType;
  model_id: string;
  base_voice?: string | null;
  language: string;
  languages: string[];
  reference_asset_id?: string | null;
  reference_asset_url?: string | null;
  reference_text?: string | null;
  design_prompt?: string | null;
  default_params: Record<string, unknown>;
  lora_status: VoiceLoraStatus;
  lora_size_bytes: number;
  lora_gdrive_relpath?: string | null;
  preview_asset_id?: string | null;
  preview_asset_url?: string | null;
  tags: string[];
  owner_user_id?: string | null;
  owner_username: string;
  created_at: string;
  updated_at: string;
}

export interface VoiceCatalogResponseDTO {
  native_voices: NativeVoiceDTO[];
  custom_voices: VoiceProfileDTO[];
  languages: VoiceLanguageDTO[];
}

export interface VoiceCreateRequest {
  name: string;
  description?: string;
  voice_type?: VoiceType;
  model_id?: string;
  base_voice?: string | null;
  language?: string;
  languages?: string[];
  reference_asset_id?: string | null;
  reference_text?: string | null;
  design_prompt?: string | null;
  default_params?: Record<string, unknown>;
  preview_asset_id?: string | null;
  tags?: string[];
}

export interface VoiceUpdateRequest {
  name?: string | null;
  description?: string | null;
  model_id?: string | null;
  base_voice?: string | null;
  language?: string | null;
  languages?: string[] | null;
  reference_asset_id?: string | null;
  reference_text?: string | null;
  design_prompt?: string | null;
  default_params?: Record<string, unknown> | null;
  preview_asset_id?: string | null;
  tags?: string[] | null;
}

export interface VoiceDesignPreviewRequest {
  model_id?: string;
  text: string;
  voice_description: string;
  language?: string;
  speed?: number;
  cfg_value?: number | null;
  inference_timesteps?: number | null;
  response_format?: 'wav' | 'mp3';
  runtime_id?: string | null;
  save_as_voice?: boolean;
  voice_name?: string | null;
  voice_tags?: string[];
}

export interface VoiceDesignPreviewResponseDTO {
  asset: StudioAssetDTO;
  voice?: VoiceProfileDTO | null;
  model_id: string;
  runtime_id: string;
  latency_ms: number;
}

export interface VoicePreviewRequest {
  text: string;
  model_id?: string | null;
  language?: string | null;
  speed?: number | null;
  instruct?: string | null;
  emotion?: string | null;
  pinyin_overrides?: Record<string, string> | null;
  cfg_value?: number | null;
  inference_timesteps?: number | null;
  lora_scale?: number | null;
  response_format?: 'wav' | 'mp3';
  runtime_id?: string | null;
  save_as_preview?: boolean;
}

export interface VoicePreviewResponseDTO {
  asset: StudioAssetDTO;
  voice_id: string;
  model_id: string;
  runtime_id: string;
  latency_ms: number;
}

export interface VoiceFinetuneSampleDTO {
  asset_id: string;
  text?: string;
}

export interface VoiceFinetuneCreateRequest {
  model_id?: string;
  runtime_id?: string | null;
  language?: string;
  samples: VoiceFinetuneSampleDTO[];
  epochs?: number;
  learning_rate?: number;
  lora_rank?: number;
  lora_alpha?: number;
  auto_transcribe?: boolean;
}

export interface VoiceFinetuneJobDTO {
  id: string;
  voice_id: string;
  voice_name: string;
  model_id: string;
  runtime_id?: string | null;
  remote_job_id?: string | null;
  status: VoiceFinetuneStatus;
  progress: number;
  current_step: number;
  total_steps: number;
  loss?: number | null;
  sample_count: number;
  hyperparams: Record<string, unknown>;
  logs_tail: string;
  adapter_size_bytes: number;
  error_message?: string | null;
  owner_user_id?: string | null;
  owner_username: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  updated_at: string;
}

export type VoiceExtractSeparationMode = 'studio' | 'fast' | 'none' | 'local_trim';
export type VoiceExtractSourceKind = 'upload' | 'asset' | 'gdrive';
export type VoiceExtractStatus =
  | 'queued'
  | 'extracting_audio'
  | 'separating_vocals'
  | 'transcribing'
  | 'diarizing'
  | 'packaging'
  | 'succeeded'
  | 'failed'
  | 'canceled';
export type VoiceExtractCommitAction =
  | 'create_cloned_voice'
  | 'export_lora_dataset'
  | 'save_clips_only';

export interface VoiceExtractSpeakerDTO {
  speaker_id: string;
  label: string;
  segment_count: number;
  total_duration_sec: number;
  avg_quality_score: number;
  avg_anchor_similarity?: number | null;
  sample_segment_id: string;
  sample_text: string;
}

export interface VoiceExtractSegmentDTO {
  id: string;
  speaker_id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  text: string;
  language: string;
  quality_score: number;
  snr_db: number;
  suspected_overlap: boolean;
  anchor_similarity?: number | null;
  audio_url: string;
}

export interface VoiceExtractJobDTO {
  id: string;
  title: string;
  source_kind: VoiceExtractSourceKind;
  source_label: string;
  source_asset_id?: string | null;
  gdrive_relpath?: string | null;
  separation_mode: VoiceExtractSeparationMode;
  dereverb: boolean;
  language: string;
  detected_language?: string | null;
  num_speakers: number;
  start_sec?: number | null;
  end_sec?: number | null;
  anchor_voice_id?: string | null;
  runtime_id?: string | null;
  remote_job_id?: string | null;
  status: VoiceExtractStatus;
  progress: number;
  duration_sec: number;
  separation_engine: string;
  embedding_engine: string;
  has_anchor: boolean;
  vocals_url?: string | null;
  speakers: VoiceExtractSpeakerDTO[];
  segments: VoiceExtractSegmentDTO[];
  logs_tail: string;
  error_message?: string | null;
  owner_user_id?: string | null;
  owner_username: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  updated_at: string;
}

export interface VoiceExtractRematchRequest {
  anchor_segment_id?: string | null;
  similarity_threshold?: number;
}

export interface VoiceExtractSegmentOverrideDTO {
  segment_id: string;
  text?: string | null;
}

export interface VoiceExtractCommitRequest {
  action?: VoiceExtractCommitAction;
  segment_ids?: string[];
  speaker_id?: string | null;
  text_overrides?: VoiceExtractSegmentOverrideDTO[];
  voice_name?: string | null;
  voice_description?: string;
  target_voice_id?: string | null;
  model_id?: string;
  language?: string;
  tags?: string[];
  include_full_vocals?: boolean;
  max_clone_duration_sec?: number;
}

export interface VoiceExtractCommitResponseDTO {
  action: VoiceExtractCommitAction;
  voice?: VoiceProfileDTO | null;
  assets: StudioAssetDTO[];
  lora_samples: VoiceFinetuneSampleDTO[];
  merged_text: string;
  total_duration_sec: number;
}
