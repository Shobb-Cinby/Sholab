/** API keys, jobs, and OpenAI-compatible gateway inference DTOs. */
import type { JobKind, JobStatus } from './common';

export type ApiKeyStatus = 'active' | 'expired' | 'revoked';

export interface ApiKeyDTO {
  id: string;
  name: string;
  key_prefix: string;
  rpm_limit: number;
  created_at: string;
  last_used_at: string | null;
  expires_at: string | null;
  revoked_at: string | null;
  status: ApiKeyStatus;
  is_active: boolean;
  allowed_runtime_ids: string[] | null;
  allowed_models: string[] | null;
  allowed_workflows: string[] | null;
  is_scoped: boolean;
}

export interface ApiKeyCreateRequest {
  name: string;
  rpm_limit?: number;
  expires_in_hours?: number | null;
  allowed_runtime_ids?: string[] | null;
  allowed_models?: string[] | null;
  allowed_workflows?: string[] | null;
}

export interface ApiKeyUpdateRequest {
  name?: string;
  rpm_limit?: number;
  expires_in_hours?: number | null;
  allowed_runtime_ids?: string[] | null;
  allowed_models?: string[] | null;
  allowed_workflows?: string[] | null;
}

export interface ApiKeyCreateResponseDTO {
  key: ApiKeyDTO;
  plaintext_key: string;
}

export interface ApiKeyDeleteResponseDTO {
  deleted: boolean;
  id: string;
}

export interface ApiKeyPruneResponseDTO {
  deleted_count: number;
  deleted_ids: string[];
}

export interface JobDTO {
  id: string;
  kind: JobKind;
  model_id: string;
  runtime_id: string | null;
  api_key_id: string | null;
  status: JobStatus;
  progress: number;
  prompt: string;
  params: Record<string, unknown>;
  artifact_id: string | null;
  download_url: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface ImageGenerationResponse {
  created?: number;
  job_id?: string;
  data?: Array<{ url?: string; b64_json?: string; revised_prompt?: string }>;
}

export interface VideoGenerationResponse {
  id: string;
  job_id?: string;
  artifact_id?: string | null;
  status: JobStatus;
  progress?: number;
  model?: string;
  download_url?: string | null;
  video_url?: string | null;
  error?: { message?: string } | string | null;
  error_message?: string | null;
}

export type ChatContentPartDTO =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: string } }
  | Record<string, unknown>;

export interface ChatMessageDTO {
  role: 'system' | 'user' | 'assistant' | 'tool' | (string & {});
  content?: string | ChatContentPartDTO[] | null;
  name?: string | null;
  tool_calls?: Array<Record<string, unknown>> | null;
  tool_call_id?: string | null;
}

export interface ChatCompletionRequest {
  model: string;
  messages: ChatMessageDTO[];
  stream?: boolean;
  temperature?: number | null;
  top_p?: number | null;
  max_tokens?: number | null;
  max_completion_tokens?: number | null;
  stop?: string | string[] | null;
  tools?: Array<Record<string, unknown>> | null;
  tool_choice?: string | Record<string, unknown> | null;
  response_format?: Record<string, unknown> | null;
  seed?: number | null;
}

export interface ChatCompletionFunctionCallDTO {
  name: string;
  arguments: string;
}

export interface ChatCompletionToolCallDTO {
  id: string;
  type: 'function';
  function: ChatCompletionFunctionCallDTO;
}

export interface ChatCompletionMessageDTO {
  role: 'assistant';
  content: string | null;
  tool_calls?: ChatCompletionToolCallDTO[] | null;
}

export interface ChatCompletionChoiceDTO {
  index: number;
  message: ChatCompletionMessageDTO;
  finish_reason: string | null;
}

export interface ChatCompletionUsageDTO {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ChatCompletionResponse {
  id: string;
  object: 'chat.completion';
  created: number;
  model: string;
  choices: ChatCompletionChoiceDTO[];
  usage?: ChatCompletionUsageDTO;
  job_id?: string;
}

export type ChatCompletionResponseDTO = ChatCompletionResponse;

export interface ChatCompletionDeltaDTO {
  role?: 'assistant' | null;
  content?: string | null;
  tool_calls?: Array<Record<string, unknown>> | null;
}

export interface ChatCompletionChunkChoiceDTO {
  index: number;
  delta: ChatCompletionDeltaDTO;
  finish_reason?: string | null;
}

export interface ChatCompletionChunkDTO {
  id: string;
  object: 'chat.completion.chunk';
  created: number;
  model: string;
  choices: ChatCompletionChunkChoiceDTO[];
}
