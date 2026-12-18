/** Isolated `/v1/*` OpenAI-compatible gateway client. 401/403 never clears Admin session. */
import type {
  ChatCompletionChunkDTO,
  ChatCompletionRequest,
  ChatCompletionResponse,
  ChatCompletionToolCallDTO,
  ImageGenerationResponse,
  VideoGenerationResponse,
} from '../types/api';

export class GatewayApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly type: string;
  constructor(message: string, status: number, code = 'gateway_error', type = 'api_error') {
    super(message);
    this.name = 'GatewayApiError';
    this.status = status;
    this.code = code;
    this.type = type;
  }
}

export interface SpeechParams {
  model: string;
  input: string;
  voice?: string;
  language?: string;
  response_format?: 'wav' | 'mp3';
  speed?: number;
  instruct?: string;
  emotion?: string;
  pinyin_overrides?: Record<string, string>;
  cfg_value?: number;
  inference_timesteps?: number;
  lora_scale?: number;
  pause_ms?: number;
  runtimeId?: string;
  customApiKey?: string;
  signal?: AbortSignal;
}

export interface CloneVoiceParams {
  model: string;
  input: string;
  reference_audio: File | Blob;
  reference_filename?: string;
  reference_text?: string;
  language?: string;
  response_format?: 'wav' | 'mp3';
  speed?: number;
  instruct?: string;
  emotion?: string;
  pinyin_overrides?: Record<string, string>;
  cfg_value?: number;
  inference_timesteps?: number;
  x_vector_only?: boolean;
  pause_ms?: number;
  runtimeId?: string;
  customApiKey?: string;
  signal?: AbortSignal;
}

export interface DesignVoiceParams {
  model: string;
  input: string;
  voice_description: string;
  language?: string;
  response_format?: 'wav' | 'mp3';
  speed?: number;
  cfg_value?: number;
  inference_timesteps?: number;
  pause_ms?: number;
  runtimeId?: string;
  customApiKey?: string;
  signal?: AbortSignal;
}

export interface CreateChatCompletionParams extends ChatCompletionRequest {
  customApiKey?: string;
  runtimeId?: string;
  signal?: AbortSignal;
  onDelta?: (text: string, chunk: ChatCompletionChunkDTO) => void;
}

async function parseGatewayError(res: Response): Promise<GatewayApiError> {
  const text = await res.text();
  if (!text) return new GatewayApiError(`推理网关返回 HTTP ${res.status}`, res.status);
  try {
    const json = JSON.parse(text) as Record<string, unknown>;
    const err = json.error as Record<string, unknown> | undefined;
    if (err && typeof err === 'object') {
      return new GatewayApiError(String(err.message ?? `推理网关返回 HTTP ${res.status}`), res.status, String(err.code ?? `http_${res.status}`), String(err.type ?? 'api_error'));
    }
    if (typeof json.detail === 'string') return new GatewayApiError(json.detail, res.status, `http_${res.status}`);
  } catch { /* fallback */ }
  return new GatewayApiError(text.slice(0, 300), res.status);
}

function buildGatewayInit(customApiKey?: string, extraHeaders?: HeadersInit): { headers: Headers; credentials: RequestCredentials } {
  const headers = new Headers(extraHeaders);
  const key = customApiKey?.trim();
  if (key) {
    headers.set('Authorization', `Bearer ${key}`);
    return { headers, credentials: 'omit' };
  }
  return { headers, credentials: 'include' };
}

async function gatewayFetch(url: string, init: RequestInit): Promise<Response> {
  const res = await fetch(url, init);
  if (!res.ok) throw await parseGatewayError(res);
  return res;
}

async function gatewayJson<T>(
  url: string,
  method: 'GET' | 'POST',
  customApiKey?: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const extra: HeadersInit = body !== undefined ? { 'Content-Type': 'application/json', Accept: 'application/json' } : { Accept: 'application/json' };
  const { headers, credentials } = buildGatewayInit(customApiKey, extra);
  const res = await gatewayFetch(url, {
    method,
    headers,
    credentials,
    signal,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  return (await res.json()) as T;
}

async function synthesizeSpeechImpl(
  params: SpeechParams,
): Promise<{ blob: Blob; contentType: string; artifactId?: string; jobId?: string }> {
  const { headers, credentials } = buildGatewayInit(params.customApiKey, { 'Content-Type': 'application/json' });
  const payload: Record<string, unknown> = {
    model: params.model,
    input: params.input,
    voice: params.voice ?? 'default',
    response_format: params.response_format ?? 'wav',
  };
  if (params.language) payload.language = params.language;
  if (params.speed !== undefined) payload.speed = params.speed;
  if (params.instruct !== undefined) payload.instruct = params.instruct;
  if (params.emotion !== undefined) payload.emotion = params.emotion;
  if (params.pinyin_overrides !== undefined) payload.pinyin_overrides = params.pinyin_overrides;
  if (params.cfg_value !== undefined) payload.cfg_value = params.cfg_value;
  if (params.inference_timesteps !== undefined) payload.inference_timesteps = params.inference_timesteps;
  if (params.lora_scale !== undefined) payload.lora_scale = params.lora_scale;
  if (params.pause_ms !== undefined) payload.pause_ms = params.pause_ms;
  const url = params.runtimeId
    ? `/instances/${encodeURIComponent(params.runtimeId)}/v1/audio/speech`
    : '/v1/audio/speech';
  const res = await gatewayFetch(url, {
    method: 'POST',
    headers,
    credentials,
    signal: params.signal,
    body: JSON.stringify(payload),
  });
  return {
    blob: await res.blob(),
    contentType: res.headers.get('Content-Type') ?? 'audio/wav',
    artifactId: res.headers.get('X-Artifact-Id') ?? undefined,
    jobId: res.headers.get('X-Job-Id') ?? undefined,
  };
}

async function cloneVoiceImpl(
  params: CloneVoiceParams,
): Promise<{ blob: Blob; contentType: string; artifactId?: string; jobId?: string }> {
  const { headers, credentials } = buildGatewayInit(params.customApiKey);
  const form = new FormData();
  form.append('model', params.model);
  form.append('input', params.input);
  form.append('response_format', params.response_format ?? 'wav');
  form.append('speed', String(params.speed ?? 1.0));
  if (params.language) form.append('language', params.language);
  if (params.reference_text?.trim()) form.append('reference_text', params.reference_text.trim());
  if (params.instruct?.trim()) form.append('instruct', params.instruct.trim());
  if (params.emotion?.trim()) form.append('emotion', params.emotion.trim());
  if (params.pinyin_overrides && Object.keys(params.pinyin_overrides).length > 0) {
    form.append('pinyin_overrides', JSON.stringify(params.pinyin_overrides));
  }
  if (params.cfg_value !== undefined) form.append('cfg_value', String(params.cfg_value));
  if (params.inference_timesteps !== undefined) {
    form.append('inference_timesteps', String(params.inference_timesteps));
  }
  if (params.x_vector_only !== undefined) {
    form.append('x_vector_only', params.x_vector_only ? 'true' : 'false');
  }
  if (params.pause_ms !== undefined) form.append('pause_ms', String(params.pause_ms));
  const fname = params.reference_filename
    || (params.reference_audio instanceof File ? params.reference_audio.name : 'reference.wav');
  form.append('reference_audio', params.reference_audio, fname);
  const url = params.runtimeId
    ? `/instances/${encodeURIComponent(params.runtimeId)}/v1/audio/clone`
    : '/v1/audio/clone';
  const res = await gatewayFetch(url, {
    method: 'POST',
    headers,
    credentials,
    signal: params.signal,
    body: form,
  });
  return {
    blob: await res.blob(),
    contentType: res.headers.get('Content-Type') ?? 'audio/wav',
    artifactId: res.headers.get('X-Artifact-Id') ?? undefined,
    jobId: res.headers.get('X-Job-Id') ?? undefined,
  };
}

async function designVoiceImpl(
  params: DesignVoiceParams,
): Promise<{ blob: Blob; contentType: string; artifactId?: string; jobId?: string }> {
  const { headers, credentials } = buildGatewayInit(params.customApiKey, { 'Content-Type': 'application/json' });
  const payload: Record<string, unknown> = {
    model: params.model,
    input: params.input,
    voice_description: params.voice_description,
    response_format: params.response_format ?? 'wav',
    speed: params.speed ?? 1.0,
  };
  if (params.language) payload.language = params.language;
  if (params.cfg_value !== undefined) payload.cfg_value = params.cfg_value;
  if (params.inference_timesteps !== undefined) payload.inference_timesteps = params.inference_timesteps;
  if (params.pause_ms !== undefined) payload.pause_ms = params.pause_ms;
  const url = params.runtimeId
    ? `/instances/${encodeURIComponent(params.runtimeId)}/v1/audio/design`
    : '/v1/audio/design';
  const res = await gatewayFetch(url, {
    method: 'POST',
    headers,
    credentials,
    signal: params.signal,
    body: JSON.stringify(payload),
  });
  return {
    blob: await res.blob(),
    contentType: res.headers.get('Content-Type') ?? 'audio/wav',
    artifactId: res.headers.get('X-Artifact-Id') ?? undefined,
    jobId: res.headers.get('X-Job-Id') ?? undefined,
  };
}

async function createChatCompletionImpl(params: CreateChatCompletionParams): Promise<ChatCompletionResponse> {
  const { customApiKey, runtimeId, signal, onDelta, ...requestBody } = params;
  const url = runtimeId
    ? `/instances/${encodeURIComponent(runtimeId)}/v1/chat/completions`
    : '/v1/chat/completions';
  const isStream = Boolean(requestBody.stream);
  const { headers, credentials } = buildGatewayInit(customApiKey, {
    'Content-Type': 'application/json',
    Accept: isStream ? 'text/event-stream' : 'application/json',
  });
  const res = await gatewayFetch(url, {
    method: 'POST',
    headers,
    credentials,
    signal,
    body: JSON.stringify({ ...requestBody, stream: isStream }),
  });
  const headerJobId = res.headers.get('X-Job-Id') ?? undefined;

  if (!isStream) {
    const json = (await res.json()) as ChatCompletionResponse;
    return headerJobId && !json.job_id ? { ...json, job_id: headerJobId } : json;
  }

  let chunkId = headerJobId ?? `chatcmpl-${Date.now()}`;
  let created = Math.floor(Date.now() / 1000);
  let resolvedModel = requestBody.model;
  let fullContent = '';
  let finishReason: string | null = null;
  const toolCallMap = new Map<number, ChatCompletionToolCallDTO>();
  let sawDone = false;

  const processLine = (rawLine: string) => {
    if (sawDone) return;
    const line = rawLine.trim();
    if (!line || line.startsWith(':')) return;
    if (!line.startsWith('data:')) return;
    const payload = line.slice(5).trim();
    if (!payload) return;
    if (payload === '[DONE]') {
      sawDone = true;
      return;
    }
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(payload) as Record<string, unknown>;
    } catch {
      return;
    }
    const errObj = parsed.error as Record<string, unknown> | undefined;
    if (errObj && typeof errObj === 'object') {
      throw new GatewayApiError(
        String(errObj.message ?? 'SSE 流式推理异常'),
        Number(errObj.status ?? 500),
        String(errObj.code ?? 'stream_error'),
        String(errObj.type ?? 'api_error'),
      );
    }
    const chunk = parsed as unknown as ChatCompletionChunkDTO;
    if (typeof chunk.id === 'string' && chunk.id) chunkId = chunk.id;
    if (typeof chunk.created === 'number') created = chunk.created;
    if (typeof chunk.model === 'string' && chunk.model) resolvedModel = chunk.model;
    if (Array.isArray(chunk.choices)) {
      for (const choice of chunk.choices) {
        if (choice.finish_reason) finishReason = choice.finish_reason;
        const deltaText = choice.delta?.content;
        if (typeof deltaText === 'string' && deltaText.length > 0) {
          fullContent += deltaText;
          onDelta?.(deltaText, chunk);
        }
        if (Array.isArray(choice.delta?.tool_calls)) {
          for (const rawTc of choice.delta.tool_calls) {
            const idx = typeof rawTc.index === 'number' && Number.isFinite(rawTc.index)
              ? rawTc.index
              : toolCallMap.size;
            let entry = toolCallMap.get(idx);
            if (!entry) {
              entry = {
                id: typeof rawTc.id === 'string' && rawTc.id ? rawTc.id : `call_${idx}`,
                type: 'function',
                function: { name: '', arguments: '' },
              };
              toolCallMap.set(idx, entry);
            } else if (typeof rawTc.id === 'string' && rawTc.id) {
              entry.id = rawTc.id;
            }
            const fn = rawTc.function as Record<string, unknown> | undefined;
            if (fn && typeof fn === 'object') {
              if (typeof fn.name === 'string' && fn.name) {
                entry.function.name += fn.name;
              }
              if (typeof fn.arguments === 'string' && fn.arguments) {
                entry.function.arguments += fn.arguments;
              }
            }
          }
        }
      }
    }
  };

  if (!res.body) {
    const text = await res.text();
    for (const rawLine of text.replace(/\r\n/g, '\n').split('\n')) {
      processLine(rawLine);
    }
  } else {
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const normalized = buffer.replace(/\r\n/g, '\n');
        const lines = normalized.split('\n');
        buffer = lines.pop() ?? '';
        for (const rawLine of lines) {
          processLine(rawLine);
        }
        if (sawDone) break;
      }
      if (!sawDone && buffer.trim()) {
        for (const rawLine of buffer.replace(/\r\n/g, '\n').split('\n')) {
          processLine(rawLine);
        }
      }
    } finally {
      try {
        await reader.cancel();
      } catch {
        /* ignore stream cancel failure */
      }
      try {
        reader.releaseLock();
      } catch {
        /* ignore lock release failure */
      }
    }
  }

  const toolCalls = Array.from(toolCallMap.entries())
    .sort(([a], [b]) => a - b)
    .map(([, tc]) => tc);
  if (sawDone && finishReason === null) {
    finishReason = toolCalls.length > 0 ? 'tool_calls' : 'stop';
  }

  return {
    id: chunkId,
    object: 'chat.completion',
    created,
    model: resolvedModel,
    job_id: headerJobId,
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content: fullContent || (toolCalls.length > 0 ? null : ''),
          ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
        },
        finish_reason: finishReason,
      },
    ],
  };
}

export const gatewayClient = {
  generateImage(params: { model: string; prompt: string; size?: string; n?: number; customApiKey?: string; workflow_json?: Record<string, unknown>; signal?: AbortSignal }): Promise<ImageGenerationResponse> {
    return gatewayJson<ImageGenerationResponse>('/v1/images/generations', 'POST', params.customApiKey, {
      model: params.model, prompt: params.prompt, size: params.size ?? '1024x1024', n: params.n ?? 1, ...(params.workflow_json ? { workflow_json: params.workflow_json } : {}),
    }, params.signal);
  },
  createVideoGeneration(params: { model: string; prompt: string; duration_sec?: number; customApiKey?: string; workflow_json?: Record<string, unknown>; signal?: AbortSignal }): Promise<VideoGenerationResponse> {
    return gatewayJson<VideoGenerationResponse>('/v1/videos/generations', 'POST', params.customApiKey, {
      model: params.model, prompt: params.prompt, duration_sec: params.duration_sec ?? 5, ...(params.workflow_json ? { workflow_json: params.workflow_json } : {}),
    }, params.signal);
  },
  getVideoGeneration(jobId: string, customApiKey?: string, signal?: AbortSignal): Promise<VideoGenerationResponse> {
    return gatewayJson<VideoGenerationResponse>(`/v1/videos/generations/${encodeURIComponent(jobId)}`, 'GET', customApiKey, undefined, signal);
  },
  synthesizeSpeech: synthesizeSpeechImpl,
  createSpeech: synthesizeSpeechImpl,
  cloneVoice: cloneVoiceImpl,
  designVoice: designVoiceImpl,
  createChatCompletion: createChatCompletionImpl,
};
