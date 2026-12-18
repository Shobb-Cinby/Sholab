import type { ModelSpecDTO, RuntimeDTO, RuntimeStatus } from '../../types/api';

export type PoolRole = 'llm' | 'comfyui' | 'tts' | 'notebook' | 'hybrid';

export function isRuntimeActive(status: RuntimeStatus): boolean {
  return status === 'provisioning' || status === 'bootstrapping' || status === 'ready' || status === 'stopping';
}

export function getRuntimeModelSpecs(rt: RuntimeDTO, modelMap: Map<string, ModelSpecDTO>): ModelSpecDTO[] {
  return rt.models.map((id) => modelMap.get(id)).filter((s): s is ModelSpecDTO => Boolean(s));
}

export function hasLlmCapability(rt: RuntimeDTO, modelMap: Map<string, ModelSpecDTO>): boolean {
  if (rt.llm_local_port != null) return true;
  return rt.models.some((id) => {
    const m = modelMap.get(id);
    return m?.engine === 'llm' || m?.kind === 'chat';
  });
}

export function hasComfyCapability(rt: RuntimeDTO, modelMap: Map<string, ModelSpecDTO>): boolean {
  if (rt.instance_mode === 'standalone_comfy' || rt.comfy_local_port != null) return true;
  return rt.models.some((id) => modelMap.get(id)?.engine === 'comfyui');
}

export function hasTtsCapability(rt: RuntimeDTO, modelMap: Map<string, ModelSpecDTO>): boolean {
  if (rt.tts_local_port != null) return true;
  return rt.models.some((id) => modelMap.get(id)?.engine === 'tts');
}

export function isLlamaServerModel(spec?: ModelSpecDTO | null): boolean {
  if (!spec) return false;
  const backend = spec.default_params?.llm_backend;
  return backend === 'llama_server' || backend === 'llama-server';
}

export function inferPoolRole(rt: RuntimeDTO, modelMap: Map<string, ModelSpecDTO>): PoolRole {
  const llm = hasLlmCapability(rt, modelMap);
  const comfy = hasComfyCapability(rt, modelMap);
  const tts = hasTtsCapability(rt, modelMap);
  const engineCount = Number(llm) + Number(comfy) + Number(tts);
  if (rt.launch_mode === 'notebook' && engineCount === 0) return 'notebook';
  if (engineCount > 1) return 'hybrid';
  if (llm) return 'llm';
  if (comfy) return 'comfyui';
  if (tts) return 'tts';
  return rt.launch_mode === 'notebook' ? 'notebook' : 'comfyui';
}

export const POOL_ROLE_META: Record<PoolRole, { label: string; shortLabel: string; swatch: string }> = {
  llm: { label: 'LLM 推理池', shortLabel: 'LLM', swatch: 'var(--gray-900)' },
  comfyui: { label: 'ComfyUI 图像/视频池', shortLabel: 'Comfy', swatch: 'var(--accent)' },
  tts: { label: 'TTS 语音池', shortLabel: 'TTS', swatch: 'var(--gray-400)' },
  hybrid: { label: '多模混部 Co-Host', shortLabel: '混部', swatch: 'var(--gray-300)' },
  notebook: { label: '笔记本交互实例', shortLabel: 'NB', swatch: 'var(--border-strong)' },
};

export function summarizeRuntimeError(raw: string, gpu: string): { summary: string; rawDetail: string | null } {
  const trimmed = raw.trim();
  const isTb = trimmed.includes('Traceback (most recent call last)') || (trimmed.includes('╭') && trimmed.includes('╰'));
  if (isTb && /service unavailable|\b503\b|http 503/i.test(trimmed)) {
    return {
      summary: `Google Colab 上游 ${gpu} 算力池临时不可用（HTTP 503），可点击「重试启动」或切换其他 GPU 型号。`,
      rawDetail: trimmed,
    };
  }
  if (isTb) {
    const after = trimmed.includes('╯') ? trimmed.split('╯').pop()?.trim() ?? '' : '';
    return {
      summary: after.replace(/\s+/g, ' ').trim() || trimmed.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).pop() || trimmed,
      rawDetail: trimmed,
    };
  }
  return { summary: trimmed, rawDetail: null };
}

export function fmtCountdown(sec: number | null | undefined): string {
  if (sec == null || sec < 0) return '—';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}
