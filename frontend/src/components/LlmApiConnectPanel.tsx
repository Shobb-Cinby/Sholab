import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  AlertTriangle, Check, Code2, Copy, Eye, EyeOff, Globe, KeyRound, Loader2, Plus, Server, Terminal,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import { formatScopeOneLiner } from './ApiKeyScopeEditor';
import type { ApiKeyCreateResponseDTO, ApiKeyDTO, CatalogResponseDTO, ModelSpecDTO, RuntimeDTO } from '../types/api';
import { ModalSheet } from './ui/ModalSheet';

export interface LlmApiConnectPanelProps {
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  publicBaseUrl?: string | null;
  canManageKeys: boolean;
  initialRuntimeId?: string | null;
  initialModelId?: string | null;
  compactHeader?: boolean;
  onKeyCreated?: (created: ApiKeyCreateResponseDTO) => void;
}

export interface LlmApiConnectDialogProps extends LlmApiConnectPanelProps {
  open: boolean;
  onClose: () => void;
}

type EndpointMode = 'global' | 'pinned';
type SnippetTab = 'python' | 'curl' | 'clients' | 'javascript';

const SNIPPET_TABS: ReadonlyArray<{ id: SnippetTab; label: string }> = [
  { id: 'python', label: 'OpenAI Python SDK' },
  { id: 'curl', label: 'cURL' },
  { id: 'clients', label: '第三方客户端配置' },
  { id: 'javascript', label: 'JavaScript / Fetch' },
];

const QUICK_TTL_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '', label: '永不过期' },
  { value: '24', label: '24 小时' },
  { value: '168', label: '7 天' },
  { value: '720', label: '30 天' },
];

const isActiveRuntime = (rt: RuntimeDTO): boolean => (
  rt.status === 'provisioning' || rt.status === 'bootstrapping' || rt.status === 'ready' || rt.status === 'stopping'
);

const formatShortExpiry = (iso: string | null): string => {
  if (!iso) return '永久';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : `至 ${d.toLocaleDateString('zh-CN', { month: 'numeric', day: 'numeric' })}`;
};

let lastCopyAnnouncement = '';

async function copyTextWithFallback(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fallback below */
  }
  const prev = document.activeElement as HTMLElement | null;
  const el = Object.assign(document.createElement('textarea'), { value: text });
  el.setAttribute('readonly', '');
  el.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  document.body.append(el);
  el.select();
  try {
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    el.remove();
    prev?.focus({ preventScroll: true });
  }
}

function CopyButton({ value, label, visibleLabel }: { value: string; label: string; visibleLabel?: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [liveText, setLiveText] = useState('');
  const timerRef = useRef<number | null>(null);

  useEffect(() => () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
  }, []);

  const handleCopy = async () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    const ok = await copyTextWithFallback(value);
    let msg = ok ? '已复制' : '复制失败';
    if (msg === lastCopyAnnouncement) msg += '\u00A0';
    lastCopyAnnouncement = msg;
    setState(ok ? 'copied' : 'failed');
    setLiveText('');
    window.requestAnimationFrame(() => setLiveText(msg));
    timerRef.current = window.setTimeout(() => {
      setState('idle');
      setLiveText('');
      timerRef.current = null;
    }, 1800);
  };

  return (
    <span className="relative inline-flex shrink-0 items-center gap-1.5">
      <button
        type="button"
        className="cms-btn cms-btn-secondary cms-btn-sm"
        style={{ minInlineSize: 32, minBlockSize: 32 }}
        aria-label={visibleLabel ? undefined : label}
        data-copied={state === 'copied' ? '' : undefined}
        data-failed={state === 'failed' ? '' : undefined}
        onClick={() => void handleCopy()}
      >
        {state === 'copied' ? <Check size={13} strokeWidth={2} aria-hidden="true" /> : <Copy size={13} strokeWidth={1.75} aria-hidden="true" />}
        {visibleLabel && <span>{state === 'copied' ? '已复制' : state === 'failed' ? '复制失败' : visibleLabel}</span>}
      </button>
      <span
        role="status"
        className="pointer-events-none text-[11px] font-medium transition-opacity duration-150 motion-reduce:transition-none"
        style={{
          opacity: liveText ? 1 : 0,
          color: state === 'failed' ? 'var(--danger-text)' : 'var(--success-text)',
          ...(visibleLabel ? { position: 'absolute', width: 1, height: 1, overflow: 'hidden' } : {}),
        }}
      >
        {liveText}
      </span>
    </span>
  );
}

function buildLlmSnippet(
  tab: SnippetTab,
  baseUrl: string,
  apiKey: string,
  modelId: string,
): string {
  const chatUrl = `${baseUrl}/chat/completions`;
  const modelsUrl = `${baseUrl}/models`;

  if (tab === 'python') {
    return `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${apiKey}",
)

# 1) 查看当前在线模型
print([m.id for m in client.models.list().data])

# 2) SSE 流式对话（支持 Tool Calling 与内联 Base64 多模态图像）
stream = client.chat.completions.create(
    model="${modelId}",
    messages=[
        {"role": "system", "content": "你是一位严谨高效的技术助手。"},
        {"role": "user", "content": "用三句话总结 Colab GPU 隧道推理的核心优势。"},
    ],
    temperature=0.7,
    max_tokens=1024,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()`;
  }

  if (tab === 'curl') {
    return `# 1) 查询已就绪模型列表
curl -sS "${modelsUrl}" \\
  -H "Authorization: Bearer ${apiKey}"

# 2) 发送 OpenAI 兼容流式对话请求
curl -N -X POST "${chatUrl}" \\
  -H "Authorization: Bearer ${apiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelId}",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello from Colab Model Studio!"}
    ],
    "temperature": 0.7,
    "max_tokens": 1024,
    "stream": true
  }'`;
  }

  if (tab === 'clients') {
    return JSON.stringify({
      provider_type: 'OpenAI Compatible',
      clients_supported: ['Cherry Studio', 'Chatbox', 'Open WebUI', 'Cline', 'Cursor', 'Continue'],
      config: {
        base_url: baseUrl,
        api_key: apiKey,
        model_id: modelId,
        chat_completions_endpoint: chatUrl,
        models_endpoint: modelsUrl,
      },
      capabilities: {
        streaming_sse: true,
        tool_calling: true,
        vision_input: 'inline data:image/(png|jpeg|webp|gif);base64,... only (remote http(s) URLs return 400 remote_url_forbidden)',
        auto_spawn_on_offline: false,
      },
    }, null, 2);
  }

  return `const BASE_URL = "${baseUrl}";
const API_KEY = "${apiKey}";

const res = await fetch(\`\${BASE_URL}/chat/completions\`, {
  method: "POST",
  headers: {
    Authorization: \`Bearer \${API_KEY}\`,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    model: "${modelId}",
    messages: [{ role: "user", content: "你好，请介绍一下你的能力。" }],
    temperature: 0.7,
    stream: true,
  }),
});

if (!res.ok || !res.body) throw new Error(\`HTTP \${res.status}\`);
const reader = res.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  process.stdout?.write?.(decoder.decode(value, { stream: true }));
}`;
}

export function LlmApiConnectPanel({
  runtimes,
  catalog,
  publicBaseUrl,
  canManageKeys,
  initialRuntimeId = null,
  initialModelId = null,
  compactHeader = false,
  onKeyCreated,
}: LlmApiConnectPanelProps) {
  const baseId = useId();
  const tabRefs = useRef<Partial<Record<SnippetTab, HTMLButtonElement | null>>>({});

  const origin = useMemo(() => {
    const configured = publicBaseUrl?.trim();
    const raw = configured
      || (typeof window !== 'undefined' && window.location.origin ? window.location.origin : 'http://127.0.0.1:39180');
    return raw.replace(/\/+$/, '');
  }, [publicBaseUrl]);

  const catalogModelMap = useMemo(() => {
    const m = new Map<string, ModelSpecDTO>();
    for (const spec of catalog?.models ?? []) m.set(spec.id, spec);
    return m;
  }, [catalog]);

  const activeRuntimes = useMemo(() => runtimes.filter(isActiveRuntime), [runtimes]);

  const llmRuntimes = useMemo(() => {
    const matches = activeRuntimes.filter(
      (rt) => rt.llm_local_port != null || rt.models.some((mid) => catalogModelMap.get(mid)?.engine === 'llm'),
    );
    return matches.length > 0 ? matches : activeRuntimes;
  }, [activeRuntimes, catalogModelMap]);

  const [endpointMode, setEndpointMode] = useState<EndpointMode>(() => (initialRuntimeId ? 'pinned' : 'global'));
  const [selectedRuntimeId, setSelectedRuntimeId] = useState<string>(() => {
    if (initialRuntimeId) return initialRuntimeId;
    const readyLlm = llmRuntimes.find((rt) => rt.status === 'ready');
    return readyLlm?.id ?? llmRuntimes[0]?.id ?? '';
  });

  useEffect(() => {
    if (initialRuntimeId) {
      setEndpointMode('pinned');
      setSelectedRuntimeId(initialRuntimeId);
    }
  }, [initialRuntimeId]);

  useEffect(() => {
    if (llmRuntimes.length === 0) {
      if (!initialRuntimeId) {
        setSelectedRuntimeId('');
        if (endpointMode === 'pinned') setEndpointMode('global');
      }
      return;
    }
    if (!llmRuntimes.some((r) => r.id === selectedRuntimeId) && !initialRuntimeId) {
      const preferred = llmRuntimes.find((r) => r.status === 'ready') ?? llmRuntimes[0];
      setSelectedRuntimeId(preferred.id);
    }
  }, [llmRuntimes, selectedRuntimeId, initialRuntimeId, endpointMode]);

  const modelChoices = useMemo(() => {
    const readyByModel = new Map<string, RuntimeDTO>();
    for (const rt of activeRuntimes) {
      for (const mid of rt.models) {
        const ex = readyByModel.get(mid);
        if (!ex || rt.status === 'ready') readyByModel.set(mid, rt);
      }
    }
    const items: Array<{ id: string; label: string; ready: boolean; statusText: string }> = [];
    const seen = new Set<string>();
    const chatSpecs = (catalog?.models ?? []).filter((m) => m.kind === 'chat' || m.engine === 'llm');
    for (const spec of chatSpecs) {
      seen.add(spec.id);
      const rt = readyByModel.get(spec.id);
      const ready = rt?.status === 'ready';
      items.push({
        id: spec.id,
        label: `${spec.display_name} (${spec.id})`,
        ready,
        statusText: ready ? `已就绪 · ${rt.gpu_type}` : rt ? `状态: ${rt.status}` : '未启动 (调用返回 503)',
      });
    }
    for (const rt of activeRuntimes) {
      if (rt.llm_local_port == null) continue;
      for (const mid of rt.models) {
        if (seen.has(mid)) continue;
        seen.add(mid);
        const ready = rt.status === 'ready';
        items.push({
          id: mid,
          label: mid,
          ready,
          statusText: ready ? `已就绪 · ${rt.gpu_type}` : `状态: ${rt.status}`,
        });
      }
    }
    items.sort((a, b) => Number(b.ready) - Number(a.ready));
    return items;
  }, [catalog, activeRuntimes]);

  const [selectedModelId, setSelectedModelId] = useState<string>(() => initialModelId || 'qwen3-8b-instruct');
  useEffect(() => {
    if (initialModelId) {
      setSelectedModelId(initialModelId);
      return;
    }
    if (modelChoices.length > 0 && !modelChoices.some((c) => c.id === selectedModelId)) {
      setSelectedModelId((modelChoices.find((c) => c.ready) ?? modelChoices[0]).id);
    }
  }, [initialModelId, modelChoices, selectedModelId]);

  const [snippetTab, setSnippetTab] = useState<SnippetTab>('python');
  const [apiKeys, setApiKeys] = useState<ApiKeyDTO[]>([]);
  const [loadingKeys, setLoadingKeys] = useState(false);
  const [creatingKey, setCreatingKey] = useState(false);
  const [mintTtlHours, setMintTtlHours] = useState('');
  const [mintScopeMode, setMintScopeMode] = useState<'global' | 'model_only' | 'pinned_runtime'>('global');
  const [keyError, setKeyError] = useState<string | null>(null);
  const [mintedKey, setMintedKey] = useState<{ name: string; plaintext: string; expiresAt: string | null; scopeLabel: string } | null>(null);
  const [manualKey, setManualKey] = useState('');
  const [showKeyText, setShowKeyText] = useState(false);

  const loadKeys = useCallback(async () => {
    if (!canManageKeys) return;
    setLoadingKeys(true);
    try {
      setApiKeys((await adminClient.listKeys()).filter((k) => k.is_active));
    } catch {
      /* non-fatal */
    } finally {
      setLoadingKeys(false);
    }
  }, [canManageKeys]);

  useEffect(() => {
    void loadKeys();
  }, [loadKeys]);

  const handleMintKey = async () => {
    if (!canManageKeys || creatingKey) return;
    setCreatingKey(true);
    setKeyError(null);
    const parsedTtl = mintTtlHours ? Number(mintTtlHours) : null;
    const pinnedTarget = endpointMode === 'pinned' && selectedRuntimeId ? selectedRuntimeId : null;
    const effMode = mintScopeMode === 'pinned_runtime' && !pinnedTarget ? 'model_only' : mintScopeMode;
    try {
      const slug = selectedModelId.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 18) || 'chat';
      const created = await adminClient.createKey({
        name: effMode === 'global' ? `llm-api-${slug}` : effMode === 'pinned_runtime' ? `rt-llm-${slug}` : `model-${slug}`,
        rpm_limit: 60,
        expires_in_hours: parsedTtl && Number.isFinite(parsedTtl) ? parsedTtl : null,
        allowed_runtime_ids: effMode === 'pinned_runtime' && pinnedTarget ? [pinnedTarget] : null,
        allowed_models: effMode === 'global' ? null : [effectiveModel],
        allowed_workflows: effMode === 'global' ? null : [],
      });
      setMintedKey({
        name: created.key.name,
        plaintext: created.plaintext_key,
        expiresAt: created.key.expires_at,
        scopeLabel: formatScopeOneLiner(created.key),
      });
      setManualKey(created.plaintext_key);
      setShowKeyText(true);
      setApiKeys((p) => [created.key, ...p]);
      onKeyCreated?.(created);
    } catch (err) {
      setKeyError(err instanceof AdminApiError ? err.message : '生成 API Key 失败，请检查权限');
    } finally {
      setCreatingKey(false);
    }
  };

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const nextIdx =
      e.key === 'ArrowRight' ? (idx + 1) % SNIPPET_TABS.length
        : e.key === 'ArrowLeft' ? (idx - 1 + SNIPPET_TABS.length) % SNIPPET_TABS.length
          : e.key === 'Home' ? 0
            : e.key === 'End' ? SNIPPET_TABS.length - 1
              : -1;
    if (nextIdx < 0) return;
    e.preventDefault();
    const target = SNIPPET_TABS[nextIdx];
    setSnippetTab(target.id);
    tabRefs.current[target.id]?.focus();
  };

  const activeChoice = modelChoices.find((c) => c.id === selectedModelId);
  const pinnedRuntime = runtimes.find((r) => r.id === selectedRuntimeId) ?? null;
  const pinnedRuntimeInactive = endpointMode === 'pinned'
    && Boolean(selectedRuntimeId)
    && (!pinnedRuntime || !isActiveRuntime(pinnedRuntime));
  const effectiveRuntimeId = endpointMode === 'pinned' && selectedRuntimeId ? selectedRuntimeId : null;
  const effectiveBaseUrl = effectiveRuntimeId ? `${origin}/instances/${effectiveRuntimeId}/v1` : `${origin}/v1`;
  const effectiveKey = manualKey.trim() || mintedKey?.plaintext || 'sk-colab-YOUR_API_KEY';
  const effectiveModel = selectedModelId || 'qwen3-8b-instruct';

  const endpointRows = [
    { label: 'OpenAI Base URL', badge: 'BASE', val: effectiveBaseUrl },
    { label: 'Chat Completions', badge: 'POST', val: `${effectiveBaseUrl}/chat/completions` },
    { label: 'Models List', badge: 'GET', val: `${effectiveBaseUrl}/models` },
    { label: 'Model ID', badge: 'ID', val: effectiveModel },
  ];

  const activeSnippet = useMemo(
    () => buildLlmSnippet(snippetTab, effectiveBaseUrl, effectiveKey, effectiveModel),
    [snippetTab, effectiveBaseUrl, effectiveKey, effectiveModel],
  );

  const readyLlmCount = modelChoices.filter((c) => c.ready).length;

  return (
    <div className="min-w-0 space-y-4">
      {!compactHeader && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <Globe size={17} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
              OpenAI 兼容 LLM 外放 API 接入指南
            </h2>
            <span className={`cms-badge tabular-nums ${readyLlmCount > 0 ? 'cms-badge-success' : 'cms-badge-neutral'}`}>
              {readyLlmCount > 0 ? `${readyLlmCount} 个 LLM 已就绪` : '暂无在线 LLM 实例'}
            </span>
          </div>
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
            兼容 OpenAI SDK · Cherry Studio · Chatbox · Open WebUI · Cline
          </span>
        </div>
      )}

      {pinnedRuntimeInactive && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs"
          style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}
          data-testid="pinned-runtime-inactive-alert"
        >
          <span className="flex items-start gap-2">
            <AlertTriangle size={14} strokeWidth={1.75} className="mt-0.5 shrink-0" aria-hidden="true" />
            <span>
              指定实例 <code className="font-mono-data">#{selectedRuntimeId.slice(0, 8)}</code> 已关闭或异常，其直连端点已失效（外部调用将返回{' '}
              <code className="font-mono-data">503 model_not_running</code>）。
            </span>
          </span>
          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0" onClick={() => setEndpointMode('global')}>
            切回全局路由 (/v1)
          </button>
        </div>
      )}

      {!pinnedRuntimeInactive && activeChoice && !activeChoice.ready && (
        <div
          role="status"
          className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs"
          style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}
        >
          <AlertTriangle size={14} strokeWidth={1.75} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>
            当前选中模型 <code className="font-mono-data">{effectiveModel}</code> 尚未在活跃 GPU 上就绪，外部调用将返回{' '}
            <code className="font-mono-data">503 model_not_running</code>（网关绝不会隐式烧 CU 自动开机）。请先在「GPU 实例舰队」启动对应 LLM 模型。
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="cms-card-inset space-y-2.5 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}>
              <Code2 size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
              <span>接入端点与目标模型</span>
            </span>
            <div role="group" aria-label="LLM API 路由模式" className="cms-segmented">
              <button
                type="button"
                aria-pressed={endpointMode === 'global'}
                className="cms-segmented-btn"
                onClick={() => setEndpointMode('global')}
              >
                全局路由 (/v1)
              </button>
              <button
                type="button"
                aria-pressed={endpointMode === 'pinned'}
                className="cms-segmented-btn"
                disabled={llmRuntimes.length === 0 && !initialRuntimeId}
                title={llmRuntimes.length === 0 && !initialRuntimeId ? '暂无活跃 LLM 实例，已关闭实例的直连端点均已失效' : undefined}
                onClick={() => setEndpointMode('pinned')}
              >
                指定实例直连
              </button>
            </div>
          </div>

          <div className={endpointMode === 'pinned' ? 'grid grid-cols-1 gap-2 sm:grid-cols-2' : 'grid grid-cols-1 gap-2'}>
            <div className="flex min-w-0 flex-col gap-1">
              <label htmlFor={`${baseId}-model`} className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                目标模型 (model)
              </label>
              <select
                id={`${baseId}-model`}
                className="cms-select font-mono-data w-full text-xs"
                value={effectiveModel}
                onChange={(e) => setSelectedModelId(e.target.value)}
              >
                {modelChoices.length === 0 ? (
                  <option value="qwen3-8b-instruct">qwen3-8b-instruct</option>
                ) : (
                  modelChoices.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.id} — {c.statusText}
                    </option>
                  ))
                )}
              </select>
            </div>
            {endpointMode === 'pinned' && (
              <div className="flex min-w-0 flex-col gap-1">
                <label htmlFor={`${baseId}-runtime`} className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  绑定活跃 GPU 实例
                </label>
                <select
                  id={`${baseId}-runtime`}
                  className="cms-select font-mono-data w-full text-xs"
                  value={selectedRuntimeId}
                  onChange={(e) => setSelectedRuntimeId(e.target.value)}
                >
                  {pinnedRuntimeInactive && (
                    <option value={selectedRuntimeId}>
                      {(pinnedRuntime?.label?.trim() || selectedRuntimeId.slice(0, 12))}（已关闭 · 直连已失效）
                    </option>
                  )}
                  {llmRuntimes.map((rt) => (
                    <option key={rt.id} value={rt.id}>
                      {(rt.label?.trim() || rt.id.slice(0, 12))} ({rt.gpu_type} · {rt.status})
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {endpointMode === 'pinned' && pinnedRuntime && !pinnedRuntimeInactive && (
            <div className="flex items-center gap-1.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>
              <Server size={12} aria-hidden="true" />
              <span>直连将固定路由到活跃实例 #{pinnedRuntime.id.slice(0, 8)}（状态：{pinnedRuntime.status}；停机后自动失效）</span>
            </div>
          )}
          {endpointMode === 'global' && llmRuntimes.length === 0 && (
            <div className="flex items-center gap-1.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>
              <Server size={12} aria-hidden="true" />
              <span>已自动过滤已关闭的历史实例；全局路由 <code className="font-mono-data">/v1</code> 在重启同名模型后即可无缝恢复。</span>
            </div>
          )}

          <div className="space-y-1.5">
            {endpointRows.map((row) => (
              <div
                key={row.label}
                className="flex items-center justify-between gap-2 rounded-md border px-2.5 py-1.5"
                style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className="cms-badge cms-badge-neutral font-mono-data text-[10px]">{row.badge}</span>
                    <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>{row.label}</span>
                  </div>
                  <code className="font-mono-data mt-0.5 block truncate text-[11px]" style={{ color: 'var(--text-primary)' }} title={row.val}>
                    {row.val}
                  </code>
                </div>
                <CopyButton value={row.val} label={`复制 ${row.label}`} />
              </div>
            ))}
          </div>
        </div>

        <div className="cms-card-inset flex flex-col justify-between space-y-3 p-3.5 text-xs">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}>
                <KeyRound size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                <span>推理 API Key（支持限定模型/实例）</span>
              </div>
              {canManageKeys && (
                <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                  <select
                    aria-label="新建密钥权限范围"
                    className="cms-select shrink-0 text-xs"
                    style={{ width: 'auto', minBlockSize: 32, paddingBlock: 4 }}
                    value={mintScopeMode}
                    onChange={(e) => setMintScopeMode(e.target.value as 'global' | 'model_only' | 'pinned_runtime')}
                  >
                    <option value="global">全局通用</option>
                    <option value="model_only">仅限当前模型（禁工作流）</option>
                    {effectiveRuntimeId && (
                      <option value="pinned_runtime">仅限当前实例与模型</option>
                    )}
                  </select>
                  <select
                    aria-label="新建密钥有效期"
                    className="cms-select shrink-0 text-xs"
                    style={{ width: 'auto', minBlockSize: 32, paddingBlock: 4 }}
                    value={mintTtlHours}
                    onChange={(e) => setMintTtlHours(e.target.value)}
                  >
                    {QUICK_TTL_OPTIONS.map((o) => <option key={o.value || 'never'} value={o.value}>{o.label}</option>)}
                  </select>
                  <button
                    type="button"
                    className={`cms-btn cms-btn-sm shrink-0 ${apiKeys.length > 0 && mintScopeMode === 'global' ? 'cms-btn-secondary' : 'cms-btn-primary'}`}
                    disabled={creatingKey}
                    onClick={() => void handleMintKey()}
                  >
                    {creatingKey ? <Loader2 size={13} strokeWidth={2} className="animate-spin" aria-hidden="true" /> : <Plus size={13} strokeWidth={2} aria-hidden="true" />}
                    <span>{creatingKey ? '生成中…' : mintScopeMode === 'global' ? '新建全局密钥' : '签发限定密钥'}</span>
                  </button>
                </div>
              )}
            </div>
            <p className="m-0 text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
              {apiKeys.length > 0
                ? `已有 ${apiKeys.length} 个活跃密钥；支持按全局、单模型或单实例签发，并可随时在上方密钥列表中点击「调整权限」。`
                : '支持签发全局通用密钥，或限定为仅当前模型 / 锁定实例使用。'}
            </p>

            {keyError && (
              <div role="alert" className="rounded-md px-2.5 py-1.5" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
                {keyError}
              </div>
            )}

            {mintedKey && (
              <div className="space-y-1.5 rounded-lg p-2.5" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">新密钥已生成（{mintedKey.name} · {mintedKey.scopeLabel} · {formatShortExpiry(mintedKey.expiresAt)}）— 仅本次显示明文：</span>
                  <CopyButton value={mintedKey.plaintext} label="复制新生成的 API Key" visibleLabel="复制 Key" />
                </div>
                <code className="font-mono-data block break-all rounded px-2 py-1 text-[11px]" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--text-primary)' }}>
                  {mintedKey.plaintext}
                </code>
              </div>
            )}

            <div className="space-y-1">
              <label htmlFor={`${baseId}-manual-key`} className="block font-medium" style={{ color: 'var(--text-secondary)' }}>
                填入已有 API Key（仅本地填充下方配置示例，不上传保存）
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  id={`${baseId}-manual-key`}
                  type={showKeyText ? 'text' : 'password'}
                  className="cms-input font-mono-data text-xs"
                  style={{ minBlockSize: 36 }}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="sk-colab-..."
                  value={manualKey}
                  onChange={(e) => setManualKey(e.target.value)}
                />
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                  aria-label={showKeyText ? '隐藏密钥明文' : '显示密钥明文'}
                  onClick={() => setShowKeyText((v) => !v)}
                >
                  {showKeyText ? <EyeOff size={14} strokeWidth={1.75} aria-hidden="true" /> : <Eye size={14} strokeWidth={1.75} aria-hidden="true" />}
                </button>
              </div>
            </div>
          </div>

          <div className="space-y-1.5 rounded-md border p-2.5" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}>
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>可复用的活跃全局密钥（SHA-256 脱敏存储）</span>
              {loadingKeys && <Loader2 size={12} strokeWidth={2} className="animate-spin" aria-hidden="true" />}
            </div>
            {apiKeys.length === 0 ? (
              <p className="m-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                {canManageKeys ? '暂无活跃密钥，点击上方「生成全局 API Key」即可创建。' : '请联系管理员在「外放与密钥」页签发 sk-colab-* API Key。'}
              </p>
            ) : (
              <ul className="m-0 flex list-none flex-wrap gap-1.5 p-0">
                {apiKeys.slice(0, 6).map((k) => (
                  <li key={k.id} className="cms-badge cms-badge-neutral font-mono-data text-[11px]">
                    {k.name}: {k.key_prefix}… · {formatScopeOneLiner(k)} · {formatShortExpiry(k.expires_at)}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <Terminal size={14} strokeWidth={1.75} className="shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <div role="tablist" aria-label="LLM API 接入代码格式" className="cms-segmented flex flex-nowrap overflow-x-auto">
              {SNIPPET_TABS.map((t, idx) => (
                <button
                  key={t.id}
                  ref={(el) => { tabRefs.current[t.id] = el; }}
                  type="button"
                  role="tab"
                  id={`${baseId}-tab-${t.id}`}
                  aria-selected={snippetTab === t.id}
                  tabIndex={snippetTab === t.id ? 0 : -1}
                  className="cms-segmented-btn shrink-0 whitespace-nowrap"
                  onClick={() => setSnippetTab(t.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, idx)}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
          <CopyButton value={activeSnippet} label="复制当前 LLM 接入示例" visibleLabel="复制代码/配置" />
        </div>

        <div role="tabpanel" aria-labelledby={`${baseId}-tab-${snippetTab}`}>
          <pre tabIndex={0} className="cms-terminal cms-scroll m-0 max-h-[340px] max-w-full overflow-auto rounded-lg p-3.5 text-xs leading-relaxed">
            <code>{activeSnippet}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}

export function LlmApiConnectDialog({
  open,
  onClose,
  ...panelProps
}: LlmApiConnectDialogProps) {
  return (
    <ModalSheet
      open={open}
      title="OpenAI 兼容 LLM API 外放接入"
      subtitle="支持 OpenAI SDK、Cherry Studio、Chatbox、Open WebUI、Cline 等客户端直连"
      size="wide"
      testId="llm-api-connect-dialog"
      onClose={() => onClose()}
      footer={(
        <button type="button" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" onClick={onClose}>
          关闭
        </button>
      )}
    >
      {open && <LlmApiConnectPanel {...panelProps} compactHeader />}
    </ModalSheet>
  );
}
