import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle, Check, Code2, Copy, Download, Eye, EyeOff, Globe, KeyRound, Loader2, Plus, Terminal,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { formatScopeOneLiner } from '../ApiKeyScopeEditor';
import type { ApiKeyDTO, WorkflowDTO, WorkflowInputFieldDTO } from '../../types/api';
import { downloadWorkflowAsJson } from './workflowJsonImport';

export interface WorkflowApiPublishPanelProps {
  workflow: WorkflowDTO;
  inputValues: Record<string, unknown>;
  canManageSettings: boolean;
  canManageKeys: boolean;
  publishing: boolean;
  onTogglePublish: () => void | Promise<void>;
}

type SnippetTab = 'config_json' | 'env' | 'curl' | 'python' | 'javascript';
const SNIPPET_TABS: ReadonlyArray<{ id: SnippetTab; label: string }> = [
  { id: 'config_json', label: '配置方 JSON' }, { id: 'env', label: '.env 变量' },
  { id: 'curl', label: 'cURL' }, { id: 'python', label: 'Python' }, { id: 'javascript', label: 'JavaScript' },
];
const QUICK_TTL_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '', label: '永不过期' }, { value: '24', label: '24 小时' },
  { value: '168', label: '7 天' }, { value: '720', label: '30 天' },
];
const formatShortExpiry = (iso: string | null): string => {
  if (!iso) return '永久';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : `至 ${d.toLocaleDateString('zh-CN', { month: 'numeric', day: 'numeric' })}`;
};
const TYPE_LABELS: Record<WorkflowInputFieldDTO['type'], string> = {
  text: 'string', number: 'number', boolean: 'boolean', select: 'string',
  asset_image: 'asset_id (图片)', asset_video: 'asset_id (视频)', asset_audio: 'asset_id (音频)',
};
const typeDisplay = (f: WorkflowInputFieldDTO) => (f.type === 'select' && f.options.length > 0 ? `enum(${f.options.join('|')})` : TYPE_LABELS[f.type]);

let lastAnnouncement = '';
async function copyWithFallback(text: string): Promise<boolean> {
  if (!text) return false;
  try { if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return true; } } catch { /* fallback */ }
  const prev = document.activeElement as HTMLElement | null;
  const el = Object.assign(document.createElement('textarea'), { value: text });
  el.setAttribute('readonly', ''); el.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  document.body.append(el); el.select();
  try { return document.execCommand('copy'); } catch { return false; } finally { el.remove(); prev?.focus({ preventScroll: true }); }
}

function CopyFieldButton({ value, label, visibleLabel }: { value: string; label: string; visibleLabel?: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [liveText, setLiveText] = useState('');
  const timerRef = useRef<number | null>(null);
  useEffect(() => () => { if (timerRef.current !== null) window.clearTimeout(timerRef.current); }, []);
  const handleCopy = async () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    const ok = await copyWithFallback(value); setState(ok ? 'copied' : 'failed');
    let msg = ok ? '已复制' : '复制失败';
    if (msg === lastAnnouncement) msg += '\u00A0';
    lastAnnouncement = msg; setLiveText('');
    window.requestAnimationFrame(() => setLiveText(msg));
    timerRef.current = window.setTimeout(() => { setState('idle'); setLiveText(''); timerRef.current = null; }, 1800);
  };
  return (
    <span className="relative inline-flex shrink-0 items-center gap-1.5">
      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" style={{ minInlineSize: 32, minBlockSize: 32 }} aria-label={visibleLabel ? undefined : label} data-copied={state === 'copied' ? '' : undefined} data-failed={state === 'failed' ? '' : undefined} onClick={() => void handleCopy()}>
        {state === 'copied' ? <Check size={13} strokeWidth={2} aria-hidden="true" /> : <Copy size={13} strokeWidth={1.75} aria-hidden="true" />}
        {visibleLabel && <span>{state === 'copied' ? '已复制' : state === 'failed' ? '复制失败' : visibleLabel}</span>}
      </button>
      <span role="status" className="pointer-events-none text-[11px] font-medium transition-opacity duration-150" style={{ opacity: liveText ? 1 : 0, color: state === 'failed' ? 'var(--danger-text)' : 'var(--success-text)', ...(visibleLabel ? { position: 'absolute', width: 1, height: 1, overflow: 'hidden' } : {}) }}>{liveText}</span>
    </span>
  );
}

function toPythonLiteral(value: unknown, indent = 0): string {
  if (value === null || value === undefined) return 'None';
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'None';
  if (typeof value === 'string') return JSON.stringify(value);
  const pad = ' '.repeat(indent);
  const innerPad = ' '.repeat(indent + 4);
  if (Array.isArray(value)) {
    if (value.length === 0) return '[]';
    return `[\n${value.map((v) => `${innerPad}${toPythonLiteral(v, indent + 4)}`).join(',\n')}\n${pad}]`;
  }
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 0) return '{}';
    return `{\n${entries.map(([k, v]) => `${innerPad}${JSON.stringify(k)}: ${toPythonLiteral(v, indent + 4)}`).join(',\n')}\n${pad}}`;
  }
  return JSON.stringify(String(value));
}

function buildSnippet(tab: SnippetTab, wf: WorkflowDTO, origin: string, key: string, inputs: Record<string, unknown>, hasAsset: boolean): string {
  const runUrl = `${origin}/v1/workflows/${wf.id}/run`, pollUrl = `${origin}/v1/workflows/runs/{run_id}`, upUrl = `${origin}/v1/workflows/assets/upload`, dlUrl = `${origin}/v1/workflows/assets/{asset_id}/content`;
  const body = { inputs, save_outputs_to_assets: true };
  if (tab === 'config_json') {
    return JSON.stringify({
      provider: 'colab-model-studio', workflow_id: wf.id, workflow_name: wf.name, base_url: origin, api_key: key,
      auth: { type: 'bearer', header: 'Authorization', value: `Bearer ${key}` },
      endpoints: { run: { method: 'POST', url: runUrl }, poll_run: { method: 'GET', url_template: pollUrl }, download_output: { method: 'GET', url_template: dlUrl }, schema: { method: 'GET', url: `${origin}/v1/workflows/${wf.id}` }, ...(hasAsset ? { upload_asset: { method: 'POST', url: upUrl, content_type: 'multipart/form-data', field: 'file' } } : {}) },
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, request_body_template: body,
      inputs_schema: wf.spec.inputs.map((f) => ({ key: f.key, label: f.label, type: typeDisplay(f), required: f.required, default: f.default ?? null })),
      response_contract: { submit_http_status: 202, run_id_field: 'id', poll_url_field: 'poll_url', terminal_statuses: ['succeeded', 'failed', 'canceled'], output_asset_url_field: 'output_assets[0].content_url' },
    }, null, 2);
  }
  if (tab === 'env') return [`CMS_API_BASE_URL=${origin}`, `CMS_API_KEY=${key}`, `CMS_WORKFLOW_ID=${wf.id}`, `CMS_WORKFLOW_RUN_URL=${runUrl}`, `CMS_WORKFLOW_POLL_URL_TEMPLATE=${pollUrl}`, `CMS_WORKFLOW_ASSET_DOWNLOAD_TEMPLATE=${dlUrl}`, ...(hasAsset ? [`CMS_WORKFLOW_ASSET_UPLOAD_URL=${upUrl}`] : [])].join('\n');
  if (tab === 'curl') return `${hasAsset ? `# 0. 上传参考素材:\ncurl -sS -X POST "${upUrl}" -H "Authorization: Bearer ${key}" -F "file=@./reference.png"\n\n` : ''}# 1. 提交执行 (HTTP 202):\ncurl -sS -X POST "${runUrl}" -H "Authorization: Bearer ${key}" -H "Content-Type: application/json" -d '${JSON.stringify(body)}'\n\n# 2. 轮询结果:\ncurl -sS "${origin}/v1/workflows/runs/<RUN_ID>" -H "Authorization: Bearer ${key}"\n\n# 3. 下载产物:\ncurl -sS -o output.png "${origin}/v1/workflows/assets/<ASSET_ID>/content" -H "Authorization: Bearer ${key}"`;
  if (tab === 'python') return `import time, httpx\nBASE_URL, API_KEY = "${origin}", "${key}"\nHEADERS = {"Authorization": f"Bearer {API_KEY}"}\n${hasAsset ? `# up = httpx.post("${upUrl}", headers=HEADERS, files={"file": ("ref.png", open("reference.png", "rb"), "image/png")})\n` : ''}payload = {"inputs": ${toPythonLiteral(inputs, 0)}, "save_outputs_to_assets": True}\nwith httpx.Client(timeout=60) as client:\n    run = client.post(f"{BASE_URL}/v1/workflows/${wf.id}/run", headers=HEADERS, json=payload).raise_for_status().json()\n    while run["status"] in ("queued", "running"):\n        time.sleep(2); run = client.get(f"{BASE_URL}{run['poll_url']}", headers=HEADERS).raise_for_status().json()\n    assert run["status"] == "succeeded", run.get("error_message")\n    open(run["output_assets"][0]["filename"], "wb").write(client.get(f"{BASE_URL}{run['output_assets'][0]['content_url']}", headers=HEADERS).raise_for_status().content)`;
  return `const BASE_URL = "${origin}", API_KEY = "${key}";\nasync function runWorkflow() {\n  const res = await fetch(\`\${BASE_URL}/v1/workflows/${wf.id}/run\`, {\n    method: "POST", headers: { Authorization: \`Bearer \${API_KEY}\`, "Content-Type": "application/json" },\n    body: JSON.stringify({ inputs: ${JSON.stringify(inputs, null, 2)}, save_outputs_to_assets: true }),\n  });\n  let run = await res.json();\n  while (run.status === "queued" || run.status === "running") {\n    await new Promise((r) => setTimeout(r, 2000));\n    run = await (await fetch(\`\${BASE_URL}\${run.poll_url}\`, { headers: { Authorization: \`Bearer \${API_KEY}\` } })).json();\n  }\n  return run.output_assets;\n}`;
}

export function WorkflowApiPublishPanel({ workflow, inputValues, canManageSettings, canManageKeys, publishing, onTogglePublish }: WorkflowApiPublishPanelProps) {
  const [snippetTab, setSnippetTab] = useState<SnippetTab>('config_json');
  const [apiKeys, setApiKeys] = useState<ApiKeyDTO[]>([]);
  const [loadingKeys, setLoadingKeys] = useState(false);
  const [creatingKey, setCreatingKey] = useState(false);
  const [mintTtlHours, setMintTtlHours] = useState('');
  const [mintScopeMode, setMintScopeMode] = useState<'workflow_only' | 'global'>('workflow_only');
  const [keyError, setKeyError] = useState<string | null>(null);
  const [mintedKey, setMintedKey] = useState<{ name: string; plaintext: string; expiresAt: string | null; scopeLabel: string } | null>(null);
  const [manualKey, setManualKey] = useState('');
  const [showKeyText, setShowKeyText] = useState(false);

  const loadKeys = useCallback(async () => {
    if (!canManageKeys) return;
    setLoadingKeys(true);
    try { setApiKeys((await adminClient.listKeys()).filter((k) => k.is_active)); } catch { /* non-fatal */ } finally { setLoadingKeys(false); }
  }, [canManageKeys]);
  useEffect(() => { void loadKeys(); }, [loadKeys]);

  const handleMintKey = async () => {
    if (!canManageKeys || creatingKey) return;
    setCreatingKey(true); setKeyError(null);
    const parsedTtl = mintTtlHours ? Number(mintTtlHours) : null;
    const isScopedWf = mintScopeMode === 'workflow_only';
    try {
      const created = await adminClient.createKey({
        name: `${isScopedWf ? 'wf-only' : 'api'}-${workflow.id.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 24) || 'workflow'}`,
        rpm_limit: 60,
        expires_in_hours: parsedTtl && Number.isFinite(parsedTtl) ? parsedTtl : null,
        allowed_runtime_ids: null,
        allowed_models: isScopedWf ? [] : null,
        allowed_workflows: isScopedWf ? [workflow.id] : null,
      });
      setMintedKey({
        name: created.key.name,
        plaintext: created.plaintext_key,
        expiresAt: created.key.expires_at,
        scopeLabel: formatScopeOneLiner(created.key),
      });
      setManualKey(created.plaintext_key); setShowKeyText(true);
      setApiKeys((p) => [created.key, ...p]);
    } catch (err) { setKeyError(err instanceof AdminApiError ? err.message : '生成 API Key 失败，请检查权限'); } finally { setCreatingKey(false); }
  };

  const eligibleKeys = useMemo(
    () => apiKeys.filter((k) => k.allowed_workflows === null || k.allowed_workflows.includes(workflow.id)),
    [apiKeys, workflow.id],
  );

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:39180';
  const hasAsset = useMemo(() => workflow.spec.inputs.some((f) => f.type.startsWith('asset_')), [workflow.spec.inputs]);
  const effectiveKey = manualKey.trim() || mintedKey?.plaintext || 'sk-colab-YOUR_API_KEY';

  const sampleInputs = useMemo(() => {
    const map: Record<string, unknown> = {};
    for (const f of workflow.spec.inputs) {
      const cur = inputValues[f.key];
      if (f.type === 'number') map[f.key] = cur !== undefined && cur !== '' && Number.isFinite(Number(cur)) ? Number(cur) : typeof f.default === 'number' ? f.default : 42;
      else if (f.type === 'boolean') map[f.key] = Boolean(cur !== undefined ? cur : f.default);
      else if (f.type.startsWith('asset_')) map[f.key] = String(cur || '<通过上传接口获取的 asset_id>');
      else map[f.key] = String(cur || f.default || f.placeholder || 'example');
    }
    return map;
  }, [inputValues, workflow.spec.inputs]);

  const activeSnippet = useMemo(() => buildSnippet(snippetTab, workflow, origin, effectiveKey, sampleInputs, hasAsset), [effectiveKey, hasAsset, origin, sampleInputs, snippetTab, workflow]);
  const endpoints = [
    { label: 'API Base URL', method: 'BASE', val: origin },
    { label: '触发执行端点', method: 'POST', val: `${origin}/v1/workflows/${workflow.id}/run` },
    { label: '轮询状态与产物', method: 'GET', val: `${origin}/v1/workflows/runs/{run_id}` },
    { label: '下载产物文件', method: 'GET', val: `${origin}/v1/workflows/assets/{asset_id}/content` },
    ...(hasAsset ? [{ label: '上传参考素材', method: 'POST', val: `${origin}/v1/workflows/assets/upload` }] : []),
    { label: 'Workflow ID', method: 'ID', val: workflow.id },
  ];

  return (
    <section aria-labelledby="wf-publish-heading" className="cms-card min-w-0 space-y-4 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Globe size={16} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
          <h2 id="wf-publish-heading" className="m-0 text-sm font-semibold sm:text-base" style={{ color: 'var(--text-primary)' }}>工作流转化为生产 API &amp; 配置方接入指南</h2>
          <span className={`cms-badge ${workflow.is_published ? 'cms-badge-success' : 'cms-badge-neutral'}`}>{workflow.is_published ? '已发布 · 外部可调用' : '未发布 · 仅工作台可用'}</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => downloadWorkflowAsJson(workflow)}><Download size={13} strokeWidth={1.75} aria-hidden="true" /><span>导出工作流 JSON</span></button>
          <button type="button" className={`cms-btn cms-btn-sm ${workflow.is_published ? 'cms-btn-secondary' : 'cms-btn-primary'}`} disabled={!canManageSettings || publishing} onClick={() => void onTogglePublish()}>
            {publishing ? <Loader2 size={13} strokeWidth={2} className="animate-spin" aria-hidden="true" /> : <Globe size={13} strokeWidth={1.75} aria-hidden="true" />}<span>{workflow.is_published ? '下线对外 API' : '一键发布为 API'}</span>
          </button>
        </div>
      </div>

      {!workflow.is_published && (
        <div className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
          <AlertTriangle size={14} strokeWidth={1.75} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>当前工作流尚未发布对外 API，外部调用 <code>/v1/workflows/{workflow.id}/run</code> 将返回 404。请先点击右上角「一键发布为 API」启用接口。</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="cms-card-inset space-y-2 p-3.5 text-xs">
          <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}><Code2 size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" /><span>API URL 与端点配置</span></div>
          {endpoints.map((r) => (
            <div key={r.label} className="flex items-center justify-between gap-2 rounded-md border px-2.5 py-1.5" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5"><span className="cms-badge cms-badge-neutral font-mono-data text-[10px]">{r.method}</span><span className="font-medium" style={{ color: 'var(--text-secondary)' }}>{r.label}</span></div>
                <code className="font-mono-data mt-0.5 block truncate text-[11px]" style={{ color: 'var(--text-primary)' }} title={r.val}>{r.val}</code>
              </div>
              <CopyFieldButton value={r.val} label={`复制 ${r.label}`} />
            </div>
          ))}
        </div>

        <div className="cms-card-inset flex flex-col justify-between space-y-3 p-3.5 text-xs">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}><KeyRound size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" /><span>推理 API Key（支持工作流专属隔离）</span></div>
              {canManageKeys && (
                <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                  <select aria-label="新建密钥权限范围" className="cms-select shrink-0 text-xs" style={{ width: 'auto', minBlockSize: 32, paddingBlock: 4 }} value={mintScopeMode} onChange={(e) => setMintScopeMode(e.target.value as 'workflow_only' | 'global')}>
                    <option value="workflow_only">仅限当前工作流（禁裸调模型）</option>
                    <option value="global">全局通用密钥</option>
                  </select>
                  <select aria-label="新建密钥有效期" className="cms-select shrink-0 text-xs" style={{ width: 'auto', minBlockSize: 32, paddingBlock: 4 }} value={mintTtlHours} onChange={(e) => setMintTtlHours(e.target.value)}>
                    {QUICK_TTL_OPTIONS.map((o) => <option key={o.value || 'never'} value={o.value}>{o.label}</option>)}
                  </select>
                  <button type="button" className="cms-btn cms-btn-primary cms-btn-sm shrink-0" disabled={creatingKey} onClick={() => void handleMintKey()}>
                    {creatingKey ? <Loader2 size={13} strokeWidth={2} className="animate-spin" aria-hidden="true" /> : <Plus size={13} strokeWidth={2} aria-hidden="true" />}<span>{creatingKey ? '生成中…' : mintScopeMode === 'workflow_only' ? '签发专属密钥' : '新建全局密钥'}</span>
                  </button>
                </div>
              )}
            </div>
            <p className="m-0 text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
              {eligibleKeys.length > 0
                ? `已有 ${eligibleKeys.length} 个活跃密钥有权调用本工作流；如需给同事单独发隔离密钥，可选择「仅限当前工作流」签发，并随时在「API 网关与密钥」页调整权限。`
                : '推荐选择「仅限当前工作流」为同事签发隔离密钥（禁止直接调裸模型 API），后续可在「API 网关与密钥」页动态增减工作流/模型权限。'}
            </p>
            {keyError && <div role="alert" className="rounded-md px-2.5 py-1.5" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>{keyError}</div>}
            {mintedKey && (
              <div className="space-y-1.5 rounded-lg p-2.5" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>
                <div className="flex items-center justify-between gap-2"><span className="font-semibold">新密钥已生成（{mintedKey.name} · {mintedKey.scopeLabel} · {formatShortExpiry(mintedKey.expiresAt)}）— 仅本次显示明文：</span><CopyFieldButton value={mintedKey.plaintext} label="复制新生成的 API Key" visibleLabel="复制 Key" /></div>
                <code className="font-mono-data block break-all rounded px-2 py-1 text-[11px]" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--text-primary)' }}>{mintedKey.plaintext}</code>
              </div>
            )}
            <div className="space-y-1">
              <label htmlFor="wf-api-manual-key" className="block font-medium" style={{ color: 'var(--text-secondary)' }}>填入已有 API Key（仅本地填充下方配置示例）</label>
              <div className="flex items-center gap-1.5">
                <input id="wf-api-manual-key" type={showKeyText ? 'text' : 'password'} className="cms-input font-mono-data text-xs" style={{ minBlockSize: 36 }} autoComplete="off" spellCheck={false} placeholder="sk-colab-..." value={manualKey} onChange={(e) => setManualKey(e.target.value)} />
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0" aria-label={showKeyText ? '隐藏密钥明文' : '显示密钥明文'} onClick={() => setShowKeyText((v) => !v)}>{showKeyText ? <EyeOff size={14} strokeWidth={1.75} aria-hidden="true" /> : <Eye size={14} strokeWidth={1.75} aria-hidden="true" />}</button>
              </div>
            </div>
          </div>
          <div className="space-y-1.5 rounded-md border p-2.5" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}>
            <div className="flex items-center justify-between gap-2"><span className="font-medium" style={{ color: 'var(--text-secondary)' }}>有权调用本工作流的活跃密钥（SHA-256 脱敏存储）</span>{loadingKeys && <Loader2 size={12} strokeWidth={2} className="animate-spin" aria-hidden="true" />}</div>
            {eligibleKeys.length === 0 ? <p className="m-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>{canManageKeys ? '暂无覆盖本工作流的活跃密钥，点击上方「签发专属密钥」即可创建。' : '请联系管理员在「外放与密钥」页签发 API Key。'}</p>
              : <ul className="m-0 flex list-none flex-wrap gap-1.5 p-0">{eligibleKeys.slice(0, 6).map((k) => <li key={k.id} className="cms-badge cms-badge-neutral font-mono-data text-[11px]">{k.name}: {k.key_prefix}… · {formatScopeOneLiner(k)} · {formatShortExpiry(k.expires_at)}</li>)}</ul>}
          </div>
        </div>
      </div>

      <div className="cms-card-inset space-y-2.5 p-3.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>配置方需要填写的参数清单（Headers + Body Inputs）</span>
          <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>鉴权：Header <code>Authorization: Bearer &lt;API_KEY&gt;</code> · 响应：HTTP 202 异步轮询</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead><tr className="border-b" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}><th className="py-1.5 pr-3 font-medium">字段路径</th><th className="py-1.5 pr-3 font-medium">说明</th><th className="py-1.5 pr-3 font-medium">类型</th><th className="py-1.5 pr-3 font-medium">必填</th><th className="py-1.5 font-medium">默认 / 示例值</th></tr></thead>
            <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
              {[
                ['Header: Authorization', 'Bearer 鉴权密钥', 'string', true, `Bearer ${effectiveKey.length > 22 ? `${effectiveKey.slice(0, 18)}…` : effectiveKey}`],
                ['Header: Content-Type', '请求体格式', 'string', true, 'application/json'],
                ...workflow.spec.inputs.map((f) => [`inputs.${f.key}`, f.label, typeDisplay(f), f.required, String(sampleInputs[f.key] ?? '—')] as const),
                ['save_outputs_to_assets', '自动归档产物到资产库', 'boolean', false, 'true'],
              ].map(([path, desc, type, req, ex]) => (
                <tr key={String(path)}>
                  <td className="font-mono-data py-1.5 pr-3" style={{ color: String(path).startsWith('inputs.') ? 'var(--accent-soft-text)' : 'var(--text-primary)' }}>{path}</td>
                  <td className="py-1.5 pr-3" style={{ color: 'var(--text-secondary)' }}>{desc}</td><td className="font-mono-data py-1.5 pr-3">{type}</td>
                  <td className="py-1.5 pr-3"><span className={`cms-badge ${req ? 'cms-badge-danger' : 'cms-badge-neutral'}`}>{req ? '必填' : '可选'}</span></td>
                  <td className="font-mono-data max-w-[240px] truncate py-1.5" style={{ color: 'var(--text-muted)' }} title={String(ex)}>{ex}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Terminal size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <div role="tablist" aria-label="接入配置格式" className="cms-segmented">
              {SNIPPET_TABS.map((t) => <button key={t.id} type="button" role="tab" aria-selected={snippetTab === t.id} className="cms-segmented-btn" onClick={() => setSnippetTab(t.id)}>{t.label}</button>)}
            </div>
          </div>
          <CopyFieldButton value={activeSnippet} label="复制当前接入配置" visibleLabel="复制当前配置" />
        </div>
        <pre tabIndex={0} className="cms-terminal cms-scroll m-0 max-h-[340px] max-w-full overflow-auto rounded-lg p-3.5 text-xs leading-relaxed"><code>{activeSnippet}</code></pre>
      </div>
    </section>
  );
}
