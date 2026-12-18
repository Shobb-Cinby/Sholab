import { useId, useMemo, useState } from 'react';
import { Cpu, Globe, Layers, Lock, Search, Workflow } from 'lucide-react';
import type { ApiKeyDTO, CatalogResponseDTO, RuntimeDTO, WorkflowDTO } from '../types/api';

export interface ApiKeyScopeValue {
  allowed_runtime_ids: string[] | null;
  allowed_models: string[] | null;
  allowed_workflows: string[] | null;
}

export type ScopeDimensionMode = 'all' | 'allowlist' | 'deny';

export const GLOBAL_API_KEY_SCOPE: ApiKeyScopeValue = {
  allowed_runtime_ids: null,
  allowed_models: null,
  allowed_workflows: null,
};

export function scopeFromApiKey(key: Pick<ApiKeyDTO, 'allowed_runtime_ids' | 'allowed_models' | 'allowed_workflows'>): ApiKeyScopeValue {
  return {
    allowed_runtime_ids: key.allowed_runtime_ids ? [...key.allowed_runtime_ids] : key.allowed_runtime_ids,
    allowed_models: key.allowed_models ? [...key.allowed_models] : key.allowed_models,
    allowed_workflows: key.allowed_workflows ? [...key.allowed_workflows] : key.allowed_workflows,
  };
}

export function isScopedValue(scope: ApiKeyScopeValue): boolean {
  return (
    scope.allowed_runtime_ids !== null
    || scope.allowed_models !== null
    || scope.allowed_workflows !== null
  );
}

export interface ScopeBadgeItem {
  key: string;
  label: string;
  badgeClass: string;
  title?: string;
}

export function summarizeApiKeyScope(
  key: Pick<ApiKeyDTO, 'allowed_runtime_ids' | 'allowed_models' | 'allowed_workflows' | 'is_scoped'>,
): ScopeBadgeItem[] {
  const scoped = key.is_scoped
    || key.allowed_runtime_ids !== null
    || key.allowed_models !== null
    || key.allowed_workflows !== null;
  if (!scoped) {
    return [{ key: 'global', label: '全局通用', badgeClass: 'cms-badge-neutral', title: '不限实例、模型与已发布工作流' }];
  }
  const items: ScopeBadgeItem[] = [];
  if (key.allowed_workflows !== null) {
    if (key.allowed_workflows.length === 0) {
      items.push({ key: 'wf-deny', label: '禁工作流', badgeClass: 'cms-badge-warning', title: '禁止访问 /v1/workflows/*' });
    } else {
      items.push({
        key: 'wf-allow',
        label: `工作流 ×${key.allowed_workflows.length}`,
        badgeClass: 'cms-badge-info',
        title: `允许工作流: ${key.allowed_workflows.join(', ')}`,
      });
    }
  }
  if (key.allowed_models !== null) {
    if (key.allowed_models.length === 0) {
      items.push({ key: 'model-deny', label: '禁裸调模型', badgeClass: 'cms-badge-warning', title: '禁止直接调用 /v1/chat、/v1/images、/v1/audio 等模型接口' });
    } else {
      items.push({
        key: 'model-allow',
        label: `模型 ×${key.allowed_models.length}`,
        badgeClass: 'cms-badge-info',
        title: `允许模型: ${key.allowed_models.join(', ')}`,
      });
    }
  }
  if (key.allowed_runtime_ids !== null) {
    if (key.allowed_runtime_ids.length === 0) {
      items.push({ key: 'rt-deny', label: '禁实例', badgeClass: 'cms-badge-danger', title: '不允许访问任何 GPU 实例' });
    } else {
      items.push({
        key: 'rt-allow',
        label: `实例 ×${key.allowed_runtime_ids.length}`,
        badgeClass: 'cms-badge-info',
        title: `允许实例: ${key.allowed_runtime_ids.join(', ')}`,
      });
    }
  }
  return items;
}

export function formatScopeOneLiner(
  key: Pick<ApiKeyDTO, 'allowed_runtime_ids' | 'allowed_models' | 'allowed_workflows' | 'is_scoped'>,
): string {
  return summarizeApiKeyScope(key).map((b) => b.label).join(' · ');
}

function getMode(ids: string[] | null, allowlistOpen: boolean): ScopeDimensionMode {
  if (ids === null) return 'all';
  if (ids.length === 0 && !allowlistOpen) return 'deny';
  return 'allowlist';
}

interface OptionEntry {
  id: string;
  label: string;
  meta?: string;
  badge?: string;
  badgeClass?: string;
  priority: number;
}

export interface ApiKeyScopeEditorProps {
  value: ApiKeyScopeValue;
  onChange: (next: ApiKeyScopeValue) => void;
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  workflows: WorkflowDTO[];
  disabled?: boolean;
  compact?: boolean;
}

export function ApiKeyScopeEditor({
  value,
  onChange,
  runtimes,
  catalog,
  workflows,
  disabled = false,
  compact = false,
}: ApiKeyScopeEditorProps) {
  const baseId = useId();
  const [allowlistDraft, setAllowlistDraft] = useState<{
    workflows: boolean;
    models: boolean;
    runtimes: boolean;
  }>({
    workflows: (value.allowed_workflows?.length ?? 0) > 0,
    models: (value.allowed_models?.length ?? 0) > 0,
    runtimes: (value.allowed_runtime_ids?.length ?? 0) > 0,
  });
  const [wfSearch, setWfSearch] = useState('');
  const [modelSearch, setModelSearch] = useState('');
  const [rtSearch, setRtSearch] = useState('');

  const readyModelIds = useMemo(() => {
    const set = new Set<string>();
    for (const rt of runtimes) {
      if (rt.status === 'ready') {
        for (const m of rt.models) set.add(m);
      }
    }
    return set;
  }, [runtimes]);

  const workflowOptions = useMemo<OptionEntry[]>(() => {
    const out: OptionEntry[] = [];
    const seen = new Set<string>();
    for (const wf of workflows) {
      seen.add(wf.id);
      out.push({
        id: wf.id,
        label: wf.name,
        meta: wf.id,
        badge: wf.is_published ? '已发布' : '未发布',
        badgeClass: wf.is_published ? 'cms-badge-success' : 'cms-badge-neutral',
        priority: wf.is_published ? 0 : 1,
      });
    }
    for (const id of value.allowed_workflows ?? []) {
      if (!seen.has(id)) {
        out.push({ id, label: id, meta: '已删除或隐藏工作流', badge: '历史 ID', badgeClass: 'cms-badge-warning', priority: 2 });
      }
    }
    return out.sort((a, b) => a.priority - b.priority || a.label.localeCompare(b.label, 'zh-CN'));
  }, [workflows, value.allowed_workflows]);

  const modelOptions = useMemo<OptionEntry[]>(() => {
    const out: OptionEntry[] = [];
    const seen = new Set<string>();
    for (const m of catalog?.models ?? []) {
      seen.add(m.id);
      const isReady = readyModelIds.has(m.id);
      out.push({
        id: m.id,
        label: m.display_name,
        meta: `${m.id} · ${m.kind}/${m.engine}`,
        badge: isReady ? '在线' : m.kind,
        badgeClass: isReady ? 'cms-badge-success' : 'cms-badge-neutral',
        priority: isReady ? 0 : 1,
      });
    }
    for (const id of readyModelIds) {
      if (!seen.has(id)) {
        seen.add(id);
        out.push({ id, label: id, meta: '运行中实例模型', badge: '在线', badgeClass: 'cms-badge-success', priority: 0 });
      }
    }
    for (const id of value.allowed_models ?? []) {
      if (!seen.has(id)) {
        out.push({ id, label: id, meta: '自定义或历史模型 ID', badge: '历史 ID', badgeClass: 'cms-badge-warning', priority: 2 });
      }
    }
    return out.sort((a, b) => a.priority - b.priority || a.label.localeCompare(b.label, 'zh-CN'));
  }, [catalog?.models, readyModelIds, value.allowed_models]);

  const runtimeOptions = useMemo<OptionEntry[]>(() => {
    const out: OptionEntry[] = [];
    const seen = new Set<string>();
    for (const rt of runtimes) {
      seen.add(rt.id);
      const active = rt.status === 'ready' || rt.status === 'provisioning' || rt.status === 'bootstrapping';
      const statusLabel = rt.status === 'ready' ? '在线' : active ? rt.status : '已停止';
      out.push({
        id: rt.id,
        label: rt.label?.trim() || `${rt.gpu_type} #${rt.id.slice(0, 8)}`,
        meta: `${rt.gpu_type} · ${rt.id}${rt.models.length > 0 ? ` · ${rt.models.join(', ')}` : ''}`,
        badge: statusLabel,
        badgeClass: rt.status === 'ready' ? 'cms-badge-success' : active ? 'cms-badge-info' : 'cms-badge-neutral',
        priority: rt.status === 'ready' ? 0 : active ? 1 : 2,
      });
    }
    for (const id of value.allowed_runtime_ids ?? []) {
      if (!seen.has(id)) {
        out.push({ id, label: id, meta: '已清理的历史实例 ID', badge: '历史 ID', badgeClass: 'cms-badge-warning', priority: 3 });
      }
    }
    return out.sort((a, b) => a.priority - b.priority);
  }, [runtimes, value.allowed_runtime_ids]);

  const wfMode = getMode(value.allowed_workflows, allowlistDraft.workflows);
  const modelMode = getMode(value.allowed_models, allowlistDraft.models);
  const rtMode = getMode(value.allowed_runtime_ids, allowlistDraft.runtimes);

  const setDimensionMode = (dim: 'workflows' | 'models' | 'runtimes', nextMode: ScopeDimensionMode) => {
    const field = dim === 'workflows' ? 'allowed_workflows' : dim === 'models' ? 'allowed_models' : 'allowed_runtime_ids';
    if (nextMode === 'all') {
      setAllowlistDraft((p) => ({ ...p, [dim]: false }));
      onChange({ ...value, [field]: null });
      return;
    }
    if (nextMode === 'deny') {
      setAllowlistDraft((p) => ({ ...p, [dim]: false }));
      onChange({ ...value, [field]: [] });
      return;
    }
    setAllowlistDraft((p) => ({ ...p, [dim]: true }));
    const cur = value[field];
    if (cur && cur.length > 0) return;
    // Pre-select sensible defaults on first switch to allowlist
    if (dim === 'workflows') {
      const pubIds = workflows.filter((w) => w.is_published).map((w) => w.id);
      onChange({ ...value, allowed_workflows: pubIds.length > 0 ? [pubIds[0]] : [] });
    } else if (dim === 'models') {
      const firstReady = Array.from(readyModelIds)[0];
      onChange({ ...value, allowed_models: firstReady ? [firstReady] : [] });
    } else {
      const firstRt = runtimes.find((r) => r.status === 'ready')?.id ?? runtimes[0]?.id;
      onChange({ ...value, allowed_runtime_ids: firstRt ? [firstRt] : [] });
    }
  };

  const toggleItem = (dim: 'workflows' | 'models' | 'runtimes', id: string) => {
    const field = dim === 'workflows' ? 'allowed_workflows' : dim === 'models' ? 'allowed_models' : 'allowed_runtime_ids';
    const cur = value[field] ?? [];
    const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
    setAllowlistDraft((p) => ({ ...p, [dim]: true }));
    onChange({ ...value, [field]: next });
  };

  const applyPreset = (preset: 'global' | 'workflow_only' | 'model_only' | 'runtime_locked') => {
    if (preset === 'global') {
      setAllowlistDraft({ workflows: false, models: false, runtimes: false });
      onChange({ ...GLOBAL_API_KEY_SCOPE });
      return;
    }
    if (preset === 'workflow_only') {
      const pubIds = workflows.filter((w) => w.is_published).map((w) => w.id);
      const chosen = value.allowed_workflows && value.allowed_workflows.length > 0
        ? value.allowed_workflows
        : pubIds;
      setAllowlistDraft({ workflows: true, models: false, runtimes: false });
      onChange({
        allowed_runtime_ids: null,
        allowed_models: [],
        allowed_workflows: chosen,
      });
      return;
    }
    if (preset === 'model_only') {
      const readyList = Array.from(readyModelIds);
      const chosen = value.allowed_models && value.allowed_models.length > 0
        ? value.allowed_models
        : readyList;
      setAllowlistDraft({ workflows: false, models: true, runtimes: false });
      onChange({
        allowed_runtime_ids: null,
        allowed_models: chosen,
        allowed_workflows: [],
      });
      return;
    }
    const activeIds = runtimes.filter((r) => r.status === 'ready').map((r) => r.id);
    const chosen = value.allowed_runtime_ids && value.allowed_runtime_ids.length > 0
      ? value.allowed_runtime_ids
      : activeIds.slice(0, 1);
    setAllowlistDraft({ workflows: false, models: false, runtimes: true });
    onChange({
      allowed_runtime_ids: chosen,
      allowed_models: null,
      allowed_workflows: null,
    });
  };

  const activePreset = !isScopedValue(value)
    ? 'global'
    : (wfMode === 'allowlist' && modelMode === 'deny' && rtMode === 'all')
      ? 'workflow_only'
      : (modelMode === 'allowlist' && wfMode === 'deny' && rtMode === 'all')
        ? 'model_only'
        : (rtMode === 'allowlist' && modelMode === 'all' && wfMode === 'all')
          ? 'runtime_locked'
          : 'custom';

  const renderDimension = (cfg: {
    dim: 'workflows' | 'models' | 'runtimes';
    title: string;
    hint: string;
    icon: typeof Workflow;
    mode: ScopeDimensionMode;
    selected: string[] | null;
    options: OptionEntry[];
    search: string;
    onSearchChange: (q: string) => void;
    emptyText: string;
    quickAllIds: string[];
    quickAllLabel: string;
  }) => {
    const Icon = cfg.icon;
    const selectedSet = new Set(cfg.selected ?? []);
    const q = cfg.search.trim().toLowerCase();
    const filtered = q
      ? cfg.options.filter((o) => o.label.toLowerCase().includes(q) || o.id.toLowerCase().includes(q) || (o.meta?.toLowerCase().includes(q) ?? false))
      : cfg.options;
    const statusText = cfg.mode === 'all'
      ? '不限'
      : cfg.mode === 'deny'
        ? '已禁用'
        : `已选 ${selectedSet.size} 项`;
    const statusClass = cfg.mode === 'all'
      ? 'cms-badge-neutral'
      : cfg.mode === 'deny'
        ? 'cms-badge-warning'
        : selectedSet.size > 0
          ? 'cms-badge-info'
          : 'cms-badge-danger';

    return (
      <fieldset
        className="m-0 flex min-w-0 flex-col gap-2.5 rounded-lg border p-3"
        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}
        disabled={disabled}
      >
        <legend className="sr-only">{cfg.title}</legend>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <Icon size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{cfg.title}</span>
            <span className={`cms-badge tabular-nums text-[11px] ${statusClass}`}>{statusText}</span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {([
              { id: 'all' as const, label: '不限制' },
              { id: 'allowlist' as const, label: '指定白名单' },
              { id: 'deny' as const, label: '禁止访问' },
            ]).map((opt) => {
              const radioId = `${baseId}-${cfg.dim}-${opt.id}`;
              const checked = cfg.mode === opt.id;
              return (
                <label
                  key={opt.id}
                  htmlFor={radioId}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors"
                  style={{
                    borderColor: checked ? 'var(--accent)' : 'var(--border-subtle)',
                    backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-elevated)',
                    color: checked ? 'var(--accent-soft-text)' : 'var(--text-secondary)',
                  }}
                >
                  <input
                    id={radioId}
                    type="radio"
                    name={`${baseId}-${cfg.dim}-mode`}
                    value={opt.id}
                    checked={checked}
                    onChange={() => setDimensionMode(cfg.dim, opt.id)}
                    className="h-3.5 w-3.5"
                  />
                  <span>{opt.label}</span>
                </label>
              );
            })}
          </div>
        </div>

        <p className="m-0 text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
          {cfg.hint}
        </p>

        {cfg.mode === 'allowlist' && (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              {cfg.options.length > 5 && (
                <div className="relative min-w-[160px] flex-1">
                  <Search size={13} strokeWidth={1.75} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
                  <input
                    type="search"
                    value={cfg.search}
                    onChange={(e) => cfg.onSearchChange(e.target.value)}
                    placeholder={`筛选${cfg.title}…`}
                    autoComplete="off"
                    spellCheck={false}
                    className="cms-input w-full text-xs"
                    style={{ minBlockSize: 32, paddingBlock: 4, paddingInlineStart: 32, paddingInlineEnd: 10 }}
                  />
                </div>
              )}
              <div className="ml-auto flex items-center gap-1.5">
                {cfg.quickAllIds.length > 0 && (
                  <button
                    type="button"
                    className="cms-btn cms-btn-secondary cms-btn-sm text-[11px]"
                    onClick={() => {
                      const field = cfg.dim === 'workflows' ? 'allowed_workflows' : cfg.dim === 'models' ? 'allowed_models' : 'allowed_runtime_ids';
                      onChange({ ...value, [field]: Array.from(new Set([...(cfg.selected ?? []), ...cfg.quickAllIds])) });
                    }}
                  >
                    {cfg.quickAllLabel}
                  </button>
                )}
                {selectedSet.size > 0 && (
                  <button
                    type="button"
                    className="cms-btn cms-btn-ghost cms-btn-sm text-[11px]"
                    onClick={() => {
                      const field = cfg.dim === 'workflows' ? 'allowed_workflows' : cfg.dim === 'models' ? 'allowed_models' : 'allowed_runtime_ids';
                      onChange({ ...value, [field]: [] });
                    }}
                  >
                    清空
                  </button>
                )}
              </div>
            </div>

            {filtered.length === 0 ? (
              <p className="m-0 rounded-md border px-2.5 py-2 text-xs" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}>
                {cfg.options.length === 0 ? cfg.emptyText : '没有匹配筛选项的条目。'}
              </p>
            ) : (
              <div
                className="grid max-h-44 grid-cols-1 gap-1.5 overflow-y-auto rounded-md border p-2 sm:grid-cols-2"
                style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-elevated)' }}
              >
                {filtered.map((opt) => {
                  const checked = selectedSet.has(opt.id);
                  const chkId = `${baseId}-${cfg.dim}-opt-${opt.id}`;
                  return (
                    <label
                      key={opt.id}
                      htmlFor={chkId}
                      className="flex cursor-pointer items-center justify-between gap-2 rounded-md border px-2.5 py-1.5 text-xs transition-colors"
                      style={{
                        borderColor: checked ? 'var(--accent)' : 'var(--border-subtle)',
                        backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-surface)',
                      }}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <input
                          id={chkId}
                          type="checkbox"
                          className="cms-checkbox shrink-0"
                          checked={checked}
                          onChange={() => toggleItem(cfg.dim, opt.id)}
                        />
                        <span className="min-w-0">
                          <span className="block truncate font-medium" style={{ color: 'var(--text-primary)' }} title={opt.label}>
                            {opt.label}
                          </span>
                          {opt.meta && (
                            <span className="font-mono-data block truncate text-[10px]" style={{ color: 'var(--text-muted)' }} title={opt.meta}>
                              {opt.meta}
                            </span>
                          )}
                        </span>
                      </span>
                      {opt.badge && (
                        <span className={`cms-badge shrink-0 text-[10px] ${opt.badgeClass ?? 'cms-badge-neutral'}`}>
                          {opt.badge}
                        </span>
                      )}
                    </label>
                  );
                })}
              </div>
            )}

            {selectedSet.size === 0 && (
              <p role="status" className="m-0 text-[11px]" style={{ color: 'var(--warning-text)' }}>
                未勾选任何项保存后等效于「禁止访问」，请至少勾选 1 项或直接切到「禁止访问」。
              </p>
            )}
          </div>
        )}
      </fieldset>
    );
  };

  return (
    <div className={compact ? 'space-y-2.5' : 'space-y-3'}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
          <Lock size={14} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
          <span>权限范围预设（可随时在列表中调整）</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {([
            { id: 'global' as const, label: '全局通用', icon: Globe },
            { id: 'workflow_only' as const, label: '仅指定工作流（分发同事推荐）', icon: Workflow },
            { id: 'model_only' as const, label: '仅指定模型', icon: Layers },
            { id: 'runtime_locked' as const, label: '锁定指定实例', icon: Cpu },
          ]).map((p) => {
            const PIcon = p.icon;
            const active = activePreset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                disabled={disabled}
                aria-pressed={active}
                className={`cms-btn cms-btn-sm text-xs ${active ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
                onClick={() => applyPreset(p.id)}
              >
                <PIcon size={13} strokeWidth={1.75} aria-hidden="true" />
                <span>{p.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="space-y-2.5">
        {renderDimension({
          dim: 'workflows',
          title: '工作流 API 权限（/v1/workflows/*）',
          hint: '控制此密钥可见与可运行的已发布工作流；授权工作流内部节点自动放行（即便下方禁止直接调模型），禁止访问时同步拦截素材上传。',
          icon: Workflow,
          mode: wfMode,
          selected: value.allowed_workflows,
          options: workflowOptions,
          search: wfSearch,
          onSearchChange: setWfSearch,
          emptyText: '暂无工作流。请先在「工作流工坊」创建并发布工作流。',
          quickAllIds: workflows.filter((w) => w.is_published).map((w) => w.id),
          quickAllLabel: '全选已发布',
        })}

        {renderDimension({
          dim: 'models',
          title: '直接模型 API 权限（/v1/chat、/v1/images、/v1/audio 等）',
          hint: '控制此密钥能否直接调用 LLM、TTS、生图/视频等 OpenAI 兼容模型接口；仅分发工作流给同事时建议设为「禁止访问」。',
          icon: Layers,
          mode: modelMode,
          selected: value.allowed_models,
          options: modelOptions,
          search: modelSearch,
          onSearchChange: setModelSearch,
          emptyText: '模型目录为空。',
          quickAllIds: Array.from(readyModelIds),
          quickAllLabel: '全选在线模型',
        })}

        {renderDimension({
          dim: 'runtimes',
          title: 'GPU 实例范围（/instances/{id}/v1/* 与自动路由池）',
          hint: '设为「不限制」时自动按模型/工作流调度到任意就绪实例（换卡重启不断流）；设为「指定白名单」时仅允许路由到勾选实例，越权返回 403。',
          icon: Cpu,
          mode: rtMode,
          selected: value.allowed_runtime_ids,
          options: runtimeOptions,
          search: rtSearch,
          onSearchChange: setRtSearch,
          emptyText: '暂无 GPU 实例记录。',
          quickAllIds: runtimes.filter((r) => r.status === 'ready').map((r) => r.id),
          quickAllLabel: '全选在线实例',
        })}
      </div>
    </div>
  );
}
