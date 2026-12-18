import { useMemo, useState, type FormEvent } from 'react';
import {
  AlertCircle, Check, Copy, Cpu, FileSpreadsheet, Layers, Plus, Search, ShieldAlert,
  Sparkles, Trash2, Upload, Workflow,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { ComfyConfigDialog } from '../../components/ComfyConfigDialog';
import type { LauncherPreset } from '../../components/GpuLauncherDialog';
import { HfModelSearchCombobox } from '../../components/HfModelSearchCombobox';
import { TrackerSyncSection } from '../../components/TrackerSyncSection';
import { isLlamaServerModel } from '../fleet/poolUtils';
import type { CatalogResponseDTO, JobKind, ModelSpecDTO } from '../../types/api';

const SAMPLE_CATALOG_MODEL_JSON = JSON.stringify(
  [
    {
      id: 'qwen3-14b-instruct-gguf',
      display_name: 'Qwen3 14B Instruct (GGUF Q4_K_M)',
      kind: 'chat',
      engine: 'llm',
      precision: 'Q4_K_M GGUF',
      vram_gb: 11.5,
      cold_start_eta_sec: 70,
      compatible_gpus: ['T4', 'L4', 'A100', 'G4', 'H100'],
      license_name: 'Apache 2.0',
      license_tier: 'permissive',
      license_warning: null,
      description: 'Custom GGUF chat model with tool-calling support.',
      default_params: { temperature: 0.7, max_tokens: 1024 },
      hf_repo: 'Qwen/Qwen3-14B-GGUF',
      tags: ['qwen3', 'gguf', 'llm', 'chat'],
    },
  ],
  null,
  2,
);

function extractModelsFromJsonInput(raw: string): ModelSpecDTO[] {
  const m = /```(?:json)?\s*([\s\S]*?)```/i.exec(raw.trim());
  const parsed: unknown = JSON.parse(m ? m[1].trim() : raw.trim());
  if (Array.isArray(parsed)) return parsed as ModelSpecDTO[];
  if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { models?: unknown }).models)) {
    return (parsed as { models: ModelSpecDTO[] }).models;
  }
  throw new Error('JSON 必须是模型数组 [...] 或包含 models 数组字段的对象。');
}

export interface ModelsHubProps {
  catalog: CatalogResponseDTO | null;
  pendingTrackerCount: number;
  canManageSettings: boolean;
  canLaunch: boolean;
  onCatalogUpdated: (next: CatalogResponseDTO) => void;
  onLaunchModel: (preset: LauncherPreset) => void;
}

type ModelsTab = 'tracker' | 'catalog' | 'import';
type CatalogKindFilter = 'all' | JobKind;

export function ModelsHub({
  catalog, pendingTrackerCount, canManageSettings, canLaunch, onCatalogUpdated, onLaunchModel,
}: ModelsHubProps) {
  const [activeTab, setActiveTab] = useState<ModelsTab>(() => (pendingTrackerCount > 0 ? 'tracker' : 'catalog'));
  const [kindFilter, setKindFilter] = useState<CatalogKindFilter>('all');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'builtin' | 'custom'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [comfyConfigModel, setComfyConfigModel] = useState<ModelSpecDTO | null>(null);

  const [catalogJson, setCatalogJson] = useState('');
  const [importing, setImporting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const models = useMemo(() => catalog?.models ?? [], [catalog]);

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return models.filter((m) => {
      if (kindFilter !== 'all' && m.kind !== kindFilter) return false;
      if (sourceFilter === 'custom' && m.source !== 'custom') return false;
      if (sourceFilter === 'builtin' && m.source === 'custom') return false;
      if (q) {
        const hay = `${m.id} ${m.display_name} ${m.engine} ${m.precision} ${m.hf_repo ?? ''} ${m.description}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [models, kindFilter, sourceFilter, searchQuery]);

  const customCount = useMemo(() => models.filter((m) => m.source === 'custom').length, [models]);

  const handleDeleteCustom = async (modelId: string) => {
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const next = await adminClient.deleteCustomModel(modelId);
      onCatalogUpdated(next);
      setStatusMsg(`已移除自定义模型 ${modelId}。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '移除自定义模型失败');
    }
  };

  const handleBulkImport = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (importing || !catalogJson.trim()) return;
    setImporting(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await adminClient.importCatalogModels(extractModelsFromJsonInput(catalogJson));
      onCatalogUpdated(res.catalog);
      setCatalogJson('');
      setStatusMsg(`成功导入 / 更新 ${res.imported_count} 个模型（当前目录共 ${res.catalog.models.length} 个）。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : err instanceof Error ? err.message : '批量导入失败');
    } finally {
      setImporting(false);
    }
  };

  const copySampleJson = () => {
    void navigator.clipboard?.writeText(SAMPLE_CATALOG_MODEL_JSON).then(() => {
      setCopiedPrompt(true);
      window.setTimeout(() => setCopiedPrompt(false), 2000);
    }).catch(() => {});
  };

  return (
    <div className="min-w-0 space-y-5" data-testid="models-hub-v2">
      {/* Top Tab Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div role="tablist" aria-label="模型管理分区" className="cms-segmented flex max-w-full flex-nowrap overflow-x-auto">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'catalog'}
            data-testid="models-tab-catalog"
            className="cms-segmented-btn"
            onClick={() => setActiveTab('catalog')}
          >
            <Layers size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>模型目录 ({models.length})</span>
          </button>
          {canManageSettings && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'import'}
              data-testid="models-tab-import"
              className="cms-segmented-btn"
              onClick={() => setActiveTab('import')}
            >
              <Upload size={15} strokeWidth={1.75} aria-hidden="true" />
              <span>HF 检索与批量导入</span>
            </button>
          )}
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'tracker'}
            data-testid="models-tab-tracker"
            className="cms-segmented-btn"
            onClick={() => setActiveTab('tracker')}
          >
            <FileSpreadsheet size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>外部订阅源 (可选)</span>
            {pendingTrackerCount > 0 && (
              <span className="cms-badge cms-badge-info font-mono-data text-[11px]">{pendingTrackerCount}</span>
            )}
          </button>
        </div>

        <div className="flex items-center gap-2 font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
          <span>内置 {models.length - customCount}</span>
          <span>·</span>
          <span>自定义 {customCount}</span>
        </div>
      </div>

      {statusMsg && (
        <div role="status" className="flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-medium" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>
          <Check size={14} aria-hidden="true" /><span>{statusMsg}</span>
        </div>
      )}
      {errorMsg && (
        <div role="alert" className="flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-medium" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
          <AlertCircle size={14} aria-hidden="true" /><span>{errorMsg}</span>
        </div>
      )}

      {/* Tab 1: Daily Tracker Triage */}
      {activeTab === 'tracker' && (
        <TrackerSyncSection onCatalogUpdated={onCatalogUpdated} />
      )}

      {/* Tab 2: Catalog Browser with 1-Click Launch */}
      {activeTab === 'catalog' && (
        <section className="space-y-4" data-testid="models-catalog-browser">
          <search className="cms-card flex flex-col gap-3 p-3.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex flex-wrap items-center gap-2">
              <div role="group" aria-label="按模型类型筛选" className="cms-segmented">
                {([
                  ['all', '全部'],
                  ['chat', 'LLM 对话'],
                  ['image', '图像'],
                  ['video', '视频'],
                  ['audio', '语音 TTS'],
                ] as const).map(([id, lbl]) => (
                  <button
                    key={id}
                    type="button"
                    aria-pressed={kindFilter === id}
                    onClick={() => setKindFilter(id)}
                    className="cms-segmented-btn"
                    style={{ minBlockSize: 32, padding: '4px 10px', fontSize: '0.78rem' }}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <select
                aria-label="按来源筛选模型"
                className="cms-select text-xs"
                style={{ inlineSize: 'auto', minBlockSize: 34 }}
                value={sourceFilter}
                onChange={(e) => setSourceFilter(e.target.value as 'all' | 'builtin' | 'custom')}
              >
                <option value="all">全部来源</option>
                <option value="builtin">内置模型</option>
                <option value="custom">已导入自定义</option>
              </select>
            </div>

            <div className="relative min-w-0 sm:w-64">
              <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="搜索名称、ID、引擎或仓库…"
                aria-label="搜索目录模型"
                data-testid="catalog-search-input"
                className="cms-input text-xs"
                style={{ paddingInlineStart: '2rem', minBlockSize: 36 }}
              />
            </div>
          </search>

          {filteredModels.length === 0 ? (
            <div className="cms-tray">
              <div className="cms-tray-inner py-10 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
                当前筛选条件下暂无匹配模型。
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {filteredModels.map((m) => {
                const llamaSrv = isLlamaServerModel(m);
                const tierCls = m.license_tier === 'restricted'
                  ? 'cms-badge-danger'
                  : m.license_tier === 'non_commercial'
                    ? 'cms-badge-warning'
                    : 'cms-badge-success';
                const defaultGpu = m.compatible_gpus.includes('L4') && m.kind === 'chat'
                  ? 'L4'
                  : (m.compatible_gpus[0] ?? 'L4');
                return (
                  <article key={m.id} className="cms-tray flex min-w-0 flex-col" data-testid={`catalog-model-card-${m.id}`}>
                    <div className="cms-tray-inner flex flex-1 flex-col justify-between gap-3">
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="cms-badge cms-badge-neutral">{m.kind}</span>
                            <span className="cms-badge cms-badge-neutral font-mono-data">{m.engine}</span>
                            {llamaSrv && <span className="cms-badge cms-badge-info font-mono-data">llama-server</span>}
                            {m.source === 'custom' && <span className="cms-badge cms-badge-info">自定义</span>}
                          </div>
                          <span className={`cms-badge ${tierCls}`}>
                            {m.license_tier === 'restricted' && <ShieldAlert size={11} aria-hidden="true" />}
                            <span>{m.license_name}</span>
                          </span>
                        </div>

                        <div className="flex items-baseline justify-between gap-2">
                          <h3 className="m-0 min-w-0 truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }} title={m.display_name}>
                            {m.display_name}
                          </h3>
                          <span className="cms-num shrink-0 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {m.vram_gb} GB
                          </span>
                        </div>

                        <div className="truncate font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                          {m.id}{m.hf_repo ? ` · ${m.hf_repo}` : ''}
                        </div>

                        {m.description && (
                          <p className="m-0 line-clamp-2 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                            {m.description}
                          </p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-[11px]" style={{ borderBlockStart: '1px dashed var(--border-subtle)' }}>
                        <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
                          {m.precision} · 兼容 {m.compatible_gpus.join('/')}
                        </span>
                        <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
                          冷启动 ~{m.cold_start_eta_sec}s
                        </span>
                      </div>
                    </div>

                    <div className="cms-tray-footer flex-wrap gap-1.5">
                      <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        {m.release_date ?? '目录已就绪'}
                      </span>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {canLaunch && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-primary cms-btn-sm"
                            data-testid={`catalog-launch-${m.id}`}
                            onClick={() => onLaunchModel({
                              gpuType: defaultGpu,
                              models: [m.id],
                              instanceMode: 'single',
                              keepAlivePolicy: m.kind === 'chat' ? 'manual_sticky' : 'idle_reap',
                              label: m.display_name,
                            })}
                          >
                            <Cpu size={12} aria-hidden="true" /><span>启动此模型</span>
                          </button>
                        )}
                        {canManageSettings && m.engine === 'comfyui' && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-secondary cms-btn-sm"
                            data-testid={`config-comfy-${m.id}`}
                            onClick={() => setComfyConfigModel(m)}
                          >
                            <Workflow size={12} aria-hidden="true" /><span>节点配置</span>
                          </button>
                        )}
                        {canManageSettings && m.source === 'custom' && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-danger-outline cms-btn-sm"
                            onClick={() => void handleDeleteCustom(m.id)}
                          >
                            <Trash2 size={12} aria-hidden="true" /><span>移除</span>
                          </button>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Tab 3: Hugging Face Search & JSON Bulk Import */}
      {activeTab === 'import' && canManageSettings && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <section className="cms-tray lg:col-span-5">
            <div className="cms-tray-header">
              <span className="inline-flex items-center gap-1.5"><Sparkles size={14} aria-hidden="true" /><span>Hugging Face 实时检索导入</span></span>
            </div>
            <div className="cms-tray-inner space-y-3">
              <p className="m-0 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                直接检索 Hugging Face 开源模型仓库并自动解析量化精度、显存需求与兼容卡型，一键加入全局目录。
              </p>
              <HfModelSearchCombobox
                canManageCatalog={canManageSettings}
                existingModelIds={models.map((m) => m.id)}
                submitLabel="加入全局目录"
                onModelImported={(nextCat, spec) => {
                  onCatalogUpdated(nextCat);
                  setStatusMsg(`已从 Hugging Face 导入 ${spec.display_name} (${spec.id})。`);
                }}
              />
            </div>
          </section>

          <section className="cms-tray lg:col-span-7">
            <div className="cms-tray-header">
              <span>批量 JSON 模型规格导入</span>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={copySampleJson}>
                {copiedPrompt ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
                <span>{copiedPrompt ? '已复制 JSON 模板' : '复制 JSON 示例模板'}</span>
              </button>
            </div>
            <div className="cms-tray-inner">
              <form onSubmit={(e) => void handleBulkImport(e)} className="space-y-3">
                <textarea
                  rows={8}
                  className="cms-textarea font-mono-data text-xs"
                  placeholder='粘贴模型规格 JSON 数组 [...] 或包含 ```json ... ``` 的 Markdown 代码块…'
                  value={catalogJson}
                  onChange={(e) => setCatalogJson(e.target.value)}
                />
                <div className="flex justify-end">
                  <button
                    type="submit"
                    className="cms-btn cms-btn-primary"
                    disabled={importing || !catalogJson.trim()}
                    data-testid="import-catalog-btn"
                  >
                    <Plus size={15} aria-hidden="true" />
                    <span>{importing ? '导入中…' : '导入 / 更新模型表单'}</span>
                  </button>
                </div>
              </form>
            </div>
          </section>
        </div>
      )}

      {comfyConfigModel && (
        <ComfyConfigDialog
          model={comfyConfigModel}
          onClose={() => setComfyConfigModel(null)}
          onSaved={(nextCat) => {
            onCatalogUpdated(nextCat);
            setStatusMsg(`已保存 ${comfyConfigModel.display_name} 的 ComfyUI 工作流与节点配置。`);
            setComfyConfigModel(null);
          }}
        />
      )}
    </div>
  );
}
