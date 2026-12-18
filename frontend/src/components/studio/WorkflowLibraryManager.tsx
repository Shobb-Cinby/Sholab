import { useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  Clock, CopyPlus, Download, Eye, EyeOff, FileJson, Globe, Layers,
  Pencil, Play, Plus, RefreshCw, Search, Sparkles, Trash2, Upload, Workflow,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import type { CatalogResponseDTO, WorkflowCategory, WorkflowDTO, WorkflowSpecDTO } from '../../types/api';
import { ConfirmDialog } from '../ConfirmDialog';
import { ActionMenu, type ActionMenuItem } from '../ui/ActionMenu';
import { ModalSheet } from '../ui/ModalSheet';
import {
  buildSpecFromComfyApiImport, downloadWorkflowAsJson, parseWorkflowJsonText,
  type ParsedWorkflowJsonResult,
} from './workflowJsonImport';

export type CategoryFilter = 'all' | WorkflowCategory;

export const WORKFLOW_CATEGORIES: ReadonlyArray<{ value: WorkflowCategory; label: string }> = [
  { value: 'image', label: '图像工作流' },
  { value: 'video', label: '视频工作流' },
  { value: 'audio', label: '语音配音' },
  { value: 'av_pipeline', label: '音画流水线' },
  { value: 'compare', label: '模型对比' },
  { value: 'comfy_api', label: 'ComfyUI API' },
  { value: 'general', label: '通用' },
];

export const CATEGORY_LABELS: Record<WorkflowCategory, string> = {
  compare: '模型对比', image: '图像工作流', video: '视频工作流', audio: '语音配音',
  av_pipeline: '音画流水线', comfy_api: 'ComfyUI API', general: '通用',
};

export function buildStarterSpec(defaultModelId: string): WorkflowSpecDTO {
  return {
    inputs: [{
      key: 'prompt', label: '提示词', type: 'text', required: true,
      default: 'architectural concrete pavilion at dusk, warm interior glow, shot on 35mm',
      placeholder: '输入画面描述…', options: [],
    }],
    nodes: [
      { id: 'input_prompt', type: 'input_text', label: '提示词输入', position: { x: 60, y: 120 }, params: { input_key: 'prompt' }, param_bindings: {} },
      { id: 'gen_image', type: 'generate_image', label: '图像生成', position: { x: 380, y: 120 }, model_id: defaultModelId, params: { prompt: '{{inputs.prompt}}', width: 1024, height: 1024 }, param_bindings: {} },
      { id: 'final_output', type: 'output', label: '最终输出', position: { x: 700, y: 120 }, params: {}, param_bindings: {} },
    ],
    edges: [
      { id: 'e-in-gen', source: 'input_prompt', source_handle: 'out', target: 'gen_image', target_handle: 'in' },
      { id: 'e-gen-out', source: 'gen_image', source_handle: 'out', target: 'final_output', target_handle: 'in' },
    ],
    tags: ['custom'],
  };
}

function fmtTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

export interface WorkflowLibraryManagerProps {
  workflows: WorkflowDTO[];
  loading: boolean;
  catalog: CatalogResponseDTO | null;
  isViewer: boolean;
  includeHidden: boolean;
  onIncludeHiddenChange: (next: boolean) => void;
  onRefresh: () => void | Promise<void>;
  onOpenWorkflow: (wf: WorkflowDTO, quickRun?: boolean) => void;
  onOpenPublish: (wf: WorkflowDTO) => void;
  onWorkflowsChanged: (updated?: WorkflowDTO) => void | Promise<void>;
}

export function WorkflowLibraryManager({
  workflows, loading, catalog, isViewer, includeHidden, onIncludeHiddenChange,
  onRefresh, onOpenWorkflow, onOpenPublish, onWorkflowsChanged,
}: WorkflowLibraryManagerProps) {
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState<CategoryFilter>('all');
  const [banner, setBanner] = useState<{ kind: 'error' | 'info'; text: string } | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [newCategory, setNewCategory] = useState<WorkflowCategory>('image');
  const [newDesc, setNewDesc] = useState('');
  const [creating, setCreating] = useState(false);

  const [importOpen, setImportOpen] = useState(false);
  const [importText, setImportText] = useState('');
  const [importName, setImportName] = useState('');
  const [importModelId, setImportModelId] = useState('');
  const [importing, setImporting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [editTarget, setEditTarget] = useState<WorkflowDTO | null>(null);
  const [editName, setEditName] = useState('');
  const [editCategory, setEditCategory] = useState<WorkflowCategory>('general');
  const [editDesc, setEditDesc] = useState('');
  const [savingMeta, setSavingMeta] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<WorkflowDTO | null>(null);
  const [deleting, setDeleting] = useState(false);

  const defaultImageModelId = useMemo(
    () => catalog?.models.find((m) => m.kind === 'image')?.id ?? catalog?.models[0]?.id ?? 'qwen-image-2512',
    [catalog],
  );
  const comfyModels = useMemo(() => (catalog?.models ?? []).filter((m) => m.engine === 'comfyui'), [catalog]);
  const parsedImport = useMemo<ParsedWorkflowJsonResult | null>(() => (importText.trim() ? parseWorkflowJsonText(importText) : null), [importText]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return workflows.filter((wf) => {
      if (category !== 'all' && wf.category !== category) return false;
      if (!q) return true;
      return wf.name.toLowerCase().includes(q) || wf.description.toLowerCase().includes(q) || wf.required_models.some((m) => m.toLowerCase().includes(q));
    });
  }, [workflows, search, category]);

  const customWorkflows = useMemo(() => filtered.filter((w) => !w.is_builtin), [filtered]);
  const builtinTemplates = useMemo(() => filtered.filter((w) => w.is_builtin), [filtered]);

  const reportError = (err: unknown, fallback: string) =>
    setBanner({ kind: 'error', text: err instanceof AdminApiError || err instanceof Error ? err.message : fallback });

  const handleCreateBlank = async (e: FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || creating) return;
    setCreating(true);
    setBanner(null);
    try {
      const created = await adminClient.createWorkflow({
        name: newName.trim(), category: newCategory, description: newDesc.trim(),
        spec: buildStarterSpec(defaultImageModelId),
      });
      setCreateOpen(false);
      setNewName('');
      setNewDesc('');
      await onWorkflowsChanged(created);
      onOpenWorkflow(created, false);
    } catch (err) {
      reportError(err, '创建工作流失败');
    } finally {
      setCreating(false);
    }
  };

  const handleImportFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportText(await file.text());
    if (!importName.trim()) setImportName(file.name.replace(/\.json$/i, ''));
    e.target.value = '';
  };

  const handleImportSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!parsedImport || importing || parsedImport.kind === 'invalid' || parsedImport.kind === 'comfy_ui_graph') return;
    setImporting(true);
    setBanner(null);
    try {
      const created = parsedImport.kind === 'studio_workflow'
        ? await adminClient.createWorkflow({
            name: importName.trim() || parsedImport.name || '导入工作流',
            category: parsedImport.category, description: parsedImport.description, spec: parsedImport.spec,
          })
        : await adminClient.createWorkflow({
            name: importName.trim() || parsedImport.name || 'ComfyUI 导入工作流',
            category: 'comfy_api', description: parsedImport.summary,
            spec: buildSpecFromComfyApiImport({
              name: importName.trim() || parsedImport.name || 'ComfyUI 导入工作流',
              modelId: importModelId || comfyModels[0]?.id || defaultImageModelId,
              comfyGraph: parsedImport.comfyGraph, bindingRows: parsedImport.bindings,
            }),
          });
      setImportOpen(false);
      setImportText('');
      setImportName('');
      await onWorkflowsChanged(created);
      onOpenWorkflow(created, false);
    } catch (err) {
      reportError(err, '导入工作流失败');
    } finally {
      setImporting(false);
    }
  };

  const handleClone = async (wf: WorkflowDTO, openAfter: boolean) => {
    setBusyId(wf.id);
    setBanner(null);
    try {
      const cloned = await adminClient.createWorkflow({ name: `${wf.name} (副本)`, clone_from_id: wf.id });
      await onWorkflowsChanged(cloned);
      if (openAfter) onOpenWorkflow(cloned, false);
      else setBanner({ kind: 'info', text: `已克隆副本「${cloned.name}」` });
    } catch (err) {
      reportError(err, '克隆工作流失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleToggleVisibility = async (wf: WorkflowDTO) => {
    setBusyId(wf.id);
    setBanner(null);
    try {
      const nextHidden = !wf.is_hidden;
      await adminClient.setWorkflowVisibility(wf.id, nextHidden);
      await onWorkflowsChanged();
      setBanner({ kind: 'info', text: nextHidden ? `已隐藏模板「${wf.name}」` : `已恢复显示模板「${wf.name}」` });
    } catch (err) {
      reportError(err, '切换模板显示状态失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleSaveMeta = async (e: FormEvent) => {
    e.preventDefault();
    if (!editTarget || !editName.trim() || savingMeta) return;
    setSavingMeta(true);
    setBanner(null);
    try {
      const updated = await adminClient.updateWorkflow(editTarget.id, {
        name: editName.trim(), category: editCategory, description: editDesc.trim(),
      });
      setEditTarget(null);
      await onWorkflowsChanged(updated);
      setBanner({ kind: 'info', text: `已更新「${updated.name}」信息` });
    } catch (err) {
      reportError(err, '更新工作流信息失败');
    } finally {
      setSavingMeta(false);
    }
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    setBanner(null);
    try {
      await adminClient.deleteWorkflow(deleteTarget.id);
      const removedName = deleteTarget.name;
      setDeleteTarget(null);
      await onWorkflowsChanged();
      setBanner({ kind: 'info', text: `已删除工作流「${removedName}」` });
    } catch (err) {
      reportError(err, '删除工作流失败');
    } finally {
      setDeleting(false);
    }
  };

  const buildCustomMenuItems = (wf: WorkflowDTO): ActionMenuItem[] => [
    ...(!isViewer ? [
      {
        id: 'edit-meta', label: '修改信息', icon: <Pencil size={14} strokeWidth={1.75} />, testId: `wf-edit-meta-${wf.id}`,
        onClick: () => { setEditTarget(wf); setEditName(wf.name); setEditCategory(wf.category); setEditDesc(wf.description); },
      },
      {
        id: 'clone', label: '克隆副本', icon: <CopyPlus size={14} strokeWidth={1.75} />, testId: `wf-clone-${wf.id}`,
        onClick: () => void handleClone(wf, false),
      },
    ] : []),
    { id: 'export', label: '导出 JSON', icon: <Download size={14} strokeWidth={1.75} />, testId: `wf-export-${wf.id}`, onClick: () => downloadWorkflowAsJson(wf) },
    { id: 'publish', label: 'API 发布设置', icon: <Globe size={14} strokeWidth={1.75} />, testId: `wf-publish-${wf.id}`, onClick: () => onOpenPublish(wf) },
    ...(!isViewer ? [{
      id: 'delete', label: '删除工作流', icon: <Trash2 size={14} strokeWidth={1.75} />, danger: true,
      testId: `wf-delete-${wf.id}`, onClick: () => setDeleteTarget(wf),
    }] : []),
  ];

  return (
    <div className="space-y-6" data-testid="workflow-library-view">
      {/* Toolbar */}
      <div className="cms-card space-y-3.5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="relative min-w-[220px] max-w-md flex-1">
            <Search size={15} strokeWidth={1.75} aria-hidden="true" className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} />
            <input
              type="search" value={search} onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索工作流名称、描述或模型…" aria-label="搜索工作流" data-testid="workflow-search-input"
              className="cms-input" style={{ paddingInlineStart: '2.2rem' }}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {!isViewer && (
              <>
                <button type="button" className="cms-btn cms-btn-primary" data-testid="workflow-create-blank-btn" onClick={() => setCreateOpen(true)}>
                  <Plus size={15} strokeWidth={2} aria-hidden="true" /><span>新建空白工作流</span>
                </button>
                <button type="button" className="cms-btn cms-btn-secondary" data-testid="workflow-import-json-btn" onClick={() => setImportOpen(true)}>
                  <FileJson size={15} strokeWidth={1.75} aria-hidden="true" /><span>导入 ComfyUI JSON</span>
                </button>
              </>
            )}
            <button type="button" className="cms-btn cms-btn-ghost" aria-label="刷新工作流列表" onClick={() => void onRefresh()} disabled={loading}>
              <RefreshCw size={15} strokeWidth={1.75} className={loading ? 'animate-spin' : ''} aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div role="tablist" aria-label="工作流分类筛选" className="cms-segmented">
            {([{ value: 'all' as const, label: '全部' }, ...WORKFLOW_CATEGORIES]).map((item) => (
              <button
                key={item.value} type="button" role="tab" aria-selected={category === item.value}
                tabIndex={category === item.value ? 0 : -1} className="cms-segmented-btn"
                onClick={() => setCategory(item.value)}
              >
                {item.label}
              </button>
            ))}
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
            <input type="checkbox" className="cms-checkbox" checked={includeHidden} data-testid="workflow-include-hidden-toggle" onChange={(e) => onIncludeHiddenChange(e.target.checked)} />
            <span>显示已隐藏模板</span>
          </label>
        </div>
      </div>

      {banner && (
        <div
          role={banner.kind === 'error' ? 'alert' : 'status'} className="rounded-lg border px-4 py-2.5 text-sm"
          style={banner.kind === 'error'
            ? { backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }
            : { backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', borderColor: 'var(--border-subtle)' }}
        >
          {banner.text}
        </div>
      )}

      {/* Section 1: My Workflows */}
      <section aria-labelledby="wf-my-heading" className="space-y-3">
        <h2 id="wf-my-heading" className="m-0 flex items-center gap-2 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
          <Workflow size={17} strokeWidth={1.8} aria-hidden="true" /><span>我的工作流</span>
          <span className="cms-badge cms-badge-neutral font-mono-data">{customWorkflows.length}</span>
        </h2>

        {customWorkflows.length === 0 ? (
          <div className="cms-card flex flex-col items-center justify-center gap-3 p-8 text-center">
            <Layers size={28} strokeWidth={1.5} style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
            <p className="m-0 text-sm" style={{ color: 'var(--text-secondary)' }}>
              {search || category !== 'all' ? '没有符合当前筛选条件的自定义工作流。' : '暂无自定义工作流。新建空白流程、导入 ComfyUI API JSON，或从下方官方模板一键派生。'}
            </p>
            {!isViewer && (
              <button type="button" className="cms-btn cms-btn-primary" onClick={() => setCreateOpen(true)}>
                <Plus size={15} strokeWidth={2} aria-hidden="true" /><span>新建空白工作流</span>
              </button>
            )}
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {customWorkflows.map((wf) => (
              <article key={wf.id} data-testid={`workflow-card-${wf.id}`} className="cms-card flex flex-col justify-between gap-4 p-4">
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="m-0 truncate text-base font-semibold" style={{ color: 'var(--text-primary)' }}>{wf.name}</h3>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5">
                        <span className="cms-badge cms-badge-neutral">{CATEGORY_LABELS[wf.category]}</span>
                        <span className="cms-badge cms-badge-info font-mono-data">v{wf.version}</span>
                        {wf.is_published && <span className="cms-badge cms-badge-success">API 已发布</span>}
                      </div>
                    </div>
                    <ActionMenu label={`更多操作：${wf.name}`} triggerTestId={`wf-menu-${wf.id}`} items={buildCustomMenuItems(wf)} />
                  </div>
                  {wf.description && <p className="m-0 line-clamp-2 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>{wf.description}</p>}
                  <div className="flex flex-wrap items-center gap-1.5">
                    {wf.required_models.length > 0
                      ? wf.required_models.slice(0, 4).map((m) => <span key={m} className="cms-badge cms-badge-neutral font-mono-data text-[11px]">{m}</span>)
                      : <span className="text-xs" style={{ color: 'var(--text-muted)' }}>无固定模型依赖</span>}
                    {wf.required_models.length > 4 && <span className="font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>+{wf.required_models.length - 4}</span>}
                  </div>
                </div>
                <div className="space-y-2.5 border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="flex items-center justify-between text-xs" style={{ color: 'var(--text-muted)' }}>
                    <span className="inline-flex items-center gap-1 font-mono-data"><Clock size={12} strokeWidth={1.75} aria-hidden="true" />{fmtTime(wf.updated_at)}</span>
                    <span className="font-mono-data">{wf.spec.nodes.length} 节点</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button type="button" className="cms-btn cms-btn-primary flex-1" data-testid={`wf-open-${wf.id}`} disabled={busyId === wf.id} onClick={() => onOpenWorkflow(wf, false)}>进入画布 / 运行</button>
                    <button type="button" className="cms-btn cms-btn-secondary" data-testid={`wf-quick-run-${wf.id}`} disabled={busyId === wf.id} onClick={() => onOpenWorkflow(wf, true)}>
                      <Play size={14} strokeWidth={2} aria-hidden="true" /><span>运行</span>
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* Section 2: Official Builtin Templates */}
      <details open className="cms-details" data-testid="workflow-builtin-section">
        <summary>
          <span className="flex items-center gap-2 text-base font-semibold">
            <Sparkles size={16} strokeWidth={1.8} aria-hidden="true" /><span>官方精选模板</span>
            <span className="cms-badge cms-badge-neutral font-mono-data">{builtinTemplates.length}</span>
          </span>
        </summary>
        <div className="p-4">
          {builtinTemplates.length === 0 ? (
            <p className="m-0 py-4 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
              当前筛选下没有可见的官方模板。{!includeHidden && '可勾选「显示已隐藏模板」恢复已隐藏条目。'}
            </p>
          ) : (
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
              {builtinTemplates.map((wf) => (
                <article key={wf.id} data-testid={`builtin-workflow-card-${wf.id}`} className="cms-card-inset flex flex-col justify-between gap-3 p-4" style={{ opacity: wf.is_hidden ? 0.72 : 1 }}>
                  <div className="space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="m-0 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{wf.name}</h3>
                      <div className="flex shrink-0 items-center gap-1">
                        <span className="cms-badge cms-badge-neutral">{CATEGORY_LABELS[wf.category]}</span>
                        {wf.is_hidden && <span className="cms-badge cms-badge-warning">已隐藏</span>}
                      </div>
                    </div>
                    {wf.description && <p className="m-0 line-clamp-2 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>{wf.description}</p>}
                    {wf.required_models.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {wf.required_models.slice(0, 3).map((m) => <span key={m} className="cms-badge cms-badge-neutral font-mono-data text-[11px]">{m}</span>)}
                      </div>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 border-t pt-2" style={{ borderColor: 'var(--border-subtle)' }}>
                    <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" data-testid={`builtin-run-${wf.id}`} disabled={busyId === wf.id} onClick={() => onOpenWorkflow(wf, true)}>
                      <Play size={13} strokeWidth={2} aria-hidden="true" /><span>直接运行</span>
                    </button>
                    {!isViewer && (
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" data-testid={`builtin-fork-${wf.id}`} disabled={busyId === wf.id} onClick={() => void handleClone(wf, true)}>
                        <CopyPlus size={13} strokeWidth={1.75} aria-hidden="true" /><span>派生为我的工作流并编辑</span>
                      </button>
                    )}
                    <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => downloadWorkflowAsJson(wf)}>
                      <Download size={13} strokeWidth={1.75} aria-hidden="true" /><span>导出 JSON</span>
                    </button>
                    {!isViewer && (
                      <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" data-testid={`builtin-visibility-${wf.id}`} disabled={busyId === wf.id} onClick={() => void handleToggleVisibility(wf)}>
                        {wf.is_hidden ? <Eye size={13} strokeWidth={1.75} aria-hidden="true" /> : <EyeOff size={13} strokeWidth={1.75} aria-hidden="true" />}
                        <span>{wf.is_hidden ? '恢复显示' : '隐藏模板'}</span>
                      </button>
                    )}
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
      </details>

      {/* Modals */}
      <ModalSheet
        open={createOpen} title="新建空白工作流" subtitle="创建「提示词 → 图像生成 → 输出」骨架并进入画布"
        size="narrow" dirty={Boolean(newName.trim() || newDesc.trim())} busy={creating} testId="workflow-create-dialog"
        onClose={() => setCreateOpen(false)}
        footer={<>
          <button type="button" className="cms-btn cms-btn-secondary" onClick={() => setCreateOpen(false)} disabled={creating}>取消</button>
          <button type="submit" form="create-blank-wf-form" className="cms-btn cms-btn-primary" disabled={creating || !newName.trim()}>{creating ? '创建中…' : '创建并进入画布'}</button>
        </>}
      >
        <form id="create-blank-wf-form" onSubmit={handleCreateBlank} className="space-y-3">
          <div>
            <label htmlFor="new-wf-name" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>工作流名称</label>
            <input id="new-wf-name" required value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="例如：建筑渲染双阶段出图" className="cms-input" />
          </div>
          <div>
            <label htmlFor="new-wf-cat" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>分类</label>
            <select id="new-wf-cat" value={newCategory} onChange={(e) => setNewCategory(e.target.value as WorkflowCategory)} className="cms-select">
              {WORKFLOW_CATEGORIES.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="new-wf-desc" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>简介（可选）</label>
            <textarea id="new-wf-desc" value={newDesc} onChange={(e) => setNewDesc(e.target.value)} placeholder="说明用途、推荐模型与输入要求" className="cms-textarea" />
          </div>
        </form>
      </ModalSheet>

      <ModalSheet
        open={importOpen} title="导入工作流 JSON" subtitle="支持 ComfyUI Export (API) JSON 或本工坊导出的工作流 JSON"
        dirty={Boolean(importText.trim())} busy={importing} testId="workflow-import-dialog" onClose={() => setImportOpen(false)}
        footer={<>
          <button type="button" className="cms-btn cms-btn-secondary" onClick={() => setImportOpen(false)} disabled={importing}>取消</button>
          <button type="submit" form="import-wf-form" className="cms-btn cms-btn-primary" disabled={importing || !parsedImport || parsedImport.kind === 'invalid' || parsedImport.kind === 'comfy_ui_graph'}>
            {importing ? '导入中…' : '导入并进入画布'}
          </button>
        </>}
      >
        <form id="import-wf-form" onSubmit={handleImportSubmit} className="space-y-3">
          <div>
            <input ref={fileInputRef} type="file" accept=".json,application/json" className="hidden" onChange={handleImportFile} />
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => fileInputRef.current?.click()}>
              <Upload size={14} strokeWidth={1.75} aria-hidden="true" /><span>选择本地 JSON 文件</span>
            </button>
          </div>
          <div>
            <label htmlFor="import-wf-name" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>工作流名称</label>
            <input id="import-wf-name" value={importName} onChange={(e) => setImportName(e.target.value)} placeholder="留空自动采用 JSON 名称" className="cms-input" />
          </div>
          {parsedImport?.kind === 'comfy_api' && comfyModels.length > 0 && (
            <div>
              <label htmlFor="import-wf-model" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>关联 ComfyUI 模型环境</label>
              <select id="import-wf-model" value={importModelId || comfyModels[0]?.id || ''} onChange={(e) => setImportModelId(e.target.value)} className="cms-select">
                {comfyModels.map((m) => <option key={m.id} value={m.id}>{m.display_name} ({m.id})</option>)}
              </select>
            </div>
          )}
          <div>
            <label htmlFor="import-wf-json" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>JSON 内容</label>
            <textarea id="import-wf-json" rows={6} value={importText} onChange={(e) => setImportText(e.target.value)} placeholder="粘贴 ComfyUI API JSON 或工坊导出 JSON…" className="cms-textarea font-mono-data text-xs" />
          </div>
          {parsedImport && (
            <div
              className="rounded-lg border px-3 py-2 text-xs"
              style={parsedImport.kind === 'invalid' || parsedImport.kind === 'comfy_ui_graph'
                ? { backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }
                : { backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', borderColor: 'var(--success-border)' }}
            >
              {parsedImport.kind === 'invalid' || parsedImport.kind === 'comfy_ui_graph' ? parsedImport.error : parsedImport.summary}
            </div>
          )}
        </form>
      </ModalSheet>

      <ModalSheet
        open={Boolean(editTarget)} title="修改工作流信息" size="narrow" dirty busy={savingMeta}
        testId="workflow-edit-meta-dialog" onClose={() => setEditTarget(null)}
        footer={<>
          <button type="button" className="cms-btn cms-btn-secondary" onClick={() => setEditTarget(null)} disabled={savingMeta}>取消</button>
          <button type="submit" form="edit-wf-meta-form" className="cms-btn cms-btn-primary" disabled={savingMeta || !editName.trim()}>{savingMeta ? '保存中…' : '保存修改'}</button>
        </>}
      >
        <form id="edit-wf-meta-form" onSubmit={handleSaveMeta} className="space-y-3">
          <div>
            <label htmlFor="edit-wf-name" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>名称</label>
            <input id="edit-wf-name" required value={editName} onChange={(e) => setEditName(e.target.value)} className="cms-input" />
          </div>
          <div>
            <label htmlFor="edit-wf-cat" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>分类</label>
            <select id="edit-wf-cat" value={editCategory} onChange={(e) => setEditCategory(e.target.value as WorkflowCategory)} className="cms-select">
              {WORKFLOW_CATEGORIES.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="edit-wf-desc" className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>描述</label>
            <textarea id="edit-wf-desc" value={editDesc} onChange={(e) => setEditDesc(e.target.value)} className="cms-textarea" />
          </div>
        </form>
      </ModalSheet>

      <ConfirmDialog
        open={Boolean(deleteTarget)} title="删除工作流" confirmLabel="确认删除" variant="danger" busy={deleting}
        testId="workflow-delete-confirm-dialog" confirmTestId="workflow-delete-confirm-btn"
        onConfirm={() => void handleDeleteConfirm()} onClose={() => setDeleteTarget(null)}
      >
        确定要永久删除工作流 <strong>{deleteTarget?.name}</strong> 吗？已生成的历史资产文件不会被删除。
      </ConfirmDialog>
    </div>
  );
}
