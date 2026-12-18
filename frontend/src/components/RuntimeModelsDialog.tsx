import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Cloud, Download, FileJson, FolderOpen, HardDrive, Layers, RefreshCw, Server, Upload, XCircle } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type {
  ComfyDownloadTaskDTO, ComfyModelSubdir, ModelSpecDTO, ModelStorageLocation, RuntimeComfyModelsDTO,
  RuntimeDTO, RuntimeModelDownloadItemRequest, RuntimeModelStageItemRequest, WorkflowAnalyzeResponseDTO, WorkflowDTO, WorkflowModelRequirementDTO,
} from '../types/api';
import { ModalSheet } from './ui/ModalSheet';

export interface RuntimeModelsDialogProps {
  open: boolean;
  runtime: RuntimeDTO | null;
  availableRuntimes?: RuntimeDTO[];
  onSelectRuntime?: (runtime: RuntimeDTO) => void;
  models: ModelSpecDTO[];
  canLaunch: boolean;
  initialWorkflowJson?: Record<string, unknown> | null;
  initialWorkflowLabel?: string | null;
  onClose: () => void;
  onCatalogUpdated?: () => Promise<void> | void;
}

type DialogTab = 'workflow' | 'installed';
type ManualSourceKind = 'huggingface' | 'url';
interface SourceDraft { mode: ManualSourceKind; repoId: string; repoFilename: string; url: string; }
interface StudioWorkflowOption { key: string; label: string; workflowJson: Record<string, unknown>; }
interface ComfySavedWorkflowFile { path: string; size?: number; modified?: number; }

function extractStudioWorkflowOptions(workflows: WorkflowDTO[]): StudioWorkflowOption[] {
  const opts: StudioWorkflowOption[] = [];
  for (const wf of workflows) {
    const comfyNodes = (wf.spec?.nodes ?? []).filter(
      (n) => n.type === 'custom_comfy_api' && n.comfy_workflow_json && Object.keys(n.comfy_workflow_json).length > 0,
    );
    comfyNodes.forEach((node, idx) => {
      if (!node.comfy_workflow_json) return;
      opts.push({
        key: `${wf.id}::${node.id}`,
        label: comfyNodes.length > 1 ? `${wf.name} · ${node.label || `节点 ${idx + 1}`}` : wf.name,
        workflowJson: node.comfy_workflow_json,
      });
    });
  }
  return opts;
}

async function fetchComfySavedWorkflows(runtimeId: string): Promise<ComfySavedWorkflowFile[]> {
  const resp = await fetch(
    `/comfyui/${encodeURIComponent(runtimeId)}/api/userdata?dir=workflows&recurse=true&split=false&full_info=true`,
    { credentials: 'same-origin' },
  );
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const raw = (await resp.json()) as unknown;
  if (!Array.isArray(raw)) return [];
  const files: ComfySavedWorkflowFile[] = [];
  for (const item of raw) {
    if (typeof item === 'string' && item.toLowerCase().endsWith('.json')) {
      files.push({ path: item });
    } else if (item && typeof item === 'object' && typeof (item as { path?: unknown }).path === 'string') {
      const rec = item as { path: string; size?: number; modified?: number };
      if (rec.path.toLowerCase().endsWith('.json')) {
        files.push({ path: rec.path, size: rec.size, modified: rec.modified });
      }
    }
  }
  return files.sort((a, b) => (b.modified ?? 0) - (a.modified ?? 0) || a.path.localeCompare(b.path));
}

async function fetchComfySavedWorkflowContent(runtimeId: string, relPath: string): Promise<string> {
  const cleanPath = relPath.replace(/^\/+/, '');
  const fullRel = cleanPath.startsWith('workflows/') ? cleanPath : `workflows/${cleanPath}`;
  const encoded = fullRel.split('/').map(encodeURIComponent).join('/');
  const resp = await fetch(`/comfyui/${encodeURIComponent(runtimeId)}/api/userdata/${encoded}`, { credentials: 'same-origin' });
  if (!resp.ok) throw new Error(`读取 ComfyUI 工作流失败 (HTTP ${resp.status})`);
  return resp.text();
}

const SUBDIRS: Array<[ComfyModelSubdir, string]> = [
  ['checkpoints', 'checkpoints（标准融合大模型）'], ['diffusion_models', 'diffusion_models（UNet / DiT 主权重）'], ['unet', 'unet（兼容 UNet 目录）'],
  ['text_encoders', 'text_encoders（T5 / Qwen / CLIP）'], ['clip', 'clip（兼容 CLIP 目录）'], ['vae', 'vae（图像/视频 VAE）'], ['loras', 'loras（LoRA 微调权重）'],
  ['controlnet', 'controlnet（ControlNet）'], ['upscale_models', 'upscale_models（放大模型）'], ['ultralytics/bbox', 'ultralytics/bbox'],
  ['ultralytics/segm', 'ultralytics/segm'], ['sams', 'sams（Segment Anything）'], ['background_removal', 'background_removal（BiRefNet 透明底抠图）'], ['clip_vision', 'clip_vision'], ['audio_encoders', 'audio_encoders'],
];
const ORIGIN_MAP: Record<string, [string, string]> = {
  workflow: ['工作流内嵌', 'cms-badge-info'], catalog: ['自动匹配 · 本地目录', 'cms-badge-success'],
  builtin_index: ['自动匹配 · 内置索引', 'cms-badge-success'], comfy_manager: ['自动匹配 · ComfyUI-Manager', 'cms-badge-success'],
  huggingface: ['自动匹配 · Hugging Face', 'cms-badge-info'], civitai: ['自动匹配 · Civitai', 'cms-badge-warning'],
};
const fmtBytes = (b: number) => (!b || b <= 0 ? '—' : b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GB` : `${(b / 1024 ** 2).toFixed(1)} MB`);
const reqKey = (r: WorkflowModelRequirementDTO) => `${r.target_subdir}::${r.filename.toLowerCase()}`;
const resolveReqLocation = (r: WorkflowModelRequirementDTO): ModelStorageLocation =>
  r.storage_location ?? (r.installed ? 'local' : 'missing');
const taskMatchKey = (subdir: string, filename: string) => `${subdir}::${filename.toLowerCase()}`;

export function RuntimeModelsDialog({
  open,
  runtime,
  availableRuntimes,
  onSelectRuntime,
  models,
  canLaunch,
  initialWorkflowJson = null,
  initialWorkflowLabel = null,
  onClose,
  onCatalogUpdated,
}: RuntimeModelsDialogProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const wfTabId = useId();
  const instTabId = useId();
  const wfTextareaId = useId();
  const runtimeSelectId = useId();
  const comfyWfSelectId = useId();
  const studioWfSelectId = useId();

  const [activeTab, setActiveTab] = useState<DialogTab>('workflow');
  const [remoteState, setRemoteState] = useState<RuntimeComfyModelsDTO | null>(null);
  const [loadingModels, setLoadingModels] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [workflowText, setWorkflowText] = useState('');
  const [loadedWorkflowLabel, setLoadedWorkflowLabel] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<WorkflowAnalyzeResponseDTO | null>(null);
  const [draftSources, setDraftSources] = useState<Record<string, SourceDraft>>({});
  const [studioWorkflows, setStudioWorkflows] = useState<StudioWorkflowOption[]>([]);
  const [loadingStudioWfs, setLoadingStudioWfs] = useState(false);
  const [selectedStudioWfKey, setSelectedStudioWfKey] = useState('');
  const [comfyWorkflows, setComfyWorkflows] = useState<ComfySavedWorkflowFile[]>([]);
  const [loadingComfyWfs, setLoadingComfyWfs] = useState(false);
  const [selectedComfyWfPath, setSelectedComfyWfPath] = useState('');
  const [loadingRemoteWfFile, setLoadingRemoteWfFile] = useState(false);
  const [saveToModelId, setSaveToModelId] = useState('');
  const [downloadingBatch, setDownloadingBatch] = useState(false);
  const [stagingKeys, setStagingKeys] = useState<Set<string>>(() => new Set());
  const [stagingBatch, setStagingBatch] = useState(false);
  const [manualSourceKind, setManualSourceKind] = useState<ManualSourceKind>('huggingface');
  const [manualSubdir, setManualSubdir] = useState<ComfyModelSubdir>('diffusion_models');
  const [manualFilename, setManualFilename] = useState('');
  const [manualRepoId, setManualRepoId] = useState('');
  const [manualRepoFilename, setManualRepoFilename] = useState('');
  const [manualUrl, setManualUrl] = useState('');
  const [downloadingSingle, setDownloadingSingle] = useState(false);
  const [actionNotice, setActionNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);
  const prevActiveTaskCountRef = useRef(0);

  const runtimeId = runtime?.id ?? null;
  const activeRuntimeIdRef = useRef<string | null>(runtimeId);
  activeRuntimeIdRef.current = runtimeId;
  const modelsReqSeqRef = useRef(0);
  const wfSrcReqSeqRef = useRef(0);
  const analyzeReqSeqRef = useRef(0);

  const fetchRemoteModels = useCallback(async () => {
    if (!runtimeId) return;
    const targetId = runtimeId;
    const seq = ++modelsReqSeqRef.current;
    setLoadingModels(true); setLoadError(null);
    try {
      const data = await adminClient.getRuntimeComfyModels(targetId);
      if (activeRuntimeIdRef.current !== targetId || seq !== modelsReqSeqRef.current) return;
      setRemoteState(data);
    } catch (err) {
      if (activeRuntimeIdRef.current !== targetId || seq !== modelsReqSeqRef.current) return;
      setLoadError(err instanceof AdminApiError ? err.message : '读取实例已装模型列表失败。');
    } finally {
      if (activeRuntimeIdRef.current === targetId && seq === modelsReqSeqRef.current) {
        setLoadingModels(false);
      }
    }
  }, [runtimeId]);

  const fetchWorkflowSources = useCallback(async () => {
    if (!runtimeId) return;
    const targetId = runtimeId;
    const seq = ++wfSrcReqSeqRef.current;
    setLoadingStudioWfs(true);
    setLoadingComfyWfs(true);
    const [studioRes, comfyRes] = await Promise.allSettled([
      adminClient.listWorkflows(),
      fetchComfySavedWorkflows(targetId),
    ]);
    if (activeRuntimeIdRef.current !== targetId || seq !== wfSrcReqSeqRef.current) return;
    if (studioRes.status === 'fulfilled') {
      const opts = extractStudioWorkflowOptions(studioRes.value);
      setStudioWorkflows(opts);
      setSelectedStudioWfKey((prev) => (opts.some((o) => o.key === prev) ? prev : opts[0]?.key ?? ''));
    } else {
      setStudioWorkflows([]);
      setSelectedStudioWfKey('');
    }
    setLoadingStudioWfs(false);

    if (comfyRes.status === 'fulfilled') {
      const files = comfyRes.value;
      setComfyWorkflows(files);
      setSelectedComfyWfPath((prev) => (files.some((f) => f.path === prev) ? prev : files[0]?.path ?? ''));
    } else {
      setComfyWorkflows([]);
      setSelectedComfyWfPath('');
    }
    setLoadingComfyWfs(false);
  }, [runtimeId]);

  const runAnalyze = useCallback(async (rawText: string, sourceLabel?: string, opts?: { preserveDrafts?: boolean }) => {
    if (!runtimeId) return;
    const trimmed = rawText.trim();
    if (!trimmed) {
      setActionNotice({ kind: 'error', text: '请先选择工作流，或上传 .json 文件 / 粘贴工作流 JSON 内容。' });
      return;
    }
    let parsed: unknown;
    try { parsed = JSON.parse(trimmed); } catch {
      setActionNotice({ kind: 'error', text: '工作流 JSON 格式有误，无法解析。' });
      return;
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      setActionNotice({ kind: 'error', text: '工作流根节点必须是 JSON 对象。' });
      return;
    }
    const targetId = runtimeId;
    const seq = ++analyzeReqSeqRef.current;
    setAnalyzing(true); setActionNotice(null);
    if (sourceLabel !== undefined) setLoadedWorkflowLabel(sourceLabel);
    try {
      const res = await adminClient.analyzeRuntimeWorkflow(targetId, parsed as Record<string, unknown>);
      if (activeRuntimeIdRef.current !== targetId || seq !== analyzeReqSeqRef.current) return;
      setAnalysis(res);
      setDraftSources((prev) => {
        const next: Record<string, SourceDraft> = {};
        for (const req of res.requirements) {
          const key = reqKey(req);
          const fallback: SourceDraft = {
            mode: req.repo_id ? 'huggingface' : 'url',
            repoId: req.repo_id ?? '',
            repoFilename: req.repo_filename ?? req.filename,
            url: req.url ?? '',
          };
          next[key] = opts?.preserveDrafts && prev[key] ? prev[key] : fallback;
        }
        return next;
      });
    } catch (err) {
      if (activeRuntimeIdRef.current !== targetId || seq !== analyzeReqSeqRef.current) return;
      setActionNotice({ kind: 'error', text: err instanceof AdminApiError ? err.message : '分析工作流依赖失败。' });
    } finally {
      if (activeRuntimeIdRef.current === targetId && seq === analyzeReqSeqRef.current) {
        setAnalyzing(false);
      }
    }
  }, [runtimeId]);

  useEffect(() => {
    if (!open || !runtimeId) return;
    prevActiveTaskCountRef.current = 0;
    setRemoteState(null);
    setActionNotice(null);
    setSaveToModelId('');
    void fetchRemoteModels();
    void fetchWorkflowSources();
    if (initialWorkflowJson && Object.keys(initialWorkflowJson).length > 0) {
      const pretty = JSON.stringify(initialWorkflowJson, null, 2);
      setActiveTab('workflow');
      setWorkflowText(pretty);
      void runAnalyze(pretty, initialWorkflowLabel ?? '当前工作流');
    } else {
      setAnalysis(null);
      setDraftSources({});
      setLoadedWorkflowLabel(null);
    }
  }, [open, runtimeId, initialWorkflowJson, initialWorkflowLabel, fetchRemoteModels, fetchWorkflowSources, runAnalyze]);

  const activeTaskCount = useMemo(
    () => (remoteState?.downloads.filter((d) => d.status === 'queued' || d.status === 'downloading').length ?? 0),
    [remoteState],
  );

  useEffect(() => {
    if (!open || !runtimeId || activeTaskCount === 0) return;
    let cancelled = false;
    let timerId: number | null = null;
    const tick = async () => {
      await fetchRemoteModels();
      if (!cancelled) {
        timerId = window.setTimeout(() => { void tick(); }, 2000);
      }
    };
    timerId = window.setTimeout(() => { void tick(); }, 2000);
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [open, runtimeId, activeTaskCount, fetchRemoteModels]);

  useEffect(() => {
    const prev = prevActiveTaskCountRef.current;
    prevActiveTaskCountRef.current = activeTaskCount;
    if (open && runtimeId && prev > 0 && activeTaskCount === 0 && analysis && workflowText.trim()) {
      void runAnalyze(workflowText, undefined, { preserveDrafts: true });
    }
  }, [open, runtimeId, activeTaskCount, analysis, workflowText, runAnalyze]);

  const comfyCatalogModels = useMemo(() => { const m = new Set(runtime?.models ?? []); return models.filter((x) => x.engine === 'comfyui').sort((a, b) => (m.has(a.id) ? 0 : 1) - (m.has(b.id) ? 0 : 1)); }, [models, runtime]);
  const folderEntries = useMemo(() => (!remoteState ? [] : Object.entries(remoteState.folders).filter(([, f]) => f.length > 0).sort((a, b) => b[1].length - a[1].length)), [remoteState]);
  const totalInstalled = useMemo(() => (!remoteState ? 0 : Object.values(remoteState.folders).reduce((s, l) => s + l.length, 0)), [remoteState]);
  const totalLocalInstalled = useMemo(
    () => (!remoteState ? 0 : Object.values(remoteState.folders).reduce((s, l) => s + l.filter((f) => (f.storage_location ?? 'local') === 'local').length, 0)),
    [remoteState],
  );
  const totalGdriveInstalled = useMemo(
    () => (!remoteState ? 0 : Object.values(remoteState.folders).reduce((s, l) => s + l.filter((f) => f.storage_location === 'gdrive').length, 0)),
    [remoteState],
  );
  const activeStageTaskMap = useMemo(() => {
    const map = new Map<string, ComfyDownloadTaskDTO>();
    for (const t of remoteState?.downloads ?? []) {
      if (t.source === 'gdrive_stage' && (t.status === 'queued' || t.status === 'downloading')) {
        map.set(taskMatchKey(t.target_subdir, t.filename), t);
      }
    }
    return map;
  }, [remoteState]);

  const handleAnalyzeStudioWorkflow = async () => {
    const picked = studioWorkflows.find((w) => w.key === selectedStudioWfKey);
    if (!picked) return;
    const text = JSON.stringify(picked.workflowJson, null, 2);
    setWorkflowText(text);
    await runAnalyze(text, `工作流库 · ${picked.label}`);
  };

  const handleAnalyzeComfyWorkflow = async () => {
    if (!runtime || !selectedComfyWfPath || loadingRemoteWfFile) return;
    setLoadingRemoteWfFile(true);
    setActionNotice(null);
    try {
      const text = await fetchComfySavedWorkflowContent(runtime.id, selectedComfyWfPath);
      setWorkflowText(text);
      await runAnalyze(text, `ComfyUI 实例 · ${selectedComfyWfPath}`);
    } catch (err) {
      setActionNotice({ kind: 'error', text: err instanceof Error ? err.message : '读取 ComfyUI 已保存工作流失败。' });
    } finally {
      setLoadingRemoteWfFile(false);
    }
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]; e.target.value = '';
    if (!file) return;
    try { const text = await file.text(); setWorkflowText(text); await runAnalyze(text, `本地文件 · ${file.name}`); }
    catch { setActionNotice({ kind: 'error', text: '读取工作流文件失败，请确认文件为 UTF-8 JSON。' }); }
  };

  const missingItems = useMemo(() => {
    if (!analysis) return [];
    const items: RuntimeModelDownloadItemRequest[] = [];
    for (const req of analysis.requirements) {
      if (req.installed) continue;
      const d = draftSources[reqKey(req)];
      const repoId = (d?.repoId ?? req.repo_id ?? '').trim() || null, repoFile = (d?.repoFilename ?? req.repo_filename ?? '').trim() || null, url = (d?.url ?? req.url ?? '').trim() || null;
      if (d?.mode === 'huggingface') { if (repoId) items.push({ filename: req.filename, target_subdir: req.target_subdir, repo_id: repoId, repo_filename: repoFile || req.filename }); }
      else if (url || repoId) items.push({ filename: req.filename, target_subdir: req.target_subdir, url, repo_id: repoId, repo_filename: repoFile });
    }
    return items;
  }, [analysis, draftSources]);

  const gdriveStageItems = useMemo<RuntimeModelStageItemRequest[]>(() => {
    if (!analysis) return [];
    return analysis.requirements
      .filter((req) => resolveReqLocation(req) === 'gdrive')
      .map((req) => ({
        filename: req.filename,
        target_subdir: (req.installed_in || req.target_subdir) as ComfyModelSubdir,
      }));
  }, [analysis]);

  const handleStageItems = async (items: RuntimeModelStageItemRequest[], isBatch = false) => {
    if (!runtime || items.length === 0) return;
    const keys = items.map((it) => taskMatchKey(it.target_subdir, it.filename));
    if (isBatch) setStagingBatch(true);
    setStagingKeys((prev) => {
      const next = new Set(prev);
      for (const k of keys) next.add(k);
      return next;
    });
    setActionNotice(null);
    try {
      const res = await adminClient.stageRuntimeModelsLocal(runtime.id, { items });
      setActionNotice({
        kind: 'success',
        text: `已开始将 ${res.tasks.length} 个 Google Drive 模型拉取到 Colab 实例高速硬盘，完成后自动生效且无需重启 ComfyUI。`,
      });
      await fetchRemoteModels();
      if (analysis && workflowText.trim() && res.tasks.every((t) => t.status === 'completed')) {
        await runAnalyze(workflowText);
      }
    } catch (err) {
      setActionNotice({
        kind: 'error',
        text: err instanceof AdminApiError ? err.message : '发起本地硬盘预热失败，请稍后重试。',
      });
    } finally {
      if (isBatch) setStagingBatch(false);
      setStagingKeys((prev) => {
        const next = new Set(prev);
        for (const k of keys) next.delete(k);
        return next;
      });
    }
  };

  const handleDownloadMissing = async () => {
    if (!runtime || missingItems.length === 0 || downloadingBatch) return;
    setDownloadingBatch(true); setActionNotice(null);
    try {
      const res = await adminClient.downloadRuntimeModels(runtime.id, { items: missingItems, save_to_model_id: saveToModelId || null });
      setActionNotice({ kind: 'success', text: `已下发 ${res.tasks.length} 个缺失模型后台热下载任务${res.saved_to_model_id ? `，并同步写入目录模型「${res.saved_to_model_id}」` : ''}。` });
      await fetchRemoteModels(); if (res.saved_to_model_id && onCatalogUpdated) await onCatalogUpdated();
      setActiveTab('installed');
    } catch (err) { setActionNotice({ kind: 'error', text: err instanceof AdminApiError ? err.message : '触发热下载失败，请检查下载地址或 Hugging Face 仓库。' }); }
    finally { setDownloadingBatch(false); }
  };

  const handleManualDownload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!runtime || downloadingSingle) return;
    const fname = manualFilename.trim();
    if (!fname) return setActionNotice({ kind: 'error', text: '请填写保存的权重文件名（如 model.safetensors）。' });
    const item: RuntimeModelDownloadItemRequest = manualSourceKind === 'huggingface'
      ? { filename: fname, target_subdir: manualSubdir, repo_id: manualRepoId.trim() || null, repo_filename: manualRepoFilename.trim() || fname }
      : { filename: fname, target_subdir: manualSubdir, url: manualUrl.trim() || null };
    setDownloadingSingle(true); setActionNotice(null);
    try {
      const res = await adminClient.downloadRuntimeModels(runtime.id, { items: [item], save_to_model_id: saveToModelId || null });
      setActionNotice({ kind: 'success', text: `已启动热下载任务：${res.tasks[0]?.filename ?? fname}` });
      setManualFilename(''); setManualRepoFilename(''); setManualUrl('');
      await fetchRemoteModels(); if (res.saved_to_model_id && onCatalogUpdated) await onCatalogUpdated();
    } catch (err) { setActionNotice({ kind: 'error', text: err instanceof AdminApiError ? err.message : '发起手动热下载失败。' }); }
    finally { setDownloadingSingle(false); }
  };

  const rtLabel = runtime ? runtime.label?.trim() || `实例 ${runtime.id.slice(0, 8)}` : '';
  const diskLow = remoteState?.disk_free_gb != null && remoteState.disk_free_gb < 15;
  const bridgeUnavailable = remoteState !== null && !remoteState.bridge_available;

  return (
    <ModalSheet
      open={open && runtime !== null} title={`模型管理与工作流缺模补齐 · ${rtLabel}`}
      subtitle="在线比对 ComfyUI /content/ComfyUI/models/* 权重并在运行中后台热下载补齐，无需重启实例。"
      size="wide" testId="runtime-models-dialog" onClose={onClose}
      footer={<button type="button" className="cms-btn cms-btn-secondary" onClick={onClose}>关闭</button>}
    >
      <div className="space-y-4 text-sm">
        {bridgeUnavailable && (
          <div role="alert" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
            <AlertTriangle size={15} className="mt-0.5 shrink-0" aria-hidden="true" /><span>该实例早于热下载扩展部署上线：支持缺模检测与已装模型查看，如需热下载补齐请新启 GPU 实例。</span>
          </div>
        )}
        {loadError && (
          <div role="alert" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertTriangle size={15} className="mt-0.5 shrink-0" aria-hidden="true" /><span>{loadError}</span>
          </div>
        )}
        {actionNotice && (
          <div role="status" aria-live="polite" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: actionNotice.kind === 'success' ? 'var(--success-bg)' : 'var(--danger-bg)', color: actionNotice.kind === 'success' ? 'var(--success-text)' : 'var(--danger-text)', border: `1px solid ${actionNotice.kind === 'success' ? 'var(--success-border)' : 'var(--danger-border)'}` }}>
            {actionNotice.kind === 'success' ? <CheckCircle2 size={15} className="mt-0.5 shrink-0" aria-hidden="true" /> : <XCircle size={15} className="mt-0.5 shrink-0" aria-hidden="true" />}
            <span className="min-w-0 break-words">{actionNotice.text}</span>
          </div>
        )}

        {availableRuntimes && availableRuntimes.length > 1 && onSelectRuntime && runtime && (
          <div className="cms-card-inset flex flex-wrap items-center gap-2.5 p-2.5 text-xs">
            <label htmlFor={runtimeSelectId} className="flex shrink-0 items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}>
              <Server size={13} aria-hidden="true" /><span>目标 ComfyUI 实例</span>
            </label>
            <select
              id={runtimeSelectId}
              className="cms-select min-w-[220px] flex-1 text-xs"
              value={runtime.id}
              onChange={(e) => {
                const next = availableRuntimes.find((r) => r.id === e.target.value);
                if (next) onSelectRuntime(next);
              }}
            >
              {availableRuntimes.map((rt) => (
                <option key={rt.id} value={rt.id}>
                  {(rt.label?.trim() || `实例 ${rt.id.slice(0, 8)}`)} · {rt.gpu_type}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div role="tablist" aria-label="模型管理视图切换" className="cms-segmented">
            <button id={wfTabId} type="button" role="tab" aria-selected={activeTab === 'workflow'} className="cms-segmented-btn" onClick={() => setActiveTab('workflow')}>
              <FileJson size={14} aria-hidden="true" /><span>工作流缺模检测</span>
            </button>
            <button id={instTabId} type="button" role="tab" aria-selected={activeTab === 'installed'} className="cms-segmented-btn" onClick={() => setActiveTab('installed')}>
              <FolderOpen size={14} aria-hidden="true" /><span>已装模型与热下载 ({totalInstalled})</span>
            </button>
          </div>
          <div className="flex items-center gap-2 text-xs">
            {remoteState?.disk_free_gb != null && (
              <span className={`cms-badge font-mono-data tabular-nums ${diskLow ? 'cms-badge-warning' : 'cms-badge-neutral'}`}><HardDrive size={12} aria-hidden="true" />SSD 可用 {remoteState.disk_free_gb.toFixed(1)} GB</span>
            )}
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={loadingModels || loadingComfyWfs || loadingStudioWfs}
              onClick={() => { void fetchRemoteModels(); void fetchWorkflowSources(); }}
            >
              <RefreshCw size={13} className={loadingModels ? 'animate-spin' : undefined} aria-hidden="true" /><span>刷新</span>
            </button>
          </div>
        </div>

        {activeTab === 'workflow' ? (
          <div role="tabpanel" aria-labelledby={wfTabId} className="space-y-3">
            <div className="cms-card-inset grid grid-cols-1 gap-3 p-3 sm:grid-cols-2" data-testid="workflow-quick-pickers">
              <div className="flex min-w-0 flex-col gap-1.5">
                <label htmlFor={comfyWfSelectId} className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  <Server size={13} aria-hidden="true" />
                  <span>当前 ComfyUI 实例工作流 ({comfyWorkflows.length})</span>
                </label>
                <div className="flex items-center gap-1.5">
                  <select
                    id={comfyWfSelectId}
                    className="cms-select min-w-0 flex-1 text-xs"
                    disabled={loadingComfyWfs || comfyWorkflows.length === 0 || analyzing || loadingRemoteWfFile}
                    value={selectedComfyWfPath}
                    onChange={(e) => setSelectedComfyWfPath(e.target.value)}
                    data-testid="comfy-saved-workflow-select"
                  >
                    {loadingComfyWfs ? (
                      <option value="">正在读取实例工作流…</option>
                    ) : comfyWorkflows.length === 0 ? (
                      <option value="">实例暂无已保存工作流</option>
                    ) : (
                      comfyWorkflows.map((f) => (
                        <option key={f.path} value={f.path}>{f.path}</option>
                      ))
                    )}
                  </select>
                  <button
                    type="button"
                    className="cms-btn cms-btn-primary cms-btn-sm shrink-0"
                    disabled={!selectedComfyWfPath || analyzing || loadingRemoteWfFile}
                    onClick={() => void handleAnalyzeComfyWorkflow()}
                    data-testid="analyze-comfy-saved-workflow-btn"
                  >
                    <span>{loadingRemoteWfFile ? '读取中…' : '检测'}</span>
                  </button>
                </div>
              </div>

              <div className="flex min-w-0 flex-col gap-1.5">
                <label htmlFor={studioWfSelectId} className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  <Layers size={13} aria-hidden="true" />
                  <span>Studio 工作流库 ({studioWorkflows.length})</span>
                </label>
                <div className="flex items-center gap-1.5">
                  <select
                    id={studioWfSelectId}
                    className="cms-select min-w-0 flex-1 text-xs"
                    disabled={loadingStudioWfs || studioWorkflows.length === 0 || analyzing}
                    value={selectedStudioWfKey}
                    onChange={(e) => setSelectedStudioWfKey(e.target.value)}
                    data-testid="studio-workflow-select"
                  >
                    {loadingStudioWfs ? (
                      <option value="">正在加载工作流库…</option>
                    ) : studioWorkflows.length === 0 ? (
                      <option value="">暂无包含 ComfyUI 节点的工作流</option>
                    ) : (
                      studioWorkflows.map((w) => (
                        <option key={w.key} value={w.key}>{w.label}</option>
                      ))
                    )}
                  </select>
                  <button
                    type="button"
                    className="cms-btn cms-btn-primary cms-btn-sm shrink-0"
                    disabled={!selectedStudioWfKey || analyzing}
                    onClick={() => void handleAnalyzeStudioWorkflow()}
                    data-testid="analyze-studio-workflow-btn"
                  >
                    <span>检测</span>
                  </button>
                </div>
              </div>
            </div>

            <div className="cms-card-inset space-y-2 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label htmlFor={wfTextareaId} className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  或手动上传 / 粘贴 ComfyUI 工作流 JSON（模板图 / Export API）
                  {loadedWorkflowLabel && <span className="ml-2 font-normal" style={{ color: 'var(--text-muted)' }}>· 当前：{loadedWorkflowLabel}</span>}
                </label>
                <input ref={fileInputRef} type="file" accept=".json,application/json" className="sr-only" onChange={(e) => void handleUploadFile(e)} />
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => fileInputRef.current?.click()}><Upload size={13} aria-hidden="true" /><span>选择 .json 文件</span></button>
              </div>
              <textarea id={wfTextareaId} rows={analysis ? 2 : 3} className="cms-textarea font-mono-data text-xs" placeholder="从上方直接选择工作流，或粘贴 workflow.json 内容以比对当前实例磁盘权重…" value={workflowText} onChange={(e) => { setWorkflowText(e.target.value); setLoadedWorkflowLabel(null); }} />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs" style={{ color: 'var(--text-muted)' }}>按「工作流内嵌 → 本地目录/内置索引 → ComfyUI-Manager → HF/Civitai」4 级反查下载源。</span>
                <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={analyzing || !workflowText.trim()} onClick={() => void runAnalyze(workflowText)} data-testid="analyze-workflow-btn">
                  <FileJson size={13} aria-hidden="true" /><span>{analyzing ? '解析比对中…' : '分析工作流依赖'}</span>
                </button>
              </div>
            </div>

            {analysis && (
              <div className="space-y-3" data-testid="workflow-analysis-results">
                {(() => {
                  const localCnt = analysis.local_count ?? analysis.requirements.filter((r) => resolveReqLocation(r) === 'local').length;
                  const gdriveCnt = analysis.gdrive_only_count ?? analysis.requirements.filter((r) => resolveReqLocation(r) === 'gdrive').length;
                  return (
                    <>
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="cms-badge cms-badge-neutral">格式：{analysis.format === 'ui_graph' ? '前端模板图 JSON' : 'API Prompt JSON'}</span>
                        <span className="cms-badge cms-badge-info tabular-nums">共 {analysis.total_required} 项</span>
                        <span className="cms-badge cms-badge-success tabular-nums" data-testid="analysis-local-count">
                          <HardDrive size={11} aria-hidden="true" />已部署实例硬盘 {localCnt}
                        </span>
                        {(gdriveCnt > 0 || analysis.models_on_gdrive) && (
                          <span className={`cms-badge tabular-nums ${gdriveCnt > 0 ? 'cms-badge-warning' : 'cms-badge-neutral'}`} data-testid="analysis-gdrive-count">
                            <Cloud size={11} aria-hidden="true" />仅挂载 GDrive {gdriveCnt}
                          </span>
                        )}
                        <span className={`cms-badge tabular-nums ${analysis.missing_count > 0 ? 'cms-badge-danger' : 'cms-badge-neutral'}`}>缺失 {analysis.missing_count}</span>
                      </div>
                      {gdriveCnt > 0 && (
                        <div className="cms-card-inset flex flex-col gap-2.5 p-3 text-xs sm:flex-row sm:items-center sm:justify-between" style={{ borderColor: 'var(--warning-border)' }}>
                          <div className="flex items-start gap-2">
                            <Cloud size={15} className="mt-0.5 shrink-0" style={{ color: 'var(--warning-text)' }} aria-hidden="true" />
                            <span style={{ color: 'var(--text-secondary)' }}>
                              有 <strong style={{ color: 'var(--text-primary)' }}>{gdriveCnt}</strong> 个权重目前仅挂载在 Google Drive（首次生图时流式拉取会较慢），可现在手动部署到 Colab 实例高速硬盘，完成后立即生效且无需重启 ComfyUI。
                            </span>
                          </div>
                          <button
                            type="button"
                            className="cms-btn cms-btn-primary cms-btn-sm shrink-0"
                            disabled={!canLaunch || bridgeUnavailable || stagingBatch || gdriveStageItems.length === 0}
                            onClick={() => void handleStageItems(gdriveStageItems, true)}
                            data-testid="stage-gdrive-models-btn"
                          >
                            <HardDrive size={14} aria-hidden="true" />
                            <span>{stagingBatch ? '正在下发拉取…' : `一键部署到实例硬盘 (${gdriveStageItems.length})`}</span>
                          </button>
                        </div>
                      )}
                    </>
                  );
                })()}
                {analysis.requirements.length === 0 ? (
                  <div className="cms-card-inset px-4 py-5 text-center text-xs" style={{ color: 'var(--text-muted)' }}>该工作流未检测到外部权重文件引用。</div>
                ) : (
                  <ul role="list" className="m-0 list-none space-y-2 p-0">
                    {analysis.requirements.map((req) => {
                      const key = reqKey(req);
                      const loc = resolveReqLocation(req);
                      const targetSub = (req.installed_in || req.target_subdir) as ComfyModelSubdir;
                      const stageKey = taskMatchKey(targetSub, req.filename);
                      const activeStageTask = activeStageTaskMap.get(stageKey);
                      const isStagingItem = stagingKeys.has(stageKey) || activeStageTask !== undefined;
                      const origin = (req.source_origin && ORIGIN_MAP[req.source_origin]) || (!req.installed && !req.repo_id && !req.url ? ['未匹配到源（可手填）', 'cms-badge-warning'] : null);
                      const d = draftSources[key] ?? { mode: req.repo_id ? 'huggingface' : 'url', repoId: req.repo_id ?? '', repoFilename: req.repo_filename ?? req.filename, url: req.url ?? '' };
                      return (
                        <li key={key} className="cms-card-inset space-y-1.5 p-2.5 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                              {loc === 'local' ? (
                                <span className="cms-badge cms-badge-success"><HardDrive size={11} aria-hidden="true" />实例硬盘</span>
                              ) : loc === 'gdrive' ? (
                                <span className="cms-badge cms-badge-warning"><Cloud size={11} aria-hidden="true" />仅 GDrive</span>
                              ) : (
                                <span className="cms-badge cms-badge-danger">缺失</span>
                              )}
                              <span className="cms-badge cms-badge-neutral font-mono-data">models/{req.installed_in || req.target_subdir}</span>
                              {req.size_bytes != null && req.size_bytes > 0 && (
                                <span className="cms-badge cms-badge-neutral font-mono-data tabular-nums">{fmtBytes(req.size_bytes)}</span>
                              )}
                              {!req.installed && origin && <span className={`cms-badge ${origin[1]}`}>{origin[0]}</span>}
                              <span className="font-mono-data break-all font-semibold" style={{ color: 'var(--text-primary)' }}>{req.filename}</span>
                            </div>
                            <div className="flex shrink-0 items-center gap-2">
                              {req.node_types.length > 0 && <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>{req.node_types.join(', ')}</span>}
                              {loc === 'gdrive' && canLaunch && !bridgeUnavailable && (
                                <button
                                  type="button"
                                  className="cms-btn cms-btn-secondary cms-btn-sm"
                                  disabled={isStagingItem}
                                  aria-label={`拉取到实例硬盘 ${req.filename}`}
                                  onClick={() => void handleStageItems([{ filename: req.filename, target_subdir: targetSub }])}
                                  data-testid={`stage-model-btn-${req.filename}`}
                                >
                                  <HardDrive size={12} aria-hidden="true" />
                                  <span>{activeStageTask ? `拉取中 ${Math.round(activeStageTask.progress)}%` : stagingKeys.has(stageKey) ? '提交中…' : '拉取到实例硬盘'}</span>
                                </button>
                              )}
                            </div>
                          </div>
                          {activeStageTask && (
                            <div className="space-y-1 pt-0.5">
                              <div className="flex items-center justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
                                <span>正在从 Google Drive 部署到 Colab 本地盘…</span>
                                <span className="font-mono-data tabular-nums">
                                  {fmtBytes(activeStageTask.downloaded_bytes)}{activeStageTask.total_bytes ? ` / ${fmtBytes(activeStageTask.total_bytes)}` : ''} ({Math.round(activeStageTask.progress)}%)
                                </span>
                              </div>
                              <progress
                                className="cms-progress"
                                aria-label={`拉取 ${req.filename} 到实例硬盘进度`}
                                max={100}
                                value={activeStageTask.status === 'queued' || !activeStageTask.total_bytes ? undefined : activeStageTask.progress}
                              />
                            </div>
                          )}
                          {!req.installed && req.source_note && <p className="m-0" style={{ color: 'var(--text-secondary)' }}>{req.source_note}</p>}
                          {!req.installed && (
                            <div className="grid grid-cols-1 gap-2 pt-1 sm:grid-cols-12">
                              <select aria-label={`${req.filename} 下载来源类型`} className="cms-select text-xs sm:col-span-3" value={d.mode} onChange={(e) => setDraftSources((p) => ({ ...p, [key]: { ...d, mode: e.target.value as ManualSourceKind } }))}>
                                <option value="huggingface">Hugging Face</option><option value="url">HTTPS 直链</option>
                              </select>
                              {d.mode === 'huggingface' ? (
                                <>
                                  <input type="text" aria-label={`${req.filename} HF 仓库`} className="cms-input font-mono-data text-xs sm:col-span-4" placeholder="owner/repo" value={d.repoId} onChange={(e) => setDraftSources((p) => ({ ...p, [key]: { ...d, repoId: e.target.value } }))} />
                                  <input type="text" aria-label={`${req.filename} 仓库内文件路径`} className="cms-input font-mono-data text-xs sm:col-span-5" placeholder="仓库内文件相对路径" value={d.repoFilename} onChange={(e) => setDraftSources((p) => ({ ...p, [key]: { ...d, repoFilename: e.target.value } }))} />
                                </>
                              ) : (
                                <input type="url" aria-label={`${req.filename} HTTPS 直链`} className="cms-input font-mono-data text-xs sm:col-span-9" placeholder="https://huggingface.co/.../resolve/main/..." value={d.url} onChange={(e) => setDraftSources((p) => ({ ...p, [key]: { ...d, url: e.target.value } }))} />
                              )}
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                )}
                {analysis.missing_count > 0 && (
                  <div className="cms-card-inset flex flex-col gap-2.5 p-3 sm:flex-row sm:items-center sm:justify-between">
                    <select aria-label="下载同时写入目录模型" className="cms-select flex-1 text-xs" value={saveToModelId} onChange={(e) => setSaveToModelId(e.target.value)}>
                      <option value="">仅当前运行时热下载，不修改目录模型配置</option>
                      {comfyCatalogModels.map((m) => <option key={m.id} value={m.id}>{m.display_name} ({m.id})</option>)}
                    </select>
                    <button type="button" className="cms-btn cms-btn-primary shrink-0" disabled={!canLaunch || bridgeUnavailable || downloadingBatch || missingItems.length === 0} onClick={() => void handleDownloadMissing()} data-testid="download-missing-models-btn">
                      <Download size={15} aria-hidden="true" /><span>{downloadingBatch ? '正在下发下载…' : `一键热下载缺失模型 (${missingItems.length})`}</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <div role="tabpanel" aria-labelledby={instTabId} className="space-y-3">
            {remoteState && remoteState.downloads.length > 0 && (
              <section className="space-y-1.5" aria-label="后台热下载任务列表">
                <h3 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>热下载任务队列 ({remoteState.downloads.length})</h3>
                <ul role="list" className="m-0 list-none space-y-1.5 p-0">
                  {remoteState.downloads.map((t: ComfyDownloadTaskDTO) => (
                    <li key={t.task_id} className="cms-card-inset space-y-1 p-2.5 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                          <span className={`cms-badge ${t.status === 'completed' ? 'cms-badge-success' : t.status === 'failed' ? 'cms-badge-danger' : 'cms-badge-info'}`}>
                            {t.status === 'completed' ? '已完成' : t.status === 'failed' ? '失败' : t.status === 'downloading' ? `${t.source === 'gdrive_stage' ? '拉取中' : '下载中'} ${Math.round(t.progress)}%` : '排队中'}
                          </span>
                          {t.source === 'gdrive_stage' && <span className="cms-badge cms-badge-warning">GDrive → 实例硬盘</span>}
                          <span className="cms-badge cms-badge-neutral font-mono-data">{t.target_subdir}</span>
                          <span className="font-mono-data break-all font-semibold" style={{ color: 'var(--text-primary)' }}>{t.filename}</span>
                        </div>
                        <span className="font-mono-data tabular-nums" style={{ color: 'var(--text-muted)' }}>{fmtBytes(t.downloaded_bytes)}{t.total_bytes ? ` / ${fmtBytes(t.total_bytes)}` : ''}</span>
                      </div>
                      {t.status !== 'failed' && <progress aria-label={`${t.filename} 传输进度`} className={`cms-progress ${t.status === 'completed' ? 'cms-progress-success' : ''}`} max={100} value={t.status === 'queued' || (t.status === 'downloading' && !t.total_bytes) ? undefined : t.progress} />}
                      {t.error && <p className="m-0 break-words" style={{ color: 'var(--danger-text)' }}>{t.error}</p>}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {canLaunch && !bridgeUnavailable && (
              <details className="cms-details" open={totalInstalled === 0}>
                <summary>手动补充权重到正在运行的 ComfyUI</summary>
                <form className="space-y-2 p-3" onSubmit={(e) => void handleManualDownload(e)}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>下载来源</span>
                    <div className="cms-segmented" role="group" aria-label="下载来源类型">
                      <button type="button" className="cms-segmented-btn" aria-pressed={manualSourceKind === 'huggingface'} onClick={() => setManualSourceKind('huggingface')}>Hugging Face</button>
                      <button type="button" className="cms-segmented-btn" aria-pressed={manualSourceKind === 'url'} onClick={() => setManualSourceKind('url')}>HTTPS 直链</button>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <select aria-label="目标目录" className="cms-select text-xs" value={manualSubdir} onChange={(e) => setManualSubdir(e.target.value as ComfyModelSubdir)}>
                      {SUBDIRS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                    </select>
                    <input type="text" required aria-label="保存文件名" className="cms-input font-mono-data text-xs" placeholder="保存文件名（如 qwen_image_vae.safetensors）" value={manualFilename} onChange={(e) => setManualFilename(e.target.value)} />
                  </div>
                  {manualSourceKind === 'huggingface' ? (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <input type="text" required aria-label="HF 仓库" className="cms-input font-mono-data text-xs" placeholder="HF 仓库：Comfy-Org/Qwen-Image_ComfyUI" value={manualRepoId} onChange={(e) => setManualRepoId(e.target.value)} />
                      <input type="text" aria-label="仓库内文件路径" className="cms-input font-mono-data text-xs" placeholder="仓库内文件路径（留空同保存文件名）" value={manualRepoFilename} onChange={(e) => setManualRepoFilename(e.target.value)} />
                    </div>
                  ) : (
                    <input type="url" required aria-label="公网 HTTPS 直链" className="cms-input font-mono-data text-xs" placeholder="https://huggingface.co/.../resolve/main/..." value={manualUrl} onChange={(e) => setManualUrl(e.target.value)} />
                  )}
                  <div className="flex justify-end">
                    <button type="submit" className="cms-btn cms-btn-primary cms-btn-sm" disabled={downloadingSingle}><Download size={13} aria-hidden="true" /><span>{downloadingSingle ? '提交中…' : '立即后台热下载'}</span></button>
                  </div>
                </form>
              </details>
            )}

            <section className="space-y-1.5" aria-label="实例已安装权重文件">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  实例已检测权重 ({totalInstalled} 个文件{remoteState?.models_disk_gb != null ? ` · 约 ${remoteState.models_disk_gb.toFixed(1)} GB` : ''})
                </h3>
                {totalInstalled > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    <span className="cms-badge cms-badge-success tabular-nums"><HardDrive size={11} aria-hidden="true" />实例硬盘 {totalLocalInstalled}</span>
                    {(totalGdriveInstalled > 0 || remoteState?.models_on_gdrive) && (
                      <span className={`cms-badge tabular-nums ${totalGdriveInstalled > 0 ? 'cms-badge-warning' : 'cms-badge-neutral'}`}><Cloud size={11} aria-hidden="true" />仅 GDrive {totalGdriveInstalled}</span>
                    )}
                  </div>
                )}
              </div>
              {loadingModels && !remoteState ? (
                <div className="cms-card-inset px-4 py-5 text-center text-xs" style={{ color: 'var(--text-muted)' }}>正在扫描远端 ComfyUI/models/* 目录…</div>
              ) : folderEntries.length === 0 ? (
                <div className="cms-card-inset px-4 py-5 text-center text-xs" style={{ color: 'var(--text-muted)' }}>暂未检测到已安装的模型文件。</div>
              ) : (
                <div className="space-y-1.5">
                  {folderEntries.map(([subdir, files]) => (
                    <div key={subdir} className="cms-card-inset p-2.5 text-xs">
                      <div className="mb-1 flex items-center justify-between"><span className="font-mono-data font-semibold" style={{ color: 'var(--text-primary)' }}>models/{subdir}</span><span className="cms-badge cms-badge-neutral tabular-nums">{files.length}</span></div>
                      <ul role="list" className="m-0 list-none space-y-1 p-0">
                        {files.map((f) => {
                          const isGdriveOnly = f.storage_location === 'gdrive';
                          const sKey = taskMatchKey(subdir, f.filename);
                          const stTask = activeStageTaskMap.get(sKey);
                          return (
                            <li key={`${subdir}-${f.filename}`} className="flex flex-wrap items-center justify-between gap-2 rounded px-2 py-1.5" style={{ backgroundColor: 'var(--bg-surface)' }}>
                              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                                {isGdriveOnly ? (
                                  <span className="cms-badge cms-badge-warning"><Cloud size={11} aria-hidden="true" />仅 GDrive</span>
                                ) : (
                                  <span className="cms-badge cms-badge-success"><HardDrive size={11} aria-hidden="true" />实例硬盘</span>
                                )}
                                <span className="font-mono-data min-w-0 break-all" style={{ color: 'var(--text-primary)' }}>{f.filename}</span>
                              </div>
                              <div className="flex shrink-0 items-center gap-2">
                                <span className="font-mono-data tabular-nums" style={{ color: 'var(--text-muted)' }}>{fmtBytes(f.size_bytes)}</span>
                                {isGdriveOnly && canLaunch && !bridgeUnavailable && (
                                  <button
                                    type="button"
                                    className="cms-btn cms-btn-secondary cms-btn-sm"
                                    disabled={stagingKeys.has(sKey) || stTask !== undefined}
                                    aria-label={`拉取到实例硬盘 ${f.filename}`}
                                    onClick={() => void handleStageItems([{ filename: f.filename, target_subdir: subdir as ComfyModelSubdir }])}
                                  >
                                    <HardDrive size={12} aria-hidden="true" />
                                    <span>{stTask ? `拉取中 ${Math.round(stTask.progress)}%` : stagingKeys.has(sKey) ? '提交中…' : '拉取到实例硬盘'}</span>
                                  </button>
                                )}
                              </div>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </ModalSheet>
  );
}
