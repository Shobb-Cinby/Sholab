import { useCallback, useEffect, useId, useMemo, useRef, useState, type ChangeEvent, type KeyboardEvent } from 'react';
import {
  AlertTriangle, ArrowDown, ArrowUp, Check, Code2, Download, ExternalLink, FileCode2,
  FolderSync, HardDrive, Loader2, Play, Plus, RefreshCw, Save, Sparkles, Terminal, Trash2, Upload,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { useStudioEventStream, type StudioSseMessage } from '../../hooks/useStudioEventStream';
import type {
  DriveMountStatus, GDriveSyncDir, NotebookCellDTO, NotebookCellExecutionDTO, NotebookCellKind,
  NotebookCellOutputDTO, NotebookCellType, RuntimeDTO, RuntimeNotebookDTO,
  RuntimeNotebookStateDTO, RuntimeOutputItemDTO,
} from '../../types/api';
import { GDrivePersistenceFields } from '../GDrivePersistenceFields';
import { ModalSheet } from '../ui/ModalSheet';
import type { OpenModelsDialogRequest } from '../../app/WorkspaceUIContext';
import { safeHttpOrRelativeUrl, safeHttpUrl } from '../../utils/safeUrl';

export interface NotebookWorkbenchViewProps {
  runtimes: RuntimeDTO[];
  isViewer?: boolean;
  canLaunch?: boolean;
  canReadFleet?: boolean;
  initialRuntimeId?: string | null;
  focusNonce?: number;
  onRefreshRuntimes?: () => Promise<void> | void;
  onGoToAssets?: () => void;
  onOpenModelsDialog?: (req?: OpenModelsDialogRequest) => void;
}

const CELL_KIND_OPTIONS: ReadonlyArray<{ value: NotebookCellKind; label: string }> = [
  { value: 'gdrive_mount', label: 'Google Drive 软链' },
  { value: 'env_setup', label: '环境与 GPU 初始化' },
  { value: 'comfyui', label: 'ComfyUI 服务' },
  { value: 'llm', label: 'LLM 推理服务' },
  { value: 'tts', label: 'TTS 语音服务' },
  { value: 'custom', label: '自定义脚本' },
];

const NB_SSE_EVENTS = [
  'runtime.notebook_updated', 'runtime.cell_started', 'runtime.cell_output', 'runtime.cell_finished',
  'runtime.drive_mounting', 'runtime.drive_auth_required', 'runtime.drive_mounted', 'runtime.drive_error',
  'runtime.output_synced', 'runtime.output_sync_warning', 'runtime.ready', 'runtime.status',
  'runtime.stopped', 'runtime.error', 'runtime.tunnel_reconnected',
] as const;

const DRIVE_BADGE: Record<DriveMountStatus, { label: string; cls: string }> = {
  disabled: { label: 'Drive 未启用', cls: 'cms-badge-neutral' },
  pending: { label: 'Drive 待挂载', cls: 'cms-badge-neutral' },
  mounting: { label: 'Drive 挂载中…', cls: 'cms-badge-info' },
  auth_required: { label: '需完成 Google 授权', cls: 'cms-badge-warning' },
  mounted: { label: 'Drive 已挂载', cls: 'cms-badge-success' },
  error: { label: 'Drive 挂载异常', cls: 'cms-badge-danger' },
};

const fmtSize = (b: number) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(1)} MB`);

export function NotebookWorkbenchView({
  runtimes, isViewer = false, canLaunch = true, canReadFleet = true, initialRuntimeId = null, focusNonce = 0,
  onRefreshRuntimes, onGoToAssets, onOpenModelsDialog,
}: NotebookWorkbenchViewProps) {
  const headingId = useId();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const consumedInitialRef = useRef<string | null>(null);
  const dirtyRef = useRef(false);
  const reqSeqRef = useRef(0);
  const hydratedTemplateIdRef = useRef<string | null>(null);
  const [targetKind, setTargetKind] = useState<'runtime' | 'template'>(() => (runtimes.some((r) => r.status === 'ready') ? 'runtime' : 'template'));
  const [selectedRuntimeId, setSelectedRuntimeId] = useState<string>('');
  const targetKindRef = useRef(targetKind);
  targetKindRef.current = targetKind;
  const selectedRuntimeIdRef = useRef(selectedRuntimeId);
  selectedRuntimeIdRef.current = selectedRuntimeId;
  const [templates, setTemplates] = useState<RuntimeNotebookDTO[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>('nb_builtin_studio_default');

  const [rtState, setRtState] = useState<RuntimeNotebookStateDTO | null>(null);
  const [cells, setCells] = useState<NotebookCellDTO[]>([]);
  const [gdriveEnabled, setGdriveEnabled] = useState(true);
  const [gdriveFolder, setGdriveFolder] = useState('ColabStudio');
  const [gdriveSyncDirs, setGdriveSyncDirs] = useState<GDriveSyncDir[]>(['outputs', 'workspace', 'comfy_user', 'models', 'hf_cache', 'custom_nodes']);
  const [syncOutputsToVps, setSyncOutputsToVps] = useState(true);
  const [outputs, setOutputs] = useState<RuntimeOutputItemDTO[]>([]);

  const [liveOutputs, setLiveOutputs] = useState<Record<string, NotebookCellOutputDTO[]>>({});
  const [runningCellId, setRunningCellId] = useState<string | null>(null);
  const [runningBatch, setRunningBatch] = useState(false);
  const [saving, setSaving] = useState(false);
  const [mountingDrive, setMountingDrive] = useState(false);
  const [confirmingDrive, setConfirmingDrive] = useState(false);
  const [syncingOutputs, setSyncingOutputs] = useState(false);
  const [dirty, setDirty] = useState(false);
  dirtyRef.current = dirty;
  const [notice, setNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [saveAsModalOpen, setSaveAsModalOpen] = useState(false);
  const [saveAsName, setSaveAsName] = useState('');
  const [saveAsDesc, setSaveAsDesc] = useState('');
  const [savingTemplate, setSavingTemplate] = useState(false);

  const activeRuntimes = useMemo(
    () => runtimes.filter((r) => r.status === 'ready' || r.status === 'bootstrapping' || r.status === 'provisioning'),
    [runtimes],
  );
  const currentRuntime = useMemo(
    () => activeRuntimes.find((r) => r.id === selectedRuntimeId) ?? null,
    [activeRuntimes, selectedRuntimeId],
  );

  useEffect(() => {
    if (!initialRuntimeId) return;
    const token = `${initialRuntimeId}:${focusNonce}`;
    if (consumedInitialRef.current !== token && runtimes.some((r) => r.id === initialRuntimeId)) {
      consumedInitialRef.current = token;
      setTargetKind('runtime');
      setSelectedRuntimeId(initialRuntimeId);
    }
  }, [initialRuntimeId, focusNonce, runtimes]);

  useEffect(() => {
    if (targetKind === 'runtime') {
      if (!selectedRuntimeId || !activeRuntimes.some((r) => r.id === selectedRuntimeId)) {
        const ready = activeRuntimes.find((r) => r.status === 'ready') ?? activeRuntimes[0];
        if (ready) setSelectedRuntimeId(ready.id);
      }
    }
  }, [targetKind, activeRuntimes, selectedRuntimeId]);

  const loadTemplates = useCallback(async () => {
    try {
      const list = await adminClient.listNotebooks();
      setTemplates(list);
      if (list.length > 0 && !list.some((t) => t.id === selectedTemplateId)) {
        setSelectedTemplateId(list[0].id);
      }
    } catch { /* ignore */ }
  }, [selectedTemplateId]);

  useEffect(() => { void loadTemplates(); }, [loadTemplates]);

  const loadRuntimeState = useCallback(async (rid: string, opts?: { preserveDirty?: boolean }) => {
    if (!rid) return;
    const seq = ++reqSeqRef.current;
    setErrorMsg(null);
    try {
      const [nbState, outRes] = await Promise.all([
        adminClient.getRuntimeNotebook(rid),
        adminClient.listRuntimeOutputs(rid).catch(() => null),
      ]);
      if (seq !== reqSeqRef.current || targetKindRef.current !== 'runtime' || selectedRuntimeIdRef.current !== rid) {
        return;
      }
      setRtState(nbState);
      if (!(opts?.preserveDirty && dirtyRef.current)) {
        setCells(nbState.cells);
        setGdriveEnabled(nbState.gdrive_enabled);
        setGdriveFolder(nbState.gdrive_folder || 'ColabStudio');
        setGdriveSyncDirs(nbState.gdrive_sync_dirs);
        setSyncOutputsToVps(nbState.sync_outputs_to_vps);
        setDirty(false);
      }
      if (outRes) setOutputs(outRes.items);

      const seeded: Record<string, NotebookCellOutputDTO[]> = {};
      for (const r of [...nbState.recent_runs].reverse()) {
        seeded[r.cell_id] = r.outputs;
      }
      setLiveOutputs((prev) => ({ ...prev, ...seeded }));
    } catch (err) {
      if (seq !== reqSeqRef.current || targetKindRef.current !== 'runtime' || selectedRuntimeIdRef.current !== rid) {
        return;
      }
      setErrorMsg(err instanceof AdminApiError ? err.message : '加载实例笔记本状态失败');
    }
  }, []);

  useEffect(() => {
    if (targetKind !== 'runtime' || !selectedRuntimeId) return;
    hydratedTemplateIdRef.current = null;
    setLiveOutputs({});
    setOutputs([]);
    void loadRuntimeState(selectedRuntimeId);
  }, [targetKind, selectedRuntimeId, loadRuntimeState]);

  useEffect(() => {
    if (targetKind !== 'template') return;
    reqSeqRef.current += 1;
    if (hydratedTemplateIdRef.current === selectedTemplateId) return;
    const tpl = templates.find((t) => t.id === selectedTemplateId);
    if (tpl) {
      hydratedTemplateIdRef.current = tpl.id;
      setRtState(null);
      setCells(tpl.cells);
      setGdriveEnabled(tpl.gdrive_enabled);
      setGdriveFolder(tpl.gdrive_folder);
      setGdriveSyncDirs(tpl.gdrive_sync_dirs);
      setSyncOutputsToVps(tpl.sync_outputs_to_vps);
      setDirty(false);
    }
  }, [targetKind, selectedTemplateId, templates]);

  const handleSse = useCallback((msg: StudioSseMessage) => {
    if (targetKind !== 'runtime' || !selectedRuntimeId) return;
    const d = msg.data;
    const payload = (d.payload && typeof d.payload === 'object' ? d.payload : d) as Record<string, unknown>;
    const rid = (typeof d.runtime_id === 'string' ? d.runtime_id : null) ?? (typeof payload.runtime_id === 'string' ? payload.runtime_id : null);
    if (rid !== selectedRuntimeId) return;
    const et = typeof d.event_type === 'string' ? d.event_type : msg.eventType;
    if (et === 'runtime.cell_started') {
      const cid = String(payload.cell_id ?? '');
      if (cid) {
        setRunningCellId(cid);
        setLiveOutputs((prev) => ({ ...prev, [cid]: [] }));
      }
    } else if (et === 'runtime.cell_output') {
      const cid = String(payload.cell_id ?? '');
      const out = payload.output as NotebookCellOutputDTO | undefined;
      if (cid && out) {
        setLiveOutputs((prev) => ({ ...prev, [cid]: [...(prev[cid] ?? []), out] }));
      }
    } else if (et === 'runtime.cell_finished') {
      setRunningCellId(null);
      void loadRuntimeState(selectedRuntimeId, { preserveDirty: true });
    } else if (et === 'runtime.drive_mounting' || et === 'runtime.drive_auth_required' || et === 'runtime.drive_mounted' || et === 'runtime.drive_error' || et === 'runtime.tunnel_reconnected' || et === 'runtime.ready') {
      void loadRuntimeState(selectedRuntimeId, { preserveDirty: true });
      void onRefreshRuntimes?.();
    } else if (et === 'runtime.output_synced') {
      const targetRid = selectedRuntimeId;
      void adminClient.listRuntimeOutputs(targetRid).then((r) => {
        if (targetKindRef.current === 'runtime' && selectedRuntimeIdRef.current === targetRid) {
          setOutputs(r.items);
        }
      }).catch(() => {});
    }
  }, [targetKind, selectedRuntimeId, loadRuntimeState, onRefreshRuntimes]);

  useStudioEventStream(NB_SSE_EVENTS, handleSse, canReadFleet);

  const canEdit = !isViewer && canLaunch;
  const runtimeReady = currentRuntime?.status === 'ready';

  const updateCell = (idx: number, patch: Partial<NotebookCellDTO>) => {
    setCells((prev) => prev.map((c, i) => (i === idx ? { ...c, ...patch } : c)));
    setDirty(true);
  };

  const moveCell = (idx: number, delta: -1 | 1) => {
    const nextIdx = idx + delta;
    if (nextIdx < 0 || nextIdx >= cells.length) return;
    setCells((prev) => {
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(nextIdx, 0, item);
      return copy;
    });
    setDirty(true);
  };

  const deleteCell = (idx: number) => {
    if (cells.length <= 1) return;
    setCells((prev) => prev.filter((_, i) => i !== idx));
    setDirty(true);
  };

  const addCell = (cellType: NotebookCellType) => {
    const id = `cell_${Date.now().toString(36).slice(-6)}`;
    const next: NotebookCellDTO = {
      id,
      title: cellType === 'markdown' ? '备注说明' : `自定义脚本 ${cells.length + 1}`,
      cell_type: cellType,
      kind: 'custom',
      enabled: cellType === 'code',
      code: cellType === 'markdown' ? '### 说明\n可在此记录运行笔记。' : "print('Hello from Colab Model Studio!')\n",
    };
    setCells((prev) => [...prev, next]);
    setDirty(true);
  };

  const handleCodeTabKey = (e: KeyboardEvent<HTMLTextAreaElement>, idx: number, curCode: string) => {
    if (e.key !== 'Tab') return;
    e.preventDefault();
    const ta = e.currentTarget;
    const start = ta.selectionStart ?? 0;
    const end = ta.selectionEnd ?? start;
    const updated = `${curCode.slice(0, start)}    ${curCode.slice(end)}`;
    updateCell(idx, { code: updated });
    window.requestAnimationFrame(() => {
      ta.selectionStart = ta.selectionEnd = start + 4;
    });
  };

  const handleSave = async (): Promise<boolean> => {
    if (!canEdit || saving) return false;
    setSaving(true); setErrorMsg(null); setNotice(null);
    try {
      if (targetKind === 'runtime' && selectedRuntimeId) {
        const updated = await adminClient.updateRuntimeNotebook(selectedRuntimeId, {
          cells, gdrive_enabled: gdriveEnabled, gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
          gdrive_sync_dirs: gdriveSyncDirs, sync_outputs_to_vps: syncOutputsToVps,
        });
        setRtState(updated);
        setCells(updated.cells);
        setDirty(false);
        setNotice('已保存实例脚本与持久化配置（并同步更新远端 studio_startup.ipynb）。');
        await onRefreshRuntimes?.();
        return true;
      } else if (targetKind === 'template' && selectedTemplateId) {
        await adminClient.updateNotebook(selectedTemplateId, {
          cells, gdrive_enabled: gdriveEnabled, gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
          gdrive_sync_dirs: gdriveSyncDirs, sync_outputs_to_vps: syncOutputsToVps,
        });
        await loadTemplates();
        setDirty(false);
        setNotice('已保存模板内容与 Google Drive 配置。');
        return true;
      }
      return false;
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '保存笔记本配置失败');
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleRunCell = async (cell: NotebookCellDTO) => {
    if (!canEdit || !selectedRuntimeId || !runtimeReady || runningCellId || runningBatch) return;
    setRunningCellId(cell.id); setErrorMsg(null); setNotice(null);
    setLiveOutputs((prev) => ({ ...prev, [cell.id]: [] }));
    try {
      if (dirty || !rtState?.cells.some((c) => c.id === cell.id)) {
        const savedOk = await handleSave();
        if (!savedOk) return;
      }
      const res: NotebookCellExecutionDTO = await adminClient.runRuntimeCell(selectedRuntimeId, cell.id, {
        code_override: cell.code, save_before_run: true,
      });
      setLiveOutputs((prev) => ({ ...prev, [cell.id]: res.outputs }));
      setNotice(res.status === 'succeeded' ? `Cell「${cell.title}」执行完成。` : `Cell「${cell.title}」执行异常：${res.error_message ?? '请查看输出'}`);
      await loadRuntimeState(selectedRuntimeId, { preserveDirty: true });
      await onRefreshRuntimes?.();
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '执行脚本单元失败');
    } finally {
      setRunningCellId(null);
    }
  };

  const handleRunSelected = async () => {
    if (!canEdit || !selectedRuntimeId || !runtimeReady || runningCellId || runningBatch) return;
    setRunningBatch(true); setErrorMsg(null); setNotice(null);
    try {
      if (dirty) {
        const savedOk = await handleSave();
        if (!savedOk) return;
      }
      const runs = await adminClient.runRuntimeSelectedCells(selectedRuntimeId, { stop_on_error: true });
      const nextMap: Record<string, NotebookCellOutputDTO[]> = {};
      for (const r of runs) nextMap[r.cell_id] = r.outputs;
      setLiveOutputs((prev) => ({ ...prev, ...nextMap }));
      const failed = runs.find((r) => r.status === 'failed');
      setNotice(failed ? `在「${failed.cell_title}」处中断执行` : `已顺序执行完成 ${runs.length} 个已勾选 Cell。`);
      await loadRuntimeState(selectedRuntimeId, { preserveDirty: true });
      await onRefreshRuntimes?.();
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '批量运行脚本失败');
    } finally {
      setRunningBatch(false);
    }
  };

  const handleMountDrive = async () => {
    if (!canEdit || !selectedRuntimeId || !runtimeReady || mountingDrive) return;
    setMountingDrive(true); setErrorMsg(null); setNotice(null);
    try {
      const rt = await adminClient.mountRuntimeDrive(selectedRuntimeId, {
        gdrive_folder: gdriveFolder.trim() || 'ColabStudio', gdrive_sync_dirs: gdriveSyncDirs,
      });
      await loadRuntimeState(selectedRuntimeId);
      await onRefreshRuntimes?.();
      setNotice(rt.drive_mount_status === 'mounted'
        ? `已挂载并软链至 MyDrive/${rt.gdrive_folder ?? gdriveFolder}`
        : rt.drive_mount_status === 'auth_required'
          ? '请先点击下方 Google 授权链接完成一次性授权，然后点“我已完成授权”。'
          : '已触发 Google Drive 挂载流程。');
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '挂载 Google Drive 失败');
    } finally {
      setMountingDrive(false);
    }
  };

  const handleConfirmDriveAuth = async () => {
    if (!canEdit || !selectedRuntimeId || confirmingDrive) return;
    setConfirmingDrive(true); setErrorMsg(null); setNotice('已提交授权确认，正在挂载 Google Drive…');
    try {
      const rt = await adminClient.confirmRuntimeDriveAuth(selectedRuntimeId);
      await loadRuntimeState(selectedRuntimeId);
      await onRefreshRuntimes?.();
      setNotice(
        rt.drive_mount_status === 'mounted'
          ? 'Google Drive 授权确认成功，目录软链已生效！'
          : rt.drive_mount_status === 'mounting'
            ? '已收到授权确认，后台正在挂载 Google Drive 并建立目录软链（完成后自动更新）。'
            : '已提交授权确认，若仍提示待授权请确认已在 Google 授权页点击允许。',
      );
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '确认 Google Drive 授权失败');
    } finally {
      setConfirmingDrive(false);
    }
  };

  const handleSyncOutputsNow = async () => {
    if (!canEdit || !selectedRuntimeId || !runtimeReady || syncingOutputs) return;
    setSyncingOutputs(true); setErrorMsg(null);
    try {
      const res = await adminClient.syncRuntimeOutputsNow(selectedRuntimeId);
      await loadRuntimeState(selectedRuntimeId);
      setNotice(res.synced_count > 0 ? `成功新同步 ${res.synced_count} 个产出文件到 VPS 资产库。` : '当前暂无新的未同步产出文件。');
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '同步产出文件失败');
    } finally {
      setSyncingOutputs(false);
    }
  };

  const handleIpynbImport = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file || !canEdit) return;
    setErrorMsg(null);
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
      const name = file.name.replace(/\.ipynb$/i, '').slice(0, 120) || '导入笔记本';
      const created = await adminClient.importNotebookIpynb({
        name, ipynb: parsed, gdrive_enabled: gdriveEnabled,
        gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
        gdrive_sync_dirs: gdriveSyncDirs, sync_outputs_to_vps: syncOutputsToVps,
      });
      await loadTemplates();
      if (targetKind === 'runtime' && selectedRuntimeId) {
        setCells(created.cells);
        setDirty(true);
        setNotice(`已导入 ${file.name} 到模板库「${created.name}」并载入当前实例编辑器（请点击“保存”应用）。`);
      } else {
        setTargetKind('template');
        setSelectedTemplateId(created.id);
        setNotice(`已导入 .ipynb 模板「${created.name}」。`);
      }
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '解析或导入 .ipynb 文件失败，请检查文件格式');
    }
  };

  const handleSaveAsTemplate = async () => {
    if (!saveAsName.trim() || !canEdit || savingTemplate) return;
    setSavingTemplate(true);
    setErrorMsg(null);
    try {
      const created = await adminClient.createNotebook({
        name: saveAsName.trim(), description: saveAsDesc.trim(),
        gdrive_enabled: gdriveEnabled, gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
        gdrive_sync_dirs: gdriveSyncDirs, sync_outputs_to_vps: syncOutputsToVps, cells,
      });
      if (targetKind === 'template') {
        hydratedTemplateIdRef.current = created.id;
        setSelectedTemplateId(created.id);
        setDirty(false);
      }
      setSaveAsModalOpen(false); setSaveAsName(''); setSaveAsDesc('');
      await loadTemplates();
      setNotice(`已将当前脚本另存为模板「${created.name}」。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '另存为模板失败');
    } finally {
      setSavingTemplate(false);
    }
  };

  const driveMeta = rtState ? DRIVE_BADGE[rtState.drive_mount_status] : null;
  const exportTemplateId = targetKind === 'template' ? selectedTemplateId : (rtState?.notebook_id || 'nb_builtin_studio_default');

  const handleExportIpynb = () => {
    if (targetKind === 'template' && !dirty && selectedTemplateId) {
      window.location.assign(adminClient.exportNotebookIpynbUrl(selectedTemplateId));
      return;
    }
    const ipynb = {
      nbformat: 4,
      nbformat_minor: 5,
      metadata: {
        colab_model_studio: {
          ...(targetKind === 'runtime' && selectedRuntimeId ? { runtime_id: selectedRuntimeId } : {}),
          notebook_id: exportTemplateId,
          gdrive_enabled: gdriveEnabled,
          gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
          gdrive_sync_dirs: gdriveSyncDirs,
          sync_outputs_to_vps: syncOutputsToVps,
        },
        kernelspec: { name: 'python3', display_name: 'Python 3' },
        language_info: { name: 'python' },
      },
      cells: cells.map((c) => ({
        id: c.id,
        cell_type: c.cell_type === 'markdown' ? 'markdown' : 'code',
        metadata: { title: c.title, kind: c.kind, enabled: c.enabled },
        source: c.code.split('\n').map((line, i, arr) => (i < arr.length - 1 ? `${line}\n` : line)),
        ...(c.cell_type === 'markdown' ? {} : { execution_count: null, outputs: [] }),
      })),
    };
    const blob = new Blob([JSON.stringify(ipynb, null, 2)], { type: 'application/x-ipynb+json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const baseName = targetKind === 'runtime'
      ? `runtime_${(currentRuntime?.label || selectedRuntimeId || 'notebook').replace(/[^a-zA-Z0-9_-]/g, '_')}`
      : exportTemplateId;
    a.download = `${baseName}.ipynb`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="min-w-0 space-y-4">
      <div className="cms-card flex flex-col gap-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2">
            <FileCode2 size={18} strokeWidth={1.75} aria-hidden="true" />
            <h2 id={headingId} className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
              在线笔记本脚本工作台
            </h2>
            {dirty && <span className="cms-badge cms-badge-warning">未保存修改</span>}
          </div>

          <div role="group" aria-label="工作台编辑模式" className="cms-segmented">
            <button
              type="button"
              aria-pressed={targetKind === 'runtime'}
              className="cms-segmented-btn"
              onClick={() => setTargetKind('runtime')}
            >
              <span>实时实例脚本 ({activeRuntimes.length})</span>
            </button>
            <button
              type="button"
              aria-pressed={targetKind === 'template'}
              className="cms-segmented-btn"
              onClick={() => setTargetKind('template')}
            >
              <span>模板库 ({templates.length})</span>
            </button>
          </div>
        </div>

        <div className="flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
          {targetKind === 'runtime' ? (
            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
              <label htmlFor="nb-runtime-select" className="text-xs font-semibold shrink-0" style={{ color: 'var(--text-secondary)' }}>目标实例</label>
              <select
                id="nb-runtime-select"
                className="cms-input min-w-[220px] max-w-full flex-1 sm:flex-initial"
                value={selectedRuntimeId}
                onChange={(e) => setSelectedRuntimeId(e.target.value)}
              >
                {activeRuntimes.length === 0 && <option value="">暂无运行中的实例</option>}
                {activeRuntimes.map((rt) => (
                  <option key={rt.id} value={rt.id}>
                    {(rt.label || rt.id.slice(0, 8))} · {rt.gpu_type} ({rt.status === 'ready' ? '就绪' : rt.status})
                  </option>
                ))}
              </select>
              {driveMeta && <span className={`cms-badge ${driveMeta.cls}`}>{driveMeta.label}</span>}
              {currentRuntime?.ssh_available === false && (
                <span className="cms-badge cms-badge-info">仅内核接管模式（无 /colab/ssh）</span>
              )}
            </div>
          ) : (
            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
              <label htmlFor="nb-template-select" className="text-xs font-semibold shrink-0" style={{ color: 'var(--text-secondary)' }}>选择模板</label>
              <select
                id="nb-template-select"
                className="cms-input min-w-[220px] max-w-full flex-1 sm:flex-initial"
                value={selectedTemplateId}
                onChange={(e) => setSelectedTemplateId(e.target.value)}
              >
                {templates.map((t) => (
                  <option key={t.id} value={t.id}>{t.name}{t.is_builtin ? ' [内置]' : ''}</option>
                ))}
              </select>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <input ref={fileInputRef} type="file" accept=".ipynb,application/json" className="hidden" onChange={(e) => void handleIpynbImport(e)} />
            {canEdit && (
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => fileInputRef.current?.click()}>
                <Upload size={13} aria-hidden="true" /><span>导入 .ipynb</span>
              </button>
            )}
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              onClick={handleExportIpynb}
            >
              <Download size={13} aria-hidden="true" /><span>导出 .ipynb</span>
            </button>
            {targetKind === 'runtime' && currentRuntime && currentRuntime.status === 'ready' && currentRuntime.comfy_local_port != null && onOpenModelsDialog && (
              <button
                type="button"
                className="cms-btn cms-btn-secondary cms-btn-sm"
                data-testid="notebook-open-models-btn"
                onClick={() => onOpenModelsDialog({ runtime: currentRuntime })}
              >
                <HardDrive size={13} aria-hidden="true" /><span>模型与缺模补齐</span>
              </button>
            )}
            {(() => {
              const safeColabUrl = safeHttpUrl(rtState?.colab_web_url);
              return safeColabUrl ? (
                <a
                  href={safeColabUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="cms-btn cms-btn-secondary cms-btn-sm no-underline"
                >
                  <ExternalLink size={13} aria-hidden="true" /><span>官方 Colab 打开</span>
                </a>
              ) : null;
            })()}
            {canEdit && (
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => setSaveAsModalOpen(true)}>
                <Sparkles size={13} aria-hidden="true" /><span>另存为模板</span>
              </button>
            )}
            {canEdit && (
              <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={saving || (targetKind === 'runtime' && !selectedRuntimeId)} onClick={() => void handleSave()}>
                <Save size={13} aria-hidden="true" /><span>{saving ? '保存中…' : '保存更改'}</span>
              </button>
            )}
          </div>
        </div>

        {notice && <div role="status" className="rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>{notice}</div>}
        {errorMsg && <div role="alert" className="rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>{errorMsg}</div>}

        {(() => {
          const safeDriveUrl = safeHttpUrl(rtState?.drive_auth_url);
          if (targetKind !== 'runtime' || rtState?.drive_mount_status !== 'auth_required' || !safeDriveUrl) return null;
          return (
            <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-lg p-3 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
              <div className="flex min-w-0 flex-1 items-center gap-2">
                <AlertTriangle size={15} className="shrink-0" aria-hidden="true" />
                <span className="break-words">该会话首次挂载 Google Drive 需要完成一次性 OAuth 授权：请先打开授权页同意访问，再点击右侧按钮继续。</span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a href={safeDriveUrl} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                  <ExternalLink size={13} aria-hidden="true" /><span>打开 Google 授权页</span>
                </a>
                <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={confirmingDrive} onClick={() => void handleConfirmDriveAuth()}>
                  {confirmingDrive ? <Loader2 size={13} className="animate-spin" aria-hidden="true" /> : <Check size={13} aria-hidden="true" />}
                  <span>{confirmingDrive ? '确认挂载中…' : '我已完成授权，继续挂载'}</span>
                </button>
              </div>
            </div>
          );
        })()}

        {targetKind === 'runtime' && rtState?.drive_mount_status === 'mounting' && (
          <div role="status" aria-live="polite" className="flex items-center gap-2 rounded-lg p-3 text-xs" style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', border: '1px solid var(--accent-soft-border)' }}>
            <Loader2 size={14} className="shrink-0 animate-spin" aria-hidden="true" />
            <span className="break-words">Google Drive 授权已确认，正在挂载并建立目录软链（若初始化 Cell 正在运行将自动排队完成）…</span>
          </div>
        )}

        <GDrivePersistenceFields
          gdriveEnabled={gdriveEnabled}
          onGdriveEnabledChange={(v) => { setGdriveEnabled(v); setDirty(true); }}
          gdriveFolder={gdriveFolder}
          onGdriveFolderChange={(v) => { setGdriveFolder(v); setDirty(true); }}
          gdriveSyncDirs={gdriveSyncDirs}
          onGdriveSyncDirsChange={(v) => { setGdriveSyncDirs(v); setDirty(true); }}
          syncOutputsToVps={syncOutputsToVps}
          onSyncOutputsToVpsChange={(v) => { setSyncOutputsToVps(v); setDirty(true); }}
          compact
        />

        {targetKind === 'runtime' && selectedRuntimeId && (
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap items-center gap-2">
              {canEdit && (
                <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={!runtimeReady || runningBatch || Boolean(runningCellId)} onClick={() => void handleRunSelected()}>
                  {runningBatch ? <Loader2 size={13} className="animate-spin" aria-hidden="true" /> : <Play size={13} aria-hidden="true" />}
                  <span>{runningBatch ? '顺序执行中…' : '运行已勾选 Cells'}</span>
                </button>
              )}
              {canEdit && gdriveEnabled && (
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={!runtimeReady || mountingDrive} onClick={() => void handleMountDrive()}>
                  <HardDrive size={13} aria-hidden="true" /><span>{mountingDrive ? '挂载中…' : '立即挂载 / 重新软链 Drive'}</span>
                </button>
              )}
              {canEdit && (
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={!runtimeReady || syncingOutputs} onClick={() => void handleSyncOutputsNow()}>
                  <FolderSync size={13} className={syncingOutputs ? 'animate-spin' : undefined} aria-hidden="true" />
                  <span>{syncingOutputs ? '同步中…' : '立即同步产出到 VPS'}</span>
                </button>
              )}
            </div>
            <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => void loadRuntimeState(selectedRuntimeId)}>
              <RefreshCw size={13} aria-hidden="true" /><span>刷新状态</span>
            </button>
          </div>
        )}
      </div>

      {targetKind === 'runtime' && activeRuntimes.length === 0 ? (
        <div className="cms-card p-8 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
          当前没有活跃 GPU 实例。你可以切换上方到 <strong>模板库</strong> 预先定制笔记本脚本与 Google Drive 文件夹，或先启动/接管一个 Colab 实例。
        </div>
      ) : (
        <div className="space-y-3">
          {cells.map((cell, idx) => {
            const cellOuts = liveOutputs[cell.id] ?? [];
            const isRunning = runningCellId === cell.id;
            return (
              <article key={cell.id} className="cms-card space-y-2.5 p-3.5 sm:p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                    <label className="flex cursor-pointer items-center gap-1.5 text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                      <input
                        type="checkbox"
                        checked={cell.enabled}
                        disabled={!canEdit}
                        onChange={(e) => updateCell(idx, { enabled: e.target.checked })}
                        aria-label={`启用 ${cell.title}`}
                      />
                      <span>启用</span>
                    </label>
                    <input
                      type="text"
                      className="cms-input min-w-[180px] flex-1 text-xs font-semibold"
                      value={cell.title}
                      disabled={!canEdit}
                      aria-label="Cell 标题"
                      onChange={(e) => updateCell(idx, { title: e.target.value })}
                    />
                    <select
                      className="cms-input text-xs"
                      value={cell.kind}
                      disabled={!canEdit}
                      aria-label="Cell 类型角色"
                      onChange={(e) => updateCell(idx, { kind: e.target.value as NotebookCellKind })}
                    >
                      {CELL_KIND_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
                    </select>
                    <span className="cms-badge cms-badge-neutral font-mono-data">{cell.cell_type}</span>
                  </div>

                  <div className="flex items-center gap-1">
                    {canEdit && (
                      <>
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" disabled={idx === 0} title="上移" aria-label="上移 Cell" onClick={() => moveCell(idx, -1)}><ArrowUp size={13} /></button>
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" disabled={idx === cells.length - 1} title="下移" aria-label="下移 Cell" onClick={() => moveCell(idx, 1)}><ArrowDown size={13} /></button>
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" disabled={cells.length <= 1} title="删除" aria-label="删除 Cell" onClick={() => deleteCell(idx)}><Trash2 size={13} /></button>
                      </>
                    )}
                    {targetKind === 'runtime' && cell.cell_type === 'code' && canEdit && (
                      <button
                        type="button"
                        className="cms-btn cms-btn-primary cms-btn-sm"
                        disabled={!runtimeReady || Boolean(runningCellId) || runningBatch}
                        onClick={() => void handleRunCell(cell)}
                        data-testid={`run-cell-${cell.id}`}
                      >
                        {isRunning ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}
                        <span>{isRunning ? '运行中…' : '运行此 Cell'}</span>
                      </button>
                    )}
                  </div>
                </div>

                <textarea
                  className="cms-input font-mono-data w-full resize-y text-xs leading-relaxed"
                  rows={Math.min(18, Math.max(3, cell.code.split('\n').length + 1))}
                  value={cell.code}
                  readOnly={!canEdit}
                  spellCheck={false}
                  aria-label={`${cell.title} 脚本代码`}
                  onChange={(e) => updateCell(idx, { code: e.target.value })}
                  onKeyDown={(e) => handleCodeTabKey(e, idx, cell.code)}
                />

                {cellOuts.length > 0 && (
                  <div className="cms-terminal cms-scroll max-h-72 overflow-y-auto rounded-lg p-3 font-mono-data text-xs" style={{ overscrollBehavior: 'contain' }}>
                    <div className="mb-1.5 flex items-center gap-1.5 text-[11px]" style={{ color: 'var(--text-terminal-muted)' }}>
                      <Terminal size={12} aria-hidden="true" /><span>实时内核输出</span>
                    </div>
                    {cellOuts.map((o, oIdx) => (
                      <div key={oIdx} className="space-y-1">
                        {o.text && (
                          <pre className="m-0 whitespace-pre-wrap break-words" style={{ color: o.name === 'stderr' ? '#fcd34d' : 'var(--text-terminal)' }}>
                            {o.text}
                          </pre>
                        )}
                        {o.image_data_url && (
                          <img src={o.image_data_url} alt={`Cell ${cell.title} output ${oIdx + 1}`} className="my-1.5 max-h-64 rounded border border-white/10" />
                        )}
                        {o.output_type === 'error' && (
                          <pre className="m-0 whitespace-pre-wrap break-words text-[#fda4af]">
                            {o.traceback.length > 0 ? o.traceback.join('\n') : `${o.ename ?? 'Error'}: ${o.evalue ?? ''}`}
                          </pre>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </article>
            );
          })}

          {canEdit && (
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => addCell('code')}>
                <Plus size={14} aria-hidden="true" /><span>添加 Python 代码 Cell</span>
              </button>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => addCell('markdown')}>
                <Code2 size={14} aria-hidden="true" /><span>添加 Markdown 说明 Cell</span>
              </button>
            </div>
          )}
        </div>
      )}

      {targetKind === 'runtime' && outputs.length > 0 && (
        <section className="cms-card space-y-2.5 p-4" aria-label="实时同步到 VPS 的实例产出">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
              <FolderSync size={15} aria-hidden="true" />
              <span>实时同步产出 ({outputs.length})</span>
            </div>
            {onGoToAssets && (
              <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={onGoToAssets}>
                前往资产库查看全部 →
              </button>
            )}
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {outputs.slice(0, 12).map((item) => (
              <div key={`${item.rel_path}-${item.mtime}`} className="cms-card-inset flex items-center justify-between gap-2 p-2.5 text-xs">
                <div className="min-w-0 flex-1">
                  <div className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{item.filename}</div>
                  <div className="font-mono-data truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    {fmtSize(item.size_bytes)}{item.gdrive_path ? ` · ${item.gdrive_path}` : ''}
                  </div>
                </div>
                {(() => {
                  const safeSyncedUrl = safeHttpOrRelativeUrl(item.synced_asset_url);
                  return safeSyncedUrl ? (
                    <a href={safeSyncedUrl} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0 no-underline">
                      查看
                    </a>
                  ) : null;
                })()}
              </div>
            ))}
          </div>
        </section>
      )}

      <ModalSheet
        open={saveAsModalOpen}
        title="另存为笔记本模板"
        size="default"
        busy={savingTemplate}
        onClose={() => { if (!savingTemplate) setSaveAsModalOpen(false); }}
        footer={(
          <>
            <button type="button" className="cms-btn cms-btn-secondary" disabled={savingTemplate} onClick={() => setSaveAsModalOpen(false)}>取消</button>
            <button type="button" className="cms-btn cms-btn-primary" disabled={savingTemplate || !saveAsName.trim()} onClick={() => void handleSaveAsTemplate()}>
              {savingTemplate ? '保存中…' : '保存模板'}
            </button>
          </>
        )}
      >
        <div className="space-y-3 text-sm">
          <div className="flex flex-col gap-1">
            <label htmlFor="nb-save-as-name" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>模板名称</label>
            <input id="nb-save-as-name" type="text" className="cms-input" maxLength={120} value={saveAsName} onChange={(e) => setSaveAsName(e.target.value)} placeholder="例如：我的 ComfyUI + Drive 自动化模板" />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="nb-save-as-desc" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>描述（可选）</label>
            <input id="nb-save-as-desc" type="text" className="cms-input" maxLength={600} value={saveAsDesc} onChange={(e) => setSaveAsDesc(e.target.value)} />
          </div>
        </div>
      </ModalSheet>
    </div>
  );
}
