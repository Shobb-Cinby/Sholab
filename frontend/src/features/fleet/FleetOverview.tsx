import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import {
  AlertTriangle, Cpu, FileCode2, Pause, Play, Plus, RefreshCw, Sparkles, Terminal, Trash2, Zap,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import type { LauncherPreset } from '../../components/GpuLauncherDialog';
import { useStudioEventStream, type StudioSseMessage } from '../../hooks/useStudioEventStream';
import type { CatalogResponseDTO, EventRecordDTO, GpuType, ModelSpecDTO, QuotaUsageDTO, RuntimeDTO } from '../../types/api';
import { FleetKpiRow } from './FleetKpiRow';
import { FleetPoolMixCard } from './FleetPoolMixCard';
import { OrphanInlineBanner } from './OrphanInlineBanner';
import { hasComfyCapability, hasLlmCapability, isRuntimeActive } from './poolUtils';
import { RuntimeCard } from './RuntimeCard';
import { RuntimeInspectorDrawer } from './RuntimeInspectorDrawer';

export interface FleetOverviewProps {
  runtimes: RuntimeDTO[];
  quota: QuotaUsageDTO | null;
  catalog: CatalogResponseDTO | null;
  pendingTrackerCount: number;
  maxSlots: number;
  loading: boolean;
  canLaunch: boolean;
  canStop: boolean;
  canUsePlayground: boolean;
  canManageSettings: boolean;
  onOpenLauncher: (preset?: LauncherPreset | null) => void;
  onOpenModelsDialog: (rt: RuntimeDTO) => void;
  onOpenLlmApiDialog: (rt: RuntimeDTO) => void;
  onOpenNotebook: (rt: RuntimeDTO) => void;
  onCloneSwitchMode: (rt: RuntimeDTO) => void;
  onEditRelaunch: (rt: RuntimeDTO) => void;
  onRefresh: () => Promise<void> | void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string, durationMs?: number) => void;
}

type PoolFilter = 'all' | 'active' | 'llm' | 'comfyui' | 'notebook' | 'inactive';
type LogScope = 'all' | 'runtime' | 'workflow';

const MAX_SSE_LOGS = 120;
const SINGLE_SHAPE_HIGH_MEM = new Set<GpuType>(['L4', 'G4', 'H100']);
const SSE_TYPES = [
  'message', 'event', 'runtime.launched', 'runtime.status', 'runtime.progress', 'runtime.provision_retrying',
  'runtime.ready', 'runtime.stopping', 'runtime.stopped', 'runtime.deleted', 'runtime.pruned',
  'runtime.error', 'runtime.tunnel_reconnected', 'runtime.respawning', 'runtime.respawned',
  'runtime.respawn_halted', 'runtime.model_download_started', 'runtime.created', 'runtime.updated',
  'runtime.notebook_updated', 'runtime.cell_started', 'runtime.cell_output', 'runtime.cell_finished',
  'runtime.drive_mounting', 'runtime.drive_auth_required', 'runtime.drive_mounted', 'runtime.drive_synced', 'runtime.drive_error',
  'runtime.output_synced', 'runtime.output_sync_warning', 'runtime.log', 'runtime.reaped',
  'job.created', 'job.started', 'job.updated', 'job.progress', 'job.succeeded', 'job.failed', 'job.canceled',
  'api_key.created', 'api_key.updated', 'api_key.revoked', 'api_key.deleted', 'api_key.pruned', 'settings.updated', 'catalog.updated',
  'orphan.detected', 'orphan.reaped', 'emergency.stop',
  'workflow_run.started', 'workflow_run.step_updated', 'workflow_run.completed', 'workflow_run.failed', 'workflow_run.canceled',
  'asset.created', 'asset.deleted',
];

const fmtTime = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString('zh-CN', { hour12: false });
};

const evtTone = (t: string) => (
  /error|failed|halted|stop|deleted/i.test(t)
    ? '#fca5a5'
    : /orphan|respawn|retrying|canceled/i.test(t)
      ? '#fcd34d'
      : /ready|succeeded|completed|launched|created/i.test(t)
        ? '#6ee7b7'
        : '#93abff'
);

export function FleetOverview({
  runtimes, quota, catalog, pendingTrackerCount, maxSlots, loading,
  canLaunch, canStop, canUsePlayground, canManageSettings,
  onOpenLauncher, onOpenModelsDialog, onOpenLlmApiDialog, onOpenNotebook, onCloneSwitchMode, onEditRelaunch,
  onRefresh, onNotify,
}: FleetOverviewProps) {
  const navigate = useNavigate();
  const [filter, setFilter] = useState<PoolFilter>('all');
  const [logScope, setLogScope] = useState<LogScope>('all');
  const [countdowns, setCountdowns] = useState<Record<string, number>>({});
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [inspectRuntimeId, setInspectRuntimeId] = useState<string | null>(null);
  const [stopTarget, setStopTarget] = useState<RuntimeDTO | null>(null);

  const [stopping, setStopping] = useState(false);
  const [retryingId, setRetryingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [pruning, setPruning] = useState(false);
  const [confirmingDriveIds, setConfirmingDriveIds] = useState<Record<string, boolean>>({});
  const [mountingDriveIds, setMountingDriveIds] = useState<Record<string, boolean>>({});
  const [syncingDriveIds, setSyncingDriveIds] = useState<Record<string, boolean>>({});

  const [paused, setPaused] = useState(false);
  const [events, setEvents] = useState<EventRecordDTO[]>([]);
  const pausedRef = useRef(false);
  pausedRef.current = paused;

  // Live SSE terminal buffer (QueryCache syncing is already handled globally by RealtimeSyncProvider)
  const handleSse = useCallback((msg: StudioSseMessage) => {
    if (pausedRef.current) return;
    const d = msg.data;
    const eventType = typeof d.event_type === 'string' ? d.event_type : msg.eventType;
    if (!eventType || eventType === 'runtime.telemetry') return;
    const rec: EventRecordDTO = {
      id: typeof d.id === 'number' ? d.id : Date.now(),
      event_type: eventType,
      runtime_id: typeof d.runtime_id === 'string' ? d.runtime_id : null,
      job_id: typeof d.job_id === 'string' ? d.job_id : null,
      payload: (d.payload && typeof d.payload === 'object' ? d.payload : d) as Record<string, unknown>,
      created_at: typeof d.created_at === 'string' ? d.created_at : msg.receivedAt,
    };
    setEvents((prev) => (
      typeof d.id === 'number' && prev.some((x) => x.id === rec.id)
        ? prev
        : [rec, ...prev].slice(0, MAX_SSE_LOGS)
    ));
  }, []);
  const sseStatus = useStudioEventStream(SSE_TYPES, handleSse);

  const modelMap = useMemo(() => {
    const m = new Map<string, ModelSpecDTO>();
    for (const spec of catalog?.models ?? []) m.set(spec.id, spec);
    return m;
  }, [catalog]);

  // Live 1s clock for startup elapsed timers & retry countdowns
  const hasLiveStartupClock = useMemo(
    () => runtimes.some((r) => r.status === 'provisioning' || r.status === 'bootstrapping'),
    [runtimes],
  );
  useEffect(() => {
    if (!hasLiveStartupClock) return;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [hasLiveStartupClock]);

  // Live countdown for idle auto-reap
  useEffect(() => {
    const next: Record<string, number> = {};
    for (const rt of runtimes) {
      if (rt.idle_remaining_sec != null) next[rt.id] = rt.idle_remaining_sec;
    }
    setCountdowns(next);
  }, [runtimes]);

  useEffect(() => {
    if (!runtimes.some((r) => r.status === 'ready' && r.idle_remaining_sec != null)) return;
    const timer = window.setInterval(() => {
      setCountdowns((prev) => {
        const next = { ...prev };
        let changed = false;
        for (const r of runtimes) {
          if (r.status === 'ready' && typeof next[r.id] === 'number' && next[r.id] > 0) {
            next[r.id] -= 1;
            changed = true;
          }
        }
        return changed ? next : prev;
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [runtimes]);

  // Pool role counts
  const counts = useMemo(() => {
    let active = 0;
    let llm = 0;
    let comfyui = 0;
    let notebook = 0;
    let inactive = 0;
    for (const r of runtimes) {
      const act = isRuntimeActive(r.status);
      if (act) active += 1;
      if (r.status === 'stopped' || r.status === 'error') inactive += 1;
      if (hasLlmCapability(r, modelMap)) llm += 1;
      if (hasComfyCapability(r, modelMap)) comfyui += 1;
      if (r.launch_mode === 'notebook') notebook += 1;
    }
    return { active, llm, comfyui, notebook, inactive };
  }, [runtimes, modelMap]);

  const filtered = useMemo(() => {
    if (filter === 'active') return runtimes.filter((r) => isRuntimeActive(r.status));
    if (filter === 'llm') return runtimes.filter((r) => hasLlmCapability(r, modelMap));
    if (filter === 'comfyui') return runtimes.filter((r) => hasComfyCapability(r, modelMap));
    if (filter === 'notebook') return runtimes.filter((r) => r.launch_mode === 'notebook');
    if (filter === 'inactive') return runtimes.filter((r) => r.status === 'stopped' || r.status === 'error');
    return runtimes;
  }, [runtimes, filter, modelMap]);

  const filteredEvents = useMemo(() => {
    if (logScope === 'runtime') return events.filter((e) => e.event_type.startsWith('runtime.') || e.event_type.startsWith('orphan.'));
    if (logScope === 'workflow') return events.filter((e) => e.event_type.startsWith('workflow') || e.event_type.startsWith('job.'));
    return events;
  }, [events, logScope]);

  const inspectRuntime = useMemo(
    () => (inspectRuntimeId ? (runtimes.find((r) => r.id === inspectRuntimeId) ?? null) : null),
    [inspectRuntimeId, runtimes],
  );

  // Pick a sensible default LLM model from catalog for the one-click empty state card
  const defaultLlmModelId = useMemo(() => {
    const models = catalog?.models ?? [];
    const l4Chat = models.find((m) => (m.engine === 'llm' || m.kind === 'chat') && m.compatible_gpus.includes('L4'));
    return l4Chat?.id ?? models.find((m) => m.engine === 'llm' || m.kind === 'chat')?.id;
  }, [catalog]);

  const copyText = useCallback((key: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((p) => (p === key ? null : p)), 2000);
    }).catch(() => {});
  }, []);

  const handleConfirmDriveAuth = useCallback(async (rt: RuntimeDTO) => {
    if (confirmingDriveIds[rt.id]) return;
    const name = rt.label || rt.id.slice(0, 8);
    setConfirmingDriveIds((prev) => ({ ...prev, [rt.id]: true }));
    setActionError(null);
    onNotify('info', `已提交 ${name} 的授权确认，正在挂载 Google Drive…`, 3200);
    try {
      const updated = await adminClient.confirmRuntimeDriveAuth(rt.id);
      await onRefresh();
      if (updated.drive_mount_status === 'mounted') {
        onNotify('success', `${name} 的 Google Drive 已挂载完成（MyDrive/${updated.gdrive_folder || rt.gdrive_folder || 'ColabStudio'}），目录软链已生效！`);
      } else if (updated.drive_mount_status === 'mounting') {
        onNotify('info', `已收到 ${name} 的授权确认，后台正在挂载 Google Drive 并排队建立软链（完成后自动更新）。`, 5200);
      } else if (updated.drive_mount_status === 'auth_required') {
        onNotify('warning', `${name} 仍需完成 Google 授权：请确认已在打开的 Google 授权页点击「允许」后再试。`, 5500);
      } else if (updated.drive_mount_status === 'error') {
        const msg = updated.drive_error_message || `${name} 的 Google Drive 挂载失败，可点击「重试挂载」。`;
        setActionError(msg);
        onNotify('error', msg);
      } else {
        onNotify('success', `已提交 ${name} 的 Google Drive 授权确认。`);
      }
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : 'Google Drive 授权确认失败，请稍后重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setConfirmingDriveIds((prev) => {
        if (!prev[rt.id]) return prev;
        const next = { ...prev };
        delete next[rt.id];
        return next;
      });
    }
  }, [confirmingDriveIds, onRefresh, onNotify]);

  const handleRetryDriveMount = useCallback(async (rt: RuntimeDTO) => {
    if (mountingDriveIds[rt.id]) return;
    const name = rt.label || rt.id.slice(0, 8);
    setMountingDriveIds((prev) => ({ ...prev, [rt.id]: true }));
    setActionError(null);
    onNotify('info', `正在为 ${name} 重新发起 Google Drive 挂载…`, 3000);
    try {
      const updated = await adminClient.mountRuntimeDrive(rt.id, {
        gdrive_folder: rt.gdrive_folder || 'ColabStudio',
        gdrive_sync_dirs: rt.gdrive_sync_dirs,
      });
      await onRefresh();
      if (updated.drive_mount_status === 'mounted') {
        onNotify('success', `${name} 的 Google Drive 已重新挂载并建立目录软链！`);
      } else if (updated.drive_mount_status === 'auth_required') {
        onNotify('warning', `${name} 需要重新完成 Google Drive 一次性授权，请点击「打开授权页」。`, 5500);
      } else if (updated.drive_mount_status === 'mounting') {
        onNotify('info', `${name} 正在后台挂载 Google Drive，完成后自动更新。`, 4500);
      } else {
        const msg = updated.drive_error_message || `${name} 的 Google Drive 挂载未成功，请查看实时事件流。`;
        setActionError(msg);
        onNotify('error', msg);
      }
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '重新挂载 Google Drive 失败，请稍后重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setMountingDriveIds((prev) => {
        if (!prev[rt.id]) return prev;
        const next = { ...prev };
        delete next[rt.id];
        return next;
      });
    }
  }, [mountingDriveIds, onRefresh, onNotify]);

  const handleSyncDriveNow = useCallback(async (rt: RuntimeDTO) => {
    if (syncingDriveIds[rt.id]) return;
    const name = rt.label || rt.id.slice(0, 8);
    setSyncingDriveIds((prev) => ({ ...prev, [rt.id]: true }));
    setActionError(null);
    onNotify('info', `正在将 ${name} 的产出、工作流与训练进度同步至 Google Drive…`, 3200);
    try {
      const res = await adminClient.syncRuntimeDriveNow(rt.id);
      if (res.synced) {
        onNotify('success', res.message || `${name} 已同步至 Google Drive。`, 4500);
      } else {
        onNotify('warning', res.message || `${name} 的 Google Drive 同步未完全成功。`, 5000);
      }
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '立即同步 Google Drive 失败，请稍后重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setSyncingDriveIds((prev) => {
        if (!prev[rt.id]) return prev;
        const next = { ...prev };
        delete next[rt.id];
        return next;
      });
    }
  }, [syncingDriveIds, onNotify]);

  const handleRetry = useCallback(async (rt: RuntimeDTO) => {
    if (retryingId || deletingId || pruning) return;
    setRetryingId(rt.id);
    setActionError(null);
    const gpu = rt.requested_gpu_type ?? rt.gpu_type;
    const standalone = rt.instance_mode === 'standalone_comfy';
    try {
      await adminClient.launchRuntime({
        gpu_type: gpu,
        models: standalone ? [] : rt.models,
        label: rt.label,
        idle_timeout_sec: rt.idle_timeout_sec,
        high_mem: SINGLE_SHAPE_HIGH_MEM.has(gpu) ? false : rt.high_mem,
        allow_fallback: false,
        keep_alive_policy: rt.keep_alive_policy,
        warmup_models: standalone ? false : rt.warmup_models,
        max_daily_respawns: rt.max_daily_respawns,
        min_balance_cu_floor: rt.min_balance_cu_floor,
        instance_mode: rt.instance_mode,
        provision_retry_mode: rt.provision_retry_mode ?? 'fixed_count',
        provision_max_retries: rt.provision_max_retries ?? 10,
        provision_retry_interval_sec: rt.provision_retry_interval_sec ?? 15,
        launch_mode: rt.launch_mode ?? 'standard',
        notebook_id: rt.notebook_id ?? null,
        gdrive_enabled: rt.gdrive_enabled ?? false,
        gdrive_folder: rt.gdrive_folder ?? 'ColabStudio',
        gdrive_sync_dirs: rt.gdrive_sync_dirs,
        sync_outputs_to_vps: rt.sync_outputs_to_vps ?? true,
      });
      if (canStop && (rt.status === 'error' || rt.status === 'stopped')) {
        try { await adminClient.deleteRuntimeRecord(rt.id); } catch { /* ignore */ }
      }
      await onRefresh();
      onNotify('success', `已重新提交启动 ${gpu} 实例。`);
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '重试启动 GPU 实例失败，请检查槽位或参数后重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setRetryingId(null);
    }
  }, [retryingId, deletingId, pruning, canStop, onRefresh, onNotify]);

  const handleDelete = useCallback(async (id: string) => {
    if (retryingId || deletingId || pruning) return;
    setDeletingId(id);
    setActionError(null);
    try {
      await adminClient.deleteRuntimeRecord(id);
      if (inspectRuntimeId === id) setInspectRuntimeId(null);
      await onRefresh();
      onNotify('info', '已移除历史实例记录。');
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '移除历史实例记录失败，请重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setDeletingId(null);
    }
  }, [retryingId, deletingId, pruning, inspectRuntimeId, onRefresh, onNotify]);

  const handlePrune = useCallback(async () => {
    if (pruning || deletingId) return;
    setPruning(true);
    setActionError(null);
    try {
      await adminClient.pruneInactiveRuntimes();
      await onRefresh();
      onNotify('success', '已清理所有异常与已停止的实例记录。');
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '清理异常/已停止实例记录失败，请重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setPruning(false);
    }
  }, [pruning, deletingId, onRefresh, onNotify]);

  const handleConfirmStop = useCallback(async () => {
    if (!stopTarget || stopping) return;
    setStopping(true);
    setActionError(null);
    try {
      await adminClient.stopRuntime(stopTarget.id);
      const name = stopTarget.label || stopTarget.id.slice(0, 8);
      setStopTarget(null);
      await onRefresh();
      onNotify('info', `已发送停止指令：${name}`);
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '停止 GPU 实例失败，请重试。';
      setActionError(msg);
      onNotify('error', msg);
    } finally {
      setStopping(false);
    }
  }, [stopTarget, stopping, onRefresh, onNotify]);

  const handleMixAction = useCallback((action: 'orphans' | 'models' | 'launch' | 'errors' | { inspectRuntimeId: string }) => {
    if (typeof action === 'object') {
      setInspectRuntimeId(action.inspectRuntimeId);
      return;
    }
    if (action === 'orphans') { navigate('/settings'); return; }
    if (action === 'models') { navigate('/models'); return; }
    if (action === 'errors') { setFilter('inactive'); return; }
    onOpenLauncher(null);
  }, [navigate, onOpenLauncher]);

  const filterTabs: ReadonlyArray<{ id: PoolFilter; label: string; count: number }> = [
    { id: 'all', label: '全部', count: runtimes.length },
    { id: 'active', label: '运行中', count: counts.active },
    { id: 'llm', label: 'LLM 池', count: counts.llm },
    { id: 'comfyui', label: 'ComfyUI 池', count: counts.comfyui },
    { id: 'notebook', label: '笔记本', count: counts.notebook },
    { id: 'inactive', label: '异常与历史', count: counts.inactive },
  ];

  const busyFlags = useMemo(
    () => ({ retryingId, deletingId, pruning, stopping, confirmingDriveIds, mountingDriveIds, syncingDriveIds }),
    [retryingId, deletingId, pruning, stopping, confirmingDriveIds, mountingDriveIds, syncingDriveIds],
  );

  return (
    <div className="min-w-0 space-y-6" data-testid="fleet-overview-v2">
      {/* Inline Orphan Alert Banner */}
      <OrphanInlineBanner orphanCount={quota?.orphan_count ?? 0} canManageSettings={canManageSettings} />

      {/* Component 2: 4 Concentric KPI Tray Cards */}
      <FleetKpiRow
        runtimes={runtimes}
        quota={quota}
        modelMap={modelMap}
        pendingTrackerCount={pendingTrackerCount}
        maxSlots={maxSlots}
      />

      {/* Main 2/3 + 1/3 Split (Component 3 + Component 4) */}
      <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-12">
        {/* Left 2/3 Column: Decoupled Pool Filter Bar + Runtime Cards */}
        <section className="min-w-0 space-y-4 xl:col-span-8" aria-label="算力实例列表">
          {/* Pool Filter & Toolbar */}
          <div className="cms-card flex flex-col gap-3 p-3 sm:flex-row sm:items-center sm:justify-between sm:px-4">
            <search aria-label="按解耦算力池角色筛选实例" className="min-w-0 flex-1">
              <div className="cms-segmented flex w-full flex-nowrap overflow-x-auto sm:inline-flex sm:w-auto">
                {filterTabs.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    aria-pressed={filter === tab.id}
                    data-testid={`fleet-filter-${tab.id}`}
                    onClick={() => setFilter(tab.id)}
                    className="cms-segmented-btn shrink-0 justify-center whitespace-nowrap"
                    style={{ paddingInline: '0.65rem' }}
                  >
                    <span>{tab.label}</span>
                    <span className="font-mono-data text-[11px]" style={{ color: filter === tab.id ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                      {tab.count}
                    </span>
                  </button>
                ))}
              </div>
            </search>

            <div className="flex shrink-0 items-center justify-end gap-2">
              {canStop && counts.inactive > 0 && (
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm"
                  disabled={pruning || Boolean(deletingId)}
                  onClick={() => void handlePrune()}
                  data-testid="prune-inactive-runtimes-btn"
                >
                  <Trash2 size={14} aria-hidden="true" />
                  <span>{pruning ? '清理中…' : `清理异常/已停 (${counts.inactive})`}</span>
                </button>
              )}
              <button
                type="button"
                aria-label={loading ? '刷新中…' : '刷新实例'}
                className="cms-btn cms-btn-secondary cms-btn-sm"
                disabled={loading}
                onClick={() => void onRefresh()}
              >
                <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} aria-hidden="true" />
                <span>{loading ? '刷新中' : '刷新'}</span>
              </button>
            </div>
          </div>

          {actionError && (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 rounded-xl px-4 py-3 text-xs sm:text-sm"
              style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}
            >
              <div className="flex min-w-0 items-center gap-2">
                <AlertTriangle size={16} className="shrink-0" aria-hidden="true" />
                <span className="break-words">{actionError}</span>
              </div>
              <button type="button" onClick={() => setActionError(null)} className="cms-btn cms-btn-ghost cms-btn-sm shrink-0">
                关闭
              </button>
            </div>
          )}

          {/* Runtime List or Scenario Quick-Launch Empty State */}
          {runtimes.length === 0 ? (
            <div className="cms-tray" data-testid="fleet-empty-state">
              <div className="cms-tray-inner space-y-5 p-5 sm:p-6">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex items-start gap-3">
                    <div
                      className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-xl"
                      style={{ backgroundColor: 'var(--bg-tray)', color: 'var(--text-primary)' }}
                    >
                      <Cpu size={20} strokeWidth={1.75} aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                        当前算力池空闲（0.00 CU/hr）
                      </h2>
                      <p className="m-0 mt-1 text-xs leading-relaxed sm:text-sm" style={{ color: 'var(--text-secondary)' }}>
                        按解耦架构启动常驻低成本 L4 LLM 池或按需拉起 ComfyUI 图像/视频节点，所有隧道与推理端口自动纳管。
                      </p>
                    </div>
                  </div>
                  {canLaunch && (
                    <button type="button" className="cms-btn cms-btn-primary shrink-0" onClick={() => onOpenLauncher(null)}>
                      <Plus size={15} strokeWidth={2} aria-hidden="true" /><span>自定义启动</span>
                    </button>
                  )}
                </div>

                {canLaunch && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <button
                      type="button"
                      onClick={() => onOpenLauncher({
                        gpuType: 'L4',
                        instanceMode: 'single',
                        models: defaultLlmModelId ? [defaultLlmModelId] : undefined,
                        keepAlivePolicy: 'manual_sticky',
                        label: '常驻 LLM 推理池',
                      })}
                      className="cms-card cms-card-interactive flex cursor-pointer flex-col items-start gap-2 p-4 text-left"
                    >
                      <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg" style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent)' }}>
                        <Zap size={16} strokeWidth={1.85} aria-hidden="true" />
                      </span>
                      <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>常驻 L4 LLM 池</div>
                      <p className="m-0 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                        24GB L4 + OpenAI / llama-server 网关，低燃耗常驻供对话与工作流调用。
                      </p>
                    </button>

                    <button
                      type="button"
                      onClick={() => onOpenLauncher({
                        gpuType: 'A100',
                        instanceMode: 'standalone_comfy',
                        keepAlivePolicy: 'idle_reap',
                        idleTimeoutSec: 1800,
                        label: '弹性 ComfyUI 画布',
                      })}
                      className="cms-card cms-card-interactive flex cursor-pointer flex-col items-start gap-2 p-4 text-left"
                    >
                      <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg" style={{ backgroundColor: 'var(--bg-tray)', color: 'var(--text-primary)' }}>
                        <Sparkles size={16} strokeWidth={1.85} aria-hidden="true" />
                      </span>
                      <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>弹性 ComfyUI 画布</div>
                      <p className="m-0 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                        免选目录权重直起 ComfyUI + Manager / VHS / GGUF，空闲 30 分钟自动回收。
                      </p>
                    </button>

                    <button
                      type="button"
                      onClick={() => onOpenLauncher({
                        gpuType: 'L4',
                        launchMode: 'notebook',
                        gdriveEnabled: true,
                        keepAlivePolicy: 'idle_reap',
                        label: '交互笔记本调试台',
                      })}
                      className="cms-card cms-card-interactive flex cursor-pointer flex-col items-start gap-2 p-4 text-left"
                    >
                      <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg" style={{ backgroundColor: 'var(--bg-tray)', color: 'var(--text-primary)' }}>
                        <FileCode2 size={16} strokeWidth={1.85} aria-hidden="true" />
                      </span>
                      <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>笔记本交互调试</div>
                      <p className="m-0 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                        按 Cell 模块化执行与持久化挂载 Google Drive，适合新模型适配验证。
                      </p>
                    </button>
                  </div>
                )}
              </div>
            </div>
          ) : filtered.length === 0 ? (
            <div className="cms-tray">
              <div className="cms-tray-inner flex flex-col items-center justify-center gap-3 px-6 py-10 text-center">
                <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                  当前算力池筛选条件下暂无匹配实例
                </p>
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => setFilter('all')}>
                  查看全部实例 ({runtimes.length})
                </button>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4">
              {filtered.map((rt) => (
                <RuntimeCard
                  key={rt.id}
                  runtime={rt}
                  modelMap={modelMap}
                  countdownSec={countdowns[rt.id]}
                  nowMs={nowMs}
                  canLaunch={canLaunch}
                  canStop={canStop}
                  canUsePlayground={canUsePlayground}
                  copiedKey={copiedKey}
                  busyFlags={busyFlags}
                  onCopy={copyText}
                  onInspect={(target) => setInspectRuntimeId(target.id)}
                  onOpenNotebook={onOpenNotebook}
                  onOpenLlmApi={onOpenLlmApiDialog}
                  onOpenModels={onOpenModelsDialog}
                  onConfirmDriveAuth={(target) => void handleConfirmDriveAuth(target)}
                  onRetryDriveMount={(target) => void handleRetryDriveMount(target)}
                  onSyncDriveNow={(target) => void handleSyncDriveNow(target)}
                  onRetry={(target) => void handleRetry(target)}
                  onEditRelaunch={onEditRelaunch}
                  onCloneSwitchMode={onCloneSwitchMode}
                  onRequestStop={(target) => setStopTarget(target)}
                  onDeleteRecord={(id) => void handleDelete(id)}
                />
              ))}
            </div>
          )}
        </section>

        {/* Right 1/3 Column: Component 4 Pool Mix Card + Compact SSE Live Stream */}
        <aside className="min-w-0 space-y-6 xl:col-span-4" aria-label="算力构成与实时事件流">
          <FleetPoolMixCard
            runtimes={runtimes}
            quota={quota}
            modelMap={modelMap}
            pendingTrackerCount={pendingTrackerCount}
            onRefresh={() => void onRefresh()}
            onAction={handleMixAction}
          />

          {/* Compact Live SSE Console Tray */}
          <section className="cms-tray min-w-0" data-testid="fleet-sse-tray">
            <div className="cms-tray-header">
              <span className="inline-flex items-center gap-2">
                <Terminal size={14} strokeWidth={1.85} aria-hidden="true" />
                <span>实时事件流</span>
                <span className={`cms-badge ${sseStatus === 'open' ? 'cms-badge-success' : sseStatus === 'closed' ? 'cms-badge-danger' : 'cms-badge-warning'}`}>
                  <span className={`cms-status-dot${sseStatus === 'reconnecting' || sseStatus === 'connecting' ? ' animate-pulse' : ''}`} aria-hidden="true" />
                  <span>{sseStatus === 'open' ? '已连' : sseStatus === 'closed' ? '断开' : '重连'}</span>
                </span>
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  aria-pressed={paused}
                  onClick={() => setPaused((p) => !p)}
                  className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border"
                  style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                  title={paused ? '继续接收事件' : '暂停滚动'}
                  aria-label={paused ? '继续接收事件' : '暂停滚动'}
                >
                  {paused ? <Play size={12} aria-hidden="true" /> : <Pause size={12} aria-hidden="true" />}
                </button>
                <button
                  type="button"
                  onClick={() => setEvents([])}
                  disabled={events.length === 0}
                  className="inline-flex h-7 cursor-pointer items-center justify-center rounded-lg border px-2 text-[11px] font-medium disabled:opacity-45"
                  style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                >
                  清空
                </button>
              </div>
            </div>

            <div className="cms-tray-inner space-y-2.5 p-3">
              <div className="flex items-center justify-between gap-2">
                <div role="group" aria-label="事件范围筛选" className="cms-segmented">
                  {([
                    ['all', '全部'],
                    ['runtime', '算力'],
                    ['workflow', '任务'],
                  ] as const).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      aria-pressed={logScope === id}
                      onClick={() => setLogScope(id)}
                      className="cms-segmented-btn"
                      style={{ minBlockSize: 26, padding: '3px 9px', fontSize: '0.72rem' }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  {filteredEvents.length} / {MAX_SSE_LOGS}
                </span>
              </div>

              <div className="cms-terminal max-h-64 overflow-y-auto rounded-lg p-2.5 text-[11px] leading-relaxed">
                {filteredEvents.length === 0 ? (
                  <div className="py-6 text-center" style={{ color: 'var(--text-terminal-muted)' }}>
                    {paused ? '事件流已暂停，点击右上角播放恢复' : '等待实时运行态、遥测或工作流事件…'}
                  </div>
                ) : (
                  filteredEvents.map((ev, idx) => (
                    <div key={`${ev.id}-${idx}`} className="flex items-start gap-2 py-0.5">
                      <span className="shrink-0" style={{ color: 'var(--text-terminal-muted)' }}>{fmtTime(ev.created_at)}</span>
                      <span className="shrink-0 font-semibold" style={{ color: evtTone(ev.event_type) }}>{ev.event_type}</span>
                      <span className="min-w-0 truncate opacity-85" title={JSON.stringify(ev.payload)}>
                        {ev.runtime_id ? `#${ev.runtime_id.slice(0, 6)} ` : ''}
                        {JSON.stringify(ev.payload).slice(0, 120)}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </section>
        </aside>
      </div>

      {/* Right Slide-in Runtime Inspector Drawer */}
      <RuntimeInspectorDrawer
        runtime={inspectRuntime}
        modelMap={modelMap}
        events={events}
        copiedKey={copiedKey}
        canLaunch={canLaunch}
        canStop={canStop}
        canUsePlayground={canUsePlayground}
        nowMs={nowMs}
        confirmingDrive={Boolean(inspectRuntime && confirmingDriveIds[inspectRuntime.id])}
        mountingDrive={Boolean(inspectRuntime && mountingDriveIds[inspectRuntime.id])}
        syncingDrive={Boolean(inspectRuntime && syncingDriveIds[inspectRuntime.id])}
        onClose={() => setInspectRuntimeId(null)}
        onCopy={copyText}
        onOpenNotebook={onOpenNotebook}
        onOpenLlmApi={onOpenLlmApiDialog}
        onOpenModels={onOpenModelsDialog}
        onConfirmDriveAuth={(rt) => void handleConfirmDriveAuth(rt)}
        onRetryDriveMount={(rt) => void handleRetryDriveMount(rt)}
        onSyncDriveNow={(rt) => void handleSyncDriveNow(rt)}
        onRequestStop={(rt) => setStopTarget(rt)}
      />

      {/* Stop Runtime Confirm Dialog */}
      <ConfirmDialog
        open={stopTarget !== null}
        title="确认停止 GPU 实例"
        confirmLabel="确认停止并释放"
        variant="danger"
        busy={stopping}
        testId="stop-runtime-dialog"
        confirmTestId="confirm-stop-runtime-btn"
        onConfirm={() => void handleConfirmStop()}
        onClose={() => { if (!stopping) setStopTarget(null); }}
      >
        {stopTarget && (
          <div className="space-y-2.5 text-sm">
            <p className="m-0 leading-relaxed" style={{ color: 'var(--text-primary)' }}>
              即将释放 <strong>{stopTarget.label || `实例 ${stopTarget.id.slice(0, 8)}`}</strong>（{stopTarget.gpu_variant || stopTarget.gpu_type}），本地转发端口与未完成请求将中断。
            </p>
            <div className="cms-card-inset flex items-center justify-between px-3 py-2 text-xs">
              <span style={{ color: 'var(--text-secondary)' }}>当前算力费率</span>
              <span className="cms-num font-semibold" style={{ color: 'var(--text-primary)' }}>{stopTarget.cu_per_hour.toFixed(2)} CU/hr</span>
            </div>
          </div>
        )}
      </ConfirmDialog>
    </div>
  );
}
