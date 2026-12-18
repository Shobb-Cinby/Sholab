import {
  AlertTriangle, Check, CheckCircle2, Circle, Clock, Code2, Copy, ExternalLink, FileCode2,
  FolderSync, HardDrive, Layers, Loader2, PackageSearch, Power, RotateCcw, SlidersHorizontal, Trash2,
} from 'lucide-react';
import { ActionMenu, type ActionMenuItem } from '../../components/ui/ActionMenu';
import type { ModelSpecDTO, RuntimeDTO, RuntimeStatus, StartupStepStatus } from '../../types/api';
import { safeHttpUrl } from '../../utils/safeUrl';
import {
  fmtCountdown, hasComfyCapability, hasLlmCapability, inferPoolRole,
  isLlamaServerModel, isRuntimeActive, POOL_ROLE_META, summarizeRuntimeError,
} from './poolUtils';

export interface RuntimeCardProps {
  runtime: RuntimeDTO;
  modelMap: Map<string, ModelSpecDTO>;
  countdownSec?: number;
  nowMs: number;
  canLaunch: boolean;
  canStop: boolean;
  canUsePlayground: boolean;
  copiedKey: string | null;
  busyFlags: {
    retryingId: string | null;
    deletingId: string | null;
    pruning: boolean;
    stopping: boolean;
    confirmingDriveIds: Readonly<Record<string, boolean>>;
    mountingDriveIds: Readonly<Record<string, boolean>>;
    syncingDriveIds?: Readonly<Record<string, boolean>>;
  };
  onCopy: (key: string, text: string) => void;
  onInspect: (rt: RuntimeDTO) => void;
  onOpenNotebook?: (rt: RuntimeDTO) => void;
  onOpenLlmApi: (rt: RuntimeDTO) => void;
  onOpenModels: (rt: RuntimeDTO) => void;
  onConfirmDriveAuth: (rt: RuntimeDTO) => void;
  onRetryDriveMount: (rt: RuntimeDTO) => void;
  onSyncDriveNow?: (rt: RuntimeDTO) => void;
  onRetry: (rt: RuntimeDTO) => void;
  onEditRelaunch: (rt: RuntimeDTO) => void;
  onCloneSwitchMode: (rt: RuntimeDTO) => void;
  onRequestStop: (rt: RuntimeDTO) => void;
  onDeleteRecord: (id: string) => void;
}

const STATUS_META: Record<RuntimeStatus, { label: string; badgeClass: string; spinning?: boolean }> = {
  provisioning: { label: '准备中', badgeClass: 'cms-badge-info', spinning: true },
  bootstrapping: { label: '启动中', badgeClass: 'cms-badge-info', spinning: true },
  ready: { label: '就绪', badgeClass: 'cms-badge-success' },
  stopping: { label: '停止中', badgeClass: 'cms-badge-warning', spinning: true },
  stopped: { label: '已停止', badgeClass: 'cms-badge-neutral' },
  error: { label: '异常', badgeClass: 'cms-badge-danger' },
};

const barCls = (pct: number, danger = false, warn = false) => (
  danger || pct >= 92 ? 'cms-progress cms-progress-danger' : warn || pct >= 80 ? 'cms-progress cms-progress-warning' : 'cms-progress'
);

const fmtElapsed = (iso: string | null | undefined, nowMs: number): string | null => {
  if (!iso) return null;
  const started = Date.parse(iso);
  if (!Number.isFinite(started)) return null;
  const sec = Math.max(0, Math.floor((nowMs - started) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
};

const STEP_TONE: Record<StartupStepStatus, { bg: string; color: string; border: string }> = {
  done: { bg: 'var(--success-bg)', color: 'var(--success-text)', border: 'var(--success-border)' },
  active: { bg: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', border: 'var(--accent-soft-border)' },
  warning: { bg: 'var(--warning-bg)', color: 'var(--warning-text)', border: 'var(--warning-border)' },
  error: { bg: 'var(--danger-bg)', color: 'var(--danger-text)', border: 'var(--danger-border)' },
  pending: { bg: 'var(--bg-surface)', color: 'var(--text-muted)', border: 'var(--border-subtle)' },
};

/**
 * Decluttered Concentric Runtime Card:
 * - High-signal header (max 3–4 key badges: GPU + Pool Role + Status + Live Load)
 * - Clean 2x2 real-telemetry grid (right-aligned Geist Mono figures)
 * - Engine-adaptive single Primary CTA + Inspect Drawer + Overflow ActionMenu
 */
export function RuntimeCard({
  runtime: rt, modelMap, countdownSec, nowMs, canLaunch, canStop, canUsePlayground,
  copiedKey, busyFlags, onCopy, onInspect, onOpenNotebook, onOpenLlmApi, onOpenModels,
  onConfirmDriveAuth, onRetryDriveMount, onSyncDriveNow, onRetry, onEditRelaunch, onCloneSwitchMode, onRequestStop, onDeleteRecord,
}: RuntimeCardProps) {
  const sm = STATUS_META[rt.status];
  const active = isRuntimeActive(rt.status);
  const isStarting = rt.status === 'provisioning' || rt.status === 'bootstrapping';
  const isInactive = rt.status === 'stopped' || rt.status === 'error';
  const canStopRt = rt.status === 'provisioning' || rt.status === 'bootstrapping' || rt.status === 'ready';
  const rtLabel = rt.label?.trim() || `实例 ${rt.id.slice(0, 8)}`;
  const isConfirmingDrive = Boolean(busyFlags.confirmingDriveIds[rt.id]);
  const isMountingDrive = Boolean(busyFlags.mountingDriveIds[rt.id]);
  const isSyncingDrive = Boolean(busyFlags.syncingDriveIds?.[rt.id]);
  const startupProg = rt.startup_progress ?? null;
  const startupElapsed = isStarting ? fmtElapsed(startupProg?.started_at ?? rt.created_at, nowMs) : null;
  const driveStepDetail = startupProg?.steps.find((s) => s.key === 'gdrive')?.detail ?? null;

  const role = inferPoolRole(rt, modelMap);
  const roleMeta = POOL_ROLE_META[role];
  const hasLlm = active && hasLlmCapability(rt, modelMap);
  const hasComfy = active && hasComfyCapability(rt, modelMap);
  const hasLlamaServer = rt.models.some((mid) => isLlamaServerModel(modelMap.get(mid)));

  const comfyUrl = active && rt.comfy_local_port != null && canUsePlayground
    ? (rt.comfy_url || `/comfyui/${rt.id}/`)
    : null;
  const llmBaseUrl = hasLlm
    ? (rt.direct_endpoint_url || (typeof window !== 'undefined' ? `${window.location.origin}/instances/${rt.id}/v1` : `/instances/${rt.id}/v1`))
    : null;

  const parsedErr = rt.error_message ? summarizeRuntimeError(rt.error_message, rt.gpu_type) : null;
  const retryMode = rt.provision_retry_mode ?? 'fixed_count';
  const retryMax = rt.provision_max_retries ?? 10;
  const retryInterval = rt.provision_retry_interval_sec ?? 15;
  const retryAttempt = rt.provision_attempt ?? 0;
  const isRetryingProvision = rt.status === 'provisioning'
    && (retryAttempt > 1 || Boolean(rt.provision_next_retry_at) || Boolean(rt.provision_last_error));
  const nextRetryMs = rt.provision_next_retry_at ? Date.parse(rt.provision_next_retry_at) : Number.NaN;
  const nextRetryRemSec = Number.isFinite(nextRetryMs) ? Math.max(0, Math.ceil((nextRetryMs - nowMs) / 1000)) : null;

  const t = rt.telemetry;
  const vramTot = Math.max(0, t?.vram_total_gb ?? rt.vram_total_gb);
  const vramUsed = Math.max(0, t?.vram_used_gb ?? rt.vram_used_gb);
  const vramPct = vramTot > 0 ? Math.min(100, Math.max(0, (vramUsed / vramTot) * 100)) : 0;
  const inflight = rt.inflight_requests ?? 0;
  const queueTotal = t ? (t.queue_running + t.queue_pending) : 0;
  const primaryModelName = rt.models.length > 0
    ? (modelMap.get(rt.models[0])?.display_name ?? rt.models[0])
    : rt.instance_mode === 'standalone_comfy'
      ? '纯净 ComfyUI 自由画布'
      : '笔记本脚本环境';

  // Overflow ActionMenu items
  const menuItems: ActionMenuItem[] = [
    { id: 'inspect', label: '检视详情与日志', icon: <SlidersHorizontal size={14} />, onClick: () => onInspect(rt) },
  ];
  if (comfyUrl) {
    menuItems.push({
      id: 'copy-comfy',
      label: copiedKey === `comfy-${rt.id}` ? '已复制 ComfyUI 地址' : '复制 ComfyUI 地址',
      icon: copiedKey === `comfy-${rt.id}` ? <Check size={14} /> : <Copy size={14} />,
      onClick: () => onCopy(`comfy-${rt.id}`, comfyUrl.startsWith('http') ? comfyUrl : `${window.location.origin}${comfyUrl}`),
    });
  }
  if (llmBaseUrl) {
    menuItems.push({
      id: 'copy-llm',
      label: copiedKey === `llm-${rt.id}` ? '已复制 OpenAI Base URL' : '复制 OpenAI Base URL',
      icon: copiedKey === `llm-${rt.id}` ? <Check size={14} /> : <Copy size={14} />,
      onClick: () => onCopy(`llm-${rt.id}`, llmBaseUrl),
    });
  }
  if (active && rt.colab_web_url) {
    menuItems.push({
      id: 'open-colab',
      label: '打开官方 Colab 页面',
      icon: <ExternalLink size={14} />,
      onClick: () => { window.open(rt.colab_web_url!, '_blank', 'noopener,noreferrer'); },
    });
  }
  if (rt.status === 'ready' && rt.gdrive_enabled && canUsePlayground && onSyncDriveNow) {
    menuItems.push({
      id: 'sync-drive-now',
      label: isSyncingDrive ? '正在同步 Google Drive…' : '立即同步 Drive 进度与产出',
      icon: isSyncingDrive ? <Loader2 size={14} className="animate-spin" /> : <FolderSync size={14} />,
      disabled: isSyncingDrive,
      onClick: () => onSyncDriveNow(rt),
    });
  }
  if (rt.status === 'ready' && onOpenNotebook && canUsePlayground && role !== 'notebook') {
    menuItems.push({
      id: 'open-nb',
      label: '打开笔记本调试台',
      icon: <FileCode2 size={14} />,
      onClick: () => onOpenNotebook(rt),
    });
  }
  if (canLaunch && !isInactive && rt.instance_mode !== 'standalone_comfy') {
    menuItems.push({
      id: 'switch-mode',
      label: rt.instance_mode === 'multi' ? '克隆为单模型独占' : '克隆为多模型混部',
      icon: <Layers size={14} />,
      onClick: () => onCloneSwitchMode(rt),
    });
  }
  if (canStop && canStopRt) {
    menuItems.push({
      id: 'stop',
      label: '停止并释放实例',
      icon: <Power size={14} />,
      danger: true,
      onClick: () => onRequestStop(rt),
    });
  }
  if (canStop && isInactive) {
    menuItems.push({
      id: 'delete-record',
      label: '移除历史记录',
      icon: <Trash2 size={14} />,
      danger: true,
      onClick: () => onDeleteRecord(rt.id),
    });
  }

  return (
    <article className="cms-tray flex min-w-0 flex-col" data-testid={`runtime-card-${rt.id}`}>
      <div className="cms-tray-inner cms-card-interactive flex flex-1 flex-col justify-between gap-3.5">
        {/* Top Row: Clean 3-4 Badge Signal + Title + Right-Aligned Rate */}
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className="cms-badge cms-badge-info font-mono-data"
                title={rt.gpu_model_name || rt.gpu_variant || rt.gpu_type}
              >
                {rt.gpu_variant || rt.gpu_type}
              </span>
              <span className="cms-badge cms-badge-neutral">{roleMeta.shortLabel}</span>
              <span className={`cms-badge ${sm.badgeClass}`}>
                <span className={`cms-status-dot${sm.spinning ? ' animate-pulse' : ''}`} aria-hidden="true" />
                <span>{sm.label}</span>
              </span>
              {hasLlamaServer && <span className="cms-badge cms-badge-neutral font-mono-data">llama-server</span>}
              {(inflight > 0 || queueTotal > 0) && (
                <span className="cms-badge cms-badge-info font-mono-data">
                  {inflight > 0 ? `并发 ${inflight}` : `队列 ${queueTotal}`}
                </span>
              )}
            </div>
            <div className="flex min-w-0 items-baseline gap-2">
              <button
                type="button"
                onClick={() => onInspect(rt)}
                className="m-0 min-w-0 cursor-pointer truncate border-0 bg-transparent p-0 text-left text-base font-semibold hover:underline"
                style={{ color: 'var(--text-primary)' }}
              >
                {rtLabel}
              </button>
              <span className="font-mono-data shrink-0 text-xs" style={{ color: 'var(--text-muted)' }} title={rt.id}>
                #{rt.id.slice(-6)}
              </span>
            </div>
            <div className="truncate text-xs" style={{ color: 'var(--text-secondary)' }}>
              {primaryModelName}
              {rt.models.length > 1 && ` 等 ${rt.models.length} 个模型`}
              {rt.gdrive_enabled && rt.drive_mount_status === 'mounted' ? ` · Drive/${rt.gdrive_folder || 'ColabStudio'}` : ''}
            </div>
          </div>

          <div className="shrink-0 text-right">
            <div className="cms-num text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
              {active ? `${rt.cu_per_hour.toFixed(2)} CU/hr` : '已停止计费'}
            </div>
            <div className="mt-0.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>
              {!active
                ? `${rt.cu_per_hour.toFixed(2)} CU/hr · ${rt.keep_alive_policy === 'auto_respawn' ? '7×24 保活' : rt.keep_alive_policy === 'manual_sticky' ? '单周期常驻' : '空闲回收'}`
                : rt.keep_alive_policy === 'auto_respawn'
                  ? `7×24 保活 (${rt.respawn_count}/${rt.max_daily_respawns})`
                  : rt.keep_alive_policy === 'manual_sticky'
                    ? '单周期常驻'
                    : `回收 ${fmtCountdown(countdownSec ?? rt.idle_remaining_sec)}`}
            </div>
          </div>
        </div>

        {/* Actionable Alerts (only shown when action/attention is genuinely needed) */}
        {parsedErr && (
          <div role="alert" className="flex min-w-0 items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
            <div className="min-w-0 flex-1 space-y-1">
              <div className="break-words">{parsedErr.summary}</div>
              {parsedErr.rawDetail && (
                <details>
                  <summary className="cursor-pointer select-none opacity-80">查看原始报错</summary>
                  <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-all rounded p-2 font-mono-data text-[11px]">{parsedErr.rawDetail}</pre>
                </details>
              )}
            </div>
          </div>
        )}

        {active && rt.drive_mount_status === 'auth_required' && (() => {
          const safeDriveUrl = safeHttpUrl(rt.drive_auth_url);
          return (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs"
            style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}
            data-testid={`drive-auth-banner-${rt.id}`}
          >
            <div className="min-w-0 flex-1 space-y-0.5">
              <span className="flex items-center gap-1.5 font-medium">
                <FolderSync size={13} aria-hidden="true" />
                <span>{isConfirmingDrive ? '正在提交 Google Drive 授权确认…' : 'Google Drive 待一次性授权'}</span>
              </span>
              <p className="m-0 text-[11px] opacity-90">
                {safeDriveUrl
                  ? '先点「打开授权页」点击允许，再点「我已授权」触发挂载与目录软链。'
                  : '服务重启后旧授权链接已失效，请点击右侧「重新发起挂载」获取新授权页（若已配置常驻 rclone 将自动静默挂载）。'}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {safeDriveUrl ? (
                <>
                  <a href={safeDriveUrl} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-secondary cms-btn-sm">打开授权页</a>
                  {canLaunch && (
                    <button
                      type="button"
                      className="cms-btn cms-btn-primary cms-btn-sm"
                      disabled={isConfirmingDrive}
                      onClick={() => onConfirmDriveAuth(rt)}
                      data-testid={`confirm-drive-auth-${rt.id}`}
                    >
                      {isConfirmingDrive ? (
                        <Loader2 size={12} className="animate-spin" aria-hidden="true" />
                      ) : (
                        <Check size={12} aria-hidden="true" />
                      )}
                      <span>{isConfirmingDrive ? '确认挂载中…' : '我已授权'}</span>
                    </button>
                  )}
                </>
              ) : (
                canLaunch && (
                  <button
                    type="button"
                    className="cms-btn cms-btn-primary cms-btn-sm"
                    disabled={isMountingDrive}
                    onClick={() => onRetryDriveMount(rt)}
                    data-testid={`retry-drive-auth-${rt.id}`}
                  >
                    {isMountingDrive ? (
                      <Loader2 size={12} className="animate-spin" aria-hidden="true" />
                    ) : (
                      <RotateCcw size={12} aria-hidden="true" />
                    )}
                    <span>{isMountingDrive ? '挂载中…' : '重新发起挂载'}</span>
                  </button>
                )
              )}
            </div>
          </div>
          );
        })()}

        {active && rt.drive_mount_status === 'mounting' && (
          <div
            role="status"
            aria-live="polite"
            className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs"
            style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', border: '1px solid var(--accent-soft-border)' }}
            data-testid={`drive-mounting-banner-${rt.id}`}
          >
            <Loader2 size={14} className="mt-0.5 shrink-0 animate-spin" aria-hidden="true" />
            <div className="min-w-0 flex-1 space-y-0.5">
              <div className="font-medium">Google Drive 冷热同步初始化中…</div>
              <div className="break-words text-[11px] opacity-90">
                {driveStepDetail || `正在连接 MyDrive/${rt.gdrive_folder || 'ColabStudio'}（若环境初始化正在占用内核将自动排队完成）。`}
              </div>
            </div>
          </div>
        )}

        {active && rt.gdrive_enabled && rt.drive_mount_status === 'error' && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs"
            style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}
            data-testid={`drive-error-banner-${rt.id}`}
          >
            <div className="min-w-0 flex-1 space-y-0.5">
              <span className="flex items-center gap-1.5 font-medium">
                <AlertTriangle size={13} aria-hidden="true" />
                <span>Google Drive 挂载失败</span>
              </span>
              {rt.drive_error_message && (
                <p className="m-0 break-words text-[11px] opacity-90">{rt.drive_error_message}</p>
              )}
            </div>
            {canLaunch && (
              <button
                type="button"
                className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                disabled={isMountingDrive}
                onClick={() => onRetryDriveMount(rt)}
                data-testid={`retry-drive-mount-${rt.id}`}
              >
                {isMountingDrive ? (
                  <Loader2 size={12} className="animate-spin" aria-hidden="true" />
                ) : (
                  <RotateCcw size={12} aria-hidden="true" />
                )}
                <span>{isMountingDrive ? '挂载中…' : '重试挂载'}</span>
              </button>
            )}
          </div>
        )}

        {isRetryingProvision && (
          <div
            className="space-y-1 rounded-lg px-3 py-2 text-xs"
            style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}
            data-testid={`provision-retry-banner-${rt.id}`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 font-semibold">
              <span className="inline-flex items-center gap-1.5 font-mono-data">
                <RotateCcw size={12} className="animate-spin" aria-hidden="true" />
                {retryMode === 'until_success'
                  ? `持续抢卡 · 第 ${Math.max(1, retryAttempt)} 次`
                  : `自动重试 · ${Math.max(1, retryAttempt)}/${retryMax + 1}`}
              </span>
              <span className="font-mono-data">
                {nextRetryRemSec !== null && nextRetryRemSec > 0 ? `${nextRetryRemSec}s 后重试（间隔 ${retryInterval}s）` : '尝试分配中…'}
              </span>
            </div>
            {rt.provision_last_error && <p className="m-0 break-words opacity-90">{rt.provision_last_error}</p>}
          </div>
        )}

        {/* Startup Progress Detail Panel (Provisioning / Bootstrapping) OR Telemetry Micro-Grid */}
        {isStarting ? (
          <div className="cms-card-inset space-y-2.5 p-3 text-xs" data-testid={`startup-progress-${rt.id}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 flex-1 items-center gap-1.5 font-medium" style={{ color: 'var(--text-primary)' }}>
                <Loader2 size={13} className="shrink-0 animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                <span className="truncate" title={startupProg?.label ?? (rt.status === 'provisioning' ? '正在向 Colab 申请分配 GPU…' : '正在初始化环境与推理服务…')}>
                  {startupProg?.label ?? (rt.status === 'provisioning' ? `正在向 Colab 申请分配 ${rt.gpu_type} GPU…` : '正在初始化环境与推理服务…')}
                </span>
              </div>
              <div className="cms-num flex shrink-0 items-center gap-2 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                {startupProg && startupProg.step_total > 0 && (
                  <span>步骤 {startupProg.step_index}/{startupProg.step_total}</span>
                )}
                {startupElapsed && <span>已耗时 {startupElapsed}</span>}
              </div>
            </div>

            {(() => {
              const totalSteps = startupProg?.step_total ?? 0;
              const doneSteps = startupProg ? startupProg.steps.filter((s) => s.status === 'done').length : 0;
              const hasActive = startupProg ? startupProg.steps.some((s) => s.status === 'active') : false;
              const progVal = totalSteps > 0 ? Math.min(totalSteps, doneSteps + (hasActive ? 0.35 : 0)) : undefined;
              const progWarn = startupProg?.phase === 'retry_waiting';
              return progVal !== undefined ? (
                <progress
                  className={progWarn ? 'cms-progress cms-progress-warning' : 'cms-progress'}
                  max={totalSteps}
                  value={Number(progVal.toFixed(2))}
                  aria-label={`${rtLabel} 启动进度`}
                />
              ) : (
                <progress
                  className="cms-progress"
                  aria-label={`${rtLabel} 启动进度`}
                />
              );
            })()}

            {startupProg && startupProg.steps.length > 0 && (
              <ol className="m-0 flex list-none flex-wrap gap-1.5 p-0" aria-label="启动阶段明细">
                {startupProg.steps.map((step) => {
                  const tone = STEP_TONE[step.status];
                  return (
                    <li
                      key={step.key}
                      title={step.detail || step.label}
                      className="inline-flex max-w-full items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium"
                      style={{
                        backgroundColor: tone.bg,
                        color: tone.color,
                        border: `1px solid ${tone.border}`,
                      }}
                    >
                      {step.status === 'done' ? (
                        <CheckCircle2 size={11} className="shrink-0" aria-hidden="true" />
                      ) : step.status === 'active' ? (
                        <Loader2 size={11} className="shrink-0 animate-spin" aria-hidden="true" />
                      ) : step.status === 'warning' || step.status === 'error' ? (
                        <AlertTriangle size={11} className="shrink-0" aria-hidden="true" />
                      ) : (
                        <Circle size={9} className="shrink-0 opacity-60" aria-hidden="true" />
                      )}
                      <span className="truncate">{step.label}</span>
                    </li>
                  );
                })}
              </ol>
            )}

            {startupProg?.detail && (
              <div className="font-mono-data truncate text-[11px]" style={{ color: 'var(--text-secondary)' }} title={startupProg.detail}>
                {startupProg.detail}
              </div>
            )}

            {startupProg && startupProg.recent_logs.length > 0 && (
              <details className="text-[11px]">
                <summary className="cursor-pointer select-none" style={{ color: 'var(--text-muted)' }}>
                  查看启动日志明细（最近 {startupProg.recent_logs.length} 条）
                </summary>
                <div className="cms-terminal mt-1.5 max-h-32 overflow-y-auto rounded-lg p-2 text-[11px] leading-relaxed">
                  {startupProg.recent_logs.map((ln, idx) => (
                    <div key={`${idx}-${ln.slice(0, 16)}`} className="break-all py-0.5">{ln}</div>
                  ))}
                </div>
              </details>
            )}
          </div>
        ) : t ? (
          <div className="cms-card-inset grid grid-cols-2 gap-x-4 gap-y-2 p-3 text-xs sm:grid-cols-4" data-testid={`telemetry-panel-${rt.id}`}>
            {(() => {
              const ramTot = Math.max(0, t.ram_total_gb ?? 0);
              const ramUsed = Math.max(0, t.ram_used_gb ?? 0);
              const ramPct = ramTot > 0 ? Math.min(100, (ramUsed / ramTot) * 100) : 0;
              const cpuPct = Math.min(100, Math.max(0, t.cpu_util_pct ?? 0));
              const dTot = Math.max(0, t.disk_total_gb ?? 0);
              const dUsed = Math.max(0, t.disk_used_gb ?? 0);
              const dFree = t.disk_free_gb ?? Math.max(0, dTot - dUsed);
              const dPct = dTot > 0 ? Math.min(100, (dUsed / dTot) * 100) : 0;
              const dCrit = t.disk_free_gb != null && t.disk_free_gb < 10;
              const dLow = t.disk_free_gb != null && t.disk_free_gb < 15;
              const items = [
                { k: `VRAM${t.gpu_util_pct != null ? ` · ${Math.round(t.gpu_util_pct)}%` : ''}`, v: `${vramUsed.toFixed(1)}/${vramTot.toFixed(0)}G`, pct: vramPct, cls: barCls(vramPct) },
                { k: 'RAM', v: ramTot > 0 ? `${ramUsed.toFixed(1)}/${ramTot.toFixed(0)}G` : '—', pct: ramPct, cls: barCls(ramPct) },
                { k: `CPU${t.cpu_cores ? ` · ${t.cpu_cores}C` : ''}`, v: t.cpu_util_pct != null ? `${cpuPct.toFixed(0)}%` : '—', pct: cpuPct, cls: barCls(cpuPct) },
                { k: dLow ? 'SSD 紧张' : 'SSD 余量', v: dTot > 0 ? `${dFree.toFixed(1)}G` : '—', pct: dPct, cls: barCls(dPct, dCrit, dLow) },
              ];
              return items.map((item) => (
                <div key={item.k} className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate" style={{ color: 'var(--text-muted)' }}>{item.k}</span>
                    <span className="cms-num shrink-0 font-medium" style={{ color: 'var(--text-primary)' }}>{item.v}</span>
                  </div>
                  <progress className={item.cls} max={100} value={Number(item.pct.toFixed(1))} aria-label={`${rtLabel} ${item.k}`} />
                </div>
              ));
            })()}
          </div>
        ) : (
          <div className="cms-card-inset space-y-1.5 p-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span style={{ color: 'var(--text-muted)' }}>显存预估</span>
              <span className="cms-num font-medium" style={{ color: 'var(--text-primary)' }}>
                {vramUsed.toFixed(1)} / {vramTot.toFixed(0)} GB ({Math.round(vramPct)}%)
              </span>
            </div>
            <progress className={barCls(vramPct)} max={100} value={Math.round(vramPct)} aria-label={`${rtLabel} 显存预估`} />
          </div>
        )}
      </div>

      {/* Outer Tray Footer: Ports on Left + Engine-Adaptive CTA + Inspect + Overflow on Right */}
      <div className="cms-tray-footer flex-wrap gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5 font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
          {rt.comfy_local_port != null && <span>UI:{rt.comfy_local_port}</span>}
          {rt.llm_local_port != null && <span>LLM:{rt.llm_local_port}</span>}
          {rt.tts_local_port != null && <span>TTS:{rt.tts_local_port}</span>}
          {rt.comfy_local_port == null && rt.llm_local_port == null && rt.tts_local_port == null && (
            <span className="inline-flex items-center gap-1">
              <Clock size={11} aria-hidden="true" />
              {isStarting
                ? (startupProg?.label ? `${rt.status === 'provisioning' ? '准备中' : '启动中'} · 端口待就绪` : '初始化中')
                : active
                  ? '仅内核模式'
                  : '未运行'}
            </span>
          )}
          {(rt.synced_output_count ?? 0) > 0 && (
            <span className="cms-badge cms-badge-success text-[10px]">产出 {rt.synced_output_count}</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {rt.status === 'ready' && hasComfy && rt.comfy_local_port != null && canUsePlayground && (
            <a href={`/comfyui/${rt.id}/`} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-primary cms-btn-sm" data-testid={`open-comfyui-${rt.id}`}>
              <ExternalLink size={12} aria-hidden="true" /><span>打开 ComfyUI</span>
            </a>
          )}
          {rt.status === 'ready' && hasLlm && (
            <button
              type="button"
              className={`cms-btn cms-btn-sm ${comfyUrl ? 'cms-btn-secondary' : 'cms-btn-primary'}`}
              onClick={() => onOpenLlmApi(rt)}
              data-testid={`open-llm-api-${rt.id}`}
            >
              <Code2 size={12} aria-hidden="true" /><span>LLM API</span>
            </button>
          )}
          {rt.status === 'ready' && role === 'notebook' && onOpenNotebook && canUsePlayground && (
            <button
              type="button"
              className="cms-btn cms-btn-primary cms-btn-sm"
              onClick={() => onOpenNotebook(rt)}
              data-testid={`open-notebook-workbench-${rt.id}`}
            >
              <FileCode2 size={12} aria-hidden="true" /><span>笔记本</span>
            </button>
          )}
          {rt.status === 'ready' && rt.comfy_local_port != null && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              onClick={() => onOpenModels(rt)}
              data-testid={`manage-comfy-models-${rt.id}`}
              title="模型与缺模补齐"
            >
              <PackageSearch size={12} aria-hidden="true" /><span>缺模</span>
            </button>
          )}
          {canStop && rt.status === 'provisioning' && (
            <button
              type="button"
              className="cms-btn cms-btn-danger-outline cms-btn-sm"
              disabled={busyFlags.stopping}
              onClick={() => onRequestStop(rt)}
              data-testid={`stop-provisioning-${rt.id}`}
            >
              <Power size={12} aria-hidden="true" /><span>{isRetryingProvision ? '停重试' : '取消'}</span>
            </button>
          )}
          {canLaunch && isInactive && (
            <>
              <button
                type="button"
                className="cms-btn cms-btn-primary cms-btn-sm"
                disabled={Boolean(busyFlags.retryingId) || Boolean(busyFlags.deletingId) || busyFlags.pruning}
                onClick={() => onRetry(rt)}
                data-testid={`retry-runtime-${rt.id}`}
              >
                <RotateCcw size={12} className={busyFlags.retryingId === rt.id ? 'animate-spin' : undefined} aria-hidden="true" />
                <span>{busyFlags.retryingId === rt.id ? '重试中…' : rt.status === 'error' ? '重试启动' : '再次启动'}</span>
              </button>
              <button
                type="button"
                className="cms-btn cms-btn-secondary cms-btn-sm"
                disabled={Boolean(busyFlags.retryingId) || Boolean(busyFlags.deletingId) || busyFlags.pruning}
                onClick={() => onEditRelaunch(rt)}
                data-testid={`edit-relaunch-runtime-${rt.id}`}
              >
                <SlidersHorizontal size={12} aria-hidden="true" /><span>改配重启</span>
              </button>
            </>
          )}
          {!isInactive && (
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => onInspect(rt)}>
              <HardDrive size={12} aria-hidden="true" /><span>详情</span>
            </button>
          )}
          <ActionMenu items={menuItems} />
        </div>
      </div>
    </article>
  );
}
