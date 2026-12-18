import {
  AlertTriangle, Check, CheckCircle2, Circle, Code2, Copy, ExternalLink, FileCode2,
  FolderSync, Loader2, PackageSearch, Power, RotateCcw, ShieldAlert, Terminal,
} from 'lucide-react';
import { SideDrawer } from '../../components/ui/SideDrawer';
import type { EventRecordDTO, ModelSpecDTO, RuntimeDTO, StartupStepStatus } from '../../types/api';
import { safeHttpUrl } from '../../utils/safeUrl';
import { hasLlmCapability, isLlamaServerModel, isRuntimeActive } from './poolUtils';

export interface RuntimeInspectorDrawerProps {
  runtime: RuntimeDTO | null;
  modelMap: Map<string, ModelSpecDTO>;
  events: EventRecordDTO[];
  copiedKey: string | null;
  canLaunch: boolean;
  canStop: boolean;
  canUsePlayground: boolean;
  nowMs: number;
  confirmingDrive: boolean;
  mountingDrive: boolean;
  syncingDrive?: boolean;
  onClose: () => void;
  onCopy: (key: string, text: string) => void;
  onOpenNotebook?: (rt: RuntimeDTO) => void;
  onOpenLlmApi: (rt: RuntimeDTO) => void;
  onOpenModels: (rt: RuntimeDTO) => void;
  onConfirmDriveAuth: (rt: RuntimeDTO) => void;
  onRetryDriveMount: (rt: RuntimeDTO) => void;
  onSyncDriveNow?: (rt: RuntimeDTO) => void;
  onRequestStop: (rt: RuntimeDTO) => void;
}

const fmtTime = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString('zh-CN', { hour12: false });
};

const fmtElapsed = (iso: string | null | undefined, nowMs: number): string | null => {
  if (!iso) return null;
  const started = Date.parse(iso);
  if (!Number.isFinite(started)) return null;
  const sec = Math.max(0, Math.floor((nowMs - started) / 1000));
  return `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
};

const DRIVE_LABELS: Record<string, string> = {
  disabled: '未启用',
  pending: '等待连接',
  mounting: '同步初始化中…',
  auth_required: '待一次性授权',
  mounted: '已就绪',
  error: '连接失败',
};

const STEP_TONE: Record<StartupStepStatus, { color: string; bg: string; border: string }> = {
  done: { color: 'var(--success-text)', bg: 'var(--success-bg)', border: 'var(--success-border)' },
  active: { color: 'var(--accent-soft-text)', bg: 'var(--accent-soft-bg)', border: 'var(--accent-soft-border)' },
  warning: { color: 'var(--warning-text)', bg: 'var(--warning-bg)', border: 'var(--warning-border)' },
  error: { color: 'var(--danger-text)', bg: 'var(--danger-bg)', border: 'var(--danger-border)' },
  pending: { color: 'var(--text-muted)', bg: 'var(--bg-surface)', border: 'var(--border-subtle)' },
};

/**
 * Right-side native <dialog> Inspector Drawer keeping Fleet cards decluttered while
 * surfacing full hardware telemetry, mounted models, endpoints, and runtime-scoped SSE logs.
 */
export function RuntimeInspectorDrawer({
  runtime: rt, modelMap, events, copiedKey, canLaunch, canStop, canUsePlayground,
  nowMs, confirmingDrive, mountingDrive, syncingDrive = false,
  onClose, onCopy, onOpenNotebook, onOpenLlmApi, onOpenModels,
  onConfirmDriveAuth, onRetryDriveMount, onSyncDriveNow, onRequestStop,
}: RuntimeInspectorDrawerProps) {
  const active = rt ? isRuntimeActive(rt.status) : false;
  const isStarting = rt ? (rt.status === 'provisioning' || rt.status === 'bootstrapping') : false;
  const scopedEvents = rt ? events.filter((e) => e.runtime_id === rt.id).slice(0, 40) : [];
  const hasLlm = rt ? active && hasLlmCapability(rt, modelMap) : false;
  const comfyUrl = rt && active && rt.comfy_local_port != null
    ? (rt.comfy_url || (typeof window !== 'undefined' ? `${window.location.origin}/comfyui/${rt.id}/` : `/comfyui/${rt.id}/`))
    : null;
  const llmBaseUrl = rt && hasLlm
    ? (rt.direct_endpoint_url || (typeof window !== 'undefined' ? `${window.location.origin}/instances/${rt.id}/v1` : `/instances/${rt.id}/v1`))
    : null;
  const t = rt?.telemetry ?? null;
  const prog = rt?.startup_progress ?? null;
  const elapsed = rt && isStarting ? fmtElapsed(prog?.started_at ?? rt.created_at, nowMs) : null;

  return (
    <SideDrawer
      open={rt !== null}
      title={rt ? (rt.label?.trim() || `实例 ${rt.id.slice(0, 8)}`) : '实例检视'}
      subtitle={rt ? `${rt.gpu_variant || rt.gpu_type} · ${rt.id}${rt.endpoint_id ? ` · ${rt.endpoint_id}` : ''}` : undefined}
      size="wide"
      testId="runtime-inspector-drawer"
      onClose={onClose}
      footer={rt && (
        <>
          {rt.status === 'ready' && rt.gdrive_enabled && canUsePlayground && onSyncDriveNow && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={syncingDrive}
              onClick={() => onSyncDriveNow(rt)}
              data-testid={`inspector-sync-drive-${rt.id}`}
            >
              {syncingDrive ? (
                <Loader2 size={14} className="animate-spin" aria-hidden="true" />
              ) : (
                <FolderSync size={14} aria-hidden="true" />
              )}
              <span>{syncingDrive ? '同步 Drive 中…' : '立即同步 Drive'}</span>
            </button>
          )}
          {rt.status === 'ready' && onOpenNotebook && canUsePlayground && (
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => { onClose(); onOpenNotebook(rt); }}>
              <FileCode2 size={14} aria-hidden="true" /><span>笔记本调试台</span>
            </button>
          )}
          {rt.status === 'ready' && rt.comfy_local_port != null && (
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => { onClose(); onOpenModels(rt); }}>
              <PackageSearch size={14} aria-hidden="true" /><span>模型与缺模</span>
            </button>
          )}
          {hasLlm && (
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => { onClose(); onOpenLlmApi(rt); }}>
              <Code2 size={14} aria-hidden="true" /><span>LLM API 接入</span>
            </button>
          )}
          {rt.status === 'ready' && comfyUrl && canUsePlayground && (
            <a href={`/comfyui/${rt.id}/`} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-primary cms-btn-sm">
              <ExternalLink size={14} aria-hidden="true" /><span>打开 ComfyUI</span>
            </a>
          )}
          {canStop && active && (
            <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => { onClose(); onRequestStop(rt); }}>
              <Power size={14} aria-hidden="true" /><span>停止实例</span>
            </button>
          )}
        </>
      )}
    >
      {rt && (
        <div className="space-y-5 text-sm">
          {/* Core Status & Spec Matrix */}
          <dl className="cms-card-inset m-0 grid grid-cols-2 gap-3 p-4 text-xs sm:grid-cols-3">
            <div>
              <dt style={{ color: 'var(--text-muted)' }}>实机规格 / 费率</dt>
              <dd
                className="m-0 mt-1 font-mono-data font-semibold"
                title={rt.gpu_model_name || rt.gpu_variant || rt.gpu_type}
              >
                {rt.gpu_variant || rt.gpu_type} · {rt.cu_per_hour.toFixed(2)} CU/hr
              </dd>
              {rt.gpu_model_name && (
                <div className="mt-0.5 truncate text-[11px]" style={{ color: 'var(--text-muted)' }} title={rt.gpu_model_name}>
                  {rt.gpu_model_name}
                </div>
              )}
            </div>
            <div><dt style={{ color: 'var(--text-muted)' }}>实时在途并发</dt><dd className="m-0 mt-1 font-mono-data font-semibold">{rt.inflight_requests ?? 0} req</dd></div>
            <div><dt style={{ color: 'var(--text-muted)' }}>保活策略</dt><dd className="m-0 mt-1 font-medium">{rt.keep_alive_policy === 'auto_respawn' ? `7×24 (${rt.respawn_count}/${rt.max_daily_respawns})` : rt.keep_alive_policy === 'manual_sticky' ? '单周期常驻' : `空闲 ${Math.round(rt.idle_timeout_sec / 60)}m`}</dd></div>
            <div><dt style={{ color: 'var(--text-muted)' }}>挂载模式</dt><dd className="m-0 mt-1 font-medium">{rt.instance_mode} · {rt.launch_mode ?? 'standard'}</dd></div>
            <div><dt style={{ color: 'var(--text-muted)' }}>Google Drive</dt><dd className="m-0 mt-1 font-medium">{rt.gdrive_enabled ? `${DRIVE_LABELS[rt.drive_mount_status ?? 'pending'] ?? rt.drive_mount_status} (${rt.gdrive_folder})` : '未启用'}</dd></div>
            <div><dt style={{ color: 'var(--text-muted)' }}>同步产出 / SSH</dt><dd className="m-0 mt-1 font-mono-data font-medium">{rt.synced_output_count ?? 0} 项 · {rt.ssh_available === false ? '仅内核' : 'SSH 正常'}</dd></div>
          </dl>

          {/* Actionable Google Drive Status inside Inspector */}
          {active && rt.drive_mount_status === 'auth_required' && (() => {
            const safeDriveUrl = safeHttpUrl(rt.drive_auth_url);
            return (
            <section
              role="alert"
              className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl px-3.5 py-3 text-xs"
              style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}
            >
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex items-center gap-1.5 font-semibold">
                  <FolderSync size={14} aria-hidden="true" />
                  <span>{confirmingDrive ? '正在提交 Google Drive 授权确认…' : 'Google Drive 待一次性授权'}</span>
                </div>
                <p className="m-0 opacity-90">
                  {safeDriveUrl
                    ? '请先点「打开授权页」同意访问，再点「我已授权」触发挂载与软链。'
                    : '服务重启后旧授权链接已失效，请点「重新发起挂载」获取新授权页（或自动走常驻 rclone 挂载）。'}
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
                        disabled={confirmingDrive}
                        onClick={() => onConfirmDriveAuth(rt)}
                      >
                        {confirmingDrive ? <Loader2 size={12} className="animate-spin" aria-hidden="true" /> : <Check size={12} aria-hidden="true" />}
                        <span>{confirmingDrive ? '确认挂载中…' : '我已授权'}</span>
                      </button>
                    )}
                  </>
                ) : (
                  canLaunch && (
                    <button
                      type="button"
                      className="cms-btn cms-btn-primary cms-btn-sm"
                      disabled={mountingDrive}
                      onClick={() => onRetryDriveMount(rt)}
                    >
                      {mountingDrive ? <Loader2 size={12} className="animate-spin" aria-hidden="true" /> : <RotateCcw size={12} aria-hidden="true" />}
                      <span>{mountingDrive ? '挂载中…' : '重新发起挂载'}</span>
                    </button>
                  )
                )}
              </div>
            </section>
            );
          })()}

          {active && rt.drive_mount_status === 'mounting' && (
            <section
              role="status"
              aria-live="polite"
              className="flex items-start gap-2 rounded-xl px-3.5 py-2.5 text-xs"
              style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', border: '1px solid var(--accent-soft-border)' }}
            >
              <Loader2 size={14} className="mt-0.5 shrink-0 animate-spin" aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <div className="font-semibold">Google Drive 正在挂载与建立目录软链…</div>
                <div className="mt-0.5 opacity-90">
                  {prog?.steps.find((s) => s.key === 'gdrive')?.detail || `目标目录 MyDrive/${rt.gdrive_folder || 'ColabStudio'}，完成后自动更新。`}
                </div>
              </div>
            </section>
          )}

          {active && rt.gdrive_enabled && rt.drive_mount_status === 'error' && (
            <section
              role="alert"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 text-xs"
              style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}
            >
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="font-semibold">Google Drive 挂载失败</div>
                {rt.drive_error_message && <p className="m-0 break-words opacity-90">{rt.drive_error_message}</p>}
              </div>
              {canLaunch && (
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                  disabled={mountingDrive}
                  onClick={() => onRetryDriveMount(rt)}
                >
                  {mountingDrive ? <Loader2 size={12} className="animate-spin" aria-hidden="true" /> : <RotateCcw size={12} aria-hidden="true" />}
                  <span>{mountingDrive ? '挂载中…' : '重试挂载'}</span>
                </button>
              )}
            </section>
          )}

          {/* Startup Progress Timeline (Provisioning / Bootstrapping / Startup Failure) */}
          {prog && (
            <section className="space-y-2.5" data-testid="inspector-startup-progress">
              <div className="flex items-center justify-between gap-2 text-xs">
                <h2 className="m-0 flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  {isStarting && <Loader2 size={13} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />}
                  <span>启动阶段明细（{prog.step_index}/{prog.step_total}）</span>
                </h2>
                <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
                  {[elapsed ? `已耗时 ${elapsed}` : '', `更新于 ${fmtTime(prog.updated_at)}`].filter(Boolean).join(' · ')}
                </span>
              </div>
              <div className="cms-card-inset space-y-3 p-3.5 text-xs">
                <div className="space-y-1">
                  <div className="font-semibold" style={{ color: 'var(--text-primary)' }}>{prog.label}</div>
                  {prog.detail && (
                    <div className="font-mono-data break-words text-[11px]" style={{ color: 'var(--text-secondary)' }}>{prog.detail}</div>
                  )}
                </div>
                {prog.steps.length > 0 && (
                  <ol className="m-0 list-none space-y-1.5 p-0">
                    {prog.steps.map((step) => {
                      const tone = STEP_TONE[step.status];
                      return (
                        <li
                          key={step.key}
                          className="flex items-start justify-between gap-2 rounded-lg px-2.5 py-2"
                          style={{ backgroundColor: tone.bg, color: tone.color, border: `1px solid ${tone.border}` }}
                        >
                          <div className="flex min-w-0 flex-1 items-start gap-2">
                            <span className="mt-0.5 shrink-0">
                              {step.status === 'done' ? (
                                <CheckCircle2 size={13} aria-hidden="true" />
                              ) : step.status === 'active' ? (
                                <Loader2 size={13} className="animate-spin" aria-hidden="true" />
                              ) : step.status === 'warning' || step.status === 'error' ? (
                                <AlertTriangle size={13} aria-hidden="true" />
                              ) : (
                                <Circle size={11} className="opacity-60" aria-hidden="true" />
                              )}
                            </span>
                            <div className="min-w-0 flex-1">
                              <div className="font-medium">{step.label}</div>
                              {step.detail && (
                                <div className="mt-0.5 break-words font-mono-data text-[11px] opacity-90">{step.detail}</div>
                              )}
                            </div>
                          </div>
                          {(step.finished_at || step.started_at) && (
                            <span className="shrink-0 font-mono-data text-[10px] opacity-80">
                              {fmtTime(step.finished_at ?? step.started_at!)}
                            </span>
                          )}
                        </li>
                      );
                    })}
                  </ol>
                )}
                {prog.recent_logs.length > 0 && (
                  <div className="cms-terminal max-h-40 overflow-y-auto rounded-lg p-2.5 text-[11px] leading-relaxed">
                    {prog.recent_logs.map((ln, idx) => (
                      <div key={`${idx}-${ln.slice(0, 16)}`} className="break-all py-0.5">{ln}</div>
                    ))}
                  </div>
                )}
              </div>
            </section>
          )}

          {/* Hardware Telemetry Details */}
          {t && (
            <section className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <h2 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>实时硬件遥测（来源：{t.source}）</h2>
                <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
                  {[t.gpu_temp_c != null ? `${Math.round(t.gpu_temp_c)}°C` : '', t.gpu_power_w != null ? `${Math.round(t.gpu_power_w)}W` : '', fmtTime(t.collected_at)].filter(Boolean).join(' · ')}
                </span>
              </div>
              <div className="cms-card grid grid-cols-2 gap-3 p-3.5 text-xs sm:grid-cols-4">
                <div><div style={{ color: 'var(--text-muted)' }}>VRAM</div><div className="mt-1 font-mono-data font-semibold">{(t.vram_used_gb ?? 0).toFixed(1)} / {(t.vram_total_gb ?? rt.vram_total_gb).toFixed(1)} GB</div></div>
                <div><div style={{ color: 'var(--text-muted)' }}>系统 RAM</div><div className="mt-1 font-mono-data font-semibold">{t.ram_total_gb ? `${(t.ram_used_gb ?? 0).toFixed(1)} / ${t.ram_total_gb.toFixed(1)} GB` : '—'}</div></div>
                <div><div style={{ color: 'var(--text-muted)' }}>CPU / 队列</div><div className="mt-1 font-mono-data font-semibold">{t.cpu_util_pct != null ? `${t.cpu_util_pct.toFixed(1)}%` : '—'} · Q:{t.queue_running}/{t.queue_pending}</div></div>
                <div><div style={{ color: 'var(--text-muted)' }}>SSD 余量</div><div className="mt-1 font-mono-data font-semibold">{t.disk_free_gb != null ? `${t.disk_free_gb.toFixed(1)} GB` : '—'}</div></div>
              </div>
            </section>
          )}

          {/* Direct Endpoints */}
          {(comfyUrl || llmBaseUrl || rt.colab_web_url) && (
            <section className="space-y-2">
              <h2 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>直连地址与隧道端口</h2>
              <div className="space-y-2">
                {comfyUrl && (
                  <div className="cms-card-inset flex items-center justify-between gap-2 p-2.5 text-xs">
                    <div className="min-w-0 flex-1">
                      <span className="cms-badge cms-badge-info me-2 font-mono-data">ComfyUI :{rt.comfy_local_port}</span>
                      <code className="font-mono-data break-all" style={{ color: 'var(--text-primary)' }}>{comfyUrl}</code>
                    </div>
                    <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0" onClick={() => onCopy(`ins-comfy-${rt.id}`, comfyUrl)}>
                      {copiedKey === `ins-comfy-${rt.id}` ? <Check size={13} /> : <Copy size={13} />}<span>复制</span>
                    </button>
                  </div>
                )}
                {llmBaseUrl && (
                  <div className="cms-card-inset flex items-center justify-between gap-2 p-2.5 text-xs">
                    <div className="min-w-0 flex-1">
                      <span className="cms-badge cms-badge-info me-2 font-mono-data">OpenAI Base URL</span>
                      <code className="font-mono-data break-all" style={{ color: 'var(--text-primary)' }}>{llmBaseUrl}</code>
                    </div>
                    <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0" onClick={() => onCopy(`ins-llm-${rt.id}`, llmBaseUrl)}>
                      {copiedKey === `ins-llm-${rt.id}` ? <Check size={13} /> : <Copy size={13} />}<span>复制</span>
                    </button>
                  </div>
                )}
                {(() => {
                  const safeColabUrl = safeHttpUrl(rt.colab_web_url);
                  return safeColabUrl ? (
                    <div className="cms-card-inset flex items-center justify-between gap-2 p-2.5 text-xs">
                      <div className="min-w-0 flex-1">
                        <span className="cms-badge cms-badge-neutral me-2 font-mono-data">Colab Web</span>
                        <code className="font-mono-data break-all" style={{ color: 'var(--text-primary)' }}>{safeColabUrl}</code>
                      </div>
                      <a href={safeColabUrl} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0">
                        <ExternalLink size={13} aria-hidden="true" /><span>打开</span>
                      </a>
                    </div>
                  ) : null;
                })()}
              </div>
            </section>
          )}

          {/* Mounted Models & Compliance */}
          <section className="space-y-2">
            <h2 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>已挂载模型（{rt.models.length}）</h2>
            {rt.models.length === 0 ? (
              <div className="cms-card-inset p-3 text-xs" style={{ color: 'var(--text-muted)' }}>
                未预装目录模型（纯净 ComfyUI 或自定义笔记本模式，可按需热下载权重）。
              </div>
            ) : (
              <ul className="m-0 list-none space-y-2 p-0">
                {rt.models.map((mid) => {
                  const spec = modelMap.get(mid);
                  const tier = spec?.license_tier ?? 'permissive';
                  const bCls = tier === 'restricted' ? 'cms-badge-danger' : tier === 'non_commercial' ? 'cms-badge-warning' : 'cms-badge-success';
                  return (
                    <li key={mid} className="cms-card-inset space-y-1 p-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>{spec?.display_name ?? mid}</span>
                          {spec && <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>{spec.precision} · {spec.vram_gb} GB</span>}
                          {isLlamaServerModel(spec) && <span className="cms-badge cms-badge-info font-mono-data">llama-server</span>}
                        </div>
                        {spec && (
                          <span className={`cms-badge ${bCls}`}>
                            {tier === 'restricted' && <ShieldAlert size={11} aria-hidden="true" />}
                            <span>{spec.license_name}</span>
                          </span>
                        )}
                      </div>
                      {spec?.license_warning && (
                        <p className="m-0 flex items-start gap-1.5" style={{ color: tier === 'restricted' ? 'var(--danger-text)' : 'var(--warning-text)' }}>
                          <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden="true" />
                          <span>{spec.license_warning}</span>
                        </p>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          {/* Runtime-Scoped SSE Events */}
          <section className="space-y-2">
            <h2 className="m-0 flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
              <Terminal size={13} aria-hidden="true" /><span>该实例实时事件日志（{scopedEvents.length}）</span>
            </h2>
            <div className="cms-terminal max-h-56 overflow-y-auto rounded-xl p-3 text-[11px] leading-relaxed">
              {scopedEvents.length === 0 ? (
                <div style={{ color: 'var(--text-terminal-muted)' }}>当前会话期间暂无该实例的事件记录。</div>
              ) : (
                scopedEvents.map((ev, i) => (
                  <div key={`${ev.id}-${i}`} className="flex items-start gap-2 py-0.5">
                    <span className="shrink-0" style={{ color: 'var(--text-terminal-muted)' }}>{fmtTime(ev.created_at)}</span>
                    <span className="shrink-0 font-semibold" style={{ color: '#93abff' }}>{ev.event_type}</span>
                    <span className="min-w-0 break-all">{JSON.stringify(ev.payload).slice(0, 220)}</span>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      )}
    </SideDrawer>
  );
}
