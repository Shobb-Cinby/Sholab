import { useId, useRef, useState, type FormEvent } from 'react';
import { AlertTriangle, CheckCircle2, KeyRound, LogOut, Moon, OctagonAlert, RefreshCw, Sun, UserRound, X } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type { ThemeMode } from '../hooks/useTheme';
import type { EmergencyStopResultDTO, QuotaUsageDTO, RuntimeDTO, UserRole } from '../types/api';
import { ConfirmDialog } from './ConfirmDialog';
import { ModalSheet } from './ui/ModalSheet';

export interface TelemetryBarProps {
  quota: QuotaUsageDTO | null;
  activeRuntimes: RuntimeDTO[];
  username: string;
  role: UserRole;
  canStopFleet: boolean;
  theme: ThemeMode;
  onToggleTheme: () => void;
  onEmergencyStopComplete: () => Promise<void> | void;
  onOpenOrphans: () => void;
  onLogout: () => void;
  refreshingQuota?: boolean;
  onRefreshQuota?: () => Promise<void> | void;
  pageTitle?: string;
  pageSummary?: string;
  isDesktop?: boolean;
}

export function TelemetryBar({
  quota, activeRuntimes, username, role, canStopFleet, theme, onToggleTheme, onEmergencyStopComplete, onOpenOrphans, onLogout,
  refreshingQuota = false, onRefreshQuota,
  pageTitle = 'GPU 实例舰队', pageSummary, isDesktop = true,
}: TelemetryBarProps) {
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [banner, setBanner] = useState<{ kind: 'success' | 'danger'; message: string; hasOrphans?: boolean } | null>(null);
  const [pwOpen, setPwOpen] = useState(false);
  const [currentPw, setCurrentPw] = useState('');
  const [newPw, setNewPw] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [pwBusy, setPwBusy] = useState(false);
  const [pwError, setPwError] = useState<string | null>(null);
  const popoverId = useId();
  const pwFormId = useId();
  const popoverRef = useRef<HTMLDivElement>(null);

  const orphanCount = quota?.orphan_count ?? 0;
  const activeCount = quota?.active_gpu_count ?? activeRuntimes.length;
  const maxSlots = quota?.max_concurrent_gpus;
  const burnRate = quota?.active_burn_rate_cu_hr ?? 0;
  const balanceText = quota?.balance_cu != null ? quota.balance_cu.toFixed(1) : '—';
  const accountStatus = quota?.account_status ?? (quota?.driver_mode === 'real' ? 'ok' : 'mock');
  const statusDotClass = accountStatus === 'auth_error' || orphanCount > 0
    ? 'cms-status-dot-danger'
    : accountStatus === 'error'
      ? 'cms-status-dot-warning'
      : activeCount > 0
        ? 'cms-status-dot-success'
        : 'cms-status-dot-neutral';
  const ThemeIcon = theme === 'dark' ? Sun : Moon;
  const closePopover = () => { try { popoverRef.current?.hidePopover?.(); } catch { /* ignore */ } };
  const handleOpenPwDialog = () => { closePopover(); setCurrentPw(''); setNewPw(''); setConfirmPw(''); setPwError(null); setPwOpen(true); };

  const handleChangePassword = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (pwBusy) return;
    if (newPw.length < 8) return setPwError('新密码长度至少需要 8 位字符。');
    if (newPw !== confirmPw) return setPwError('两次输入的新密码不一致。');
    setPwBusy(true); setPwError(null);
    try {
      await adminClient.changePassword({ current_password: currentPw, new_password: newPw });
      setPwOpen(false);
      setBanner({ kind: 'success', message: '登录密码已修改，您的其他在线会话已自动失效。' });
    } catch (err) {
      setPwError(err instanceof AdminApiError ? err.message : '修改密码失败，请检查当前密码。');
    } finally { setPwBusy(false); }
  };

  const handleEmergencyStop = async () => {
    if (stopping) return;
    setStopping(true); setBanner(null);
    try {
      const res: EmergencyStopResultDTO = await adminClient.emergencyStop();
      const remBurn = res.remaining_burn_rate_cu_hr ?? res.active_burn_rate_cu_hr ?? 0;
      const remOrphans = res.orphan_count ?? res.orphans?.length ?? 0;
      const ok = res.verified_zero_burn !== false && remBurn <= 0 && remOrphans === 0;
      setBanner(ok
        ? { kind: 'success', message: `紧急全停已完成，已停止 ${res.stopped_count ?? activeRuntimes.length} 个实例，当前燃耗已核验为 0.00 CU/hr。` }
        : { kind: 'danger', hasOrphans: remOrphans > 0, message: `紧急全停已执行，但检测到异常：当前燃耗 ${remBurn.toFixed(2)} CU/hr，残留孤儿会话 ${remOrphans} 个，请立即排查！` });
      setConfirmOpen(false);
      await onEmergencyStopComplete();
    } catch (err) {
      setBanner({ kind: 'danger', message: err instanceof AdminApiError ? err.message : '紧急全停请求失败，请检查网络或立即前往控制台核实。' });
      setConfirmOpen(false);
    } finally { setStopping(false); }
  };

  return (
    <header className="sticky top-0 z-30 w-full" style={{ backgroundColor: 'var(--bg-surface)', borderBlockEnd: '1px solid var(--border-subtle)' }}>
      {isDesktop ? (
        <div className="mx-auto flex h-14 max-w-[1400px] items-center justify-between gap-4 px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className={`cms-status-dot ${statusDotClass}`} aria-hidden="true" />
            <h1 className="m-0 truncate font-display text-[15px] font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>{pageTitle}</h1>
            {pageSummary && <><span aria-hidden="true" style={{ color: 'var(--border-strong)' }}>/</span><span className="truncate text-xs" style={{ color: 'var(--text-secondary)' }}>{pageSummary}</span></>}
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {orphanCount > 0 && (
              <button type="button" onClick={onOpenOrphans} className="cms-badge cms-badge-danger cursor-pointer" title="检测到未受控的孤儿 GPU 会话，点击前往清理">
                <AlertTriangle size={13} strokeWidth={1.75} aria-hidden="true" /><span className="tabular-nums">孤儿会话 {orphanCount}</span>
              </button>
            )}
            <button type="button" onClick={onToggleTheme} className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="切换浅色/深色主题" title="切换浅色/深色主题"><ThemeIcon size={16} strokeWidth={1.75} aria-hidden="true" /></button>
            {canStopFleet && (
              <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" data-testid="emergency-stop-btn" onClick={() => setConfirmOpen(true)}>
                <OctagonAlert size={15} strokeWidth={1.75} aria-hidden="true" /><span>紧急全停</span>
              </button>
            )}
            <div className="flex items-center gap-1.5 ps-2.5" style={{ borderInlineStart: '1px solid var(--border-subtle)' }}>
              <div className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs" style={{ backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }} title={`${username} (${role})`}>
                <span className="cms-status-dot cms-status-dot-success" aria-hidden="true" />
                <span className="max-w-[100px] truncate font-medium">{username}</span>
                <span style={{ color: 'var(--text-muted)' }}>({role})</span>
              </div>
              <button type="button" onClick={handleOpenPwDialog} className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="修改密码" title="修改个人登录密码" data-testid="change-password-open-btn"><KeyRound size={14} strokeWidth={1.75} aria-hidden="true" /><span>改密</span></button>
              <button type="button" onClick={onLogout} className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="退出登录" title="退出登录"><LogOut size={14} strokeWidth={1.75} aria-hidden="true" /><span>退出</span></button>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex h-14 items-center justify-between gap-2 px-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-2">
            <svg width={28} height={28} viewBox="0 0 32 32" fill="none" aria-hidden="true" className="shrink-0"><rect width="32" height="32" rx="8" fill="var(--accent)" /><rect x="7.5" y="7.5" width="7" height="7" rx="1.75" fill="#ffffff" /><rect x="17.5" y="7.5" width="7" height="7" rx="1.75" fill="#ffffff" fillOpacity="0.6" /><rect x="7.5" y="17.5" width="7" height="7" rx="1.75" fill="#ffffff" fillOpacity="0.6" /><rect x="17.5" y="17.5" width="7" height="7" rx="1.75" fill="#ffffff" /></svg>
            <div className="min-w-0 leading-tight">
              <div className="truncate font-display text-sm font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>Colab Studio</div>
              <div className="truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>{pageTitle}</div>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <div className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-mono-data" style={{ backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }} title={`剩余 ${balanceText} CU · 燃耗 ${burnRate.toFixed(2)} CU/hr · 槽位 ${activeCount}/${maxSlots ?? '—'}`}>
              <span className={`cms-status-dot ${statusDotClass}`} aria-hidden="true" /><span>{balanceText} CU · {activeCount}/{maxSlots ?? '—'}</span>
            </div>
            <button type="button" onClick={onToggleTheme} className="cms-topbar-icon-btn cms-topbar-icon-btn-ghost" aria-label="切换浅色/深色主题" title="切换浅色/深色主题"><ThemeIcon size={18} strokeWidth={1.75} aria-hidden="true" /></button>
            <button type="button" popoverTarget={popoverId} className="cms-topbar-icon-btn" aria-label="账号与安全菜单" aria-haspopup="menu" title="账号与安全菜单" data-testid="mobile-account-menu-btn">
              <UserRound size={18} strokeWidth={1.8} aria-hidden="true" />
              {orphanCount > 0 || accountStatus === 'auth_error' || accountStatus === 'error' ? (
                <span className="absolute top-1 right-1 h-2 w-2 rounded-full" style={{ backgroundColor: accountStatus === 'error' && orphanCount === 0 ? 'var(--warning-solid)' : 'var(--danger-solid)', boxShadow: '0 0 0 1.5px var(--bg-subtle)' }} aria-hidden="true" />
              ) : null}
            </button>
          </div>
          <div id={popoverId} ref={popoverRef} popover="auto" className="cms-popover" role="region" aria-label="账号与安全操作">
            <div className="flex items-center justify-between gap-2 px-4 py-3" style={{ backgroundColor: 'var(--bg-subtle)', borderBlockEnd: '1px solid var(--border-subtle)' }}>
              <div className="min-w-0">
                <div className="flex items-center gap-2"><span className="truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{username}</span><span className="cms-badge cms-badge-neutral">{role}</span></div>
                {quota?.account_email && <div className="mt-0.5 truncate font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>{quota.account_email}</div>}
                <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs font-mono-data" style={{ color: 'var(--text-secondary)' }}>
                  <span>剩余 {balanceText} CU</span><span>·</span><span>燃耗 {burnRate.toFixed(2)} CU/hr</span><span>·</span><span>{accountStatus === 'auth_error' ? '认证异常' : accountStatus === 'error' ? '获取异常' : quota?.driver_mode ?? 'mock'}</span>
                </div>
                {quota?.account_error && <div role="alert" className="mt-1.5 rounded px-2 py-1 text-[11px]" style={{ backgroundColor: accountStatus === 'auth_error' ? 'var(--danger-bg)' : 'var(--warning-bg)', color: accountStatus === 'auth_error' ? 'var(--danger-text)' : 'var(--warning-text)' }}>{quota.account_error}</div>}
              </div>
              <button type="button" onClick={closePopover} aria-label="关闭菜单" className="inline-flex h-11 w-11 shrink-0 cursor-pointer items-center justify-center rounded-md border-0 bg-transparent" style={{ color: 'var(--text-secondary)' }}><X size={16} strokeWidth={1.75} aria-hidden="true" /></button>
            </div>
            <div className="flex flex-col gap-1.5 p-2.5">
              {onRefreshQuota && (
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary w-full justify-start"
                  data-testid="mobile-refresh-account-status-btn"
                  aria-disabled={refreshingQuota}
                  aria-busy={refreshingQuota}
                  style={refreshingQuota ? { opacity: 0.65, cursor: 'wait' } : undefined}
                  onClick={() => { if (!refreshingQuota) void onRefreshQuota(); }}
                >
                  <RefreshCw size={16} strokeWidth={1.75} className={refreshingQuota ? 'animate-spin' : undefined} aria-hidden="true" />
                  <span>{refreshingQuota ? '正在刷新 Colab 账号状态…' : '刷新 Colab 账号状态'}</span>
                </button>
              )}
              {orphanCount > 0 && <button type="button" onClick={() => { closePopover(); onOpenOrphans(); }} className="cms-btn cms-btn-danger-outline w-full justify-start"><AlertTriangle size={16} strokeWidth={1.75} aria-hidden="true" /><span className="tabular-nums">孤儿会话告警 ({orphanCount}) · 前往清理</span></button>}
              <button type="button" onClick={handleOpenPwDialog} className="cms-btn cms-btn-ghost w-full justify-start" data-testid="change-password-open-btn"><KeyRound size={16} strokeWidth={1.75} aria-hidden="true" /><span>修改密码</span></button>
              {canStopFleet && <button type="button" className="cms-btn cms-btn-danger-outline w-full justify-start" data-testid="emergency-stop-btn" onClick={() => { closePopover(); setConfirmOpen(true); }}><OctagonAlert size={16} strokeWidth={1.75} aria-hidden="true" /><span>紧急全停所有 GPU</span></button>}
              <div className="my-1" style={{ borderBlockStart: '1px solid var(--border-subtle)' }} />
              <button type="button" onClick={() => { closePopover(); onLogout(); }} className="cms-btn cms-btn-ghost w-full justify-start"><LogOut size={16} strokeWidth={1.75} aria-hidden="true" /><span>退出登录</span></button>
            </div>
          </div>
        </div>
      )}

      {banner && (
        <div role={banner.kind === 'danger' ? 'alert' : 'status'} className="px-4 py-2 text-xs sm:px-6 sm:text-sm" style={{ backgroundColor: banner.kind === 'success' ? 'var(--success-bg)' : 'var(--danger-bg)', color: banner.kind === 'success' ? 'var(--success-text)' : 'var(--danger-text)', borderBlockStart: `1px solid ${banner.kind === 'success' ? 'var(--success-border)' : 'var(--danger-border)'}` }}>
          <div className="mx-auto flex max-w-[1400px] items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {banner.kind === 'success' ? <CheckCircle2 size={16} strokeWidth={1.75} aria-hidden="true" className="shrink-0" /> : <AlertTriangle size={16} strokeWidth={1.75} aria-hidden="true" className="shrink-0" />}
              <span>{banner.message}</span>
              {banner.hasOrphans && <button type="button" onClick={onOpenOrphans} className="cursor-pointer border-0 bg-transparent font-semibold underline" style={{ color: 'inherit' }}>前往清理孤儿会话</button>}
            </div>
            <button type="button" onClick={() => setBanner(null)} aria-label="关闭提示" className="cursor-pointer rounded border-0 bg-transparent p-1" style={{ color: 'inherit' }}><X size={15} strokeWidth={1.75} aria-hidden="true" /></button>
          </div>
        </div>
      )}

      <ConfirmDialog open={confirmOpen} title="确认紧急全停所有 GPU" confirmLabel="确认紧急全停" variant="danger" busy={stopping} testId="emergency-stop-dialog" confirmTestId="confirm-emergency-stop-btn" onConfirm={() => void handleEmergencyStop()} onClose={() => { if (!stopping) setConfirmOpen(false); }}>
        <div className="space-y-3">
          <p className="m-0 leading-relaxed" style={{ color: 'var(--text-primary)' }}>此操作将立即终止所有活跃的 Colab GPU 运行时并断开本地隧道，未完成的推理任务将被中断。</p>
          {activeRuntimes.length > 0 ? (
            <div className="cms-card-inset p-3">
              <div className="mb-2 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>当前受影响的活跃实例（{activeRuntimes.length} 个）：</div>
              <ul className="m-0 list-none space-y-1.5 p-0 text-xs">
                {activeRuntimes.map((rt) => (
                  <li key={rt.id} className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium" style={{ color: 'var(--text-primary)' }} title={rt.gpu_model_name || rt.gpu_variant || rt.gpu_type}>{rt.gpu_variant || rt.gpu_type} · {rt.models.join(', ') || '无挂载模型'}</span>
                    <span className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>{rt.cu_per_hour.toFixed(2)} CU/hr</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="m-0 text-xs" style={{ color: 'var(--text-secondary)' }}>当前没有活跃的受管 GPU 实例；执行后仍将扫描并清理可能存在的孤儿会话。</p>
          )}
        </div>
      </ConfirmDialog>

      <ModalSheet open={pwOpen} title={`修改登录密码 (${username})`} size="narrow" lightDismiss={false} busy={pwBusy} onClose={() => { if (!pwBusy) setPwOpen(false); }} footer={<><button type="button" className="cms-btn cms-btn-secondary" disabled={pwBusy} onClick={() => setPwOpen(false)}>取消</button><button type="submit" form={pwFormId} className="cms-btn cms-btn-primary" disabled={pwBusy}>{pwBusy ? '保存中…' : '确认修改密码'}</button></>}>
        <form id={pwFormId} onSubmit={(e) => void handleChangePassword(e)} className="flex flex-col gap-4 text-sm">
          {pwError && <div role="alert" className="rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>{pwError}</div>}
          <div className="flex flex-col gap-1.5"><label htmlFor="self-current-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>当前密码</label><input id="self-current-password" name="current_password" type="password" autoComplete="current-password" required autoFocus value={currentPw} onChange={(e) => setCurrentPw(e.target.value)} className="cms-input" /></div>
          <div className="flex flex-col gap-1.5"><label htmlFor="self-new-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>新密码（至少 8 位）</label><input id="self-new-password" name="new_password" type="password" autoComplete="new-password" minLength={8} required value={newPw} onChange={(e) => setNewPw(e.target.value)} className="cms-input" /></div>
          <div className="flex flex-col gap-1.5"><label htmlFor="self-confirm-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>确认新密码</label><input id="self-confirm-password" name="confirm_new_password" type="password" autoComplete="new-password" minLength={8} required value={confirmPw} onChange={(e) => setConfirmPw(e.target.value)} className="cms-input" /></div>
        </form>
      </ModalSheet>
    </header>
  );
}
