import { lazy, Suspense, useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle, CheckCircle2, ChevronRight, KeyRound, Loader2, LogOut, Menu, Moon,
  OctagonAlert, PanelLeftClose, PanelLeftOpen, Plus, RefreshCw, Search, Sun, UserRound, X,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ModalSheet } from '../components/ui/ModalSheet';
import { SideDrawer } from '../components/ui/SideDrawer';
import { ToastHost } from '../components/ui/ToastHost';
import type { EmergencyStopResultDTO, RuntimeDTO } from '../types/api';
import { CommandPalette } from './CommandPalette';
import { matchNavRoute, NAV_GROUPS, NAV_ROUTES } from './navigation';
import { queryKeys } from './queryClient';
import { useCatalogQuery, useQuotaQuery, useRuntimesQuery, useTrackerFeedQuery } from './useStudioQueries';
import { useWorkspaceUI } from './WorkspaceUIContext';

const GpuLauncherDialog = lazy(() =>
  import('../components/GpuLauncherDialog').then((m) => ({ default: m.GpuLauncherDialog })),
);
const RuntimeModelsDialog = lazy(() =>
  import('../components/RuntimeModelsDialog').then((m) => ({ default: m.RuntimeModelsDialog })),
);
const LlmApiConnectDialog = lazy(() =>
  import('../components/LlmApiConnectPanel').then((m) => ({ default: m.LlmApiConnectDialog })),
);

function useIsDesktop(): boolean {
  const [isDesktop, setIsDesktop] = useState(() => (
    typeof window !== 'undefined' ? window.matchMedia('(min-width: 1024px)').matches : true
  ));
  useEffect(() => {
    const mq = window.matchMedia('(min-width: 1024px)');
    const onChange = (e: MediaQueryListEvent) => setIsDesktop(e.matches);
    setIsDesktop(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  return isDesktop;
}

function formatSyncTime(iso?: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleTimeString('zh-CN', { hour12: false });
}

function isRuntimeActive(rt: RuntimeDTO): boolean {
  return rt.status === 'provisioning' || rt.status === 'bootstrapping' || rt.status === 'ready' || rt.status === 'stopping';
}

export function AppShell() {
  const isDesktop = useIsDesktop();
  const location = useLocation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const {
    adminMe, settings, hasPerm, theme, toggleTheme, logout,
    sidebarCollapsed, toggleSidebar,
    openLauncher, closeLauncher, launcherOpen, launcherPreset,
    modelsDialogReq, closeModelsDialog, setModelsDialogRuntimeId,
    llmConnectReq, closeLlmConnectDialog,
    paletteOpen, setPaletteOpen, openPalette,
    refreshingQuota, quotaRefreshError, quotaRefreshNotice, refreshQuotaManual,
    toasts, notify, dismissToast,
  } = useWorkspaceUI();

  // Global ⌘K / Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen(!paletteOpen);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [paletteOpen, setPaletteOpen]);

  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: quota = null } = useQuotaQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);
  const canSeeModels = hasPerm('settings:manage');
  const { data: trackerFeed } = useTrackerFeedQuery(canSeeModels && canReadFleet, 150);

  const [moreDrawerOpen, setMoreDrawerOpen] = useState(false);
  const [emergencyOpen, setEmergencyOpen] = useState(false);
  const [emergencyBusy, setEmergencyBusy] = useState(false);
  const [emergencyBanner, setEmergencyBanner] = useState<{ kind: 'success' | 'danger'; message: string; hasOrphans?: boolean } | null>(null);
  const [pwOpen, setPwOpen] = useState(false);
  const [currentPw, setCurrentPw] = useState('');
  const [newPw, setNewPw] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [pwBusy, setPwBusy] = useState(false);
  const [pwError, setPwError] = useState<string | null>(null);
  const popoverId = useId();
  const pwFormId = useId();
  const popoverRef = useRef<HTMLDivElement>(null);

  const visibleRoutes = useMemo(() => NAV_ROUTES.filter((r) => r.canAccess(hasPerm)), [hasPerm]);
  const mobilePrimaryRoutes = useMemo(() => visibleRoutes.filter((r) => r.mobilePrimary).slice(0, 4), [visibleRoutes]);
  const mobileOverflowRoutes = useMemo(
    () => visibleRoutes.filter((r) => !mobilePrimaryRoutes.some((p) => p.id === r.id)),
    [visibleRoutes, mobilePrimaryRoutes],
  );
  const hasAnyVisibleRoute = visibleRoutes.length > 0;
  const currentRoute = useMemo(() => matchNavRoute(location.pathname), [location.pathname]);
  const currentGroupLabel = useMemo(
    () => (hasAnyVisibleRoute ? (NAV_GROUPS.find((g) => g.id === currentRoute.group)?.label ?? '工作台') : '访问受限'),
    [hasAnyVisibleRoute, currentRoute.group],
  );
  const pageHeaderTitle = hasAnyVisibleRoute ? currentRoute.label : '暂无模块访问权限';
  const pageHeaderShortTitle = hasAnyVisibleRoute ? currentRoute.shortLabel : '受限';
  const isWideCanvas = location.pathname.startsWith('/workflows/') && location.pathname !== '/workflows/';

  const activeRuntimes = useMemo(() => runtimes.filter(isRuntimeActive), [runtimes]);
  const readyComfyRuntimes = useMemo(
    () => runtimes.filter((r) => r.status === 'ready' && r.comfy_local_port != null),
    [runtimes],
  );
  const activeModelsRuntime = useMemo(
    () => (modelsDialogReq ? (runtimes.find((r) => r.id === modelsDialogReq.runtimeId) ?? null) : null),
    [modelsDialogReq, runtimes],
  );
  const pendingTrackerCount = useMemo(
    () => (trackerFeed?.items ?? []).filter((item) => item.status === 'new' && !item.in_catalog).length,
    [trackerFeed?.items],
  );

  const orphanCount = quota?.orphan_count ?? 0;
  const activeCount = quota?.active_gpu_count ?? activeRuntimes.length;
  const maxSlots = quota?.max_concurrent_gpus ?? settings?.max_concurrent_gpus ?? 5;
  const burnRate = quota?.active_burn_rate_cu_hr ?? 0;
  const balanceText = quota?.balance_cu != null ? quota.balance_cu.toFixed(1) : '—';
  const accountStatus = quota?.account_status ?? (quota?.driver_mode === 'real' ? 'ok' : 'mock');
  const accountErrorMsg = quotaRefreshError || quota?.account_error || null;
  const slotRatio = maxSlots > 0 ? Math.min(100, Math.round((activeCount / maxSlots) * 100)) : 0;
  const canLaunch = hasPerm('fleet:launch');
  const canStopFleet = hasPerm('fleet:stop');
  const ThemeIcon = theme === 'dark' ? Sun : Moon;

  const statusDotClass = accountStatus === 'auth_error' || orphanCount > 0
    ? 'cms-status-dot-danger'
    : accountStatus === 'error' || quotaRefreshError
      ? 'cms-status-dot-warning'
      : activeCount > 0
        ? 'cms-status-dot-success'
        : 'cms-status-dot-neutral';

  const accountBadge = accountStatus === 'auth_error'
    ? { cls: 'cms-badge-danger', label: '认证异常' }
    : accountStatus === 'error' || quotaRefreshError
      ? { cls: 'cms-badge-warning', label: '获取异常' }
      : orphanCount > 0
        ? { cls: 'cms-badge-danger', label: `孤儿 ${orphanCount}` }
        : quota?.driver_mode === 'real'
          ? { cls: 'cms-badge-success', label: '正常' }
          : { cls: 'cms-badge-info', label: 'mock' };

  const closePopover = () => { try { popoverRef.current?.hidePopover?.(); } catch { /* ignore */ } };
  const handleOpenPwDialog = () => {
    closePopover();
    setCurrentPw(''); setNewPw(''); setConfirmPw(''); setPwError(null);
    setPwOpen(true);
  };

  const handleChangePassword = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (pwBusy) return;
    if (newPw.length < 8) { setPwError('新密码长度至少需要 8 位字符。'); return; }
    if (newPw !== confirmPw) { setPwError('两次输入的新密码不一致。'); return; }
    setPwBusy(true); setPwError(null);
    try {
      await adminClient.changePassword({ current_password: currentPw, new_password: newPw });
      setPwOpen(false);
      notify('success', '登录密码已修改，您的其他在线会话已自动失效。');
    } catch (err) {
      setPwError(err instanceof AdminApiError ? err.message : '修改密码失败，请检查当前密码。');
    } finally {
      setPwBusy(false);
    }
  };

  const handleEmergencyStop = async () => {
    if (emergencyBusy) return;
    setEmergencyBusy(true); setEmergencyBanner(null);
    try {
      const res: EmergencyStopResultDTO = await adminClient.emergencyStop();
      const remBurn = res.remaining_burn_rate_cu_hr ?? res.active_burn_rate_cu_hr ?? 0;
      const remOrphans = res.orphan_count ?? res.orphans?.length ?? 0;
      const ok = res.verified_zero_burn !== false && remBurn <= 0 && remOrphans === 0;
      const msg = ok
        ? `紧急全停已完成，已停止 ${res.stopped_count ?? activeRuntimes.length} 个实例，当前燃耗已核验为 0.00 CU/hr。`
        : `紧急全停已执行，但检测到异常：当前燃耗 ${remBurn.toFixed(2)} CU/hr，残留孤儿会话 ${remOrphans} 个，请立即排查！`;
      setEmergencyBanner({ kind: ok ? 'success' : 'danger', hasOrphans: remOrphans > 0, message: msg });
      notify(ok ? 'success' : 'error', msg, 6000);
      setEmergencyOpen(false);
      await Promise.all([
        qc.invalidateQueries({ queryKey: queryKeys.runtimes }),
        qc.invalidateQueries({ queryKey: queryKeys.quota }),
        qc.invalidateQueries({ queryKey: queryKeys.jobs }),
      ]);
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '紧急全停请求失败，请检查网络或立即核实。';
      setEmergencyBanner({ kind: 'danger', message: msg });
      notify('error', msg);
      setEmergencyOpen(false);
    } finally {
      setEmergencyBusy(false);
    }
  };

  const avatarInitial = (adminMe.display_name || adminMe.username || 'A').slice(0, 1).toUpperCase();
  const isOverflowActive = mobileOverflowRoutes.some(
    (r) => location.pathname === r.path || location.pathname.startsWith(`${r.path}/`),
  );

  return (
    <div className="flex min-h-dvh w-full" style={{ backgroundColor: 'var(--bg-canvas)' }}>
      <a href="#main-content" className="cms-skip-link">跳到主内容</a>

      {/* Component 1: Grouped Collapsible Desktop Sidebar (240px / 68px, 40px rows, 12px+20px+12px alignment) */}
      {isDesktop && (
        <aside
          aria-label="主工作台侧栏"
          className={`cms-rail sticky top-0 flex h-dvh flex-col justify-between p-3 ${sidebarCollapsed ? 'cms-rail-collapsed' : ''}`}
        >
          <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto">
            {/* Workspace Card */}
            <div
              className={`flex items-center gap-2.5 rounded-xl border p-2 ${sidebarCollapsed ? 'justify-center' : 'justify-between'}`}
              style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', boxShadow: 'var(--shadow-card)' }}
            >
              <div className={`flex min-w-0 items-center gap-2.5 ${sidebarCollapsed ? 'justify-center' : ''}`}>
                <span
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
                  style={{ backgroundColor: 'var(--text-primary)', color: 'var(--bg-surface)' }}
                  aria-hidden="true"
                >
                  <svg width={18} height={18} viewBox="0 0 24 24" fill="none">
                    <rect x="3" y="3" width="7.5" height="7.5" rx="2" fill="currentColor" />
                    <rect x="13.5" y="3" width="7.5" height="7.5" rx="2" fill="var(--accent)" />
                    <rect x="3" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" fillOpacity="0.45" />
                    <rect x="13.5" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" />
                  </svg>
                </span>
                {!sidebarCollapsed && (
                  <div className="min-w-0 leading-tight">
                    <div className="truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>工作空间</div>
                    <div className="truncate text-sm font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
                      Colab Studio
                    </div>
                  </div>
                )}
              </div>
              {!sidebarCollapsed && (
                <button
                  type="button"
                  onClick={toggleSidebar}
                  className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-md border-0 bg-transparent"
                  style={{ color: 'var(--text-muted)' }}
                  aria-label="收起侧边栏"
                  title="收起侧边栏"
                >
                  <PanelLeftClose size={16} strokeWidth={1.75} aria-hidden="true" />
                </button>
              )}
            </div>

            {sidebarCollapsed && (
              <button
                type="button"
                onClick={toggleSidebar}
                className="cms-rail-nav-link justify-center"
                aria-label="展开侧边栏"
                title="展开侧边栏"
              >
                <span className="cms-rail-nav-icon"><PanelLeftOpen size={18} strokeWidth={1.75} aria-hidden="true" /></span>
              </button>
            )}

            {/* Grouped Semantic Navigation (Rule 4: Shared Alignment Edge) */}
            <nav aria-label="控制面板导航" className="flex flex-col gap-3">
              {NAV_GROUPS.map((grp, grpIdx) => {
                const groupItems = visibleRoutes.filter((r) => r.group === grp.id);
                if (groupItems.length === 0) return null;
                return (
                  <div
                    key={grp.id}
                    className={grpIdx > 0 ? 'pt-3' : undefined}
                    style={grpIdx > 0 ? { borderBlockStart: '1px solid var(--border-subtle)' } : undefined}
                  >
                    {!sidebarCollapsed && <div className="cms-rail-group-label">{grp.label}</div>}
                    <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
                      {groupItems.map(({ id, path, label, Icon }) => {
                        const badgeNum = id === 'models' && pendingTrackerCount > 0
                          ? pendingTrackerCount
                          : id === 'fleet' && activeCount > 0
                            ? activeCount
                            : null;
                        const badgeCls = id === 'fleet' ? 'cms-badge-success' : 'cms-badge-info';
                        return (
                          <li key={id}>
                            <NavLink
                              to={path}
                              id={`nav-${id}`}
                              title={sidebarCollapsed ? label : undefined}
                              className="cms-rail-nav-link"
                            >
                              <span className="cms-rail-nav-link-lead">
                                <span className="cms-rail-nav-icon" aria-hidden="true">
                                  <Icon size={20} strokeWidth={1.65} />
                                </span>
                                {!sidebarCollapsed && <span className="truncate">{label}</span>}
                              </span>
                              {!sidebarCollapsed && badgeNum !== null && (
                                <span className={`cms-badge ${badgeCls} font-mono-data text-[11px]`}>{badgeNum}</span>
                              )}
                            </NavLink>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                );
              })}
            </nav>
          </div>

          {/* Bottom Quota Concentric Card + Launch CTA */}
          <div className="mt-3 flex shrink-0 flex-col gap-2.5 pt-3" style={{ borderBlockStart: '1px solid var(--border-subtle)' }}>
            {!sidebarCollapsed ? (
              <div className="cms-card p-3" data-testid="sidebar-account-card">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>实时配额</span>
                  <span className={`cms-badge ${accountBadge.cls}`}>{accountBadge.label}</span>
                </div>
                {quota?.account_email && (
                  <div className="mb-2 truncate font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }} title={quota.account_email}>
                    {quota.account_email}
                  </div>
                )}
                <dl className="m-0 flex flex-col gap-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: 'var(--text-muted)' }}>余额</dt>
                    <dd className="cms-num m-0 font-semibold" style={{ color: quota?.balance_cu != null && quota.balance_cu <= 5 ? 'var(--warning-text)' : 'var(--text-primary)' }}>
                      {balanceText} CU
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: 'var(--text-muted)' }}>燃耗</dt>
                    <dd className="cms-num m-0 font-semibold" style={{ color: burnRate > 0 ? 'var(--warning-text)' : 'var(--text-primary)' }}>
                      {burnRate.toFixed(2)} CU/hr
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: 'var(--text-muted)' }}>槽位</dt>
                    <dd className="cms-num m-0 font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {activeCount} / {maxSlots}
                    </dd>
                  </div>
                </dl>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: 'var(--bg-subtle)' }} aria-hidden="true">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${slotRatio}%`, backgroundColor: slotRatio >= 90 ? 'var(--danger-solid)' : 'var(--accent)' }}
                  />
                </div>
                {accountErrorMsg && (
                  <div role="alert" className="mt-2 rounded-md px-2 py-1 text-[11px] leading-snug" style={{ backgroundColor: accountStatus === 'auth_error' ? 'var(--danger-bg)' : 'var(--warning-bg)', color: accountStatus === 'auth_error' ? 'var(--danger-text)' : 'var(--warning-text)' }}>
                    {accountErrorMsg}
                  </div>
                )}
                {orphanCount > 0 && (
                  <button
                    type="button"
                    onClick={() => navigate('/settings')}
                    className="mt-2 flex w-full cursor-pointer items-center justify-between gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium"
                    style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}
                  >
                    <span className="flex items-center gap-1.5"><AlertTriangle size={13} aria-hidden="true" /><span>孤儿会话待处理</span></span>
                    <span className="font-mono-data font-semibold">{orphanCount}</span>
                  </button>
                )}
                {canReadFleet && (
                  <div className="mt-2.5 flex items-center justify-between gap-2 pt-2" style={{ borderBlockStart: '1px solid var(--border-subtle)' }}>
                    <span className="min-w-0 truncate font-mono-data text-[11px]" style={{ color: quotaRefreshNotice ? 'var(--success-text)' : 'var(--text-muted)' }}>
                      {quotaRefreshNotice ? <span role="status">{quotaRefreshNotice}</span> : `同步 ${formatSyncTime(quota?.updated_at)}`}
                    </span>
                    <button
                      type="button"
                      className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                      data-testid="refresh-account-status-btn"
                      aria-disabled={refreshingQuota}
                      aria-busy={refreshingQuota}
                      onClick={() => void refreshQuotaManual()}
                    >
                      <RefreshCw size={12} strokeWidth={1.85} className={refreshingQuota ? 'animate-spin' : undefined} aria-hidden="true" />
                      <span>{refreshingQuota ? '刷新中' : '刷新'}</span>
                    </button>
                  </div>
                )}
              </div>
            ) : canReadFleet ? (
              <button
                type="button"
                className="cms-topbar-icon-btn mx-auto"
                title={`余额 ${balanceText} CU · 槽位 ${activeCount}/${maxSlots} · 点击刷新`}
                aria-label="刷新 Colab 账号与配额"
                onClick={() => void refreshQuotaManual()}
              >
                <RefreshCw size={16} strokeWidth={1.75} className={refreshingQuota ? 'animate-spin' : undefined} aria-hidden="true" />
              </button>
            ) : null}

            {canLaunch && (
              <button
                type="button"
                className={`cms-btn cms-btn-primary ${sidebarCollapsed ? 'mx-auto h-10 w-10 p-0' : 'w-full'}`}
                title={sidebarCollapsed ? '启动 GPU 实例' : undefined}
                aria-label={sidebarCollapsed ? '启动 GPU 实例' : undefined}
                onClick={() => openLauncher(null)}
              >
                <Plus size={16} strokeWidth={2} aria-hidden="true" />
                {!sidebarCollapsed && <span>启动 GPU</span>}
              </button>
            )}
          </div>
        </aside>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Topbar: Unified 40px controls aligned cleanly with page edges */}
        <header className="sticky top-0 z-30 w-full" style={{ backgroundColor: 'var(--bg-canvas)', borderBlockEnd: '1px solid var(--border-subtle)' }}>
          {isDesktop ? (
            <div className={`mx-auto flex h-16 items-center justify-between gap-4 px-6 lg:px-8 ${isWideCanvas ? 'max-w-none' : 'max-w-[1440px]'}`}>
              <div className="flex min-w-0 items-center gap-2 text-xs">
                <span className={`cms-status-dot ${statusDotClass}`} aria-hidden="true" />
                <span style={{ color: 'var(--text-muted)' }}>{currentGroupLabel}</span>
                <ChevronRight size={13} style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
                <span className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{pageHeaderTitle}</span>
              </div>

              <div className="flex shrink-0 items-center gap-2">
                {orphanCount > 0 && (
                  canSeeModels ? (
                    <button
                      type="button"
                      onClick={() => navigate('/settings')}
                      className="cms-topbar-ctrl"
                      style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }}
                    >
                      <AlertTriangle size={14} strokeWidth={1.8} aria-hidden="true" />
                      <span className="font-mono-data">孤儿会话 {orphanCount}</span>
                    </button>
                  ) : (
                    <span
                      className="cms-topbar-ctrl"
                      style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }}
                    >
                      <AlertTriangle size={14} strokeWidth={1.8} aria-hidden="true" />
                      <span className="font-mono-data">孤儿会话 {orphanCount}</span>
                    </span>
                  )
                )}

                <button
                  type="button"
                  onClick={openPalette}
                  data-testid="topbar-command-palette-btn"
                  className="cms-topbar-ctrl hidden md:inline-flex"
                  style={{ backgroundColor: 'var(--bg-tray)', color: 'var(--text-muted)', minInlineSize: 224, justifyContent: 'space-between' }}
                  title="打开全局命令面板 (⌘K / Ctrl+K)"
                >
                  <span className="inline-flex items-center gap-2">
                    <Search size={14} strokeWidth={1.8} aria-hidden="true" />
                    <span>快速跳转 / 搜索…</span>
                  </span>
                  <kbd className="rounded border px-1.5 py-0.5 font-mono-data text-[10px]" style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}>
                    ⌘K
                  </kbd>
                </button>

                <button
                  type="button"
                  onClick={toggleTheme}
                  className="cms-topbar-icon-btn"
                  style={{ backgroundColor: 'var(--bg-surface)' }}
                  aria-label="切换浅色/深色主题"
                  title="切换浅色/深色主题"
                >
                  <ThemeIcon size={17} strokeWidth={1.75} aria-hidden="true" />
                </button>

                {canStopFleet && (
                  <button
                    type="button"
                    className="cms-topbar-ctrl"
                    style={{ color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }}
                    data-testid="emergency-stop-btn"
                    onClick={() => setEmergencyOpen(true)}
                  >
                    <OctagonAlert size={15} strokeWidth={1.8} aria-hidden="true" />
                    <span>紧急全停</span>
                  </button>
                )}

                <button
                  type="button"
                  popoverTarget={popoverId}
                  className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-[10px] border-0 font-mono-data text-sm font-semibold"
                  style={{ backgroundColor: 'var(--text-primary)', color: 'var(--bg-surface)' }}
                  aria-label={`账号菜单：${adminMe.username}`}
                  aria-haspopup="menu"
                  title={`${adminMe.username} (${adminMe.role})`}
                  data-testid="desktop-account-menu-btn"
                >
                  {avatarInitial}
                </button>
              </div>
            </div>
          ) : (
            <div className="flex h-14 items-center justify-between gap-2 px-3">
              <div className="flex min-w-0 items-center gap-2">
                <span
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
                  style={{ backgroundColor: 'var(--text-primary)', color: 'var(--bg-surface)' }}
                  aria-hidden="true"
                >
                  <svg width={16} height={16} viewBox="0 0 24 24" fill="none">
                    <rect x="3" y="3" width="7.5" height="7.5" rx="2" fill="currentColor" />
                    <rect x="13.5" y="3" width="7.5" height="7.5" rx="2" fill="var(--accent)" />
                    <rect x="3" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" fillOpacity="0.45" />
                    <rect x="13.5" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" />
                  </svg>
                </span>
                <div className="min-w-0 leading-tight">
                  <div className="truncate text-[13px] font-semibold" style={{ color: 'var(--text-primary)' }}>Colab Studio</div>
                  <div className="truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>{pageHeaderShortTitle}</div>
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <div
                  className="flex items-center gap-1.5 rounded-full px-2 py-1 font-mono-data text-[11px]"
                  style={{ backgroundColor: 'var(--bg-tray)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
                >
                  <span className={`cms-status-dot ${statusDotClass}`} aria-hidden="true" />
                  <span>{balanceText} · {activeCount}/{maxSlots}</span>
                </div>
                <button
                  type="button"
                  onClick={openPalette}
                  className="cms-topbar-icon-btn cms-topbar-icon-btn-ghost"
                  aria-label="打开全局快速跳转与搜索"
                  data-testid="topbar-command-palette-btn"
                >
                  <Search size={18} strokeWidth={1.75} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={toggleTheme}
                  className="cms-topbar-icon-btn cms-topbar-icon-btn-ghost"
                  aria-label="切换浅色/深色主题"
                >
                  <ThemeIcon size={18} strokeWidth={1.75} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  popoverTarget={popoverId}
                  className="cms-topbar-icon-btn"
                  aria-label="账号与安全菜单"
                  aria-haspopup="menu"
                  data-testid="mobile-account-menu-btn"
                >
                  <UserRound size={18} strokeWidth={1.8} aria-hidden="true" />
                  {(orphanCount > 0 || accountStatus === 'auth_error' || accountStatus === 'error') && (
                    <span className="absolute top-1 right-1 h-2 w-2 rounded-full" style={{ backgroundColor: 'var(--danger-solid)' }} aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>
          )}

          {/* Shared Native Popover Account Menu (Desktop + Mobile) */}
          <div id={popoverId} ref={popoverRef} popover="auto" className="cms-popover" role="region" aria-label="账号与安全操作">
            <div className="flex items-center justify-between gap-2 px-4 py-3" style={{ backgroundColor: 'var(--bg-tray)', borderBlockEnd: '1px solid var(--border-subtle)' }}>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{adminMe.username}</span>
                  <span className="cms-badge cms-badge-neutral">{adminMe.role}</span>
                </div>
                {quota?.account_email && (
                  <div className="mt-0.5 truncate font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>{quota.account_email}</div>
                )}
                <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono-data text-xs" style={{ color: 'var(--text-secondary)' }}>
                  <span>{balanceText} CU</span><span>·</span><span>{burnRate.toFixed(2)} CU/hr</span>
                </div>
              </div>
              <button type="button" onClick={closePopover} aria-label="关闭菜单" className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-md border-0 bg-transparent" style={{ color: 'var(--text-secondary)' }}>
                <X size={16} aria-hidden="true" />
              </button>
            </div>
            <div className="flex flex-col gap-1 p-2">
              {canReadFleet && (
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary w-full justify-start"
                  data-testid="mobile-refresh-account-status-btn"
                  disabled={refreshingQuota}
                  onClick={() => void refreshQuotaManual()}
                >
                  <RefreshCw size={15} className={refreshingQuota ? 'animate-spin' : undefined} aria-hidden="true" />
                  <span>{refreshingQuota ? '正在刷新 Colab 状态…' : '刷新 Colab 账号与配额'}</span>
                </button>
              )}
              {orphanCount > 0 && canSeeModels && (
                <button type="button" onClick={() => { closePopover(); navigate('/settings'); }} className="cms-btn cms-btn-danger-outline w-full justify-start">
                  <AlertTriangle size={15} aria-hidden="true" /><span>孤儿会话 ({orphanCount}) · 前往治理</span>
                </button>
              )}
              <button type="button" onClick={handleOpenPwDialog} className="cms-btn cms-btn-ghost w-full justify-start" data-testid="change-password-open-btn">
                <KeyRound size={15} aria-hidden="true" /><span>修改登录密码</span>
              </button>
              {!isDesktop && canStopFleet && (
                <button type="button" className="cms-btn cms-btn-danger-outline w-full justify-start" data-testid="emergency-stop-btn" onClick={() => { closePopover(); setEmergencyOpen(true); }}>
                  <OctagonAlert size={15} aria-hidden="true" /><span>紧急全停所有 GPU</span>
                </button>
              )}
              <div className="my-1" style={{ borderBlockStart: '1px solid var(--border-subtle)' }} />
              <button type="button" onClick={() => { closePopover(); void logout(); }} className="cms-btn cms-btn-ghost w-full justify-start">
                <LogOut size={15} aria-hidden="true" /><span>退出登录</span>
              </button>
            </div>
          </div>

          {emergencyBanner && (
            <div
              role={emergencyBanner.kind === 'danger' ? 'alert' : 'status'}
              className="px-4 py-2 text-xs sm:px-6 sm:text-sm"
              style={{
                backgroundColor: emergencyBanner.kind === 'success' ? 'var(--success-bg)' : 'var(--danger-bg)',
                color: emergencyBanner.kind === 'success' ? 'var(--success-text)' : 'var(--danger-text)',
                borderBlockStart: `1px solid ${emergencyBanner.kind === 'success' ? 'var(--success-border)' : 'var(--danger-border)'}`,
              }}
            >
              <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  {emergencyBanner.kind === 'success' ? <CheckCircle2 size={16} className="shrink-0" aria-hidden="true" /> : <AlertTriangle size={16} className="shrink-0" aria-hidden="true" />}
                  <span>{emergencyBanner.message}</span>
                  {emergencyBanner.hasOrphans && canSeeModels && (
                    <button type="button" onClick={() => navigate('/settings')} className="cursor-pointer border-0 bg-transparent font-semibold underline" style={{ color: 'inherit' }}>
                      前往治理
                    </button>
                  )}
                </div>
                <button type="button" onClick={() => setEmergencyBanner(null)} aria-label="关闭提示" className="cursor-pointer rounded border-0 bg-transparent p-1" style={{ color: 'inherit' }}>
                  <X size={15} aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </header>

        {/* Main Workspace Stage (Rule 4: Shared left alignment edge across header + cards + panels) */}
        <main
          id="main-content"
          tabIndex={-1}
          className={`mx-auto w-full flex-1 px-4 pt-5 pb-24 outline-none sm:px-6 lg:px-8 lg:py-6 ${isWideCanvas ? 'max-w-none' : 'max-w-[1440px]'}`}
        >
          {/* Shared-Edge Page Title & Centerline Actions */}
          <div className="mb-6 flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-3">
              <h1 className="m-0 min-w-0 truncate text-xl font-semibold tracking-tight sm:text-2xl" style={{ color: 'var(--text-primary)' }}>
                {pageHeaderTitle}
              </h1>
              {!isDesktop && canLaunch && (
                <button type="button" className="cms-btn cms-btn-primary cms-btn-sm shrink-0" onClick={() => openLauncher(null)}>
                  <Plus size={15} strokeWidth={2} aria-hidden="true" /><span>启动 GPU</span>
                </button>
              )}
            </div>
            <p className="m-0 text-xs sm:text-sm" style={{ color: 'var(--text-muted)' }}>
              {!hasAnyVisibleRoute
                ? '当前账号尚未被授予控制台模块访问权限'
                : currentRoute.id === 'fleet'
                  ? `共 ${runtimes.length} 个实例 · 运行中 ${activeRuntimes.length} 个 · 当前燃耗 ${burnRate.toFixed(2)} CU/hr`
                  : currentRoute.summary}
            </p>
          </div>

          <Suspense
            fallback={(
              <div className="cms-tray">
                <div className="cms-tray-inner flex min-h-[260px] items-center justify-center gap-2.5 text-sm" style={{ color: 'var(--text-secondary)' }}>
                  <Loader2 size={18} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                  <span>正在加载工作台模块…</span>
                </div>
              </div>
            )}
          >
            <Outlet />
          </Suspense>
        </main>
      </div>

      {/* Mobile Fixed Bottom Nav (4 primary routes + 1 More drawer trigger <= 5 slots) */}
      {!isDesktop && (
        <nav aria-label="移动端主导航" className="cms-bottom-nav">
          <div className="mx-auto flex max-w-2xl items-stretch justify-around">
            {mobilePrimaryRoutes.map(({ id, path, shortLabel, Icon }) => (
              <NavLink key={id} to={path} className="cms-bottom-nav-btn">
                <Icon size={18} strokeWidth={1.75} aria-hidden="true" />
                <span>{shortLabel}</span>
              </NavLink>
            ))}
            {mobileOverflowRoutes.length > 0 && (
              <button
                type="button"
                aria-expanded={moreDrawerOpen}
                aria-current={isOverflowActive ? 'page' : undefined}
                className="cms-bottom-nav-btn"
                onClick={() => setMoreDrawerOpen(true)}
              >
                <span className="relative inline-flex">
                  <Menu size={18} strokeWidth={1.75} aria-hidden="true" />
                  {(pendingTrackerCount > 0 || orphanCount > 0) && (
                    <span className="absolute -top-1 -right-1.5 h-2 w-2 rounded-full" style={{ backgroundColor: orphanCount > 0 ? 'var(--danger-solid)' : 'var(--accent)' }} aria-hidden="true" />
                  )}
                </span>
                <span>更多</span>
              </button>
            )}
          </div>
        </nav>
      )}

      {/* Mobile Overflow Navigation Drawer */}
      <SideDrawer open={moreDrawerOpen} title="全部工作台入口" subtitle="按功能域分组切换" onClose={() => setMoreDrawerOpen(false)}>
        <div className="flex flex-col gap-4">
          {NAV_GROUPS.map((grp) => {
            const items = visibleRoutes.filter((r) => r.group === grp.id);
            if (items.length === 0) return null;
            return (
              <div key={grp.id}>
                <div className="cms-rail-group-label mb-1.5">{grp.label}</div>
                <div className="flex flex-col gap-1">
                  {items.map(({ id, path, label, Icon }) => (
                    <NavLink
                      key={id}
                      to={path}
                      className="cms-rail-nav-link"
                      onClick={() => setMoreDrawerOpen(false)}
                    >
                      <span className="cms-rail-nav-link-lead">
                        <span className="cms-rail-nav-icon" aria-hidden="true"><Icon size={20} strokeWidth={1.65} /></span>
                        <span>{label}</span>
                      </span>
                      {id === 'models' && pendingTrackerCount > 0 && (
                        <span className="cms-badge cms-badge-info font-mono-data">{pendingTrackerCount}</span>
                      )}
                    </NavLink>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </SideDrawer>

      {/* Global Dialogs Mounted Once at AppShell (Lazy-Loaded on Demand) */}
      {launcherOpen && (
        <Suspense fallback={null}>
          <GpuLauncherDialog
            open={launcherOpen}
            catalog={catalog}
            defaultIdleTimeoutSec={settings?.default_idle_timeout_sec ?? 1800}
            defaultProvisionRetryMode={settings?.default_provision_retry_mode ?? 'fixed_count'}
            defaultProvisionMaxRetries={settings?.default_provision_max_retries ?? 10}
            defaultProvisionRetryIntervalSec={settings?.default_provision_retry_interval_sec ?? 15}
            activeGpuCount={quota?.active_gpu_count ?? activeRuntimes.length}
            maxConcurrentGpus={maxSlots}
            canManageCatalog={hasPerm('settings:manage')}
            initialPreset={launcherPreset}
            onClose={closeLauncher}
            onCatalogUpdated={(nextCat) => qc.setQueryData(queryKeys.catalog, nextCat)}
            onLaunched={async (rt) => {
              const replaceId = launcherPreset?.replaceRuntimeId ?? null;
              closeLauncher();
              if (replaceId && canStopFleet) {
                try { await adminClient.deleteRuntimeRecord(replaceId); } catch { /* non-fatal */ }
              }
              await Promise.all([
                qc.invalidateQueries({ queryKey: queryKeys.runtimes }),
                qc.invalidateQueries({ queryKey: queryKeys.quota }),
              ]);
              notify('success', `已提交启动 ${rt.gpu_type} 实例（${rt.label || rt.id.slice(0, 8)}）`);
              if (canReadFleet) navigate('/fleet');
            }}
          />
        </Suspense>
      )}

      {activeModelsRuntime !== null && (
        <Suspense fallback={null}>
          <RuntimeModelsDialog
            open={activeModelsRuntime !== null}
            runtime={activeModelsRuntime}
            availableRuntimes={readyComfyRuntimes}
            onSelectRuntime={(rt) => setModelsDialogRuntimeId(rt.id)}
            models={catalog?.models ?? []}
            canLaunch={canLaunch}
            initialWorkflowJson={modelsDialogReq?.workflowJson ?? null}
            initialWorkflowLabel={modelsDialogReq?.workflowLabel ?? null}
            onClose={closeModelsDialog}
            onCatalogUpdated={() => { void qc.invalidateQueries({ queryKey: queryKeys.catalog }); }}
          />
        </Suspense>
      )}

      {llmConnectReq !== null && (
        <Suspense fallback={null}>
          <LlmApiConnectDialog
            open={llmConnectReq !== null}
            runtimes={runtimes}
            catalog={catalog}
            publicBaseUrl={settings?.public_base_url}
            canManageKeys={hasPerm('keys:manage')}
            initialRuntimeId={llmConnectReq.runtimeId ?? null}
            initialModelId={llmConnectReq.modelId ?? null}
            onClose={closeLlmConnectDialog}
          />
        </Suspense>
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        runtimes={runtimes}
        catalog={catalog}
      />

      <ConfirmDialog
        open={emergencyOpen}
        title="确认紧急全停所有 GPU"
        confirmLabel="确认紧急全停"
        variant="danger"
        busy={emergencyBusy}
        testId="emergency-stop-dialog"
        confirmTestId="confirm-emergency-stop-btn"
        onConfirm={() => void handleEmergencyStop()}
        onClose={() => { if (!emergencyBusy) setEmergencyOpen(false); }}
      >
        <div className="space-y-3">
          <p className="m-0 leading-relaxed" style={{ color: 'var(--text-primary)' }}>
            此操作将立即终止所有活跃的 Colab GPU 运行时并断开本地隧道，未完成的推理任务将被中断。
          </p>
          {activeRuntimes.length > 0 ? (
            <div className="cms-card-inset p-3">
              <div className="mb-2 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                当前受影响的活跃实例（{activeRuntimes.length} 个）：
              </div>
              <ul className="m-0 list-none space-y-1.5 p-0 text-xs">
                {activeRuntimes.map((rt) => (
                  <li key={rt.id} className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium" style={{ color: 'var(--text-primary)' }} title={rt.gpu_model_name || rt.gpu_variant || rt.gpu_type}>
                      {rt.gpu_variant || rt.gpu_type} · {rt.models.join(', ') || '纯净 ComfyUI / 无预装模型'}
                    </span>
                    <span className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>
                      {rt.cu_per_hour.toFixed(2)} CU/hr
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="m-0 text-xs" style={{ color: 'var(--text-secondary)' }}>
              当前没有活跃的受管 GPU 实例；执行后仍将扫描并清理可能存在的孤儿会话。
            </p>
          )}
        </div>
      </ConfirmDialog>

      <ModalSheet
        open={pwOpen}
        title={`修改登录密码 (${adminMe.username})`}
        size="narrow"
        lightDismiss={false}
        busy={pwBusy}
        onClose={() => { if (!pwBusy) setPwOpen(false); }}
        footer={(
          <>
            <button type="button" className="cms-btn cms-btn-secondary" disabled={pwBusy} onClick={() => setPwOpen(false)}>取消</button>
            <button type="submit" form={pwFormId} className="cms-btn cms-btn-primary" disabled={pwBusy}>
              {pwBusy ? '保存中…' : '确认修改密码'}
            </button>
          </>
        )}
      >
        <form id={pwFormId} onSubmit={(e) => void handleChangePassword(e)} className="flex flex-col gap-4 text-sm">
          {pwError && (
            <div role="alert" className="rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
              {pwError}
            </div>
          )}
          <div className="flex flex-col gap-1.5">
            <label htmlFor="self-current-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>当前密码</label>
            <input id="self-current-password" name="current_password" type="password" autoComplete="current-password" required autoFocus value={currentPw} onChange={(e) => setCurrentPw(e.target.value)} className="cms-input" />
          </div>
          <div className="flex flex-col gap-1.5">
            <label htmlFor="self-new-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>新密码（至少 8 位）</label>
            <input id="self-new-password" name="new_password" type="password" autoComplete="new-password" minLength={8} required value={newPw} onChange={(e) => setNewPw(e.target.value)} className="cms-input" />
          </div>
          <div className="flex flex-col gap-1.5">
            <label htmlFor="self-confirm-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>确认新密码</label>
            <input id="self-confirm-password" name="confirm_new_password" type="password" autoComplete="new-password" minLength={8} required value={confirmPw} onChange={(e) => setConfirmPw(e.target.value)} className="cms-input" />
          </div>
        </form>
      </ModalSheet>

      <ToastHost toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
