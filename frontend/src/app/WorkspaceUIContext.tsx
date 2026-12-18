import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { adminClient, AdminApiError } from '../api/adminClient';
import type { LauncherPreset } from '../components/GpuLauncherDialog';
import type { ToastItem, ToastKind } from '../components/ui/ToastHost';
import type { ThemeMode } from '../hooks/useTheme';
import type { AdminMeDTO, AdminSettingsDTO, Permission, QuotaUsageDTO, RuntimeDTO, StudioAssetDTO } from '../types/api';
import { queryKeys } from './queryClient';

export interface OpenModelsDialogRequest {
  runtime?: RuntimeDTO | null;
  workflowJson?: Record<string, unknown> | null;
  workflowLabel?: string | null;
}

const SIDEBAR_STORAGE_KEY = 'cms_sidebar_collapsed';

export interface WorkspaceUIContextValue {
  adminMe: AdminMeDTO;
  settings: AdminSettingsDTO | null;
  setSettings: (next: AdminSettingsDTO) => void;
  hasPerm: (perm: Permission) => boolean;
  theme: ThemeMode;
  toggleTheme: () => void;
  logout: () => Promise<void>;

  sidebarCollapsed: boolean;
  setSidebarCollapsed: (next: boolean) => void;
  toggleSidebar: () => void;

  openLauncher: (preset?: LauncherPreset | null) => void;
  closeLauncher: () => void;
  launcherOpen: boolean;
  launcherPreset: LauncherPreset | null;

  openModelsDialog: (req?: OpenModelsDialogRequest) => void;
  closeModelsDialog: () => void;
  modelsDialogReq: { runtimeId: string; workflowJson?: Record<string, unknown> | null; workflowLabel?: string | null } | null;
  setModelsDialogRuntimeId: (runtimeId: string) => void;

  openLlmConnectDialog: (opts?: { runtimeId?: string | null; modelId?: string | null }) => void;
  closeLlmConnectDialog: () => void;
  llmConnectReq: { runtimeId?: string | null; modelId?: string | null } | null;

  paletteOpen: boolean;
  setPaletteOpen: (next: boolean) => void;
  openPalette: () => void;

  preAttachedAsset: StudioAssetDTO | null;
  setPreAttachedAsset: (asset: StudioAssetDTO | null) => void;

  refreshingQuota: boolean;
  quotaRefreshError: string | null;
  quotaRefreshNotice: string | null;
  refreshQuotaManual: () => Promise<void>;

  toasts: ToastItem[];
  notify: (kind: ToastKind, message: string, durationMs?: number) => void;
  dismissToast: (id: string) => void;
}

const WorkspaceUIContext = createContext<WorkspaceUIContextValue | null>(null);

export interface WorkspaceUIProviderProps {
  adminMe: AdminMeDTO;
  initialSettings: AdminSettingsDTO | null;
  theme: ThemeMode;
  toggleTheme: () => void;
  onLoggedOut: () => void;
  children: ReactNode;
}

export function WorkspaceUIProvider({
  adminMe, initialSettings, theme, toggleTheme, onLoggedOut, children,
}: WorkspaceUIProviderProps) {
  const qc = useQueryClient();
  const [settings, setSettings] = useState<AdminSettingsDTO | null>(initialSettings);
  const [sidebarCollapsed, setSidebarCollapsedState] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === '1';
    } catch {
      return false;
    }
  });
  const [launcherOpen, setLauncherOpen] = useState(false);
  const [launcherPreset, setLauncherPreset] = useState<LauncherPreset | null>(null);
  const [modelsDialogReq, setModelsDialogReq] = useState<{
    runtimeId: string;
    workflowJson?: Record<string, unknown> | null;
    workflowLabel?: string | null;
  } | null>(null);
  const [llmConnectReq, setLlmConnectReq] = useState<{ runtimeId?: string | null; modelId?: string | null } | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [preAttachedAsset, setPreAttachedAsset] = useState<StudioAssetDTO | null>(null);
  const [refreshingQuota, setRefreshingQuota] = useState(false);
  const [quotaRefreshError, setQuotaRefreshError] = useState<string | null>(null);
  const [quotaRefreshNotice, setQuotaRefreshNotice] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const quotaTimerRef = useRef<number | null>(null);
  const toastTimersRef = useRef<Map<string, number>>(new Map());

  useEffect(() => {
    setSettings(initialSettings);
  }, [initialSettings]);

  useEffect(() => {
    const tmap = toastTimersRef.current;
    return () => {
      if (quotaTimerRef.current !== null) window.clearTimeout(quotaTimerRef.current);
      for (const tid of tmap.values()) window.clearTimeout(tid);
      tmap.clear();
    };
  }, []);

  const permSet = useMemo(() => new Set<Permission>(adminMe.permissions ?? []), [adminMe.permissions]);
  const hasPerm = useCallback(
    (perm: Permission) => adminMe.role === 'owner' || permSet.has(perm),
    [adminMe.role, permSet],
  );

  const setSidebarCollapsed = useCallback((next: boolean) => {
    setSidebarCollapsedState(next);
    try {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? '1' : '0');
    } catch { /* ignore */ }
  }, []);

  const toggleSidebar = useCallback(() => {
    setSidebarCollapsedState((prev) => {
      const next = !prev;
      try { window.localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? '1' : '0'); } catch { /* ignore */ }
      return next;
    });
  }, []);

  const dismissToast = useCallback((id: string) => {
    const tid = toastTimersRef.current.get(id);
    if (tid !== undefined) {
      window.clearTimeout(tid);
      toastTimersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback((kind: ToastKind, message: string, durationMs = 4200) => {
    const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    const tid = window.setTimeout(() => {
      toastTimersRef.current.delete(id);
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, durationMs);
    toastTimersRef.current.set(id, tid);
  }, []);

  const openLauncher = useCallback((preset: LauncherPreset | null = null) => {
    setLauncherPreset(preset);
    setLauncherOpen(true);
  }, []);

  const closeLauncher = useCallback(() => {
    setLauncherOpen(false);
    setLauncherPreset(null);
  }, []);

  const openModelsDialog = useCallback((req?: OpenModelsDialogRequest) => {
    const cached = qc.getQueryData<RuntimeDTO[]>(queryKeys.runtimes) ?? [];
    const readyComfy = cached.filter((r) => r.status === 'ready' && r.comfy_local_port != null);
    const rt = req?.runtime ?? readyComfy[0] ?? null;
    if (!rt) {
      notify('warning', '当前暂无运行中的 ComfyUI 就绪实例，请先启动实例后再检测缺失模型。');
      return;
    }
    setModelsDialogReq({
      runtimeId: rt.id,
      workflowJson: req?.workflowJson ?? null,
      workflowLabel: req?.workflowLabel ?? null,
    });
  }, [qc, notify]);

  const closeModelsDialog = useCallback(() => setModelsDialogReq(null), []);
  const setModelsDialogRuntimeId = useCallback((runtimeId: string) => {
    setModelsDialogReq((prev) => (prev ? { ...prev, runtimeId } : { runtimeId }));
  }, []);
  const openLlmConnectDialog = useCallback((opts?: { runtimeId?: string | null; modelId?: string | null }) => {
    setLlmConnectReq({ runtimeId: opts?.runtimeId ?? null, modelId: opts?.modelId ?? null });
  }, []);
  const closeLlmConnectDialog = useCallback(() => setLlmConnectReq(null), []);
  const openPalette = useCallback(() => setPaletteOpen(true), []);

  const refreshQuotaManual = useCallback(async () => {
    if (refreshingQuota || !hasPerm('fleet:read')) return;
    setRefreshingQuota(true);
    setQuotaRefreshError(null);
    if (quotaTimerRef.current !== null) {
      window.clearTimeout(quotaTimerRef.current);
      quotaTimerRef.current = null;
    }
    try {
      const [freshQuota, freshRuntimes] = await Promise.all([
        adminClient.refreshQuota(),
        adminClient.listRuntimes().catch(() => null),
      ]);
      qc.setQueryData<QuotaUsageDTO>(queryKeys.quota, freshQuota);
      if (freshRuntimes) qc.setQueryData<RuntimeDTO[]>(queryKeys.runtimes, freshRuntimes);
      if (freshQuota.account_status === 'auth_error' || freshQuota.account_status === 'error') {
        setQuotaRefreshNotice(null);
      } else {
        setQuotaRefreshNotice('账号状态已同步');
        notify('success', `Colab 账号已同步（余额 ${freshQuota.balance_cu?.toFixed(1) ?? '—'} CU）`, 3000);
        quotaTimerRef.current = window.setTimeout(() => {
          setQuotaRefreshNotice(null);
          quotaTimerRef.current = null;
        }, 3000);
      }
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '刷新账号状态失败，请稍后重试';
      setQuotaRefreshNotice(null);
      setQuotaRefreshError(msg);
      notify('error', msg);
    } finally {
      setRefreshingQuota(false);
    }
  }, [refreshingQuota, hasPerm, qc, notify]);

  const logout = useCallback(async () => {
    try { await adminClient.logout(); } catch { /* ignore */ }
    qc.clear();
    onLoggedOut();
  }, [qc, onLoggedOut]);

  const value = useMemo<WorkspaceUIContextValue>(() => ({
    adminMe, settings, setSettings, hasPerm, theme, toggleTheme, logout,
    sidebarCollapsed, setSidebarCollapsed, toggleSidebar,
    openLauncher, closeLauncher, launcherOpen, launcherPreset,
    openModelsDialog, closeModelsDialog, modelsDialogReq, setModelsDialogRuntimeId,
    openLlmConnectDialog, closeLlmConnectDialog, llmConnectReq,
    paletteOpen, setPaletteOpen, openPalette,
    preAttachedAsset, setPreAttachedAsset,
    refreshingQuota, quotaRefreshError, quotaRefreshNotice, refreshQuotaManual,
    toasts, notify, dismissToast,
  }), [
    adminMe, settings, hasPerm, theme, toggleTheme, logout,
    sidebarCollapsed, setSidebarCollapsed, toggleSidebar,
    openLauncher, closeLauncher, launcherOpen, launcherPreset,
    openModelsDialog, closeModelsDialog, modelsDialogReq, setModelsDialogRuntimeId,
    openLlmConnectDialog, closeLlmConnectDialog, llmConnectReq,
    paletteOpen, openPalette,
    preAttachedAsset, refreshingQuota, quotaRefreshError, quotaRefreshNotice, refreshQuotaManual,
    toasts, notify, dismissToast,
  ]);

  return <WorkspaceUIContext.Provider value={value}>{children}</WorkspaceUIContext.Provider>;
}

export function useWorkspaceUI(): WorkspaceUIContextValue {
  const ctx = useContext(WorkspaceUIContext);
  if (!ctx) throw new Error('useWorkspaceUI must be used inside WorkspaceUIProvider');
  return ctx;
}
