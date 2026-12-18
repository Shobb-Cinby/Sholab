import { lazy, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router';
import { QueryClientProvider } from '@tanstack/react-query';
import { LogOut, ShieldAlert } from 'lucide-react';
import { adminClient, subscribeAdminUnauthorized } from './api/adminClient';
import { AppShell } from './app/AppShell';
import { findFirstPermittedPath } from './app/navigation';
import { studioQueryClient } from './app/queryClient';
import { RealtimeSyncProvider } from './app/RealtimeSyncProvider';
import { WorkspaceUIProvider, useWorkspaceUI } from './app/WorkspaceUIContext';
import { LoginView } from './components/LoginView';
import { useTheme } from './hooks/useTheme';
import type { AdminMeDTO, Permission } from './types/api';

const FleetPage = lazy(() => import('./pages/FleetPage'));
const NotebooksPage = lazy(() => import('./pages/NotebooksPage'));
const WorkflowsPage = lazy(() => import('./pages/WorkflowsPage'));
const VoicesPage = lazy(() => import('./pages/VoicesPage'));
const PlaygroundPage = lazy(() => import('./pages/PlaygroundPage'));
const AssetsPage = lazy(() => import('./pages/AssetsPage'));
const RunsPage = lazy(() => import('./pages/RunsPage'));
const ModelsPage = lazy(() => import('./pages/ModelsPage'));
const ConnectPage = lazy(() => import('./pages/ConnectPage'));
const SettingsPage = lazy(() => import('./pages/SettingsPage'));

function NoModulePermissionState() {
  const { adminMe, logout } = useWorkspaceUI();
  return (
    <section
      role="status"
      aria-live="polite"
      data-testid="no-module-permission-state"
      className="cms-tray mx-auto max-w-xl"
    >
      <div className="cms-tray-inner flex flex-col items-center gap-3 py-12 text-center">
        <span
          className="inline-flex h-11 w-11 items-center justify-center rounded-xl"
          style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}
          aria-hidden="true"
        >
          <ShieldAlert size={20} strokeWidth={1.8} />
        </span>
        <h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
          暂无模块访问权限
        </h2>
        <p className="m-0 max-w-md text-xs leading-relaxed sm:text-sm" style={{ color: 'var(--text-secondary)' }}>
          当前账号 <strong className="font-mono-data">{adminMe.username}</strong>（角色：<span className="font-mono-data">{adminMe.role}</span>）尚未被分配可访问的控制台导航模块。请联系管理员调整权限配置，或退出后切换其他账号。
        </p>
        <div className="pt-1">
          <button
            type="button"
            className="cms-btn cms-btn-primary"
            data-testid="no-perm-logout-btn"
            onClick={() => void logout()}
          >
            <LogOut size={15} strokeWidth={1.8} aria-hidden="true" />
            <span>退出登录</span>
          </button>
        </div>
      </div>
    </section>
  );
}

function RequirePerm({ perm, anyOf, children }: { perm?: Permission; anyOf?: Permission[]; children: React.ReactNode }) {
  const { hasPerm } = useWorkspaceUI();
  const location = useLocation();
  const allowed = perm ? hasPerm(perm) : anyOf ? anyOf.some((p) => hasPerm(p)) : true;
  if (allowed) return <>{children}</>;
  const fallback = findFirstPermittedPath(hasPerm);
  const normalizedCurrent = location.pathname.replace(/\/+$/, '') || '/';
  if (!fallback || normalizedCurrent === fallback) {
    return <NoModulePermissionState />;
  }
  return <Navigate to={fallback} replace />;
}

function DefaultRedirect() {
  const { hasPerm } = useWorkspaceUI();
  const first = findFirstPermittedPath(hasPerm);
  if (!first) return <NoModulePermissionState />;
  return <Navigate to={first} replace />;
}

function AuthenticatedRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<DefaultRedirect />} />
        <Route path="/fleet" element={<RequirePerm perm="fleet:read"><FleetPage /></RequirePerm>} />
        <Route path="/notebooks" element={<RequirePerm perm="fleet:read"><NotebooksPage /></RequirePerm>} />
        <Route path="/notebooks/:runtimeId" element={<RequirePerm perm="fleet:read"><NotebooksPage /></RequirePerm>} />
        <Route path="/workflows" element={<RequirePerm perm="playground:use"><WorkflowsPage /></RequirePerm>} />
        <Route path="/workflows/:workflowId" element={<RequirePerm perm="playground:use"><WorkflowsPage /></RequirePerm>} />
        <Route path="/voices" element={<RequirePerm perm="playground:use"><VoicesPage /></RequirePerm>} />
        <Route path="/voices/:tab" element={<RequirePerm perm="playground:use"><VoicesPage /></RequirePerm>} />
        <Route path="/playground" element={<RequirePerm perm="playground:use"><PlaygroundPage /></RequirePerm>} />
        <Route path="/playground/:mode" element={<RequirePerm perm="playground:use"><PlaygroundPage /></RequirePerm>} />
        <Route path="/assets" element={<RequirePerm perm="playground:use"><AssetsPage /></RequirePerm>} />
        <Route path="/runs" element={<RequirePerm perm="fleet:read"><RunsPage /></RequirePerm>} />
        <Route path="/models" element={<RequirePerm perm="settings:manage"><ModelsPage /></RequirePerm>} />
        <Route path="/connect" element={<RequirePerm perm="keys:manage"><ConnectPage /></RequirePerm>} />
        <Route path="/settings" element={<RequirePerm anyOf={['settings:manage', 'users:manage']}><SettingsPage /></RequirePerm>} />
        <Route path="*" element={<DefaultRedirect />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [authChecked, setAuthChecked] = useState(false);
  const [adminMe, setAdminMe] = useState<AdminMeDTO | null>(null);

  useEffect(() => subscribeAdminUnauthorized(() => {
    studioQueryClient.clear();
    setAdminMe(null);
  }), []);

  useEffect(() => {
    let active = true;
    adminClient.me()
      .then((me) => { if (active && me.authenticated) setAdminMe(me); })
      .catch(() => { if (active) setAdminMe(null); })
      .finally(() => { if (active) setAuthChecked(true); });
    return () => { active = false; };
  }, []);

  if (!authChecked) {
    return (
      <div className="flex min-h-dvh items-center justify-center p-6" style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-secondary)' }}>
        <p className="text-sm font-medium">正在验证控制面板会话…</p>
      </div>
    );
  }

  if (!adminMe) {
    return (
      <LoginView
        theme={theme}
        onToggleTheme={toggleTheme}
        onLoginSuccess={(me) => {
          studioQueryClient.clear();
          setAdminMe(me);
        }}
      />
    );
  }

  const canReadFleet = Boolean(
    adminMe && (adminMe.role === 'owner' || (adminMe.permissions ?? []).includes('fleet:read')),
  );

  return (
    <QueryClientProvider client={studioQueryClient}>
      <RealtimeSyncProvider enabled={canReadFleet}>
        <BrowserRouter>
          <WorkspaceUIProvider
            adminMe={adminMe}
            initialSettings={adminMe.settings}
            theme={theme}
            toggleTheme={toggleTheme}
            onLoggedOut={() => setAdminMe(null)}
          >
            <AuthenticatedRoutes />
          </WorkspaceUIProvider>
        </BrowserRouter>
      </RealtimeSyncProvider>
    </QueryClientProvider>
  );
}
