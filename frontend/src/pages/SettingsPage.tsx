import { useState } from 'react';
import { useNavigate } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { Settings, Users } from 'lucide-react';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useQuotaQuery, useRuntimesQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { KeysSettingsView } from '../components/KeysSettingsView';
import { UsersView } from '../components/UsersView';

type SettingsSection = 'system' | 'users';

export default function SettingsPage() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { adminMe, settings, setSettings, hasPerm } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: quota = null } = useQuotaQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);

  const canManageSettings = hasPerm('settings:manage');
  const canManageUsers = hasPerm('users:manage');
  const [section, setSection] = useState<SettingsSection>(() => (canManageSettings ? 'system' : 'users'));

  return (
    <div className="flex min-w-0 flex-col gap-6">
      {canManageSettings && canManageUsers && (
        <div role="tablist" aria-label="系统与权限分区" className="cms-segmented self-start">
          <button
            type="button"
            role="tab"
            aria-selected={section === 'system'}
            className="cms-segmented-btn"
            onClick={() => setSection('system')}
          >
            <Settings size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>并发、费率与孤儿巡检</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={section === 'users'}
            className="cms-segmented-btn"
            onClick={() => setSection('users')}
          >
            <Users size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>子账号与 RBAC 权限</span>
          </button>
        </div>
      )}

      {section === 'system' && canManageSettings ? (
        <KeysSettingsView
          settings={settings}
          quota={quota}
          catalog={catalog}
          runtimes={runtimes}
          canReadFleet={canReadFleet}
          canManageKeys={hasPerm('keys:manage')}
          canManageSettings={canManageSettings}
          canLaunch={hasPerm('fleet:launch')}
          lockedSubTab="system"
          onSettingsUpdated={(next) => {
            setSettings(next);
            void qc.invalidateQueries({ queryKey: queryKeys.quota });
          }}
          onCatalogUpdated={(nextCat) => qc.setQueryData(queryKeys.catalog, nextCat)}
          onQuotaRefresh={async () => {
            await qc.invalidateQueries({ queryKey: queryKeys.quota });
          }}
          onOrphanAdopted={async (adoptedRt) => {
            await Promise.all([
              qc.invalidateQueries({ queryKey: queryKeys.runtimes }),
              qc.invalidateQueries({ queryKey: queryKeys.quota }),
            ]);
            if (adoptedRt?.launch_mode === 'notebook') {
              navigate(`/notebooks/${encodeURIComponent(adoptedRt.id)}`);
            } else {
              navigate('/fleet');
            }
          }}
        />
      ) : canManageUsers ? (
        <UsersView currentUserId={adminMe.user_id} />
      ) : (
        <div className="cms-tray">
          <div className="cms-tray-inner text-sm" style={{ color: 'var(--text-secondary)' }}>
            当前账号暂无系统配置或权限管理权限。
          </div>
        </div>
      )}
    </div>
  );
}
