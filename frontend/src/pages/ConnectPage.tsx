import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useQuotaQuery, useRuntimesQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { KeysSettingsView } from '../components/KeysSettingsView';

export default function ConnectPage() {
  const qc = useQueryClient();
  const { settings, setSettings, hasPerm } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: quota = null } = useQuotaQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);

  return (
    <KeysSettingsView
      settings={settings}
      quota={quota}
      catalog={catalog}
      runtimes={runtimes}
      canReadFleet={canReadFleet}
      canManageKeys={hasPerm('keys:manage')}
      canManageSettings={hasPerm('settings:manage')}
      canLaunch={hasPerm('fleet:launch')}
      lockedSubTab="keys"
      onSettingsUpdated={(next) => {
        setSettings(next);
        void qc.invalidateQueries({ queryKey: queryKeys.quota });
      }}
      onCatalogUpdated={(nextCat) => qc.setQueryData(queryKeys.catalog, nextCat)}
      onQuotaRefresh={async () => {
        await qc.invalidateQueries({ queryKey: queryKeys.quota });
      }}
    />
  );
}
