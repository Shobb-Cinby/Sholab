import { useMemo } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useTrackerFeedQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { ModelsHub } from '../features/models/ModelsHub';

export default function ModelsPage() {
  const qc = useQueryClient();
  const { hasPerm, openLauncher } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: catalog = null } = useCatalogQuery(canReadFleet);
  const canManageSettings = hasPerm('settings:manage');
  const { data: trackerFeed } = useTrackerFeedQuery(canManageSettings && canReadFleet, 150);

  const pendingTrackerCount = useMemo(
    () => (trackerFeed?.items ?? []).filter((item) => item.status === 'new' && !item.in_catalog).length,
    [trackerFeed?.items],
  );

  return (
    <ModelsHub
      catalog={catalog}
      pendingTrackerCount={pendingTrackerCount}
      canManageSettings={canManageSettings}
      canLaunch={hasPerm('fleet:launch')}
      onCatalogUpdated={(nextCat) => {
        qc.setQueryData(queryKeys.catalog, nextCat);
        void qc.invalidateQueries({ queryKey: ['models', 'trackerFeed'] });
      }}
      onLaunchModel={(preset) => openLauncher(preset)}
    />
  );
}
