import { useState } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useRuntimesQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { WorkflowStudioView } from '../components/studio/WorkflowStudioView';

export default function WorkflowsPage() {
  const { workflowId } = useParams<{ workflowId?: string }>();
  const [searchParams] = useSearchParams();
  const initialRunId = searchParams.get('run');
  const navigate = useNavigate();
  const qc = useQueryClient();
  const {
    adminMe, hasPerm, openLauncher, openModelsDialog,
    sidebarCollapsed, toggleSidebar,
    preAttachedAsset, setPreAttachedAsset,
  } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);
  const [assetSignal, setAssetSignal] = useState(0);

  return (
    <WorkflowStudioView
      runtimes={runtimes}
      catalog={catalog}
      canReadFleet={canReadFleet}
      canLaunch={hasPerm('fleet:launch')}
      canManageSettings={hasPerm('settings:manage')}
      canManageKeys={hasPerm('keys:manage')}
      isViewer={adminMe.role === 'viewer'}
      selectedWorkflowId={workflowId ?? null}
      initialRunId={initialRunId}
      focusMode={sidebarCollapsed}
      onToggleFocusMode={toggleSidebar}
      onSelectWorkflowId={(id) => {
        navigate(id ? `/workflows/${encodeURIComponent(id)}` : '/workflows');
      }}
      preAttachedAsset={preAttachedAsset}
      onClearPreAttachedAsset={() => setPreAttachedAsset(null)}
      onJobCreated={() => { void qc.invalidateQueries({ queryKey: queryKeys.jobs }); }}
      assetRefreshSignal={assetSignal}
      onAssetsMutated={() => {
        setAssetSignal((n) => n + 1);
        void qc.invalidateQueries({ queryKey: ['assets'] });
      }}
      onOpenLauncherPreset={(preset) => openLauncher(preset)}
      onOpenModelsDialog={openModelsDialog}
    />
  );
}
