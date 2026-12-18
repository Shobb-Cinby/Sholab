import { useNavigate, useParams } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useRuntimesQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { NotebookWorkbenchView } from '../components/studio/NotebookWorkbenchView';

export default function NotebooksPage() {
  const { runtimeId } = useParams<{ runtimeId?: string }>();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { adminMe, hasPerm, openModelsDialog } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);

  return (
    <NotebookWorkbenchView
      runtimes={runtimes}
      isViewer={adminMe.role === 'viewer'}
      canLaunch={hasPerm('fleet:launch')}
      canReadFleet={canReadFleet}
      initialRuntimeId={runtimeId ?? null}
      focusNonce={runtimeId ? 1 : 0}
      onRefreshRuntimes={async () => {
        await qc.invalidateQueries({ queryKey: queryKeys.runtimes });
      }}
      onGoToAssets={() => navigate('/assets')}
      onOpenModelsDialog={openModelsDialog}
    />
  );
}
