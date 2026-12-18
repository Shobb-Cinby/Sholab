import { useNavigate, useParams } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useRuntimesQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { PlaygroundView } from '../components/PlaygroundView';
import type { JobKind } from '../types/api';

const VALID_MODES = new Set<JobKind>(['image', 'video', 'audio', 'chat']);

export default function PlaygroundPage() {
  const { mode } = useParams<{ mode?: string }>();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { adminMe, hasPerm, openLlmConnectDialog, notify } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);

  const initialKind: JobKind = mode && VALID_MODES.has(mode as JobKind) ? (mode as JobKind) : 'image';
  const canUse = hasPerm('playground:use') && adminMe.role !== 'viewer';

  return (
    <PlaygroundView
      runtimes={runtimes}
      catalog={catalog}
      initialKind={initialKind}
      canUse={canUse}
      onKindChange={(next) => navigate(`/playground/${next}`, { replace: true })}
      onOpenLlmApiDialog={(opts) => openLlmConnectDialog(opts)}
      onJobCreated={() => { void qc.invalidateQueries({ queryKey: queryKeys.jobs }); }}
      onAssetSaved={() => { void qc.invalidateQueries({ queryKey: ['assets'] }); }}
      onNotify={notify}
    />
  );
}
