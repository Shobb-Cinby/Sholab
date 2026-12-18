import { useState } from 'react';
import { useNavigate } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { AssetLibraryView } from '../components/studio/AssetLibraryView';

export default function AssetsPage() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { adminMe, hasPerm, setPreAttachedAsset } = useWorkspaceUI();
  const [refreshSignal, setRefreshSignal] = useState(0);

  return (
    <AssetLibraryView
      isViewer={adminMe.role === 'viewer'}
      canManageNsfw={adminMe.role === 'owner' || adminMe.role === 'admin'}
      canReadFleet={hasPerm('fleet:read')}
      refreshSignal={refreshSignal}
      onSendToWorkflow={(asset) => {
        setPreAttachedAsset(asset);
        navigate('/workflows');
      }}
      onAssetsMutated={() => {
        setRefreshSignal((n) => n + 1);
        void qc.invalidateQueries({ queryKey: ['assets'] });
      }}
    />
  );
}
