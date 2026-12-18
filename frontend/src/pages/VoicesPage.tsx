import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useNavigate, useParams } from 'react-router';
import { adminClient } from '../api/adminClient';
import { queryKeys } from '../app/queryClient';
import {
  useCatalogQuery, useRuntimesQuery, useVoiceExtractJobsQuery,
  useVoiceFinetuneJobsQuery, useVoicesQuery,
} from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { VoiceStudioView, type VoiceStudioTab } from '../features/voices/VoiceStudioView';

const VALID_TABS = new Set<VoiceStudioTab>(['bench', 'extract', 'bank', 'finetune', 'api']);

export default function VoicesPage() {
  const { tab } = useParams<{ tab?: string }>();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { adminMe, hasPerm, settings, openLauncher, notify } = useWorkspaceUI();

  const canReadFleet = hasPerm('fleet:read');
  const canUsePlayground = hasPerm('playground:use');
  const { data: runtimes = [] } = useRuntimesQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);
  const { data: voiceCatalog = null } = useVoicesQuery(canUsePlayground);
  const { data: finetuneJobs = [] } = useVoiceFinetuneJobsQuery(canUsePlayground);
  const { data: extractJobs = [] } = useVoiceExtractJobsQuery(canUsePlayground);
  const { data: audioAssetsResp } = useQuery({
    queryKey: queryKeys.assets({ kind: 'audio', limit: 100 }),
    queryFn: () => adminClient.listAssets({ kind: 'audio', limit: 100 }),
    enabled: canUsePlayground,
    staleTime: 10_000,
  });
  const { data: videoAssetsResp } = useQuery({
    queryKey: queryKeys.assets({ kind: 'video', limit: 100 }),
    queryFn: () => adminClient.listAssets({ kind: 'video', limit: 100 }),
    enabled: canUsePlayground,
    staleTime: 10_000,
  });
  const audioAssets = audioAssetsResp?.items ?? [];
  const mediaAssets = [...(videoAssetsResp?.items ?? []), ...audioAssets];

  const initialTab: VoiceStudioTab = tab && VALID_TABS.has(tab as VoiceStudioTab)
    ? (tab as VoiceStudioTab)
    : 'bench';

  const handleLaunchTts = (modelId = 'qwen3-tts') => {
    openLauncher({
      gpuType: modelId === 'voxcpm2' ? 'L4' : 'T4',
      instanceMode: 'single',
      models: [modelId],
      gdriveEnabled: true,
      gdriveSyncDirs: ['workspace', 'hf_cache', 'outputs'],
      syncOutputsToVps: false,
      label: `多语种语音工坊 · ${modelId}`,
    });
  };

  return (
    <VoiceStudioView
      initialTab={initialTab}
      runtimes={runtimes}
      catalog={catalog}
      voiceCatalog={voiceCatalog}
      finetuneJobs={finetuneJobs}
      extractJobs={extractJobs}
      audioAssets={audioAssets}
      mediaAssets={mediaAssets}
      publicBaseUrl={settings?.public_base_url ?? (typeof window !== 'undefined' ? window.location.origin : '')}
      isViewer={adminMe.role === 'viewer' || !hasPerm('playground:use')}
      canLaunch={hasPerm('fleet:launch')}
      onTabChange={(next) => navigate(`/voices/${next}`, { replace: true })}
      onVoicesChanged={() => {
        void qc.invalidateQueries({ queryKey: ['voices'] });
        void qc.invalidateQueries({ queryKey: ['assets'] });
      }}
      onAssetsChanged={() => { void qc.invalidateQueries({ queryKey: ['assets'] }); }}
      onLaunchTtsRuntime={handleLaunchTts}
      onOpenVoiceWorkflows={() => navigate('/workflows')}
      onNotify={notify}
    />
  );
}
