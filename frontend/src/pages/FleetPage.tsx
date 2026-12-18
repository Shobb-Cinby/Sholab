import { useMemo } from 'react';
import { useNavigate } from 'react-router';
import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '../app/queryClient';
import { useCatalogQuery, useQuotaQuery, useRuntimesQuery, useTrackerFeedQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { FleetOverview } from '../features/fleet/FleetOverview';

export default function FleetPage() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { settings, hasPerm, openLauncher, openModelsDialog, openLlmConnectDialog, notify } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const { data: runtimes = [], isFetching, refetch } = useRuntimesQuery(canReadFleet);
  const { data: quota = null } = useQuotaQuery(canReadFleet);
  const { data: catalog = null } = useCatalogQuery(canReadFleet);
  const canManageSettings = hasPerm('settings:manage');
  const { data: trackerFeed } = useTrackerFeedQuery(canManageSettings && canReadFleet, 150);

  const pendingTrackerCount = useMemo(
    () => (trackerFeed?.items ?? []).filter((item) => item.status === 'new' && !item.in_catalog).length,
    [trackerFeed?.items],
  );
  const maxSlots = quota?.max_concurrent_gpus ?? settings?.max_concurrent_gpus ?? 5;

  return (
    <FleetOverview
      runtimes={runtimes}
      quota={quota}
      catalog={catalog}
      pendingTrackerCount={pendingTrackerCount}
      maxSlots={maxSlots}
      loading={isFetching}
      canLaunch={hasPerm('fleet:launch')}
      canStop={hasPerm('fleet:stop')}
      canUsePlayground={hasPerm('playground:use')}
      canManageSettings={canManageSettings}
      onOpenLauncher={(preset) => openLauncher(preset ?? null)}
      onOpenModelsDialog={(rt) => openModelsDialog({ runtime: rt })}
      onOpenLlmApiDialog={(rt) => openLlmConnectDialog({ runtimeId: rt.id })}
      onOpenNotebook={(rt) => navigate(`/notebooks/${encodeURIComponent(rt.id)}`)}
      onCloneSwitchMode={(rt) => openLauncher({
        gpuType: rt.gpu_type,
        models: rt.models,
        instanceMode: rt.instance_mode === 'multi' ? 'single' : 'multi',
        label: rt.label,
      })}
      onEditRelaunch={(rt) => openLauncher({
        gpuType: rt.requested_gpu_type ?? rt.gpu_type,
        models: rt.instance_mode === 'standalone_comfy' ? [] : rt.models,
        instanceMode: rt.instance_mode,
        label: rt.label,
        idleTimeoutSec: rt.idle_timeout_sec,
        keepAlivePolicy: rt.keep_alive_policy,
        warmupModels: rt.warmup_models,
        highMem: rt.high_mem,
        maxDailyRespawns: rt.max_daily_respawns,
        minBalanceCuFloor: rt.min_balance_cu_floor,
        provisionRetryMode: rt.provision_retry_mode,
        provisionMaxRetries: rt.provision_max_retries,
        provisionRetryIntervalSec: rt.provision_retry_interval_sec,
        launchMode: rt.launch_mode,
        notebookId: rt.notebook_id,
        gdriveEnabled: rt.gdrive_enabled,
        gdriveFolder: rt.gdrive_folder,
        gdriveSyncDirs: rt.gdrive_sync_dirs,
        syncOutputsToVps: rt.sync_outputs_to_vps,
        replaceRuntimeId: rt.status === 'error' || rt.status === 'stopped' ? rt.id : null,
      })}
      onRefresh={async () => {
        await Promise.all([
          refetch(),
          qc.invalidateQueries({ queryKey: queryKeys.quota }),
        ]);
      }}
      onNotify={notify}
    />
  );
}
