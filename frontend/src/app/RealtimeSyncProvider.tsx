import { useCallback, useEffect, useRef, type ReactNode } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useStudioEventStream, type StudioSseMessage } from '../hooks/useStudioEventStream';
import type { QuotaUsageDTO, RuntimeDTO, RuntimeProgressDTO, RuntimeTelemetryDTO } from '../types/api';
import { safeHttpUrl } from '../utils/safeUrl';
import { queryKeys } from './queryClient';

export interface RealtimeSyncProviderProps {
  enabled: boolean;
  children: ReactNode;
}

const SYNC_EVENTS = [
  'quota.updated',
  'catalog.updated', 'catalog.tracker_synced', 'catalog.tracker_config_updated',
  'settings.updated', 'secrets.updated',
  'runtime.created', 'runtime.launched', 'runtime.adopted', 'runtime.status', 'runtime.updated', 'runtime.progress',
  'runtime.provision_retrying', 'runtime.ready', 'runtime.stopping', 'runtime.stopped',
  'runtime.deleted', 'runtime.pruned', 'runtime.error', 'runtime.reaped',
  'runtime.tunnel_reconnected', 'runtime.respawning', 'runtime.respawned', 'runtime.respawn_halted',
  'runtime.model_stage_started',
  'runtime.drive_mounting', 'runtime.drive_auth_required', 'runtime.drive_mounted', 'runtime.drive_error',
  'runtime.output_synced', 'runtime.telemetry',
  'orphan.detected', 'orphan.reaped', 'emergency.stop',
  'job.created', 'job.started', 'job.updated', 'job.progress', 'job.succeeded', 'job.failed', 'job.canceled',
  'workflow.created', 'workflow.updated', 'workflow.deleted', 'workflow.published', 'workflow.visibility_updated',
  'workflow_run.started', 'workflow_run.step_updated', 'workflow_run.completed', 'workflow_run.failed', 'workflow_run.canceled',
  'asset.created', 'asset.updated', 'asset.deleted', 'asset.batch_deleted',
  'voice.finetune.updated',
  'voice.extract.updated',
] as const;

export function RealtimeSyncProvider({ enabled, children }: RealtimeSyncProviderProps) {
  const qc = useQueryClient();
  const timersRef = useRef<Map<string, number>>(new Map());
  const queuedKeysRef = useRef<Map<string, Map<string, readonly unknown[]>>>(new Map());

  const scheduleInvalidate = useCallback((bucket: string, keys: ReadonlyArray<readonly unknown[]>, delayMs = 350) => {
    let bucketKeys = queuedKeysRef.current.get(bucket);
    if (!bucketKeys) {
      bucketKeys = new Map<string, readonly unknown[]>();
      queuedKeysRef.current.set(bucket, bucketKeys);
    }
    for (const k of keys) {
      bucketKeys.set(JSON.stringify(k), k);
    }
    if (timersRef.current.has(bucket)) return;
    const tid = window.setTimeout(() => {
      timersRef.current.delete(bucket);
      const pending = queuedKeysRef.current.get(bucket);
      queuedKeysRef.current.delete(bucket);
      if (!pending) return;
      for (const k of pending.values()) {
        void qc.invalidateQueries({ queryKey: k });
      }
    }, delayMs);
    timersRef.current.set(bucket, tid);
  }, [qc]);

  const handleEvent = useCallback((msg: StudioSseMessage) => {
    const type = msg.eventType;
    const d = msg.data;
    const payload = (d.payload && typeof d.payload === 'object' ? d.payload : d) as Record<string, unknown>;

    if (type === 'quota.updated') {
      if (typeof payload.updated_at === 'string' && typeof payload.driver_mode === 'string') {
        qc.setQueryData<QuotaUsageDTO>(queryKeys.quota, payload as unknown as QuotaUsageDTO);
      } else {
        scheduleInvalidate('quota', [queryKeys.quota], 250);
      }
      return;
    }

    if (type === 'runtime.telemetry') {
      const rid = (typeof d.runtime_id === 'string' ? d.runtime_id : null)
        ?? (typeof payload.runtime_id === 'string' ? payload.runtime_id : null);
      const tel = (payload.telemetry && typeof payload.telemetry === 'object' ? payload.telemetry : payload) as RuntimeTelemetryDTO;
      if (rid && typeof tel.collected_at === 'string') {
        qc.setQueryData<RuntimeDTO[]>(queryKeys.runtimes, (prev) => (
          prev ? prev.map((rt) => (rt.id === rid ? { ...rt, telemetry: tel } : rt)) : prev
        ));
      }
      return;
    }

    if (type === 'runtime.progress') {
      const rid = (typeof d.runtime_id === 'string' ? d.runtime_id : null)
        ?? (typeof payload.runtime_id === 'string' ? payload.runtime_id : null);
      const prog = (payload.progress && typeof payload.progress === 'object' ? payload.progress : null) as RuntimeProgressDTO | null;
      if (rid && prog && typeof prog.phase === 'string') {
        qc.setQueryData<RuntimeDTO[]>(queryKeys.runtimes, (prev) => (
          prev ? prev.map((rt) => (rt.id === rid ? { ...rt, startup_progress: prog } : rt)) : prev
        ));
      } else {
        scheduleInvalidate('fleet', [queryKeys.runtimes], 350);
      }
      return;
    }

    if (
      type === 'runtime.drive_mounting'
      || type === 'runtime.drive_auth_required'
      || type === 'runtime.drive_mounted'
      || type === 'runtime.drive_error'
    ) {
      const rid = (typeof d.runtime_id === 'string' ? d.runtime_id : null)
        ?? (typeof payload.runtime_id === 'string' ? payload.runtime_id : null);
      if (rid) {
        qc.setQueryData<RuntimeDTO[]>(queryKeys.runtimes, (prev) => (
          prev
            ? prev.map((rt) => {
              if (rt.id !== rid) return rt;
              if (type === 'runtime.drive_mounting') {
                return { ...rt, drive_mount_status: 'mounting', drive_error_message: null };
              }
              if (type === 'runtime.drive_auth_required') {
                const url = typeof payload.auth_url === 'string' ? safeHttpUrl(payload.auth_url) : rt.drive_auth_url;
                return { ...rt, drive_mount_status: 'auth_required', drive_auth_url: url, drive_error_message: null };
              }
              if (type === 'runtime.drive_mounted') {
                return { ...rt, drive_mount_status: 'mounted', drive_auth_url: null, drive_error_message: null };
              }
              const errMsg = typeof payload.message === 'string' ? payload.message : rt.drive_error_message;
              return { ...rt, drive_mount_status: 'error', drive_error_message: errMsg ?? null };
            })
            : prev
        ));
      }
      scheduleInvalidate('fleet', [queryKeys.runtimes], 400);
      return;
    }

    if (type === 'catalog.updated' || type === 'catalog.tracker_synced' || type === 'catalog.tracker_config_updated') {
      scheduleInvalidate('catalog', [queryKeys.catalog], 300);
      if (payload.action === 'gpu_rate_calibrated' || payload.action === 'gpu_rates_updated') {
        scheduleInvalidate('fleet', [queryKeys.runtimes, queryKeys.quota], 300);
      }
      return;
    }

    if (type === 'settings.updated') {
      scheduleInvalidate('quota', [queryKeys.quota], 250);
      return;
    }

    if (type === 'secrets.updated') {
      window.dispatchEvent(new CustomEvent('cms:secrets-updated'));
      return;
    }

    if (type.startsWith('runtime.') || type.startsWith('orphan.') || type === 'emergency.stop') {
      scheduleInvalidate('fleet', [queryKeys.runtimes, queryKeys.quota, queryKeys.orphans], 400);
      if (type === 'runtime.output_synced') {
        scheduleInvalidate('assets', [['assets']], 500);
      }
      return;
    }

    if (type.startsWith('job.')) {
      scheduleInvalidate('jobs', [queryKeys.jobs], 450);
      return;
    }

    if (type.startsWith('workflow_run.')) {
      scheduleInvalidate('wf_runs', [['workflows', 'runs']], 400);
      if (type === 'workflow_run.completed') {
        scheduleInvalidate('assets', [['assets']], 500);
      }
      return;
    }

    if (type.startsWith('workflow.')) {
      scheduleInvalidate('workflows', [['workflows', 'list']], 350);
      return;
    }

    if (type.startsWith('asset.')) {
      scheduleInvalidate('assets', [['assets']], 350);
      return;
    }

    if (type.startsWith('voice.')) {
      scheduleInvalidate('voices', [['voices']], 350);
    }
  }, [qc, scheduleInvalidate]);

  useStudioEventStream(SYNC_EVENTS, handleEvent, enabled);

  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      for (const tid of timers.values()) window.clearTimeout(tid);
      timers.clear();
    };
  }, []);

  return <>{children}</>;
}
