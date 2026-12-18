import { useEffect, useRef, useState } from 'react';
import { adminClient, AdminApiError, notifyAdminUnauthorized } from '../api/adminClient';

export interface StudioSseMessage {
  eventType: string;
  data: Record<string, unknown>;
  raw: string;
  receivedAt: string;
}

export type StudioSseState = 'connecting' | 'open' | 'reconnecting' | 'closed';
type EventHandler = (msg: StudioSseMessage) => void;
type StateListener = (state: StudioSseState) => void;

export const STUDIO_SSE_EVENTS = [
  'message', 'event',
  'runtime.created', 'runtime.launched', 'runtime.adopted', 'runtime.status', 'runtime.updated', 'runtime.progress',
  'runtime.provision_retrying', 'runtime.ready', 'runtime.stopping', 'runtime.stopped',
  'runtime.deleted', 'runtime.pruned', 'runtime.error', 'runtime.reaped',
  'runtime.tunnel_reconnected', 'runtime.respawning', 'runtime.respawned', 'runtime.respawn_halted',
  'runtime.model_download_started', 'runtime.model_stage_started', 'runtime.ssh_degraded',
  'runtime.notebook_updated', 'runtime.cell_started', 'runtime.cell_output', 'runtime.cell_finished',
  'runtime.drive_mounting', 'runtime.drive_auth_required', 'runtime.drive_mounted', 'runtime.drive_error',
  'runtime.output_synced', 'runtime.output_sync_warning',
  'runtime.log', 'runtime.telemetry',
  'job.created', 'job.started', 'job.updated', 'job.progress', 'job.succeeded', 'job.failed', 'job.canceled',
  'workflow.created', 'workflow.updated', 'workflow.deleted', 'workflow.published', 'workflow.visibility_updated',
  'workflow_run.started', 'workflow_run.step_updated', 'workflow_run.completed', 'workflow_run.failed', 'workflow_run.canceled',
  'workflow.run.created', 'workflow.run.updated', 'workflow.run.step', 'workflow.run.completed',
  'asset.created', 'asset.updated', 'asset.deleted', 'asset.batch_deleted',
  'quota.updated', 'catalog.updated', 'catalog.tracker_synced', 'catalog.tracker_config_updated',
  'settings.updated', 'secrets.updated',
  'api_key.created', 'api_key.updated', 'api_key.revoked', 'api_key.deleted', 'api_key.pruned', 'orphan.detected', 'orphan.reaped',
  'emergency.stop', 'comfy.download',
] as const;

const RECONNECT_BACKOFF_MS = [1500, 3000, 6000, 15000] as const;

let sharedSource: EventSource | null = null;
let sharedState: StudioSseState = 'closed';
let refCount = 0;
let closeTimer: number | null = null;
let reconnectTimer: number | null = null;
let reconnectAttempt = 0;
let connectionEpoch = 0;
let unloadBound = false;
const wildcardHandlers = new Set<EventHandler>();
const typedHandlers = new Map<string, Set<EventHandler>>();
const stateListeners = new Set<StateListener>();
const attachedTypes = new Set<string>();

function clearReconnectTimer(): void {
  if (reconnectTimer !== null) {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function forceCloseSharedSource(): void {
  connectionEpoch += 1;
  if (closeTimer !== null) {
    window.clearTimeout(closeTimer);
    closeTimer = null;
  }
  clearReconnectTimer();
  reconnectAttempt = 0;
  if (sharedSource) {
    sharedSource.close();
    sharedSource = null;
    attachedTypes.clear();
  }
  setSharedState('closed');
}

function setSharedState(next: StudioSseState): void {
  if (sharedState === next) return;
  sharedState = next;
  for (const fn of stateListeners) fn(next);
}

function dispatch(eventType: string, raw: string): void {
  let data: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (parsed && typeof parsed === 'object') data = parsed as Record<string, unknown>;
  } catch {
    data = { message: raw };
  }
  const resolvedType = typeof data.event_type === 'string' && (eventType === 'message' || eventType === 'event')
    ? data.event_type
    : eventType;
  const msg: StudioSseMessage = { eventType: resolvedType, data, raw, receivedAt: new Date().toISOString() };
  for (const fn of wildcardHandlers) fn(msg);
  const direct = typedHandlers.get(resolvedType);
  if (direct) for (const fn of direct) fn(msg);
  if (resolvedType !== eventType) {
    const alias = typedHandlers.get(eventType);
    if (alias) for (const fn of alias) fn(msg);
  }
}

function attachEventType(es: EventSource, type: string): void {
  if (attachedTypes.has(type)) return;
  attachedTypes.add(type);
  es.addEventListener(type, (ev) => {
    const me = ev as MessageEvent<string>;
    dispatch(type, typeof me.data === 'string' ? me.data : '');
  });
}

function scheduleReconnect(epoch: number): void {
  if (epoch !== connectionEpoch || refCount <= 0 || sharedSource || typeof window === 'undefined') return;
  clearReconnectTimer();
  const delay = RECONNECT_BACKOFF_MS[Math.min(reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)];
  reconnectAttempt += 1;
  setSharedState('reconnecting');
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    if (epoch !== connectionEpoch || refCount <= 0 || sharedSource) return;
    ensureConnected();
  }, delay);
}

async function handleClosedSource(epoch: number): Promise<void> {
  if (epoch !== connectionEpoch || refCount <= 0) {
    if (refCount <= 0) setSharedState('closed');
    return;
  }
  setSharedState('reconnecting');
  try {
    const me = await adminClient.me();
    if (epoch !== connectionEpoch) return;
    if (!me.authenticated) {
      forceCloseSharedSource();
      notifyAdminUnauthorized();
      return;
    }
    const canStream = me.role === 'owner' || (me.permissions ?? []).includes('fleet:read');
    if (!canStream) {
      clearReconnectTimer();
      reconnectAttempt = 0;
      setSharedState('closed');
      return;
    }
    if (refCount > 0) scheduleReconnect(epoch);
  } catch (err) {
    if (epoch !== connectionEpoch) return;
    if (err instanceof AdminApiError && err.status === 401) {
      forceCloseSharedSource();
      notifyAdminUnauthorized();
      return;
    }
    if (refCount > 0) scheduleReconnect(epoch);
  }
}

function ensureConnected(): void {
  if (closeTimer !== null) {
    window.clearTimeout(closeTimer);
    closeTimer = null;
  }
  clearReconnectTimer();
  if (sharedSource || refCount <= 0 || typeof window === 'undefined' || typeof EventSource === 'undefined') return;
  if (!unloadBound) {
    unloadBound = true;
    window.addEventListener('pagehide', forceCloseSharedSource);
    window.addEventListener('beforeunload', forceCloseSharedSource);
  }
  const epoch = ++connectionEpoch;
  try {
    setSharedState(reconnectAttempt > 0 ? 'reconnecting' : 'connecting');
    const es = new EventSource('/api/admin/events/stream', { withCredentials: true });
    sharedSource = es;
    attachedTypes.clear();
    es.onopen = () => {
      if (sharedSource !== es) return;
      reconnectAttempt = 0;
      clearReconnectTimer();
      setSharedState('open');
    };
    es.onerror = () => {
      if (sharedSource !== es) return;
      if (es.readyState === EventSource.CLOSED) {
        es.close();
        sharedSource = null;
        attachedTypes.clear();
        void handleClosedSource(epoch);
      } else {
        setSharedState('reconnecting');
      }
    };
    for (const evt of STUDIO_SSE_EVENTS) attachEventType(es, evt);
    for (const evt of typedHandlers.keys()) attachEventType(es, evt);
  } catch {
    sharedSource = null;
    attachedTypes.clear();
    if (refCount > 0) scheduleReconnect(epoch);
    else setSharedState('closed');
  }
}

function releaseConnection(): void {
  refCount = Math.max(0, refCount - 1);
  if (refCount > 0) return;
  clearReconnectTimer();
  reconnectAttempt = 0;
  if (!sharedSource) {
    connectionEpoch += 1;
    setSharedState('closed');
    return;
  }
  if (closeTimer !== null) return;
  closeTimer = window.setTimeout(() => {
    closeTimer = null;
    if (refCount === 0) {
      forceCloseSharedSource();
    }
  }, 800);
}

/** Subscribe to singleton `/api/admin/events/stream`. Pass `'*'` or empty array for all events. */
export function subscribeStudioEvents(eventTypes: readonly string[] | '*', handler: EventHandler): () => void {
  refCount += 1;
  if (eventTypes === '*' || eventTypes.length === 0) {
    wildcardHandlers.add(handler);
  } else {
    for (const t of eventTypes) {
      let bucket = typedHandlers.get(t);
      if (!bucket) {
        bucket = new Set();
        typedHandlers.set(t, bucket);
      }
      bucket.add(handler);
      if (sharedSource) attachEventType(sharedSource, t);
    }
  }
  ensureConnected();
  return () => {
    if (eventTypes === '*' || eventTypes.length === 0) {
      wildcardHandlers.delete(handler);
    } else {
      for (const t of eventTypes) {
        const bucket = typedHandlers.get(t);
        if (bucket) {
          bucket.delete(handler);
          if (bucket.size === 0) typedHandlers.delete(t);
        }
      }
    }
    releaseConnection();
  };
}

export function useStudioEventStream(
  eventTypes: readonly string[] | '*',
  onEvent: EventHandler,
  enabled = true,
): StudioSseState {
  const [state, setState] = useState<StudioSseState>(sharedState);
  const handlerRef = useRef(onEvent);
  handlerRef.current = onEvent;
  const key = eventTypes === '*' ? '*' : eventTypes.join(',');

  useEffect(() => {
    if (!enabled) return;
    stateListeners.add(setState);
    setState(sharedState);
    const list = key === '*' ? '*' : key.split(',').filter(Boolean);
    const unsub = subscribeStudioEvents(list, (msg) => handlerRef.current(msg));
    return () => {
      stateListeners.delete(setState);
      unsub();
    };
  }, [enabled, key]);

  return state;
}
