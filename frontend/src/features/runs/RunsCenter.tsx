import { useCallback, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity, ArrowUpRight, Ban, CheckCircle2, Clock, Loader2, Pause, Play, RefreshCw,
  Search, Terminal, Workflow, XCircle,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { JobsTableView } from '../../components/JobsTableView';
import { useStudioEventStream, type StudioSseMessage } from '../../hooks/useStudioEventStream';
import type { EventRecordDTO, JobDTO, WorkflowRunDTO, WorkflowRunStatus } from '../../types/api';

export interface RunsCenterProps {
  jobs: JobDTO[];
  jobsLoading: boolean;
  canReadFleet?: boolean;
  canReadWorkflows?: boolean;
  canCancelJobs?: boolean;
  canCancelWorkflows?: boolean;
  onRefreshJobs: () => Promise<void> | void;
}

type RunsTab = 'workflows' | 'jobs' | 'events';
const MAX_EVENTS = 200;
const ALL_SSE_EVENTS = [
  'message', 'event', 'runtime.launched', 'runtime.status', 'runtime.ready', 'runtime.stopped', 'runtime.error',
  'runtime.provision_retrying', 'runtime.tunnel_reconnected', 'runtime.drive_mounted', 'runtime.output_synced',
  'job.created', 'job.started', 'job.progress', 'job.succeeded', 'job.failed', 'job.canceled',
  'workflow_run.started', 'workflow_run.step_updated', 'workflow_run.completed', 'workflow_run.failed', 'workflow_run.canceled',
  'asset.created', 'asset.deleted', 'orphan.detected', 'orphan.reaped', 'emergency.stop',
];

const WF_STATUS_META: Record<WorkflowRunStatus, { label: string; cls: string }> = {
  queued: { label: '排队中', cls: 'cms-badge-neutral' },
  running: { label: '执行中', cls: 'cms-badge-info' },
  succeeded: { label: '已完成', cls: 'cms-badge-success' },
  failed: { label: '失败', cls: 'cms-badge-danger' },
  canceled: { label: '已取消', cls: 'cms-badge-warning' },
};

const fmtDate = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { hour12: false });
};

const fmtTime = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString('zh-CN', { hour12: false });
};

export function RunsCenter({
  jobs, jobsLoading, canReadFleet = true, canReadWorkflows = true,
  canCancelJobs = true, canCancelWorkflows = true, onRefreshJobs,
}: RunsCenterProps) {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [tab, setTab] = useState<RunsTab>(() => (canReadWorkflows ? 'workflows' : 'jobs'));
  const [wfStatusFilter, setWfStatusFilter] = useState<'all' | WorkflowRunStatus>('all');
  const [cancelingRunId, setCancelingRunId] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);

  const [paused, setPaused] = useState(false);
  const [eventQuery, setEventQuery] = useState('');
  const [events, setEvents] = useState<EventRecordDTO[]>([]);
  const pausedRef = useRef(false);
  pausedRef.current = paused;

  const { data: wfRuns = [], isFetching: wfFetching, refetch: refetchWfRuns } = useQuery<WorkflowRunDTO[]>({
    queryKey: ['workflows', 'runs', 'center'],
    queryFn: () => adminClient.listWorkflowRuns({ limit: 80 }),
    enabled: canReadWorkflows,
    staleTime: 10_000,
  });

  const handleSse = useCallback((msg: StudioSseMessage) => {
    if (pausedRef.current) return;
    const d = msg.data;
    const eventType = typeof d.event_type === 'string' ? d.event_type : msg.eventType;
    if (!eventType || eventType === 'runtime.telemetry') return;
    const rec: EventRecordDTO = {
      id: typeof d.id === 'number' ? d.id : Date.now(),
      event_type: eventType,
      runtime_id: typeof d.runtime_id === 'string' ? d.runtime_id : null,
      job_id: typeof d.job_id === 'string' ? d.job_id : null,
      payload: (d.payload && typeof d.payload === 'object' ? d.payload : d) as Record<string, unknown>,
      created_at: typeof d.created_at === 'string' ? d.created_at : msg.receivedAt,
    };
    setEvents((prev) => (
      typeof d.id === 'number' && prev.some((x) => x.id === rec.id)
        ? prev
        : [rec, ...prev].slice(0, MAX_EVENTS)
    ));
  }, []);
  const sseStatus = useStudioEventStream(ALL_SSE_EVENTS, handleSse, canReadFleet);

  const filteredWfRuns = useMemo(
    () => (wfStatusFilter === 'all' ? wfRuns : wfRuns.filter((r) => r.status === wfStatusFilter)),
    [wfRuns, wfStatusFilter],
  );

  const runningWfCount = useMemo(
    () => wfRuns.filter((r) => r.status === 'running' || r.status === 'queued').length,
    [wfRuns],
  );
  const runningJobCount = useMemo(
    () => jobs.filter((j) => j.status === 'running' || j.status === 'queued').length,
    [jobs],
  );

  const filteredEvents = useMemo(() => {
    const q = eventQuery.trim().toLowerCase();
    if (!q) return events;
    return events.filter((e) => (
      e.event_type.toLowerCase().includes(q)
      || (e.runtime_id ?? '').toLowerCase().includes(q)
      || (e.job_id ?? '').toLowerCase().includes(q)
      || JSON.stringify(e.payload).toLowerCase().includes(q)
    ));
  }, [events, eventQuery]);

  const handleCancelWfRun = async (runId: string) => {
    if (cancelingRunId) return;
    setCancelingRunId(runId);
    setRunError(null);
    try {
      await adminClient.cancelWorkflowRun(runId);
      await qc.invalidateQueries({ queryKey: ['workflows', 'runs'] });
      await refetchWfRuns();
    } catch (err) {
      setRunError(err instanceof AdminApiError ? err.message : '取消工作流运行失败');
    } finally {
      setCancelingRunId(null);
    }
  };

  return (
    <div className="min-w-0 space-y-5" data-testid="runs-center-v2">
      {/* Unified Tab Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div role="tablist" aria-label="运行中心视图" className="cms-segmented flex max-w-full flex-nowrap overflow-x-auto">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'workflows'}
            data-testid="runs-tab-workflows"
            className="cms-segmented-btn"
            onClick={() => setTab('workflows')}
          >
            <Workflow size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>工作流运行 ({wfRuns.length})</span>
            {runningWfCount > 0 && <span className="cms-badge cms-badge-info font-mono-data">{runningWfCount}</span>}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'jobs'}
            data-testid="runs-tab-jobs"
            className="cms-segmented-btn"
            onClick={() => setTab('jobs')}
          >
            <Activity size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>推理任务队列 ({jobs.length})</span>
            {runningJobCount > 0 && <span className="cms-badge cms-badge-info font-mono-data">{runningJobCount}</span>}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'events'}
            data-testid="runs-tab-events"
            className="cms-segmented-btn"
            onClick={() => setTab('events')}
          >
            <Terminal size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>全局事件流 ({events.length})</span>
          </button>
        </div>
      </div>

      {/* Tab 1: Workflow Runs */}
      {tab === 'workflows' && (
        <section className="space-y-4" data-testid="workflow-runs-panel">
          <div className="cms-card flex flex-wrap items-center justify-between gap-3 p-3.5 sm:px-4">
            <div role="group" aria-label="按运行状态筛选" className="cms-segmented flex flex-nowrap overflow-x-auto">
              {([
                ['all', '全部'],
                ['running', '执行中'],
                ['succeeded', '已完成'],
                ['failed', '失败'],
                ['canceled', '已取消'],
              ] as const).map(([id, lbl]) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={wfStatusFilter === id}
                  onClick={() => setWfStatusFilter(id)}
                  className="cms-segmented-btn shrink-0"
                  style={{ minBlockSize: 32, padding: '4px 10px', fontSize: '0.78rem' }}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={wfFetching || !canReadWorkflows}
              onClick={() => void refetchWfRuns()}
            >
              <RefreshCw size={14} className={wfFetching ? 'animate-spin' : undefined} aria-hidden="true" />
              <span>{wfFetching ? '刷新中' : '刷新记录'}</span>
            </button>
          </div>

          {runError && (
            <div role="alert" className="rounded-xl px-4 py-2.5 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
              {runError}
            </div>
          )}

          {!canReadWorkflows ? (
            <div className="cms-tray">
              <div className="cms-tray-inner py-10 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
                当前账号缺少演练与工作流访问权限（<code className="font-mono-data">playground:use</code>），无法查询工作流运行记录。
              </div>
            </div>
          ) : filteredWfRuns.length === 0 ? (
            <div className="cms-tray">
              <div className="cms-tray-inner py-10 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
                {wfFetching ? '正在加载工作流运行记录…' : '暂无匹配的工作流运行记录。'}
              </div>
            </div>
          ) : (
            <div className="space-y-3">
              {filteredWfRuns.map((run) => {
                const sm = WF_STATUS_META[run.status];
                const pct = Math.min(100, Math.max(0, Math.round(run.progress > 0 && run.progress <= 1 ? run.progress * 100 : run.progress)));
                const canCancel = canCancelWorkflows && (run.status === 'queued' || run.status === 'running');
                const hitRuntimes = Array.from(new Set(run.steps.map((s) => s.runtime_id).filter((id): id is string => Boolean(id))));
                return (
                  <article key={run.id} className="cms-tray" data-testid={`wf-run-row-${run.id}`}>
                    <div className="cms-tray-inner flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                      <div className="min-w-0 flex-1 space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`cms-badge ${sm.cls}`}>
                            {run.status === 'running' ? <Loader2 size={11} className="animate-spin" aria-hidden="true" />
                              : run.status === 'succeeded' ? <CheckCircle2 size={11} aria-hidden="true" />
                                : run.status === 'failed' ? <XCircle size={11} aria-hidden="true" />
                                  : <Clock size={11} aria-hidden="true" />}
                            <span>{sm.label}</span>
                          </span>
                          <span className="truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {run.workflow_name}
                          </span>
                          <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                            #{run.id.slice(-8)}
                          </span>
                        </div>

                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
                          <span className="font-mono-data">{fmtDate(run.created_at)}</span>
                          <span>步骤 {run.steps.filter((s) => s.status === 'succeeded').length}/{run.steps.length}</span>
                          {run.output_asset_ids.length > 0 && (
                            <span className="cms-badge cms-badge-success font-mono-data">产物 {run.output_asset_ids.length}</span>
                          )}
                          {hitRuntimes.map((rid) => (
                            <span key={rid} className="cms-badge cms-badge-neutral font-mono-data" title={`执行实例 ${rid}`}>
                              GPU #{rid.slice(-6)}
                            </span>
                          ))}
                        </div>

                        {run.error_message && (
                          <p className="m-0 text-xs" style={{ color: 'var(--danger-text)' }}>{run.error_message}</p>
                        )}
                      </div>

                      <div className="flex shrink-0 flex-wrap items-center gap-2">
                        <div className="flex w-28 items-center gap-2">
                          <progress className={`cms-progress ${run.status === 'failed' ? 'cms-progress-danger' : ''}`} max={100} value={pct} />
                          <span className="cms-num text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{pct}%</span>
                        </div>
                        {canCancel && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-danger-outline cms-btn-sm"
                            disabled={cancelingRunId === run.id}
                            onClick={() => void handleCancelWfRun(run.id)}
                          >
                            <Ban size={12} aria-hidden="true" /><span>{cancelingRunId === run.id ? '取消中' : '取消'}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="cms-btn cms-btn-secondary cms-btn-sm"
                          data-testid={`wf-run-inspect-${run.id}`}
                          onClick={() => navigate(`/workflows/${encodeURIComponent(run.workflow_id)}?run=${encodeURIComponent(run.id)}`)}
                        >
                          <ArrowUpRight size={13} aria-hidden="true" /><span>在工坊查看</span>
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Tab 2: Jobs Table */}
      {tab === 'jobs' && (
        <JobsTableView jobs={jobs} loading={jobsLoading} canCancelJobs={canCancelJobs} onRefresh={onRefreshJobs} />
      )}

      {/* Tab 3: Searchable Global SSE Console */}
      {tab === 'events' && (
        <section className="cms-tray" data-testid="global-sse-console">
          <div className="cms-tray-header flex-wrap gap-2">
            <span className="inline-flex items-center gap-2">
              <Terminal size={14} aria-hidden="true" />
              <span>全局 SSE 事件控制台</span>
              <span className={`cms-badge ${sseStatus === 'open' ? 'cms-badge-success' : sseStatus === 'closed' ? 'cms-badge-danger' : 'cms-badge-warning'}`}>
                {sseStatus === 'open' ? '实时连接中' : sseStatus === 'closed' ? '已断开' : '重连中'}
              </span>
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search size={13} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2" style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
                <input
                  type="search"
                  value={eventQuery}
                  onChange={(e) => setEventQuery(e.target.value)}
                  placeholder="按事件类型或 ID 检索…"
                  className="cms-input text-xs"
                  style={{ paddingInlineStart: '1.8rem', minBlockSize: 30, inlineSize: 210 }}
                />
              </div>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => setPaused((p) => !p)}>
                {paused ? <Play size={12} aria-hidden="true" /> : <Pause size={12} aria-hidden="true" />}
                <span>{paused ? '继续' : '暂停'}</span>
              </button>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={events.length === 0} onClick={() => setEvents([])}>
                清空
              </button>
            </div>
          </div>

          <div className="cms-tray-inner p-3">
            <div className="cms-terminal max-h-[480px] overflow-y-auto rounded-lg p-3 text-xs leading-relaxed">
              {filteredEvents.length === 0 ? (
                <div className="py-8 text-center" style={{ color: 'var(--text-terminal-muted)' }}>
                  {paused ? '事件流已暂停' : '暂无匹配的实时事件，系统运行期间的新事件将实时滚动输出。'}
                </div>
              ) : (
                filteredEvents.map((ev, i) => (
                  <div key={`${ev.id}-${i}`} className="flex items-start gap-2.5 py-0.5">
                    <span className="shrink-0" style={{ color: 'var(--text-terminal-muted)' }}>{fmtTime(ev.created_at)}</span>
                    <span className="shrink-0 font-semibold" style={{ color: '#93abff' }}>{ev.event_type}</span>
                    {ev.runtime_id && <span className="shrink-0 opacity-75">#{ev.runtime_id.slice(-6)}</span>}
                    <span className="min-w-0 break-all opacity-90">{JSON.stringify(ev.payload).slice(0, 320)}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
