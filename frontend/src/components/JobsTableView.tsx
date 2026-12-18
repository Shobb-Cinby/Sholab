import { useMemo, useState } from 'react';
import { AlertCircle, Ban, CheckCircle2, Clock, Download, Loader2, RefreshCw, XCircle } from 'lucide-react';
import { adminClient } from '../api/adminClient';
import type { JobDTO, JobKind, JobStatus } from '../types/api';

export interface JobsTableViewProps {
  jobs: JobDTO[];
  loading: boolean;
  canCancelJobs?: boolean;
  onRefresh: () => void | Promise<void>;
}

const KIND_LABELS: Record<JobKind, string> = { image: '文生图', video: '异步视频', audio: '语音合成', chat: '对话推理' };

const STATUS_META: Record<JobStatus, { label: string; badgeClass: string }> = {
  queued: { label: '排队中', badgeClass: 'cms-badge cms-badge-neutral' },
  running: { label: '运行中', badgeClass: 'cms-badge cms-badge-info' },
  succeeded: { label: '已完成', badgeClass: 'cms-badge cms-badge-success' },
  failed: { label: '失败', badgeClass: 'cms-badge cms-badge-danger' },
  canceled: { label: '已取消', badgeClass: 'cms-badge cms-badge-warning' },
};

const renderStatusIcon = (status: JobStatus) => {
  const p = { size: 12, strokeWidth: 1.75, 'aria-hidden': true as const };
  if (status === 'queued') return <Clock {...p} />;
  if (status === 'running') return <Loader2 {...p} className="animate-spin" />;
  if (status === 'succeeded') return <CheckCircle2 {...p} />;
  if (status === 'failed') return <XCircle {...p} />;
  return <Ban {...p} />;
};

const formatDate = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { hour12: false });
};

export function JobsTableView({ jobs, loading, canCancelJobs = true, onRefresh }: JobsTableViewProps) {
  const [filterKind, setFilterKind] = useState<'all' | JobKind>('all');
  const [filterStatus, setFilterStatus] = useState<'all' | JobStatus>('all');
  const [cancelingId, setCancelingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const counts = useMemo(() => {
    const c = { queued: 0, running: 0, succeeded: 0, failed: 0 };
    for (const j of jobs) if (j.status in c) c[j.status as keyof typeof c] += 1;
    return c;
  }, [jobs]);

  const filteredJobs = useMemo(
    () => jobs.filter((j) => (filterKind === 'all' || j.kind === filterKind) && (filterStatus === 'all' || j.status === filterStatus)),
    [jobs, filterKind, filterStatus],
  );

  const handleCancelJob = async (jobId: string) => {
    if (cancelingId) return;
    setCancelingId(jobId);
    setActionError(null);
    try {
      await adminClient.cancelJob(jobId);
      await onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : '取消任务失败');
    } finally {
      setCancelingId(null);
    }
  };

  const hasActiveFilter = filterKind !== 'all' || filterStatus !== 'all';

  return (
    <div className="flex min-w-0 flex-col gap-5">
      <search>
        <form onSubmit={(e) => { e.preventDefault(); void onRefresh(); }} className="cms-card flex flex-col gap-4 p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-2.5 border-b pb-3.5" style={{ borderColor: 'var(--border-subtle)' }}>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>推理任务队列</h2>
              <span className="cms-badge cms-badge-neutral tabular-nums">共 {jobs.length} 条</span>
              {counts.running > 0 && <span className="cms-badge cms-badge-info tabular-nums"><span className="cms-status-dot" aria-hidden="true" />运行中 {counts.running}</span>}
              {counts.queued > 0 && <span className="cms-badge cms-badge-neutral tabular-nums">排队中 {counts.queued}</span>}
              {counts.succeeded > 0 && <span className="cms-badge cms-badge-success tabular-nums">已完成 {counts.succeeded}</span>}
              {counts.failed > 0 && <span className="cms-badge cms-badge-danger tabular-nums">失败 {counts.failed}</span>}
            </div>
            {hasActiveFilter && (
              <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => { setFilterKind('all'); setFilterStatus('all'); }}>
                清除筛选（当前匹配 {filteredJobs.length} 条）
              </button>
            )}
          </div>
          <div className="grid grid-cols-1 items-end gap-3 sm:grid-cols-2 lg:flex lg:flex-wrap lg:items-end lg:gap-4">
            <div className="flex min-w-0 flex-1 flex-col gap-1.5">
              <label htmlFor="jobs-filter-kind" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>任务类型</label>
              <select id="jobs-filter-kind" name="kind" className="cms-select w-full" value={filterKind} onChange={(e) => setFilterKind(e.target.value as 'all' | JobKind)}>
                <option value="all">全部类型</option>
                <option value="image">文生图 (image)</option>
                <option value="video">异步视频 (video)</option>
                <option value="audio">语音合成 (audio)</option>
                <option value="chat">对话推理 (chat)</option>
              </select>
            </div>
            <div className="flex min-w-0 flex-1 flex-col gap-1.5">
              <label htmlFor="jobs-filter-status" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>任务状态</label>
              <select id="jobs-filter-status" name="status" className="cms-select w-full" value={filterStatus} onChange={(e) => setFilterStatus(e.target.value as 'all' | JobStatus)}>
                <option value="all">全部状态</option>
                <option value="queued">排队中</option>
                <option value="running">运行中</option>
                <option value="succeeded">已完成</option>
                <option value="failed">失败</option>
                <option value="canceled">已取消</option>
              </select>
            </div>
            <div className="sm:col-span-2 lg:ml-auto lg:w-auto">
              <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full lg:w-auto" disabled={loading} onClick={() => void onRefresh()}>
                <RefreshCw size={15} strokeWidth={1.75} className={loading ? 'animate-spin' : undefined} aria-hidden="true" />
                <span>{loading ? '刷新中…' : '刷新任务'}</span>
              </button>
            </div>
          </div>
        </form>
      </search>

      {actionError && (
        <div role="alert" className="flex items-center gap-2 rounded-lg px-4 py-3 text-sm" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
          <AlertCircle size={16} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
          <span>{actionError}</span>
        </div>
      )}

      {filteredJobs.length === 0 ? (
        <div className="cms-card px-6 py-12 text-center" style={{ color: 'var(--text-secondary)' }}>
          <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>{loading ? '正在加载推理任务队列…' : '暂无匹配的推理任务'}</p>
          <p className="m-0 mt-1.5 text-xs">{hasActiveFilter ? '当前筛选条件下没有结果，可清除筛选条件查看全部任务。' : '可前往「快速演练场」或通过 OpenAI 兼容接口提交新的推理任务。'}</p>
        </div>
      ) : (
        <div tabIndex={0} role="region" aria-labelledby="jobs-table-caption" className="table-wrapper">
          <table className="cms-table jobs-table">
            <caption id="jobs-table-caption">异步推理任务队列（共 {filteredJobs.length} 条）</caption>
            <thead>
              <tr><th scope="col">任务 ID</th><th scope="col">类型</th><th scope="col">模型</th><th scope="col">状态</th><th scope="col">进度</th><th scope="col">创建时间</th><th scope="col">操作</th></tr>
            </thead>
            <tbody>
              {filteredJobs.map((job) => {
                const statusInfo = STATUS_META[job.status];
                const pct = Math.min(100, Math.max(0, job.status === 'succeeded' ? 100 : Math.round(job.progress)));
                const canCancel = canCancelJobs && (job.status === 'queued' || job.status === 'running');
                const barColor = job.status === 'failed' ? 'var(--danger-solid)' : job.status === 'succeeded' ? 'var(--success-solid)' : 'var(--accent)';
                return (
                  <tr key={job.id}>
                    <th scope="row" className="font-mono-data" title={job.id}>{job.id.length > 12 ? `${job.id.slice(0, 8)}…` : job.id}</th>
                    <td>{KIND_LABELS[job.kind]}</td>
                    <td className="font-mono-data break-all sm:break-normal">{job.model_id}</td>
                    <td><span className={statusInfo.badgeClass}>{renderStatusIcon(job.status)}<span>{statusInfo.label}</span></span></td>
                    <td>
                      <div className="inline-flex w-36 max-w-full items-center gap-2 sm:w-40">
                        <div className="h-2 min-w-0 flex-1 overflow-hidden rounded-full" style={{ backgroundColor: 'var(--border-subtle)' }}>
                          <div className="h-full transition-[width] duration-200" style={{ width: `${pct}%`, backgroundColor: barColor }} />
                        </div>
                        <span className="tabular-nums shrink-0 text-xs" style={{ color: 'var(--text-secondary)' }}>{pct}%</span>
                      </div>
                    </td>
                    <td className="tabular-nums text-xs">{formatDate(job.created_at)}</td>
                    <td>
                      <div className="flex flex-wrap items-center justify-end gap-2 sm:justify-start">
                        {job.download_url && (
                          <a href={job.download_url} download className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                            <Download size={14} strokeWidth={1.75} aria-hidden="true" /><span>下载</span>
                          </a>
                        )}
                        {canCancel && (
                          <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" disabled={cancelingId === job.id} onClick={() => void handleCancelJob(job.id)}>
                            <Ban size={14} strokeWidth={1.75} aria-hidden="true" /><span>{cancelingId === job.id ? '取消中…' : '取消'}</span>
                          </button>
                        )}
                        {!job.download_url && !canCancel && <span className="text-xs" style={{ color: 'var(--text-muted)' }}>—</span>}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
