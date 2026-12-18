import { useCallback, useEffect, useId, useMemo, useState, type FormEvent } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle, Check, ExternalLink, FileSpreadsheet, Plus, RefreshCw, RotateCcw, Save, XCircle,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type {
  CatalogResponseDTO, JobKind, TrackerAutoImportPolicy, TrackerFeedItemDTO,
  TrackerFeedResponseDTO, TrackerReadiness,
} from '../types/api';
import { safeHttpUrl } from '../utils/safeUrl';

export interface TrackerSyncSectionProps {
  onCatalogUpdated: (next: CatalogResponseDTO) => void;
}

const READINESS_META: Record<TrackerReadiness, { label: string; cls: string }> = {
  native_ready: { label: '即插即用', cls: 'cms-badge-success' },
  needs_custom_node: { label: '需装节点', cls: 'cms-badge-info' },
  needs_adapter: { label: '需适配/Notebook', cls: 'cms-badge-neutral' },
  unknown: { label: '待核验', cls: 'cms-badge-neutral' },
};

const TIER_META: Record<'permissive' | 'non_commercial' | 'restricted', { label: string; cls: string }> = {
  permissive: { label: '无风险', cls: 'cms-badge-success' },
  non_commercial: { label: '非商用', cls: 'cms-badge-warning' },
  restricted: { label: '受限/需核查', cls: 'cms-badge-danger' },
};

const POLICY_OPTIONS: Array<{ value: TrackerAutoImportPolicy; title: string; hint: string }> = [
  { value: 'auto_safe_only', title: '仅无风险 + 即插即用自动入库', hint: '其余进待审候选池（推荐）' },
  { value: 'manual_review', title: '全部进待审候选池', hint: '仅拉取记录，由你手动一键导入' },
  { value: 'auto_all', title: '全部自动写入目录', hint: '不筛选合规与适配器，慎选' },
];

const formatUtcToBjt = (utcHour: number) => `北京时间 ${String((utcHour + 8) % 24).padStart(2, '0')}:00 (UTC ${String(utcHour).padStart(2, '0')}:00)`;
const formatDateTime = (iso: string | null) => {
  if (!iso) return '尚未同步';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { hour12: false });
};

function computeFeedCounts(items: TrackerFeedItemDTO[]) {
  return {
    total: items.length,
    new: items.filter((x) => x.status === 'new' && !x.in_catalog).length,
    imported: items.filter((x) => x.status === 'imported' || x.in_catalog).length,
    dismissed: items.filter((x) => x.status === 'dismissed').length,
  };
}

type StatusFilter = 'pending' | 'all' | 'imported' | 'dismissed';

export function TrackerSyncSection({ onCatalogUpdated }: TrackerSyncSectionProps) {
  const qc = useQueryClient();
  const formHeadingId = useId();
  const tableHeadingId = useId();
  const [feed, setFeed] = useState<TrackerFeedResponseDTO | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [busyItemId, setBusyItemId] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());
  const [batchProgress, setBatchProgress] = useState<{ mode: 'import' | 'dismiss'; done: number; total: number } | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [enabled, setEnabled] = useState(false);
  const [docId, setDocId] = useState('');
  const [syncHourUtc, setSyncHourUtc] = useState('1');
  const [policy, setPolicy] = useState<TrackerAutoImportPolicy>('auto_safe_only');

  const [statusFilter, setStatusFilter] = useState<StatusFilter>('pending');
  const [kindFilter, setKindFilter] = useState<'all' | JobKind>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const loadFeed = useCallback(async () => {
    setLoading(true);
    try {
      const data = await adminClient.getTrackerFeed(150);
      setFeed(data);
      setEnabled(data.config.enabled);
      setDocId(data.config.doc_id);
      setSyncHourUtc(String(data.config.sync_hour_utc));
      setPolicy(data.config.auto_import_policy);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '加载 Google Doc 追踪配置失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void loadFeed(); }, [loadFeed]);

  const handleSaveConfig = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (saving) return;
    setSaving(true); setStatusMsg(null); setErrorMsg(null);
    try {
      const next = await adminClient.updateTrackerConfig({
        enabled,
        doc_id: docId.trim(),
        sync_hour_utc: Math.max(0, Math.min(23, Number(syncHourUtc) || 0)),
        auto_import_policy: policy,
      });
      setDocId(next.doc_id);
      setFeed((prev) => (prev ? { ...prev, config: next } : prev));
      setStatusMsg(`同步策略已保存（${next.enabled ? `每日 ${formatUtcToBjt(next.sync_hour_utc)}` : '已暂停定时同步'}）。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '保存同步配置失败');
    } finally {
      setSaving(false);
    }
  };

  const handleTriggerSync = async (force = false) => {
    if (syncing) return;
    setSyncing(true); setStatusMsg(null); setErrorMsg(null);
    try {
      const res = await adminClient.triggerTrackerSync(force);
      onCatalogUpdated(res.catalog);
      await loadFeed();
      void qc.invalidateQueries({ queryKey: ['models', 'trackerFeed'] });
      setStatusMsg(
        res.unchanged
          ? `文档内容未变化（共 ${res.total_parsed} 条，无需重复入库）。`
          : `同步完成：解析 ${res.total_parsed} 条，新增 ${res.new_count} 条，自动入库 ${res.auto_imported_ids.length} 条。`,
      );
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '同步 Google Doc 失败');
      await loadFeed();
    } finally {
      setSyncing(false);
    }
  };

  const handleImportItem = async (item: TrackerFeedItemDTO) => {
    if (busyItemId) return;
    setBusyItemId(item.id); setStatusMsg(null); setErrorMsg(null);
    try {
      const res = await adminClient.importTrackerItem(item.id);
      if (res.catalog) onCatalogUpdated(res.catalog);
      setFeed((prev) => {
        if (!prev) return prev;
        const nextItems = prev.items.map((x) => (x.id === item.id ? res.item : x));
        return { ...prev, items: nextItems, counts: computeFeedCounts(nextItems) };
      });
      setSelectedIds((prev) => {
        if (!prev.has(item.id)) return prev;
        const next = new Set(prev);
        next.delete(item.id);
        return next;
      });
      void qc.invalidateQueries({ queryKey: ['models', 'trackerFeed'] });
      setStatusMsg(`已将 ${item.display_name} (${item.id}) 导入模型目录。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : `导入 ${item.id} 失败`);
    } finally {
      setBusyItemId(null);
    }
  };

  const handleDismissItem = async (item: TrackerFeedItemDTO, restore = false) => {
    if (busyItemId) return;
    setBusyItemId(item.id); setStatusMsg(null); setErrorMsg(null);
    try {
      const res = await adminClient.dismissTrackerItem(item.id, restore);
      setFeed((prev) => {
        if (!prev) return prev;
        const nextItems = prev.items.map((x) => (x.id === item.id ? res.item : x));
        return { ...prev, items: nextItems, counts: computeFeedCounts(nextItems) };
      });
      setSelectedIds((prev) => {
        if (!prev.has(item.id)) return prev;
        const next = new Set(prev);
        next.delete(item.id);
        return next;
      });
      void qc.invalidateQueries({ queryKey: ['models', 'trackerFeed'] });
      setStatusMsg(restore ? `已恢复 ${item.id} 至待审候选池。` : `已忽略 ${item.id}。`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '更新候选状态失败');
    } finally {
      setBusyItemId(null);
    }
  };

  const filteredItems = useMemo(() => {
    const all = feed?.items ?? [];
    const q = searchQuery.trim().toLowerCase();
    return all.filter((item) => {
      if (statusFilter === 'pending' && (item.status !== 'new' || item.in_catalog)) return false;
      if (statusFilter === 'imported' && item.status !== 'imported' && !item.in_catalog) return false;
      if (statusFilter === 'dismissed' && item.status !== 'dismissed') return false;
      if (kindFilter !== 'all' && item.kind !== kindFilter) return false;
      if (q) {
        const hay = `${item.id} ${item.display_name} ${item.hf_repo ?? ''} ${item.highlights} ${item.report_date}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [feed?.items, statusFilter, kindFilter, searchQuery]);

  const actionableFiltered = useMemo(
    () => filteredItems.filter((item) => item.status !== 'imported' && !item.in_catalog),
    [filteredItems],
  );
  const selectedActionable = useMemo(
    () => actionableFiltered.filter((item) => selectedIds.has(item.id)),
    [actionableFiltered, selectedIds],
  );
  const allFilteredSelected = actionableFiltered.length > 0 && selectedActionable.length === actionableFiltered.length;

  const toggleSelectItem = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const toggleSelectAllFiltered = () => {
    if (allFilteredSelected) {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        for (const it of actionableFiltered) next.delete(it.id);
        return next;
      });
    } else {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        for (const it of actionableFiltered) next.add(it.id);
        return next;
      });
    }
  };

  const handleBatchTriage = async (mode: 'import' | 'dismiss') => {
    if (batchProgress || busyItemId || selectedActionable.length === 0) return;
    const targets = [...selectedActionable];
    setBatchProgress({ mode, done: 0, total: targets.length });
    setStatusMsg(null);
    setErrorMsg(null);
    let okCount = 0;
    let failCount = 0;
    let latestCatalog: CatalogResponseDTO | null = null;
    const updatedMap = new Map<string, TrackerFeedItemDTO>();
    for (let i = 0; i < targets.length; i += 1) {
      const item = targets[i];
      try {
        const res = mode === 'import'
          ? await adminClient.importTrackerItem(item.id)
          : await adminClient.dismissTrackerItem(item.id, false);
        if (res.catalog) latestCatalog = res.catalog;
        updatedMap.set(item.id, res.item);
        okCount += 1;
      } catch {
        failCount += 1;
      }
      setBatchProgress({ mode, done: i + 1, total: targets.length });
    }
    if (latestCatalog) onCatalogUpdated(latestCatalog);
    if (updatedMap.size > 0) {
      setFeed((prev) => {
        if (!prev) return prev;
        const nextItems = prev.items.map((x) => updatedMap.get(x.id) ?? x);
        return { ...prev, items: nextItems, counts: computeFeedCounts(nextItems) };
      });
      setSelectedIds((prev) => {
        const next = new Set(prev);
        for (const id of updatedMap.keys()) next.delete(id);
        return next;
      });
      void qc.invalidateQueries({ queryKey: ['models', 'trackerFeed'] });
    }
    setBatchProgress(null);
    const verb = mode === 'import' ? '批量导入目录' : '批量忽略';
    if (failCount === 0) setStatusMsg(`已完成${verb}：成功处理 ${okCount} 款模型。`);
    else setErrorMsg(`${verb}完成：成功 ${okCount} 款，失败 ${failCount} 款，请重试失败条目。`);
  };

  const docUrl = safeHttpUrl(`https://docs.google.com/document/d/${encodeURIComponent(feed?.config.doc_id ?? docId)}/edit`);

  return (
    <section className="cms-card p-4 sm:p-6" data-testid="gdrive-tracker-sync-section">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <FileSpreadsheet size={18} strokeWidth={1.75} aria-hidden="true" />
          <h2 id={formHeadingId} className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
            Google Doc 每日追踪自动同步
          </h2>
          <span className={`cms-badge ${enabled ? 'cms-badge-success' : 'cms-badge-neutral'}`}>
            {enabled ? '定时已启用' : '已暂停'}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {docUrl && (
            <a
              href={docUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="cms-btn cms-btn-secondary cms-btn-sm"
            >
              <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>打开追踪文档</span>
            </a>
          )}
          <button
            type="button"
            className="cms-btn cms-btn-primary cms-btn-sm"
            disabled={syncing}
            onClick={() => void handleTriggerSync(true)}
            data-testid="tracker-sync-now-btn"
          >
            <RefreshCw size={14} strokeWidth={1.75} className={syncing ? 'animate-spin' : ''} aria-hidden="true" />
            <span>{syncing ? '拉取解析中…' : '立即同步'}</span>
          </button>
        </div>
      </div>

      <form
        aria-labelledby={formHeadingId}
        onSubmit={(e) => void handleSaveConfig(e)}
        className="cms-card-inset mb-4 flex flex-col gap-4 p-4"
      >
        <div className="grid grid-cols-1 items-end gap-3 sm:grid-cols-12">
          <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-6">
            <label htmlFor="tracker-doc-id" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
              Google Doc ID 或文档链接（需开启「知道链接的任何人可查看」）
            </label>
            <input
              id="tracker-doc-id"
              name="doc_id"
              type="text"
              className="cms-input font-mono-data w-full text-xs"
              required
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              value={docId}
              onChange={(e) => setDocId(e.target.value)}
              placeholder="粘贴 Doc ID 或 https://docs.google.com/document/d/.../edit"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-3">
            <label htmlFor="tracker-sync-hour" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
              每日拉取时间（UTC 小时）
            </label>
            <select
              id="tracker-sync-hour"
              name="sync_hour_utc"
              className="cms-input w-full text-xs"
              value={syncHourUtc}
              onChange={(e) => setSyncHourUtc(e.target.value)}
            >
              {Array.from({ length: 24 }, (_, h) => (
                <option key={h} value={String(h)}>{formatUtcToBjt(h)}</option>
              ))}
            </select>
          </div>
          <div className="flex items-center gap-2.5 sm:col-span-3 sm:pb-2">
            <input
              id="tracker-enabled-toggle"
              name="enabled"
              type="checkbox"
              {...({ switch: '' } as Record<string, string>)}
              checked={enabled}
              onChange={(e) => setEnabled(e.target.checked)}
              style={{ accentColor: 'var(--accent)', width: '1.1rem', height: '1.1rem', cursor: 'pointer' }}
            />
            <label htmlFor="tracker-enabled-toggle" className="cursor-pointer text-xs font-medium" style={{ color: 'var(--text-primary)' }}>
              开启每日自动同步
            </label>
          </div>
        </div>

        <fieldset className="m-0 rounded-lg p-3" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
          <legend className="px-1 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>同步后入库策略</legend>
          <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
            {POLICY_OPTIONS.map((opt) => (
              <label
                key={opt.value}
                className="flex cursor-pointer items-start gap-2 rounded-md p-2 text-xs"
                style={{
                  border: `1px solid ${policy === opt.value ? 'var(--accent)' : 'var(--border-subtle)'}`,
                  backgroundColor: policy === opt.value ? 'var(--accent-soft)' : 'transparent',
                }}
              >
                <input
                  type="radio"
                  name="auto_import_policy"
                  value={opt.value}
                  checked={policy === opt.value}
                  onChange={() => setPolicy(opt.value)}
                  className="mt-0.5 shrink-0"
                  style={{ accentColor: 'var(--accent)' }}
                />
                <span className="min-w-0">
                  <strong className="block font-semibold" style={{ color: 'var(--text-primary)' }}>{opt.title}</strong>
                  <span style={{ color: 'var(--text-secondary)' }}>{opt.hint}</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
          <div className="flex flex-wrap items-center gap-3 tabular-nums">
            <span>上次同步：{formatDateTime(feed?.config.last_synced_at ?? null)}</span>
            <span>总解析：{feed?.counts.total ?? 0}</span>
            <span>待审：{feed?.counts.new ?? 0}</span>
            <span>已入库：{feed?.counts.imported ?? 0}</span>
          </div>
          <button type="submit" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={saving}>
            <Save size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>{saving ? '保存中…' : '保存同步配置'}</span>
          </button>
        </div>
      </form>

      {statusMsg && (
        <div role="status" className="mb-3 flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>
          <Check size={15} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
          <span>{statusMsg}</span>
        </div>
      )}
      {(errorMsg || feed?.config.last_error) && (
        <div role="alert" className="mb-3 flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
          <AlertCircle size={15} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
          <span>{errorMsg ?? feed?.config.last_error}</span>
        </div>
      )}

      <search className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {([
            { id: 'pending', label: `待审候选 (${feed?.counts.new ?? 0})` },
            { id: 'imported', label: `已入目录 (${feed?.counts.imported ?? 0})` },
            { id: 'dismissed', label: `已忽略 (${feed?.counts.dismissed ?? 0})` },
            { id: 'all', label: `全部 (${feed?.counts.total ?? 0})` },
          ] as Array<{ id: StatusFilter; label: string }>).map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`cms-btn cms-btn-sm ${statusFilter === tab.id ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
              onClick={() => setStatusFilter(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor="tracker-kind-filter" className="sr-only">按类别筛选</label>
          <select
            id="tracker-kind-filter"
            name="kind_filter"
            className="cms-select text-xs"
            style={{ inlineSize: 'auto', minBlockSize: 34 }}
            value={kindFilter}
            onChange={(e) => setKindFilter(e.target.value as 'all' | JobKind)}
          >
            <option value="all">全部类别</option>
            <option value="image">Image</option>
            <option value="video">Video</option>
            <option value="audio">Audio</option>
            <option value="chat">Chat / LLM</option>
          </select>
          <label htmlFor="tracker-search" className="sr-only">搜索模型</label>
          <input
            id="tracker-search"
            name="tracker_q"
            type="search"
            className="cms-input text-xs"
            style={{ inlineSize: '210px', minBlockSize: 34 }}
            placeholder="搜索 ID / 仓库 / 亮点…"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>
      </search>

      <h3 id={tableHeadingId} className="sr-only">Google Doc 每日追踪候选模型列表</h3>
      {(selectedActionable.length > 0 || batchProgress) && (
        <div
          role="region"
          aria-label="批量分诊操作栏"
          data-testid="tracker-batch-bar"
          className="mb-3 flex flex-wrap items-center justify-between gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs"
          style={{ backgroundColor: 'var(--accent-soft-bg)', borderColor: 'var(--accent)' }}
        >
          <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
            {batchProgress
              ? `正在${batchProgress.mode === 'import' ? '批量导入' : '批量忽略'} (${batchProgress.done}/${batchProgress.total})…`
              : `已勾选 ${selectedActionable.length} 款候选模型`}
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={Boolean(batchProgress)}
              onClick={() => setSelectedIds(new Set())}
            >
              取消勾选
            </button>
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={Boolean(batchProgress)}
              data-testid="tracker-batch-dismiss-btn"
              onClick={() => void handleBatchTriage('dismiss')}
            >
              <XCircle size={13} aria-hidden="true" /><span>批量忽略 ({selectedActionable.length})</span>
            </button>
            <button
              type="button"
              className="cms-btn cms-btn-primary cms-btn-sm"
              disabled={Boolean(batchProgress)}
              data-testid="tracker-batch-import-btn"
              onClick={() => void handleBatchTriage('import')}
            >
              <Plus size={13} aria-hidden="true" /><span>批量导入目录 ({selectedActionable.length})</span>
            </button>
          </div>
        </div>
      )}
      {loading && !feed ? (
        <p className="m-0 py-6 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>正在加载追踪候选列表…</p>
      ) : filteredItems.length === 0 ? (
        <p className="m-0 py-6 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
          {(feed?.items.length ?? 0) === 0 ? '暂无追踪记录，点击右上角「立即同步」拉取最新日志。' : '当前筛选条件下暂无匹配条目。'}
        </p>
      ) : (
        <div tabIndex={0} role="region" aria-labelledby={tableHeadingId} className="table-wrapper" style={{ maxHeight: '520px' }}>
          <table className="cms-table tracker-table">
            <thead>
              <tr>
                <th scope="col" style={{ width: 38 }}>
                  <input
                    type="checkbox"
                    className="cms-checkbox"
                    aria-label="全选当前筛选待分诊模型"
                    disabled={actionableFiltered.length === 0 || Boolean(batchProgress)}
                    checked={allFilteredSelected}
                    onChange={toggleSelectAllFiltered}
                    data-testid="tracker-select-all"
                  />
                </th>
                <th scope="col">模型与仓库</th>
                <th scope="col">日期 / 类别</th>
                <th scope="col">合规与接入</th>
                <th scope="col">亮点与混部建议</th>
                <th scope="col">状态</th>
                <th scope="col">操作</th>
              </tr>
            </thead>
            <tbody>
              {filteredItems.map((item) => {
                const tierMeta = TIER_META[item.license_tier];
                const readyMeta = READINESS_META[item.readiness];
                const isBusy = busyItemId === item.id || Boolean(batchProgress);
                const isImported = item.status === 'imported' || item.in_catalog;
                const isChecked = selectedIds.has(item.id);
                return (
                  <tr key={item.id}>
                    <td>
                      <input
                        type="checkbox"
                        className="cms-checkbox"
                        aria-label={`选择 ${item.display_name}`}
                        disabled={isImported || Boolean(batchProgress)}
                        checked={!isImported && isChecked}
                        onChange={() => toggleSelectItem(item.id)}
                      />
                    </td>
                    <th scope="row">
                      <div className="min-w-0 space-y-0.5">
                        <div className="font-mono-data text-xs font-semibold break-all" style={{ color: 'var(--text-primary)' }}>{item.id}</div>
                        {(() => {
                          const safeRepoUrl = safeHttpUrl(item.repo_url);
                          return safeRepoUrl ? (
                            <a href={safeRepoUrl} target="_blank" rel="noopener noreferrer" className="text-xs underline" style={{ color: 'var(--accent)' }}>
                              {item.hf_repo ?? item.display_name}
                            </a>
                          ) : (
                            <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>{item.display_name}</span>
                          );
                        })()}
                      </div>
                    </th>
                    <td className="tabular-nums text-xs">
                      <div className="flex flex-col gap-1">
                        <span>{item.report_date}</span>
                        <span style={{ color: 'var(--text-secondary)' }}>{item.kind} · {item.precision} · {item.vram_gb}GB</span>
                      </div>
                    </td>
                    <td className="text-xs">
                      <div className="flex flex-wrap gap-1">
                        <span className={`cms-badge ${tierMeta.cls}`} title={item.license_warning ?? item.license_name}>{tierMeta.label}</span>
                        <span className={`cms-badge ${readyMeta.cls}`}>{readyMeta.label}</span>
                      </div>
                    </td>
                    <td className="text-xs" style={{ maxWidth: '340px', whiteSpace: 'normal' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>{item.highlights || '—'}</span>
                    </td>
                    <td>
                      <span className={`cms-badge ${isImported ? 'cms-badge-success' : item.status === 'dismissed' ? 'cms-badge-neutral' : 'cms-badge-info'}`}>
                        {isImported ? '已在目录' : item.status === 'dismissed' ? '已忽略' : '待审'}
                      </span>
                    </td>
                    <td>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {!isImported && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-primary cms-btn-sm"
                            disabled={isBusy}
                            onClick={() => void handleImportItem(item)}
                          >
                            <Plus size={13} strokeWidth={1.75} aria-hidden="true" />
                            <span>导入目录</span>
                          </button>
                        )}
                        {item.status === 'dismissed' ? (
                          <button
                            type="button"
                            className="cms-btn cms-btn-secondary cms-btn-sm"
                            disabled={isBusy}
                            onClick={() => void handleDismissItem(item, true)}
                          >
                            <RotateCcw size={13} strokeWidth={1.75} aria-hidden="true" />
                            <span>恢复</span>
                          </button>
                        ) : !isImported ? (
                          <button
                            type="button"
                            className="cms-btn cms-btn-secondary cms-btn-sm"
                            disabled={isBusy}
                            onClick={() => void handleDismissItem(item, false)}
                          >
                            <XCircle size={13} strokeWidth={1.75} aria-hidden="true" />
                            <span>忽略</span>
                          </button>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
