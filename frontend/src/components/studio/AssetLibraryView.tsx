import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type MouseEvent } from 'react';
import {
  AlertTriangle, ArrowUpRight, Check, CheckSquare, Download, Eye, EyeOff, Film,
  FolderOpen, HardDrive, Loader2, Pin, PinOff, RefreshCw, Save, ScanSearch,
  Search, ShieldAlert, ShieldCheck, Tag, Trash2, Upload, Volume2, X,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { useStudioEventStream } from '../../hooks/useStudioEventStream';
import { ConfirmDialog } from '../ConfirmDialog';
import { ModalSheet } from '../ui/ModalSheet';
import {
  ASSET_PRESET_CATEGORIES,
  type AssetKind,
  type AssetSource,
  type NsfwVisibility,
  type StudioAssetDTO,
  type StudioAssetQuotaDTO,
} from '../../types/api';
import {
  AssetNsfwScanDialog,
  AssetUploadDialog,
  buildCategoryOptions,
  categoryLabel,
  CUSTOM_CATEGORY_SENTINEL,
} from './AssetDialogs';

export interface AssetMutationDetail {
  deletedIds?: string[];
  addedAsset?: StudioAssetDTO;
  updatedAsset?: StudioAssetDTO;
}

export interface AssetLibraryViewProps {
  isViewer?: boolean;
  canManageNsfw?: boolean;
  canReadFleet?: boolean;
  onSendToWorkflow?: (asset: StudioAssetDTO) => void;
  onAssetsMutated?: (detail?: AssetMutationDetail) => void;
  refreshSignal?: number;
}

type KindFilter = 'all' | AssetKind;
type SourceFilter = 'all' | AssetSource;
const PAGE_SIZE = 48;
const KIND_FILTERS: ReadonlyArray<{ value: KindFilter; label: string }> = [
  { value: 'all', label: '全部' }, { value: 'image', label: '图片' }, { value: 'video', label: '视频' }, { value: 'audio', label: '音频' },
];
const SOURCE_FILTERS: ReadonlyArray<{ value: SourceFilter; label: string }> = [
  { value: 'all', label: '全部来源' },
  { value: 'runtime_output', label: '实例同步' },
  { value: 'workflow_output', label: '工作流产物' },
  { value: 'upload', label: '手动上传' },
  { value: 'playground_saved', label: '演练场保存' },
];
const NSFW_MODES: ReadonlyArray<{ value: NsfwVisibility; label: string }> = [
  { value: 'hide', label: '隐藏 NSFW' },
  { value: 'all', label: '包含 NSFW' },
  { value: 'only', label: '仅看 NSFW' },
];
const ASSET_SSE_EVENTS = [
  'asset.created',
  'asset.updated',
  'asset.deleted',
  'asset.batch_deleted',
  'runtime.output_synced',
  'workflow_run.completed',
  'workflow.run.completed',
] as const;
const formatBytes = (b: number) =>
  !Number.isFinite(b) || b < 0 ? '0 B' : b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB`
    : b < 1073741824 ? `${(b / 1048576).toFixed(1)} MB` : `${(b / 1073741824).toFixed(2)} GB`;
const kindLabel = (k: AssetKind) => (k === 'image' ? '图片' : k === 'video' ? '视频' : '音频');
const sourceLabel = (s: StudioAssetDTO['source']) => (
  s === 'upload' ? '手动上传' : s === 'workflow_output' ? '工作流产物' : s === 'runtime_output' ? '实例实时同步' : '演练场保存'
);

export function AssetLibraryView({
  isViewer = false,
  canManageNsfw = false,
  canReadFleet = true,
  onSendToWorkflow,
  onAssetsMutated,
  refreshSignal = 0,
}: AssetLibraryViewProps) {
  const selectAllRef = useRef<HTMLInputElement>(null);
  const lastIdxRef = useRef<number | null>(null);
  const fetchSeqRef = useRef(0);
  const fetchAbortRef = useRef<AbortController | null>(null);
  const sseRefreshTimerRef = useRef<number | null>(null);
  const hydratedPreviewIdRef = useRef<string | null>(null);

  const [kindFilter, setKindFilter] = useState<KindFilter>('all');
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  // Session-memory only: ALWAYS resets to 'hide' on page reload / logout
  const [nsfwMode, setNsfwMode] = useState<NsfwVisibility>('hide');
  const [blurNsfw, setBlurNsfw] = useState(true);
  const [revealedIds, setRevealedIds] = useState<Set<string>>(() => new Set());
  const [pinnedOnly, setPinnedOnly] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [appliedSearch, setAppliedSearch] = useState('');

  const [assets, setAssets] = useState<StudioAssetDTO[]>([]);
  const [totalCount, setTotalCount] = useState(0);
  const [quota, setQuota] = useState<StudioAssetQuotaDTO | null>(null);
  const [categories, setCategories] = useState<string[]>([...ASSET_PRESET_CATEGORIES]);
  const [categoryCounts, setCategoryCounts] = useState<Record<string, number>>({});

  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const [uploadDialogOpen, setUploadDialogOpen] = useState(false);
  const [scanDialogOpen, setScanDialogOpen] = useState(false);

  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());
  const [batchCategorySel, setBatchCategorySel] = useState<string>('character');
  const [batchCustomCat, setBatchCustomCat] = useState('');
  const [batchUpdating, setBatchUpdating] = useState(false);
  const [batchConfirmOpen, setBatchConfirmOpen] = useState(false);
  const [batchForcePinned, setBatchForcePinned] = useState(false);
  const [batchDeleting, setBatchDeleting] = useState(false);

  const [previewAsset, setPreviewAsset] = useState<StudioAssetDTO | null>(null);
  const [forceDeleteChecked, setForceDeleteChecked] = useState(false);
  const [editTitle, setEditTitle] = useState('');
  const [editCatSel, setEditCatSel] = useState('uncategorized');
  const [editCustomCat, setEditCustomCat] = useState('');
  const [editTagsText, setEditTagsText] = useState('');
  const [editNsfw, setEditNsfw] = useState(false);
  const [savingMeta, setSavingMeta] = useState(false);

  const effectiveNsfw: NsfwVisibility = canManageNsfw ? nsfwMode : 'hide';

  useEffect(() => {
    if (!canManageNsfw && nsfwMode !== 'hide') setNsfwMode('hide');
  }, [canManageNsfw, nsfwMode]);

  const fetchAssets = useCallback(async (appendOffset = 0) => {
    const isAppend = appendOffset > 0;
    const seq = ++fetchSeqRef.current;
    fetchAbortRef.current?.abort();
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    if (isAppend) setLoadingMore(true); else setLoading(true);
    setErrorMsg(null);
    try {
      const res = await adminClient.listAssets({
        kind: kindFilter === 'all' ? undefined : kindFilter,
        source: sourceFilter === 'all' ? undefined : sourceFilter,
        category: categoryFilter === 'all' ? undefined : categoryFilter,
        nsfw: effectiveNsfw,
        pinned: pinnedOnly ? true : undefined,
        q: appliedSearch || undefined,
        limit: PAGE_SIZE,
        offset: appendOffset,
        signal: controller.signal,
      });
      if (seq !== fetchSeqRef.current) return;
      setTotalCount(res.total);
      setQuota(res.quota);
      setCategories(buildCategoryOptions(res.categories ?? []));
      setCategoryCounts(res.category_counts ?? {});
      if (isAppend) {
        setAssets((prev) => {
          const seen = new Set(prev.map((x) => x.id));
          return [...prev, ...res.items.filter((x) => !seen.has(x.id))];
        });
      } else {
        setAssets(res.items);
        const valid = new Set(res.items.map((i) => i.id));
        setSelectedIds((p) => (p.size === 0 ? p : new Set([...p].filter((id) => valid.has(id)))));
        setPreviewAsset((p) => {
          if (!p) return null;
          const refreshed = res.items.find((i) => i.id === p.id);
          if (refreshed) return refreshed;
          if (p.is_nsfw && effectiveNsfw === 'hide') return null;
          if (res.total <= PAGE_SIZE) return null;
          return p;
        });
      }
    } catch (err) {
      if (seq !== fetchSeqRef.current) return;
      if ((err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError')) return;
      setErrorMsg(err instanceof AdminApiError ? err.message : '加载资产库失败，请稍后重试。');
    } finally {
      if (seq === fetchSeqRef.current) {
        if (isAppend) setLoadingMore(false); else setLoading(false);
      }
    }
  }, [kindFilter, sourceFilter, categoryFilter, effectiveNsfw, pinnedOnly, appliedSearch]);

  useEffect(() => {
    void fetchAssets(0);
    return () => { fetchAbortRef.current?.abort(); };
  }, [fetchAssets, refreshSignal]);

  useEffect(() => () => {
    if (sseRefreshTimerRef.current !== null) {
      window.clearTimeout(sseRefreshTimerRef.current);
      sseRefreshTimerRef.current = null;
    }
  }, []);

  useStudioEventStream(
    ASSET_SSE_EVENTS,
    (msg) => {
      if (
        msg.eventType.startsWith('asset.')
        || msg.eventType === 'runtime.output_synced'
        || msg.eventType === 'workflow_run.completed'
        || msg.eventType === 'workflow.run.completed'
      ) {
        if (sseRefreshTimerRef.current !== null) return;
        sseRefreshTimerRef.current = window.setTimeout(() => {
          sseRefreshTimerRef.current = null;
          void fetchAssets(0);
        }, 350);
      }
    },
    canReadFleet,
  );
  useEffect(() => {
    const trimmed = searchQuery.trim();
    if (trimmed === appliedSearch) return;
    const t = window.setTimeout(() => setAppliedSearch(trimmed), 260);
    return () => window.clearTimeout(t);
  }, [searchQuery, appliedSearch]);

  // Hydrate preview editor form only when opening a different asset (never clobber active edits on refresh)
  useEffect(() => {
    if (!previewAsset) {
      hydratedPreviewIdRef.current = null;
      return;
    }
    if (hydratedPreviewIdRef.current === previewAsset.id) return;
    hydratedPreviewIdRef.current = previewAsset.id;
    setEditTitle(previewAsset.title || '');
    const cat = previewAsset.category || 'uncategorized';
    setEditCatSel(categories.includes(cat) ? cat : CUSTOM_CATEGORY_SENTINEL);
    setEditCustomCat(categories.includes(cat) ? '' : cat);
    setEditTagsText((previewAsset.tags ?? []).join(', '));
    setEditNsfw(Boolean(previewAsset.is_nsfw));
  }, [previewAsset, categories]);

  const selectedAssets = useMemo(() => assets.filter((i) => selectedIds.has(i.id)), [assets, selectedIds]);
  const selectedCount = selectedAssets.length;
  const allSelected = assets.length > 0 && selectedCount === assets.length;
  const selectedPinnedCount = useMemo(() => selectedAssets.filter((i) => i.pinned).length, [selectedAssets]);
  const selectedBytes = useMemo(() => selectedAssets.reduce((s, i) => s + i.size_bytes, 0), [selectedAssets]);
  const totalInVisibleScope = useMemo(
    () => Object.values(categoryCounts).reduce((sum, n) => sum + n, 0),
    [categoryCounts],
  );

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = selectedCount > 0 && selectedCount < assets.length;
    }
  }, [selectedCount, assets.length]);

  const toggleSelection = (index: number, shift: boolean) => {
    const target = assets[index];
    if (!target || isViewer) return;
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (shift && lastIdxRef.current !== null) {
        const [s, e] = [Math.min(lastIdxRef.current, index), Math.max(lastIdxRef.current, index)];
        const add = !prev.has(target.id);
        for (let i = s; i <= e; i += 1) {
          const it = assets[i];
          if (it) { if (add) next.add(it.id); else next.delete(it.id); }
        }
      } else if (next.has(target.id)) next.delete(target.id);
      else next.add(target.id);
      return next;
    });
    lastIdxRef.current = index;
  };
  const clearSelection = () => { setSelectedIds(new Set()); setSelectionMode(false); lastIdxRef.current = null; };

  const handleTogglePin = async (asset: StudioAssetDTO) => {
    if (isViewer || busyId || batchDeleting || batchUpdating) return;
    setBusyId(asset.id); setErrorMsg(null); setStatusNotice(null);
    try {
      const updated = await adminClient.patchAsset(asset.id, { pinned: !asset.pinned });
      setAssets((p) => p.map((i) => (i.id === updated.id ? updated : i)));
      setPreviewAsset((p) => (p?.id === updated.id ? updated : p));
      await fetchAssets(0); onAssetsMutated?.({ updatedAsset: updated });
    } catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '更新置顶状态失败'); } finally { setBusyId(null); }
  };

  const handleQuickToggleNsfw = async (asset: StudioAssetDTO) => {
    if (!canManageNsfw || busyId || batchDeleting || batchUpdating) return;
    const nextNsfw = !asset.is_nsfw;
    setBusyId(asset.id); setErrorMsg(null); setStatusNotice(null);
    try {
      const updated = await adminClient.patchAsset(asset.id, { is_nsfw: nextNsfw });
      await fetchAssets(0);
      onAssetsMutated?.({ updatedAsset: updated });
      setStatusNotice(
        nextNsfw
          ? `已将「${updated.title || updated.filename}」标记为 NSFW 并自动隐藏`
          : `已取消「${updated.title || updated.filename}」的 NSFW 标记（后续扫描将自动跳过）`,
      );
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '更新 NSFW 标记失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleSaveMeta = async (e: FormEvent) => {
    e.preventDefault();
    if (!previewAsset || isViewer || savingMeta) return;
    const resolvedCategory = editCatSel === CUSTOM_CATEGORY_SENTINEL
      ? editCustomCat.trim() || 'uncategorized'
      : editCatSel;
    if (editCatSel === CUSTOM_CATEGORY_SENTINEL && !editCustomCat.trim()) {
      setErrorMsg('请输入自定义分类名称。');
      return;
    }
    setSavingMeta(true); setErrorMsg(null); setStatusNotice(null);
    try {
      const tags = editTagsText.split(',').map((t) => t.trim()).filter(Boolean);
      const payload: { title: string; category: string; tags: string[]; is_nsfw?: boolean } = {
        title: editTitle.trim(),
        category: resolvedCategory,
        tags,
      };
      if (canManageNsfw && editNsfw !== previewAsset.is_nsfw) {
        payload.is_nsfw = editNsfw;
      }
      const updated = await adminClient.patchAsset(previewAsset.id, payload);
      if (updated.is_nsfw && effectiveNsfw === 'hide') {
        hydratedPreviewIdRef.current = null;
        setPreviewAsset(null);
      } else {
        hydratedPreviewIdRef.current = null;
        setPreviewAsset(updated);
      }
      await fetchAssets(0);
      onAssetsMutated?.({ updatedAsset: updated });
      setStatusNotice(`已更新资产「${updated.title || updated.filename}」的属性（分类：${categoryLabel(updated.category)}）`);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '保存资产属性失败');
    } finally {
      setSavingMeta(false);
    }
  };

  const handleBatchUpdate = async (opts: { category?: string; is_nsfw?: boolean }) => {
    if (isViewer || batchUpdating || selectedAssets.length === 0) return;
    setBatchUpdating(true); setErrorMsg(null); setStatusNotice(null);
    try {
      const res = await adminClient.batchUpdateAssets(selectedAssets.map((i) => i.id), opts);
      setQuota(res.quota);
      await fetchAssets(0);
      const count = res.updated_ids.length;
      const skipCount = res.skipped.length;
      if (count > 0) {
        const desc = opts.category
          ? `已将 ${count} 项资产归类为「${categoryLabel(opts.category)}」`
          : opts.is_nsfw
            ? `已将 ${count} 项资产批量标记为 NSFW`
            : `已将 ${count} 项资产批量取消 NSFW 标记`;
        setStatusNotice(skipCount > 0 ? `${desc}（跳过 ${skipCount} 项无权限条目）` : desc);
        if (skipCount === 0) clearSelection();
      } else if (skipCount > 0) {
        setErrorMsg(`未能更新任何资产：${skipCount} 项因权限限制被跳过。`);
      }
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '批量更新资产失败');
    } finally {
      setBatchUpdating(false);
    }
  };

  const handleBatchApplyCategory = () => {
    const resolved = batchCategorySel === CUSTOM_CATEGORY_SENTINEL
      ? batchCustomCat.trim()
      : batchCategorySel;
    if (!resolved) {
      setErrorMsg('请输入自定义分类名称后再应用批量归类。');
      return;
    }
    void handleBatchUpdate({ category: resolved });
  };

  const handleDelete = async (asset: StudioAssetDTO, force = false) => {
    if (isViewer || busyId || batchDeleting || (asset.pinned && !force)) return;
    setBusyId(asset.id); setErrorMsg(null); setStatusNotice(null);
    try {
      await adminClient.deleteAsset(asset.id, { force });
      if (previewAsset?.id === asset.id) setPreviewAsset(null);
      setSelectedIds((p) => { if (!p.has(asset.id)) return p; const n = new Set(p); n.delete(asset.id); return n; });
      await fetchAssets(0);
      setStatusNotice(`已删除资产「${asset.title || asset.filename}」并同步更新对比舞台`);
      onAssetsMutated?.({ deletedIds: [asset.id] });
    } catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '删除资产失败'); } finally { setBusyId(null); }
  };

  const handleBatchDelete = async () => {
    if (isViewer || batchDeleting || selectedAssets.length === 0 || (selectedPinnedCount === selectedAssets.length && !batchForcePinned)) return;
    setBatchDeleting(true); setErrorMsg(null); setStatusNotice(null);
    try {
      const res = await adminClient.batchDeleteAssets(selectedAssets.map((i) => i.id), { force: batchForcePinned });
      const delSet = new Set(res.deleted_ids);
      if (previewAsset && delSet.has(previewAsset.id)) setPreviewAsset(null);
      setSelectedIds((p) => { const n = new Set(p); res.deleted_ids.forEach((id) => n.delete(id)); return n; });
      setQuota(res.quota); setBatchConfirmOpen(false); setBatchForcePinned(false);
      if (res.skipped.length === 0) setSelectionMode(false);
      await fetchAssets(0);
      if (res.deleted_ids.length > 0 && res.skipped.length > 0) setStatusNotice(`已批量删除 ${res.deleted_ids.length} 项资产，跳过 ${res.skipped.length} 项（已置顶保护或无权限）`);
      else if (res.deleted_ids.length > 0) setStatusNotice(`已批量删除 ${res.deleted_ids.length} 项资产并同步更新对比舞台`);
      else if (res.skipped.length > 0) setErrorMsg(`未删除任何资产：${res.skipped.length} 项因置顶保护或权限限制被跳过。`);
      if (res.deleted_ids.length > 0) onAssetsMutated?.({ deletedIds: res.deleted_ids });
    } catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '批量删除资产失败'); } finally { setBatchDeleting(false); }
  };

  const usedBytes = quota?.used_bytes ?? 0;
  const quotaBytes = Math.max(1, quota?.quota_bytes ?? 1);
  const usagePct = Math.min(100, Math.round((usedBytes / quotaBytes) * 100));
  const nsfwCount = canManageNsfw ? (quota?.nsfw_count ?? 0) : 0;

  return (
    <div className="space-y-4">
      {/* Quota & Summary Card */}
      <section aria-labelledby="asset-quota-heading" className="cms-card min-w-0 p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <HardDrive size={16} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <h2 id="asset-quota-heading" className="m-0 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
              持久素材与产物资产库
            </h2>
            <span className="cms-badge cms-badge-neutral font-mono-data tabular-nums">
              {quota?.asset_count ?? assets.length} 项
            </span>
            <span className="cms-badge cms-badge-info font-mono-data tabular-nums">
              已置顶 {quota?.pinned_count ?? 0}
            </span>
            {canManageNsfw && nsfwCount > 0 && (
              <span
                className={`cms-badge font-mono-data tabular-nums ${nsfwMode === 'hide' ? 'cms-badge-warning' : 'cms-badge-danger'}`}
                data-testid="asset-nsfw-count-badge"
              >
                <ShieldAlert size={11} strokeWidth={2} aria-hidden="true" />
                <span>{nsfwMode === 'hide' ? `已隐藏 NSFW ${nsfwCount}` : `NSFW ${nsfwCount}`}</span>
              </span>
            )}
          </div>
          <div className="font-mono-data text-xs font-medium tabular-nums" style={{ color: 'var(--text-secondary)' }}>
            {formatBytes(usedBytes)} / {formatBytes(quota?.quota_bytes ?? 0)} ({usagePct}%)
          </div>
        </div>
        <progress
          className={`cms-progress mt-3 ${usagePct >= 90 ? 'cms-progress-danger' : usagePct >= 75 ? 'cms-progress-warning' : ''}`}
          value={usedBytes}
          max={quotaBytes}
          aria-label="资产库配额使用率"
        />
      </section>

      {/* Category Strip + Filters + Admin NSFW Bar */}
      <search className="cms-card min-w-0 space-y-3 p-3.5 sm:p-4">
        {/* Category Pill Bar */}
        <div
          role="group"
          aria-label="按资产分类筛选"
          data-testid="asset-category-bar"
          className="flex max-w-full flex-nowrap items-center gap-1.5 overflow-x-auto pb-1"
          style={{ borderBlockEnd: '1px solid var(--border-subtle)' }}
        >
          <button
            type="button"
            className={`cms-btn cms-btn-sm shrink-0 ${categoryFilter === 'all' ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
            aria-pressed={categoryFilter === 'all'}
            data-testid="asset-cat-pill-all"
            onClick={() => setCategoryFilter('all')}
          >
            <span>全部分类</span>
            <span className="font-mono-data text-[11px] opacity-80">{totalInVisibleScope}</span>
          </button>
          {categories.map((cat) => {
            const cnt = categoryCounts[cat] ?? 0;
            const active = categoryFilter === cat;
            return (
              <button
                key={cat}
                type="button"
                className={`cms-btn cms-btn-sm shrink-0 ${active ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
                aria-pressed={active}
                data-testid={`asset-cat-pill-${cat}`}
                onClick={() => setCategoryFilter(cat)}
              >
                <span>{categoryLabel(cat)}</span>
                <span className="font-mono-data text-[11px] opacity-80">{cnt}</span>
              </button>
            );
          })}
        </div>

        {/* Kind, Source, Search & Actions */}
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <div role="group" aria-label="按素材类型筛选" className="cms-segmented">
              {KIND_FILTERS.map((f) => (
                <button key={f.value} type="button" className="cms-segmented-btn" aria-pressed={kindFilter === f.value} onClick={() => setKindFilter(f.value)}>
                  {f.label}
                </button>
              ))}
            </div>
            <label htmlFor="asset-source-filter" className="visually-hidden">按来源筛选</label>
            <select
              id="asset-source-filter"
              data-testid="asset-source-filter"
              className="cms-select text-xs"
              style={{ inlineSize: 'auto', minBlockSize: 36 }}
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value as SourceFilter)}
            >
              {SOURCE_FILTERS.map((s) => <option key={s.value} value={s.value}>{s.label}</option>)}
            </select>
            <button type="button" className={`cms-btn cms-btn-sm ${pinnedOnly ? 'cms-btn-primary' : 'cms-btn-secondary'}`} aria-pressed={pinnedOnly} onClick={() => setPinnedOnly((p) => !p)}>
              <Pin size={13} strokeWidth={1.75} aria-hidden="true" /><span>仅看置顶</span>
            </button>
            {!isViewer && assets.length > 0 && (
              <button
                type="button"
                className={`cms-btn cms-btn-sm ${selectionMode || selectedCount > 0 ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
                aria-pressed={selectionMode || selectedCount > 0}
                data-testid="asset-batch-mode-btn"
                onClick={() => (selectionMode || selectedCount > 0 ? clearSelection() : setSelectionMode(true))}
              >
                <CheckSquare size={13} strokeWidth={1.75} aria-hidden="true" />
                <span>{selectionMode || selectedCount > 0 ? '退出多选' : '批量管理'}</span>
              </button>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-0 flex-1 sm:w-56 sm:flex-initial">
              <label htmlFor="asset-search-input" className="visually-hidden">搜索资产标题、分类或标签</label>
              <Search size={15} strokeWidth={1.75} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
              <input
                id="asset-search-input"
                type="search"
                className="cms-input text-sm"
                style={{ paddingInlineStart: '2.15rem', minBlockSize: 40 }}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                placeholder="搜索标题、分类或标签…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <button type="button" className="cms-btn cms-btn-secondary" onClick={() => void fetchAssets(0)} disabled={loading} aria-label="刷新资产列表">
              <RefreshCw size={15} strokeWidth={1.75} className={loading ? 'animate-spin' : undefined} aria-hidden="true" />
              <span className="hidden sm:inline">刷新</span>
            </button>
            {!isViewer && (
              <button
                type="button"
                className="cms-btn cms-btn-primary"
                data-testid="asset-open-upload-btn"
                onClick={() => setUploadDialogOpen(true)}
              >
                <Upload size={15} strokeWidth={1.8} aria-hidden="true" />
                <span>上传素材</span>
              </button>
            )}
          </div>
        </div>

        {/* Admin-Only NSFW Governance Strip */}
        {canManageNsfw && (
          <div
            className="cms-card-inset flex flex-wrap items-center justify-between gap-2.5 px-3 py-2"
            data-testid="asset-nsfw-bar"
          >
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                <ShieldAlert size={14} strokeWidth={1.8} style={{ color: nsfwMode === 'hide' ? 'var(--icon-muted)' : 'var(--danger-text)' }} aria-hidden="true" />
                <span>NSFW 视图（仅管理员）</span>
              </span>
              <div role="group" aria-label="管理员 NSFW 可见性切换" className="cms-segmented" data-testid="asset-nsfw-mode-group">
                {NSFW_MODES.map((m) => (
                  <button
                    key={m.value}
                    type="button"
                    className="cms-segmented-btn"
                    aria-pressed={nsfwMode === m.value}
                    data-testid={`asset-nsfw-mode-${m.value}`}
                    onClick={() => { setNsfwMode(m.value); setRevealedIds(new Set()); }}
                  >
                    {m.label}
                    {m.value === 'only' && nsfwCount > 0 ? ` (${nsfwCount})` : ''}
                  </button>
                ))}
              </div>
              {nsfwMode !== 'hide' && (
                <button
                  type="button"
                  className={`cms-btn cms-btn-sm ${blurNsfw ? 'cms-btn-secondary' : 'cms-btn-danger-outline'}`}
                  aria-pressed={blurNsfw}
                  data-testid="asset-nsfw-blur-toggle"
                  onClick={() => { setBlurNsfw((prev) => !prev); setRevealedIds(new Set()); }}
                >
                  {blurNsfw ? <EyeOff size={13} strokeWidth={1.8} aria-hidden="true" /> : <Eye size={13} strokeWidth={1.8} aria-hidden="true" />}
                  <span>{blurNsfw ? '防窥模糊：开' : '防窥模糊：关'}</span>
                </button>
              )}
            </div>
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              data-testid="asset-nsfw-scan-btn"
              onClick={() => setScanDialogOpen(true)}
            >
              <ScanSearch size={13} strokeWidth={1.8} aria-hidden="true" />
              <span>扫描存量 NSFW</span>
            </button>
          </div>
        )}
      </search>

      {/* Batch Action Bar (Categorize + Admin NSFW + Delete) */}
      {!isViewer && (selectionMode || selectedCount > 0) && assets.length > 0 && (
        <div
          role="region"
          aria-label="批量资产操作栏"
          data-testid="asset-batch-bar"
          className="cms-card flex flex-wrap items-center justify-between gap-3 px-4 py-2.5"
          style={{ borderColor: 'var(--accent)', backgroundColor: 'var(--accent-soft-bg)' }}
        >
          <div className="flex flex-wrap items-center gap-3">
            <label className="cms-checkbox-target text-xs font-medium select-none sm:text-sm" style={{ color: 'var(--text-primary)', paddingInline: '0.25rem' }}>
              <input
                ref={selectAllRef}
                type="checkbox"
                className="cms-checkbox"
                checked={allSelected}
                onChange={() => { setSelectedIds(allSelected ? new Set() : new Set(assets.map((i) => i.id))); lastIdxRef.current = null; }}
              />
              <span>全选当前页 ({assets.length})</span>
            </label>
            <span className="cms-badge cms-badge-info font-mono-data tabular-nums">已选 {selectedCount} 项 · {formatBytes(selectedBytes)}</span>
            {selectedPinnedCount > 0 && <span className="cms-badge cms-badge-warning font-mono-data tabular-nums">含 {selectedPinnedCount} 项已置顶</span>}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Batch Category Assignment */}
            <div className="flex flex-wrap items-center gap-1.5">
              <label htmlFor="asset-batch-category-select" className="visually-hidden">批量目标分类</label>
              <select
                id="asset-batch-category-select"
                className="cms-select text-xs"
                style={{ inlineSize: 'auto', minBlockSize: 34 }}
                value={batchCategorySel}
                disabled={batchUpdating || batchDeleting}
                onChange={(e) => setBatchCategorySel(e.target.value)}
                data-testid="asset-batch-category-select"
              >
                {categories.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
                <option value={CUSTOM_CATEGORY_SENTINEL}>+ 自定义分类…</option>
              </select>
              {batchCategorySel === CUSTOM_CATEGORY_SENTINEL && (
                <input
                  type="text"
                  maxLength={32}
                  className="cms-input text-xs"
                  style={{ inlineSize: '9rem', minBlockSize: 34 }}
                  placeholder="输入分类名"
                  value={batchCustomCat}
                  disabled={batchUpdating}
                  onChange={(e) => setBatchCustomCat(e.target.value)}
                  aria-label="批量自定义分类名称"
                />
              )}
              <button
                type="button"
                className="cms-btn cms-btn-primary cms-btn-sm"
                disabled={selectedCount === 0 || batchUpdating || batchDeleting}
                onClick={handleBatchApplyCategory}
                data-testid="asset-batch-category-apply"
              >
                <Tag size={13} strokeWidth={1.75} aria-hidden="true" />
                <span>归类</span>
              </button>
            </div>

            {/* Admin-only Batch NSFW Controls */}
            {canManageNsfw && (
              <>
                <button
                  type="button"
                  className="cms-btn cms-btn-danger-outline cms-btn-sm"
                  disabled={selectedCount === 0 || batchUpdating || batchDeleting}
                  onClick={() => void handleBatchUpdate({ is_nsfw: true })}
                  data-testid="asset-batch-mark-nsfw"
                >
                  <ShieldAlert size={13} strokeWidth={1.75} aria-hidden="true" />
                  <span>标为 NSFW</span>
                </button>
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm"
                  disabled={selectedCount === 0 || batchUpdating || batchDeleting}
                  onClick={() => void handleBatchUpdate({ is_nsfw: false })}
                  data-testid="asset-batch-unmark-nsfw"
                >
                  <ShieldCheck size={13} strokeWidth={1.75} aria-hidden="true" />
                  <span>取消 NSFW</span>
                </button>
              </>
            )}

            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={batchDeleting || batchUpdating} onClick={clearSelection}>
              清空
            </button>
            <button type="button" className="cms-btn cms-btn-danger cms-btn-sm" disabled={selectedCount === 0 || batchDeleting || batchUpdating} onClick={() => { setBatchForcePinned(false); setBatchConfirmOpen(true); }}>
              {batchDeleting ? <Loader2 size={14} strokeWidth={2} className="animate-spin" aria-hidden="true" /> : <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" />}
              <span>删除 ({selectedCount})</span>
            </button>
          </div>
        </div>
      )}

      {statusNotice && (
        <div role="status" aria-live="polite" className="flex items-center justify-between gap-2 rounded-lg px-3.5 py-2 text-xs font-medium" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>
          <span className="flex items-center gap-2"><Check size={14} strokeWidth={2} aria-hidden="true" /><span>{statusNotice}</span></span>
          <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="关闭提示" onClick={() => setStatusNotice(null)}><X size={13} strokeWidth={1.75} aria-hidden="true" /></button>
        </div>
      )}
      {errorMsg && (
        <div role="alert" className="flex items-start gap-2.5 rounded-lg px-3.5 py-2.5 text-sm" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
          <AlertTriangle size={16} strokeWidth={1.75} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span className="min-w-0 break-words">{errorMsg}</span>
        </div>
      )}

      {/* Asset Grid */}
      {loading && assets.length === 0 ? (
        <div className="cms-card flex min-h-[220px] items-center justify-center gap-2 p-8 text-sm" style={{ color: 'var(--text-secondary)' }}>
          <Loader2 size={18} strokeWidth={1.75} className="animate-spin" aria-hidden="true" />
          <span>正在加载资产库…</span>
        </div>
      ) : assets.length === 0 ? (
        <div className="cms-card flex min-h-[220px] flex-col items-center justify-center gap-2.5 p-8 text-center" style={{ color: 'var(--text-secondary)' }}>
          <FolderOpen size={26} strokeWidth={1.6} aria-hidden="true" />
          <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>暂无匹配的素材或产物</p>
          <p className="m-0 max-w-md text-xs leading-relaxed">
            {categoryFilter !== 'all'
              ? `分类「${categoryLabel(categoryFilter)}」下暂无匹配资产，可切换分类或上传新素材。`
              : '可点击右上角「上传素材」导入参考图片、音频或视频，或在「工作流工坊」中运行流水线自动归档产物。'}
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4" data-testid="asset-grid">
          {assets.map((asset, idx) => {
            const busy = busyId === asset.id || batchDeleting || batchUpdating;
            const isSel = selectedIds.has(asset.id);
            const masked = Boolean(asset.is_nsfw && blurNsfw && !revealedIds.has(asset.id));
            const onCard = (e: MouseEvent<HTMLButtonElement>) => {
              if (!isViewer && (selectionMode || e.shiftKey)) {
                e.preventDefault();
                toggleSelection(idx, e.shiftKey);
                return;
              }
              setForceDeleteChecked(false);
              setPreviewAsset(asset);
            };
            return (
              <article
                key={asset.id}
                data-testid={`asset-card-${asset.id}`}
                className="cms-card relative flex min-w-0 flex-col overflow-hidden transition-shadow"
                style={isSel ? { borderColor: 'var(--accent)', boxShadow: '0 0 0 2px var(--accent-soft-bg)' } : undefined}
              >
                {!isViewer && (
                  <label className="cms-checkbox-target absolute top-0 right-0 z-10" onClick={(e) => e.stopPropagation()}>
                    <span className="inline-flex items-center justify-center rounded-md p-1 shadow-sm" style={{ backgroundColor: isSel ? 'rgba(20, 23, 31, 0.82)' : 'rgba(20, 23, 31, 0.56)' }}>
                      <input
                        type="checkbox"
                        className="cms-checkbox"
                        checked={isSel}
                        disabled={batchDeleting || batchUpdating}
                        aria-label={`选择资产 ${asset.title || asset.filename}`}
                        onClick={(e) => { if (e.shiftKey) { e.preventDefault(); toggleSelection(idx, true); } }}
                        onChange={() => toggleSelection(idx, false)}
                      />
                    </span>
                  </label>
                )}

                <button
                  type="button"
                  className="group relative block w-full cursor-pointer overflow-hidden border-0 bg-transparent p-0 text-left"
                  onClick={onCard}
                  aria-label={selectionMode ? `${isSel ? '取消选择' : '选择'}资产 ${asset.title}` : `预览资产 ${asset.title}`}
                >
                  {asset.kind === 'image' ? (
                    <img
                      src={asset.content_url}
                      alt={asset.title}
                      loading="lazy"
                      className={`h-36 w-full object-cover transition-transform duration-200 ${masked ? 'scale-110 blur-xl' : 'group-hover:scale-[1.02]'}`}
                      style={{ backgroundColor: 'var(--bg-subtle)' }}
                    />
                  ) : asset.kind === 'video' ? (
                    <div className="relative flex h-36 w-full items-center justify-center overflow-hidden" style={{ backgroundColor: 'var(--bg-terminal)' }}>
                      <video
                        src={asset.content_url}
                        muted
                        playsInline
                        preload="metadata"
                        className={`h-full w-full object-cover ${masked ? 'scale-110 blur-xl' : ''}`}
                      />
                      <span className="absolute right-2 bottom-2 rounded px-1.5 py-0.5 text-[11px] font-medium" style={{ backgroundColor: 'rgba(20, 23, 31, 0.84)', color: '#f6f5f0' }}>
                        <Film size={11} strokeWidth={1.75} className="mr-1 inline" aria-hidden="true" />
                        {asset.duration_sec != null ? `${asset.duration_sec.toFixed(1)}s` : '视频'}
                      </span>
                    </div>
                  ) : (
                    <div className="flex h-36 w-full flex-col items-center justify-center gap-2 p-3" style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}>
                      <Volume2 size={28} strokeWidth={1.6} aria-hidden="true" />
                      <span className="font-mono-data text-xs">{asset.duration_sec != null ? `${asset.duration_sec.toFixed(1)}s` : '音频素材'}</span>
                    </div>
                  )}

                  {masked && (
                    <span
                      className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-1 text-xs font-semibold"
                      style={{ backgroundColor: 'rgba(17, 17, 16, 0.42)', color: '#ffffff' }}
                    >
                      <EyeOff size={18} strokeWidth={1.8} aria-hidden="true" />
                      <span>NSFW 已防窥遮罩</span>
                    </span>
                  )}

                  <div className="pointer-events-none absolute top-2 left-2 flex flex-wrap items-center gap-1">
                    {asset.is_nsfw && (
                      <span className="cms-badge cms-badge-danger font-mono-data" data-testid={`asset-nsfw-badge-${asset.id}`}>
                        <ShieldAlert size={10} strokeWidth={2} aria-hidden="true" />
                        <span>NSFW</span>
                      </span>
                    )}
                    {asset.pinned && (
                      <span className="cms-badge cms-badge-info">
                        <Pin size={10} strokeWidth={2} aria-hidden="true" />
                        <span>已置顶</span>
                      </span>
                    )}
                  </div>
                </button>

                <div className="flex flex-1 flex-col justify-between gap-2.5 p-3">
                  <div className="min-w-0 space-y-1">
                    <h3 className="m-0 truncate text-xs font-semibold sm:text-sm" style={{ color: 'var(--text-primary)' }}>
                      {asset.title || asset.filename}
                    </h3>
                    <div className="flex flex-wrap items-center gap-1 text-[11px]">
                      <span className="cms-badge cms-badge-info">{categoryLabel(asset.category)}</span>
                      <span className="cms-badge cms-badge-neutral">{kindLabel(asset.kind)}</span>
                      <span className="font-mono-data tabular-nums" style={{ color: 'var(--text-muted)' }}>
                        {formatBytes(asset.size_bytes)}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-nowrap items-center gap-1">
                    {onSendToWorkflow && (
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm min-w-0 flex-1 px-2" onClick={() => onSendToWorkflow(asset)}>
                        <ArrowUpRight size={13} strokeWidth={1.75} className="shrink-0" aria-hidden="true" /><span className="truncate">工作流</span>
                      </button>
                    )}
                    {asset.is_nsfw && blurNsfw && (
                      <button
                        type="button"
                        className="cms-btn cms-btn-ghost cms-btn-sm shrink-0"
                        style={{ paddingInline: '0.4rem' }}
                        aria-label={masked ? `临时清晰显示 ${asset.title}` : `恢复防窥遮罩 ${asset.title}`}
                        title={masked ? '临时清晰显示' : '恢复防窥遮罩'}
                        onClick={() => setRevealedIds((prev) => {
                          const next = new Set(prev);
                          if (next.has(asset.id)) next.delete(asset.id); else next.add(asset.id);
                          return next;
                        })}
                      >
                        {masked ? <Eye size={14} strokeWidth={1.75} aria-hidden="true" /> : <EyeOff size={14} strokeWidth={1.75} aria-hidden="true" />}
                      </button>
                    )}
                    {canManageNsfw && (
                      <button
                        type="button"
                        className="cms-btn cms-btn-ghost cms-btn-sm shrink-0"
                        style={{ paddingInline: '0.4rem' }}
                        disabled={busy}
                        data-testid={`toggle-nsfw-${asset.id}`}
                        aria-label={asset.is_nsfw ? `取消 NSFW 标记 ${asset.title}` : `标记为 NSFW ${asset.title}`}
                        title={asset.is_nsfw ? '取消 NSFW 标记' : '标记为 NSFW（默认隐藏）'}
                        onClick={() => void handleQuickToggleNsfw(asset)}
                      >
                        {asset.is_nsfw
                          ? <ShieldCheck size={14} strokeWidth={1.75} style={{ color: 'var(--success-text)' }} aria-hidden="true" />
                          : <ShieldAlert size={14} strokeWidth={1.75} style={{ color: 'var(--text-muted)' }} aria-hidden="true" />}
                      </button>
                    )}
                    <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm shrink-0" style={{ paddingInline: '0.4rem' }} disabled={isViewer || busy} aria-label={asset.pinned ? `取消置顶 ${asset.title}` : `置顶 ${asset.title}`} onClick={() => void handleTogglePin(asset)}>
                      {asset.pinned ? <PinOff size={14} strokeWidth={1.75} aria-hidden="true" /> : <Pin size={14} strokeWidth={1.75} aria-hidden="true" />}
                    </button>
                    <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm shrink-0" style={{ paddingInline: '0.4rem' }} disabled={isViewer || busy || asset.pinned} aria-label={asset.pinned ? `已置顶资产 ${asset.title} 受保护，请在详情中强制删除` : `删除资产 ${asset.title}`} onClick={() => void handleDelete(asset, false)}>
                      <Trash2 size={14} strokeWidth={1.75} style={{ color: asset.pinned ? 'var(--text-muted)' : 'var(--danger-text)' }} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {assets.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs" data-testid="assets-pagination-bar">
          <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
            已展示 {assets.length} / 共 {totalCount} 项匹配资产
          </span>
          {assets.length < totalCount && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              disabled={loadingMore}
              data-testid="assets-load-more-btn"
              onClick={() => void fetchAssets(assets.length)}
            >
              {loadingMore && <Loader2 size={13} className="animate-spin" aria-hidden="true" />}
              <span>{loadingMore ? '正在加载更多…' : `加载更多（余 ${totalCount - assets.length} 项）`}</span>
            </button>
          )}
        </div>
      )}

      {/* Preview & Metadata / Category / NSFW Editor Modal */}
      <ModalSheet
        open={Boolean(previewAsset)}
        title={previewAsset?.title || previewAsset?.filename || '资产预览'}
        size="wide"
        busy={savingMeta || Boolean(previewAsset && busyId === previewAsset.id)}
        onClose={() => {
          if (!savingMeta && !(previewAsset && busyId === previewAsset.id)) {
            setPreviewAsset(null);
          }
        }}
        footer={previewAsset && (
          <>
            <a href={previewAsset.content_url} download={previewAsset.filename} className="cms-btn cms-btn-secondary no-underline">
              <Download size={14} strokeWidth={1.75} aria-hidden="true" /><span>下载原文件</span>
            </a>
            <button type="button" className="cms-btn cms-btn-secondary" disabled={isViewer || busyId === previewAsset.id} onClick={() => void handleTogglePin(previewAsset)}>
              {previewAsset.pinned ? <PinOff size={14} strokeWidth={1.75} aria-hidden="true" /> : <Pin size={14} strokeWidth={1.75} aria-hidden="true" />}
              <span>{previewAsset.pinned ? '取消置顶' : '置顶保护'}</span>
            </button>
            {onSendToWorkflow && (
              <button type="button" className="cms-btn cms-btn-primary" onClick={() => { const t = previewAsset; setPreviewAsset(null); onSendToWorkflow(t); }}>
                <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" /><span>发送到工作流</span>
              </button>
            )}
            <button type="button" className="cms-btn cms-btn-danger-outline" disabled={isViewer || busyId === previewAsset.id || batchDeleting || (previewAsset.pinned && !forceDeleteChecked)} onClick={() => void handleDelete(previewAsset, forceDeleteChecked)}>
              <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" /><span>{previewAsset.pinned ? '强制删除' : '删除'}</span>
            </button>
          </>
        )}
      >
        {previewAsset && (
          <div className="space-y-4">
            <div className="relative flex items-center justify-center overflow-hidden rounded-lg border p-2" style={{ borderColor: 'var(--border-subtle)', backgroundColor: previewAsset.kind === 'video' ? 'var(--bg-terminal)' : 'var(--bg-subtle)' }}>
              {previewAsset.is_nsfw && (
                <span className="cms-badge cms-badge-danger absolute top-3 left-3 font-mono-data">
                  <ShieldAlert size={11} strokeWidth={2} aria-hidden="true" /><span>NSFW 受限资产</span>
                </span>
              )}
              {previewAsset.kind === 'image' && <img src={previewAsset.content_url} alt={previewAsset.title} className="max-h-[50dvh] w-auto max-w-full rounded object-contain" />}
              {previewAsset.kind === 'video' && <video src={previewAsset.content_url} controls playsInline className="max-h-[50dvh] w-full rounded object-contain" />}
              {previewAsset.kind === 'audio' && <div className="w-full max-w-md py-6"><audio controls src={previewAsset.content_url} className="w-full" /></div>}
            </div>

            <dl className="cms-card-inset m-0 grid grid-cols-2 gap-3 p-3.5 text-xs sm:grid-cols-5">
              <div><dt style={{ color: 'var(--text-muted)' }}>分类</dt><dd className="m-0 mt-0.5 font-medium" style={{ color: 'var(--text-primary)' }}>{categoryLabel(previewAsset.category)}</dd></div>
              <div><dt style={{ color: 'var(--text-muted)' }}>类型</dt><dd className="m-0 mt-0.5 font-medium" style={{ color: 'var(--text-primary)' }}>{kindLabel(previewAsset.kind)}</dd></div>
              <div><dt style={{ color: 'var(--text-muted)' }}>来源</dt><dd className="m-0 mt-0.5 font-medium" style={{ color: 'var(--text-primary)' }}>{sourceLabel(previewAsset.source)}</dd></div>
              <div><dt style={{ color: 'var(--text-muted)' }}>大小</dt><dd className="m-0 mt-0.5 font-mono-data font-medium" style={{ color: 'var(--text-primary)' }}>{formatBytes(previewAsset.size_bytes)}</dd></div>
              <div><dt style={{ color: 'var(--text-muted)' }}>规格</dt><dd className="m-0 mt-0.5 font-mono-data font-medium" style={{ color: 'var(--text-primary)' }}>{previewAsset.width && previewAsset.height ? `${previewAsset.width}×${previewAsset.height}` : previewAsset.duration_sec != null ? `${previewAsset.duration_sec.toFixed(1)}s` : previewAsset.mime_type}</dd></div>
            </dl>

            {canManageNsfw && Array.isArray(previewAsset.metadata?.nsfw_auto_terms) && previewAsset.metadata.nsfw_auto_terms.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
                <span className="font-semibold">规则命中词：</span>
                {(previewAsset.metadata.nsfw_auto_terms as string[]).map((t) => (
                  <span key={t} className="cms-badge cms-badge-danger font-mono-data text-[10px]">{t}</span>
                ))}
              </div>
            )}

            {/* Inline Metadata & Category Editor */}
            {!isViewer && (
              <form onSubmit={(e) => void handleSaveMeta(e)} className="cms-card-inset space-y-3 p-3.5" data-testid="asset-edit-form">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>编辑分类与属性</span>
                  <button type="submit" className="cms-btn cms-btn-primary cms-btn-sm" disabled={savingMeta} data-testid="asset-edit-save-btn">
                    {savingMeta ? <Loader2 size={13} className="animate-spin" aria-hidden="true" /> : <Save size={13} strokeWidth={1.8} aria-hidden="true" />}
                    <span>{savingMeta ? '保存中…' : '保存属性'}</span>
                  </button>
                </div>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div className="space-y-1">
                    <label htmlFor="edit-asset-title" className="block text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>标题</label>
                    <input id="edit-asset-title" type="text" maxLength={160} className="cms-input text-xs" style={{ minBlockSize: 36 }} value={editTitle} onChange={(e) => setEditTitle(e.target.value)} />
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="edit-asset-category" className="block text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>所属分类</label>
                    <select id="edit-asset-category" className="cms-select text-xs" style={{ minBlockSize: 36 }} value={editCatSel} onChange={(e) => setEditCatSel(e.target.value)} data-testid="asset-edit-category-select">
                      {categories.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
                      <option value={CUSTOM_CATEGORY_SENTINEL}>+ 新建自定义分类…</option>
                    </select>
                  </div>
                  <div className="space-y-1">
                    <label htmlFor="edit-asset-tags" className="block text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>标签（逗号分隔）</label>
                    <input id="edit-asset-tags" type="text" className="cms-input text-xs" style={{ minBlockSize: 36 }} value={editTagsText} onChange={(e) => setEditTagsText(e.target.value)} placeholder="tag1, tag2" />
                  </div>
                </div>
                {editCatSel === CUSTOM_CATEGORY_SENTINEL && (
                  <div className="space-y-1">
                    <label htmlFor="edit-asset-custom-cat" className="block text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>自定义分类名称</label>
                    <input id="edit-asset-custom-cat" type="text" maxLength={32} className="cms-input text-xs" style={{ minBlockSize: 36 }} value={editCustomCat} onChange={(e) => setEditCustomCat(e.target.value)} placeholder="例如：角色设定 / 客户项目A" />
                  </div>
                )}
                {canManageNsfw && (
                  <label className="cms-checkbox-target justify-start text-xs font-medium" style={{ color: 'var(--danger-text)', minBlockSize: 36 }}>
                    <input type="checkbox" className="cms-checkbox" checked={editNsfw} onChange={(e) => setEditNsfw(e.target.checked)} data-testid="asset-edit-nsfw-checkbox" />
                    <span>标记为 NSFW 内容（默认隐藏，仅管理员可选择查看或取消）</span>
                  </label>
                )}
              </form>
            )}

            {previewAsset.pinned && !isViewer && (
              <label className="cms-checkbox-target justify-start text-xs" style={{ color: 'var(--text-secondary)', minBlockSize: 36 }}>
                <input type="checkbox" className="cms-checkbox" checked={forceDeleteChecked} onChange={(e) => setForceDeleteChecked(e.target.checked)} />
                <span>允许强制删除该已置顶资产</span>
              </label>
            )}
          </div>
        )}
      </ModalSheet>

      {/* Upload Asset Dialog */}
      <AssetUploadDialog
        open={uploadDialogOpen}
        categories={categories}
        defaultCategory={categoryFilter}
        canManageNsfw={canManageNsfw}
        onClose={() => setUploadDialogOpen(false)}
        onUploaded={async (created) => {
          await fetchAssets(0);
          setStatusNotice(`已上传素材「${created.title || created.filename}」（分类：${categoryLabel(created.category)}${created.is_nsfw ? ' · 已标记 NSFW' : ''}）`);
          onAssetsMutated?.({ addedAsset: created });
        }}
      />

      {/* Admin NSFW Scan Dialog */}
      {canManageNsfw && (
        <AssetNsfwScanDialog
          open={scanDialogOpen}
          onClose={() => setScanDialogOpen(false)}
          onApplied={async (res) => {
            await fetchAssets(0);
            setStatusNotice(`存量扫描完成：已标记 ${res.flagged_ids.length} 项 NSFW 资产并自动隐藏（跳过 ${res.skipped_manual_count} 项人工覆盖）`);
          }}
        />
      )}

      {/* Batch Delete Confirm */}
      <ConfirmDialog
        open={batchConfirmOpen}
        title={`确认批量删除 ${selectedCount} 项资产`}
        confirmLabel={batchForcePinned && selectedPinnedCount > 0 ? `强制删除 (${selectedCount})` : selectedPinnedCount > 0 ? `删除未置顶 (${selectedCount - selectedPinnedCount})` : `确认删除 (${selectedCount})`}
        variant="danger"
        busy={batchDeleting}
        confirmDisabled={selectedPinnedCount === selectedCount && !batchForcePinned}
        onConfirm={() => void handleBatchDelete()}
        onClose={() => { if (!batchDeleting) { setBatchConfirmOpen(false); setBatchForcePinned(false); } }}
      >
        <div className="space-y-3">
          <p className="m-0">即将删除已选中的 <strong className="font-mono-data">{selectedCount}</strong> 项资产（共 <span className="font-mono-data">{formatBytes(selectedBytes)}</span>），删除后磁盘文件不可恢复，且「产物展示与对比舞台」将同步移除对应条目。</p>
          {selectedPinnedCount > 0 && (
            <div className="space-y-2 rounded-lg p-3 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
              <p className="m-0 font-medium">所选条目中包含 {selectedPinnedCount} 项已置顶保护资产。默认会跳过已置顶资产。</p>
              <label className="cms-checkbox-target justify-start text-xs font-medium" style={{ color: 'var(--text-primary)', minBlockSize: 36 }}>
                <input type="checkbox" className="cms-checkbox" checked={batchForcePinned} disabled={batchDeleting} onChange={(e) => setBatchForcePinned(e.target.checked)} />
                <span>同时强制删除已置顶资产（需要管理员或所有者权限）</span>
              </label>
              {selectedPinnedCount === selectedCount && !batchForcePinned && (
                <p className="m-0 text-xs font-medium" style={{ color: 'var(--danger-text)' }}>当前选中项全部为已置顶资产，请勾选上方强制删除选项后再继续。</p>
              )}
            </div>
          )}
        </div>
      </ConfirmDialog>
    </div>
  );
}
