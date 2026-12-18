import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type KeyboardEvent, type PointerEvent } from 'react';
import {
  Check, Columns2, Download, Film, Image as ImageIcon, Loader2, Pause,
  Pin, PinOff, Play, RotateCcw, SlidersHorizontal, Trash2, Upload, Volume2, VolumeX,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { ConfirmDialog } from '../ConfirmDialog';
import type { AssetKind, StudioAssetDTO, WorkflowRunDTO } from '../../types/api';

export interface WorkflowCompareStageProps {
  activeRun: WorkflowRunDTO | null; recentRuns: WorkflowRunDTO[]; selectedRunId: string | null;
  onSelectRun: (runId: string) => void; libraryAssets?: StudioAssetDTO[]; isViewer?: boolean;
  onAssetPinned?: (asset: StudioAssetDTO) => void; onAssetDeleted?: (assetId: string) => void; onAssetUploaded?: (asset: StudioAssetDTO) => void;
}
interface DisplayOutputItem {
  key: string; assetId: string | null; kind: AssetKind; title: string; url: string;
  pinned: boolean; filename: string; sizeBytes: number | null;
  width: number | null; height: number | null; durationSec: number | null; stepLabel?: string | null;
}
const formatBytes = (b: number | null) =>
  b == null || b < 0 ? '—' : b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB`
    : b < 1073741824 ? `${(b / 1048576).toFixed(1)} MB` : `${(b / 1073741824).toFixed(2)} GB`;
const formatRunTime = (iso: string) => { const d = new Date(iso); return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString('zh-CN', { hour12: false }); };

function extractRunOutputs(run: WorkflowRunDTO | null, libraryById: Map<string, StudioAssetDTO>): DisplayOutputItem[] {
  if (!run) return [];
  const items: DisplayOutputItem[] = [], seen = new Set<string>(), stepByAsset = new Map<string, string>();
  for (const s of run.steps) if (s.asset_id) stepByAsset.set(s.asset_id, s.model_id ? `${s.label} (${s.model_id})` : s.label);
  for (const a of run.output_assets ?? []) {
    const l = libraryById.get(a.id) ?? a; seen.add(l.id);
    items.push({ key: l.id, assetId: l.id, kind: l.kind, title: l.title || l.filename, url: l.content_url, pinned: l.pinned, filename: l.filename, sizeBytes: l.size_bytes, width: l.width ?? null, height: l.height ?? null, durationSec: l.duration_sec ?? null, stepLabel: stepByAsset.get(l.id) ?? null });
  }
  const inFlight = run.status === 'queued' || run.status === 'running';
  for (const s of run.steps ?? []) {
    if (!s.asset_url || !s.asset_kind || (!inFlight && s.asset_id) || (s.asset_id && seen.has(s.asset_id))) continue;
    const idKey = s.asset_id ?? `step-${s.node_id}`; seen.add(idKey);
    items.push({ key: idKey, assetId: s.asset_id ?? null, kind: s.asset_kind, title: s.model_id ? `${s.label} (${s.model_id})` : s.label, url: s.asset_url, pinned: false, filename: `${s.node_id}.${s.asset_kind === 'image' ? 'png' : s.asset_kind === 'video' ? 'mp4' : 'wav'}`, sizeBytes: null, width: null, height: null, durationSec: null, stepLabel: s.label });
  }
  return items;
}

function buildPool(kind: 'image' | 'video', runOutputs: DisplayOutputItem[], libraryAssets: StudioAssetDTO[], pinOverrides: Record<string, boolean>): DisplayOutputItem[] {
  const fromRun = runOutputs.filter((i) => i.kind === kind), seen = new Set(fromRun.map((i) => i.key)), extras: DisplayOutputItem[] = [];
  for (const a of libraryAssets) {
    if (a.kind !== kind || seen.has(a.id)) continue;
    seen.add(a.id);
    extras.push({ key: a.id, assetId: a.id, kind, title: a.title || a.filename, url: a.content_url, pinned: a.id in pinOverrides ? pinOverrides[a.id] : a.pinned, filename: a.filename, sizeBytes: a.size_bytes, width: a.width ?? null, height: a.height ?? null, durationSec: kind === 'video' ? (a.duration_sec ?? null) : null, stepLabel: '资产库' });
  }
  return [...fromRun, ...extras];
}

function OutputActions({ item, suffix = '', isViewer, pinningId, deletingId, onTogglePin, onRequestDelete }: {
  item: DisplayOutputItem; suffix?: string; isViewer: boolean; pinningId: string | null; deletingId: string | null;
  onTogglePin: (item: DisplayOutputItem) => void; onRequestDelete?: (item: DisplayOutputItem) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <a href={item.url} download={item.filename} className="cms-btn cms-btn-secondary cms-btn-sm no-underline"><Download size={13} strokeWidth={1.75} aria-hidden="true" /><span>{suffix ? `下载 ${suffix}` : '下载'}</span></a>
      {item.assetId && (
        <>
          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={isViewer || pinningId === item.assetId || deletingId === item.assetId} onClick={() => onTogglePin(item)}>
            {item.pinned ? <PinOff size={13} strokeWidth={1.75} aria-hidden="true" /> : <Pin size={13} strokeWidth={1.75} aria-hidden="true" />}
            <span>{item.pinned ? (suffix ? `已置顶 ${suffix}` : '已置顶') : (suffix ? `置顶 ${suffix}` : '收藏/置顶')}</span>
          </button>
          {!isViewer && onRequestDelete && (
            <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" disabled={deletingId === item.assetId} aria-label={`删除 ${suffix ? `${suffix}：` : ''}${item.title}`} onClick={() => onRequestDelete(item)}><Trash2 size={13} strokeWidth={1.75} style={{ color: 'var(--danger-text)' }} aria-hidden="true" /></button>
          )}
        </>
      )}
    </div>
  );
}

export function WorkflowCompareStage({ activeRun, recentRuns, selectedRunId, onSelectRun, libraryAssets = [], isViewer = false, onAssetPinned, onAssetDeleted, onAssetUploaded }: WorkflowCompareStageProps) {
  const [imageCompareMode, setImageCompareMode] = useState<'split' | 'side-by-side'>('split'), [splitPct, setSplitPct] = useState(50);
  const [videoAspect, setVideoAspect] = useState<'auto' | '16:9' | '9:16'>('auto'), [videoPlaying, setVideoPlaying] = useState(false), [videoMuted, setVideoMuted] = useState(true);
  const [selectedAKey, setSelectedAKey] = useState(''), [selectedBKey, setSelectedBKey] = useState('');
  const [manualCompare, setManualCompare] = useState<'off' | 'image' | 'video'>('off');
  const [pinningId, setPinningId] = useState<string | null>(null), [uploadingAsset, setUploadingAsset] = useState(false), [stageNotice, setStageNotice] = useState<string | null>(null);
  const [pinOverrides, setPinOverrides] = useState<Record<string, boolean>>({});
  const [pendingDeleteItem, setPendingDeleteItem] = useState<DisplayOutputItem | null>(null), [deleteForcePinned, setDeleteForcePinned] = useState(false), [deletingId, setDeletingId] = useState<string | null>(null);
  const splitRef = useRef<HTMLDivElement>(null), uploadRef = useRef<HTMLInputElement>(null), draggingRef = useRef(false);
  const videoARef = useRef<HTMLVideoElement>(null), videoBRef = useRef<HTMLVideoElement>(null), syncingRef = useRef(false), prevRunRef = useRef<string | null | undefined>(undefined);

  const libraryById = useMemo(() => new Map(libraryAssets.map((a) => [a.id, a])), [libraryAssets]);
  useEffect(() => {
    setPinOverrides((prev) => {
      const keys = Object.keys(prev); if (keys.length === 0) return prev;
      let changed = false; const next: Record<string, boolean> = {};
      for (const id of keys) { const l = libraryById.get(id); if (l && l.pinned !== prev[id]) next[id] = prev[id]; else changed = true; }
      return changed ? next : prev;
    });
  }, [libraryById]);

  const runOutputs = useMemo(() => extractRunOutputs(activeRun, libraryById).map((i) => (i.assetId && i.assetId in pinOverrides ? { ...i, pinned: pinOverrides[i.assetId] } : i)), [activeRun, libraryById, pinOverrides]);
  const allImages = useMemo(() => buildPool('image', runOutputs, libraryAssets, pinOverrides), [libraryAssets, pinOverrides, runOutputs]);
  const allVideos = useMemo(() => buildPool('video', runOutputs, libraryAssets, pinOverrides), [libraryAssets, pinOverrides, runOutputs]);
  const runImages = useMemo(() => runOutputs.filter((o) => o.kind === 'image'), [runOutputs]);
  const runVideos = useMemo(() => runOutputs.filter((o) => o.kind === 'video'), [runOutputs]);
  const runAudios = useMemo(() => runOutputs.filter((o) => o.kind === 'audio'), [runOutputs]);

  const canManualImg = runImages.length < 2 && allImages.length >= 2, canManualVid = runImages.length < 2 && runVideos.length < 2 && allVideos.length >= 2;
  useEffect(() => { if ((manualCompare === 'image' && allImages.length < 2) || (manualCompare === 'video' && allVideos.length < 2)) setManualCompare('off'); }, [manualCompare, allImages.length, allVideos.length]);
  const isImageCompare = runImages.length >= 2 || (manualCompare === 'image' && allImages.length >= 2);
  const isVideoCompare = !isImageCompare && (runVideos.length >= 2 || (manualCompare === 'video' && allVideos.length >= 2));

  useEffect(() => {
    const runChanged = prevRunRef.current !== activeRun?.id; prevRunRef.current = activeRun?.id;
    if (runChanged) { setManualCompare('off'); setVideoPlaying(false); }
    const pool = isImageCompare ? allImages : isVideoCompare ? allVideos : [];
    if (pool.length === 0) { setSelectedAKey(''); setSelectedBKey(''); setVideoPlaying(false); return; }
    const keys = new Set(pool.map((i) => i.key));
    setSelectedAKey((p) => (!runChanged && p && keys.has(p) ? p : pool[0]?.key ?? ''));
    setSelectedBKey((p) => (!runChanged && p && keys.has(p) ? p : pool[1]?.key ?? pool[0]?.key ?? ''));
  }, [activeRun?.id, isImageCompare, isVideoCompare, allImages, allVideos]);

  const activePool = isImageCompare ? allImages : allVideos;
  const itemA = activePool.find((i) => i.key === selectedAKey) ?? activePool[0] ?? null;
  const itemB = activePool.find((i) => i.key === selectedBKey) ?? activePool[1] ?? activePool[0] ?? null;

  const updateSplit = useCallback((clientX: number) => {
    const r = splitRef.current?.getBoundingClientRect();
    if (r && r.width > 0) setSplitPct(Math.max(0, Math.min(100, Math.round(((clientX - r.left) / r.width) * 1000) / 10)));
  }, []);
  const handleSliderKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === 'ArrowLeft' ? -5 : e.key === 'ArrowRight' ? 5 : 0;
    if (step) { e.preventDefault(); setSplitPct((p) => Math.max(0, Math.min(100, Math.round((p + step) * 10) / 10))); }
    else if (e.key === 'Home') { e.preventDefault(); setSplitPct(0); } else if (e.key === 'End') { e.preventDefault(); setSplitPct(100); }
  };

  const syncSlave = useCallback((master: HTMLVideoElement, slave: HTMLVideoElement) => {
    if (syncingRef.current || Math.abs(master.currentTime - slave.currentTime) <= 0.15) return;
    syncingRef.current = true;
    try { slave.currentTime = Number.isFinite(slave.duration) ? Math.max(0, Math.min(master.currentTime, slave.duration)) : master.currentTime; }
    finally { window.requestAnimationFrame(() => { syncingRef.current = false; }); }
  }, []);

  const togglePlay = () => {
    const [a, b] = [videoARef.current, videoBRef.current]; if (!a || !b) return;
    if (videoPlaying) { a.pause(); b.pause(); setVideoPlaying(false); }
    else { syncSlave(a, b); void a.play().catch(() => {}); void b.play().catch(() => {}); setVideoPlaying(true); }
  };
  const restartVideos = () => {
    const [a, b] = [videoARef.current, videoBRef.current]; if (!a || !b) return;
    syncingRef.current = true; a.currentTime = 0; b.currentTime = 0; window.requestAnimationFrame(() => { syncingRef.current = false; });
    if (videoPlaying) { void a.play().catch(() => {}); void b.play().catch(() => {}); }
  };

  const handleTogglePin = async (item: DisplayOutputItem) => {
    if (!item.assetId || isViewer || pinningId || deletingId) return;
    setPinningId(item.assetId); setStageNotice(null);
    try {
      const updated = await adminClient.patchAsset(item.assetId, { pinned: !item.pinned });
      setPinOverrides((p) => ({ ...p, [updated.id]: updated.pinned })); onAssetPinned?.(updated);
      setStageNotice(updated.pinned ? `已收藏置顶「${updated.title}」` : `已取消置顶「${updated.title}」`);
    } catch (err) { setStageNotice(err instanceof AdminApiError ? err.message : '更新资产置顶状态失败'); } finally { setPinningId(null); }
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]; e.target.value = ''; if (!file || isViewer) return;
    setUploadingAsset(true); setStageNotice(null);
    try {
      const created = await adminClient.uploadAsset(file); onAssetUploaded?.(created);
      if (created.kind === 'image' && allImages.length >= 1) { setSelectedBKey(created.id); if (runImages.length < 2) setManualCompare('image'); }
      else if (created.kind === 'video' && allVideos.length >= 1) { setSelectedBKey(created.id); if (runVideos.length < 2 && runImages.length < 2) setManualCompare('video'); }
      setStageNotice(`已新增对比素材「${created.title || created.filename}」并同步至资产库`);
    } catch (err) { setStageNotice(err instanceof AdminApiError ? err.message : '上传对比素材失败'); } finally { setUploadingAsset(false); }
  };

  const handleConfirmDelete = async () => {
    if (!pendingDeleteItem?.assetId || isViewer || deletingId || (pendingDeleteItem.pinned && !deleteForcePinned)) return;
    const t = pendingDeleteItem; setDeletingId(t.assetId); setStageNotice(null);
    try {
      await adminClient.deleteAsset(t.assetId!, { force: deleteForcePinned });
      setPendingDeleteItem(null); setDeleteForcePinned(false); onAssetDeleted?.(t.assetId!);
      setStageNotice(`已删除「${t.title || t.filename}」并同步移除资产库条目`);
    } catch (err) { setStageNotice(err instanceof AdminApiError ? err.message : '删除产物失败'); } finally { setDeletingId(null); }
  };

  const reqDel = (item: DisplayOutputItem) => { setDeleteForcePinned(false); setPendingDeleteItem(item); };
  const vidAspectCls = videoAspect === '16:9' ? 'aspect-video object-contain' : videoAspect === '9:16' ? 'aspect-[9/16] max-h-[520px] mx-auto object-contain' : 'max-h-[460px] w-full object-contain';

  return (
    <section aria-labelledby="studio-compare-heading" className="cms-card min-w-0 p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <Columns2 size={16} strokeWidth={1.75} style={{ color: 'var(--accent)' }} aria-hidden="true" />
          <h2 id="studio-compare-heading" className="m-0 text-base font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>产物展示与对比舞台</h2>
          {activeRun && <span className={`cms-badge tabular-nums ${activeRun.status === 'succeeded' ? 'cms-badge-success' : activeRun.status === 'failed' ? 'cms-badge-danger' : activeRun.status === 'running' || activeRun.status === 'queued' ? 'cms-badge-info' : 'cms-badge-warning'}`}>{activeRun.status === 'succeeded' ? '运行完成' : activeRun.status === 'running' ? `执行中 ${Math.round(activeRun.progress)}%` : activeRun.status === 'queued' ? '排队中' : activeRun.status === 'failed' ? '失败' : '已取消'}</span>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {canManualImg && <button type="button" className={`cms-btn cms-btn-sm ${manualCompare === 'image' ? 'cms-btn-primary' : 'cms-btn-secondary'}`} aria-pressed={manualCompare === 'image'} onClick={() => setManualCompare((p) => (p === 'image' ? 'off' : 'image'))}><Columns2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>{manualCompare === 'image' ? '退出图库对比' : `资产库图像对比 (${allImages.length})`}</span></button>}
          {!canManualImg && canManualVid && <button type="button" className={`cms-btn cms-btn-sm ${manualCompare === 'video' ? 'cms-btn-primary' : 'cms-btn-secondary'}`} aria-pressed={manualCompare === 'video'} onClick={() => setManualCompare((p) => (p === 'video' ? 'off' : 'video'))}><Film size={13} strokeWidth={1.75} aria-hidden="true" /><span>{manualCompare === 'video' ? '退出视频对比' : `资产库视频对比 (${allVideos.length})`}</span></button>}
          {!isViewer && (<><input ref={uploadRef} type="file" accept="image/*,video/mp4,video/webm,audio/wav,audio/mpeg" className="visually-hidden" disabled={uploadingAsset} onChange={(e) => void handleUpload(e)} /><button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={uploadingAsset} onClick={() => uploadRef.current?.click()}>{uploadingAsset ? <Loader2 size={13} strokeWidth={2} className="animate-spin" aria-hidden="true" /> : <Upload size={13} strokeWidth={1.75} aria-hidden="true" />}<span>{uploadingAsset ? '上传中…' : '新增对比素材'}</span></button></>)}
          {recentRuns.length > 0 && <div className="flex min-w-0 items-center gap-2"><label htmlFor="compare-run-select" className="shrink-0 text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>历史运行</label><select id="compare-run-select" className="cms-select font-mono-data text-xs" style={{ minBlockSize: 36, maxInlineSize: 260 }} value={selectedRunId ?? activeRun?.id ?? ''} onChange={(e) => { if (e.target.value) onSelectRun(e.target.value); }}>{recentRuns.map((r) => <option key={r.id} value={r.id}>{r.workflow_name} · {formatRunTime(r.created_at)} ({r.status})</option>)}</select></div>}
        </div>
      </div>

      {stageNotice && <div role="status" aria-live="polite" className="mb-3 flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium" style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', border: '1px solid var(--border-subtle)' }}><Check size={14} strokeWidth={2} aria-hidden="true" /><span>{stageNotice}</span></div>}

      {runOutputs.length === 0 && !isImageCompare && !isVideoCompare ? (
        <div className="cms-card-inset flex min-h-[200px] flex-col items-center justify-center gap-2.5 p-6 text-center" style={{ color: 'var(--text-secondary)' }}>
          {activeRun && (activeRun.status === 'queued' || activeRun.status === 'running') ? (
            <><Loader2 size={24} strokeWidth={1.75} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" /><p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>工作流正在执行，产物生成后将自动呈现于此…</p><progress className="cms-progress max-w-xs" value={Math.max(0, Math.min(100, activeRun.progress))} max={100} aria-label="工作流执行进度" /></>
          ) : (<><ImageIcon size={24} strokeWidth={1.6} aria-hidden="true" /><p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>暂无可对比的输出产物</p><p className="m-0 max-w-md text-xs leading-relaxed">运行当前工作流或从右上角选择历史运行记录，图像对比将自动启用擦除滑块与并排模式，双视频产物将启用主从同步播放。</p></>)}
        </div>
      ) : isImageCompare && itemA && itemB ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div role="group" aria-label="图像对比模式" className="cms-segmented">
              <button type="button" className="cms-segmented-btn" aria-pressed={imageCompareMode === 'split'} onClick={() => setImageCompareMode('split')}><SlidersHorizontal size={14} strokeWidth={1.75} aria-hidden="true" /><span>擦除滑块对比</span></button>
              <button type="button" className="cms-segmented-btn" aria-pressed={imageCompareMode === 'side-by-side'} onClick={() => setImageCompareMode('side-by-side')}><Columns2 size={14} strokeWidth={1.75} aria-hidden="true" /><span>并排对比</span></button>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {[{ id: 'compare-img-a', label: '左侧 A', val: itemA.key, set: setSelectedAKey }, { id: 'compare-img-b', label: '右侧 B', val: itemB.key, set: setSelectedBKey }].map((sel) => (
                <div key={sel.id} className="flex items-center gap-1.5"><label htmlFor={sel.id} style={{ color: 'var(--text-secondary)' }}>{sel.label}</label><select id={sel.id} className="cms-select text-xs" style={{ minBlockSize: 36, inlineSize: 'auto', maxInlineSize: 180 }} value={sel.val} onChange={(e) => sel.set(e.target.value)}>{allImages.map((img) => <option key={img.key} value={img.key}>{img.stepLabel ? `${img.stepLabel} · ${img.title}` : img.title}</option>)}</select></div>
              ))}
            </div>
          </div>
          {imageCompareMode === 'split' ? (
            <div className="space-y-3">
              <div ref={splitRef} className="relative w-full overflow-hidden rounded-lg border select-none" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)', aspectRatio: '16 / 10', maxHeight: 540 }}>
                <img src={itemB.url} alt={`对比图像 B: ${itemB.title}`} draggable={false} className="pointer-events-none absolute inset-0 h-full w-full object-contain" />
                <img src={itemA.url} alt={`对比图像 A: ${itemA.title}`} draggable={false} className="pointer-events-none absolute inset-0 h-full w-full object-contain" style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }} />
                <div className="pointer-events-none absolute top-3 left-3 max-w-[42%] truncate rounded-md px-2.5 py-1 text-xs font-semibold" style={{ backgroundColor: 'rgba(20, 23, 31, 0.82)', color: '#f6f5f0' }}>A · {itemA.stepLabel || itemA.title}</div>
                <div className="pointer-events-none absolute top-3 right-3 max-w-[42%] truncate rounded-md px-2.5 py-1 text-xs font-semibold" style={{ backgroundColor: 'rgba(20, 23, 31, 0.82)', color: '#f6f5f0' }}>B · {itemB.stepLabel || itemB.title}</div>
                <div className="pointer-events-none absolute inset-y-0 w-0.5" style={{ left: `${splitPct}%`, backgroundColor: '#ffffff', boxShadow: '0 0 0 1px rgba(20, 23, 31, 0.45)' }} aria-hidden="true" />
                <div role="slider" tabIndex={0} aria-label="擦除对比滑块" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(splitPct)} aria-valuetext={`左侧显示 ${Math.round(splitPct)}%`}
                  onPointerDown={(e: PointerEvent<HTMLDivElement>) => { draggingRef.current = true; e.currentTarget.setPointerCapture(e.pointerId); updateSplit(e.clientX); }}
                  onPointerMove={(e) => { if (draggingRef.current) updateSplit(e.clientX); }}
                  onPointerUp={(e) => { draggingRef.current = false; if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }}
                  onPointerCancel={(e) => { draggingRef.current = false; if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId); }}
                  onKeyDown={handleSliderKeyDown} className="absolute top-1/2 flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize items-center justify-center rounded-full border-2 shadow-md"
                  style={{ left: `${splitPct}%`, touchAction: 'none', backgroundColor: 'var(--bg-surface)', borderColor: 'var(--accent)', color: 'var(--text-primary)' }}><SlidersHorizontal size={16} strokeWidth={2} aria-hidden="true" /></div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono-data tabular-nums" style={{ color: 'var(--text-secondary)' }}>分割位置: {Math.round(splitPct)}%（支持拖动或方向键 ← / → 微调）</span>
                <div className="flex flex-wrap items-center gap-2">
                  <OutputActions item={itemA} suffix="A" isViewer={isViewer} pinningId={pinningId} deletingId={deletingId} onTogglePin={(i) => void handleTogglePin(i)} onRequestDelete={reqDel} />
                  <OutputActions item={itemB} suffix="B" isViewer={isViewer} pinningId={pinningId} deletingId={deletingId} onTogglePin={(i) => void handleTogglePin(i)} onRequestDelete={reqDel} />
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {[{ label: 'A', item: itemA }, { label: 'B', item: itemB }].map(({ label, item }) => (
                <figure key={`${label}-${item.key}`} className="cms-card-inset m-0 flex min-w-0 flex-col overflow-hidden">
                  <div className="flex items-center justify-between gap-2 border-b px-3 py-2 text-xs" style={{ borderColor: 'var(--border-subtle)' }}><span className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{label} · {item.stepLabel || item.title}</span><span className="font-mono-data shrink-0" style={{ color: 'var(--text-muted)' }}>{item.width && item.height ? `${item.width}×${item.height}` : formatBytes(item.sizeBytes)}</span></div>
                  <img src={item.url} alt={`${label} 输出图像: ${item.title}`} className="max-h-[420px] w-full object-contain" style={{ backgroundColor: 'var(--bg-canvas)' }} />
                  <figcaption className="flex flex-wrap items-center justify-between gap-2 border-t px-3 py-2" style={{ borderColor: 'var(--border-subtle)' }}><span className="truncate text-xs" style={{ color: 'var(--text-secondary)' }}>{item.title}</span><OutputActions item={item} isViewer={isViewer} pinningId={pinningId} deletingId={deletingId} onTogglePin={(i) => void handleTogglePin(i)} onRequestDelete={reqDel} /></figcaption>
                </figure>
              ))}
            </div>
          )}
        </div>
      ) : isVideoCompare && itemA && itemB ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" onClick={togglePlay}>{videoPlaying ? <Pause size={14} strokeWidth={1.8} aria-hidden="true" /> : <Play size={14} strokeWidth={1.8} aria-hidden="true" />}<span>{videoPlaying ? '同步暂停' : '同步播放'}</span></button>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={restartVideos}><RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" /><span>重播对齐</span></button>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" aria-pressed={videoMuted} onClick={() => setVideoMuted((m) => !m)}>{videoMuted ? <VolumeX size={14} strokeWidth={1.75} aria-hidden="true" /> : <Volume2 size={14} strokeWidth={1.75} aria-hidden="true" />}<span>{videoMuted ? '已静音' : '声音开启'}</span></button>
            </div>
            <div role="group" aria-label="视频画幅比例" className="cms-segmented">{(['auto', '16:9', '9:16'] as const).map((r) => <button key={r} type="button" className="cms-segmented-btn font-mono-data" aria-pressed={videoAspect === r} onClick={() => setVideoAspect(r)}>{r === 'auto' ? '自适应' : r}</button>)}</div>
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[{ label: '视频 A (主控)', item: itemA, ref: videoARef, isMaster: true }, { label: '视频 B (同步)', item: itemB, ref: videoBRef, isMaster: false }].map(({ label, item, ref, isMaster }) => (
              <div key={`${label}-${item.key}`} className="cms-card-inset flex min-w-0 flex-col overflow-hidden">
                <div className="flex items-center justify-between gap-2 border-b px-3 py-2 text-xs" style={{ borderColor: 'var(--border-subtle)' }}><span className="flex min-w-0 items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}><Film size={13} strokeWidth={1.75} className="shrink-0" aria-hidden="true" /><span className="truncate">{label} · {item.stepLabel || item.title}</span></span><span className="font-mono-data shrink-0" style={{ color: 'var(--text-muted)' }}>{item.durationSec != null ? `${item.durationSec.toFixed(1)}s` : formatBytes(item.sizeBytes)}</span></div>
                <div className="flex items-center justify-center p-2" style={{ backgroundColor: 'var(--bg-terminal)' }}>
                  <video ref={ref} src={item.url} controls playsInline muted={videoMuted} className={vidAspectCls}
                    onPlay={() => { if (syncingRef.current) return; setVideoPlaying(true); const o = isMaster ? videoBRef.current : videoARef.current; if (ref.current && o) { syncSlave(ref.current, o); if (o.paused) void o.play().catch(() => {}); } }}
                    onPause={() => { if (syncingRef.current) return; setVideoPlaying(false); const o = isMaster ? videoBRef.current : videoARef.current; if (o && !o.paused) o.pause(); }}
                    onSeeked={() => { const o = isMaster ? videoBRef.current : videoARef.current; if (ref.current && o) syncSlave(ref.current, o); }}
                    onTimeUpdate={() => { if (isMaster && videoARef.current && videoBRef.current) syncSlave(videoARef.current, videoBRef.current); }} />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-t px-3 py-2" style={{ borderColor: 'var(--border-subtle)' }}><span className="truncate text-xs" style={{ color: 'var(--text-secondary)' }}>{item.filename}</span><OutputActions item={item} isViewer={isViewer} pinningId={pinningId} deletingId={deletingId} onTogglePin={(i) => void handleTogglePin(i)} /></div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {[...runImages, ...runVideos, ...runAudios].map((item) => (
            <div key={item.key} className="cms-card-inset flex min-w-0 flex-col overflow-hidden">
              <div className="flex items-center justify-between gap-2 border-b px-3.5 py-2.5 text-xs" style={{ borderColor: 'var(--border-subtle)' }}><span className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{item.stepLabel ? `${item.stepLabel} · ${item.title}` : item.title}</span><span className="cms-badge cms-badge-neutral shrink-0">{item.kind === 'image' ? '图像' : item.kind === 'video' ? '视频' : '音频'}</span></div>
              <div className="p-3">
                {item.kind === 'image' && <img src={item.url} alt={item.title} className="max-h-[420px] w-full rounded-md object-contain" style={{ backgroundColor: 'var(--bg-canvas)' }} />}
                {item.kind === 'video' && <video src={item.url} controls playsInline className="max-h-[420px] w-full rounded-md object-contain" style={{ backgroundColor: 'var(--bg-terminal)' }} />}
                {item.kind === 'audio' && <div className="flex flex-col gap-2 py-3"><div className="flex items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}><Volume2 size={15} strokeWidth={1.75} aria-hidden="true" /><span className="truncate">{item.filename}</span></div><audio controls src={item.url} className="w-full" /></div>}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 border-t px-3.5 py-2.5" style={{ borderColor: 'var(--border-subtle)' }}><span className="font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>{formatBytes(item.sizeBytes)}{item.width && item.height ? ` · ${item.width}×${item.height}` : ''}{item.durationSec != null ? ` · ${item.durationSec.toFixed(1)}s` : ''}</span><OutputActions item={item} isViewer={isViewer} pinningId={pinningId} deletingId={deletingId} onTogglePin={(i) => void handleTogglePin(i)} onRequestDelete={reqDel} /></div>
            </div>
          ))}
        </div>
      )}

      <ConfirmDialog open={Boolean(pendingDeleteItem)} title="确认删除该产物资产" confirmLabel={pendingDeleteItem?.pinned ? '强制删除' : '确认删除'} variant="danger" busy={Boolean(deletingId)} confirmDisabled={Boolean(pendingDeleteItem?.pinned && !deleteForcePinned)} onConfirm={() => void handleConfirmDelete()} onClose={() => { if (!deletingId) { setPendingDeleteItem(null); setDeleteForcePinned(false); } }}>
        {pendingDeleteItem && (
          <div className="space-y-3">
            <p className="m-0">确定删除「<strong>{pendingDeleteItem.title || pendingDeleteItem.filename}</strong>」？删除后将同步从「资产库」和「产物展示与对比舞台」移除，磁盘文件不可恢复。</p>
            {pendingDeleteItem.pinned && <div className="space-y-2 rounded-lg p-3 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}><p className="m-0 font-medium">该资产已置顶受保护，需勾选强制删除后才能移除。</p><label className="cms-checkbox-target justify-start text-xs font-medium" style={{ color: 'var(--text-primary)', minBlockSize: 36 }}><input type="checkbox" className="cms-checkbox" checked={deleteForcePinned} disabled={Boolean(deletingId)} onChange={(e) => setDeleteForcePinned(e.target.checked)} /><span>允许强制删除该已置顶资产</span></label></div>}
          </div>
        )}
      </ConfirmDialog>
    </section>
  );
}
