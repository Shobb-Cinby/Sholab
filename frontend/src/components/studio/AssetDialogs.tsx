import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { AlertTriangle, Check, Loader2, ShieldAlert, ShieldCheck, Upload } from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import {
  ASSET_CATEGORY_LABELS,
  ASSET_PRESET_CATEGORIES,
  type StudioAssetDTO,
  type StudioAssetNsfwScanResponseDTO,
} from '../../types/api';
import { ModalSheet } from '../ui/ModalSheet';

export const CUSTOM_CATEGORY_SENTINEL = '__custom__';

export function categoryLabel(cat: string | null | undefined): string {
  const key = (cat ?? 'uncategorized').trim() || 'uncategorized';
  return ASSET_CATEGORY_LABELS[key] ?? key;
}

export function buildCategoryOptions(categories: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const c of [...ASSET_PRESET_CATEGORIES, ...categories]) {
    const clean = c.trim();
    if (!clean || seen.has(clean)) continue;
    seen.add(clean);
    out.push(clean);
  }
  return out;
}

export interface AssetUploadDialogProps {
  open: boolean;
  categories: string[];
  defaultCategory: string;
  canManageNsfw: boolean;
  onClose: () => void;
  onUploaded: (asset: StudioAssetDTO) => void | Promise<void>;
}

export function AssetUploadDialog({
  open, categories, defaultCategory, canManageNsfw, onClose, onUploaded,
}: AssetUploadDialogProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [categorySel, setCategorySel] = useState(defaultCategory || 'uncategorized');
  const [customCategory, setCustomCategory] = useState('');
  const [tagsText, setTagsText] = useState('');
  const [pinned, setPinned] = useState(false);
  const [markNsfw, setMarkNsfw] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const options = buildCategoryOptions(categories);

  useEffect(() => {
    if (!open) return;
    if (fileInputRef.current) fileInputRef.current.value = '';
    setFile(null);
    setTitle('');
    const initCat = defaultCategory && defaultCategory !== 'all' ? defaultCategory : 'uncategorized';
    setCategorySel(options.includes(initCat) ? initCat : 'uncategorized');
    setCustomCategory('');
    setTagsText('');
    setPinned(false);
    setMarkNsfw(false);
    setErrorMsg(null);
  }, [open, defaultCategory]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const picked = e.target.files?.[0] ?? null;
    setFile(picked);
    setErrorMsg(null);
    if (picked && !title.trim()) {
      setTitle(picked.name.replace(/\.[^.]+$/, '').slice(0, 120));
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) {
      setErrorMsg('请先选择要上传的图片、视频或音频文件。');
      return;
    }
    const resolvedCategory = categorySel === CUSTOM_CATEGORY_SENTINEL
      ? customCategory.trim() || 'uncategorized'
      : categorySel;
    if (categorySel === CUSTOM_CATEGORY_SENTINEL && !customCategory.trim()) {
      setErrorMsg('请输入自定义分类名称，或选择预设分类。');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const tags = tagsText.split(',').map((t) => t.trim()).filter(Boolean);
      const created = await adminClient.uploadAsset(file, {
        title: title.trim() || undefined,
        tags: tags.length > 0 ? tags : undefined,
        pinned,
        category: resolvedCategory,
        isNsfw: canManageNsfw && markNsfw ? true : undefined,
      });
      await onUploaded(created);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '素材上传失败，请检查文件格式与配额。');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <ModalSheet
      open={open}
      title="上传素材至资产库"
      subtitle="支持 PNG/JPEG/WebP 图片、MP4/WebM 视频与 WAV/MP3 音频，可同步指定分类"
      busy={submitting}
      onClose={() => { if (!submitting) onClose(); }}
      footer={(
        <>
          <button type="button" className="cms-btn cms-btn-secondary" disabled={submitting} onClick={onClose}>
            取消
          </button>
          <button
            type="submit"
            form="asset-upload-form"
            className="cms-btn cms-btn-primary"
            disabled={submitting || !file}
            data-testid="asset-upload-submit-btn"
          >
            {submitting
              ? <Loader2 size={14} strokeWidth={2} className="animate-spin" aria-hidden="true" />
              : <Upload size={14} strokeWidth={1.8} aria-hidden="true" />}
            <span>{submitting ? '上传中…' : '确认上传'}</span>
          </button>
        </>
      )}
    >
      <form id="asset-upload-form" onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
        {errorMsg && (
          <div role="alert" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
            <span>{errorMsg}</span>
          </div>
        )}

        <div className="space-y-1.5">
          <label htmlFor="upload-asset-file" className="block text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
            选择文件 <span aria-hidden="true">*</span>
          </label>
          <input
            ref={fileInputRef}
            id="upload-asset-file"
            name="file"
            type="file"
            accept="image/*,video/mp4,video/webm,audio/wav,audio/mpeg"
            className="cms-input text-xs"
            disabled={submitting}
            onChange={handleFileChange}
            data-testid="asset-upload-file-input"
          />
          {file && (
            <p className="m-0 font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
              已选：{file.name}（{(file.size / 1024).toFixed(1)} KB）
            </p>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="space-y-1.5">
            <label htmlFor="upload-asset-title" className="block text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
              资产标题
            </label>
            <input
              id="upload-asset-title"
              name="title"
              type="text"
              maxLength={160}
              className="cms-input text-sm"
              placeholder="默认使用文件名"
              value={title}
              disabled={submitting}
              onChange={(e) => setTitle(e.target.value)}
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="upload-asset-category" className="block text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
              所属分类
            </label>
            <select
              id="upload-asset-category"
              name="category"
              className="cms-select text-sm"
              value={categorySel}
              disabled={submitting}
              onChange={(e) => setCategorySel(e.target.value)}
              data-testid="asset-upload-category-select"
            >
              {options.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
              <option value={CUSTOM_CATEGORY_SENTINEL}>+ 新建自定义分类…</option>
            </select>
          </div>
        </div>

        {categorySel === CUSTOM_CATEGORY_SENTINEL && (
          <div className="space-y-1.5">
            <label htmlFor="upload-asset-custom-cat" className="block text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
              自定义分类名称（最多 32 字）
            </label>
            <input
              id="upload-asset-custom-cat"
              name="custom_category"
              type="text"
              maxLength={32}
              className="cms-input text-sm"
              placeholder="例如：客户项目A / 分镜草稿"
              value={customCategory}
              disabled={submitting}
              onChange={(e) => setCustomCategory(e.target.value)}
              data-testid="asset-upload-custom-category-input"
            />
          </div>
        )}

        <div className="space-y-1.5">
          <label htmlFor="upload-asset-tags" className="block text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
            标签（逗号分隔，可选）
          </label>
          <input
            id="upload-asset-tags"
            name="tags"
            type="text"
            className="cms-input text-sm"
            placeholder="例如：主角, 赛博朋克, 高清"
            value={tagsText}
            disabled={submitting}
            onChange={(e) => setTagsText(e.target.value)}
          />
        </div>

        <fieldset className="space-y-2 rounded-xl border p-3" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-tray)' }}>
          <legend className="px-1 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>保护与可见性</legend>
          <label className="cms-checkbox-target justify-start text-xs" style={{ color: 'var(--text-primary)', minBlockSize: 36 }}>
            <input type="checkbox" className="cms-checkbox" checked={pinned} disabled={submitting} onChange={(e) => setPinned(e.target.checked)} />
            <span>置顶保护（防止误删）</span>
          </label>
          {canManageNsfw && (
            <label className="cms-checkbox-target justify-start text-xs" style={{ color: 'var(--danger-text)', minBlockSize: 36 }}>
              <input
                type="checkbox"
                className="cms-checkbox"
                checked={markNsfw}
                disabled={submitting}
                onChange={(e) => setMarkNsfw(e.target.checked)}
                data-testid="asset-upload-nsfw-checkbox"
              />
              <span>标记为 NSFW 内容（默认隐藏，仅管理员可切换查看）</span>
            </label>
          )}
        </fieldset>
      </form>
    </ModalSheet>
  );
}

export interface AssetNsfwScanDialogProps {
  open: boolean;
  onClose: () => void;
  onApplied: (res: StudioAssetNsfwScanResponseDTO) => void | Promise<void>;
}

export function AssetNsfwScanDialog({ open, onClose, onApplied }: AssetNsfwScanDialogProps) {
  const [scanning, setScanning] = useState(false);
  const [applying, setApplying] = useState(false);
  const [result, setResult] = useState<StudioAssetNsfwScanResponseDTO | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runDryScan = async () => {
    setScanning(true);
    setErrorMsg(null);
    try {
      const res = await adminClient.scanAssetsNsfw({ dry_run: true });
      setResult(res);
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '执行 NSFW 预检扫描失败。');
    } finally {
      setScanning(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    setResult(null);
    void runDryScan();
  }, [open]);

  const handleApply = async () => {
    setApplying(true);
    setErrorMsg(null);
    try {
      const res = await adminClient.scanAssetsNsfw({ dry_run: false });
      setResult(res);
      await onApplied(res);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '应用 NSFW 标记失败。');
    } finally {
      setApplying(false);
    }
  };

  const pendingCount = result?.flagged_ids.length ?? 0;

  return (
    <ModalSheet
      open={open}
      title="存量资产 NSFW 关键词规则扫描"
      subtitle="自动检测标题、标签与 PNG 内嵌正向提示词（自动排除反向提示词，且跳过管理员人工取消项）"
      busy={scanning || applying}
      onClose={() => { if (!scanning && !applying) onClose(); }}
      footer={(
        <>
          <button type="button" className="cms-btn cms-btn-secondary" disabled={scanning || applying} onClick={onClose}>
            关闭
          </button>
          <button
            type="button"
            className="cms-btn cms-btn-danger"
            disabled={scanning || applying || pendingCount === 0}
            onClick={() => void handleApply()}
            data-testid="asset-nsfw-scan-apply-btn"
          >
            {applying
              ? <Loader2 size={14} strokeWidth={2} className="animate-spin" aria-hidden="true" />
              : <ShieldAlert size={14} strokeWidth={1.8} aria-hidden="true" />}
            <span>{applying ? '标记中…' : `确认标记 ${pendingCount} 项为 NSFW`}</span>
          </button>
        </>
      )}
    >
      <div className="space-y-3" data-testid="asset-nsfw-scan-body">
        {errorMsg && (
          <div role="alert" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
            <span>{errorMsg}</span>
          </div>
        )}

        {scanning ? (
          <div className="flex min-h-[140px] items-center justify-center gap-2 text-sm" style={{ color: 'var(--text-secondary)' }}>
            <Loader2 size={16} className="animate-spin" aria-hidden="true" />
            <span>正在扫描存量资产与 PNG 提示词元数据…</span>
          </div>
        ) : result ? (
          <>
            <dl className="cms-card-inset m-0 grid grid-cols-3 gap-3 p-3.5 text-xs">
              <div>
                <dt style={{ color: 'var(--text-muted)' }}>已扫描未标记项</dt>
                <dd className="m-0 mt-0.5 font-mono-data text-base font-semibold" style={{ color: 'var(--text-primary)' }}>{result.scanned_count}</dd>
              </div>
              <div>
                <dt style={{ color: 'var(--text-muted)' }}>命中疑似 NSFW</dt>
                <dd className="m-0 mt-0.5 font-mono-data text-base font-semibold" style={{ color: pendingCount > 0 ? 'var(--danger-text)' : 'var(--success-text)' }}>{pendingCount}</dd>
              </div>
              <div>
                <dt style={{ color: 'var(--text-muted)' }}>已跳过人工覆盖</dt>
                <dd className="m-0 mt-0.5 font-mono-data text-base font-semibold" style={{ color: 'var(--text-secondary)' }}>{result.skipped_manual_count}</dd>
              </div>
            </dl>

            {pendingCount === 0 ? (
              <div className="flex items-center gap-2 rounded-xl border p-4 text-xs" style={{ borderColor: 'var(--success-border)', backgroundColor: 'var(--success-bg)', color: 'var(--success-text)' }}>
                <ShieldCheck size={16} aria-hidden="true" />
                <span>未发现新增命中 NSFW 规则的存量资产。</span>
              </div>
            ) : (
              <div className="max-h-64 space-y-1.5 overflow-y-auto rounded-xl border p-2.5" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-tray)' }}>
                {result.matches.map((m) => (
                  <div key={m.asset_id} className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
                    <div className="min-w-0">
                      <div className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{m.title}</div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-1">
                        <span className="cms-badge cms-badge-neutral text-[10px]">来源：{m.source}</span>
                        {m.matched_terms.map((term) => (
                          <span key={term} className="cms-badge cms-badge-danger font-mono-data text-[10px]">{term}</span>
                        ))}
                      </div>
                    </div>
                    <Check size={14} className="shrink-0" style={{ color: 'var(--danger-text)' }} aria-hidden="true" />
                  </div>
                ))}
              </div>
            )}
          </>
        ) : null}
      </div>
    </ModalSheet>
  );
}
