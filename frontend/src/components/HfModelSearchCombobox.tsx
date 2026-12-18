import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { Check, Download, Heart, Loader2, Plus, Search, ShieldAlert, X } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type { CatalogResponseDTO, GpuType, HfModelSearchItemDTO, JobKind, ModelSpecDTO } from '../types/api';

export interface HfModelSearchComboboxProps {
  canManageCatalog: boolean;
  existingModelIds: string[];
  submitLabel?: string;
  onModelImported: (catalog: CatalogResponseDTO, importedSpec: ModelSpecDTO) => void;
}

const GPU_VRAM: Array<[GpuType, number]> = [['T4', 15], ['L4', 22.5], ['A100', 40], ['H100', 80], ['G4', 96]];
const inferGpus = (vram: number): GpuType[] => GPU_VRAM.filter(([, v]) => v >= vram).map(([g]) => g);
const slugify = (raw: string) => {
  const base = raw.trim().includes('/') ? raw.trim().split('/', 2)[1] : raw.trim();
  const s = base.toLowerCase().replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/-{2,}/g, '-').replace(/^[._-]+|[._-]+$/g, '').slice(0, 64).replace(/[._-]+$/g, '');
  return s.length >= 2 ? s : 'custom-hf-model';
};
const fmtCount = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n));
const engineForKind = (k: JobKind): 'comfyui' | 'tts' | 'llm' => (k === 'chat' ? 'llm' : k === 'audio' ? 'tts' : 'comfyui');
const defaultParams = (k: JobKind): Record<string, unknown> =>
  k === 'chat' ? { temperature: 0.7, max_tokens: 1024 } : k === 'audio' ? { voice: 'default', response_format: 'wav' } : k === 'video' ? { duration_sec: 5, fps: 16, size: '832x480' } : { width: 1024, height: 1024, steps: 24 };

export function HfModelSearchCombobox({ canManageCatalog, existingModelIds, submitLabel = '加入模型目录', onModelImported }: HfModelSearchComboboxProps) {
  const inputId = useId();
  const hintId = useId();
  const listboxId = useId();
  const optPrefix = useId();
  const containerRef = useRef<HTMLDivElement>(null);
  const listboxRef = useRef<HTMLUListElement>(null);

  const [query, setQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<HfModelSearchItemDTO[]>([]);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const [announcement, setAnnouncement] = useState('');
  const [draft, setDraft] = useState<ModelSpecDTO | null>(null);
  const [savingDraft, setSavingDraft] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null);

  const trimmedQuery = query.trim();
  const existingIdSet = useMemo(() => new Set(existingModelIds), [existingModelIds]);
  const isListboxOpen = dropdownOpen && trimmedQuery.length >= 2;
  const totalOptions = trimmedQuery.length >= 2 ? results.length + 1 : 0;

  useEffect(() => {
    if (!dropdownOpen) return;
    const onDown = (e: PointerEvent) => { if (containerRef.current && !containerRef.current.contains(e.target as Node)) setDropdownOpen(false); };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [dropdownOpen]);

  useEffect(() => {
    if (isListboxOpen && activeIndex >= 0) listboxRef.current?.querySelector<HTMLElement>(`[id="${CSS.escape(`${optPrefix}-${activeIndex}`)}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex, isListboxOpen, optPrefix]);

  useEffect(() => {
    if (trimmedQuery.length < 2) {
      setResults([]); setSearching(false); setSearchError(null); setActiveIndex(-1);
      if (!trimmedQuery) { setDropdownOpen(false); setAnnouncement(''); }
      return;
    }
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setSearching(true);
      setSearchError(null);
      void adminClient.searchHfModels(trimmedQuery, { limit: 8, signal: ctrl.signal })
        .then((res) => {
          if (ctrl.signal.aborted) return;
          setResults(res.items); setDropdownOpen(true); setActiveIndex(0);
          setAnnouncement(res.items.length > 0 ? `已匹配 ${res.items.length} 个模型` : '未精确匹配，可手动创建');
        })
        .catch((err: unknown) => {
          if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return;
          const msg = err instanceof AdminApiError ? err.message : 'Hugging Face 搜索暂不可用，可使用手动输入创建模型。';
          setResults([]); setSearchError(msg); setDropdownOpen(true); setActiveIndex(0); setAnnouncement(msg);
        })
        .finally(() => { if (!ctrl.signal.aborted) setSearching(false); });
    }, 300);
    return () => { window.clearTimeout(timer); ctrl.abort(); };
  }, [trimmedQuery]);

  const selectItem = (item: HfModelSearchItemDTO) => { setDraft({ ...item.suggested_spec }); setSaveError(null); setSaveSuccess(null); setDropdownOpen(false); };
  const selectManual = () => {
    const repo = trimmedQuery, lower = repo.toLowerCase();
    const kind: JobKind = /tts|audio|voice|kokoro|cosyvoice|indextts|sovits/.test(lower)
      ? 'audio'
      : /video|wan2|hunyuanvideo|ltx|cogvideo/.test(lower)
        ? 'video'
        : /flux|sdxl|qwen-image|z-image|diffusers/.test(lower)
          ? 'image'
          : /deepseek|qwen3|qwen2\.5|gemma|llama|mistral|mixtral|phi-4|glm|instruct|chat|llm|-vl-|coder/.test(lower)
            ? 'chat'
            : 'image';
    const vram = kind === 'audio' ? 6.0 : kind === 'video' ? 16.0 : 12.0;
    setDraft({
      id: slugify(repo), display_name: repo.includes('/') ? repo.split('/', 2)[1] : repo, kind,
      engine: engineForKind(kind), precision: lower.includes('gguf') ? 'GGUF Q4' : 'BF16 / FP16',
      vram_gb: vram, cold_start_eta_sec: kind === 'audio' ? 45 : kind === 'video' ? 105 : kind === 'chat' ? 65 : 75,
      compatible_gpus: inferGpus(vram), license_name: 'Check Repo License', license_tier: 'permissive',
      license_warning: null, description: `自定义模型 ${repo}`, default_params: defaultParams(kind),
      source: 'custom', hf_repo: repo.includes('/') ? repo : null, release_date: null, tags: [],
    });
    setSaveError(null); setSaveSuccess(null); setDropdownOpen(false);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing) return;
    if (e.key === 'ArrowDown' && totalOptions > 0) { e.preventDefault(); setDropdownOpen(true); setActiveIndex((p) => (p + 1 >= totalOptions ? 0 : p + 1)); }
    else if (e.key === 'ArrowUp' && totalOptions > 0) { e.preventDefault(); setDropdownOpen(true); setActiveIndex((p) => (p <= 0 ? totalOptions - 1 : p - 1)); }
    else if (e.key === 'Enter') {
      e.preventDefault(); e.stopPropagation();
      if (isListboxOpen && totalOptions > 0) {
        const idx = activeIndex >= 0 ? activeIndex : 0;
        if (idx < results.length) selectItem(results[idx]); else selectManual();
      }
    } else if (e.key === 'Escape' && dropdownOpen) { e.preventDefault(); e.stopPropagation(); setDropdownOpen(false); }
  };

  const handleConfirmImport = async () => {
    if (!draft || !canManageCatalog || savingDraft) return;
    const cleanedId = draft.id.trim();
    if (!/^[a-zA-Z0-9._-]{2,64}$/.test(cleanedId)) return setSaveError('模型 ID 仅允许 2-64 位字母、数字、点、下划线或连字符。');
    if (!Number.isFinite(draft.vram_gb) || draft.vram_gb <= 0) return setSaveError('预估显存 (GB) 必须大于 0。');
    const resolvedGpus = draft.compatible_gpus.length > 0 ? draft.compatible_gpus : inferGpus(draft.vram_gb);
    if (resolvedGpus.length === 0) return setSaveError('预估显存超过 Colab 单卡上限（96 GB），请先调整为实际可运行显存（≤96 GB）后再导入。');
    const payload: ModelSpecDTO = {
      ...draft, id: cleanedId, display_name: draft.display_name.trim() || cleanedId,
      hf_repo: draft.hf_repo?.trim() || null,
      compatible_gpus: resolvedGpus, source: 'custom',
    };
    setSavingDraft(true); setSaveError(null); setSaveSuccess(null);
    try {
      const res = await adminClient.importCatalogModels([payload]);
      setSaveSuccess(`已导入 ${payload.display_name}（${payload.id}）`);
      setAnnouncement(`已成功将 ${payload.display_name} 加入模型目录`);
      setDraft(null); setQuery(''); setResults([]);
      onModelImported(res.catalog, payload);
    } catch (err) {
      const msg = err instanceof AdminApiError ? err.message : '导入模型目录失败，请检查表单参数后重试。';
      setSaveError(msg); setAnnouncement(msg);
    } finally {
      setSavingDraft(false);
    }
  };

  return (
    <div ref={containerRef} className="cms-card-inset relative p-3">
      <div className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor={inputId} className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
            <Search size={14} strokeWidth={1.75} aria-hidden="true" /><span>搜索 Hugging Face 开源模型并加入目录</span>
          </label>
          {searching && <span className="inline-flex items-center gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><Loader2 size={12} className="animate-spin" aria-hidden="true" />检索中…</span>}
        </div>
        <p id={hintId} className="m-0 text-xs" style={{ color: 'var(--text-secondary)' }}>输入至少 2 个字符（如 qwen3、deepseek、flux、wan2.2）实时匹配，支持方向键与回车选中。</p>
        <div className="relative">
          <input
            id={inputId} type="search" role="combobox" aria-autocomplete="list" aria-expanded={isListboxOpen} aria-controls={listboxId}
            aria-activedescendant={isListboxOpen && activeIndex >= 0 ? `${optPrefix}-${activeIndex}` : undefined} aria-describedby={hintId}
            autoComplete="off" autoCorrect="off" autoCapitalize="none" spellCheck={false} enterKeyHint="search"
            className="cms-input text-sm" placeholder="输入模型名或 HF 仓库关键词（owner/repo）…"
            value={query} onFocus={() => { if (trimmedQuery.length >= 2) setDropdownOpen(true); }}
            onChange={(e) => { setQuery(e.target.value); setSaveSuccess(null); }} onKeyDown={handleKeyDown}
          />
          {isListboxOpen && (
            <ul ref={listboxRef} id={listboxId} role="listbox" aria-label="Hugging Face 模型匹配列表" className="cms-scroll absolute inset-x-0 top-full z-30 m-0 mt-1.5 max-h-72 list-none overflow-y-auto rounded-lg p-1.5" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', boxShadow: 'var(--shadow-elevated)', overscrollBehavior: 'contain' }}>
              {searchError && <li role="presentation" className="mb-1.5 rounded-md px-2.5 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>{searchError}</li>}
              {results.map((item, idx) => {
                const active = idx === activeIndex;
                return (
                  <li key={item.repo_id} id={`${optPrefix}-${idx}`} role="option" aria-selected={active} className="flex min-h-[40px] cursor-pointer flex-col justify-center rounded-md px-2.5 py-1.5 text-xs" style={{ backgroundColor: active ? 'var(--accent-soft-bg)' : 'transparent', border: `1px solid ${active ? 'var(--accent)' : 'transparent'}` }} onMouseEnter={() => setActiveIndex(idx)} onMouseDown={(e) => { e.preventDefault(); selectItem(item); }}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono-data min-w-0 flex-1 truncate font-semibold" style={{ color: 'var(--text-primary)' }}>{item.repo_id}</span>
                      <div className="flex shrink-0 items-center gap-1">
                        {existingIdSet.has(item.suggested_spec.id) && <span className="cms-badge cms-badge-info">已在目录</span>}
                        {(item.suggested_spec.compatible_gpus.length === 0 || item.suggested_spec.vram_gb > 96) && <span className="cms-badge cms-badge-danger">超单卡显存</span>}
                        <span className="cms-badge cms-badge-neutral">{item.suggested_spec.kind}</span>
                        <span className="cms-badge cms-badge-neutral font-mono-data">{item.suggested_spec.engine}</span>
                        {item.gated && <span className="cms-badge cms-badge-danger"><ShieldAlert size={11} aria-hidden="true" />Gated</span>}
                      </div>
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-x-3 tabular-nums" style={{ color: 'var(--text-secondary)' }}>
                      <span>{item.suggested_spec.precision}</span><span>{item.suggested_spec.vram_gb} GB</span>
                      <span className="inline-flex items-center gap-1"><Download size={11} aria-hidden="true" />{fmtCount(item.downloads)}</span>
                      <span className="inline-flex items-center gap-1"><Heart size={11} aria-hidden="true" />{fmtCount(item.likes)}</span>
                    </div>
                  </li>
                );
              })}
              <li id={`${optPrefix}-${results.length}`} role="option" aria-selected={activeIndex === results.length} className="mt-1 flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium" style={{ backgroundColor: activeIndex === results.length ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)', border: `1px dashed ${activeIndex === results.length ? 'var(--accent)' : 'var(--border-subtle)'}`, color: 'var(--text-primary)' }} onMouseEnter={() => setActiveIndex(results.length)} onMouseDown={(e) => { e.preventDefault(); selectManual(); }}>
                <Plus size={14} className="shrink-0" aria-hidden="true" /><span className="truncate">手动按输入名创建自定义模型：{trimmedQuery}</span>
              </li>
            </ul>
          )}
        </div>
      </div>

      <p role="status" aria-live="polite" className="sr-only m-0">{announcement}</p>
      {saveSuccess && <div className="mt-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}><Check size={14} className="shrink-0" aria-hidden="true" /><span>{saveSuccess}</span></div>}

      {draft && (
        <div className="mt-3 space-y-2.5 rounded-lg p-3" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--accent)', boxShadow: 'var(--shadow-card)' }} onKeyDown={(e) => { if (!e.nativeEvent.isComposing && e.key === 'Enter' && e.target instanceof HTMLInputElement) { e.preventDefault(); e.stopPropagation(); if (canManageCatalog && !savingDraft) void handleConfirmImport(); } }}>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>核对并确认导入模型配置</span>
            <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="取消当前候选模型" onClick={() => { setDraft(null); setSaveError(null); }}><X size={14} aria-hidden="true" /></button>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>模型 ID</span><input type="text" className="cms-input font-mono-data text-xs" value={draft.id} onChange={(e) => { setSaveError(null); setDraft((d) => d ? { ...d, id: e.target.value } : d); }} /></label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>HF 仓库 (owner/repo)</span><input type="text" className="cms-input font-mono-data text-xs" value={draft.hf_repo ?? ''} onChange={(e) => setDraft((d) => d ? { ...d, hf_repo: e.target.value } : d)} /></label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>展示名称</span><input type="text" className="cms-input text-xs" value={draft.display_name} onChange={(e) => setDraft((d) => d ? { ...d, display_name: e.target.value } : d)} /></label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>任务类型</span>
              <select className="cms-select text-xs" value={draft.kind} onChange={(e) => { const k = e.target.value as JobKind; setDraft((d) => d ? { ...d, kind: k, engine: engineForKind(k), default_params: defaultParams(k) } : d); }}>
                <option value="chat">chat (对话 / LLM)</option>
                <option value="image">image (图像)</option>
                <option value="video">video (视频)</option>
                <option value="audio">audio (语音/TTS)</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>推理引擎</span>
              <select className="cms-select text-xs" value={draft.engine} onChange={(e) => setDraft((d) => d ? { ...d, engine: e.target.value as 'comfyui' | 'tts' | 'llm' } : d)}>
                <option value="llm">llm</option>
                <option value="comfyui">comfyui</option>
                <option value="tts">tts</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>精度与量化</span><input type="text" className="cms-input text-xs" value={draft.precision} onChange={(e) => setDraft((d) => d ? { ...d, precision: e.target.value } : d)} /></label>
            <label className="flex flex-col gap-1 text-xs" style={{ color: 'var(--text-secondary)' }}><span>预估显存 (GB)</span>
              <input type="number" min={0.1} max={2000} step="any" className="cms-input tabular-nums text-xs" value={draft.vram_gb} onChange={(e) => { setSaveError(null); const v = Number(e.target.value); setDraft((d) => d ? { ...d, vram_gb: Number.isFinite(v) ? v : d.vram_gb, compatible_gpus: Number.isFinite(v) && v > 0 ? inferGpus(v) : d.compatible_gpus } : d); }} />
            </label>
            <div className="flex flex-wrap items-center gap-1 self-end pb-1 text-xs sm:col-span-2">
              <span style={{ color: 'var(--text-secondary)' }}>兼容 GPU：</span>
              {draft.compatible_gpus.length > 0
                ? draft.compatible_gpus.map((g) => <span key={g} className="cms-badge cms-badge-neutral font-mono-data">{g}</span>)
                : <span className="cms-badge cms-badge-danger">超出单卡上限 (&gt;96 GB)</span>}
            </div>
          </div>
          {draft.compatible_gpus.length === 0 && (
            <div role="alert" className="rounded-md px-3 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
              当前预估显存（{draft.vram_gb} GB）超过 Colab 单卡最大容量（G4 96 GB），无法单卡直接运行；若实际使用更低量化或分片，请先将预估显存调整至 ≤96 GB 后再导入。
            </div>
          )}
          {!canManageCatalog && <p className="m-0 text-xs" style={{ color: 'var(--warning-text)' }}>需要 settings:manage 权限才能将新模型写入目录。</p>}
          {saveError && <div role="alert" className="rounded-md px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>{saveError}</div>}
          <div className="flex justify-end">
            <button type="button" className="cms-btn cms-btn-primary w-full text-xs sm:w-auto" disabled={!canManageCatalog || savingDraft || draft.compatible_gpus.length === 0} data-testid="hf-import-confirm-btn" onClick={() => void handleConfirmImport()}>
              <Plus size={14} aria-hidden="true" /><span>{savingDraft ? '写入目录中…' : submitLabel}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
