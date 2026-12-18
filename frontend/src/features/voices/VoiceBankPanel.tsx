import { useMemo, useState, type FormEvent } from 'react';
import {
  BookmarkPlus, Cpu, Mic, Pencil, Play, Plus, Search, Sparkles, Trash2, Volume2,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import { ModalSheet } from '../../components/ui/ModalSheet';
import type { StudioAssetDTO, VoiceProfileDTO, VoiceType } from '../../types/api';

const VOICE_TYPE_LABELS: Record<VoiceType, string> = {
  cloned: '克隆音色',
  designed: '文生音色',
  finetuned: 'LoRA 微调',
  preset_alias: '参数预设',
};

export interface VoiceBankPanelProps {
  voices: VoiceProfileDTO[];
  audioAssets: StudioAssetDTO[];
  isViewer: boolean;
  onChanged: () => void | Promise<void>;
  onUseInBench: (voiceId: string) => void;
  onStartFinetune: (voiceId: string) => void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

export function VoiceBankPanel({
  voices, audioAssets, isViewer, onChanged, onUseInBench, onStartFinetune, onNotify,
}: VoiceBankPanelProps) {
  const [search, setSearch] = useState('');
  const [typeFilter, setTypeFilter] = useState<'all' | VoiceType>('all');
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [previewAudioUrl, setPreviewAudioUrl] = useState<Record<string, string>>({});

  // Create / Edit Modal
  const [modalOpen, setModalOpen] = useState(false);
  const [editing, setEditing] = useState<VoiceProfileDTO | null>(null);
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [voiceType, setVoiceType] = useState<VoiceType>('cloned');
  const [modelId, setModelId] = useState('qwen3-tts');
  const [language, setLanguage] = useState('en');
  const [refAssetId, setRefAssetId] = useState('');
  const [refText, setRefText] = useState('');
  const [designPrompt, setDesignPrompt] = useState('');
  const [defaultSpeed, setDefaultSpeed] = useState('1.0');
  const [defaultInstruct, setDefaultInstruct] = useState('');
  const [saving, setSaving] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<VoiceProfileDTO | null>(null);
  const [deleting, setDeleting] = useState(false);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return voices.filter((v) => {
      if (typeFilter !== 'all' && v.voice_type !== typeFilter) return false;
      if (!q) return true;
      return (
        v.name.toLowerCase().includes(q)
        || v.id.toLowerCase().includes(q)
        || v.description.toLowerCase().includes(q)
        || v.language.toLowerCase().includes(q)
        || v.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [voices, search, typeFilter]);

  const openCreateModal = () => {
    setEditing(null);
    setName('');
    setDescription('');
    setVoiceType('cloned');
    setModelId('qwen3-tts');
    setLanguage('en');
    setRefAssetId(audioAssets[0]?.id ?? '');
    setRefText('');
    setDesignPrompt('');
    setDefaultSpeed('1.0');
    setDefaultInstruct('');
    setModalOpen(true);
  };

  const openEditModal = (v: VoiceProfileDTO) => {
    setEditing(v);
    setName(v.name);
    setDescription(v.description);
    setVoiceType(v.voice_type);
    setModelId(v.model_id);
    setLanguage(v.language);
    setRefAssetId(v.reference_asset_id ?? '');
    setRefText(v.reference_text ?? '');
    setDesignPrompt(v.design_prompt ?? '');
    setDefaultSpeed(String(v.default_params.speed ?? 1.0));
    setDefaultInstruct(String(v.default_params.instruct ?? ''));
    setModalOpen(true);
  };

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    if (saving || !name.trim()) return;
    setSaving(true);
    try {
      const params: Record<string, unknown> = editing ? { ...editing.default_params } : {};
      params.speed = Number(defaultSpeed) || 1.0;
      if (defaultInstruct.trim()) params.instruct = defaultInstruct.trim();
      else delete params.instruct;
      if (editing) {
        await adminClient.updateVoice(editing.id, {
          name: name.trim(),
          description: description.trim(),
          model_id: modelId,
          language,
          reference_asset_id: refAssetId || null,
          reference_text: refText.trim() || null,
          design_prompt: designPrompt.trim() || null,
          default_params: params,
        });
        onNotify('success', `已更新音色档案「${name.trim()}」。`);
      } else {
        await adminClient.createVoice({
          name: name.trim(),
          description: description.trim(),
          voice_type: voiceType,
          model_id: modelId,
          language,
          languages: language !== 'auto' ? [language] : [],
          reference_asset_id: refAssetId || null,
          reference_text: refText.trim() || null,
          design_prompt: designPrompt.trim() || null,
          default_params: params,
          tags: [voiceType, language],
        });
        onNotify('success', `已新建音色档案「${name.trim()}」。`);
      }
      setModalOpen(false);
      await onChanged();
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '保存音色档案失败');
    } finally {
      setSaving(false);
    }
  };

  const handleQuickAudition = async (v: VoiceProfileDTO) => {
    if (playingId === v.id) return;
    setPlayingId(v.id);
    try {
      const sampleByLang: Record<string, string> = {
        es: 'Hola, esta es una prueba rápida de mi perfil de voz personalizado.',
        de: 'Hallo, dies ist eine kurze Hörprobe meiner personalisierten Stimme.',
        fr: 'Bonjour, ceci est un rapide essai de ma voix personnalisée.',
        pt: 'Olá, este é um teste rápido da minha voz personalizada.',
        zh: '你好，这是一段自定义音色档案的快捷试听示例。',
      };
      const res = await adminClient.previewVoice(v.id, {
        text: sampleByLang[v.language] ?? 'Hello, this is a quick audition of my custom saved voice profile.',
        language: v.language,
        save_as_preview: true,
      });
      setPreviewAudioUrl((prev) => ({ ...prev, [v.id]: res.asset.content_url }));
      await onChanged();
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '试听合成失败（请确认对应 TTS 运行时已就绪）');
    } finally {
      setPlayingId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      await adminClient.deleteVoice(deleteTarget.id);
      onNotify('success', `已删除音色「${deleteTarget.name}」。`);
      setDeleteTarget(null);
      await onChanged();
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '删除失败');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <section className="cms-tray min-w-0" data-testid="voice-bank-panel">
      <div className="cms-tray-header flex-wrap gap-2">
        <span className="inline-flex items-center gap-2">
          <BookmarkPlus size={15} strokeWidth={1.85} aria-hidden="true" />
          <span>我的持久化音色库</span>
          <span className="cms-badge cms-badge-neutral font-mono-data">{voices.length}</span>
        </span>
        {!isViewer && (
          <button
            type="button"
            className="cms-btn cms-btn-primary cms-btn-sm"
            onClick={openCreateModal}
            data-testid="voice-bank-create-btn"
          >
            <Plus size={14} aria-hidden="true" />
            <span>新建音色档案</span>
          </button>
        )}
      </div>

      <div className="cms-tray-inner space-y-4">
        {/* Search & Type Filter */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="relative min-w-[200px] flex-1">
            <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
            <input
              type="search"
              aria-label="搜索音色档案"
              className="cms-input pl-8 text-xs"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="按名称、ID (voc_*)、语种或标签搜索…"
            />
          </div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="按音色类型筛选">
            {([['all', '全部'], ['cloned', '克隆'], ['designed', '文生设计'], ['finetuned', 'LoRA 微调']] as const).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                aria-pressed={typeFilter === val}
                className={typeFilter === val ? 'cms-btn cms-btn-primary cms-btn-sm' : 'cms-btn cms-btn-secondary cms-btn-sm'}
                onClick={() => setTypeFilter(val)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Voice Cards */}
        {filtered.length === 0 ? (
          <div className="cms-card-inset flex flex-col items-center justify-center gap-2 py-12 text-center">
            <Mic size={26} strokeWidth={1.5} style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
            <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>暂无自定义音色档案</p>
            <p className="m-0 max-w-md text-xs" style={{ color: 'var(--text-muted)' }}>
              在「配音与克隆台」上传一段 3–15 秒人声或用自然语言捏出音色后点击保存，即可生成 <code className="font-mono-data">voc_*</code> 音色 ID，在工作流与 OpenAI API 中无限复用。
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {filtered.map((v) => {
              const audioUrl = previewAudioUrl[v.id] ?? v.preview_asset_url ?? v.reference_asset_url;
              return (
                <article key={v.id} className="cms-card flex min-w-0 flex-col justify-between gap-3 p-4" data-testid={`voice-card-${v.id}`}>
                  <div className="space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h3 className="m-0 truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{v.name}</h3>
                        <p className="font-mono-data m-0 truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>{v.id} · {v.model_id}</p>
                      </div>
                      <span className={`cms-badge shrink-0 ${v.lora_status === 'ready' ? 'cms-badge-success' : v.lora_status === 'training' ? 'cms-badge-warning' : 'cms-badge-neutral'}`}>
                        {v.lora_status === 'ready' ? 'LoRA 就绪' : v.lora_status === 'training' ? '微调中' : VOICE_TYPE_LABELS[v.voice_type]}
                      </span>
                    </div>
                    {v.description && (
                      <p className="m-0 line-clamp-2 text-xs" style={{ color: 'var(--text-secondary)' }}>{v.description}</p>
                    )}
                    <div className="flex flex-wrap gap-1.5 text-[11px]">
                      <span className="cms-badge cms-badge-info font-mono-data">{v.language.toUpperCase()}</span>
                      {v.lora_size_bytes > 0 && (
                        <span className="cms-badge cms-badge-neutral font-mono-data">
                          {(v.lora_size_bytes / 1024 / 1024).toFixed(1)} MB LoRA
                        </span>
                      )}
                      {v.reference_text && <span className="cms-badge cms-badge-neutral">含 ICL 转写</span>}
                    </div>
                    {audioUrl && <audio controls src={audioUrl} className="mt-1 h-9 w-full" />}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 border-t pt-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" onClick={() => onUseInBench(v.id)}>
                      <Volume2 size={12} aria-hidden="true" />
                      <span>去配音</span>
                    </button>
                    {!isViewer && (
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm"
                        disabled={playingId === v.id}
                        onClick={() => void handleQuickAudition(v)}
                      >
                        <Play size={12} aria-hidden="true" />
                        <span>{playingId === v.id ? '合成中…' : '试听'}</span>
                      </button>
                    )}
                    {!isViewer && (
                      <>
                        <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => onStartFinetune(v.id)}>
                          <Cpu size={12} aria-hidden="true" />
                          <span>LoRA 微调</span>
                        </button>
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="编辑音色" onClick={() => openEditModal(v)}>
                          <Pencil size={12} aria-hidden="true" />
                        </button>
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" aria-label="删除音色" onClick={() => setDeleteTarget(v)}>
                          <Trash2 size={12} aria-hidden="true" />
                        </button>
                      </>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>

      {/* Create / Edit Voice Modal */}
      <ModalSheet
        open={modalOpen}
        busy={saving}
        onClose={() => { if (!saving) setModalOpen(false); }}
        title={editing ? `编辑音色档案 · ${editing.name}` : '新建持久化音色档案'}
        subtitle="保存后可在多语种配音台、工作流与 /v1/audio/speech 中按 voc_* ID 直接调用。"
      >
        <form onSubmit={(e) => void handleSave(e)} className="space-y-3.5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-name" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>音色名称 *</label>
              <input id="vb-name" required className="cms-input text-xs" value={name} onChange={(e) => setName(e.target.value)} placeholder="如：西班牙语品牌女声" />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-type" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>音色类型</label>
              <select id="vb-type" disabled={Boolean(editing)} className="cms-select text-xs" value={voiceType} onChange={(e) => setVoiceType(e.target.value as VoiceType)}>
                <option value="cloned">声音克隆档案 (Cloned)</option>
                <option value="designed">文生定制音色 (Designed)</option>
                <option value="preset_alias">原生调优预设 (Preset Alias)</option>
              </select>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-model" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>首选引擎</label>
              <select id="vb-model" className="cms-select text-xs" value={modelId} onChange={(e) => setModelId(e.target.value)}>
                <option value="qwen3-tts">Qwen3-TTS 1.7B (10 语种/LoRA)</option>
                <option value="voxcpm2">VoxCPM2 2B (48kHz/30 语种/LoRA)</option>
                <option value="omnivoice">OmniVoice 0.6B (600+ 语种)</option>
                <option value="kokoro-82m">Kokoro 82M (轻量原生)</option>
              </select>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-lang" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>主要语种</label>
              <select id="vb-lang" className="cms-select text-xs" value={language} onChange={(e) => setLanguage(e.target.value)}>
                <option value="auto">自动 (Auto)</option>
                <option value="en">英语 (EN)</option>
                <option value="es">西班牙语 (ES)</option>
                <option value="de">德语 (DE)</option>
                <option value="fr">法语 (FR)</option>
                <option value="pt">葡萄牙语 (PT)</option>
                <option value="zh">中文 (ZH)</option>
                <option value="ja">日语 (JA)</option>
                <option value="ko">韩语 (KO)</option>
              </select>
            </div>
          </div>
          {(voiceType === 'cloned' || voiceType === 'finetuned' || editing?.reference_asset_id) && (
            <>
              <div className="flex flex-col gap-1">
                <label htmlFor="vb-ref-asset" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>绑定参考音频资产</label>
                <select id="vb-ref-asset" className="cms-select text-xs" value={refAssetId} onChange={(e) => setRefAssetId(e.target.value)}>
                  <option value="">请选择音频资产…</option>
                  {audioAssets.map((a) => <option key={a.id} value={a.id}>{a.title || a.filename}</option>)}
                </select>
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor="vb-ref-text" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>参考音频转写文本</label>
                <input id="vb-ref-text" className="cms-input text-xs" value={refText} onChange={(e) => setRefText(e.target.value)} placeholder="参考音频原话（用于高保真 ICL 克隆）" />
              </div>
            </>
          )}
          {voiceType === 'designed' && (
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-design" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>音色人设描述 *</label>
              <textarea id="vb-design" rows={3} className="cms-input cms-textarea text-xs" value={designPrompt} onChange={(e) => setDesignPrompt(e.target.value)} placeholder="描述目标声音的性别、年龄、口音、音色质感与情绪…" />
            </div>
          )}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-speed" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>默认语速</label>
              <input id="vb-speed" type="number" step="0.05" min="0.5" max="2.0" className="cms-input font-mono-data text-xs" value={defaultSpeed} onChange={(e) => setDefaultSpeed(e.target.value)} />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="vb-instruct" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>默认风格指令</label>
              <input id="vb-instruct" className="cms-input text-xs" value={defaultInstruct} onChange={(e) => setDefaultInstruct(e.target.value)} placeholder="可选默认情绪/播报风格" />
            </div>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="vb-desc" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>备注说明</label>
            <input id="vb-desc" className="cms-input text-xs" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="用途备注（如：海外短视频德语主配音）" />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={saving} onClick={() => setModalOpen(false)}>取消</button>
            <button type="submit" className="cms-btn cms-btn-primary cms-btn-sm" disabled={saving || !name.trim()}>
              <Sparkles size={13} aria-hidden="true" />
              <span>{saving ? '保存中…' : '保存音色'}</span>
            </button>
          </div>
        </form>
      </ModalSheet>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="确认删除音色档案？"
        confirmLabel="确认删除"
        variant="danger"
        busy={deleting}
        onClose={() => setDeleteTarget(null)}
        onConfirm={() => void handleConfirmDelete()}
      >
        删除「<strong>{deleteTarget?.name ?? ''}</strong>」(<code className="font-mono-data">{deleteTarget?.id ?? ''}</code>) 将同时移除关联的 VPS 本地 LoRA 归档文件。
      </ConfirmDialog>
    </section>
  );
}
