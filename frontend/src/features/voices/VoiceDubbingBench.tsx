import { useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from 'react';
import {
  AlertCircle, BookmarkPlus, Check, Copy, Download, FolderOpen, Globe, Loader2,
  Mic, Plus, Rocket, Scissors, SlidersHorizontal, Sparkles, Trash2, Upload, Volume2, Wand2,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { GatewayApiError, gatewayClient } from '../../api/gatewayClient';
import type {
  CatalogResponseDTO, ModelSpecDTO, RuntimeDTO, StudioAssetDTO,
  VoiceCatalogResponseDTO, VoiceProfileDTO,
} from '../../types/api';

type BenchMode = 'speech' | 'clone' | 'design';

interface DesignPreset {
  id: string;
  label: string;
  lang: string;
  description: string;
  sampleText: string;
}

const DESIGN_PRESETS: ReadonlyArray<DesignPreset> = [
  {
    id: 'en-doc',
    label: 'EN 纪录片男声',
    lang: 'en',
    description: 'Warm, authoritative middle-aged male documentary narrator with deep magnetic baritone, calm pacing, studio microphone clarity.',
    sampleText: 'Across five continents, a new wave of open multilingual voice models is reshaping how stories travel around the world.',
  },
  {
    id: 'es-host',
    label: 'ES 温暖西语主播',
    lang: 'es',
    description: 'Young adult female Spanish podcast host, clear Madrid accent, warm and engaging tone with natural conversational rhythm.',
    sampleText: '¡Bienvenidos de nuevo! Hoy probamos la síntesis de voz multilingüe y la clonación profesional en tiempo real.',
  },
  {
    id: 'de-anchor',
    label: 'DE 柏林沉稳播音',
    lang: 'de',
    description: 'Clear, articulate German male news anchor in his late thirties, steady baritone, crisp pronunciation, studio broadcast quality.',
    sampleText: 'Guten Abend und herzlich willkommen. Heute präsentieren wir hochpräzise Sprachsynthese für internationale Produktionen.',
  },
  {
    id: 'fr-cinema',
    label: 'FR 法语电影旁白',
    lang: 'fr',
    description: 'Expressive French female narrator, soft Parisian timbre, intimate and cinematic delivery with gentle warmth.',
    sampleText: 'Bonsoir à tous. Chaque voix porte une couleur unique, capable de donner vie à une histoire en quelques secondes.',
  },
  {
    id: 'pt-energetic',
    label: 'PT 葡语活力解说',
    lang: 'pt',
    description: 'Energetic Brazilian Portuguese male creator, bright midrange, friendly enthusiastic pacing ideal for product demos.',
    sampleText: 'Olá pessoal! Hoje vamos explorar como criar e ajustar vozes personalizadas com qualidade de estúdio.',
  },
  {
    id: 'zh-story',
    label: 'ZH 磁性中文旁白',
    lang: 'zh',
    description: '沉稳富有磁性的成年男性中文配音员，语速平稳，吐字清晰，带有温暖从容的纪录片叙事质感。',
    sampleText: '欢迎来到多语种语音与音色工坊，在这里你可以完成原生配音、跨语种声音克隆与定制音色微调。',
  },
];

const QUICK_LANGUAGES = [
  { code: 'auto', label: '自动' },
  { code: 'en', label: 'EN 英语' },
  { code: 'es', label: 'ES 西语' },
  { code: 'de', label: 'DE 德语' },
  { code: 'fr', label: 'FR 法语' },
  { code: 'pt', label: 'PT 葡语' },
  { code: 'zh', label: 'ZH 中文' },
  { code: 'ja', label: 'JA 日语' },
  { code: 'ko', label: 'KO 韩语' },
] as const;

export interface VoiceDubbingBenchProps {
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  voiceCatalog: VoiceCatalogResponseDTO | null;
  audioAssets: StudioAssetDTO[];
  initialVoiceId?: string | null;
  isViewer: boolean;
  canLaunch?: boolean;
  onVoiceCreated: (voice: VoiceProfileDTO) => void;
  onAssetCreated: () => void;
  onOpenExtract?: () => void;
  onLaunchTtsRuntime: (modelId?: string) => void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

export function VoiceDubbingBench({
  runtimes, catalog, voiceCatalog, audioAssets, initialVoiceId, isViewer, canLaunch = true,
  onVoiceCreated, onAssetCreated, onOpenExtract, onLaunchTtsRuntime, onNotify,
}: VoiceDubbingBenchProps) {
  const [mode, setMode] = useState<BenchMode>('speech');
  const [selectedModel, setSelectedModel] = useState('qwen3-tts');
  const [language, setLanguage] = useState('en');
  const [voiceId, setVoiceId] = useState('Ryan');
  const [text, setText] = useState(
    'Welcome to Colab Model Studio. Enjoy studio-grade multilingual dubbing across English, Spanish, German, French, and Portuguese.',
  );
  const [format, setFormat] = useState<'wav' | 'mp3'>('wav');
  const [speed, setSpeed] = useState(1.0);
  const [emotion, setEmotion] = useState('');
  const [instruct, setInstruct] = useState('');
  const [cfgValue, setCfgValue] = useState('2.0');
  const [steps, setSteps] = useState('16');
  const [loraScale, setLoraScale] = useState('0.7');
  const [pauseMs, setPauseMs] = useState('180');
  const [pronunciationRows, setPronunciationRows] = useState<Array<{ word: string; reading: string }>>([]);

  // Clone controls
  const [refFile, setRefFile] = useState<File | null>(null);
  const [refAssetId, setRefAssetId] = useState('');
  const [refText, setRefText] = useState('');
  const [xVectorOnly, setXVectorOnly] = useState(false);
  const [saveProfileName, setSaveProfileName] = useState('');

  // Voice Design controls
  const [designPrompt, setDesignPrompt] = useState(DESIGN_PRESETS[0].description);
  const [designVoiceName, setDesignVoiceName] = useState('');

  // Execution & result state
  const [submitting, setSubmitting] = useState(false);
  const [savingVoice, setSavingVoice] = useState(false);
  const [savingAsset, setSavingAsset] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [resultExt, setResultExt] = useState<'wav' | 'mp3'>('wav');
  const [resultLatencyMs, setResultLatencyMs] = useState<number | null>(null);
  const [resultAssetId, setResultAssetId] = useState<string | null>(null);
  const [copiedCurl, setCopiedCurl] = useState(false);

  const audioUrlRef = useRef<string | null>(null);
  const audioBlobRef = useRef<{ blob: Blob; contentType: string } | null>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const mountedRef = useRef(true);
  const consumedInitialVoiceRef = useRef<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
    };
  }, []);

  // Apply external voice selection from Voice Bank ("去配音") once per initialVoiceId
  useEffect(() => {
    if (!initialVoiceId || consumedInitialVoiceRef.current === initialVoiceId) return;
    const prof = voiceCatalog?.custom_voices.find((v) => v.id === initialVoiceId);
    if (!prof) return;
    consumedInitialVoiceRef.current = initialVoiceId;
    setMode('speech');
    setVoiceId(prof.id);
    if (prof.model_id) setSelectedModel(prof.model_id);
    if (prof.language) setLanguage(prof.language);
  }, [initialVoiceId, voiceCatalog]);

  const ttsModelOptions = useMemo(() => {
    const specs = (catalog?.models ?? []).filter((m) => m.kind === 'audio' || m.engine === 'tts');
    const readyByModel = new Map<string, RuntimeDTO>();
    for (const rt of runtimes) {
      if (rt.status !== 'ready') continue;
      for (const mid of rt.models) {
        if (!readyByModel.has(mid)) readyByModel.set(mid, rt);
      }
    }
    const list = specs.map((spec: ModelSpecDTO) => {
      const rt = readyByModel.get(spec.id);
      return {
        id: spec.id,
        label: spec.display_name,
        ready: Boolean(rt),
        gpu: rt?.gpu_type ?? null,
        vram: spec.vram_gb,
      };
    });
    // Sort ready models first, then Tier-1 multilingual engines
    const priority = new Map([['qwen3-tts', 0], ['voxcpm2', 1], ['omnivoice', 2], ['kokoro-82m', 3]]);
    return list.sort((a, b) => {
      if (a.ready !== b.ready) return a.ready ? -1 : 1;
      return (priority.get(a.id) ?? 99) - (priority.get(b.id) ?? 99);
    });
  }, [catalog, runtimes]);

  useEffect(() => {
    if (ttsModelOptions.length === 0) return;
    if (!ttsModelOptions.some((o) => o.id === selectedModel)) {
      setSelectedModel((ttsModelOptions.find((o) => o.ready) ?? ttsModelOptions[0]).id);
    }
  }, [ttsModelOptions, selectedModel]);

  const activeModelReady = useMemo(
    () => ttsModelOptions.some((o) => o.id === selectedModel && o.ready),
    [ttsModelOptions, selectedModel],
  );

  const customVoices = useMemo(() => voiceCatalog?.custom_voices ?? [], [voiceCatalog]);
  const nativeVoicesForModel = useMemo(() => {
    const all = voiceCatalog?.native_voices ?? [];
    const norm = selectedModel.toLowerCase().includes('voxcpm')
      ? 'voxcpm2'
      : selectedModel.toLowerCase().includes('omnivoice')
        ? 'omnivoice'
        : selectedModel.toLowerCase().includes('indextts')
          ? 'indextts-2.5'
          : selectedModel;
    const filtered = all.filter((v) => v.model === norm);
    return filtered.length > 0 ? filtered : all.slice(0, 12);
  }, [voiceCatalog, selectedModel]);

  const selectedCustomProfile = useMemo(
    () => customVoices.find((v) => v.id === voiceId) ?? null,
    [customVoices, voiceId],
  );

  // Reset incompatible native voiceId when switching TTS engine
  useEffect(() => {
    if (nativeVoicesForModel.length === 0) return;
    const isCustom = customVoices.some((v) => v.id === voiceId);
    const isNativeMatch = nativeVoicesForModel.some((v) => v.id === voiceId);
    if (!isCustom && !isNativeMatch) {
      setVoiceId(nativeVoicesForModel[0].id);
    }
  }, [selectedModel, nativeVoicesForModel, customVoices, voiceId]);

  const kokoroGermanWarn = selectedModel === 'kokoro-82m' && language === 'de';
  const kokoroCloneWarn = selectedModel === 'kokoro-82m' && (mode === 'clone' || mode === 'design');

  const clearResultAudio = () => {
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    audioBlobRef.current = null;
    setResultUrl(null);
    setResultAssetId(null);
    setResultLatencyMs(null);
  };

  const buildPronunciationMap = (): Record<string, string> | undefined => {
    const out: Record<string, string> = {};
    for (const row of pronunciationRows) {
      const w = row.word.trim();
      const r = row.reading.trim();
      if (w && r) out[w] = r;
    }
    return Object.keys(out).length > 0 ? out : undefined;
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    setRefFile(f);
    if (f) setRefAssetId('');
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (isViewer || submitting || !selectedModel || !text.trim()) return;
    setErrorMsg(null);
    clearResultAudio();
    setSubmitting(true);
    const t0 = performance.now();
    try {
      const pinyinOverrides = buildPronunciationMap();
      const cfgNum = cfgValue.trim() ? Number(cfgValue) : undefined;
      const stepsNum = steps.trim() ? Number(steps) : undefined;
      const loraNum = loraScale.trim() ? Number(loraScale) : undefined;
      const pauseNum = pauseMs.trim() ? Number(pauseMs) : undefined;

      const applyAudioResult = (blob: Blob, contentType: string) => {
        if (!mountedRef.current) return;
        if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
        const url = URL.createObjectURL(blob);
        audioUrlRef.current = url;
        audioBlobRef.current = { blob, contentType };
        setResultExt(format);
        setResultUrl(url);
        setResultLatencyMs(Math.max(1, Math.round(performance.now() - t0)));
      };

      if (mode === 'speech') {
        const res = await gatewayClient.synthesizeSpeech({
          model: selectedModel,
          input: text.trim(),
          voice: voiceId || 'default',
          language,
          response_format: format,
          speed,
          ...(instruct.trim() ? { instruct: instruct.trim() } : {}),
          ...(emotion.trim() ? { emotion: emotion.trim() } : {}),
          ...(pinyinOverrides ? { pinyin_overrides: pinyinOverrides } : {}),
          ...(cfgNum && Number.isFinite(cfgNum) ? { cfg_value: cfgNum } : {}),
          ...(stepsNum && Number.isFinite(stepsNum) ? { inference_timesteps: Math.round(stepsNum) } : {}),
          ...(loraNum !== undefined && Number.isFinite(loraNum) ? { lora_scale: loraNum } : {}),
          ...(pauseNum !== undefined && Number.isFinite(pauseNum) ? { pause_ms: Math.round(pauseNum) } : {}),
        });
        applyAudioResult(res.blob, res.contentType);
      } else if (mode === 'clone') {
        let audioPayload: File | Blob | null = refFile;
        let filename = refFile?.name ?? 'reference.wav';
        if (!audioPayload && refAssetId) {
          const asset = audioAssets.find((a) => a.id === refAssetId);
          if (!asset) throw new Error('所选参考音频资产不存在');
          const resp = await fetch(asset.content_url, { credentials: 'include' });
          if (!resp.ok) throw new Error(`读取参考音频资产失败 (HTTP ${resp.status})`);
          audioPayload = await resp.blob();
          filename = asset.filename;
        }
        if (!audioPayload) throw new Error('请先上传参考音频文件，或从媒资资产库选取一段 3–15 秒人声音频。');
        const res = await gatewayClient.cloneVoice({
          model: selectedModel,
          input: text.trim(),
          reference_audio: audioPayload,
          reference_filename: filename,
          reference_text: refText.trim() || undefined,
          language,
          response_format: format,
          speed,
          instruct: instruct.trim() || undefined,
          emotion: emotion.trim() || undefined,
          pinyin_overrides: pinyinOverrides,
          cfg_value: cfgNum && Number.isFinite(cfgNum) ? cfgNum : undefined,
          inference_timesteps: stepsNum && Number.isFinite(stepsNum) ? Math.round(stepsNum) : undefined,
          x_vector_only: xVectorOnly,
          pause_ms: pauseNum !== undefined && Number.isFinite(pauseNum) ? Math.round(pauseNum) : undefined,
        });
        applyAudioResult(res.blob, res.contentType);
      } else {
        if (!designPrompt.trim()) throw new Error('请填写音色人设描述（性别、年龄、音色质感、口音与情绪）。');
        const res = await gatewayClient.designVoice({
          model: selectedModel,
          input: text.trim(),
          voice_description: designPrompt.trim(),
          language,
          response_format: format,
          speed,
          cfg_value: cfgNum && Number.isFinite(cfgNum) ? cfgNum : undefined,
          inference_timesteps: stepsNum && Number.isFinite(stepsNum) ? Math.round(stepsNum) : undefined,
          pause_ms: pauseNum !== undefined && Number.isFinite(pauseNum) ? Math.round(pauseNum) : undefined,
        });
        applyAudioResult(res.blob, res.contentType);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      if (err instanceof GatewayApiError) {
        setErrorMsg(
          err.status === 503
            ? `${err.message}（请点击右上角启动该 TTS 模型实例）`
            : `${err.message} (${err.code})`,
        );
      } else {
        setErrorMsg(err instanceof Error ? err.message : '语音合成请求失败');
      }
    } finally {
      if (mountedRef.current) setSubmitting(false);
    }
  };

  const handleSaveOutputToAssets = async () => {
    if (savingAsset || !audioBlobRef.current) return;
    setSavingAsset(true);
    try {
      const { blob, contentType } = audioBlobRef.current;
      const saved = await adminClient.uploadAsset(
        new File([blob], `voice-${mode}-${language}.${resultExt}`, { type: contentType }),
        {
          title: `${mode === 'clone' ? '克隆配音' : mode === 'design' ? '文生音色' : '原生配音'} · ${text.trim().slice(0, 22)}`,
          category: 'voice_audio',
          tags: ['tts', mode, language, selectedModel],
        },
      );
      setResultAssetId(saved.id);
      onAssetCreated();
      onNotify('success', '已归档至媒资资产库（语音/音效分类）。');
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '归档资产失败');
    } finally {
      setSavingAsset(false);
    }
  };

  const handleSaveCloneAsVoiceProfile = async () => {
    if (isViewer || savingVoice) return;
    const vname = saveProfileName.trim() || `克隆音色-${language.toUpperCase()}`;
    setSavingVoice(true);
    try {
      let targetAssetId = refAssetId;
      if (!targetAssetId && refFile) {
        const up = await adminClient.uploadAsset(refFile, {
          title: `音色参考 · ${vname}`,
          category: 'voice_audio',
          tags: ['voice_reference', language],
        });
        targetAssetId = up.id;
        setRefAssetId(up.id);
        onAssetCreated();
      }
      if (!targetAssetId) throw new Error('请先上传或选取一段参考音频。');
      const created = await adminClient.createVoice({
        name: vname,
        description: refText.trim() ? `克隆参考文本：${refText.trim().slice(0, 120)}` : '零样本声音克隆档案',
        voice_type: 'cloned',
        model_id: selectedModel,
        language,
        languages: language !== 'auto' ? [language] : [],
        reference_asset_id: targetAssetId,
        reference_text: refText.trim() || null,
        default_params: {
          speed,
          ...(instruct.trim() ? { instruct: instruct.trim() } : {}),
          ...(emotion.trim() ? { emotion: emotion.trim() } : {}),
        },
        tags: ['cloned', language, selectedModel],
      });
      setSaveProfileName('');
      onVoiceCreated(created);
      onNotify('success', `音色档案「${created.name}」已保存（ID: ${created.id}），可在工作流与 OpenAI API 中直接调用。`);
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '保存音色档案失败');
    } finally {
      setSavingVoice(false);
    }
  };

  const handleLockDesignedVoice = async () => {
    if (isViewer || savingVoice || !designPrompt.trim() || !text.trim()) return;
    setSavingVoice(true);
    setErrorMsg(null);
    try {
      const res = await adminClient.designVoicePreview({
        model_id: selectedModel,
        text: text.trim(),
        voice_description: designPrompt.trim(),
        language,
        speed,
        response_format: format,
        save_as_voice: true,
        voice_name: designVoiceName.trim() || `文生音色-${language.toUpperCase()}`,
        voice_tags: ['voice_design', language, selectedModel],
      });
      clearResultAudio();
      setResultUrl(res.asset.content_url);
      setResultAssetId(res.asset.id);
      setResultLatencyMs(res.latency_ms);
      onAssetCreated();
      if (res.voice) {
        onVoiceCreated(res.voice);
        setDesignVoiceName('');
        onNotify('success', `已生成并锁定音色「${res.voice.name}」(${res.voice.id})，后续配音将自动复用此参考声纹确保一致性。`);
      }
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError || err instanceof Error ? err.message : '文生音色锁定失败');
    } finally {
      setSavingVoice(false);
    }
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229) {
      e.preventDefault();
      formRef.current?.requestSubmit();
    }
  };

  const handleCopyApiSnippet = () => {
    const esc = (s: string) => s.replace(/'/g, "'\\''");
    let cmd: string;
    if (mode === 'clone') {
      const parts = [
        `curl -X POST "${window.location.origin}/v1/audio/clone"`,
        '  -H "Authorization: Bearer sk-colab-YOUR_KEY"',
        `  -F 'model=${esc(selectedModel)}'`,
        `  -F 'input=${esc(text.trim())}'`,
        `  -F 'language=${esc(language)}'`,
        `  -F 'speed=${speed}'`,
        `  -F 'response_format=${format}'`,
        '  -F "reference_audio=@./reference.wav"',
      ];
      if (refText.trim()) parts.push(`  -F 'reference_text=${esc(refText.trim())}'`);
      if (instruct.trim()) parts.push(`  -F 'instruct=${esc(instruct.trim())}'`);
      if (xVectorOnly) parts.push("  -F 'x_vector_only=true'");
      cmd = `${parts.join(' \\\n')} \\\n  --output dub.${format}`;
    } else {
      const payload = mode === 'design'
        ? JSON.stringify({ model: selectedModel, input: text.trim(), voice_description: designPrompt.trim(), language, speed, response_format: format }, null, 2)
        : JSON.stringify({ model: selectedModel, input: text.trim(), voice: voiceId || 'default', language, speed, ...(instruct.trim() ? { instruct: instruct.trim() } : {}), response_format: format }, null, 2);
      const endpoint = mode === 'design' ? '/v1/audio/design' : '/v1/audio/speech';
      cmd = `curl -X POST "${window.location.origin}${endpoint}" \\\n  -H "Authorization: Bearer sk-colab-YOUR_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '${esc(payload)}' --output dub.${format}`;
    }
    void navigator.clipboard?.writeText(cmd).then(() => {
      setCopiedCurl(true);
      window.setTimeout(() => setCopiedCurl(false), 1800);
    });
  };

  return (
    <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-12" data-testid="voice-dubbing-bench">
      {/* Left 7/12: Controls Tray */}
      <section className="cms-tray min-w-0 lg:col-span-7">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Mic size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>多语种配音与音色定制台</span>
            {activeModelReady
              ? <span className="cms-badge cms-badge-success font-mono-data">引擎已就绪</span>
              : <span className="cms-badge cms-badge-warning">模型未启动</span>}
          </span>
          {canLaunch && !activeModelReady && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              onClick={() => onLaunchTtsRuntime(selectedModel)}
              data-testid="voice-launch-tts-btn"
            >
              <Rocket size={13} aria-hidden="true" />
              <span>启动 {selectedModel}</span>
            </button>
          )}
        </div>

        <div className="cms-tray-inner">
          <form ref={formRef} onSubmit={(e) => void handleSubmit(e)} className="flex min-w-0 flex-col gap-4">
            {/* Mode Switch */}
            <div className="flex flex-col gap-1.5">
              <span id="vs-mode-label" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>合成模式</span>
              <div role="group" aria-labelledby="vs-mode-label" className="cms-segmented grid w-full grid-cols-3">
                {([
                  ['speech', '原生 / 音色库配音', Volume2],
                  ['clone', '跨语种声音克隆', Upload],
                  ['design', '文生自定义音色', Wand2],
                ] as const).map(([id, label, Icon]) => (
                  <button
                    key={id}
                    type="button"
                    aria-pressed={mode === id}
                    data-testid={`voice-mode-${id}`}
                    className="cms-segmented-btn min-w-0 justify-center px-2"
                    onClick={() => { setMode(id); setErrorMsg(null); }}
                  >
                    <Icon size={14} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
                    <span className="truncate">{label}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Engine + Output Format */}
            <div className="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="flex min-w-0 flex-col gap-1 sm:col-span-2">
                <label htmlFor="vs-model" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>TTS 推理引擎</label>
                <select
                  id="vs-model"
                  name="model"
                  className="cms-select text-xs"
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                >
                  {ttsModelOptions.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label} ({opt.id}) — {opt.ready ? `已就绪 · ${opt.gpu}` : `${opt.vram}GB · 未启动`}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex min-w-0 flex-col gap-1">
                <label htmlFor="vs-format" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>音频格式</label>
                <select
                  id="vs-format"
                  name="response_format"
                  className="cms-select font-mono-data text-xs"
                  value={format}
                  onChange={(e) => setFormat(e.target.value as 'wav' | 'mp3')}
                >
                  <option value="wav">WAV (无损)</option>
                  <option value="mp3">MP3 (轻量)</option>
                </select>
              </div>
            </div>

            {/* Multilingual Quick Language Selector */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  <Globe size={13} aria-hidden="true" />
                  <span>目标语种（重点支持 EN / ES / DE / FR / PT 及中/日/韩）</span>
                </span>
                <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>{language.toUpperCase()}</span>
              </div>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="目标语种选择">
                {QUICK_LANGUAGES.map((l) => {
                  const active = language === l.code;
                  return (
                    <button
                      key={l.code}
                      type="button"
                      aria-pressed={active}
                      data-testid={`voice-lang-${l.code}`}
                      className={active ? 'cms-btn cms-btn-primary cms-btn-sm' : 'cms-btn cms-btn-secondary cms-btn-sm'}
                      onClick={() => setLanguage(l.code)}
                    >
                      {l.label}
                    </button>
                  );
                })}
              </div>
              {kokoroGermanWarn && (
                <p className="m-0 text-xs" style={{ color: 'var(--warning-text)' }}>
                  提示：Kokoro 82M 不含德语 (DE) 音色，德语配音请切换至 Qwen3-TTS、VoxCPM2 或 OmniVoice。
                </p>
              )}
              {kokoroCloneWarn && (
                <p className="m-0 text-xs" style={{ color: 'var(--warning-text)' }}>
                  提示：Kokoro 82M 仅支持原生音色配音；声音克隆与文生音色请切换至 Qwen3-TTS / VoxCPM2 / OmniVoice。
                </p>
              )}
            </div>

            {/* Mode-Specific Section */}
            {mode === 'speech' && (
              <div className="flex min-w-0 flex-col gap-1.5">
                <label htmlFor="vs-voice-select" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  选择音色（我的音色库 / 引擎原生音色）
                </label>
                <select
                  id="vs-voice-select"
                  name="voice"
                  className="cms-select text-xs"
                  value={voiceId}
                  onChange={(e) => setVoiceId(e.target.value)}
                  data-testid="voice-picker-select"
                >
                  {customVoices.length > 0 && (
                    <optgroup label="我的音色库（克隆 / 文生设计 / LoRA 微调）">
                      {customVoices.map((v) => (
                        <option key={v.id} value={v.id}>
                          ★ {v.name} [{v.lora_status === 'ready' ? 'LoRA 就绪' : v.voice_type}] · {v.language.toUpperCase()} ({v.id})
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label={`引擎原生音色 (${selectedModel})`}>
                    {nativeVoicesForModel.map((v) => (
                      <option key={`${v.model}:${v.id}`} value={v.id}>
                        {v.name} — {v.description} ({v.id})
                      </option>
                    ))}
                  </optgroup>
                </select>
                {selectedCustomProfile && (
                  <div className="cms-card-inset flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs">
                    <span style={{ color: 'var(--text-secondary)' }}>
                      已绑定持久音色档案 <code className="font-mono-data">{selectedCustomProfile.id}</code>
                      {selectedCustomProfile.lora_status === 'ready' ? ' · 将自动挂载专属 LoRA 权重' : ' · 将自动加载参考声纹'}
                    </span>
                    <span className="cms-badge cms-badge-info">{selectedCustomProfile.voice_type}</span>
                  </div>
                )}
              </div>
            )}

            {mode === 'clone' && (
              <div className="cms-card-inset flex flex-col gap-3 p-3.5">
                <div className="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="flex min-w-0 flex-col gap-1">
                    <label htmlFor="vs-ref-file" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      上传参考音频（3–15 秒清晰人声）
                    </label>
                    <input
                      id="vs-ref-file"
                      name="reference_audio"
                      type="file"
                      accept="audio/wav,audio/mpeg,audio/mp3,audio/flac,audio/ogg,audio/mp4,.wav,.mp3,.flac,.ogg,.m4a"
                      onChange={handleFileChange}
                      className="block w-full text-xs"
                      style={{ color: 'var(--text-secondary)' }}
                    />
                  </div>
                  <div className="flex min-w-0 flex-col gap-1">
                    <label htmlFor="vs-ref-asset" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      或从资产库选取音频
                    </label>
                    <select
                      id="vs-ref-asset"
                      className="cms-select text-xs"
                      value={refAssetId}
                      onChange={(e) => { setRefAssetId(e.target.value); if (e.target.value) setRefFile(null); }}
                      data-testid="voice-clone-asset-select"
                    >
                      <option value="">选择音频资产 ({audioAssets.length})…</option>
                      {audioAssets.map((a) => (
                        <option key={a.id} value={a.id}>{a.title || a.filename}</option>
                      ))}
                    </select>
                  </div>
                </div>
                {onOpenExtract && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[11px]" style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}>
                    <span>素材来自含背景配乐 / 多人对话的影视视频？可先一键分离角色纯净干声。</span>
                    <button
                      type="button"
                      className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                      onClick={onOpenExtract}
                    >
                      <Scissors size={12} aria-hidden="true" />
                      <span>前往影视人声采集</span>
                    </button>
                  </div>
                )}
                <div className="flex flex-col gap-1">
                  <label htmlFor="vs-ref-text" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    参考音频原文转写（推荐填写以启用 ICL 高保真克隆）
                  </label>
                  <input
                    id="vs-ref-text"
                    name="reference_text"
                    type="text"
                    className="cms-input text-xs"
                    value={refText}
                    onChange={(e) => setRefText(e.target.value)}
                    placeholder="填入参考音频里说出的原话；留空则自动使用 X-Vector 或 OmniVoice 内置 ASR"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <label htmlFor="vs-xvec" className="inline-flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
                    <input
                      id="vs-xvec"
                      type="checkbox"
                      checked={xVectorOnly}
                      onChange={(e) => setXVectorOnly(e.target.checked)}
                      className="h-4 w-4 accent-[var(--accent)]"
                    />
                    <span>仅提取声纹向量 (X-Vector Only，忽略参考文本)</span>
                  </label>
                  {!isViewer && (
                    <div className="flex min-w-0 flex-1 items-center justify-end gap-2">
                      <input
                        type="text"
                        aria-label="保存音色档案名称"
                        className="cms-input max-w-[180px] text-xs"
                        value={saveProfileName}
                        onChange={(e) => setSaveProfileName(e.target.value)}
                        placeholder="新音色名称…"
                      />
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                        disabled={savingVoice || (!refFile && !refAssetId)}
                        onClick={() => void handleSaveCloneAsVoiceProfile()}
                        data-testid="voice-save-clone-profile-btn"
                      >
                        <BookmarkPlus size={13} aria-hidden="true" />
                        <span>{savingVoice ? '保存中…' : '存为持久音色'}</span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}

            {mode === 'design' && (
              <div className="cms-card-inset flex flex-col gap-3 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    多语种人设快捷模板
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {DESIGN_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm"
                        onClick={() => {
                          setLanguage(p.lang);
                          setDesignPrompt(p.description);
                          setText(p.sampleText);
                        }}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="vs-design-prompt" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    自然语言音色设计描述 (Voice Description)
                  </label>
                  <textarea
                    id="vs-design-prompt"
                    name="voice_description"
                    rows={3}
                    className="cms-input cms-textarea text-xs"
                    value={designPrompt}
                    onChange={(e) => setDesignPrompt(e.target.value)}
                    placeholder="描述性别、年龄、口音、音域、语速、情绪与录音质感…"
                  />
                </div>
                {!isViewer && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <input
                      type="text"
                      aria-label="锁定音色档案名称"
                      className="cms-input min-w-[180px] flex-1 text-xs"
                      value={designVoiceName}
                      onChange={(e) => setDesignVoiceName(e.target.value)}
                      placeholder="为捏出的音色命名（如：西语纪录片男声）"
                    />
                    <button
                      type="button"
                      className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                      disabled={savingVoice || !designPrompt.trim() || !text.trim()}
                      onClick={() => void handleLockDesignedVoice()}
                      data-testid="voice-design-lock-btn"
                    >
                      <Sparkles size={13} aria-hidden="true" />
                      <span>{savingVoice ? '生成并锁定中…' : '试听并锁定为持久音色'}</span>
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Text Input */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="vs-text" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  配音文本（支持长文自动分句拼接）
                </label>
                <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  {text.length} 字符 · Ctrl/⌘ + Enter
                </span>
              </div>
              <textarea
                id="vs-text"
                name="input"
                rows={4}
                className="cms-input cms-textarea text-sm"
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={handleTextareaKeyDown}
                placeholder="输入英语、西班牙语、德语、法语、葡萄牙语或中文配音脚本…"
              />
            </div>

            {/* Collapsible Fine-Grained Prosody & Pronunciation Tuning */}
            <details className="cms-details">
              <summary>
                <span className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5">
                    <SlidersHorizontal size={13} aria-hidden="true" />
                    <span>精细微调参数（语速 / 情感指令 / CFG / LoRA 强度 / 多音字音标纠偏）</span>
                  </span>
                  <span className="font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                    {speed.toFixed(2)}x · {pauseMs}ms
                  </span>
                </span>
              </summary>
              <div className="space-y-3 p-3.5">
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <label htmlFor="vs-speed" className="font-semibold" style={{ color: 'var(--text-primary)' }}>语速倍率 (0.5–2.0)</label>
                    <span className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>{speed.toFixed(2)}x</span>
                  </div>
                  <div className="flex items-center gap-3">
                    <input
                      type="range"
                      min={0.5}
                      max={2.0}
                      step={0.05}
                      aria-label="语速倍率滑块"
                      className="min-w-0 flex-1 accent-[var(--accent)]"
                      value={speed}
                      onChange={(e) => setSpeed(Number(e.target.value))}
                    />
                    <input
                      id="vs-speed"
                      type="number"
                      min={0.5}
                      max={2.0}
                      step={0.05}
                      className="cms-input font-mono-data w-20 shrink-0 text-xs"
                      value={speed}
                      onChange={(e) => setSpeed(Math.min(2, Math.max(0.5, Number(e.target.value) || 1)))}
                    />
                  </div>
                </div>
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-instruct" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>风格/语气指令 (Instruct)</label>
                    <input
                      id="vs-instruct"
                      type="text"
                      className="cms-input text-xs"
                      value={instruct}
                      onChange={(e) => setInstruct(e.target.value)}
                      placeholder="例如：Speak warmly with light excitement"
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-emotion" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>情感标签 (Emotion)</label>
                    <input
                      id="vs-emotion"
                      type="text"
                      className="cms-input text-xs"
                      value={emotion}
                      onChange={(e) => setEmotion(e.target.value)}
                      placeholder="calm / warm / dramatic"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-cfg" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>CFG 引导</label>
                    <input id="vs-cfg" type="number" step="0.1" min="0.5" max="10" className="cms-input font-mono-data text-xs" value={cfgValue} onChange={(e) => setCfgValue(e.target.value)} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-steps" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>扩散步数</label>
                    <input id="vs-steps" type="number" step="1" min="4" max="64" className="cms-input font-mono-data text-xs" value={steps} onChange={(e) => setSteps(e.target.value)} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-lora-scale" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>LoRA 强度</label>
                    <input id="vs-lora-scale" type="number" step="0.05" min="0" max="1.5" className="cms-input font-mono-data text-xs" value={loraScale} onChange={(e) => setLoraScale(e.target.value)} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="vs-pause" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>句间停顿 (ms)</label>
                    <input id="vs-pause" type="number" step="20" min="0" max="2000" className="cms-input font-mono-data text-xs" value={pauseMs} onChange={(e) => setPauseMs(e.target.value)} />
                  </div>
                </div>

                {/* Pronunciation / Polyphone Dictionary */}
                <div className="space-y-2 border-t pt-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      多音字 / 音标纠偏词典（支持中文拼音与英文 ARPABET）
                    </span>
                    <button
                      type="button"
                      className="cms-btn cms-btn-secondary cms-btn-sm"
                      onClick={() => setPronunciationRows((prev) => [...prev, { word: '', reading: '' }])}
                    >
                      <Plus size={12} aria-hidden="true" />
                      <span>添加词条</span>
                    </button>
                  </div>
                  {pronunciationRows.map((row, idx) => (
                    <div key={idx} className="flex items-center gap-2">
                      <input
                        type="text"
                        aria-label={`原文词条 ${idx + 1}`}
                        className="cms-input min-w-0 flex-1 text-xs"
                        placeholder="原词（如 bass / 重庆）"
                        value={row.word}
                        onChange={(e) => setPronunciationRows((prev) => prev.map((r, i) => (i === idx ? { ...r, word: e.target.value } : r)))}
                      />
                      <input
                        type="text"
                        aria-label={`目标读音 ${idx + 1}`}
                        className="cms-input font-mono-data min-w-0 flex-1 text-xs"
                        placeholder="读音（如 B EY1 S / chong2 qing4）"
                        value={row.reading}
                        onChange={(e) => setPronunciationRows((prev) => prev.map((r, i) => (i === idx ? { ...r, reading: e.target.value } : r)))}
                      />
                      <button
                        type="button"
                        className="cms-btn cms-btn-ghost cms-btn-sm"
                        aria-label="删除词条"
                        onClick={() => setPronunciationRows((prev) => prev.filter((_, i) => i !== idx))}
                      >
                        <Trash2 size={13} aria-hidden="true" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </details>

            <button
              type="submit"
              className="cms-btn cms-btn-primary min-h-[44px] w-full"
              disabled={isViewer || submitting || !selectedModel || !text.trim()}
              title={isViewer ? '当前角色为只读模式' : undefined}
              data-testid="voice-synthesize-btn"
            >
              {submitting ? (
                <><Loader2 size={15} className="animate-spin" aria-hidden="true" /><span>正在合成高保真语音…</span></>
              ) : (
                <><Sparkles size={15} aria-hidden="true" /><span>{isViewer ? '只读模式（无合成权限）' : mode === 'clone' ? '执行声音克隆配音' : mode === 'design' ? '生成文生自定义音色' : '生成多语种配音'}</span></>
              )}
            </button>
          </form>
        </div>
      </section>

      {/* Right 5/12: Audio Output & Quick Reuse Stage */}
      <section className="cms-tray flex min-w-0 flex-col lg:col-span-5">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Volume2 size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>试听与成品输出</span>
          </span>
          {resultLatencyMs !== null && (
            <span className="cms-badge cms-badge-success font-mono-data">{resultLatencyMs} ms</span>
          )}
        </div>
        <div className="cms-tray-inner flex flex-1 flex-col justify-between gap-4">
          {errorMsg && (
            <div role="alert" className="cms-alert cms-alert-danger flex items-start gap-2 text-xs">
              <AlertCircle size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
              <span className="min-w-0 break-words">{errorMsg}</span>
            </div>
          )}

          {resultUrl ? (
            <div className="flex flex-col gap-4">
              <div className="cms-card-inset flex flex-col gap-3 p-4">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>音频就绪</span>
                  <span className="font-mono-data" style={{ color: 'var(--text-muted)' }}>
                    {selectedModel} · {language.toUpperCase()} · {resultExt.toUpperCase()}
                  </span>
                </div>
                <audio controls src={resultUrl} className="w-full" data-testid="voice-result-audio" />
              </div>

              <div className="flex flex-wrap gap-2">
                <a
                  href={resultUrl}
                  download={`dubbing-${selectedModel}-${language}.${resultExt}`}
                  className="cms-btn cms-btn-secondary cms-btn-sm no-underline"
                >
                  <Download size={13} aria-hidden="true" />
                  <span>下载音频</span>
                </a>
                {!isViewer && !resultAssetId && audioBlobRef.current && (
                  <button
                    type="button"
                    className="cms-btn cms-btn-secondary cms-btn-sm"
                    disabled={savingAsset}
                    onClick={() => void handleSaveOutputToAssets()}
                    data-testid="voice-save-asset-btn"
                  >
                    <FolderOpen size={13} aria-hidden="true" />
                    <span>{savingAsset ? '归档中…' : '存入资产库'}</span>
                  </button>
                )}
                {resultAssetId && (
                  <span className="cms-badge cms-badge-success inline-flex items-center gap-1">
                    <Check size={12} aria-hidden="true" />
                    <span>已入库</span>
                  </span>
                )}
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm"
                  onClick={handleCopyApiSnippet}
                >
                  {copiedCurl ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                  <span>{copiedCurl ? '已复制 cURL' : '复制 API 请求'}</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center gap-2 py-10 text-center">
              <Volume2 size={28} strokeWidth={1.5} style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
              <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                配音播放器已就绪
              </p>
              <p className="m-0 max-w-xs text-xs" style={{ color: 'var(--text-muted)' }}>
                选择多语种文本与音色（原生、克隆或自然语言设计），生成后可直接试听、归档资产库或固化为持久音色。
              </p>
            </div>
          )}

          <div className="cms-card-inset space-y-1.5 p-3 text-xs" style={{ color: 'var(--text-secondary)' }}>
            <p className="m-0 font-semibold" style={{ color: 'var(--text-primary)' }}>多语种引擎速览</p>
            <p className="m-0">· <strong>Qwen3-TTS</strong>：EN/ES/DE/FR/PT/ZH 等 10 语种全能，支持原生 9 音色、3s 克隆、文生音色与 LoRA。</p>
            <p className="m-0">· <strong>VoxCPM2</strong>：30 语种 48kHz 录音棚级音质，支持可控克隆、文生音色与官方 LoRA。</p>
            <p className="m-0">· <strong>OmniVoice</strong>：600+ 语种 0.6B 超快扩散模型，自动转写参考音频并支持 [laughter] 标签。</p>
            <p className="m-0">· <strong>Kokoro-82M</strong>：2GB 极速原生 EN/ES/FR/PT/ZH/JA 配音（不含德语）。</p>
          </div>
        </div>
      </section>
    </div>
  );
}
