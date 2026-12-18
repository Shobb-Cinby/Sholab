import { useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from 'react';
import { Link } from 'react-router';
import {
  AlertCircle, AudioLines, BookmarkPlus, Check, ChevronRight, Code2, Copy, Download, Film, FolderOpen,
  Image as ImageIcon, ImagePlus, KeyRound, Loader2, MessageSquare, Mic, RotateCcw, Sparkles,
  Square, Trash2, Upload, Volume2, Workflow, X, type LucideIcon,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import { GatewayApiError, gatewayClient } from '../api/gatewayClient';
import type {
  CatalogResponseDTO, ChatMessageDTO, JobKind, ModelSpecDTO, RuntimeDTO,
  StudioAssetDTO, VoiceCatalogResponseDTO,
} from '../types/api';
import { safeHttpOrRelativeUrl } from '../utils/safeUrl';

export interface PlaygroundViewProps {
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  initialKind?: JobKind;
  canUse?: boolean;
  onKindChange?: (next: JobKind) => void;
  onOpenLlmApiDialog?: (opts: { runtimeId?: string | null; modelId?: string | null }) => void;
  onJobCreated: () => void | Promise<void>;
  onAssetSaved?: () => void;
  onNotify?: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

interface ModelOption { id: string; label: string; statusTag: string; ready: boolean; }

interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  rawText: string;
  imageDataUrl?: string | null;
  imageName?: string;
  ttftMs?: number | null;
  totalMs?: number | null;
  estTokPerSec?: number | null;
  toolCalls?: string;
  aborted?: boolean;
}

const IMAGE_SIZES = ['1024x1024', '768x1024', '1024x768', '512x512'] as const;
const VIDEO_DURATIONS = [3, 5, 8] as const;
const AUDIO_LANGUAGES: ReadonlyArray<{ code: string; label: string }> = [
  { code: 'auto', label: '自动检测 (Auto)' },
  { code: 'en', label: 'English (EN)' },
  { code: 'es', label: 'Español (ES)' },
  { code: 'de', label: 'Deutsch (DE)' },
  { code: 'fr', label: 'Français (FR)' },
  { code: 'pt', label: 'Português (PT)' },
  { code: 'zh', label: '中文 (ZH)' },
  { code: 'ja', label: '日本語 (JA)' },
  { code: 'ko', label: '한국어 (KO)' },
  { code: 'it', label: 'Italiano (IT)' },
  { code: 'ru', label: 'Русский (RU)' },
];
const TASK_KINDS: ReadonlyArray<{ value: JobKind; label: string; shortLabel: string; emptyTitle: string; emptyHint: string; Icon: LucideIcon }> = [
  { value: 'image', label: '文生图 / 编辑', shortLabel: '文生图', emptyTitle: '图像生成结果将在此处呈现', emptyHint: '选择已就绪的模型并输入提示词后提交任务', Icon: ImageIcon },
  { value: 'video', label: '异步视频生成', shortLabel: '视频', emptyTitle: '视频预览播放器将在此处就绪', emptyHint: '提交任务后系统将自动轮询 /v1/videos/generations/{id}', Icon: Film },
  { value: 'audio', label: '语音合成 (TTS)', shortLabel: '语音 TTS', emptyTitle: '语音合成播放器将在此处就绪', emptyHint: '输入文本并点击生成后可直接试听、下载或存入资产库', Icon: Volume2 },
  { value: 'chat', label: '对话 / 多模态 LLM', shortLabel: '对话 LLM', emptyTitle: '多轮对话与多模态回复将在此处流式呈现', emptyHint: '支持多轮上下文、中途停止生成、思考过程折叠与资产库图片问答', Icon: MessageSquare },
];

const getImageAspectRatio = (size: string) => {
  const m = /^(\d+)x(\d+)$/.exec(size.trim());
  return m && Number(m[1]) > 0 && Number(m[2]) > 0 ? `${Number(m[1])} / ${Number(m[2])}` : '1 / 1';
};

function extractArtifactIdFromUrl(url?: string | null): string | null {
  if (!url) return null;
  const m = /\/v1\/artifacts\/([^/?#]+)/.exec(url);
  return m ? decodeURIComponent(m[1]) : null;
}

function stripThinkingForContext(raw: string): string {
  if (!raw) return '';
  const withoutClosed = raw.replace(/<think>[\s\S]*?<\/think>/gi, '');
  const unclosedMatch = /<think>/i.exec(withoutClosed);
  const cleaned = unclosedMatch ? withoutClosed.slice(0, unclosedMatch.index) : withoutClosed;
  return cleaned.trim();
}

function splitThinkingBlock(raw: string): { thinking: string | null; answer: string; thinkingOpen: boolean } {
  if (!raw || !/<think>/i.test(raw)) return { thinking: null, answer: raw, thinkingOpen: false };
  const thoughts: string[] = [];
  let rest = raw.replace(/<think>([\s\S]*?)<\/think>/gi, (_full, inner: string) => {
    const trimmed = inner.trim();
    if (trimmed) thoughts.push(trimmed);
    return '';
  });
  let thinkingOpen = false;
  const unclosed = /<think>/i.exec(rest);
  if (unclosed) {
    thinkingOpen = true;
    const tail = rest.slice(unclosed.index + unclosed[0].length).trim();
    if (tail) thoughts.push(tail);
    rest = rest.slice(0, unclosed.index);
  }
  return {
    thinking: thoughts.length > 0 ? thoughts.join('\n\n') : null,
    answer: rest.trim(),
    thinkingOpen,
  };
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => (typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('读取失败')));
    reader.onerror = () => reject(new Error('读取失败'));
    reader.readAsDataURL(blob);
  });
}

export function PlaygroundView({
  runtimes, catalog, initialKind, canUse = true, onKindChange, onOpenLlmApiDialog,
  onJobCreated, onAssetSaved, onNotify,
}: PlaygroundViewProps) {
  const [kind, setKindState] = useState<JobKind>(initialKind ?? 'image');
  useEffect(() => {
    if (initialKind && initialKind !== kind) {
      setKindState(initialKind);
      resetMediaOutputs();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialKind]);

  const setKind = (next: JobKind) => {
    setKindState(next);
    onKindChange?.(next);
  };

  const [selectedModel, setSelectedModel] = useState('');
  const [prompt, setPrompt] = useState('');
  const [imageSize, setImageSize] = useState<string>('1024x1024');
  const [videoDuration, setVideoDuration] = useState<number>(5);
  const [ttsVoice, setTtsVoice] = useState('Ryan');
  const [ttsLanguage, setTtsLanguage] = useState('auto');
  const [audioSubMode, setAudioSubMode] = useState<'speech' | 'clone'>('speech');
  const [ttsFormat, setTtsFormat] = useState<'wav' | 'mp3'>('wav');
  const [ttsSpeed, setTtsSpeed] = useState('');
  const [ttsInstruct, setTtsInstruct] = useState('');
  const [ttsEmotion, setTtsEmotion] = useState('');
  const [cloneFile, setCloneFile] = useState<File | null>(null);
  const [cloneAssetId, setCloneAssetId] = useState('');
  const [cloneRefText, setCloneRefText] = useState('');
  const [voiceCatalog, setVoiceCatalog] = useState<VoiceCatalogResponseDTO | null>(null);
  const [libraryAudios, setLibraryAudios] = useState<StudioAssetDTO[]>([]);
  const [systemPrompt, setSystemPrompt] = useState('');
  const [chatTemperature, setChatTemperature] = useState('0.7');
  const [chatMaxTokens, setChatMaxTokens] = useState('2048');
  const [chatStream, setChatStream] = useState(true);
  const [chatImageDataUrl, setChatImageDataUrl] = useState<string | null>(null);
  const [chatImageName, setChatImageName] = useState('');
  const [libraryImages, setLibraryImages] = useState<StudioAssetDTO[]>([]);
  const [loadingAssetImg, setLoadingAssetImg] = useState(false);

  const [customApiKey, setCustomApiKey] = useState('');
  const [customWorkflowText, setCustomWorkflowText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [gatewayError, setGatewayError] = useState<{ status?: number; code?: string; message: string } | null>(null);

  const [imageResultUrl, setImageResultUrl] = useState<string | null>(null);
  const [imageResultSize, setImageResultSize] = useState<string>('1024x1024');
  const [videoState, setVideoState] = useState<{
    jobId: string;
    artifactId: string | null;
    status: string;
    progress: number;
    downloadUrl: string | null;
    errorMessage: string | null;
  } | null>(null);
  const [audioResultUrl, setAudioResultUrl] = useState<string | null>(null);
  const [audioExt, setAudioExt] = useState<'wav' | 'mp3'>('wav');
  const [savingAsset, setSavingAsset] = useState(false);
  const [savedAssetTag, setSavedAssetTag] = useState<string | null>(null);

  const [chatHistory, setChatHistory] = useState<ChatTurn[]>([]);
  const [copiedTurnId, setCopiedTurnId] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const activeRunSeqRef = useRef(0);
  const pollTimerRef = useRef<number | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const audioBlobRef = useRef<{ blob: Blob; contentType: string } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const workflowDetailsRef = useRef<HTMLDetailsElement>(null);
  const workflowTextareaRef = useRef<HTMLTextAreaElement>(null);
  const chatImageInputRef = useRef<HTMLInputElement>(null);
  const chatScrollRef = useRef<HTMLDivElement>(null);

  const clearPollTimer = () => { if (pollTimerRef.current !== null) { window.clearTimeout(pollTimerRef.current); pollTimerRef.current = null; } };
  const cancelInFlightRequest = () => {
    activeRunSeqRef.current += 1;
    clearPollTimer();
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setSubmitting(false);
  };
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      activeRunSeqRef.current += 1;
      clearPollTimer();
      abortRef.current?.abort();
      abortRef.current = null;
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
    };
  }, []);

  // Load recent Asset Library images when in Chat VLM mode
  useEffect(() => {
    if (kind !== 'chat') return;
    let active = true;
    void adminClient.listAssets({ kind: 'image', limit: 24 })
      .then((res) => { if (active) setLibraryImages(res.items); })
      .catch(() => {});
    return () => { active = false; };
  }, [kind]);

  // Load Voice Bank + native voices + audio assets when in Audio TTS mode
  useEffect(() => {
    if (kind !== 'audio') return;
    let active = true;
    void Promise.all([
      adminClient.listVoices().catch(() => null),
      adminClient.listAssets({ kind: 'audio', limit: 24 }).catch(() => null),
    ]).then(([vc, assetsRes]) => {
      if (!active) return;
      if (vc) setVoiceCatalog(vc);
      if (assetsRes) setLibraryAudios(assetsRes.items);
    });
    return () => { active = false; };
  }, [kind]);

  // Auto-scroll chat pane as streaming tokens arrive
  useEffect(() => {
    if (kind === 'chat' && chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [kind, chatHistory]);

  const modelOptions = useMemo<ModelOption[]>(() => {
    const specs = (catalog?.models ?? []).filter((m) => m.kind === kind);
    const byId = new Map<string, ModelSpecDTO>(specs.map((m) => [m.id, m]));
    const readyMap = new Map<string, RuntimeDTO>();
    for (const rt of runtimes) {
      for (const mId of rt.models) {
        const ex = readyMap.get(mId);
        if (!ex || rt.status === 'ready') readyMap.set(mId, rt);
      }
    }
    const options: ModelOption[] = specs.map((spec) => {
      const rt = readyMap.get(spec.id), ready = rt?.status === 'ready';
      return { id: spec.id, label: `${spec.display_name} (${spec.id})`, statusTag: ready ? `已就绪 · ${rt.gpu_type}` : rt ? `状态: ${rt.status}` : '未启动（提交将返回 503）', ready };
    });
    for (const rt of runtimes) {
      for (const mId of rt.models) {
        if (byId.has(mId)) continue;
        const inferredKind: JobKind = rt.llm_local_port != null ? 'chat' : rt.tts_local_port != null ? 'audio' : mId.includes('wan') ? 'video' : 'image';
        if (inferredKind === kind) options.push({ id: mId, label: mId, statusTag: rt.status === 'ready' ? `已就绪 · ${rt.gpu_type}` : rt.status, ready: rt.status === 'ready' });
      }
    }
    return options;
  }, [catalog, runtimes, kind]);

  useEffect(() => {
    if (modelOptions.length === 0) { setSelectedModel(''); return; }
    if (!modelOptions.some((o) => o.id === selectedModel)) setSelectedModel((modelOptions.find((o) => o.ready) ?? modelOptions[0]).id);
  }, [modelOptions, selectedModel]);

  const readyModelCountForKind = useMemo(() => modelOptions.filter((o) => o.ready).length, [modelOptions]);
  const readyComfyRuntime = useMemo(
    () => runtimes.find((rt) => rt.models.includes(selectedModel) && rt.status === 'ready' && rt.comfy_url) ?? runtimes.find((rt) => rt.status === 'ready' && rt.comfy_url) ?? null,
    [runtimes, selectedModel],
  );
  const readyLlmRuntime = useMemo(
    () => runtimes.find((rt) => rt.models.includes(selectedModel) && rt.status === 'ready' && rt.llm_local_port != null) ?? runtimes.find((rt) => rt.status === 'ready' && rt.llm_local_port != null) ?? null,
    [runtimes, selectedModel],
  );

  const resetMediaOutputs = () => {
    cancelInFlightRequest();
    setGatewayError(null);
    setImageResultUrl(null);
    setVideoState(null);
    setSavedAssetTag(null);
    if (audioUrlRef.current) { URL.revokeObjectURL(audioUrlRef.current); audioUrlRef.current = null; }
    audioBlobRef.current = null;
    setAudioResultUrl(null);
  };

  const handleChatImageChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    void blobToDataUrl(file).then((url) => {
      setChatImageDataUrl(url);
      setChatImageName(file.name);
    }).catch(() => {});
  };

  const handleAttachLibraryAsset = async (assetId: string) => {
    const asset = libraryImages.find((a) => a.id === assetId);
    if (!asset) return;
    setLoadingAssetImg(true);
    try {
      const resp = await fetch(asset.content_url, { credentials: 'include' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const dataUrl = await blobToDataUrl(await resp.blob());
      setChatImageDataUrl(dataUrl);
      setChatImageName(asset.title || asset.filename);
    } catch {
      onNotify?.('error', '载入资产库图片失败，请重试。');
    } finally {
      setLoadingAssetImg(false);
    }
  };

  const clearChatImage = () => {
    setChatImageDataUrl(null);
    setChatImageName('');
    if (chatImageInputRef.current) chatImageInputRef.current.value = '';
  };

  const handleCopyText = (turnId: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedTurnId(turnId);
      window.setTimeout(() => setCopiedTurnId((p) => (p === turnId ? null : p)), 2000);
    }).catch(() => {});
  };

  const formatGatewayError = (err: unknown) => {
    if (err instanceof GatewayApiError) {
      const hint = err.status === 401
        ? '（提示：这是 /v1/* 网关密钥校验失败，管理后台登录态仍保持有效）'
        : err.status === 503
          ? '（目标模型实例尚未启动或未就绪，请先在「算力池与实例」页启动模型）'
          : '';
      setGatewayError({ status: err.status, code: err.code, message: `${err.message}${hint}` });
      return;
    }
    setGatewayError({ message: err instanceof Error ? err.message : '请求推理网关失败' });
  };

  const pollVideoStatus = (jobId: string, apiKeySnapshot: string, reqSeq: number, signal: AbortSignal) => {
    clearPollTimer();
    pollTimerRef.current = window.setTimeout(async () => {
      if (!mountedRef.current || reqSeq !== activeRunSeqRef.current || signal.aborted) return;
      try {
        const res = await gatewayClient.getVideoGeneration(jobId, apiKeySnapshot || undefined, signal);
        if (!mountedRef.current || reqSeq !== activeRunSeqRef.current || signal.aborted) return;
        const errMsg = typeof res.error === 'string' ? res.error : res.error?.message ?? null;
        setVideoState({
          jobId: res.id,
          artifactId: res.artifact_id ?? null,
          status: res.status,
          progress: res.progress ?? 0,
          downloadUrl: res.download_url ?? null,
          errorMessage: errMsg,
        });
        if (res.status === 'queued' || res.status === 'running') {
          pollVideoStatus(jobId, apiKeySnapshot, reqSeq, signal);
        } else {
          abortRef.current = null;
          setSubmitting(false);
          void onJobCreated();
        }
      } catch (err) {
        if (!mountedRef.current || reqSeq !== activeRunSeqRef.current || signal.aborted) return;
        abortRef.current = null;
        setSubmitting(false);
        formatGatewayError(err);
      }
    }, 2000);
  };

  const handleStopChat = () => {
    abortRef.current?.abort();
  };

  const runChatTurn = async (userText: string, imageUrl: string | null, imageName: string, baseHistory: ChatTurn[]) => {
    const userTurn: ChatTurn = {
      id: `u-${Date.now()}`,
      role: 'user',
      rawText: userText,
      imageDataUrl: imageUrl,
      imageName,
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantTurn: ChatTurn = { id: assistantId, role: 'assistant', rawText: '' };
    const nextHistory = [...baseHistory, userTurn, assistantTurn];
    setChatHistory(nextHistory);
    setGatewayError(null);
    setSubmitting(true);

    const messages: ChatMessageDTO[] = [];
    if (systemPrompt.trim()) messages.push({ role: 'system', content: systemPrompt.trim() });
    for (const turn of [...baseHistory, userTurn]) {
      if (turn.role === 'user') {
        if (turn.imageDataUrl) {
          messages.push({
            role: 'user',
            content: [
              { type: 'text', text: turn.rawText },
              { type: 'image_url', image_url: { url: turn.imageDataUrl } },
            ],
          });
        } else {
          messages.push({ role: 'user', content: turn.rawText });
        }
      } else {
        const clean = stripThinkingForContext(turn.rawText);
        if (!clean) continue;
        messages.push({ role: 'assistant', content: clean });
      }
    }

    const parsedTemp = Number(chatTemperature);
    const temperature = Number.isFinite(parsedTemp) ? Math.min(2, Math.max(0, parsedTemp)) : 0.7;
    const parsedMaxTokens = Number(chatMaxTokens);
    const maxTokens = Number.isFinite(parsedMaxTokens) && parsedMaxTokens >= 1 ? Math.min(32768, Math.round(parsedMaxTokens)) : undefined;
    const keySnapshot = customApiKey.trim();

    const controller = new AbortController();
    const reqSeq = ++activeRunSeqRef.current;
    abortRef.current = controller;
    const startMs = performance.now();
    let firstTokenMs: number | null = null;
    let accumulated = '';

    try {
      const res = await gatewayClient.createChatCompletion({
        model: selectedModel,
        messages,
        stream: chatStream,
        temperature,
        ...(maxTokens !== undefined ? { max_tokens: maxTokens } : {}),
        customApiKey: keySnapshot || undefined,
        signal: controller.signal,
        onDelta: (delta) => {
          if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
          if (firstTokenMs === null) firstTokenMs = Math.round(performance.now() - startMs);
          accumulated += delta;
          setChatHistory((prev) => prev.map((t) => (
            t.id === assistantId ? { ...t, rawText: accumulated, ttftMs: firstTokenMs } : t
          )));
        },
      });
      if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
      const totalMs = Math.max(1, Math.round(performance.now() - startMs));
      const msg = res.choices?.[0]?.message;
      const contentText = typeof msg?.content === 'string' ? msg.content : '';
      const toolCallsText = msg?.tool_calls && msg.tool_calls.length > 0 ? JSON.stringify(msg.tool_calls, null, 2) : undefined;
      const finalRaw = chatStream ? (accumulated || contentText) : (contentText || '（模型返回空响应）');
      const estTokens = Math.max(1, Math.round(finalRaw.length / 2.2));
      const estTokPerSec = Number(((estTokens / totalMs) * 1000).toFixed(1));

      setChatHistory((prev) => prev.map((t) => (
        t.id === assistantId
          ? { ...t, rawText: finalRaw, ttftMs: firstTokenMs ?? totalMs, totalMs, estTokPerSec, toolCalls: toolCallsText }
          : t
      )));
      void onJobCreated();
    } catch (err) {
      if (!mountedRef.current) return;
      if ((err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError')) {
        const totalMs = Math.max(1, Math.round(performance.now() - startMs));
        setChatHistory((prev) => prev.map((t) => (
          t.id === assistantId ? { ...t, aborted: true, totalMs } : t
        )));
        if (reqSeq === activeRunSeqRef.current) {
          onNotify?.('info', '已中止当前流式生成。');
        }
      } else if (reqSeq === activeRunSeqRef.current) {
        setChatHistory((prev) => prev.filter((t) => t.id !== assistantId));
        formatGatewayError(err);
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      if (mountedRef.current && reqSeq === activeRunSeqRef.current) {
        setSubmitting(false);
      }
    }
  };

  const handleRetryLastTurn = () => {
    if (submitting || chatHistory.length === 0) return;
    let lastUserIdx = -1;
    for (let i = chatHistory.length - 1; i >= 0; i -= 1) {
      if (chatHistory[i].role === 'user') { lastUserIdx = i; break; }
    }
    if (lastUserIdx < 0) return;
    const lastUser = chatHistory[lastUserIdx];
    const prior = chatHistory.slice(0, lastUserIdx);
    void runChatTurn(lastUser.rawText, lastUser.imageDataUrl ?? null, lastUser.imageName ?? '', prior);
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!canUse || submitting || !selectedModel || !prompt.trim()) return;

    if (kind === 'chat') {
      const text = prompt.trim();
      const img = chatImageDataUrl;
      const imgName = chatImageName;
      setPrompt('');
      clearChatImage();
      await runChatTurn(text, img, imgName, chatHistory);
      return;
    }

    let parsedWorkflow: Record<string, unknown> | undefined;
    if ((kind === 'image' || kind === 'video') && customWorkflowText.trim()) {
      try {
        const parsed = JSON.parse(customWorkflowText.trim()) as unknown;
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Workflow 必须是 JSON 对象（键值对节点图）。');
        parsedWorkflow = parsed as Record<string, unknown>;
      } catch (err) {
        setGatewayError({ code: 'invalid_workflow_json', message: `自定义 ComfyUI Workflow JSON 格式无效：${err instanceof Error ? err.message : '解析失败'}` });
        if (workflowDetailsRef.current) workflowDetailsRef.current.open = true;
        window.requestAnimationFrame(() => workflowTextareaRef.current?.focus());
        return;
      }
    }

    resetMediaOutputs();
    const controller = new AbortController();
    const reqSeq = ++activeRunSeqRef.current;
    abortRef.current = controller;
    setSubmitting(true);
    const keySnapshot = customApiKey.trim();
    try {
      if (kind === 'image') {
        const res = await gatewayClient.generateImage({
          model: selectedModel,
          prompt: prompt.trim(),
          size: imageSize,
          n: 1,
          customApiKey: keySnapshot || undefined,
          workflow_json: parsedWorkflow,
          signal: controller.signal,
        });
        if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
        const first = res.data?.[0];
        if (first?.url) { setImageResultSize(imageSize); setImageResultUrl(first.url); }
        else if (first?.b64_json) { setImageResultSize(imageSize); setImageResultUrl(`data:image/png;base64,${first.b64_json}`); }
        else setGatewayError({ message: '图像生成返回成功，但未包含可预览的 url 或 b64_json。' });
        abortRef.current = null;
        setSubmitting(false);
        void onJobCreated();
      } else if (kind === 'video') {
        const res = await gatewayClient.createVideoGeneration({
          model: selectedModel,
          prompt: prompt.trim(),
          duration_sec: videoDuration,
          customApiKey: keySnapshot || undefined,
          workflow_json: parsedWorkflow,
          signal: controller.signal,
        });
        if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
        const errMsg = typeof res.error === 'string' ? res.error : res.error?.message ?? null;
        setVideoState({
          jobId: res.id,
          artifactId: res.artifact_id ?? null,
          status: res.status,
          progress: res.progress ?? 0,
          downloadUrl: res.download_url ?? null,
          errorMessage: errMsg,
        });
        void onJobCreated();
        if (res.status === 'queued' || res.status === 'running') {
          pollVideoStatus(res.id, keySnapshot, reqSeq, controller.signal);
        } else {
          abortRef.current = null;
          setSubmitting(false);
        }
      } else if (kind === 'audio') {
        const speedNum = ttsSpeed.trim() !== '' ? Number(ttsSpeed) : undefined;
        let audioRes: { blob: Blob; contentType: string };
        if (audioSubMode === 'clone') {
          let refBlob: File | Blob | null = cloneFile;
          let refName = cloneFile?.name ?? 'reference.wav';
          if (!refBlob && cloneAssetId) {
            const matchedAsset = libraryAudios.find((a) => a.id === cloneAssetId);
            if (!matchedAsset) throw new Error('所选参考音频资产不存在');
            const resp = await fetch(matchedAsset.content_url, { credentials: 'include', signal: controller.signal });
            if (!resp.ok) throw new Error(`读取参考音频资产失败 (HTTP ${resp.status})`);
            refBlob = await resp.blob();
            refName = matchedAsset.filename || 'reference.wav';
          }
          if (!refBlob) {
            if (abortRef.current === controller) abortRef.current = null;
            setSubmitting(false);
            setGatewayError({ message: '声音克隆模式请上传 3–15 秒参考音频，或从资产库选择已有音频素材。' });
            return;
          }
          audioRes = await gatewayClient.cloneVoice({
            model: selectedModel,
            input: prompt.trim(),
            reference_audio: refBlob,
            reference_filename: refName,
            reference_text: cloneRefText.trim() || undefined,
            language: ttsLanguage || 'auto',
            response_format: ttsFormat,
            customApiKey: keySnapshot || undefined,
            signal: controller.signal,
            ...(speedNum !== undefined && !Number.isNaN(speedNum) ? { speed: speedNum } : {}),
            ...(ttsInstruct.trim() ? { instruct: ttsInstruct.trim() } : {}),
            ...(ttsEmotion.trim() ? { emotion: ttsEmotion.trim() } : {}),
          });
        } else {
          const speechPayload = {
            model: selectedModel,
            input: prompt.trim(),
            voice: ttsVoice.trim() || 'default',
            language: ttsLanguage || 'auto',
            response_format: ttsFormat,
            customApiKey: keySnapshot || undefined,
            signal: controller.signal,
            ...(speedNum !== undefined && !Number.isNaN(speedNum) ? { speed: speedNum } : {}),
            ...(ttsInstruct.trim() ? { instruct: ttsInstruct.trim() } : {}),
            ...(ttsEmotion.trim() ? { emotion: ttsEmotion.trim() } : {}),
          } as Parameters<typeof gatewayClient.synthesizeSpeech>[0];
          audioRes = await gatewayClient.synthesizeSpeech(speechPayload);
        }
        if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
        if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
        const objectUrl = URL.createObjectURL(audioRes.blob);
        audioUrlRef.current = objectUrl;
        audioBlobRef.current = { blob: audioRes.blob, contentType: audioRes.contentType };
        setAudioExt(ttsFormat);
        setAudioResultUrl(objectUrl);
        abortRef.current = null;
        setSubmitting(false);
        void onJobCreated();
      }
    } catch (err) {
      if (abortRef.current === controller) abortRef.current = null;
      if (!mountedRef.current || reqSeq !== activeRunSeqRef.current) return;
      if ((err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError')) {
        setSubmitting(false);
        return;
      }
      setSubmitting(false);
      formatGatewayError(err);
    }
  };

  const handleSaveToAssetLibrary = async () => {
    if (!canUse || savingAsset) return;
    setSavingAsset(true);
    try {
      const defaultTitle = `${selectedModel}-${prompt.trim().slice(0, 24) || kind}`;
      if (kind === 'image' && imageResultUrl) {
        const aid = extractArtifactIdFromUrl(imageResultUrl);
        if (aid) {
          await adminClient.promoteArtifactToAsset(aid, { title: defaultTitle });
        } else {
          const resp = await fetch(imageResultUrl, { credentials: 'include' });
          if (!resp.ok) throw new Error(`读取生成图片内容失败 (HTTP ${resp.status})`);
          const blob = await resp.blob();
          await adminClient.uploadAsset(new File([blob], 'playground-image.png', { type: blob.type || 'image/png' }), { title: defaultTitle });
        }
      } else if (kind === 'video' && videoState?.downloadUrl) {
        const aid = videoState.artifactId ?? extractArtifactIdFromUrl(videoState.downloadUrl);
        if (aid) {
          await adminClient.promoteArtifactToAsset(aid, { title: defaultTitle });
        } else {
          const resp = await fetch(videoState.downloadUrl, { credentials: 'include' });
          if (!resp.ok) throw new Error(`读取视频内容失败 (HTTP ${resp.status})`);
          const blob = await resp.blob();
          await adminClient.uploadAsset(
            new File([blob], `playground-video-${videoState.jobId}.mp4`, { type: blob.type || 'video/mp4' }),
            { title: defaultTitle },
          );
        }
      } else if (kind === 'audio' && audioBlobRef.current) {
        const { blob, contentType } = audioBlobRef.current;
        await adminClient.uploadAsset(new File([blob], `playground-tts.${audioExt}`, { type: contentType }), { title: defaultTitle });
      }
      setSavedAssetTag(kind);
      onAssetSaved?.();
      onNotify?.('success', '已存入持久媒资资产库，可在「媒资资产库」与工作流中复用。');
    } catch (err) {
      onNotify?.('error', err instanceof AdminApiError || err instanceof Error ? err.message : '存入资产库失败');
    } finally {
      setSavingAsset(false);
    }
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229) {
      e.preventDefault();
      formRef.current?.requestSubmit();
    }
  };

  const hasCustomWorkflow = customWorkflowText.trim().length > 0;
  const hasCustomApiKey = customApiKey.trim().length > 0;
  const videoProgressPct = videoState ? Math.min(100, Math.max(0, Math.round(videoState.progress))) : 0;
  const videoStatusLabel = videoState ? ({ queued: '排队中', running: '生成中', succeeded: '已完成', failed: '失败' }[videoState.status] ?? videoState.status) : '';
  const hasCompletedOutput = Boolean(
    (kind === 'image' && imageResultUrl)
    || (kind === 'video' && videoState?.downloadUrl)
    || (kind === 'audio' && audioResultUrl)
    || (kind === 'chat' && chatHistory.length > 0),
  );
  const activeKindMeta = TASK_KINDS.find((item) => item.value === kind) ?? TASK_KINDS[0];
  const EmptyStateIcon = activeKindMeta.Icon;

  return (
    <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-12" data-testid="playground-v2">
      {/* Left 5/12: Controls Concentric Tray */}
      <section className="cms-tray min-w-0 lg:col-span-5">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Sparkles size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>推理参数台</span>
            {readyModelCountForKind > 0
              ? <span className="cms-badge cms-badge-success font-mono-data">{readyModelCountForKind} 就绪</span>
              : <span className="cms-badge cms-badge-neutral">无就绪实例</span>}
          </span>
          <div className="flex items-center gap-1.5">
            {(() => {
              const safeComfyUrl = safeHttpOrRelativeUrl(readyComfyRuntime?.comfy_url);
              return safeComfyUrl ? (
                <a href={safeComfyUrl} target="_blank" rel="noopener noreferrer" className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                  <Workflow size={13} aria-hidden="true" /><span>ComfyUI</span>
                </a>
              ) : null;
            })()}
            {kind === 'chat' && onOpenLlmApiDialog && (
              <button
                type="button"
                className="cms-btn cms-btn-secondary cms-btn-sm"
                onClick={() => onOpenLlmApiDialog({ runtimeId: readyLlmRuntime?.id ?? null, modelId: selectedModel || null })}
                data-testid="playground-llm-api-btn"
              >
                <Code2 size={13} aria-hidden="true" /><span>API 接入</span>
              </button>
            )}
            {kind === 'audio' && (
              <Link
                to="/voices"
                className="cms-btn cms-btn-secondary cms-btn-sm no-underline"
                data-testid="playground-open-voice-studio-link"
              >
                <AudioLines size={13} aria-hidden="true" /><span>语音与音色工坊</span>
              </Link>
            )}
          </div>
        </div>

        <div className="cms-tray-inner">
          <form ref={formRef} onSubmit={(e) => void handleSubmit(e)} className="flex min-w-0 flex-col gap-4">
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id="pg-task-kind-label" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>任务模式</span>
              <div role="group" aria-labelledby="pg-task-kind-label" className="cms-segmented grid w-full grid-cols-2 sm:grid-cols-4">
                {TASK_KINDS.map((item) => {
                  const Icon = item.Icon;
                  return (
                    <button
                      key={item.value}
                      type="button"
                      aria-pressed={kind === item.value}
                      data-testid={`playground-mode-${item.value}`}
                      className="cms-segmented-btn min-w-0 justify-center px-2"
                      onClick={() => { setKind(item.value); resetMediaOutputs(); }}
                    >
                      <Icon size={14} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
                      <span className="truncate">{item.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex min-w-0 flex-col gap-1.5">
              <label htmlFor="pg-model" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>目标模型</label>
              <select id="pg-model" name="model" className="cms-select w-full text-xs" value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)} disabled={modelOptions.length === 0}>
                {modelOptions.length === 0 ? <option value="">暂无该类型模型</option> : modelOptions.map((opt) => <option key={opt.id} value={opt.id}>{opt.label} — {opt.statusTag}</option>)}
              </select>
            </div>

            <div className="flex min-w-0 flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="pg-prompt" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  {kind === 'audio' ? '合成文本 (Input)' : kind === 'chat' ? '发送消息 (支持多轮上下文)' : '提示词 (Prompt)'}
                </label>
                <span className="hidden font-mono-data text-[11px] sm:inline" style={{ color: 'var(--text-muted)' }}>Ctrl / ⌘ + Enter</span>
              </div>
              <textarea
                id="pg-prompt"
                name="prompt"
                rows={kind === 'chat' ? 3 : 4}
                className="cms-input cms-textarea text-sm"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={handleTextareaKeyDown}
                placeholder={kind === 'audio' ? '输入要合成的语音文本…' : kind === 'chat' ? '输入问题或继续追问…' : '描述画面主体、光影、材质、镜头景别与构图…'}
              />
            </div>

            {kind === 'image' && (
              <div className="flex min-w-0 flex-col gap-1.5">
                <label htmlFor="pg-image-size" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>输出分辨率</label>
                <select id="pg-image-size" name="image_size" className="cms-select font-mono-data" value={imageSize} onChange={(e) => setImageSize(e.target.value)}>
                  {IMAGE_SIZES.map((sz) => <option key={sz} value={sz}>{sz}</option>)}
                </select>
              </div>
            )}

            {kind === 'video' && (
              <div className="flex min-w-0 flex-col gap-1.5">
                <label htmlFor="pg-video-duration" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>视频时长 (秒)</label>
                <select id="pg-video-duration" name="video_duration" className="cms-select font-mono-data" value={videoDuration} onChange={(e) => setVideoDuration(Number(e.target.value))}>
                  {VIDEO_DURATIONS.map((sec) => <option key={sec} value={sec}>{sec} 秒</option>)}
                </select>
              </div>
            )}

            {kind === 'audio' && (
              <div className="flex min-w-0 flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div role="group" aria-label="语音合成子模式" className="cms-segmented grid w-full grid-cols-2">
                    <button
                      type="button"
                      aria-pressed={audioSubMode === 'speech'}
                      data-testid="pg-audio-mode-speech"
                      className="cms-segmented-btn justify-center"
                      onClick={() => setAudioSubMode('speech')}
                    >
                      <Volume2 size={13} aria-hidden="true" /><span>原生 / 音色库配音</span>
                    </button>
                    <button
                      type="button"
                      aria-pressed={audioSubMode === 'clone'}
                      data-testid="pg-audio-mode-clone"
                      className="cms-segmented-btn justify-center"
                      onClick={() => setAudioSubMode('clone')}
                    >
                      <Mic size={13} aria-hidden="true" /><span>声音克隆 (Clone)</span>
                    </button>
                  </div>
                </div>

                <div className="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="flex min-w-0 flex-col gap-1">
                    <label htmlFor="pg-tts-language" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>目标语言 (Language)</label>
                    <select id="pg-tts-language" name="tts_language" className="cms-select text-xs" value={ttsLanguage} onChange={(e) => setTtsLanguage(e.target.value)}>
                      {AUDIO_LANGUAGES.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
                    </select>
                  </div>
                  <div className="flex min-w-0 flex-col gap-1">
                    <label htmlFor="pg-tts-format" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>音频格式</label>
                    <select id="pg-tts-format" name="tts_format" className="cms-select font-mono-data text-xs" value={ttsFormat} onChange={(e) => setTtsFormat(e.target.value as 'wav' | 'mp3')}>
                      <option value="wav">wav</option>
                      <option value="mp3">mp3</option>
                    </select>
                  </div>
                </div>

                {selectedModel.toLowerCase().includes('kokoro') && ttsLanguage === 'de' && (
                  <div className="rounded-lg border px-3 py-2 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', borderColor: 'var(--warning-border)' }}>
                    Kokoro-82M 官方暂不支持德语 (DE)；德语配音建议切换至 Qwen3-TTS、VoxCPM2 或 OmniVoice。
                  </div>
                )}

                {audioSubMode === 'speech' ? (
                  <div className="cms-card-inset space-y-2 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <label htmlFor="pg-tts-voice-select" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>选择音色（支持我的音色库 voc_*）</label>
                      <Link to="/voices/bank" className="text-[11px] font-medium no-underline hover:underline" style={{ color: 'var(--accent)' }}>
                        管理音色库 →
                      </Link>
                    </div>
                    <select
                      id="pg-tts-voice-select"
                      data-testid="pg-tts-voice-select"
                      className="cms-select text-xs"
                      value={
                        (voiceCatalog?.custom_voices.some((v) => v.id === ttsVoice) || voiceCatalog?.native_voices.some((nv) => nv.id === ttsVoice))
                          ? ttsVoice
                          : '__custom__'
                      }
                      onChange={(e) => { if (e.target.value !== '__custom__') setTtsVoice(e.target.value); }}
                    >
                      {(voiceCatalog?.custom_voices.length ?? 0) > 0 && (
                        <optgroup label="我的音色库 (Clone / Design / LoRA)">
                          {(voiceCatalog?.custom_voices ?? []).map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.name} [{v.voice_type === 'finetuned' ? 'LoRA' : v.voice_type}] · {v.id}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {(voiceCatalog?.native_voices.length ?? 0) > 0 && (
                        <optgroup label="官方原生音色">
                          {(voiceCatalog?.native_voices ?? []).map((nv) => (
                            <option key={`${nv.model}-${nv.id}`} value={nv.id}>
                              {nv.name} ({nv.id} · {nv.model})
                            </option>
                          ))}
                        </optgroup>
                      )}
                      <option value="__custom__">自定义音色 ID（下方手动输入）</option>
                    </select>
                    <input
                      id="pg-tts-voice"
                      name="tts_voice"
                      type="text"
                      aria-label="音色标识 (Voice ID)"
                      className="cms-input font-mono-data text-xs"
                      autoCorrect="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      value={ttsVoice}
                      onChange={(e) => setTtsVoice(e.target.value)}
                      placeholder="Ryan / af_heart / voc_xxx"
                    />
                  </div>
                ) : (
                  <div className="cms-card-inset space-y-2.5 p-3" data-testid="pg-audio-clone-panel">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                        <Upload size={13} aria-hidden="true" /><span>参考音色音频（建议 3–15 秒纯净人声）</span>
                      </span>
                      {(cloneFile || cloneAssetId) && (
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => { setCloneFile(null); setCloneAssetId(''); }}>
                          <X size={12} aria-hidden="true" /><span>清除</span>
                        </button>
                      )}
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <input
                        id="pg-clone-file"
                        type="file"
                        accept="audio/*"
                        aria-label="上传参考音频文件"
                        onChange={(e) => {
                          const f = e.target.files?.[0] ?? null;
                          setCloneFile(f);
                          if (f) setCloneAssetId('');
                        }}
                        className="block w-full text-xs"
                        style={{ color: 'var(--text-secondary)' }}
                      />
                      {libraryAudios.length > 0 && (
                        <select
                          aria-label="或从资产库选择音频"
                          className="cms-select text-xs"
                          style={{ minBlockSize: 32 }}
                          value={cloneAssetId}
                          onChange={(e) => {
                            setCloneAssetId(e.target.value);
                            if (e.target.value) setCloneFile(null);
                          }}
                        >
                          <option value="">或从资产库选择音频…</option>
                          {libraryAudios.map((a) => <option key={a.id} value={a.id}>{a.title || a.filename}</option>)}
                        </select>
                      )}
                    </div>
                    <div className="flex flex-col gap-1">
                      <label htmlFor="pg-clone-ref-text" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>参考音频原话文本 (可选，Qwen3-TTS / VoxCPM2 开启 ICL 高保真)</label>
                      <input
                        id="pg-clone-ref-text"
                        type="text"
                        className="cms-input text-xs"
                        value={cloneRefText}
                        onChange={(e) => setCloneRefText(e.target.value)}
                        placeholder="留空自动使用 x-vector 声纹克隆或自动识别"
                      />
                    </div>
                  </div>
                )}

                <div className="cms-card-inset flex min-w-0 flex-col gap-2.5 p-3">
                  <div className="flex items-center justify-between gap-2"><label htmlFor="pg-tts-speed" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>语速倍率 (0.5–2.0)</label><span className="font-mono-data text-xs" style={{ color: 'var(--text-secondary)' }}>{ttsSpeed.trim() ? `${ttsSpeed}x` : '默认'}</span></div>
                  <div className="flex items-center gap-3">
                    <input type="range" min={0.5} max={2.0} step={0.05} aria-label="语速倍率滑块" className="min-w-0 flex-1 accent-[var(--accent)]" value={ttsSpeed.trim() ? Number(ttsSpeed) : 1} onChange={(e) => setTtsSpeed(e.target.value)} />
                    <input id="pg-tts-speed" name="tts_speed" type="number" min={0.5} max={2.0} step={0.05} placeholder="1.0" className="cms-input font-mono-data w-20 shrink-0 text-xs" value={ttsSpeed} onChange={(e) => setTtsSpeed(e.target.value)} />
                  </div>
                  <div className="grid min-w-0 grid-cols-1 gap-2.5 sm:grid-cols-2">
                    <div className="flex min-w-0 flex-col gap-1"><label htmlFor="pg-tts-instruct" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>指令控制 (Instruct)</label><input id="pg-tts-instruct" name="tts_instruct" type="text" className="cms-input text-xs" value={ttsInstruct} onChange={(e) => setTtsInstruct(e.target.value)} placeholder="语速平稳、略带笑意" /></div>
                    <div className="flex min-w-0 flex-col gap-1"><label htmlFor="pg-tts-emotion" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>情感风格 (Emotion)</label><input id="pg-tts-emotion" name="tts_emotion" type="text" className="cms-input text-xs" value={ttsEmotion} onChange={(e) => setTtsEmotion(e.target.value)} placeholder="calm / cheerful" /></div>
                  </div>
                </div>
              </div>
            )}

            {kind === 'chat' && (
              <div className="flex min-w-0 flex-col gap-3">
                <div className="cms-card-inset space-y-2.5 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      <ImagePlus size={14} strokeWidth={1.75} aria-hidden="true" /><span>多模态图像附件（VLM 可选）</span>
                    </span>
                    {chatImageDataUrl && (
                      <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={clearChatImage}>
                        <X size={12} aria-hidden="true" /><span>清除</span>
                      </button>
                    )}
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <input ref={chatImageInputRef} id="pg-chat-image" name="chat_image" type="file" accept="image/png,image/jpeg,image/webp,image/gif" onChange={handleChatImageChange} className="block w-full text-xs" style={{ color: 'var(--text-secondary)' }} />
                    {libraryImages.length > 0 && (
                      <select
                        aria-label="从资产库选取参考图"
                        data-testid="playground-asset-image-picker"
                        className="cms-select text-xs"
                        style={{ minBlockSize: 32 }}
                        disabled={loadingAssetImg}
                        value=""
                        onChange={(e) => { if (e.target.value) void handleAttachLibraryAsset(e.target.value); }}
                      >
                        <option value="">{loadingAssetImg ? '载入资产中…' : '或从资产库选取图片…'}</option>
                        {libraryImages.map((a) => <option key={a.id} value={a.id}>{a.title || a.filename}</option>)}
                      </select>
                    )}
                  </div>
                  {chatImageDataUrl && (
                    <div className="flex items-center gap-2.5 pt-1">
                      <img src={chatImageDataUrl} alt="已附加的多模态测试图像" className="h-11 w-11 shrink-0 rounded-lg object-cover" style={{ border: '1px solid var(--border-subtle)' }} />
                      <span className="font-mono-data min-w-0 truncate text-xs" style={{ color: 'var(--text-secondary)' }}>{chatImageName || '已附加图像'}</span>
                    </div>
                  )}
                </div>

                <details className="cms-details">
                  <summary>
                    <span className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs">
                      <span>对话参数与 System Prompt</span>
                      <span className="font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                        T={chatTemperature} · Max {chatMaxTokens} · {chatStream ? 'SSE' : 'Sync'}
                      </span>
                    </span>
                  </summary>
                  <div className="space-y-2.5 p-3">
                    <div className="flex flex-col gap-1">
                      <label htmlFor="pg-system-prompt" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>系统提示词 (System Prompt)</label>
                      <textarea id="pg-system-prompt" name="system_prompt" rows={2} className="cms-input cms-textarea text-xs" value={systemPrompt} onChange={(e) => setSystemPrompt(e.target.value)} placeholder="设定角色、格式或语言风格…" />
                    </div>
                    <div className="grid grid-cols-2 gap-2.5">
                      <div className="flex flex-col gap-1">
                        <label htmlFor="pg-chat-temperature" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>Temperature</label>
                        <input id="pg-chat-temperature" name="temperature" type="number" min={0} max={2} step={0.1} className="cms-input font-mono-data text-xs" value={chatTemperature} onChange={(e) => setChatTemperature(e.target.value)} />
                      </div>
                      <div className="flex flex-col gap-1">
                        <label htmlFor="pg-chat-max-tokens" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>Max Tokens</label>
                        <input id="pg-chat-max-tokens" name="max_tokens" type="number" min={1} max={32768} step={1} className="cms-input font-mono-data text-xs" value={chatMaxTokens} onChange={(e) => setChatMaxTokens(e.target.value)} />
                      </div>
                    </div>
                    <label htmlFor="pg-chat-stream" className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium" style={{ color: 'var(--text-primary)' }}>
                      <span>流式输出 (SSE)</span>
                      <input id="pg-chat-stream" name="chat_stream" type="checkbox" checked={chatStream} onChange={(e) => setChatStream(e.target.checked)} className="h-4 w-4 cursor-pointer accent-[var(--accent)]" />
                    </label>
                  </div>
                </details>
              </div>
            )}

            <div className="flex min-w-0 flex-col gap-2">
              {(kind === 'image' || kind === 'video') && (
                <details ref={workflowDetailsRef} className="cms-card-inset group min-w-0">
                  <summary className="flex min-h-[40px] cursor-pointer list-none items-center justify-between gap-2 px-3 py-1.5 text-xs font-medium select-none [&::-webkit-details-marker]:hidden" style={{ color: 'var(--text-primary)' }}>
                    <span className="flex min-w-0 items-center gap-1.5"><ChevronRight size={13} className="shrink-0 transition-transform group-open:rotate-90" aria-hidden="true" /><Workflow size={13} className="shrink-0" aria-hidden="true" /><span className="truncate">自定义 ComfyUI API Workflow JSON</span></span>
                    {hasCustomWorkflow && <span className="cms-badge cms-badge-info shrink-0">已覆盖</span>}
                  </summary>
                  <div className="flex flex-col gap-1.5 border-t px-3 pb-3 pt-2" style={{ borderColor: 'var(--border-subtle)' }}>
                    <textarea ref={workflowTextareaRef} id="pg-custom-workflow" rows={4} spellCheck={false} className="cms-input cms-textarea font-mono-data text-xs" value={customWorkflowText} onChange={(e) => setCustomWorkflowText(e.target.value)} placeholder='{"3":{"class_type":"KSampler","inputs":{"seed":42}}}' />
                  </div>
                </details>
              )}
              <details className="cms-card-inset group min-w-0">
                <summary className="flex min-h-[40px] cursor-pointer list-none items-center justify-between gap-2 px-3 py-1.5 text-xs font-medium select-none [&::-webkit-details-marker]:hidden" style={{ color: 'var(--text-primary)' }}>
                  <span className="flex min-w-0 items-center gap-1.5"><ChevronRight size={13} className="shrink-0 transition-transform group-open:rotate-90" aria-hidden="true" /><KeyRound size={13} className="shrink-0" aria-hidden="true" /><span className="truncate">使用指定 API Key 鉴权测试</span></span>
                  {hasCustomApiKey && <span className="cms-badge cms-badge-info shrink-0">已指定</span>}
                </summary>
                <div className="flex flex-col gap-1.5 border-t px-3 pb-3 pt-2" style={{ borderColor: 'var(--border-subtle)' }}>
                  <input id="pg-api-key" name="custom_api_key" type="password" autoComplete="off" className="cms-input font-mono-data text-xs" value={customApiKey} onChange={(e) => setCustomApiKey(e.target.value)} placeholder="sk-colab-..." />
                </div>
              </details>
            </div>

            <div className="flex items-center gap-2 pt-1">
              <button
                type="submit"
                className="cms-btn cms-btn-primary min-h-[42px] flex-1"
                disabled={!canUse || submitting || !selectedModel || !prompt.trim()}
                title={!canUse ? '当前角色为只读或无 playground:use 权限' : undefined}
                data-testid="playground-submit-btn"
              >
                {submitting
                  ? <><Loader2 size={15} className="animate-spin" aria-hidden="true" /><span>{kind === 'chat' ? '流式生成中…' : '推理执行中…'}</span></>
                  : <><Sparkles size={15} aria-hidden="true" /><span>{!canUse ? '只读模式（无推理权限）' : kind === 'chat' ? '发送消息' : '提交推理请求'}</span></>}
              </button>
              {kind === 'chat' && submitting && (
                <button type="button" className="cms-btn cms-btn-danger-outline min-h-[42px] shrink-0" onClick={handleStopChat} data-testid="playground-stop-btn">
                  <Square size={14} aria-hidden="true" /><span>停止生成</span>
                </button>
              )}
            </div>
          </form>
        </div>
      </section>

      {/* Right 7/12: Output / Multi-Turn Chat Concentric Tray */}
      <section className="cms-tray flex min-w-0 flex-col lg:col-span-7">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <span>{kind === 'chat' ? `多轮对话窗口 (${Math.ceil(chatHistory.length / 2)} 轮)` : '推理输出预览'}</span>
            {videoState && <span className="cms-badge cms-badge-info font-mono-data">{videoStatusLabel} · {videoProgressPct}%</span>}
            {kind === 'chat' && submitting && (
              <span className="cms-badge cms-badge-info"><span className="cms-status-dot animate-pulse" aria-hidden="true" /><span>流式输出</span></span>
            )}
          </span>
          {kind === 'chat' && chatHistory.length > 0 && (
            <div className="flex items-center gap-1.5">
              {canUse && (
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={submitting} onClick={handleRetryLastTurn} data-testid="playground-retry-turn-btn">
                  <RotateCcw size={12} aria-hidden="true" /><span>重生成上轮</span>
                </button>
              )}
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={submitting} onClick={() => setChatHistory([])} data-testid="playground-clear-chat-btn">
                <Trash2 size={12} aria-hidden="true" /><span>清空对话</span>
              </button>
            </div>
          )}
        </div>

        <div className="cms-tray-inner flex flex-1 flex-col gap-4">
          {gatewayError && (
            <div role="alert" className="flex items-start gap-2.5 rounded-xl p-3.5 text-sm" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
              <AlertCircle size={16} className="mt-0.5 shrink-0" aria-hidden="true" />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="font-semibold">{gatewayError.status ? `网关错误 HTTP ${gatewayError.status}` : '请求失败'}{gatewayError.code ? ` (${gatewayError.code})` : ''}</div>
                <div className="break-words text-xs leading-relaxed">{gatewayError.message}</div>
              </div>
            </div>
          )}

          {kind === 'image' && imageResultUrl && (
            <div className="flex min-w-0 flex-col gap-3">
              <div className="cms-card-inset flex items-center justify-center overflow-hidden p-2" style={{ aspectRatio: getImageAspectRatio(imageResultSize) }}>
                <img src={imageResultUrl} alt="推理生成的图像" className="h-full max-h-[540px] w-full rounded object-contain" />
              </div>
              <div className="flex flex-wrap justify-end gap-2">
                {canUse && (
                  <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={savingAsset || savedAssetTag === 'image'} onClick={() => void handleSaveToAssetLibrary()} data-testid="playground-save-asset-btn">
                    {savedAssetTag === 'image' ? <Check size={13} aria-hidden="true" /> : <BookmarkPlus size={13} aria-hidden="true" />}
                    <span>{savedAssetTag === 'image' ? '已存入资产库' : savingAsset ? '转存中…' : '存入资产库'}</span>
                  </button>
                )}
                <a href={imageResultUrl} download="generated.png" className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                  <Download size={13} aria-hidden="true" /><span>下载图像</span>
                </a>
              </div>
            </div>
          )}

          {kind === 'video' && videoState && (
            <div className="flex min-w-0 flex-col gap-3">
              <div className="cms-card-inset flex flex-col gap-2 p-3.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono-data truncate" style={{ color: 'var(--text-secondary)' }} title={videoState.jobId}>Job: {videoState.jobId}</span>
                  <span className="cms-num shrink-0 font-semibold" style={{ color: 'var(--text-primary)' }}>{videoProgressPct}%</span>
                </div>
                <progress className={`cms-progress ${videoState.status === 'failed' ? 'cms-progress-danger' : ''}`} max={100} value={videoProgressPct} />
                {videoState.errorMessage && <div style={{ color: 'var(--danger-text)' }}>{videoState.errorMessage}</div>}
              </div>
              {videoState.downloadUrl ? (
                <>
                  <video src={videoState.downloadUrl} controls className="max-h-[480px] w-full rounded-lg bg-black" />
                  <div className="flex flex-wrap justify-end gap-2">
                    {canUse && (
                      <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={savingAsset || savedAssetTag === 'video'} onClick={() => void handleSaveToAssetLibrary()} data-testid="playground-save-asset-btn">
                        {savedAssetTag === 'video' ? <Check size={13} aria-hidden="true" /> : <BookmarkPlus size={13} aria-hidden="true" />}
                        <span>{savedAssetTag === 'video' ? '已存入资产库' : savingAsset ? '转存中…' : '存入资产库'}</span>
                      </button>
                    )}
                    <a href={videoState.downloadUrl} download={`video-${videoState.jobId}.mp4`} className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                      <Download size={13} aria-hidden="true" /><span>下载视频</span>
                    </a>
                  </div>
                </>
              ) : !gatewayError ? (
                <div className="cms-card-inset flex aspect-video min-h-[200px] flex-col items-center justify-center gap-2 p-6 text-center text-xs" style={{ color: 'var(--text-secondary)' }}>
                  <Loader2 size={24} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                  <span className="font-medium" style={{ color: 'var(--text-primary)' }}>正在轮询异步视频生成进度…</span>
                </div>
              ) : null}
            </div>
          )}

          {kind === 'audio' && audioResultUrl && (
            <div className="cms-card-inset flex min-w-0 flex-col gap-3 p-4">
              <audio src={audioResultUrl} controls className="w-full" />
              <div className="flex flex-wrap justify-end gap-2">
                {canUse && (
                  <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" disabled={savingAsset || savedAssetTag === 'audio'} onClick={() => void handleSaveToAssetLibrary()} data-testid="playground-save-asset-btn">
                    {savedAssetTag === 'audio' ? <Check size={13} aria-hidden="true" /> : <BookmarkPlus size={13} aria-hidden="true" />}
                    <span>{savedAssetTag === 'audio' ? '已存入资产库' : savingAsset ? '上传入库中…' : '存入资产库'}</span>
                  </button>
                )}
                <a href={audioResultUrl} download={`speech.${audioExt}`} className="cms-btn cms-btn-secondary cms-btn-sm no-underline">
                  <Download size={13} aria-hidden="true" /><span>下载音频 (.{audioExt})</span>
                </a>
              </div>
            </div>
          )}

          {/* Multi-Turn Chat Stream with Collapsible <think> + TTFT & Speed Metrics */}
          {kind === 'chat' && chatHistory.length > 0 && (
            <div ref={chatScrollRef} className="flex max-h-[560px] min-h-[340px] flex-1 flex-col gap-3 overflow-y-auto pr-1" data-testid="playground-chat-thread">
              {chatHistory.map((turn, idx) => {
                const isLastAssistant = turn.role === 'assistant' && idx === chatHistory.length - 1;
                if (turn.role === 'user') {
                  return (
                    <div key={turn.id} className="ms-auto max-w-[88%] rounded-2xl px-4 py-2.5 text-sm" style={{ backgroundColor: 'var(--text-primary)', color: 'var(--bg-surface)' }}>
                      {turn.imageDataUrl && (
                        <div className="mb-2 flex items-center gap-2">
                          <img src={turn.imageDataUrl} alt={turn.imageName || '用户附图'} className="h-14 w-14 rounded-lg object-cover" />
                          {turn.imageName && <span className="truncate font-mono-data text-[11px] opacity-80">{turn.imageName}</span>}
                        </div>
                      )}
                      <div className="whitespace-pre-wrap break-words leading-relaxed">{turn.rawText}</div>
                    </div>
                  );
                }

                const parsed = splitThinkingBlock(turn.rawText);
                return (
                  <div key={turn.id} className="cms-card-inset space-y-2.5 p-3.5 text-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="font-mono-data font-semibold" style={{ color: 'var(--text-secondary)' }}>
                        {selectedModel}
                        {turn.aborted && ' · 已中止'}
                      </span>
                      <div className="flex flex-wrap items-center gap-2 font-mono-data" style={{ color: 'var(--text-muted)' }}>
                        {turn.ttftMs != null && <span>TTFT {turn.ttftMs}ms</span>}
                        {turn.totalMs != null && <span>{(turn.totalMs / 1000).toFixed(2)}s</span>}
                        {turn.estTokPerSec != null && <span>~{turn.estTokPerSec} tok/s</span>}
                        {turn.rawText.trim().length > 0 && (
                          <button
                            type="button"
                            className="cms-btn cms-btn-ghost cms-btn-sm"
                            style={{ minBlockSize: 24, padding: '2px 6px' }}
                            onClick={() => handleCopyText(turn.id, parsed.answer || turn.rawText)}
                          >
                            {copiedTurnId === turn.id ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
                            <span>{copiedTurnId === turn.id ? '已复制' : '复制'}</span>
                          </button>
                        )}
                      </div>
                    </div>

                    {parsed.thinking && (
                      <details className="rounded-lg border px-3 py-2 text-xs" open={parsed.thinkingOpen} style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}>
                        <summary className="cursor-pointer font-medium select-none" style={{ color: 'var(--text-muted)' }}>
                          {parsed.thinkingOpen ? '深度思考过程（推理中…）' : `展开思考过程（${parsed.thinking.length} 字）`}
                        </summary>
                        <div className="mt-2 whitespace-pre-wrap break-words font-mono-data text-[11px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                          {parsed.thinking}
                        </div>
                      </details>
                    )}

                    <div
                      id={isLastAssistant ? 'pg-chat-output' : undefined}
                      className="whitespace-pre-wrap break-words leading-relaxed"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      {parsed.answer || (!parsed.thinking && isLastAssistant && submitting ? '正在等待首个 Token…' : '')}
                    </div>

                    {turn.toolCalls && (
                      <pre className="cms-terminal overflow-x-auto rounded-lg p-2.5 text-[11px]">{turn.toolCalls}</pre>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {!hasCompletedOutput && !videoState && !gatewayError && (
            <div className="cms-card-inset flex min-h-[320px] flex-1 flex-col items-center justify-center gap-2.5 p-8 text-center" style={{ color: 'var(--text-muted)' }}>
              {submitting ? (
                <>
                  <Loader2 size={28} strokeWidth={1.6} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                  <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>正在向推理网关提交请求…</p>
                </>
              ) : (
                <>
                  <EmptyStateIcon size={28} strokeWidth={1.5} style={{ color: 'var(--text-secondary)' }} aria-hidden="true" />
                  <p className="m-0 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>{activeKindMeta.emptyTitle}</p>
                  <p className="m-0 max-w-sm text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>{activeKindMeta.emptyHint}</p>
                  {kind === 'chat' && libraryImages.length > 0 && (
                    <span className="inline-flex items-center gap-1 font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      <FolderOpen size={12} aria-hidden="true" /><span>左侧可直接从资产库选取 {libraryImages.length} 张参考图用于 VLM 问答</span>
                    </span>
                  )}
                </>
              )}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
