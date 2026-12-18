import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  AlertTriangle, ArrowRightLeft, BookmarkCheck, BookmarkPlus, Box, Check, Cpu,
  FileCode2, FolderSync, Gauge, Layers, Mic, RotateCcw, Search, ShieldAlert, Sliders, Sparkles, Zap,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import { isLlamaServerModel } from '../features/fleet/poolUtils';
import type {
  CatalogResponseDTO, GDriveSyncDir, GpuProfileDTO, GpuType, InstanceMode, KeepAlivePolicy, LaunchMode,
  ModelSpecDTO, NotebookCellDTO, ProvisionRetryMode, RuntimeDTO, RuntimeNotebookDTO,
} from '../types/api';

function formatGpuVramLabel(g: GpuProfileDTO): string {
  const vars = g.variants ?? [];
  if (vars.length > 1) {
    const uniq = Array.from(new Set(vars.map((v) => v.vram_gb))).sort((a, b) => a - b);
    if (uniq.length > 1) return `${uniq.join('/')} GB`;
  }
  return `${g.vram_gb} GB`;
}

function formatGpuRateRange(g: GpuProfileDTO, opts?: { withPrefix?: boolean }): string {
  const withPrefix = Boolean(opts?.withPrefix);
  const vars = g.variants ?? [];
  if (vars.length > 1) {
    const rates = vars.map((v) => v.cu_per_hour);
    const lo = Math.min(...rates), hi = Math.max(...rates);
    const anyCalibrated = vars.some((v) => v.cu_rate_source === 'calibrated' || v.cu_rate_source === 'custom');
    const core = Math.abs(hi - lo) >= 0.005 ? `${lo.toFixed(2)}–${hi.toFixed(2)}` : lo.toFixed(2);
    return withPrefix && !anyCalibrated ? `约 ${core} CU/hr` : `${core} CU/hr`;
  }
  const exact = g.cu_rate_source === 'calibrated' || g.cu_rate_source === 'custom';
  return withPrefix && !exact ? `约 ${g.cu_per_hour.toFixed(2)} CU/hr` : `${g.cu_per_hour.toFixed(2)} CU/hr`;
}
import { GDrivePersistenceFields } from './GDrivePersistenceFields';
import { HfModelSearchCombobox } from './HfModelSearchCombobox';
import { ModalSheet } from './ui/ModalSheet';

export interface LauncherPreset {
  gpuType?: GpuType; models?: string[]; instanceMode?: InstanceMode; label?: string | null;
  idleTimeoutSec?: number; keepAlivePolicy?: KeepAlivePolicy; warmupModels?: boolean;
  highMem?: boolean; maxDailyRespawns?: number; minBalanceCuFloor?: number; replaceRuntimeId?: string | null;
  provisionRetryMode?: ProvisionRetryMode; provisionMaxRetries?: number; provisionRetryIntervalSec?: number;
  launchMode?: LaunchMode; notebookId?: string | null; gdriveEnabled?: boolean;
  gdriveFolder?: string; gdriveSyncDirs?: GDriveSyncDir[]; syncOutputsToVps?: boolean;
}

export interface GpuLauncherDialogProps {
  open: boolean; catalog: CatalogResponseDTO | null; defaultIdleTimeoutSec: number;
  defaultProvisionRetryMode?: ProvisionRetryMode; defaultProvisionMaxRetries?: number; defaultProvisionRetryIntervalSec?: number;
  activeGpuCount: number; maxConcurrentGpus: number; canManageCatalog?: boolean;
  initialPreset?: LauncherPreset | null; onClose: () => void;
  onCatalogUpdated?: (catalog: CatalogResponseDTO) => void; onLaunched: (runtime: RuntimeDTO) => Promise<void> | void;
}

const CUSTOM_PRESET_KEY = 'cms_launcher_custom_preset_v1';
const SINGLE_SHAPE_HIGH_MEM_GPUS = new Set<GpuType>(['L4', 'G4', 'H100']);
const DEFAULT_SYNC_DIRS: GDriveSyncDir[] = ['outputs', 'workspace', 'comfy_user', 'models', 'hf_cache', 'custom_nodes'];

const INSTANCE_MODES: ReadonlyArray<{ value: InstanceMode; title: string; desc: string }> = [
  { value: 'single', title: '单模型独占', desc: '整卡独占挂载 1 个模型，适合 LLM 常驻或大模型满载推理。' },
  { value: 'multi', title: '多模混部', desc: '单卡挂载多个模型并预留安全显存余量，适合图像 + TTS 协同（Co-Host）。' },
  { value: 'standalone_comfy', title: '纯净 ComfyUI', desc: '免选目录模型，预装 Manager / VHS / GGUF / 缺模热下载桥，自由画布按需补齐。' },
];

const STANDALONE_PACKS = [
  ['ComfyUI-Manager', '画布内直接检索与安装社区节点'],
  ['VideoHelperSuite + ffmpeg', '视频帧编解码与 MP4 / GIF 导出'],
  ['ComfyUI-GGUF', '原生支持 GGUF Q4/Q8 量化权重'],
  ['cms_studio_bridge', '实时硬件遥测与工作流缺模热下载'],
] as const;

const KEEP_ALIVE_OPTIONS: ReadonlyArray<{ value: KeepAlivePolicy; title: string; desc: string }> = [
  { value: 'idle_reap', title: '空闲自动回收', desc: '超时释放 GPU，最省 CU。' },
  { value: 'manual_sticky', title: '单周期常驻', desc: '忽略空闲超时，手动停或满 24h。' },
  { value: 'auto_respawn', title: '准 7×24 保活', desc: '掉线自动重建，内置余额熔断。' },
];

type ModelKindFilter = 'all' | 'chat' | 'image' | 'video' | 'audio';
const MODEL_KIND_FILTERS: ReadonlyArray<{ id: ModelKindFilter; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'chat', label: 'LLM 对话' },
  { id: 'image', label: '图像' },
  { id: 'video', label: '视频' },
  { id: 'audio', label: '语音 TTS' },
];

function loadSavedPreset(): LauncherPreset | null {
  try {
    const raw = window.localStorage.getItem(CUSTOM_PRESET_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as LauncherPreset;
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

export function GpuLauncherDialog({
  open, catalog, defaultIdleTimeoutSec,
  defaultProvisionRetryMode = 'fixed_count', defaultProvisionMaxRetries = 10, defaultProvisionRetryIntervalSec = 15,
  activeGpuCount, maxConcurrentGpus,
  canManageCatalog = false, initialPreset = null, onClose, onCatalogUpdated, onLaunched,
}: GpuLauncherDialogProps) {
  const formId = useId();
  const modeHeadingId = useId();
  const retryHintId = useId();
  const submitLockRef = useRef(false);
  const wasOpenRef = useRef(false);
  const reqSeqRef = useRef(0);

  const gpus = useMemo(() => catalog?.gpus ?? [], [catalog]);
  const allModels = useMemo(() => catalog?.models ?? [], [catalog]);

  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  const [savedPreset, setSavedPreset] = useState<LauncherPreset | null>(() => loadSavedPreset());
  const [presetSavedFlash, setPresetSavedFlash] = useState(false);

  const [selectedGpu, setSelectedGpu] = useState<GpuType>('L4');
  const [instanceMode, setInstanceMode] = useState<InstanceMode>('single');
  const [kindFilter, setKindFilter] = useState<ModelKindFilter>('all');
  const [modelSearch, setModelSearch] = useState('');
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [label, setLabel] = useState('');
  const [idleTimeoutSec, setIdleTimeoutSec] = useState(defaultIdleTimeoutSec);
  const [keepAlivePolicy, setKeepAlivePolicy] = useState<KeepAlivePolicy>('idle_reap');
  const [warmupModels, setWarmupModels] = useState(true);
  const [maxDailyRespawns, setMaxDailyRespawns] = useState(3);
  const [minBalanceCuFloor, setMinBalanceCuFloor] = useState(200);
  const [provisionRetryMode, setProvisionRetryMode] = useState<ProvisionRetryMode>(defaultProvisionRetryMode);
  const [provisionMaxRetries, setProvisionMaxRetries] = useState(defaultProvisionMaxRetries);
  const [provisionRetryIntervalSec, setProvisionRetryIntervalSec] = useState(defaultProvisionRetryIntervalSec);
  const [highMem, setHighMem] = useState(false);
  const [allowFallback, setAllowFallback] = useState(false);
  const [highCostConfirmed, setHighCostConfirmed] = useState(false);
  const [launchMode, setLaunchMode] = useState<LaunchMode>('standard');
  const [notebooks, setNotebooks] = useState<RuntimeNotebookDTO[]>([]);
  const [selectedNotebookId, setSelectedNotebookId] = useState<string>('nb_builtin_studio_default');
  const [notebookCells, setNotebookCells] = useState<NotebookCellDTO[]>([]);
  const [gdriveEnabled, setGdriveEnabled] = useState(false);
  const [gdriveFolder, setGdriveFolder] = useState('ColabStudio');
  const [gdriveSyncDirs, setGdriveSyncDirs] = useState<GDriveSyncDir[]>(DEFAULT_SYNC_DIRS);
  const [syncOutputsToVps, setSyncOutputsToVps] = useState(true);
  const [gdriveSectionOpen, setGdriveSectionOpen] = useState(false);
  const [policySectionOpen, setPolicySectionOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const modeRef = useRef(instanceMode);
  modeRef.current = instanceMode;

  const applyPresetValues = (preset: LauncherPreset, scenarioTag: string | null = null) => {
    setActiveScenarioId(scenarioTag);
    setErrorMsg(null);
    setHighCostConfirmed(false);
    const nextMode: InstanceMode = preset.instanceMode ?? 'single';
    const nextLaunchMode: LaunchMode = preset.launchMode ?? 'standard';
    const nextGpu: GpuType = preset.gpuType && gpus.some((g) => g.gpu_type === preset.gpuType)
      ? preset.gpuType
      : (gpus[0]?.gpu_type ?? selectedGpu);

    setSelectedGpu(nextGpu);
    setInstanceMode(nextMode);
    modeRef.current = nextMode;
    setLaunchMode(nextLaunchMode);
    setLabel(preset.label ?? '');
    setIdleTimeoutSec(preset.idleTimeoutSec ?? defaultIdleTimeoutSec);
    setKeepAlivePolicy(preset.keepAlivePolicy ?? 'idle_reap');
    setWarmupModels(nextMode === 'standalone_comfy' ? false : (preset.warmupModels ?? true));
    setMaxDailyRespawns(preset.maxDailyRespawns ?? 3);
    setMinBalanceCuFloor(preset.minBalanceCuFloor ?? 200);
    setProvisionRetryMode(preset.provisionRetryMode ?? defaultProvisionRetryMode);
    setProvisionMaxRetries(preset.provisionMaxRetries ?? defaultProvisionMaxRetries);
    setProvisionRetryIntervalSec(preset.provisionRetryIntervalSec ?? defaultProvisionRetryIntervalSec);
    setHighMem(preset.highMem ?? false);
    reqSeqRef.current += 1;
    setSelectedNotebookId(preset.notebookId ?? 'nb_builtin_studio_default');
    setNotebookCells([]);
    setGdriveEnabled(preset.gdriveEnabled ?? (nextLaunchMode === 'notebook'));
    setGdriveFolder(preset.gdriveFolder ?? 'ColabStudio');
    setGdriveSyncDirs(preset.gdriveSyncDirs ?? DEFAULT_SYNC_DIRS);
    setSyncOutputsToVps(preset.syncOutputsToVps ?? true);
    setGdriveSectionOpen(Boolean(preset.gdriveEnabled ?? (nextLaunchMode === 'notebook')));
    setPolicySectionOpen(Boolean((preset.keepAlivePolicy ?? 'idle_reap') !== 'idle_reap' || preset.label));

    if (nextMode === 'standalone_comfy') {
      setSelectedModels([]);
    } else if (preset.models?.length) {
      const compat = allModels.filter((m) => m.compatible_gpus.includes(nextGpu));
      const valid = preset.models.filter((id) => compat.some((m) => m.id === id));
      setSelectedModels(
        nextMode === 'single'
          ? (valid[0] ? [valid[0]] : compat[0] ? [compat[0].id] : [])
          : (valid.length > 0 ? valid : compat[0] ? [compat[0].id] : []),
      );
    } else if (nextLaunchMode === 'notebook') {
      setSelectedModels([]);
    } else {
      const compat = allModels.filter((m) => m.compatible_gpus.includes(nextGpu));
      setSelectedModels(compat[0] ? [compat[0].id] : []);
    }
  };

  useEffect(() => {
    const justOpened = open && !wasOpenRef.current;
    wasOpenRef.current = open;
    if (!open) return;
    const effMode: InstanceMode = justOpened ? (initialPreset?.instanceMode ?? 'single') : modeRef.current;
    if (justOpened) {
      setActiveScenarioId(null);
      setErrorMsg(null); setHighCostConfirmed(false); setKindFilter('all'); setModelSearch('');
      setIdleTimeoutSec(initialPreset?.idleTimeoutSec ?? defaultIdleTimeoutSec);
      setKeepAlivePolicy(initialPreset?.keepAlivePolicy ?? 'idle_reap');
      setWarmupModels(effMode === 'standalone_comfy' ? false : (initialPreset?.warmupModels ?? true));
      setMaxDailyRespawns(initialPreset?.maxDailyRespawns ?? 3);
      setMinBalanceCuFloor(initialPreset?.minBalanceCuFloor ?? 200);
      setProvisionRetryMode(initialPreset?.provisionRetryMode ?? defaultProvisionRetryMode);
      setProvisionMaxRetries(initialPreset?.provisionMaxRetries ?? defaultProvisionMaxRetries);
      setProvisionRetryIntervalSec(initialPreset?.provisionRetryIntervalSec ?? defaultProvisionRetryIntervalSec);
      setHighMem(initialPreset?.highMem ?? false);
      setLabel(initialPreset?.label ?? '');
      setLaunchMode(initialPreset?.launchMode ?? 'standard');
      setSelectedNotebookId(initialPreset?.notebookId ?? 'nb_builtin_studio_default');
      setNotebookCells([]);
      const nextGdEn = initialPreset?.gdriveEnabled ?? (initialPreset?.launchMode === 'notebook');
      setGdriveEnabled(nextGdEn);
      setGdriveFolder(initialPreset?.gdriveFolder ?? 'ColabStudio');
      setGdriveSyncDirs(initialPreset?.gdriveSyncDirs ?? DEFAULT_SYNC_DIRS);
      setSyncOutputsToVps(initialPreset?.syncOutputsToVps ?? true);
      setGdriveSectionOpen(nextGdEn);
      setPolicySectionOpen(Boolean((initialPreset?.keepAlivePolicy ?? 'idle_reap') !== 'idle_reap' || initialPreset?.label));
      setInstanceMode(effMode); modeRef.current = effMode;
      if (initialPreset?.gpuType && gpus.some((g) => g.gpu_type === initialPreset.gpuType)) setSelectedGpu(initialPreset.gpuType);
      if (effMode === 'standalone_comfy') setSelectedModels([]);
      else if (initialPreset?.models?.length) setSelectedModels(effMode === 'single' ? [initialPreset.models[0]] : initialPreset.models);
      else if (initialPreset?.launchMode === 'notebook') setSelectedModels([]);
    }
    const effLaunchMode: LaunchMode = justOpened ? (initialPreset?.launchMode ?? 'standard') : launchMode;
    if (gpus.length > 0) {
      setSelectedGpu((prev) => {
        const target = justOpened && initialPreset?.gpuType && gpus.some((g) => g.gpu_type === initialPreset.gpuType) ? initialPreset.gpuType : prev;
        const initGpu = gpus.some((g) => g.gpu_type === target) ? target : gpus[0].gpu_type;
        if (effMode === 'standalone_comfy') setSelectedModels([]);
        else {
          const compat = allModels.filter((m) => m.compatible_gpus.includes(initGpu));
          setSelectedModels((pm) => {
            const v = pm.filter((id) => compat.some((m) => m.id === id));
            if (effLaunchMode === 'notebook') return v;
            return v.length > 0 ? v : compat.length > 0 ? [compat[0].id] : [];
          });
        }
        return initGpu;
      });
    }
  }, [open, defaultIdleTimeoutSec, defaultProvisionRetryMode, defaultProvisionMaxRetries, defaultProvisionRetryIntervalSec, gpus, allModels, initialPreset, launchMode]);

  useEffect(() => {
    if (!open || launchMode !== 'notebook') return;
    const seq = ++reqSeqRef.current;
    void adminClient.listNotebooks().then((list) => {
      if (seq !== reqSeqRef.current) return;
      setNotebooks(list);
      const chosen = list.find((n) => n.id === selectedNotebookId) ?? list[0];
      if (chosen) {
        setSelectedNotebookId(chosen.id);
        setNotebookCells((prev) => (prev.length > 0 ? prev : chosen.cells));
      }
    }).catch(() => {});
  }, [open, launchMode, selectedNotebookId]);

  // 5 Built-in Scenario Quick Presets adapted dynamically to current catalog
  const scenarioPresets = useMemo(() => {
    const hasGpu = (g: GpuType) => gpus.some((item) => item.gpu_type === g);
    const llmGpu: GpuType = hasGpu('L4') ? 'L4' : (gpus[0]?.gpu_type ?? 'L4');
    const ttsGpu: GpuType = hasGpu('T4') ? 'T4' : (hasGpu('L4') ? 'L4' : (gpus[0]?.gpu_type ?? 'L4'));
    const comfyGpu: GpuType = hasGpu('A100') ? 'A100' : (hasGpu('L4') ? 'L4' : (gpus[0]?.gpu_type ?? 'L4'));
    const cohostGpu: GpuType = gpus.find((g) => g.supports_cohost && g.vram_gb >= 40)?.gpu_type
      ?? gpus.find((g) => g.supports_cohost)?.gpu_type
      ?? comfyGpu;

    const llmModel = allModels.find((m) => (m.engine === 'llm' || m.kind === 'chat') && m.compatible_gpus.includes(llmGpu))
      ?? allModels.find((m) => m.engine === 'llm' || m.kind === 'chat');
    const ttsModel = allModels.find((m) => m.id === 'qwen3-tts' && m.compatible_gpus.includes(ttsGpu))
      ?? allModels.find((m) => (m.engine === 'tts' || m.kind === 'audio') && m.compatible_gpus.includes(ttsGpu))
      ?? allModels.find((m) => m.engine === 'tts' || m.kind === 'audio');
    const cohostImg = allModels.find((m) => m.engine === 'comfyui' && m.compatible_gpus.includes(cohostGpu));
    const cohostTts = allModels.find((m) => (m.engine === 'tts' || m.kind === 'audio') && m.compatible_gpus.includes(cohostGpu));
    const cohostModels = [cohostImg?.id, cohostTts?.id].filter((id): id is string => Boolean(id));

    return [
      {
        id: 'llm',
        title: '常驻 LLM 推理池',
        hint: `${llmGpu} · 单模型常驻`,
        Icon: Zap,
        preset: {
          gpuType: llmGpu,
          instanceMode: 'single' as InstanceMode,
          launchMode: 'standard' as LaunchMode,
          models: llmModel ? [llmModel.id] : undefined,
          keepAlivePolicy: 'manual_sticky' as KeepAlivePolicy,
          gdriveSyncDirs: ['models', 'hf_cache'] as GDriveSyncDir[],
          syncOutputsToVps: false,
          label: '常驻 LLM 推理池',
        },
        kindFilter: 'chat' as ModelKindFilter,
      },
      {
        id: 'voice_studio',
        title: '多语种语音工坊',
        hint: `${ttsGpu} · 配音 / 克隆 / LoRA`,
        Icon: Mic,
        preset: {
          gpuType: ttsGpu,
          instanceMode: 'single' as InstanceMode,
          launchMode: 'standard' as LaunchMode,
          models: ttsModel ? [ttsModel.id] : undefined,
          keepAlivePolicy: 'idle_reap' as KeepAlivePolicy,
          idleTimeoutSec: 1800,
          gdriveEnabled: true,
          gdriveSyncDirs: ['workspace', 'hf_cache', 'outputs'] as GDriveSyncDir[],
          syncOutputsToVps: false,
          label: '多语种语音工坊 (TTS)',
        },
        kindFilter: 'audio' as ModelKindFilter,
      },
      {
        id: 'comfy',
        title: '弹性 ComfyUI 画布',
        hint: `${comfyGpu} · 免选模 30m 回收`,
        Icon: Sparkles,
        preset: {
          gpuType: comfyGpu,
          instanceMode: 'standalone_comfy' as InstanceMode,
          launchMode: 'standard' as LaunchMode,
          models: [],
          keepAlivePolicy: 'idle_reap' as KeepAlivePolicy,
          idleTimeoutSec: 1800,
          label: '弹性 ComfyUI 画布',
        },
        kindFilter: 'all' as ModelKindFilter,
      },
      {
        id: 'cohost',
        title: '多模混部 Co-Host',
        hint: `${cohostGpu} · 图像 + 语音并行`,
        Icon: Layers,
        preset: {
          gpuType: cohostGpu,
          instanceMode: 'multi' as InstanceMode,
          launchMode: 'standard' as LaunchMode,
          models: cohostModels.length > 0 ? cohostModels : undefined,
          keepAlivePolicy: 'idle_reap' as KeepAlivePolicy,
          idleTimeoutSec: 1800,
          label: '多模混部 Co-Host',
        },
        kindFilter: 'all' as ModelKindFilter,
      },
      {
        id: 'notebook',
        title: '笔记本交互调试',
        hint: `${llmGpu} · Drive 持久化`,
        Icon: FileCode2,
        preset: {
          gpuType: llmGpu,
          instanceMode: 'single' as InstanceMode,
          launchMode: 'notebook' as LaunchMode,
          gdriveEnabled: true,
          keepAlivePolicy: 'idle_reap' as KeepAlivePolicy,
          label: '笔记本交互调试',
        },
        kindFilter: 'all' as ModelKindFilter,
      },
    ];
  }, [gpus, allModels]);

  const gpuProfile = useMemo(() => gpus.find((g) => g.gpu_type === selectedGpu) ?? gpus[0] ?? null, [gpus, selectedGpu]);
  const compatModels = useMemo(() => allModels.filter((m) => m.compatible_gpus.includes(selectedGpu)), [allModels, selectedGpu]);

  const kindCounts = useMemo(() => {
    const counts: Record<ModelKindFilter, number> = { all: compatModels.length, chat: 0, image: 0, video: 0, audio: 0 };
    for (const m of compatModels) counts[m.kind] += 1;
    return counts;
  }, [compatModels]);

  const { visibleCompatModels, visibleIncompatModels } = useMemo(() => {
    const q = modelSearch.trim().toLowerCase();
    const matches = (m: ModelSpecDTO) => {
      if (kindFilter !== 'all' && m.kind !== kindFilter) return false;
      if (!q) return true;
      return (
        m.display_name.toLowerCase().includes(q)
        || m.id.toLowerCase().includes(q)
        || m.engine.toLowerCase().includes(q)
        || m.precision.toLowerCase().includes(q)
      );
    };
    const compat: ModelSpecDTO[] = [];
    const incompat: ModelSpecDTO[] = [];
    for (const m of allModels) {
      if (!matches(m)) continue;
      if (m.compatible_gpus.includes(selectedGpu)) compat.push(m);
      else incompat.push(m);
    }
    return { visibleCompatModels: compat, visibleIncompatModels: incompat };
  }, [allModels, selectedGpu, kindFilter, modelSearch]);

  const selectedSpecs = useMemo(() => compatModels.filter((m) => selectedModels.includes(m.id)), [compatModels, selectedModels]);
  const isStandalone = instanceMode === 'standalone_comfy';
  const isNotebook = launchMode === 'notebook';
  const isSingleShapeHm = SINGLE_SHAPE_HIGH_MEM_GPUS.has(selectedGpu);
  const modelsVram = isStandalone ? 0 : selectedSpecs.reduce((s, m) => s + m.vram_gb, 0);
  const headroom = !isStandalone && selectedSpecs.length > 1 ? (gpuProfile?.safety_headroom_gb ?? 0) : 0;
  const totalReq = modelsVram + headroom;
  const capacity = gpuProfile?.vram_gb ?? 0;
  const vramExceeded = !isStandalone && capacity > 0 && totalReq > capacity;
  const vramPct = capacity > 0 ? Math.min(100, Math.round((totalReq / capacity) * 100)) : 0;
  const highCostNeedsConfirm = Boolean(gpuProfile?.high_cost && !highCostConfirmed);
  const canSubmit = !submitting && gpuProfile !== null && (isStandalone || isNotebook || selectedSpecs.length > 0) && !vramExceeded && !highCostNeedsConfirm;

  const isDirty = Boolean(
    label.trim()
    || keepAlivePolicy !== (initialPreset?.keepAlivePolicy ?? 'idle_reap')
    || provisionRetryMode !== (initialPreset?.provisionRetryMode ?? defaultProvisionRetryMode)
    || provisionMaxRetries !== (initialPreset?.provisionMaxRetries ?? defaultProvisionMaxRetries)
    || provisionRetryIntervalSec !== (initialPreset?.provisionRetryIntervalSec ?? defaultProvisionRetryIntervalSec),
  );

  // Predicted ports & ETA for the sticky live summary panel
  const predictedServices = useMemo(() => {
    const out: Array<{ label: string; port: string }> = [];
    const needsComfy = isStandalone || selectedSpecs.some((m) => m.engine === 'comfyui');
    const llmSpecs = selectedSpecs.filter((m) => m.engine === 'llm' || m.kind === 'chat');
    const needsTts = selectedSpecs.some((m) => m.engine === 'tts');
    if (needsComfy) out.push({ label: 'ComfyUI 画布', port: ':8188' });
    if (llmSpecs.length > 0) {
      const llamaSrv = llmSpecs.some((m) => isLlamaServerModel(m));
      out.push({ label: llamaSrv ? 'OpenAI API (llama-server)' : 'OpenAI LLM 网关', port: ':8191' });
    }
    if (needsTts) out.push({ label: 'TTS 语音服务', port: ':8190' });
    if (isNotebook) out.push({ label: 'Notebook 交互内核', port: 'Cells' });
    return out;
  }, [isStandalone, selectedSpecs, isNotebook]);

  const estColdStartSec = useMemo(() => {
    if (isStandalone) return 90;
    if (selectedSpecs.length === 0) return isNotebook ? 60 : 0;
    return Math.max(...selectedSpecs.map((m) => m.cold_start_eta_sec));
  }, [isStandalone, selectedSpecs, isNotebook]);

  const handleGpuChange = (nextGpu: GpuType) => {
    setActiveScenarioId(null);
    setSelectedGpu(nextGpu);
    setHighCostConfirmed(false);
    setErrorMsg(null);
    if (instanceMode === 'standalone_comfy') return setSelectedModels([]);
    const compat = allModels.filter((m) => m.compatible_gpus.includes(nextGpu));
    setSelectedModels((prev) => {
      const kept = prev.filter((id) => compat.some((m) => m.id === id));
      if (kept.length === 0) return compat[0] ? [compat[0].id] : [];
      return instanceMode === 'single' && kept.length > 1 ? [kept[0]] : kept;
    });
  };

  const handleModeChange = (nextMode: InstanceMode) => {
    setActiveScenarioId(null);
    setInstanceMode(nextMode);
    modeRef.current = nextMode;
    setErrorMsg(null);
    if (nextMode === 'standalone_comfy') { setSelectedModels([]); setWarmupModels(false); return; }
    const compat = allModels.filter((m) => m.compatible_gpus.includes(selectedGpu));
    setSelectedModels((prev) => {
      const valid = prev.filter((id) => compat.some((m) => m.id === id));
      return nextMode === 'single'
        ? (valid[0] ? [valid[0]] : compat[0] ? [compat[0].id] : [])
        : (valid.length > 0 ? valid : compat[0] ? [compat[0].id] : []);
    });
  };

  const handleSaveCustomPreset = () => {
    const next: LauncherPreset = {
      gpuType: selectedGpu,
      models: isStandalone ? [] : selectedSpecs.map((m) => m.id),
      instanceMode,
      label: label.trim() || null,
      idleTimeoutSec,
      keepAlivePolicy,
      warmupModels,
      highMem,
      maxDailyRespawns,
      minBalanceCuFloor,
      provisionRetryMode,
      provisionMaxRetries,
      provisionRetryIntervalSec,
      launchMode,
      notebookId: isNotebook ? selectedNotebookId : null,
      gdriveEnabled,
      gdriveFolder,
      gdriveSyncDirs,
      syncOutputsToVps,
    };
    try {
      window.localStorage.setItem(CUSTOM_PRESET_KEY, JSON.stringify(next));
      setSavedPreset(next);
      setPresetSavedFlash(true);
      window.setTimeout(() => setPresetSavedFlash(false), 2000);
    } catch { /* ignore */ }
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitLockRef.current || submitting || !canSubmit) return;
    submitLockRef.current = true; setSubmitting(true); setErrorMsg(null);
    try {
      await onLaunched(await adminClient.launchRuntime({
        gpu_type: selectedGpu, models: isStandalone ? [] : selectedSpecs.map((m) => m.id), label: label.trim() || null,
        idle_timeout_sec: idleTimeoutSec, high_mem: isSingleShapeHm ? false : highMem, allow_fallback: allowFallback,
        keep_alive_policy: keepAlivePolicy, warmup_models: isStandalone ? false : warmupModels,
        max_daily_respawns: maxDailyRespawns, min_balance_cu_floor: minBalanceCuFloor, instance_mode: instanceMode,
        provision_retry_mode: provisionRetryMode,
        provision_max_retries: Math.max(0, Math.min(500, Math.round(provisionMaxRetries))),
        provision_retry_interval_sec: Math.max(5, Math.min(120, Math.round(provisionRetryIntervalSec))),
        launch_mode: launchMode,
        notebook_id: isNotebook ? selectedNotebookId : null,
        notebook_cells: isNotebook && notebookCells.length > 0 ? notebookCells : null,
        gdrive_enabled: gdriveEnabled,
        gdrive_folder: gdriveFolder.trim() || 'ColabStudio',
        gdrive_sync_dirs: gdriveSyncDirs,
        sync_outputs_to_vps: syncOutputsToVps,
      }));
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError ? err.message : '启动 GPU 实例失败，请检查参数后重试。');
    } finally {
      submitLockRef.current = false; setSubmitting(false);
    }
  };

  // Human-readable 1-line summaries for collapsed <details> sections
  const gdriveSummary = gdriveEnabled
    ? `已开启 · Drive/${gdriveFolder || 'ColabStudio'} (${gdriveSyncDirs.length} 目录)${syncOutputsToVps ? ' · 回传 VPS' : ''}`
    : syncOutputsToVps ? '未挂载 Drive · 产出自动回传 VPS' : '未启用持久化';
  const retrySummary = provisionRetryMode === 'until_success'
    ? `持续抢卡直到成功 · 间隔 ${provisionRetryIntervalSec}s`
    : provisionMaxRetries === 0
      ? '不自动重试（单次尝试）'
      : `最多重试 ${provisionMaxRetries} 次 · 间隔 ${provisionRetryIntervalSec}s`;
  const keepAliveSummary = keepAlivePolicy === 'auto_respawn'
    ? `7×24 保活 · 日上限 ${maxDailyRespawns} 次 · 底线 ${minBalanceCuFloor} CU`
    : keepAlivePolicy === 'manual_sticky'
      ? `单周期常驻${label.trim() ? ` · ${label.trim()}` : ''}`
      : `空闲 ${Math.round(idleTimeoutSec / 60)} 分钟回收${warmupModels && !isStandalone ? ' · 预热权重' : ''}`;

  return (
    <ModalSheet
      open={open}
      title="启动 GPU 与模型"
      subtitle={`选择场景预设或自定义算力规格 · 活跃槽位 ${activeGpuCount} / ${maxConcurrentGpus}`}
      size="xl"
      testId="gpu-launcher-dialog"
      dirty={isDirty}
      busy={submitting}
      onClose={() => { if (!submitting) onClose(); }}
      footer={
        <>
          {gpuProfile && (
            <div className="hidden items-center gap-2 text-xs sm:flex" style={{ color: 'var(--text-secondary)', marginInlineEnd: 'auto' }}>
              <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>{gpuProfile.display_name}</span>
              <span>·</span>
              <span className="font-mono-data">{isStandalone ? '纯净 ComfyUI' : `${selectedSpecs.length} 模型`}</span>
              <span>·</span>
              <span className="font-mono-data">{formatGpuRateRange(gpuProfile)}</span>
            </div>
          )}
          <button type="button" className="cms-btn cms-btn-secondary flex-1 sm:flex-initial" disabled={submitting} onClick={onClose}>
            取消
          </button>
          <button type="submit" form={formId} className="cms-btn cms-btn-primary flex-1 sm:flex-initial" data-testid="launch-gpu-btn" disabled={!canSubmit}>
            {submitting ? '正在提交启动…' : '启动 GPU 实例'}
          </button>
        </>
      }
    >
      <form id={formId} onSubmit={(e) => void handleSubmit(e)} className="space-y-5 text-sm">
        {errorMsg && (
          <div role="alert" className="flex items-start gap-2 rounded-xl px-3.5 py-2.5 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertTriangle size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
            <span className="break-words">{errorMsg}</span>
          </div>
        )}

        {/* Quick Scenario Presets Bar + Custom Preset Save/Apply */}
        <section aria-label="快捷场景预设" className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>一键场景预设</span>
            <div className="flex flex-wrap items-center gap-1.5">
              {savedPreset && (
                <button
                  type="button"
                  onClick={() => applyPresetValues(savedPreset, 'custom')}
                  className="cms-btn cms-btn-secondary cms-btn-sm"
                  data-testid="launcher-apply-custom-preset"
                >
                  <BookmarkCheck size={13} aria-hidden="true" />
                  <span>我的常用 ({savedPreset.gpuType ?? 'GPU'})</span>
                </button>
              )}
              <button
                type="button"
                onClick={handleSaveCustomPreset}
                className="cms-btn cms-btn-ghost cms-btn-sm"
                data-testid="launcher-save-custom-preset"
              >
                {presetSavedFlash ? <Check size={13} aria-hidden="true" /> : <BookmarkPlus size={13} aria-hidden="true" />}
                <span>{presetSavedFlash ? '已存为常用' : '存为常用预设'}</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {scenarioPresets.map(({ id, title, hint, Icon, preset, kindFilter: presetKind }) => {
              const selected = activeScenarioId === id;
              return (
                <button
                  key={id}
                  type="button"
                  data-testid={`launcher-preset-${id}`}
                  aria-pressed={selected}
                  onClick={() => {
                    applyPresetValues(preset, id);
                    setKindFilter(presetKind);
                  }}
                  className="flex cursor-pointer items-center gap-2.5 rounded-xl border p-2.5 text-left transition-colors"
                  style={{
                    backgroundColor: selected ? 'var(--accent-soft-bg)' : 'var(--bg-tray)',
                    borderColor: selected ? 'var(--accent)' : 'var(--border-subtle)',
                  }}
                >
                  <span
                    className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
                    style={{
                      backgroundColor: selected ? 'var(--accent)' : 'var(--bg-surface)',
                      color: selected ? '#ffffff' : 'var(--text-primary)',
                    }}
                    aria-hidden="true"
                  >
                    <Icon size={15} strokeWidth={1.85} />
                  </span>
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{title}</div>
                    <div className="truncate font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>{hint}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Two-Column Wizard Body: Left Configuration (8/12) + Right Sticky Live Summary (4/12) */}
        <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
          {/* Left Form Column */}
          <div className="min-w-0 space-y-5 lg:col-span-8">
            {/* Step 1: GPU Selection */}
            <fieldset className="m-0 border-0 p-0">
              <legend className="mb-2 flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                <Cpu size={14} strokeWidth={1.8} aria-hidden="true" /><span>1. 选择 GPU 算力规格</span>
              </legend>
              {gpus.length === 0 ? (
                <div className="cms-card-inset p-3 text-xs" style={{ color: 'var(--text-secondary)' }}>正在加载可用 GPU 规格目录…</div>
              ) : (
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {gpus.map((g) => {
                    const checked = selectedGpu === g.gpu_type;
                    const hasVariants = (g.variants?.length ?? 0) > 1;
                    const hasCalibrated = hasVariants
                      ? Boolean(g.variants?.some((v) => v.cu_rate_source === 'calibrated'))
                      : g.cu_rate_source === 'calibrated';
                    return (
                      <label
                        key={g.gpu_type}
                        className="flex cursor-pointer items-start gap-2.5 rounded-xl p-3 transition-colors"
                        style={{
                          backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)',
                          border: `1px solid ${checked ? 'var(--accent)' : 'var(--border-subtle)'}`,
                        }}
                      >
                        <input
                          type="radio"
                          name="gpu_type"
                          value={g.gpu_type}
                          checked={checked}
                          onChange={() => handleGpuChange(g.gpu_type)}
                          className="mt-1 shrink-0"
                        />
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }} title={g.display_name}>{g.display_name}</span>
                            <span className="cms-num shrink-0 text-xs font-semibold" style={{ color: checked ? 'var(--accent-soft-text)' : 'var(--text-primary)' }}>
                              {formatGpuVramLabel(g)}
                            </span>
                          </div>
                          <div className="flex flex-wrap items-center gap-1 text-xs">
                            <span className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>
                              {formatGpuRateRange(g, { withPrefix: true })}
                            </span>
                            {hasVariants && <span className="cms-badge cms-badge-info">随机路由</span>}
                            {hasCalibrated && <span className="cms-badge cms-badge-success">实测</span>}
                            {g.supports_cohost && <span className="cms-badge cms-badge-neutral">Co-Host</span>}
                            {g.high_cost && <span className="cms-badge cms-badge-warning">高成本</span>}
                          </div>
                        </div>
                      </label>
                    );
                  })}
                </div>
              )}
              {(gpuProfile?.variants?.length ?? 0) > 1 && (
                <p className="cms-card-inset m-0 mt-2 px-3 py-2 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  Colab 后端会随机分配 {(gpuProfile?.variants ?? []).map((v) => `${v.vram_gb}GB (${v.cu_per_hour.toFixed(2)} CU/hr)`).join(' 或 ')}；启动前保守按 {gpuProfile?.vram_gb} GB 下限校验防 OOM，实机就绪后自动按实际型号计价并自适应运行参数。
                </p>
              )}
            </fieldset>

            {/* Step 2: Launch Mode & Instance Mode */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  <FileCode2 size={14} strokeWidth={1.8} aria-hidden="true" /><span>2. 启动形态</span>
                </div>
                <div role="group" aria-label="启动方式" className="cms-segmented flex w-full">
                  <button
                    type="button"
                    aria-pressed={launchMode === 'standard'}
                    data-testid="launch-mode-standard"
                    onClick={() => {
                      reqSeqRef.current += 1;
                      setLaunchMode('standard');
                      setNotebookCells([]);
                    }}
                    className="cms-segmented-btn min-w-0 flex-1 justify-center"
                  >
                    <span className="truncate">标准服务</span>
                  </button>
                  <button
                    type="button"
                    aria-pressed={launchMode === 'notebook'}
                    data-testid="launch-mode-notebook"
                    onClick={() => { setLaunchMode('notebook'); setGdriveEnabled(true); }}
                    className="cms-segmented-btn min-w-0 flex-1 justify-center"
                  >
                    <span className="truncate">笔记本脚本</span>
                  </button>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  <Layers size={14} strokeWidth={1.8} aria-hidden="true" /><span id={modeHeadingId}>挂载模式</span>
                </div>
                <div role="group" aria-labelledby={modeHeadingId} className="cms-segmented flex w-full">
                  {INSTANCE_MODES.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      aria-pressed={instanceMode === opt.value}
                      data-testid={`instance-mode-${opt.value}`}
                      onClick={() => handleModeChange(opt.value)}
                      className="cms-segmented-btn min-w-0 flex-1 justify-center"
                      style={{ paddingInline: '0.5rem' }}
                    >
                      <span className="truncate">{opt.title}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {isNotebook && (
              <div className="cms-card-inset space-y-2.5 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor={`${formId}-nb-tpl`} className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                    笔记本模板（可按 Cell 勾选启用，模型可不选）
                  </label>
                  <select
                    id={`${formId}-nb-tpl`}
                    className="cms-input min-w-[200px] text-xs"
                    value={selectedNotebookId}
                    onChange={(e) => {
                      const nid = e.target.value;
                      setSelectedNotebookId(nid);
                      const found = notebooks.find((n) => n.id === nid);
                      if (found) setNotebookCells(found.cells);
                    }}
                  >
                    {notebooks.map((n) => <option key={n.id} value={n.id}>{n.name}</option>)}
                  </select>
                </div>
                {notebookCells.length > 0 && (
                  <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                    {notebookCells.map((cell, idx) => (
                      <label key={cell.id} className="cms-card flex cursor-pointer items-center justify-between gap-2 px-2.5 py-1.5">
                        <span className="flex min-w-0 items-center gap-2">
                          <input
                            type="checkbox"
                            checked={cell.enabled}
                            onChange={(e) => setNotebookCells((prev) => prev.map((c, i) => (i === idx ? { ...c, enabled: e.target.checked } : c)))}
                          />
                          <span className="truncate font-medium" style={{ color: 'var(--text-primary)' }}>{cell.title}</span>
                        </span>
                        <span className="cms-badge cms-badge-neutral shrink-0 font-mono-data">{cell.kind}</span>
                      </label>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Step 3: Model Selector with Search + Kind Filter + Incompatible GPU Hint */}
            {isStandalone ? (
              <section aria-label="纯净 ComfyUI 预装套件摘要" data-testid="standalone-comfy-summary" className="cms-card-inset space-y-2.5 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                    <Sparkles size={15} aria-hidden="true" /><span>纯净 ComfyUI 自由画布 · 预装 4 项能力</span>
                  </span>
                  {gpuProfile && <span className="cms-badge cms-badge-info font-mono-data">整卡显存 {formatGpuVramLabel(gpuProfile)}</span>}
                </div>
                <ul role="list" className="m-0 grid list-none grid-cols-1 gap-2 p-0 sm:grid-cols-2">
                  {STANDALONE_PACKS.map(([name, desc]) => (
                    <li key={name} className="flex items-start gap-2 rounded-lg p-2.5 text-xs" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
                      <Check size={13} className="mt-0.5 shrink-0" style={{ color: 'var(--accent)' }} aria-hidden="true" />
                      <div className="min-w-0">
                        <div className="font-mono-data font-semibold" style={{ color: 'var(--text-primary)' }}>{name}</div>
                        <p className="m-0 mt-0.5" style={{ color: 'var(--text-secondary)' }}>{desc}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              </section>
            ) : (
              <fieldset className="m-0 space-y-2.5 border-0 p-0">
                <legend className="flex w-full items-center justify-between gap-2 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  <span className="inline-flex items-center gap-1.5">
                    <Box size={14} strokeWidth={1.8} aria-hidden="true" />
                    <span>3. 选择挂载模型（{instanceMode === 'multi' ? '可多选 Co-Host' : '单选独占'}）</span>
                  </span>
                  <span className="inline-flex items-center gap-2 font-mono-data" style={{ color: 'var(--text-primary)' }}>
                    <span>已选 {selectedSpecs.length} 项</span>
                    {isNotebook && selectedSpecs.length > 0 && (
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm"
                        style={{ minBlockSize: 24, padding: '2px 8px', fontSize: '0.7rem' }}
                        onClick={() => setSelectedModels([])}
                      >
                        不选模型
                      </button>
                    )}
                  </span>
                </legend>

                <HfModelSearchCombobox
                  canManageCatalog={canManageCatalog}
                  existingModelIds={allModels.map((m) => m.id)}
                  submitLabel="加入目录并选中"
                  onModelImported={(nextCat: CatalogResponseDTO, spec: ModelSpecDTO) => {
                    onCatalogUpdated?.(nextCat);
                    const nextGpu = spec.compatible_gpus.includes(selectedGpu) ? selectedGpu : (spec.compatible_gpus[0] ?? selectedGpu);
                    if (nextGpu !== selectedGpu) setSelectedGpu(nextGpu);
                    setKindFilter(spec.kind);
                    setSelectedModels((p) => (instanceMode === 'multi' ? (p.includes(spec.id) ? p : [...p, spec.id]) : [spec.id]));
                    setErrorMsg(null);
                  }}
                />

                {/* Search + Kind Filter Row */}
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                  <div className="relative min-w-0 flex-1">
                    <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2" style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
                    <input
                      type="search"
                      value={modelSearch}
                      onChange={(e) => setModelSearch(e.target.value)}
                      placeholder="按模型名称、引擎、精度搜索…"
                      aria-label="筛选目录模型"
                      data-testid="launcher-model-search"
                      className="cms-input text-xs"
                      style={{ paddingInlineStart: '2rem', minBlockSize: 36 }}
                    />
                  </div>
                  <div role="group" aria-label="按模型类型筛选" className="cms-segmented flex shrink-0 flex-nowrap overflow-x-auto">
                    {MODEL_KIND_FILTERS.map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        aria-pressed={kindFilter === opt.id}
                        data-testid={`launcher-kind-filter-${opt.id}`}
                        onClick={() => setKindFilter(opt.id)}
                        className="cms-segmented-btn shrink-0 justify-center whitespace-nowrap"
                        style={{ minBlockSize: 32, padding: '4px 9px', fontSize: '0.75rem' }}
                      >
                        <span>{opt.label}</span>
                        <span className="font-mono-data text-[11px] opacity-70">{kindCounts[opt.id]}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Scrollable Model List (Compatible + Muted Incompatible with 1-Click GPU Switch) */}
                <div className="max-h-[300px] space-y-1.5 overflow-y-auto pr-1">
                  {visibleCompatModels.length === 0 && visibleIncompatModels.length === 0 ? (
                    <div className="cms-card-inset p-4 text-center text-xs" style={{ color: 'var(--text-secondary)' }}>
                      未找到匹配的模型，请清空搜索词或通过上方 HF 检索导入。
                    </div>
                  ) : (
                    <>
                      {visibleCompatModels.map((m) => {
                        const checked = selectedModels.includes(m.id);
                        const llamaSrv = isLlamaServerModel(m);
                        const badgeCls = m.license_tier === 'restricted' ? 'cms-badge-danger' : m.license_tier === 'non_commercial' ? 'cms-badge-warning' : 'cms-badge-success';
                        return (
                          <label
                            key={m.id}
                            className="flex cursor-pointer items-start gap-2.5 rounded-xl p-2.5 transition-colors"
                            style={{
                              backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)',
                              border: `1px solid ${checked ? 'var(--accent)' : 'var(--border-subtle)'}`,
                            }}
                          >
                            <input
                              type={instanceMode === 'multi' ? 'checkbox' : 'radio'}
                              name="models"
                              value={m.id}
                              checked={checked}
                              onChange={() => {
                                setErrorMsg(null);
                                setSelectedModels((p) => (
                                  instanceMode === 'multi'
                                    ? (p.includes(m.id) ? p.filter((x) => x !== m.id) : [...p, m.id])
                                    : [m.id]
                                ));
                              }}
                              className="mt-1 shrink-0"
                            />
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className="flex flex-wrap items-center justify-between gap-1.5">
                                <span className="text-[13px] font-semibold" style={{ color: 'var(--text-primary)' }}>{m.display_name}</span>
                                <div className="flex flex-wrap items-center gap-1">
                                  {llamaSrv && <span className="cms-badge cms-badge-info font-mono-data">llama-server</span>}
                                  {m.source === 'custom' && <span className="cms-badge cms-badge-info">已导入</span>}
                                  <span className="cms-badge cms-badge-neutral font-mono-data">{m.engine}</span>
                                  <span className={`cms-badge ${badgeCls}`}>
                                    {m.license_tier === 'restricted' && <ShieldAlert size={11} aria-hidden="true" />}
                                    <span>{m.license_name}</span>
                                  </span>
                                </div>
                              </div>
                              <div className="flex flex-wrap gap-x-3 font-mono-data text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                                <span>{m.precision}</span>
                                <span>显存 {m.vram_gb} GB</span>
                                <span>冷启动 ~{m.cold_start_eta_sec}s</span>
                              </div>
                              {(m.license_tier === 'restricted' || m.license_warning) && (
                                <div className="flex items-start gap-1.5 rounded-md px-2 py-1 text-[11px]" style={{ backgroundColor: m.license_tier === 'restricted' ? 'var(--danger-bg)' : 'var(--warning-bg)', color: m.license_tier === 'restricted' ? 'var(--danger-text)' : 'var(--warning-text)' }}>
                                  <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden="true" />
                                  <span>{m.license_warning ?? '该模型存在地区或商业使用限制，请确认合规后使用。'}</span>
                                </div>
                              )}
                            </div>
                          </label>
                        );
                      })}

                      {visibleIncompatModels.length > 0 && (
                        <div className="pt-2">
                          <div className="mb-1.5 px-1 text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>
                            需更高显存 GPU 的模型（{visibleIncompatModels.length} 项 · 点击右侧一键切卡）
                          </div>
                          <div className="space-y-1.5">
                            {visibleIncompatModels.map((m) => {
                              const targetGpu = m.compatible_gpus.find((g) => gpus.some((gp) => gp.gpu_type === g)) ?? m.compatible_gpus[0];
                              return (
                                <div
                                  key={m.id}
                                  className="flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-xs opacity-75"
                                  style={{ backgroundColor: 'var(--bg-tray)', border: '1px dashed var(--border-subtle)' }}
                                >
                                  <div className="min-w-0">
                                    <div className="truncate font-medium" style={{ color: 'var(--text-secondary)' }}>{m.display_name}</div>
                                    <div className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                                      需 {m.vram_gb} GB · 兼容 {m.compatible_gpus.join(' / ')}
                                    </div>
                                  </div>
                                  {targetGpu && (
                                    <button
                                      type="button"
                                      className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                                      onClick={() => {
                                        setSelectedGpu(targetGpu);
                                        setHighCostConfirmed(false);
                                        setSelectedModels(instanceMode === 'multi' ? [m.id] : [m.id]);
                                      }}
                                    >
                                      <ArrowRightLeft size={12} aria-hidden="true" />
                                      <span>切至 {targetGpu}</span>
                                    </button>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </fieldset>
            )}

            {/* Step 4: Collapsible Policy Sections with Readable 1-Line Summaries */}
            <div className="space-y-2.5">
              {/* GDrive Persistence */}
              <details
                className="cms-details"
                open={gdriveSectionOpen}
                onToggle={(e) => setGdriveSectionOpen(e.currentTarget.open)}
              >
                <summary>
                  <span className="flex min-w-0 flex-1 items-center justify-between gap-3">
                    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs">
                      <FolderSync size={14} aria-hidden="true" /><span>持久化与产出回传</span>
                    </span>
                    <span className="truncate font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                      {gdriveSummary}
                    </span>
                  </span>
                </summary>
                <div className="p-3">
                  <GDrivePersistenceFields
                    gdriveEnabled={gdriveEnabled}
                    onGdriveEnabledChange={setGdriveEnabled}
                    gdriveFolder={gdriveFolder}
                    onGdriveFolderChange={setGdriveFolder}
                    gdriveSyncDirs={gdriveSyncDirs}
                    onGdriveSyncDirsChange={setGdriveSyncDirs}
                    syncOutputsToVps={syncOutputsToVps}
                    onSyncOutputsToVpsChange={setSyncOutputsToVps}
                    compact
                  />
                </div>
              </details>

              {/* Provision Retry Policy */}
              <details className="cms-details">
                <summary>
                  <span className="flex min-w-0 flex-1 items-center justify-between gap-3">
                    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs">
                      <RotateCcw size={14} aria-hidden="true" /><span>抢卡自动重试策略</span>
                    </span>
                    <span className="truncate font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                      {retrySummary}
                    </span>
                  </span>
                </summary>
                <div className="space-y-2.5 p-3">
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {([
                      ['fixed_count', '按次数自动重试', '遇 503/配额紧张按固定间隔重试（0 不重试）'],
                      ['until_success', '持续重试直到成功', '持续尝试直至成功或手动停止（不扣 CU）'],
                    ] as const).map(([modeVal, modeTitle, modeDesc]) => {
                      const radioId = `${formId}-retry-mode-${modeVal}`;
                      const checked = provisionRetryMode === modeVal;
                      return (
                        <label
                          key={modeVal}
                          htmlFor={radioId}
                          className="flex cursor-pointer items-start gap-2 rounded-lg p-2.5"
                          style={{ backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)', border: `1px solid ${checked ? 'var(--accent)' : 'var(--border-subtle)'}` }}
                        >
                          <input id={radioId} type="radio" name="provision_retry_mode" value={modeVal} checked={checked} onChange={() => setProvisionRetryMode(modeVal)} className="mt-0.5 shrink-0" />
                          <div className="min-w-0">
                            <div className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{modeTitle}</div>
                            <p className="m-0 text-[11px]" style={{ color: 'var(--text-secondary)' }}>{modeDesc}</p>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {provisionRetryMode === 'fixed_count' && (
                      <div className="flex flex-col gap-1">
                        <label htmlFor={`${formId}-max-retries`} className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>自动重试次数 (0–500)</label>
                        <input
                          id={`${formId}-max-retries`}
                          name="provision_max_retries"
                          type="number"
                          inputMode="numeric"
                          min={0}
                          max={500}
                          step={1}
                          required
                          aria-describedby={retryHintId}
                          className="cms-input font-mono-data"
                          value={provisionMaxRetries}
                          onChange={(e) => {
                            const parsed = Number(e.target.value);
                            setProvisionMaxRetries(Number.isFinite(parsed) ? Math.max(0, Math.min(500, Math.trunc(parsed))) : 0);
                          }}
                        />
                      </div>
                    )}
                    <div className="flex flex-col gap-1">
                      <label htmlFor={`${formId}-retry-interval`} className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>重试间隔 (秒，5–120)</label>
                      <input
                        id={`${formId}-retry-interval`}
                        name="provision_retry_interval_sec"
                        type="number"
                        inputMode="numeric"
                        min={5}
                        max={120}
                        step={1}
                        required
                        aria-describedby={retryHintId}
                        className="cms-input font-mono-data"
                        value={provisionRetryIntervalSec}
                        onChange={(e) => {
                          const parsed = Number(e.target.value);
                          setProvisionRetryIntervalSec(Number.isFinite(parsed) ? Math.max(5, Math.min(120, Math.trunc(parsed))) : 5);
                        }}
                      />
                    </div>
                  </div>
                  <p id={retryHintId} className="m-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    {retrySummary}；排队重试期间不消耗 CU，遇鉴权失败将立即终止。
                  </p>
                </div>
              </details>

              {/* Keep-Alive & Advanced Options */}
              <details
                className="cms-details"
                open={policySectionOpen}
                onToggle={(e) => setPolicySectionOpen(e.currentTarget.open)}
              >
                <summary>
                  <span className="flex min-w-0 flex-1 items-center justify-between gap-3">
                    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs">
                      <Sliders size={14} aria-hidden="true" /><span>保活策略与备注参数</span>
                    </span>
                    <span className="truncate font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                      {keepAliveSummary}
                    </span>
                  </span>
                </summary>
                <div className="space-y-3 p-3">
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    {KEEP_ALIVE_OPTIONS.map((opt) => (
                      <label key={opt.value} className="flex cursor-pointer items-start gap-2 rounded-lg p-2" style={{ backgroundColor: keepAlivePolicy === opt.value ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)', border: `1px solid ${keepAlivePolicy === opt.value ? 'var(--accent)' : 'var(--border-subtle)'}` }}>
                        <input type="radio" name="keep_alive_policy" value={opt.value} checked={keepAlivePolicy === opt.value} onChange={() => setKeepAlivePolicy(opt.value)} className="mt-0.5 shrink-0" />
                        <div className="min-w-0">
                          <div className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{opt.title}</div>
                          <p className="m-0 text-[11px]" style={{ color: 'var(--text-secondary)' }}>{opt.desc}</p>
                        </div>
                      </label>
                    ))}
                  </div>
                  {keepAlivePolicy === 'auto_respawn' && (
                    <div className="grid grid-cols-1 gap-2 rounded-lg p-2.5 sm:grid-cols-2" style={{ backgroundColor: 'var(--warning-bg)', border: '1px solid var(--warning-border)' }}>
                      <label className="space-y-1 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                        <span>单实例重拉次数上限</span>
                        <input type="number" min={0} max={10} step={1} className="cms-input font-mono-data" value={maxDailyRespawns} onChange={(e) => setMaxDailyRespawns(Math.max(0, Math.min(10, Number(e.target.value) || 0)))} />
                      </label>
                      <label className="space-y-1 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                        <span>最低余额熔断线 (CU)</span>
                        <input type="number" min={0} max={100000} step="any" className="cms-input font-mono-data" value={minBalanceCuFloor} onChange={(e) => setMinBalanceCuFloor(Math.max(0, Number(e.target.value) || 0))} />
                      </label>
                    </div>
                  )}
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <label className="space-y-1 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      <span>实例备注（可选）</span>
                      <input type="text" className="cms-input" placeholder={isStandalone ? '例如：弹性 ComfyUI 画布' : '例如：L4 常驻 LLM'} value={label} onChange={(e) => setLabel(e.target.value)} />
                    </label>
                    {keepAlivePolicy === 'idle_reap' && (
                      <label className="space-y-1 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                        <span>空闲回收超时 (秒)</span>
                        <input type="number" min={60} max={14400} step={1} required className="cms-input font-mono-data" value={idleTimeoutSec} onChange={(e) => setIdleTimeoutSec(Number(e.target.value) || 60)} />
                      </label>
                    )}
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    <label className="cms-card-inset flex cursor-pointer items-center gap-2 px-3 py-2 text-xs" style={{ opacity: isStandalone ? 0.6 : 1 }}>
                      <input type="checkbox" checked={isStandalone ? false : warmupModels} disabled={isStandalone} onChange={(e) => setWarmupModels(e.target.checked)} />
                      <span>{isStandalone ? '无需预热权重' : '启动预热权重'}</span>
                    </label>
                    <label className="cms-card-inset flex cursor-pointer items-center gap-2 px-3 py-2 text-xs" style={{ opacity: isSingleShapeHm ? 0.72 : 1 }}>
                      <input type="checkbox" checked={isSingleShapeHm ? true : highMem} disabled={isSingleShapeHm} onChange={(e) => setHighMem(e.target.checked)} />
                      <span>{isSingleShapeHm ? `${selectedGpu} 内置大内存` : '启用 High-RAM'}</span>
                    </label>
                    <label className="cms-card-inset flex cursor-pointer items-center gap-2 px-3 py-2 text-xs">
                      <input type="checkbox" checked={allowFallback} onChange={(e) => setAllowFallback(e.target.checked)} />
                      <span>无库存降级回退</span>
                    </label>
                  </div>
                </div>
              </details>
            </div>
          </div>

          {/* Right Sticky Live Launch Summary Column */}
          <aside className="min-w-0 lg:sticky lg:top-0 lg:col-span-4" data-testid="launcher-live-summary">
            <div className="cms-tray">
              <div className="cms-tray-header">
                <span>实时启动预览</span>
                <span className="cms-badge cms-badge-neutral font-mono-data">{activeGpuCount}/{maxConcurrentGpus} 槽</span>
              </div>

              <div className="cms-tray-inner space-y-4">
                {/* Selected GPU + CU Rate */}
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {gpuProfile?.display_name ?? selectedGpu}
                    </div>
                    <div className="mt-0.5 text-xs" style={{ color: 'var(--text-muted)' }}>
                      {INSTANCE_MODES.find((o) => o.value === instanceMode)?.title} · {isNotebook ? '笔记本' : '标准服务'}
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <div className="cms-num text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {gpuProfile ? formatGpuRateRange(gpuProfile).replace(/ CU\/hr$/, '') : '—'}
                    </div>
                    <div className="font-mono-data text-[10px]" style={{ color: 'var(--text-muted)' }}>CU / hr</div>
                  </div>
                </div>

                {/* VRAM Budget Progress */}
                {gpuProfile && !isStandalone && (
                  <div className="cms-card-inset space-y-1.5 p-3" style={{ borderColor: vramExceeded ? 'var(--danger-border)' : undefined }}>
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="inline-flex items-center gap-1 font-semibold" style={{ color: 'var(--text-primary)' }}>
                        <Gauge size={13} aria-hidden="true" /><span>显存预算</span>
                      </span>
                      <span className={`cms-badge font-mono-data ${vramExceeded ? 'cms-badge-danger' : 'cms-badge-neutral'}`}>{vramPct}%</span>
                    </div>
                    <progress className={`cms-progress ${vramExceeded ? 'cms-progress-danger' : ''}`} max={100} value={vramPct} aria-label="显存预算使用率" />
                    <div className="flex items-center justify-between font-mono-data text-[11px]" style={{ color: vramExceeded ? 'var(--danger-text)' : 'var(--text-muted)' }}>
                      <span>模型 {modelsVram.toFixed(1)}G{headroom > 0 ? ` + 余量 ${headroom.toFixed(1)}G` : ''}</span>
                      <span>{totalReq.toFixed(1)} / {capacity.toFixed(0)} GB</span>
                    </div>
                    {vramExceeded && (
                      <p role="alert" className="m-0 flex items-center gap-1 text-[11px] font-medium" style={{ color: 'var(--danger-text)' }}>
                        <AlertTriangle size={12} aria-hidden="true" /><span>超出显存容量，请精简模型或切卡</span>
                      </p>
                    )}
                  </div>
                )}

                {/* Predicted Services & Ports */}
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold" style={{ color: 'var(--text-muted)' }}>预计开放服务</div>
                  <ul className="m-0 list-none p-0 text-xs">
                    {predictedServices.length === 0 ? (
                      <li className="py-1.5" style={{ color: 'var(--text-muted)' }}>请至少选择 1 个模型或切换纯净模式</li>
                    ) : (
                      predictedServices.map((svc) => (
                        <li key={svc.label} className="cms-dashed-row flex items-center justify-between gap-2 py-2">
                          <span className="truncate" style={{ color: 'var(--text-primary)' }}>{svc.label}</span>
                          <span className="cms-num shrink-0 font-semibold" style={{ color: 'var(--accent-soft-text)' }}>{svc.port}</span>
                        </li>
                      ))
                    )}
                  </ul>
                </div>

                {/* Policy Quick Ledger */}
                <dl className="m-0 text-xs">
                  <div className="cms-dashed-row flex items-center justify-between gap-2 py-2">
                    <dt style={{ color: 'var(--text-muted)' }}>预计冷启动</dt>
                    <dd className="cms-num m-0 font-medium" style={{ color: 'var(--text-primary)' }}>
                      {estColdStartSec > 0 ? `约 ${estColdStartSec}s` : '—'}
                    </dd>
                  </div>
                  <div className="cms-dashed-row flex items-center justify-between gap-2 py-2">
                    <dt style={{ color: 'var(--text-muted)' }}>回收策略</dt>
                    <dd className="m-0 text-right font-medium" style={{ color: 'var(--text-primary)' }}>
                      {keepAlivePolicy === 'auto_respawn' ? '7×24 保活' : keepAlivePolicy === 'manual_sticky' ? '单周期常驻' : `空闲 ${Math.round(idleTimeoutSec / 60)}m`}
                    </dd>
                  </div>
                  <div className="cms-dashed-row flex items-center justify-between gap-2 py-2">
                    <dt style={{ color: 'var(--text-muted)' }}>Drive 持久化</dt>
                    <dd className="m-0 text-right font-medium" style={{ color: gdriveEnabled ? 'var(--success-text)' : 'var(--text-muted)' }}>
                      {gdriveEnabled ? `开启 (${gdriveFolder || 'ColabStudio'})` : '未开启'}
                    </dd>
                  </div>
                </dl>

                {/* High-Cost Explicit Confirmation */}
                {gpuProfile?.high_cost && (
                  <label className="flex cursor-pointer items-start gap-2 rounded-xl p-3 text-xs" style={{ backgroundColor: 'var(--warning-bg)', color: 'var(--warning-text)', border: '1px solid var(--warning-border)' }}>
                    <input type="checkbox" checked={highCostConfirmed} onChange={(e) => setHighCostConfirmed(e.target.checked)} className="mt-0.5 shrink-0" />
                    <span>
                      确认 <strong>{gpuProfile.display_name}</strong> 为高成本卡型（<strong className="font-mono-data">{formatGpuRateRange(gpuProfile)}</strong>{(gpuProfile.variants?.length ?? 0) > 1 ? '，按实际分配规格计价' : ''}），使用后将及时停止。
                    </span>
                  </label>
                )}
              </div>
            </div>
          </aside>
        </div>
      </form>
    </ModalSheet>
  );
}
