import { Suspense, lazy, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle, ArrowLeft, CheckCircle2, CopyPlus, Cpu, Dices, Download, ExternalLink, Eye, Globe,
  HardDrive, Loader2, Maximize2, Minimize2, Pencil, Play, Plus, Save, Send, Square, Trash2, Wand2,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { useVoicesQuery } from '../../app/useStudioQueries';
import { isLlamaServerModel } from '../../features/fleet/poolUtils';
import { useStudioEventStream } from '../../hooks/useStudioEventStream';
import type { LauncherPreset } from '../GpuLauncherDialog';
import { ConfirmDialog } from '../ConfirmDialog';
import { ModalSheet } from '../ui/ModalSheet';
import type {
  CatalogResponseDTO, ModelSpecDTO, RuntimeDTO, StudioAssetDTO, WorkflowCategory, WorkflowDTO,
  WorkflowEdgeDTO, WorkflowInputFieldDTO, WorkflowLaunchPlanDTO, WorkflowNodeDTO,
  WorkflowNodeType, WorkflowPushToComfyResponseDTO, WorkflowRunDTO, WorkflowSpecDTO,
  WorkflowStepRunDTO,
} from '../../types/api';
import { safeHttpOrRelativeUrl } from '../../utils/safeUrl';
import { CATEGORY_LABELS, WORKFLOW_CATEGORIES } from './WorkflowLibraryManager';
import type { OpenModelsDialogRequest } from '../../app/WorkspaceUIContext';
import { WorkflowCompareStage } from './WorkflowCompareStage';
import { downloadWorkflowAsJson } from './workflowJsonImport';

const WorkflowNodeCanvas = lazy(() => import('./WorkflowNodeCanvas'));

const ADDABLE_NODES: ReadonlyArray<{ type: WorkflowNodeType; label: string }> = [
  { type: 'input_text', label: '文本输入' }, { type: 'input_asset', label: '素材输入' },
  { type: 'prompt_transform', label: '提示词转换' }, { type: 'generate_text', label: 'LLM 文本生成' },
  { type: 'generate_image', label: '图像生成' }, { type: 'generate_video', label: '视频生成' },
  { type: 'generate_audio', label: '语音合成' }, { type: 'custom_comfy_api', label: 'ComfyUI API' },
  { type: 'av_mux', label: '音画合成' }, { type: 'compare', label: '对比舞台' },
  { type: 'output', label: '最终输出' },
];

const PROMPT_MODES = [
  { value: 'danbooru_tipo', label: '结构化标签扩写 TIPO (KBlueLeaf/TIPO-500M-ft)' },
  { value: 'natural_cinematic', label: '自然语言电影感润色' },
  { value: 'passthru', label: '原样透传 (Passthru)' },
];

function isSeedInputField(f: WorkflowInputFieldDTO): boolean {
  if (f.type !== 'number') return false;
  const k = f.key.toLowerCase();
  return k === 'seed' || k.endsWith('_seed') || k.includes('seed') || f.label.includes('种子');
}

function generateRandomSeed(previous?: unknown): number {
  const maxSeed = 2147483647;
  let next: number;
  if (typeof globalThis.crypto !== 'undefined' && typeof globalThis.crypto.getRandomValues === 'function') {
    const buf = new Uint32Array(1);
    globalThis.crypto.getRandomValues(buf);
    next = (buf[0] % maxSeed) + 1;
  } else {
    next = Math.floor(Math.random() * maxSeed) + 1;
  }
  if (typeof previous === 'number' && next === previous) {
    next = (next % maxSeed) + 1;
  }
  return next;
}

function buildInitialSeedAutoRandom(wf: WorkflowDTO): Record<string, boolean> {
  const flags: Record<string, boolean> = {};
  for (const f of wf.spec.inputs) {
    if (isSeedInputField(f)) flags[f.key] = true;
  }
  return flags;
}

function buildDefaultComfyFilename(rawName: string, fallbackId: string): string {
  const cleaned = rawName
    .replaceAll('..', ' ')
    .replace(/[:\\/*?"<>|\x00-\x1f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .replace(/^[ ._-]+|[ ._-]+$/g, '')
    .replace(/\.json$/i, '')
    .slice(0, 80)
    .replace(/^[ ._-]+|[ ._-]+$/g, '');
  return `${cleaned || fallbackId || 'workflow'}.json`;
}

function buildInitialInputs(wf: WorkflowDTO, preAsset?: StudioAssetDTO | null): Record<string, unknown> {
  const vals: Record<string, unknown> = {};
  for (const f of wf.spec.inputs) {
    vals[f.key] = f.default !== undefined && f.default !== null ? f.default : f.type === 'boolean' ? false : '';
  }
  if (preAsset) {
    const match = wf.spec.inputs.find((f) => f.type === `asset_${preAsset.kind}`);
    if (match) vals[match.key] = preAsset.id;
  }
  return vals;
}

function parseSizeDimensions(rawSize: unknown): { width: string | number; height: string | number } | null {
  if (typeof rawSize !== 'string') return null;
  const m = /^(\d+|\{\{[^}]+\}\})\s*[xX×]\s*(\d+|\{\{[^}]+\}\})$/.exec(rawSize.trim());
  if (!m) return null;
  return {
    width: /^\d+$/.test(m[1]) ? Number(m[1]) : m[1],
    height: /^\d+$/.test(m[2]) ? Number(m[2]) : m[2],
  };
}

function resolveNodeDimensions(node: WorkflowNodeDTO): {
  width: string | number;
  height: string | number;
  defaultW: number;
  defaultH: number;
} {
  const defaultW = node.type === 'generate_video' ? 832 : 1024;
  const defaultH = node.type === 'generate_video' ? 480 : 1024;
  const fromSize = parseSizeDimensions(node.params.size);
  const rawW = node.params.width;
  const rawH = node.params.height;
  const width = rawW !== undefined && rawW !== null
    ? (typeof rawW === 'number' || typeof rawW === 'string' ? rawW : String(rawW))
    : (fromSize?.width ?? defaultW);
  const height = rawH !== undefined && rawH !== null
    ? (typeof rawH === 'number' || typeof rawH === 'string' ? rawH : String(rawH))
    : (fromSize?.height ?? defaultH);
  return { width, height, defaultW, defaultH };
}

function isTextUpstreamNode(node?: WorkflowNodeDTO): boolean {
  return node?.type === 'generate_text' || node?.type === 'prompt_transform';
}

function syncNodesPromptWithEdges(
  nodes: WorkflowNodeDTO[],
  nextEdges: WorkflowEdgeDTO[],
  prevEdges?: WorkflowEdgeDTO[],
): WorkflowNodeDTO[] {
  const nodeById = new Map(nodes.map((n) => [n.id, n]));
  const prevIds = prevEdges ? new Set(prevEdges.map((e) => e.id)) : null;
  const addedEdges = prevIds ? nextEdges.filter((e) => !prevIds.has(e.id)) : [];
  const removedEdges = prevEdges ? prevEdges.filter((e) => !nextEdges.some((ne) => ne.id === e.id)) : [];

  return nodes.map((n) => {
    const incomingTextEdges = nextEdges.filter((e) => (
      e.target === n.id
      && (!e.target_handle || e.target_handle === 'prompt' || e.target_handle === 'text')
      && isTextUpstreamNode(nodeById.get(e.source))
    ));
    const addedTextEdge = addedEdges.find((e) => (
      e.target === n.id
      && (!e.target_handle || e.target_handle === 'prompt' || e.target_handle === 'text')
      && isTextUpstreamNode(nodeById.get(e.source))
    ));
    const removedSources = removedEdges
      .filter((e) => e.target === n.id && isTextUpstreamNode(nodeById.get(e.source)))
      .map((e) => e.source);

    if (n.type === 'generate_audio') {
      const curText = typeof n.params.text === 'string' ? n.params.text.trim() : '';
      const params = { ...n.params };
      if (addedTextEdge && (!curText || curText === '{{inputs.text}}' || curText === '{{inputs.prompt}}' || /^\{\{steps\.[^.]+\.text\}\}$/.test(curText))) {
        params.text = `{{steps.${addedTextEdge.source}.text}}`;
        return { ...n, params };
      }
      if (incomingTextEdges.length > 0 && (curText === '{{inputs.text}}' || curText === '{{inputs.prompt}}')) {
        params.text = `{{steps.${incomingTextEdges[incomingTextEdges.length - 1].source}.text}}`;
        return { ...n, params };
      }
      if (removedSources.some((sid) => curText === `{{steps.${sid}.text}}`)) {
        if (incomingTextEdges.length > 0) {
          params.text = `{{steps.${incomingTextEdges[incomingTextEdges.length - 1].source}.text}}`;
        } else {
          delete params.text;
        }
        return { ...n, params };
      }
      return n;
    }

    if (n.type === 'custom_comfy_api') {
      if (addedTextEdge || incomingTextEdges.length > 0) {
        const srcId = (addedTextEdge ?? incomingTextEdges[incomingTextEdges.length - 1]).source;
        let mutated = false;
        const nextBindings = { ...n.param_bindings };
        for (const [bk, bv] of Object.entries(nextBindings)) {
          const trimmed = bv.trim();
          if (trimmed === '{{inputs.prompt}}' || (addedTextEdge && /^\{\{steps\.[^.]+\.text\}\}$/.test(trimmed))) {
            nextBindings[bk] = `{{steps.${srcId}.text}}`;
            mutated = true;
          }
        }
        return mutated ? { ...n, param_bindings: nextBindings } : n;
      }
      if (removedSources.length > 0) {
        let mutated = false;
        const nextBindings = { ...n.param_bindings };
        for (const [bk, bv] of Object.entries(nextBindings)) {
          if (removedSources.some((sid) => bv.trim() === `{{steps.${sid}.text}}`)) {
            nextBindings[bk] = '{{inputs.prompt}}';
            mutated = true;
          }
        }
        return mutated ? { ...n, param_bindings: nextBindings } : n;
      }
      return n;
    }

    if (n.type === 'generate_image' || n.type === 'generate_video' || n.type === 'generate_text' || n.type === 'prompt_transform') {
      const curPrompt = typeof n.params.prompt === 'string' ? n.params.prompt.trim() : '';
      const params = { ...n.params };
      if (addedTextEdge && (!curPrompt || curPrompt === '{{inputs.prompt}}' || /^\{\{steps\.[^.]+\.text\}\}$/.test(curPrompt))) {
        params.prompt = `{{steps.${addedTextEdge.source}.text}}`;
        return { ...n, params };
      }
      if (incomingTextEdges.length > 0 && curPrompt === '{{inputs.prompt}}') {
        params.prompt = `{{steps.${incomingTextEdges[incomingTextEdges.length - 1].source}.text}}`;
        return { ...n, params };
      }
      if (removedSources.some((sid) => curPrompt === `{{steps.${sid}.text}}`)) {
        if (incomingTextEdges.length > 0) {
          params.prompt = `{{steps.${incomingTextEdges[incomingTextEdges.length - 1].source}.text}}`;
        } else {
          delete params.prompt;
        }
        return { ...n, params };
      }
    }
    return n;
  });
}

function normalizeSpecForSave(spec: WorkflowSpecDTO): WorkflowSpecDTO {
  const edgeSyncedNodes = syncNodesPromptWithEdges(spec.nodes, spec.edges);
  const nodes = edgeSyncedNodes.map((n) => {
    if (n.type !== 'generate_image' && n.type !== 'generate_video') return n;
    const hasExplicitDim = n.params.width !== undefined || n.params.height !== undefined || n.params.size !== undefined;
    if (!hasExplicitDim && n.type === 'generate_video') return n;
    const { width, height, defaultW, defaultH } = resolveNodeDimensions(n);
    const effW = width === '' ? defaultW : width;
    const effH = height === '' ? defaultH : height;
    return {
      ...n,
      params: {
        ...n.params,
        width: effW,
        height: effH,
        size: `${effW}x${effH}`,
      },
    };
  });
  return { ...spec, nodes };
}

export interface WorkflowWorkspaceProps {
  workflow: WorkflowDTO;
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  assets: StudioAssetDTO[];
  canReadFleet?: boolean;
  canLaunch: boolean;
  isViewer: boolean;
  autoRun?: boolean;
  initialRunId?: string | null;
  focusMode?: boolean;
  onToggleFocusMode?: () => void;
  preAttachedAsset?: StudioAssetDTO | null;
  onClearPreAttachedAsset?: () => void;
  onBack: () => void;
  onOpenPublish: (wf: WorkflowDTO, inputs: Record<string, unknown>, dirtySpec?: WorkflowSpecDTO | null) => void;
  onWorkflowUpdated: (wf: WorkflowDTO) => void;
  onWorkflowDeleted: (id: string) => void;
  onWorkflowCloned: (wf: WorkflowDTO) => void;
  onJobCreated?: () => void | Promise<void>;
  onAssetsMutated?: () => void;
  onOpenLauncherPreset: (preset: LauncherPreset) => void;
  onOpenModelsDialog?: (req?: OpenModelsDialogRequest) => void;
}

export function WorkflowWorkspace({
  workflow, runtimes, catalog, assets, canReadFleet = true, canLaunch, isViewer, autoRun = false,
  initialRunId = null, focusMode = false, onToggleFocusMode,
  preAttachedAsset, onClearPreAttachedAsset, onBack, onOpenPublish,
  onWorkflowUpdated, onWorkflowDeleted, onWorkflowCloned, onJobCreated, onAssetsMutated, onOpenLauncherPreset, onOpenModelsDialog,
}: WorkflowWorkspaceProps) {
  const editable = !workflow.is_builtin && !isViewer;
  const [draftSpec, setDraftSpec] = useState<WorkflowSpecDTO>(() => structuredClone(workflow.spec));
  const [dirty, setDirty] = useState(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(workflow.spec.nodes[0]?.id ?? null);
  const [inputValues, setInputValues] = useState<Record<string, unknown>>(() => buildInitialInputs(workflow, preAttachedAsset));
  const [seedAutoRandom, setSeedAutoRandom] = useState<Record<string, boolean>>(() => buildInitialSeedAutoRandom(workflow));
  const [saveOutputs, setSaveOutputs] = useState(true);
  const [saving, setSaving] = useState(false);
  const [running, setRunning] = useState(false);
  const [banner, setBanner] = useState<{ kind: 'error' | 'info'; text: string } | null>(null);

  const [launchPlan, setLaunchPlan] = useState<WorkflowLaunchPlanDTO | null>(null);
  const [recentRuns, setRecentRuns] = useState<WorkflowRunDTO[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<WorkflowRunDTO | null>(null);

  const [metaOpen, setMetaOpen] = useState(false);
  const [metaName, setMetaName] = useState(workflow.name);
  const [metaCategory, setMetaCategory] = useState<WorkflowCategory>(workflow.category);
  const [metaDesc, setMetaDesc] = useState(workflow.description);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [leaveConfirmOpen, setLeaveConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [pushComfyOpen, setPushComfyOpen] = useState(false);
  const [pushRuntimeId, setPushRuntimeId] = useState('');
  const [pushNodeId, setPushNodeId] = useState('');
  const [pushFilename, setPushFilename] = useState('');
  const [pushApplyInputs, setPushApplyInputs] = useState(true);
  const [pushOverwrite, setPushOverwrite] = useState(true);
  const [pushingComfy, setPushingComfy] = useState(false);
  const [pushError, setPushError] = useState<string | null>(null);
  const [pushResult, setPushResult] = useState<WorkflowPushToComfyResponseDTO | null>(null);
  const [newNodeType, setNewNodeType] = useState<WorkflowNodeType>('prompt_transform');
  const autoRunFiredRef = useRef(false);
  const activeWorkflowIdRef = useRef(workflow.id);
  activeWorkflowIdRef.current = workflow.id;
  const pushRuntimeFieldId = useId();
  const pushNodeFieldId = useId();
  const pushFilenameFieldId = useId();
  const voiceDatalistId = useId();
  const { data: voiceCatalog } = useVoicesQuery(true);

  useEffect(() => {
    setDraftSpec(structuredClone(workflow.spec));
    setDirty(false);
    setSelectedNodeId(workflow.spec.nodes[0]?.id ?? null);
    setInputValues(buildInitialInputs(workflow, preAttachedAsset));
    setSeedAutoRandom(buildInitialSeedAutoRandom(workflow));
    setLaunchPlan(null);
    setRecentRuns([]);
    setSelectedRunId(null);
    setActiveRun(null);
    setMetaName(workflow.name);
    setMetaCategory(workflow.category);
    setMetaDesc(workflow.description);
    autoRunFiredRef.current = false;
    if (preAttachedAsset) onClearPreAttachedAsset?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workflow.id]);

  useEffect(() => {
    if (!dirty) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [dirty]);

  const refreshPlanAndRuns = useCallback(async () => {
    const targetWfId = workflow.id;
    const [plan, runsRaw, deepRunRaw] = await Promise.all([
      adminClient.getWorkflowLaunchPlan(targetWfId).catch(() => null),
      adminClient.listWorkflowRuns({ workflowId: targetWfId, limit: 12 }).catch(() => []),
      initialRunId ? adminClient.getWorkflowRun(initialRunId).catch(() => null) : Promise.resolve(null),
    ]);
    if (activeWorkflowIdRef.current !== targetWfId) return;
    if (plan) setLaunchPlan(plan);
    const runs = runsRaw.filter((r) => r.workflow_id === targetWfId);
    const deepRun = deepRunRaw && deepRunRaw.workflow_id === targetWfId ? deepRunRaw : null;
    const mergedRuns = deepRun && !runs.some((r) => r.id === deepRun.id) ? [deepRun, ...runs] : runs;
    setRecentRuns(mergedRuns);
    setActiveRun((prev) => {
      const validPrev = prev && prev.workflow_id === targetWfId ? prev : null;
      if (deepRun && (!validPrev || validPrev.id !== deepRun.id)) {
        setSelectedRunId(deepRun.id);
        return deepRun;
      }
      if (!validPrev) {
        setSelectedRunId(mergedRuns[0]?.id ?? null);
        return mergedRuns[0] ?? null;
      }
      const matched = mergedRuns.find((r) => r.id === validPrev.id);
      if (matched) return matched;
      return validPrev;
    });
  }, [workflow.id, initialRunId]);

  useEffect(() => { void refreshPlanAndRuns(); }, [refreshPlanAndRuns, runtimes.length]);

  const pollRun = useCallback(async (runId: string) => {
    try {
      const next = await adminClient.getWorkflowRun(runId);
      if (next.workflow_id !== activeWorkflowIdRef.current) return;
      setActiveRun(next);
      setRecentRuns((prev) => [next, ...prev.filter((r) => r.id !== next.id && r.workflow_id === activeWorkflowIdRef.current)].slice(0, 12));
      if (next.status === 'succeeded' || next.status === 'failed' || next.status === 'canceled') onAssetsMutated?.();
    } catch { /* ignore */ }
  }, [onAssetsMutated]);

  const isInFlight = activeRun?.status === 'queued' || activeRun?.status === 'running';
  useStudioEventStream(
    ['workflow_run.started', 'workflow_run.step_updated', 'workflow_run.completed', 'workflow_run.failed', 'workflow_run.canceled'],
    (msg) => {
      const payload = (msg.data.payload && typeof msg.data.payload === 'object' ? msg.data.payload : msg.data) as Record<string, unknown>;
      const rid = typeof payload.run_id === 'string'
        ? payload.run_id
        : typeof msg.data.run_id === 'string'
          ? msg.data.run_id
          : typeof msg.data.id === 'string'
            ? msg.data.id
            : null;
      if (rid && activeRun && rid === activeRun.id) void pollRun(rid);
    },
    Boolean(isInFlight && canReadFleet),
  );

  useEffect(() => {
    if (!activeRun || !isInFlight) return;
    const t = window.setInterval(() => void pollRun(activeRun.id), 2500);
    return () => window.clearInterval(t);
  }, [activeRun, isInFlight, pollRun]);

  const stepsByNodeId = useMemo<Record<string, WorkflowStepRunDTO>>(() => {
    const map: Record<string, WorkflowStepRunDTO> = {};
    for (const s of activeRun?.steps ?? []) map[s.node_id] = s;
    return map;
  }, [activeRun]);

  const selectedNode = useMemo(() => draftSpec.nodes.find((n) => n.id === selectedNodeId) ?? null, [draftSpec.nodes, selectedNodeId]);
  const readyRuntimes = useMemo(() => runtimes.filter((r) => r.status === 'ready'), [runtimes]);
  const readyComfyRuntimes = useMemo(
    () => readyRuntimes.filter((r) => r.comfy_local_port != null),
    [readyRuntimes],
  );
  const comfyApiNodes = useMemo(
    () =>
      draftSpec.nodes.filter(
        (n) =>
          n.type === 'custom_comfy_api'
          && n.comfy_workflow_json != null
          && Object.keys(n.comfy_workflow_json).length > 0,
      ),
    [draftSpec.nodes],
  );
  const imageModels = useMemo(
    () => (catalog?.models ?? []).filter((m) => m.kind === 'image'),
    [catalog?.models],
  );
  const videoModels = useMemo(
    () => (catalog?.models ?? []).filter((m) => m.kind === 'video'),
    [catalog?.models],
  );
  const comfyModels = useMemo(
    () => (catalog?.models ?? []).filter((m) => m.engine === 'comfyui' || m.kind === 'image' || m.kind === 'video'),
    [catalog?.models],
  );
  const llmModels = useMemo(
    () => (catalog?.models ?? []).filter((m) => m.kind === 'chat' || m.engine === 'llm'),
    [catalog?.models],
  );
  const ttsModels = useMemo(
    () => (catalog?.models ?? []).filter((m) => m.kind === 'audio' || m.engine === 'tts'),
    [catalog?.models],
  );
  const audioAssets = useMemo(() => assets.filter((a) => a.kind === 'audio'), [assets]);

  const updateSpec = (fn: (prev: WorkflowSpecDTO) => WorkflowSpecDTO) => { setDraftSpec(fn); setDirty(true); };
  const patchNode = (nodeId: string, patch: Partial<WorkflowNodeDTO>) =>
    updateSpec((prev) => ({ ...prev, nodes: prev.nodes.map((n) => (n.id === nodeId ? { ...n, ...patch } : n)) }));

  const patchNodeParam = (nodeId: string, key: string, value: unknown) =>
    updateSpec((prev) => ({
      ...prev,
      nodes: prev.nodes.map((n) => {
        if (n.id !== nodeId) return n;
        const params = { ...n.params };
        if (value === '' || value === undefined || value === null) delete params[key];
        else params[key] = value;
        if (key === 'voice') delete params.voice_id;
        return { ...n, params };
      }),
    }));

  const patchNodeDimension = (nodeId: string, axis: 'width' | 'height', rawInput: string, commitEmpty = false) =>
    updateSpec((prev) => ({
      ...prev,
      nodes: prev.nodes.map((n) => {
        if (n.id !== nodeId) return n;
        const { width: curW, height: curH, defaultW, defaultH } = resolveNodeDimensions(n);
        const defAxis = axis === 'width' ? defaultW : defaultH;
        let nextVal: string | number;
        if (rawInput === '') {
          nextVal = commitEmpty ? defAxis : '';
        } else if (rawInput.includes('{{')) {
          nextVal = rawInput;
        } else {
          const parsed = Math.round(Number(rawInput));
          nextVal = Number.isFinite(parsed) && parsed > 0 ? parsed : defAxis;
        }
        const finalW = axis === 'width' ? nextVal : curW;
        const finalH = axis === 'height' ? nextVal : curH;
        const sizeW = finalW === '' ? defaultW : finalW;
        const sizeH = finalH === '' ? defaultH : finalH;
        return {
          ...n,
          params: {
            ...n.params,
            width: finalW,
            height: finalH,
            size: `${sizeW}x${sizeH}`,
          },
        };
      }),
    }));

  const isTemplateExpr = (v: unknown): v is string => typeof v === 'string' && v.includes('{{');

  const pickPreferredModelId = useCallback((models: ModelSpecDTO[], fallbackId: string): string => (
    models.find((m) => readyRuntimes.some((rt) => rt.models.includes(m.id)))?.id
    ?? models[0]?.id
    ?? fallbackId
  ), [readyRuntimes]);

  const handleAddNode = () => {
    const existingIds = new Set(draftSpec.nodes.map((n) => n.id));
    const prefix = `${newNodeType}_`;
    let maxNum = 0;
    for (const n of draftSpec.nodes) {
      if (n.id.startsWith(prefix)) {
        const num = Number(n.id.slice(prefix.length));
        if (Number.isInteger(num) && num > maxNum) maxNum = num;
      }
    }
    let idx = Math.max(maxNum + 1, draftSpec.nodes.length + 1);
    while (existingIds.has(`${prefix}${idx}`)) idx += 1;
    const id = `${prefix}${idx}`;
    const label = ADDABLE_NODES.find((n) => n.type === newNodeType)?.label ?? newNodeType;
    const params: Record<string, unknown> =
      newNodeType === 'prompt_transform' ? { mode: 'danbooru_tipo', prompt: '{{inputs.prompt}}' }
      : newNodeType === 'generate_text' ? { system_prompt: '', prompt: '', temperature: 0.7, max_tokens: 512 }
      : newNodeType === 'generate_image' ? { prompt: '{{inputs.prompt}}', width: 1024, height: 1024, size: '1024x1024' }
      : newNodeType === 'generate_video' ? { prompt: '{{inputs.prompt}}', width: 832, height: 480, size: '832x480', duration_sec: 5 }
      : newNodeType === 'generate_audio' ? { mode: 'speech', text: '{{inputs.text}}', voice: 'Ryan', language: 'auto', speed: 1.0, response_format: 'wav' }
      : newNodeType === 'input_text' ? { input_key: 'prompt' } : {};
    const defaultModelId = newNodeType === 'generate_image'
      ? pickPreferredModelId(imageModels, 'qwen-image-2.1-int8')
      : newNodeType === 'generate_video'
        ? pickPreferredModelId(videoModels, 'wan-2.2-5b')
        : newNodeType === 'generate_text'
          ? pickPreferredModelId(llmModels, 'qwen3-8b-instruct')
          : newNodeType === 'generate_audio'
            ? (ttsModels.length > 0 ? 'auto' : 'auto')
            : undefined;
    const node: WorkflowNodeDTO = {
      id, type: newNodeType, label: `${label} ${idx}`,
      position: { x: 80 + (idx % 4) * 260, y: 120 + Math.floor(idx / 4) * 180 },
      ...(defaultModelId ? { model_id: defaultModelId } : {}),
      params, param_bindings: {},
    };
    updateSpec((prev) => ({ ...prev, nodes: [...prev.nodes, node] }));
    setSelectedNodeId(id);
  };

  const handleDeleteNodes = (nodeIds: string[]) => {
    const drop = new Set(nodeIds);
    updateSpec((prev) => {
      const remainingNodes = prev.nodes.filter((n) => !drop.has(n.id));
      const remainingEdges = prev.edges.filter((e) => !drop.has(e.source) && !drop.has(e.target));
      return {
        ...prev,
        nodes: syncNodesPromptWithEdges(remainingNodes, remainingEdges, prev.edges),
        edges: remainingEdges,
      };
    });
    if (selectedNodeId && drop.has(selectedNodeId)) setSelectedNodeId(null);
  };

  const buildDraftWorkflowSnapshot = useCallback((specOverride?: WorkflowSpecDTO): WorkflowDTO => {
    const normalizedSpec = normalizeSpecForSave(specOverride ?? draftSpec);
    const seenModels = new Set<string>();
    const reqModels: string[] = [];
    let needsComfy = false;
    let needsLlm = false;
    let needsTts = false;
    for (const n of normalizedSpec.nodes) {
      if (n.type === 'custom_comfy_api') needsComfy = true;
      if (n.type === 'generate_text') needsLlm = true;
      if (n.type === 'generate_audio') needsTts = true;
      const mid = (n.model_id ?? '').trim();
      const isAuto = (n.type === 'generate_text' || n.type === 'generate_audio') && mid.toLowerCase() === 'auto';
      if (mid && !isAuto && !seenModels.has(mid)) {
        seenModels.add(mid);
        reqModels.push(mid);
      }
    }
    return {
      ...workflow,
      name: metaName.trim() || workflow.name,
      category: metaCategory,
      description: metaDesc,
      spec: normalizedSpec,
      required_models: reqModels,
      needs_comfy_runtime: needsComfy,
      needs_llm_runtime: needsLlm,
      needs_tts_runtime: needsTts,
    };
  }, [workflow, draftSpec, metaName, metaCategory, metaDesc]);

  const handleSave = async () => {
    if (saving) return;
    setSaving(true);
    setBanner(null);
    const normalizedSpec = normalizeSpecForSave(draftSpec);
    try {
      if (workflow.is_builtin) {
        const cloned = await adminClient.createWorkflow({
          name: `${workflow.name} (自定义)`, category: workflow.category, description: workflow.description, spec: normalizedSpec,
        });
        setDirty(false);
        onWorkflowCloned(cloned);
      } else {
        const updated = await adminClient.updateWorkflow(workflow.id, { spec: normalizedSpec });
        setDraftSpec(structuredClone(updated.spec));
        setDirty(false);
        onWorkflowUpdated(updated);
        setBanner({ kind: 'info', text: `已保存新版本 v${updated.version}` });
      }
    } catch (err) {
      setBanner({ kind: 'error', text: err instanceof AdminApiError || err instanceof Error ? err.message : '保存失败' });
    } finally {
      setSaving(false);
    }
  };

  const handleSaveMeta = async () => {
    if (!metaName.trim() || saving) return;
    setSaving(true);
    setBanner(null);
    try {
      const updated = await adminClient.updateWorkflow(workflow.id, {
        name: metaName.trim(), category: metaCategory, description: metaDesc.trim(),
      });
      setMetaOpen(false);
      onWorkflowUpdated(updated);
    } catch (err) {
      setBanner({ kind: 'error', text: err instanceof Error ? err.message : '更新信息失败' });
    } finally {
      setSaving(false);
    }
  };

  const handleRun = useCallback(async () => {
    if (running || saving) return;
    setRunning(true);
    setBanner(null);
    const normalizedSpec = normalizeSpecForSave(draftSpec);
    const effectiveInputs: Record<string, unknown> = { ...inputValues };
    let didRoll = false;
    for (const f of normalizedSpec.inputs) {
      if (!isSeedInputField(f)) continue;
      const cur = effectiveInputs[f.key];
      const needsRoll =
        (seedAutoRandom[f.key] ?? true)
        || cur === ''
        || cur === null
        || cur === undefined
        || typeof cur !== 'number'
        || !Number.isFinite(cur)
        || cur < 0;
      if (needsRoll) {
        effectiveInputs[f.key] = generateRandomSeed(cur);
        didRoll = true;
      }
    }
    if (didRoll) setInputValues(effectiveInputs);
    try {
      if (editable && dirty) {
        setSaving(true);
        try {
          const updated = await adminClient.updateWorkflow(workflow.id, { spec: normalizedSpec });
          setDraftSpec(structuredClone(updated.spec));
          setDirty(false);
          onWorkflowUpdated(updated);
        } finally {
          setSaving(false);
        }
      }
      const run = await adminClient.runWorkflow(workflow.id, { inputs: effectiveInputs, save_outputs_to_assets: saveOutputs });
      setActiveRun(run);
      setSelectedRunId(run.id);
      setRecentRuns((prev) => [run, ...prev.filter((r) => r.id !== run.id)].slice(0, 12));
      await onJobCreated?.();
    } catch (err) {
      setBanner({ kind: 'error', text: err instanceof AdminApiError || err instanceof Error ? err.message : '启动运行失败' });
    } finally {
      setRunning(false);
    }
  }, [running, saving, editable, dirty, workflow.id, inputValues, draftSpec, seedAutoRandom, saveOutputs, onWorkflowUpdated, onJobCreated]);

  useEffect(() => {
    if (autoRun && !autoRunFiredRef.current && launchPlan?.all_ready) {
      autoRunFiredRef.current = true;
      void handleRun();
    }
  }, [autoRun, launchPlan?.all_ready, handleRun]);

  const handleCancelRun = async () => {
    if (!activeRun) return;
    try { setActiveRun(await adminClient.cancelWorkflowRun(activeRun.id)); }
    catch (err) { setBanner({ kind: 'error', text: err instanceof Error ? err.message : '取消运行失败' }); }
  };

  const handleDeleteWorkflow = async () => {
    setDeleting(true);
    try {
      await adminClient.deleteWorkflow(workflow.id);
      setDeleteOpen(false);
      onWorkflowDeleted(workflow.id);
    } catch (err) {
      setBanner({ kind: 'error', text: err instanceof Error ? err.message : '删除工作流失败' });
    } finally {
      setDeleting(false);
    }
  };

  const handleCheckMissingModels = (targetRuntimeId?: string, targetNodeId?: string) => {
    const targetNode =
      comfyApiNodes.find((n) => n.id === (targetNodeId ?? selectedNodeId)) ?? comfyApiNodes[0] ?? null;
    if (!targetNode?.comfy_workflow_json) {
      setBanner({ kind: 'error', text: '当前工作流不包含可检测依赖的 ComfyUI 节点。' });
      return;
    }
    const targetRuntime =
      (targetRuntimeId ? readyComfyRuntimes.find((r) => r.id === targetRuntimeId) : null)
      ?? readyComfyRuntimes.find((r) => r.id === targetNode.runtime_id)
      ?? readyComfyRuntimes[0]
      ?? null;
    if (!targetRuntime) {
      setBanner({ kind: 'error', text: '当前没有运行中的 ComfyUI 就绪实例，请先启动或等待实例就绪后再检测缺失模型。' });
      return;
    }
    setBanner(null);
    onOpenModelsDialog?.({
      runtime: targetRuntime,
      workflowJson: targetNode.comfy_workflow_json,
      workflowLabel: workflow.name,
    });
  };

  const openPushComfyModal = () => {
    const preferredNode =
      comfyApiNodes.find((n) => n.id === selectedNodeId) ?? comfyApiNodes[0] ?? null;
    const preferredRuntime =
      readyComfyRuntimes.find((r) => r.id === preferredNode?.runtime_id)
      ?? readyComfyRuntimes[0]
      ?? null;
    setPushNodeId(preferredNode?.id ?? '');
    setPushRuntimeId(preferredRuntime?.id ?? '');
    setPushFilename(buildDefaultComfyFilename(workflow.name, workflow.id));
    setPushApplyInputs(true);
    setPushOverwrite(true);
    setPushError(null);
    setPushResult(null);
    setPushComfyOpen(true);
  };

  const handlePushToComfy = async () => {
    if (pushingComfy || !pushRuntimeId) return;
    const targetNode =
      comfyApiNodes.find((n) => n.id === pushNodeId) ?? comfyApiNodes[0] ?? null;
    if (!targetNode?.comfy_workflow_json) {
      setPushError('当前工作流不包含可转入的 ComfyUI API 节点');
      return;
    }
    setPushingComfy(true);
    setPushError(null);
    setPushResult(null);
    try {
      const res = await adminClient.pushWorkflowToComfy(workflow.id, {
        runtime_id: pushRuntimeId,
        node_id: targetNode.id,
        filename: pushFilename.trim() || undefined,
        overwrite: pushOverwrite,
        apply_inputs: pushApplyInputs,
        inputs: pushApplyInputs ? inputValues : {},
        comfy_workflow_json: targetNode.comfy_workflow_json,
        param_bindings: targetNode.param_bindings,
      });
      setPushResult(res);
    } catch (err) {
      setPushError(
        err instanceof AdminApiError || err instanceof Error ? err.message : '转入 ComfyUI 失败',
      );
    } finally {
      setPushingComfy(false);
    }
  };

  return (
    <div className="space-y-5" data-testid="workflow-workspace-view">
      {/* Header Breadcrumb & Primary Actions */}
      <div className="cms-card flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <button
            type="button"
            className="cms-btn cms-btn-secondary cms-btn-sm"
            data-testid="workflow-back-to-library-btn"
            onClick={() => { if (dirty) setLeaveConfirmOpen(true); else onBack(); }}
          >
            <ArrowLeft size={14} strokeWidth={1.8} aria-hidden="true" /><span>返回工作流库</span>
          </button>
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <h2 className="m-0 truncate text-base font-semibold" style={{ color: 'var(--text-primary)' }}>{workflow.name}</h2>
            <span className="cms-badge cms-badge-info font-mono-data">v{workflow.version}</span>
            <span className="cms-badge cms-badge-neutral">{CATEGORY_LABELS[workflow.category]}</span>
            {workflow.is_builtin && <span className="cms-badge cms-badge-warning">官方模板</span>}
            {workflow.is_published && <span className="cms-badge cms-badge-success">API 已发布</span>}
            {dirty && <span className="cms-badge cms-badge-warning">未保存修改</span>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {onToggleFocusMode && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm hidden lg:inline-flex"
              data-testid="workflow-focus-toggle"
              aria-pressed={focusMode}
              onClick={onToggleFocusMode}
            >
              {focusMode ? <Minimize2 size={14} strokeWidth={1.75} aria-hidden="true" /> : <Maximize2 size={14} strokeWidth={1.75} aria-hidden="true" />}
              <span>{focusMode ? '恢复侧栏' : '专注画布'}</span>
            </button>
          )}
          {editable && (
            <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => setMetaOpen(true)}>
              <Pencil size={14} strokeWidth={1.75} aria-hidden="true" /><span>修改信息</span>
            </button>
          )}
          {!isViewer && (
            <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" data-testid="workflow-save-btn" disabled={saving || (!workflow.is_builtin && !dirty)} onClick={() => void handleSave()}>
              {workflow.is_builtin ? <CopyPlus size={14} strokeWidth={1.75} aria-hidden="true" /> : <Save size={14} strokeWidth={1.75} aria-hidden="true" />}
              <span>{saving ? '保存中…' : workflow.is_builtin ? '另存为我的工作流' : '保存新版本'}</span>
            </button>
          )}
          <button
            type="button"
            className="cms-btn cms-btn-secondary cms-btn-sm"
            onClick={() => onOpenPublish(buildDraftWorkflowSnapshot(), inputValues, editable && dirty ? normalizeSpecForSave(draftSpec) : null)}
          >
            <Globe size={14} strokeWidth={1.75} aria-hidden="true" /><span>API 发布</span>
          </button>
          {comfyApiNodes.length > 0 && onOpenModelsDialog && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              data-testid="workflow-check-models-btn"
              onClick={() => handleCheckMissingModels()}
            >
              <HardDrive size={14} strokeWidth={1.75} aria-hidden="true" /><span>检测缺模并补齐</span>
            </button>
          )}
          {!isViewer && comfyApiNodes.length > 0 && (
            <button
              type="button"
              className="cms-btn cms-btn-secondary cms-btn-sm"
              data-testid="workflow-push-comfy-btn"
              onClick={openPushComfyModal}
            >
              <Send size={14} strokeWidth={1.75} aria-hidden="true" /><span>转入 ComfyUI</span>
            </button>
          )}
          <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => downloadWorkflowAsJson(buildDraftWorkflowSnapshot())}>
            <Download size={14} strokeWidth={1.75} aria-hidden="true" /><span>导出 JSON</span>
          </button>
          {editable && (
            <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => setDeleteOpen(true)}>
              <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" /><span>删除</span>
            </button>
          )}
        </div>
      </div>

      {banner && (
        <div
          role={banner.kind === 'error' ? 'alert' : 'status'} className="rounded-lg border px-4 py-2.5 text-sm"
          style={banner.kind === 'error'
            ? { backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }
            : { backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent-soft-text)', borderColor: 'var(--border-subtle)' }}
        >
          {banner.text}
        </div>
      )}

      {launchPlan && (!launchPlan.all_ready || launchPlan.needs_llm_runtime || launchPlan.needs_tts_runtime) && (
        <div
          className="cms-tray"
          data-testid="workflow-decoupled-readiness"
          style={{ borderColor: launchPlan.all_ready ? 'var(--border-subtle)' : 'var(--warning-border)' }}
        >
          <div
            className="cms-tray-inner flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"
            style={launchPlan.all_ready ? undefined : { backgroundColor: 'var(--warning-bg)', borderColor: 'var(--warning-border)' }}
          >
            <div className="min-w-0 space-y-1.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                {!launchPlan.all_ready ? (
                  <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: 'var(--warning-text)' }}>
                    <AlertTriangle size={15} strokeWidth={1.85} aria-hidden="true" />
                    <span>解耦算力池尚未完全就绪</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: 'var(--success-text)' }}>
                    <CheckCircle2 size={15} strokeWidth={1.85} aria-hidden="true" />
                    <span>解耦算力池就绪（LLM / TTS / 媒资自动调度）</span>
                  </span>
                )}
                {launchPlan.needs_llm_runtime && (
                  <span className={`cms-badge ${launchPlan.has_ready_llm_runtime ? 'cms-badge-success' : 'cms-badge-warning'}`}>
                    LLM 池：{launchPlan.has_ready_llm_runtime ? '就绪 · Least-Busy' : '缺少就绪 LLM'}
                  </span>
                )}
                {launchPlan.needs_tts_runtime && (
                  <span className={`cms-badge ${launchPlan.has_ready_tts_runtime ? 'cms-badge-success' : 'cms-badge-warning'}`}>
                    TTS 池：{launchPlan.has_ready_tts_runtime ? '就绪 · 自动调度' : '缺少就绪 TTS'}
                  </span>
                )}
                {launchPlan.needs_comfy_runtime && (
                  <span className={`cms-badge ${launchPlan.has_ready_comfy_runtime ? 'cms-badge-success' : 'cms-badge-warning'}`}>
                    ComfyUI 池：{launchPlan.has_ready_comfy_runtime ? '就绪' : '待启动'}
                  </span>
                )}
              </div>
              {launchPlan.missing_models.length > 0 && (
                <div className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>
                  缺就绪模型：{launchPlan.missing_models.join(', ')}
                </div>
              )}
            </div>

            {canLaunch && !launchPlan.all_ready && launchPlan.recommended_launches.length > 0 && (
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                {launchPlan.recommended_launches.map((rec, idx) => (
                  <button
                    key={`${rec.gpu_type}-${rec.instance_mode}-${idx}`}
                    type="button"
                    className="cms-btn cms-btn-primary cms-btn-sm"
                    data-testid={`workflow-launch-rec-${idx}`}
                    onClick={() => onOpenLauncherPreset({
                      gpuType: rec.gpu_type,
                      models: rec.models,
                      instanceMode: rec.instance_mode,
                      label: rec.label,
                    })}
                  >
                    <Cpu size={13} strokeWidth={1.75} aria-hidden="true" />
                    <span>启动 {rec.gpu_type}{rec.label ? ` · ${rec.label}` : ''}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Main Split: Canvas + Inspector | Run Form & Live Progress */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          <div className="cms-card space-y-3 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                节点编排画布（{draftSpec.nodes.length} 节点 · {draftSpec.edges.length} 连线）
              </span>
              {editable && (
                <div className="flex items-center gap-2">
                  <select aria-label="新增节点类型" value={newNodeType} onChange={(e) => setNewNodeType(e.target.value as WorkflowNodeType)} className="cms-select" style={{ inlineSize: 'auto', minBlockSize: '34px', paddingBlock: '0.25rem' }}>
                    {ADDABLE_NODES.map((n) => <option key={n.type} value={n.type}>{n.label}</option>)}
                  </select>
                  <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={handleAddNode}>
                    <Plus size={14} strokeWidth={2} aria-hidden="true" /><span>添加节点</span>
                  </button>
                </div>
              )}
            </div>

            <Suspense fallback={<div className="flex h-[380px] items-center justify-center rounded-lg border text-sm" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}><Loader2 size={18} className="mr-2 animate-spin" aria-hidden="true" />正在加载节点画布…</div>}>
              <WorkflowNodeCanvas
                workflowId={workflow.id} specNodes={draftSpec.nodes} specEdges={draftSpec.edges}
                stepsByNodeId={stepsByNodeId} selectedNodeId={selectedNodeId} editable={editable}
                onSelectNode={setSelectedNodeId}
                onNodesPositionChange={(pos) => updateSpec((prev) => ({ ...prev, nodes: prev.nodes.map((n) => (pos[n.id] ? { ...n, position: pos[n.id] } : n)) }))}
                onEdgesChangeSpec={(edges: WorkflowEdgeDTO[]) => updateSpec((prev) => ({
                  ...prev,
                  nodes: syncNodesPromptWithEdges(prev.nodes, edges, prev.edges),
                  edges,
                }))}
                onDeleteNodes={editable ? handleDeleteNodes : undefined}
              />
            </Suspense>
          </div>

          {selectedNode && (
            <div className="cms-card space-y-3.5 p-4" data-testid="workflow-node-inspector">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Wand2 size={15} strokeWidth={1.75} aria-hidden="true" />
                  <h3 className="m-0 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>节点属性：{selectedNode.label}</h3>
                  <span className="cms-badge cms-badge-neutral font-mono-data">{selectedNode.type}</span>
                </div>
                {editable && (
                  <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => handleDeleteNodes([selectedNode.id])}>
                    <Trash2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>删除节点</span>
                  </button>
                )}
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>显示名称</label>
                  <input className="cms-input" disabled={!editable} value={selectedNode.label} onChange={(e) => patchNode(selectedNode.id, { label: e.target.value })} />
                </div>

                {selectedNode.type === 'generate_text' && (
                  <div>
                    <label htmlFor={`node-${selectedNode.id}-llm-model`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>LLM 模型 ID</label>
                    <select
                      id={`node-${selectedNode.id}-llm-model`}
                      className="cms-select"
                      disabled={!editable}
                      data-testid="llm-node-model-select"
                      value={selectedNode.model_id || 'auto'}
                      onChange={(e) => patchNode(selectedNode.id, { model_id: e.target.value || 'auto' })}
                    >
                      <option value="auto">自动路由（Least-Busy MRU LLM 池）</option>
                      {selectedNode.model_id && selectedNode.model_id !== 'auto' && !llmModels.some((m) => m.id === selectedNode.model_id) && (
                        <option value={selectedNode.model_id}>{selectedNode.model_id} (自定义)</option>
                      )}
                      {llmModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.display_name} ({m.id}){isLlamaServerModel(m) ? ' [llama-server]' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {selectedNode.type === 'generate_audio' && (
                  <div>
                    <label htmlFor={`node-${selectedNode.id}-tts-model`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>语音模型 ID (TTS)</label>
                    <select
                      id={`node-${selectedNode.id}-tts-model`}
                      className="cms-select"
                      disabled={!editable}
                      data-testid="tts-node-model-select"
                      value={selectedNode.model_id || 'auto'}
                      onChange={(e) => patchNode(selectedNode.id, { model_id: e.target.value || 'auto' })}
                    >
                      <option value="auto">自动路由（TTS 算力池优先就绪实例）</option>
                      {selectedNode.model_id && selectedNode.model_id !== 'auto' && !ttsModels.some((m) => m.id === selectedNode.model_id) && (
                        <option value={selectedNode.model_id}>{selectedNode.model_id} (自定义)</option>
                      )}
                      {ttsModels.map((m) => (
                        <option key={m.id} value={m.id}>{m.display_name} ({m.id})</option>
                      ))}
                    </select>
                  </div>
                )}

                {(['generate_image', 'generate_video', 'custom_comfy_api'] as WorkflowNodeType[]).includes(selectedNode.type) && (() => {
                  const isCustomComfy = selectedNode.type === 'custom_comfy_api';
                  const modalModels = selectedNode.type === 'generate_image'
                    ? imageModels
                    : selectedNode.type === 'generate_video'
                      ? videoModels
                      : comfyModels;
                  const fallbackId = selectedNode.type === 'generate_image'
                    ? 'qwen-image-2.1-int8'
                    : selectedNode.type === 'generate_video'
                      ? 'wan-2.2-5b'
                      : '';
                  const curModelId = selectedNode.model_id ?? '';
                  return (
                    <div>
                      <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                        {selectedNode.type === 'generate_image' ? '图像模型 ID' : selectedNode.type === 'generate_video' ? '视频模型 ID' : '模型 ID'}
                      </label>
                      <select
                        className="cms-select"
                        disabled={!editable}
                        data-testid="media-node-model-select"
                        value={curModelId}
                        onChange={(e) => patchNode(selectedNode.id, { model_id: e.target.value || null })}
                      >
                        {isCustomComfy ? (
                          <option value="">自动匹配 / 未指定</option>
                        ) : !curModelId ? (
                          <option value="" disabled>请选择模型…</option>
                        ) : null}
                        {curModelId && !modalModels.some((m) => m.id === curModelId) && (
                          <option value={curModelId}>{curModelId} (自定义)</option>
                        )}
                        {modalModels.length === 0 && fallbackId && curModelId !== fallbackId && (
                          <option value={fallbackId}>{fallbackId}</option>
                        )}
                        {modalModels.map((m) => (
                          <option key={m.id} value={m.id}>{m.display_name} ({m.id})</option>
                        ))}
                      </select>
                    </div>
                  );
                })()}

                {selectedNode.type === 'generate_text' && (
                  <>
                    <div className="sm:col-span-2">
                      <label htmlFor={`node-${selectedNode.id}-system-prompt`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>系统提示词 (system_prompt)</label>
                      <textarea
                        id={`node-${selectedNode.id}-system-prompt`}
                        rows={2}
                        className="cms-textarea text-xs"
                        disabled={!editable}
                        data-testid="llm-node-system-prompt-input"
                        value={String(selectedNode.params.system_prompt ?? '')}
                        onChange={(e) => patchNodeParam(selectedNode.id, 'system_prompt', e.target.value)}
                        placeholder="设定角色、输出格式或风格要求（可选）"
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <label htmlFor={`node-${selectedNode.id}-pre-prompt`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>前置引导词 (pre_prompt，可选，自动拼在用户提示词前)</label>
                      <textarea
                        id={`node-${selectedNode.id}-pre-prompt`}
                        rows={2}
                        className="cms-textarea text-xs"
                        disabled={!editable}
                        data-testid="llm-node-pre-prompt-input"
                        value={String(selectedNode.params.pre_prompt ?? '')}
                        onChange={(e) => patchNodeParam(selectedNode.id, 'pre_prompt', e.target.value)}
                        placeholder="例如：请直接输出精炼的英文画面标签，不要解释："
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <label htmlFor={`node-${selectedNode.id}-prompt`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>用户提示词 (prompt)</label>
                      <textarea
                        id={`node-${selectedNode.id}-prompt`}
                        rows={3}
                        className="cms-textarea font-mono-data text-xs"
                        disabled={!editable}
                        data-testid="llm-node-prompt-input"
                        aria-describedby={`node-${selectedNode.id}-prompt-hint`}
                        value={String(selectedNode.params.prompt ?? '')}
                        onChange={(e) => patchNodeParam(selectedNode.id, 'prompt', e.target.value)}
                        placeholder="支持 {{inputs.xxx}} 或上游 {{steps.<id>.text}} 模板变量"
                      />
                      <p id={`node-${selectedNode.id}-prompt-hint`} className="mt-1 mb-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        支持 <code className="font-mono-data">{'{{inputs.xxx}}'}</code> 或上游 <code className="font-mono-data">{'{{steps.<id>.text}}'}</code> 模板变量；下游节点可通过 <code className="font-mono-data">{`{{steps.${selectedNode.id}.text}}`}</code> 引用本节点生成的文本
                      </p>
                    </div>
                    <div>
                      <label htmlFor={`node-${selectedNode.id}-temperature`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>温度 (temperature: 0–2)</label>
                      <input
                        id={`node-${selectedNode.id}-temperature`}
                        type={isTemplateExpr(selectedNode.params.temperature) ? 'text' : 'number'}
                        step="0.1"
                        min="0"
                        max="2"
                        className="cms-input font-mono-data"
                        disabled={!editable}
                        data-testid="llm-node-temperature-input"
                        value={isTemplateExpr(selectedNode.params.temperature)
                          ? selectedNode.params.temperature
                          : (typeof selectedNode.params.temperature === 'number' ? selectedNode.params.temperature : 0.7)}
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') { patchNodeParam(selectedNode.id, 'temperature', 0.7); return; }
                          if (raw.includes('{{')) { patchNodeParam(selectedNode.id, 'temperature', raw); return; }
                          const num = Number(raw);
                          if (Number.isFinite(num)) patchNodeParam(selectedNode.id, 'temperature', Math.min(2, Math.max(0, num)));
                        }}
                      />
                    </div>
                    <div>
                      <label htmlFor={`node-${selectedNode.id}-max-tokens`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>最大生成长度 (max_tokens: 1–32768)</label>
                      <input
                        id={`node-${selectedNode.id}-max-tokens`}
                        type={isTemplateExpr(selectedNode.params.max_tokens) ? 'text' : 'number'}
                        step="1"
                        min="1"
                        max="32768"
                        className="cms-input font-mono-data"
                        disabled={!editable}
                        data-testid="llm-node-max-tokens-input"
                        value={isTemplateExpr(selectedNode.params.max_tokens)
                          ? selectedNode.params.max_tokens
                          : (typeof selectedNode.params.max_tokens === 'number' ? selectedNode.params.max_tokens : 512)}
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') { patchNodeParam(selectedNode.id, 'max_tokens', 512); return; }
                          if (raw.includes('{{')) { patchNodeParam(selectedNode.id, 'max_tokens', raw); return; }
                          const num = Math.round(Number(raw));
                          if (Number.isFinite(num) && num >= 1) patchNodeParam(selectedNode.id, 'max_tokens', Math.min(32768, num));
                        }}
                      />
                    </div>
                    <div className="cms-card-inset space-y-2.5 p-3 sm:col-span-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                          <input
                            type="checkbox"
                            className="cms-checkbox"
                            disabled={!editable}
                            data-testid="llm-node-strip-reasoning-toggle"
                            checked={selectedNode.params.strip_reasoning !== false}
                            onChange={(e) => patchNodeParam(selectedNode.id, 'strip_reasoning', e.target.checked)}
                          />
                          <span>自动剥离思考过程标签 (strip_reasoning)</span>
                        </label>
                        {(() => {
                          const visionSrc = draftSpec.edges
                            .filter((e) => e.target === selectedNode.id)
                            .map((e) => draftSpec.nodes.find((n) => n.id === e.source))
                            .find((n) => n && (n.type === 'input_asset' || n.type === 'generate_image'));
                          return (
                            <span className={`cms-badge ${visionSrc ? 'cms-badge-success' : 'cms-badge-neutral'}`}>
                              <Eye size={11} aria-hidden="true" />
                              <span>{visionSrc ? `VLM 视觉输入：${visionSrc.label}` : '连线素材节点可启用 VLM 看图'}</span>
                            </span>
                          );
                        })()}
                      </div>
                      {selectedNode.params.strip_reasoning !== false && (
                        <div className="grid grid-cols-2 gap-2.5">
                          <div>
                            <label className="mb-1 block text-[11px]" style={{ color: 'var(--text-muted)' }}>开始标签 (reasoning_tag_open)</label>
                            <input
                              className="cms-input font-mono-data text-xs"
                              disabled={!editable}
                              value={String(selectedNode.params.reasoning_tag_open ?? '<think>')}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'reasoning_tag_open', e.target.value)}
                            />
                          </div>
                          <div>
                            <label className="mb-1 block text-[11px]" style={{ color: 'var(--text-muted)' }}>结束标签 (reasoning_tag_close)</label>
                            <input
                              className="cms-input font-mono-data text-xs"
                              disabled={!editable}
                              value={String(selectedNode.params.reasoning_tag_close ?? '</think>')}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'reasoning_tag_close', e.target.value)}
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  </>
                )}

                {selectedNode.type === 'prompt_transform' && (() => {
                  const ptMode = String(selectedNode.params.mode ?? 'danbooru_tipo');
                  const isPtPreset = PROMPT_MODES.some((m) => m.value === ptMode);
                  return (
                    <>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>转换模式</label>
                        <select className="cms-select" disabled={!editable} data-testid="prompt-transform-mode-select" value={ptMode} onChange={(e) => patchNodeParam(selectedNode.id, 'mode', e.target.value)}>
                          {!isPtPreset && ptMode && <option value={ptMode}>{ptMode} (模板绑定)</option>}
                          {PROMPT_MODES.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>风格提示 (style_hint)</label>
                        <input className="cms-input" disabled={!editable} value={String(selectedNode.params.style_hint ?? '')} onChange={(e) => patchNodeParam(selectedNode.id, 'style_hint', e.target.value)} placeholder="anime key visual / 35mm editorial" />
                      </div>
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>输入提示词模板 (prompt)</label>
                        <input
                          className="cms-input font-mono-data text-xs"
                          disabled={!editable}
                          value={String(selectedNode.params.prompt ?? '')}
                          onChange={(e) => patchNodeParam(selectedNode.id, 'prompt', e.target.value)}
                          placeholder="支持 {{inputs.prompt}} 或留空自动接收上游文本连线"
                        />
                      </div>
                    </>
                  );
                })()}

                {selectedNode.type === 'generate_audio' && (() => {
                  const audioMode = String(selectedNode.params.mode ?? 'speech');
                  const currentVoice = String(selectedNode.params.voice ?? selectedNode.params.voice_id ?? '');
                  const currentLang = String(selectedNode.params.language ?? 'auto');
                  const langPresets = [
                    { code: 'auto', label: 'auto（自动检测）' },
                    { code: 'en', label: 'en · English' },
                    { code: 'es', label: 'es · Español' },
                    { code: 'de', label: 'de · Deutsch' },
                    { code: 'fr', label: 'fr · Français' },
                    { code: 'pt', label: 'pt · Português' },
                    { code: 'zh', label: 'zh · 中文' },
                    { code: 'ja', label: 'ja · 日本語' },
                    { code: 'ko', label: 'ko · 한국어' },
                    { code: 'it', label: 'it · Italiano' },
                    { code: 'ru', label: 'ru · Русский' },
                  ];
                  const isLangPreset = langPresets.some((p) => p.code === currentLang);
                  const speakerMapRaw = typeof selectedNode.params.speaker_map === 'string'
                    ? selectedNode.params.speaker_map
                    : selectedNode.params.speaker_map && typeof selectedNode.params.speaker_map === 'object'
                      ? JSON.stringify(selectedNode.params.speaker_map, null, 2)
                      : '';
                  return (
                    <>
                      <div>
                        <label htmlFor={`node-${selectedNode.id}-tts-mode`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>合成模式 (mode)</label>
                        <select
                          id={`node-${selectedNode.id}-tts-mode`}
                          className="cms-select"
                          disabled={!editable}
                          data-testid="tts-node-mode-select"
                          value={audioMode}
                          onChange={(e) => patchNodeParam(selectedNode.id, 'mode', e.target.value)}
                        >
                          {!['speech', 'clone', 'design', 'script'].includes(audioMode) && audioMode && (
                            <option value={audioMode}>{audioMode} (模板绑定)</option>
                          )}
                          <option value="speech">speech · 原生 / 音色库配音</option>
                          <option value="clone">clone · 零样本声音克隆</option>
                          <option value="design">design · 自然语言音色设计</option>
                          <option value="script">script · 多角色对话脚本</option>
                        </select>
                      </div>
                      <div>
                        <label htmlFor={`node-${selectedNode.id}-tts-lang`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>目标语言 (language)</label>
                        <select
                          id={`node-${selectedNode.id}-tts-lang`}
                          className="cms-select"
                          disabled={!editable}
                          data-testid="tts-node-language-select"
                          value={currentLang}
                          onChange={(e) => patchNodeParam(selectedNode.id, 'language', e.target.value)}
                        >
                          {!isLangPreset && currentLang && (
                            <option value={currentLang}>{currentLang} (模板 / 自定义)</option>
                          )}
                          {langPresets.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
                        </select>
                      </div>
                      <div className="sm:col-span-2">
                        <label htmlFor={`node-${selectedNode.id}-tts-text`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                          {audioMode === 'script' ? '多角色脚本模板 (每行 角色: 台词)' : '合成文本模板 (text)'}
                        </label>
                        <textarea
                          id={`node-${selectedNode.id}-tts-text`}
                          rows={2}
                          className="cms-textarea font-mono-data text-xs"
                          disabled={!editable}
                          data-testid="tts-node-text-input"
                          value={String(selectedNode.params.text ?? '')}
                          onChange={(e) => patchNodeParam(selectedNode.id, 'text', e.target.value)}
                          placeholder="支持 {{inputs.text}} 或上游 {{steps.<id>.text}}"
                        />
                      </div>
                      {audioMode === 'speech' && (
                        <div className="sm:col-span-2">
                          <label htmlFor={`node-${selectedNode.id}-tts-voice`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>音色 ID (支持我的音色库 voc_* / 原生音色 / {'{{inputs.voice}}'})</label>
                          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                            <input
                              id={`node-${selectedNode.id}-tts-voice`}
                              list={voiceDatalistId}
                              className="cms-input font-mono-data text-xs"
                              disabled={!editable}
                              data-testid="tts-node-voice-input"
                              value={currentVoice}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'voice', e.target.value)}
                              placeholder="Ryan / voc_xxx / {{inputs.voice}}"
                            />
                            <select
                              aria-label="快捷填入音色"
                              className="cms-select text-xs"
                              disabled={!editable}
                              value=""
                              onChange={(e) => { if (e.target.value) patchNodeParam(selectedNode.id, 'voice', e.target.value); }}
                            >
                              <option value="">快捷从音色库选取…</option>
                              {(voiceCatalog?.custom_voices.length ?? 0) > 0 && (
                                <optgroup label="我的音色库 (voc_*)">
                                  {(voiceCatalog?.custom_voices ?? []).map((v) => (
                                    <option key={v.id} value={v.id}>{v.name} ({v.id} · {v.voice_type})</option>
                                  ))}
                                </optgroup>
                              )}
                              {(voiceCatalog?.native_voices.length ?? 0) > 0 && (
                                <optgroup label="官方原生音色">
                                  {(voiceCatalog?.native_voices ?? []).slice(0, 40).map((nv) => (
                                    <option key={`${nv.model}-${nv.id}`} value={nv.id}>{nv.name} ({nv.id} · {nv.model})</option>
                                  ))}
                                </optgroup>
                              )}
                            </select>
                          </div>
                        </div>
                      )}
                      {audioMode === 'clone' && (
                        <>
                          <div>
                            <label htmlFor={`node-${selectedNode.id}-tts-ref-asset`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>参考音频资产 ID (reference_asset_id)</label>
                            <input
                              id={`node-${selectedNode.id}-tts-ref-asset`}
                              className="cms-input font-mono-data text-xs"
                              disabled={!editable}
                              data-testid="tts-node-ref-asset-input"
                              value={String(selectedNode.params.reference_asset_id ?? '')}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'reference_asset_id', e.target.value)}
                              placeholder="{{inputs.reference_audio}} 或资产 ID"
                            />
                            {audioAssets.length > 0 && editable && (
                              <select
                                aria-label="从音频资产库选取参考音频"
                                className="cms-select mt-1.5 text-xs"
                                value=""
                                onChange={(e) => { if (e.target.value) patchNodeParam(selectedNode.id, 'reference_asset_id', e.target.value); }}
                              >
                                <option value="">选择资产库音频…</option>
                                {audioAssets.map((a) => <option key={a.id} value={a.id}>{a.title} ({a.filename})</option>)}
                              </select>
                            )}
                          </div>
                          <div>
                            <label htmlFor={`node-${selectedNode.id}-tts-ref-text`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>参考音频文本 (reference_text，可选)</label>
                            <input
                              id={`node-${selectedNode.id}-tts-ref-text`}
                              className="cms-input text-xs"
                              disabled={!editable}
                              value={String(selectedNode.params.reference_text ?? '')}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'reference_text', e.target.value)}
                              placeholder="参考音频对应的原话，可显著提升克隆保真度"
                            />
                          </div>
                        </>
                      )}
                      {audioMode === 'design' && (
                        <div className="sm:col-span-2">
                          <label htmlFor={`node-${selectedNode.id}-tts-desc`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>音色设计描述 (voice_description)</label>
                          <textarea
                            id={`node-${selectedNode.id}-tts-desc`}
                            rows={2}
                            className="cms-textarea text-xs"
                            disabled={!editable}
                            data-testid="tts-node-design-desc-input"
                            value={String(selectedNode.params.voice_description ?? '')}
                            onChange={(e) => patchNodeParam(selectedNode.id, 'voice_description', e.target.value)}
                            placeholder="例如：Warm male documentary narrator, calm pacing 或 {{inputs.voice_description}}"
                          />
                        </div>
                      )}
                      {audioMode === 'script' && (
                        <>
                          <div className="sm:col-span-2">
                            <label htmlFor={`node-${selectedNode.id}-tts-spkmap`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>角色音色映射 JSON (speaker_map)</label>
                            <textarea
                              id={`node-${selectedNode.id}-tts-spkmap`}
                              rows={2}
                              className="cms-textarea font-mono-data text-xs"
                              disabled={!editable}
                              value={speakerMapRaw}
                              onChange={(e) => patchNodeParam(selectedNode.id, 'speaker_map', e.target.value)}
                              placeholder='{"Host": "Ryan", "Guest": "voc_xxxx"} 或 {{inputs.speaker_map}}'
                            />
                          </div>
                          <div>
                            <label htmlFor={`node-${selectedNode.id}-tts-pause`} className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>句间停顿 (pause_ms)</label>
                            <input
                              id={`node-${selectedNode.id}-tts-pause`}
                              type={isTemplateExpr(selectedNode.params.pause_ms) ? 'text' : 'number'}
                              min="0"
                              max="3000"
                              step="50"
                              className="cms-input font-mono-data"
                              disabled={!editable}
                              value={String(selectedNode.params.pause_ms ?? 350)}
                              onChange={(e) => {
                                const raw = e.target.value;
                                if (raw.includes('{{')) { patchNodeParam(selectedNode.id, 'pause_ms', raw); return; }
                                patchNodeParam(selectedNode.id, 'pause_ms', raw === '' ? 0 : Number(raw) || 0);
                              }}
                            />
                          </div>
                        </>
                      )}
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>语速 (speed: 0.5–2.0)</label>
                        <input
                          type={isTemplateExpr(selectedNode.params.speed) ? 'text' : 'number'}
                          step="0.05"
                          min="0.5"
                          max="2.0"
                          className="cms-input font-mono-data"
                          disabled={!editable}
                          data-testid="tts-node-speed-input"
                          value={String(selectedNode.params.speed ?? 1.0)}
                          onChange={(e) => {
                            const raw = e.target.value;
                            if (raw.includes('{{')) { patchNodeParam(selectedNode.id, 'speed', raw); return; }
                            patchNodeParam(selectedNode.id, 'speed', raw === '' ? 1.0 : Number(raw) || 1.0);
                          }}
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>输出格式 & LoRA 强度</label>
                        <div className="flex items-center gap-2">
                          {(() => {
                            const fmtVal = String(selectedNode.params.response_format ?? 'wav');
                            return (
                              <select
                                aria-label="音频格式"
                                className="cms-select font-mono-data text-xs"
                                disabled={!editable}
                                value={fmtVal}
                                onChange={(e) => patchNodeParam(selectedNode.id, 'response_format', e.target.value)}
                              >
                                {fmtVal !== 'wav' && fmtVal !== 'mp3' && fmtVal && (
                                  <option value={fmtVal}>{fmtVal} (模板绑定)</option>
                                )}
                                <option value="wav">wav</option>
                                <option value="mp3">mp3</option>
                              </select>
                            );
                          })()}
                          <input
                            type={isTemplateExpr(selectedNode.params.lora_scale) ? 'text' : 'number'}
                            step="0.1"
                            min="0"
                            max="2"
                            aria-label="LoRA 强度"
                            title="LoRA 强度 (lora_scale: 0–2.0)"
                            className="cms-input font-mono-data w-24 shrink-0 text-xs"
                            disabled={!editable}
                            placeholder="1.0"
                            value={selectedNode.params.lora_scale != null ? String(selectedNode.params.lora_scale) : ''}
                            onChange={(e) => {
                              const raw = e.target.value;
                              if (raw === '') { patchNodeParam(selectedNode.id, 'lora_scale', undefined); return; }
                              if (raw.includes('{{')) { patchNodeParam(selectedNode.id, 'lora_scale', raw); return; }
                              patchNodeParam(selectedNode.id, 'lora_scale', Number(raw));
                            }}
                          />
                        </div>
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>情感 (emotion)</label>
                        <input className="cms-input" disabled={!editable} data-testid="tts-node-emotion-input" value={String(selectedNode.params.emotion ?? '')} onChange={(e) => patchNodeParam(selectedNode.id, 'emotion', e.target.value)} placeholder="calm / excited / warm" />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>风格指令 (instruct)</label>
                        <input className="cms-input" disabled={!editable} data-testid="tts-node-instruct-input" value={String(selectedNode.params.instruct ?? '')} onChange={(e) => patchNodeParam(selectedNode.id, 'instruct', e.target.value)} placeholder="例如：Speak warmly with steady broadcast pacing" />
                      </div>
                    </>
                  );
                })()}

                {(selectedNode.type === 'generate_image' || selectedNode.type === 'generate_video') && (() => {
                  const { width: curWidth, height: curHeight } = resolveNodeDimensions(selectedNode);
                  return (
                    <>
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>提示词模板 (prompt)</label>
                        <input
                          className="cms-input font-mono-data text-xs"
                          disabled={!editable}
                          data-testid="media-node-prompt-input"
                          value={String(selectedNode.params.prompt ?? '')}
                          onChange={(e) => patchNodeParam(selectedNode.id, 'prompt', e.target.value)}
                          placeholder="支持 {{inputs.prompt}} / {{steps.<id>.text}}，清空后自动读取上游文本连线"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>宽度 (width)</label>
                        <input
                          type={isTemplateExpr(curWidth) ? 'text' : 'number'}
                          min={64}
                          max={4096}
                          step={8}
                          className="cms-input font-mono-data"
                          disabled={!editable}
                          data-testid="media-node-width-input"
                          value={String(curWidth)}
                          onChange={(e) => patchNodeDimension(selectedNode.id, 'width', e.target.value, false)}
                          onBlur={(e) => {
                            if (e.target.value === '') patchNodeDimension(selectedNode.id, 'width', '', true);
                          }}
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>高度 (height)</label>
                        <input
                          type={isTemplateExpr(curHeight) ? 'text' : 'number'}
                          min={64}
                          max={4096}
                          step={8}
                          className="cms-input font-mono-data"
                          disabled={!editable}
                          data-testid="media-node-height-input"
                          value={String(curHeight)}
                          onChange={(e) => patchNodeDimension(selectedNode.id, 'height', e.target.value, false)}
                          onBlur={(e) => {
                            if (e.target.value === '') patchNodeDimension(selectedNode.id, 'height', '', true);
                          }}
                        />
                      </div>
                    </>
                  );
                })()}

                {readyRuntimes.length > 0 && selectedNode.type !== 'input_text' && selectedNode.type !== 'output' && (
                  <div className="sm:col-span-2">
                    <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>指定运行时（可选）</label>
                    <select className="cms-select" disabled={!editable} value={selectedNode.runtime_id ?? ''} onChange={(e) => patchNode(selectedNode.id, { runtime_id: e.target.value || null })}>
                      <option value="">自动路由至就绪实例</option>
                      {readyRuntimes.map((rt) => <option key={rt.id} value={rt.id}>{rt.label || rt.id} ({rt.gpu_type})</option>)}
                    </select>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Run Form + Live Progress */}
        <div className="space-y-4">
          <div className="cms-card space-y-3.5 p-4">
            <h3 className="m-0 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>运行参数</h3>
            {draftSpec.inputs.length === 0 ? (
              <p className="m-0 text-xs" style={{ color: 'var(--text-muted)' }}>该工作流无需手动输入参数。</p>
            ) : (
              <div className="space-y-3">
                {draftSpec.inputs.map((f) => {
                  const val = inputValues[f.key];
                  if (f.type.startsWith('asset_')) {
                    const kind = f.type.replace('asset_', '');
                    return (
                      <div key={f.key}>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{f.label}{f.required && ' *'}</label>
                        <select className="cms-select" value={String(val ?? '')} onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: e.target.value }))}>
                          <option value="">选择资产库中的{kind}…</option>
                          {assets.filter((a) => a.kind === kind).map((a) => <option key={a.id} value={a.id}>{a.title} ({a.filename})</option>)}
                        </select>
                      </div>
                    );
                  }
                  if (f.type === 'select') {
                    return (
                      <div key={f.key}>
                        <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{f.label}</label>
                        <select className="cms-select" value={String(val ?? '')} onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: e.target.value }))}>
                          {f.options.map((opt) => <option key={opt} value={opt}>{opt}</option>)}
                        </select>
                      </div>
                    );
                  }
                  if (f.type === 'boolean') {
                    return (
                      <label key={f.key} className="flex cursor-pointer items-center gap-2 text-xs font-medium" style={{ color: 'var(--text-primary)' }}>
                        <input type="checkbox" className="cms-checkbox" checked={Boolean(val)} onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: e.target.checked }))} />
                        <span>{f.label}</span>
                      </label>
                    );
                  }
                  if (isSeedInputField(f)) {
                    const autoRand = seedAutoRandom[f.key] ?? true;
                    return (
                      <div key={f.key}>
                        <div className="mb-1 flex items-center justify-between gap-2">
                          <label htmlFor={`wf-input-${f.key}`} className="block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                            {f.label}{f.required && ' *'}
                          </label>
                          <label className="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                            <input
                              type="checkbox"
                              className="cms-checkbox"
                              data-testid={`workflow-seed-autorandom-${f.key}`}
                              checked={autoRand}
                              onChange={(e) => setSeedAutoRandom((p) => ({ ...p, [f.key]: e.target.checked }))}
                            />
                            <span>每次运行自动随机</span>
                          </label>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            id={`wf-input-${f.key}`}
                            type="number"
                            className="cms-input font-mono-data flex-1"
                            data-testid={`workflow-seed-input-${f.key}`}
                            value={val === '' || val === null || val === undefined ? '' : String(val)}
                            onChange={(e) => {
                              const raw = e.target.value;
                              if (raw === '') {
                                setInputValues((p) => ({ ...p, [f.key]: '' }));
                                setSeedAutoRandom((p) => ({ ...p, [f.key]: true }));
                                return;
                              }
                              const num = Math.trunc(Number(raw));
                              if (Number.isFinite(num)) {
                                setInputValues((p) => ({ ...p, [f.key]: num }));
                                setSeedAutoRandom((p) => ({ ...p, [f.key]: num < 0 }));
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                            data-testid={`workflow-seed-reroll-${f.key}`}
                            title="立即重新生成随机种子"
                            aria-label={`重新随机 ${f.label}`}
                            onClick={() => setInputValues((p) => ({ ...p, [f.key]: generateRandomSeed(p[f.key]) }))}
                          >
                            <Dices size={14} strokeWidth={1.8} aria-hidden="true" /><span>重随</span>
                          </button>
                        </div>
                      </div>
                    );
                  }
                  if (f.type === 'text' && (f.key === 'voice' || f.key === 'voice_id')) {
                    return (
                      <div key={f.key} className="space-y-1.5">
                        <label htmlFor={`wf-input-${f.key}`} className="block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{f.label}{f.required && ' *'}</label>
                        <input
                          id={`wf-input-${f.key}`}
                          list={voiceDatalistId}
                          className="cms-input font-mono-data text-xs"
                          placeholder={f.placeholder ?? 'Ryan / voc_xxx'}
                          value={String(val ?? '')}
                          onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: e.target.value }))}
                        />
                        {((voiceCatalog?.custom_voices.length ?? 0) > 0 || (voiceCatalog?.native_voices.length ?? 0) > 0) && (
                          <select
                            aria-label={`从音色库选择 ${f.label}`}
                            className="cms-select text-xs"
                            value=""
                            onChange={(e) => { if (e.target.value) setInputValues((p) => ({ ...p, [f.key]: e.target.value })); }}
                          >
                            <option value="">快捷从音色库选取音色…</option>
                            {(voiceCatalog?.custom_voices.length ?? 0) > 0 && (
                              <optgroup label="我的音色库 (voc_*)">
                                {(voiceCatalog?.custom_voices ?? []).map((v) => (
                                  <option key={v.id} value={v.id}>{v.name} ({v.id} · {v.voice_type})</option>
                                ))}
                              </optgroup>
                            )}
                            {(voiceCatalog?.native_voices.length ?? 0) > 0 && (
                              <optgroup label="官方原生音色">
                                {(voiceCatalog?.native_voices ?? []).slice(0, 40).map((nv) => (
                                  <option key={`${nv.model}-${nv.id}`} value={nv.id}>{nv.name} ({nv.id} · {nv.model})</option>
                                ))}
                              </optgroup>
                            )}
                          </select>
                        )}
                      </div>
                    );
                  }
                  return (
                    <div key={f.key}>
                      <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{f.label}{f.required && ' *'}</label>
                      {f.type === 'number' ? (
                        <input type="number" className="cms-input font-mono-data" value={String(val ?? '')} onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: Number(e.target.value) }))} />
                      ) : (
                        <textarea rows={3} className="cms-textarea" placeholder={f.placeholder ?? ''} value={String(val ?? '')} onChange={(e) => setInputValues((p) => ({ ...p, [f.key]: e.target.value }))} />
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            <label className="flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
              <input type="checkbox" className="cms-checkbox" checked={saveOutputs} onChange={(e) => setSaveOutputs(e.target.checked)} />
              <span>自动保存产物到资产库</span>
            </label>

            <div className="flex items-center gap-2 pt-1">
              <button type="button" className="cms-btn cms-btn-primary flex-1" data-testid="workflow-run-btn" disabled={running || isInFlight} onClick={() => void handleRun()}>
                {running || isInFlight ? <Loader2 size={15} className="animate-spin" aria-hidden="true" /> : <Play size={15} strokeWidth={2} aria-hidden="true" />}
                <span>{isInFlight ? '执行中…' : '运行工作流'}</span>
              </button>
              {isInFlight && (
                <button type="button" className="cms-btn cms-btn-danger-outline" onClick={() => void handleCancelRun()}>
                  <Square size={14} strokeWidth={2} aria-hidden="true" /><span>停止</span>
                </button>
              )}
            </div>
          </div>

          {activeRun && (() => {
            const runPct = Math.min(100, Math.max(0, Math.round(activeRun.progress > 0 && activeRun.progress <= 1 ? activeRun.progress * 100 : activeRun.progress)));
            return (
            <div className="cms-card space-y-3 p-4" data-testid="workflow-run-progress">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>执行进度</span>
                <span className={`cms-badge ${activeRun.status === 'succeeded' ? 'cms-badge-success' : activeRun.status === 'failed' ? 'cms-badge-danger' : activeRun.status === 'canceled' ? 'cms-badge-neutral' : 'cms-badge-info'}`}>
                  {activeRun.status === 'succeeded' && <CheckCircle2 size={12} aria-hidden="true" />}
                  {activeRun.status} · {runPct}%
                </span>
              </div>
              <progress className={`cms-progress ${activeRun.status === 'succeeded' ? 'cms-progress-success' : activeRun.status === 'failed' ? 'cms-progress-danger' : ''}`} max={100} value={runPct} />
              {activeRun.error_message && <p className="m-0 text-xs" style={{ color: 'var(--danger-text)' }}>{activeRun.error_message}</p>}
              <ul className="m-0 list-none space-y-1.5 p-0 text-xs">
                {activeRun.steps.map((s) => {
                  const hitRt = s.runtime_id ? runtimes.find((r) => r.id === s.runtime_id) : null;
                  return (
                    <li key={s.node_id} className="flex items-center justify-between gap-2 rounded-md px-2.5 py-1.5" style={{ backgroundColor: 'var(--bg-subtle)' }}>
                      <span className="min-w-0 truncate font-medium" style={{ color: 'var(--text-primary)' }}>{s.label}</span>
                      <div className="flex shrink-0 items-center gap-1.5">
                        {s.runtime_id && (
                          <span className="cms-badge cms-badge-neutral font-mono-data text-[10px]" title={`Late-Binding 命中实例 ${s.runtime_id}`}>
                            {hitRt ? `${hitRt.gpu_type} ` : ''}#{s.runtime_id.slice(-6)}
                          </span>
                        )}
                        <span className="font-mono-data" style={{ color: s.status === 'failed' ? 'var(--danger-text)' : 'var(--text-secondary)' }}>{s.status}</span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
            );
          })()}
        </div>
      </div>

      <WorkflowCompareStage
        activeRun={activeRun} recentRuns={recentRuns} selectedRunId={selectedRunId}
        onSelectRun={(rid) => { setSelectedRunId(rid); const f = recentRuns.find((r) => r.id === rid); if (f) setActiveRun(f); }}
        libraryAssets={assets} isViewer={isViewer}
        onAssetPinned={() => onAssetsMutated?.()} onAssetDeleted={() => onAssetsMutated?.()} onAssetUploaded={() => onAssetsMutated?.()}
      />

      <ModalSheet
        open={metaOpen} title="修改工作流信息" size="narrow" dirty busy={saving} onClose={() => setMetaOpen(false)}
        footer={<>
          <button type="button" className="cms-btn cms-btn-secondary" onClick={() => setMetaOpen(false)} disabled={saving}>取消</button>
          <button type="button" className="cms-btn cms-btn-primary" onClick={() => void handleSaveMeta()} disabled={saving || !metaName.trim()}>{saving ? '保存中…' : '保存'}</button>
        </>}
      >
        <div className="space-y-3">
          <div><label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>名称</label><input className="cms-input" value={metaName} onChange={(e) => setMetaName(e.target.value)} /></div>
          <div>
            <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>分类</label>
            <select className="cms-select" value={metaCategory} onChange={(e) => setMetaCategory(e.target.value as WorkflowCategory)}>
              {WORKFLOW_CATEGORIES.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </div>
          <div><label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>描述</label><textarea className="cms-textarea" value={metaDesc} onChange={(e) => setMetaDesc(e.target.value)} /></div>
        </div>
      </ModalSheet>

      <ConfirmDialog open={deleteOpen} title="删除工作流" confirmLabel="确认删除" variant="danger" busy={deleting} onConfirm={() => void handleDeleteWorkflow()} onClose={() => setDeleteOpen(false)}>
        确定要永久删除工作流 <strong>{workflow.name}</strong> 吗？
      </ConfirmDialog>

      <ConfirmDialog
        open={leaveConfirmOpen}
        title="存在未保存的工作流修改"
        confirmLabel="放弃修改并返回"
        variant="danger"
        onConfirm={() => { setLeaveConfirmOpen(false); onBack(); }}
        onClose={() => setLeaveConfirmOpen(false)}
      >
        当前工作流画布有尚未保存的改动，返回工作流库将丢失这些修改。确认直接离开吗？
      </ConfirmDialog>

      <ModalSheet
        open={pushComfyOpen}
        title="一键转入 ComfyUI 实例"
        subtitle="自动将 ComfyUI API 转换为可视化节点工作流并写入目标实例"
        size="narrow"
        busy={pushingComfy}
        testId="push-comfy-modal"
        onClose={() => setPushComfyOpen(false)}
        footer={
          <>
            <button
              type="button"
              className="cms-btn cms-btn-secondary"
              onClick={() => setPushComfyOpen(false)}
              disabled={pushingComfy}
            >
              关闭
            </button>
            {pushResult && onOpenModelsDialog && (
              <button
                type="button"
                className="cms-btn cms-btn-secondary"
                data-testid="push-comfy-check-models-btn"
                onClick={() => {
                  setPushComfyOpen(false);
                  handleCheckMissingModels(pushRuntimeId, pushNodeId);
                }}
              >
                <HardDrive size={14} strokeWidth={1.8} aria-hidden="true" />
                <span>检测缺模并补齐</span>
              </button>
            )}
            {(() => {
              const safePushUrl = safeHttpOrRelativeUrl(pushResult?.comfy_url);
              return safePushUrl ? (
                <a
                  href={safePushUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="cms-btn cms-btn-primary"
                  data-testid="push-comfy-open-link"
                >
                  <ExternalLink size={14} strokeWidth={1.8} aria-hidden="true" />
                  <span>打开 ComfyUI 实例</span>
                </a>
              ) : null;
            })()}
            <button
              type="button"
              className={pushResult ? 'cms-btn cms-btn-secondary' : 'cms-btn cms-btn-primary'}
              data-testid="push-comfy-submit-btn"
              disabled={pushingComfy || !pushRuntimeId || readyComfyRuntimes.length === 0}
              onClick={() => void handlePushToComfy()}
            >
              {pushingComfy ? (
                <Loader2 size={14} className="animate-spin" aria-hidden="true" />
              ) : (
                <Send size={14} strokeWidth={1.8} aria-hidden="true" />
              )}
              <span>{pushingComfy ? '转入中…' : pushResult ? '再次转入' : '确认转入'}</span>
            </button>
          </>
        }
      >
        <div className="space-y-3.5">
          {readyComfyRuntimes.length === 0 && (
            <div
              role="alert"
              className="space-y-2 rounded-lg border px-3.5 py-2.5 text-xs"
              style={{
                backgroundColor: 'var(--warning-bg)',
                color: 'var(--warning-text)',
                borderColor: 'var(--warning-border)',
              }}
            >
              <div className="flex items-center gap-2 font-medium">
                <AlertTriangle size={14} strokeWidth={1.8} className="shrink-0" aria-hidden="true" />
                <span>当前没有正在运行的 ComfyUI 就绪实例</span>
              </div>
              {canLaunch && launchPlan?.recommended_launches[0] && (
                <button
                  type="button"
                  className="cms-btn cms-btn-primary cms-btn-sm"
                  onClick={() => {
                    const rec = launchPlan.recommended_launches[0];
                    setPushComfyOpen(false);
                    onOpenLauncherPreset({
                      gpuType: rec.gpu_type,
                      models: rec.models,
                      instanceMode: rec.instance_mode,
                      label: rec.label,
                    });
                  }}
                >
                  <Cpu size={13} strokeWidth={1.75} aria-hidden="true" />
                  <span>启动推荐 {launchPlan.recommended_launches[0].gpu_type}</span>
                </button>
              )}
            </div>
          )}

          <div>
            <label
              htmlFor={pushRuntimeFieldId}
              className="mb-1 block text-xs font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              目标 ComfyUI 实例
            </label>
            <select
              id={pushRuntimeFieldId}
              className="cms-select"
              data-testid="push-comfy-runtime-select"
              disabled={pushingComfy || readyComfyRuntimes.length === 0}
              value={pushRuntimeId}
              onChange={(e) => setPushRuntimeId(e.target.value)}
            >
              {readyComfyRuntimes.length === 0 ? (
                <option value="">暂无就绪 ComfyUI 实例</option>
              ) : (
                readyComfyRuntimes.map((rt) => (
                  <option key={rt.id} value={rt.id}>
                    {rt.label || rt.id} ({rt.gpu_type})
                  </option>
                ))
              )}
            </select>
          </div>

          {comfyApiNodes.length > 1 && (
            <div>
              <label
                htmlFor={pushNodeFieldId}
                className="mb-1 block text-xs font-medium"
                style={{ color: 'var(--text-secondary)' }}
              >
                源 ComfyUI API 节点
              </label>
              <select
                id={pushNodeFieldId}
                className="cms-select"
                disabled={pushingComfy}
                value={pushNodeId}
                onChange={(e) => setPushNodeId(e.target.value)}
              >
                {comfyApiNodes.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.label} ({n.id})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label
              htmlFor={pushFilenameFieldId}
              className="mb-1 block text-xs font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              保存至实例的工作流文件名
            </label>
            <input
              id={pushFilenameFieldId}
              type="text"
              autoFocus
              className="cms-input font-mono-data text-xs"
              data-testid="push-comfy-filename-input"
              disabled={pushingComfy}
              value={pushFilename}
              onChange={(e) => setPushFilename(e.target.value)}
              placeholder="workflow.json"
            />
            <p className="mt-1 mb-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>
              将写入目标实例的 <code className="font-mono-data">user/default/workflows/</code>，在 ComfyUI 左侧 Workflows 面板即可直接打开。
            </p>
          </div>

          <div className="space-y-2 pt-0.5">
            <label className="flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-primary)' }}>
              <input
                type="checkbox"
                className="cms-checkbox"
                data-testid="push-comfy-apply-inputs-checkbox"
                disabled={pushingComfy}
                checked={pushApplyInputs}
                onChange={(e) => setPushApplyInputs(e.target.checked)}
              />
              <span>同步当前右侧运行参数（提示词、尺寸、种子等）</span>
            </label>
            <label className="flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-primary)' }}>
              <input
                type="checkbox"
                className="cms-checkbox"
                data-testid="push-comfy-overwrite-checkbox"
                disabled={pushingComfy}
                checked={pushOverwrite}
                onChange={(e) => setPushOverwrite(e.target.checked)}
              />
              <span>覆盖实例中同名工作流</span>
            </label>
          </div>

          {pushError && (
            <div
              role="alert"
              className="rounded-lg border px-3 py-2 text-xs"
              style={{
                backgroundColor: 'var(--danger-bg)',
                color: 'var(--danger-text)',
                borderColor: 'var(--danger-border)',
              }}
            >
              {pushError}
            </div>
          )}

          {pushResult && (
            <div
              role="status"
              data-testid="push-comfy-success"
              className="space-y-1.5 rounded-lg border px-3.5 py-2.5 text-xs"
              style={{
                backgroundColor: 'var(--accent-soft-bg)',
                color: 'var(--accent-soft-text)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="flex items-center gap-1.5 font-semibold">
                <CheckCircle2 size={14} aria-hidden="true" />
                <span>已转入 ComfyUI 实例：{pushResult.runtime_label}</span>
              </div>
              <div className="font-mono-data text-[11px]">
                {pushResult.workflow_path} · {pushResult.node_count} 节点 · {pushResult.link_count} 连线
              </div>
              {pushResult.missing_nodes.length > 0 && (
                <div className="text-[11px]" style={{ color: 'var(--warning-text)' }}>
                  目标实例未检测到节点类型（已保留占位）：{pushResult.missing_nodes.join(', ')}
                </div>
              )}
              {pushResult.warnings.length > 0 && (
                <div className="space-y-0.5 text-[11px]" style={{ color: 'var(--warning-text)' }}>
                  {pushResult.warnings.map((w, idx) => (
                    <div key={idx}>{w}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </ModalSheet>
      <datalist id={voiceDatalistId}>
        {(voiceCatalog?.custom_voices ?? []).map((v) => (
          <option key={v.id} value={v.id}>{v.name} ({v.voice_type})</option>
        ))}
        {(voiceCatalog?.native_voices ?? []).map((nv) => (
          <option key={`${nv.model}-${nv.id}`} value={nv.id}>{nv.name} ({nv.model})</option>
        ))}
      </datalist>
    </div>
  );
}
