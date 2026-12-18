import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background, BackgroundVariant, Controls, Handle, MarkerType, MiniMap, Position,
  ReactFlow, ReactFlowProvider, addEdge, useEdgesState, useNodesState, useReactFlow,
  type Connection, type Edge, type Node, type NodeProps, type NodeTypes,
} from '@xyflow/react';
import {
  AlertCircle, CheckCircle2, Clapperboard, Code2, Columns2, FileImage, Film,
  Image as ImageIcon, Loader2, Maximize2, MessageSquare, SlidersHorizontal, Sparkles, Trash2, Type, Volume2, Wand2,
} from 'lucide-react';
import type { WorkflowEdgeDTO, WorkflowNodeDTO, WorkflowNodeType, WorkflowStepRunDTO, WorkflowStepStatus } from '../../types/api';

export interface WorkflowNodeCanvasProps {
  workflowId: string;
  specNodes: WorkflowNodeDTO[];
  specEdges: WorkflowEdgeDTO[];
  stepsByNodeId: Record<string, WorkflowStepRunDTO>;
  selectedNodeId: string | null;
  editable: boolean;
  onSelectNode: (nodeId: string) => void;
  onNodesPositionChange?: (positions: Record<string, { x: number; y: number }>) => void;
  onEdgesChangeSpec?: (edges: WorkflowEdgeDTO[]) => void;
  onDeleteNodes?: (nodeIds: string[]) => void;
}

interface WorkflowCanvasNodeData extends Record<string, unknown> {
  nodeSpec: WorkflowNodeDTO; stepRun: WorkflowStepRunDTO | null; editable: boolean; onInspect: (nodeId: string) => void;
}
type WorkflowFlowNode = Node<WorkflowCanvasNodeData, 'workflowStep'>;

const NODE_TYPE_META: Record<WorkflowNodeType, { label: string; Icon: typeof Sparkles; hasInput: boolean; hasOutput: boolean }> = {
  input_text: { label: '文本输入', Icon: Type, hasInput: false, hasOutput: true },
  input_asset: { label: '素材输入', Icon: FileImage, hasInput: false, hasOutput: true },
  prompt_transform: { label: '提示词转换', Icon: Wand2, hasInput: true, hasOutput: true },
  generate_text: { label: 'LLM 文本生成', Icon: MessageSquare, hasInput: true, hasOutput: true },
  generate_image: { label: '图像生成', Icon: ImageIcon, hasInput: true, hasOutput: true },
  generate_video: { label: '视频生成', Icon: Film, hasInput: true, hasOutput: true },
  generate_audio: { label: '语音合成', Icon: Volume2, hasInput: true, hasOutput: true },
  custom_comfy_api: { label: 'ComfyUI API', Icon: Code2, hasInput: true, hasOutput: true },
  av_mux: { label: '音画合成', Icon: Clapperboard, hasInput: true, hasOutput: true },
  compare: { label: '对比舞台', Icon: Columns2, hasInput: true, hasOutput: true },
  output: { label: '最终输出', Icon: Sparkles, hasInput: true, hasOutput: false },
};
const STEP_STATUS_META: Record<WorkflowStepStatus, { label: string; badgeClass: string; spinning?: boolean }> = {
  pending: { label: '等待中', badgeClass: 'cms-badge-neutral' },
  running: { label: '运行中', badgeClass: 'cms-badge-info', spinning: true },
  succeeded: { label: '已完成', badgeClass: 'cms-badge-success' },
  failed: { label: '失败', badgeClass: 'cms-badge-danger' },
  canceled: { label: '已取消', badgeClass: 'cms-badge-warning' },
  skipped: { label: '已跳过', badgeClass: 'cms-badge-neutral' },
};

function StepCardBody({ nodeSpec, stepRun, onInspect, compact = false }: {
  nodeSpec: WorkflowNodeDTO; stepRun: WorkflowStepRunDTO | null; onInspect: (id: string) => void; compact?: boolean;
}) {
  const { label: typeLabel, Icon: TypeIcon } = NODE_TYPE_META[nodeSpec.type] ?? NODE_TYPE_META.custom_comfy_api;
  const st = stepRun ? STEP_STATUS_META[stepRun.status] : null;
  const hasImg = Boolean(stepRun?.asset_url && stepRun.asset_kind === 'image');
  return (
    <>
      <div className="flex items-start justify-between gap-2">
        <span className="cms-badge cms-badge-neutral"><TypeIcon size={12} strokeWidth={1.75} aria-hidden="true" /><span>{typeLabel}</span></span>
        {st && (
          <span className={`cms-badge ${st.badgeClass} tabular-nums`}>
            {st.spinning ? <Loader2 size={11} strokeWidth={2} className="animate-spin" aria-hidden="true" />
              : stepRun?.status === 'succeeded' ? <CheckCircle2 size={11} strokeWidth={2} aria-hidden="true" />
                : stepRun?.status === 'failed' ? <AlertCircle size={11} strokeWidth={2} aria-hidden="true" /> : null}
            <span>{st.label}{stepRun?.status === 'running' && typeof stepRun.progress === 'number' ? ` ${Math.round(stepRun.progress)}%` : ''}</span>
          </span>
        )}
      </div>
      <div className="mt-2 truncate text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{nodeSpec.label}</div>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
        <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>#{nodeSpec.id}</span>
        {nodeSpec.model_id && <span className="cms-badge cms-badge-info font-mono-data max-w-[160px] truncate">{nodeSpec.model_id}</span>}
      </div>
      {hasImg && stepRun?.asset_url && (
        <div className="mt-2 overflow-hidden rounded-md border" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}>
          <img src={stepRun.asset_url} alt={`${nodeSpec.label} 输出缩略图`} loading="lazy" className="h-24 w-full object-cover" />
        </div>
      )}
      {!hasImg && stepRun?.asset_url && (
        <div className="mt-2 flex items-center gap-1.5 rounded-md px-2 py-1 text-[11px]" style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)', border: '1px solid var(--border-subtle)' }}>
          {stepRun.asset_kind === 'video' ? <Film size={12} strokeWidth={1.75} aria-hidden="true" /> : <Volume2 size={12} strokeWidth={1.75} aria-hidden="true" />}
          <span>已生成 {stepRun.asset_kind === 'video' ? '视频' : '音频'} 产物</span>
        </div>
      )}
      {nodeSpec.type === 'generate_text' && stepRun?.status === 'succeeded' && !stepRun.asset_url && (
        <div className="mt-2 flex items-center gap-1.5 rounded-md px-2 py-1 text-[11px]" style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)', border: '1px solid var(--border-subtle)' }}>
          <MessageSquare size={12} strokeWidth={1.75} aria-hidden="true" />
          <span>已生成文本输出</span>
        </div>
      )}
      {stepRun?.status === 'failed' && stepRun.error_message && <p className="mt-2 mb-0 line-clamp-2 rounded px-2 py-1 text-[11px]" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)' }}>{stepRun.error_message}</p>}
      <div className="mt-2.5 flex items-center justify-end">
        <button type="button" className={`${compact ? '' : 'nodrag nopan nowheel '}cms-btn cms-btn-ghost cms-btn-sm`} onClick={(e) => { e.stopPropagation(); onInspect(nodeSpec.id); }}>
          <SlidersHorizontal size={12} strokeWidth={1.75} aria-hidden="true" /><span>检查参数</span>
        </button>
      </div>
    </>
  );
}

function WorkflowStepNode({ data, selected }: NodeProps<WorkflowFlowNode>) {
  const m = NODE_TYPE_META[data.nodeSpec.type] ?? NODE_TYPE_META.custom_comfy_api;
  return (
    <div className="cms-card relative w-[244px] p-3 text-left transition-colors" style={{ borderColor: selected ? 'var(--accent)' : 'var(--border-subtle)', boxShadow: selected ? '0 0 0 2px var(--accent)' : 'var(--shadow-card)' }}>
      {m.hasInput && <Handle type="target" position={Position.Left} aria-label={`${data.nodeSpec.label} 输入端口`} />}
      <StepCardBody nodeSpec={data.nodeSpec} stepRun={data.stepRun} onInspect={data.onInspect} />
      {m.hasOutput && <Handle type="source" position={Position.Right} aria-label={`${data.nodeSpec.label} 输出端口`} />}
    </div>
  );
}
const NODE_TYPES: NodeTypes = { workflowStep: WorkflowStepNode };

const toFlowNodes = (specNodes: WorkflowNodeDTO[], steps: Record<string, WorkflowStepRunDTO>, selectedId: string | null, editable: boolean, onSelect: (id: string) => void): WorkflowFlowNode[] =>
  specNodes.map((n, i) => ({
    id: n.id, type: 'workflowStep', selected: n.id === selectedId,
    position: { x: typeof n.position?.x === 'number' ? n.position.x : i * 300, y: typeof n.position?.y === 'number' ? n.position.y : 80 },
    data: { nodeSpec: n, stepRun: steps[n.id] ?? null, editable, onInspect: onSelect },
  }));

function inferTargetHandle(src: WorkflowNodeDTO | undefined, dst: WorkflowNodeDTO | undefined, existing: WorkflowEdgeDTO[]): string {
  if (dst?.type === 'compare') return new Set(existing.filter((e) => e.target === dst.id).map((e) => e.target_handle)).has('asset_a') ? 'asset_b' : 'asset_a';
  if (src?.type === 'input_text' || src?.type === 'prompt_transform' || src?.type === 'generate_text') return dst?.type === 'generate_audio' ? 'text' : 'prompt';
  if (src?.type === 'generate_image') return 'image';
  if (src?.type === 'generate_video') return 'video';
  if (src?.type === 'generate_audio') return 'audio';
  return 'input';
}

const toFlowEdges = (specEdges: WorkflowEdgeDTO[], steps: Record<string, WorkflowStepRunDTO>, selEdgeId: string | null, editable: boolean): Edge[] =>
  specEdges.map((edge) => {
    const isRunning = steps[edge.source]?.status === 'running' || steps[edge.target]?.status === 'running', isSel = edge.id === selEdgeId;
    const label = edge.target_handle && !['in', 'input', 'default'].includes(edge.target_handle) ? edge.target_handle : undefined;
    return {
      id: edge.id, source: edge.source, target: edge.target, selected: isSel, animated: isRunning, label,
      labelStyle: label ? { fill: 'var(--text-secondary)', fontSize: 10, fontFamily: 'var(--font-mono)' } : undefined,
      labelBgStyle: label ? { fill: 'var(--bg-surface)', fillOpacity: 0.9, stroke: 'var(--border-subtle)' } : undefined,
      labelBgPadding: label ? ([4, 2] as [number, number]) : undefined, labelBgBorderRadius: label ? 4 : undefined,
      markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16, color: isSel && editable ? 'var(--danger-text)' : undefined },
      style: { strokeWidth: isSel ? 2.5 : isRunning ? 2.2 : 1.75, stroke: isSel && editable ? 'var(--danger-text)' : undefined },
    };
  });

function WorkflowNodeCanvasInner({
  workflowId, specNodes, specEdges, stepsByNodeId, selectedNodeId, editable,
  onSelectNode, onNodesPositionChange, onEdgesChangeSpec, onDeleteNodes,
}: WorkflowNodeCanvasProps) {
  const { fitView } = useReactFlow();
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const draggingIdsRef = useRef<Set<string>>(new Set());
  const initialNodes = useMemo(() => toFlowNodes(specNodes, stepsByNodeId, selectedNodeId, editable, onSelectNode), [specNodes, stepsByNodeId, selectedNodeId, editable, onSelectNode]);
  const initialEdges = useMemo(() => toFlowEdges(specEdges, stepsByNodeId, selectedEdgeId, editable), [specEdges, stepsByNodeId, selectedEdgeId, editable]);
  const [nodes, setNodes, onNodesChange] = useNodesState<WorkflowFlowNode>(initialNodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initialEdges);

  useEffect(() => {
    setNodes((prev) => {
      if (draggingIdsRef.current.size === 0) return initialNodes;
      const prevById = new Map(prev.map((n) => [n.id, n]));
      return initialNodes.map((next) => {
        const existing = prevById.get(next.id);
        if (existing && draggingIdsRef.current.has(next.id)) {
          return { ...next, position: existing.position, dragging: existing.dragging };
        }
        return next;
      });
    });
  }, [initialNodes, setNodes]);
  useEffect(() => { setEdges(initialEdges); }, [initialEdges, setEdges]);
  useEffect(() => { if (selectedEdgeId && !specEdges.some((e) => e.id === selectedEdgeId)) setSelectedEdgeId(null); }, [specEdges, selectedEdgeId]);
  useEffect(() => { draggingIdsRef.current.clear(); setSelectedEdgeId(null); const t = window.setTimeout(() => void fitView({ padding: 0.22, duration: 200 }), 40); return () => window.clearTimeout(t); }, [workflowId, fitView]);

  const handleConnect = useCallback((c: Connection) => {
    if (!editable || !c.source || !c.target || c.source === c.target) return;
    const th = c.targetHandle ?? inferTargetHandle(specNodes.find((n) => n.id === c.source), specNodes.find((n) => n.id === c.target), specEdges);
    if (specEdges.some((e) => e.source === c.source && e.target === c.target && e.target_handle === th)) return;
    const edgeId = `e-${c.source}-${c.target}-${Date.now().toString(36)}`;
    setEdges((eds) => addEdge({ ...c, id: edgeId, markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16 } }, eds));
    onEdgesChangeSpec?.([...specEdges, { id: edgeId, source: c.source, source_handle: c.sourceHandle ?? 'output', target: c.target, target_handle: th }]);
  }, [editable, onEdgesChangeSpec, setEdges, specEdges, specNodes]);

  const handleEdgesDelete = useCallback((deleted: Edge[]) => {
    if (!editable || !onEdgesChangeSpec || deleted.length === 0) return;
    const ids = new Set(deleted.map((e) => e.id));
    setSelectedEdgeId((p) => (p && ids.has(p) ? null : p));
    onEdgesChangeSpec(specEdges.filter((e) => !ids.has(e.id)));
  }, [editable, onEdgesChangeSpec, specEdges]);

  const handleNodesDelete = useCallback((deleted: WorkflowFlowNode[]) => {
    if (!editable || !onDeleteNodes || deleted.length === 0) return;
    if (specNodes.length <= deleted.length) {
      setNodes(initialNodes);
      return;
    }
    onDeleteNodes(deleted.map((n) => n.id));
  }, [editable, initialNodes, onDeleteNodes, setNodes, specNodes.length]);

  const handleNodeDragStart = useCallback((_e: unknown, dragged: WorkflowFlowNode) => {
    draggingIdsRef.current.add(dragged.id);
  }, []);

  const handleNodeDragStop = useCallback((_e: unknown, dragged: WorkflowFlowNode) => {
    draggingIdsRef.current.delete(dragged.id);
    if (!editable || !onNodesPositionChange) return;
    const pos: Record<string, { x: number; y: number }> = {};
    for (const n of nodes) pos[n.id] = n.id === dragged.id ? dragged.position : n.position;
    onNodesPositionChange(pos);
  }, [editable, nodes, onNodesPositionChange]);

  return (
    <div className="relative w-full">
      <div className="hidden lg:block">
        <div className="cms-flow-canvas" style={{ height: 480, width: '100%' }}>
          <ReactFlow nodes={nodes} edges={edges} nodeTypes={NODE_TYPES} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
            onConnect={handleConnect} onEdgesDelete={handleEdgesDelete} onNodesDelete={handleNodesDelete}
            onNodeClick={(_e, n) => { setSelectedEdgeId(null); onSelectNode(n.id); }}
            onEdgeClick={(_e, edge) => setSelectedEdgeId(edge.id)} onPaneClick={() => setSelectedEdgeId(null)} onNodeDragStart={handleNodeDragStart} onNodeDragStop={handleNodeDragStop}
            deleteKeyCode={editable ? ['Backspace', 'Delete'] : null} nodesDraggable={editable} nodesConnectable={editable} elementsSelectable
            fitView fitViewOptions={{ padding: 0.22 }} minZoom={0.35} maxZoom={1.75} proOptions={{ hideAttribution: true }}>
            <Background variant={BackgroundVariant.Dots} gap={18} size={1.2} />
            <Controls showInteractive={editable} />
            <MiniMap pannable zoomable nodeStrokeWidth={2} style={{ width: 140, height: 96 }} />
          </ReactFlow>
        </div>
        <div className="pointer-events-none absolute top-3 right-3 z-10 flex items-center gap-2">
          {editable && selectedEdgeId && (
            <button type="button" className="pointer-events-auto cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => { onEdgesChangeSpec?.(specEdges.filter((e) => e.id !== selectedEdgeId)); setSelectedEdgeId(null); }}>
              <Trash2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>删除选中连线</span>
            </button>
          )}
          <button type="button" className="pointer-events-auto cms-btn cms-btn-secondary cms-btn-sm" onClick={() => void fitView({ padding: 0.22, duration: 220 })}>
            <Maximize2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>适配画布</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:hidden">
        {specNodes.map((n) => (
          <div key={n.id} role="button" tabIndex={0} className="cms-card cursor-pointer p-3 text-left transition-colors"
            style={{ borderColor: n.id === selectedNodeId ? 'var(--accent)' : 'var(--border-subtle)', boxShadow: n.id === selectedNodeId ? '0 0 0 2px var(--accent)' : 'var(--shadow-card)' }}
            onClick={() => onSelectNode(n.id)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelectNode(n.id); } }}>
            <StepCardBody nodeSpec={n} stepRun={stepsByNodeId[n.id] ?? null} onInspect={onSelectNode} compact />
          </div>
        ))}
      </div>
    </div>
  );
}

export default function WorkflowNodeCanvas(props: WorkflowNodeCanvasProps) {
  return <ReactFlowProvider><WorkflowNodeCanvasInner {...props} /></ReactFlowProvider>;
}
