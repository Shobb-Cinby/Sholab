import type {
  AssetKind, WorkflowCategory, WorkflowDTO, WorkflowEdgeDTO,
  WorkflowInputFieldDTO, WorkflowInputType, WorkflowNodeDTO, WorkflowNodeType, WorkflowSpecDTO,
} from '../../types/api';

export interface ImportedBindingRow {
  key: string; label: string; type: WorkflowInputType; path: string; defaultValue?: string | number | boolean;
}
export type ParsedWorkflowJsonResult =
  | { kind: 'studio_workflow'; name: string; description: string; category: WorkflowCategory; spec: WorkflowSpecDTO; summary: string }
  | { kind: 'comfy_api'; name: string; comfyGraph: Record<string, unknown>; bindings: ImportedBindingRow[]; nodeCount: number; summary: string }
  | { kind: 'comfy_ui_graph'; error: string }
  | { kind: 'invalid'; error: string };

const VALID_NODES = new Set<WorkflowNodeType>([
  'input_text', 'input_asset', 'prompt_transform', 'generate_text', 'generate_image', 'generate_video',
  'generate_audio', 'custom_comfy_api', 'av_mux', 'compare', 'output',
]);
const VALID_CATS = new Set<WorkflowCategory>(['compare', 'image', 'video', 'audio', 'av_pipeline', 'comfy_api', 'general']);
const stem = (f?: string) => (f ? f.replace(/\.workflow\.json$/i, '').replace(/\.json$/i, '').trim() : '');
const linkedId = (v: unknown) => (Array.isArray(v) && v.length === 2 && typeof v[0] === 'string' ? v[0] : null);

function isStudioSpec(obj: unknown): obj is WorkflowSpecDTO {
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return false;
  const nodes = (obj as Record<string, unknown>).nodes;
  return Array.isArray(nodes) && nodes.length > 0 && nodes.every(
    (n) => n && typeof n === 'object' && typeof (n as Record<string, unknown>).id === 'string' && VALID_NODES.has((n as Record<string, unknown>).type as WorkflowNodeType),
  );
}
const isComfyUiGraph = (o: Record<string, unknown>) => Array.isArray(o.nodes) && (Array.isArray(o.links) || typeof o.last_node_id === 'number');
const isComfyApiGraph = (o: Record<string, unknown>) => {
  const entries = Object.entries(o);
  return entries.length > 0 && entries.every(([, v]) =>
    v && typeof v === 'object' && !Array.isArray(v) && typeof (v as Record<string, unknown>).class_type === 'string' &&
    typeof (v as Record<string, unknown>).inputs === 'object' && (v as Record<string, unknown>).inputs !== null,
  );
};

function extractSmartComfyBindings(graph: Record<string, unknown>): ImportedBindingRow[] {
  const bindings: ImportedBindingRow[] = [], usedKeys = new Set<string>(), usedPaths = new Set<string>();
  const push = (row: ImportedBindingRow) => {
    if (usedPaths.has(row.path)) return;
    let key = row.key;
    for (let i = 2; usedKeys.has(key); i += 1) key = `${row.key}_${i}`;
    usedKeys.add(key); usedPaths.add(row.path); bindings.push({ ...row, key });
  };
  type NodeRec = { class_type: string; inputs: Record<string, unknown>; _meta?: { title?: string } };
  const nodes = Object.entries(graph) as Array<[string, NodeRec]>;
  const posIds = new Set<string>(), negIds = new Set<string>();
  for (const [, nd] of nodes) {
    if (nd.class_type === 'KSampler' || nd.class_type === 'KSamplerAdvanced') {
      const p = linkedId(nd.inputs.positive), n = linkedId(nd.inputs.negative);
      if (p) posIds.add(p);
      if (n) negIds.add(n);
    }
  }
  for (const [nid, nd] of nodes) {
    if (nd.class_type === 'LoadImage' && typeof nd.inputs.image === 'string') {
      push({ key: 'ref_image', label: nd._meta?.title ? `参考图 (${nd._meta.title})` : '参考图像素材', type: 'asset_image', path: `${nid}.image`, defaultValue: '' });
    }
  }
  const rules: Array<[string[], string, string, string]> = [
    [['AILab_QwenVL_PromptEnhancer'], 'prompt_text', 'prompt', '提示词（AI 优化输入）'],
    [['PrimitiveStringMultiline', 'PrimitiveString'], 'value', 'prompt', '正向提示词'],
    [['StringReplace'], 'replace', 'prompt', '提示词 / 指令'],
    [['TIPO'], 'tags', 'prompt', '正向标签 (TIPO)'],
  ];
  for (const [nid, nd] of nodes) {
    const ct = nd.class_type;
    const rule = rules.find(([types, field]) => types.includes(ct) && typeof nd.inputs[field] === 'string');
    if (rule) {
      push({ key: rule[2], label: nd._meta?.title || rule[3], type: 'text', path: `${nid}.${rule[1]}`, defaultValue: nd.inputs[rule[1]] as string });
    } else if (ct === 'CLIPTextEncode' && typeof nd.inputs.text === 'string') {
      const title = String(nd._meta?.title || '').toLowerCase(), txt = nd.inputs.text.toLowerCase();
      if (negIds.has(nid) || /neg|反向|负向/.test(title) || txt.includes('worst quality') || txt.includes('bad anatomy')) {
        push({ key: 'negative_prompt', label: '反向提示词', type: 'text', path: `${nid}.text`, defaultValue: nd.inputs.text });
      } else if (posIds.has(nid) || !usedKeys.has('prompt')) {
        push({ key: 'prompt', label: '正向提示词', type: 'text', path: `${nid}.text`, defaultValue: nd.inputs.text });
      }
    }
  }
  for (const [nid, nd] of nodes) {
    if ((nd.class_type === 'EmptyLatentImage' || nd.class_type === 'EmptySD3LatentImage') && typeof nd.inputs.width === 'number' && typeof nd.inputs.height === 'number') {
      push({ key: 'width', label: '输出宽度', type: 'number', path: `${nid}.width`, defaultValue: nd.inputs.width });
      push({ key: 'height', label: '输出高度', type: 'number', path: `${nid}.height`, defaultValue: nd.inputs.height });
      break;
    }
  }
  for (const [nid, nd] of nodes) {
    const sf = nd.class_type === 'KSampler' ? 'seed' : nd.class_type === 'KSamplerAdvanced' ? 'noise_seed' : null;
    if (sf && typeof nd.inputs[sf] === 'number') { push({ key: 'seed', label: '随机种子', type: 'number', path: `${nid}.${sf}`, defaultValue: nd.inputs[sf] as number }); break; }
  }
  return bindings;
}

export function parseWorkflowJsonText(rawText: string, filename?: string): ParsedWorkflowJsonResult {
  const trimmed = rawText.trim();
  if (!trimmed) return { kind: 'invalid', error: 'JSON 内容为空，请选择文件或粘贴 JSON。' };
  let parsed: unknown;
  try { parsed = JSON.parse(trimmed); } catch (err) { return { kind: 'invalid', error: `JSON 语法错误：${err instanceof Error ? err.message : '无法解析'}` }; }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return { kind: 'invalid', error: 'JSON 根节点必须是对象（{ ... }）。' };
  const rec = parsed as Record<string, unknown>, fileStem = stem(filename);
  const norm = (s: WorkflowSpecDTO): WorkflowSpecDTO => ({ nodes: s.nodes, edges: Array.isArray(s.edges) ? s.edges : [], inputs: Array.isArray(s.inputs) ? s.inputs : [], tags: Array.isArray(s.tags) ? s.tags : ['imported'] });
  if (rec.spec && isStudioSpec(rec.spec)) {
    const rawCat = typeof rec.category === 'string' ? rec.category : 'general', spec = norm(rec.spec);
    return {
      kind: 'studio_workflow', name: (typeof rec.name === 'string' && rec.name.trim()) || fileStem || '导入的工作流',
      description: typeof rec.description === 'string' ? rec.description : '',
      category: VALID_CATS.has(rawCat as WorkflowCategory) ? (rawCat as WorkflowCategory) : 'general', spec,
      summary: `已识别为工坊工作流 JSON：包含 ${spec.nodes.length} 个节点、${spec.inputs.length} 个输入参数。`,
    };
  }
  if (isStudioSpec(rec)) {
    const spec = norm(rec);
    return { kind: 'studio_workflow', name: fileStem || '导入的工作流', description: '', category: 'general', spec, summary: `已识别为工坊工作流 Spec：包含 ${spec.nodes.length} 个节点、${spec.inputs.length} 个输入参数。` };
  }
  if (isComfyUiGraph(rec)) return { kind: 'comfy_ui_graph', error: '检测到这是 ComfyUI 画布保存格式（含 nodes/links），并非 API 执行格式。请在 ComfyUI 菜单点击「导出 (API) / Export (API)」保存 JSON 后再导入。' };
  if (isComfyApiGraph(rec)) {
    const bindings = extractSmartComfyBindings(rec), nodeCount = Object.keys(rec).length;
    return { kind: 'comfy_api', name: fileStem || '', comfyGraph: rec, bindings, nodeCount, summary: `已识别为 ComfyUI API JSON（共 ${nodeCount} 个节点），自动提取 ${bindings.length} 个参数绑定（可自由增删）。` };
  }
  return { kind: 'invalid', error: '无法识别该 JSON 结构：支持导入「工坊导出的工作流 JSON」或「ComfyUI Export (API) JSON」。' };
}

export function buildSpecFromComfyApiImport(opts: { name: string; modelId: string; comfyGraph: Record<string, unknown>; bindingRows: ImportedBindingRow[] }): WorkflowSpecDTO {
  const paramBindings: Record<string, string> = {}, inputFields: WorkflowInputFieldDTO[] = [], nodes: WorkflowNodeDTO[] = [], edges: WorkflowEdgeDTO[] = [];
  const assetRows: Array<{ key: string; label: string; kind: AssetKind }> = [];
  let hasScalar = false;
  for (const row of opts.bindingRows) {
    const k = row.key.trim(), rawPath = row.path.trim();
    if (!k || !rawPath) continue;
    const label = row.label.trim() || k, path = rawPath.replace(/^([^.]+)\.inputs\.(.+)$/, '$1.$2');
    if (row.type === 'asset_image' || row.type === 'asset_video' || row.type === 'asset_audio') {
      const kind: AssetKind = row.type === 'asset_image' ? 'image' : row.type === 'asset_video' ? 'video' : 'audio';
      assetRows.push({ key: k, label, kind }); paramBindings[path] = `{{steps.${k}.filename}}`;
      inputFields.push({ key: k, label, type: row.type, required: true, default: null, placeholder: `绑定至 ${path}`, options: [] });
    } else {
      hasScalar = true; paramBindings[path] = `{{inputs.${k}}}`;
      const def = row.defaultValue !== undefined ? row.defaultValue : row.type === 'boolean' ? false : row.type === 'number' ? 42 : '';
      inputFields.push({ key: k, label, type: row.type, required: row.type === 'text' && k === 'prompt', default: def, placeholder: `绑定至 ${path}`, options: [] });
    }
  }
  let y = 80;
  for (const a of assetRows) {
    nodes.push({ id: a.key, type: 'input_asset', label: a.label, position: { x: 40, y }, params: { input_key: a.key, asset_kind: a.kind }, param_bindings: {} });
    edges.push({ id: `e-${a.key}-comfy`, source: a.key, source_handle: 'out', target: 'comfy_api_node', target_handle: a.kind });
    y += 140;
  }
  if (hasScalar || assetRows.length === 0) {
    nodes.push({ id: 'inputs_node', type: 'input_text', label: '参数绑定输入', position: { x: 40, y }, params: { input_key: inputFields.find((f) => f.type === 'text')?.key ?? 'prompt' }, param_bindings: {} });
    edges.push({ id: 'e-in-comfy', source: 'inputs_node', source_handle: 'out', target: 'comfy_api_node', target_handle: 'prompt' });
  }
  nodes.push(
    { id: 'comfy_api_node', type: 'custom_comfy_api', label: opts.name, position: { x: 380, y: 140 }, model_id: opts.modelId.trim() || null, params: {}, comfy_workflow_json: opts.comfyGraph, param_bindings: paramBindings },
    { id: 'output_node', type: 'output', label: 'ComfyUI 产物输出', position: { x: 740, y: 140 }, params: {}, param_bindings: {} },
  );
  edges.push({ id: 'e-comfy-out', source: 'comfy_api_node', source_handle: 'out', target: 'output_node', target_handle: 'in' });
  return { nodes, edges, inputs: inputFields, tags: ['comfy_api', 'imported'] };
}

export function downloadWorkflowAsJson(workflow: WorkflowDTO): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify({ schema_version: 1, name: workflow.name, description: workflow.description, category: workflow.category, spec: workflow.spec }, null, 2)], { type: 'application/json;charset=utf-8' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: `${(workflow.name || workflow.id).replace(/[\\/:*?"<>|]/g, '_').replace(/\s+/g, '_').slice(0, 64)}.workflow.json` });
  document.body.appendChild(a); a.click(); a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
