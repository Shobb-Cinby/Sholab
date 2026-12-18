import { useEffect, useId, useMemo, useState, type ChangeEvent, type FormEvent } from 'react';
import { AlertCircle, HardDriveDownload, Package, Plus, Trash2, Upload, Workflow } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type { CatalogResponseDTO, ComfyModelSubdir, ComfyNodeSpecDTO, HfWeightFileDTO, ModelSpecDTO } from '../types/api';
import { ModalSheet } from './ui/ModalSheet';

export interface ComfyConfigDialogProps {
  model: ModelSpecDTO | null;
  onClose: () => void;
  onSaved: (catalog: CatalogResponseDTO) => void;
}

const SUBDIRS: Array<[ComfyModelSubdir, string]> = [
  ['diffusion_models', 'diffusion_models (UNET / DiT)'], ['checkpoints', 'checkpoints (一体化底模)'],
  ['text_encoders', 'text_encoders (CLIP / T5 / QwenVL)'], ['vae', 'vae'], ['loras', 'loras'],
  ['clip', 'clip'], ['unet', 'unet'], ['controlnet', 'controlnet'],
  ['upscale_models', 'upscale_models'], ['audio_encoders', 'audio_encoders'],
];

export function ComfyConfigDialog({ model, onClose, onSaved }: ComfyConfigDialogProps) {
  const formId = useId();
  const wfInputId = useId();
  const wfFileId = useId();
  const [workflowText, setWorkflowText] = useState('');
  const [customNodes, setCustomNodes] = useState<ComfyNodeSpecDTO[]>([]);
  const [newNodeUrl, setNewNodeUrl] = useState('');
  const [hfFiles, setHfFiles] = useState<HfWeightFileDTO[]>([]);
  const [newHfRepo, setNewHfRepo] = useState('');
  const [newHfFilename, setNewHfFilename] = useState('');
  const [newHfSubdir, setNewHfSubdir] = useState<ComfyModelSubdir>('diffusion_models');
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const initial = useMemo(() => ({
    wf: model?.comfy_workflow_json ? JSON.stringify(model.comfy_workflow_json, null, 2) : '',
    nodes: JSON.stringify(model?.custom_nodes ?? []),
    files: JSON.stringify(model?.hf_files ?? []),
  }), [model]);

  useEffect(() => {
    if (!model) return;
    setWorkflowText(initial.wf); setCustomNodes(model.custom_nodes ? [...model.custom_nodes] : []);
    setHfFiles(model.hf_files ? [...model.hf_files] : []); setNewHfRepo(model.hf_repo ?? '');
    setNewHfFilename(''); setNewHfSubdir('diffusion_models'); setNewNodeUrl(''); setErrorMsg(null);
  }, [model, initial.wf]);

  const isDirty = Boolean(model && (workflowText !== initial.wf || JSON.stringify(customNodes) !== initial.nodes || JSON.stringify(hfFiles) !== initial.files));
  const handleUploadJsonFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]; e.target.value = '';
    if (f) { setWorkflowText(await f.text()); setErrorMsg(null); }
  };
  const handleAddNode = () => {
    const url = newNodeUrl.trim();
    if (!url) return;
    if (!/^https:\/\/(github\.com|huggingface\.co)\//i.test(url)) return setErrorMsg('自定义节点链接需以 https://github.com/ 或 https://huggingface.co/ 开头。');
    if (!customNodes.some((n) => n.repo_url === url)) setCustomNodes((p) => [...p, { repo_url: url, install_requirements: true }]);
    setNewNodeUrl(''); setErrorMsg(null);
  };
  const handleAddWeight = () => {
    const repo = newHfRepo.trim(), filename = newHfFilename.trim();
    if (!repo || !filename) return setErrorMsg('请填写 HF 仓库名 (owner/repo) 与权重文件名。');
    setHfFiles((p) => [...p, { repo_id: repo, filename, target_subdir: newHfSubdir }]);
    setNewHfFilename(''); setErrorMsg(null);
  };
  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!model || saving) return;
    let parsedWorkflow: Record<string, unknown> | null = null;
    const trimmed = workflowText.trim();
    if (trimmed) {
      try {
        const parsed = JSON.parse(trimmed) as unknown;
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return setErrorMsg('ComfyUI 工作流必须为 Export (API) 格式的 JSON 对象。');
        parsedWorkflow = parsed as Record<string, unknown>;
      } catch (err) { return setErrorMsg(`工作流 JSON 解析失败: ${err instanceof Error ? err.message : '格式无效'}`); }
    }
    setSaving(true); setErrorMsg(null);
    try { onSaved(await adminClient.updateModelComfyConfig(model.id, { comfy_workflow_json: parsedWorkflow, custom_nodes: customNodes, hf_files: hfFiles })); onClose(); }
    catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '保存 ComfyUI 配置失败。'); }
    finally { setSaving(false); }
  };

  return (
    <ModalSheet
      open={model !== null}
      title={`配置 ComfyUI 工作流、节点与权重 — ${model?.display_name ?? ''}`}
      subtitle="已默认预装 ComfyUI-Manager、VHS 与 ComfyUI-GGUF；配置持久化并在每次重开 GPU 时同步安装。"
      size="wide"
      dirty={isDirty}
      busy={saving}
      onClose={() => { if (!saving) onClose(); }}
      footer={
        <>
          <button type="button" className="cms-btn cms-btn-secondary w-full sm:w-auto" disabled={saving} onClick={onClose}>取消</button>
          <button type="submit" form={formId} className="cms-btn cms-btn-primary w-full sm:w-auto" disabled={saving} data-testid="save-comfy-config-btn">
            {saving ? '保存中…' : '保存工作流与节点配置'}
          </button>
        </>
      }
    >
      <form id={formId} onSubmit={(e) => void handleSubmit(e)} className="flex min-w-0 flex-col gap-4">
        <section className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor={wfInputId} className="flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
              <Workflow size={15} strokeWidth={1.75} aria-hidden="true" /><span>ComfyUI API Workflow JSON</span>
            </label>
            <div className="flex items-center gap-2">
              <label htmlFor={wfFileId} className="cms-btn cms-btn-secondary cms-btn-sm cursor-pointer"><Upload size={13} aria-hidden="true" /><span>选择 .json 文件</span></label>
              <input id={wfFileId} type="file" accept=".json,application/json" className="sr-only" onChange={(e) => void handleUploadJsonFile(e)} />
              {workflowText.trim() && <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => setWorkflowText('')}>清空恢复默认</button>}
            </div>
          </div>
          <p className="m-0 text-xs" style={{ color: 'var(--text-secondary)' }}>
            支持 <strong>Export (API)</strong> JSON 或含 <code className="font-mono-data">{'{{PROMPT}}'}</code> 占位符的模板；留空使用默认模板（{model?.comfy_workflow_template ?? '通用生成图'}）。
          </p>
          <textarea id={wfInputId} rows={5} className="cms-input cms-textarea font-mono-data w-full text-xs" placeholder='{"3": {"class_type": "KSampler", "inputs": {...}}}' value={workflowText} onChange={(e) => setWorkflowText(e.target.value)} />
        </section>

        <section className="space-y-2">
          <h3 className="m-0 flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            <Package size={15} strokeWidth={1.75} aria-hidden="true" /><span>额外自定义节点仓库 (custom_nodes)</span>
          </h3>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input type="url" aria-label="节点 Git 仓库 HTTPS 地址" className="cms-input font-mono-data min-w-0 flex-1 text-xs" placeholder="https://github.com/kijai/ComfyUI-WanVideoWrapper" value={newNodeUrl} onChange={(e) => setNewNodeUrl(e.target.value)} />
            <button type="button" className="cms-btn cms-btn-secondary shrink-0 text-xs" onClick={handleAddNode}><Plus size={14} aria-hidden="true" /><span>添加节点</span></button>
          </div>
          {customNodes.length > 0 && (
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
              {customNodes.map((n) => (
                <li key={n.repo_url} className="cms-card-inset flex items-center justify-between gap-2 px-3 py-1.5 text-xs">
                  <span className="font-mono-data min-w-0 flex-1 truncate" style={{ color: 'var(--text-primary)' }}>{n.repo_url}</span>
                  <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm shrink-0" aria-label={`移除节点 ${n.repo_url}`} onClick={() => setCustomNodes((p) => p.filter((x) => x.repo_url !== n.repo_url))}>
                    <Trash2 size={13} aria-hidden="true" /><span>移除</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="space-y-2">
          <h3 className="m-0 flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            <HardDriveDownload size={15} strokeWidth={1.75} aria-hidden="true" /><span>启动时自动下载的模型权重 (hf_files)</span>
          </h3>
          <div className="cms-card-inset flex flex-col gap-2 p-3">
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input type="text" aria-label="HF 仓库 (owner/repo)" className="cms-input font-mono-data text-xs" placeholder="HF 仓库：Comfy-Org/Wan_2.2_ComfyUI_Repackaged" value={newHfRepo} onChange={(e) => setNewHfRepo(e.target.value)} />
              <input type="text" aria-label="仓库内文件路径" className="cms-input font-mono-data text-xs" placeholder="文件路径：split_files/diffusion_models/wan2.2_5b.safetensors" value={newHfFilename} onChange={(e) => setNewHfFilename(e.target.value)} />
            </div>
            <div className="flex flex-col gap-2 sm:flex-row">
              <select aria-label="ComfyUI 模型子目录" className="cms-select flex-1 text-xs" value={newHfSubdir} onChange={(e) => setNewHfSubdir(e.target.value as ComfyModelSubdir)}>
                {SUBDIRS.map(([val, lbl]) => <option key={val} value={val}>{lbl}</option>)}
              </select>
              <button type="button" className="cms-btn cms-btn-secondary shrink-0 text-xs" aria-label="添加权重下载项" onClick={handleAddWeight}><Plus size={14} aria-hidden="true" /><span>添加权重</span></button>
            </div>
          </div>
          {hfFiles.length > 0 && (
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
              {hfFiles.map((wf, idx) => (
                <li key={`${wf.repo_id}-${wf.filename}-${idx}`} className="cms-card-inset flex items-center justify-between gap-2 px-3 py-1.5 text-xs">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="cms-badge cms-badge-neutral font-mono-data">{wf.target_subdir}</span>
                      <span className="font-mono-data truncate" style={{ color: 'var(--text-secondary)' }}>{wf.repo_id}</span>
                    </div>
                    <div className="font-mono-data truncate" style={{ color: 'var(--text-primary)' }}>{wf.filename}</div>
                  </div>
                  <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm shrink-0" aria-label={`移除权重 ${wf.filename}`} onClick={() => setHfFiles((p) => p.filter((_, i) => i !== idx))}>
                    <Trash2 size={13} aria-hidden="true" /><span>移除</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        {errorMsg && (
          <div role="alert" className="flex items-start gap-2 rounded-lg px-3 py-2 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
            <AlertCircle size={15} className="mt-0.5 shrink-0" aria-hidden="true" /><span>{errorMsg}</span>
          </div>
        )}
      </form>
    </ModalSheet>
  );
}
