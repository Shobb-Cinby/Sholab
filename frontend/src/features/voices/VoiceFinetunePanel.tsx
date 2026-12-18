import { useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  Activity, AlertCircle, CheckCircle2, Cpu, Loader2, Plus, Rocket, Scissors, Square, Trash2, Upload,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import type {
  RuntimeDTO, StudioAssetDTO, VoiceFinetuneJobDTO, VoiceProfileDTO,
} from '../../types/api';

interface SampleRow {
  asset_id: string;
  title: string;
  text: string;
}

export interface VoiceFinetunePanelProps {
  voices: VoiceProfileDTO[];
  jobs: VoiceFinetuneJobDTO[];
  runtimes: RuntimeDTO[];
  audioAssets: StudioAssetDTO[];
  initialVoiceId?: string | null;
  incomingSamples?: SampleRow[];
  onConsumeIncomingSamples?: () => void;
  onOpenExtract?: () => void;
  isViewer: boolean;
  canLaunch?: boolean;
  onChanged: () => void | Promise<void>;
  onLaunchTtsRuntime: (modelId?: string) => void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

export function VoiceFinetunePanel({
  voices, jobs, runtimes, audioAssets, initialVoiceId, incomingSamples,
  onConsumeIncomingSamples, onOpenExtract, isViewer, canLaunch = true,
  onChanged, onLaunchTtsRuntime, onNotify,
}: VoiceFinetunePanelProps) {
  const consumedInitialVoiceRef = useRef<string | null>(null);
  const [targetVoiceId, setTargetVoiceId] = useState(initialVoiceId ?? voices[0]?.id ?? '');
  const [modelId, setModelId] = useState<'qwen3-tts' | 'voxcpm2'>('qwen3-tts');
  const [language, setLanguage] = useState('en');
  const [runtimeId, setRuntimeId] = useState('');
  const [samples, setSamples] = useState<SampleRow[]>([]);
  const [pickerAssetId, setPickerAssetId] = useState('');
  const [epochs, setEpochs] = useState('8');
  const [loraRank, setLoraRank] = useState('16');
  const [loraAlpha, setLoraAlpha] = useState('32');
  const [learningRate, setLearningRate] = useState('0.0001');
  const [autoTranscribe, setAutoTranscribe] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [cancelingId, setCancelingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (initialVoiceId && consumedInitialVoiceRef.current !== initialVoiceId) {
      const v = voices.find((item) => item.id === initialVoiceId);
      if (v) {
        consumedInitialVoiceRef.current = initialVoiceId;
        setTargetVoiceId(initialVoiceId);
        if (v.language) setLanguage(v.language);
        if (v.model_id.includes('voxcpm')) setModelId('voxcpm2');
        else setModelId('qwen3-tts');
        if (v.reference_asset_id && samples.length === 0) {
          const refA = audioAssets.find((a) => a.id === v.reference_asset_id);
          if (refA) {
            setSamples([{ asset_id: refA.id, title: refA.title || refA.filename, text: v.reference_text ?? '' }]);
          }
        }
      }
    } else if (!targetVoiceId && voices.length > 0) {
      setTargetVoiceId(voices[0].id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialVoiceId, voices]);

  // Append cross-episode samples exported from VoiceExtractPanel
  useEffect(() => {
    if (!incomingSamples || incomingSamples.length === 0) return;
    setSamples((prev) => {
      const seen = new Set(prev.map((x) => x.asset_id));
      const added = incomingSamples.filter((s) => !seen.has(s.asset_id));
      return added.length > 0 ? [...prev, ...added] : prev;
    });
    onConsumeIncomingSamples?.();
  }, [incomingSamples, onConsumeIncomingSamples]);

  const readyTtsRuntimes = useMemo(
    () => runtimes.filter((rt) => rt.status === 'ready' && (rt.tts_local_port != null || rt.models.some((m) => m.includes('tts') || m.includes('voxcpm')))),
    [runtimes],
  );

  const handleAddSampleFromAssets = () => {
    if (!pickerAssetId) return;
    if (samples.some((s) => s.asset_id === pickerAssetId)) return;
    const asset = audioAssets.find((a) => a.id === pickerAssetId);
    if (!asset) return;
    setSamples((prev) => [...prev, { asset_id: asset.id, title: asset.title || asset.filename, text: '' }]);
    setPickerAssetId('');
  };

  const handleUploadSamples = async (e: ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    setUploading(true);
    try {
      for (const file of Array.from(fileList)) {
        const uploaded = await adminClient.uploadAsset(file, {
          title: `微调样本 · ${file.name}`,
          category: 'voice_audio',
          tags: ['voice_finetune', language],
        });
        setSamples((prev) => [...prev, { asset_id: uploaded.id, title: uploaded.title || uploaded.filename, text: '' }]);
      }
      await onChanged();
      onNotify('success', `已上传 ${fileList.length} 条训练样本并加入数据集。`);
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '上传训练样本失败');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleStartFinetune = async (e: FormEvent) => {
    e.preventDefault();
    if (submitting || isViewer) return;
    if (!targetVoiceId) { setErrorMsg('请先在「我的音色库」创建一个音色档案作为微调目标。'); return; }
    if (samples.length === 0) { setErrorMsg('请至少添加 1 条干声音频训练样本（建议 5–20 条，每条 3–15 秒）。'); return; }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      await adminClient.startVoiceFinetune(targetVoiceId, {
        model_id: modelId,
        runtime_id: runtimeId || null,
        language,
        samples: samples.map((s) => ({ asset_id: s.asset_id, text: s.text.trim() })),
        epochs: Math.max(1, Math.min(50, Number(epochs) || 8)),
        lora_rank: Math.max(4, Math.min(64, Number(loraRank) || 16)),
        lora_alpha: Math.max(4, Math.min(128, Number(loraAlpha) || 32)),
        learning_rate: Number(learningRate) || 1e-4,
        auto_transcribe: autoTranscribe,
      });
      onNotify('success', '已提交 Colab GPU LoRA 微调任务，进度将通过 SSE 实时同步。');
      await onChanged();
    } catch (err) {
      setErrorMsg(err instanceof AdminApiError || err instanceof Error ? err.message : '启动 LoRA 微调失败');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    setCancelingId(jobId);
    try {
      await adminClient.cancelVoiceFinetuneJob(jobId);
      onNotify('info', '已发送取消微调指令。');
      await onChanged();
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '取消失败');
    } finally {
      setCancelingId(null);
    }
  };

  return (
    <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-12" data-testid="voice-finetune-panel">
      {/* Left 7/12: Training Configurator */}
      <section className="cms-tray min-w-0 lg:col-span-7">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Cpu size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>Colab GPU LoRA 音色微调</span>
          </span>
          {canLaunch && readyTtsRuntimes.length === 0 && (
            <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => onLaunchTtsRuntime(modelId)}>
              <Rocket size={13} aria-hidden="true" />
              <span>启动微调 GPU</span>
            </button>
          )}
        </div>

        <div className="cms-tray-inner">
          <form onSubmit={(e) => void handleStartFinetune(e)} className="space-y-4">
            {errorMsg && (
              <div role="alert" className="cms-alert cms-alert-danger flex items-start gap-2 text-xs">
                <AlertCircle size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="flex flex-col gap-1">
                <label htmlFor="vft-voice" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>目标音色档案 *</label>
                <select
                  id="vft-voice"
                  className="cms-select text-xs"
                  value={targetVoiceId}
                  onChange={(e) => setTargetVoiceId(e.target.value)}
                >
                  {voices.length === 0 ? <option value="">请先新建音色档案</option> : voices.map((v) => (
                    <option key={v.id} value={v.id}>{v.name} ({v.id})</option>
                  ))}
                </select>
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor="vft-model" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>基座微调引擎</label>
                <select
                  id="vft-model"
                  className="cms-select text-xs"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value as 'qwen3-tts' | 'voxcpm2')}
                >
                  <option value="qwen3-tts">Qwen3-TTS Base PEFT LoRA（10 语种 · T4/L4/A100）</option>
                  <option value="voxcpm2">VoxCPM2 48kHz 官方 LoRA（30 语种 · 推荐 L4/A100）</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="flex flex-col gap-1">
                <label htmlFor="vft-lang" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>训练语料语种</label>
                <select id="vft-lang" className="cms-select text-xs" value={language} onChange={(e) => setLanguage(e.target.value)}>
                  <option value="auto">多语种混合 (Auto)</option>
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
              <div className="flex flex-col gap-1">
                <label htmlFor="vft-rt" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>执行 GPU 实例</label>
                <select id="vft-rt" className="cms-select text-xs" value={runtimeId} onChange={(e) => setRuntimeId(e.target.value)}>
                  <option value="">自动路由至就绪 TTS 实例 ({readyTtsRuntimes.length} 在线)</option>
                  {readyTtsRuntimes.map((rt) => (
                    <option key={rt.id} value={rt.id}>{rt.label || rt.id} ({rt.gpu_type})</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Dataset Builder */}
            <div className="cms-card-inset space-y-3 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  训练音频数据集 ({samples.length} 条 · 推荐 5–20 条干净人声)
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {onOpenExtract && (
                    <button
                      type="button"
                      className="cms-btn cms-btn-secondary cms-btn-sm"
                      onClick={onOpenExtract}
                    >
                      <Scissors size={12} aria-hidden="true" />
                      <span>从影视 / 多人视频采集</span>
                    </button>
                  )}
                  <label className="cms-btn cms-btn-secondary cms-btn-sm cursor-pointer">
                    <Upload size={13} aria-hidden="true" />
                    <span>{uploading ? '上传中…' : '批量上传音频'}</span>
                    <input
                      type="file"
                      multiple
                      accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a"
                      className="sr-only"
                      disabled={isViewer || uploading}
                      onChange={(e) => void handleUploadSamples(e)}
                    />
                  </label>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <select
                  aria-label="从资产库添加训练样本"
                  className="cms-select min-w-0 flex-1 text-xs"
                  value={pickerAssetId}
                  onChange={(e) => setPickerAssetId(e.target.value)}
                >
                  <option value="">从媒资资产库添加音频样本…</option>
                  {audioAssets.map((a) => (
                    <option key={a.id} value={a.id}>{a.title || a.filename}</option>
                  ))}
                </select>
                <button
                  type="button"
                  className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                  disabled={!pickerAssetId}
                  onClick={handleAddSampleFromAssets}
                >
                  <Plus size={13} aria-hidden="true" />
                  <span>加入</span>
                </button>
              </div>

              {samples.length > 0 && (
                <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
                  {samples.map((s, idx) => (
                    <div key={s.asset_id} className="flex flex-col gap-1.5 rounded-lg p-2 sm:flex-row sm:items-center" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
                      <span className="font-mono-data shrink-0 truncate text-[11px] sm:w-36" style={{ color: 'var(--text-secondary)' }}>{s.title}</span>
                      <input
                        type="text"
                        aria-label={`样本 ${idx + 1} 文本转写`}
                        className="cms-input min-w-0 flex-1 text-xs"
                        placeholder="留空则训练时自动 ASR 转写，或填入准确原话…"
                        value={s.text}
                        onChange={(e) => setSamples((prev) => prev.map((r, i) => (i === idx ? { ...r, text: e.target.value } : r)))}
                      />
                      <button
                        type="button"
                        className="cms-btn cms-btn-ghost cms-btn-sm shrink-0"
                        aria-label="移除样本"
                        onClick={() => setSamples((prev) => prev.filter((_, i) => i !== idx))}
                      >
                        <Trash2 size={13} aria-hidden="true" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <label htmlFor="vft-asr" className="inline-flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
                <input
                  id="vft-asr"
                  type="checkbox"
                  checked={autoTranscribe}
                  onChange={(e) => setAutoTranscribe(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent)]"
                />
                <span>对未填写转写文本的样本自动运行 Whisper 多语种 ASR 标注</span>
              </label>
            </div>

            {/* LoRA Hyperparams */}
            <details className="cms-details">
              <summary>
                <span className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs">
                  <span>LoRA 训练超参数</span>
                  <span className="font-mono-data text-[11px] font-normal" style={{ color: 'var(--text-muted)' }}>
                    Epoch {epochs} · r={loraRank} · α={loraAlpha} · LR {learningRate}
                  </span>
                </span>
              </summary>
              <div className="grid grid-cols-2 gap-3 p-3.5 sm:grid-cols-4">
                <div className="flex flex-col gap-1">
                  <label htmlFor="vft-epochs" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>Epochs</label>
                  <input id="vft-epochs" type="number" min="1" max="50" className="cms-input font-mono-data text-xs" value={epochs} onChange={(e) => setEpochs(e.target.value)} />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="vft-rank" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>LoRA Rank (r)</label>
                  <input id="vft-rank" type="number" min="4" max="64" step="4" className="cms-input font-mono-data text-xs" value={loraRank} onChange={(e) => setLoraRank(e.target.value)} />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="vft-alpha" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>LoRA Alpha</label>
                  <input id="vft-alpha" type="number" min="4" max="128" step="4" className="cms-input font-mono-data text-xs" value={loraAlpha} onChange={(e) => setLoraAlpha(e.target.value)} />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="vft-lr" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>Learning Rate</label>
                  <input id="vft-lr" type="number" step="0.00001" min="0.000001" max="0.01" className="cms-input font-mono-data text-xs" value={learningRate} onChange={(e) => setLearningRate(e.target.value)} />
                </div>
              </div>
            </details>

            <button
              type="submit"
              className="cms-btn cms-btn-primary min-h-[44px] w-full"
              disabled={isViewer || submitting || !targetVoiceId || samples.length === 0}
              data-testid="voice-start-finetune-btn"
            >
              {submitting ? <Loader2 size={15} className="animate-spin" aria-hidden="true" /> : <Cpu size={15} aria-hidden="true" />}
              <span>{submitting ? '正在上传数据并启动训练…' : '开始 Colab GPU LoRA 音色微调'}</span>
            </button>
          </form>
        </div>
      </section>

      {/* Right 5/12: Live Training Jobs Monitor */}
      <section className="cms-tray min-w-0 lg:col-span-5">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Activity size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>微调训练任务监控</span>
            <span className="cms-badge cms-badge-neutral font-mono-data">{jobs.length}</span>
          </span>
        </div>
        <div className="cms-tray-inner space-y-3">
          {jobs.length === 0 ? (
            <div className="cms-card-inset flex flex-col items-center justify-center gap-2 py-12 text-center">
              <Cpu size={24} strokeWidth={1.5} style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
              <p className="m-0 text-xs" style={{ color: 'var(--text-muted)' }}>
                尚无音色微调记录。训练完成后 LoRA 权重将自动双存至 Google Drive 与 VPS 归档，并可直接挂载到任意新 TTS 实例。
              </p>
            </div>
          ) : (
            jobs.map((job) => {
              const active = ['queued', 'preparing', 'training', 'uploading'].includes(job.status);
              const pct = Math.min(100, Math.max(0, Math.round(job.progress)));
              return (
                <article key={job.id} className="cms-card-inset space-y-2.5 p-3.5" data-testid={`finetune-job-${job.id}`}>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="m-0 truncate text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                        {job.voice_name || job.voice_id}
                      </p>
                      <p className="font-mono-data m-0 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        {job.model_id} · {job.sample_count} 样本 · {job.id}
                      </p>
                    </div>
                    <span className={`cms-badge shrink-0 ${job.status === 'succeeded' ? 'cms-badge-success' : job.status === 'failed' ? 'cms-badge-danger' : active ? 'cms-badge-warning' : 'cms-badge-neutral'}`}>
                      {job.status}
                    </span>
                  </div>

                  <div className="space-y-1">
                    <div className="font-mono-data flex items-center justify-between text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                      <span>Step {job.current_step}/{job.total_steps || '—'}</span>
                      <span>{job.loss != null ? `loss ${job.loss.toFixed(4)} · ` : ''}{pct}%</span>
                    </div>
                    <progress value={pct} max={100} className="h-1.5 w-full accent-[var(--accent)]" />
                  </div>

                  {job.error_message && (
                    <p className="m-0 text-xs" style={{ color: 'var(--danger-text)' }}>{job.error_message}</p>
                  )}
                  {job.status === 'succeeded' && (
                    <p className="m-0 inline-flex items-center gap-1 text-xs" style={{ color: 'var(--success-text)' }}>
                      <CheckCircle2 size={13} aria-hidden="true" />
                      <span>LoRA 权重已归档 ({(job.adapter_size_bytes / 1024).toFixed(1)} KB)，可在配音台直接选用。</span>
                    </p>
                  )}
                  {job.logs_tail && (
                    <details className="text-[11px]">
                      <summary className="cursor-pointer font-medium" style={{ color: 'var(--text-muted)' }}>查看训练日志</summary>
                      <pre className="font-mono-data mt-1.5 max-h-32 overflow-auto rounded p-2 text-[10px]" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--text-secondary)' }}>
                        {job.logs_tail}
                      </pre>
                    </details>
                  )}
                  {active && !isViewer && (
                    <div className="flex justify-end">
                      <button
                        type="button"
                        className="cms-btn cms-btn-danger-outline cms-btn-sm"
                        disabled={cancelingId === job.id}
                        onClick={() => void handleCancelJob(job.id)}
                      >
                        <Square size={11} aria-hidden="true" />
                        <span>{cancelingId === job.id ? '取消中…' : '中止训练'}</span>
                      </button>
                    </div>
                  )}
                </article>
              );
            })
          )}
        </div>
      </section>
    </div>
  );
}
