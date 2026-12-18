import { useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  AlertCircle, AudioLines, BookmarkPlus, Check, CheckSquare, Cpu, Crosshair,
  Film, FolderOpen, HardDrive, Loader2, Mic, Rocket, Scissors, Sparkles, Square,
  Trash2, Upload, Volume2, Wand2,
} from 'lucide-react';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import type {
  RuntimeDTO, StudioAssetDTO, VoiceExtractCommitAction, VoiceExtractJobDTO,
  VoiceExtractSeparationMode, VoiceExtractSourceKind, VoiceFinetuneSampleDTO,
  VoiceProfileDTO,
} from '../../types/api';
import { extractAudioWavInBrowser } from './browserAudioExtract';

export interface VoiceExtractPanelProps {
  jobs: VoiceExtractJobDTO[];
  voices: VoiceProfileDTO[];
  runtimes: RuntimeDTO[];
  mediaAssets: StudioAssetDTO[];
  isViewer: boolean;
  canLaunch?: boolean;
  onJobsChanged: () => void | Promise<void>;
  onVoiceCreated: (voice: VoiceProfileDTO) => void;
  onExportToLora: (payload: {
    voiceId: string | null;
    samples: Array<VoiceFinetuneSampleDTO & { title: string }>;
  }) => void;
  onAssetsChanged: () => void;
  onLaunchTtsRuntime: (modelId?: string) => void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

const LANGUAGES: ReadonlyArray<{ code: string; label: string }> = [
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

const STAGE_LABELS: Record<VoiceExtractJobDTO['status'], string> = {
  queued: '排队中',
  extracting_audio: '抽取音轨',
  separating_vocals: '人声剥离',
  transcribing: '多语种转写',
  diarizing: '声纹聚类',
  packaging: '打包归档',
  succeeded: '采集完成',
  failed: '采集失败',
  canceled: '已取消',
};

function fmtClock(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

function fmtSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

export function VoiceExtractPanel({
  jobs, voices, runtimes, mediaAssets, isViewer, canLaunch = true,
  onJobsChanged, onVoiceCreated, onExportToLora, onAssetsChanged, onLaunchTtsRuntime, onNotify,
}: VoiceExtractPanelProps) {
  // Left column form state
  const [sourceKind, setSourceKind] = useState<VoiceExtractSourceKind>('upload');
  const [title, setTitle] = useState('');
  const [rawFile, setRawFile] = useState<File | null>(null);
  const [extractedWavFile, setExtractedWavFile] = useState<File | null>(null);
  const [extractInfo, setExtractInfo] = useState<string | null>(null);
  const [browserExtracting, setBrowserExtracting] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewIsVideo, setPreviewIsVideo] = useState(false);
  const [sourceAssetId, setSourceAssetId] = useState('');
  const [gdriveRelpath, setGdriveRelpath] = useState('');

  const [startSec, setStartSec] = useState('');
  const [endSec, setEndSec] = useState('');
  const [separationMode, setSeparationMode] = useState<VoiceExtractSeparationMode>('studio');
  const [dereverb, setDereverb] = useState(true);
  const [language, setLanguage] = useState('auto');
  const [numSpeakers, setNumSpeakers] = useState('0');
  const [runtimeId, setRuntimeId] = useState('');
  const [anchorVoiceId, setAnchorVoiceId] = useState('');
  const [anchorFile, setAnchorFile] = useState<File | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  // Right column curation state
  const [pendingJob, setPendingJob] = useState<VoiceExtractJobDTO | null>(null);
  const allJobs = useMemo(
    () => (pendingJob && !jobs.some((j) => j.id === pendingJob.id) ? [pendingJob, ...jobs] : jobs),
    [jobs, pendingJob],
  );
  const [selectedJobId, setSelectedJobId] = useState<string | null>(jobs[0]?.id ?? null);
  const [speakerFilter, setSpeakerFilter] = useState<string>('all');
  const [selectedSegIds, setSelectedSegIds] = useState<string[]>([]);
  const [textOverrides, setTextOverrides] = useState<Record<string, string>>({});
  const [simThreshold, setSimThreshold] = useState(0.68);
  const [rematchingId, setRematchingId] = useState<string | null>(null);
  const [auditionSegId, setAuditionSegId] = useState<string | null>(null);

  // Commit bar state
  const [voiceName, setVoiceName] = useState('');
  const [targetVoiceId, setTargetVoiceId] = useState('');
  const [commitModelId, setCommitModelId] = useState('qwen3-tts');
  const [includeFullVocals, setIncludeFullVocals] = useState(false);
  const [committingAction, setCommittingAction] = useState<VoiceExtractCommitAction | null>(null);
  const [cancelingId, setCancelingId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<VoiceExtractJobDTO | null>(null);
  const [deleting, setDeleting] = useState(false);

  const mediaPreviewRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);

  useEffect(() => {
    if (pendingJob && jobs.some((j) => j.id === pendingJob.id)) {
      setPendingJob(null);
    }
  }, [jobs, pendingJob]);

  useEffect(() => {
    if (!selectedJobId && allJobs.length > 0) {
      setSelectedJobId(allJobs[0].id);
    } else if (selectedJobId && !allJobs.some((j) => j.id === selectedJobId)) {
      setSelectedJobId(allJobs[0]?.id ?? null);
    }
  }, [allJobs, selectedJobId]);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const activeJob = useMemo(
    () => allJobs.find((j) => j.id === selectedJobId) ?? allJobs[0] ?? null,
    [allJobs, selectedJobId],
  );

  // Reset per-job selection/edits when switching job
  useEffect(() => {
    setSpeakerFilter('all');
    setSelectedSegIds([]);
    setTextOverrides({});
    setAuditionSegId(null);
    if (activeJob) {
      setVoiceName(activeJob.title.replace(/^人声采集\s*·\s*/, '') || '影视角色音色');
    }
  }, [activeJob?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const readyTtsRuntimes = useMemo(
    () => runtimes.filter((rt) => rt.status === 'ready' && (
      rt.tts_local_port != null
      || rt.models.some((m) => m.includes('tts') || m.includes('voxcpm') || m.includes('kokoro') || m.includes('omnivoice'))
    )),
    [runtimes],
  );

  const selectedAsset = useMemo(
    () => mediaAssets.find((a) => a.id === sourceAssetId) ?? null,
    [mediaAssets, sourceAssetId],
  );

  const handleLocalFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setRawFile(f);
    setExtractedWavFile(null);
    setExtractInfo(null);
    setFormError(null);
    if (!f) {
      setPreviewUrl(null);
      setPreviewIsVideo(false);
      return;
    }
    if (!title.trim()) setTitle(f.name.replace(/\.[^.]+$/, ''));
    const isVid = f.type.startsWith('video/') || /\.(mp4|mov|mkv|webm|m4v|avi)$/i.test(f.name);
    setPreviewIsVideo(isVid);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const updateTrimBound = (bound: 'start' | 'end', val: string) => {
    if (bound === 'start') setStartSec(val);
    else setEndSec(val);
    if (extractedWavFile) {
      setExtractedWavFile(null);
      setExtractInfo(null);
    }
  };

  const handleMarkTime = (bound: 'start' | 'end') => {
    const el = mediaPreviewRef.current;
    if (!el || !Number.isFinite(el.currentTime)) return;
    const val = el.currentTime.toFixed(1);
    updateTrimBound(bound, val);
  };

  const handleBrowserExtractAudio = async () => {
    if (!rawFile || browserExtracting) return;
    setBrowserExtracting(true);
    setFormError(null);
    try {
      const sNum = startSec.trim() !== '' ? Number(startSec) : null;
      const eNum = endSec.trim() !== '' ? Number(endSec) : null;
      const res = await extractAudioWavInBrowser(rawFile, {
        startSec: sNum,
        endSec: eNum,
        sampleRate: 24000,
        onStage: (msg) => setExtractInfo(msg),
      });
      setExtractedWavFile(res.file);
      setExtractInfo(
        `已在浏览器提取 ${res.durationSec}s 纯音轨：${fmtSize(res.originalSizeBytes)} → ${fmtSize(res.wavSizeBytes)}`,
      );
      onNotify('success', `浏览器本地抽音完成（仅 ${fmtSize(res.wavSizeBytes)}），可直接上传采集！`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '浏览器本地抽音失败';
      setFormError(msg);
    } finally {
      setBrowserExtracting(false);
    }
  };

  const handleStartExtract = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting || isViewer) return;
    setFormError(null);

    const effectiveUpload = extractedWavFile ?? rawFile;
    if (sourceKind === 'upload' && !effectiveUpload) {
      setFormError('请先选择本地视频或音频文件。');
      return;
    }
    if (sourceKind === 'upload' && effectiveUpload && effectiveUpload.size > 90 * 1024 * 1024) {
      setFormError(
        `当前待上传文件 ${fmtSize(effectiveUpload.size)} 超过单次上传上限 (90 MB)。`
        + '请先点击上方「浏览器本地提取轻量音轨」，或改用「Google Drive」路径直读。',
      );
      return;
    }
    if (sourceKind === 'asset' && !sourceAssetId) {
      setFormError('请从媒资资产库选择一个视频或音频资产。');
      return;
    }
    if (sourceKind === 'gdrive' && !gdriveRelpath.trim()) {
      setFormError('请输入 Google Drive 相对路径（例如 workspace/movies/ep01.mkv）。');
      return;
    }

    // If audio was already trimmed in browser, don't double-trim on server
    const trimmedInBrowser = sourceKind === 'upload' && Boolean(extractedWavFile);
    const sNum = !trimmedInBrowser && startSec.trim() !== '' ? Number(startSec) : null;
    const eNum = !trimmedInBrowser && endSec.trim() !== '' ? Number(endSec) : null;

    setSubmitting(true);
    try {
      const job = await adminClient.createVoiceExtractJob({
        title: title.trim() || undefined,
        separation_mode: separationMode,
        dereverb: separationMode === 'studio' ? dereverb : false,
        language,
        num_speakers: Number(numSpeakers) || 0,
        start_sec: sNum,
        end_sec: eNum,
        runtime_id: separationMode !== 'local_trim' ? (runtimeId || null) : null,
        source_asset_id: sourceKind === 'asset' ? sourceAssetId : null,
        gdrive_relpath: sourceKind === 'gdrive' ? gdriveRelpath.trim() : null,
        media_file: sourceKind === 'upload' ? effectiveUpload : null,
        anchor_voice_id: !anchorFile && anchorVoiceId ? anchorVoiceId : null,
        anchor_audio: anchorFile,
      });
      setPendingJob(job);
      setSelectedJobId(job.id);
      await onJobsChanged();
      onNotify(
        'info',
        separationMode === 'local_trim'
          ? '已提交 VPS 本地 FFmpeg 干声裁切任务。'
          : '已提交至 Colab GPU 执行影视人声剥离与声纹聚类，进度实时同步。',
      );
    } catch (err) {
      setFormError(err instanceof AdminApiError || err instanceof Error ? err.message : '发起采集任务失败');
    } finally {
      setSubmitting(false);
    }
  };

  const visibleSegments = useMemo(() => {
    if (!activeJob) return [];
    return activeJob.segments.filter((seg) => (
      speakerFilter === 'all' ? true : seg.speaker_id === speakerFilter
    ));
  }, [activeJob, speakerFilter]);

  const selectedSegments = useMemo(() => {
    if (!activeJob) return [];
    const set = new Set(selectedSegIds);
    return activeJob.segments.filter((s) => set.has(s.id));
  }, [activeJob, selectedSegIds]);

  const selectedTotalDur = useMemo(
    () => selectedSegments.reduce((acc, s) => acc + s.duration_sec, 0),
    [selectedSegments],
  );

  const toggleSeg = (segId: string) => {
    setSelectedSegIds((prev) => (
      prev.includes(segId) ? prev.filter((id) => id !== segId) : [...prev, segId]
    ));
  };

  const selectCleanBySpeaker = (speakerId: string) => {
    if (!activeJob) return;
    const spkSegs = activeJob.segments.filter((s) => s.speaker_id === speakerId);
    const clean = spkSegs.filter((s) => !s.suspected_overlap);
    setSelectedSegIds((clean.length > 0 ? clean : spkSegs).map((s) => s.id));
    setSpeakerFilter(speakerId);
  };

  const selectBySimilarityThreshold = () => {
    if (!activeJob) return;
    const matched = activeJob.segments.filter(
      (s) => s.anchor_similarity != null && s.anchor_similarity >= simThreshold && !s.suspected_overlap,
    );
    setSelectedSegIds(matched.map((s) => s.id));
    setSpeakerFilter('all');
    onNotify('info', `已按声纹相似度 ≥ ${Math.round(simThreshold * 100)}% 勾选 ${matched.length} 段纯净台词。`);
  };

  const handleRematchSegment = async (segId: string) => {
    if (!activeJob || rematchingId || isViewer) return;
    setRematchingId(segId);
    try {
      const updated = await adminClient.rematchVoiceExtractJob(activeJob.id, {
        anchor_segment_id: segId,
        similarity_threshold: simThreshold,
      });
      await onJobsChanged();
      const matched = updated.segments.filter(
        (s) => s.anchor_similarity != null && s.anchor_similarity >= simThreshold && !s.suspected_overlap,
      );
      setSelectedSegIds(matched.map((s) => s.id));
      onNotify('success', `零 GPU 二次声纹追踪完成：共匹配 ${matched.length} 段同角色台词（阈值 ${Math.round(simThreshold * 100)}%）。`);
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '声纹重筛失败');
    } finally {
      setRematchingId(null);
    }
  };

  const handleCommit = async (action: VoiceExtractCommitAction) => {
    if (!activeJob || committingAction || isViewer) return;
    if (selectedSegIds.length === 0 && !(action === 'save_clips_only' && includeFullVocals)) {
      onNotify('warning', '请先在右侧勾选至少 1 段目标角色的干声台词。');
      return;
    }
    setCommittingAction(action);
    try {
      const overrides = Object.entries(textOverrides).map(([segment_id, text]) => ({
        segment_id,
        text,
      }));
      const res = await adminClient.commitVoiceExtractJob(activeJob.id, {
        action,
        segment_ids: selectedSegIds,
        text_overrides: overrides,
        voice_name: voiceName.trim() || undefined,
        target_voice_id: targetVoiceId || undefined,
        model_id: commitModelId,
        language: activeJob.detected_language || activeJob.language || 'auto',
        include_full_vocals: action === 'save_clips_only' ? includeFullVocals : false,
      });
      onAssetsChanged();
      await onJobsChanged();
      if (action === 'create_cloned_voice' && res.voice) {
        onVoiceCreated(res.voice);
        onNotify('success', `已拼合 ${res.total_duration_sec.toFixed(1)}s 纯净干声并创建克隆音色「${res.voice.name}」(${res.voice.id})！`);
      } else if (action === 'export_lora_dataset') {
        const assetMap = new Map(res.assets.map((a) => [a.id, a]));
        const enriched = res.lora_samples.map((s) => ({
          ...s,
          title: assetMap.get(s.asset_id)?.title || s.asset_id,
        }));
        onExportToLora({
          voiceId: res.voice?.id ?? (targetVoiceId || null),
          samples: enriched,
        });
        onNotify('success', `已导出 ${enriched.length} 段干声与字幕并追加至 LoRA 微调训练集！`);
      } else {
        onNotify('success', `已保存 ${res.assets.length} 个干声音频资产至媒资资产库。`);
      }
    } catch (err) {
      onNotify('error', err instanceof AdminApiError || err instanceof Error ? err.message : '提交导出失败');
    } finally {
      setCommittingAction(null);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    setCancelingId(jobId);
    try {
      await adminClient.cancelVoiceExtractJob(jobId);
      await onJobsChanged();
      onNotify('info', '已发送取消指令。');
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : '取消失败');
    } finally {
      setCancelingId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      await adminClient.deleteVoiceExtractJob(deleteTarget.id);
      setDeleteTarget(null);
      await onJobsChanged();
      onNotify('info', '已删除采集记录及缓存切片。');
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : '删除失败');
    } finally {
      setDeleting(false);
    }
  };

  const activeIsInFlight = activeJob != null
    && !['succeeded', 'failed', 'canceled'].includes(activeJob.status);
  const canUseBrowserExtract = sourceKind === 'upload' && rawFile != null;
  const needsBrowserExtractWarn = sourceKind === 'upload' && rawFile != null && !extractedWavFile && rawFile.size > 85 * 1024 * 1024;

  return (
    <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-12" data-testid="voice-extract-panel">
      {/* Left 5/12: Source & Separation Configuration Tray */}
      <section className="cms-tray min-w-0 lg:col-span-5">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <Scissors size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>影视 / 多人视频采集台</span>
          </span>
          {canLaunch && separationMode !== 'local_trim' && readyTtsRuntimes.length === 0 && (
            <button
              type="button"
              className="cms-btn cms-btn-primary cms-btn-sm"
              onClick={() => onLaunchTtsRuntime('qwen3-tts')}
            >
              <Rocket size={12} aria-hidden="true" /><span>启动 TTS GPU</span>
            </button>
          )}
        </div>

        <div className="cms-tray-inner">
          <form onSubmit={(e) => void handleStartExtract(e)} className="flex min-w-0 flex-col gap-3.5">
            {formError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border px-3 py-2.5 text-xs"
                style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', borderColor: 'var(--danger-border)' }}
              >
                <AlertCircle size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
                <span className="break-words">{formError}</span>
              </div>
            )}

            {/* Source Mode Switcher */}
            <div className="space-y-1.5">
              <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>素材来源</span>
              <div role="group" aria-label="素材来源方式" className="cms-segmented grid w-full grid-cols-3">
                <button
                  type="button"
                  aria-pressed={sourceKind === 'upload'}
                  data-testid="extract-src-upload"
                  className="cms-segmented-btn justify-center px-1.5"
                  onClick={() => setSourceKind('upload')}
                >
                  <Upload size={13} className="shrink-0" aria-hidden="true" />
                  <span className="truncate">本地音视频</span>
                </button>
                <button
                  type="button"
                  aria-pressed={sourceKind === 'asset'}
                  data-testid="extract-src-asset"
                  className="cms-segmented-btn justify-center px-1.5"
                  onClick={() => setSourceKind('asset')}
                >
                  <FolderOpen size={13} className="shrink-0" aria-hidden="true" />
                  <span className="truncate">媒资资产库</span>
                </button>
                <button
                  type="button"
                  aria-pressed={sourceKind === 'gdrive'}
                  data-testid="extract-src-gdrive"
                  className="cms-segmented-btn justify-center px-1.5"
                  onClick={() => setSourceKind('gdrive')}
                >
                  <HardDrive size={13} className="shrink-0" aria-hidden="true" />
                  <span className="truncate">Google Drive</span>
                </button>
              </div>
            </div>

            <div className="space-y-1">
              <label htmlFor="ex-title" className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>采集任务名称（可选，如剧集/角色名）</label>
              <input
                id="ex-title"
                type="text"
                className="cms-input text-xs"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="例如：第 1 集 · 主角对话片段"
              />
            </div>

            {/* Source Input Body */}
            {sourceKind === 'upload' && (
              <div className="cms-card-inset space-y-2.5 p-3">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor="ex-file-input" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    选择视频或音频（MP4/MOV/MKV/WEBM/WAV/MP3…）
                  </label>
                  {rawFile && (
                    <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {fmtSize(rawFile.size)}
                    </span>
                  )}
                </div>
                <input
                  id="ex-file-input"
                  type="file"
                  accept="video/*,audio/*,.mkv,.mov,.m4a,.flac,.ogg,.opus"
                  onChange={handleLocalFileChange}
                  className="block w-full text-xs"
                  style={{ color: 'var(--text-secondary)' }}
                />

                {previewUrl && (
                  <div className="space-y-2">
                    {previewIsVideo ? (
                      <video
                        ref={(el) => { mediaPreviewRef.current = el; }}
                        src={previewUrl}
                        controls
                        className="max-h-44 w-full rounded-lg bg-black"
                      />
                    ) : (
                      <audio
                        ref={(el) => { mediaPreviewRef.current = el; }}
                        src={previewUrl}
                        controls
                        className="w-full"
                      />
                    )}
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => handleMarkTime('start')}>
                        设为起点
                      </button>
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => handleMarkTime('end')}>
                        设为终点
                      </button>
                      {canUseBrowserExtract && (
                        <button
                          type="button"
                          className={`cms-btn cms-btn-sm ${needsBrowserExtractWarn ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
                          disabled={browserExtracting}
                          data-testid="extract-browser-wav-btn"
                          onClick={() => void handleBrowserExtractAudio()}
                        >
                          {browserExtracting
                            ? <Loader2 size={12} className="animate-spin" aria-hidden="true" />
                            : <Wand2 size={12} aria-hidden="true" />}
                          <span>{extractedWavFile ? '重新本地抽音' : '浏览器本地提取轻量音轨'}</span>
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {needsBrowserExtractWarn && (
                  <p className="m-0 text-[11px]" style={{ color: 'var(--warning-text)' }}>
                    该视频体积较大（&gt;85MB），建议先点击「浏览器本地提取轻量音轨」把视频转为几 MB 的纯音频再上传，或改用「Google Drive」直读。
                  </p>
                )}
                {extractInfo && (
                  <div className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px]" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)' }}>
                    <Check size={12} className="shrink-0" aria-hidden="true" />
                    <span>{extractInfo}</span>
                  </div>
                )}
              </div>
            )}

            {sourceKind === 'asset' && (
              <div className="cms-card-inset space-y-2.5 p-3">
                <label htmlFor="ex-asset-select" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  从媒资资产库选择视频或音频
                </label>
                <select
                  id="ex-asset-select"
                  className="cms-select text-xs"
                  value={sourceAssetId}
                  onChange={(e) => setSourceAssetId(e.target.value)}
                >
                  <option value="">请选择视频或音频资产…</option>
                  {mediaAssets.map((a) => (
                    <option key={a.id} value={a.id}>
                      [{a.kind === 'video' ? '视频' : '音频'}] {a.title || a.filename} ({fmtSize(a.size_bytes)})
                    </option>
                  ))}
                </select>
                {selectedAsset && (
                  <div className="space-y-2">
                    {selectedAsset.kind === 'video' ? (
                      <video
                        ref={(el) => { mediaPreviewRef.current = el; }}
                        src={selectedAsset.content_url}
                        controls
                        className="max-h-44 w-full rounded-lg bg-black"
                      />
                    ) : (
                      <audio
                        ref={(el) => { mediaPreviewRef.current = el; }}
                        src={selectedAsset.content_url}
                        controls
                        className="w-full"
                      />
                    )}
                    <div className="flex flex-wrap gap-1.5">
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => handleMarkTime('start')}>
                        当前时间设为起点
                      </button>
                      <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => handleMarkTime('end')}>
                        当前时间设为终点
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            {sourceKind === 'gdrive' && (
              <div className="cms-card-inset space-y-2 p-3">
                <label htmlFor="ex-gdrive-path" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  Colab Google Drive 相对路径（突破 100MB 限制，支持整集 MKV/MP4）
                </label>
                <input
                  id="ex-gdrive-path"
                  type="text"
                  className="cms-input font-mono-data text-xs"
                  value={gdriveRelpath}
                  onChange={(e) => setGdriveRelpath(e.target.value)}
                  placeholder="ColabStudio/workspace/media/sample_dialogue.mp4"
                />
                <p className="m-0 text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                  将大体积原片上传至 Google Drive 后填相对路径，Colab GPU 直接本机抽音并分离人声，零流量经过 VPS。搭配下方起止秒数可只处理精彩对白段。
                </p>
              </div>
            )}

            {/* Time Range */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label htmlFor="ex-start" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>起点秒数（可选）</label>
                <input
                  id="ex-start"
                  type="number"
                  min={0}
                  step={0.1}
                  className="cms-input font-mono-data text-xs"
                  value={startSec}
                  onChange={(e) => updateTrimBound('start', e.target.value)}
                  placeholder="0.0"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="ex-end" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>终点秒数（可选）</label>
                <input
                  id="ex-end"
                  type="number"
                  min={0}
                  step={0.1}
                  className="cms-input font-mono-data text-xs"
                  value={endSec}
                  onChange={(e) => updateTrimBound('end', e.target.value)}
                  placeholder="留空处理至结尾"
                />
              </div>
            </div>

            {/* Separation Mode + Dereverb */}
            <div className="cms-card-inset space-y-2.5 p-3">
              <div className="space-y-1">
                <label htmlFor="ex-sep-mode" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                  背景音剥离与分离引擎（免 HF Token）
                </label>
                <select
                  id="ex-sep-mode"
                  data-testid="extract-separation-select"
                  className="cms-select text-xs"
                  value={separationMode}
                  onChange={(e) => setSeparationMode(e.target.value as VoiceExtractSeparationMode)}
                >
                  <option value="studio">影视级 BS-RoFormer（默认 · 强配乐/影视音效首选）</option>
                  <option value="fast">Demucs 快速档（htdemucs · 均衡速度与纯净度）</option>
                  <option value="none">仅基础降噪 + 声纹切分（适合播客/访谈原声）</option>
                  <option value="local_trim">无 GPU 本地 FFmpeg 裁切 + 降噪（免开 Colab GPU）</option>
                </select>
              </div>
              {separationMode === 'studio' && (
                <label className="flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
                  <input
                    type="checkbox"
                    className="cms-checkbox"
                    checked={dereverb}
                    onChange={(e) => setDereverb(e.target.checked)}
                  />
                  <span>串联 UVR 去混响 / 去回声（消除影视大空间混响）</span>
                </label>
              )}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <label htmlFor="ex-lang" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>对白语种</label>
                  <select id="ex-lang" className="cms-select text-xs" value={language} onChange={(e) => setLanguage(e.target.value)}>
                    {LANGUAGES.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
                  </select>
                </div>
                <div className="space-y-1">
                  <label htmlFor="ex-spk" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>说话人数</label>
                  <select id="ex-spk" className="cms-select text-xs" value={numSpeakers} onChange={(e) => setNumSpeakers(e.target.value)}>
                    <option value="0">自动聚类识别</option>
                    <option value="1">1 人独白</option>
                    <option value="2">2 人对话</option>
                    <option value="3">3 人场景</option>
                    <option value="4">4 人场景</option>
                    <option value="5">5 人群像</option>
                    <option value="6">6 人群像</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Target Speaker Voiceprint Anchor (Optional) */}
            {separationMode !== 'local_trim' && (
              <div className="cms-card-inset space-y-2 p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    <Crosshair size={13} aria-hidden="true" />
                    <span>目标声纹锚点（可选 · 跨集自动追踪同一角色）</span>
                  </span>
                </div>
                <select
                  aria-label="选择已有音色作为声纹锚点"
                  className="cms-select text-xs"
                  value={anchorVoiceId}
                  onChange={(e) => {
                    setAnchorVoiceId(e.target.value);
                    if (e.target.value) setAnchorFile(null);
                  }}
                >
                  <option value="">不预置锚点（先全片聚类后手动挑选角色）</option>
                  {voices
                    .filter((v) => v.reference_asset_id || v.preview_asset_id)
                    .map((v) => (
                      <option key={v.id} value={v.id}>{v.name} ({v.id})</option>
                    ))}
                </select>
                <div className="flex items-center gap-2">
                  <input
                    type="file"
                    accept="audio/*"
                    aria-label="或上传 2-10 秒目标角色参考音频作为声纹锚点"
                    onChange={(e) => {
                      const af = e.target.files?.[0] ?? null;
                      setAnchorFile(af);
                      if (af) setAnchorVoiceId('');
                    }}
                    className="block min-w-0 flex-1 text-xs"
                    style={{ color: 'var(--text-secondary)' }}
                  />
                  {anchorFile && (
                    <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => setAnchorFile(null)}>
                      清除
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Runtime selector */}
            {separationMode !== 'local_trim' && readyTtsRuntimes.length > 0 && (
              <div className="space-y-1">
                <label htmlFor="ex-rt" className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>执行 GPU 实例（复用现有 TTS 实例）</label>
                <select id="ex-rt" className="cms-select text-xs" value={runtimeId} onChange={(e) => setRuntimeId(e.target.value)}>
                  <option value="">自动路由至就绪 TTS 实例 ({readyTtsRuntimes[0].gpu_type})</option>
                  {readyTtsRuntimes.map((rt) => (
                    <option key={rt.id} value={rt.id}>{rt.label || rt.id} ({rt.gpu_type})</option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="submit"
              className="cms-btn cms-btn-primary min-h-[42px]"
              data-testid="extract-submit-btn"
              disabled={submitting || isViewer || browserExtracting}
            >
              {submitting
                ? <><Loader2 size={15} className="animate-spin" aria-hidden="true" /><span>正在提交采集任务…</span></>
                : <><Sparkles size={15} aria-hidden="true" /><span>{separationMode === 'local_trim' ? '在 VPS 本地裁切降噪' : '开始分离人声与聚类角色'}</span></>}
            </button>
          </form>
        </div>
      </section>

      {/* Right 7/12: Speaker Curation, Audition, Rematch & Commit Tray */}
      <section className="cms-tray flex min-w-0 flex-col lg:col-span-7">
        <div className="cms-tray-header flex-wrap gap-2">
          <span className="inline-flex items-center gap-2">
            <AudioLines size={15} strokeWidth={1.85} aria-hidden="true" />
            <span>角色筛选、试听与干声入库</span>
            {activeJob && (
              <span className={`cms-badge font-mono-data ${
                activeJob.status === 'succeeded' ? 'cms-badge-success'
                  : activeJob.status === 'failed' ? 'cms-badge-danger'
                    : activeJob.status === 'canceled' ? 'cms-badge-neutral'
                      : 'cms-badge-info'
              }`}>
                {STAGE_LABELS[activeJob.status]} · {Math.round(activeJob.progress)}%
              </span>
            )}
          </span>
          {allJobs.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <select
                aria-label="切换历史采集任务"
                className="cms-select max-w-[200px] text-xs"
                style={{ minBlockSize: 30, paddingBlock: 2 }}
                value={activeJob?.id ?? ''}
                onChange={(e) => setSelectedJobId(e.target.value)}
              >
                {allJobs.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.title || j.source_label} [{STAGE_LABELS[j.status]}]
                  </option>
                ))}
              </select>
              {activeJob && activeIsInFlight && !isViewer && (
                <button
                  type="button"
                  className="cms-btn cms-btn-danger-outline cms-btn-sm"
                  disabled={cancelingId === activeJob.id}
                  onClick={() => void handleCancelJob(activeJob.id)}
                >
                  <Square size={12} aria-hidden="true" /><span>停止</span>
                </button>
              )}
              {activeJob && !activeIsInFlight && !isViewer && (
                <button
                  type="button"
                  className="cms-btn cms-btn-ghost cms-btn-sm"
                  aria-label="删除此采集任务"
                  onClick={() => setDeleteTarget(activeJob)}
                >
                  <Trash2 size={13} aria-hidden="true" />
                </button>
              )}
            </div>
          )}
        </div>

        <div className="cms-tray-inner flex flex-1 flex-col gap-4">
          {!activeJob ? (
            <div className="cms-card-inset flex min-h-[340px] flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
              <Film size={28} strokeWidth={1.5} style={{ color: 'var(--text-secondary)' }} aria-hidden="true" />
              <p className="m-0 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                从复杂多人视频 / 影视片段中精准采集目标角色干声
              </p>
              <p className="m-0 max-w-md text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                自动剥离影视背景配乐与混响、按角色聚类并多语种转写台词；支持以任意一句为声纹锚点全片捞取同一角色，一键拼合为 6–15s 克隆音色入库，或跨集累积导出至 LoRA 微调训练集。
              </p>
            </div>
          ) : (
            <>
              {/* Active Progress / Error Banner */}
              {(activeIsInFlight || activeJob.status === 'failed') && (
                <div className="cms-card-inset space-y-2.5 p-3.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {activeIsInFlight && <Loader2 size={14} className="animate-spin" style={{ color: 'var(--accent)' }} aria-hidden="true" />}
                      <span>{activeJob.title} — {STAGE_LABELS[activeJob.status]}</span>
                    </span>
                    <span className="font-mono-data" style={{ color: 'var(--text-secondary)' }}>
                      {Math.round(activeJob.progress)}%
                    </span>
                  </div>
                  <progress
                    className={`cms-progress ${activeJob.status === 'failed' ? 'cms-progress-danger' : ''}`}
                    max={100}
                    value={Math.round(activeJob.progress)}
                  />
                  {activeJob.error_message && (
                    <div className="break-words" style={{ color: 'var(--danger-text)' }}>
                      {activeJob.error_message}
                    </div>
                  )}
                  {activeJob.logs_tail && (
                    <pre className="cms-terminal max-h-36 overflow-auto rounded-lg p-2.5 text-[11px]">{activeJob.logs_tail}</pre>
                  )}
                </div>
              )}

              {/* Completed Results Workbench */}
              {activeJob.status === 'succeeded' && (
                <>
                  {/* Meta & Isolated Vocals Bar */}
                  <div className="cms-card-inset space-y-2.5 p-3">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="cms-badge cms-badge-info font-mono-data">{activeJob.separation_engine || activeJob.separation_mode}</span>
                      {activeJob.embedding_engine && activeJob.embedding_engine !== 'none' && (
                        <span className="cms-badge cms-badge-neutral font-mono-data">{activeJob.embedding_engine}</span>
                      )}
                      <span className="cms-badge cms-badge-neutral font-mono-data">
                        语种: {(activeJob.detected_language || activeJob.language).toUpperCase()}
                      </span>
                      <span className="cms-badge cms-badge-neutral font-mono-data">
                        {activeJob.speakers.length} 角色 · {activeJob.segments.length} 句 · {activeJob.duration_sec.toFixed(1)}s
                      </span>
                    </div>
                    {activeJob.vocals_url && (
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>去背景音后的完整纯人声轨试听：</span>
                        <audio controls preload="none" src={activeJob.vocals_url} className="h-9 w-full" />
                      </div>
                    )}
                  </div>

                  {/* Speaker Cluster Cards */}
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                        识别到的角色（点击筛选或一键选中该角色纯净句）
                      </span>
                      {speakerFilter !== 'all' && (
                        <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => setSpeakerFilter('all')}>
                          显示全部角色
                        </button>
                      )}
                    </div>
                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                      {activeJob.speakers.map((spk) => {
                        const isFiltered = speakerFilter === spk.speaker_id;
                        const sampleSeg = activeJob.segments.find((s) => s.id === spk.sample_segment_id);
                        return (
                          <div
                            key={spk.speaker_id}
                            data-testid={`extract-speaker-card-${spk.speaker_id}`}
                            className="flex flex-col gap-2 rounded-xl border p-3 transition-colors"
                            style={{
                              backgroundColor: isFiltered ? 'var(--accent-soft-bg)' : 'var(--bg-subtle)',
                              borderColor: isFiltered ? 'var(--accent)' : 'var(--border-subtle)',
                            }}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <button
                                type="button"
                                className="min-w-0 cursor-pointer border-0 bg-transparent p-0 text-left"
                                onClick={() => setSpeakerFilter(isFiltered ? 'all' : spk.speaker_id)}
                              >
                                <div className="flex items-center gap-1.5">
                                  <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{spk.label}</span>
                                  <span className="font-mono-data text-[10px]" style={{ color: 'var(--text-muted)' }}>{spk.speaker_id}</span>
                                </div>
                                <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono-data text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                                  <span>{spk.segment_count} 句</span>
                                  <span>·</span>
                                  <span>{spk.total_duration_sec.toFixed(1)}s</span>
                                  <span>·</span>
                                  <span>纯净 {spk.avg_quality_score}</span>
                                  {spk.avg_anchor_similarity != null && (
                                    <span className="cms-badge cms-badge-info text-[10px]">
                                      匹配 {Math.round(spk.avg_anchor_similarity * 100)}%
                                    </span>
                                  )}
                                </div>
                              </button>
                              <div className="flex shrink-0 items-center gap-1">
                                {sampleSeg && (
                                  <button
                                    type="button"
                                    className="cms-btn cms-btn-ghost cms-btn-sm"
                                    title="试听该角色最纯净代表句"
                                    onClick={() => setAuditionSegId((cur) => (cur === sampleSeg.id ? null : sampleSeg.id))}
                                  >
                                    <Volume2 size={13} aria-hidden="true" />
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="cms-btn cms-btn-secondary cms-btn-sm"
                                  data-testid={`extract-select-speaker-${spk.speaker_id}`}
                                  onClick={() => selectCleanBySpeaker(spk.speaker_id)}
                                >
                                  <CheckSquare size={12} aria-hidden="true" /><span>全选纯净句</span>
                                </button>
                              </div>
                            </div>
                            {spk.sample_text && (
                              <p className="m-0 line-clamp-1 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                                “{spk.sample_text}”
                              </p>
                            )}
                            {sampleSeg && auditionSegId === sampleSeg.id && (
                              <audio controls autoPlay src={sampleSeg.audio_url} className="h-8 w-full" />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Anchor Similarity Filter Bar */}
                  {activeJob.has_anchor && (
                    <div className="cms-card-inset flex flex-wrap items-center justify-between gap-2.5 p-3 text-xs">
                      <div className="flex min-w-0 flex-1 items-center gap-2.5">
                        <Crosshair size={14} style={{ color: 'var(--accent)' }} className="shrink-0" aria-hidden="true" />
                        <label htmlFor="ex-sim-thresh" className="shrink-0 font-medium" style={{ color: 'var(--text-primary)' }}>
                          声纹相似度阈值：{Math.round(simThreshold * 100)}%
                        </label>
                        <input
                          id="ex-sim-thresh"
                          type="range"
                          min={0.4}
                          max={0.95}
                          step={0.02}
                          className="min-w-[80px] flex-1 accent-[var(--accent)]"
                          value={simThreshold}
                          onChange={(e) => setSimThreshold(Number(e.target.value))}
                        />
                      </div>
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                        data-testid="extract-select-by-sim-btn"
                        onClick={selectBySimilarityThreshold}
                      >
                        一键勾选全部达标句
                      </button>
                    </div>
                  )}

                  {/* Segment List */}
                  <div className="max-h-[380px] space-y-2 overflow-y-auto pr-1" data-testid="extract-segments-list">
                    {visibleSegments.map((seg) => {
                      const checked = selectedSegIds.includes(seg.id);
                      const textVal = textOverrides[seg.id] ?? seg.text;
                      const qBadge = seg.quality_score >= 85
                        ? 'cms-badge-success'
                        : seg.quality_score >= 70
                          ? 'cms-badge-info'
                          : 'cms-badge-warning';
                      return (
                        <div
                          key={seg.id}
                          data-testid={`extract-segment-${seg.id}`}
                          className="space-y-2 rounded-xl border p-3 text-xs transition-colors"
                          style={{
                            backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-surface)',
                            borderColor: checked ? 'var(--accent)' : 'var(--border-subtle)',
                          }}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <label className="flex cursor-pointer items-center gap-2">
                              <input
                                type="checkbox"
                                className="cms-checkbox"
                                checked={checked}
                                onChange={() => toggleSeg(seg.id)}
                              />
                              <span className="cms-badge cms-badge-neutral font-mono-data">{seg.speaker_id}</span>
                              <span className="font-mono-data text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                                {fmtClock(seg.start_sec)} – {fmtClock(seg.end_sec)} ({seg.duration_sec.toFixed(1)}s)
                              </span>
                            </label>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className={`cms-badge font-mono-data ${qBadge}`}>
                                纯净 {seg.quality_score}
                              </span>
                              {seg.suspected_overlap && (
                                <span className="cms-badge cms-badge-warning">疑似重叠/噪声</span>
                              )}
                              {seg.anchor_similarity != null && (
                                <span className={`cms-badge font-mono-data ${seg.anchor_similarity >= simThreshold ? 'cms-badge-success' : 'cms-badge-neutral'}`}>
                                  声纹 {Math.round(seg.anchor_similarity * 100)}%
                                </span>
                              )}
                              {activeJob.embedding_engine !== 'none' && !isViewer && (
                                <button
                                  type="button"
                                  className="cms-btn cms-btn-ghost cms-btn-sm"
                                  style={{ minBlockSize: 24, padding: '2px 8px' }}
                                  data-testid={`extract-rematch-${seg.id}`}
                                  disabled={rematchingId === seg.id}
                                  onClick={() => void handleRematchSegment(seg.id)}
                                  title="零 GPU 毫秒级重算全片与本句的声纹相似度"
                                >
                                  {rematchingId === seg.id
                                    ? <Loader2 size={11} className="animate-spin" aria-hidden="true" />
                                    : <Crosshair size={11} aria-hidden="true" />}
                                  <span>设为锚点重筛</span>
                                </button>
                              )}
                            </div>
                          </div>

                          <audio controls preload="none" src={seg.audio_url} className="h-8 w-full" />

                          <input
                            type="text"
                            aria-label={`编辑 ${seg.id} 转写字幕`}
                            className="cms-input text-xs"
                            value={textVal}
                            onChange={(e) => setTextOverrides((prev) => ({ ...prev, [seg.id]: e.target.value }))}
                            placeholder="输入或校对该句准确台词（显著提升 ICL 克隆与 LoRA 效果）…"
                          />
                        </div>
                      );
                    })}
                  </div>

                  {/* Sticky Bottom Commit Bar */}
                  <div className="cms-card-inset space-y-3 p-3.5" data-testid="extract-commit-bar">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                        已勾选 <span className="font-mono-data">{selectedSegIds.length}</span> 段干声 · 共{' '}
                        <span className="font-mono-data">{selectedTotalDur.toFixed(1)}s</span>
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          className="cms-btn cms-btn-ghost cms-btn-sm"
                          onClick={() => setSelectedSegIds(visibleSegments.filter((s) => !s.suspected_overlap).map((s) => s.id))}
                        >
                          全选可见纯净句
                        </button>
                        {selectedSegIds.length > 0 && (
                          <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm" onClick={() => setSelectedSegIds([])}>
                            清空勾选
                          </button>
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                      <div className="space-y-1">
                        <label htmlFor="ex-commit-name" className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>新音色名称</label>
                        <input
                          id="ex-commit-name"
                          type="text"
                          className="cms-input text-xs"
                          value={voiceName}
                          onChange={(e) => setVoiceName(e.target.value)}
                          placeholder="例如：男主角-低沉干声"
                        />
                      </div>
                      <div className="space-y-1">
                        <label htmlFor="ex-commit-target" className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>或追加/更新已有音色</label>
                        <select
                          id="ex-commit-target"
                          className="cms-select text-xs"
                          value={targetVoiceId}
                          onChange={(e) => setTargetVoiceId(e.target.value)}
                        >
                          <option value="">新建专属音色 (voc_*)</option>
                          {voices.map((v) => (
                            <option key={v.id} value={v.id}>{v.name} ({v.id})</option>
                          ))}
                        </select>
                      </div>
                      <div className="space-y-1">
                        <label htmlFor="ex-commit-model" className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>默认绑定 TTS 引擎</label>
                        <select
                          id="ex-commit-model"
                          className="cms-select text-xs"
                          value={commitModelId}
                          onChange={(e) => setCommitModelId(e.target.value)}
                        >
                          <option value="qwen3-tts">Qwen3-TTS (多语种+LoRA)</option>
                          <option value="voxcpm2">VoxCPM2 (48kHz+LoRA)</option>
                          <option value="omnivoice">OmniVoice (600+ 语种)</option>
                        </select>
                      </div>
                    </div>

                    <label className="flex cursor-pointer items-center gap-2 text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                      <input
                        type="checkbox"
                        className="cms-checkbox"
                        checked={includeFullVocals}
                        onChange={(e) => setIncludeFullVocals(e.target.checked)}
                      />
                      <span>点击「仅保存至资产库」时一并保存完整去背景人声轨</span>
                    </label>

                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        className="cms-btn cms-btn-primary cms-btn-sm flex-1"
                        data-testid="extract-commit-clone-btn"
                        disabled={Boolean(committingAction) || isViewer || selectedSegIds.length === 0}
                        onClick={() => void handleCommit('create_cloned_voice')}
                      >
                        {committingAction === 'create_cloned_voice'
                          ? <Loader2 size={13} className="animate-spin" aria-hidden="true" />
                          : <Mic size={13} aria-hidden="true" />}
                        <span>一键拼合克隆入库 (voc_*)</span>
                      </button>
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm flex-1"
                        data-testid="extract-commit-lora-btn"
                        disabled={Boolean(committingAction) || isViewer || selectedSegIds.length === 0}
                        onClick={() => void handleCommit('export_lora_dataset')}
                      >
                        {committingAction === 'export_lora_dataset'
                          ? <Loader2 size={13} className="animate-spin" aria-hidden="true" />
                          : <Cpu size={13} aria-hidden="true" />}
                        <span>导出干声 → 追加至 LoRA 微调</span>
                      </button>
                      <button
                        type="button"
                        className="cms-btn cms-btn-ghost cms-btn-sm"
                        data-testid="extract-commit-assets-btn"
                        disabled={Boolean(committingAction) || isViewer || (selectedSegIds.length === 0 && !includeFullVocals)}
                        onClick={() => void handleCommit('save_clips_only')}
                      >
                        <BookmarkPlus size={13} aria-hidden="true" />
                        <span>仅存资产库</span>
                      </button>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </section>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="删除采集记录与缓存切片？"
        confirmLabel="确认删除"
        variant="danger"
        busy={deleting}
        onClose={() => setDeleteTarget(null)}
        onConfirm={() => void handleConfirmDelete()}
      >
        删除采集任务「<strong>{deleteTarget?.title || deleteTarget?.source_label}</strong>」将移除其临时切片缓存（已导出至媒资库或音色库的资产不受影响）。
      </ConfirmDialog>
    </div>
  );
}
