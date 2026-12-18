import { useEffect, useMemo, useState } from 'react';
import { BookmarkPlus, Code2, Cpu, Mic, Rocket, Scissors, Volume2, Workflow } from 'lucide-react';
import type {
  CatalogResponseDTO, RuntimeDTO, StudioAssetDTO,
  VoiceCatalogResponseDTO, VoiceExtractJobDTO, VoiceFinetuneJobDTO, VoiceProfileDTO,
} from '../../types/api';
import { VoiceApiSnippetsPanel } from './VoiceApiSnippetsPanel';
import { VoiceBankPanel } from './VoiceBankPanel';
import { VoiceDubbingBench } from './VoiceDubbingBench';
import { VoiceExtractPanel } from './VoiceExtractPanel';
import { VoiceFinetunePanel } from './VoiceFinetunePanel';

export type VoiceStudioTab = 'bench' | 'extract' | 'bank' | 'finetune' | 'api';

export interface VoiceStudioViewProps {
  initialTab?: VoiceStudioTab;
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  voiceCatalog: VoiceCatalogResponseDTO | null;
  finetuneJobs: VoiceFinetuneJobDTO[];
  extractJobs: VoiceExtractJobDTO[];
  audioAssets: StudioAssetDTO[];
  mediaAssets: StudioAssetDTO[];
  publicBaseUrl: string;
  isViewer: boolean;
  canLaunch?: boolean;
  onTabChange?: (next: VoiceStudioTab) => void;
  onVoicesChanged: () => void | Promise<void>;
  onAssetsChanged: () => void;
  onLaunchTtsRuntime: (modelId?: string) => void;
  onOpenVoiceWorkflows: () => void;
  onNotify: (kind: 'success' | 'error' | 'info' | 'warning', message: string) => void;
}

const TABS: ReadonlyArray<{ id: VoiceStudioTab; label: string; Icon: typeof Mic }> = [
  { id: 'bench', label: '配音 / 克隆 / 文生音色', Icon: Mic },
  { id: 'extract', label: '影视 / 多人采集', Icon: Scissors },
  { id: 'bank', label: '我的音色库', Icon: BookmarkPlus },
  { id: 'finetune', label: 'LoRA 音色微调', Icon: Cpu },
  { id: 'api', label: 'API 接入速查', Icon: Code2 },
];

export function VoiceStudioView({
  initialTab = 'bench',
  runtimes, catalog, voiceCatalog, finetuneJobs, extractJobs, audioAssets, mediaAssets,
  publicBaseUrl, isViewer, canLaunch = true, onTabChange, onVoicesChanged, onAssetsChanged,
  onLaunchTtsRuntime, onOpenVoiceWorkflows, onNotify,
}: VoiceStudioViewProps) {
  const [tab, setTabState] = useState<VoiceStudioTab>(initialTab);
  const [focusedVoiceId, setFocusedVoiceId] = useState<string | null>(null);
  const [pendingLoraSamples, setPendingLoraSamples] = useState<
    Array<{ asset_id: string; title: string; text: string }>
  >([]);

  useEffect(() => {
    if (initialTab && initialTab !== tab) setTabState(initialTab);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialTab]);

  const setTab = (next: VoiceStudioTab) => {
    setTabState(next);
    onTabChange?.(next);
  };

  const readyTtsCount = useMemo(
    () => runtimes.filter((r) => r.status === 'ready' && (r.tts_local_port != null || r.models.some((m) => m.includes('tts') || m.includes('voxcpm') || m.includes('kokoro') || m.includes('omnivoice')))).length,
    [runtimes],
  );
  const customVoices = useMemo(() => voiceCatalog?.custom_voices ?? [], [voiceCatalog]);
  const readyLoraCount = useMemo(() => customVoices.filter((v) => v.lora_status === 'ready').length, [customVoices]);
  const activeFinetuneCount = useMemo(
    () => finetuneJobs.filter((j) => ['queued', 'preparing', 'training', 'uploading'].includes(j.status)).length,
    [finetuneJobs],
  );

  const handleVoiceCreated = (v: VoiceProfileDTO) => {
    setFocusedVoiceId(v.id);
    void onVoicesChanged();
  };

  return (
    <div className="space-y-6" data-testid="voice-studio-page">
      {/* Top KPI Summary Strip + Quick Actions */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className={`cms-badge font-mono-data ${readyTtsCount > 0 ? 'cms-badge-success' : 'cms-badge-warning'}`}>
            <Volume2 size={12} aria-hidden="true" />
            <span>{readyTtsCount} 台 TTS 实例就绪</span>
          </span>
          <span className="cms-badge cms-badge-neutral font-mono-data">
            {customVoices.length} 个持久音色
          </span>
          <span className="cms-badge cms-badge-neutral font-mono-data">
            {readyLoraCount} 个 LoRA 权重
          </span>
          {activeFinetuneCount > 0 && (
            <span className="cms-badge cms-badge-info font-mono-data">
              {activeFinetuneCount} 个微调训练中
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={onOpenVoiceWorkflows}>
            <Workflow size={13} aria-hidden="true" />
            <span>语音工作流模板</span>
          </button>
          {canLaunch && (
            <button type="button" className="cms-btn cms-btn-primary cms-btn-sm" onClick={() => onLaunchTtsRuntime('qwen3-tts')}>
              <Rocket size={13} aria-hidden="true" />
              <span>启动多语种 TTS 实例</span>
            </button>
          )}
        </div>
      </div>

      {/* Section Switcher */}
      <div role="tablist" aria-label="语音工坊分区" className="cms-segmented grid w-full grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
        {TABS.map(({ id, label, Icon }) => {
          const active = tab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`voice-tab-${id}`}
              className="cms-segmented-btn min-w-0 justify-center px-2"
              onClick={() => setTab(id)}
            >
              <Icon size={14} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />
              <span className="truncate">{label}</span>
            </button>
          );
        })}
      </div>

      {tab === 'bench' && (
        <VoiceDubbingBench
          runtimes={runtimes}
          catalog={catalog}
          voiceCatalog={voiceCatalog}
          audioAssets={audioAssets}
          initialVoiceId={focusedVoiceId}
          isViewer={isViewer}
          canLaunch={canLaunch}
          onVoiceCreated={handleVoiceCreated}
          onAssetCreated={onAssetsChanged}
          onOpenExtract={() => setTab('extract')}
          onLaunchTtsRuntime={onLaunchTtsRuntime}
          onNotify={onNotify}
        />
      )}

      {tab === 'extract' && (
        <VoiceExtractPanel
          jobs={extractJobs}
          voices={customVoices}
          runtimes={runtimes}
          mediaAssets={mediaAssets}
          isViewer={isViewer}
          canLaunch={canLaunch}
          onJobsChanged={onVoicesChanged}
          onVoiceCreated={(v) => {
            setFocusedVoiceId(v.id);
            void onVoicesChanged();
            setTab('bench');
          }}
          onExportToLora={({ voiceId, samples }) => {
            if (voiceId) setFocusedVoiceId(voiceId);
            setPendingLoraSamples((prev) => {
              const seen = new Set(prev.map((x) => x.asset_id));
              const normalized = samples
                .filter((s) => !seen.has(s.asset_id))
                .map((s) => ({ asset_id: s.asset_id, title: s.title, text: s.text ?? '' }));
              return [...prev, ...normalized];
            });
            void onVoicesChanged();
            setTab('finetune');
          }}
          onAssetsChanged={onAssetsChanged}
          onLaunchTtsRuntime={onLaunchTtsRuntime}
          onNotify={onNotify}
        />
      )}

      {tab === 'bank' && (
        <VoiceBankPanel
          voices={customVoices}
          audioAssets={audioAssets}
          isViewer={isViewer}
          onChanged={onVoicesChanged}
          onUseInBench={(vid) => { setFocusedVoiceId(vid); setTab('bench'); }}
          onStartFinetune={(vid) => { setFocusedVoiceId(vid); setTab('finetune'); }}
          onNotify={onNotify}
        />
      )}

      {tab === 'finetune' && (
        <VoiceFinetunePanel
          voices={customVoices}
          jobs={finetuneJobs}
          runtimes={runtimes}
          audioAssets={audioAssets}
          initialVoiceId={focusedVoiceId}
          incomingSamples={pendingLoraSamples}
          onConsumeIncomingSamples={() => setPendingLoraSamples([])}
          onOpenExtract={() => setTab('extract')}
          isViewer={isViewer}
          canLaunch={canLaunch}
          onChanged={onVoicesChanged}
          onLaunchTtsRuntime={onLaunchTtsRuntime}
          onNotify={onNotify}
        />
      )}

      {tab === 'api' && (
        <VoiceApiSnippetsPanel
          baseUrl={publicBaseUrl}
          sampleVoice={customVoices[0] ?? null}
        />
      )}
    </div>
  );
}
