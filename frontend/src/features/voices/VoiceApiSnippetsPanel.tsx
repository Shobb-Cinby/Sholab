import { useState } from 'react';
import { Check, Code2, Copy } from 'lucide-react';
import type { VoiceProfileDTO } from '../../types/api';

export interface VoiceApiSnippetsPanelProps {
  baseUrl: string;
  sampleVoice?: VoiceProfileDTO | null;
}

export function VoiceApiSnippetsPanel({ baseUrl, sampleVoice }: VoiceApiSnippetsPanelProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const voiceArg = sampleVoice?.id ?? 'Ryan';
  const origin = (baseUrl || window.location.origin).replace(/\/+$/, '');

  const snippets = [
    {
      id: 'openai-py',
      title: '1. Python OpenAI SDK — 多语种原生 / 音色库 (voc_*) 配音',
      desc: '直接传入原生音色名或保存的克隆/LoRA 音色 ID（voc_*），网关自动挂载对应参考声纹与 LoRA 权重。',
      code: `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/v1",
    api_key="sk-colab-YOUR_API_KEY",
)

# 支持 en / es / de / fr / pt / zh / ja / ko 等多语种
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts",
    voice="${voiceArg}",
    input="¡Hola! Bienvenidos al estudio de doblaje multilingüe.",
    response_format="mp3",
    speed=1.0,
    extra_body={
        "language": "es",
        "instruct": "Warm, articulate broadcast narration",
    },
) as resp:
    resp.stream_to_file("dub_es.mp3")`,
    },
    {
      id: 'clone-curl',
      title: '2. cURL — 跨语种零样本声音克隆 (/v1/audio/clone)',
      desc: '上传 3–15 秒人声参考文件并附带 reference_text 启用 ICL 高保真跨语种克隆。',
      code: `curl -X POST "${origin}/v1/audio/clone" \\
  -H "Authorization: Bearer sk-colab-YOUR_API_KEY" \\
  -F "model=voxcpm2" \\
  -F "language=de" \\
  -F "reference_audio=@speaker_ref.wav" \\
  -F "reference_text=This is the exact transcript spoken in the reference clip." \\
  -F "input=Guten Tag! Dies ist eine geklonte Stimme in Studioqualität." \\
  -F "response_format=wav" \\
  --output cloned_de.wav`,
    },
    {
      id: 'design-curl',
      title: '3. cURL — 自然语言文生音色 (/v1/audio/design)',
      desc: '无需参考音频，用自然语言描述目标人设即可直接生成多语种语音。',
      code: `curl -X POST "${origin}/v1/audio/design" \\
  -H "Authorization: Bearer sk-colab-YOUR_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "qwen3-tts",
    "language": "fr",
    "voice_description": "Expressive French female cinema narrator, warm soft Parisian tone",
    "input": "Bonsoir à tous, découvrons notre nouvelle voix synthétisée.",
    "speed": 1.0,
    "response_format": "mp3"
  }' --output designed_fr.mp3`,
    },
    {
      id: 'voices-curl',
      title: '4. 查询可用多语种原生音色与自定义音色库 (/v1/audio/voices)',
      desc: '只读零配额消耗，返回所有原生音色及已保存的 voc_* 音色清单。',
      code: `curl "${origin}/v1/audio/voices?language=pt" \\
  -H "Authorization: Bearer sk-colab-YOUR_API_KEY"`,
    },
  ];

  const handleCopy = (id: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((p) => (p === id ? null : p)), 1800);
    });
  };

  return (
    <section className="cms-tray min-w-0" data-testid="voice-api-snippets">
      <div className="cms-tray-header">
        <span className="inline-flex items-center gap-2">
          <Code2 size={15} strokeWidth={1.85} aria-hidden="true" />
          <span>OpenAI 兼容语音 API 接入速查</span>
        </span>
      </div>
      <div className="cms-tray-inner grid grid-cols-1 gap-4 lg:grid-cols-2">
        {snippets.map((item) => (
          <article key={item.id} className="cms-card-inset flex min-w-0 flex-col gap-2.5 p-4">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="m-0 text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{item.title}</h3>
                <p className="m-0 mt-0.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>{item.desc}</p>
              </div>
              <button
                type="button"
                className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                onClick={() => handleCopy(item.id, item.code)}
              >
                {copiedId === item.id ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
                <span>{copiedId === item.id ? '已复制' : '复制'}</span>
              </button>
            </div>
            <pre className="font-mono-data m-0 overflow-x-auto rounded-lg p-3 text-[11px] leading-relaxed" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}>
              {item.code}
            </pre>
          </article>
        ))}
      </div>
    </section>
  );
}
