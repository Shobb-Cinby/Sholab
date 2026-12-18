/**
 * Pure-browser Web Audio API extractor for converting large local video/audio files
 * into lightweight 24kHz mono 16-bit PCM WAV clips before upload, bypassing the
 * 90 MB / Cloudflare 100 MB request-body ceiling with zero external dependencies.
 */

export interface BrowserExtractOptions {
  startSec?: number | null;
  endSec?: number | null;
  sampleRate?: number;
  onStage?: (message: string) => void;
}

export interface BrowserExtractResult {
  file: File;
  durationSec: number;
  originalSizeBytes: number;
  wavSizeBytes: number;
}

const MAX_BROWSER_DECODE_BYTES = 256 * 1024 * 1024; // Guard browser RAM (decode expands PCM)
const MAX_BROWSER_EXTRACT_WINDOW_SEC = 1800; // 30 min max window (~55MB @ 16kHz / ~82MB @ 24kHz mono WAV < 100MB limit)

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

function encodeMonoPcm16Wav(samples: Float32Array, sampleRate: number): Blob {
  const byteLength = 44 + samples.length * 2;
  const buffer = new ArrayBuffer(byteLength);
  const view = new DataView(buffer);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export async function extractAudioWavInBrowser(
  inputFile: File,
  opts: BrowserExtractOptions = {},
): Promise<BrowserExtractResult> {
  if (opts.startSec != null && (!Number.isFinite(opts.startSec) || opts.startSec < 0)) {
    throw new Error('起点秒数必须为大于等于 0 的有效数字。');
  }
  if (opts.endSec != null && (!Number.isFinite(opts.endSec) || opts.endSec <= 0)) {
    throw new Error('终点秒数必须为大于 0 的有效数字。');
  }
  if (opts.startSec != null && opts.endSec != null && opts.endSec <= opts.startSec) {
    throw new Error('终点秒数必须大于起点秒数，请调整裁剪区间。');
  }
  if (opts.endSec != null && opts.endSec - (opts.startSec ?? 0) > MAX_BROWSER_EXTRACT_WINDOW_SEC) {
    throw new Error(
      `单次浏览器本地抽音区间不能超过 ${MAX_BROWSER_EXTRACT_WINDOW_SEC} 秒（30 分钟），以避免超出单次上传体积与浏览器内存上限。`
      + '请缩短「终点秒数」分段截取，或改用「Google Drive 大文件」路径交由服务端直接抽音。',
    );
  }
  if (inputFile.size > MAX_BROWSER_DECODE_BYTES) {
    throw new Error(
      `该本地文件体积为 ${(inputFile.size / (1024 * 1024)).toFixed(0)} MB，超出浏览器单标签内存解码上限 (256 MB)。`
      + '请将其上传至 Google Drive 后切换「Google Drive 大文件」路径直读，零流量直连 Colab GPU。',
    );
  }
  const targetSr = opts.sampleRate ?? 24000;
  opts.onStage?.('正在读取本地文件并解码音轨（纯本地处理，不消耗上传流量）…');

  let rawBuf: ArrayBuffer | null = await inputFile.arrayBuffer();
  const AudioCtxCtor = window.AudioContext
    || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtxCtor) {
    rawBuf = null;
    throw new Error('当前浏览器不支持 Web Audio API，请直接上传 ≤90MB 文件或使用 Google Drive 路径直读。');
  }

  const ctx = new AudioCtxCtor();
  let decoded: AudioBuffer | null = null;
  try {
    decoded = await ctx.decodeAudioData(rawBuf);
  } catch {
    throw new Error(
      '浏览器无法直接解码该视频封装或音频编码（如 MKV / AC3 / DTS）。'
      + '若文件 ≤90MB 可直接点「开始采集」交由服务端 FFmpeg 抽音；若 >90MB 请改用「Google Drive 大文件」路径直读。',
    );
  } finally {
    rawBuf = null;
    void ctx.close();
  }

  const totalDur = decoded.duration;
  const srcSr = decoded.sampleRate;
  const totalFrames = decoded.length;
  if (!Number.isFinite(totalDur) || totalDur <= 0 || totalFrames <= 0) {
    decoded = null;
    throw new Error('解码后的音轨时长为 0，请确认所选文件包含有效音轨。');
  }

  const s0 = opts.startSec ?? 0;
  if (s0 < 0 || s0 >= totalDur) {
    decoded = null;
    throw new Error(
      `起点秒数 (${s0.toFixed(1)}s) 超出音轨有效时长 (${totalDur.toFixed(1)}s)，请将起点设置在 0 – ${Math.max(0, totalDur - 0.5).toFixed(1)}s 之间。`,
    );
  }
  const e0 = opts.endSec != null
    ? Math.min(totalDur, opts.endSec)
    : totalDur;
  if (e0 <= s0) {
    decoded = null;
    throw new Error(`终点秒数 (${e0.toFixed(1)}s) 必须大于起点秒数 (${s0.toFixed(1)}s)。`);
  }
  const rawClipDur = e0 - s0;
  if (rawClipDur > MAX_BROWSER_EXTRACT_WINDOW_SEC) {
    decoded = null;
    throw new Error(
      `单次浏览器本地抽音最长支持 ${MAX_BROWSER_EXTRACT_WINDOW_SEC} 秒（30 分钟，当前区间约 ${Math.round(rawClipDur)} 秒）。`
      + '请填写「终点秒数」分段截取（≤1800 秒），或改用「Google Drive 大文件」路径交由服务端直接抽音。',
    );
  }

  // Immediately mix/copy ONLY [startFrame, endFrame) mono samples and drop `decoded` to minimize peak RAM.
  const startFrame = Math.min(totalFrames - 1, Math.max(0, Math.floor(s0 * srcSr)));
  const endFrame = Math.min(totalFrames, Math.max(startFrame + 1, Math.ceil(e0 * srcSr)));
  const sliceFrames = endFrame - startFrame;
  const numChannels = Math.max(1, decoded.numberOfChannels);
  let monoSlice: Float32Array | null = new Float32Array(sliceFrames);
  if (numChannels === 1) {
    monoSlice.set(decoded.getChannelData(0).subarray(startFrame, endFrame));
  } else {
    const invCh = 1 / numChannels;
    for (let ch = 0; ch < numChannels; ch += 1) {
      const chData = decoded.getChannelData(ch);
      for (let i = 0; i < sliceFrames; i += 1) {
        monoSlice[i] += chData[startFrame + i] * invCh;
      }
    }
  }
  decoded = null;

  const clipDur = sliceFrames / srcSr;
  let wavBlob: Blob;
  if (srcSr === targetSr) {
    opts.onStage?.(`正在编码 ${clipDur.toFixed(1)} 秒单声道 WAV…`);
    wavBlob = encodeMonoPcm16Wav(monoSlice, targetSr);
    monoSlice = null;
  } else {
    const frameCount = Math.max(1, Math.ceil(clipDur * targetSr));
    opts.onStage?.(`正在将 ${clipDur.toFixed(1)} 秒音轨重采样为 ${Math.round(targetSr / 1000)}kHz 单声道 WAV…`);
    const offline = new OfflineAudioContext(1, frameCount, targetSr);
    const sliceBuffer = offline.createBuffer(1, sliceFrames, srcSr);
    sliceBuffer.getChannelData(0).set(monoSlice);
    monoSlice = null;
    const srcNode = offline.createBufferSource();
    srcNode.buffer = sliceBuffer;
    srcNode.connect(offline.destination);
    srcNode.start(0);
    const rendered = await offline.startRendering();
    wavBlob = encodeMonoPcm16Wav(rendered.getChannelData(0), targetSr);
  }
  const baseName = inputFile.name.replace(/\.[^.]+$/, '') || 'extracted_audio';
  const outFile = new File([wavBlob], `${baseName}_audio.wav`, { type: 'audio/wav' });

  return {
    file: outFile,
    durationSec: Number(clipDur.toFixed(2)),
    originalSizeBytes: inputFile.size,
    wavSizeBytes: outFile.size,
  };
}
