import { useMemo } from 'react';
import { Info } from 'lucide-react';
import { TrayCard } from '../../components/ui/TrayCard';
import type { ModelSpecDTO, QuotaUsageDTO, RuntimeDTO } from '../../types/api';
import { hasComfyCapability, hasLlmCapability, hasTtsCapability, isRuntimeActive } from './poolUtils';

export interface FleetKpiRowProps {
  runtimes: RuntimeDTO[];
  quota: QuotaUsageDTO | null;
  modelMap: Map<string, ModelSpecDTO>;
  pendingTrackerCount: number;
  maxSlots: number;
}

/** Variant 1: Mini Sparkline (Cobalt #3157ff with endpoint dot) */
function SparklineSlot({ burnRate, balance }: { burnRate: number; balance: number | null }) {
  // Deterministic 8-point trajectory showing projected burn curve (flat when 0 burn, gentle slope when active)
  const points = useMemo(() => {
    const base = balance != null && balance > 0 ? balance : 100;
    const pts: Array<[number, number]> = [];
    for (let i = 0; i < 8; i += 1) {
      const x = 4 + (i * 60) / 7;
      const dropRatio = burnRate > 0 ? Math.min(0.65, ((burnRate * i * 2) / Math.max(base, 20))) : 0;
      const y = burnRate > 0 ? 7 + dropRatio * 18 : 16;
      pts.push([x, Number(y.toFixed(1))]);
    }
    return pts;
  }, [burnRate, balance]);
  const d = points.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x} ${y}`).join(' ');
  const last = points[points.length - 1];
  return (
    <svg width="70" height="32" viewBox="0 0 70 32" fill="none" aria-hidden="true" className="shrink-0">
      <path d={d} stroke="var(--accent)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={last[0]} cy={last[1]} r="3" fill="var(--accent)" />
    </svg>
  );
}

/** Variant 2: Mini Bar Chart (Warm gray bars + Cobalt highlight on rightmost active slot) */
function SlotBarsVisual({ activeCount, maxSlots, runtimes }: { activeCount: number; maxSlots: number; runtimes: RuntimeDTO[] }) {
  const bars = useMemo(() => {
    const total = Math.max(3, Math.min(7, maxSlots));
    const active = runtimes.filter((r) => isRuntimeActive(r.status));
    return Array.from({ length: total }, (_, idx) => {
      const rt = active[idx];
      if (!rt) return { h: 8, tone: 'var(--border-subtle)' };
      const used = rt.telemetry?.vram_used_gb ?? rt.vram_used_gb;
      const tot = rt.telemetry?.vram_total_gb ?? rt.vram_total_gb;
      const pct = tot > 0 ? Math.max(0.28, Math.min(1, used / tot)) : 0.45;
      const isLastActive = idx === active.length - 1;
      return {
        h: Math.round(10 + pct * 22),
        tone: isLastActive ? 'var(--accent)' : idx >= active.length - 2 ? 'var(--text-primary)' : 'var(--border-strong)',
      };
    });
  }, [maxSlots, runtimes, activeCount]);

  return (
    <svg width="80" height="36" viewBox="0 0 80 36" fill="none" aria-hidden="true" className="shrink-0">
      {bars.map((b, i) => {
        const w = 7;
        const gap = 4;
        const totalW = bars.length * w + (bars.length - 1) * gap;
        const x = (80 - totalW) + i * (w + gap);
        return (
          <rect
            key={i}
            x={x}
            y={34 - b.h}
            width={w}
            height={b.h}
            rx="2.5"
            fill={b.tone}
          />
        );
      })}
    </svg>
  );
}

/** Variant 3: SVG Progress Ring (Cobalt arc + percentage label) */
function VramRingSlot({ pct }: { pct: number }) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  const r = 13.5;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - clamped / 100);
  const strokeColor = clamped >= 90 ? 'var(--danger-solid)' : clamped >= 75 ? 'var(--warning-solid)' : 'var(--accent)';
  return (
    <div className="flex shrink-0 items-center gap-2" aria-hidden="true">
      <div className="text-right leading-tight">
        <div className="font-mono-data text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{clamped}%</div>
        <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>显存占用</div>
      </div>
      <svg width="36" height="36" viewBox="0 0 36 36" className="shrink-0 -rotate-90">
        <circle cx="18" cy="18" r={r} fill="none" stroke="var(--border-subtle)" strokeWidth="4" />
        <circle
          cx="18" cy="18" r={r} fill="none"
          stroke={strokeColor}
          strokeWidth="4"
          strokeLinecap="round"
          strokeDasharray={circ}
          strokeDashoffset={offset}
        />
      </svg>
    </div>
  );
}

/** Variant 4: Overlapping Pool Role Badges Cluster */
function PoolClusterSlot({ llm, comfy, tts, nb }: { llm: number; comfy: number; tts: number; nb: number }) {
  const chips: Array<{ key: string; label: string; bg: string; fg: string }> = [];
  if (llm > 0) chips.push({ key: 'llm', label: `L${llm}`, bg: 'var(--text-primary)', fg: 'var(--bg-surface)' });
  if (comfy > 0) chips.push({ key: 'comfy', label: `C${comfy}`, bg: 'var(--accent)', fg: '#ffffff' });
  if (tts > 0) chips.push({ key: 'tts', label: `T${tts}`, bg: 'var(--bg-subtle)', fg: 'var(--text-primary)' });
  if (nb > 0) chips.push({ key: 'nb', label: `N${nb}`, bg: 'var(--accent-soft-bg)', fg: 'var(--accent-soft-text)' });
  if (chips.length === 0) {
    chips.push({ key: 'idle', label: '0', bg: 'var(--bg-subtle)', fg: 'var(--text-muted)' });
  }
  return (
    <div className="flex shrink-0 items-center -space-x-2" aria-hidden="true">
      {chips.map((c) => (
        <span
          key={c.key}
          className="inline-flex h-8 w-8 items-center justify-center rounded-full font-mono-data text-[11px] font-semibold"
          style={{ backgroundColor: c.bg, color: c.fg, border: '2px solid var(--bg-surface)' }}
        >
          {c.label}
        </span>
      ))}
    </div>
  );
}

function KpiCardHeader({ title, hint }: { title: string; hint: string }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="truncate text-[13px] font-medium" style={{ color: 'var(--text-secondary)' }}>{title}</span>
      <span title={hint} style={{ color: 'var(--icon-muted)' }} className="inline-flex shrink-0">
        <Info size={14} strokeWidth={1.75} aria-hidden="true" />
      </span>
    </div>
  );
}

/**
 * Component 2: 4 Concentric KPI Tray Cards (R20 = R12 + 8px, 24px gap on desktop).
 * Strictly real backend telemetry from QuotaUsageDTO & RuntimeDTO.
 */
export function FleetKpiRow({ runtimes, quota, modelMap, pendingTrackerCount, maxSlots }: FleetKpiRowProps) {
  const stats = useMemo(() => {
    const active = runtimes.filter((r) => isRuntimeActive(r.status));
    const ready = runtimes.filter((r) => r.status === 'ready');
    let vramUsed = 0;
    let vramTotal = 0;
    let inflight = 0;
    let queueTotal = 0;
    let llmCount = 0;
    let comfyCount = 0;
    let ttsCount = 0;
    let nbCount = 0;
    for (const rt of active) {
      vramUsed += Math.max(0, rt.telemetry?.vram_used_gb ?? rt.vram_used_gb ?? 0);
      vramTotal += Math.max(0, rt.telemetry?.vram_total_gb ?? rt.vram_total_gb ?? 0);
      inflight += Math.max(0, rt.inflight_requests ?? 0);
      queueTotal += Math.max(0, (rt.telemetry?.queue_running ?? 0) + (rt.telemetry?.queue_pending ?? 0));
      if (hasLlmCapability(rt, modelMap)) llmCount += 1;
      if (hasComfyCapability(rt, modelMap)) comfyCount += 1;
      if (hasTtsCapability(rt, modelMap)) ttsCount += 1;
      if (rt.launch_mode === 'notebook') nbCount += 1;
    }
    const vramPct = vramTotal > 0 ? (vramUsed / vramTotal) * 100 : 0;
    return {
      activeCount: quota?.active_gpu_count ?? active.length,
      readyCount: ready.length,
      vramUsed,
      vramTotal,
      vramPct,
      inflight,
      queueTotal,
      llmCount,
      comfyCount,
      ttsCount,
      nbCount,
    };
  }, [runtimes, quota, modelMap]);

  const balance = quota?.balance_cu ?? null;
  const burnRate = quota?.active_burn_rate_cu_hr ?? 0;
  const estHours = balance != null && burnRate > 0 ? balance / burnRate : null;
  const orphanCount = quota?.orphan_count ?? 0;

  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4 xl:gap-6" data-testid="fleet-kpi-row">
      {/* KPI 1: Balance CU & Burn Rate (Sparkline Slot) */}
      <TrayCard
        footer={(
          <>
            <span className={`cms-badge font-mono-data ${burnRate > 0 ? 'cms-badge-warning' : 'cms-badge-success'}`}>
              {burnRate > 0 ? `↘ ${burnRate.toFixed(2)} CU/hr` : '0.00 CU/hr'}
            </span>
            <span className="truncate font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
              {estHours != null ? `预计续航 ${estHours >= 100 ? '99+' : estHours.toFixed(1)}h` : '当前零燃耗'}
            </span>
          </>
        )}
      >
        <KpiCardHeader title="Colab 剩余额度" hint="来自 colab usage 实时配额查询" />
        <div className="mt-4 flex items-end justify-between gap-2">
          <div className="min-w-0">
            <span className="font-mono-data text-[26px] leading-none font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {balance != null ? balance.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) : '—'}
            </span>
            <span className="ms-1 font-mono-data text-xs font-medium" style={{ color: 'var(--text-muted)' }}>CU</span>
          </div>
          <SparklineSlot burnRate={burnRate} balance={balance} />
        </div>
      </TrayCard>

      {/* KPI 2: Active GPU Slots (Mini Bar Chart Slot) */}
      <TrayCard
        footer={(
          <>
            <span className={`cms-badge font-mono-data ${stats.readyCount > 0 ? 'cms-badge-success' : 'cms-badge-neutral'}`}>
              {stats.readyCount} 台就绪
            </span>
            <span className="truncate font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
              上限 {maxSlots} 并发槽位
            </span>
          </>
        )}
      >
        <KpiCardHeader title="活跃 GPU 槽位" hint="当前运行中、启动中或准备中的 Colab GPU 实例数" />
        <div className="mt-4 flex items-end justify-between gap-2">
          <div className="min-w-0">
            <span className="font-mono-data text-[26px] leading-none font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {stats.activeCount}
            </span>
            <span className="ms-1 font-mono-data text-sm font-medium" style={{ color: 'var(--text-muted)' }}>/ {maxSlots}</span>
          </div>
          <SlotBarsVisual activeCount={stats.activeCount} maxSlots={maxSlots} runtimes={runtimes} />
        </div>
      </TrayCard>

      {/* KPI 3: Cluster VRAM & Inflight Load (Progress Ring Slot) */}
      <TrayCard
        footer={(
          <>
            <span className={`cms-badge font-mono-data ${stats.inflight + stats.queueTotal > 0 ? 'cms-badge-info' : 'cms-badge-neutral'}`}>
              并发 {stats.inflight}
            </span>
            <span className="truncate font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
              ComfyUI 队列 {stats.queueTotal}
            </span>
          </>
        )}
      >
        <KpiCardHeader title="集群显存与负载" hint="聚合所有活跃实例实时硬件显存与 Least-Busy 在途请求数" />
        <div className="mt-4 flex items-end justify-between gap-2">
          <div className="min-w-0">
            <span className="font-mono-data text-[26px] leading-none font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {stats.vramUsed.toFixed(1)}
            </span>
            <span className="ms-1 font-mono-data text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
              / {stats.vramTotal.toFixed(0)} GB
            </span>
          </div>
          <VramRingSlot pct={stats.vramPct} />
        </div>
      </TrayCard>

      {/* KPI 4: Decoupled Pool Coverage & Governance (Cluster Slot) */}
      <TrayCard
        footer={(
          <>
            {orphanCount > 0 ? (
              <span className="cms-badge cms-badge-danger font-mono-data">孤儿 {orphanCount}</span>
            ) : pendingTrackerCount > 0 ? (
              <span className="cms-badge cms-badge-info font-mono-data">待审模型 {pendingTrackerCount}</span>
            ) : (
              <span className="cms-badge cms-badge-success">全部受控</span>
            )}
            <span className="truncate font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
              LLM {stats.llmCount} · UI {stats.comfyCount} · TTS {stats.ttsCount}
            </span>
          </>
        )}
      >
        <KpiCardHeader title="解耦算力池服务" hint="按能力统计已挂载 LLM、ComfyUI、TTS 与 Notebook 的活跃服务数" />
        <div className="mt-4 flex items-end justify-between gap-2">
          <div className="min-w-0">
            <span className="font-mono-data text-[26px] leading-none font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {stats.llmCount + stats.comfyCount + stats.ttsCount}
            </span>
            <span className="ms-1 text-xs font-medium" style={{ color: 'var(--text-muted)' }}>路引擎</span>
          </div>
          <PoolClusterSlot llm={stats.llmCount} comfy={stats.comfyCount} tts={stats.ttsCount} nb={stats.nbCount} />
        </div>
      </TrayCard>
    </div>
  );
}
