import { useMemo, useState } from 'react';
import { ArrowRight, Info, RefreshCw, Sparkles } from 'lucide-react';
import type { ModelSpecDTO, QuotaUsageDTO, RuntimeDTO } from '../../types/api';
import { inferPoolRole, isRuntimeActive, POOL_ROLE_META, type PoolRole } from './poolUtils';

export interface FleetPoolMixCardProps {
  runtimes: RuntimeDTO[];
  quota: QuotaUsageDTO | null;
  modelMap: Map<string, ModelSpecDTO>;
  pendingTrackerCount: number;
  onRefresh: () => void;
  onAction: (action: 'orphans' | 'models' | 'launch' | 'errors' | { inspectRuntimeId: string }) => void;
}

type MixMetric = 'burn' | 'vram';

/**
 * Component 4 (1/3 Right Column): Concentric Tray Mix Card
 * - Single segmented horizontal stacked bar (warm gray + cobalt)
 * - Right-aligned Geist Mono rows with dashed hairlines
 * - Exactly ONE highest-priority actionable insight at the bottom
 */
export function FleetPoolMixCard({
  runtimes, quota, modelMap, pendingTrackerCount, onRefresh, onAction,
}: FleetPoolMixCardProps) {
  const [metric, setMetric] = useState<MixMetric>('burn');

  const mix = useMemo(() => {
    const active = runtimes.filter((r) => isRuntimeActive(r.status));
    const buckets: Record<PoolRole, { count: number; burn: number; vram: number; inflight: number }> = {
      llm: { count: 0, burn: 0, vram: 0, inflight: 0 },
      comfyui: { count: 0, burn: 0, vram: 0, inflight: 0 },
      tts: { count: 0, burn: 0, vram: 0, inflight: 0 },
      hybrid: { count: 0, burn: 0, vram: 0, inflight: 0 },
      notebook: { count: 0, burn: 0, vram: 0, inflight: 0 },
    };
    for (const rt of active) {
      const role = inferPoolRole(rt, modelMap);
      buckets[role].count += 1;
      buckets[role].burn += rt.cu_per_hour;
      buckets[role].vram += Math.max(0, rt.telemetry?.vram_used_gb ?? rt.vram_used_gb ?? 0);
      buckets[role].inflight += Math.max(0, rt.inflight_requests ?? 0);
    }
    const order: PoolRole[] = ['llm', 'comfyui', 'tts', 'hybrid', 'notebook'];
    const totalBurn = order.reduce((s, k) => s + buckets[k].burn, 0);
    const totalVram = order.reduce((s, k) => s + buckets[k].vram, 0);
    const total = metric === 'burn' ? totalBurn : totalVram;

    const rows = order.map((role) => {
      const b = buckets[role];
      const val = metric === 'burn' ? b.burn : b.vram;
      const pct = total > 0 ? Math.round((val / total) * 100) : 0;
      return {
        role,
        label: POOL_ROLE_META[role].label,
        swatch: POOL_ROLE_META[role].swatch,
        count: b.count,
        val,
        pct,
        inflight: b.inflight,
      };
    });
    return { rows, totalBurn, totalVram, total, activeCount: active.length };
  }, [runtimes, modelMap, metric]);

  // Exactly ONE prioritized insight (Component 4 rule: "一条洞察，不要十条")
  const insight = useMemo(() => {
    const orphanCount = quota?.orphan_count ?? 0;
    if (orphanCount > 0) {
      return {
        text: `发现 ${orphanCount} 个孤儿会话，立即接管止损`,
        onClick: () => onAction('orphans'),
      };
    }
    const authNeeded = runtimes.find((r) => isRuntimeActive(r.status) && r.drive_mount_status === 'auth_required');
    if (authNeeded) {
      return {
        text: `${authNeeded.label || authNeeded.id.slice(-6)} 待 Drive 授权`,
        onClick: () => onAction({ inspectRuntimeId: authNeeded.id }),
      };
    }
    const errCount = runtimes.filter((r) => r.status === 'error').length;
    if (errCount > 0) {
      return {
        text: `${errCount} 个异常实例，前往筛查重启`,
        onClick: () => onAction('errors'),
      };
    }
    if (pendingTrackerCount > 0) {
      return {
        text: `模型追踪池 ${pendingTrackerCount} 款新品待分诊`,
        onClick: () => onAction('models'),
      };
    }
    if (mix.activeCount === 0) {
      return {
        text: '当前算力零燃耗，一键启动实例',
        onClick: () => onAction('launch'),
      };
    }
    return {
      text: `${mix.activeCount} 台解耦实例运行中，按需扩容`,
      onClick: () => onAction('launch'),
    };
  }, [quota?.orphan_count, runtimes, pendingTrackerCount, mix.activeCount, onAction]);

  const activeSegments = mix.rows.filter((r) => r.val > 0);

  return (
    <section className="cms-tray min-w-0" data-testid="fleet-pool-mix-card">
      <div className="cms-tray-header">
        <span className="inline-flex items-center gap-1.5">
          <span>算力池构成</span>
          <span title="按解耦算力角色统计当前活跃实例的实时燃耗与显存占比" style={{ color: 'var(--icon-muted)' }}>
            <Info size={14} strokeWidth={1.75} aria-hidden="true" />
          </span>
        </span>
        <button
          type="button"
          onClick={onRefresh}
          aria-label="刷新算力池构成"
          className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
        >
          <RefreshCw size={13} strokeWidth={1.8} aria-hidden="true" />
        </button>
      </div>

      <div className="cms-tray-inner space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
              {metric === 'burn' ? '实时总燃耗' : '实时总显存'}
            </div>
            <div className="mt-1 font-mono-data text-2xl font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {metric === 'burn' ? `${mix.totalBurn.toFixed(2)} CU/hr` : `${mix.totalVram.toFixed(1)} GB`}
            </div>
          </div>
          <div role="group" aria-label="构成统计维度" className="cms-segmented shrink-0">
            <button
              type="button"
              aria-pressed={metric === 'burn'}
              className="cms-segmented-btn"
              style={{ minBlockSize: 28, padding: '4px 10px', fontSize: '0.75rem' }}
              onClick={() => setMetric('burn')}
            >
              燃耗
            </button>
            <button
              type="button"
              aria-pressed={metric === 'vram'}
              className="cms-segmented-btn"
              style={{ minBlockSize: 28, padding: '4px 10px', fontSize: '0.75rem' }}
              onClick={() => setMetric('vram')}
            >
              显存
            </button>
          </div>
        </div>

        {/* Single Horizontal Segmented Stacked Bar */}
        <div
          className="flex h-2.5 w-full items-stretch gap-1 overflow-hidden rounded-full"
          role="img"
          aria-label={`算力池${metric === 'burn' ? '燃耗' : '显存'}占比条`}
        >
          {activeSegments.length > 0 ? (
            activeSegments.map((seg) => (
              <div
                key={seg.role}
                className="h-full rounded-full transition-all duration-300"
                style={{
                  flexGrow: Math.max(0.05, seg.val / Math.max(mix.total, 0.01)),
                  backgroundColor: seg.swatch,
                }}
                title={`${seg.label}: ${seg.pct}%`}
              />
            ))
          ) : (
            <div className="h-full w-full rounded-full" style={{ backgroundColor: 'var(--border-subtle)' }} />
          )}
        </div>

        {/* Standardized 4-Element Breakdown Rows (Swatch + Category + Right-Aligned Mono Value + Right-Aligned Share) */}
        <ul className="m-0 list-none p-0">
          {mix.rows.map((row) => (
            <li key={row.role} className="cms-dashed-row flex items-center gap-2.5 py-2.5 text-[13px]">
              <span
                className="inline-block h-2 w-2 shrink-0 rounded-[2px]"
                style={{ backgroundColor: row.swatch }}
                aria-hidden="true"
              />
              <span className="min-w-0 flex-1 truncate" style={{ color: row.count > 0 ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                {row.label}
                {row.count > 0 && (
                  <span className="ms-1.5 font-mono-data text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    ×{row.count}
                  </span>
                )}
              </span>
              <span className="cms-num shrink-0 text-xs font-medium" style={{ color: row.count > 0 ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                {metric === 'burn' ? `${row.val.toFixed(2)} CU/h` : `${row.val.toFixed(1)} GB`}
              </span>
              <span className="cms-num w-9 shrink-0 text-xs" style={{ color: 'var(--text-muted)' }}>
                {row.pct}%
              </span>
            </li>
          ))}
        </ul>

        {/* Single High-Priority Action Insight */}
        <button type="button" onClick={insight.onClick} className="cms-insight-box w-full cursor-pointer text-left">
          <span className="flex min-w-0 items-center gap-2.5">
            <span
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg"
              style={{ backgroundColor: 'var(--accent-soft-bg)', color: 'var(--accent)' }}
              aria-hidden="true"
            >
              <Sparkles size={14} strokeWidth={1.9} />
            </span>
            <span className="min-w-0 truncate text-xs font-medium" style={{ color: 'var(--text-primary)' }}>
              {insight.text}
            </span>
          </span>
          <ArrowRight size={14} strokeWidth={1.8} className="shrink-0" style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
        </button>
      </div>
    </section>
  );
}
