import { useState } from 'react';
import { AlertTriangle, RefreshCw, ShieldAlert, Trash2 } from 'lucide-react';
import { useNavigate } from 'react-router';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { adminClient, AdminApiError } from '../../api/adminClient';
import { queryKeys } from '../../app/queryClient';
import { useWorkspaceUI } from '../../app/WorkspaceUIContext';

export interface OrphanInlineBannerProps {
  orphanCount: number;
  canManageSettings: boolean;
}

/**
 * Surfaces orphan Colab GPU sessions directly at the top of /fleet so operators
 * can inspect, reap, or jump into 3-mode adoption immediately without hunting in Settings.
 */
export function OrphanInlineBanner({ orphanCount, canManageSettings }: OrphanInlineBannerProps) {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { notify } = useWorkspaceUI();
  const [busy, setBusy] = useState(false);

  const { data: orphans = [] } = useQuery({
    queryKey: queryKeys.orphans,
    queryFn: () => adminClient.listOrphans(),
    enabled: orphanCount > 0 && canManageSettings,
    staleTime: 15_000,
  });

  if (orphanCount <= 0) return null;

  const handleAction = async (reap: boolean) => {
    if (busy) return;
    setBusy(true);
    try {
      const res = await adminClient.scanAndReapOrphans(reap);
      qc.setQueryData(queryKeys.orphans, res.orphans);
      await qc.invalidateQueries({ queryKey: queryKeys.quota });
      notify(
        'success',
        reap
          ? `孤儿回收完成：发现 ${res.orphans.length} 个，已回收 ${res.reaped_count ?? 0} 个。`
          : `孤儿扫描完成：当前发现 ${res.orphans.length} 个未纳管会话。`,
      );
    } catch (err) {
      notify('error', err instanceof AdminApiError ? err.message : '孤儿会话巡检失败');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      role="alert"
      className="cms-tray"
      style={{ borderColor: 'var(--danger-border)' }}
      data-testid="fleet-orphan-inline-banner"
    >
      <div
        className="cms-tray-inner flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"
        style={{ backgroundColor: 'var(--danger-bg)', borderColor: 'var(--danger-border)' }}
      >
        <div className="flex min-w-0 items-start gap-3">
          <span className="mt-0.5 shrink-0" style={{ color: 'var(--danger-text)' }}>
            <ShieldAlert size={18} strokeWidth={1.9} aria-hidden="true" />
          </span>
          <div className="min-w-0 space-y-1">
            <div className="text-sm font-semibold" style={{ color: 'var(--danger-text)' }}>
              检测到 {orphanCount} 个未受控 Colab 孤儿 GPU 会话（正在消耗 CU 配额）
            </div>
            {orphans.length > 0 && (
              <div className="flex flex-wrap gap-1.5 font-mono-data text-[11px]" style={{ color: 'var(--danger-text)' }}>
                {orphans.slice(0, 3).map((o) => (
                  <span key={o.endpoint_id} className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--text-primary)' }}>
                    {o.gpu_type ?? 'GPU'} · {o.endpoint_id.slice(-10)}
                  </span>
                ))}
                {orphans.length > 3 && <span>等 {orphans.length} 个</span>}
              </div>
            )}
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {canManageSettings && (
            <>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" disabled={busy} onClick={() => void handleAction(false)}>
                <RefreshCw size={13} className={busy ? 'animate-spin' : undefined} aria-hidden="true" /><span>重新扫描</span>
              </button>
              <button type="button" className="cms-btn cms-btn-danger cms-btn-sm" disabled={busy} onClick={() => void handleAction(true)}>
                <Trash2 size={13} aria-hidden="true" /><span>一键回收止损</span>
              </button>
            </>
          )}
          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => navigate('/settings')}>
            <AlertTriangle size={13} aria-hidden="true" /><span>接管 / 详情</span>
          </button>
        </div>
      </div>
    </div>
  );
}
