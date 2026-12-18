import { AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';

export type ToastKind = 'success' | 'error' | 'info' | 'warning';

export interface ToastItem {
  id: string;
  kind: ToastKind;
  message: string;
}

export interface ToastHostProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

const STYLE_MAP: Record<ToastKind, { borderColor: string; color: string; bg: string }> = {
  success: { borderColor: 'var(--success-border)', color: 'var(--success-text)', bg: 'var(--success-bg)' },
  error: { borderColor: 'var(--danger-border)', color: 'var(--danger-text)', bg: 'var(--danger-bg)' },
  warning: { borderColor: 'var(--warning-border)', color: 'var(--warning-text)', bg: 'var(--warning-bg)' },
  info: { borderColor: 'var(--accent-soft-border)', color: 'var(--accent-soft-text)', bg: 'var(--accent-soft-bg)' },
};

export function ToastHost({ toasts, onDismiss }: ToastHostProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="cms-toast-stack" aria-label="系统通知">
      {toasts.map((t) => {
        const st = STYLE_MAP[t.kind];
        const Icon = t.kind === 'success' ? CheckCircle2 : t.kind === 'error' || t.kind === 'warning' ? AlertTriangle : Info;
        return (
          <div
            key={t.id}
            role={t.kind === 'error' ? 'alert' : 'status'}
            aria-live={t.kind === 'error' ? 'assertive' : 'polite'}
            className="cms-toast"
            style={{ borderColor: st.borderColor }}
          >
            <span
              className="mt-0.5 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md"
              style={{ backgroundColor: st.bg, color: st.color }}
              aria-hidden="true"
            >
              <Icon size={14} strokeWidth={2} />
            </span>
            <p className="m-0 min-w-0 flex-1 break-words leading-snug" style={{ color: 'var(--text-primary)' }}>
              {t.message}
            </p>
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              aria-label="关闭通知"
              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-md border-0 bg-transparent"
              style={{ color: 'var(--text-muted)' }}
            >
              <X size={14} strokeWidth={1.8} aria-hidden="true" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
