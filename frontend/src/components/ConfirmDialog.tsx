import type { ReactNode } from 'react';
import { ModalSheet } from './ui/ModalSheet';

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  children: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  variant?: 'danger' | 'primary';
  busy?: boolean;
  confirmDisabled?: boolean;
  size?: 'narrow' | 'default' | 'wide';
  testId?: string;
  confirmTestId?: string;
  onConfirm: () => void;
  onClose: () => void;
}

/** Accessible confirmation dialog wrapping ModalSheet; safe Cancel receives autoFocus on danger. */
export function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  cancelLabel = '取消',
  variant = 'primary',
  busy = false,
  confirmDisabled = false,
  size = 'narrow',
  testId,
  confirmTestId,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  return (
    <ModalSheet
      open={open}
      title={title}
      size={size}
      busy={busy}
      lightDismiss={variant !== 'danger'}
      testId={testId}
      onClose={() => onClose()}
      footer={
        <>
          <form method="dialog" className="m-0 flex flex-1 sm:flex-none">
            <button
              type="submit"
              value="cancel"
              className="cms-btn cms-btn-secondary w-full sm:w-auto"
              autoFocus={variant === 'danger'}
              disabled={busy}
            >
              {cancelLabel}
            </button>
          </form>
          <button
            type="button"
            className={
              variant === 'danger'
                ? 'cms-btn cms-btn-danger flex-1 sm:flex-none'
                : 'cms-btn cms-btn-primary flex-1 sm:flex-none'
            }
            data-testid={confirmTestId}
            disabled={busy || confirmDisabled}
            onClick={onConfirm}
          >
            {busy ? '处理中…' : confirmLabel}
          </button>
        </>
      }
    >
      <div className="text-sm leading-relaxed" style={{ color: 'var(--text-primary)' }}>
        {children}
      </div>
    </ModalSheet>
  );
}
