import { useEffect, useId, useRef, type MouseEvent, type ReactNode } from 'react';
import { X } from 'lucide-react';

export interface ModalSheetProps {
  open: boolean;
  title: string;
  subtitle?: string;
  size?: 'narrow' | 'default' | 'wide' | 'xl';
  /** Light-dismissable by default; set `dirty` or `lightDismiss={false}` for forms with unsaved edits. */
  lightDismiss?: boolean;
  dirty?: boolean;
  busy?: boolean;
  testId?: string;
  footer?: ReactNode;
  children: ReactNode;
  onClose: (returnValue?: string) => void;
}

/**
 * Shared native `<dialog>` modal & `<640px` mobile bottom sheet.
 * Enforces modern-web-guidance:
 * - Native `showModal()`, zero redundant `role="dialog"` / `aria-modal`, zero body scroll lock.
 * - `closedby="any"` on light-dismissable modals (`"closerequest"` when dirty or protected),
 *   with bounding-rect pointer fallback when `!('closedBy' in HTMLDialogElement.prototype)`.
 * - Reads and resets `dialog.returnValue = ''` on close.
 */
export function ModalSheet({
  open,
  title,
  subtitle,
  size = 'default',
  lightDismiss = true,
  dirty = false,
  busy = false,
  testId,
  footer,
  children,
  onClose,
}: ModalSheetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const openRef = useRef(open);
  openRef.current = open;
  const busyRef = useRef(busy);
  busyRef.current = busy;
  const titleId = useId();
  const closedByValue = busy ? 'none' : lightDismiss && !dirty ? 'any' : 'closerequest';

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    dialog.setAttribute('closedby', closedByValue);
  }, [closedByValue]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const onNativeCancel = (ev: Event) => {
      if (busyRef.current) {
        ev.preventDefault();
      }
    };
    dialog.addEventListener('cancel', onNativeCancel);
    return () => dialog.removeEventListener('cancel', onNativeCancel);
  }, []);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      try { dialog.showModal(); } catch { /* ignore */ }
    } else if (!open && dialog.open) {
      dialog.close();
    }
  });

  const resyncIfStillOpen = () => {
    window.queueMicrotask(() => {
      window.requestAnimationFrame(() => {
        const el = dialogRef.current;
        if (openRef.current && el && !el.open && el.isConnected) {
          try { el.showModal(); } catch { /* ignore */ }
        }
      });
    });
  };

  const handleClose = () => {
    const dialog = dialogRef.current;
    const returnValue = dialog?.returnValue ?? '';
    if (dialog) dialog.returnValue = '';
    if (busyRef.current) {
      if (openRef.current && dialog && !dialog.open) {
        try { dialog.showModal(); } catch { /* ignore */ }
      }
      resyncIfStillOpen();
      return;
    }
    onClose(returnValue);
    resyncIfStillOpen();
  };

  const handleCancel = (e: React.SyntheticEvent<HTMLDialogElement>) => {
    if (busyRef.current) {
      e.preventDefault();
      return;
    }
    resyncIfStillOpen();
  };

  const handleClick = (e: MouseEvent<HTMLDialogElement>) => {
    if (closedByValue !== 'any' || busy) return;
    if ('closedBy' in HTMLDialogElement.prototype) return;
    if (e.target !== e.currentTarget) return;
    const r = e.currentTarget.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
      e.currentTarget.close('dismiss');
    }
  };

  const sizeClass = size === 'xl'
    ? 'dialog-xl'
    : size === 'wide'
      ? 'dialog-wide'
      : size === 'narrow'
        ? 'dialog-narrow'
        : undefined;

  return (
    <dialog
      ref={dialogRef}
      className={sizeClass}
      aria-labelledby={titleId}
      data-testid={testId}
      onClose={handleClose}
      onCancel={handleCancel}
      onClick={handleClick}
    >
      <div className="cms-dialog-header">
        <div className="min-w-0">
          <h2 id={titleId} className="m-0 truncate text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
            {title}
          </h2>
          {subtitle && (
            <p className="m-0 mt-0.5 truncate text-xs" style={{ color: 'var(--text-secondary)' }}>
              {subtitle}
            </p>
          )}
        </div>
        <form method="dialog" className="m-0 shrink-0">
          <button
            type="submit"
            value="cancel"
            className="cms-btn cms-btn-ghost cms-btn-sm"
            aria-label="关闭弹窗"
            disabled={busy}
          >
            <X size={16} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </form>
      </div>

      <div className="cms-dialog-body min-h-0">{children}</div>

      {footer && <div className="cms-dialog-footer flex-wrap">{footer}</div>}
    </dialog>
  );
}
