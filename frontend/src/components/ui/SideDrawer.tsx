import { useEffect, useId, useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';

export interface SideDrawerProps {
  open: boolean;
  title: string;
  subtitle?: string;
  size?: 'default' | 'wide';
  busy?: boolean;
  testId?: string;
  onClose: () => void;
  footer?: ReactNode;
  children: ReactNode;
}

/**
 * Native `<dialog>` top-layer side drawer (right slide-in on desktop, bottom sheet on mobile <640px).
 * Follows modern-web-guidance: no role="dialog"/aria-modal, closedby="any" + bounding-rect fallback.
 */
export function SideDrawer({
  open, title, subtitle, size = 'default', busy = false, testId, onClose, footer, children,
}: SideDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const busyRef = useRef(busy);
  busyRef.current = busy;

  useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    if (open) {
      if (!el.open) el.showModal();
    } else if (el.open) {
      el.close();
    }
  }, [open]);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    const handleCancel = (e: Event) => {
      if (busyRef.current) e.preventDefault();
    };
    const handleClose = () => {
      el.returnValue = '';
      onCloseRef.current();
    };
    el.addEventListener('cancel', handleCancel);
    el.addEventListener('close', handleClose);
    return () => {
      el.removeEventListener('cancel', handleCancel);
      el.removeEventListener('close', handleClose);
    };
  }, []);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el || !open || busy) return;
    if ('closedBy' in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => { pressedOutside = isOutside(e); };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e) && !busyRef.current) el.close();
      pressedOutside = false;
    };
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointerup', onUp);
    return () => {
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointerup', onUp);
    };
  }, [open, busy]);

  const closedByAttr = busy ? 'none' : 'any';

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      data-testid={testId}
      className={size === 'wide' ? 'cms-drawer cms-drawer-wide' : 'cms-drawer'}
      {...({ closedby: closedByAttr } as Record<string, string>)}
    >
      <div className="cms-dialog-header">
        <div className="min-w-0 flex-1">
          <h1 id={titleId} className="m-0 truncate text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
            {title}
          </h1>
          {subtitle && (
            <p className="m-0 mt-0.5 truncate font-mono-data text-xs" style={{ color: 'var(--text-muted)' }}>
              {subtitle}
            </p>
          )}
        </div>
        <button
          type="button"
          className="cms-topbar-icon-btn cms-topbar-icon-btn-ghost shrink-0"
          aria-label="关闭抽屉"
          disabled={busy}
          onClick={() => dialogRef.current?.close()}
        >
          <X size={18} strokeWidth={1.8} aria-hidden="true" />
        </button>
      </div>
      <div className="cms-dialog-body">{children}</div>
      {footer && <div className="cms-dialog-footer">{footer}</div>}
    </dialog>
  );
}
