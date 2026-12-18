import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { MoreVertical } from 'lucide-react';

export interface ActionMenuItem {
  id: string;
  label: string;
  icon?: ReactNode;
  danger?: boolean;
  disabled?: boolean;
  testId?: string;
  onClick: () => void;
}

export interface ActionMenuProps {
  label?: string;
  triggerLabel?: string;
  triggerIcon?: ReactNode;
  triggerClassName?: string;
  triggerTestId?: string;
  align?: 'start' | 'end';
  items: ActionMenuItem[];
}

function supportsAnchorPositioning(): boolean {
  return typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('position-area', 'block-end');
}

/**
 * Native `popover="auto"` anchored action menu.
 * Uses CSS Anchor Positioning inside `@supports (position-area: block-end)`,
 * and a viewport-clamped `position: fixed; inset: auto; margin: 0` JS fallback otherwise.
 */
export function ActionMenu({
  label = '更多操作',
  triggerLabel,
  triggerIcon,
  triggerClassName = 'cms-btn cms-btn-secondary cms-btn-sm',
  triggerTestId,
  align = 'end',
  items,
}: ActionMenuProps) {
  const rawId = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const menuId = `cms-menu-${rawId}`;
  const anchorName = `--cms-anchor-${rawId}`;
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const menu = menuRef.current;
    if (!menu) return;

    const positionFallback = () => {
      if (supportsAnchorPositioning()) return;
      const trigger = triggerRef.current;
      if (!trigger) return;
      const r = trigger.getBoundingClientRect();
      const mw = menu.offsetWidth || 200;
      const mh = menu.offsetHeight || 180;
      const pad = 8;
      let left = align === 'end' ? r.right - mw : r.left;
      left = Math.max(pad, Math.min(left, window.innerWidth - mw - pad));
      let top = r.bottom + 6;
      if (top + mh > window.innerHeight - pad && r.top - mh - 6 >= pad) {
        top = r.top - mh - 6;
      } else {
        top = Math.max(pad, Math.min(top, window.innerHeight - mh - pad));
      }
      menu.style.left = `${Math.round(left)}px`;
      menu.style.top = `${Math.round(top)}px`;
    };

    const onToggle = (ev: Event) => {
      const nextOpen = (ev as ToggleEvent).newState === 'open';
      setOpen(nextOpen);
      if (nextOpen) {
        menu.classList.add(':popover-open');
        requestAnimationFrame(positionFallback);
      } else {
        menu.classList.remove(':popover-open');
      }
    };

    menu.addEventListener('toggle', onToggle);
    return () => menu.removeEventListener('toggle', onToggle);
  }, [align]);

  const closeMenu = () => {
    const menu = menuRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    try {
      menu?.hidePopover?.();
    } catch {
      menu?.classList.remove(':popover-open');
    }
    setOpen(false);
  };

  if (items.length === 0) return null;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={triggerClassName}
        popoverTarget={menuId}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={triggerLabel ? undefined : label}
        data-testid={triggerTestId}
        style={{ anchorName } as CSSProperties}
      >
        {triggerIcon ?? <MoreVertical size={15} strokeWidth={1.75} aria-hidden="true" />}
        {triggerLabel && <span>{triggerLabel}</span>}
      </button>

      <div
        ref={menuRef}
        id={menuId}
        popover="auto"
        role="menu"
        aria-label={label}
        className={`cms-popover cms-action-menu ${align === 'start' ? 'cms-action-menu-start' : ''}`}
        style={{ positionAnchor: anchorName } as CSSProperties}
      >
        {items.map((item) => (
          <button
            key={item.id}
            type="button"
            role="menuitem"
            disabled={item.disabled}
            data-testid={item.testId}
            className={`cms-action-menu-item ${item.danger ? 'cms-action-menu-item-danger' : ''}`}
            onClick={() => {
              closeMenu();
              item.onClick();
            }}
          >
            {item.icon && <span className="shrink-0" aria-hidden="true">{item.icon}</span>}
            <span className="truncate">{item.label}</span>
          </button>
        ))}
      </div>
    </>
  );
}
