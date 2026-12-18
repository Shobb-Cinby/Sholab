import type { ReactNode } from 'react';

export interface TrayCardProps {
  header?: ReactNode;
  footer?: ReactNode;
  className?: string;
  innerClassName?: string;
  interactive?: boolean;
  testId?: string;
  children: ReactNode;
}

/**
 * Component 2: Concentric Tray Card (R20 outer = R12 inner + 8px tray padding).
 * Encodes Rule 1 (4/8/12/16px scale) and Rule 4 (concentric border radius).
 */
export function TrayCard({
  header, footer, className = '', innerClassName = '', interactive = false, testId, children,
}: TrayCardProps) {
  return (
    <section className={`cms-tray min-w-0 ${className}`.trim()} data-testid={testId}>
      {header && <div className="px-3 pt-1.5 pb-2.5">{header}</div>}
      <div className={`cms-tray-inner min-w-0 ${interactive ? 'cms-card-interactive' : ''} ${innerClassName}`.trim()}>
        {children}
      </div>
      {footer && <div className="cms-tray-footer">{footer}</div>}
    </section>
  );
}

export interface KpiTrayCardProps {
  title: string;
  value: string;
  unit?: string;
  slot?: ReactNode;
  footerLeft?: ReactNode;
  footerRight?: ReactNode;
  testId?: string;
}

/**
 * Standardized KPI Tray Card: title -> 16px -> Geist Mono value + right slot -> tray footer.
 */
export function KpiTrayCard({
  title, value, unit, slot, footerLeft, footerRight, testId,
}: KpiTrayCardProps) {
  return (
    <TrayCard
      testId={testId}
      footer={(footerLeft || footerRight) ? (
        <>
          <div className="min-w-0 truncate">{footerLeft}</div>
          {footerRight && <div className="shrink-0">{footerRight}</div>}
        </>
      ) : undefined}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="truncate text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>{title}</div>
          <div className="mt-4 flex items-baseline gap-1.5">
            <span className="font-mono-data text-2xl font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
              {value}
            </span>
            {unit && (
              <span className="font-mono-data text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                {unit}
              </span>
            )}
          </div>
        </div>
        {slot && <div className="shrink-0 self-end">{slot}</div>}
      </div>
    </TrayCard>
  );
}
