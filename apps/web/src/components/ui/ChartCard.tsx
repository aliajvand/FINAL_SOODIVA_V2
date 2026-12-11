"use client";

import React from "react";

interface ChartCardProps {
  title: string;
  subtitle?: string;
  badge?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  fillHeight?: boolean;
  bodyClassName?: string;
}

export function ChartCard({
  title,
  subtitle,
  badge,
  action,
  children,
  className = "",
  fillHeight = false,
  bodyClassName = "",
}: ChartCardProps) {
  return (
    <section
      className={`liquid-glass rounded-[var(--card-radius)] px-4 py-3 flex flex-col min-w-0 ${
        fillHeight ? "h-full min-h-0 overflow-hidden" : ""
      } ${className}`}
    >
      <header className="flex items-center justify-between gap-2 shrink-0 pb-2">
        <div className="min-w-0 flex items-center gap-2">
          <h3 className="text-[13px] font-bold text-[var(--text-primary)] truncate">
            {title}
          </h3>
          {badge && (
            <span className="shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold bg-[var(--brand-accent-soft)] text-[var(--brand-accent)] border border-[var(--brand-accent-border)] whitespace-nowrap">
              {badge}
            </span>
          )}
          {subtitle && (
            <span
              className={`hidden ${
                action ? "2xl:inline" : "xl:inline"
              } text-[11px] text-[var(--text-muted)] truncate`}
            >
              · {subtitle}
            </span>
          )}
        </div>
        {action && <div className="shrink-0 flex items-center gap-1.5">{action}</div>}
      </header>

      <div
        className={`w-full min-w-0 ${
          fillHeight ? "flex-1 min-h-0 flex flex-col overflow-hidden" : ""
        } ${bodyClassName}`}
      >
        {children}
      </div>
    </section>
  );
}
