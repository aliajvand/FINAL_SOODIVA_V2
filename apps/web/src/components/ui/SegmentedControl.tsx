"use client";

import React from "react";
import { Lock } from "lucide-react";

export interface SegmentedOption<T extends string> {
  id: T;
  label: string;
  icon?: React.ReactNode;
  badge?: string;
  disabled?: boolean;
  lockReason?: string;
}

export interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (val: T) => void;
  ariaLabel?: string;
  size?: "sm" | "md";
  fullWidth?: boolean;
  className?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  ariaLabel = "انتخاب گزینه",
  size = "sm",
  fullWidth = false,
  className = "",
}: SegmentedControlProps<T>) {
  const padCls = size === "md" ? "px-3.5 py-1.5 text-[11.5px]" : "px-3 py-1 text-[11px]";

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex items-center gap-1 rounded-full p-1 liquid-pill ${
        fullWidth ? "w-full" : ""
      } ${className}`}
    >
      {options.map((opt) => {
        const active = opt.id === value;
        const locked = Boolean(opt.disabled || opt.lockReason);
        return (
          <button
            key={opt.id}
            type="button"
            role="tab"
            aria-selected={active}
            aria-disabled={locked}
            disabled={locked}
            title={opt.lockReason ?? opt.label}
            onClick={() => {
              if (!locked) onChange(opt.id);
            }}
            className={`${
              fullWidth ? "flex-1 justify-center" : ""
            } inline-flex items-center gap-1.5 rounded-full font-bold whitespace-nowrap transition-[background-color,color,box-shadow,transform] duration-[var(--duration-fast)] ease-[var(--ease-out)] ${padCls} ${
              locked
                ? "opacity-45 cursor-not-allowed text-[var(--text-muted)]"
                : active
                  ? "bg-[var(--brand-accent)] text-white shadow-sm cursor-pointer"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] cursor-pointer active:scale-[0.98]"
            }`}
          >
            {locked ? (
              <Lock className="h-3 w-3 shrink-0" />
            ) : (
              opt.icon && <span className="shrink-0 inline-flex items-center">{opt.icon}</span>
            )}
            <span>{opt.label}</span>
            {opt.badge && (
              <span
                dir="ltr"
                className={`tabular-num rounded-full px-1.5 py-0.2 text-[9.5px] font-bold ${
                  active
                    ? "bg-white/20 text-white"
                    : "bg-[var(--bg-surface-subtle)] text-[var(--text-muted)]"
                }`}
              >
                {opt.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
