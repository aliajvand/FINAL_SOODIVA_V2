"use client";

import React, { useId } from "react";
import { StatusPill } from "@/components/ui/StatusPill";
import { SEMANTIC_TEXT_CLASSES, type SemanticTone } from "@/components/ui/tokens";

export interface WhatIfSliderPreset {
  label: string;
  value: number;
}

export interface WhatIfSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  unit?: string;
  formatValue?: (val: number) => string;
  baselineValue?: number;
  tone?: SemanticTone;
  presets?: WhatIfSliderPreset[];
  helperText?: string;
  badge?: string;
  disabled?: boolean;
  className?: string;
}

export function WhatIfSlider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  unit = "",
  formatValue,
  baselineValue,
  tone = "ai",
  presets,
  helperText,
  badge,
  disabled = false,
  className = "",
}: WhatIfSliderProps) {
  const inputId = useId();
  const formatted = formatValue
    ? formatValue(value)
    : `${value > 0 && min < 0 ? "+" : ""}${value.toLocaleString("en-US")}${unit}`;

  const deltaFromBaseline =
    typeof baselineValue === "number" ? value - baselineValue : null;

  return (
    <div
      className={`rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] px-3.5 py-2.5 space-y-2 ${className}`}
    >
      <div className="flex items-center justify-between gap-2">
        <label
          htmlFor={inputId}
          className="text-[11.5px] font-bold text-[var(--text-primary)] truncate"
        >
          {label}
        </label>
        <div className="flex items-center gap-1.5 shrink-0">
          {badge && <StatusPill tone={tone}>{badge}</StatusPill>}
          <span
            dir="ltr"
            className={`tabular-num text-[13px] font-extrabold ${SEMANTIC_TEXT_CLASSES[tone]}`}
          >
            {formatted}
          </span>
        </div>
      </div>

      <input
        id={inputId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        dir="ltr"
        className="sanjeh-range-slider disabled:opacity-50 disabled:cursor-not-allowed"
      />

      <div className="flex items-center justify-between gap-2 text-[10px] text-[var(--text-muted)]">
        <div className="flex items-center gap-2 min-w-0">
          {helperText && <span className="truncate">{helperText}</span>}
          {deltaFromBaseline !== null && deltaFromBaseline !== 0 && (
            <span dir="ltr" className="tabular-num font-semibold text-[var(--text-secondary)]">
              (مبنا: {baselineValue}
              {unit})
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {presets && presets.length > 0 ? (
            presets.map((p) => {
              const isSelected = Math.abs(p.value - value) < 1e-6;
              return (
                <button
                  key={p.label}
                  type="button"
                  disabled={disabled}
                  onClick={() => onChange(p.value)}
                  className={`rounded-full px-2 py-0.5 text-[9.5px] font-bold border transition-colors duration-[var(--duration-fast)] cursor-pointer ${
                    isSelected
                      ? "bg-[var(--brand-accent-soft)] text-[var(--brand-accent)] border-[var(--brand-accent-border)]"
                      : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {p.label}
                </button>
              );
            })
          ) : (
            <span dir="ltr" className="tabular-num">
              {min}
              {unit} .. {max}
              {unit}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
