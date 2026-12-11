"use client";

import React, { useState } from "react";
import { StatusPill } from "@/components/ui/StatusPill";
import type { SemanticTone, WhyAttributionDrivers } from "@/components/ui/tokens";

export interface WhyAttributionBarProps {
  drivers: WhyAttributionDrivers;
  title?: string;
  compact?: boolean;
  className?: string;
}

interface DriverSpec {
  key: keyof WhyAttributionDrivers;
  labelFa: string;
  tone: SemanticTone;
  barBg: string;
  dotBg: string;
}

const DRIVER_SPECS: DriverSpec[] = [
  {
    key: "stockout_pct",
    labelFa: "قفسه خالی / کسری موجودی",
    tone: "leakage",
    barBg: "bg-[var(--finance-leakage)]",
    dotBg: "bg-[var(--finance-leakage)]",
  },
  {
    key: "price_gap_pct",
    labelFa: "شکاف قیمت با هم‌گروه",
    tone: "warning",
    barBg: "bg-[var(--finance-warning)]",
    dotBg: "bg-[var(--finance-warning)]",
  },
  {
    key: "trend_campaign_pct",
    labelFa: "ترند / کمپین تبلیغاتی",
    tone: "ai",
    barBg: "bg-[var(--finance-ai)]",
    dotBg: "bg-[var(--finance-ai)]",
  },
  {
    key: "seasonality_pct",
    labelFa: "تغییر فصل / تقویم شمسی",
    tone: "profit",
    barBg: "bg-[var(--finance-profit)]",
    dotBg: "bg-[var(--finance-profit)]",
  },
];

export function WhyAttributionBar({
  drivers,
  title = "موتور چراگرایی انتقال تقاضا (Why-Attribution)",
  compact = false,
  className = "",
}: WhyAttributionBarProps) {
  const [hoveredKey, setHoveredKey] = useState<keyof WhyAttributionDrivers | null>(null);

  const rawTotal =
    drivers.stockout_pct +
    drivers.price_gap_pct +
    drivers.trend_campaign_pct +
    drivers.seasonality_pct;
  const safeTotal = rawTotal > 0 ? rawTotal : 100;
  const sumValid = Math.abs(rawTotal - 100) <= 0.2;

  const normalized = DRIVER_SPECS.map((spec) => {
    const raw = Math.max(0, drivers[spec.key]);
    const pct = (raw / safeTotal) * 100;
    return { ...spec, raw, pct };
  });

  const ariaSummary = normalized
    .map((d) => `${d.labelFa}: ${d.raw.toFixed(1)}%`)
    .join("، ");

  return (
    <div
      className={`rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] px-3.5 py-3 space-y-2.5 ${className}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11.5px] font-bold text-[var(--text-primary)] truncate">
          {title}
        </span>
        <StatusPill tone={sumValid ? "profit" : "warning"}>
          <span>جمع کل:</span>
          <span dir="ltr" className="tabular-num">
            {rawTotal.toFixed(0)}%
          </span>
        </StatusPill>
      </div>

      {/* 100% Stacked Segmented Bar */}
      <div
        role="img"
        aria-label={`${title} — ${ariaSummary}`}
        className="h-3 w-full rounded-full overflow-hidden flex gap-0.5 bg-[var(--bg-canvas)] p-0.5 border border-[var(--border-hairline)]"
      >
        {normalized.map((seg) => (
          <div
            key={seg.key}
            onMouseEnter={() => setHoveredKey(seg.key)}
            onMouseLeave={() => setHoveredKey(null)}
            title={`${seg.labelFa}: ${seg.raw.toFixed(1)}%`}
            style={{ width: `${seg.pct.toFixed(2)}%` }}
            className={`h-full first:rounded-s-full last:rounded-e-full transition-[opacity,transform] duration-[var(--duration-fast)] ${
              seg.barBg
            } ${
              hoveredKey && hoveredKey !== seg.key ? "opacity-45" : "opacity-100"
            }`}
          />
        ))}
      </div>

      {/* 4-Driver Legend */}
      <div
        className={`grid gap-1.5 ${
          compact ? "grid-cols-2" : "grid-cols-1 sm:grid-cols-2"
        }`}
      >
        {normalized.map((seg) => (
          <div
            key={seg.key}
            onMouseEnter={() => setHoveredKey(seg.key)}
            onMouseLeave={() => setHoveredKey(null)}
            className={`flex items-center justify-between gap-2 rounded-[var(--radius-xs)] px-2 py-1 border transition-colors duration-[var(--duration-fast)] ${
              hoveredKey === seg.key
                ? "border-[var(--border-strong)] bg-[var(--bg-surface-hover)]"
                : "border-transparent bg-transparent"
            }`}
          >
            <span className="flex items-center gap-1.5 min-w-0">
              <span className={`h-2 w-2 rounded-full shrink-0 ${seg.dotBg}`} />
              <span className="text-[10.5px] font-medium text-[var(--text-secondary)] truncate">
                {seg.labelFa}
              </span>
            </span>
            <span
              dir="ltr"
              className="tabular-num text-[11px] font-bold text-[var(--text-primary)] shrink-0"
            >
              {seg.raw.toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
