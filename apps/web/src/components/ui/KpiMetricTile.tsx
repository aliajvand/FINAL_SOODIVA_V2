"use client";

import React, { useId } from "react";
import Link from "next/link";
import { ArrowDownRight, ArrowUpLeft, ArrowUpRight, Minus } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { StatusPill } from "@/components/ui/StatusPill";
import {
  SEMANTIC_DOT_CLASSES,
  SEMANTIC_TEXT_CLASSES,
  type SemanticTone,
} from "@/components/ui/tokens";

export interface KpiDelta {
  value: string;
  direction: "up" | "down" | "flat";
  positiveIsGood?: boolean;
}

export interface KpiMetricTileProps {
  label: string;
  value: React.ReactNode;
  unit?: string;
  delta?: KpiDelta;
  sublabel?: React.ReactNode;
  badge?: string;
  tone?: SemanticTone;
  sparkline?: number[];
  href?: string;
  loading?: boolean;
  className?: string;
}

function buildSparkPath(values: number[], width: number, height: number): string {
  if (values.length < 2) return "";
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  return values
    .map((v, idx) => {
      const x = (idx / (values.length - 1)) * width;
      const y = height - ((v - min) / span) * (height - 4) - 2;
      return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function KpiMetricTile({
  label,
  value,
  unit,
  delta,
  sublabel,
  badge,
  tone = "accent",
  sparkline,
  href,
  loading = false,
  className = "",
}: KpiMetricTileProps) {
  const sparkId = useId();

  if (loading) {
    return (
      <GlassCard padding="sm" className={`min-h-[86px] ${className}`}>
        <div className="space-y-2.5 animate-pulse">
          <div className="h-3 w-24 rounded-full bg-[var(--border-hairline)]" />
          <div className="h-6 w-32 rounded-[8px] bg-[var(--border-hairline)]" />
          <div className="h-2.5 w-20 rounded-full bg-[var(--border-hairline)]" />
        </div>
      </GlassCard>
    );
  }

  let deltaTone: SemanticTone = "neutral";
  if (delta) {
    const posGood = delta.positiveIsGood ?? true;
    if (delta.direction === "up") deltaTone = posGood ? "profit" : "leakage";
    else if (delta.direction === "down") deltaTone = posGood ? "leakage" : "profit";
  }

  const sparkPath = sparkline && sparkline.length >= 2 ? buildSparkPath(sparkline, 76, 24) : "";

  const content = (
    <div className="flex flex-col justify-between gap-2 min-w-0">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className={`h-2 w-2 rounded-full shrink-0 ${SEMANTIC_DOT_CLASSES[tone]}`} />
          <span className="text-[11px] font-semibold text-[var(--text-muted)] truncate">
            {label}
          </span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {badge && <StatusPill tone={tone}>{badge}</StatusPill>}
          {href && (
            <ArrowUpLeft className="h-3.5 w-3.5 text-[var(--text-muted)] opacity-70 transition-[opacity,transform] duration-[var(--duration-fast)] group-hover:opacity-100 group-hover:-translate-x-0.5 group-hover:-translate-y-0.5" />
          )}
        </div>
      </div>

      <div className="flex items-end justify-between gap-2 min-w-0">
        <div className="min-w-0 flex items-baseline gap-1.5">
          <span
            dir="ltr"
            className="tabular-num text-[20px] xl:text-[22px] font-extrabold text-[var(--text-primary)] leading-none tracking-tight"
          >
            {value}
          </span>
          {unit && (
            <span className="text-[10.5px] font-semibold text-[var(--text-muted)] truncate">
              {unit}
            </span>
          )}
        </div>

        {sparkPath && (
          <svg
            width={76}
            height={24}
            viewBox="0 0 76 24"
            aria-hidden="true"
            className={`shrink-0 overflow-visible ${SEMANTIC_TEXT_CLASSES[tone]}`}
          >
            <defs>
              <linearGradient id={sparkId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="currentColor" stopOpacity="0.28" />
                <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
              </linearGradient>
            </defs>
            <path d={`${sparkPath} L76,24 L0,24 Z`} fill={`url(#${sparkId})`} />
            <path
              d={sparkPath}
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        )}
      </div>

      {(delta || sublabel) && (
        <div className="flex items-center justify-between gap-2 min-w-0 pt-0.5 border-t border-[var(--border-hairline)]">
          {delta ? (
            <span
              className={`inline-flex items-center gap-1 text-[10.5px] font-bold tabular-num ${SEMANTIC_TEXT_CLASSES[deltaTone]}`}
            >
              {delta.direction === "up" && <ArrowUpRight className="h-3 w-3 shrink-0" />}
              {delta.direction === "down" && <ArrowDownRight className="h-3 w-3 shrink-0" />}
              {delta.direction === "flat" && <Minus className="h-3 w-3 shrink-0" />}
              <span dir="ltr">{delta.value}</span>
            </span>
          ) : (
            <span />
          )}
          {sublabel && (
            <span className="text-[10.5px] font-medium text-[var(--text-muted)] truncate text-end">
              {sublabel}
            </span>
          )}
        </div>
      )}
    </div>
  );

  if (href) {
    return (
      <Link href={href} className={`group block min-w-0 ${className}`}>
        <GlassCard variant="interactive" padding="sm" className="h-full">
          {content}
        </GlassCard>
      </Link>
    );
  }

  return (
    <GlassCard padding="sm" className={className}>
      {content}
    </GlassCard>
  );
}
