"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { StatusPill } from "@/components/ui/StatusPill";
import type { DataHealthStatus, SemanticTone } from "@/components/ui/tokens";

export interface DataHealthBadgeProps {
  status: DataHealthStatus;
  label?: string;
  score?: number;
  passedTests?: number;
  totalTests?: number;
  size?: "sm" | "md";
  className?: string;
}

const STATUS_META: Record<
  DataHealthStatus,
  {
    tone: SemanticTone;
    defaultLabel: string;
    Icon: React.ComponentType<{ className?: string }>;
    pulse?: boolean;
  }
> = {
  VERIFIED_ZERO_LEAK: {
    tone: "profit",
    defaultLabel: "تضمین ضدنشت",
    Icon: ShieldCheck,
  },
  READY: {
    tone: "profit",
    defaultLabel: "داده آماده",
    Icon: CheckCircle2,
  },
  DEGRADED: {
    tone: "warning",
    defaultLabel: "کیفیت نیازمند بررسی",
    Icon: AlertTriangle,
  },
  BLOCKED: {
    tone: "leakage",
    defaultLabel: "مسدودشده در دروازه سلامت",
    Icon: ShieldAlert,
  },
  SYNCING: {
    tone: "ai",
    defaultLabel: "در حال همگام‌سازی",
    Icon: RefreshCw,
    pulse: true,
  },
};

export function DataHealthBadge({
  status,
  label,
  score,
  passedTests,
  totalTests,
  size = "sm",
  className = "",
}: DataHealthBadgeProps) {
  const meta = STATUS_META[status];
  const Icon = meta.Icon;
  const resolvedLabel = label ?? meta.defaultLabel;

  return (
    <StatusPill
      tone={meta.tone}
      size={size}
      pulseDot={meta.pulse}
      className={className}
      icon={
        <Icon
          className={`h-3.5 w-3.5 shrink-0 ${status === "SYNCING" ? "animate-spin" : ""}`}
        />
      }
    >
      <span className="inline-flex items-center gap-1.5">
        {typeof passedTests === "number" && typeof totalTests === "number" && (
          <span dir="ltr" className="tabular-num font-extrabold">
            {passedTests}/{totalTests}
          </span>
        )}
        <span>{resolvedLabel}</span>
        {typeof score === "number" && (
          <span dir="ltr" className="tabular-num opacity-90">
            ({score.toFixed(1)}%)
          </span>
        )}
      </span>
    </StatusPill>
  );
}
