"use client";

import React from "react";
import {
  SEMANTIC_BADGE_CLASSES,
  SEMANTIC_DOT_CLASSES,
  type SemanticTone,
} from "@/components/ui/tokens";

export interface StatusPillProps {
  children: React.ReactNode;
  tone?: SemanticTone;
  pulseDot?: boolean;
  icon?: React.ReactNode;
  size?: "sm" | "md";
  className?: string;
  "data-testid"?: string;
}

export function StatusPill({
  children,
  tone = "neutral",
  pulseDot = false,
  icon,
  size = "sm",
  className = "",
  "data-testid": dataTestId,
}: StatusPillProps) {
  const sizeCls =
    size === "md"
      ? "px-3 py-1 text-[11.5px] gap-2"
      : "px-2.5 py-0.5 text-[10.5px] gap-1.5";

  return (
    <span
      data-testid={dataTestId}
      className={`inline-flex items-center rounded-full border font-bold whitespace-nowrap transition-colors duration-[var(--duration-fast)] ${sizeCls} ${SEMANTIC_BADGE_CLASSES[tone]} ${className}`}
    >
      {pulseDot && (
        <span className="relative flex h-2 w-2 shrink-0" aria-hidden="true">
          <span
            className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-60 ${SEMANTIC_DOT_CLASSES[tone]}`}
          />
          <span
            className={`relative inline-flex h-2 w-2 rounded-full ${SEMANTIC_DOT_CLASSES[tone]}`}
          />
        </span>
      )}
      {icon && <span className="shrink-0 inline-flex items-center">{icon}</span>}
      <span>{children}</span>
    </span>
  );
}
