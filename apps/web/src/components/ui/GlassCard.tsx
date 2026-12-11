"use client";

import React from "react";
import {
  SEMANTIC_BADGE_CLASSES,
  SEMANTIC_BORDER_ACCENT_CLASSES,
  type SemanticTone,
} from "@/components/ui/tokens";

export type GlassCardVariant = "default" | "elevated" | "subtle" | "interactive";
export type GlassCardPadding = "none" | "sm" | "md" | "lg";

export interface GlassCardProps {
  variant?: GlassCardVariant;
  tone?: SemanticTone;
  title?: React.ReactNode;
  subtitle?: React.ReactNode;
  badge?: React.ReactNode;
  action?: React.ReactNode;
  padding?: GlassCardPadding;
  fillHeight?: boolean;
  as?: "section" | "div" | "article";
  className?: string;
  bodyClassName?: string;
  children: React.ReactNode;
}

const VARIANT_CLASSES: Record<GlassCardVariant, string> = {
  default: "liquid-glass",
  elevated: "liquid-glass-elevated",
  subtle: "liquid-pill",
  interactive: "liquid-glass glass-interactive cursor-pointer",
};

const PADDING_CLASSES: Record<GlassCardPadding, string> = {
  none: "",
  sm: "px-3 py-2.5",
  md: "px-4 py-3",
  lg: "px-5 py-4",
};

export function GlassCard({
  variant = "default",
  tone,
  title,
  subtitle,
  badge,
  action,
  padding = "md",
  fillHeight = false,
  as = "section",
  className = "",
  bodyClassName = "",
  children,
}: GlassCardProps) {
  const Tag = as;
  const toneBorder = tone ? SEMANTIC_BORDER_ACCENT_CLASSES[tone] : "";
  const badgeTone = tone ?? "accent";

  return (
    <Tag
      className={`rounded-[var(--card-radius)] flex flex-col min-w-0 ${VARIANT_CLASSES[variant]} ${PADDING_CLASSES[padding]} ${toneBorder} ${
        fillHeight ? "h-full min-h-0 overflow-hidden" : ""
      } ${className}`}
    >
      {(title || action || badge) && (
        <header className="flex items-center justify-between gap-2 shrink-0 pb-2.5">
          <div className="min-w-0 flex items-center gap-2">
            {title && (
              <h3 className="text-[13px] font-bold text-[var(--text-primary)] truncate">
                {title}
              </h3>
            )}
            {badge && (
              <span
                className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold border whitespace-nowrap ${SEMANTIC_BADGE_CLASSES[badgeTone]}`}
              >
                {badge}
              </span>
            )}
            {subtitle && (
              <span className="hidden xl:inline text-[11px] text-[var(--text-muted)] truncate">
                · {subtitle}
              </span>
            )}
          </div>
          {action && <div className="shrink-0 flex items-center gap-1.5">{action}</div>}
        </header>
      )}
      <div
        className={`w-full min-w-0 ${
          fillHeight ? "flex-1 min-h-0 flex flex-col overflow-hidden" : ""
        } ${bodyClassName}`}
      >
        {children}
      </div>
    </Tag>
  );
}
