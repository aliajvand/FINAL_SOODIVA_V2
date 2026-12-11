"use client";

import React from "react";
import Link from "next/link";
import { ArrowUpLeft, RotateCcw, Undo2, X } from "lucide-react";
import { SegmentedControl } from "@/components/ui/SegmentedControl";
import {
  normalizeTone,
  SEMANTIC_BADGE_CLASSES,
  SEMANTIC_DOT_CLASSES,
  type LegacyTone,
} from "@/components/ui/tokens";

export { SegmentedControl };
export type Tone = LegacyTone;

export function Num({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span dir="ltr" className={`tabular-num inline-block [unicode-bidi:isolate] ${className}`}>
      {children}
    </span>
  );
}

export function GlassBadge({
  children,
  tone = "neutral",
  className = "",
}: {
  children: React.ReactNode;
  tone?: Tone;
  className?: string;
}) {
  const semantic = normalizeTone(tone);
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10.5px] font-bold ${SEMANTIC_BADGE_CLASSES[semantic]} ${className}`}
    >
      {children}
    </span>
  );
}

export function KpiCard({
  label,
  value,
  sublabel,
  badge,
  tone = "accent",
  href,
  className = "",
}: {
  label: string;
  value: React.ReactNode;
  sublabel?: React.ReactNode;
  badge?: string;
  tone?: Tone;
  href?: string;
  className?: string;
}) {
  const semantic = normalizeTone(tone);
  const inner = (
    <>
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className={`h-2 w-2 rounded-full shrink-0 ${SEMANTIC_DOT_CLASSES[semantic]}`} />
          <span className="text-[11px] font-semibold text-[var(--text-muted)] truncate">
            {label}
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {badge && <GlassBadge tone={tone}>{badge}</GlassBadge>}
          {href && (
            <ArrowUpLeft className="h-3 w-3 text-[var(--text-muted)] opacity-60 group-hover:opacity-100 group-hover:text-[var(--brand-accent)] transition-opacity duration-[var(--duration-fast)]" />
          )}
        </div>
      </div>
      <div className="mt-1 flex items-baseline justify-between gap-2 min-w-0">
        <div className="text-[19px] xl:text-[21px] font-extrabold text-[var(--text-primary)] tabular-num leading-tight shrink-0">
          {value}
        </div>
        {sublabel && (
          <span className="text-[10.5px] font-medium text-[var(--text-muted)] truncate min-w-0 text-end">
            {sublabel}
          </span>
        )}
      </div>
    </>
  );

  if (href) {
    return (
      <Link
        href={href}
        className={`group liquid-glass glass-interactive rounded-[var(--card-radius)] px-3.5 py-2.5 flex flex-col justify-between min-w-0 hover:border-[var(--brand-accent-border)] cursor-pointer ${className}`}
      >
        {inner}
      </Link>
    );
  }

  return (
    <div
      className={`liquid-glass rounded-[var(--card-radius)] px-3.5 py-2.5 flex flex-col justify-between min-w-0 ${className}`}
    >
      {inner}
    </div>
  );
}

export function AppleSegmentedSwitch({
  items,
  activeHref,
  className = "",
}: {
  items: { href: string; label: string }[];
  activeHref: string;
  className?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label="تغییر زیرنما"
      className={`inline-flex items-center gap-1 rounded-full p-1 liquid-pill shrink-0 ${className}`}
    >
      {items.map((item) => {
        const active = activeHref === item.href;
        return (
          <Link
            key={item.href}
            href={item.href}
            role="tab"
            aria-selected={active}
            className={`whitespace-nowrap rounded-full px-3.5 py-1 text-[11px] font-bold transition-[background-color,color,box-shadow] duration-[var(--duration-fast)] ${
              active
                ? "bg-[var(--brand-accent)] text-white shadow-sm"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]"
            }`}
          >
            {item.label}
          </Link>
        );
      })}
    </div>
  );
}

export function UndoResetBar({
  canUndo,
  isDirty,
  onUndo,
  onReset,
  activeFilterLabel,
  className = "",
}: {
  canUndo: boolean;
  isDirty: boolean;
  onUndo: () => void;
  onReset: () => void;
  activeFilterLabel?: string | null;
  className?: string;
}) {
  return (
    <div className={`inline-flex items-center gap-1.5 shrink-0 ${className}`}>
      {activeFilterLabel && (
        <span className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--brand-accent)] border-[var(--brand-accent-border)] whitespace-nowrap">
          فیلتر: {activeFilterLabel}
        </span>
      )}
      <button
        type="button"
        onClick={onUndo}
        disabled={!canUndo}
        title="بازگشت به تغییر قبلی"
        className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--text-primary)] flex items-center gap-1 whitespace-nowrap cursor-pointer hover:border-[var(--brand-accent-border)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors duration-[var(--duration-fast)]"
      >
        <Undo2 className="h-3 w-3" />
        <span>بازگشت به قبلی</span>
      </button>
      <button
        type="button"
        onClick={onReset}
        disabled={!isDirty}
        title="بازنشانی فیلترها و تنظیمات همین صفحه"
        className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--text-muted)] hover:text-[var(--text-primary)] flex items-center gap-1 whitespace-nowrap cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition-colors duration-[var(--duration-fast)]"
      >
        <RotateCcw className="h-3 w-3" />
        <span>بازنشانی</span>
      </button>
    </div>
  );
}

export function BottomSheet({
  open,
  onClose,
  title,
  subtitle,
  children,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-[var(--z-drawer)] flex items-end justify-center bg-black/50 backdrop-blur-sm p-2 sm:p-4"
      onClick={onClose}
    >
      <div
        className="liquid-glass-elevated w-full max-w-4xl max-h-[82dvh] rounded-[26px] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[var(--border-hairline)] shrink-0">
          <div>
            <h3 className="text-[14px] font-extrabold text-[var(--text-primary)]">
              {title}
            </h3>
            {subtitle && (
              <p className="text-[11px] text-[var(--text-muted)] mt-0.5">
                {subtitle}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="بستن پنجره"
            className="h-8 w-8 rounded-full liquid-pill flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer transition-colors duration-[var(--duration-fast)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex-1 min-h-0 overflow-y-auto glass-scroll p-4">
          {children}
        </div>
      </div>
    </div>
  );
}
