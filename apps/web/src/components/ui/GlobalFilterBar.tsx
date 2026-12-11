"use client";

import React from "react";
import { Calendar, Filter, Layers, MapPin, Package, RotateCcw, Search, Undo2 } from "lucide-react";
import { StatusPill } from "@/components/ui/StatusPill";
import type { GlobalFilterParams } from "@/components/ui/tokens";

export interface FilterOption {
  value: string;
  label: string;
}

export interface GlobalFilterBarProps {
  filters: GlobalFilterParams;
  onChange: (next: GlobalFilterParams) => void;
  totalRowCount?: number;
  filteredRowCount?: number;
  activeDatasetName?: string;
  historyDepthMonths?: number;
  regions?: FilterOption[];
  categories?: FilterOption[];
  clusters?: FilterOption[];
  canUndo?: boolean;
  isDirty?: boolean;
  onUndo?: () => void;
  onReset?: () => void;
  compact?: boolean;
  className?: string;
}

const DEFAULT_PERIOD_PRESETS: { id: string; label: string; from: string; to: string }[] = [
  { id: "1403-FULL", label: "کل سال ۱۴۰۳", from: "1403-01-01", to: "1403-12-29" },
  { id: "1403-H2", label: "نیمه دوم ۱۴۰۳", from: "1403-07-01", to: "1403-12-29" },
  { id: "1403-Q4", label: "زمستان ۱۴۰۳", from: "1403-10-01", to: "1403-12-29" },
  { id: "ALL-36M", label: "کل افق ۳۶ ماهه", from: "1401-01-01", to: "1403-12-29" },
];

const DEFAULT_REGIONS: FilterOption[] = [
  { value: "ALL", label: "همه مناطق" },
  { value: "TEHRAN", label: "تهران و البرز" },
  { value: "ISFAHAN", label: "اصفهان و مرکز" },
  { value: "KHORASAN", label: "خراسان" },
  { value: "FARS", label: "فارس و جنوب" },
  { value: "AZARBAIJAN", label: "آذربایجان" },
];

const DEFAULT_CATEGORIES: FilterOption[] = [
  { value: "ALL", label: "همه دسته‌ها" },
  { value: "DAIRY", label: "لبنیات و پروتئین" },
  { value: "BEVERAGE", label: "نوشیدنی" },
  { value: "SNACK", label: "تنقلات و بیسکویت" },
  { value: "OIL_RICE", label: "کالاهای اساسی و روغن" },
  { value: "HYGIENE", label: "بهداشتی و شوینده" },
];

const DEFAULT_CLUSTERS: FilterOption[] = [
  { value: "ALL", label: "همه خوشه‌های M1" },
  { value: "C0", label: "C0 — خریداران کلان پایدار" },
  { value: "C1", label: "C1 — حساس به قیمت" },
  { value: "C2", label: "C2 — شکارچیان پروموشن" },
  { value: "C3", label: "C3 — خرده‌فروشان کم‌حجم" },
  { value: "C4", label: "C4 — متمایل به ریزش" },
];

export const GlobalFilterBar = React.memo(function GlobalFilterBar({
  filters,
  onChange,
  totalRowCount,
  filteredRowCount,
  activeDatasetName,
  historyDepthMonths,
  regions = DEFAULT_REGIONS,
  categories = DEFAULT_CATEGORIES,
  clusters = DEFAULT_CLUSTERS,
  canUndo = false,
  isDirty = false,
  onUndo,
  onReset,
  compact = false,
  className = "",
}: GlobalFilterBarProps) {
  const activePeriodKey =
    DEFAULT_PERIOD_PRESETS.find(
      (p) => p.from === filters.jalali_from && p.to === filters.jalali_to,
    )?.id ?? "1403-FULL";

  const updateField = <K extends keyof GlobalFilterParams>(key: K, val: GlobalFilterParams[K]) => {
    onChange({ ...filters, [key]: val });
  };

  const handlePeriodChange = (presetId: string) => {
    const found = DEFAULT_PERIOD_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    onChange({ ...filters, jalali_from: found.from, jalali_to: found.to });
  };

  const hasRowCounter =
    typeof filteredRowCount === "number" && typeof totalRowCount === "number";
  const pctVisible =
    hasRowCounter && totalRowCount > 0
      ? Math.round((filteredRowCount / totalRowCount) * 100)
      : 100;

  return (
    <section
      aria-label="نوار فیلتر سراسری و شفافیت داده"
      className={`liquid-glass rounded-[var(--radius-md)] px-3 py-2 flex flex-wrap items-center justify-between gap-2 ${className}`}
    >
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <span className="inline-flex items-center gap-1.5 text-[11px] font-bold text-[var(--text-muted)] shrink-0">
          <Filter className="h-3.5 w-3.5 text-[var(--brand-accent)]" />
          <span className="hidden sm:inline">فیلتر سراسری:</span>
        </span>

        {/* Jalali Date Range Preset */}
        <label className="liquid-pill rounded-full px-2.5 py-1 min-h-[34px] inline-flex items-center gap-1.5 text-[11px] text-[var(--text-primary)]">
          <Calendar className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
          <select
            aria-label="بازه زمانی شمسی"
            value={activePeriodKey}
            onChange={(e) => handlePeriodChange(e.target.value)}
            className="bg-transparent text-[11px] font-bold text-[var(--text-primary)] focus:outline-none cursor-pointer"
          >
            {DEFAULT_PERIOD_PRESETS.map((p) => (
              <option key={p.id} value={p.id} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                {p.label}
              </option>
            ))}
          </select>
        </label>

        {/* Region */}
        <label className="liquid-pill rounded-full px-2.5 py-1 min-h-[34px] inline-flex items-center gap-1.5 text-[11px] text-[var(--text-primary)]">
          <MapPin className="h-3.5 w-3.5 text-[var(--text-muted)] shrink-0" />
          <select
            aria-label="انتخاب منطقه"
            value={filters.region_id ?? "ALL"}
            onChange={(e) => updateField("region_id", e.target.value)}
            className="bg-transparent text-[11px] font-semibold text-[var(--text-primary)] focus:outline-none cursor-pointer"
          >
            {regions.map((r) => (
              <option key={r.value} value={r.value} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                {r.label}
              </option>
            ))}
          </select>
        </label>

        {!compact && (
          <>
            {/* Category */}
            <label className="liquid-pill rounded-full px-2.5 py-1 min-h-[34px] inline-flex items-center gap-1.5 text-[11px] text-[var(--text-primary)]">
              <Package className="h-3.5 w-3.5 text-[var(--text-muted)] shrink-0" />
              <select
                aria-label="انتخاب دسته‌کالا"
                value={filters.category_id ?? "ALL"}
                onChange={(e) => updateField("category_id", e.target.value)}
                className="bg-transparent text-[11px] font-semibold text-[var(--text-primary)] focus:outline-none cursor-pointer"
              >
                {categories.map((c) => (
                  <option key={c.value} value={c.value} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                    {c.label}
                  </option>
                ))}
              </select>
            </label>

            {/* M1 Cluster */}
            <label className="liquid-pill rounded-full px-2.5 py-1 min-h-[34px] inline-flex items-center gap-1.5 text-[11px] text-[var(--text-primary)]">
              <Layers className="h-3.5 w-3.5 text-[var(--text-muted)] shrink-0" />
              <select
                aria-label="انتخاب خوشه رفتاری M1"
                value={filters.cluster_id ?? "ALL"}
                onChange={(e) => updateField("cluster_id", e.target.value)}
                className="bg-transparent text-[11px] font-semibold text-[var(--text-primary)] focus:outline-none cursor-pointer"
              >
                {clusters.map((cl) => (
                  <option key={cl.value} value={cl.value} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                    {cl.label}
                  </option>
                ))}
              </select>
            </label>

            {/* SKU Search */}
            <label className="liquid-pill rounded-full px-2.5 py-1 min-h-[34px] inline-flex items-center gap-1.5 text-[11px]">
              <Search className="h-3.5 w-3.5 text-[var(--text-muted)] shrink-0" />
              <input
                type="search"
                aria-label="جستجوی کد SKU"
                placeholder="کد SKU..."
                value={filters.sku_id && filters.sku_id !== "ALL" ? filters.sku_id : ""}
                onChange={(e) => updateField("sku_id", e.target.value.trim() || "ALL")}
                className="w-24 bg-transparent text-[11px] font-semibold text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              />
            </label>
          </>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2 shrink-0">
        {activeDatasetName && (
          <StatusPill tone="neutral" data-testid="active-dataset-name">
            <span className="truncate max-w-[180px]" title={activeDatasetName}>
              {activeDatasetName.split("(")[0].trim()}
            </span>
          </StatusPill>
        )}

        {hasRowCounter && (
          <StatusPill tone="ai">
            <span className="inline-flex items-center gap-1" data-testid="filtered-row-count">
              <span>نمایش</span>
              <span dir="ltr" className="tabular-num font-extrabold">
                {filteredRowCount.toLocaleString("en-US")}
              </span>
              <span>از</span>
              <span dir="ltr" className="tabular-num font-bold">
                {totalRowCount.toLocaleString("en-US")}
              </span>
              <span>ردیف</span>
              <span dir="ltr" className="tabular-num opacity-80">
                ({pctVisible}%)
              </span>
            </span>
          </StatusPill>
        )}

        {typeof historyDepthMonths === "number" && (
          <StatusPill tone={historyDepthMonths >= 36 ? "profit" : "neutral"}>
            <span>عمق سابقه:</span>
            <span dir="ltr" className="tabular-num">
              {historyDepthMonths}M
            </span>
          </StatusPill>
        )}

        {onUndo && (
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            title="بازگشت به فیلتر قبلی"
            className="liquid-pill rounded-full px-2.5 py-1 min-h-[32px] text-[10.5px] font-bold text-[var(--text-primary)] inline-flex items-center gap-1 hover:border-[var(--border-strong)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors duration-[var(--duration-fast)] cursor-pointer"
          >
            <Undo2 className="h-3 w-3" />
            <span>بازگشت</span>
          </button>
        )}

        {onReset && (
          <button
            type="button"
            onClick={onReset}
            disabled={!isDirty}
            title="بازنشانی فیلترها"
            className="liquid-pill rounded-full px-2.5 py-1 min-h-[32px] text-[10.5px] font-bold text-[var(--text-muted)] hover:text-[var(--text-primary)] inline-flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed transition-colors duration-[var(--duration-fast)] cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" />
            <span>بازنشانی</span>
          </button>
        )}
      </div>
    </section>
  );
});
