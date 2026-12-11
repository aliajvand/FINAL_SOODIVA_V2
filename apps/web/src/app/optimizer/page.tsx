"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  AlertCircle,
  ArrowUpLeft,
  CheckCircle2,
  Layers,
  Lock,
  PackagePlus,
  Play,
  ShieldCheck,
  Unlock,
} from "lucide-react";
import {
  AppShell,
  ChartCard,
  DynamicPlotlyChart,
  ExecutiveTable,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  SegmentedControl,
  StatusPill,
  UndoResetBar,
  WhatIfSlider,
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
  type PlotlyClickPoint,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, apiPost, formatTomanM, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import {
  buildFilterQueryString,
  DEFAULT_GLOBAL_FILTERS,
  isGlobalFilterDirty,
} from "@/lib/globalFilter";
import { usePageHistory } from "@/lib/usePageHistory";

interface OptRecommendation {
  sku_id: string;
  sku_name: string;
  category: string;
  base_price: number;
  optimal_price: number;
  price_change_pct: number;
  allocated_qty: number;
  inventory_cap: number;
  base_margin: number;
  optimal_margin: number;
  margin_delta_pct: number;
  is_locked: boolean;
}

interface SmartBundlePair {
  bundle_id: string;
  slow_sku_id: string;
  slow_sku_name: string;
  anchor_sku_id: string;
  anchor_sku_name: string;
  category: string;
  bundle_discount_pct: number;
  bundle_price: number;
  preserved_margin_pct: number;
  clearance_boost_pct: number;
  projected_bundle_margin: number;
}

interface AbcTierInfo {
  allocated_toman: number;
  share_pct: number;
  bounds_pct: number[];
  within_bounds: boolean;
  sku_count: number;
}

interface OptResponse {
  status: string;
  solve_time_ms: number;
  data_transparency?: DataTransparencyMeta;
  summary_diff: {
    baseline_revenue: number;
    optimal_revenue: number;
    baseline_margin: number;
    optimal_margin: number;
    net_margin_lift_pct: number;
    achieved_portfolio_margin_pct: number;
    stockout_reduction_pct: number;
    cannibalization_protected_value: number;
  };
  optimizers_curse_guard: {
    naive_expected_lift_pct: number;
    calibrated_shrunk_lift_pct: number;
    mc_p10_lift_pct: number;
    prob_positive_lift_pct: number;
  };
  smart_bundles?: {
    status: string;
    cash_floor_locked: boolean;
    cash_floor_margin_pct: number;
    cash_floor_violations: number;
    bundles: SmartBundlePair[];
  };
  abc_capital_allocation?: {
    enabled: boolean;
    total_budget_toman: number;
    all_tiers_within_bounds: boolean;
    tiers: Record<"A_CORE" | "B_EMERGING" | "C_SLOW_MOVING", AbcTierInfo>;
  };
  fair_pricing_guardrail?: {
    enabled: boolean;
    compliant: boolean;
    max_inter_cluster_spread_pct: number;
    max_observed_cluster_spread_pct: number;
    max_markup_over_cost_pct: number;
    max_observed_markup_pct: number;
    blocked_gouging_count: number;
    rules_enforced?: string[];
  };
  recommendations: OptRecommendation[];
  infeasibility_report?: {
    message_fa?: string;
    iis_conflicts?: { constraint_fa?: string; suggestion_fa?: string }[];
  } | null;
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
  history_depth_months?: number;
}

type OptimizerTab = "margin" | "bundling" | "table";

interface OptimizerFilterState {
  tab: OptimizerTab;
  maxUpPct: number;
  minMarginPct: number;
  cashFloorLocked: boolean;
  fairPricingGuard: boolean;
  cvarWeight: number;
  cannib: boolean;
  invCap: boolean;
  abcTierA: number;
  abcTierB: number;
  abcTierC: number;
  selectedCategory: string;
  selectedSkuId: string | null;
  lockedPrices: Record<string, number>;
  filters: GlobalFilterParams;
}

const INITIAL_OPT_STATE: OptimizerFilterState = {
  tab: "margin",
  maxUpPct: 12,
  minMarginPct: 20,
  cashFloorLocked: true,
  fairPricingGuard: true,
  cvarWeight: 20,
  cannib: true,
  invCap: true,
  abcTierA: 65,
  abcTierB: 25,
  abcTierC: 10,
  selectedCategory: "ALL",
  selectedSkuId: null,
  lockedPrices: {},
  filters: DEFAULT_GLOBAL_FILTERS,
};

function shortSkuName(name: string): string {
  const words = name.trim().split(/\s+/);
  return words.length <= 3 ? name : words.slice(0, 3).join(" ");
}

function OptimizerPageInner() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);
  const searchParams = useSearchParams();

  const [opt, setOpt] = useState<OptResponse | null>(() =>
    peekApiCache<OptResponse>("/optimize/default"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [solving, setSolving] = useState(false);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<OptimizerFilterState>(INITIAL_OPT_STATE);
  const didMountRef = useRef(false);
  const appliedParamRef = useRef<string>("");

  useEffect(() => {
    const skuParam = searchParams.get("sku");
    const tabParam = searchParams.get("tab");
    const key = `${skuParam ?? ""}|${tabParam ?? ""}`;
    if (!key.replace(/\|/g, "") || appliedParamRef.current === key) return;
    appliedParamRef.current = key;
    patch({
      selectedSkuId: skuParam || state.selectedSkuId,
      tab: tabParam === "bundling" ? "bundling" : tabParam === "table" ? "table" : state.tab,
    });
  }, [searchParams, patch, state.selectedSkuId, state.tab]);

  const filterQs = useMemo(() => buildFilterQueryString(state.filters), [state.filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<OptResponse>(`/optimize/default${suffix}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([o, ing]) => {
        setOpt(o);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  const effectiveMaxUpPct = state.fairPricingGuard ? Math.min(state.maxUpPct, 15) : state.maxUpPct;
  const solveKey = `${effectiveMaxUpPct}|${state.minMarginPct}|${state.cashFloorLocked}|${state.fairPricingGuard}|${state.abcTierA}|${state.abcTierB}|${state.abcTierC}|${state.cvarWeight}|${state.cannib}|${state.invCap}|${JSON.stringify(state.lockedPrices)}`;

  const buildOptimizePayload = () => ({
    max_price_increase_pct: effectiveMaxUpPct / 100,
    max_price_decrease_pct: 0.08,
    min_portfolio_margin_pct: state.minMarginPct / 100,
    enable_cannibalization: state.cannib,
    respect_inventory_cap: state.invCap,
    cvar_risk_weight: state.cvarWeight / 100,
    locked_sku_prices: state.lockedPrices,
    enable_smart_bundling: true,
    cash_floor_locked: state.cashFloorLocked,
    enable_abc_capital_allocation: true,
    abc_tier_a_bounds: [Math.max(0.5, (state.abcTierA - 5) / 100), Math.min(0.75, (state.abcTierA + 5) / 100)],
    abc_tier_b_bounds: [Math.max(0.15, (state.abcTierB - 5) / 100), Math.min(0.4, (state.abcTierB + 5) / 100)],
    abc_tier_c_bounds: [Math.max(0.05, (state.abcTierC - 5) / 100), Math.min(0.2, (state.abcTierC + 5) / 100)],
    enable_fair_pricing_guardrail: state.fairPricingGuard,
  });

  useEffect(() => {
    if (!didMountRef.current) {
      didMountRef.current = true;
      return;
    }
    const timer = window.setTimeout(async () => {
      setSolving(true);
      try {
        const res = await apiPost<OptResponse>("/optimize/run", buildOptimizePayload());
        setOpt(res);
      } catch {
        /* graceful */
      } finally {
        setSolving(false);
      }
    }, 220);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [solveKey]);

  const runSolveNow = async () => {
    setSolving(true);
    try {
      const res = await apiPost<OptResponse>("/optimize/run", buildOptimizePayload());
      setOpt(res);
    } catch {
      /* graceful */
    } finally {
      setSolving(false);
    }
  };

  const transparency = opt?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const historyDepthMonths = transparency?.history_depth_months ?? ingestion?.history_depth_months ?? 36;

  const categories = useMemo(
    () => Array.from(new Set((opt?.recommendations ?? []).map((r) => r.category).filter(Boolean))),
    [opt],
  );

  const visibleRecs = useMemo(() => {
    const all = opt?.recommendations ?? [];
    if (state.selectedCategory === "ALL") return all;
    return all.filter((r) => r.category === state.selectedCategory);
  }, [opt, state.selectedCategory]);

  const selectedSku = useMemo(
    () =>
      state.selectedSkuId
        ? (opt?.recommendations ?? []).find((r) => r.sku_id === state.selectedSkuId) ?? null
        : null,
    [opt, state.selectedSkuId],
  );

  const marginTraces = useMemo(() => {
    const top = visibleRecs.slice(0, 8);
    if (!top.length) return [];
    const labels = top.map((r) => shortSkuName(r.sku_name));
    const fullNames = top.map((r) => r.sku_name);
    return [
      {
        type: "bar",
        name: "سود فعلی (میلیون تومان)",
        x: labels,
        y: top.map((r) => Number(((r.base_margin * scaleFactor) / 1_000_000).toFixed(2))),
        customdata: fullNames,
        hovertemplate: "%{customdata}<br>سود فعلی: %{y}M<extra></extra>",
        marker: {
          color: top.map((r) =>
            !state.selectedSkuId || r.sku_id === state.selectedSkuId
              ? colors.neutral
              : colors.neutralSoft,
          ),
          cornerradius: 6,
        },
      },
      {
        type: "bar",
        name: "سود بهینه M8 (میلیون تومان)",
        x: labels,
        y: top.map((r) => Number(((r.optimal_margin * scaleFactor) / 1_000_000).toFixed(2))),
        customdata: fullNames,
        hovertemplate: "%{customdata}<br>سود بهینه: %{y}M<extra></extra>",
        marker: {
          color: top.map((r) =>
            !state.selectedSkuId || r.sku_id === state.selectedSkuId
              ? colors.profit
              : colors.profitSoft,
          ),
          cornerradius: 6,
        },
      },
    ];
  }, [visibleRecs, state.selectedSkuId, scaleFactor, colors]);

  const smartBundles: SmartBundlePair[] = useMemo(() => {
    const raw = opt?.smart_bundles?.bundles ?? [];
    if (state.selectedCategory === "ALL") return raw;
    return raw.filter((b) => b.category === state.selectedCategory);
  }, [opt, state.selectedCategory]);

  const bundleColumns: ExecutiveColumn<SmartBundlePair>[] = [
    {
      key: "slow_sku_name",
      header: "کالای کم‌گردش / رسوبی",
      sortable: true,
      sortValue: (b) => b.slow_sku_name,
      render: (b) => <span className="font-bold text-[var(--finance-warning)]">{b.slow_sku_name}</span>,
    },
    {
      key: "anchor_sku_name",
      header: "کالای پرفروش لنگر",
      sortable: true,
      sortValue: (b) => b.anchor_sku_name,
      render: (b) => <span className="font-bold text-[var(--finance-profit)]">{b.anchor_sku_name}</span>,
    },
    {
      key: "bundle_discount_pct",
      header: "تخفیف باندل",
      numeric: true,
      sortable: true,
      sortValue: (b) => b.bundle_discount_pct,
      render: (b) => (
        <StatusPill tone="ai">
          <Num>-{b.bundle_discount_pct.toFixed(1)}%</Num>
        </StatusPill>
      ),
    },
    {
      key: "preserved_margin_pct",
      header: "کف سود حفظ‌شده",
      numeric: true,
      sortable: true,
      sortValue: (b) => b.preserved_margin_pct,
      render: (b) => (
        <StatusPill tone="profit">
          <Num>{b.preserved_margin_pct.toFixed(1)}%</Num>
        </StatusPill>
      ),
    },
    {
      key: "clearance_boost_pct",
      header: "تسریع تخلیه انبار",
      numeric: true,
      sortable: true,
      sortValue: (b) => b.clearance_boost_pct,
      render: (b) => <Num>+{b.clearance_boost_pct.toFixed(1)}%</Num>,
    },
  ];

  const recColumns: ExecutiveColumn<OptRecommendation>[] = [
    {
      key: "sku_name",
      header: "محصول (SKU)",
      sortable: true,
      sortValue: (r) => r.sku_name,
      render: (r) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{r.sku_name}</div>
          <div className="text-[10px] text-[var(--text-muted)]">{r.category}</div>
        </div>
      ),
    },
    {
      key: "optimal_price",
      header: "قیمت بهینه",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.optimal_price,
      render: (r) => <Num>{r.optimal_price.toLocaleString("en-US")}</Num>,
    },
    {
      key: "margin_delta_pct",
      header: "رشد سود",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.margin_delta_pct,
      render: (r) => (
        <StatusPill tone="profit">
          <Num>+{r.margin_delta_pct.toFixed(1)}%</Num>
        </StatusPill>
      ),
    },
    {
      key: "lock",
      header: "قفل قیمت",
      align: "end",
      render: (r) => {
        const isLocked = state.lockedPrices[r.sku_id] !== undefined;
        return (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              toggleLockSku(r);
            }}
            className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold inline-flex items-center gap-1 cursor-pointer"
          >
            {isLocked ? (
              <>
                <Unlock className="h-3 w-3 text-[var(--finance-warning)]" />
                <span>آزاد</span>
              </>
            ) : (
              <>
                <Lock className="h-3 w-3 text-[var(--brand-accent)]" />
                <span>قفل</span>
              </>
            )}
          </button>
        );
      },
    },
  ];

  const handleBarClick = (pt: PlotlyClickPoint) => {
    const top = visibleRecs.slice(0, 8);
    const hit =
      (typeof pt.pointIndex === "number" ? top[pt.pointIndex] : undefined) ||
      top.find((r) => r.sku_name === pt.label);
    if (!hit) return;
    patch({ selectedSkuId: state.selectedSkuId === hit.sku_id ? null : hit.sku_id });
  };

  const toggleLockSku = (sku: OptRecommendation) => {
    const nextLocked = { ...state.lockedPrices };
    if (nextLocked[sku.sku_id] !== undefined) {
      delete nextLocked[sku.sku_id];
    } else {
      nextLocked[sku.sku_id] = sku.base_price;
    }
    patch({ lockedPrices: nextLocked });
  };

  const abcTiers = opt?.abc_capital_allocation?.tiers;
  const liveShareA = abcTiers?.A_CORE?.share_pct ?? state.abcTierA;
  const liveShareB = abcTiers?.B_EMERGING?.share_pct ?? state.abcTierB;
  const liveShareC = abcTiers?.C_SLOW_MOVING?.share_pct ?? state.abcTierC;
  const tierAToman = (abcTiers?.A_CORE?.allocated_toman ?? 0) * scaleFactor;
  const tierBToman = (abcTiers?.B_EMERGING?.allocated_toman ?? 0) * scaleFactor;
  const tierCToman = (abcTiers?.C_SLOW_MOVING?.allocated_toman ?? 0) * scaleFactor;
  const fairGuard = opt?.fair_pricing_guardrail;

  return (
    <AppShell
      title="بهینه‌ساز سود، باندل سودآور و سپر قیمت منصفانه (M8)"
      subtitle="قفل کف حاشیه سود نقدی، تخصیص سرمایه سه‌سطحی A/B/C و باندل هوشمند کالاهای رسوبی"
      activeModuleId="M8"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={state.filters}
          onChange={(next) => patch({ filters: next })}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={historyDepthMonths}
          canUndo={canUndo}
          isDirty={isDirty || isGlobalFilterDirty(state.filters)}
          onUndo={undo}
          onReset={reset}
        />
      }
      actions={
        <div className="flex items-center gap-1.5 flex-wrap">
          <StatusPill
            tone={fairGuard?.compliant !== false && state.fairPricingGuard ? "profit" : "warning"}
            icon={<ShieldCheck className="h-3.5 w-3.5" />}
          >
            {fairGuard?.enabled
              ? `سپر قیمت منصفانه (اسپرد ${fairGuard.max_observed_cluster_spread_pct}% ≤ ${fairGuard.max_inter_cluster_spread_pct}%)`
              : state.fairPricingGuard
                ? "سپر قیمت منصفانه فعال"
                : "سپر قیمت غیرفعال"}
          </StatusPill>
          <button
            type="button"
            onClick={runSolveNow}
            disabled={solving}
            className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer shadow-sm disabled:opacity-60 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{solving ? "در حال حل MILP..." : "اجرای بهینه‌ساز MILP"}</span>
          </button>
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Category Chips + Workspace Tabs */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <SegmentedControl
              value={state.tab}
              onChange={(t) => patch({ tab: t })}
              options={[
                { id: "margin", label: "بهینه‌سازی قیمت و سود" },
                { id: "bundling", label: "باندل سودآور کالاهای رسوبی" },
                { id: "table", label: "جدول و قفل قیمت SKU" },
              ]}
            />
            <button
              type="button"
              onClick={() => patch({ selectedCategory: "ALL", selectedSkuId: null })}
              className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                state.selectedCategory === "ALL"
                  ? "bg-[var(--brand-accent)] text-white"
                  : "liquid-pill text-[var(--text-muted)]"
              }`}
            >
              همه دسته‌ها
            </button>
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() =>
                  patch({
                    selectedCategory: state.selectedCategory === cat ? "ALL" : cat,
                    selectedSkuId: null,
                  })
                }
                className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                  state.selectedCategory === cat
                    ? "bg-[var(--brand-accent)] text-white"
                    : "liquid-pill text-[var(--text-muted)]"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
          <UndoResetBar canUndo={canUndo} isDirty={isDirty} onUndo={undo} onReset={reset} />
        </div>

        {/* 4 KPI Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="رشد سود نقدی سبد (M8)"
            value={opt ? `+${opt.summary_diff.net_margin_lift_pct.toFixed(2)}%` : "—"}
            sublabel={
              opt
                ? `تعدیل‌شده Guard: +${opt.optimizers_curse_guard.calibrated_shrunk_lift_pct.toFixed(1)}%`
                : undefined
            }
            badge={opt ? `${opt.solve_time_ms}ms` : undefined}
            tone="profit"
            loading={!opt}
          />
          <KpiMetricTile
            label="حاشیه سود تحقق‌یافته سبد"
            value={opt ? `${opt.summary_diff.achieved_portfolio_margin_pct.toFixed(1)}%` : "—"}
            sublabel={`کف قفل‌شده CFO: ${state.minMarginPct}%`}
            tone="accent"
            loading={!opt}
          />
          <KpiMetricTile
            label="ارزش محافظت‌شده از هم‌خواری"
            value={opt ? formatTomanM(opt.summary_diff.cannibalization_protected_value * scaleFactor) : "—"}
            unit="تومان"
            sublabel={`کاهش کسری انبار: ${opt?.summary_diff.stockout_reduction_pct ?? 0}%`}
            tone="ai"
            loading={!opt}
          />
          <KpiMetricTile
            label="احتمال مثبت ماندن رشد سود"
            value={opt ? `${opt.optimizers_curse_guard.prob_positive_lift_pct.toFixed(1)}%` : "—"}
            sublabel={`اقلام قفل‌شده: ${Object.keys(state.lockedPrices).length} قلم`}
            tone={opt?.status === "OPTIMAL" ? "profit" : "leakage"}
            loading={!opt}
          />
        </div>

        {/* 3-Tier A/B/C Capital Allocation Bar */}
        <GlassCard
          title="تخصیص بودجه سرمایه سه‌سطحی (A / B / C Capital Allocation)"
          subtitle="تقسیم بهینه سرمایه تأمین بین هسته پایدار، رشد نوظهور و آزمون کنترل‌شده"
          badge="قانون ۶۰–۷۰ / ۲۰–۳۰ / ۵–۱۵"
          action={
            <SegmentedControl
              value={`${state.abcTierA}-${state.abcTierB}-${state.abcTierC}`}
              onChange={(preset) => {
                const [a, b, c] = preset.split("-").map(Number);
                patch({ abcTierA: a, abcTierB: b, abcTierC: c });
              }}
              options={[
                { id: "65-25-10", label: "متوازن (۶۵/۲۵/۱۰)" },
                { id: "70-20-10", label: "محافظه‌کار (۷۰/۲۰/۱۰)" },
                { id: "60-25-15", label: "توسعه‌ای (۶۰/۲۵/۱۵)" },
              ]}
            />
          }
        >
          <div className="space-y-2">
            <div className="h-3.5 w-full rounded-full overflow-hidden flex gap-0.5 bg-[var(--bg-canvas)] p-0.5 border border-[var(--border-hairline)]">
              <div
                style={{ width: `${liveShareA}%` }}
                className="h-full rounded-s-full bg-[var(--finance-profit)] transition-[width] duration-[var(--duration-base)]"
              />
              <div
                style={{ width: `${liveShareB}%` }}
                className="h-full bg-[var(--finance-ai)] transition-[width] duration-[var(--duration-base)]"
              />
              <div
                style={{ width: `${liveShareC}%` }}
                className="h-full rounded-e-full bg-[var(--finance-warning)] transition-[width] duration-[var(--duration-base)]"
              />
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px]">
              <div className="liquid-pill rounded-[var(--radius-sm)] px-3 py-1.5 flex items-center justify-between">
                <span className="font-bold text-[var(--finance-profit)]">
                  A هسته سودآور (<Num>{liveShareA}%</Num>)
                </span>
                <Num className="font-extrabold text-[var(--text-primary)]">{formatTomanM(tierAToman)}</Num>
              </div>
              <div className="liquid-pill rounded-[var(--radius-sm)] px-3 py-1.5 flex items-center justify-between">
                <span className="font-bold text-[var(--finance-ai)]">
                  B رشد نوظهور (<Num>{liveShareB}%</Num>)
                </span>
                <Num className="font-extrabold text-[var(--text-primary)]">{formatTomanM(tierBToman)}</Num>
              </div>
              <div className="liquid-pill rounded-[var(--radius-sm)] px-3 py-1.5 flex items-center justify-between">
                <span className="font-bold text-[var(--finance-warning)]">
                  C آزمون کنترل‌شده (<Num>{liveShareC}%</Num>)
                </span>
                <Num className="font-extrabold text-[var(--text-primary)]">{formatTomanM(tierCToman)}</Num>
              </div>
            </div>
          </div>
        </GlassCard>

        {/* Main 12-Col Controls + Workspace */}
        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-4">
            <GlassCard title="قیود CFO و قفل کف سود نقدی" tone="accent">
              <div className="space-y-2.5">
                <WhatIfSlider
                  label="سقف رشد قیمت مجاز (%)"
                  value={state.maxUpPct}
                  min={2}
                  max={25}
                  step={1}
                  unit="%"
                  tone="warning"
                  helperText={state.fairPricingGuard ? "محدودشده توسط سپر قیمت منصفانه (حداکثر ۱۵%)" : undefined}
                  onChange={(v) => patch({ maxUpPct: v })}
                />

                <div className="space-y-1.5">
                  <WhatIfSlider
                    label="کف حاشیه سود نقدی الزامی (%)"
                    value={state.minMarginPct}
                    min={10}
                    max={45}
                    step={1}
                    unit="%"
                    tone="profit"
                    disabled={state.cashFloorLocked}
                    badge={state.cashFloorLocked ? "قفل CFO" : "آزاد"}
                    onChange={(v) => patch({ minMarginPct: v })}
                  />
                  <button
                    type="button"
                    onClick={() => patch({ cashFloorLocked: !state.cashFloorLocked })}
                    className="liquid-pill w-full rounded-[var(--radius-sm)] px-3 py-1.5 text-[11px] font-bold flex items-center justify-between cursor-pointer"
                  >
                    <span>قفل سخت‌گیرانه کف سود نقدی</span>
                    <span className="inline-flex items-center gap-1 text-[var(--finance-profit)]">
                      {state.cashFloorLocked ? <Lock className="h-3.5 w-3.5" /> : <Unlock className="h-3.5 w-3.5" />}
                      <span>{state.cashFloorLocked ? "قفل است" : "باز برای تغییر"}</span>
                    </span>
                  </button>
                </div>

                <WhatIfSlider
                  label="وزن ریسک CVaR در برابر نوسان (%)"
                  value={state.cvarWeight}
                  min={0}
                  max={60}
                  step={5}
                  unit="%"
                  tone="ai"
                  onChange={(v) => patch({ cvarWeight: v })}
                />

                <label className="liquid-pill rounded-[var(--radius-sm)] px-3 py-2 flex items-center justify-between text-[11px] font-bold cursor-pointer">
                  <span>سپر قیمت منصفانه (بر پایه COGS و خوشه)</span>
                  <input
                    type="checkbox"
                    checked={state.fairPricingGuard}
                    onChange={(e) => patch({ fairPricingGuard: e.target.checked })}
                    className="h-4 w-4 accent-[var(--finance-profit)]"
                  />
                </label>

                <label className="liquid-pill rounded-[var(--radius-sm)] px-3 py-2 flex items-center justify-between text-[11px] font-bold cursor-pointer">
                  <span>لحاظ انتقال تقاضا و سقف انبار</span>
                  <input
                    type="checkbox"
                    checked={state.cannib && state.invCap}
                    onChange={(e) => patch({ cannib: e.target.checked, invCap: e.target.checked })}
                    className="h-4 w-4 accent-[var(--brand-accent)]"
                  />
                </label>

                {opt?.status === "INFEASIBLE" ? (
                  <div className="rounded-[var(--radius-md)] border border-[var(--finance-leakage-border)] bg-[var(--finance-leakage-soft)] p-2.5 text-[11px] text-[var(--finance-leakage)] flex items-start gap-2">
                    <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                    <div>
                      <div className="font-bold">تضاد قیدها (IIS Conflict Resolver)</div>
                      <div className="mt-0.5 opacity-90">
                        {opt.infeasibility_report?.iis_conflicts?.[0]?.suggestion_fa ||
                          "کف حاشیه سود را کاهش دهید یا قفل کف سود را آزاد کنید."}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-[var(--radius-md)] border border-[var(--finance-profit-border)] bg-[var(--finance-profit-soft)] p-2.5 text-[11px] text-[var(--finance-profit)] flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-bold">
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                      <span>{solving ? "در حال حل MILP..." : "راه‌حل بدون تخطی از قیود"}</span>
                    </span>
                    <Link
                      href="/topology?mode=demand_transference"
                      className="text-[10px] underline inline-flex items-center gap-0.5"
                    >
                      <span>گراف انتقال</span>
                      <ArrowUpLeft className="h-3 w-3" />
                    </Link>
                  </div>
                )}
              </div>
            </GlassCard>
          </div>

          <div className="col-span-12 lg:col-span-8">
            {state.tab === "margin" && (
              <ChartCard
                title="مقایسه سود فعلی در برابر سود بهینه M8"
                subtitle="روی ستون هر کالا کلیک کنید تا قفل قیمت آن را مدیریت کنید"
                badge={selectedSku ? `انتخاب: ${selectedSku.sku_name}` : undefined}
              >
                <DynamicPlotlyChart
                  height={375}
                  data={marginTraces}
                  onPointClick={handleBarClick}
                  layout={{
                    barmode: "group",
                    legend: { orientation: "h", y: 1.08, x: 0.5, xanchor: "center" },
                    margin: { t: 28, r: 16, b: 74, l: 46 },
                    xaxis: { tickangle: -18, tickfont: { size: 10 } },
                  }}
                />
              </ChartCard>
            )}

            {state.tab === "bundling" && (
              <GlassCard
                title="باندل سودآور کالاهای رسوبی (Margin-Safe Smart Bundling)"
                subtitle={`ترکیب کالای کم‌گردش با کالای پرفروش لنگر · نقض کف نقدینگی: ${opt?.smart_bundles?.cash_floor_violations ?? 0}`}
                badge={`${smartBundles.length} بسته پیشنهادی`}
                tone="profit"
                action={
                  <StatusPill tone="profit" icon={<PackagePlus className="h-3.5 w-3.5" />}>
                    جایگزین تخفیف کور
                  </StatusPill>
                }
              >
                <ExecutiveTable
                  columns={bundleColumns}
                  rows={smartBundles}
                  rowKey={(b) => b.bundle_id}
                  density="comfortable"
                  maxHeight={365}
                  ariaLabel="جدول باندل سودآور کالاهای رسوبی"
                />
              </GlassCard>
            )}

            {state.tab === "table" && (
              <GlassCard
                title="جدول کامل قیمت‌گذاری بهینه و قفل قیمت SKUها"
                badge={`${visibleRecs.length} کالا`}
                action={
                  <StatusPill tone="ai" icon={<Layers className="h-3.5 w-3.5" />}>
                    کلیک برای قفل/آزادسازی
                  </StatusPill>
                }
              >
                <ExecutiveTable
                  columns={recColumns}
                  rows={visibleRecs}
                  rowKey={(r) => r.sku_id}
                  selectedRowKey={state.selectedSkuId}
                  onRowClick={(r) => patch({ selectedSkuId: r.sku_id })}
                  density="compact"
                  maxHeight={365}
                  ariaLabel="جدول قیمت‌گذاری بهینه M8"
                />
              </GlassCard>
            )}
          </div>
        </div>
      </div>
    </AppShell>
  );
}

export default function OptimizerPage() {
  return (
    <Suspense fallback={null}>
      <OptimizerPageInner />
    </Suspense>
  );
}
