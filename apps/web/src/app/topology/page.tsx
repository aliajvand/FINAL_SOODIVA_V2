"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowUpLeft, GitMerge, Package, Sparkles } from "lucide-react";
import {
  AppShell,
  BottomSheet,
  ChartCard,
  DynamicPlotlyChart,
  ExecutiveTable,
  GlassCard,
  GlobalFilterBar,
  Num,
  SegmentedControl,
  StatusPill,
  UndoResetBar,
  WhyAttributionBar,
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
  type ModuleId,
  type PlotlyClickPoint,
  type WhyAttributionDrivers,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, formatTomanM, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import {
  buildFilterQueryString,
  DEFAULT_GLOBAL_FILTERS,
  isGlobalFilterDirty,
} from "@/lib/globalFilter";
import { usePageHistory } from "@/lib/usePageHistory";

interface ClusterNode {
  id: string;
  label_fa: string;
  pricing_zone: string;
  x: number;
  y: number;
  color: string;
  node_count: number;
  impact_score: number;
  sub_items?: {
    id: string;
    name_fa: string;
    metric_label: string;
    progress_pct: number;
    region: string;
  }[];
}

interface ApiTransferenceEdge {
  source_sku_id: string;
  source_sku_name_fa: string;
  target_sku_id: string;
  target_sku_name_fa: string;
  transfer_probability: number;
  migrated_volume_units: number;
  migrated_value_toman: number;
  why_attribution: WhyAttributionDrivers;
}

interface MigrationTimeBucket {
  jalali_period: string;
  source_sku_id: string;
  target_sku_id: string;
  migrated_volume_units: number;
  migrated_value_toman: number;
  dominant_driver: "stockout" | "price_gap" | "trend_campaign" | "seasonality";
}

interface TopologyResponse {
  mode: string;
  period_month: string;
  data_transparency?: DataTransparencyMeta;
  clusters: ClusterNode[];
  edges: { source: string; target: string; weight: number }[];
  impact_ranking: {
    id: string;
    label_fa: string;
    sub_fa: string;
    value_display: string;
    bar_pct: number;
    tone: string;
  }[];
  focal_dual_wing?: {
    center: { id: string; label_fa: string; subtitle_fa: string };
    left_wing_title_fa: string;
    left_wing: { id: string; label_fa: string; badge_fa: string }[];
    right_wing_title_fa: string;
    right_wing: { id: string; label_fa: string; badge_fa: string }[];
  };
  detail_rows: {
    id: string;
    name_fa: string;
    region: string;
    manager: string;
    metric_1: string;
    metric_2: string;
    status: string;
  }[];
  product_nodes?: ProductNode[];
  transference_edges?: ApiTransferenceEdge[];
  migration_timeline?: MigrationTimeBucket[];
  why_attribution_summary?: WhyAttributionDrivers | null;
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
  history_depth_months?: number;
}

interface ProductNode {
  sku_id: string;
  sku_name_fa: string;
  category: string;
  brand?: string;
  price_tier?: string;
  current_price_toman: number;
  days_of_cover: number;
  is_stockout: boolean;
  own_price_elasticity: number;
  velocity_tier: "A_CORE" | "B_EMERGING" | "C_SLOW_MOVING";
  x: number;
  y: number;
  why_attribution: WhyAttributionDrivers;
}

interface TransferenceEdge {
  id: string;
  source_sku_id: string;
  source_name: string;
  target_sku_id: string;
  target_name: string;
  transfer_probability_pct: number;
  migrated_volume_units: number;
  migrated_value_toman: number;
  dominant_driver_fa: string;
}

type TopologyMode =
  | "network_churn"
  | "demand_shocks"
  | "price_cannibalization"
  | "demand_transference";

interface TopologyPageState {
  mode: TopologyMode;
  selectedClusterId: string | null;
  selectedSkuId: string | null;
  minTransferProbPct: number;
  filters: GlobalFilterParams;
}

const INITIAL_TOPO_STATE: TopologyPageState = {
  mode: "network_churn",
  selectedClusterId: null,
  selectedSkuId: null,
  minTransferProbPct: 5,
  filters: DEFAULT_GLOBAL_FILTERS,
};

function dominantDriverFa(w: WhyAttributionDrivers): string {
  const entries: [string, number][] = [
    ["کسری موجودی (Stockout)", w.stockout_pct],
    ["شکاف قیمتی", w.price_gap_pct],
    ["ترند و کمپین", w.trend_campaign_pct],
    ["فصلیت و تقویم", w.seasonality_pct],
  ];
  entries.sort((a, b) => b[1] - a[1]);
  return entries[0][0];
}

function TopologyPageInner() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);
  const searchParams = useSearchParams();

  const [data, setData] = useState<TopologyResponse | null>(() =>
    peekApiCache<TopologyResponse>("/topology/graph?mode=network_churn"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<TopologyPageState>(INITIAL_TOPO_STATE);
  const appliedModeRef = useRef<string>("");

  useEffect(() => {
    const modeParam = searchParams.get("mode");
    if (!modeParam || appliedModeRef.current === modeParam) return;
    if (
      modeParam === "network_churn" ||
      modeParam === "demand_shocks" ||
      modeParam === "price_cannibalization" ||
      modeParam === "demand_transference"
    ) {
      appliedModeRef.current = modeParam;
      patch({ mode: modeParam });
    }
  }, [searchParams, patch]);

  const filterQs = useMemo(() => buildFilterQueryString(state.filters), [state.filters]);

  useEffect(() => {
    const focalParam =
      state.mode === "demand_transference"
        ? state.selectedSkuId
          ? `&focal_id=${encodeURIComponent(state.selectedSkuId)}`
          : ""
        : state.selectedClusterId
          ? `&focal_id=${encodeURIComponent(state.selectedClusterId)}`
          : "";
    const filterPart = filterQs ? `&${filterQs}` : "";

    Promise.all([
      apiGet<TopologyResponse>(`/topology/graph?mode=${state.mode}${focalParam}${filterPart}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([topo, ing]) => {
        setData(topo);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [state.mode, state.selectedClusterId, state.selectedSkuId, filterQs]);

  const transparency = data?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const historyDepthMonths = transparency?.history_depth_months ?? ingestion?.history_depth_months ?? 36;

  // Mode 4 Product-Centric Nodes & Transference Edges directly from live M9 FastAPI response
  const productNodes: ProductNode[] = useMemo(() => data?.product_nodes ?? [], [data?.product_nodes]);

  const focalProduct = useMemo(() => {
    if (!productNodes.length) return null;
    if (state.selectedSkuId) {
      return productNodes.find((n) => n.sku_id === state.selectedSkuId) ?? productNodes[0];
    }
    const edgeSrcId = data?.transference_edges?.[0]?.source_sku_id;
    return (edgeSrcId ? productNodes.find((n) => n.sku_id === edgeSrcId) : undefined) ?? productNodes[0];
  }, [productNodes, state.selectedSkuId, data?.transference_edges]);

  const transferenceEdges: TransferenceEdge[] = useMemo(() => {
    const rawEdges = data?.transference_edges ?? [];
    if (!rawEdges.length) return [];
    const mapped = rawEdges
      .map((e) => ({
        id: `${e.source_sku_id}->${e.target_sku_id}`,
        source_sku_id: e.source_sku_id,
        source_name: e.source_sku_name_fa || e.source_sku_id,
        target_sku_id: e.target_sku_id,
        target_name: e.target_sku_name_fa || e.target_sku_id,
        transfer_probability_pct: Number((e.transfer_probability * 100).toFixed(1)),
        migrated_volume_units: Math.round(e.migrated_volume_units * scaleFactor),
        migrated_value_toman: Math.round(e.migrated_value_toman * scaleFactor),
        dominant_driver_fa: dominantDriverFa(e.why_attribution),
      }))
      .filter((e) => e.transfer_probability_pct >= state.minTransferProbPct);

    if (state.selectedSkuId) {
      const connected = mapped.filter(
        (e) => e.source_sku_id === state.selectedSkuId || e.target_sku_id === state.selectedSkuId,
      );
      if (connected.length > 0) return connected;
    }
    return mapped;
  }, [data?.transference_edges, scaleFactor, state.minTransferProbPct, state.selectedSkuId]);

  const migrationStreamTraces = useMemo(() => {
    const timeline = data?.migration_timeline ?? [];
    if (!timeline.length) return [];

    const byPeriodDriver = new Map<string, Record<string, number>>();
    for (const b of timeline) {
      const entry = byPeriodDriver.get(b.jalali_period) ?? {
        stockout: 0,
        price_gap: 0,
        trend_campaign: 0,
        seasonality: 0,
      };
      entry[b.dominant_driver] = (entry[b.dominant_driver] ?? 0) + b.migrated_volume_units * scaleFactor;
      byPeriodDriver.set(b.jalali_period, entry);
    }

    const periods = Array.from(byPeriodDriver.keys()).slice(0, 12);
    const driverMeta: { key: "stockout" | "price_gap" | "trend_campaign" | "seasonality"; name: string; color: string }[] = [
      { key: "stockout", name: "کسری موجودی", color: colors.leakage },
      { key: "price_gap", name: "شکاف قیمتی", color: colors.warning },
      { key: "trend_campaign", name: "ترند و کمپین", color: colors.ai },
      { key: "seasonality", name: "فصلیت و تقویم", color: colors.profit },
    ];
    return driverMeta.map((d) => ({
      type: "bar",
      name: d.name,
      x: periods,
      y: periods.map((p) => Math.round(byPeriodDriver.get(p)?.[d.key] ?? 0)),
      marker: { color: d.color, cornerradius: 4 },
    }));
  }, [data?.migration_timeline, scaleFactor, colors]);

  const mode4Bounds = useMemo(() => {
    if (!productNodes.length) return { xRange: [50, 950], yRange: [0, 560] };
    const xs = productNodes.map((n) => n.x);
    const ys = productNodes.map((n) => n.y);
    return {
      xRange: [Math.min(...xs) - 70, Math.max(...xs) + 70],
      yRange: [Math.min(...ys) - 55, Math.max(...ys) + 75],
    };
  }, [productNodes]);

  const mode4GraphTraces = useMemo(() => {
    if (!productNodes.length || !focalProduct) return [];
    const byId = Object.fromEntries(productNodes.map((n) => [n.sku_id, n]));
    const edgeX: (number | null)[] = [];
    const edgeY: (number | null)[] = [];
    for (const e of transferenceEdges) {
      const s = byId[e.source_sku_id];
      const t = byId[e.target_sku_id];
      if (s && t) {
        edgeX.push(s.x, t.x, null);
        edgeY.push(s.y, t.y, null);
      }
    }
    return [
      {
        type: "scatter",
        mode: "lines",
        x: edgeX,
        y: edgeY,
        line: { color: colors.ai, width: 2.2 },
        hoverinfo: "none",
        showlegend: false,
      },
      {
        type: "scatter",
        mode: "markers+text",
        x: productNodes.map((n) => n.x),
        y: productNodes.map((n) => n.y),
        text: productNodes.map((n) => n.sku_name_fa),
        textposition: "top center",
        customdata: productNodes.map((n) => n.sku_id),
        marker: {
          size: productNodes.map((n) => (n.sku_id === focalProduct.sku_id ? 42 : 28)),
          color: productNodes.map((n) =>
            n.sku_id === focalProduct.sku_id
              ? colors.accent
              : n.is_stockout
                ? colors.leakage
                : colors.profit,
          ),
          line: { width: 2, color: colors.textPrimary },
        },
        hovertemplate: "%{text}<extra></extra>",
        showlegend: false,
      },
    ];
  }, [productNodes, focalProduct, transferenceEdges, colors]);

  // Modes 1-3 cluster graph
  const activeCluster = useMemo(() => {
    if (!data?.clusters?.length) return null;
    if (state.selectedClusterId) {
      return data.clusters.find((c) => c.id === state.selectedClusterId) ?? data.clusters[0];
    }
    return data.clusters[0];
  }, [data, state.selectedClusterId]);

  const graphBounds = useMemo(() => {
    const xs = (data?.clusters ?? []).map((c) => c.x);
    const ys = (data?.clusters ?? []).map((c) => c.y);
    if (!xs.length || !ys.length) {
      return { xRange: [-100, 700], yRange: [-100, 500] };
    }
    return {
      xRange: [Math.min(...xs) - 75, Math.max(...xs) + 75],
      yRange: [Math.min(...ys) - 50, Math.max(...ys) + 65],
    };
  }, [data]);

  const graphTraces = useMemo(() => {
    if (!data?.clusters?.length) return [];
    const byId = Object.fromEntries(data.clusters.map((c) => [c.id, c]));
    const edgeX: (number | null)[] = [];
    const edgeY: (number | null)[] = [];
    for (const e of data.edges || []) {
      const s = byId[e.source];
      const t = byId[e.target];
      if (s && t) {
        edgeX.push(s.x, t.x, null);
        edgeY.push(s.y, t.y, null);
      }
    }
    const selId = state.selectedClusterId;
    return [
      {
        type: "scatter",
        mode: "lines",
        x: edgeX,
        y: edgeY,
        line: { color: colors.borderStrong, width: 1.8 },
        hoverinfo: "none",
        showlegend: false,
      },
      {
        type: "scatter",
        mode: "markers+text",
        x: data.clusters.map((c) => c.x),
        y: data.clusters.map((c) => c.y),
        text: data.clusters.map((c) => c.label_fa),
        textposition: "top center",
        marker: {
          size: data.clusters.map((c) => {
            const base = Math.max(24, Math.min(44, c.impact_score * 0.72));
            return selId === c.id ? base + 10 : base;
          }),
          color: data.clusters.map((c, idx) => {
            const palette = [colors.accent, colors.ai, colors.profit, colors.warning, colors.leakage];
            return palette[idx % palette.length];
          }),
          opacity: data.clusters.map((c) => (!selId || selId === c.id ? 0.96 : 0.35)),
          line: { width: 2, color: colors.textPrimary },
        },
        hovertemplate: "%{text}<extra></extra>",
        showlegend: false,
      },
    ];
  }, [data, state.selectedClusterId, colors]);

  const handleNodeClick = (pt: PlotlyClickPoint) => {
    if (pt.curveNumber !== 1) return;
    if (state.mode === "demand_transference") {
      const hit =
        (typeof pt.customdata === "string"
          ? productNodes.find((n) => n.sku_id === pt.customdata)
          : undefined) ||
        (typeof pt.pointIndex === "number" ? productNodes[pt.pointIndex] : undefined);
      if (hit) patch({ selectedSkuId: hit.sku_id });
      return;
    }
    if (!data?.clusters?.length) return;
    const hit =
      (typeof pt.pointIndex === "number" ? data.clusters[pt.pointIndex] : undefined) ||
      data.clusters.find((c) => c.label_fa === pt.label);
    if (!hit) return;
    patch({ selectedClusterId: state.selectedClusterId === hit.id ? null : hit.id });
  };

  const transferenceColumns: ExecutiveColumn<TransferenceEdge>[] = [
    {
      key: "target_name",
      header: "کالای مقصد کوچ تقاضا",
      sortable: true,
      sortValue: (e) => e.target_name,
      render: (e) => <span className="font-bold text-[var(--text-primary)]">{e.target_name}</span>,
    },
    {
      key: "transfer_probability_pct",
      header: "احتمال انتقال (P_ij)",
      numeric: true,
      sortable: true,
      sortValue: (e) => e.transfer_probability_pct,
      render: (e) => (
        <StatusPill tone="ai">
          <Num>{e.transfer_probability_pct.toFixed(1)}%</Num>
        </StatusPill>
      ),
    },
    {
      key: "migrated_volume_units",
      header: "حجم منتقل‌شده",
      numeric: true,
      sortable: true,
      sortValue: (e) => e.migrated_volume_units,
      render: (e) => <Num>{e.migrated_volume_units.toLocaleString("en-US")} واحد</Num>,
    },
    {
      key: "migrated_value_toman",
      header: "ارزش بازار منتقل‌شده",
      numeric: true,
      sortable: true,
      sortValue: (e) => e.migrated_value_toman,
      render: (e) => (
        <span className="font-bold text-[var(--finance-profit)]">
          <Num>{formatTomanM(e.migrated_value_toman)}</Num>
        </span>
      ),
    },
    {
      key: "dominant_driver_fa",
      header: "درایور غالب چراگرایی",
      render: (e) => <StatusPill tone="warning">{e.dominant_driver_fa}</StatusPill>,
    },
  ];

  const activeModuleId: ModuleId =
    state.mode === "network_churn"
      ? "M1"
      : state.mode === "demand_shocks"
        ? "M2"
        : state.mode === "demand_transference"
          ? "M9"
          : "M8";

  const focalId =
    data?.focal_dual_wing?.center?.id ||
    activeCluster?.sub_items?.[0]?.id ||
    activeCluster?.id ||
    "NODE-1";

  return (
    <AppShell
      title="نقشه تصمیم ۴ حالته و گراف انتقال تقاضا (M9)"
      subtitle="پیمایش سه‌سطحی خوشه تا گره و تحلیل محصول-محور کوچ تقاضا با موتور چراگرایی ۱۰۰%"
      activeModuleId={activeModuleId}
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
        <button
          type="button"
          onClick={() => setSheetOpen(true)}
          className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] cursor-pointer whitespace-nowrap"
        >
          جدول گره‌ها
        </button>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedControl
            value={state.mode}
            onChange={(val) => patch({ mode: val, selectedClusterId: null })}
            options={[
              { id: "network_churn", label: "۱. شبکه و ریزش" },
              { id: "demand_shocks", label: "۲. کسری و تورم" },
              { id: "price_cannibalization", label: "۳. هم‌خواری" },
              { id: "demand_transference", label: "۴. انتقال تقاضا (M9)" },
            ]}
          />
          <UndoResetBar
            canUndo={canUndo}
            isDirty={isDirty}
            onUndo={undo}
            onReset={reset}
            activeFilterLabel={
              state.mode === "demand_transference"
                ? focalProduct?.sku_name_fa
                : activeCluster && state.selectedClusterId
                  ? activeCluster.label_fa
                  : null
            }
          />
        </div>
        {state.mode === "demand_transference" ? (
          <>
            {/* Mode 4 Local Controls */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <StatusPill tone="ai" icon={<GitMerge className="h-3.5 w-3.5" />}>
                  گراف محصول-محور انتقال تقاضا (Mode 4)
                </StatusPill>
                {productNodes.slice(0, 5).map((n) => (
                  <button
                    key={n.sku_id}
                    type="button"
                    onClick={() => patch({ selectedSkuId: n.sku_id })}
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer transition-colors duration-[var(--duration-fast)] ${
                      focalProduct?.sku_id === n.sku_id
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {n.sku_name_fa}
                  </button>
                ))}
              </div>
            </div>

            {/* Mode 4 Bento Stage */}
            <div className="grid grid-cols-12 gap-2.5">
              <div className="col-span-12 lg:col-span-8">
                <ChartCard
                  title="گراف محصول-محور انتقال تقاضا (کلیک روی گره محصول برای تغییر مبدأ کوچ)"
                  subtitle={
                    focalProduct
                      ? `مبدأ فعال: ${focalProduct.sku_name_fa} · کشش ${focalProduct.own_price_elasticity}`
                      : undefined
                  }
                  badge="Product-Centric M9"
                >
                  <div role="region" aria-label="گراف محصول محور انتقال تقاضا">
                    <DynamicPlotlyChart
                      height={310}
                      data={mode4GraphTraces}
                      onPointClick={handleNodeClick}
                      layout={{
                        margin: { t: 28, r: 24, b: 22, l: 24 },
                        xaxis: { range: mode4Bounds.xRange, showticklabels: false, showgrid: false, zeroline: false },
                        yaxis: { range: mode4Bounds.yRange, showticklabels: false, showgrid: false, zeroline: false },
                      }}
                    />
                  </div>
                </ChartCard>
              </div>

              <div className="col-span-12 lg:col-span-4 flex flex-col gap-2.5">
                {focalProduct && (
                  <GlassCard
                    title={`جزئیات محصول: ${focalProduct.sku_name_fa}`}
                    badge={focalProduct.velocity_tier}
                    tone={focalProduct.is_stockout ? "leakage" : "profit"}
                  >
                    <div className="grid grid-cols-2 gap-2 text-[11px] mb-3">
                      <div className="liquid-pill rounded-[var(--radius-sm)] p-2">
                        <div className="text-[10px] text-[var(--text-muted)]">قیمت فعلی</div>
                        <div className="font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                          <Num>{focalProduct.current_price_toman.toLocaleString("en-US")}</Num>
                        </div>
                      </div>
                      <div className="liquid-pill rounded-[var(--radius-sm)] p-2">
                        <div className="text-[10px] text-[var(--text-muted)]">پوشش موجودی</div>
                        <div
                          className={`font-extrabold tabular-num mt-0.5 ${
                            focalProduct.is_stockout ? "text-[var(--finance-leakage)]" : "text-[var(--finance-profit)]"
                          }`}
                        >
                          <Num>{focalProduct.days_of_cover} روز</Num>
                        </div>
                      </div>
                    </div>

                    <WhyAttributionBar
                      drivers={
                        state.selectedSkuId
                          ? focalProduct.why_attribution
                          : data?.why_attribution_summary ?? focalProduct.why_attribution
                      }
                    />

                    <div className="mt-3 pt-2.5 border-t border-[var(--border-hairline)] flex items-center justify-between gap-2">
                      <Link
                        href={`/optimizer?sku=${encodeURIComponent(focalProduct.sku_id)}`}
                        className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1.5 text-[10.5px] font-bold inline-flex items-center gap-1"
                      >
                        <Package className="h-3.5 w-3.5" />
                        <span>ارسال به بهینه‌ساز M8</span>
                      </Link>
                      <Link
                        href={`/forecast?sku=${encodeURIComponent(focalProduct.sku_id)}`}
                        className="text-[10.5px] font-bold text-[var(--finance-ai)] inline-flex items-center gap-1"
                      >
                        <span>شبیه‌ساز قیمت</span>
                        <ArrowUpLeft className="h-3 w-3" />
                      </Link>
                    </div>
                  </GlassCard>
                )}
              </div>

              <div className="col-span-12 lg:col-span-6">
                <ChartCard
                  title="جریان کوچ حجم بازار در طول زمان (هفته شمسی)"
                  subtitle="تراکم انتقال تقاضا به محصولات جایگزین"
                >
                  <DynamicPlotlyChart
                    height={250}
                    data={migrationStreamTraces}
                    layout={{
                      barmode: "stack",
                      legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
                      margin: { t: 28, r: 16, b: 36, l: 42 },
                    }}
                  />
                </ChartCard>
              </div>

              <div className="col-span-12 lg:col-span-6">
                <GlassCard title="جدول رتبه‌بندی یال‌های انتقال تقاضا" badge={`${transferenceEdges.length} یال فعال`}>
                  <ExecutiveTable
                    columns={transferenceColumns}
                    rows={transferenceEdges}
                    rowKey={(e) => e.id}
                    density="compact"
                    maxHeight={240}
                    ariaLabel="جدول یال‌های انتقال تقاضا M9"
                  />
                </GlassCard>
              </div>
            </div>
          </>
        ) : (
          <>
            {/* Modes 1-3 Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => patch({ selectedClusterId: null })}
                  className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                    state.selectedClusterId === null
                      ? "bg-[var(--brand-accent)] text-white"
                      : "liquid-pill text-[var(--text-muted)]"
                  }`}
                >
                  نمای کل منظومه
                </button>
                {(data?.clusters ?? []).map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() =>
                      patch({
                        selectedClusterId: state.selectedClusterId === c.id ? null : c.id,
                      })
                    }
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      state.selectedClusterId === c.id
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {c.label_fa}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-12 gap-2.5">
              <div className="col-span-12 lg:col-span-8 flex flex-col gap-2.5">
                <ChartCard
                  title="مرحله ۱ و ۲: گراف خوشه‌ها و پیوندهای اثرگذار"
                  subtitle="برای قفل کانونی و بررسی بال دوگانه روی هر خوشه کلیک کنید"
                  badge={data?.period_month || "دوره جاری"}
                >
                  <DynamicPlotlyChart
                    height={315}
                    data={graphTraces}
                    onPointClick={handleNodeClick}
                    layout={{
                      margin: { t: 24, r: 24, b: 18, l: 24 },
                      xaxis: { range: graphBounds.xRange, showticklabels: false, showgrid: false, zeroline: false },
                      yaxis: { range: graphBounds.yRange, showticklabels: false, showgrid: false, zeroline: false },
                    }}
                  />
                </ChartCard>

                {/* Dual-Wing Breakdown */}
                <GlassCard padding="md">
                  <div className="grid grid-cols-12 gap-3">
                    <div className="col-span-12 md:col-span-4 flex flex-col justify-between gap-2">
                      <div>
                        <div className="text-[12.5px] font-extrabold text-[var(--text-primary)] truncate">
                          {data?.focal_dual_wing?.center?.label_fa || activeCluster?.label_fa || "خوشه انتخاب‌شده"}
                        </div>
                        <p className="text-[10.5px] text-[var(--text-muted)] mt-1">
                          {data?.focal_dual_wing?.center?.subtitle_fa || activeCluster?.pricing_zone} ·{" "}
                          <Num>{activeCluster?.node_count ?? 0} عضو فعال</Num>
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <StatusPill tone="profit">
                          امتیاز اثر: <Num>{activeCluster?.impact_score ?? 0}</Num>
                        </StatusPill>
                        <Link
                          href={
                            state.mode === "network_churn"
                              ? `/demand?tab=churn&customer=${encodeURIComponent(focalId)}`
                              : state.mode === "demand_shocks"
                                ? `/demand?sku=${encodeURIComponent(focalId)}`
                                : `/optimizer?sku=${encodeURIComponent(focalId)}`
                          }
                          className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--brand-accent)] inline-flex items-center gap-1"
                        >
                          <Sparkles className="h-3 w-3" />
                          <span>اقدام تخصصی</span>
                          <ArrowUpLeft className="h-3 w-3" />
                        </Link>
                      </div>
                    </div>

                    <div className="col-span-12 md:col-span-8 grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <div className="liquid-pill rounded-[var(--radius-md)] p-3 space-y-1.5">
                        <div className="text-[10.5px] font-bold text-[var(--finance-leakage)] truncate">
                          {data?.focal_dual_wing?.left_wing_title_fa || "اثر جانشینی / کالاهای لنگر"}
                        </div>
                        {(data?.focal_dual_wing?.left_wing ?? []).slice(0, 2).map((w) => (
                          <div key={w.id} className="flex items-center justify-between gap-1 text-[10.5px]">
                            <span className="truncate text-[var(--text-primary)]">{w.label_fa}</span>
                            <StatusPill tone="warning">{w.badge_fa}</StatusPill>
                          </div>
                        ))}
                      </div>
                      <div className="liquid-pill rounded-[var(--radius-md)] p-3 space-y-1.5">
                        <div className="text-[10.5px] font-bold text-[var(--finance-profit)] truncate">
                          {data?.focal_dual_wing?.right_wing_title_fa || "شعب / اثر مکمل"}
                        </div>
                        {(data?.focal_dual_wing?.right_wing ?? []).slice(0, 2).map((w) => (
                          <div key={w.id} className="flex items-center justify-between gap-1 text-[10.5px]">
                            <span className="truncate text-[var(--text-primary)]">{w.label_fa}</span>
                            <StatusPill tone="profit">{w.badge_fa}</StatusPill>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </GlassCard>
              </div>

              <div className="col-span-12 lg:col-span-4">
                <GlassCard title="رتبه‌بندی اثرگذاری گره‌ها" subtitle="خوشه‌ها و زیرگره‌های کلیدی">
                  <div className="space-y-2 max-h-[460px] overflow-y-auto glass-scroll pe-1">
                    {(data?.impact_ranking ?? []).map((item) => (
                      <div key={item.id} className="liquid-pill rounded-[var(--radius-md)] px-3 py-2">
                        <div className="flex items-center justify-between gap-2 text-[11.5px]">
                          <span className="font-bold text-[var(--text-primary)] truncate">{item.label_fa}</span>
                          <span className="font-extrabold text-[var(--brand-accent)] shrink-0 tabular-num">
                            <Num>{item.value_display}</Num>
                          </span>
                        </div>
                        <div className="text-[10px] text-[var(--text-muted)] truncate mt-0.5">{item.sub_fa}</div>
                        <div className="mt-1.5 h-1.5 w-full rounded-full bg-[var(--border-hairline)] overflow-hidden">
                          <div
                            className="h-full rounded-full bg-[var(--brand-accent)]"
                            style={{ width: `${Math.min(100, Math.max(8, item.bar_pct))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </GlassCard>
              </div>
            </div>
          </>
        )}
      </div>

      <BottomSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        title="جدول تفصیلی گره‌های فعال نقشه تصمیم"
      >
        <div className="space-y-2">
          {(data?.detail_rows ?? []).map((row) => (
            <div
              key={row.id}
              className="liquid-glass rounded-[var(--radius-md)] px-4 py-2.5 flex items-center justify-between gap-3 text-[12px]"
            >
              <div>
                <div className="font-bold text-[var(--text-primary)]">{row.name_fa}</div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  {row.region} · {row.manager}
                </div>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <span className="text-[11px] font-bold text-[var(--text-primary)]">{row.metric_1}</span>
                <StatusPill tone="neutral">{row.status}</StatusPill>
              </div>
            </div>
          ))}
        </div>
      </BottomSheet>
    </AppShell>
  );
}

export default function TopologyPage() {
  return (
    <Suspense fallback={null}>
      <TopologyPageInner />
    </Suspense>
  );
}
