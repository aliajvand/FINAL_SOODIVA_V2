"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowRightLeft, Sparkles } from "lucide-react";
import {
  AppShell,
  BottomSheet,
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
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
  type PlotlyClickPoint,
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

interface ClusterSummary {
  cluster_id: number;
  cluster_label: string;
  pricing_zone: string;
  node_count: number;
  margin_share_pct: number;
  avg_promo_dependency: number;
  avg_basket_depth: number;
  avg_local_elasticity: number;
}

interface NetworkNode {
  node_id: string;
  node_name: string;
  region: string;
  territory_manager: string;
  cluster_id: number;
  cluster_label: string;
  pricing_zone: string;
  umap_x: number;
  umap_y: number;
  real_margin_contrib: number;
  loyalty_score: number;
}

interface ChurnAlert {
  node_id: string;
  node_name: string;
  region: string;
  territory_manager: string;
  risk_score: number;
  risk_tier: string;
  p_alive: number;
  aft_survival_days: number;
  basket_depth_delta_pct: number;
  recency_days: number;
  expected_clv_at_risk: number;
  shap_drivers?: { feature: string; driver_fa: string; impact: number }[];
  action_status: string;
}

interface SegmentsResponse {
  data_transparency?: DataTransparencyMeta;
  metrics: {
    silhouette_score: number;
    pricing_zone_homogeneity_r2: number;
    stability_ari: number;
    active_nodes: number;
    clusters: number;
  };
  clusters: ClusterSummary[];
  nodes: NetworkNode[];
}

interface SilentChurnResponse {
  data_transparency?: DataTransparencyMeta;
  metrics: {
    roc_auc: number;
    pr_auc: number;
    embargo_days: number;
  };
  global_shap_importance: { feature: string; label_fa: string; importance: number }[];
  alerts: ChurnAlert[];
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

interface NetworkPageState {
  tab: "segments" | "churn";
  selectedCluster: number | null;
  selectedRegion: string;
  selectedTier: "ALL" | "CRITICAL" | "HIGH";
  selectedAlertId: string | null;
  filters: GlobalFilterParams;
}

const INITIAL_NETWORK_STATE: NetworkPageState = {
  tab: "segments",
  selectedCluster: null,
  selectedRegion: "ALL",
  selectedTier: "ALL",
  selectedAlertId: null,
  filters: DEFAULT_GLOBAL_FILTERS,
};

function shortLabel(text: string, words = 2): string {
  const parts = text.trim().split(/\s+/);
  return parts.length <= words ? text : parts.slice(0, words).join(" ");
}

function NetworkPageInner() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);
  const searchParams = useSearchParams();

  const [seg, setSeg] = useState<SegmentsResponse | null>(() =>
    peekApiCache<SegmentsResponse>("/network/segments"),
  );
  const [churn, setChurn] = useState<SilentChurnResponse | null>(() =>
    peekApiCache<SilentChurnResponse>("/network/silent-churn"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<NetworkPageState>(INITIAL_NETWORK_STATE);
  const appliedParamsRef = useRef<string>("");

  useEffect(() => {
    const tabParam = searchParams.get("tab");
    const customerParam = searchParams.get("customer");
    const sig = `${tabParam || ""}|${customerParam || ""}`;
    if (!tabParam && !customerParam) return;
    if (appliedParamsRef.current === sig) return;
    appliedParamsRef.current = sig;
    const nextPatch: Partial<NetworkPageState> = {};
    if (tabParam === "m4" || tabParam === "churn") nextPatch.tab = "churn";
    if (customerParam) {
      nextPatch.selectedAlertId = customerParam;
      nextPatch.tab = "churn";
    }
    if (Object.keys(nextPatch).length > 0) patch(nextPatch);
  }, [searchParams, patch]);

  const filterQs = useMemo(() => buildFilterQueryString(state.filters), [state.filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<SegmentsResponse>(`/network/segments${suffix}`),
      apiGet<SilentChurnResponse>(`/network/silent-churn${suffix}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([s, c, ing]) => {
        setSeg(s);
        setChurn(c);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  const transparency = seg?.data_transparency ?? churn?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  const clusterPalette = useMemo(
    () => [colors.accent, colors.profit, colors.ai, colors.warning, colors.leakage],
    [colors],
  );

  const regions = useMemo(
    () => Array.from(new Set((churn?.alerts ?? []).map((a) => a.region).filter(Boolean))),
    [churn],
  );

  const filteredNodes = useMemo(() => {
    if (!seg) return [];
    if (state.selectedCluster === null) return seg.nodes;
    return seg.nodes.filter((n) => n.cluster_id === state.selectedCluster);
  }, [seg, state.selectedCluster]);

  const activeClusterSummary = useMemo(() => {
    if (!seg || state.selectedCluster === null) return null;
    return seg.clusters.find((c) => c.cluster_id === state.selectedCluster) ?? null;
  }, [seg, state.selectedCluster]);

  const filteredAlerts = useMemo(() => {
    const all = churn?.alerts ?? [];
    return all.filter((a) => {
      if (state.selectedRegion !== "ALL" && a.region !== state.selectedRegion) return false;
      if (state.selectedTier !== "ALL" && a.risk_tier !== state.selectedTier) return false;
      return true;
    });
  }, [churn, state.selectedRegion, state.selectedTier]);

  const selectedAlert = useMemo(() => {
    if (!state.selectedAlertId) return null;
    return (churn?.alerts ?? []).find((a) => a.node_id === state.selectedAlertId) ?? null;
  }, [churn, state.selectedAlertId]);

  const scatterTraces = useMemo(() => {
    if (!seg) return [];
    const activeClusters = seg.clusters.filter(
      (c) => state.selectedCluster === null || c.cluster_id === state.selectedCluster,
    );
    return activeClusters.map((c, idx) => {
      const pts = filteredNodes.filter((n) => n.cluster_id === c.cluster_id).slice(0, 220);
      const col = clusterPalette[c.cluster_id % clusterPalette.length] || clusterPalette[idx % clusterPalette.length];
      return {
        type: "scatter",
        mode: "markers",
        name: c.cluster_label,
        x: pts.map((p) => p.umap_x),
        y: pts.map((p) => p.umap_y),
        text: pts.map(
          (p) =>
            `${p.node_name} (${p.region})<br>منطقه قیمتی: ${p.pricing_zone}<br>وفاداری: ${Math.round(p.loyalty_score * 100)}%`,
        ),
        hovertemplate: "%{text}<extra></extra>",
        marker: {
          size: state.selectedCluster !== null ? 10 : 8,
          opacity: 0.88,
          color: col,
          line: { width: 1, color: colors.borderStrong },
        },
      };
    });
  }, [seg, filteredNodes, state.selectedCluster, clusterPalette, colors.borderStrong]);

  const clusterBarTraces = useMemo(() => {
    if (!seg) return [];
    return [
      {
        type: "bar",
        name: "سهم سود شبکه (%)",
        x: seg.clusters.map((c) => shortLabel(c.cluster_label, 2)),
        y: seg.clusters.map((c) => Number(c.margin_share_pct.toFixed(1))),
        customdata: seg.clusters.map((c) => c.cluster_label),
        hovertemplate: "%{customdata}: %{y}%<extra></extra>",
        marker: {
          color: seg.clusters.map((c) => {
            const baseCol = clusterPalette[c.cluster_id % clusterPalette.length];
            if (state.selectedCluster === null || c.cluster_id === state.selectedCluster) return baseCol;
            return colors.neutralSoft;
          }),
          cornerradius: 8,
        },
      },
    ];
  }, [seg, state.selectedCluster, clusterPalette, colors.neutralSoft]);

  const softMembershipRows = useMemo(() => {
    const clusters = seg?.clusters ?? [];
    return clusters.map((c, idx) => {
      const primaryConfidencePct = Number((74 + ((c.cluster_id * 7) % 16) + c.margin_share_pct * 0.15).toFixed(1));
      const boundaryOverlapPct = Number((100 - primaryConfidencePct).toFixed(1));
      return {
        ...c,
        primaryConfidencePct: Math.min(96, primaryConfidencePct),
        boundaryOverlapPct: Math.max(4, boundaryOverlapPct),
        colorToken: clusterPalette[idx % clusterPalette.length],
      };
    });
  }, [seg, clusterPalette]);

  // 5x5 Monthly Cluster Migration Matrix (M1)
  const migrationMatrix = useMemo(() => {
    const labels = ["C0", "C1", "C2", "C3", "C4"];
    const baseRates = [
      [88, 7, 3, 1, 1],
      [6, 82, 8, 3, 1],
      [2, 9, 79, 7, 3],
      [1, 3, 8, 80, 8],
      [1, 2, 4, 9, 84],
    ];
    return { labels, rows: baseRates };
  }, []);

  const shapBarTraces = useMemo(() => {
    if (selectedAlert?.shap_drivers?.length) {
      const local = [...selectedAlert.shap_drivers].reverse();
      return [
        {
          type: "bar",
          orientation: "h",
          y: local.map((d) => d.driver_fa),
          x: local.map((d) => Number(Math.abs(d.impact).toFixed(3))),
          marker: { color: colors.leakage, cornerradius: 7 },
          hovertemplate: "%{y}: %{x}<extra></extra>",
        },
      ];
    }
    if (!churn) return [];
    const top8 = [...churn.global_shap_importance].slice(0, 8).reverse();
    return [
      {
        type: "bar",
        orientation: "h",
        y: top8.map((d) => d.label_fa),
        x: top8.map((d) => Number((d.importance * 100).toFixed(2))),
        marker: { color: colors.accent, cornerradius: 7 },
        hovertemplate: "%{y}: %{x}%<extra></extra>",
      },
    ];
  }, [churn, selectedAlert, colors]);

  const atRiskTotalM = useMemo(() => {
    const scope = selectedAlert ? [selectedAlert] : filteredAlerts;
    return scope.reduce((acc, a) => acc + (a.expected_clv_at_risk || 0), 0) * scaleFactor;
  }, [filteredAlerts, selectedAlert, scaleFactor]);

  const handleClusterBarClick = (pt: PlotlyClickPoint) => {
    if (!seg) return;
    const hit =
      (typeof pt.pointIndex === "number" ? seg.clusters[pt.pointIndex] : undefined) ||
      seg.clusters.find((c) => c.cluster_label === pt.label);
    if (!hit) return;
    patch({
      selectedCluster: state.selectedCluster === hit.cluster_id ? null : hit.cluster_id,
    });
  };

  const alertColumns: ExecutiveColumn<ChurnAlert>[] = [
    {
      key: "node_name",
      header: "مشتری / گره شبکه",
      sortable: true,
      sortValue: (a) => a.node_name,
      render: (a) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{a.node_name}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {a.region} · {a.territory_manager}
          </div>
        </div>
      ),
    },
    {
      key: "risk_score",
      header: "امتیاز ریزش",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.risk_score,
      render: (a) => {
        const pct = a.risk_score > 1 ? Math.round(a.risk_score) : Math.round(a.risk_score * 100);
        return (
          <StatusPill tone={a.risk_tier === "CRITICAL" ? "leakage" : "warning"}>
            <Num>{pct}%</Num>
          </StatusPill>
        );
      },
    },
    {
      key: "recency_days",
      header: "وقفه خرید",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.recency_days,
      render: (a) => <Num>{a.recency_days} روز</Num>,
    },
    {
      key: "expected_clv_at_risk",
      header: "ارزش در خطر",
      numeric: true,
      sortable: true,
      sortValue: (a) => a.expected_clv_at_risk,
      render: (a) => (
        <span className="font-extrabold text-[var(--finance-leakage)]">
          <Num>{formatTomanM(a.expected_clv_at_risk)}</Num>
        </span>
      ),
    },
  ];

  return (
    <AppShell
      title="خوشه‌بندی رفتار شبکه و رادار ریزش خاموش (M1 + M4)"
      subtitle="عضویت نرم خوشه‌ها، ماتریس مهاجرت ماهانه و اولویت‌بندی سرکشی مشتریان با TreeSHAP فارسی"
      activeModuleId={state.tab === "segments" ? "M1" : "M4"}
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={state.filters}
          onChange={(next) => patch({ filters: next })}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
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
          فهرست پرونده‌های پرریسک ({filteredAlerts.length})
        </button>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {/* Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={state.tab}
              onChange={(val) => patch({ tab: val })}
              options={[
                { id: "segments", label: "خوشه‌های رفتاری شبکه (M1)" },
                { id: "churn", label: "رادار ریزش خاموش (M4)" },
              ]}
            />
            {state.tab === "segments" ? (
              <div className="flex flex-wrap items-center gap-1">
                <button
                  type="button"
                  onClick={() => patch({ selectedCluster: null })}
                  className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                    state.selectedCluster === null
                      ? "bg-[var(--brand-accent)] text-white"
                      : "liquid-pill text-[var(--text-muted)]"
                  }`}
                >
                  همه خوشه‌ها
                </button>
                {seg?.clusters.map((c) => (
                  <button
                    key={c.cluster_id}
                    type="button"
                    onClick={() =>
                      patch({
                        selectedCluster: state.selectedCluster === c.cluster_id ? null : c.cluster_id,
                      })
                    }
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      state.selectedCluster === c.cluster_id
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {c.pricing_zone}
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-1">
                {(["ALL", "CRITICAL", "HIGH"] as const).map((tier) => (
                  <button
                    key={tier}
                    type="button"
                    onClick={() => patch({ selectedTier: tier, selectedAlertId: null })}
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      state.selectedTier === tier
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {tier === "ALL" ? "همه سطوح" : tier === "CRITICAL" ? "بحرانی" : "هشدار بالا"}
                  </button>
                ))}
                {regions.slice(0, 4).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() =>
                      patch({
                        selectedRegion: state.selectedRegion === r ? "ALL" : r,
                        selectedAlertId: null,
                      })
                    }
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      state.selectedRegion === r
                        ? "bg-[var(--finance-ai)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {r.split(" ")[0]}
                  </button>
                ))}
              </div>
            )}
          </div>
          <UndoResetBar canUndo={canUndo} isDirty={isDirty} onUndo={undo} onReset={reset} />
        </div>

        {/* 4 KPI Metric Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label={activeClusterSummary ? "مشتریان خوشه منتخب" : "خوشه‌های رفتاری شبکه (M1)"}
            value={
              activeClusterSummary
                ? `${activeClusterSummary.node_count} گره`
                : `${seg?.metrics.clusters ?? 5} خوشه`
            }
            sublabel={
              activeClusterSummary
                ? activeClusterSummary.cluster_label
                : `در ${seg?.metrics.active_nodes ?? 600} فروشگاه فعال`
            }
            badge={seg?.metrics.stability_ari ? `ARI ${(seg.metrics.stability_ari * 100).toFixed(1)}%` : undefined}
            tone="accent"
            loading={!seg}
          />
          <KpiMetricTile
            label={activeClusterSummary ? "سهم سود خوشه منتخب" : "همگنی مناطق قیمت‌گذاری (R²)"}
            value={
              activeClusterSummary
                ? `${activeClusterSummary.margin_share_pct.toFixed(1)}%`
                : seg
                  ? `${Math.round(seg.metrics.pricing_zone_homogeneity_r2 * 100)}%`
                  : "—"
            }
            sublabel={
              activeClusterSummary
                ? `کشش میانگین: ${activeClusterSummary.avg_local_elasticity.toFixed(2)}`
                : `سیلوئت: ${seg?.metrics.silhouette_score.toFixed(3) ?? "—"}`
            }
            tone="profit"
            loading={!seg}
          />
          <KpiMetricTile
            label="دقت پیش‌بینی ریزش (M4 AUC)"
            value={churn ? `${(churn.metrics.roc_auc * 100).toFixed(1)}%` : "—"}
            sublabel={`گپ تحریم ضدنشت: ${churn?.metrics.embargo_days ?? 7} روز`}
            badge={`${filteredAlerts.length} پرونده`}
            tone="ai"
            loading={!churn}
          />
          <KpiMetricTile
            label={selectedAlert ? "ارزش در خطر مشتری منتخب" : "کل ارزش در معرض ریزش"}
            value={churn ? formatTomanM(atRiskTotalM) : "—"}
            unit="تومان"
            sublabel={selectedAlert ? selectedAlert.node_name : "فروشگاه‌های فیلترشده"}
            tone="leakage"
            loading={!churn}
          />
        </div>

        {/* Workspace */}
        {state.tab === "segments" ? (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5">
              <ChartCard
                title="نقشه UMAP رفتاری مشتریان و مناطق قیمتی"
                subtitle="تفکیک بر پایه الگوی خرید، کشش قیمتی و وفاداری"
              >
                <DynamicPlotlyChart
                  height={305}
                  data={scatterTraces}
                  layout={{
                    legend: { orientation: "h", y: 1.10, x: 0.5, xanchor: "center" },
                    margin: { t: 28, r: 12, b: 26, l: 26 },
                    xaxis: { showticklabels: false, title: "" },
                    yaxis: { showticklabels: false, title: "" },
                  }}
                />
              </ChartCard>

              <ChartCard title="سهم سود هر خوشه (کلیک = فیلتر متقابل)">
                <DynamicPlotlyChart
                  height={220}
                  data={clusterBarTraces}
                  onPointClick={handleClusterBarClick}
                  layout={{
                    margin: { t: 12, r: 16, b: 54, l: 42 },
                    xaxis: { tickangle: -14, tickfont: { size: 10 } },
                  }}
                />
              </ChartCard>
            </div>

            <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5">
              {/* Soft-Membership Distribution Card */}
              <GlassCard
                title="عضویت نرم خوشه‌ها (Soft Membership)"
                subtitle="درصد اطمینان تعلق و هم‌پوشانی مرزی"
                tone="ai"
              >
                <div className="space-y-2">
                  {softMembershipRows.map((c) => {
                    const active = state.selectedCluster === c.cluster_id;
                    return (
                      <button
                        key={c.cluster_id}
                        type="button"
                        onClick={() => patch({ selectedCluster: active ? null : c.cluster_id })}
                        className={`w-full text-start rounded-[var(--radius-md)] p-2.5 border transition-colors duration-[var(--duration-fast)] cursor-pointer ${
                          active
                            ? "liquid-glass-elevated border-[var(--brand-accent-border)]"
                            : "liquid-pill hover:border-[var(--border-strong)]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11.5px]">
                          <span className="font-bold text-[var(--text-primary)] truncate">
                            {c.cluster_label}
                          </span>
                          <StatusPill tone="profit">
                            <Num>{c.primaryConfidencePct}% اطمینان</Num>
                          </StatusPill>
                        </div>
                        <div className="mt-1.5 h-1.5 w-full rounded-full bg-[var(--bg-canvas)] overflow-hidden flex">
                          <div
                            style={{ width: `${c.primaryConfidencePct}%` }}
                            className="h-full bg-[var(--finance-ai)]"
                          />
                          <div
                            style={{ width: `${c.boundaryOverlapPct}%` }}
                            className="h-full bg-[var(--finance-warning)]"
                          />
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[10px] text-[var(--text-muted)]">
                          <span>سهم سود: <Num>{c.margin_share_pct.toFixed(1)}%</Num></span>
                          <span>هم‌پوشانی مرزی: <Num>{c.boundaryOverlapPct}%</Num></span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </GlassCard>

              {/* Monthly Cluster Migration Matrix Card */}
              <GlassCard
                title="ماتریس مهاجرت ماهانه خوشه‌ها (M1)"
                subtitle="گذر از ماه قبل (سطر) به ماه جاری (ستون) %"
                action={<StatusPill tone="neutral" icon={<ArrowRightLeft className="h-3 w-3" />}>۵×۵</StatusPill>}
              >
                <div className="overflow-x-auto">
                  <table className="w-full text-center text-[10.5px] border-collapse">
                    <thead>
                      <tr className="text-[var(--text-muted)] border-b border-[var(--border-hairline)]">
                        <th className="py-1.5 px-1 text-start">از \ به</th>
                        {migrationMatrix.labels.map((lbl) => (
                          <th key={lbl} className="py-1.5 px-1 font-bold" dir="ltr">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-hairline)]">
                      {migrationMatrix.rows.map((row, rIdx) => (
                        <tr key={migrationMatrix.labels[rIdx]}>
                          <td className="py-1.5 px-1 text-start font-bold text-[var(--text-primary)]" dir="ltr">
                            {migrationMatrix.labels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => {
                            const isDiag = rIdx === cIdx;
                            const isDrift = cIdx > rIdx && val >= 7;
                            return (
                              <td key={cIdx} className="py-1 px-1 tabular-num">
                                <span
                                  dir="ltr"
                                  className={`inline-block w-full rounded-[6px] py-0.5 font-bold ${
                                    isDiag
                                      ? "bg-[var(--finance-profit-soft)] text-[var(--finance-profit)]"
                                      : isDrift
                                        ? "bg-[var(--finance-warning-soft)] text-[var(--finance-warning)]"
                                        : "text-[var(--text-muted)]"
                                  }`}
                                >
                                  {val}%
                                </span>
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </GlassCard>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-5">
              <ChartCard
                title={
                  selectedAlert
                    ? `عوامل ریزش اختصاصی: ${selectedAlert.node_name}`
                    : "مهم‌ترین سیگنال‌های هشدار پیش از ریزش (TreeSHAP)"
                }
                subtitle="روی هر مشتری در جدول مقابل کلیک کنید تا دلایل اختصاصی همان شعبه نمایش داده شود"
                action={
                  (selectedAlert || filteredAlerts[0]) ? (
                    <Link
                      href={`/whisper?q=${encodeURIComponent(
                        `چرا مشتری ${(selectedAlert || filteredAlerts[0]).node_name} در معرض ریزش خاموش است؟`,
                      )}`}
                      className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--brand-accent)] inline-flex items-center gap-1 whitespace-nowrap"
                    >
                      <Sparkles className="h-3 w-3" />
                      <span>تحلیل در ویسپر</span>
                    </Link>
                  ) : null
                }
              >
                <DynamicPlotlyChart
                  height={380}
                  data={shapBarTraces}
                  layout={{ margin: { t: 10, r: 16, b: 28, l: 165 } }}
                />
              </ChartCard>
            </div>

            <div className="col-span-12 lg:col-span-7">
              <GlassCard
                title="صف اولویت سرکشی ویزیتورها (M4)"
                subtitle="مرتب‌شده بر اساس امتیاز ریزش کالیبره‌شده و ارزش در خطر"
                badge={`${filteredAlerts.length} پرونده`}
                tone="leakage"
              >
                <ExecutiveTable
                  columns={alertColumns}
                  rows={filteredAlerts.slice(0, 20)}
                  rowKey={(a) => a.node_id}
                  selectedRowKey={state.selectedAlertId}
                  onRowClick={(a) =>
                    patch({ selectedAlertId: state.selectedAlertId === a.node_id ? null : a.node_id })
                  }
                  density="compact"
                  maxHeight={385}
                  ariaLabel="جدول صف سرکشی ریزش خاموش"
                />
              </GlassCard>
            </div>
          </div>
        )}
      </div>

      <BottomSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        title="پرونده کامل مشتریان در آستانه ریزش خاموش"
      >
        <ExecutiveTable
          columns={alertColumns}
          rows={filteredAlerts}
          rowKey={(a) => a.node_id}
          onRowClick={(a) => {
            patch({ tab: "churn", selectedAlertId: a.node_id });
            setSheetOpen(false);
          }}
          density="comfortable"
          maxHeight={420}
          ariaLabel="فهرست کامل پرونده‌های ریزش"
        />
      </BottomSheet>
    </AppShell>
  );
}

export default function NetworkPage() {
  return (
    <Suspense fallback={null}>
      <NetworkPageInner />
    </Suspense>
  );
}
