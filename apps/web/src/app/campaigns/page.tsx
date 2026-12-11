"use client";

import React, { useEffect, useMemo, useState } from "react";
import { ShieldCheck } from "lucide-react";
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
  WhatIfSlider,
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

interface CampaignItem {
  campaign_id: string;
  campaign_name: string;
  channel: string;
  influencer_handle: string;
  spend_amount: number;
  incremental_sales_rev: number;
  net_incremental_profit: number;
  incremental_roas: number;
  persuadables_share_pct: number;
  verdict_tag: string;
}

interface ChannelItem {
  channel_key: string;
  channel_name_fa: string;
  adstock_decay_alpha: number;
  half_life_weeks: number;
  current_saturation_pct: number;
  compounding_margin_30d: number;
  compounding_margin_180d: number;
  verdict_fa: string;
  saturation_curve: { spend_multiplier: number; response_index: number }[];
}

interface AttributionResponse {
  data_transparency?: DataTransparencyMeta;
  m6_uplift: {
    metrics: {
      top30_qini_uplift: number;
      ate_visit_lift: number;
      persuadables_pct: number;
      sleeping_dogs_pct: number;
      sure_things_pct: number;
    };
    campaigns: CampaignItem[];
  };
  m7_adstock: {
    metrics: {
      mmm_test_wape: number;
      geos_modeled: number;
      avg_adstock_alpha: number;
    };
    channels: ChannelItem[];
    spend_phasing_12w: { week: number; total_budget_share_pct: number; expected_response_idx: number }[];
  };
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

interface CampaignsPageState {
  tab: "campaigns" | "channels";
  verdictFilter: "ALL" | "PROFITABLE" | "WASTE";
  antiWasteGuardEnabled: boolean;
  selectedCampaignId: string | null;
  selectedChannelKey: string | null;
  budgetMultiplier: number;
  filters: GlobalFilterParams;
}

const INITIAL_CAMPAIGNS_STATE: CampaignsPageState = {
  tab: "campaigns",
  verdictFilter: "ALL",
  antiWasteGuardEnabled: true,
  selectedCampaignId: null,
  selectedChannelKey: null,
  budgetMultiplier: 1.0,
  filters: DEFAULT_GLOBAL_FILTERS,
};

function interpolateHillResponse(
  curve: { spend_multiplier: number; response_index: number }[],
  mult: number,
): number {
  if (!curve.length) return mult;
  const basePt = curve.find((p) => Math.abs(p.spend_multiplier - 1.0) < 0.05) || curve[Math.floor(curve.length / 2)];
  const baseResp = Math.max(0.05, basePt?.response_index || 0.5);
  let targetResp = baseResp;
  if (mult <= curve[0].spend_multiplier) {
    targetResp = curve[0].response_index;
  } else if (mult >= curve[curve.length - 1].spend_multiplier) {
    targetResp = curve[curve.length - 1].response_index;
  } else {
    for (let i = 0; i < curve.length - 1; i++) {
      const a = curve[i];
      const b = curve[i + 1];
      if (mult >= a.spend_multiplier && mult <= b.spend_multiplier) {
        const t = (mult - a.spend_multiplier) / Math.max(1e-6, b.spend_multiplier - a.spend_multiplier);
        targetResp = a.response_index + t * (b.response_index - a.response_index);
        break;
      }
    }
  }
  return targetResp / baseResp;
}

export default function CampaignsPage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [data, setData] = useState<AttributionResponse | null>(() =>
    peekApiCache<AttributionResponse>("/campaigns/attribution"),
  );
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const { state, patch, undo, reset, canUndo, isDirty } =
    usePageHistory<CampaignsPageState>(INITIAL_CAMPAIGNS_STATE);

  const filterQs = useMemo(() => buildFilterQueryString(state.filters), [state.filters]);

  useEffect(() => {
    const suffix = filterQs ? `?${filterQs}` : "";
    Promise.all([
      apiGet<AttributionResponse>(`/campaigns/attribution${suffix}`),
      apiGet<IngestionSummary>("/ingestion/health"),
    ])
      .then(([res, ing]) => {
        setData(res);
        setIngestion(ing);
      })
      .catch(() => {});
  }, [filterQs]);

  const transparency = data?.data_transparency ?? null;
  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const scaleFactor = transparency?.filter_scale_factor ?? (totalRows > 0 ? filteredRows / totalRows : 1);
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";

  const filteredCampaigns = useMemo(() => {
    const all = data?.m6_uplift.campaigns ?? [];
    if (state.verdictFilter === "PROFITABLE") return all.filter((c) => c.net_incremental_profit >= 0);
    if (state.verdictFilter === "WASTE") return all.filter((c) => c.net_incremental_profit < 0);
    return all;
  }, [data, state.verdictFilter]);

  const selectedCampaign = useMemo(() => {
    if (!state.selectedCampaignId) return null;
    return (data?.m6_uplift.campaigns ?? []).find((c) => c.campaign_id === state.selectedCampaignId) ?? null;
  }, [data, state.selectedCampaignId]);

  const bestCampaign = useMemo(() => {
    const list = filteredCampaigns.length ? filteredCampaigns : (data?.m6_uplift.campaigns ?? []);
    return [...list].sort((a, b) => b.incremental_roas - a.incremental_roas)[0] ?? null;
  }, [filteredCampaigns, data]);

  const wastedSpendRescued = useMemo(() => {
    const all = data?.m6_uplift.campaigns ?? [];
    const wasteSpend = all
      .filter((c) => c.net_incremental_profit < 0)
      .reduce((acc, c) => acc + c.spend_amount, 0);
    return wasteSpend * scaleFactor;
  }, [data, scaleFactor]);

  const m6NetProfitSum = useMemo(() => {
    const scope = selectedCampaign ? [selectedCampaign] : filteredCampaigns;
    const base = scope.reduce((acc, c) => acc + c.net_incremental_profit, 0) * scaleFactor;
    return state.antiWasteGuardEnabled ? base + wastedSpendRescued * 0.45 : base;
  }, [filteredCampaigns, selectedCampaign, scaleFactor, state.antiWasteGuardEnabled, wastedSpendRescued]);

  const campaignTraces = useMemo(() => {
    if (!filteredCampaigns.length) return [];
    return [
      {
        type: "bar",
        name: "بازگشت افزایشی واقعی سرمایه (Incremental ROAS)",
        x: filteredCampaigns.map((c) => c.channel),
        y: filteredCampaigns.map((c) => Number(c.incremental_roas.toFixed(2))),
        marker: {
          color: filteredCampaigns.map((c) => {
            const dim = state.selectedCampaignId && c.campaign_id !== state.selectedCampaignId;
            if (c.net_incremental_profit >= 0) return dim ? colors.profitSoft : colors.profit;
            if (c.incremental_roas >= 0.3) return dim ? colors.warningSoft : colors.warning;
            return dim ? colors.leakageSoft : colors.leakage;
          }),
          cornerradius: 8,
        },
        text: filteredCampaigns.map((c) => `${c.incremental_roas.toFixed(2)}x`),
        textposition: "outside",
      },
    ];
  }, [filteredCampaigns, state.selectedCampaignId, colors]);

  // M7 30 / 90 / 180-Day Compounding Margin Cohort Projection
  const projectedChannels = useMemo(() => {
    const chs = data?.m7_adstock.channels ?? [];
    return chs.map((ch) => {
      const activeMult =
        !state.selectedChannelKey || state.selectedChannelKey === ch.channel_key ? state.budgetMultiplier : 1.0;
      const ratio = interpolateHillResponse(ch.saturation_curve, activeMult);
      const p30 = ch.compounding_margin_30d * ratio * scaleFactor;
      const p180 = ch.compounding_margin_180d * ratio * scaleFactor;
      const p90 = p30 + (p180 - p30) * 0.48;
      return {
        ...ch,
        proj_30d: p30,
        proj_90d: p90,
        proj_180d: p180,
      };
    });
  }, [data, state.selectedChannelKey, state.budgetMultiplier, scaleFactor]);

  const activeChannel = useMemo(() => {
    if (!state.selectedChannelKey) return null;
    return projectedChannels.find((c) => c.channel_key === state.selectedChannelKey) ?? null;
  }, [projectedChannels, state.selectedChannelKey]);

  const m7Totals = useMemo(() => {
    const scope = activeChannel ? [activeChannel] : projectedChannels;
    const sum30 = scope.reduce((s, c) => s + c.proj_30d, 0);
    const sum90 = scope.reduce((s, c) => s + c.proj_90d, 0);
    const sum180 = scope.reduce((s, c) => s + c.proj_180d, 0);
    const headroomCh = [...projectedChannels].sort((a, b) => a.current_saturation_pct - b.current_saturation_pct)[0] ?? null;
    return {
      sum30,
      sum90,
      sum180,
      compoundingRatio: sum30 > 0 ? sum180 / sum30 : 0,
      headroomCh,
    };
  }, [projectedChannels, activeChannel]);

  const channelTraces = useMemo(() => {
    if (!projectedChannels.length) return [];
    return [
      {
        type: "bar",
        name: "کوهورت ۳۰ روزه (M)",
        x: projectedChannels.map((c) => c.channel_name_fa),
        y: projectedChannels.map((c) => Number((c.proj_30d / 1_000_000).toFixed(1))),
        marker: {
          color: projectedChannels.map((c) =>
            !state.selectedChannelKey || c.channel_key === state.selectedChannelKey ? colors.ai : colors.aiSoft,
          ),
          cornerradius: 5,
        },
      },
      {
        type: "bar",
        name: "کوهورت ۹۰ روزه (M)",
        x: projectedChannels.map((c) => c.channel_name_fa),
        y: projectedChannels.map((c) => Number((c.proj_90d / 1_000_000).toFixed(1))),
        marker: {
          color: projectedChannels.map((c) =>
            !state.selectedChannelKey || c.channel_key === state.selectedChannelKey ? colors.warning : colors.warningSoft,
          ),
          cornerradius: 5,
        },
      },
      {
        type: "bar",
        name: "سود مرکب ۱۸۰ روزه (M)",
        x: projectedChannels.map((c) => c.channel_name_fa),
        y: projectedChannels.map((c) => Number((c.proj_180d / 1_000_000).toFixed(1))),
        marker: {
          color: projectedChannels.map((c) =>
            !state.selectedChannelKey || c.channel_key === state.selectedChannelKey ? colors.profit : colors.profitSoft,
          ),
          cornerradius: 5,
        },
      },
    ];
  }, [projectedChannels, state.selectedChannelKey, colors]);

  const saturationTraces = useMemo(() => {
    const palette = [colors.accent, colors.profit, colors.ai, colors.warning, colors.leakage];
    return projectedChannels.slice(0, 5).map((ch, idx) => {
      const selected = !state.selectedChannelKey || state.selectedChannelKey === ch.channel_key;
      return {
        type: "scatter",
        mode: "lines",
        name: ch.channel_name_fa,
        x: ch.saturation_curve.map((p) => p.spend_multiplier),
        y: ch.saturation_curve.map((p) => Number((p.response_index * 100).toFixed(1))),
        opacity: selected ? 1.0 : 0.25,
        line: { color: palette[idx % palette.length], width: selected ? 3 : 1.5, shape: "spline" },
      };
    });
  }, [projectedChannels, state.selectedChannelKey, colors]);

  const handleCampaignClick = (pt: PlotlyClickPoint) => {
    const hit =
      (typeof pt.pointIndex === "number" ? filteredCampaigns[pt.pointIndex] : undefined) ||
      filteredCampaigns.find((c) => c.channel === pt.label);
    if (!hit) return;
    patch({
      selectedCampaignId: state.selectedCampaignId === hit.campaign_id ? null : hit.campaign_id,
    });
  };

  const handleChannelClick = (pt: PlotlyClickPoint) => {
    const hit =
      (typeof pt.pointIndex === "number" ? projectedChannels[pt.pointIndex] : undefined) ||
      projectedChannels.find((c) => c.channel_name_fa === pt.label);
    if (!hit) return;
    patch({
      selectedChannelKey: state.selectedChannelKey === hit.channel_key ? null : hit.channel_key,
    });
  };

  const campaignColumns: ExecutiveColumn<CampaignItem>[] = [
    {
      key: "campaign_name",
      header: "کمپین / کانال",
      sortable: true,
      sortValue: (c) => c.campaign_name,
      render: (c) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{c.campaign_name}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {c.channel} · متقاعدپذیر: <Num>{c.persuadables_share_pct.toFixed(1)}%</Num>
          </div>
        </div>
      ),
    },
    {
      key: "incremental_roas",
      header: "ROAS علّی",
      numeric: true,
      sortable: true,
      sortValue: (c) => c.incremental_roas,
      render: (c) => (
        <StatusPill tone={c.net_incremental_profit >= 0 ? "profit" : "leakage"}>
          <Num>{c.incremental_roas.toFixed(2)}x</Num>
        </StatusPill>
      ),
    },
    {
      key: "net_incremental_profit",
      header: "سود افزایشی",
      numeric: true,
      sortable: true,
      sortValue: (c) => c.net_incremental_profit,
      render: (c) => (
        <span className={c.net_incremental_profit >= 0 ? "text-[var(--finance-profit)] font-bold" : "text-[var(--finance-leakage)] font-bold"}>
          <Num>
            {c.net_incremental_profit >= 0 ? "+" : ""}
            {formatTomanM(c.net_incremental_profit)}
          </Num>
        </span>
      ),
    },
  ];

  const persuadablesPct = data?.m6_uplift.metrics.persuadables_pct ?? 28.4;
  const sleepingDogsPct = data?.m6_uplift.metrics.sleeping_dogs_pct ?? 9.2;
  const sureThingsPct = data?.m6_uplift.metrics.sure_things_pct ?? 38.6;
  const lostCausesPct = Math.max(5, Number((100 - persuadablesPct - sleepingDogsPct - sureThingsPct).toFixed(1)));

  return (
    <AppShell
      title="اثرگذاری علّی کمپین‌ها (M6) و سود مرکب ۱۸۰ روزه (M7)"
      subtitle="گارد ضدتخفیف هرز، منحنی اشباع Hill با تعدیل تورم و مقایسه کوهورت ۳۰ / ۹۰ / ۱۸۰ روزه"
      activeModuleId={state.tab === "campaigns" ? "M6" : "M7"}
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
          برنامه ۱۲ هفته بودجه
        </button>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={state.tab}
              onChange={(val) => patch({ tab: val })}
              options={[
                { id: "campaigns", label: "اثربخشی علّی کمپین (M6)" },
                { id: "channels", label: "سود مرکب ۳۰/۹۰/۱۸۰ روزه (M7)" },
              ]}
            />
            {state.tab === "campaigns" ? (
              <SegmentedControl
                value={state.verdictFilter}
                onChange={(v) => patch({ verdictFilter: v, selectedCampaignId: null })}
                options={[
                  { id: "ALL", label: "همه کمپین‌ها" },
                  { id: "PROFITABLE", label: "سودآور" },
                  { id: "WASTE", label: "سودسوز (هشدار)" },
                ]}
              />
            ) : (
              <div className="flex flex-wrap items-center gap-1">
                <button
                  type="button"
                  onClick={() => patch({ selectedChannelKey: null })}
                  className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                    state.selectedChannelKey === null
                      ? "bg-[var(--brand-accent)] text-white"
                      : "liquid-pill text-[var(--text-muted)]"
                  }`}
                >
                  همه کانال‌ها
                </button>
                {projectedChannels.map((ch) => (
                  <button
                    key={ch.channel_key}
                    type="button"
                    onClick={() =>
                      patch({
                        selectedChannelKey: state.selectedChannelKey === ch.channel_key ? null : ch.channel_key,
                      })
                    }
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      state.selectedChannelKey === ch.channel_key
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {ch.channel_name_fa}
                  </button>
                ))}
              </div>
            )}
          </div>
          <UndoResetBar canUndo={canUndo} isDirty={isDirty} onUndo={undo} onReset={reset} />
        </div>

        {/* KPI Row */}
        {state.tab === "campaigns" ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
            <KpiMetricTile
              label="پربازده‌ترین کمپین کوتاه‌مدت"
              value={bestCampaign ? `${bestCampaign.incremental_roas.toFixed(2)}x` : "—"}
              sublabel={bestCampaign?.channel || "Incremental ROAS"}
              tone="profit"
              loading={!data}
            />
            <KpiMetricTile
              label="رشد هدفمند Top-30 Qini (M6)"
              value={data ? `+${(data.m6_uplift.metrics.top30_qini_uplift * 100).toFixed(2)}%` : "—"}
              sublabel="مخاطبان متقاعدپذیر بدون تخفیف هرز"
              tone="accent"
              loading={!data}
            />
            <KpiMetricTile
              label="خالص سود افزایشی (با گارد هرز)"
              value={data ? formatTomanM(m6NetProfitSum) : "—"}
              unit="تومان"
              sublabel={
                state.antiWasteGuardEnabled
                  ? `صرفه‌جویی گارد: ${formatTomanM(wastedSpendRescued * 0.45)}`
                  : `${filteredCampaigns.length} کمپین فعال`
              }
              tone={m6NetProfitSum >= 0 ? "profit" : "leakage"}
              loading={!data}
            />
            <KpiMetricTile
              label="سهم مخاطبان متقاعدپذیر"
              value={data ? `${data.m6_uplift.metrics.persuadables_pct.toFixed(1)}%` : "—"}
              sublabel={`سگ‌های خفته (ریزش‌زا): ${data?.m6_uplift.metrics.sleeping_dogs_pct ?? 0}%`}
              tone="ai"
              loading={!data}
            />
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
            <KpiMetricTile
              label="سود مرکب ۱۸۰ روزه (M7)"
              value={data ? formatTomanM(m7Totals.sum180) : "—"}
              unit="تومان"
              sublabel={`۹۰روزه: ${formatTomanM(m7Totals.sum90)}`}
              tone="profit"
              loading={!data}
            />
            <KpiMetricTile
              label="سود کوتاه‌مدت ۳۰ روزه"
              value={data ? formatTomanM(m7Totals.sum30) : "—"}
              unit="تومان"
              sublabel={`ضریب مرکب ۱۸۰/۳۰: ${m7Totals.compoundingRatio.toFixed(2)}x`}
              tone="ai"
              loading={!data}
            />
            <KpiMetricTile
              label="ماندگاری اثر تبلیغ (Adstock)"
              value={
                activeChannel
                  ? `${Math.round(activeChannel.adstock_decay_alpha * 100)}%`
                  : data
                    ? `${Math.round(data.m7_adstock.metrics.avg_adstock_alpha * 100)}%`
                    : "—"
              }
              sublabel={`پوشش ${data?.m7_adstock.metrics.geos_modeled ?? 40} منطقه جغرافیایی`}
              tone="warning"
              loading={!data}
            />
            <KpiMetricTile
              label="بیشترین ظرفیت رشد بدون اشباع"
              value={m7Totals.headroomCh?.channel_name_fa || "—"}
              sublabel={m7Totals.headroomCh ? `اشباع فعلی: ${m7Totals.headroomCh.current_saturation_pct}%` : undefined}
              tone="accent"
              loading={!data}
            />
          </div>
        )}

        {state.tab === "campaigns" ? (
          <div className="grid grid-cols-12 gap-2.5">
            <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5">
              <ChartCard
                title="نرخ بازگشت سرمایه افزایشی کمپین‌ها (Incremental ROAS)"
                subtitle="کلیک روی هر ستون برای تمرکز روی همان کمپین"
              >
                <DynamicPlotlyChart
                  height={280}
                  data={campaignTraces}
                  onPointClick={handleCampaignClick}
                  layout={{ margin: { t: 26, r: 14, b: 56, l: 42 } }}
                />
              </ChartCard>

              {/* Anti-Waste Discount Guardrail Card */}
              <GlassCard
                title="گارد ضدتخفیف هرز (Anti-Waste Causal Guardrail)"
                subtitle="جلوگیری از ارسال تخفیف به قطعی‌ها (Sure Things) و سگ‌های خفته (Sleeping Dogs)"
                tone={state.antiWasteGuardEnabled ? "profit" : "warning"}
                action={
                  <button
                    type="button"
                    onClick={() => patch({ antiWasteGuardEnabled: !state.antiWasteGuardEnabled })}
                    className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <ShieldCheck className="h-3.5 w-3.5 text-[var(--finance-profit)]" />
                    <span>{state.antiWasteGuardEnabled ? "گارد فعال است" : "گارد غیرفعال"}</span>
                  </button>
                }
              >
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--finance-profit-border)]">
                    <div className="text-[10px] text-[var(--finance-profit)] font-bold">متقاعدپذیرها (هدف اصلی)</div>
                    <div className="text-[15px] font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                      <Num>{persuadablesPct.toFixed(1)}%</Num>
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--finance-ai)] font-bold">قطعی‌ها (بدون نیاز تخفیف)</div>
                    <div className="text-[15px] font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                      <Num>{sureThingsPct.toFixed(1)}%</Num>
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)] font-bold">بی‌اثرها (مسدود)</div>
                    <div className="text-[15px] font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                      <Num>{lostCausesPct}%</Num>
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--finance-leakage-border)]">
                    <div className="text-[10px] text-[var(--finance-leakage)] font-bold">سگ‌های خفته (ممنوع)</div>
                    <div className="text-[15px] font-extrabold text-[var(--text-primary)] tabular-num mt-0.5">
                      <Num>{sleepingDogsPct.toFixed(1)}%</Num>
                    </div>
                  </div>
                </div>
              </GlassCard>
            </div>

            <div className="col-span-12 lg:col-span-5">
              <GlassCard title="کارنامه کمپین‌های علّی (M6)" badge={`${filteredCampaigns.length} کمپین`}>
                <ExecutiveTable
                  columns={campaignColumns}
                  rows={filteredCampaigns}
                  rowKey={(c) => c.campaign_id}
                  selectedRowKey={state.selectedCampaignId}
                  onRowClick={(c) =>
                    patch({ selectedCampaignId: state.selectedCampaignId === c.campaign_id ? null : c.campaign_id })
                  }
                  density="compact"
                  maxHeight={390}
                  ariaLabel="جدول کمپین‌های علّی M6"
                />
              </GlassCard>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-2.5">
            <WhatIfSlider
              label="شبیه‌سازی ضریب بودجه کانال‌های تبلیغاتی (Hill Saturation)"
              value={state.budgetMultiplier}
              min={0.5}
              max={2.0}
              step={0.1}
              unit="x"
              baselineValue={1.0}
              tone="profit"
              presets={[
                { label: "0.7x", value: 0.7 },
                { label: "1.0x", value: 1.0 },
                { label: "1.4x", value: 1.4 },
                { label: "1.8x", value: 1.8 },
              ]}
              onChange={(v) => patch({ budgetMultiplier: v })}
            />

            <div className="grid grid-cols-12 gap-2.5">
              <div className="col-span-12 lg:col-span-6">
                <ChartCard
                  title="منحنی اشباع بودجه کانال‌ها (Hill Saturation)"
                  subtitle="نقطه کاهش بازده نهایی برای جابه‌جایی بودجه بین کانال‌ها"
                >
                  <DynamicPlotlyChart
                    height={330}
                    data={saturationTraces}
                    layout={{
                      legend: { orientation: "h", y: 1.10, x: 0.5, xanchor: "center" },
                      margin: { t: 28, r: 12, b: 36, l: 42 },
                    }}
                  />
                </ChartCard>
              </div>
              <div className="col-span-12 lg:col-span-6">
                <ChartCard
                  title="کوهورت سود مرکب ۳۰ / ۹۰ / ۱۸۰ روزه (M7)"
                  subtitle="اثر ماندگار برند و تکرار سفارش در افق ۶ ماهه"
                >
                  <DynamicPlotlyChart
                    height={330}
                    data={channelTraces}
                    onPointClick={handleChannelClick}
                    layout={{
                      barmode: "group",
                      legend: { orientation: "h", y: 1.10, x: 0.5, xanchor: "center" },
                      margin: { t: 28, r: 12, b: 56, l: 42 },
                    }}
                  />
                </ChartCard>
              </div>
            </div>
          </div>
        )}
      </div>

      <BottomSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        title="برنامه زمان‌بندی ۱۲ هفته‌ای توزیع بودجه تبلیغات"
      >
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {(data?.m7_adstock.spend_phasing_12w ?? []).map((w) => (
            <div key={w.week} className="liquid-glass rounded-[var(--radius-md)] p-3 text-center">
              <div className="text-[11px] text-[var(--text-muted)]">
                هفته <Num>{w.week}</Num>
              </div>
              <div className="text-[17px] font-black text-[var(--brand-accent)] mt-1 tabular-num">
                <Num>{(w.total_budget_share_pct * state.budgetMultiplier).toFixed(1)}%</Num>
              </div>
              <div className="text-[10.5px] text-[var(--finance-profit)] mt-0.5 tabular-num">
                شاخص بازده <Num>{w.expected_response_idx.toFixed(2)}</Num>
              </div>
            </div>
          ))}
        </div>
      </BottomSheet>
    </AppShell>
  );
}
