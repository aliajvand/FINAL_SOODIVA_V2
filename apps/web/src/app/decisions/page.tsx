"use client";

import React, { useEffect, useMemo, useState } from "react";
import { GitBranch, PlusCircle } from "lucide-react";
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
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";
import {
  createDecision,
  fetchDecisionRoiSummary,
  fetchDecisionsData,
  type DecisionContextRecord,
  type DecisionRoiSummary,
} from "@/lib/moatApi";

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

const AVAILABLE_WHY_TAGS = [
  "بهای جایگزینی ارز",
  "حفظ کف سود نقدی",
  "فشار رقابتی",
  "محدودیت نقدینگی چک",
  "حساسیت مغازه‌دار",
  "فصلی/مناسبتی",
];

export default function DecisionsPage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [decisions, setDecisions] = useState<DecisionContextRecord[]>([]);
  const [roiSummary, setRoiSummary] = useState<DecisionRoiSummary | null>(null);
  const [selectedId, setSelectedId] = useState<string>("");
  const [viewMode, setViewMode] = useState<"graph" | "table">("graph");
  const [modalOpen, setModalOpen] = useState(false);
  const [saving, setSaving] = useState(false);

  const [formEntity, setFormEntity] = useState("برنج طارم هاشمی ۵ کیلویی");
  const [formModule, setFormModule] = useState<DecisionContextRecord["source_module"]>("M8");
  const [formAction, setFormAction] = useState<DecisionContextRecord["decision_action"]>("APPROVED");
  const [formDelta, setFormDelta] = useState("65");
  const [formRationale, setFormRationale] = useState("");
  const [formTags, setFormTags] = useState<string[]>(["حفظ کف سود نقدی"]);

  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);

  useEffect(() => {
    Promise.all([
      fetchDecisionsData(),
      fetchDecisionRoiSummary().catch(() => null),
      apiGet<IngestionSummary>("/ingestion/health").catch(() => null),
    ]).then(([list, roi, ing]) => {
      setDecisions(list);
      if (roi) setRoiSummary(roi);
      if (list.length > 0) setSelectedId(list[0].decision_id);
      if (ing) setIngestion(ing);
    });
  }, []);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters]);

  const activeDecision = useMemo(
    () => decisions.find((d) => d.decision_id === selectedId) ?? decisions[0] ?? null,
    [decisions, selectedId],
  );

  const handleLogDecision = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formRationale.trim() || saving) return;
    setSaving(true);
    try {
      const deltaM = Number(formDelta) || 40;
      const created = await createDecision({
        actor_role: "cfo",
        source_module: formModule,
        entity_type: formModule === "M4" ? "NODE" : "SKU",
        entity_id: `ENT-${Date.now().toString().slice(-5)}`,
        entity_name_fa: formEntity.trim() || "قلم کالایی",
        model_recommended_fa: `پیشنهاد بهینه ${formModule}`,
        human_decision_fa:
          formAction === "APPROVED"
            ? "تایید کامل پیشنهاد مدل"
            : formAction === "MODIFIED"
              ? "ویرایش دستی پارامترها با ثبت چرایی"
              : "رد پیشنهاد و جایگزینی سیاست مدیر",
        decision_action: formAction,
        why_tags: formTags.length > 0 ? formTags : ["تصمیم مدیریتی"],
        rationale_fa: formRationale.trim(),
        expected_margin_delta: deltaM * 1_000_000,
      });
      const [freshList, freshRoi] = await Promise.all([
        fetchDecisionsData(),
        fetchDecisionRoiSummary().catch(() => null),
      ]);
      setDecisions(freshList);
      if (freshRoi) setRoiSummary(freshRoi);
      setSelectedId(created.decision_id);
      setFormRationale("");
      setModalOpen(false);
    } finally {
      setSaving(false);
    }
  };

  const graphTraces = useMemo(() => {
    if (!decisions.length) return [];
    const subset = decisions.slice(0, 6);
    const xs: number[] = [];
    const ys: number[] = [];
    const labels: string[] = [];
    const nodeColors: string[] = [];
    const edgeX: (number | null)[] = [];
    const edgeY: (number | null)[] = [];

    subset.forEach((d, idx) => {
      const y = subset.length - idx;
      // Stage 1: Model Recommendation -> Stage 2: Human Action -> Stage 3: 30/60d Outcome
      xs.push(1, 2, 3);
      ys.push(y, y, y);
      labels.push(
        `${d.source_module}: ${d.entity_name_fa.slice(0, 16)}`,
        d.decision_action === "APPROVED"
          ? "تایید کامل"
          : d.decision_action === "MODIFIED"
            ? "تعدیل دستی"
            : "رد پیشنهاد",
        d.actual_margin_60d_m !== null
          ? `+${d.actual_margin_60d_m}M (60d)`
          : d.actual_margin_30d_m !== null
            ? `+${d.actual_margin_30d_m}M (30d)`
            : "در انتظار ۳۰روزه",
      );
      const actColor =
        d.decision_action === "APPROVED"
          ? colors.profit
          : d.decision_action === "MODIFIED"
            ? colors.warning
            : colors.leakage;
      const outColor =
        d.actual_margin_60d_m !== null || d.actual_margin_30d_m !== null
          ? colors.profit
          : colors.neutral;
      nodeColors.push(colors.ai, actColor, outColor);
      edgeX.push(1, 2, 3, null);
      edgeY.push(y, y, y, null);
    });

    return [
      {
        type: "scatter",
        mode: "lines",
        x: edgeX,
        y: edgeY,
        line: { color: colors.borderStrong, width: 2 },
        hoverinfo: "none",
        showlegend: false,
      },
      {
        type: "scatter",
        mode: "markers+text",
        x: xs,
        y: ys,
        text: labels,
        textposition: "top center",
        marker: { size: 18, color: nodeColors, line: { width: 1.5, color: colors.textPrimary } },
        hovertemplate: "%{text}<extra></extra>",
        showlegend: false,
      },
    ];
  }, [decisions, colors]);

  const columns: ExecutiveColumn<DecisionContextRecord>[] = [
    {
      key: "entity_name_fa",
      header: "موجودیت / تاریخ",
      sortable: true,
      sortValue: (d) => d.created_jalali,
      render: (d) => (
        <div>
          <div className="font-bold text-[var(--text-primary)]">{d.entity_name_fa}</div>
          <div className="text-[10px] text-[var(--text-muted)]">
            {d.created_jalali} · {d.actor_label_fa} ({d.source_module})
          </div>
        </div>
      ),
    },
    {
      key: "decision_action",
      header: "اقدام مدیر",
      render: (d) => (
        <StatusPill
          tone={
            d.decision_action === "APPROVED"
              ? "profit"
              : d.decision_action === "MODIFIED"
                ? "warning"
                : "leakage"
          }
        >
          {d.decision_action}
        </StatusPill>
      ),
    },
    {
      key: "expected_margin_delta_m",
      header: "سود مورد انتظار",
      numeric: true,
      sortable: true,
      sortValue: (d) => d.expected_margin_delta_m,
      render: (d) => <Num>+{d.expected_margin_delta_m.toFixed(1)}M</Num>,
    },
    {
      key: "actual_margin_30d_m",
      header: "محقق‌شده ۳۰/۶۰روزه",
      numeric: true,
      render: (d) => {
        const val = d.actual_margin_60d_m ?? d.actual_margin_30d_m;
        return val !== null ? (
          <StatusPill tone="profit">
            <Num>+{val.toFixed(1)}M</Num>
          </StatusPill>
        ) : (
          <StatusPill tone="neutral">در انتظار ارزیابی</StatusPill>
        );
      },
    },
  ];

  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const adoptionRate = useMemo(() => {
    if (!decisions.length) return 0;
    const adopted = decisions.filter((d) => d.decision_action !== "REJECTED").length;
    return Math.round((adopted / decisions.length) * 100);
  }, [decisions]);
  const realized30dSum = roiSummary
    ? roiSummary.groups.reduce((acc, g) => acc + g.realized_30d_margin_sum / 1e6, 0)
    : decisions.reduce((acc, d) => acc + (d.actual_margin_30d_m ?? 0), 0);
  const realized60dSum = roiSummary
    ? roiSummary.groups.reduce((acc, g) => acc + g.realized_60d_margin_sum / 1e6, 0)
    : decisions.reduce((acc, d) => acc + (d.actual_margin_60d_m ?? 0), 0);

  return (
    <AppShell
      title="گراف تصمیم و حافظه سازمانی (Decision Context Graph)"
      subtitle="ثبت چرایی تایید، ویرایش یا رد پیشنهادهای مدل و رصد خودکار پیامد مالی ۳۰ و ۶۰ روز بعد"
      activeModuleId="M8"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          filters={filters}
          onChange={setFilters}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
        />
      }
      actions={
        <button
          type="button"
          onClick={() => setModalOpen(true)}
          className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer shadow-sm whitespace-nowrap"
        >
          <PlusCircle className="h-3.5 w-3.5" />
          <span>ثبت تصمیم جدید</span>
        </button>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedControl
            value={viewMode}
            onChange={setViewMode}
            options={[
              { id: "graph", label: "گراف علّی تصمیم‌ها (۳ مرحله‌ای)" },
              { id: "table", label: "جدول ممیزی و چرایی (Why Log)" },
            ]}
          />
          <StatusPill tone="ai" icon={<GitBranch className="h-3.5 w-3.5" />}>
            حلقه یادگیری بسته ۳۰–۶۰ روزه
          </StatusPill>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="کل تصمیم‌های ثبت‌شده"
            value={decisions.length}
            sublabel="ذخیره با شناسه کاربر و چرایی فارسی"
            tone="ai"
          />
          <KpiMetricTile
            label="نرخ تبعیت از پیشنهاد مدل"
            value={`${adoptionRate}%`}
            sublabel="شامل تایید کامل و تعدیل هدفمند"
            tone="profit"
          />
          <KpiMetricTile
            label="سود محقق‌شده ۳۰ روزه"
            value={`+${realized30dSum.toFixed(1)}M`}
            unit="تومان"
            sublabel="مقایسه خودکار با هدف اولیه"
            tone="profit"
          />
          <KpiMetricTile
            label="سود محقق‌شده ۶۰ روزه"
            value={`+${realized60dSum.toFixed(1)}M`}
            unit="تومان"
            sublabel="تغذیه حلقه بازآموزش بعدی"
            tone="accent"
          />
        </div>

        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-7">
            {viewMode === "graph" ? (
              <ChartCard
                title="گراف علّی: پیشنهاد مدل → اقدام مدیر → پیامد مالی ۳۰/۶۰روزه"
                subtitle="ردیابی کامل زنجیره تصمیم‌گیری در حافظه سازمانی"
              >
                <DynamicPlotlyChart
                  height={365}
                  data={graphTraces}
                  layout={{
                    margin: { t: 28, r: 30, b: 36, l: 30 },
                    xaxis: {
                      tickvals: [1, 2, 3],
                      ticktext: ["۱. پیشنهاد مدل", "۲. اقدام مدیر", "۳. پیامد مالی"],
                      range: [0.5, 3.5],
                    },
                    yaxis: { showticklabels: false, range: [0.4, Math.max(3, decisions.slice(0, 6).length) + 0.7] },
                  }}
                />
              </ChartCard>
            ) : (
              <GlassCard title="جدول ممیزی تصمیم‌ها و پیامد مالی" badge={`${decisions.length} رکورد`}>
                <ExecutiveTable
                  columns={columns}
                  rows={decisions}
                  rowKey={(d) => d.decision_id}
                  selectedRowKey={activeDecision?.decision_id ?? null}
                  onRowClick={(d) => setSelectedId(d.decision_id)}
                  density="compact"
                  maxHeight={365}
                  ariaLabel="جدول ممیزی تصمیم‌های سازمانی"
                />
              </GlassCard>
            )}
          </div>

          <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5">
            <GlassCard
              title={activeDecision ? `جزئیات و چرایی: ${activeDecision.entity_name_fa}` : "انتخاب تصمیم"}
              badge={activeDecision?.decision_action}
              tone={
                activeDecision?.decision_action === "APPROVED"
                  ? "profit"
                  : activeDecision?.decision_action === "MODIFIED"
                    ? "warning"
                    : "leakage"
              }
            >
              {activeDecision ? (
                <div className="space-y-3 text-[11.5px]">
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">پیشنهاد سیستم ({activeDecision.source_module}):</div>
                    <div className="font-bold text-[var(--text-primary)] mt-0.5">
                      {activeDecision.model_recommended_fa}
                    </div>
                  </div>
                  <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">تصمیم ثبت‌شده ({activeDecision.actor_label_fa}):</div>
                    <div className="font-bold text-[var(--text-primary)] mt-0.5">
                      {activeDecision.human_decision_fa}
                    </div>
                  </div>
                  <div className="space-y-1">
                    <div className="text-[10px] font-bold text-[var(--text-muted)]">برچسب‌های چرایی (Why Tags):</div>
                    <div className="flex flex-wrap gap-1.5">
                      {activeDecision.why_tags.map((tag) => (
                        <StatusPill key={tag} tone="ai">
                          {tag}
                        </StatusPill>
                      ))}
                    </div>
                  </div>
                  <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] p-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                    {activeDecision.rationale_fa}
                  </div>
                  <div className="grid grid-cols-3 gap-2 pt-1">
                    <div className="liquid-pill rounded-[var(--radius-sm)] p-2 text-center">
                      <div className="text-[9.5px] text-[var(--text-muted)]">هدف اولیه</div>
                      <div className="font-extrabold text-[var(--text-primary)] tabular-num">
                        <Num>+{activeDecision.expected_margin_delta_m}M</Num>
                      </div>
                    </div>
                    <div className="liquid-pill rounded-[var(--radius-sm)] p-2 text-center">
                      <div className="text-[9.5px] text-[var(--text-muted)]">محقق ۳۰روزه</div>
                      <div className="font-extrabold text-[var(--finance-profit)] tabular-num">
                        <Num>
                          {activeDecision.actual_margin_30d_m !== null
                            ? `+${activeDecision.actual_margin_30d_m}M`
                            : "در انتظار"}
                        </Num>
                      </div>
                    </div>
                    <div className="liquid-pill rounded-[var(--radius-sm)] p-2 text-center">
                      <div className="text-[9.5px] text-[var(--text-muted)]">محقق ۶۰روزه</div>
                      <div className="font-extrabold text-[var(--finance-profit)] tabular-num">
                        <Num>
                          {activeDecision.actual_margin_60d_m !== null
                            ? `+${activeDecision.actual_margin_60d_m}M`
                            : "در انتظار"}
                        </Num>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="h-48 rounded-[var(--radius-md)] glass-shimmer" />
              )}
            </GlassCard>
          </div>
        </div>
      </div>

      {/* Modal to Log a New Decision */}
      <BottomSheet
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        title="ثبت تصمیم جدید در گراف حافظه سازمانی"
        subtitle="ثبت اقدام مدیر و چرایی تصمیم برای پایش مالی ۳۰ و ۶۰ روز بعد"
      >
        <form onSubmit={(e) => void handleLogDecision(e)} className="space-y-3 text-[12px]">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
                کالا / مشتری / منطقه هدف
              </label>
              <input
                type="text"
                value={formEntity}
                onChange={(e) => setFormEntity(e.target.value)}
                required
                className="w-full liquid-pill rounded-[var(--radius-sm)] px-3 py-2 text-[12px] text-[var(--text-primary)]"
              />
            </div>
            <div>
              <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
                ماژول مرجع
              </label>
              <select
                value={formModule}
                onChange={(e) => setFormModule(e.target.value as DecisionContextRecord["source_module"])}
                className="w-full liquid-pill rounded-[var(--radius-sm)] px-3 py-2 text-[12px] text-[var(--text-primary)] bg-transparent"
              >
                <option value="M8" className="bg-[var(--bg-canvas)]">M8 — بهینه‌ساز قیمت و باندل</option>
                <option value="M4" className="bg-[var(--bg-canvas)]">M4 — رادار ریزش خاموش</option>
                <option value="M5" className="bg-[var(--bg-canvas)]">M5 — پیش‌بینی تقاضا</option>
                <option value="TOPOLOGY_M4" className="bg-[var(--bg-canvas)]">گراف انتقال تقاضا M9</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
                نوع اقدام
              </label>
              <SegmentedControl
                value={formAction}
                onChange={setFormAction}
                options={[
                  { id: "APPROVED", label: "تایید" },
                  { id: "MODIFIED", label: "ویرایش دستی" },
                  { id: "REJECTED", label: "رد" },
                ]}
              />
            </div>
            <div>
              <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
                رشد سود مورد انتظار (میلیون تومان)
              </label>
              <input
                type="number"
                value={formDelta}
                onChange={(e) => setFormDelta(e.target.value)}
                className="w-full liquid-pill rounded-[var(--radius-sm)] px-3 py-2 text-[12px] text-[var(--text-primary)] tabular-num"
              />
            </div>
          </div>

          <div>
            <div className="text-[11px] font-bold text-[var(--text-muted)] mb-1.5">برچسب چرایی:</div>
            <div className="flex flex-wrap gap-1.5">
              {AVAILABLE_WHY_TAGS.map((tag) => {
                const selected = formTags.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    onClick={() =>
                      setFormTags((prev) =>
                        prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag],
                      )
                    }
                    className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                      selected
                        ? "bg-[var(--brand-accent)] text-white"
                        : "liquid-pill text-[var(--text-muted)]"
                    }`}
                  >
                    {tag}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
              توضیح و استدلال مدیریتی (الزامی)
            </label>
            <textarea
              rows={3}
              required
              value={formRationale}
              onChange={(e) => setFormRationale(e.target.value)}
              placeholder="چرا این تصمیم اتخاذ یا تعدیل شد؟"
              className="w-full liquid-pill rounded-[var(--radius-sm)] px-3 py-2 text-[12px] text-[var(--text-primary)]"
            />
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setModalOpen(false)}
              className="liquid-pill rounded-full px-4 py-1.5 text-[11px] font-bold cursor-pointer"
            >
              انصراف
            </button>
            <button
              type="submit"
              disabled={saving || !formRationale.trim()}
              className="rounded-full bg-[var(--brand-accent)] text-white px-4 py-1.5 text-[11px] font-bold cursor-pointer disabled:opacity-60"
            >
              {saving ? "در حال ذخیره..." : "ثبت در گراف تصمیم"}
            </button>
          </div>
        </form>
      </BottomSheet>
    </AppShell>
  );
}
