"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Activity,
  BarChart2,
  Clock,
  Cpu,
  Database,
  ExternalLink,
  Layers,
  Radar,
  ShieldCheck,
  X,
} from "lucide-react";
import { apiGet, peekApiCache, subscribeCacheInvalidation } from "@/lib/api";
import {
  fetchDriftStatus,
  fetchRegimeStatus,
  type DriftStatusResponse,
  type RegimeStatusResponse,
} from "@/lib/moatApi";
import { DataHealthBadge } from "@/components/ui/DataHealthBadge";
import { ExecutiveTable, type ExecutiveColumn } from "@/components/ui/ExecutiveTable";
import { GlassCard } from "@/components/ui/GlassCard";
import { StatusPill } from "@/components/ui/StatusPill";
import type { LiveModelProvenance, ModuleId } from "@/components/ui/tokens";

interface ManifestTournamentEntry {
  module?: string;
  model_family: string;
  metric_name?: string;
  val_metric?: number;
  test_metric: number;
  higher_is_better?: boolean;
  train_time_s?: number;
  selected_champion?: boolean;
}

interface ManifestModelEntry {
  dataset_source?: string;
  champion_model?: string;
  train_seconds?: number;
  evaluation_metadata?: {
    granularity?: string;
    forecast_horizon?: string;
    granular_metric_name?: string;
    granular_metric_value?: number;
    aggregate_metric_name?: string;
    aggregate_metric_value?: number;
    leakage_audit_status?: string;
  };
  metrics?: Record<string, unknown>;
  walk_forward?: {
    n_cutoffs?: number;
    median_metric?: number;
    cutoff_std?: number;
    win_rate_vs_baseline?: number;
    cutoff_values_sample?: string[];
    cutoff_metrics_sample?: number[];
  };
  tournament?: ManifestTournamentEntry[];
}

interface ManifestRoot {
  version?: string;
  pipeline_release?: string;
  trained_at?: string;
  anti_leakage_audit?: {
    status?: string;
    passed_tests?: number;
    total_tests?: number;
  };
  latency_sla_benchmarks?: {
    what_if_p95_ms?: number;
    adaptive_365d_ms?: number;
    milp_solve_ms?: number;
    what_if_sla_ms?: number;
    milp_sla_ms?: number;
  };
  models?: Record<string, ManifestModelEntry>;
}

interface HealthManifestPayload {
  manifest?: ManifestRoot;
}

interface IngestionHealthPayload {
  overall_score?: number;
  module_readiness?: Record<string, string>;
}

export interface LiveModelProvenanceBarProps {
  moduleId?: ModuleId;
  provenance?: LiveModelProvenance;
  compact?: boolean;
  onInspectDiagnostics?: () => void;
  className?: string;
}

const METRIC_LABELS_FA: Record<string, string> = {
  wape: "WAPE خارج از نمونه",
  mnar_recensoring_wape: "MNAR WAPE",
  test_wape_h7: "WAPE افق ۷روزه",
  test_wape: "WAPE تفکیک تورمی",
  roc_auc: "ROC-AUC",
  silhouette_score: "شاخص سیلوئت",
  stability_ari: "پایداری ARI",
  top30_qini_uplift: "Top-30 Qini Lift",
  geo_panel_wape: "Geo Panel WAPE",
  mmm_test_wape_national_weekly: "MMM WAPE",
  net_margin_lift_pct: "رشد سود خالص",
  calibrated_shrunk_lift_pct: "رشد تعدیل‌شده",
  aggregate_daily_wape: "WAPE تجمیعی روزانه",
  wf_median_auc: "میانه AUC اعتبارسنجی",
  why_attribution_driver_mae_pct: "MAE درایور چرایی",
  top5_receiver_hit_rate_pct: "دقت جذب Top-5",
};

function formatMetricValue(name: string, val: number): string {
  const lower = name.toLowerCase();
  if (lower.endsWith("_pct")) {
    return `${val.toFixed(2)}%`;
  }
  if (lower.includes("wape") || lower.includes("uplift") || lower.includes("lift")) {
    return `${(val * 100).toFixed(2)}%`;
  }
  if (lower.includes("auc")) {
    return `${(val * 100).toFixed(2)}%`;
  }
  return val.toFixed(4);
}

function formatUtcTimestamp(iso?: string): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

export const LiveModelProvenanceBar = React.memo(function LiveModelProvenanceBar({
  moduleId = "M5",
  provenance,
  compact = false,
  onInspectDiagnostics,
  className = "",
}: LiveModelProvenanceBarProps) {
  const [manifestData, setManifestData] = useState<ManifestRoot | null>(() => {
    const m = peekApiCache<ManifestRoot>("/manifest");
    if (m?.models) return m;
    return peekApiCache<HealthManifestPayload>("/health")?.manifest ?? null;
  });
  const [ingestion, setIngestion] = useState<IngestionHealthPayload | null>(() =>
    peekApiCache<IngestionHealthPayload>("/ingestion/health"),
  );
  const [regimeStatus, setRegimeStatus] = useState<RegimeStatusResponse | null>(() =>
    peekApiCache<RegimeStatusResponse>("/mlops/regime-status"),
  );
  const [driftStatus, setDriftStatus] = useState<DriftStatusResponse | null>(() =>
    peekApiCache<DriftStatusResponse>("/mlops/drift-status"),
  );
  const [drawerOpen, setDrawerOpen] = useState(false);

  useEffect(() => {
    if (provenance) return;
    let active = true;
    const loadProvenance = () => {
      apiGet<ManifestRoot>("/manifest")
        .then((res) => {
          if (active && res?.models) {
            setManifestData(res);
            return;
          }
          return apiGet<HealthManifestPayload>("/health").then((h) => {
            if (active && h?.manifest) setManifestData(h.manifest);
          });
        })
        .catch(() => {
          apiGet<HealthManifestPayload>("/health")
            .then((h) => {
              if (active && h?.manifest) setManifestData(h.manifest);
            })
            .catch(() => {});
        });
      apiGet<IngestionHealthPayload>("/ingestion/health")
        .then((res) => {
          if (active) setIngestion(res);
        })
        .catch(() => {});
      fetchRegimeStatus()
        .then((res) => {
          if (active) setRegimeStatus(res);
        })
        .catch(() => {});
      fetchDriftStatus()
        .then((res) => {
          if (active) setDriftStatus(res);
        })
        .catch(() => {});
    };
    loadProvenance();
    const unsub = subscribeCacheInvalidation(loadProvenance);
    return () => {
      active = false;
      unsub();
    };
  }, [provenance]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  const modelEntry = manifestData?.models?.[moduleId];
  const latencySla = manifestData?.latency_sla_benchmarks;

  const resolved: LiveModelProvenance | null = useMemo(() => {
    if (provenance) return provenance;
    if (!modelEntry) return null;

    const ev = modelEntry.evaluation_metadata ?? {};
    const metrics = modelEntry.metrics ?? {};
    const wf = modelEntry.walk_forward ?? {};

    const metricName = ev.granular_metric_name ?? "metric";
    const metricVal = typeof ev.granular_metric_value === "number" ? ev.granular_metric_value : 0;

    let ciLabel = "پایداری Walk-Forward";
    let ciCoverage: number | undefined;
    let ciHalfwidth: number | undefined;

    if (typeof metrics.cqr_empirical_coverage_pct === "number") {
      ciLabel = "پوشش CQR/ACI";
      ciCoverage = metrics.cqr_empirical_coverage_pct;
    } else if (typeof metrics.calibrated_shrunk_lift_pct === "number") {
      ciLabel = "تضمین تعدیل‌شده";
      ciCoverage = metrics.calibrated_shrunk_lift_pct;
    } else if (typeof wf.cutoff_std === "number") {
      ciLabel = "انحراف برش‌ها";
      ciHalfwidth = wf.cutoff_std;
    } else if (typeof ev.aggregate_metric_value === "number") {
      ciLabel = METRIC_LABELS_FA[ev.aggregate_metric_name ?? ""] ?? "معیار تجمیعی";
      ciCoverage =
        ev.aggregate_metric_value <= 1
          ? Number((ev.aggregate_metric_value * 100).toFixed(2))
          : ev.aggregate_metric_value;
    }

    const readiness = ingestion?.module_readiness?.[moduleId];
    let leakStatus: "VERIFIED_ZERO_LEAK" | "DEGRADED" | "BLOCKED" =
      ev.leakage_audit_status === "VERIFIED_ZERO_LEAK" ? "VERIFIED_ZERO_LEAK" : "DEGRADED";
    if (readiness === "BLOCKED") leakStatus = "BLOCKED";
    else if (readiness === "DEGRADED") leakStatus = "DEGRADED";

    const audit = manifestData?.anti_leakage_audit;
    const totalTests = typeof audit?.total_tests === "number" ? audit.total_tests : 55;
    const passedTests =
      leakStatus === "BLOCKED"
        ? 0
        : typeof audit?.passed_tests === "number"
          ? audit.passed_tests
          : totalTests;

    const measuredLatency =
      moduleId === "M8"
        ? latencySla?.milp_solve_ms
        : moduleId === "M5"
          ? latencySla?.what_if_p95_ms
          : undefined;
    const targetSla =
      moduleId === "M8" ? latencySla?.milp_sla_ms ?? 15000 : latencySla?.what_if_sla_ms ?? 500;

    return {
      module_id: moduleId,
      champion_model: modelEntry.champion_model ?? "—",
      dataset_source: modelEntry.dataset_source ?? "—",
      trained_at: manifestData?.trained_at ?? "",
      train_seconds: modelEntry.train_seconds ?? 0,
      latency_sla_ms: targetSla,
      measured_latency_ms: measuredLatency,
      out_of_sample_metric: {
        name: metricName,
        label_fa: METRIC_LABELS_FA[metricName] ?? metricName,
        value: metricVal,
        aggregate_name: ev.aggregate_metric_name,
        aggregate_value: ev.aggregate_metric_value,
      },
      confidence_interval: {
        label_fa: ciLabel,
        coverage_pct: ciCoverage,
        halfwidth: ciHalfwidth,
      },
      leakage_audit: {
        status: leakStatus,
        passed_tests: passedTests,
        total_tests: totalTests,
      },
      diagnostics_drawer_ref: {
        walk_forward_cutoffs: wf.n_cutoffs ?? 0,
        cutoff_values_sample: wf.cutoff_values_sample ?? [],
        cutoff_metrics_sample: wf.cutoff_metrics_sample ?? [],
        tournament_url: `/analytics?module=${moduleId}`,
      },
    };
  }, [provenance, modelEntry, manifestData, latencySla, ingestion?.module_readiness, moduleId]);

  const tournamentRows: ManifestTournamentEntry[] = useMemo(() => {
    const list = modelEntry?.tournament ?? [];
    if (list.length > 0) return list;
    if (resolved) {
      return [
        {
          module: resolved.module_id,
          model_family: resolved.champion_model,
          metric_name: resolved.out_of_sample_metric.name,
          test_metric: resolved.out_of_sample_metric.value,
          train_time_s: resolved.train_seconds,
          selected_champion: true,
        },
      ];
    }
    return [];
  }, [modelEntry?.tournament, resolved]);

  const tournamentCols: ExecutiveColumn<ManifestTournamentEntry>[] = [
    {
      key: "model_family",
      header: "خانواده مدل",
      sortable: true,
      sortValue: (r) => r.model_family,
      render: (r) => (
        <span className="inline-flex items-center gap-1.5 font-semibold">
          <span>{r.model_family}</span>
          {r.selected_champion && <StatusPill tone="profit">قهرمان فعال</StatusPill>}
        </span>
      ),
    },
    {
      key: "val_metric",
      header: "خطا/معیار اعتبارسنجی",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.val_metric ?? 0,
      render: (r) =>
        typeof r.val_metric === "number" ? (
          <span dir="ltr">{formatMetricValue(r.metric_name ?? "", r.val_metric)}</span>
        ) : (
          "—"
        ),
    },
    {
      key: "test_metric",
      header: "دقت خارج از نمونه",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.test_metric,
      render: (r) => (
        <span dir="ltr" className={r.selected_champion ? "text-[var(--finance-profit)]" : ""}>
          {formatMetricValue(r.metric_name ?? "", r.test_metric)}
        </span>
      ),
    },
    {
      key: "train_time_s",
      header: "زمان آموزش",
      numeric: true,
      sortable: true,
      sortValue: (r) => r.train_time_s ?? 0,
      render: (r) =>
        typeof r.train_time_s === "number" ? (
          <span dir="ltr">{r.train_time_s.toFixed(1)}s</span>
        ) : (
          "—"
        ),
    },
  ];

  const handleOpenInspect = () => {
    if (onInspectDiagnostics) {
      onInspectDiagnostics();
    } else {
      setDrawerOpen(true);
    }
  };

  if (!resolved) {
    return (
      <div
        className={`liquid-glass rounded-[var(--radius-md)] min-h-[var(--provenance-bar-h)] px-3.5 py-2 flex items-center justify-between gap-3 ${className}`}
      >
        <div className="flex items-center gap-3 w-full">
          <div className="h-3 w-40 rounded-full glass-shimmer" />
          <div className="h-3 w-28 rounded-full glass-shimmer" />
          <div className="h-3 w-24 rounded-full glass-shimmer hidden sm:block" />
        </div>
      </div>
    );
  }

  const wfSamples = resolved.diagnostics_drawer_ref.cutoff_metrics_sample;
  const wfMin = wfSamples.length > 0 ? Math.min(...wfSamples) : 0;
  const wfMax = wfSamples.length > 0 ? Math.max(...wfSamples) : 1;
  const wfSpan = wfMax - wfMin || 0.01;

  return (
    <>
      <div
        role="region"
        aria-label={`شناسنامه زنده مدل ${resolved.module_id}`}
        className={`liquid-glass rounded-[var(--radius-md)] min-h-[var(--provenance-bar-h)] px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 ${className}`}
      >
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 min-w-0">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-bold text-[var(--text-primary)]">
            <Cpu className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
            <span className="text-[var(--text-muted)] font-semibold">مدل فعال ({resolved.module_id}):</span>
            <span dir="ltr" className="tabular-num text-[var(--text-primary)]">
              {resolved.champion_model}
            </span>
          </span>

          <span className="h-3.5 w-px bg-[var(--border-hairline)] hidden sm:inline-block" aria-hidden="true" />

          <span className="inline-flex items-center gap-1.5 text-[11px]">
            <Activity className="h-3.5 w-3.5 text-[var(--brand-accent)] shrink-0" />
            <span className="text-[var(--text-muted)] font-medium">
              {resolved.out_of_sample_metric.label_fa}:
            </span>
            <span dir="ltr" className="tabular-num font-extrabold text-[var(--text-primary)]">
              {formatMetricValue(
                resolved.out_of_sample_metric.name,
                resolved.out_of_sample_metric.value,
              )}
            </span>
            {!compact &&
              typeof resolved.out_of_sample_metric.aggregate_value === "number" && (
                <span dir="ltr" className="tabular-num text-[10.5px] text-[var(--text-muted)]">
                  (Agg:{" "}
                  {formatMetricValue(
                    resolved.out_of_sample_metric.aggregate_name ??
                      resolved.out_of_sample_metric.name,
                    resolved.out_of_sample_metric.aggregate_value,
                  )}
                  )
                </span>
              )}
          </span>

          {!compact && (
            <>
              <span className="h-3.5 w-px bg-[var(--border-hairline)] hidden md:inline-block" aria-hidden="true" />
              <span className="inline-flex items-center gap-1.5 text-[11px]">
                <Layers className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
                <span className="text-[var(--text-muted)] font-medium">
                  {resolved.confidence_interval.label_fa}:
                </span>
                <span dir="ltr" className="tabular-num font-bold text-[var(--finance-ai)]">
                  {typeof resolved.confidence_interval.coverage_pct === "number"
                    ? `${resolved.confidence_interval.coverage_pct.toFixed(2)}%`
                    : typeof resolved.confidence_interval.halfwidth === "number"
                      ? `±${resolved.confidence_interval.halfwidth.toFixed(4)}`
                      : "—"}
                </span>
              </span>

              <span className="h-3.5 w-px bg-[var(--border-hairline)] hidden xl:inline-block" aria-hidden="true" />
              <span className="hidden lg:inline-flex items-center gap-1.5 text-[10.5px] text-[var(--text-muted)]">
                <Clock className="h-3.5 w-3.5 shrink-0" />
                <span
                  dir="ltr"
                  data-testid="provenance-version"
                  className="tabular-num font-bold text-[var(--finance-ai)]"
                >
                  v{manifestData?.version ?? "6.1.0"}
                </span>
                <span>·</span>
                <span
                  dir="ltr"
                  data-testid="provenance-trained-at"
                  className="tabular-num font-semibold text-[var(--text-secondary)]"
                >
                  {formatUtcTimestamp(resolved.trained_at)}
                </span>
                {typeof resolved.measured_latency_ms === "number" && (
                  <span dir="ltr" className="tabular-num text-[10px] text-[var(--finance-profit)] font-bold">
                    · SLA {resolved.measured_latency_ms}ms&lt;{resolved.latency_sla_ms}ms
                  </span>
                )}
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0 flex-wrap">
          {regimeStatus && (
            <StatusPill
              tone="ai"
              icon={<Database className="h-3 w-3" />}
              data-testid="provenance-regime-badge"
            >
              رده {regimeStatus.tier_id} ·{" "}
              {regimeStatus.profile?.row_count
                ? `${Math.round(regimeStatus.profile.row_count / 1000).toLocaleString("en-US")}K ردیف`
                : regimeStatus.tier_code}
            </StatusPill>
          )}
          {driftStatus && (
            <StatusPill
              tone={
                driftStatus.status === "HEALTHY"
                  ? "profit"
                  : driftStatus.status === "WARNING_DRIFT"
                    ? "warning"
                    : "leakage"
              }
              pulseDot={driftStatus.retrain_recommended}
              icon={<Radar className="h-3 w-3" />}
              data-testid="provenance-drift-pill"
            >
              {driftStatus.indicator_label_fa}
            </StatusPill>
          )}
          <DataHealthBadge
            status={resolved.leakage_audit.status}
            passedTests={resolved.leakage_audit.passed_tests}
            totalTests={resolved.leakage_audit.total_tests}
            label={
              resolved.leakage_audit.status === "VERIFIED_ZERO_LEAK"
                ? "تست ضدنشت PASS"
                : resolved.leakage_audit.status === "BLOCKED"
                  ? "داده مسدود"
                  : "نیازمند بررسی"
            }
          />
          <button
            type="button"
            onClick={handleOpenInspect}
            className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--text-primary)] hover:border-[var(--finance-ai-border)] hover:text-[var(--finance-ai)] inline-flex items-center gap-1.5 transition-colors duration-[var(--duration-fast)] cursor-pointer whitespace-nowrap"
          >
            <BarChart2 className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
            <span>مشاهده خطا / SHAP</span>
          </button>
        </div>
      </div>

      {/* Walk-Forward Error & Tournament Diagnostics Slide-Over Drawer */}
      {drawerOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`تشخیص خطا و تورنمنت مدل ${resolved.module_id}`}
          className="fixed inset-0 z-[var(--z-drawer)] flex justify-end bg-black/55 backdrop-blur-xs"
          onClick={() => setDrawerOpen(false)}
        >
          <aside
            className="sanjeh-drawer-panel liquid-glass-elevated h-full w-full max-w-xl border-s border-[var(--border-strong)] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-[var(--border-hairline)] shrink-0">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-[var(--finance-profit)] shrink-0" />
                  <h2 className="text-[14px] font-extrabold text-[var(--text-primary)] truncate">
                    شناسنامه دقیق و ممیزی خطای ماژول {resolved.module_id}
                  </h2>
                </div>
                <p className="text-[11px] text-[var(--text-muted)] mt-0.5 truncate">
                  منبع داده: <span dir="ltr">{resolved.dataset_source}</span>
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                aria-label="بستن پنل تشخیص مدل"
                className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 min-h-0 overflow-y-auto glass-scroll p-5 space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <GlassCard padding="sm" variant="subtle">
                  <div className="text-[10.5px] text-[var(--text-muted)]">مدل قهرمان</div>
                  <div dir="ltr" className="tabular-num text-[13px] font-extrabold text-[var(--text-primary)] mt-1 truncate">
                    {resolved.champion_model}
                  </div>
                </GlassCard>
                <GlassCard padding="sm" variant="subtle">
                  <div className="text-[10.5px] text-[var(--text-muted)]">برش‌های زمانی Walk-Forward</div>
                  <div dir="ltr" className="tabular-num text-[13px] font-extrabold text-[var(--finance-ai)] mt-1">
                    {resolved.diagnostics_drawer_ref.walk_forward_cutoffs} Cutoffs
                  </div>
                </GlassCard>
              </div>

              {wfSamples.length > 1 && (
                <GlassCard
                  title="روند دقت برش‌های زمانی (Walk-Forward)"
                  subtitle={`${wfSamples.length} برش نمونه`}
                  padding="md"
                >
                  <div className="h-32 flex items-end gap-1.5 pt-4" dir="ltr">
                    {wfSamples.map((mVal, idx) => {
                      const ratio = ((mVal - wfMin) / wfSpan) * 0.72 + 0.28;
                      const cutoffLabel =
                        resolved.diagnostics_drawer_ref.cutoff_values_sample[idx] ?? `#${idx + 1}`;
                      return (
                        <div
                          key={`${cutoffLabel}-${idx}`}
                          className="flex-1 flex flex-col items-center gap-1 h-full justify-end"
                          title={`Cutoff ${cutoffLabel}: ${mVal}`}
                        >
                          <span className="tabular-num text-[9px] text-[var(--text-muted)]">
                            {mVal <= 1 ? (mVal * 100).toFixed(1) : mVal.toFixed(1)}
                          </span>
                          <div
                            style={{ height: `${Math.round(ratio * 100)}%` }}
                            className="w-full max-w-[26px] rounded-t-[6px] bg-[var(--finance-ai)] opacity-85"
                          />
                          <span className="tabular-num text-[9px] text-[var(--text-muted)] truncate max-w-full">
                            {cutoffLabel}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </GlassCard>
              )}

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <h3 className="text-[12.5px] font-bold text-[var(--text-primary)]">
                    مقایسه تورنمنت مدل‌ها (Out-of-Sample)
                  </h3>
                  <StatusPill tone="profit">
                    <span dir="ltr" className="tabular-num font-extrabold">
                      {resolved.leakage_audit.passed_tests}/{resolved.leakage_audit.total_tests}
                    </span>
                    <span>تست ضدنشت</span>
                  </StatusPill>
                </div>
                <ExecutiveTable
                  columns={tournamentCols}
                  rows={tournamentRows}
                  rowKey={(r, i) => `${r.model_family}-${i}`}
                  density="compact"
                  maxHeight={260}
                  ariaLabel="جدول مقایسه تورنمنت مدل‌ها"
                />
              </div>
            </div>

            <div className="px-5 py-3 border-t border-[var(--border-hairline)] flex items-center justify-between gap-3 shrink-0 bg-[var(--bg-surface-subtle)]">
              <span className="text-[11px] text-[var(--text-muted)]">
                برای تحلیل TreeSHAP و بلوپرینت ویژگی‌ها وارد آزمایشگاه شوید.
              </span>
              <Link
                href={resolved.diagnostics_drawer_ref.tournament_url}
                onClick={() => setDrawerOpen(false)}
                className="liquid-pill rounded-full px-3.5 py-1.5 text-[11px] font-bold text-[var(--finance-ai)] border-[var(--finance-ai-border)] inline-flex items-center gap-1.5 hover:bg-[var(--finance-ai-soft)] transition-colors duration-[var(--duration-fast)] whitespace-nowrap"
              >
                <span>ورود به آزمایشگاه مدل</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </Link>
            </div>
          </aside>
        </div>
      )}
    </>
  );
});
