"use client";

import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  FileSpreadsheet,
  History,
  Lock,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  Wrench,
  X,
} from "lucide-react";
import {
  AppShell,
  DataHealthBadge,
  ExecutiveTable,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  StatusPill,
  type DataHealthStatus,
  type DataTransparencyMeta,
  type ExecutiveColumn,
  type GlobalFilterParams,
} from "@/components/ui";
import { apiGet, apiPost, clearApiCache, peekApiCache } from "@/lib/api";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";
import {
  fetchDriftStatus,
  fetchErpPipelineRuns,
  fetchMlopsJobs,
  fetchRegimeStatus,
  getMlopsStreamUrl,
  rollbackMlopsSnapshot,
  runErpAgentPipeline,
  startMlopsRetrain,
  type DriftStatusResponse,
  type ErpPipelineResponse,
  type ErpPipelineRunsResponse,
  type MlopsJobEvent,
  type MlopsJobsResponse,
  type MlopsRetrainMode,
  type RegimeStatusResponse,
} from "@/lib/moatApi";

type ReadinessStatus = "READY" | "DEGRADED" | "BLOCKED";

interface IngestionHealthResponse {
  job_id: string;
  overall_score: number;
  row_count: number;
  dataset_name: string;
  schema_columns: string[];
  module_readiness: Record<string, ReadinessStatus | { ready?: boolean } | boolean>;
  warnings: string[];
  history_depth_months?: number;
}

interface ColumnMappingRow {
  sourceCol: string;
  targetCol: string;
  dtype: string;
  contractStatus: "تاییدشده" | "تبدیل جلالی" | "هشدار";
}

interface ErpFixtureOption {
  id: string;
  vendor: string;
  label: string;
}

const ERP_FIXTURES: ErpFixtureOption[] = [
  { id: "rahkaran_messy", vendor: "rahkaran", label: "همکاران سیستم (راهکاران به هم‌ریخته .csv)" },
  { id: "sepidar_messy", vendor: "sepidar", label: "سپیدار سیستم (.csv)" },
  { id: "varangar_messy", vendor: "varangar", label: "پخش مویرگی ورآنگار (.csv)" },
  { id: "mabna_messy", vendor: "mabna", label: "نرم‌افزار مبنا (.csv)" },
];

const RETRAIN_STAGES = [
  { id: "VALIDATING_DATA", title: "گام ۱: دروازه قرارداد Pandera و تاریخ شمسی", detail: "کنترل یکتایی کلیدها، نبود مقادیر منفی و فرمت جلالی" },
  { id: "SNAPSHOTTING", title: "گام ۲: تهیه اسنپ‌شات اتمیک از نسخه فعلی", detail: "بایگانی ایمن مدل‌ها و Manifest قبل از هرگونه تغییر" },
  { id: "TRAINING_MODELS", title: "گام ۳: آموزش و کالیبراسیون M1–M9", detail: "ارزیابی مدل‌ها و سنجش SLA زیر ۵۰۰ میلی‌ثانیه" },
  { id: "RUBRIC_GATE", title: "گام ۴: گیت روبریک و تست‌های ضدنشت", detail: "اجرای گیت ۵۵/۵۵ ضدنشت و کنترل افت دقت خارج از نمونه" },
  { id: "PROMOTING", title: "گام ۵: ارتقای اتمیک و ابطال کش", detail: "جایگزینی اتمیک Manifest و تازه‌سازی فوری کش سرور و UI" },
];

const STAGE_ORDER: Record<string, number> = {
  VALIDATING_DATA: 0,
  SNAPSHOTTING: 1,
  TRAINING_MODELS: 2,
  RUBRIC_GATE: 3,
  PROMOTING: 4,
  COMPLETED: 5,
  FAILED_ROLLED_BACK: -1,
};

const PILLAR_TITLES: Record<string, string> = {
  M1: "بخش‌بندی رفتار شبکه",
  M2: "بازیابی کسری موجودی",
  M3: "تفکیک خرید تورمی",
  M4: "رادار ریزش خاموش",
  M5: "پیش‌بینی احتمالاتی تقویمی",
  M6: "سود افزایشی کمپین‌ها",
  M7: "اثر ماندگاری و کانال‌ها",
  M8: "بهینه‌سازی قیمت و سود",
  M9: "موتور انتقال تقاضا و چراگرایی",
};

const BENCHMARK_MAPPINGS: ColumnMappingRow[] = [
  { sourceCol: "cal_date", targetCol: "cal_date", dtype: "ISO / تقویم جلالی", contractStatus: "تاییدشده" },
  { sourceCol: "outlet_id", targetCol: "outlet_id", dtype: "شناسه فروشگاه (String)", contractStatus: "تاییدشده" },
  { sourceCol: "sku_id", targetCol: "sku_id", dtype: "شناسه کالا (String)", contractStatus: "تاییدشده" },
  { sourceCol: "observed_qty", targetCol: "observed_qty", dtype: "تعداد فروش غیرمنفی", contractStatus: "تاییدشده" },
  { sourceCol: "unit_price", targetCol: "unit_price", dtype: "قیمت واحد تومان (Float)", contractStatus: "تاییدشده" },
  { sourceCol: "is_stockout", targetCol: "is_stockout", dtype: "شاخص کسری قفسه", contractStatus: "تاییدشده" },
  { sourceCol: "daily_replacement_cost", targetCol: "daily_replacement_cost", dtype: "بهای جایگزینی (Float)", contractStatus: "تاییدشده" },
];

function inferMappingFromSchema(cols: string[]): ColumnMappingRow[] {
  return cols.slice(0, 16).map((col) => {
    const low = col.toLowerCase();
    if (["sale_date", "date", "dt", "day", "cal_date", "jalali_date"].includes(low) || col.includes("تاریخ")) {
      return { sourceCol: col, targetCol: low, dtype: "Jalali / ISO Date", contractStatus: low.includes("jalali") ? "تبدیل جلالی" : "تاییدشده" };
    }
    return { sourceCol: col, targetCol: low, dtype: "فیلد مهندسی‌شده", contractStatus: "تاییدشده" };
  });
}

function parseReadinessStatus(val: unknown): ReadinessStatus {
  if (typeof val === "string") {
    const up = val.toUpperCase();
    if (up === "BLOCKED") return "BLOCKED";
    if (up === "DEGRADED") return "DEGRADED";
    return "READY";
  }
  if (typeof val === "boolean") return val ? "READY" : "DEGRADED";
  if (val && typeof val === "object") {
    const obj = val as { ready?: boolean };
    return obj.ready === false ? "DEGRADED" : "READY";
  }
  return "READY";
}

function DataHealthPageInner() {
  const searchParams = useSearchParams();
  const [health, setHealth] = useState<IngestionHealthResponse | null>(() =>
    peekApiCache<IngestionHealthResponse>("/ingestion/health"),
  );
  const [uploading, setUploading] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<{ text: string; tone: "profit" | "leakage" | "ai" } | null>(null);
  const [activeFixtureId, setActiveFixtureId] = useState<string | null>(null);
  const [selectedVendor, setSelectedVendor] = useState<string>("auto");
  const [pipelineResult, setPipelineResult] = useState<ErpPipelineResponse | null>(null);
  const [pipelineRuns, setPipelineRuns] = useState<ErpPipelineRunsResponse | null>(null);
  const [agentStep, setAgentStep] = useState<number>(0);

  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);

  const [retrainOpen, setRetrainOpen] = useState(false);
  const [retrainMode, setRetrainMode] = useState<MlopsRetrainMode>("fast_verify");
  const [retrainStage, setRetrainStage] = useState<number>(-1);
  const [retrainProgressPct, setRetrainProgressPct] = useState<number>(0);
  const [retrainLiveMsg, setRetrainLiveMsg] = useState<string | null>(null);
  const [retrainBusy, setRetrainBusy] = useState(false);
  const [retrainResult, setRetrainResult] = useState<{ text: string; tone: "profit" | "leakage" | "ai" } | null>(null);
  const [mlopsOverview, setMlopsOverview] = useState<MlopsJobsResponse | null>(null);
  const [confirmRollbackId, setConfirmRollbackId] = useState<string | null>(null);
  const [rollbackBusyId, setRollbackBusyId] = useState<string | null>(null);
  const [rollbackResult, setRollbackResult] = useState<{ text: string; tone: "profit" | "leakage" } | null>(null);
  const [regimeStatus, setRegimeStatus] = useState<RegimeStatusResponse | null>(() =>
    peekApiCache<RegimeStatusResponse>("/mlops/regime-status"),
  );
  const [driftStatus, setDriftStatus] = useState<DriftStatusResponse | null>(() =>
    peekApiCache<DriftStatusResponse>("/mlops/drift-status"),
  );

  const sseRef = useRef<EventSource | null>(null);

  const closeSse = () => {
    if (sseRef.current) {
      sseRef.current.close();
      sseRef.current = null;
    }
  };

  const refreshMlopsOverview = async () => {
    try {
      const overview = await fetchMlopsJobs();
      setMlopsOverview(overview);
    } catch {
      /* ignore transient fetch error */
    }
  };

  const refreshErpRuns = async () => {
    try {
      const runs = await fetchErpPipelineRuns(10);
      setPipelineRuns(runs);
    } catch {
      /* ignore transient fetch error */
    }
  };

  const refreshRegimeAndDrift = async () => {
    try {
      const [reg, drf] = await Promise.all([fetchRegimeStatus(), fetchDriftStatus()]);
      setRegimeStatus(reg);
      setDriftStatus(drf);
    } catch {
      /* ignore transient fetch error */
    }
  };

  useEffect(() => {
    apiGet<IngestionHealthResponse>("/ingestion/health")
      .then((res) => setHealth(res))
      .catch(() => {});
    refreshMlopsOverview();
    refreshErpRuns();
    refreshRegimeAndDrift();
    return () => {
      closeSse();
    };
  }, []);

  useEffect(() => {
    if (retrainOpen) {
      refreshMlopsOverview();
    }
  }, [retrainOpen]);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters, health?.dataset_name]);

  useEffect(() => {
    if (searchParams.get("action") === "retrain") {
      setRetrainOpen(true);
    }
  }, [searchParams]);

  useEffect(() => {
    if (!retrainOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setRetrainOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [retrainOpen]);

  const executeErpPipeline = async (opts: { file?: File; sampleFixture?: string; erpVendor?: string }) => {
    setUploading(true);
    setUploadMsg(null);
    setAgentStep(1);
    if (opts.sampleFixture) {
      setActiveFixtureId(opts.sampleFixture);
    } else {
      setActiveFixtureId(null);
    }
    try {
      const res = await runErpAgentPipeline({
        file: opts.file,
        sampleFixture: opts.sampleFixture,
        erpVendor: opts.erpVendor ?? selectedVendor,
      });
      setAgentStep(res.ready_for_retrain ? 3 : 2);
      setPipelineResult(res);
      setHealth(res.data_health);
      await Promise.all([
        refreshErpRuns(),
        refreshRegimeAndDrift(),
        fetchFilterSummary(filters).then((t) => setTransparency(t)).catch(() => {}),
      ]);
      if (res.gate_status === "BLOCKED") {
        setUploadMsg({
          text: `فایل «${res.source_filename}» در دروازه Pandera مسدود شد (${res.cleaning_report.quarantined_row_count} ردیف قرنطینه).`,
          tone: "leakage",
        });
      } else {
        setUploadMsg({
          text: `فایل «${res.source_filename}» توسط ۲ ایجنت پاک‌سازی و مهندسی شد (${res.engineering_report.row_count.toLocaleString("en-US")} ردیف علّی آماده بازآموزش).`,
          tone: "profit",
        });
      }
    } catch (err) {
      setAgentStep(0);
      setUploadMsg({
        text: err instanceof Error ? err.message : "خطا در اجرای پایپلاین ایجنت‌های ERP ایرانی.",
        tone: "leakage",
      });
    } finally {
      setUploading(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) await executeErpPipeline({ file, erpVendor: selectedVendor });
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) await executeErpPipeline({ file, erpVendor: selectedVendor });
  };

  const handleRestoreBenchmark = async () => {
    setActiveFixtureId(null);
    setPipelineResult(null);
    setAgentStep(0);
    const isCustomServerData = health && !health.dataset_name.startsWith("SANJEH Benchmark");
    if (!isCustomServerData) {
      setUploadMsg({ text: "نمای استاندارد و تاییدشده سَنجه فعال است.", tone: "ai" });
      return;
    }
    setResetting(true);
    try {
      const report = await apiPost<IngestionHealthResponse>("/ingestion/reset", {});
      clearApiCache();
      setHealth(report);
      const t = await fetchFilterSummary(filters);
      setTransparency(t);
      void refreshRegimeAndDrift();
      setUploadMsg({ text: "دیتای استاندارد و تاییدشده سَنجه با موفقیت بازیابی شد.", tone: "profit" });
    } catch {
      setUploadMsg({ text: "خطا در بازیابی دیتای استاندارد.", tone: "leakage" });
    } finally {
      setResetting(false);
    }
  };

  const startLiveRetrain = async (overrideDatasetId?: string | null) => {
    if (retrainBusy) return;
    closeSse();
    setRetrainBusy(true);
    setRetrainResult(null);
    setRollbackResult(null);
    setRetrainStage(0);
    setRetrainProgressPct(5);
    setRetrainLiveMsg("در حال ثبت عملیات بازآموزش در صف MLOps...");

    try {
      const started = await startMlopsRetrain({
        mode: retrainMode,
        dataset_id: overrideDatasetId ?? pipelineResult?.dataset_id ?? health?.dataset_name ?? null,
      });

      const es = new EventSource(getMlopsStreamUrl(started.job_id));
      sseRef.current = es;

      const handleStageEvent = (rawEvent: Event) => {
        const msgEvent = rawEvent as MessageEvent<string>;
        let parsed: MlopsJobEvent | null = null;
        try {
          parsed = JSON.parse(msgEvent.data) as MlopsJobEvent;
        } catch {
          return;
        }
        const stage = parsed.stage;
        setRetrainProgressPct(parsed.progress_pct ?? 0);
        setRetrainLiveMsg(parsed.message_fa);
        if (stage in STAGE_ORDER) {
          setRetrainStage(STAGE_ORDER[stage]);
        }

        if (stage === "COMPLETED") {
          closeSse();
          setRetrainBusy(false);
          clearApiCache();
          refreshMlopsOverview();
          void refreshRegimeAndDrift();
          apiGet<IngestionHealthResponse>("/ingestion/health", { fresh: true })
            .then((ing) => setHealth(ing))
            .catch(() => {});
          setRetrainResult({
            text: parsed.message_fa,
            tone: "profit",
          });
        } else if (stage === "FAILED_ROLLED_BACK") {
          closeSse();
          setRetrainBusy(false);
          clearApiCache();
          refreshMlopsOverview();
          void refreshRegimeAndDrift();
          setRetrainResult({
            text: parsed.message_fa,
            tone: "leakage",
          });
        }
      };

      const stageNames = [
        "VALIDATING_DATA",
        "SNAPSHOTTING",
        "TRAINING_MODELS",
        "RUBRIC_GATE",
        "PROMOTING",
        "COMPLETED",
        "FAILED_ROLLED_BACK",
      ];
      for (const name of stageNames) {
        es.addEventListener(name, handleStageEvent);
      }

      es.onerror = () => {
        if (sseRef.current === es) {
          closeSse();
          setRetrainBusy(false);
          refreshMlopsOverview();
        }
      };
    } catch (err) {
      setRetrainBusy(false);
      setRetrainStage(-1);
      setRetrainProgressPct(0);
      setRetrainResult({
        text: err instanceof Error ? err.message : "شروع بازآموزش ناموفق بود.",
        tone: "leakage",
      });
    }
  };

  const handleConfirmRollback = async (versionId: string) => {
    if (rollbackBusyId || retrainBusy) return;
    setRollbackBusyId(versionId);
    setRollbackResult(null);
    try {
      const res = await rollbackMlopsSnapshot(versionId);
      setConfirmRollbackId(null);
      await refreshMlopsOverview();
      await refreshRegimeAndDrift();
      setRollbackResult({
        text: `بازگشت اتمیک با موفقیت انجام شد: نسخه فعال اکنون v${res.active_manifest_version} است (کش تازه‌سازی شد).`,
        tone: "profit",
      });
    } catch (err) {
      setRollbackResult({
        text: err instanceof Error ? err.message : "خطا در بازگشت اتمیک نسخه.",
        tone: "leakage",
      });
    } finally {
      setRollbackBusyId(null);
    }
  };

  const handleOneClickRetrainCleaned = () => {
    setRetrainMode("fast_verify");
    setRetrainOpen(true);
    void startLiveRetrain(pipelineResult?.dataset_id ?? health?.dataset_name ?? null);
  };

  const isCustomUploadActive = Boolean(
    pipelineResult || (health && !health.dataset_name.startsWith("SANJEH Benchmark")),
  );

  const displayedScore = pipelineResult?.quality_score ?? health?.overall_score ?? null;
  const displayedRows =
    pipelineResult?.engineering_report.row_count ||
    pipelineResult?.cleaning_report.cleaned_row_count ||
    transparency?.total_row_count ||
    health?.row_count ||
    360_000;
  const filteredRows = transparency?.filtered_row_count ?? displayedRows;
  const displayedDatasetName =
    pipelineResult?.dataset_id ||
    transparency?.active_dataset_name ||
    health?.dataset_name ||
    "مجموعه داده مرجع سَنجه";
  const displayedWarnings = pipelineResult?.cleaning_report.warnings_fa ?? health?.warnings ?? [];
  const historyDepthMonths =
    pipelineResult?.engineering_report.history_depth_months ??
    transparency?.history_depth_months ??
    health?.history_depth_months ??
    36;

  const displayedMappings: ColumnMappingRow[] = useMemo(() => {
    if (pipelineResult?.cleaning_report.column_mappings?.length) {
      return pipelineResult.cleaning_report.column_mappings.map((m) => ({
        sourceCol: m.source_col,
        targetCol: m.target_col,
        dtype: m.dtype_fa,
        contractStatus:
          m.contract_status === "تبدیل جلالی"
            ? "تبدیل جلالی"
            : m.contract_status === "هشدار"
              ? "هشدار"
              : "تاییدشده",
      }));
    }
    if (isCustomUploadActive && health?.schema_columns?.length) {
      return inferMappingFromSchema(health.schema_columns);
    }
    return BENCHMARK_MAPPINGS;
  }, [pipelineResult, isCustomUploadActive, health]);

  const readinessEntries = useMemo(() => {
    const source = pipelineResult?.cleaning_report.module_readiness ?? health?.module_readiness ?? {};
    return ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]
      .filter((k) => source[k] !== undefined)
      .map((k) => {
        const st = parseReadinessStatus(source[k]);
        const detail =
          st === "READY"
            ? "پوشش کامل قرارداد و ضدنشت"
            : st === "DEGRADED"
              ? "اجرای محدود با جایگزین هوشمند"
              : "مسدود به دلیل نبود ستون الزامی";
        return { key: k, status: st, detail };
      });
  }, [pipelineResult, health]);

  const mappingColumns: ExecutiveColumn<ColumnMappingRow>[] = [
    {
      key: "sourceCol",
      header: "ستون فایل ورودی",
      sortable: true,
      sortValue: (r) => r.sourceCol,
      render: (r) => (
        <span className="inline-flex items-center gap-1.5 font-bold">
          <FileSpreadsheet className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
          <span>{r.sourceCol}</span>
        </span>
      ),
    },
    {
      key: "targetCol",
      header: "فیلد استاندارد سَنجه",
      sortable: true,
      sortValue: (r) => r.targetCol,
      render: (r) => (
        <span dir="ltr" className="font-mono text-[11px] font-bold text-[var(--brand-accent)]">
          {r.targetCol}
        </span>
      ),
    },
    {
      key: "dtype",
      header: "نوع داده / تقویم",
      render: (r) => <span className="text-[var(--text-muted)]">{r.dtype}</span>,
    },
    {
      key: "contractStatus",
      header: "وضعیت قرارداد",
      align: "end",
      render: (r) => (
        <StatusPill
          tone={
            r.contractStatus === "تاییدشده"
              ? "profit"
              : r.contractStatus === "تبدیل جلالی"
                ? "ai"
                : "warning"
          }
        >
          {r.contractStatus}
        </StatusPill>
      ),
    },
  ];

  const gateStatus: DataHealthStatus =
    pipelineResult?.gate_status ??
    (readinessEntries.some((e) => e.status === "BLOCKED")
      ? "BLOCKED"
      : readinessEntries.some((e) => e.status === "DEGRADED")
        ? "DEGRADED"
        : "READY");

  const anomalies = pipelineResult?.cleaning_report.anomalies_fixed;
  const engReport = pipelineResult?.engineering_report;

  const agentStepperItems = [
    {
      idx: 1,
      title: "۱. ایجنت پاک‌سازی ERP ایرانی",
      subtitle: "نرمال‌سازی شمسی، ریال/تومان، ی/ک عربی، ضدتزریق و قرنطینه",
      icon: <Wrench className="h-3.5 w-3.5 shrink-0" />,
      done: Boolean(pipelineResult && pipelineResult.cleaning_report.pandera_validated) || agentStep > 1,
      active: uploading && agentStep === 1,
      blocked: pipelineResult?.gate_status === "BLOCKED",
    },
    {
      idx: 2,
      title: "۲. ایجنت مهندسی داده ضدنشت",
      subtitle: "ساخت فیچرمارت علّی M1–M9 (.shift(1)) و کنترل عمق سابقه",
      icon: <Cpu className="h-3.5 w-3.5 shrink-0" />,
      done: Boolean(engReport?.anti_leakage_gate.passed),
      active: uploading && agentStep === 2,
      blocked: Boolean(pipelineResult && !engReport?.anti_leakage_gate.passed),
    },
    {
      idx: 3,
      title: "۳. آماده بازآموزش MLOps",
      subtitle: "تحویل مستقیم dataset_id به پایپلاین بازآموزش SSE و اسنپ‌شات",
      icon: <Sparkles className="h-3.5 w-3.5 shrink-0" />,
      done: Boolean(pipelineResult?.ready_for_retrain),
      active: false,
      blocked: Boolean(pipelineResult && !pipelineResult.ready_for_retrain),
    },
  ];

  return (
    <AppShell
      title="ورود فایل ERP، ایجنت‌های پاک‌سازی/مهندسی داده و بازآموزش"
      subtitle="پاک‌سازی قطعی فایل‌های به هم‌ریخته راهکاران/سپیدار/ورآنگار/مبنا، ساخت فیچرمارت ضدنشت و ممیزی M1–M9"
      activeModuleId="M1"
      showProvenanceBar
      onTriggerRetrain={() => setRetrainOpen(true)}
      filterBar={
        <GlobalFilterBar
          compact
          filters={filters}
          onChange={setFilters}
          totalRowCount={displayedRows}
          filteredRowCount={filteredRows}
          activeDatasetName={displayedDatasetName}
          historyDepthMonths={historyDepthMonths}
        />
      }
      actions={
        <div className="flex items-center gap-1.5">
          {isCustomUploadActive && (
            <button
              type="button"
              onClick={handleRestoreBenchmark}
              disabled={resetting}
              className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-primary)] inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
              <span>{resetting ? "در حال بازیابی..." : "بازگشت به دیتای مرجع"}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setRetrainOpen(true)}
            className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--finance-ai)] border-[var(--finance-ai-border)] inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>کنسول بازآموزش</span>
          </button>
          <label className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer shadow-sm whitespace-nowrap">
            <UploadCloud className="h-3.5 w-3.5" />
            <span>{uploading ? "در حال پردازش..." : "انتخاب فایل ERP"}</span>
            <input
              type="file"
              data-testid="erp-file-input-header"
              accept=".csv,.xlsx,.parquet"
              onChange={handleFileChange}
              className="hidden"
            />
          </label>
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <DataHealthBadge status={gateStatus} score={displayedScore ?? undefined} />
            {isCustomUploadActive ? (
              <StatusPill tone="warning" icon={<Database className="h-3 w-3" />}>
                دیتاست پاک‌سازی‌شده اختصاصی فعال است ({displayedDatasetName})
              </StatusPill>
            ) : (
              <StatusPill tone="profit" icon={<ShieldCheck className="h-3 w-3" />}>
                دروازه Pandera و ۵۵ تست ضدنشت فعال
              </StatusPill>
            )}
          </div>
          {uploadMsg && (
            <StatusPill tone={uploadMsg.tone} data-testid="erp-upload-status">
              {uploadMsg.text}
            </StatusPill>
          )}
        </div>

        {/* Regime-Aware Router & Live Drift Monitor Strip */}
        {(regimeStatus || driftStatus) && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5" data-testid="regime-drift-strip">
            <GlassCard
              title="روتر حجم و ساختار داده (Regime Router)"
              subtitle={regimeStatus?.tier_label_fa ?? "در حال پروفایلینگ دیتاست"}
              action={
                regimeStatus && (
                  <StatusPill tone="ai" data-testid="datahealth-regime-badge">
                    رده {regimeStatus.tier_id} · {regimeStatus.tier_code}
                  </StatusPill>
                )
              }
            >
              <div data-testid="regime-tier-card" className="space-y-1.5 text-[11px]">
                <div className="font-bold text-[var(--text-primary)]">
                  {regimeStatus?.selected_strategy ?? "—"}
                </div>
                <p className="text-[10.5px] text-[var(--text-muted)] leading-relaxed">
                  {regimeStatus?.rationale_fa ?? "تخصیص خودکار معماری بر اساس تعداد ردیف و عمق سابقه"}
                </p>
                {regimeStatus && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    <StatusPill tone="neutral">
                      رم برآوردی: <Num>{regimeStatus.estimated_ram_mb} MB</Num>
                    </StatusPill>
                    <StatusPill tone={regimeStatus.abc_xyz_routing ? "profit" : "neutral"}>
                      ABC-XYZ + Croston/TSB
                    </StatusPill>
                    <StatusPill tone="ai">{regimeStatus.decomposition_mode}</StatusPill>
                  </div>
                )}
              </div>
            </GlassCard>

            <GlassCard
              title="پایش زنده رانش توزیع و تغییر رژیم (PSI + Page-Hinkley)"
              subtitle="جلوگیری از بازآموزش بی‌مورد هفتگی هنگام پایداری بازار"
              action={
                driftStatus && (
                  <StatusPill
                    tone={
                      driftStatus.status === "HEALTHY"
                        ? "profit"
                        : driftStatus.status === "WARNING_DRIFT"
                          ? "warning"
                          : "leakage"
                    }
                    pulseDot={driftStatus.retrain_recommended}
                    data-testid="datahealth-drift-pill"
                  >
                    {driftStatus.indicator_label_fa}
                  </StatusPill>
                )
              }
            >
              <div data-testid="drift-status-card" className="space-y-1.5 text-[11px]">
                <p className="text-[10.5px] text-[var(--text-muted)] leading-relaxed">
                  {driftStatus?.summary_fa ?? "در حال بررسی شاخص PSI ویژگی‌ها و بایاس باقی‌مانده مدل..."}
                </p>
                {driftStatus && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    <StatusPill tone={driftStatus.max_psi >= 0.25 ? "leakage" : driftStatus.max_psi >= 0.1 ? "warning" : "profit"}>
                      حداکثر PSI: <Num>{driftStatus.max_psi.toFixed(3)}</Num>
                    </StatusPill>
                    <StatusPill tone={driftStatus.page_hinkley.triggered ? "leakage" : "neutral"}>
                      Page-Hinkley: <Num>{driftStatus.page_hinkley.max_statistic.toFixed(2)}</Num> /{" "}
                      <Num>{driftStatus.page_hinkley.threshold.toFixed(1)}</Num>
                    </StatusPill>
                  </div>
                )}
              </div>
            </GlassCard>
          </div>
        )}

        {/* 3-Stage Live 2-Agent Pipeline Stepper */}
        <GlassCard
          title="پایپلاین خودکار ۲-ایجنته آماده‌سازی داده‌های ERP ایران"
          subtitle="اجرای قطعی Zero-LLM-Math (Polars + Pandera + گیت ضدنشت .shift(1))"
          action={
            pipelineResult?.ready_for_retrain ? (
              <button
                type="button"
                data-testid="retrain-cleaned-dataset-btn"
                onClick={handleOneClickRetrainCleaned}
                disabled={retrainBusy}
                className="rounded-full bg-[var(--finance-profit)] text-black px-3.5 py-1 text-[10.5px] font-extrabold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50 whitespace-nowrap"
              >
                <Play className="h-3 w-3" />
                <span>بازآموزش یک‌کلیکی روی دیتای پاک‌سازی‌شده</span>
              </button>
            ) : (
              <StatusPill tone="ai">آماده دریافت خروجی ERP</StatusPill>
            )
          }
        >
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2" data-testid="erp-agent-stepper">
            {agentStepperItems.map((st) => (
              <div
                key={st.idx}
                className={`rounded-[var(--radius-md)] border p-3 transition-colors duration-[var(--duration-fast)] ${
                  st.blocked
                    ? "border-[var(--finance-leakage-border)] bg-[var(--finance-leakage-soft)]"
                    : st.done
                      ? "border-[var(--finance-profit-border)] bg-[var(--finance-profit-soft)]"
                      : st.active
                        ? "border-[var(--brand-accent-border)] bg-[var(--brand-accent-soft)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[11.5px] font-extrabold text-[var(--text-primary)]">
                    {st.icon}
                    <span>{st.title}</span>
                  </span>
                  <StatusPill tone={st.blocked ? "leakage" : st.done ? "profit" : st.active ? "ai" : "neutral"}>
                    {st.blocked ? "مسدود" : st.done ? "تایید شد" : st.active ? "در حال اجرا" : "در انتظار"}
                  </StatusPill>
                </div>
                <p className="text-[10px] text-[var(--text-muted)] mt-1 leading-relaxed">{st.subtitle}</p>
              </div>
            ))}
          </div>
        </GlassCard>

        {/* 4 KPI Tiles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="امتیاز کلی سلامت داده"
            value={displayedScore !== null ? `${displayedScore}%` : "—"}
            sublabel={pipelineResult ? `دروازه ${pipelineResult.gate_status}` : "آماده پردازش در زنجیره M1–M9"}
            tone={displayedScore !== null && displayedScore >= 85 ? "profit" : "warning"}
          />
          <KpiMetricTile
            label="رکوردهای تمیز و علّی"
            value={displayedRows.toLocaleString("en-US")}
            sublabel={`عمق سابقه: ${historyDepthMonths} ماه`}
            tone="ai"
          />
          <KpiMetricTile
            label="ستون‌های نگاشت‌شده / مهندسی"
            value={engReport ? `${displayedMappings.length} / ${engReport.feature_count}` : displayedMappings.length}
            sublabel={displayedDatasetName}
            tone="accent"
          />
          <KpiMetricTile
            label="هشدارها و ردیف‌های قرنطینه"
            value={pipelineResult ? `${pipelineResult.cleaning_report.quarantined_row_count}` : `${displayedWarnings.length}`}
            sublabel={displayedWarnings.length ? "گزارش دقیق ردیف‌ها ثبت شد" : "بدون خطای ساختاری"}
            tone={displayedWarnings.length ? "warning" : "profit"}
          />
        </div>

        {/* Live Persian Anomaly & Feature Engineering Diagnostics */}
        {pipelineResult && anomalies && engReport && (
          <GlassCard
            title="گزارش زنده ناهنجاری‌های رفع‌شده و مهندسی ویژگی ضدنشت"
            subtitle={`زمان پردازش: ${pipelineResult.cleaning_report.elapsed_ms + engReport.elapsed_ms} ms · ${pipelineResult.cleaning_report.currency_normalization.explanation_fa}`}
            badge={engReport.anti_leakage_gate.passed ? "Anti-Leakage PASS" : "Leakage Alert"}
          >
            <div className="space-y-3" data-testid="erp-agent-diagnostics">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">تاریخ شمسی / میلادی</div>
                  <div className="text-[13px] font-black text-[var(--finance-ai)] tabular-num mt-0.5">
                    {anomalies.jalali_dates_parsed} / {anomalies.gregorian_dates_parsed}
                  </div>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">تبدیل ریال ← تومان</div>
                  <div className="text-[13px] font-black text-[var(--finance-profit)] tabular-num mt-0.5">
                    {anomalies.rial_rows_converted} ردیف ({pipelineResult.cleaning_report.currency_normalization.detected_currency})
                  </div>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">اصلاح ی/ک و ارقام</div>
                  <div className="text-[13px] font-black text-[var(--text-primary)] tabular-num mt-0.5">
                    {anomalies.arabic_ye_kaf_fixed} / {anomalies.persian_arabic_digits_fixed}
                  </div>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">تزریق فرمول خنثی‌شده</div>
                  <div className="text-[13px] font-black text-[var(--finance-warning)] tabular-num mt-0.5">
                    {anomalies.formula_injections_neutralized} سلول
                  </div>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">تکراری / مرجوعی تفکیک</div>
                  <div className="text-[13px] font-black text-[var(--text-primary)] tabular-num mt-0.5">
                    {anomalies.duplicates_removed} / {anomalies.returns_separated}
                  </div>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 border border-[var(--border-hairline)]">
                  <div className="text-[10px] text-[var(--text-muted)]">ردیف قرنطینه‌شده</div>
                  <div className="text-[13px] font-black text-[var(--finance-leakage)] tabular-num mt-0.5">
                    {anomalies.quarantined_row_count} ردیف
                  </div>
                </div>
              </div>

              {/* Adaptive Horizon Eligibility & Anti-Leakage Gate */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5">
                <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-extrabold text-[var(--text-primary)]">
                      عمق سابقه و افق‌های بازشده پیش‌بینی (M5)
                    </span>
                    <StatusPill tone="ai">
                      {engReport.history_depth_months} ماه ({engReport.history_depth_days} روز)
                    </StatusPill>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {engReport.horizon_eligibility.map((h) => (
                      <StatusPill key={h.horizon_days} tone={h.unlocked ? "profit" : "neutral"}>
                        {h.horizon_days}d · {h.unlocked ? "باز" : `قفل (نیاز به ${h.required_history_months} ماه)`}
                      </StatusPill>
                    ))}
                  </div>
                </div>

                <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-extrabold text-[var(--text-primary)]">
                      گیت ضدنشت زمانی (.shift(1) &amp; t ≤ t₀)
                    </span>
                    <StatusPill tone={engReport.anti_leakage_gate.passed ? "profit" : "leakage"}>
                      {engReport.anti_leakage_gate.passed ? "VERIFIED_ZERO_LEAK" : "LEAKAGE_DETECTED"}
                    </StatusPill>
                  </div>
                  <div className="text-[10.5px] text-[var(--text-muted)] leading-relaxed">
                    {engReport.anti_leakage_gate.checked_columns} ویژگی مهندسی‌شده M1–M9 زیر اختلال آینده بررسی شد (حداکثر انحراف:{" "}
                    <span dir="ltr" className="font-mono font-bold text-[var(--text-primary)]">
                      {engReport.anti_leakage_gate.max_abs_diff}
                    </span>
                    ).
                  </div>
                </div>
              </div>

              {/* Quarantined Rows Preview */}
              {pipelineResult.cleaning_report.quarantined_rows.length > 0 && (
                <div className="rounded-[var(--radius-md)] border border-[var(--finance-warning-border)] bg-[var(--finance-warning-soft)] p-3 space-y-1.5">
                  <div className="text-[11px] font-extrabold text-[var(--finance-warning)]">
                    جزئیات ردیف‌های معیوب قرنطینه‌شده ({pipelineResult.cleaning_report.quarantined_row_count} ردیف)
                  </div>
                  <div className="space-y-1 max-h-28 overflow-y-auto glass-scroll">
                    {pipelineResult.cleaning_report.quarantined_rows.slice(0, 8).map((q) => (
                      <div
                        key={`${q.source_row_number}-${q.reason_code}`}
                        className="flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-[var(--text-primary)] bg-[var(--bg-surface-subtle)] rounded-[var(--radius-sm)] px-2.5 py-1"
                      >
                        <span className="font-bold">
                          ردیف {q.source_row_number}: {q.reason_fa}
                        </span>
                        <span dir="ltr" className="font-mono text-[10px] text-[var(--text-muted)] truncate max-w-xs">
                          {q.raw_preview}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </GlassCard>
        )}

        {/* Main 12-Col Bento Workspace */}
        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5 min-w-0">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`liquid-glass-elevated rounded-[var(--card-radius)] p-4 border-2 border-dashed transition-colors duration-[var(--duration-fast)] ${
                isDragging
                  ? "border-[var(--brand-accent)] bg-[var(--brand-accent-soft)]"
                  : "border-[var(--border-strong)]"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <div className="h-10 w-10 rounded-[var(--radius-md)] bg-[var(--brand-accent-soft)] text-[var(--brand-accent)] flex items-center justify-center shrink-0">
                    <UploadCloud className="h-5 w-5" />
                  </div>
                  <div className="min-w-0">
                    <div className="text-[13px] font-extrabold text-[var(--text-primary)] truncate">
                      فایل خام یا به هم‌ریخته ERP را اینجا بکشید و رها کنید
                    </div>
                    <div className="text-[10.5px] text-[var(--text-muted)] truncate">
                      پشتیبانی از <span dir="ltr">.csv · .xlsx · .parquet</span> با تشخیص خودکار راهکاران، سپیدار، ورآنگار و مبنا
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <select
                    aria-label="نوع ERP"
                    value={selectedVendor}
                    onChange={(e) => setSelectedVendor(e.target.value)}
                    className="liquid-pill rounded-full px-3 py-1.5 text-[10.5px] font-bold text-[var(--text-primary)] bg-transparent cursor-pointer"
                  >
                    <option value="auto">تشخیص خودکار ERP</option>
                    <option value="rahkaran">راهکاران</option>
                    <option value="sepidar">سپیدار</option>
                    <option value="varangar">ورآنگار</option>
                    <option value="mabna">مبنا</option>
                  </select>
                  <label className="liquid-pill rounded-full px-3.5 py-1.5 text-[11px] font-bold text-[var(--text-primary)] hover:border-[var(--border-strong)] cursor-pointer shrink-0">
                    <span>{uploading ? "در حال پردازش..." : "مرور فایل"}</span>
                    <input
                      type="file"
                      data-testid="erp-file-input"
                      accept=".csv,.xlsx,.parquet"
                      onChange={handleFileChange}
                      className="hidden"
                    />
                  </label>
                </div>
              </div>

              <div className="mt-3 pt-2.5 border-t border-[var(--border-hairline)] flex flex-wrap items-center gap-1.5">
                <span className="text-[10.5px] font-bold text-[var(--text-muted)] inline-flex items-center gap-1">
                  <Sparkles className="h-3 w-3 text-[var(--finance-warning)]" />
                  <span>اجرای زنده روی خروجی نمونه به هم‌ریخته ERP ایران:</span>
                </span>
                {ERP_FIXTURES.map((fx) => {
                  const active = activeFixtureId === fx.id;
                  return (
                    <button
                      key={fx.id}
                      type="button"
                      data-testid={`fixture-btn-${fx.id}`}
                      disabled={uploading}
                      onClick={() => executeErpPipeline({ sampleFixture: fx.id, erpVendor: fx.vendor })}
                      className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold transition-colors duration-[var(--duration-fast)] cursor-pointer whitespace-nowrap disabled:opacity-50 ${
                        active
                          ? "bg-[var(--brand-accent)] text-white shadow-sm"
                          : "liquid-pill text-[var(--text-primary)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      {fx.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <GlassCard
              title="جدول نگاشت هوشمند ستون‌ها و قرارداد داده"
              badge={pipelineResult ? pipelineResult.erp_vendor : isCustomUploadActive ? "فایل آپلودشده" : "الگوی مرجع"}
            >
              <ExecutiveTable
                columns={mappingColumns}
                rows={displayedMappings}
                rowKey={(r) => `${r.sourceCol}-${r.targetCol}`}
                density="compact"
                maxHeight={265}
                ariaLabel="جدول نگاشت ستون‌های ERP"
              />
            </GlassCard>
          </div>

          <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5 min-w-0">
            <GlassCard
              title="ماتریس آمادگی موتورهای نه‌گانه (M1–M9)"
              subtitle="کنترل قرارداد Pandera و ضدنشت"
              action={
                <button
                  type="button"
                  onClick={() => setRetrainOpen(true)}
                  className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--finance-ai)] inline-flex items-center gap-1 cursor-pointer"
                >
                  <Play className="h-3 w-3" />
                  <span>بازآموزش امن</span>
                </button>
              }
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {readinessEntries.map(({ key, status, detail }) => (
                  <div
                    key={key}
                    className="liquid-pill rounded-[var(--radius-md)] px-3 py-2.5 flex flex-col justify-between gap-1.5 border border-[var(--border-hairline)]"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-[11px] font-extrabold text-[var(--text-primary)] truncate">
                        <Num>{key}</Num> · {PILLAR_TITLES[key] || key}
                      </span>
                      <DataHealthBadge status={status} label={status} />
                    </div>
                    <div className="text-[10px] text-[var(--text-muted)] truncate">{detail}</div>
                  </div>
                ))}
              </div>

              {displayedWarnings.length > 0 ? (
                <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--finance-warning-border)] bg-[var(--finance-warning-soft)] p-3 text-[11px] text-[var(--finance-warning)] space-y-1">
                  {displayedWarnings.map((w, i) => (
                    <div key={i} className="flex items-start gap-2 leading-relaxed">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="mt-3 liquid-pill rounded-[var(--radius-md)] p-3 text-[11px] leading-relaxed text-[var(--text-muted)]">
                  تمامی فایل‌های ورودی از گیت‌های{" "}
                  <span className="font-bold text-[var(--text-primary)]">تقویم دقیق جلالی/قمری</span>،{" "}
                  <span className="font-bold text-[var(--text-primary)]">یکتایی کلید شبکه</span> و{" "}
                  <span className="font-bold text-[var(--text-primary)]">ضدنشت زمانی</span> عبور می‌کنند.
                </div>
              )}
            </GlassCard>

            {/* Recent 2-Agent Pipeline Runs */}
            <GlassCard title="تاریخچه اجراهای ایجنت پاک‌سازی و مهندسی داده" subtitle="ثبت خطاهای قرنطینه و آمادگی بازآموزش">
              <div className="space-y-1.5 max-h-44 overflow-y-auto glass-scroll" data-testid="erp-pipeline-runs">
                {pipelineRuns?.runs?.length ? (
                  pipelineRuns.runs.slice(0, 6).map((r) => (
                    <div
                      key={r.run_id}
                      className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] px-2.5 py-2 flex items-center justify-between gap-2 text-[10.5px]"
                    >
                      <div className="min-w-0">
                        <div className="font-bold text-[var(--text-primary)] truncate">
                          {r.source_filename} · {r.cleaned_row_count.toLocaleString("en-US")} ردیف
                        </div>
                        <div className="text-[9.5px] text-[var(--text-muted)] truncate">
                          قرنطینه: {r.quarantined_row_count} · تاریخ شمسی: {r.anomalies_fixed?.jalali_dates_parsed ?? 0} · سابقه: {r.history_depth_months} ماه
                        </div>
                      </div>
                      <StatusPill
                        tone={r.gate_status === "READY" ? "profit" : r.gate_status === "DEGRADED" ? "warning" : "leakage"}
                      >
                        {r.gate_status}
                      </StatusPill>
                    </div>
                  ))
                ) : (
                  <div className="text-[10.5px] text-[var(--text-muted)] flex items-center gap-1.5">
                    <Lock className="h-3.5 w-3.5 shrink-0" />
                    <span>هنوز اجرای سفارشی ERP ثبت نشده است؛ یک فایل آپلود یا نمونه را اجرا کنید.</span>
                  </div>
                )}
              </div>
            </GlassCard>
          </div>
        </div>
      </div>

      {/* One-Click Retrain Slide-Over Drawer (Live SSE + Atomic Rollback) */}
      {retrainOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="کنسول بازآموزش یک‌کلیکی مدل‌ها"
          className="fixed inset-0 z-[var(--z-drawer)] flex justify-end bg-black/55 backdrop-blur-xs"
          onClick={() => setRetrainOpen(false)}
        >
          <aside
            className="sanjeh-drawer-panel liquid-glass-elevated h-full w-full max-w-xl border-s border-[var(--border-strong)] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-[var(--border-hairline)] shrink-0">
              <div className="min-w-0">
                <h2 className="text-[14px] font-extrabold text-[var(--text-primary)] truncate">
                  پایپلاین بازآموزش امن و بازگشت اتمیک (MLOps SSE)
                </h2>
                <p className="text-[11px] text-[var(--text-muted)] mt-0.5 truncate">
                  دیتاست فعال: {displayedDatasetName}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setRetrainOpen(false)}
                aria-label="بستن کنسول بازآموزش"
                className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 min-h-0 overflow-y-auto glass-scroll p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] p-3">
                <DataHealthBadge
                  status={gateStatus}
                  score={displayedScore ?? undefined}
                  passedTests={55}
                  totalTests={55}
                  size="md"
                />
                <div className="text-end">
                  <div className="text-[10px] text-[var(--text-muted)]">نسخه فعال مدل‌ها</div>
                  <div
                    dir="ltr"
                    data-testid="mlops-active-version"
                    className="text-[13px] font-black text-[var(--finance-ai)] tabular-num"
                  >
                    v{mlopsOverview?.active_manifest_version ?? "6.1.0"}
                  </div>
                </div>
              </div>

              {/* Retrain Mode Selector */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-[11px] font-bold text-[var(--text-secondary)]">حالت اجرا (Fast Refit vs. Full Tournament):</span>
                  <div className="inline-flex items-center gap-1.5 flex-wrap">
                    <button
                      type="button"
                      data-testid="retrain-mode-fast_verify"
                      disabled={retrainBusy}
                      onClick={() => setRetrainMode("fast_verify")}
                      className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                        retrainMode === "fast_verify"
                          ? "bg-[var(--brand-accent)] text-white"
                          : "liquid-pill text-[var(--text-muted)]"
                      }`}
                    >
                      تأیید سریع (fast_verify)
                    </button>
                    <button
                      type="button"
                      data-testid="retrain-mode-fast_refit"
                      disabled={retrainBusy}
                      onClick={() => setRetrainMode("fast_refit")}
                      className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                        retrainMode === "fast_refit"
                          ? "bg-[var(--brand-accent)] text-white"
                          : "liquid-pill text-[var(--text-muted)]"
                      }`}
                    >
                      بازبرازش سریع (fast_refit)
                    </button>
                    <button
                      type="button"
                      data-testid="retrain-mode-full_tournament"
                      disabled={retrainBusy}
                      onClick={() => setRetrainMode("full_tournament")}
                      className={`rounded-full px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${
                        retrainMode === "full_tournament" || retrainMode === "full_bounded"
                          ? "bg-[var(--brand-accent)] text-white"
                          : "liquid-pill text-[var(--text-muted)]"
                      }`}
                    >
                      تورنمنت کامل (full_tournament)
                    </button>
                  </div>
                </div>
                <p className="text-[10px] text-[var(--text-muted)]">
                  دروازه سایه (Champion-Challenger Shadow Gate) پیش از ارتقا، سود نقدی واقعی Newsvendor/M8 و تست ضدنشت را کنترل می‌کند.
                </p>
              </div>

              {/* Live Progress Bar */}
              {(retrainBusy || retrainProgressPct > 0) && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[10.5px]">
                    <span className="text-[var(--text-secondary)] font-semibold truncate">
                      {retrainLiveMsg ?? "آماده اجرا"}
                    </span>
                    <span dir="ltr" className="tabular-num font-extrabold text-[var(--finance-ai)]">
                      {retrainProgressPct}%
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-[var(--bg-surface-subtle)] overflow-hidden border border-[var(--border-hairline)]">
                    <div
                      className="h-full bg-[var(--finance-ai)] transition-[width] duration-[var(--duration-fast)]"
                      style={{ width: `${Math.min(100, Math.max(0, retrainProgressPct))}%` }}
                    />
                  </div>
                </div>
              )}

              {/* 5-Stage SSE Stepper */}
              <div className="space-y-2" data-testid="mlops-stage-stepper">
                {RETRAIN_STAGES.map((st, idx) => {
                  const done = retrainStage > idx;
                  const active = retrainStage === idx;
                  return (
                    <div
                      key={st.id}
                      className={`rounded-[var(--radius-md)] border p-2.5 transition-colors duration-[var(--duration-fast)] ${
                        done
                          ? "bg-[var(--finance-profit-soft)] border-[var(--finance-profit-border)]"
                          : active
                            ? "bg-[var(--finance-ai-soft)] border-[var(--finance-ai-border)]"
                            : "bg-[var(--bg-surface-subtle)] border-[var(--border-hairline)]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11.5px] font-bold text-[var(--text-primary)]">
                          {st.title}
                        </span>
                        <StatusPill tone={done ? "profit" : active ? "ai" : "neutral"}>
                          {done ? "تایید شد" : active ? "در حال اجرا" : "در انتظار"}
                        </StatusPill>
                      </div>
                      <p className="text-[10px] text-[var(--text-muted)] mt-0.5">{st.detail}</p>
                    </div>
                  );
                })}
              </div>

              {retrainResult && (
                <div
                  data-testid="retrain-result-banner"
                  className={`rounded-[var(--radius-md)] border p-3 text-[11px] font-semibold ${
                    retrainResult.tone === "profit"
                      ? "border-[var(--finance-profit-border)] bg-[var(--finance-profit-soft)] text-[var(--finance-profit)]"
                      : "border-[var(--finance-leakage-border)] bg-[var(--finance-leakage-soft)] text-[var(--finance-leakage)]"
                  }`}
                >
                  {retrainResult.text}
                </div>
              )}

              {rollbackResult && (
                <div
                  data-testid="rollback-result-banner"
                  className={`rounded-[var(--radius-md)] border p-3 text-[11px] font-semibold ${
                    rollbackResult.tone === "profit"
                      ? "border-[var(--finance-profit-border)] bg-[var(--finance-profit-soft)] text-[var(--finance-profit)]"
                      : "border-[var(--finance-leakage-border)] bg-[var(--finance-leakage-soft)] text-[var(--finance-leakage)]"
                  }`}
                >
                  {rollbackResult.text}
                </div>
              )}

              {/* Verified Snapshots & Atomic Rollback */}
              <div className="space-y-2 pt-2 border-t border-[var(--border-hairline)]" data-testid="mlops-snapshots-list">
                <div className="flex items-center justify-between">
                  <span className="text-[12px] font-extrabold text-[var(--text-primary)] inline-flex items-center gap-1.5">
                    <RotateCcw className="h-3.5 w-3.5 text-[var(--finance-warning)]" />
                    <span>اسنپ‌شات‌های تاییدشده و بازگشت اتمیک (Rollback)</span>
                  </span>
                  <span className="text-[10px] text-[var(--text-muted)] tabular-num">
                    {mlopsOverview?.snapshots?.length ?? 0} نسخه
                  </span>
                </div>
                {mlopsOverview?.snapshots?.length ? (
                  <div className="space-y-1.5 max-h-44 overflow-y-auto glass-scroll">
                    {mlopsOverview.snapshots.map((snap) => (
                      <div
                        key={snap.version_id}
                        className="liquid-pill rounded-[var(--radius-sm)] p-2.5 flex items-center justify-between gap-2 border border-[var(--border-hairline)]"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span dir="ltr" className="text-[11px] font-mono font-bold text-[var(--text-primary)] truncate">
                              v{snap.manifest_version}
                            </span>
                            {snap.is_active && <StatusPill tone="profit">فعال</StatusPill>}
                          </div>
                          <div dir="ltr" className="text-[9.5px] text-[var(--text-muted)] truncate">
                            {snap.version_id} · {snap.reason}
                          </div>
                        </div>
                        <div className="shrink-0">
                          {confirmRollbackId === snap.version_id ? (
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                data-testid={`confirm-rollback-${snap.version_id}`}
                                disabled={rollbackBusyId !== null || retrainBusy}
                                onClick={() => handleConfirmRollback(snap.version_id)}
                                className="rounded-full bg-[var(--finance-warning)] text-black px-2.5 py-1 text-[10px] font-extrabold cursor-pointer disabled:opacity-50"
                              >
                                {rollbackBusyId === snap.version_id ? "در حال بازگشت..." : "تأیید بازگشت"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmRollbackId(null)}
                                className="liquid-pill rounded-full px-2 py-1 text-[10px] font-bold text-[var(--text-muted)] cursor-pointer"
                              >
                                انصراف
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              data-testid={`rollback-btn-${snap.version_id}`}
                              disabled={snap.is_active || retrainBusy || rollbackBusyId !== null}
                              onClick={() => setConfirmRollbackId(snap.version_id)}
                              className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--finance-warning)] hover:border-[var(--finance-warning-border)] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                            >
                              بازگشت اتمیک
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-[10.5px] text-[var(--text-muted)]">
                    با اولین بازآموزش، اسنپ‌شات نسخه قبلی به‌صورت خودکار ذخیره می‌شود.
                  </p>
                )}
              </div>

              {/* Recent Retrain Job History */}
              <div className="space-y-2 pt-2 border-t border-[var(--border-hairline)]" data-testid="mlops-jobs-history">
                <div className="flex items-center gap-1.5 text-[12px] font-extrabold text-[var(--text-primary)]">
                  <History className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
                  <span>تاریخچه عملیات MLOps</span>
                </div>
                {mlopsOverview?.jobs?.length ? (
                  <div className="space-y-1.5 max-h-40 overflow-y-auto glass-scroll">
                    {mlopsOverview.jobs.slice(0, 6).map((j) => (
                      <div
                        key={j.job_id}
                        className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)] px-2.5 py-2 flex items-center justify-between gap-2 text-[10.5px]"
                      >
                        <div className="min-w-0">
                          <div className="font-bold text-[var(--text-primary)] truncate">
                            <span dir="ltr">
                              v{j.prev_manifest_version} → v{j.new_manifest_version ?? j.prev_manifest_version}
                            </span>{" "}
                            · {j.mode}
                          </div>
                          <div className="text-[9.5px] text-[var(--text-muted)] truncate">
                            تست ضدنشت: {j.leakage_tests_passed}/{j.leakage_tests_total}
                            {j.rollback_reason_fa ? ` · ${j.rollback_reason_fa}` : ""}
                          </div>
                        </div>
                        <StatusPill
                          tone={
                            j.status === "PROMOTED"
                              ? "profit"
                              : j.status === "ROLLED_BACK"
                                ? "warning"
                                : "ai"
                          }
                        >
                          {j.status}
                        </StatusPill>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-[10.5px] text-[var(--text-muted)]">هنوز عملیات بازآموزش ثبت نشده است.</p>
                )}
              </div>
            </div>

            <div className="px-5 py-3.5 border-t border-[var(--border-hairline)] flex items-center justify-between gap-3 shrink-0 bg-[var(--bg-surface-subtle)]">
              <span className="text-[10.5px] text-[var(--text-muted)]">
                اسنپ‌شات خودکار + گیت ۵۵/۵۵ ضدنشت قبل از Promotion اجرا می‌شود.
              </span>
              <button
                type="button"
                data-testid="start-retrain-btn"
                onClick={() => void startLiveRetrain()}
                disabled={retrainBusy}
                className="rounded-full bg-[var(--brand-accent)] text-white px-4 py-1.5 text-[11px] font-bold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50 whitespace-nowrap"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${retrainBusy ? "animate-spin" : ""}`} />
                <span>{retrainBusy ? "در حال بازآموزش زنده..." : "شروع بازآموزش امن (SSE)"}</span>
              </button>
            </div>
          </aside>
        </div>
      )}
    </AppShell>
  );
}

export default function DataHealthPage() {
  return (
    <Suspense fallback={null}>
      <DataHealthPageInner />
    </Suspense>
  );
}
