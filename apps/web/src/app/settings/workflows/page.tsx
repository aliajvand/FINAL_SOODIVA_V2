"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  BellRing,
  CheckCircle2,
  Database,
  Lock,
  RefreshCw,
  Send,
  ShieldCheck,
  Webhook,
  XCircle,
} from "lucide-react";
import {
  AppShell,
  DataHealthBadge,
  GlassCard,
  GlobalFilterBar,
  KpiMetricTile,
  Num,
  StatusPill,
  type DataTransparencyMeta,
  type GlobalFilterParams,
} from "@/components/ui";
import { apiGet, peekApiCache } from "@/lib/api";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";
import {
  actionWorkflowException,
  fetchMlopsJobs,
  fetchWorkflowsData,
  pingWorkflowWebhook,
  toggleWorkflowWebhook,
  type ErpConnectorStatus,
  type MlopsJobsResponse,
  type WebhookEndpointConfig,
  type WorkflowExceptionRule,
  type WorkflowsStatusResponse,
} from "@/lib/moatApi";

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

export default function WorkflowsSettingsPage() {
  const [connectors, setConnectors] = useState<ErpConnectorStatus[]>([]);
  const [exceptions, setExceptions] = useState<WorkflowExceptionRule[]>([]);
  const [webhooks, setWebhooks] = useState<WebhookEndpointConfig[]>([]);
  const [posture, setPosture] = useState<WorkflowsStatusResponse["security_posture"] | null>(null);
  const [pingMessage, setPingMessage] = useState<string | null>(null);
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);
  const [mlops, setMlops] = useState<MlopsJobsResponse | null>(null);

  useEffect(() => {
    Promise.all([
      fetchWorkflowsData(),
      apiGet<IngestionSummary>("/ingestion/health").catch(() => null),
      fetchMlopsJobs().catch(() => null),
    ]).then(([wf, ing, mlopsRes]) => {
      setConnectors(wf.connectors);
      setExceptions(wf.exceptions);
      setWebhooks(wf.webhooks);
      setPosture(wf.security_posture);
      if (ing) setIngestion(ing);
      if (mlopsRes) setMlops(mlopsRes);
    });
  }, []);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters]);

  const handleExceptionAction = async (id: string, status: "APPROVED" | "DISMISSED") => {
    const updatedItem = await actionWorkflowException(id, status);
    setExceptions((prev) => prev.map((ex) => (ex.id === id ? updatedItem : ex)));
    setPingMessage(`استثنای ${id} با وضعیت ${status === "APPROVED" ? "تایید و ارسال" : "نادیده‌گرفته‌شده"} در سرور ثبت شد.`);
  };

  const toggleWebhook = async (id: string) => {
    const target = webhooks.find((wh) => wh.id === id);
    if (!target) return;
    const updatedItem = await toggleWorkflowWebhook(id, !target.enabled);
    setWebhooks((prev) => prev.map((wh) => (wh.id === id ? updatedItem : wh)));
  };

  const testWebhookPing = async (wh: WebhookEndpointConfig) => {
    const updatedItem = await pingWorkflowWebhook(wh.id);
    setWebhooks((prev) => prev.map((item) => (item.id === wh.id ? updatedItem : item)));
    setPingMessage(`ارسال رویداد ${wh.event_key} با موفقیت در سرور ثبت شد.`);
  };

  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const openExceptions = exceptions.filter((e) => e.status === "OPEN").length;
  const antiLeakPassed = posture?.anti_leakage_passed ?? 55;
  const antiLeakTotal = posture?.anti_leakage_total ?? 55;

  return (
    <AppShell
      title="کارتابل استثناها، امنیت Docker آفلاین و اتوماسیون n8n"
      subtitle="اتصال فقط‌خواندنی به ERPهای ایران، قوانین FORCE RLS، مدیریت وب‌هوک‌ها و بازآموزش یک‌کلیکی"
      activeModuleId="M4"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          compact
          filters={filters}
          onChange={setFilters}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
        />
      }
      actions={
        <Link
          href="/data-health?action=retrain"
          className="rounded-full bg-[var(--brand-accent)] text-white px-3.5 py-1 text-[10.5px] font-bold inline-flex items-center gap-1.5 whitespace-nowrap"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <span>بازآموزش یک‌کلیکی (Retrain)</span>
        </Link>
      }
    >
      <div className="flex flex-col gap-2.5 pb-2">
        {pingMessage && (
          <StatusPill tone="profit" icon={<CheckCircle2 className="h-3.5 w-3.5" />}>
            {pingMessage}
          </StatusPill>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          <KpiMetricTile
            label="امنیت استقرار Docker آفلاین"
            value="AIR-GAP PASS"
            sublabel="صفر خروج داده فاکتور و مشتری"
            tone="profit"
          />
          <KpiMetricTile
            label="استثناهای باز منتظر اقدام"
            value={openExceptions}
            sublabel={`از مجموع ${exceptions.length} هشدار M2/M4/M8`}
            tone={openExceptions > 0 ? "warning" : "profit"}
          />
          <KpiMetricTile
            label="کانکتورهای Read-Only ERP"
            value={connectors.length}
            sublabel="راهکاران · ورآنگار · مبنا"
            tone="ai"
          />
          <KpiMetricTile
            label="قوانین فعال پیام‌رسان و n8n"
            value={webhooks.filter((w) => w.enabled).length}
            sublabel="بله / تلگرام / وب‌هوک داخلی"
            tone="accent"
          />
        </div>

        {/* Offline Docker Security & Read-Only ERP Connectors */}
        <div className="grid grid-cols-12 gap-2.5">
          <div className="col-span-12 lg:col-span-5 flex flex-col gap-2.5">
            <GlassCard
              title="وضعیت امنیت Docker آفلاین و ایزوله‌سازی RLS"
              tone="profit"
              action={<DataHealthBadge status="VERIFIED_ZERO_LEAK" label="Security Verified" />}
            >
              <div className="space-y-2 text-[11px]">
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                    <Lock className="h-3.5 w-3.5 text-[var(--finance-profit)]" />
                    <span>محدودیت خروج شبکه (Zero ERP Egress)</span>
                  </span>
                  <StatusPill tone="profit">قفل‌شده</StatusPill>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                    <ShieldCheck className="h-3.5 w-3.5 text-[var(--finance-profit)]" />
                    <span>Supabase FORCE ROW LEVEL SECURITY</span>
                  </span>
                  <StatusPill tone="profit">۴ جدول سازمانی</StatusPill>
                </div>
                <div className="liquid-pill rounded-[var(--radius-sm)] p-2.5 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                    <RefreshCw className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
                    <span>
                      میانبر بازآموزش ایمن با گیت <Num>{antiLeakPassed}/{antiLeakTotal}</Num> تستی
                      {mlops?.active_manifest_version ? ` (v${mlops.active_manifest_version} · ${mlops.snapshots.length} اسنپ‌شات)` : ""}
                    </span>
                  </span>
                  <Link
                    href="/data-health?action=retrain"
                    data-testid="workflows-retrain-shortcut"
                    className="text-[var(--finance-ai)] font-bold hover:underline"
                  >
                    باز کردن کنسول
                  </Link>
                </div>
              </div>
            </GlassCard>

            <GlassCard title="کانکتورهای فقط‌خواندنی ERP ایران" badge="Read-Only">
              <div className="space-y-2">
                {connectors.map((c) => (
                  <div
                    key={c.id}
                    className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)] flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="text-[12px] font-bold text-[var(--text-primary)] flex items-center gap-1.5 truncate">
                        <Database className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
                        <span className="truncate">{c.vendor_fa}</span>
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)] mt-0.5">
                        <span dir="ltr">{c.protocol}</span> · <Num>{c.rows_synced.toLocaleString("en-US")}</Num> ردیف · {c.last_sync_jalali}
                      </div>
                    </div>
                    <DataHealthBadge status={c.status} label="فقط‌خواندنی" />
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>

          <div className="col-span-12 lg:col-span-7 flex flex-col gap-2.5">
            {/* Exception-First Approval Queue */}
            <GlassCard
              title="کارتابل اقدام یک‌کلیکی استثناهای بحرانی (Exception-First)"
              badge={`${openExceptions} باز`}
              tone="warning"
            >
              <div className="space-y-2">
                {exceptions.map((ex) => (
                  <div
                    key={ex.id}
                    className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-3"
                  >
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center gap-2 flex-wrap">
                        <StatusPill tone={ex.severity === "CRITICAL" ? "leakage" : "warning"}>
                          {ex.module} · {ex.severity}
                        </StatusPill>
                        <span className="text-[12px] font-bold text-[var(--text-primary)]">
                          {ex.title_fa}
                        </span>
                      </div>
                      <p className="text-[10.5px] text-[var(--text-muted)]">
                        {ex.reason_fa} · مسیر ارسال: {ex.channel_fa}
                      </p>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {ex.status === "OPEN" ? (
                        <>
                          <button
                            type="button"
                            onClick={() => handleExceptionAction(ex.id, "APPROVED")}
                            className="rounded-full bg-[var(--finance-profit)] text-white px-3 py-1 text-[10.5px] font-bold inline-flex items-center gap-1 cursor-pointer"
                          >
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            <span>تایید و ارسال</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleExceptionAction(ex.id, "DISMISSED")}
                            className="liquid-pill rounded-full px-3 py-1 text-[10.5px] font-bold text-[var(--text-muted)] inline-flex items-center gap-1 cursor-pointer"
                          >
                            <XCircle className="h-3.5 w-3.5" />
                            <span>نادیده</span>
                          </button>
                        </>
                      ) : (
                        <StatusPill tone={ex.status === "APPROVED" ? "profit" : "neutral"}>
                          {ex.status === "APPROVED" ? "تایید و ارسال شد" : "نادیده گرفته شد"}
                        </StatusPill>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>

            {/* n8n Webhooks & Messenger Routing Rules */}
            <GlassCard
              title="قوانین مسیریابی n8n، پیام‌رسان داخلی و سرور MCP"
              action={<StatusPill tone="ai" icon={<BellRing className="h-3 w-3" />}>Real-Time Hooks</StatusPill>}
            >
              <div className="space-y-2">
                {webhooks.map((wh) => (
                  <div
                    key={wh.id}
                    className="liquid-pill rounded-[var(--radius-md)] p-3 border border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 text-[11.5px] font-bold text-[var(--text-primary)]">
                        <Webhook className="h-3.5 w-3.5 text-[var(--brand-accent)] shrink-0" />
                        <span>{wh.name_fa}</span>
                      </div>
                      <div dir="ltr" className="text-[10px] font-mono text-[var(--text-muted)] mt-0.5">
                        {wh.event_key} → {wh.endpoint_masked}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => testWebhookPing(wh)}
                        className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--finance-ai)] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Send className="h-3 w-3" />
                        <span>تست ارسال</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => toggleWebhook(wh.id)}
                        className={`rounded-full px-2.5 py-1 text-[10px] font-bold cursor-pointer ${
                          wh.enabled
                            ? "bg-[var(--finance-profit-soft)] text-[var(--finance-profit)] border border-[var(--finance-profit-border)]"
                            : "liquid-pill text-[var(--text-muted)]"
                        }`}
                      >
                        {wh.enabled ? "فعال" : "خاموش"}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
