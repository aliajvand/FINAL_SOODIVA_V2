"use client";

import React, { useEffect, useMemo, useState } from "react";
import { CheckCircle2, PhoneCall, Sparkles } from "lucide-react";
import {
  BottomSheet,
  GlassCard,
  LiveModelProvenanceBar,
  Num,
  StatusPill,
} from "@/components/ui";
import { apiGet, formatTomanM, peekApiCache } from "@/lib/api";
import { createDecision } from "@/lib/moatApi";

interface ChurnAlert {
  node_id: string;
  node_name: string;
  region: string;
  territory_manager: string;
  risk_score: number;
  p_alive: number;
  recency_days: number;
  expected_clv_at_risk: number;
  shap_drivers?: { feature: string; driver_fa: string; impact: number }[];
  action_status: string;
}

export default function MobileChurnPage() {
  const [alerts, setAlerts] = useState<ChurnAlert[]>(
    () => peekApiCache<{ alerts: ChurnAlert[] }>("/network/silent-churn")?.alerts ?? [],
  );
  const [regionFilter, setRegionFilter] = useState<string>("همه");
  const [visitedIds, setVisitedIds] = useState<Record<string, boolean>>({});
  const [savingId, setSavingId] = useState<string | null>(null);
  const [inspectItem, setInspectItem] = useState<ChurnAlert | null>(null);

  const handleRecordVisit = async (alert: ChurnAlert) => {
    if (visitedIds[alert.node_id] || savingId === alert.node_id) return;
    setSavingId(alert.node_id);
    try {
      await createDecision({
        actor_role: "visitor",
        source_module: "MOBILE_PWA",
        entity_type: "NODE",
        entity_id: alert.node_id,
        entity_name_fa: alert.node_name,
        model_recommended_fa: `هشدار ریزش M4 (ریسک ${alert.risk_score > 1 ? Math.round(alert.risk_score) : Math.round(alert.risk_score * 100)}%)`,
        human_decision_fa: "ثبت ویزیت فوری و پیگیری میدانی از PWA",
        decision_action: "APPROVED",
        why_tags: ["هشدار ریزش خاموش", alert.region],
        rationale_fa: alert.shap_drivers?.[0]?.driver_fa ?? "ثبت ویزیت پیشگیرانه میدانی",
        expected_margin_delta: Math.round(alert.expected_clv_at_risk * 0.25),
      });
      setVisitedIds((prev) => ({ ...prev, [alert.node_id]: true }));
    } finally {
      setSavingId(null);
    }
  };

  useEffect(() => {
    apiGet<{ alerts: ChurnAlert[] }>("/network/silent-churn")
      .then((res) => setAlerts(res.alerts || []))
      .catch(() => {});
  }, []);

  const regions = useMemo(() => {
    const uniq = Array.from(new Set(alerts.map((a) => a.region)));
    return ["همه", ...uniq.slice(0, 5)];
  }, [alerts]);

  const filtered = useMemo(() => {
    if (regionFilter === "همه") return alerts;
    return alerts.filter((a) => a.region === regionFilter);
  }, [alerts, regionFilter]);

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId="M4" compact />

      <GlassCard padding="sm">
        <div className="flex items-center justify-between">
          <h1 className="text-[14.5px] font-black text-[var(--text-primary)]">
            صف میدانی پیشگیری از ریزش
          </h1>
          <StatusPill tone="leakage">
            <Num>{filtered.length}</Num> مشتری
          </StatusPill>
        </div>

        <div className="mt-2.5 flex gap-1.5 overflow-x-auto pb-1 glass-scroll">
          {regions.map((r) => (
            <button
              key={r}
              type="button"
              onClick={() => setRegionFilter(r)}
              className={`min-h-[44px] shrink-0 rounded-full px-3.5 text-[11px] font-bold cursor-pointer ${
                regionFilter === r
                  ? "bg-[var(--brand-accent)] text-white"
                  : "liquid-pill text-[var(--text-muted)]"
              }`}
            >
              {r}
            </button>
          ))}
        </div>
      </GlassCard>

      <div className="space-y-2">
        {filtered.slice(0, 12).map((a) => {
          const done = Boolean(visitedIds[a.node_id]);
          const riskPct = a.risk_score > 1 ? Math.round(a.risk_score) : Math.round(a.risk_score * 100);
          return (
            <GlassCard key={a.node_id} padding="sm">
              <div className="flex items-center justify-between gap-2.5">
                <button
                  type="button"
                  onClick={() => setInspectItem(a)}
                  className="min-w-0 flex-1 text-start cursor-pointer"
                >
                  <div className="flex items-center gap-2">
                    <span className="text-[12.5px] font-extrabold truncate text-[var(--text-primary)]">
                      {a.node_name}
                    </span>
                    <StatusPill tone={riskPct >= 70 ? "leakage" : "warning"}>
                      <Num>{riskPct}%</Num>
                    </StatusPill>
                  </div>
                  <div className="text-[10.5px] text-[var(--text-muted)] mt-1">
                    {a.region} · ارزش: <Num>{formatTomanM(a.expected_clv_at_risk)}</Num>
                  </div>
                  {a.shap_drivers?.[0] && (
                    <div className="text-[10px] text-[var(--finance-leakage)] mt-0.5 truncate">
                      دلیل TreeSHAP: {a.shap_drivers[0].driver_fa}
                    </div>
                  )}
                </button>

                <button
                  type="button"
                  disabled={savingId === a.node_id}
                  onClick={() => void handleRecordVisit(a)}
                  className={`min-h-[44px] px-3 rounded-full text-[11px] font-bold inline-flex items-center gap-1 shrink-0 cursor-pointer border ${
                    done
                      ? "bg-[var(--finance-profit-soft)] text-[var(--finance-profit)] border-[var(--finance-profit-border)]"
                      : "bg-[var(--brand-accent)] text-white border-transparent"
                  }`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span>{done ? "ثبت شد" : savingId === a.node_id ? "در حال ثبت..." : "ثبت ویزیت"}</span>
                </button>
              </div>
            </GlassCard>
          );
        })}
      </div>

      <BottomSheet
        open={Boolean(inspectItem)}
        onClose={() => setInspectItem(null)}
        title={inspectItem?.node_name || ""}
        subtitle={inspectItem?.region}
      >
        {inspectItem && (
          <div className="space-y-2.5 text-[12px]">
            <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex justify-between">
              <span className="text-[var(--text-muted)]">مدیر منطقه مسئول:</span>
              <span className="font-bold">{inspectItem.territory_manager}</span>
            </div>
            <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex justify-between">
              <span className="text-[var(--text-muted)]">وقفه از آخرین سفارش:</span>
              <span className="font-bold tabular-num">
                <Num>{inspectItem.recency_days} روز</Num>
              </span>
            </div>
            <div className="liquid-pill rounded-[var(--radius-md)] p-3 flex justify-between">
              <span className="text-[var(--text-muted)]">احتمال بازگشت طبیعی:</span>
              <span className="font-bold text-[var(--finance-profit)] tabular-num">
                <Num>{Math.round(inspectItem.p_alive * 100)}%</Num>
              </span>
            </div>
            {(inspectItem.shap_drivers ?? []).length > 0 && (
              <div className="liquid-pill rounded-[var(--radius-md)] p-3 space-y-1.5">
                <div className="text-[11px] font-bold inline-flex items-center gap-1 text-[var(--brand-accent)]">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>دلایل فارسی TreeSHAP:</span>
                </div>
                {(inspectItem.shap_drivers ?? []).map((d) => (
                  <div key={d.feature} className="flex justify-between text-[11px]">
                    <span className="text-[var(--text-secondary)]">{d.driver_fa}</span>
                    <span dir="ltr" className="tabular-num font-bold text-[var(--finance-leakage)]">
                      +{d.impact.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            )}
            <button
              type="button"
              disabled={savingId === inspectItem.node_id}
              onClick={() => {
                void handleRecordVisit(inspectItem).then(() => setInspectItem(null));
              }}
              className="w-full min-h-[44px] rounded-full bg-[var(--brand-accent)] text-white font-bold inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <PhoneCall className="h-4 w-4" />
              <span>تایید تماس و ثبت پیگیری</span>
            </button>
          </div>
        )}
      </BottomSheet>
    </div>
  );
}
