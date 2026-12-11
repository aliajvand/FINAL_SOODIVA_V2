"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  DataHealthBadge,
  DynamicPlotlyChart,
  GlassCard,
  LiveModelProvenanceBar,
  Num,
  SegmentedControl,
  StatusPill,
} from "@/components/ui";
import { apiGet, peekApiCache } from "@/lib/api";

interface FigItem {
  chart_id: string;
  title_fa: string;
  insight_fa: string;
  plotly_json: { data: Record<string, unknown>[]; layout?: Record<string, unknown> };
}

interface DiagnosticsRes {
  dataset_summary: {
    m5_wape: number;
    m5_fva: number;
    m4_roc_auc: number;
  };
  figures: FigItem[];
}

interface BlueprintsRes {
  positive_ablation_count: number;
  total_blueprints: number;
  all_gate_a_passed: boolean;
  blueprints: {
    module: string;
    rationale_fa: string;
    gate_b_ablation: { positive_ablation_gain: boolean; ablation_gain_pct: number };
  }[];
}

export default function MobileAnalyticsPage() {
  const [tab, setTab] = useState<"models" | "features">("models");
  const [diag, setDiag] = useState<DiagnosticsRes | null>(() =>
    peekApiCache<DiagnosticsRes>("/analytics/model-diagnostics"),
  );
  const [bps, setBps] = useState<BlueprintsRes | null>(() =>
    peekApiCache<BlueprintsRes>("/analytics/feature-blueprints"),
  );
  const [figIdx, setFigIdx] = useState(0);

  useEffect(() => {
    Promise.all([
      apiGet<DiagnosticsRes>("/analytics/model-diagnostics"),
      apiGet<BlueprintsRes>("/analytics/feature-blueprints"),
    ])
      .then(([d, b]) => {
        setDiag(d);
        setBps(b);
      })
      .catch(() => {});
  }, []);

  const figs = diag?.figures ?? [];
  const active = figs[figIdx] ?? figs[0] ?? null;

  const mobileTraces = useMemo(() => {
    if (!active?.plotly_json?.data) return [];
    return active.plotly_json.data.map((tr) => {
      if (tr.orientation === "h" && Array.isArray(tr.y)) {
        return {
          ...tr,
          y: tr.y.map((lbl) => {
            const s = String(lbl);
            return s.length > 16 ? `${s.slice(0, 15)}…` : s;
          }),
        };
      }
      return tr;
    });
  }, [active]);

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId="M5" compact />

      <GlassCard padding="sm">
        <div className="flex items-center justify-between gap-2 mb-2.5">
          <h1 className="text-[14.5px] font-black text-[var(--text-primary)]">
            خلاصه تشخیصی و دقت مدل‌ها
          </h1>
          <StatusPill tone="profit">
            <Num>{diag ? `${((1 - diag.dataset_summary.m5_wape) * 100).toFixed(1)}%` : "—"}</Num>
          </StatusPill>
        </div>

        <SegmentedControl
          value={tab}
          onChange={setTab}
          fullWidth
          options={[
            { id: "models", label: "شاخص دقت و پایداری" },
            { id: "features", label: "اصالت ویژگی‌ها" },
          ]}
        />
      </GlassCard>

      {tab === "models" ? (
        <>
          <div className="flex gap-1.5 overflow-x-auto pb-1 glass-scroll">
            {figs.map((f, i) => (
              <button
                key={f.chart_id}
                type="button"
                onClick={() => setFigIdx(i)}
                className={`min-h-[44px] shrink-0 rounded-full px-3.5 text-[11px] font-bold cursor-pointer ${
                  i === figIdx
                    ? "bg-[var(--brand-accent)] text-white"
                    : "liquid-pill text-[var(--text-muted)]"
                }`}
              >
                {f.title_fa}
              </button>
            ))}
          </div>

          {active && (
            <GlassCard
              variant="elevated"
              title={active.title_fa}
              subtitle={active.insight_fa}
            >
              <DynamicPlotlyChart
                height={235}
                data={mobileTraces}
                layout={{
                  ...(active.plotly_json.layout || {}),
                  margin: { t: 14, r: 12, b: 36, l: 105 },
                  yaxis: {
                    ...((active.plotly_json.layout?.yaxis as Record<string, unknown>) || {}),
                    automargin: true,
                    tickfont: { size: 9 },
                  },
                  xaxis: {
                    ...((active.plotly_json.layout?.xaxis as Record<string, unknown>) || {}),
                    automargin: true,
                    tickfont: { size: 9.5 },
                  },
                }}
              />
            </GlassCard>
          )}
        </>
      ) : (
        <div className="space-y-2">
          {(bps?.blueprints ?? []).map((bp, i) => (
            <GlassCard key={bp.module || i} padding="sm">
              <div className="flex items-center justify-between mb-1.5">
                <StatusPill tone="accent">بخش #{i + 1}</StatusPill>
                <DataHealthBadge
                  status={bp.gate_b_ablation.positive_ablation_gain ? "READY" : "DEGRADED"}
                  label={`بهبود +${bp.gate_b_ablation.ablation_gain_pct.toFixed(1)}%`}
                />
              </div>
              <p className="text-[11.5px] leading-relaxed text-[var(--text-primary)]">
                {bp.rationale_fa}
              </p>
            </GlassCard>
          ))}
        </div>
      )}
    </div>
  );
}
