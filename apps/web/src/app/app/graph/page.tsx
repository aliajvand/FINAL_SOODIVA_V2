"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowUpLeft } from "lucide-react";
import {
  GlassCard,
  LiveModelProvenanceBar,
  Num,
  SegmentedControl,
  StatusPill,
  WhyAttributionBar,
  type WhyAttributionDrivers,
} from "@/components/ui";
import { apiGet, formatTomanM, peekApiCache } from "@/lib/api";

interface ClusterItem {
  id: string;
  label_fa: string;
  pricing_zone: string;
  node_count: number;
  impact_score: number;
  sub_items?: { id: string; name_fa: string; metric_label: string; progress_pct: number; region: string }[];
}

interface ProductNode {
  sku_id: string;
  sku_name_fa: string;
  category: string;
  days_of_cover: number;
  is_stockout: boolean;
  why_attribution: WhyAttributionDrivers;
}

interface TransferenceEdge {
  source_sku_id: string;
  source_sku_name_fa: string;
  target_sku_id: string;
  target_sku_name_fa: string;
  transfer_probability: number;
  migrated_volume_units: number;
  migrated_value_toman: number;
  why_attribution: WhyAttributionDrivers;
}

interface TopologyData {
  clusters: ClusterItem[];
  product_nodes?: ProductNode[];
  transference_edges?: TransferenceEdge[];
  why_attribution_summary?: WhyAttributionDrivers | null;
  focal_dual_wing?: {
    center: { label_fa: string; subtitle_fa: string };
    left_wing: { id: string; label_fa: string; badge_fa: string }[];
    right_wing: { id: string; label_fa: string; badge_fa: string }[];
  };
}

export default function MobileGraphPage() {
  const [mode, setMode] = useState<"cluster" | "transference">("cluster");
  const [data, setData] = useState<TopologyData | null>(() =>
    peekApiCache<TopologyData>("/topology/graph?mode=network_churn"),
  );
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    const apiMode = mode === "transference" ? "demand_transference" : "network_churn";
    apiGet<TopologyData>(`/topology/graph?mode=${apiMode}`)
      .then((res) => {
        setData(res);
        setSelectedId(res.clusters?.[0]?.id ?? null);
      })
      .catch(() => {});
  }, [mode]);

  const active = useMemo(() => {
    if (!data?.clusters?.length) return null;
    return data.clusters.find((c) => c.id === selectedId) ?? data.clusters[0];
  }, [data, selectedId]);

  const liveWhyDrivers = data?.why_attribution_summary ?? data?.product_nodes?.[0]?.why_attribution ?? null;
  const topEdges = (data?.transference_edges ?? []).slice(0, 5);

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId={mode === "transference" ? "M9" : "M1"} compact />

      <GlassCard padding="sm">
        <div className="flex items-center justify-between gap-2 mb-2">
          <h1 className="text-[14.5px] font-black text-[var(--text-primary)]">
            گراف لمسی ۱-گام و انتقال تقاضا
          </h1>
          <Link
            href="/topology?mode=demand_transference"
            className="text-[10.5px] font-bold text-[var(--finance-ai)] inline-flex items-center gap-0.5 shrink-0"
          >
            <span>دسکتاپ</span>
            <ArrowUpLeft className="h-3 w-3" />
          </Link>
        </div>

        <SegmentedControl
          value={mode}
          onChange={setMode}
          fullWidth
          options={[
            { id: "cluster", label: "خوشه ۱-گام (M1)" },
            { id: "transference", label: "انتقال تقاضا (M9)" },
          ]}
        />

        <div className="mt-2.5 flex gap-2 overflow-x-auto pb-1 glass-scroll">
          {(data?.clusters ?? []).map((c) => {
            const on = active?.id === c.id;
            return (
              <button
                key={c.id}
                type="button"
                onClick={() => setSelectedId(c.id)}
                className={`min-h-[44px] shrink-0 rounded-full px-3.5 text-[11.5px] font-bold flex items-center gap-2 cursor-pointer ${
                  on
                    ? "bg-[var(--brand-accent)] text-white shadow-sm"
                    : "liquid-pill text-[var(--text-primary)]"
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    on ? "bg-white" : "bg-[var(--finance-ai)]"
                  }`}
                />
                <span>{c.label_fa}</span>
              </button>
            );
          })}
        </div>
      </GlassCard>

      {active && (
        <GlassCard variant="elevated" padding="md">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="min-w-0">
              <div className="text-[14px] font-black text-[var(--text-primary)] truncate">
                {active.label_fa}
              </div>
              <div className="text-[11px] text-[var(--text-muted)]">
                {active.pricing_zone} · <Num>{active.node_count} عضو</Num>
              </div>
            </div>
            <StatusPill tone="profit">
              اثر <Num>{active.impact_score}</Num>
            </StatusPill>
          </div>

          <div className="space-y-2">
            {(active.sub_items ?? []).map((item) => (
              <div
                key={item.id}
                className="liquid-pill rounded-[var(--radius-md)] px-3.5 py-2.5 flex items-center justify-between gap-2"
              >
                <div className="min-w-0">
                  <div className="text-[12px] font-bold truncate text-[var(--text-primary)]">
                    {item.name_fa}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-muted)]">{item.region}</div>
                </div>
                <StatusPill tone="warning">{item.metric_label}</StatusPill>
              </div>
            ))}
          </div>
        </GlassCard>
      )}

      {mode === "transference" && liveWhyDrivers && (
        <WhyAttributionBar compact drivers={liveWhyDrivers} />
      )}

      {mode === "transference" && topEdges.length > 0 && (
        <GlassCard title="کریدورهای فعال انتقال تقاضا (M9)" padding="sm">
          <div className="space-y-1.5">
            {topEdges.map((edge) => (
              <div
                key={`${edge.source_sku_id}->${edge.target_sku_id}`}
                className="liquid-pill rounded-[var(--radius-sm)] px-3 py-2 flex items-center justify-between gap-2 text-[11px]"
              >
                <span className="font-bold truncate text-[var(--text-primary)]">
                  {edge.source_sku_name_fa} ← {edge.target_sku_name_fa}
                </span>
                <StatusPill tone="ai">
                  <Num>{(edge.transfer_probability * 100).toFixed(1)}% · {formatTomanM(edge.migrated_value_toman)}</Num>
                </StatusPill>
              </div>
            ))}
          </div>
        </GlassCard>
      )}

      {data?.focal_dual_wing && (
        <GlassCard title={`هم‌گروه‌های کلیدی (${data.focal_dual_wing.center.label_fa})`} padding="sm">
          <div className="space-y-1.5">
            {data.focal_dual_wing.left_wing.slice(0, 3).map((w) => (
              <div
                key={w.id}
                className="liquid-pill rounded-[var(--radius-sm)] px-3 py-2 flex items-center justify-between text-[11.5px]"
              >
                <span className="font-bold truncate text-[var(--text-primary)]">{w.label_fa}</span>
                <StatusPill tone="leakage">{w.badge_fa}</StatusPill>
              </div>
            ))}
          </div>
        </GlassCard>
      )}
    </div>
  );
}
