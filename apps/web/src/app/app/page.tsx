"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowUpLeft, Sparkles, TrendingUp } from "lucide-react";
import {
  BottomSheet,
  GlassCard,
  KpiMetricTile,
  LiveModelProvenanceBar,
  Num,
  StatusPill,
} from "@/components/ui";
import { apiGet, formatTomanM, peekApiCache } from "@/lib/api";

interface PulseSignal {
  id: string;
  title_fa: string;
  value: string;
  tone: string;
  href: string;
}

interface ChurnVisit {
  node_id: string;
  node_name: string;
  region: string;
  territory_manager: string;
  risk_score: number;
  p_alive: number;
  recency_days: number;
  expected_clv_at_risk: number;
  dropped_anchor_skus?: string[];
}

interface MobilePulseResponse {
  jalali_date: string;
  signals: PulseSignal[];
  top_churn_visits: ChurnVisit[];
  best_campaign: {
    campaign_name: string;
    channel: string;
    incremental_roas: number;
  };
  active_nodes: number;
  forward_buy_pct: number;
}

export default function MobilePulsePage() {
  const [pulse, setPulse] = useState<MobilePulseResponse | null>(() =>
    peekApiCache<MobilePulseResponse>("/mobile/pulse"),
  );
  const [selectedVisit, setSelectedVisit] = useState<ChurnVisit | null>(null);

  useEffect(() => {
    apiGet<MobilePulseResponse>("/mobile/pulse")
      .then((res) => setPulse(res))
      .catch(() => {});
  }, []);

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId="M8" compact />

      <GlassCard variant="elevated" padding="md">
        <div className="flex items-center justify-between gap-2">
          <StatusPill tone="accent">{pulse?.jalali_date || "نبض امروز شبکه"}</StatusPill>
          <span className="text-[11px] font-bold text-[var(--text-muted)]">
            <Num>{pulse?.active_nodes ?? 600}</Num> نماینده فعال
          </span>
        </div>
        <h1 className="mt-2.5 text-[17px] font-black leading-snug text-[var(--text-primary)]">
          اولویت‌های میدانی امروز پخش
        </h1>
        <p className="mt-1 text-[11.5px] text-[var(--text-muted)]">
          سهم خرید پیش‌دستانه تورمی <Num>{pulse?.forward_buy_pct ?? 2.0}%</Num> برآورد شد.
        </p>
        <div className="mt-3 flex items-center gap-2">
          <Link
            href="/app/whisper"
            className="flex-1 min-h-[44px] rounded-full bg-[var(--brand-accent)] text-white text-[12px] font-bold flex items-center justify-center gap-1.5"
          >
            <Sparkles className="h-4 w-4" />
            <span>پرسش از ویسپر</span>
          </Link>
          <Link
            href="/app/simulator"
            className="flex-1 min-h-[44px] liquid-pill rounded-full text-[12px] font-bold flex items-center justify-center gap-1 text-[var(--text-primary)]"
          >
            <span>شبیه‌ساز قیمت</span>
            <ArrowUpLeft className="h-3.5 w-3.5" />
          </Link>
        </div>
      </GlassCard>

      {/* 2-Col Executive Pulse Tiles */}
      <div className="grid grid-cols-2 gap-2.5">
        {(pulse?.signals ?? []).slice(0, 4).map((sig, idx) => (
          <KpiMetricTile
            key={sig.id}
            href="/app/analytics"
            label={sig.title_fa}
            value={sig.value}
            tone={idx === 0 ? "profit" : idx === 1 ? "leakage" : idx === 2 ? "warning" : "ai"}
          />
        ))}
      </div>

      {/* Best Campaign Highlight */}
      {pulse?.best_campaign && (
        <GlassCard padding="sm" tone="profit">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[10.5px] font-bold text-[var(--finance-profit)]">
                <TrendingUp className="h-3.5 w-3.5" />
                <span>پربازده‌ترین کمپین جاری</span>
              </div>
              <div className="text-[12.5px] font-extrabold mt-0.5 truncate text-[var(--text-primary)]">
                {pulse.best_campaign.campaign_name}
              </div>
              <div className="text-[10.5px] text-[var(--text-muted)]">{pulse.best_campaign.channel}</div>
            </div>
            <StatusPill tone="profit">
              <Num>{pulse.best_campaign.incremental_roas.toFixed(2)}x</Num>
            </StatusPill>
          </div>
        </GlassCard>
      )}

      {/* Priority Churn Visit List */}
      <GlassCard
        title="سرکشی‌های فوری امروز (M4)"
        action={
          <Link href="/app/churn" className="text-[11px] font-bold text-[var(--brand-accent)]">
            همه موارد
          </Link>
        }
      >
        <div className="space-y-2">
          {(pulse?.top_churn_visits ?? []).slice(0, 5).map((v) => (
            <button
              key={v.node_id}
              type="button"
              onClick={() => setSelectedVisit(v)}
              className="w-full min-h-[52px] liquid-pill rounded-[var(--radius-md)] px-3 py-2 flex items-center justify-between gap-2 text-start cursor-pointer"
            >
              <div className="min-w-0 flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-[var(--finance-leakage)] shrink-0" />
                <div className="min-w-0">
                  <div className="text-[12px] font-bold truncate text-[var(--text-primary)]">
                    {v.node_name}
                  </div>
                  <div className="text-[10px] text-[var(--text-muted)] truncate">
                    {v.region} · وقفه <Num>{v.recency_days} روز</Num>
                  </div>
                </div>
              </div>
              <div className="text-end shrink-0">
                <div className="text-[12px] font-extrabold text-[var(--finance-leakage)] tabular-num">
                  <Num>{formatTomanM(v.expected_clv_at_risk)}</Num>
                </div>
                <div className="text-[10px] text-[var(--text-muted)]">
                  ریسک <Num>{v.risk_score > 1 ? Math.round(v.risk_score) : Math.round(v.risk_score * 100)}%</Num>
                </div>
              </div>
            </button>
          ))}
        </div>
      </GlassCard>

      <BottomSheet
        open={Boolean(selectedVisit)}
        onClose={() => setSelectedVisit(null)}
        title={selectedVisit?.node_name || ""}
        subtitle={selectedVisit ? `${selectedVisit.region} · سرپرست: ${selectedVisit.territory_manager}` : undefined}
      >
        {selectedVisit && (
          <div className="space-y-3 text-[12px]">
            <div className="grid grid-cols-2 gap-2">
              <div className="liquid-glass rounded-[var(--radius-md)] p-3">
                <div className="text-[10.5px] text-[var(--text-muted)]">ارزش در خطر</div>
                <div className="text-[16px] font-black text-[var(--finance-leakage)] mt-0.5 tabular-num">
                  <Num>{formatTomanM(selectedVisit.expected_clv_at_risk)}</Num>
                </div>
              </div>
              <div className="liquid-glass rounded-[var(--radius-md)] p-3">
                <div className="text-[10.5px] text-[var(--text-muted)]">احتمال ماندگاری</div>
                <div className="text-[16px] font-black text-[var(--finance-profit)] mt-0.5 tabular-num">
                  <Num>{Math.round(selectedVisit.p_alive * 100)}%</Num>
                </div>
              </div>
            </div>
            {selectedVisit.dropped_anchor_skus && selectedVisit.dropped_anchor_skus.length > 0 && (
              <div className="liquid-pill rounded-[var(--radius-md)] p-3">
                <div className="text-[11px] font-bold mb-1.5">اقلام لنگر حذف‌شده از سبد:</div>
                <div className="flex flex-wrap gap-1.5">
                  {selectedVisit.dropped_anchor_skus.map((sku) => (
                    <StatusPill key={sku} tone="warning">
                      {sku}
                    </StatusPill>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </BottomSheet>
    </div>
  );
}
