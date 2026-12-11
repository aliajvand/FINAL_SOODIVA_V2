"use client";

import React, { useEffect, useMemo, useState } from "react";
import { CheckCircle2, ShieldCheck } from "lucide-react";
import {
  DynamicPlotlyChart,
  GlassCard,
  LiveModelProvenanceBar,
  Num,
  StatusPill,
  WhatIfSlider,
} from "@/components/ui";
import { useTheme } from "@/components/ui/ThemeProvider";
import { apiGet, apiPost, formatTomanM, peekApiCache } from "@/lib/api";
import { getChartColors } from "@/lib/chartColors";
import { createDecision } from "@/lib/moatApi";

interface ForecastSku {
  sku_id: string;
  sku_name: string;
  category: string;
}

interface WhatIfResponse {
  sku_name: string;
  simulated_price: number;
  projected_qty_p50: number;
  projected_margin: number;
  margin_delta_pct: number;
  series: { date?: string; jalali_date?: string; p50?: number; qty_p50?: number }[];
}

export default function MobileSimulatorPage() {
  const { theme } = useTheme();
  const colors = useMemo(() => getChartColors(theme), [theme]);

  const [skus, setSkus] = useState<ForecastSku[]>(
    () => peekApiCache<{ skus: ForecastSku[] }>("/forecast/skus")?.skus ?? [],
  );
  const [skuId, setSkuId] = useState("SKU-4021");
  const [pricePct, setPricePct] = useState(5);
  const [promoPct, setPromoPct] = useState(0);
  const [fairShield, setFairShield] = useState(true);
  const [confirmed, setConfirmed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [sim, setSim] = useState<WhatIfResponse | null>(null);

  const handleConfirmDecision = async () => {
    if (!sim || saving) return;
    setSaving(true);
    try {
      await createDecision({
        actor_role: "sales_manager",
        source_module: "MOBILE_PWA",
        entity_type: "SKU",
        entity_id: skuId,
        entity_name_fa: sim.sku_name,
        model_recommended_fa: `شبیه‌ساز قیمت ${boundedPricePct >= 0 ? "+" : ""}${boundedPricePct}% و تخفیف ${promoPct}%`,
        human_decision_fa: "تایید سناریو از شبیه‌ساز موبایل PWA",
        decision_action: "APPROVED",
        why_tags: [fairShield ? "سپر قیمت منصفانه" : "قیمت‌گذاری آزاد", "تایید میدانی"],
        rationale_fa: `پیش‌بینی تغییر حاشیه سود ${sim.margin_delta_pct.toFixed(1)}% برای ${sim.sku_name}`,
        expected_margin_delta: Math.round(sim.projected_margin),
      });
      setConfirmed(true);
    } finally {
      setSaving(false);
    }
  };

  useEffect(() => {
    apiGet<{ skus: ForecastSku[] }>("/forecast/skus")
      .then((res) => {
        setSkus(res.skus || []);
        if (res.skus?.length) setSkuId(res.skus[0].sku_id);
      })
      .catch(() => {});
  }, []);

  const boundedPricePct = fairShield ? Math.min(15, pricePct) : pricePct;

  useEffect(() => {
    apiPost<WhatIfResponse>("/forecast/what-if", {
      sku_id: skuId,
      horizon_days: 30,
      price_change_pct: boundedPricePct / 100,
      promo_discount_pct: promoPct / 100,
      include_cannibalization: true,
    })
      .then((res) => {
        setSim(res);
        setConfirmed(false);
      })
      .catch(() => {});
  }, [skuId, boundedPricePct, promoPct]);

  const traces = useMemo(() => {
    const s = sim?.series ?? [];
    if (!s.length) return [];
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "تقاضای ۳۰ روزه",
        x: s.map((d) => d.jalali_date ?? d.date ?? ""),
        y: s.map((d) => d.p50 ?? d.qty_p50 ?? 0),
        line: { color: colors.accent, width: 2.8, shape: "spline" },
        fill: "tozeroy",
        fillcolor: colors.accentSoft,
      },
    ];
  }, [sim, colors]);

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId="M5" compact />

      <GlassCard variant="elevated" padding="md">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="min-w-0">
            <h1 className="text-[14px] font-black truncate text-[var(--text-primary)]">
              شبیه‌ساز لمسی قیمت و باندل
            </h1>
            <p className="text-[10.5px] text-[var(--text-muted)] truncate">
              {sim?.sku_name || "محصول انتخاب‌شده"}
            </p>
          </div>
          <StatusPill tone={sim && sim.margin_delta_pct >= 0 ? "profit" : "leakage"}>
            <Num>
              {sim ? `${sim.margin_delta_pct >= 0 ? "+" : ""}${sim.margin_delta_pct.toFixed(1)}% سود` : "—"}
            </Num>
          </StatusPill>
        </div>

        <DynamicPlotlyChart
          height={185}
          data={traces}
          layout={{
            margin: { t: 10, r: 12, b: 34, l: 36 },
            xaxis: { nticks: 5, tickangle: 0, tickfont: { size: 9.5 } },
          }}
        />

        <div className="grid grid-cols-2 gap-2 mt-2">
          <div className="liquid-pill rounded-[var(--radius-md)] p-2.5 text-center">
            <div className="text-[10px] text-[var(--text-muted)]">فروش ۳۰ روزه</div>
            <div className="text-[16px] font-black mt-0.5 tabular-num">
              <Num>{sim ? Math.round(sim.projected_qty_p50).toLocaleString("en-US") : "—"}</Num>
            </div>
          </div>
          <div className="liquid-pill rounded-[var(--radius-md)] p-2.5 text-center">
            <div className="text-[10px] text-[var(--text-muted)]">سود پیش‌بینی‌شده</div>
            <div className="text-[16px] font-black text-[var(--finance-profit)] mt-0.5 tabular-num">
              <Num>{sim ? formatTomanM(sim.projected_margin) : "—"}</Num>
            </div>
          </div>
        </div>
      </GlassCard>

      <GlassCard padding="md">
        <div className="space-y-3">
          <div>
            <label className="block text-[11px] font-bold text-[var(--text-muted)] mb-1">
              انتخاب کالا
            </label>
            <select
              aria-label="انتخاب کالا در موبایل"
              value={skuId}
              onChange={(e) => setSkuId(e.target.value)}
              className="w-full min-h-[44px] liquid-pill rounded-[var(--radius-md)] px-3 text-[12px] font-bold bg-transparent text-[var(--text-primary)]"
            >
              {skus.map((s) => (
                <option key={s.sku_id} value={s.sku_id} className="bg-[var(--bg-canvas)] text-[var(--text-primary)]">
                  {s.sku_name}
                </option>
              ))}
            </select>
          </div>

          <WhatIfSlider
            label="تغییر قیمت فهرست (%)"
            value={pricePct}
            min={-15}
            max={25}
            step={1}
            unit="%"
            tone={pricePct >= 0 ? "warning" : "ai"}
            onChange={setPricePct}
          />

          <WhatIfSlider
            label="تخفیف باندل / موقت (%)"
            value={promoPct}
            min={0}
            max={25}
            step={1}
            unit="%"
            tone="profit"
            onChange={setPromoPct}
          />

          <button
            type="button"
            onClick={() => setFairShield((f) => !f)}
            className="w-full min-h-[44px] liquid-pill rounded-[var(--radius-md)] px-3 flex items-center justify-between text-[11.5px] font-bold cursor-pointer"
          >
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4 text-[var(--finance-profit)]" />
              <span>سپر قیمت منصفانه (حداکثر +۱۵%)</span>
            </span>
            <StatusPill tone={fairShield ? "profit" : "warning"}>
              {fairShield ? "فعال" : "خاموش"}
            </StatusPill>
          </button>

          <button
            type="button"
            disabled={saving || !sim}
            onClick={() => void handleConfirmDecision()}
            className={`w-full min-h-[46px] rounded-full font-bold text-[12px] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-60 ${
              confirmed
                ? "bg-[var(--finance-profit)] text-white"
                : "bg-[var(--brand-accent)] text-white"
            }`}
          >
            <CheckCircle2 className="h-4 w-4" />
            <span>
              {saving
                ? "در حال ثبت..."
                : confirmed
                  ? "در گراف تصمیم ثبت شد"
                  : "تایید و ثبت در گراف تصمیم"}
            </span>
          </button>
        </div>
      </GlassCard>
    </div>
  );
}
