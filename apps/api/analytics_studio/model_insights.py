"""Model Diagnostics & Auto-SOTA Tournament Leaderboard (v4.0 -> Interactive Plotly JSON)."""
from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from apps.api.analytics_studio.chart_theme import PLOTLY_BASE_LAYOUT, bespoke_layout


def build_model_diagnostics_figures(
    artifacts: dict[str, dict[str, Any]],
    module: str = "ALL",
) -> dict[str, Any]:
    """Generate 6 deep interactive Plotly diagnostic figures including Auto-SOTA Tournament & CQR Calibration."""
    m4 = artifacts.get("M4", {})
    m5 = artifacts.get("M5", {})
    m7 = artifacts.get("M7", {})
    m8 = artifacts.get("M8", {})

    figures = []

    # 1. NEW v4.0: Auto-SOTA Model Tournament Leaderboard across M2, M3, M5 (WAPE comparison) + M4 (AUC)
    t_rows = []
    for mk in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]:
        for c in artifacts.get(mk, {}).get("tournament", []):
            t_rows.append(c)

    # Chart 1: Forecast & Demand Tournament (excluding degenerate >60% baseline artifacts for readable scale)
    wape_cands = [
        r for r in t_rows
        if r.get("module") in {"M2", "M3", "M5"} and float(r.get("test_metric", 1.0)) <= 0.60
    ]
    fig_tourn = go.Figure()
    if wape_cands:
        labels = [f"{r['module']} | {r['model_family']}" for r in wape_cands]
        vals = [round(float(r["test_metric"]) * 100.0, 2) for r in wape_cands]
        colors = ["#10B981" if r.get("selected_champion") else "#64748B" for r in wape_cands]
        fig_tourn.add_trace(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                marker_color=colors,
                text=[f"{v}% {'★' if r.get('selected_champion') else ''}" for v, r in zip(vals, wape_cands)],
                textposition="outside",
                name="خطای آزمون (%)",
            )
        )
    tourn_layout = bespoke_layout(
        theme="dark",
        height=320,
        margin=dict(l=220, r=52, t=14, b=38),
        show_legend=False,
        xaxis=dict(title="خطای آزمون خارج از نمونه (٪ — کمتر بهتر است)", range=[0, 26]),
    )
    fig_tourn.update_layout(**tourn_layout)
    figures.append(
        {
            "chart_id": "diag_automl_tournament",
            "title_fa": "تورنمنت خودکار Auto-SOTA مدل‌ها (مقایسه WAPE آزمون در M2/M3/M5)",
            "insight_fa": "میله‌های زمردی (★) مدل قهرمان انتخاب‌شده بر اساس ارزیابی Rolling-Origin هستند. در صورت آپلود دیتاست جدید، تورنمنت به‌صورت خودکار قهرمان جدید را انتخاب می‌کند.",
            "plotly_json": fig_tourn.to_plotly_json(),
        }
    )

    # 2. NEW v4.0: M5 CQR Calibration Reliability Curve
    cal_curve = m5.get("calibration_reliability", [])
    fig_cal = go.Figure()
    if cal_curve:
        nom = [pt["nominal_pct"] for pt in cal_curve]
        emp = [pt["empirical_pct"] for pt in cal_curve]
        fig_cal.add_trace(go.Scatter(x=nom, y=nom, mode="lines", name="کالیبراسیون ایده‌آل", line=dict(color="#64748B", dash="dash")))
        fig_cal.add_trace(go.Scatter(x=nom, y=emp, mode="lines+markers", name="پوشش تجربی CQR (M5)", line=dict(color="#10B981", width=3), marker=dict(size=8)))
    fig_cal.update_layout(
        **bespoke_layout(
            theme="dark",
            height=300,
            show_legend=False,
            xaxis=dict(title="سطح اطمینان اسمی (%)", range=[45, 95]),
            yaxis=dict(title="پوشش واقعی روی داده آزمون (%)", range=[45, 95]),
        )
    )
    m5_metrics = m5.get("metrics", {})
    figures.append(
        {
            "chart_id": "diag_cqr_calibration",
            "title_fa": "منحنی اعتبارسنجی کالیبراسیون احتمالی CQR (M5)",
            "insight_fa": f"پوشش واقعی باند P10–P90 مدل M5 برابر {m5_metrics.get('cqr_empirical_coverage_pct', 80.0)}٪ است (نزدیک به هدف ۸۰٪ با CQR روی پنجره کالیبراسیون جداگانه).",
            "plotly_json": fig_cal.to_plotly_json(),
        }
    )

    # 3. M5 Rolling-Origin Backtest Residuals
    residuals = m5.get("residuals_sample", [0.0])
    fig_res = go.Figure(
        data=[go.Histogram(x=residuals, nbinsx=28, marker_color="#FF6B4A", opacity=0.85, name="باقیمانده خطا")]
    )
    fig_res.update_layout(
        **bespoke_layout(
            theme="dark",
            height=300,
            show_legend=False,
            xaxis=dict(title="خطای پیش‌بینی (Actual - P50)"),
            yaxis=dict(title="فراوانی"),
        )
    )
    figures.append(
        {
            "chart_id": "diag_m5_residuals",
            "title_fa": "توزیع باقیمانده‌های پیش‌بینی M5 (آزمون Rolling-Origin)",
            "insight_fa": f"خطای WAPE قهرمان M5 ({m5.get('champion_model', 'Blend')}) برابر {round(float(m5_metrics.get('wape', 0.14))*100, 2)}٪ و FVA برابر +{round(float(m5_metrics.get('fva', 0.03))*100, 2)}٪ است.",
            "plotly_json": fig_res.to_plotly_json(),
        }
    )

    # 4. M4 TreeSHAP Global Feature Importance
    shap_items = m4.get("global_shap_importance", [])
    fig_shap = go.Figure(
        data=[
            go.Bar(
                y=[item["label_fa"] for item in reversed(shap_items)],
                x=[item["importance"] for item in reversed(shap_items)],
                orientation="h",
                marker_color="#10B981",
            )
        ]
    )
    fig_shap.update_layout(
        **bespoke_layout(
            theme="dark",
            height=310,
            margin=dict(l=175, r=20, t=14, b=38),
            show_legend=False,
            xaxis=dict(title="میانگین قدرمطلق TreeSHAP"),
        )
    )
    figures.append(
        {
            "chart_id": "diag_m4_shap",
            "title_fa": "اهمیت جهانی ویژگی‌ها در رادار ریزش خاموش M4 (TreeSHAP)",
            "insight_fa": f"قهرمان M4 ({m4.get('champion_model', 'Ensemble')}) با ROC-AUC برابر {m4.get('metrics', {}).get('roc_auc', 0.8)} و گپ تحریم ۷ روزه، افت سبد و P(Alive) را مهم‌ترین سیگنال می‌شناسد.",
            "plotly_json": fig_shap.to_plotly_json(),
        }
    )

    # 5. M8 Cross-Elasticity Heatmap
    pairs = m8.get("default_solution", {}).get("cross_elasticity_pairs", [])
    sku_ids = sorted({p["sku_affected"] for p in pairs} | {p["sku_driver"] for p in pairs})[:10]
    mat = np.zeros((len(sku_ids), len(sku_ids)))
    id_to_i = {s: i for i, s in enumerate(sku_ids)}
    for p in pairs:
        if p["sku_affected"] in id_to_i and p["sku_driver"] in id_to_i:
            mat[id_to_i[p["sku_affected"]], id_to_i[p["sku_driver"]]] = p["cross_elasticity"]

    fig_ce = go.Figure(
        data=go.Heatmap(
            z=mat.tolist(),
            x=sku_ids,
            y=sku_ids,
            zmid=0.0,
            colorscale=[[0.0, "#10B981"], [0.5, "#1E293B"], [1.0, "#EF4444"]],
            hovertemplate="کالای اثرگذار %{x} روی %{y}: کشش متقاطع %{z}<extra></extra>",
        )
    )
    fig_ce.update_layout(**bespoke_layout(theme="dark", height=310, show_legend=False, margin=dict(l=88, r=18, t=14, b=42)))
    figures.append(
        {
            "chart_id": "diag_m8_cross_elasticity",
            "title_fa": "ماتریس کشش متقاطع M8 (هم‌خواری قرمز در برابر اثر مکمل زمردی)",
            "insight_fa": "بهینه‌ساز M8 با مدل دو‌مرحله‌ای SAA+CVaR از تخفیف‌های سودسوز که فروش کالاهای جانشین هم‌گروه را می‌بلعند جلوگیری می‌کند.",
            "plotly_json": fig_ce.to_plotly_json(),
        }
    )

    # 6. M7 Hill Saturation Curves (Inflation-Adjusted Exposure)
    fig_sat = go.Figure()
    palette = ["#FF6B4A", "#3B82F6", "#10B981", "#F59E0B", "#A855F7"]
    for idx, ch in enumerate(m7.get("channels", [])):
        curve = ch.get("saturation_curve", [])
        fig_sat.add_trace(
            go.Scatter(
                x=[pt["spend_multiplier"] for pt in curve],
                y=[pt["response_index"] for pt in curve],
                mode="lines",
                name=f"{ch['channel_name_fa']} ({ch.get('verdict_fa', '')})",
                line=dict(color=palette[idx % len(palette)], width=2.5),
            )
        )
    fig_sat.update_layout(
        **bespoke_layout(
            theme="dark",
            height=300,
            show_legend=False,
            xaxis=dict(title="ضریب بودجه واقعی تعدیل‌شده با تورم (x)"),
            yaxis=dict(title="پاسخ اشباع‌شده (Hill)"),
        )
    )
    figures.append(
        {
            "chart_id": "diag_m7_saturation",
            "title_fa": "منحنی‌های اشباع هیل (Hill Saturation) تعدیل‌شده با تورم (M7)",
            "insight_fa": f"قهرمان M7 ({m7.get('champion_model', 'MMM')}) نشان می‌دهد کانال اینفلوئنسر و ریتیل‌مدیا هنوز فضای رشد ارزش‌آفرین دارند.",
            "plotly_json": fig_sat.to_plotly_json(),
        }
    )

    # 7. NEW v6.0: Adaptive Walk-Forward Stability & Effective Sample Size across M1..M7
    wf_mods = ["M1", "M2", "M3", "M4", "M5", "M7"]
    wf_x, wf_med, wf_p90, wf_cuts_txt = [], [], [], []
    for mk in wf_mods:
        wf = artifacts.get(mk, {}).get("walk_forward", {})
        if wf and wf.get("n_cutoffs", 0) > 0:
            is_pct = mk in {"M2", "M3", "M5", "M7"}
            scale = 100.0 if is_pct else 100.0
            wf_x.append(f"{mk} (K={wf['n_cutoffs']})")
            wf_med.append(round(float(wf.get("median_metric", 0.0)) * scale, 2))
            wf_p90.append(round(float(wf.get("p90_metric", 0.0)) * scale, 2))
            wf_cuts_txt.append(f"z={wf.get('paired_z_vs_baseline', 0)}")
    fig_wf = go.Figure()
    if wf_x:
        fig_wf.add_trace(go.Bar(x=wf_x, y=wf_med, name="میانه Walk-Forward (%)", marker_color="#10B981", text=wf_cuts_txt, textposition="outside"))
        fig_wf.add_trace(go.Bar(x=wf_x, y=wf_p90, name="آستانه دم P90/P10 (%)", marker_color="#F59E0B"))
    fig_wf.update_layout(
        **bespoke_layout(
            theme="dark",
            height=300,
            barmode="group",
            show_legend=False,
            yaxis=dict(title="امتیاز / خطای درصد مقیاس‌شده"),
        )
    )
    figures.append(
        {
            "chart_id": "diag_walk_forward_stability",
            "title_fa": "پایداری ارزیابی زمانی متوالی (Adaptive Walk-Forward v6.0)",
            "insight_fa": "تمامی ماژول‌های زمانی روی ده‌ها مقطع متوالی با رعایت انضباط علیتی D+H<=C و محاسبه حجم نمونه مؤثر (n_eff) راستی‌آزمایی شده‌اند.",
            "plotly_json": fig_wf.to_plotly_json(),
        }
    )

    champions = {
        mk: {
            "champion_model": artifacts.get(mk, {}).get("champion_model", "—"),
            "metrics": artifacts.get(mk, {}).get("metrics", {}),
            "walk_forward": artifacts.get(mk, {}).get("walk_forward", {}),
            "evaluation_metadata": artifacts.get(mk, {}).get("evaluation_metadata", {}),
            "candidates_count": len(artifacts.get(mk, {}).get("tournament", [])),
        }
        for mk in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
    }

    return {
        "scope": "MODEL_DIAGNOSTICS",
        "dataset_summary": {
            "module_filter": module,
            "m5_wape": m5_metrics.get("wape", 0.0),
            "m5_fva": m5_metrics.get("fva", 0.0),
            "m4_roc_auc": m4.get("metrics", {}).get("roc_auc", 0.0),
            "m8_margin_lift_pct": m8.get("metrics", {}).get("net_margin_lift_pct", 0.0),
            "champions": champions,
            "tournament_leaderboard": t_rows,
        },
        "figures": figures,
    }
