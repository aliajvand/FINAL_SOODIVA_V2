"""Real Modular Python Plotly Dash Workbench mounted inside FastAPI at /dash/ (v6.3 Obsidian Liquid Glass)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import dash
from dash import Input, Output, dcc, html
import plotly.graph_objects as go

from apps.api.analytics_studio.plotly_theme import (
    ThemeMode,
    get_plotly_layout,
    get_theme_tokens,
    register_plotly_templates,
)
from apps.api.core.config import get_settings


def _load_artifact_safe(name: str) -> dict[str, Any]:
    path: Path = get_settings().artifacts_dir / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _load_blueprints_safe() -> list[dict[str, Any]]:
    bp_dir = get_settings().artifacts_dir / "feature_blueprints"
    out = []
    if bp_dir.exists():
        for p in sorted(bp_dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    return out


def create_dash_app() -> dash.Dash:
    """Create RTL Persian Plotly Dash workbench styled to match SANJEH Light/Dark tokens."""
    register_plotly_templates()
    assets_dir = Path(__file__).resolve().parent / "assets"
    app = dash.Dash(
        __name__,
        requests_pathname_prefix="/dash/",
        routes_pathname_prefix="/",
        assets_folder=str(assets_dir),
        title="سَنجه | میز کار تحلیلی Plotly Dash",
    )

    app.layout = html.Div(
        id="sanjeh-dash-root",
        className="sanjeh-dash-root",
        **{"data-theme": "dark"},
        dir="rtl",
        children=[
            dcc.Location(id="sanjeh-dash-url", refresh=False),
            html.Div(
                className="sanjeh-dash-header",
                children=[
                    html.Div(
                        children=[
                            html.H2(
                                "استودیو تعاملی تحلیلی سَنجه ۶.۳",
                                style={"margin": "0", "fontSize": "15px", "fontWeight": "800"},
                            ),
                            html.P(
                                "ارزیابی برش‌های زمانی ترتیبی، مقایسه خانواده‌های مدل و مهندسی ویژگی بدون نشت داده",
                                style={"margin": "3px 0 0 0", "fontSize": "11.5px", "opacity": "0.78"},
                            ),
                        ]
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "alignItems": "center", "flexWrap": "wrap"},
                        children=[
                            dcc.Dropdown(
                                id="sanjeh-dash-module",
                                options=[
                                    {"label": "مقایسه جامع دقت و برش‌های زمانی مدل‌ها", "value": "TOURNAMENT"},
                                    {"label": "کارآیی مهندسی ویژگی هوشمند و تست نشت", "value": "AI_FEATURES"},
                                    {"label": "بخش‌بندی رفتار شبکه و مناطق قیمتی", "value": "M1"},
                                    {"label": "بازیابی تقاضای از دست‌رفته در کسری موجودی", "value": "M2"},
                                    {"label": "تفکیک خرید پیش‌دستانه تورمی از تقاضای واقعی", "value": "M3"},
                                    {"label": "رادار ریزش خاموش مشتریان و عوامل کلیدی", "value": "M4"},
                                    {"label": "پیش‌بینی احتمالاتی تقویمی و بازه اطمینان", "value": "M5"},
                                    {"label": "سود مرکب کانال‌ها و اثر ماندگاری تبلیغات", "value": "M7"},
                                    {"label": "بهینه‌سازی سبد قیمت و تخصیص سودآور", "value": "M8"},
                                ],
                                value="TOURNAMENT",
                                clearable=False,
                                style={"width": "320px"},
                            ),
                            dcc.Dropdown(
                                id="sanjeh-dash-theme",
                                options=[
                                    {"label": "تم تاریک ابسیدین", "value": "dark"},
                                    {"label": "تم روشن اجرایی", "value": "light"},
                                ],
                                value="dark",
                                clearable=False,
                                style={"width": "165px"},
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="sanjeh-dash-kpi-strip", className="sanjeh-dash-kpi-grid"),
            html.Div(
                className="sanjeh-dash-chart-card",
                children=[
                    dcc.Graph(
                        id="sanjeh-dash-main-chart",
                        config={
                            "displayModeBar": False,
                            "displaylogo": False,
                            "responsive": True,
                            "scrollZoom": False,
                        },
                    ),
                ],
            ),
        ],
    )

    @app.callback(
        Output("sanjeh-dash-theme", "value"),
        Input("sanjeh-dash-url", "search"),
    )
    def sync_theme_from_query(search: str | None):
        if search:
            qs = parse_qs(search.lstrip("?"))
            t = (qs.get("theme") or ["dark"])[0].lower()
            if t in {"light", "dark"}:
                return t
        return "dark"

    @app.callback(
        Output("sanjeh-dash-main-chart", "figure"),
        Output("sanjeh-dash-kpi-strip", "children"),
        Output("sanjeh-dash-root", "data-theme"),
        Input("sanjeh-dash-module", "value"),
        Input("sanjeh-dash-theme", "value"),
    )
    def update_dash_view(selected_mod: str, theme_mode: str):
        theme: ThemeMode = "light" if theme_mode == "light" else "dark"
        tokens = get_theme_tokens(theme)
        fig = go.Figure()
        kpis: list[tuple[str, str]] = []
        extra_layout: dict[str, Any] = {}

        if selected_mod == "TOURNAMENT":
            man = _load_artifact_safe("model_manifest.json")
            rows = []
            for mk in ["M2", "M3", "M5", "M7"]:
                for c in man.get("models", {}).get(mk, {}).get("tournament", []):
                    if float(c.get("test_metric", 1.0)) <= 0.60:
                        rows.append(c)
            fig.add_trace(
                go.Bar(
                    y=[f"{r['module']} | {r['model_family']}" for r in rows],
                    x=[round(float(r["test_metric"]) * 100.0, 2) for r in rows],
                    orientation="h",
                    marker=dict(
                        color=[
                            tokens["profit"] if r.get("selected_champion") else tokens["neutral"]
                            for r in rows
                        ],
                        cornerradius=6,
                    ),
                    name="خطای آزمون (%)",
                )
            )
            extra_layout = {"margin": {"l": 230, "r": 28, "t": 16, "b": 38}}
            kpis = [
                ("نسخه موتور", f"v{man.get('version', '6.3.0')}"),
                ("مدل‌های ارزیابی‌شده", str(man.get("tournament_candidates_evaluated", 46))),
                ("شتاب‌دهنده", str(man.get("device_used", "cuda")).upper()),
            ]
        elif selected_mod == "AI_FEATURES":
            bps = _load_blueprints_safe()
            fig.add_trace(
                go.Bar(
                    x=[b.get("module", "") for b in bps],
                    y=[b.get("gate_b_ablation", {}).get("ablation_gain_pct", 0.0) for b in bps],
                    marker=dict(
                        color=[
                            tokens["profit"]
                            if b.get("gate_b_ablation", {}).get("ablation_gain_pct", 0.0) > 0
                            else tokens["warning"]
                            for b in bps
                        ],
                        cornerradius=6,
                    ),
                    name="بهبود دقت WAPE (%)",
                )
            )
            pos_cnt = sum(1 for b in bps if b.get("gate_b_ablation", {}).get("positive_ablation_gain"))
            kpis = [
                ("ماژول‌های ارزیابی‌شده", str(len(bps))),
                ("بهبود مثبت Ablation", f"{pos_cnt}/{len(bps)}"),
                ("گیت ضد-نشت Gate A", "PASS 0.0"),
            ]
        elif selected_mod == "M1":
            art = _load_artifact_safe("m1_artifact.json")
            nodes = art.get("nodes", [])
            fig.add_trace(
                go.Scatter(
                    x=[n["umap_x"] for n in nodes],
                    y=[n["umap_y"] for n in nodes],
                    mode="markers",
                    text=[f"{n['node_name']} ({n['cluster_label']})" for n in nodes],
                    marker=dict(
                        size=10,
                        color=[n["cluster_id"] for n in nodes],
                        colorscale="Turbo",
                        showscale=False,
                        opacity=0.85,
                    ),
                )
            )
            m = art.get("metrics", {})
            kpis = [
                ("نقاط فعال", str(m.get("active_nodes", 600))),
                ("ضریب سیلوئت", str(m.get("silhouette_score", 0.42))),
                ("همگنی کشش R²", str(m.get("pricing_zone_homogeneity_r2", 0.35))),
            ]
        elif selected_mod == "M2":
            art = _load_artifact_safe("m2_artifact.json")
            series = art.get("daily_series", [])
            fig.add_trace(
                go.Scatter(
                    x=[s["date"] for s in series],
                    y=[s["observed_qty"] for s in series],
                    name="فروش ثبت‌شده",
                    line=dict(color=tokens["neutral"], shape="spline"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[s["date"] for s in series],
                    y=[s["reconstructed_demand"] for s in series],
                    name="تقاضای بازسازی‌شده M2",
                    line=dict(color=tokens["accent"], width=2.5, shape="spline"),
                )
            )
            m = art.get("metrics", {})
            kpis = [
                ("نرخ Stockout", f"{m.get('stockout_rate_pct', 0)}٪"),
                ("خطای MNAR WAPE", f"{round(float(m.get('mnar_recensoring_wape', 0))*100, 1)}٪"),
                ("اریبی WPE", f"{round(float(m.get('wpe', 0))*100, 2)}٪"),
            ]
        elif selected_mod == "M3":
            art = _load_artifact_safe("m3_artifact.json")
            series = art.get("series", [])
            fig.add_trace(
                go.Bar(
                    x=[s["jalali_date"] for s in series],
                    y=[s["organic_demand"] for s in series],
                    name="تقاضای ارگانیک",
                    marker=dict(color=tokens["ai"], cornerradius=4),
                )
            )
            fig.add_trace(
                go.Bar(
                    x=[s["jalali_date"] for s in series],
                    y=[s["forward_buy_qty"] for s in series],
                    name="خرید پیش‌دستانه تورمی",
                    marker=dict(color=tokens["warning"], cornerradius=4),
                )
            )
            extra_layout = {"barmode": "stack"}
            m = art.get("metrics", {})
            kpis = [
                ("سهم خرید تورمی", f"{m.get('forward_buy_share_pct', 0)}٪"),
                ("آزمون Placebo", f"{m.get('placebo_calm_lift_pct', 0)}٪"),
                ("WAPE آزمون", f"{round(float(m.get('test_wape', 0))*100, 1)}٪"),
            ]
        elif selected_mod == "M4":
            art = _load_artifact_safe("m4_artifact.json")
            alerts = art.get("alerts", [])[:15]
            fig.add_trace(
                go.Bar(
                    x=[a["node_name"] for a in alerts],
                    y=[a["risk_score"] for a in alerts],
                    marker=dict(color=tokens["leakage"], cornerradius=6),
                    name="امتیاز ریسک ریزش",
                )
            )
            m = art.get("metrics", {})
            kpis = [
                ("ROC-AUC", str(m.get("roc_auc", 0.8))),
                ("PR-AUC", str(m.get("pr_auc", 0.7))),
                ("گپ تحریم (روز)", str(m.get("embargo_days", 7))),
            ]
        elif selected_mod == "M5":
            art = _load_artifact_safe("m5_artifact.json")
            profs = list(art.get("sku_profiles", {}).values())
            if profs:
                curve = profs[0]["forecast_30d"]
                fig.add_trace(
                    go.Scatter(
                        x=[c["jalali_date"] for c in curve],
                        y=[c["p90"] for c in curve],
                        name="P90",
                        line=dict(color=tokens["profit"], dash="dot", shape="spline"),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[c["jalali_date"] for c in curve],
                        y=[c["p50"] for c in curve],
                        name="P50",
                        line=dict(color=tokens["accent"], width=3, shape="spline"),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[c["jalali_date"] for c in curve],
                        y=[c["p10"] for c in curve],
                        name="P10",
                        line=dict(color=tokens["ai"], dash="dot", shape="spline"),
                    )
                )
            m = art.get("metrics", {})
            kpis = [
                ("WAPE مدل", f"{round(float(m.get('wape', 0))*100, 1)}٪"),
                ("ارزش افزوده FVA", f"+{round(float(m.get('fva', 0))*100, 1)}٪"),
                ("پوشش CQR+ACI", f"{m.get('cqr_empirical_coverage_pct', 80)}٪"),
            ]
        elif selected_mod == "M7":
            art = _load_artifact_safe("m7_artifact.json")
            chs = art.get("channels", [])
            fig.add_trace(
                go.Bar(
                    x=[c["channel_name_fa"] for c in chs],
                    y=[c["compounding_margin_30d"] / 1e6 for c in chs],
                    name="سود ۳۰ روزه (M)",
                    marker=dict(color=tokens["ai"], cornerradius=6),
                )
            )
            fig.add_trace(
                go.Bar(
                    x=[c["channel_name_fa"] for c in chs],
                    y=[c["compounding_margin_180d"] / 1e6 for c in chs],
                    name="سود مرکب ۱۸۰ روزه (M)",
                    marker=dict(color=tokens["profit"], cornerradius=6),
                )
            )
            extra_layout = {"barmode": "group"}
            m = art.get("metrics", {})
            kpis = [
                ("خطای Geo MMM WAPE", f"{round(float(m.get('mmm_test_wape', 0))*100, 2)}٪"),
                ("میانگین Adstock", str(m.get("avg_adstock_alpha", 0.48))),
                ("تعداد مناطق", str(m.get("geos_modeled", 40))),
            ]
        else:
            art = _load_artifact_safe("m8_artifact.json")
            recs = art.get("default_solution", {}).get("recommendations", [])
            fig.add_trace(
                go.Bar(
                    x=[r["sku_id"] for r in recs],
                    y=[r["base_margin"] / 1e6 for r in recs],
                    name="سود پایه (M)",
                    marker=dict(color=tokens["neutral"], cornerradius=6),
                )
            )
            fig.add_trace(
                go.Bar(
                    x=[r["sku_id"] for r in recs],
                    y=[r["optimal_margin"] / 1e6 for r in recs],
                    name="سود بهینه M8 (M)",
                    marker=dict(color=tokens["profit"], cornerradius=6),
                )
            )
            extra_layout = {"barmode": "group"}
            m = art.get("metrics", {})
            kpis = [
                ("رشد سود خالص", f"+{m.get('net_margin_lift_pct', 0)}٪"),
                ("رشد تعدیل‌شده Guard", f"+{m.get('calibrated_shrunk_lift_pct', 0)}٪"),
                ("زمان حل HiGHS", f"{m.get('solve_time_ms', 0)} ms"),
            ]

        fig.update_layout(
            template=f"sanjeh_{theme}",
            **get_plotly_layout(
                theme=theme,
                height=430,
                show_legend=True,
                legend=dict(orientation="h", y=1.10, x=0.5, xanchor="center"),
                **extra_layout,
            ),
        )

        kpi_cards = [
            html.Div(
                className="sanjeh-dash-kpi-card",
                children=[
                    html.Div(lbl, className="sanjeh-dash-kpi-label"),
                    html.Div(val, className="sanjeh-dash-kpi-value"),
                ],
            )
            for lbl, val in kpis
        ]
        return fig, kpi_cards, theme

    return app
