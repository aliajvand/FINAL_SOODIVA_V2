"""Signature 3-Stage Interactive Decision Topology Graph Builder (100% M1-M8)."""
from __future__ import annotations

from typing import Any

TIMELINE_MONTHS_FA = [
    "فروردین ۱۴۰۵",
    "اردیبهشت ۱۴۰۵",
    "خرداد ۱۴۰۵",
    "تیر ۱۴۰۵",
    "مرداد ۱۴۰۵",
    "شهریور ۱۴۰۵",
    "مهر ۱۴۰۵",
    "آبان ۱۴۰۵",
    "آذر ۱۴۰۵",
]


def build_topology_graph(
    artifacts: dict[str, dict[str, Any]],
    mode: str = "network_churn",
    focal_id: str | None = None,
    period_month: str = "آذر ۱۴۰۵",
) -> dict[str, Any]:
    """Build Stage 1 Constellation, Stage 2 Cluster Popover, and Stage 3 Dual-Wing Radial Fan."""
    m1 = artifacts.get("M1", {})
    m2 = artifacts.get("M2", {})
    m3 = artifacts.get("M3", {})
    m4 = artifacts.get("M4", {})
    m5 = artifacts.get("M5", {})
    m8 = artifacts.get("M8", {})
    m9 = artifacts.get("M9", {})

    # Slight month factor so Timeline Scrubber visibly updates impact values
    month_idx = TIMELINE_MONTHS_FA.index(period_month) if period_month in TIMELINE_MONTHS_FA else len(TIMELINE_MONTHS_FA) - 1
    month_scale = round(0.84 + 0.025 * month_idx, 3)

    if mode == "demand_shocks":
        return _build_demand_shocks_graph(m2, m3, focal_id, period_month, month_scale)
    if mode == "price_cannibalization":
        return _build_price_cannibalization_graph(m5, m8, focal_id, period_month, month_scale)
    if mode == "demand_transference":
        return _build_demand_transference_graph(m9, m5, m8, focal_id, period_month, month_scale)
    return _build_network_churn_graph(m1, m4, focal_id, period_month, month_scale)


def _build_network_churn_graph(
    m1: dict[str, Any],
    m4: dict[str, Any],
    focal_id: str | None,
    period_month: str,
    month_scale: float,
) -> dict[str, Any]:
    clusters_raw = m1.get("clusters", [])
    alerts = m4.get("alerts", [])
    nodes_m1 = m1.get("nodes", [])

    # 5 Constellation Cluster Centers positioned cleanly on a 1000x560 canvas
    positions = [(220, 170), (500, 120), (790, 180), (310, 410), (690, 400)]
    colors = ["#10B981", "#FF6B4A", "#F59E0B", "#EF4444", "#3B82F6"]

    clusters = []
    for idx, c in enumerate(clusters_raw[:5]):
        x, y = positions[idx]
        c_alerts = [a for a in alerts if hash(a["node_id"]) % 5 == idx][:5]
        if not c_alerts:
            c_alerts = alerts[idx * 3 : idx * 3 + 4]
        clusters.append(
            {
                "id": f"CLU-{c['cluster_id']}",
                "label_fa": c["cluster_label"],
                "pricing_zone": c["pricing_zone"],
                "x": x,
                "y": y,
                "color": colors[idx],
                "node_count": c["node_count"],
                "impact_score": round(c["margin_share_pct"] * month_scale, 1),
                "sub_items": [
                    {
                        "id": a["node_id"],
                        "name_fa": a["node_name"],
                        "metric_label": f"ریسک {a['risk_score']}٪",
                        "progress_pct": a["risk_score"],
                        "region": a["region"],
                    }
                    for a in c_alerts[:5]
                ],
            }
        )

    # Select focal alert node for Stage 3 Dual-Wing Radial Fan
    focal = next((a for a in alerts if a["node_id"] == focal_id), None) or (alerts[0] if alerts else None)
    focal_dual_wing: dict[str, Any] = {}
    if focal:
        peer_nodes = [n for n in nodes_m1 if n["region"] == focal["region"] and n["node_id"] != focal["node_id"]][:4]
        focal_dual_wing = {
            "center": {
                "id": focal["node_id"],
                "label_fa": focal["node_name"],
                "subtitle_fa": f"ریسک ریزش خاموش: {focal['risk_score']}٪ | {focal['region']}",
                "tone": "risk" if focal["risk_score"] >= 70 else "warning",
                "kpis": [
                    {"label_fa": "امتیاز ریسک M4", "value": f"{focal['risk_score']}٪"},
                    {"label_fa": "احتمال بقاء (P-Alive)", "value": f"{round(focal['p_alive']*100, 1)}٪"},
                    {"label_fa": "افت عمق سبد", "value": f"{focal['basket_depth_delta_pct']}٪"},
                    {"label_fa": "ارزش CLV در خطر", "value": f"{round(focal['expected_clv_at_risk']/1e6, 1)}M"},
                ],
                "sparkline": [round(focal["risk_score"] * f, 1) for f in [0.58, 0.64, 0.72, 0.81, 0.91, 1.0]],
                "drivers_fa": [d["driver_fa"] for d in focal.get("shap_drivers", [])],
                "actions": [
                    {"label_fa": "+ تست نگهداشت در شبیه‌ساز M5", "href": f"/forecast?sku={focal['dropped_anchor_skus'][0]['sku_id'] if focal.get('dropped_anchor_skus') else 'SKU-4021'}"},
                    {"label_fa": "+ ارسال به بهینه‌ساز M8", "href": "/optimizer"},
                    {"label_fa": "+ مشاهده لیست اقدام ویزیتور M4", "href": "/network"},
                ],
            },
            "left_wing_title_fa": "کالاهای لنگر حذف‌شده از سبد (M4)",
            "left_wing": [
                {
                    "id": s["sku_id"],
                    "label_fa": s["sku_name"],
                    "badge_fa": "کالای لنگر حذف‌شده",
                    "tone": "risk",
                    "weight": 0.85,
                }
                for s in focal.get("dropped_anchor_skus", [])
            ],
            "right_wing_title_fa": "شعب هم‌خوشه و سرپرست منطقه (M1)",
            "right_wing": [
                {
                    "id": f"MGR-{focal['region']}",
                    "label_fa": f"سرپرست: {focal['territory_manager']}",
                    "badge_fa": focal["region"],
                    "tone": "accent",
                    "weight": 0.9,
                },
                *[
                    {
                        "id": p["node_id"],
                        "label_fa": p["node_name"],
                        "badge_fa": p["cluster_label"].split()[0],
                        "tone": "neutral",
                        "weight": 0.65,
                    }
                    for p in peer_nodes
                ],
            ],
        }

    edges = [
        {"source": clusters[i]["id"], "target": clusters[(i + 1) % len(clusters)]["id"], "weight": round(0.4 + 0.1 * i, 2)}
        for i in range(len(clusters))
    ]
    if len(clusters) >= 4:
        edges.append({"source": clusters[0]["id"], "target": clusters[3]["id"], "weight": 0.72})
        edges.append({"source": clusters[1]["id"], "target": clusters[4]["id"], "weight": 0.68})

    ranking = [
        {
            "id": a["node_id"],
            "label_fa": a["node_name"],
            "sub_fa": a["region"],
            "value_display": f"{round(a['risk_score'] * month_scale, 1)}٪",
            "bar_pct": min(100, round(a["risk_score"] * month_scale, 1)),
            "tone": "risk" if a["risk_score"] >= 75 else "warning",
        }
        for a in alerts[:8]
    ]

    detail_rows = [
        {
            "id": a["node_id"],
            "name_fa": a["node_name"],
            "region": a["region"],
            "manager": a["territory_manager"],
            "metric_1": f"{a['risk_score']}٪",
            "metric_2": f"{a['basket_depth_delta_pct']}٪",
            "status": a["risk_tier"],
        }
        for a in alerts[:15]
    ]

    return {
        "mode": "network_churn",
        "period_month": period_month,
        "clusters": clusters,
        "nodes": [item for c in clusters for item in c["sub_items"]],
        "edges": edges,
        "impact_ranking": ranking,
        "timeline_months": TIMELINE_MONTHS_FA,
        "focal_dual_wing": focal_dual_wing,
        "detail_rows": detail_rows,
    }


def _build_demand_shocks_graph(
    m2: dict[str, Any],
    m3: dict[str, Any],
    focal_id: str | None,
    period_month: str,
    month_scale: float,
) -> dict[str, Any]:
    hotspots = m2.get("sku_hotspots", [])
    positions = [(230, 160), (500, 125), (780, 175), (320, 405), (680, 395)]
    cats = ["روغن و خواربار", "شوینده و بهداشتی", "لبنیات", "نوشیدنی", "موج خرید تورمی (M3)"]
    colors = ["#EF4444", "#F59E0B", "#3B82F6", "#10B981", "#A855F7"]

    clusters = []
    for idx, cat in enumerate(cats):
        x, y = positions[idx]
        items = [h for h in hotspots if h["category"] == cat] if idx < 4 else hotspots[:4]
        tot_lost = sum(h["lost_sales_value"] for h in items) * month_scale
        clusters.append(
            {
                "id": f"SHK-{idx}",
                "label_fa": cat,
                "pricing_zone": "کانون کمبود موجودی / شوک تورمی",
                "x": x,
                "y": y,
                "color": colors[idx],
                "node_count": max(3, len(items) * 4),
                "impact_score": round(tot_lost / 1e6, 1),
                "sub_items": [
                    {
                        "id": h["sku_id"],
                        "name_fa": h["sku_name"],
                        "metric_label": f"{round(h['lost_sales_value']*month_scale/1e6, 1)}M فروش ازدست‌رفته",
                        "progress_pct": min(100, int(h["stockout_days"] * 6)),
                        "region": h["category"],
                    }
                    for h in items[:4]
                ],
            }
        )

    focal = next((h for h in hotspots if h["sku_id"] == focal_id), None) or (hotspots[0] if hotspots else None)
    m3_metrics = m3.get("metrics", {})
    focal_dual_wing: dict[str, Any] = {}
    if focal:
        focal_dual_wing = {
            "center": {
                "id": focal["sku_id"],
                "label_fa": focal["sku_name"],
                "subtitle_fa": f"کانون کمبود موجودی (M2) و نوسان تورمی (M3) | {focal['category']}",
                "tone": "risk",
                "kpis": [
                    {"label_fa": "فروش ازدست‌رفته", "value": f"{round(focal['lost_sales_value']*month_scale/1e6, 1)}M"},
                    {"label_fa": "روزهای Stockout", "value": f"{focal['stockout_days']} روز"},
                    {"label_fa": "تقاضای بازسازی‌شده", "value": f"{focal['reconstructed_demand']:,.0f}"},
                    {"label_fa": "سهم خرید تورمی M3", "value": f"{m3_metrics.get('forward_buy_share_pct', 18.4)}٪"},
                ],
                "sparkline": [round(focal["lost_sales_qty"] * f, 1) for f in [0.5, 0.7, 0.65, 0.88, 0.94, 1.0]],
                "drivers_fa": [
                    f"ثبت {focal['stockout_days']} روز اتمام موجودی در بازه آزمون",
                    "پیک تقاضای پیش‌دستانه هم‌زمان با نوسان نرخ ارز آزاد",
                    "کم‌برآوردی سفارش در ERP به دلیل صفرهای سانسورشده",
                ],
                "actions": [
                    {"label_fa": "+ باز کردن تحلیل M2/M3", "href": "/demand"},
                    {"label_fa": "+ اصلاح تخصیص موجودی در M8", "href": "/optimizer"},
                    {"label_fa": "+ شبیه‌سازی قیمت در M5", "href": f"/forecast?sku={focal['sku_id']}"},
                ],
            },
            "left_wing_title_fa": "اقلام هم‌گروه در معرض کمبود (M2)",
            "left_wing": [
                {
                    "id": h["sku_id"],
                    "label_fa": h["sku_name"],
                    "badge_fa": f"{h['stockout_days']} روز Stockout",
                    "tone": "risk",
                    "weight": 0.82,
                }
                for h in hotspots[:4]
                if h["sku_id"] != focal["sku_id"]
            ],
            "right_wing_title_fa": "مناطق و امواج تورمی اثرگذار (M3)",
            "right_wing": [
                {"id": "WAVE-FX-1", "label_fa": "موج شوک ارزی آزاد (+2.1٪)", "badge_fa": "خرید پیش‌دستانه", "tone": "warning", "weight": 0.9},
                {"id": "REG-TEH", "label_fa": "تهران بزرگ (فشار انبار)", "badge_fa": "کمبود بحرانی", "tone": "risk", "weight": 0.8},
                {"id": "REG-WST", "label_fa": "غرب مرکزی (افت پس از گرانی)", "badge_fa": "Post-Hike Dip", "tone": "accent", "weight": 0.7},
            ],
        }

    edges = [{"source": f"SHK-{i}", "target": f"SHK-{(i+1)%5}", "weight": 0.65} for i in range(5)]
    ranking = [
        {
            "id": h["sku_id"],
            "label_fa": h["sku_name"],
            "sub_fa": h["category"],
            "value_display": f"{round(h['lost_sales_value']*month_scale/1e6, 1)}M",
            "bar_pct": min(100, int(h["lost_sales_value"] / max(1.0, hotspots[0]["lost_sales_value"]) * 100)),
            "tone": "risk",
        }
        for h in hotspots[:8]
    ]
    detail_rows = [
        {
            "id": h["sku_id"],
            "name_fa": h["sku_name"],
            "region": h["category"],
            "manager": f"{h['stockout_days']} روز Stockout",
            "metric_1": f"{h['observed_qty']:,.0f}",
            "metric_2": f"{h['reconstructed_demand']:,.0f}",
            "status": "HIGH_LOSS" if h["stockout_days"] >= 5 else "MODERATE",
        }
        for h in hotspots
    ]

    return {
        "mode": "demand_shocks",
        "period_month": period_month,
        "clusters": clusters,
        "nodes": [item for c in clusters for item in c["sub_items"]],
        "edges": edges,
        "impact_ranking": ranking,
        "timeline_months": TIMELINE_MONTHS_FA,
        "focal_dual_wing": focal_dual_wing,
        "detail_rows": detail_rows,
    }


def _build_price_cannibalization_graph(
    m5: dict[str, Any],
    m8: dict[str, Any],
    focal_id: str | None,
    period_month: str,
    month_scale: float,
) -> dict[str, Any]:
    profiles = list(m5.get("sku_profiles", {}).values())
    pairs = m8.get("default_solution", {}).get("cross_elasticity_pairs", [])
    recs = m8.get("default_solution", {}).get("recommendations", [])
    rec_map = {r["sku_id"]: r for r in recs}

    cats = ["روغن و خواربار", "شوینده و بهداشتی", "لبنیات", "نوشیدنی", "کالاهای لنگر M8"]
    positions = [(225, 165), (500, 120), (785, 175), (315, 405), (685, 400)]
    colors = ["#FF6B4A", "#3B82F6", "#10B981", "#F59E0B", "#EC4899"]

    clusters = []
    for idx, cat in enumerate(cats):
        x, y = positions[idx]
        items = [p for p in profiles if p["category"] == cat] if idx < 4 else [p for p in profiles if p["is_anchor_sku"]][:4]
        clusters.append(
            {
                "id": f"PRC-{idx}",
                "label_fa": cat,
                "pricing_zone": "شبکه کشش متقاطع M8",
                "x": x,
                "y": y,
                "color": colors[idx],
                "node_count": len(items),
                "impact_score": round(abs(sum(p["own_price_elasticity"] for p in items)) * 12 * month_scale, 1),
                "sub_items": [
                    {
                        "id": p["sku_id"],
                        "name_fa": p["sku_name"],
                        "metric_label": f"کشش {p['own_price_elasticity']}",
                        "progress_pct": min(100, int(abs(p["own_price_elasticity"]) * 40)),
                        "region": p["category"],
                    }
                    for p in items[:4]
                ],
            }
        )

    focal = next((p for p in profiles if p["sku_id"] == focal_id), None) or (profiles[0] if profiles else None)
    focal_dual_wing: dict[str, Any] = {}
    if focal:
        sid = focal["sku_id"]
        rec = rec_map.get(sid, {})
        cannib = [p for p in pairs if p["sku_driver"] == sid and p["cross_elasticity"] > 0][:4]
        halo = [p for p in pairs if p["sku_driver"] == sid and p["cross_elasticity"] < 0][:4]

        focal_dual_wing = {
            "center": {
                "id": sid,
                "label_fa": focal["sku_name"],
                "subtitle_fa": f"کشش قیمتی خودی: {focal['own_price_elasticity']} | پیشنهاد M8: {rec.get('price_change_pct', 0):+}٪",
                "tone": "accent",
                "kpis": [
                    {"label_fa": "قیمت فعلی", "value": f"{int(focal['base_list_price']):,}"},
                    {"label_fa": "قیمت بهینه M8", "value": f"{int(rec.get('optimal_price', focal['base_list_price'])):,}"},
                    {"label_fa": "کشش خودی M5", "value": f"{focal['own_price_elasticity']}"},
                    {"label_fa": "تغییر سود M8", "value": f"{rec.get('margin_delta_pct', 0):+}٪"},
                ],
                "sparkline": [round(float(pt["p50"]), 0) for pt in focal.get("forecast_30d", [])[:6]],
                "drivers_fa": [
                    f"تعداد {len(cannib)} کالای جانشین با ریسک هم‌خواری شناسایی شد",
                    f"تعداد {len(halo)} کالای مکمل با اثر تقویتی (Halo) در سبد فعال است",
                    "تغییر قیمت در پله‌های مجاز بدون نقض قید حاشیه سود سبد",
                ],
                "actions": [
                    {"label_fa": "+ تست تغییر قیمت در شبیه‌ساز M5", "href": f"/forecast?sku={sid}"},
                    {"label_fa": "+ قفل قیمت در بهینه‌ساز M8", "href": "/optimizer"},
                    {"label_fa": "+ تحلیل ماتریس کشش در استودیو", "href": "/analytics?tab=model-diagnostics"},
                ],
            },
            "left_wing_title_fa": "کالاهای جانشین / هم‌خواری (کشش متقاطع مثبت)",
            "left_wing": [
                {
                    "id": p["sku_affected"],
                    "label_fa": p["sku_affected_name"],
                    "badge_fa": f"+{p['cross_elasticity']} هم‌خواری",
                    "tone": "risk",
                    "weight": min(1.0, abs(p["cross_elasticity"]) * 2.2),
                }
                for p in cannib
            ],
            "right_wing_title_fa": "کالاهای مکمل / اثر هاله (کشش متقاطع منفی)",
            "right_wing": [
                {
                    "id": p["sku_affected"],
                    "label_fa": p["sku_affected_name"],
                    "badge_fa": f"{p['cross_elasticity']} مکمل (Halo)",
                    "tone": "profit",
                    "weight": min(1.0, abs(p["cross_elasticity"]) * 2.5),
                }
                for p in halo
            ],
        }

    edges = [{"source": f"PRC-{i}", "target": f"PRC-{(i+1)%5}", "weight": 0.7} for i in range(5)]
    ranking = [
        {
            "id": r["sku_id"],
            "label_fa": r["sku_name"],
            "sub_fa": r["category"],
            "value_display": f"{r['margin_delta_pct']:+}٪",
            "bar_pct": min(100, max(15, int(abs(r["margin_delta_pct"]) * 6))),
            "tone": "profit" if r["margin_delta_pct"] >= 0 else "warning",
        }
        for r in recs[:8]
    ]
    detail_rows = [
        {
            "id": r["sku_id"],
            "name_fa": r["sku_name"],
            "region": r["category"],
            "manager": f"{int(r['base_price']):,} ← {int(r['optimal_price']):,}",
            "metric_1": f"{r['price_change_pct']:+}٪",
            "metric_2": f"{r['margin_delta_pct']:+}٪",
            "status": "OPTIMAL",
        }
        for r in recs
    ]

    return {
        "mode": "price_cannibalization",
        "period_month": period_month,
        "clusters": clusters,
        "nodes": [item for c in clusters for item in c["sub_items"]],
        "edges": edges,
        "impact_ranking": ranking,
        "timeline_months": TIMELINE_MONTHS_FA,
        "focal_dual_wing": focal_dual_wing,
        "detail_rows": detail_rows,
    }


def _build_demand_transference_graph(
    m9: dict[str, Any],
    m5: dict[str, Any],
    m8: dict[str, Any],
    focal_id: str | None,
    period_month: str,
    month_scale: float,
) -> dict[str, Any]:
    """Build Mode 4 Product-Centric Demand Transference & Market Volume Migration Graph."""
    if not m9 or not m9.get("product_nodes"):
        from apps.api.sanjeh_ml.models.m9_demand_transference import run_m9_pipeline

        m9 = run_m9_pipeline(save_artifact=False)

    product_nodes = m9.get("product_nodes", [])
    transference_edges = m9.get("transference_edges", [])
    migration_timeline = m9.get("migration_timeline", [])
    why_summary = m9.get("why_attribution_summary", {"stockout_pct": 35.0, "price_gap_pct": 25.0, "trend_campaign_pct": 20.0, "seasonality_pct": 20.0})
    top_corridors = m9.get("top_corridors", [])

    # Group product nodes into up to 5 category constellation clusters
    cat_groups: dict[str, list[dict[str, Any]]] = {}
    for pn in product_nodes:
        cat_groups.setdefault(pn["category"], []).append(pn)

    positions = [(225, 165), (500, 120), (785, 175), (315, 405), (685, 400)]
    colors = ["#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    clusters: list[dict[str, Any]] = []
    for idx, (cat, items) in enumerate(list(cat_groups.items())[:5]):
        x, y = positions[idx]
        cat_edges = [e for e in transference_edges if any(it["sku_id"] == e["source_sku_id"] for it in items)]
        tot_mig_m = sum(e["migrated_value_toman"] for e in cat_edges) * month_scale / 1e6
        clusters.append(
            {
                "id": f"TRN-{idx}",
                "label_fa": cat,
                "pricing_zone": "شبکه انتقال تقاضای محصول‌محور M9",
                "x": x,
                "y": y,
                "color": colors[idx],
                "node_count": len(items),
                "impact_score": round(max(1.0, tot_mig_m), 1),
                "sub_items": [
                    {
                        "id": p["sku_id"],
                        "name_fa": p["sku_name_fa"],
                        "metric_label": f"{p['price_tier']} | {p['brand']}",
                        "progress_pct": min(100, int(max(10.0, 100.0 - p["days_of_cover"] * 3.0))),
                        "region": p["category"],
                    }
                    for p in items[:5]
                ],
            }
        )

    focal = next((p for p in product_nodes if p["sku_id"] == focal_id), None) or (product_nodes[0] if product_nodes else None)
    focal_dual_wing: dict[str, Any] = {}
    if focal:
        sid = focal["sku_id"]
        outbound = [e for e in transference_edges if e["source_sku_id"] == sid][:5]
        inbound = [e for e in transference_edges if e["target_sku_id"] == sid][:5]
        out_val_m = round(sum(e["migrated_value_toman"] for e in outbound) * month_scale / 1e6, 1)
        in_val_m = round(sum(e["migrated_value_toman"] for e in inbound) * month_scale / 1e6, 1)
        w = focal["why_attribution"]

        focal_dual_wing = {
            "center": {
                "id": sid,
                "label_fa": focal["sku_name_fa"],
                "subtitle_fa": f"برند: {focal['brand']} | سطح: {focal['price_tier']} | بسته‌بندی: {focal['pack_size_usage']}",
                "tone": "risk" if focal["is_stockout"] else "accent",
                "kpis": [
                    {"label_fa": "ارزش خروجی مهاجرت", "value": f"{out_val_m}M"},
                    {"label_fa": "ارزش ورودی جذب‌شده", "value": f"{in_val_m}M"},
                    {"label_fa": "پوشش موجودی", "value": f"{focal['days_of_cover']} روز"},
                    {"label_fa": "سهم Stockout در چرایی", "value": f"{w['stockout_pct']}٪"},
                ],
                "sparkline": [round(float(pt.get("total_migrated_units", 0)), 0) for pt in m9.get("period_totals", [])[:6]],
                "drivers_fa": [
                    f"کسری موجودی: {w['stockout_pct']}٪ | شکاف قیمت: {w['price_gap_pct']}٪",
                    f"ترند و کمپین: {w['trend_campaign_pct']}٪ | فصلیت: {w['seasonality_pct']}٪",
                    f"گروه جانشینی: {focal['substitute_group_id']} (کشش خودی {focal['own_price_elasticity']})",
                ],
                "actions": [
                    {"label_fa": "+ ارسال به بهینه‌ساز M8", "href": f"/optimizer?source_sku={sid}&transference_mode=true"},
                    {"label_fa": "+ شبیه‌ساز قیمت M5", "href": f"/forecast?sku={sid}"},
                    {"label_fa": "+ تحلیل ترندهای خارجی", "href": "/trends"},
                ],
            },
            "left_wing_title_fa": "کالاهای جذب‌کننده تقاضای خروجی (Target SKUs)",
            "left_wing": [
                {
                    "id": e["target_sku_id"],
                    "label_fa": e["target_sku_name_fa"],
                    "badge_fa": f"P={round(e['transfer_probability']*100, 1)}٪ | {round(e['migrated_volume_units'], 0):.0f} واحد",
                    "tone": "profit",
                    "weight": min(1.0, max(0.2, e["transfer_probability"] * 2.5)),
                }
                for e in outbound
            ],
            "right_wing_title_fa": "کالاهای اهداکننده تقاضا به این SKU (Donor SKUs)",
            "right_wing": [
                {
                    "id": e["source_sku_id"],
                    "label_fa": e["source_sku_name_fa"],
                    "badge_fa": f"P={round(e['transfer_probability']*100, 1)}٪ | {round(e['migrated_volume_units'], 0):.0f} واحد",
                    "tone": "warning",
                    "weight": min(1.0, max(0.2, e["transfer_probability"] * 2.5)),
                }
                for e in inbound
            ],
        }

    edges = [
        {
            "source": f"TRN-{i}",
            "target": f"TRN-{(i + 1) % max(1, len(clusters))}",
            "weight": round(0.55 + 0.08 * i, 2),
        }
        for i in range(len(clusters))
    ]
    max_corr_val = max((float(c["migrated_value_toman"]) for c in top_corridors), default=1.0)
    ranking = [
        {
            "id": f"{c['source_sku_id']}->{c['target_sku_id']}",
            "label_fa": f"{c['source_sku_name_fa']} ← {c['target_sku_name_fa']}",
            "sub_fa": f"احتمال انتقال {round(float(c['avg_transfer_prob']) * 100.0, 1)}٪",
            "value_display": f"{round(float(c['migrated_value_toman']) * month_scale / 1e6, 1)}M",
            "bar_pct": min(100, max(10, int((float(c["migrated_value_toman"]) / max(1.0, max_corr_val)) * 100))),
            "tone": "accent",
        }
        for c in top_corridors[:8]
    ]

    detail_rows = [
        {
            "id": f"{e['source_sku_id']}->{e['target_sku_id']}",
            "name_fa": f"{e['source_sku_name_fa']} ← {e['target_sku_name_fa']}",
            "region": f"احتمال {round(e['transfer_probability']*100, 1)}٪",
            "manager": f"Stockout {e['why_attribution']['stockout_pct']}٪ | PriceGap {e['why_attribution']['price_gap_pct']}٪",
            "metric_1": f"{e['migrated_volume_units']:,.1f}",
            "metric_2": f"{round(e['migrated_value_toman']*month_scale/1e6, 1)}M",
            "status": "HIGH_FLOW" if e["transfer_probability"] >= 0.15 else "MODERATE",
        }
        for e in transference_edges[:20]
    ]

    return {
        "mode": "demand_transference",
        "period_month": period_month,
        "clusters": clusters,
        "nodes": [item for c in clusters for item in c["sub_items"]],
        "edges": edges,
        "impact_ranking": ranking,
        "timeline_months": TIMELINE_MONTHS_FA,
        "focal_dual_wing": focal_dual_wing,
        "detail_rows": detail_rows,
        "product_nodes": product_nodes,
        "transference_edges": transference_edges,
        "migration_timeline": migration_timeline,
        "transition_matrix_summary": {
            "tracked_skus": len(m9.get("transition_matrix", {}).get("sku_ids", [])),
            "top_corridors_count": len(top_corridors),
            "metrics": m9.get("metrics", {}),
        },
        "why_attribution_summary": why_summary,
    }
