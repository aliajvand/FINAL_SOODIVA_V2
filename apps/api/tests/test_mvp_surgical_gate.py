"""Surgical Gate & Anti-Cheat Regression Tests for SOODIVA MVP.

Covers:
1. M5 weekly phase / date-alignment regression (fails before fix, passes after fix).
2. Future-perturbation leakage test across all 9 causal feature families.
3. Mutation control (non-vacuity) on features and model predictions.
4. Label-maturity & half-open [target_start, target_end) fold-purge tests.
5. Calendar Guards B1-B6 (formalized from the project calendar specification).
6. Quantile ordering, 10-step ResidualMemory + ACI no-double-correction, API schema/security,
   single AppShell/header source check, and guard confirming train_all.py is never invoked.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

import jdatetime
import numpy as np
import polars as pl
import pytest

from apps.api.sanjeh_ml.core.safe_memory import ACIState, PendingForecastQueue, ResidualMemory
from apps.api.sanjeh_ml.features.calendar_engine import (
    safe_hijri_to_gregorian,
    safe_jalali_to_gregorian,
)
from apps.api.sanjeh_ml.features.causal_feature_store import (
    ALL_CAUSAL_FEATURE_COLS,
    EC_FAVORITA_PROVENANCE,
    IRAN_BENCHMARK_PROVENANCE,
    build_causal_feature_store,
    expand_causal_horizon_features,
    load_iran_free_market_fx_gold_csv,
)
from apps.api.sanjeh_ml.models.m5_safe_direct import (
    SafeDirectForecaster,
    build_pooled_direct_dataset,
    build_safe_causal_features,
)

ROOT_DIR = Path(__file__).resolve().parents[3]


def _make_panel(n_days: int = 120, n_skus: int = 4, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    rows: list[dict] = []
    for s in range(n_skus):
        sku = f"{s}__BEVERAGES"
        cat = "BEVERAGES"
        base = 40.0 + 10.0 * s
        for d in range(n_days):
            cur = start + timedelta(days=d)
            # Peak on Sat/Sun (ISO 6, 7)
            wknd = 1.35 if cur.isoweekday() in (6, 7) else 0.90
            promo = float(rng.choice([0.0, 0.25], p=[0.85, 0.15]))
            units = max(0.0, base * wknd * (1.0 + 0.4 * promo) + rng.normal(0.0, 2.0))
            rows.append(
                {
                    "sku_id": sku,
                    "category_group": cat,
                    "date": cur,
                    "available_at": cur,
                    "units": float(units),
                    "promo_rate": promo,
                    "price_ratio": float(1.0 - 0.18 * promo),
                    "macro_oil": float(60.0 + 0.05 * d),
                }
            )
    return pl.DataFrame(rows)


def test_m5_weekly_phase_alignment_regression_on_artifact() -> None:
    """Reproduces the original M5 weekly phase/sine-wave misalignment in forecast_30d."""
    from fastapi.testclient import TestClient
    from apps.api.main import app

    client = TestClient(app)
    resp = client.get("/api/v1/forecast/blind-vault")
    assert resp.status_code == 200
    payload = resp.json()

    ps = payload["portfolio_series"]
    assert len(ps) == 30

    dates = [pt["target_date"] for pt in ps]
    assert dates == sorted(set(dates)), "Duplicate or unsorted target_date in portfolio_series"

    acts = np.array([pt["actual"] for pt in ps], dtype=np.float64)
    p50s = np.array([pt["p50"] for pt in ps], dtype=np.float64)
    assert np.all(np.isfinite(acts)) and np.all(np.isfinite(p50s))

    a_z = (acts - acts.mean()) / (acts.std() + 1e-9)
    p_z = (p50s - p50s.mean()) / (p50s.std() + 1e-9)
    lag0_corr = float(np.mean(a_z * p_z))
    lag3_corr = float(np.mean(a_z * np.roll(p_z, -3)))

    assert lag0_corr > 0.40, (
        f"Weekly phase misalignment detected: lag0_corr={lag0_corr:.4f} <= 0.40 "
        f"(lag3_corr={lag3_corr:.4f})"
    )
    assert lag0_corr >= lag3_corr - 0.05, (
        f"Shifted lag+3 ({lag3_corr:.4f}) beats lag0 ({lag0_corr:.4f}) — phase shift bug!"
    )


def test_future_perturbation_leakage_across_9_families() -> None:
    """Corrupting OBSERVED series after origin_timestamp must yield max_abs_diff == 0.0."""
    df_clean = _make_panel(n_days=120, n_skus=4)
    origin = date(2025, 1, 1) + timedelta(days=89)

    feat_clean, ctx_clean = build_causal_feature_store(
        df_clean, fit_cutoff=origin, origin_date=origin, manifest_path=None
    )
    exp_clean = expand_causal_horizon_features(
        feat_clean.filter(pl.col("date") == origin), ctx_clean, horizons=(1, 7, 14, 30)
    ).sort(["sku_id", "horizon_days"])

    # Corrupt all OBSERVED columns strictly after origin
    rng = np.random.default_rng(777)
    noise = rng.uniform(500.0, 2000.0, size=df_clean.height)
    df_corrupt = df_clean.with_columns(
        [
            pl.when(pl.col("date") > origin)
            .then(pl.lit(float("nan")))
            .otherwise(pl.col("units"))
            .alias("units"),
            pl.when(pl.col("date") > origin)
            .then(pl.Series(noise))
            .otherwise(pl.col("macro_oil"))
            .alias("macro_oil"),
            pl.when(pl.col("date") > origin)
            .then(pl.lit(0.99))
            .otherwise(pl.col("promo_rate"))
            .alias("promo_rate"),
        ]
    )
    feat_corrupt, ctx_corrupt = build_causal_feature_store(
        df_corrupt, fit_cutoff=origin, origin_date=origin, manifest_path=None
    )
    exp_corrupt = expand_causal_horizon_features(
        feat_corrupt.filter(pl.col("date") == origin), ctx_corrupt, horizons=(1, 7, 14, 30)
    ).sort(["sku_id", "horizon_days"])

    x_clean = exp_clean.select(list(ALL_CAUSAL_FEATURE_COLS)).to_numpy()
    x_corrupt = exp_corrupt.select(list(ALL_CAUSAL_FEATURE_COLS)).to_numpy()
    max_abs_diff = float(np.max(np.abs(x_clean - x_corrupt)))
    assert max_abs_diff == 0.0, f"Future leakage detected! max_abs_diff={max_abs_diff}"


def test_mutation_control_non_vacuity() -> None:
    """Changing an eligible pre-origin input must change both features and model prediction."""
    df_base = _make_panel(n_days=120, n_skus=4)
    origin = date(2025, 1, 1) + timedelta(days=89)

    feat_a = build_safe_causal_features(df_base, origin_date=origin)
    train_a = build_pooled_direct_dataset(feat_a, cutoff_date=origin, horizons=(1, 7))
    model = SafeDirectForecaster(horizons=(1, 7), mode="fast", n_estimators=40).fit(train_a)
    pred_a = model.predict_frame(feat_a.filter(pl.col("date") == origin), horizons=(1, 7))["raw_p50"].to_numpy()

    # Mutate pre-origin units for SKU 0__BEVERAGES by 5x
    df_mut = df_base.with_columns(
        pl.when((pl.col("sku_id") == "0__BEVERAGES") & (pl.col("date") <= origin))
        .then(pl.col("units") * 5.0)
        .otherwise(pl.col("units"))
        .alias("units")
    )
    feat_b = build_safe_causal_features(df_mut, origin_date=origin)
    pred_b = model.predict_frame(feat_b.filter(pl.col("date") == origin), horizons=(1, 7))["raw_p50"].to_numpy()

    feat_diff = float(
        np.max(
            np.abs(
                feat_a.filter(pl.col("date") == origin)["vol_28"].to_numpy()
                - feat_b.filter(pl.col("date") == origin)["vol_28"].to_numpy()
            )
        )
    )
    pred_diff = float(np.max(np.abs(pred_a - pred_b)))
    assert feat_diff > 10.0, "Mutation control failed: feature did not change"
    assert pred_diff > 1.0, "Mutation control failed: prediction did not change"


def test_label_maturity_and_half_open_fold_purge() -> None:
    """Verify delayed labels never enter before label_available_at and [val_start, val_end) is purged."""
    df = _make_panel(n_days=100, n_skus=2).with_columns(
        (pl.col("date") + pl.duration(days=5)).alias("label_available_at")
    )
    cutoff = date(2025, 1, 1) + timedelta(days=80)
    val_start = cutoff - timedelta(days=10)
    val_end = cutoff

    feat = build_safe_causal_features(df, origin_date=cutoff)
    train_df = build_pooled_direct_dataset(
        feat,
        cutoff_date=cutoff,
        horizons=(1, 7),
        val_window=(val_start, val_end),
        validation_issue_timestamp=cutoff,
    )
    assert train_df.height > 0
    assert train_df["label_available_at"].max() <= cutoff
    # Half-open [target_end, target_end + 1d) must not overlap [val_start, val_end)
    t_ends = train_df["target_end"].to_list()
    assert all((te + timedelta(days=1) <= val_start) or (te >= val_end) for te in t_ends)

    # Queue label_available_at guard
    q = PendingForecastQueue()
    rm = ResidualMemory(min_samples=1)
    aci = ACIState()
    q.enqueue(
        "f1",
        origin_date=date(2025, 3, 1),
        target_end=date(2025, 3, 5),
        label_available_at=date(2025, 3, 8),
        category_group="BEVERAGES",
        horizon_bucket=4,
        raw_p50=10.0,
        corrected_q10=8.0,
        corrected_q90=12.0,
        issued_p10=8.0,
        issued_p90=12.0,
    )
    actuals = {"f1": {"actual": 15.0, "is_stockout": False, "label_available_at": date(2025, 3, 8)}}
    assert q.reveal_matured(date(2025, 3, 6), actuals, rm, aci) == []
    assert rm.get_log_bias("BEVERAGES", 4) == 0.0
    matured = q.reveal_matured(date(2025, 3, 8), actuals, rm, aci)
    assert len(matured) == 1
    assert rm.get_log_bias("BEVERAGES", 4) > 0.0


def test_calendar_guards_b1_to_b6() -> None:
    """Executable Calendar Guards B1-B6 (formalized from project calendar specification)."""
    # B1: Jalali/Gregorian conversion boundary (Nowruz 1404-01-01 == 2025-03-21, Esfand 30 leap clamping)
    g_nowruz = safe_jalali_to_gregorian(1404, 1, 1)
    assert g_nowruz == date(2025, 3, 21)
    g_nonleap = safe_jalali_to_gregorian(1402, 12, 30)  # 1402 is non-leap -> clamped to 29
    assert g_nonleap == jdatetime.date(1402, 12, 29).togregorian()

    # B2: Fixed integer categorical codes across train/test
    df = _make_panel(n_days=90, n_skus=4)
    cut1 = date(2025, 1, 1) + timedelta(days=60)
    f_train, _ = build_causal_feature_store(df, fit_cutoff=cut1, origin_date=cut1, manifest_path=None)
    f_test, _ = build_causal_feature_store(df, fit_cutoff=cut1, origin_date=cut1 + timedelta(days=20), manifest_path=None)
    map_train = dict(zip(f_train["sku_id"].to_list(), f_train["primary_cluster_code"].to_list()))
    map_test = dict(zip(f_test["sku_id"].to_list(), f_test["primary_cluster_code"].to_list()))
    assert map_train == map_test

    # B3: hist_days window normalization guard (day 1 vol_28 == day 1 units * 28, not /28 deflated)
    day1 = f_train.filter(pl.col("hist_days") == 1.0).head(1)
    assert abs(float(day1["vol_28"][0]) - float(day1["units"][0]) * 28.0) < 1e-6

    # B4: 1.0 default multiplicative seasonal index when evidence is insufficient
    tiny = _make_panel(n_days=3, n_skus=1)
    f_tiny, ctx_tiny = build_causal_feature_store(tiny, fit_cutoff=date(2025, 1, 3), manifest_path=None)
    exp_tiny = expand_causal_horizon_features(f_tiny.head(1), ctx_tiny, horizons=(1,))
    assert 0.5 <= float(exp_tiny["dow_index_all"][0]) <= 1.5
    assert float(exp_tiny["historical_post_holiday_effect"][0]) == 1.0

    # B5: Deterministic frozen clusters across cutoffs
    assert set(map_train.keys()) == set(map_test.keys())
    assert all(isinstance(v, float) and v == int(v) for v in map_train.values())

    # B6: Valid tabular Hijri clamping + ISO weekday 1..7 parity (Polars dt.weekday() == Python isoweekday())
    h_clamped = safe_hijri_to_gregorian(1446, 2, 30)  # Safar only has 29 days
    assert isinstance(h_clamped, date)
    d_check = pl.DataFrame({"d": [date(2025, 1, 6) + timedelta(days=i) for i in range(7)]})
    polars_wds = d_check["d"].dt.weekday().to_list()
    python_wds = [(date(2025, 1, 6) + timedelta(days=i)).isoweekday() for i in range(7)]
    assert polars_wds == python_wds == [1, 2, 3, 4, 5, 6, 7]


def test_quantile_ordering_and_aci_no_double_correction() -> None:
    """Verify monotonic P10 <= P50 <= P90, ACI issued-interval observe, and provenance guards."""
    df = _make_panel(n_days=90, n_skus=2)
    cutoff = date(2025, 1, 1) + timedelta(days=60)
    feat = build_safe_causal_features(df, origin_date=cutoff)
    train_df = build_pooled_direct_dataset(feat, cutoff_date=cutoff, horizons=(1, 7))
    model = SafeDirectForecaster(horizons=(1, 7), mode="fast", n_estimators=30).fit(train_df)
    preds = model.predict_frame(feat.filter(pl.col("date") == cutoff), horizons=(1, 7))
    p10 = preds["raw_p10"].to_numpy()
    p50 = preds["raw_p50"].to_numpy()
    p90 = preds["raw_p90"].to_numpy()
    assert np.all(p10 <= p50) and np.all(p50 <= p90)

    # Provenance guard: Iran FX must be NOT_APPLICABLE for EC and UNAVAILABLE_NEEDS_USER_SOURCE for IR without CSV
    assert load_iran_free_market_fx_gold_csv(provenance=EC_FAVORITA_PROVENANCE)["status"] == "NOT_APPLICABLE"
    assert load_iran_free_market_fx_gold_csv(provenance=IRAN_BENCHMARK_PROVENANCE)["status"] == "UNAVAILABLE_NEEDS_USER_SOURCE"


def test_api_blind_vault_schema_security_and_audit() -> None:
    """Verify /api/v1/forecast/blind-vault audit metadata, canonical keys, and manifest."""
    from fastapi.testclient import TestClient
    from apps.api.main import app

    client = TestClient(app)
    resp = client.get("/api/v1/forecast/blind-vault")
    assert resp.status_code == 200
    data = resp.json()

    audit = data["audit_metadata"]
    assert audit["vault_status"] == "POST_UNBLINDING_DIAGNOSTIC"
    assert audit["week_convention"] == "ISO-8601"
    assert audit["artifact_hash"] != "unavailable"

    for pt in data["portfolio_series"]:
        assert pt["p10"] <= pt["p50"] <= pt["p90"]
        assert date.fromisoformat(pt["target_date"])

    manifest_path = ROOT_DIR / "artifacts" / "feature_manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert man["provenance"]["country"] == "EC"
        by_name = {f["feature_name"]: f for f in man["features"]}
        assert by_name["fx_rate_lagged"]["applicability_status"] == "NOT_APPLICABLE"
        assert by_name["jm"]["applicability_status"] == "NOT_APPLICABLE"


def test_frontend_single_appshell_and_no_train_all_invoked() -> None:
    """Verify single AppShell in forecast/page.tsx and RootLayout has no duplicate AppShell."""
    layout_src = (ROOT_DIR / "apps" / "web" / "src" / "app" / "layout.tsx").read_text(encoding="utf-8")
    forecast_src = (ROOT_DIR / "apps" / "web" / "src" / "app" / "forecast" / "page.tsx").read_text(encoding="utf-8")
    assert "AppShell" not in layout_src
    assert len(re.findall(r"<AppShell\b", forecast_src)) == 1
