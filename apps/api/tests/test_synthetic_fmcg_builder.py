"""Strict Pandera, Zero-NaN, Lunar-Shift, and M9 Why-Attribution tests for Iran 36m FMCG Benchmark (P08)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.data_fabric.synthetic_fmcg_builder import (
    build_iran_36m_fmcg_benchmark,
    validate_all_tables,
)


@pytest.fixture(scope="module")
def generated_benchmark() -> dict:
    return build_iran_36m_fmcg_benchmark(seed=42, write_parquet=True)


def test_p08_determinism_seed_controlled(generated_benchmark: dict) -> None:
    run_a = generated_benchmark["tables"]
    run_b = build_iran_36m_fmcg_benchmark(
        seed=42,
        months=36,
        n_skus=500,
        n_outlets=120,
        n_regions=8,
        write_parquet=False,
    )["tables"]
    for name in run_a:
        assert run_a[name].equals(run_b[name]), f"Non-deterministic output in {name}"


def test_p08_dimensions_and_36m_jalali_continuity(generated_benchmark: dict) -> None:
    tables = generated_benchmark["tables"]
    assert tables["dim_products"].height == 500
    assert tables["dim_outlets"].height == 120
    assert tables["dim_outlets"]["region_id"].n_unique() == 8
    assert tables["dim_calendar_macro"].height == 1096  # 1401 (365) + 1402 (365) + 1403 leap (366)

    cal = tables["dim_calendar_macro"].sort("cal_date")
    assert cal["jalali_year"].min() == 1401
    assert cal["jalali_year"].max() == 1403
    diffs = cal.select((pl.col("cal_date").diff().dt.total_days()).alias("d")).drop_nulls()
    assert (diffs["d"] == 1).all(), "Calendar dates must be contiguous with 1-day spacing"

    panel = tables["fact_fmcg_panel"]
    assert panel["sku_id"].n_unique() == 500
    assert panel["outlet_id"].n_unique() == 120
    assert panel["region_id"].n_unique() == 8
    assert panel.select(["jalali_year", "jalali_month"]).unique().height == 36
    assert panel.unique(subset=["cal_date", "outlet_id", "sku_id"]).height == panel.height


def test_p08_zero_nulls_zero_nan_zero_inf(generated_benchmark: dict) -> None:
    tables = validate_all_tables(generated_benchmark["tables"])
    for name, df in tables.items():
        assert df.null_count().select(pl.sum_horizontal(pl.all())).item() == 0, f"Nulls found in {name}"
        float_cols = [c for c, dt in df.schema.items() if dt in (pl.Float32, pl.Float64)]
        for col in float_cols:
            assert not df[col].is_nan().any(), f"NaN found in {name}.{col}"
            assert not df[col].is_infinite().any(), f"Inf found in {name}.{col}"


def test_p08_hijri_11_day_shift_and_jalali_peaks(generated_benchmark: dict) -> None:
    cal = generated_benchmark["tables"]["dim_calendar_macro"]
    assert cal.filter(pl.col("is_nowruz_season")).height >= 39
    assert cal.filter(pl.col("is_yalda")).height >= 6
    assert cal.filter(pl.col("is_muharram_peak")).height >= 36

    ramadan_starts = generated_benchmark["ramadan_day1_shifts"]
    assert len(ramadan_starts) >= 3
    # Verify Ramadan shifts earlier in Gregorian day-of-year across consecutive Hijri years
    for idx in range(1, len(ramadan_starts)):
        prev_d = ramadan_starts[idx - 1]["cal_date"]
        curr_d = ramadan_starts[idx]["cal_date"]
        gap_days = (curr_d - prev_d).days
        assert 353 <= gap_days <= 356, f"Expected Hijri year ~354d (~11d solar shift), got {gap_days}"


def test_p08_check_maturities_stockouts_rejected_orders_and_fad(generated_benchmark: dict) -> None:
    panel = generated_benchmark["tables"]["fact_fmcg_panel"]
    assert panel["check_maturity_days"].min() >= 15
    assert panel["check_maturity_days"].max() <= 90

    stockouts = panel.filter(pl.col("is_stockout"))
    assert stockouts.height > 0
    assert (stockouts["true_unconstrained_demand_qty"] > stockouts["observed_qty"]).all()
    assert (stockouts["rejected_visitor_orders_qty"] > 0).all()

    fad_rows = panel.filter(pl.col("is_fad_window"))
    non_fad_rows = panel.filter(~pl.col("is_fad_window"))
    assert fad_rows.height > 0
    assert (fad_rows["fad_spike_qty"] > 0).all()
    assert (non_fad_rows["fad_spike_qty"] == 0.0).all()

    # Replacement cost reflects inflation trend from year 1401 to 1403
    mean_1401 = panel.filter(pl.col("jalali_year") == 1401)["daily_replacement_cost"].mean()
    mean_1403 = panel.filter(pl.col("jalali_year") == 1403)["daily_replacement_cost"].mean()
    assert mean_1403 > mean_1401 * 1.4


def test_p08_m9_demand_transference_why_attribution_100pct(generated_benchmark: dict) -> None:
    trn = generated_benchmark["tables"]["fact_transference_events"]
    assert trn.height == 12_000
    assert (trn["source_sku_id"] != trn["target_sku_id"]).all()

    total_share = trn.select(
        (
            pl.col("stockout_pct")
            + pl.col("price_gap_pct")
            + pl.col("trend_campaign_pct")
            + pl.col("seasonality_pct")
        ).alias("sum_pct")
    )
    assert ((total_share["sum_pct"] - 100.0).abs() <= 1e-4).all()
    assert trn["dominant_driver"].n_unique() == 4


def test_p08_parquet_artifacts_persisted_and_reloadable(generated_benchmark: dict) -> None:
    out_dir = Path(get_settings().root_dir) / "data" / "processed" / "benchmark_iran_36m"
    expected = [
        "dim_products.parquet",
        "dim_outlets.parquet",
        "dim_calendar_macro.parquet",
        "fact_fmcg_panel.parquet",
        "fact_transference_events.parquet",
        "metadata.json",
    ]
    for fname in expected:
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["months"] == 36
    assert meta["pandera_validated"] is True
    assert meta["row_counts"]["fact_fmcg_panel"] == 360_000

    reloaded = {
        name.replace(".parquet", ""): pl.read_parquet(out_dir / name)
        for name in expected
        if name.endswith(".parquet")
    }
    validate_all_tables(reloaded)
