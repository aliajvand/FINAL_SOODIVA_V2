"""Fast synthetic unit tests for Chunk 1: hardware_accel & safe_memory."""

from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import pytest

from sanjeh_ml.core.hardware_accel import (
    detect_compute_backend,
    get_catboost_params,
    get_lgbm_params,
    get_xgboost_params,
)
from sanjeh_ml.core.safe_memory import (
    ACIState,
    DAYS_PER_MONTH,
    PendingForecastQueue,
    ResidualMemory,
    apply_memory_weights,
    assert_causal_availability,
)


def test_hardware_accel_backends_and_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANJEH_DEVICE", "auto")
    monkeypatch.setenv("SANJEH_DETERMINISM_MODE", "fast")
    backend = detect_compute_backend()
    assert backend["device"] in {"cpu", "gpu"}
    assert backend["mode"] == "fast"
    assert isinstance(backend["cuda_available"], bool)

    lgbm_fast = get_lgbm_params(alpha=0.5, mode="fast")
    assert lgbm_fast["objective"] == "quantile"
    assert lgbm_fast["alpha"] == pytest.approx(0.5)
    assert lgbm_fast["num_threads"] == 4

    lgbm_strict = get_lgbm_params(alpha=0.9, mode="strict")
    assert lgbm_strict["device"] == "cpu"
    assert lgbm_strict["num_threads"] == 1
    assert lgbm_strict["deterministic"] is True
    assert lgbm_strict["force_row_wise"] is True

    monkeypatch.setenv("SANJEH_DEVICE", "cpu")
    cb_cpu = get_catboost_params(mode="fast")
    assert cb_cpu["task_type"] == "CPU"
    assert cb_cpu["thread_count"] == 4

    cb_strict = get_catboost_params(mode="strict")
    assert cb_strict["task_type"] == "CPU"
    assert cb_strict["thread_count"] == 1

    xgb_cpu = get_xgboost_params(mode="fast")
    assert xgb_cpu["device"] == "cpu"
    assert xgb_cpu["tree_method"] == "hist"
    assert xgb_cpu["n_jobs"] == 4

    xgb_strict = get_xgboost_params(mode="strict")
    assert xgb_strict["n_jobs"] == 1


def test_apply_memory_weights_decay_salience_and_causal_guard() -> None:
    cutoff = date(2026, 7, 1)
    half_life_days_fast = int(round(6.0 * DAYS_PER_MONTH))
    d_recent = cutoff
    d_half_fast = cutoff - timedelta(days=half_life_days_fast)

    df = pl.DataFrame(
        {
            "date": [d_recent, d_half_fast, d_recent, d_recent],
            "category_group": ["fast_moving", "fast_moving", "standard", "seasonal"],
            "quality_weight": [1.0, 1.0, 1.0, 1.0],
            "salience_ex_ante": [0.0, 0.0, 10.0, 0.0],  # 1 + 0.5*10 = 6.0 -> clipped at 3.0
            "available_at": [d_recent, d_half_fast, d_recent, d_recent],
        }
    )

    weighted = apply_memory_weights(df, cutoff_date=cutoff, alpha=0.5)
    weights = weighted["sample_weight"].to_numpy()
    assert float(np.mean(weights)) == pytest.approx(1.0, rel=1e-6)

    # Row 1 is ~1 half-life older than row 0 for fast_moving -> ~0.5x weight
    assert weights[1] / weights[0] == pytest.approx(0.5, abs=0.02)
    # Row 2 has salience clipped at 3.0x compared to row 0 (same date, salience=0)
    assert weights[2] / weights[0] == pytest.approx(3.0, rel=1e-6)

    # Causal availability violation via explicit available_at
    leaky_df = pl.DataFrame(
        {
            "date": [cutoff],
            "available_at": [cutoff + timedelta(days=1)],
        }
    )
    with pytest.raises(ValueError, match="Causal availability violation"):
        assert_causal_availability(leaky_df, origin_date=cutoff)

    # Causal availability violation via availability_lag_days fallback
    lag_df = pl.DataFrame({"date": [cutoff]})
    with pytest.raises(ValueError, match="Causal availability violation"):
        assert_causal_availability(lag_df, origin_date=cutoff, availability_lag_days=1)


def test_residual_memory_monotonic_convergence_and_stockout_skip() -> None:
    mem = ResidualMemory(ewma_alpha=0.3, max_horizon_days=30)
    raw_p50 = 10.0
    actual = 20.0
    target_bias = math.log1p(actual) - math.log1p(raw_p50)

    biases = []
    for _ in range(15):
        b = mem.update("fast_moving", 7, actual=actual, raw_p50=raw_p50, is_stockout=False)
        biases.append(b)

    # Strictly monotonic convergence toward target_bias without oscillation
    assert all(biases[i] < biases[i + 1] for i in range(len(biases) - 1))
    assert biases[-1] <= target_bias
    assert biases[-1] == pytest.approx(target_bias, abs=0.01)

    # Stockout-censored observations must not alter state
    before_stockout = mem.get_log_bias("fast_moving", 7)
    mem.update("fast_moving", 7, actual=0.0, raw_p50=raw_p50, is_stockout=True)
    assert mem.get_log_bias("fast_moving", 7) == pytest.approx(before_stockout)

    # Long horizons (> 30d) remain inactive
    mem.update("fast_moving", 45, actual=actual, raw_p50=raw_p50, is_stockout=False)
    assert mem.get_log_bias("fast_moving", 45) == 0.0
    assert mem.adjust("fast_moving", 45, raw_p50=raw_p50) == pytest.approx(raw_p50)


def test_aci_state_asymmetric_alphas_and_non_crossing() -> None:
    aci = ACIState(target_alpha_l=0.10, target_alpha_u=0.10, gamma=0.05)

    # Repeated upper-tail misses only -> alpha_u decreases while alpha_l increases
    for _ in range(5):
        aci.observe(
            "standard",
            14,
            actual=35.0,
            corrected_q10=10.0,
            corrected_q90=20.0,
            is_stockout=False,
        )

    alpha_l, alpha_u = aci.get_alphas("standard", 14)
    assert alpha_l > 0.10
    assert alpha_u < 0.10

    # Stockout must be ignored
    aci.observe("standard", 14, actual=0.0, corrected_q10=10.0, corrected_q90=20.0, is_stockout=True)
    assert aci.get_alphas("standard", 14) == (alpha_l, alpha_u)

    # Crossing raw inputs must still produce p10 <= p50 <= p90
    p10, p50, p90 = aci.bounds("standard", 14, corrected_q10=25.0, corrected_p50=15.0, corrected_q90=12.0)
    assert p10 <= p50 <= p90


def test_pending_forecast_queue_delayed_maturation() -> None:
    queue = PendingForecastQueue()
    mem = ResidualMemory(ewma_alpha=0.5, max_horizon_days=30)
    aci = ACIState()

    origin = date(2026, 5, 1)
    target_30d = origin + timedelta(days=30)

    queue.enqueue(
        forecast_id="f_30d",
        origin_date=origin,
        target_end=target_30d,
        category_group="standard",
        horizon_bucket=30,
        raw_p50=10.0,
        corrected_q10=8.0,
        corrected_q90=12.0,
        issued_p10=8.0,
        issued_p90=12.0,
    )

    actuals = {"f_30d": {"actual": 20.0, "is_stockout": False}}

    # Before origin + 30d: must NOT reveal
    early = queue.reveal_matured(
        current_origin=origin + timedelta(days=29),
        actuals_map=actuals,
        residual_memory=mem,
        aci_state=aci,
    )
    assert early == []
    assert len(queue) == 1
    assert mem.get_log_bias("standard", 30) == 0.0

    # On target_end <= current_origin: must reveal and update memory + ACI
    matured = queue.reveal_matured(
        current_origin=target_30d,
        actuals_map=actuals,
        residual_memory=mem,
        aci_state=aci,
    )
    assert len(matured) == 1
    assert matured[0].forecast_id == "f_30d"
    assert len(queue) == 0
    assert mem.get_log_bias("standard", 30) > 0.0
    assert aci.get_alphas("standard", 30)[1] < 0.10
