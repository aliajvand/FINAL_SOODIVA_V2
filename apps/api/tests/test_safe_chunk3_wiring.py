"""Fast wiring tests for Chunk 3: Safe Engine Routing & M4/M5/M1 Speedup."""

from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import pytest

from apps.api.sanjeh_ml.models.m1_segmentation import get_m1_engine_config
from apps.api.sanjeh_ml.models.m4_silent_churn import get_m4_engine_config
from apps.api.sanjeh_ml.models.m5_probabilistic_forecast import run_m5_pipeline
from apps.api.sanjeh_ml.models.m5_safe_direct import run_m5_safe_pipeline


def _make_small_panel(n_days: int = 90, n_skus: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    start = date(2026, 1, 1)
    rows = []
    for s in range(n_skus):
        sku = f"SKU_{s}"
        for d in range(n_days):
            cur = start + timedelta(days=d)
            rows.append(
                {
                    "sku_id": sku,
                    "category_group": "standard",
                    "date": cur,
                    "available_at": cur,
                    "units": float(max(1.0, 15.0 + s * 3.0 + rng.normal(0.0, 1.0))),
                    "promo_rate": 0.0,
                    "price_ratio": 1.0,
                    "macro_oil": 70.0 + 0.02 * d,
                    "is_stockout": False,
                }
            )
    return pl.DataFrame(rows)


def test_run_m5_safe_pipeline_schema_and_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SANJEH_RUN_OPTUNA", raising=False)
    panel = _make_small_panel(n_days=90, n_skus=4)

    t0 = time.perf_counter()
    out = run_m5_safe_pipeline(panel_df=panel, mode="fast")
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0
    assert out["engine"] == "safe"
    assert out["optuna_enabled"] is False
    assert os.environ.get("SANJEH_RUN_OPTUNA") == "0"
    for key in (
        "sku_profiles",
        "wape",
        "bias",
        "cqr_coverage",
        "static_blind_vault",
        "prequential_replay",
        "metrics",
    ):
        assert key in out
    assert len(out["sku_profiles"]) == 4


def test_safe_engine_routing_and_optuna_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANJEH_ENGINE", "safe")
    monkeypatch.delenv("SANJEH_RUN_OPTUNA", raising=False)

    panel = _make_small_panel(n_days=90, n_skus=4)
    m5_routed = run_m5_pipeline(panel_override=panel)
    assert m5_routed["engine"] == "safe"
    assert os.environ.get("SANJEH_RUN_OPTUNA") == "0"

    m4_cfg = get_m4_engine_config(mode="fast")
    assert m4_cfg["engine"] == "safe"
    assert m4_cfg["skip_optuna"] is True
    assert m4_cfg["prune_slow_candidates"] is True
    assert m4_cfg["lgbm_params"]["num_threads"] == 4
    assert m4_cfg["xgb_params"].get("n_jobs", 4) in (1, 4)

    m1_cfg = get_m1_engine_config(mode="strict")
    assert m1_cfg["engine"] == "safe"
    assert m1_cfg["skip_optuna"] is True
    assert m1_cfg["prune_redundant_manifolds"] is True
    assert m1_cfg["lgbm_params"]["num_threads"] == 1


def test_legacy_engine_remains_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SANJEH_ENGINE", raising=False)

    m4_cfg = get_m4_engine_config()
    assert m4_cfg["engine"] == "legacy"
    assert m4_cfg["skip_optuna"] is False
    assert m4_cfg["prune_slow_candidates"] is False

    m1_cfg = get_m1_engine_config()
    assert m1_cfg["engine"] == "legacy"
    assert m1_cfg["skip_optuna"] is False
    assert m1_cfg["prune_redundant_manifolds"] is False
