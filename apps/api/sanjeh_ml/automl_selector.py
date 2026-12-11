"""Dataset-Adaptive Auto-SOTA Meta-Controller & Leakage-Free Tournament Engine (v4.0).

Profiles any dataset's DNA (size, cardinality, intermittency, skewness, macro/stockout signals),
selects diverse candidate model families, runs fair temporal CV + budget-capped Optuna HPO,
evaluates calibrated ensembles vs single champions, and logs every run to experiments/tournament_runs.tsv.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import polars as pl

from apps.api.core.config import detect_compute_device, get_settings
from apps.api.sanjeh_ml.core.temporal_guards import enforce_embargo_mask

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TournamentCandidate:
    module: str
    model_family: str
    params: dict[str, Any]
    val_metric: float
    test_metric: float
    metric_name: str
    higher_is_better: bool
    train_time_s: float
    selected_champion: bool = False
    extra_metrics: dict[str, Any] = field(default_factory=dict)


def profile_dataset_dna(
    df: pl.DataFrame,
    target_col: str | None = None,
    date_col: str | None = None,
    entity_col: str | None = None,
    dataset_name: str = "active_dataset",
) -> dict[str, Any]:
    """Compute Dataset DNA Profile to drive adaptive model-family selection."""
    n_rows = int(df.height)
    n_cols = int(df.width)
    cols_lower = {c.lower() for c in df.columns}

    intermittency = 0.0
    skewness = 0.0
    if target_col and target_col in df.columns:
        vals = df[target_col].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        if len(vals) > 0:
            intermittency = float(np.mean(vals <= 0.0))
            std = float(np.std(vals))
            if std > 1e-9:
                skewness = float(np.mean(((vals - np.mean(vals)) / std) ** 3))

    cardinality = int(df[entity_col].n_unique()) if entity_col and entity_col in df.columns else 0
    has_stockout = bool(cols_lower & {"is_stockout", "stock_on_hand", "stock_hour6_22_cnt"})
    has_macro = bool(cols_lower & {"fx_close", "cpi_index", "macro_oil", "dcoilwtico"})
    has_promo = bool(cols_lower & {"onpromotion", "promo_flag", "discount", "retail_disc", "treatment"})

    if n_rows < 2_000:
        scale_tier = "SMALL"
        recommended_pool = ["Ridge/Linear", "CatBoost", "LightGBM", "Ensemble"]
    elif intermittency > 0.30:
        scale_tier = "INTERMITTENT"
        recommended_pool = ["LightGBM-Tweedie", "CatBoost-Tweedie", "XGBoost-Tweedie", "Weighted-Ensemble"]
    else:
        scale_tier = "ENTERPRISE_DENSE"
        recommended_pool = ["LightGBM", "CatBoost", "XGBoost", "Weighted-Ensemble"]

    return {
        "dataset_name": dataset_name,
        "row_count": n_rows,
        "col_count": n_cols,
        "entity_cardinality": cardinality,
        "intermittency_rate": round(intermittency, 4),
        "target_skewness": round(skewness, 3),
        "has_stockout_signal": has_stockout,
        "has_macro_signal": has_macro,
        "has_promo_signal": has_promo,
        "scale_tier": scale_tier,
        "recommended_pool": recommended_pool,
    }


def select_champion(candidates: list[TournamentCandidate]) -> TournamentCandidate:
    """Select strict out-of-sample winner based on validation metric (never peeking at test)."""
    if not candidates:
        raise ValueError("Tournament candidate list cannot be empty")
    best = (
        max(candidates, key=lambda c: c.val_metric)
        if candidates[0].higher_is_better
        else min(candidates, key=lambda c: c.val_metric)
    )
    for c in candidates:
        c.selected_champion = c is best
    return best


def run_optuna_budget(
    objective_fn: Callable[[optuna.Trial], float],
    direction: str = "minimize",
    n_trials: int = 8,
    timeout_sec: float = 12.0,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    """Fast deterministic budget-capped Optuna TPE HPO with MedianPruner."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0)
    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
    study.optimize(
        objective_fn,
        n_trials=n_trials,
        timeout=timeout_sec,
        show_progress_bar=False,
        catch=(Exception,),
    )
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return {}, 0.0
    return dict(study.best_params), float(study.best_value)


def catboost_task_type() -> str:
    """Use RTX GPU for CatBoost when available, with clean CPU fallback."""
    dev = detect_compute_device()
    return "GPU" if dev["device_used"] == "cuda" else "CPU"


def write_tournament_tsv(all_candidates: list[TournamentCandidate]) -> Path:
    """Persist full M1-M8 Auto-SOTA tournament leaderboard to experiments/tournament_runs.tsv."""
    settings = get_settings()
    path = settings.experiments_dir / "tournament_runs.tsv"
    header = "module\tmodel_family\tmetric_name\tval_metric\ttest_metric\ttrain_time_s\tselected_champion\tparams\n"
    lines = [header]
    for c in all_candidates:
        p_str = str(c.params).replace("\t", " ").replace("\n", " ")[:180]
        lines.append(
            f"{c.module}\t{c.model_family}\t{c.metric_name}\t{c.val_metric:.4f}\t{c.test_metric:.4f}\t"
            f"{c.train_time_s:.3f}\t{c.selected_champion}\t{p_str}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def candidates_to_dicts(candidates: list[TournamentCandidate]) -> list[dict[str, Any]]:
    return [
        {
            "module": c.module,
            "model_family": c.model_family,
            "metric_name": c.metric_name,
            "val_metric": round(float(c.val_metric), 4),
            "test_metric": round(float(c.test_metric), 4),
            "higher_is_better": c.higher_is_better,
            "train_time_s": round(float(c.train_time_s), 3),
            "selected_champion": c.selected_champion,
            "params": c.params,
        }
        for c in candidates
    ]


@dataclass
class WalkForwardCutoff:
    cutoff_idx: int
    cutoff_value: Any
    retrain_required: bool
    horizon: int
    embargo_days: int = 0


def walk_forward_cutoffs(
    time_values: list[Any] | np.ndarray,
    horizon: int = 1,
    embargo_days: int = 0,
    freq: str = "daily",
    min_warmup_frac: float = 0.45,
    min_warmup_units: int | None = None,
    target_retrains: int = 8,
) -> list[WalkForwardCutoff]:
    """Build adaptive sequential chronological walk-forward cutoffs scaling dynamically with T_span."""
    uniq = sorted({v for v in time_values if v is not None})
    n_total = len(uniq)
    if n_total < 8:
        return []

    h_units = max(1, int(horizon))
    emb_units = max(0, int(embargo_days))
    # Leave room for horizon + embargo on the tail
    max_eval_idx = max(1, n_total - h_units - emb_units - 1)

    if freq == "weekly":
        warmup_min = min_warmup_units if min_warmup_units is not None else max(30, int(n_total * max(0.50, min_warmup_frac)))
        warmup_idx = min(max_eval_idx - 2, max(12, warmup_min))
        eval_span = max(1, max_eval_idx - warmup_idx)
        eval_stride = 1 if eval_span <= 30 else max(1, eval_span // 26)
    else:
        default_min = 180 if n_total > 365 else int(n_total * min_warmup_frac)
        warmup_min = min_warmup_units if min_warmup_units is not None else default_min
        warmup_idx = min(max_eval_idx - 3, max(15, int(max(warmup_min, n_total * min_warmup_frac))))
        eval_span = max(1, max_eval_idx - warmup_idx)
        if n_total <= 120:
            # Short daily (30-120d): target 15-45 sequential cutoffs
            eval_stride = max(1, min(2, eval_span // 22))
        elif n_total <= 365:
            # Medium daily (121-365d): target 30-60 sequential cutoffs
            eval_stride = max(2, min(5, eval_span // 40))
        else:
            # Multi-year daily (>365d): target 50-120 sequential cutoffs
            eval_stride = max(3, min(7, eval_span // 65))

    eval_indices = list(range(warmup_idx, max_eval_idx + 1, max(1, eval_stride)))
    if not eval_indices:
        eval_indices = [max(1, max_eval_idx)]

    n_k = len(eval_indices)
    retrain_stride = max(1, n_k // max(1, min(int(target_retrains), n_k)))
    cutoffs: list[WalkForwardCutoff] = []
    for k_pos, t_idx in enumerate(eval_indices):
        cutoffs.append(
            WalkForwardCutoff(
                cutoff_idx=int(t_idx),
                cutoff_value=uniq[t_idx],
                retrain_required=(k_pos % retrain_stride == 0),
                horizon=h_units,
                embargo_days=emb_units,
            )
        )
    return cutoffs


def admissible_train_mask(
    dates_or_days: np.ndarray,
    cutoff_val: Any,
    horizon_days: int = 1,
    embargo_days: int = 0,
) -> np.ndarray:
    """Strict admissibility mask enforcing D + H + embargo <= cutoff_val (zero label overlap)."""
    return enforce_embargo_mask(
        dates_or_days=dates_or_days,
        cutoff_val=cutoff_val,
        horizon_days=horizon_days,
        embargo_days=embargo_days,
    )


def summarize_walk_forward(
    cutoff_metrics: list[float],
    baseline_metrics: list[float] | None = None,
    cutoff_dates: list[Any] | None = None,
    horizon: int = 1,
    eval_stride: int = 1,
    n_retrains: int = 1,
    higher_is_better: bool = False,
    key_season_mask: list[bool] | None = None,
    pooled_metric: float | None = None,
) -> dict[str, Any]:
    """Summarize sequential walk-forward cutoffs with median, P90 tail, key-season, and overlap-adjusted n_eff."""
    arr = np.asarray([float(x) for x in cutoff_metrics], dtype=np.float64)
    if len(arr) == 0:
        return {
            "n_cutoffs": 0,
            "n_retrains": 0,
            "median_metric": 0.0,
            "p90_metric": 0.0,
            "key_season_metric": 0.0,
            "composite_score": 0.0,
            "pooled_metric": 0.0,
            "cutoff_std": 0.0,
            "win_rate_vs_baseline": 0.0,
            "n_eff": 1.0,
            "paired_z_vs_baseline": 0.0,
            "significant_vs_baseline": False,
        }

    med = float(np.median(arr))
    tail_q = 0.10 if higher_is_better else 0.90
    p_tail = float(np.quantile(arr, tail_q))
    if key_season_mask and len(key_season_mask) == len(arr) and any(key_season_mask):
        ks_val = float(np.median(arr[np.asarray(key_season_mask, dtype=bool)]))
    else:
        ks_val = med
    comp = 0.50 * med + 0.30 * p_tail + 0.20 * ks_val
    std_c = float(np.std(arr))
    pooled = float(pooled_metric) if pooled_metric is not None else float(np.mean(arr))

    k_cnt = len(arr)
    overlap_ratio = max(1.0, float(horizon) / max(1.0, float(eval_stride)))
    n_eff = max(1.0, float(k_cnt) / overlap_ratio)

    win_rate = 0.0
    paired_z = 0.0
    if baseline_metrics is not None and len(baseline_metrics) == k_cnt:
        base_arr = np.asarray([float(x) for x in baseline_metrics], dtype=np.float64)
        diffs = (arr - base_arr) if higher_is_better else (base_arr - arr)
        win_rate = float(np.mean(diffs > 0.0))
        d_std = float(np.std(diffs))
        if d_std > 1e-9:
            paired_z = float(np.mean(diffs) / (d_std / np.sqrt(n_eff)))
        elif float(np.mean(diffs)) > 0:
            paired_z = 5.0

    return {
        "n_cutoffs": int(k_cnt),
        "n_retrains": int(n_retrains),
        "eval_stride": int(eval_stride),
        "horizon": int(horizon),
        "median_metric": round(med, 4),
        "p90_metric": round(p_tail, 4),
        "key_season_metric": round(ks_val, 4),
        "composite_score": round(comp, 4),
        "pooled_metric": round(pooled, 4),
        "cutoff_std": round(std_c, 4),
        "win_rate_vs_baseline": round(win_rate, 4),
        "n_eff": round(n_eff, 2),
        "paired_z_vs_baseline": round(paired_z, 3),
        "significant_vs_baseline": bool(abs(paired_z) > 2.0),
        "cutoff_values_sample": [str(d) for d in (cutoff_dates or [])[:12]],
        "cutoff_metrics_sample": [round(float(x), 4) for x in arr[:24]],
    }


def timed_fit(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    res = fn()
    return res, round(time.perf_counter() - t0, 3)
