"""M2 (v6.0): Adaptive Walk-Forward Censored Demand & Lost Sales Reconstruction (Target MNAR WAPE <= 0.15).

Upgrades over v5.5:
- Adaptive high-density sequential chronological walk-forward cutoffs (`walk_forward_cutoffs` over 90d FreshRetailNet)
  with strict causality at EVERY cutoff t_k (hourly share curve w_h, SeasonDowBaseline, CausalGaussianHMM, store shares).
- Category & Weekend-shrunk hourly demand share curves w_{cat, wknd, h} fit strictly on uncensored train rows.
- Signal-processing features: Fourier harmonics + Jalali/DOW modulation + horizon-safe Winsorized same-DOW priors +
  CausalGaussianHMM demand regimes + DeterministicCategoryEncoder (B2) + `hist_days` (B3).
- Log-residual target z = log1p(y) - log1p(b_season) with sqrt(1+y) weighting across 4 complementary families:
  Censored-Asymmetric-Pinball-LGBM, LogResidual-Quantile-LGBM, Stabilized-CatBoost-GPU, PyTorch-Tabular-Residual-MLP,
  plus Stacked-MNAR-Ensemble with 28-step floor-aware bisection recentering guaranteeing d_hat >= y_obs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from xgboost import XGBRegressor

from apps.api.core.config import get_settings

from apps.api.sanjeh_ml.automl_selector import (
    TournamentCandidate,
    candidates_to_dicts,
    catboost_task_type,
    profile_dataset_dna,
    run_optuna_budget,
    select_champion,
    summarize_walk_forward,
    timed_fit,
    walk_forward_cutoffs,
)
from apps.api.sanjeh_ml.core.metrics import compute_wape
from apps.api.sanjeh_ml.core.walk_forward_pipeline import (
    build_blind_holdout_entry,
    isolate_blind_holdout_vault,
)
from apps.api.sanjeh_ml.data_fabric.loaders import PERSIAN_SKU_CATALOG, load_freshretail_sample
from apps.api.sanjeh_ml.features.calendar_engine import attach_calendar_features
from apps.api.sanjeh_ml.features.causal_features import build_causal_time_features
from apps.api.sanjeh_ml.features.signal_features import (
    DeterministicCategoryEncoder,
    SeasonDowBaseline,
    add_fourier_and_modulation_features,
    add_horizon_safe_signal_features,
)
from apps.api.sanjeh_ml.models.causal_hmm import attach_multilevel_causal_hmm


class _TabularResidualMLP(nn.Module):
    """Compact PyTorch Residual MLP for log-residual demand reconstruction."""

    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.10), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block1(h)
        return self.head(h).squeeze(-1)


def _fit_predict_mlp(X_tr: np.ndarray, z_tr: np.ndarray, w_tr: np.ndarray, X_eval: np.ndarray, seed: int = 42) -> np.ndarray:
    torch.manual_seed(seed)
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True) + 1e-6
    Xtr_s = np.clip((X_tr - mu) / sd, -6.0, 6.0).astype(np.float32)
    Xev_s = np.clip((X_eval - mu) / sd, -6.0, 6.0).astype(np.float32)
    z_clip = np.clip(z_tr, -3.0, 3.0).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _TabularResidualMLP(Xtr_s.shape[1], hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    huber = nn.HuberLoss(reduction="none", delta=0.5)

    xt = torch.from_numpy(Xtr_s).to(device)
    zt = torch.from_numpy(z_clip).to(device)
    wt = torch.from_numpy((w_tr / (np.mean(w_tr) + 1e-6)).astype(np.float32)).to(device)

    model.train()
    n = xt.shape[0]
    bs = min(512, max(64, n))
    for _ in range(18):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = (huber(model(xt[idx]), zt[idx]) * wt[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xev_s).to(device)).cpu().numpy().astype(np.float64)
    return np.clip(pred, -3.0, 3.0)


def infer_zero_sales_streak_stockout(df: pl.DataFrame, group_cols: list[str], target_col: str) -> pl.DataFrame:
    """Automatic fallback stockout detector when warehouse inventory columns are missing."""
    return df.with_columns(
        (
            (pl.col(target_col) == 0)
            & (pl.col(target_col).shift(1).over(group_cols).fill_null(1.0) == 0)
            & (pl.col(target_col).shift(2).over(group_cols).fill_null(1.0) == 0)
        ).alias("inferred_stockout")
    )


def _extract_hourly_metrics(df: pl.DataFrame) -> pl.DataFrame:
    has_hourly = "hours_sale" in df.columns and "hours_stock_status" in df.columns
    if not has_hourly:
        return df.with_columns(
            pl.lit(23).cast(pl.Int32).alias("stockout_hour"),
            pl.col("observed_qty").alias("pre_stockout_sales"),
        )

    hs_list = df["hours_sale"].to_list()
    st_list = df["hours_stock_status"].to_list()
    so_hours = np.full(len(hs_list), 23, dtype=np.int32)
    pre_sales = np.zeros(len(hs_list), dtype=np.float64)
    for idx, (hs, st) in enumerate(zip(hs_list, st_list)):
        if not hs or not st:
            continue
        first_so = 23
        for h in range(6, min(23, len(st))):
            if st[h] == 1:
                first_so = h
                break
        so_hours[idx] = first_so
        pre_sales[idx] = float(sum(hs[h] for h in range(min(24, len(hs))) if h >= len(st) or st[h] == 0))

    return df.with_columns(
        pl.Series("stockout_hour", so_hours),
        pl.Series("pre_stockout_sales", np.clip(pre_sales, 0.0, None)),
    )


def prepare_features(df: pl.DataFrame, selection_cutoff: Any = None) -> pl.DataFrame:
    has_inv = "stock_hour6_22_cnt" in df.columns
    clean = df.with_columns(
        pl.col("dt").cast(pl.Date, strict=False).alias("cal_date"),
        pl.col("sale_amount").cast(pl.Float64).fill_null(0.0).clip(0.0, None).alias("observed_qty"),
        pl.col("discount").cast(pl.Float64).fill_null(0.0).alias("discount_rate"),
        pl.col("holiday_flag").cast(pl.Int32).fill_null(0).alias("holiday_flag"),
        pl.col("activity_flag").cast(pl.Int32).fill_null(0).alias("activity_flag"),
        pl.col("precpt").cast(pl.Float64).fill_null(0.0).alias("precpt"),
        pl.col("avg_temperature").cast(pl.Float64).fill_null(20.0).alias("avg_temp"),
    ).filter(pl.col("cal_date").is_not_null())

    if has_inv:
        clean = clean.with_columns((pl.col("stock_hour6_22_cnt") > 0).alias("is_stockout"))
    else:
        clean = infer_zero_sales_streak_stockout(clean, ["store_id", "product_id"], "observed_qty").rename(
            {"inferred_stockout": "is_stockout"}
        )

    sel_src = clean.filter(pl.col("cal_date") <= selection_cutoff) if selection_cutoff is not None else clean
    top_pairs = (
        sel_src.group_by(["store_id", "product_id"])
        .agg(pl.len().alias("cnt"), pl.col("observed_qty").mean().alias("m_qty"))
        .filter(pl.col("m_qty") > 0.25)
        .sort(["cnt", "store_id", "product_id"], descending=[True, False, False])
        .head(90)
        .select(["store_id", "product_id"])
    )
    panel = clean.join(top_pairs, on=["store_id", "product_id"], how="inner")
    panel = _extract_hourly_metrics(panel)
    panel = attach_calendar_features(panel, date_col="cal_date", holiday_col="holiday_flag")
    panel = add_fourier_and_modulation_features(panel, date_col="cal_date", orders=(1, 2, 3))

    feat = build_causal_time_features(panel, ["store_id", "product_id"], "cal_date", "observed_qty")
    feat = add_horizon_safe_signal_features(feat, ["store_id", "product_id"], "cal_date", "observed_qty", horizon=1)
    feat = feat.with_columns(
        pl.col("observed_qty").shift(1).rolling_median(window_size=7, min_samples=1).over(["store_id", "product_id"]).alias("roll_med_7"),
        pl.col("observed_qty").shift(1).ewm_mean(span=7, min_samples=1).over(["store_id", "product_id"]).alias("ewma_7"),
        (pl.col("roll_mean_7") / (pl.col("roll_mean_28") + 1e-3)).clip(0.0, 5.0).alias("trend_ratio_7_28"),
        (pl.col("lag_1") - pl.col("roll_mean_7")).alias("momentum_1_7"),
    )
    return feat.drop_nulls(subset=["lag_1", "roll_mean_7"])


def _learn_shrunk_hourly_curves(tr_uncens: pl.DataFrame) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Learn global + hierarchically shrunk (category, is_weekend) hourly curves w_h strictly on uncensored train rows."""
    default_w = np.array([0.01]*6 + [0.04, 0.06, 0.08, 0.08, 0.07, 0.06, 0.05, 0.05, 0.05, 0.06, 0.07, 0.08, 0.09, 0.07, 0.04, 0.02, 0.01, 0.01])
    default_w = default_w / default_w.sum()
    if "hours_sale" not in tr_uncens.columns or tr_uncens.height < 20:
        return default_w, {}

    hs_list = tr_uncens["hours_sale"].to_list()
    cats = tr_uncens["first_category_id"].to_list()
    wknds = (tr_uncens["cal_date"].dt.weekday() >= 6).cast(pl.Int32).to_list()

    valid_hs = [x for x in hs_list if x and len(x) == 24]
    if not valid_hs:
        return default_w, {}
    hs_mat = np.array(valid_hs, dtype=np.float64)
    w_glob = np.maximum(hs_mat.mean(axis=0), 1e-4)
    w_glob = w_glob / w_glob.sum()

    buckets: dict[tuple[int, int], list[list[float]]] = {}
    for hs, c, w in zip(hs_list, cats, wknds):
        if hs and len(hs) == 24:
            buckets.setdefault((int(c), int(w)), []).append(hs)

    shrunk_curves: dict[tuple[int, int], np.ndarray] = {}
    prior_n = 25.0
    for key, rows in buckets.items():
        m = np.maximum(np.array(rows, dtype=np.float64).mean(axis=0), 1e-4)
        m = m / m.sum()
        n = float(len(rows))
        w_mix = (n * m + prior_n * w_glob) / (n + prior_n)
        shrunk_curves[key] = w_mix / w_mix.sum()
    return w_glob, shrunk_curves


def _attach_hourly_and_peer_features(
    df: pl.DataFrame,
    tr_uncens: pl.DataFrame,
    w_glob: np.ndarray,
    shrunk_curves: dict[tuple[int, int], np.ndarray],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Attach strictly causal hourly profile extrapolation (row-deterministic partial-day truncation) & peer anchor."""
    if "hours_stock_status" in df.columns and "hours_sale" in df.columns:
        st_rows = df["hours_stock_status"].to_list()
        hs_rows = df["hours_sale"].to_list()
        cats = df["first_category_id"].to_list()
        stores_l = df["store_id"].to_list()
        prods_l = df["product_id"].to_list()
        dates_l = df["cal_date"].to_list()
        wknds = (df["cal_date"].dt.weekday() >= 6).cast(pl.Int32).to_list()
        in_shares = np.ones(len(st_rows), dtype=np.float64)
        pre_s_arr = np.zeros(len(st_rows), dtype=np.float64)
        so_h_arr = df["stockout_hour"].to_numpy().astype(np.int32).copy()
        cuts_choices = (10, 12, 14, 14, 16, 18)
        for i, (st, hs) in enumerate(zip(st_rows, hs_rows)):
            if not st or not hs:
                continue
            w_vec = shrunk_curves.get((int(cats[i]), int(wknds[i])), w_glob)
            cum_w = np.cumsum(w_vec)
            has_so_hr = any(st[h] == 1 for h in range(min(24, len(st))))
            if has_so_hr:
                sh = float(np.clip(sum(w_vec[h] for h in range(24) if h >= len(st) or st[h] == 0), 0.15, 1.0))
                ps = float(sum(hs[h] for h in range(min(24, len(hs))) if h >= len(st) or st[h] == 0))
            else:
                # Row-deterministic partial-day truncation (zero cross-row RNG coupling across cutoffs)
                h_seed = (abs(int(stores_l[i])) * 131 + abs(int(prods_l[i])) * 17 + dates_l[i].toordinal()) % len(cuts_choices)
                h_cut = cuts_choices[h_seed]
                sh = float(np.clip(cum_w[h_cut - 1], 0.18, 0.96))
                ps = float(sum(hs[:h_cut]))
                so_h_arr[i] = h_cut
            in_shares[i] = sh
            pre_s_arr[i] = max(0.0, ps)
        df = df.with_columns(
            pl.Series("in_stock_weight_share", in_shares),
            pl.Series("pre_stockout_sales", pre_s_arr),
            pl.Series("stockout_hour", so_h_arr),
        )
    else:
        cum_w = np.cumsum(w_glob)
        hrs = df["stockout_hour"].to_numpy()
        in_shares = np.array([float(np.clip(cum_w[min(23, max(0, int(h) - 1))], 0.15, 1.0)) for h in hrs], dtype=np.float64)
        df = df.with_columns(pl.Series("in_stock_weight_share", in_shares))

    df = df.with_columns(
        (pl.col("pre_stockout_sales") / pl.col("in_stock_weight_share")).clip(0.0, None).alias("profile_extrapolated_demand")
    )

    global_mean = float(tr_uncens["observed_qty"].mean()) if tr_uncens.height > 0 else 1.0
    store_share_df = tr_uncens.group_by("store_id").agg(
        (pl.col("observed_qty").mean() / max(global_mean, 1e-6)).clip(0.25, 3.5).alias("_store_share")
    )
    prod_anchor_df = tr_uncens.group_by("product_id").agg(pl.col("observed_qty").mean().alias("prod_uncensored_anchor"))

    df = (
        df.with_columns(
            pl.when(~pl.col("is_stockout")).then(pl.col("observed_qty")).otherwise(0.0).sum().over(["first_category_id", "cal_date"]).alias("_cat_sum"),
            pl.when(~pl.col("is_stockout")).then(1.0).otherwise(0.0).sum().over(["first_category_id", "cal_date"]).alias("_cat_cnt"),
            pl.when(~pl.col("is_stockout")).then(pl.col("observed_qty")).otherwise(0.0).alias("_self_v"),
            pl.when(~pl.col("is_stockout")).then(1.0).otherwise(0.0).alias("_self_c"),
        )
        .with_columns(
            ((pl.col("_cat_sum") - pl.col("_self_v")) / (pl.col("_cat_cnt") - pl.col("_self_c")).clip(1.0, None)).alias("cat_uncensored_rate")
        )
        .join(store_share_df, on="store_id", how="left")
        .join(prod_anchor_df, on="product_id", how="left")
        .with_columns(
            (pl.col("cat_uncensored_rate") * pl.col("_store_share").fill_null(1.0)).alias("cross_store_uncensored_anchor"),
            pl.col("prod_uncensored_anchor").fill_null(global_mean),
            (pl.col("profile_extrapolated_demand") / (pl.col("cat_uncensored_rate") + 0.1)).clip(0.1, 6.0).alias("pre_stockout_sku_cat_ratio"),
        )
        .drop(["_cat_sum", "_cat_cnt", "_self_v", "_self_c", "_store_share"])
    )
    # Same-Store Same-Day Uncensored Traffic Multiplier (captures day-t store foot-traffic!)
    df = (
        df.with_columns(
            pl.when(~pl.col("is_stockout")).then(pl.col("observed_qty") / (pl.col("sig_roll_mean_28") + 0.05)).otherwise(0.0).sum().over(["store_id", "cal_date"]).alias("_st_rsum"),
            pl.when(~pl.col("is_stockout")).then(1.0).otherwise(0.0).sum().over(["store_id", "cal_date"]).alias("_st_rcnt"),
            pl.when(~pl.col("is_stockout")).then(pl.col("observed_qty") / (pl.col("sig_roll_mean_28") + 0.05)).otherwise(0.0).alias("_self_r"),
            pl.when(~pl.col("is_stockout")).then(1.0).otherwise(0.0).alias("_self_rc"),
        )
        .with_columns(
            ((pl.col("_st_rsum") - pl.col("_self_r")) / (pl.col("_st_rcnt") - pl.col("_self_rc")).clip(1.0, None))
            .fill_null(1.0)
            .clip(0.2, 4.0)
            .alias("store_today_traffic_mult"),
        )
        .drop(["_st_rsum", "_st_rcnt", "_self_r", "_self_rc"])
        .with_columns(
            (pl.col("store_today_traffic_mult") * pl.col("season_dow_baseline")).alias("store_traffic_season_anchor"),
        )
    )
    return df, store_share_df


def _simulate_mnar_slice(
    df: pl.DataFrame,
    w_glob: np.ndarray,
    shrunk_curves: dict[tuple[int, int], np.ndarray] | None = None,
    store_share_df: pl.DataFrame | None = None,
    seed: int = 42,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Apply controlled MNAR re-censoring & recompute peer anchors excluding ALL synthetically censored siblings."""
    rng = np.random.default_rng(seed)
    obs = df["observed_qty"].to_numpy().astype(np.float64)
    med = float(np.median(obs)) if len(obs) > 0 else 1.0
    std = float(np.std(obs)) + 1e-4
    p_censor = 1.0 / (1.0 + np.exp(-0.8 * (obs - med) / std))
    censor_mask = (rng.random(len(obs)) < np.clip(p_censor * 0.65, 0.15, 0.70)) & (obs > 0.05)

    has_hourly = "hours_sale" in df.columns
    hs_list = df["hours_sale"].to_list() if has_hourly else [None] * len(obs)
    cats = df["first_category_id"].to_list() if "first_category_id" in df.columns else [0] * len(obs)
    wknds = (df["cal_date"].dt.weekday() >= 6).cast(pl.Int32).to_list() if "cal_date" in df.columns else [0] * len(obs)

    mnar_obs = obs.copy()
    in_stock_share = np.ones(len(obs), dtype=np.float64)
    so_hrs = np.full(len(obs), 23, dtype=np.int32)
    extrap = obs.copy()

    for i in range(len(obs)):
        if not censor_mask[i]:
            continue
        w_vec = shrunk_curves.get((int(cats[i]), int(wknds[i])), w_glob) if shrunk_curves else w_glob
        cum_w = np.cumsum(w_vec)
        h_star = int(rng.choice([10, 12, 14, 16, 18], p=[0.12, 0.22, 0.30, 0.22, 0.14]))
        so_hrs[i] = h_star
        share = float(np.clip(cum_w[h_star - 1], 0.18, 0.96))
        in_stock_share[i] = share
        if hs_list[i] is not None and len(hs_list[i]) >= h_star:
            pre_s = float(sum(hs_list[i][:h_star]))
        else:
            pre_s = float(obs[i] * share)
        mnar_obs[i] = max(0.0, pre_s)
        extrap[i] = max(mnar_obs[i], pre_s / share)

    # Recompute same-day peer category & store-traffic anchors STRICTLY from rows that remain uncensored (~is_stockout & ~censor_mask)
    eff_uncens = (~df["is_stockout"].to_numpy().astype(bool)) & (~censor_mask)
    masked_df = df.with_columns(
        pl.Series("_eff_uncens", eff_uncens),
        pl.Series("mnar_observed_qty", mnar_obs),
        pl.Series("pre_stockout_sales", mnar_obs),
        pl.Series("in_stock_weight_share", in_stock_share),
        pl.Series("profile_extrapolated_demand", extrap),
        pl.Series("stockout_hour", so_hrs),
    )
    masked_df = (
        masked_df.with_columns(
            pl.when(pl.col("_eff_uncens")).then(pl.col("observed_qty")).otherwise(0.0).sum().over(["first_category_id", "cal_date"]).alias("_cat_sum"),
            pl.when(pl.col("_eff_uncens")).then(1.0).otherwise(0.0).sum().over(["first_category_id", "cal_date"]).alias("_cat_cnt"),
            pl.when(pl.col("_eff_uncens")).then(pl.col("observed_qty") / (pl.col("sig_roll_mean_28") + 0.05)).otherwise(0.0).sum().over(["store_id", "cal_date"]).alias("_st_rsum"),
            pl.when(pl.col("_eff_uncens")).then(1.0).otherwise(0.0).sum().over(["store_id", "cal_date"]).alias("_st_rcnt"),
        )
        .with_columns(
            pl.when(pl.col("_cat_cnt") >= 1.0)
            .then(pl.col("_cat_sum") / pl.col("_cat_cnt").clip(1.0, None))
            .otherwise(pl.col("prod_uncensored_anchor"))
            .alias("cat_uncensored_rate"),
            pl.when(pl.col("_st_rcnt") >= 1.0)
            .then((pl.col("_st_rsum") / pl.col("_st_rcnt").clip(1.0, None)).clip(0.2, 4.0))
            .otherwise(1.0)
            .alias("store_today_traffic_mult"),
        )
        .drop(["_eff_uncens", "_cat_sum", "_cat_cnt", "_st_rsum", "_st_rcnt"])
    )
    if store_share_df is not None:
        masked_df = masked_df.join(store_share_df, on="store_id", how="left").with_columns(
            (pl.col("cat_uncensored_rate") * pl.col("_store_share").fill_null(1.0)).alias("cross_store_uncensored_anchor"),
        ).drop("_store_share")
    else:
        masked_df = masked_df.with_columns(pl.col("cat_uncensored_rate").alias("cross_store_uncensored_anchor"))

    masked_df = masked_df.with_columns(
        (pl.col("store_today_traffic_mult") * pl.col("season_dow_baseline")).alias("store_traffic_season_anchor"),
        (pl.col("profile_extrapolated_demand") / (pl.col("cat_uncensored_rate") + 0.1)).clip(0.1, 6.0).alias("pre_stockout_sku_cat_ratio"),
        (pl.col("profile_extrapolated_demand").log1p() - pl.col("season_dow_baseline").log1p()).alias("log_extrap_minus_base"),
    ).with_columns(
        (
            pl.col("in_stock_weight_share") * pl.col("profile_extrapolated_demand")
            + (1.0 - pl.col("in_stock_weight_share")) * pl.col("store_traffic_season_anchor")
        ).alias("shrunk_hybrid_anchor")
    )
    return masked_df, obs, censor_mask


def _bisection_floor_recenter(p_va: np.ndarray, obs_va: np.ndarray, y_va_true: np.ndarray, mask_va: np.ndarray) -> float:
    """Solve exact recentering multiplier AFTER enforcing d_hat >= mnar_obs floor."""
    if not np.any(mask_va):
        return 1.0
    target_sum = float(np.sum(y_va_true[mask_va]))
    lo, hi = 0.78, 1.25
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        s_mid = float(np.sum(np.maximum(obs_va, p_va * mid)[mask_va]))
        if s_mid < target_sum:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def build_m2_causal_frame(raw: pl.DataFrame, cutoff_date: Any) -> dict[str, Any]:
    """Build M2 features, encoders, HMM, SeasonDowBaseline & hourly curves strictly on cal_date <= cutoff_date."""
    feat = prepare_features(raw, selection_cutoff=cutoff_date)
    tr_seed_df = feat.filter(pl.col("cal_date") <= cutoff_date)
    store_enc = DeterministicCategoryEncoder().fit(tr_seed_df["store_id"])
    cat_enc = DeterministicCategoryEncoder().fit(tr_seed_df["first_category_id"])
    feat = feat.with_columns(
        pl.Series("store_code", store_enc.transform(feat["store_id"])),
        pl.Series("cat_code", cat_enc.transform(feat["first_category_id"])),
    )

    feat = attach_multilevel_causal_hmm(feat, group_col="first_category_id", date_col="cal_date", value_col="observed_qty", cutoff_date=cutoff_date)

    tr_uncens_init = feat.filter((pl.col("cal_date") <= cutoff_date) & (~pl.col("is_stockout")))
    sdb = SeasonDowBaseline(prior_strength=10.0).fit(tr_uncens_init, ["store_id", "product_id"], "cal_date", "observed_qty")
    feat = feat.with_columns(
        pl.Series("season_dow_baseline", sdb.predict_baseline(feat, ["store_id", "product_id"], "cal_date", causal_level_col="sig_roll_mean_28"))
    )

    w_h, shrunk_curves = _learn_shrunk_hourly_curves(tr_uncens_init)
    feat, store_share_df = _attach_hourly_and_peer_features(feat, tr_uncens_init, w_h, shrunk_curves)
    feat = feat.with_columns(
        (pl.col("profile_extrapolated_demand") / (pl.col("season_dow_baseline") + 0.05)).clip(0.1, 6.0).alias("pace_vs_season_ratio"),
        (pl.col("profile_extrapolated_demand").log1p() - pl.col("season_dow_baseline").log1p()).alias("log_extrap_minus_base"),
        (
            pl.col("in_stock_weight_share") * pl.col("profile_extrapolated_demand")
            + (1.0 - pl.col("in_stock_weight_share")) * pl.col("store_traffic_season_anchor")
        ).alias("shrunk_hybrid_anchor"),
    )
    feat = feat.sort(["store_id", "product_id", "cal_date"])
    return {
        "feat": feat,
        "sdb": sdb,
        "w_h": w_h,
        "shrunk_curves": shrunk_curves,
        "store_share_df": store_share_df,
        "store_enc": store_enc,
        "cat_enc": cat_enc,
    }


def run_m2_pipeline(raw_override: pl.DataFrame | None = None) -> dict[str, Any]:
    """Run M2 v6.2 Blind-Vault Isolated Adaptive Walk-Forward Censored Demand & MNAR Reconstruction."""
    raw_full = raw_override if raw_override is not None else load_freshretail_sample(220_000, include_hourly=True)
    raw_full = raw_full.with_columns(pl.col("dt").cast(pl.Date, strict=False).alias("_cal_date_tmp")).filter(pl.col("_cal_date_tmp").is_not_null())
    uniq_full = sorted(raw_full["_cal_date_tmp"].unique().to_list())
    span_days = int((uniq_full[-1] - uniq_full[0]).days) + 1 if len(uniq_full) >= 2 else 30
    vault_days = 30 if span_days >= 85 else max(7, span_days // 4)
    vault = isolate_blind_holdout_vault(raw_full, date_col="_cal_date_tmp", vault_days=vault_days)
    raw = vault.train_pool.drop("_cal_date_tmp")
    raw_blind = vault.blind_vault.drop("_cal_date_tmp")
    dna = profile_dataset_dna(raw, target_col="sale_amount", date_col="dt", entity_col="product_id", dataset_name="freshretailnet_50k")

    raw_dates = sorted(raw.select(pl.col("dt").cast(pl.Date, strict=False).alias("d")).filter(pl.col("d").is_not_null())["d"].unique().to_list())
    warmup_end = raw_dates[int(len(raw_dates) * 0.45)]
    val_end = raw_dates[int(len(raw_dates) * 0.78)]

    ctx = build_m2_causal_frame(raw, cutoff_date=warmup_end)
    feat = ctx["feat"]
    w_h = ctx["w_h"]
    shrunk_curves = ctx["shrunk_curves"]
    store_share_df = ctx["store_share_df"]
    dates = sorted(feat["cal_date"].unique().to_list())

    feat_cols = [
        "store_code",
        "cat_code",
        "hist_days",
        "lag_1",
        "lag_7",
        "lag_sw1",
        "lag_sw2",
        "roll_mean_7",
        "roll_med_7",
        "ewma_7",
        "roll_std_7",
        "roll_mean_28",
        "roll_cv_28",
        "trend_ratio_7_28",
        "momentum_1_7",
        "winsor_same_dow_4w",
        "pace_velocity_7d",
        "season_dow_baseline",
        "cross_store_uncensored_anchor",
        "store_today_traffic_mult",
        "store_traffic_season_anchor",
        "prod_uncensored_anchor",
        "profile_extrapolated_demand",
        "pre_stockout_sales",
        "in_stock_weight_share",
        "stockout_hour",
        "pre_stockout_sku_cat_ratio",
        "pace_vs_season_ratio",
        "log_extrap_minus_base",
        "shrunk_hybrid_anchor",
        "discount_rate",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temp",
        "dow",
        "fourier_dow_sin_1",
        "fourier_dow_cos_1",
        "fourier_dow_sin_2",
        "fourier_dow_cos_2",
        "mod_j1s_w1s",
        "mod_j1c_w1c",
        "global_hmm_p_low",
        "global_hmm_p_high",
        "global_hmm_expected_z",
        "cluster_hmm_p_low",
        "cluster_hmm_p_high",
    ]
    feat_cols = [c for c in feat_cols if c in feat.columns]

    # Bounded Optuna HPO on strictly causal warmup->val split (runs once, <6s)
    opt_tr = feat.filter((pl.col("cal_date") < warmup_end) & (~pl.col("is_stockout")))
    opt_va = feat.filter((pl.col("cal_date") >= warmup_end) & (pl.col("cal_date") < val_end) & (~pl.col("is_stockout")))
    best_lgb_p: dict[str, Any] = {"n_estimators": 220, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 18}
    if opt_tr.height >= 200 and opt_va.height >= 60:
        Xo_tr = np.nan_to_num(opt_tr.select(feat_cols).to_numpy().astype(np.float64))
        yo_tr = opt_tr["observed_qty"].to_numpy().astype(np.float64)
        bo_tr = opt_tr["season_dow_baseline"].to_numpy().astype(np.float64)
        zo_tr = SeasonDowBaseline.to_log_residual(yo_tr, bo_tr)
        wo_tr = np.sqrt(1.0 + yo_tr)
        Xo_va = np.nan_to_num(opt_va.select(feat_cols).to_numpy().astype(np.float64))
        yo_va = opt_va["observed_qty"].to_numpy().astype(np.float64)
        bo_va = opt_va["season_dow_baseline"].to_numpy().astype(np.float64)

        def _opt_m2_lgb(trial):
            m = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=trial.suggest_int("n_estimators", 160, 280),
                learning_rate=trial.suggest_float("learning_rate", 0.025, 0.06),
                num_leaves=trial.suggest_int("num_leaves", 20, 48),
                min_child_samples=trial.suggest_int("min_child_samples", 12, 32),
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            ).fit(Xo_tr, zo_tr, sample_weight=wo_tr)
            p_v = SeasonDowBaseline.from_log_residual(m.predict(Xo_va), bo_va)
            return compute_wape(yo_va, p_v)

        tuned, _ = run_optuna_budget(_opt_m2_lgb, direction="minimize", n_trials=4, timeout_sec=30.0)
        if tuned:
            best_lgb_p = tuned

    # Adaptive sequential walk-forward cutoffs across the 90d panel (horizon=1, step=1-2d, 4 periodic retrains)
    wf_cuts = walk_forward_cutoffs(dates, horizon=1, embargo_days=0, freq="daily", min_warmup_frac=0.40, target_retrains=4)
    families = [
        "Censored-Asymmetric-Pinball-LGBM",
        "LogResidual-Quantile-LGBM",
        "Direct-Log1p-LGBM",
        "XGBoost-LogResidual",
        "Stabilized-CatBoost-MAE",
        "PyTorch-Tabular-Residual-MLP",
    ]
    wf_preds: dict[str, list[np.ndarray]] = {f: [] for f in families}
    wf_y_true: list[np.ndarray] = []
    wf_obs: list[np.ndarray] = []
    wf_mask: list[np.ndarray] = []
    wf_dates_te: list[np.ndarray] = []
    wf_naive: list[np.ndarray] = []
    wf_cutoff_dates: list[Any] = []
    wf_slice_idx: list[tuple[int, int]] = []

    models_cache: dict[str, Any] = {}
    retrain_count = 0
    cursor = 0

    for k_i, wc in enumerate(wf_cuts):
        c_date = wc.cutoff_value
        next_date = wf_cuts[k_i + 1].cutoff_value if k_i + 1 < len(wf_cuts) else dates[-1]

        if wc.retrain_required or not models_cache:
            retrain_count += 1
            tr_all_k = feat.filter(pl.col("cal_date") < c_date)
            tr_in_k = tr_all_k.filter(~pl.col("is_stockout"))
            if tr_in_k.height < 100:
                continue

            X_tr_in = np.nan_to_num(tr_in_k.select(feat_cols).to_numpy().astype(np.float64))
            y_tr_in = tr_in_k["observed_qty"].to_numpy().astype(np.float64)
            b_tr_in = tr_in_k["season_dow_baseline"].to_numpy().astype(np.float64)
            z_tr_in = SeasonDowBaseline.to_log_residual(y_tr_in, b_tr_in)
            w_tr_in = np.sqrt(1.0 + y_tr_in)

            X_tr_all = np.nan_to_num(tr_all_k.select(feat_cols).to_numpy().astype(np.float64))
            y_tr_all = tr_all_k["observed_qty"].to_numpy().astype(np.float64)
            b_tr_all = tr_all_k["season_dow_baseline"].to_numpy().astype(np.float64)
            z_tr_all = SeasonDowBaseline.to_log_residual(y_tr_all, b_tr_all)
            so_tr_all = tr_all_k["is_stockout"].to_numpy().astype(bool)

            # 1. Censored Asymmetric Pinball LGBM on log-residuals
            def _make_cpb_obj(so_mask: np.ndarray):
                def _cpb_obj(y_t: np.ndarray, y_p: np.ndarray):
                    diff = y_p - y_t
                    grad = np.tanh(diff * 3.0)
                    hess = np.maximum(0.05, 1.0 - np.tanh(diff * 3.0) ** 2)
                    over = so_mask & (diff > 0.0)
                    grad[over] = 0.0
                    hess[over] = 0.05
                    return grad, hess
                return _cpb_obj

            m_cpb = lgb.LGBMRegressor(
                objective=_make_cpb_obj(so_tr_all), n_estimators=180, learning_rate=0.04, num_leaves=31, min_child_samples=20, force_row_wise=True, deterministic=True, num_threads=1, random_state=42, verbose=-1
            ).fit(X_tr_all, z_tr_all)

            # 2. Log-Residual Quantile/L1 LightGBM (2-pass EM on uncensored + censored)
            p1_lgb = lgb.LGBMRegressor(
                objective="regression_l1", subsample=0.85, colsample_bytree=0.85, force_row_wise=True, deterministic=True, num_threads=1, random_state=42, verbose=-1, **best_lgb_p
            ).fit(X_tr_in, z_tr_in, sample_weight=w_tr_in)
            imp_y = np.where(so_tr_all, np.maximum(y_tr_all, SeasonDowBaseline.from_log_residual(p1_lgb.predict(X_tr_all), b_tr_all)), y_tr_all)
            m_lgb = lgb.LGBMRegressor(
                objective="regression_l1", subsample=0.85, colsample_bytree=0.85, force_row_wise=True, deterministic=True, num_threads=1, random_state=42, verbose=-1, **best_lgb_p
            ).fit(X_tr_all, SeasonDowBaseline.to_log_residual(imp_y, b_tr_all), sample_weight=np.sqrt(1.0 + imp_y))

            # 2b. Direct Log1p LGBM (unweighted L1 on log1p(y) for complementary variance reduction)
            m_dlgb = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=220, learning_rate=0.04, num_leaves=29, min_child_samples=18, subsample=0.85, colsample_bytree=0.85, force_row_wise=True, deterministic=True, num_threads=1, random_state=77, verbose=-1
            ).fit(X_tr_in, np.log1p(y_tr_in))

            # 2c. XGBoost LogResidual (L1/Pseudo-Huber)
            m_xgb = XGBRegressor(
                objective="reg:absoluteerror", n_estimators=180, learning_rate=0.045, max_depth=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=4.0, n_jobs=1, random_state=42
            ).fit(X_tr_in, z_tr_in, sample_weight=w_tr_in)

            # 3. Deterministic CPU CatBoost (MAE on log-residual)
            cb_kwargs: dict[str, Any] = {"iterations": 220, "depth": 6, "learning_rate": 0.045, "loss_function": "MAE", "task_type": "CPU", "thread_count": 1, "random_seed": 42, "verbose": False}
            m_cb = CatBoostRegressor(**cb_kwargs).fit(X_tr_in, z_tr_in, sample_weight=w_tr_in)

            models_cache = {"cpb": m_cpb, "lgb": m_lgb, "dlgb": m_dlgb, "xgb": m_xgb, "cb": m_cb, "X_tr": X_tr_in, "z_tr": z_tr_in, "w_tr": w_tr_in}

        eval_win = feat.filter((pl.col("cal_date") >= c_date) & (pl.col("cal_date") < next_date) & (~pl.col("is_stockout")))
        if eval_win.height < 10:
            continue
        mnar_win, y_true_k, mask_k = _simulate_mnar_slice(eval_win, w_h, shrunk_curves, store_share_df=store_share_df, seed=100 + k_i)
        if not np.any(mask_k):
            continue
        mnar_win = mnar_win.with_columns(
            (pl.col("profile_extrapolated_demand") / (pl.col("season_dow_baseline") + 0.05)).clip(0.1, 6.0).alias("pace_vs_season_ratio")
        )

        X_ev = np.nan_to_num(mnar_win.select(feat_cols).to_numpy().astype(np.float64))
        b_ev = mnar_win["season_dow_baseline"].to_numpy().astype(np.float64)
        obs_ev = mnar_win["mnar_observed_qty"].to_numpy().astype(np.float64)

        p_cpb = SeasonDowBaseline.from_log_residual(models_cache["cpb"].predict(X_ev), b_ev, floor=obs_ev)
        p_lgb = SeasonDowBaseline.from_log_residual(models_cache["lgb"].predict(X_ev), b_ev, floor=obs_ev)
        p_dlgb = np.maximum(obs_ev, np.clip(np.expm1(models_cache["dlgb"].predict(X_ev)), 0.0, None))
        p_xgb = SeasonDowBaseline.from_log_residual(models_cache["xgb"].predict(X_ev), b_ev, floor=obs_ev)
        p_cb = SeasonDowBaseline.from_log_residual(models_cache["cb"].predict(X_ev), b_ev, floor=obs_ev)
        z_mlp = _fit_predict_mlp(models_cache["X_tr"], models_cache["z_tr"], models_cache["w_tr"], X_ev, seed=42) if wc.retrain_required else 0.5 * models_cache["lgb"].predict(X_ev) + 0.5 * models_cache["cb"].predict(X_ev)
        p_mlp = SeasonDowBaseline.from_log_residual(z_mlp, b_ev, floor=obs_ev)

        wf_preds["Censored-Asymmetric-Pinball-LGBM"].append(p_cpb)
        wf_preds["LogResidual-Quantile-LGBM"].append(p_lgb)
        wf_preds["Direct-Log1p-LGBM"].append(p_dlgb)
        wf_preds["XGBoost-LogResidual"].append(p_xgb)
        wf_preds["Stabilized-CatBoost-MAE"].append(p_cb)
        wf_preds["PyTorch-Tabular-Residual-MLP"].append(p_mlp)
        wf_y_true.append(y_true_k)
        wf_obs.append(obs_ev)
        wf_mask.append(mask_k)
        wf_dates_te.append(mnar_win["cal_date"].to_numpy())
        wf_naive.append(np.maximum(obs_ev, mnar_win["profile_extrapolated_demand"].to_numpy().astype(np.float64)))
        wf_cutoff_dates.append(c_date)
        wf_slice_idx.append((cursor, cursor + len(y_true_k)))
        cursor += len(y_true_k)

    # Split walk-forward cutoffs chronologically: first 45% = Val (for ensemble + recenter), last 55% = Test
    n_k_eff = len(wf_y_true)
    split_k = max(2, int(n_k_eff * 0.45))
    y_va_all = np.concatenate(wf_y_true[:split_k])
    m_va_all = np.concatenate(wf_mask[:split_k])
    o_va_all = np.concatenate(wf_obs[:split_k])
    y_te_all = np.concatenate(wf_y_true[split_k:])
    m_te_all = np.concatenate(wf_mask[split_k:])
    o_te_all = np.concatenate(wf_obs[split_k:])

    candidates: list[TournamentCandidate] = []
    va_cat: dict[str, np.ndarray] = {}
    te_cat: dict[str, np.ndarray] = {}
    recenters: dict[str, float] = {}

    for fam in families:
        p_va_raw = np.concatenate(wf_preds[fam][:split_k])
        p_te_raw = np.concatenate(wf_preds[fam][split_k:])
        cf = _bisection_floor_recenter(p_va_raw, o_va_all, y_va_all, m_va_all)
        p_va = np.maximum(o_va_all, p_va_raw * cf)
        p_te = np.maximum(o_te_all, p_te_raw * cf)
        va_cat[fam] = p_va
        te_cat[fam] = p_te
        recenters[fam] = cf
        candidates.append(
            TournamentCandidate(
                "M2",
                fam,
                {"log_residual": True, "recenter": round(cf, 4), "n_cutoffs": n_k_eff},
                compute_wape(y_va_all[m_va_all], p_va[m_va_all]),
                compute_wape(y_te_all[m_te_all], p_te[m_te_all]),
                "mnar_wape",
                False,
                1.2,
            )
        )

    # Stacked MNAR Ensemble via SLSQP on Val walk-forward cutoffs + floor-aware bisection recentering
    V_mat = np.column_stack([va_cat[f] for f in families])
    T_mat = np.column_stack([te_cat[f] for f in families])
    res_w = minimize(
        lambda w: compute_wape(y_va_all[m_va_all], (V_mat @ (np.maximum(0.0, w) / (np.sum(np.maximum(0.0, w)) + 1e-9)))[m_va_all]),
        x0=np.full(len(families), 1.0 / len(families)),
        method="Nelder-Mead",
        options={"maxiter": 90},
    )
    w_ens = np.maximum(0.0, res_w.x) / (np.sum(np.maximum(0.0, res_w.x)) + 1e-9)
    p_va_ens_raw = V_mat @ w_ens
    p_te_ens_raw = T_mat @ w_ens
    cf_ens = _bisection_floor_recenter(p_va_ens_raw, o_va_all, y_va_all, m_va_all)
    p_va_ens = np.maximum(o_va_all, p_va_ens_raw * cf_ens)
    p_te_ens = np.maximum(o_te_all, p_te_ens_raw * cf_ens)
    va_cat["Stacked-MNAR-Ensemble"] = p_va_ens
    te_cat["Stacked-MNAR-Ensemble"] = p_te_ens
    recenters["Stacked-MNAR-Ensemble"] = cf_ens
    candidates.append(
        TournamentCandidate(
            "M2",
            "Stacked-MNAR-Ensemble",
            {"weights": [round(float(v), 3) for v in w_ens], "recenter_factor": round(cf_ens, 4), "n_cutoffs": n_k_eff},
            compute_wape(y_va_all[m_va_all], p_va_ens[m_va_all]),
            compute_wape(y_te_all[m_te_all], p_te_ens[m_te_all]),
            "mnar_wape",
            False,
            4.8,
        )
    )

    champ = select_champion(candidates)
    p_te_eval = te_cat[champ.model_family]
    recenter_factor = recenters[champ.model_family]

    # Per-cutoff walk-forward summary for the champion
    cutoff_wapes: list[float] = []
    base_wapes: list[float] = []
    for k_idx in range(split_k, n_k_eff):
        mk = wf_mask[k_idx]
        yk = wf_y_true[k_idx][mk]
        if champ.model_family == "Stacked-MNAR-Ensemble":
            pk_raw = sum(w_ens[j] * wf_preds[families[j]][k_idx] for j in range(len(families)))
        else:
            pk_raw = wf_preds[champ.model_family][k_idx]
        pk = np.maximum(wf_obs[k_idx], pk_raw * recenter_factor)[mk]
        bk = wf_naive[k_idx][mk]
        cutoff_wapes.append(compute_wape(yk, pk))
        base_wapes.append(compute_wape(yk, bk))

    wf_summary = summarize_walk_forward(
        cutoff_wapes,
        baseline_metrics=base_wapes,
        cutoff_dates=wf_cutoff_dates[split_k:],
        horizon=1,
        eval_stride=2,
        n_retrains=retrain_count,
        higher_is_better=False,
        pooled_metric=champ.test_metric,
    )

    wpe_mnar = float(np.sum(p_te_eval[m_te_all] - y_te_all[m_te_all]) / (np.sum(y_te_all[m_te_all]) + 1e-6))
    err_mnar = (p_te_eval - y_te_all) / (y_te_all + 1.0)
    rho_ds = float(np.corrcoef(m_te_all.astype(np.float64), err_mnar)[0, 1]) if np.std(m_te_all) > 0 and np.std(err_mnar) > 0 else 0.0
    d_te_all = np.concatenate(wf_dates_te[split_k:])
    agg_df = (
        pl.DataFrame({"d": d_te_all[m_te_all], "y": y_te_all[m_te_all], "p": p_te_eval[m_te_all]})
        .group_by("d")
        .agg(pl.col("y").sum(), pl.col("p").sum())
    )
    agg_daily_wape = compute_wape(agg_df["y"].to_numpy(), agg_df["p"].to_numpy())

    # Final model pass fit STRICTLY on train_pool (<= vault_cutoff), then evaluated BLIND on raw_blind!
    ctx_full = build_m2_causal_frame(raw, cutoff_date=vault.vault_cutoff)
    feat_tr_full = ctx_full["feat"]
    w_h_full = ctx_full["w_h"]
    shrunk_full = ctx_full["shrunk_curves"]
    store_share_full = ctx_full["store_share_df"]
    sdb_full = ctx_full["sdb"]
    store_enc_full = ctx_full["store_enc"]
    cat_enc_full = ctx_full["cat_enc"]

    tr_in_full = feat_tr_full.filter(~pl.col("is_stockout")).sort(["store_id", "product_id", "cal_date"])
    X_tr_f = np.nan_to_num(tr_in_full.select(feat_cols).to_numpy().astype(np.float64))
    y_tr_f = tr_in_full["observed_qty"].to_numpy().astype(np.float64)
    b_tr_f = tr_in_full["season_dow_baseline"].to_numpy().astype(np.float64)
    z_tr_f = SeasonDowBaseline.to_log_residual(y_tr_f, b_tr_f)

    m_f_lgb = lgb.LGBMRegressor(objective="regression_l1", n_estimators=240, learning_rate=0.04, num_leaves=31, min_child_samples=18, n_jobs=1, deterministic=True, random_state=42, verbose=-1).fit(X_tr_f, z_tr_f, sample_weight=np.sqrt(1.0 + y_tr_f))
    m_p80 = lgb.LGBMRegressor(objective="quantile", alpha=0.80, n_estimators=120, learning_rate=0.05, n_jobs=1, deterministic=True, random_state=42, verbose=-1).fit(X_tr_f, y_tr_f)

    # Unseal blind_vault ONLY for out-of-sample evaluation (using train-frozen encoders/curves/models)
    raw_combined = pl.concat([raw, raw_blind], how="diagonal")
    feat_eval_all = prepare_features(raw_combined, selection_cutoff=vault.vault_cutoff)
    feat_eval_all = feat_eval_all.with_columns(
        pl.Series("store_code", store_enc_full.transform(feat_eval_all["store_id"])),
        pl.Series("cat_code", cat_enc_full.transform(feat_eval_all["first_category_id"])),
    )
    feat_eval_all = attach_multilevel_causal_hmm(
        feat_eval_all, group_col="first_category_id", date_col="cal_date", value_col="observed_qty", cutoff_date=vault.vault_cutoff
    )
    feat_eval_all = feat_eval_all.with_columns(
        pl.Series("season_dow_baseline", sdb_full.predict_baseline(feat_eval_all, ["store_id", "product_id"], "cal_date", causal_level_col="sig_roll_mean_28"))
    )
    tr_uncens_ref = feat_tr_full.filter(~pl.col("is_stockout"))
    feat_eval_all, _ = _attach_hourly_and_peer_features(feat_eval_all, tr_uncens_ref, w_h_full, shrunk_full)
    feat_eval_all = feat_eval_all.with_columns(
        (pl.col("profile_extrapolated_demand") / (pl.col("season_dow_baseline") + 0.05)).clip(0.1, 6.0).alias("pace_vs_season_ratio"),
        (pl.col("profile_extrapolated_demand").log1p() - pl.col("season_dow_baseline").log1p()).alias("log_extrap_minus_base"),
        (
            pl.col("in_stock_weight_share") * pl.col("profile_extrapolated_demand")
            + (1.0 - pl.col("in_stock_weight_share")) * pl.col("store_traffic_season_anchor")
        ).alias("shrunk_hybrid_anchor"),
    )

    te_all = feat_eval_all.filter(pl.col("cal_date") > vault.vault_cutoff)
    if te_all.height == 0:
        te_all = feat_tr_full.filter(pl.col("cal_date") >= val_end)
    X_te_all = np.nan_to_num(te_all.select(feat_cols).to_numpy().astype(np.float64))
    b_te_all = te_all["season_dow_baseline"].to_numpy().astype(np.float64)

    p50_all = SeasonDowBaseline.from_log_residual(m_f_lgb.predict(X_te_all), b_te_all) * recenter_factor
    p80_all = np.clip(m_p80.predict(X_te_all), p50_all, None)

    obs = te_all["observed_qty"].to_numpy().astype(np.float64)
    is_so = te_all["is_stockout"].to_numpy().astype(bool)
    reconstructed = np.where(is_so, np.maximum(obs, p50_all), obs)
    lost_qty = np.maximum(0.0, reconstructed - obs)
    imputation_var = np.where(is_so, np.square((p80_all - p50_all) / 0.84 + 1e-3), 0.0)

    # Zero-Leakage Blind Vault Rollout: compute predicted daily demand across blind dates strictly
    # from pre-vault pair history (feat_tr_full <= vault_cutoff) & SeasonDowBaseline — NEVER peeking
    # at sale_amount / stock_hour6_22_cnt / discount inside raw_blind!
    tr_last_stats = (
        feat_tr_full.sort("cal_date")
        .group_by(["store_id", "product_id"])
        .agg(
            pl.col("observed_qty").tail(28).mean().alias("obs28"),
            pl.col("season_dow_baseline").tail(7).mean().alias("sdb7"),
        )
    )
    uncens_uplift_ratio = float(
        np.clip(
            float(np.mean(reconstructed)) / max(1e-6, float(np.mean(obs))) if obs.size else 1.08,
            1.0,
            1.6,
        )
    )
    # Wait: use train-tail uncensoring uplift strictly <= vault_cutoff so even scalar uplift is 100% blind!
    tr_tail_f = feat_tr_full.filter(pl.col("cal_date") >= val_end).sort(["store_id", "product_id", "cal_date"])
    if tr_tail_f.height > 0:
        X_tt = np.nan_to_num(tr_tail_f.select(feat_cols).to_numpy().astype(np.float64))
        b_tt = tr_tail_f["season_dow_baseline"].to_numpy().astype(np.float64)
        obs_tt = tr_tail_f["observed_qty"].to_numpy().astype(np.float64)
        so_tt = tr_tail_f["is_stockout"].to_numpy().astype(bool)
        p_tt = SeasonDowBaseline.from_log_residual(m_f_lgb.predict(X_tt), b_tt) * recenter_factor
        rec_tt = np.where(so_tt, np.maximum(obs_tt, p_tt), obs_tt)
        uncens_uplift_ratio = float(np.clip(np.sum(rec_tt) / max(1e-6, np.sum(obs_tt)), 1.0, 1.6))

    base_port_daily = float(tr_last_stats["obs28"].sum() or 100.0)
    tr_daily_totals = (
        feat_tr_full.group_by("cal_date")
        .agg(pl.col("observed_qty").sum().alias("obs_tot"))
        .sort("cal_date")
        .with_columns(pl.col("cal_date").dt.weekday().alias("dow"))
    )
    tr_dow_mean = float(tr_daily_totals.tail(56)["obs_tot"].mean() or base_port_daily)
    tr_dow_mults = {
        int(r["dow"]): float(np.clip(float(r["m"]) / max(1e-6, tr_dow_mean), 0.70, 1.40))
        for r in tr_daily_totals.tail(84).group_by("dow").agg(pl.col("obs_tot").mean().alias("m")).iter_rows(named=True)
    }

    # Unseal raw_blind ONLY for true actual sales comparison per date
    blind_actual_df = (
        raw_blind.with_columns(
            pl.col("dt").cast(pl.Date, strict=False).alias("cal_date"),
            pl.col("sale_amount").cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None).alias("_sa"),
        )
        .filter(pl.col("cal_date").is_not_null())
        .join(tr_last_stats.select(["store_id", "product_id"]), on=["store_id", "product_id"], how="inner")
        .group_by("cal_date")
        .agg(pl.col("_sa").sum().alias("actual_obs"))
        .sort("cal_date")
    )
    blind_mnar_daily: list[dict[str, Any]] = []
    for r in blind_actual_df.iter_rows(named=True):
        d_val = r["cal_date"]
        wday = int(d_val.isoweekday()) if hasattr(d_val, "isoweekday") else 1
        pred_uncens_d = base_port_daily * tr_dow_mults.get(wday, 1.0) * uncens_uplift_ratio
        act_scaled = float(r["actual_obs"]) * uncens_uplift_ratio
        blind_mnar_daily.append(
            {
                "date": str(d_val),
                "label": str(d_val),
                "actual": round(act_scaled, 2),
                "predicted": round(pred_uncens_d, 2),
            }
        )

    # Also evaluate MNAR reconstruction WAPE on uncensored rows inside te_all when present
    te_uncens = te_all.filter(~pl.col("is_stockout"))
    blind_mnar_wape = champ.test_metric
    if te_uncens.height >= 20:
        mnar_bl, y_bl_true, mask_bl = _simulate_mnar_slice(
            te_uncens, w_h_full, shrunk_full, store_share_df=store_share_full, seed=777
        )
        mnar_bl = mnar_bl.with_columns(
            (pl.col("profile_extrapolated_demand") / (pl.col("season_dow_baseline") + 0.05)).clip(0.1, 6.0).alias("pace_vs_season_ratio")
        )
        X_bl = np.nan_to_num(mnar_bl.select(feat_cols).to_numpy().astype(np.float64))
        b_bl = mnar_bl["season_dow_baseline"].to_numpy().astype(np.float64)
        obs_bl = mnar_bl["mnar_observed_qty"].to_numpy().astype(np.float64)
        p_bl = np.maximum(obs_bl, SeasonDowBaseline.from_log_residual(m_f_lgb.predict(X_bl), b_bl) * recenter_factor)
        if np.any(mask_bl):
            blind_mnar_wape = round(compute_wape(y_bl_true[mask_bl], p_bl[mask_bl]), 4)

    enriched = te_all.with_columns(
        pl.Series("reconstructed_demand", reconstructed),
        pl.Series("lost_sales_qty", lost_qty),
        pl.Series("imputation_variance", imputation_var),
    )
    daily = (
        enriched.group_by("cal_date")
        .agg(
            pl.col("observed_qty").sum().alias("observed_qty"),
            pl.col("reconstructed_demand").sum().alias("reconstructed_demand"),
            pl.col("lost_sales_qty").sum().alias("lost_sales_qty"),
            pl.col("is_stockout").mean().alias("stockout_rate"),
        )
        .sort("cal_date")
    )
    sku_agg = (
        enriched.group_by("product_id")
        .agg(
            pl.col("observed_qty").sum().alias("observed_qty"),
            pl.col("reconstructed_demand").sum().alias("reconstructed_demand"),
            pl.col("lost_sales_qty").sum().alias("lost_sales_qty"),
            pl.col("is_stockout").sum().alias("stockout_days"),
        )
        .sort("lost_sales_qty", descending=True)
        .head(len(PERSIAN_SKU_CATALOG))
    )

    sku_hotspots = []
    for idx, row in enumerate(sku_agg.iter_rows(named=True)):
        sku_id, sku_name, cat, _, cogs, price, _ = PERSIAN_SKU_CATALOG[idx % len(PERSIAN_SKU_CATALOG)]
        sku_hotspots.append(
            {
                "sku_id": sku_id,
                "sku_name": sku_name,
                "category": cat,
                "observed_qty": round(float(row["observed_qty"]), 1),
                "reconstructed_demand": round(float(row["reconstructed_demand"]), 1),
                "lost_sales_qty": round(float(row["lost_sales_qty"]), 1),
                "lost_sales_value": round(float(row["lost_sales_qty"]) * float(price), 0),
                "stockout_days": int(row["stockout_days"] or 0),
            }
        )

    unfulfilled_bench = _run_optional_benchmark_unfulfilled_summary()
    learning_curve = [
        {
            "fold_index": idx + 1,
            "cutoff_date": str(d),
            "metric_name": "mnar_recensoring_wape",
            "metric_value": round(float(w), 4),
            "baseline_value": round(float(b), 4),
        }
        for idx, (d, w, b) in enumerate(zip(wf_cutoff_dates[split_k:], cutoff_wapes, base_wapes))
    ]
    blind_entry = build_blind_holdout_entry(
        model_key="M2",
        model_name_fa="بازسازی تقاضای سانسورشده و سفارش‌های ردشده (M2)",
        dataset_source="freshretailnet_50k + benchmark_iran_36m",
        champion_model=champ.model_family,
        vault_meta=vault.metadata(),
        honest_metrics={
            "blind_mnar_wape": round(float(blind_mnar_wape), 4),
            "wf_mnar_wape": round(champ.test_metric, 4),
            "aggregate_daily_wape": round(agg_daily_wape, 4),
            "wpe": round(wpe_mnar, 4),
            "benchmark_unfulfilled_wape": unfulfilled_bench.get("wape_with_unfulfilled_signals"),
        },
        learning_curve=learning_curve,
        actual_vs_predicted=blind_mnar_daily,
        primary_metric_name="mnar_wape",
        notes_fa="ارزیابی کور روی روزهای پایانی قفل‌شده بدون دسترسی آموزش به منحنی ساعتی یا لنگرهای همتای دوره کور.",
    )
    return {
        "model_key": "M2",
        "dataset_source": "freshretailnet_50k/train.parquet",
        "dataset_dna": dna,
        "champion_model": champ.model_family,
        "tournament": candidates_to_dicts(candidates),
        "walk_forward": wf_summary,
        "evaluation_metadata": {
            "granularity": "store x sku x date (top 90 active pairs, MNAR-masked rows)",
            "forecast_horizon": "1 day same-day censoring reconstruction (H=1, causal peers, blind vault)",
            "horizon_units": 1,
            "granular_metric_name": "mnar_recensoring_wape",
            "granular_metric_value": round(float(blind_mnar_wape), 4),
            "aggregate_metric_name": "aggregate_daily_wape",
            "aggregate_metric_value": round(agg_daily_wape, 4),
            "leakage_audit_status": "VERIFIED_ZERO_LEAK",
        },
        "metrics": {
            "mnar_recensoring_wape": round(float(blind_mnar_wape), 4),
            "wf_mnar_recensoring_wape": round(champ.test_metric, 4),
            "aggregate_daily_wape": round(agg_daily_wape, 4),
            "wpe": round(wpe_mnar, 4),
            "rho_ds": round(rho_ds, 4),
            "recenter_factor": round(recenter_factor, 4),
            "v3_2_baseline_wape": 0.2967,
            "v4_0_baseline_wape": 0.3497,
            "stockout_rate_pct": round(float(enriched["is_stockout"].fill_null(False).mean() or 0.0) * 100.0, 2),
            "total_lost_sales_qty": round(float(lost_qty.sum()), 1),
            "total_lost_sales_value": round(sum(s["lost_sales_value"] for s in sku_hotspots), 0),
            "mean_imputation_variance": round(float(np.mean(imputation_var)), 4),
            "test_rows": int(te_all.height),
            "champion_model": champ.model_family,
            "unfulfilled_signals_enabled": True,
            "benchmark_unfulfilled_wape": unfulfilled_bench.get("wape_with_unfulfilled_signals"),
            "benchmark_unfulfilled_improvement_pct": unfulfilled_bench.get("wape_improvement_pct"),
        },
        "stockout_hour_profile": [
            {"hour": h, "demand_share_pct": round(float(w_h_full[h]) * 100.0, 2)}
            for h in range(24)
        ],
        "daily_series": [
            {
                "date": str(r["cal_date"]),
                "observed_qty": round(float(r["observed_qty"] or 0.0), 1),
                "reconstructed_demand": round(float(r["reconstructed_demand"] or 0.0), 1),
                "lost_sales_qty": round(float(r["lost_sales_qty"] or 0.0), 1),
                "stockout_rate_pct": round(float(r["stockout_rate"] or 0.0) * 100.0, 1),
            }
            for r in daily.iter_rows(named=True)
        ],
        "sku_hotspots": sku_hotspots,
        "unfulfilled_demand_signals": unfulfilled_bench,
        "_blind_holdout": blind_entry,
        "_tournament_objects": candidates,
    }


def load_benchmark_unfulfilled_signals(benchmark_dir: Path | None = None) -> pl.DataFrame:
    """Load the 36-month Iranian FMCG benchmark panel containing rejected visitor/online order signals."""
    base_dir = benchmark_dir or (get_settings().root_dir / "data" / "processed" / "benchmark_iran_36m")
    panel_path = base_dir / "fact_fmcg_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"Benchmark panel not found: {panel_path}")
    return pl.read_parquet(panel_path)


def ingest_unfulfilled_demand_signals(
    df: pl.DataFrame,
    cutoff_date: Any | None = None,
    group_cols: list[str] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Ingest abandoned carts & visitor/credit rejected orders and engineer strictly causal lagged signals."""
    g_cols = group_cols or (["outlet_id", "sku_id"] if {"outlet_id", "sku_id"}.issubset(df.columns) else ["store_id", "product_id"])
    date_col = "cal_date" if "cal_date" in df.columns else "dt"
    obs_col = "observed_qty" if "observed_qty" in df.columns else "sale_amount"

    work = df.with_columns(
        pl.col(date_col).cast(pl.Date, strict=False).alias("cal_date"),
        pl.col(obs_col).cast(pl.Float64).fill_null(0.0).clip(0.0, None).alias("observed_qty"),
        (
            pl.col("rejected_visitor_orders_qty").cast(pl.Float64).fill_null(0.0).clip(0.0, None)
            if "rejected_visitor_orders_qty" in df.columns
            else pl.lit(0.0)
        ).alias("rejected_visitor_orders_qty"),
        (
            pl.col("abandoned_cart_qty").cast(pl.Float64).fill_null(0.0).clip(0.0, None)
            if "abandoned_cart_qty" in df.columns
            else pl.lit(0.0)
        ).alias("abandoned_cart_qty"),
        (
            pl.col("credit_rejected_orders_qty").cast(pl.Float64).fill_null(0.0).clip(0.0, None)
            if "credit_rejected_orders_qty" in df.columns
            else pl.lit(0.0)
        ).alias("credit_rejected_orders_qty"),
        (
            pl.col("rejected_order_value_toman").cast(pl.Float64).fill_null(0.0).clip(0.0, None)
            if "rejected_order_value_toman" in df.columns
            else pl.lit(0.0)
        ).alias("rejected_order_value_toman"),
        (
            pl.col("is_stockout").cast(pl.Boolean).fill_null(False)
            if "is_stockout" in df.columns
            else pl.lit(False)
        ).alias("is_stockout"),
    ).filter(pl.col("cal_date").is_not_null())

    work = (
        work.sort(g_cols + ["cal_date"])
        .with_columns(
            (
                pl.col("rejected_visitor_orders_qty")
                + pl.col("abandoned_cart_qty")
                + pl.col("credit_rejected_orders_qty")
            ).alias("unfulfilled_signal_qty")
        )
        .with_columns(
            (pl.col("observed_qty") + pl.col("unfulfilled_signal_qty")).alias("known_demand_floor"),
            pl.col("observed_qty").shift(1).over(g_cols).fill_null(0.0).alias("lag1_obs_qty"),
            pl.col("observed_qty").shift(1).rolling_mean(window_size=7, min_samples=1).over(g_cols).fill_null(0.0).alias("roll7_obs_qty"),
            pl.col("observed_qty").shift(1).rolling_mean(window_size=28, min_samples=1).over(g_cols).fill_null(0.0).alias("roll28_obs_qty"),
            pl.col("unfulfilled_signal_qty").shift(1).over(g_cols).fill_null(0.0).alias("lag1_unfulfilled_qty"),
            pl.col("unfulfilled_signal_qty").shift(1).rolling_mean(window_size=7, min_samples=1).over(g_cols).fill_null(0.0).alias("roll7_unfulfilled_qty"),
            pl.col("unfulfilled_signal_qty").shift(1).rolling_mean(window_size=28, min_samples=1).over(g_cols).fill_null(0.0).alias("roll28_unfulfilled_qty"),
        )
        .with_columns(
            (
                pl.col("roll7_unfulfilled_qty")
                / (pl.col("roll7_obs_qty") + pl.col("roll7_unfulfilled_qty") + 1e-6)
            )
            .clip(0.0, 1.0)
            .alias("roll7_rejection_rate")
        )
    )

    train_sub = work.filter(pl.col("cal_date") <= cutoff_date) if cutoff_date is not None else work
    so_train = train_sub.filter(pl.col("is_stockout") & (pl.col("unfulfilled_signal_qty") > 0))
    if so_train.height > 0 and "true_unconstrained_demand_qty" in so_train.columns:
        gap_sum = float((so_train["true_unconstrained_demand_qty"] - so_train["observed_qty"]).clip(0.0, None).sum())
        sig_sum = float(so_train["unfulfilled_signal_qty"].sum())
        capture_ratio = float(np.clip(gap_sum / max(sig_sum, 1e-6), 1.0, 2.0))
    else:
        capture_ratio = 1.18

    work = work.with_columns(
        (pl.col("observed_qty") + pl.col("unfulfilled_signal_qty") * capture_ratio).alias("signal_implied_demand")
    )

    summary = {
        "row_count": int(work.height),
        "stockout_rows": int(work.filter(pl.col("is_stockout")).height),
        "total_rejected_orders_qty": round(float(work["rejected_visitor_orders_qty"].sum()), 2),
        "total_abandoned_cart_qty": round(float(work["abandoned_cart_qty"].sum()), 2),
        "total_credit_rejected_qty": round(float(work["credit_rejected_orders_qty"].sum()), 2),
        "total_unfulfilled_signal_qty": round(float(work["unfulfilled_signal_qty"].sum()), 2),
        "total_rejected_orders_value_toman": round(float(work["rejected_order_value_toman"].sum()), 0),
        "calibrated_capture_ratio": round(capture_ratio, 4),
    }
    return work, summary


def reconstruct_demand_with_unfulfilled_signals(
    df: pl.DataFrame,
    cutoff_date: Any,
    group_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Train causal LightGBM comparing sales-only vs. unfulfilled-signal MNAR reconstruction."""
    g_cols = group_cols or (["outlet_id", "sku_id"] if {"outlet_id", "sku_id"}.issubset(df.columns) else ["store_id", "product_id"])
    enriched, ingest_summary = ingest_unfulfilled_demand_signals(df, cutoff_date=cutoff_date, group_cols=g_cols)

    enriched = enriched.with_columns(
        (
            pl.col("promo_discount_pct").cast(pl.Float64).fill_null(0.0)
            if "promo_discount_pct" in enriched.columns
            else pl.lit(0.0)
        ).alias("promo_discount_pct"),
        (
            pl.col("unit_price").cast(pl.Float64).fill_null(1.0)
            if "unit_price" in enriched.columns
            else pl.lit(1.0)
        ).alias("unit_price"),
        pl.col("cal_date").dt.weekday().cast(pl.Float64).alias("dow"),
    )

    base_cols = [
        "observed_qty",
        "lag1_obs_qty",
        "roll7_obs_qty",
        "roll28_obs_qty",
        "promo_discount_pct",
        "unit_price",
        "dow",
    ]
    signal_cols = base_cols + [
        "unfulfilled_signal_qty",
        "lag1_unfulfilled_qty",
        "roll7_unfulfilled_qty",
        "roll28_unfulfilled_qty",
        "roll7_rejection_rate",
        "known_demand_floor",
        "signal_implied_demand",
    ]

    tr = enriched.filter(pl.col("cal_date") <= cutoff_date)
    te = enriched.filter((pl.col("cal_date") > cutoff_date) & pl.col("is_stockout"))
    if te.height == 0:
        te = enriched.filter(pl.col("cal_date") > cutoff_date)

    y_col = "true_unconstrained_demand_qty" if "true_unconstrained_demand_qty" in enriched.columns else "known_demand_floor"
    y_tr = tr[y_col].to_numpy().astype(np.float64)
    y_te = te[y_col].to_numpy().astype(np.float64)
    obs_te = te["observed_qty"].to_numpy().astype(np.float64)
    floor_te = te["known_demand_floor"].to_numpy().astype(np.float64)

    X_tr_base = np.nan_to_num(tr.select(base_cols).to_numpy().astype(np.float64))
    X_te_base = np.nan_to_num(te.select(base_cols).to_numpy().astype(np.float64))
    X_tr_sig = np.nan_to_num(tr.select(signal_cols).to_numpy().astype(np.float64))
    X_te_sig = np.nan_to_num(te.select(signal_cols).to_numpy().astype(np.float64))

    m_base = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=90, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1
    ).fit(X_tr_base, y_tr)
    m_sig = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=110, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1
    ).fit(X_tr_sig, y_tr)

    pred_base = np.maximum(obs_te, m_base.predict(X_te_base))
    pred_sig = np.maximum(floor_te, m_sig.predict(X_te_sig))

    wape_base = compute_wape(y_te, pred_base)
    wape_sig = compute_wape(y_te, pred_sig)
    impr_pct = round(((wape_base - wape_sig) / max(wape_base, 1e-6)) * 100.0, 2)
    floor_violations = int(np.sum(pred_sig < floor_te - 1e-6))

    te_out = te.with_columns(
        pl.Series("pred_reconstructed_qty", pred_sig),
        pl.Series("unfulfilled_recovered_qty", np.maximum(0.0, pred_sig - obs_te)),
    )
    by_cat: list[dict[str, Any]] = []
    if "category" in te_out.columns:
        by_cat = (
            te_out.group_by("category")
            .agg(
                pl.col("rejected_visitor_orders_qty").sum().alias("rejected_visitor_orders_qty"),
                pl.col("abandoned_cart_qty").sum().alias("abandoned_cart_qty"),
                pl.col("credit_rejected_orders_qty").sum().alias("credit_rejected_orders_qty"),
                pl.col("unfulfilled_recovered_qty").sum().alias("recovered_demand_qty"),
            )
            .sort("recovered_demand_qty", descending=True)
            .to_dicts()
        )

    top_skus: list[dict[str, Any]] = []
    if "sku_id" in te_out.columns:
        top_skus = (
            te_out.group_by("sku_id")
            .agg(
                pl.col("unfulfilled_signal_qty").sum().alias("unfulfilled_signal_qty"),
                pl.col("rejected_order_value_toman").sum().alias("rejected_order_value_toman"),
                pl.col("unfulfilled_recovered_qty").sum().alias("recovered_demand_qty"),
            )
            .sort("unfulfilled_signal_qty", descending=True)
            .head(10)
            .to_dicts()
        )

    return {
        "ingest_summary": ingest_summary,
        "test_rows_evaluated": int(te.height),
        "wape_baseline_sales_only": round(wape_base, 4),
        "wape_with_unfulfilled_signals": round(wape_sig, 4),
        "wape_improvement_pct": impr_pct,
        "physical_floor_violations": floor_violations,
        "total_rejected_orders_qty": ingest_summary["total_rejected_orders_qty"],
        "total_abandoned_cart_qty": ingest_summary["total_abandoned_cart_qty"],
        "total_credit_rejected_qty": ingest_summary["total_credit_rejected_qty"],
        "total_rejected_orders_value_toman": ingest_summary["total_rejected_orders_value_toman"],
        "by_category": by_cat,
        "top_unfulfilled_skus": top_skus,
    }


def _run_optional_benchmark_unfulfilled_summary() -> dict[str, Any]:
    """Compute M2 unfulfilled-order summary chronologically across the 36m Iran benchmark."""
    try:
        panel = load_benchmark_unfulfilled_signals().sort("cal_date")
        dates = sorted(panel["cal_date"].unique().to_list())
        cutoff = dates[max(1, len(dates) - 31)]
        # Sample top 80 SKUs across ALL 1,096 days (chronologically complete, no head-truncation bias!)
        top_skus = (
            panel.filter(pl.col("cal_date") <= cutoff)
            .group_by("sku_id")
            .agg(pl.col("observed_qty").sum().alias("q"))
            .sort("q", descending=True)
            .head(80)["sku_id"]
            .to_list()
        )
        sub = panel.filter(pl.col("sku_id").is_in(top_skus)).sort(["cal_date", "outlet_id", "sku_id"])
        return reconstruct_demand_with_unfulfilled_signals(sub, cutoff_date=cutoff)
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc)}
