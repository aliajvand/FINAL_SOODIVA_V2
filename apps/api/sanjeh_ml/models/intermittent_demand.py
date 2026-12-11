"""ABC-XYZ Intermittent Demand Engine: Strictly Causal Classification + Vectorized Croston-SBA & TSB."""
from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import gamma

from apps.api.sanjeh_ml.core.calibration import enforce_non_crossing_quantiles
from apps.api.sanjeh_ml.core.metrics import compute_bias, compute_wape


def classify_abc_xyz_strict_causal(
    df: pl.DataFrame,
    *,
    sku_col: str = "sku_id",
    date_col: str = "cal_date",
    qty_col: str = "observed_qty",
    price_col: str | None = "unit_price",
    revenue_col: str | None = None,
    cutoff_date: Any | None = None,
) -> pl.DataFrame:
    """Classify SKUs strictly on historical window (t <= cutoff_date) into ABC (80/15/5 revenue) & XYZ (Syntetos-Boylan)."""
    hist = df.filter(pl.col(date_col) <= cutoff_date) if cutoff_date is not None else df
    if hist.height == 0:
        return pl.DataFrame(
            schema={
                sku_col: pl.Utf8,
                "total_revenue": pl.Float64,
                "revenue_share_pct": pl.Float64,
                "abc_class": pl.Utf8,
                "adi": pl.Float64,
                "cv2": pl.Float64,
                "zero_ratio": pl.Float64,
                "syntetos_boylan_quadrant": pl.Utf8,
                "xyz_class": pl.Utf8,
                "abc_xyz_class": pl.Utf8,
                "recommended_engine": pl.Utf8,
            }
        )

    if revenue_col and revenue_col in hist.columns:
        rev_expr = pl.col(revenue_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None)
    elif price_col and price_col in hist.columns:
        rev_expr = (
            pl.col(qty_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None)
            * pl.col(price_col).cast(pl.Float64, strict=False).fill_null(1.0).clip(0.0, None)
        )
    else:
        rev_expr = pl.col(qty_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None)

    sku_stats = (
        hist.with_columns(
            pl.col(qty_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None).alias("_q"),
            rev_expr.alias("_rev"),
        )
        .group_by([sku_col, date_col])
        .agg(pl.col("_q").sum().alias("_q"), pl.col("_rev").sum().alias("_rev"))
        .group_by(sku_col)
        .agg(
            pl.col("_rev").sum().alias("total_revenue"),
            pl.len().cast(pl.Float64).alias("_n_periods"),
            (pl.col("_q") > 1e-9).sum().cast(pl.Float64).alias("_n_nz"),
            (pl.col("_q") <= 1e-9).mean().cast(pl.Float64).alias("zero_ratio"),
            pl.col("_q").filter(pl.col("_q") > 1e-9).mean().fill_null(0.0).alias("_nz_mean"),
            pl.col("_q").filter(pl.col("_q") > 1e-9).std().fill_null(0.0).alias("_nz_std"),
        )
        .with_columns(
            (pl.col("_n_periods") / pl.col("_n_nz").clip(1.0, None)).alias("adi"),
            ((pl.col("_nz_std") / (pl.col("_nz_mean") + 1e-9)) ** 2).alias("cv2"),
        )
        .sort(["total_revenue", sku_col], descending=[True, False])
    )

    total_rev = float(sku_stats["total_revenue"].sum() or 0.0)
    revs = sku_stats["total_revenue"].to_numpy()
    cum_prior = np.zeros(len(revs), dtype=np.float64)
    if len(revs) > 1 and total_rev > 1e-9:
        cum_prior[1:] = np.cumsum(revs[:-1]) / total_rev

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(sku_stats.iter_rows(named=True)):
        share_pct = (float(r["total_revenue"]) / max(1e-9, total_rev)) * 100.0 if total_rev > 1e-9 else 0.0
        prior_share = float(cum_prior[idx])
        if prior_share < 0.80:
            abc = "A"
        elif prior_share < 0.95:
            abc = "B"
        else:
            abc = "C"

        adi = float(r["adi"])
        cv2 = float(r["cv2"])
        zr = float(r["zero_ratio"])

        if adi < 1.32 and cv2 < 0.49:
            quad = "SMOOTH"
        elif adi < 1.32 and cv2 >= 0.49:
            quad = "ERRATIC"
        elif adi >= 1.32 and cv2 < 0.49:
            quad = "INTERMITTENT"
        else:
            quad = "LUMPY"

        if zr >= 0.35 or quad in ("INTERMITTENT", "LUMPY"):
            xyz = "Z"
            engine = "CROSTON_SBA_TSB"
        elif quad == "ERRATIC":
            xyz = "Y"
            engine = "LGBM_TWEEDIE_POISSON"
        else:
            xyz = "X"
            engine = "LGBM_TWEEDIE_POISSON"

        rows.append(
            {
                sku_col: str(r[sku_col]),
                "total_revenue": round(float(r["total_revenue"]), 2),
                "revenue_share_pct": round(share_pct, 3),
                "abc_class": abc,
                "adi": round(adi, 4),
                "cv2": round(cv2, 4),
                "zero_ratio": round(zr, 4),
                "syntetos_boylan_quadrant": quad,
                "xyz_class": xyz,
                "abc_xyz_class": f"{abc}{xyz}",
                "recommended_engine": engine,
            }
        )

    return pl.DataFrame(rows)


def croston_sba_forecast_batch(
    y_hist: np.ndarray,
    horizon: int = 1,
    alpha: float = 0.15,
) -> dict[str, np.ndarray]:
    """Vectorized Syntetos-Boylan Approximation (Croston-SBA) for 1D or 2D (n_series, T) histories."""
    arr = np.asarray(y_hist, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_series, t_len = arr.shape
    if t_len == 0:
        h = max(1, int(horizon))
        zeros = np.zeros((n_series, h), dtype=np.float64)
        return {
            "point_forecast": zeros,
            "fitted": np.zeros((n_series, 0), dtype=np.float64),
            "demand_size": np.zeros(n_series, dtype=np.float64),
            "interval_est": np.ones(n_series, dtype=np.float64),
            "demand_prob": np.zeros(n_series, dtype=np.float64),
        }

    a = float(np.clip(alpha, 0.01, 0.90))
    sba_factor = 1.0 - 0.5 * a

    # Initialize demand size z_0 from first positive occurrence or small positive fallback
    nz_mask = arr > 1e-9
    has_any = np.any(nz_mask, axis=1)
    first_idx = np.argmax(nz_mask, axis=1)
    z = np.where(has_any, arr[np.arange(n_series), first_idx], 0.0)
    p = np.ones(n_series, dtype=np.float64)
    q = np.ones(n_series, dtype=np.float64)
    fitted = np.zeros((n_series, t_len), dtype=np.float64)

    for t in range(t_len):
        fitted[:, t] = np.where(z > 0.0, sba_factor * (z / np.maximum(p, 1.0)), 0.0)
        y_t = arr[:, t]
        pos = y_t > 1e-9
        z = np.where(pos, z + a * (y_t - z), z)
        p = np.where(pos, p + a * (q - p), p)
        q = np.where(pos, 1.0, q + 1.0)

    p_safe = np.maximum(p, 1.0)
    rate = np.maximum(0.0, sba_factor * (z / p_safe))
    point = np.repeat(rate[:, None], max(1, int(horizon)), axis=1)
    return {
        "point_forecast": point,
        "fitted": fitted,
        "demand_size": z,
        "interval_est": p_safe,
        "demand_prob": np.clip(1.0 / p_safe, 0.0, 1.0),
    }


def tsb_forecast_batch(
    y_hist: np.ndarray,
    horizon: int = 1,
    alpha_d: float = 0.15,
    alpha_p: float = 0.15,
) -> dict[str, np.ndarray]:
    """Vectorized Teunter-Syntetos-Babai (TSB) intermittent demand forecaster with obsolescence decay."""
    arr = np.asarray(y_hist, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_series, t_len = arr.shape
    if t_len == 0:
        h = max(1, int(horizon))
        zeros = np.zeros((n_series, h), dtype=np.float64)
        return {
            "point_forecast": zeros,
            "fitted": np.zeros((n_series, 0), dtype=np.float64),
            "demand_size": np.zeros(n_series, dtype=np.float64),
            "demand_prob": np.zeros(n_series, dtype=np.float64),
        }

    ad = float(np.clip(alpha_d, 0.01, 0.90))
    ap = float(np.clip(alpha_p, 0.01, 0.90))

    nz_mask = arr > 1e-9
    has_any = np.any(nz_mask, axis=1)
    first_idx = np.argmax(nz_mask, axis=1)
    z = np.where(has_any, arr[np.arange(n_series), first_idx], 0.0)
    d = np.clip(np.mean(nz_mask[:, : min(7, t_len)], axis=1), 0.02, 1.0)
    fitted = np.zeros((n_series, t_len), dtype=np.float64)

    for t in range(t_len):
        fitted[:, t] = np.maximum(0.0, d * z)
        y_t = arr[:, t]
        occ = (y_t > 1e-9).astype(np.float64)
        d = d + ap * (occ - d)
        z = np.where(y_t > 1e-9, z + ad * (y_t - z), z)

    rate = np.maximum(0.0, d * z)
    point = np.repeat(rate[:, None], max(1, int(horizon)), axis=1)
    return {
        "point_forecast": point,
        "fitted": fitted,
        "demand_size": z,
        "demand_prob": np.clip(d, 0.0, 1.0),
    }


def zero_inflated_quantile_intervals(
    demand_prob: np.ndarray,
    size_mean: np.ndarray,
    size_std: np.ndarray,
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
) -> dict[str, np.ndarray]:
    """Compute non-crossing zero-inflated Gamma quantile intervals (P10, P50, P90) for intermittent series."""
    prob = np.clip(np.asarray(demand_prob, dtype=np.float64), 1e-4, 1.0)
    mu = np.maximum(0.0, np.asarray(size_mean, dtype=np.float64))
    sd = np.maximum(1e-3, np.asarray(size_std, dtype=np.float64))
    p0 = 1.0 - prob

    shape_k = np.clip((mu / sd) ** 2, 0.5, 25.0)
    scale_theta = np.maximum(1e-6, mu / shape_k)

    out_q: dict[float, np.ndarray] = {}
    for q in quantiles:
        vals = np.zeros_like(prob, dtype=np.float64)
        active = (q > p0) & (mu > 1e-9)
        if np.any(active):
            cond_q = np.clip((q - p0[active]) / np.maximum(1e-6, 1.0 - p0[active]), 1e-4, 0.999)
            vals[active] = gamma.ppf(cond_q, a=shape_k[active], scale=scale_theta[active])
        out_q[q] = np.clip(np.nan_to_num(vals, nan=0.0), 0.0, None)

    q_lo, q_mid, q_hi = enforce_non_crossing_quantiles(
        out_q[quantiles[0]], out_q[quantiles[1]], out_q[quantiles[2]]
    )
    return {"p10": q_lo, "p50": q_mid, "p90": q_hi}


def route_and_forecast_abc_xyz(
    df: pl.DataFrame,
    *,
    cutoff_date: Any,
    sku_col: str = "sku_id",
    date_col: str = "cal_date",
    qty_col: str = "observed_qty",
    price_col: str = "unit_price",
    horizon_days: int = 14,
) -> dict[str, Any]:
    """Route X/Y SKUs to Tweedie/Poisson LightGBM and Z SKUs to best-of (Croston-SBA, TSB)."""
    t0 = time.perf_counter()
    abc_xyz_df = classify_abc_xyz_strict_causal(
        df,
        sku_col=sku_col,
        date_col=date_col,
        qty_col=qty_col,
        price_col=price_col,
        cutoff_date=cutoff_date,
    )
    class_map = {r[sku_col]: r for r in abc_xyz_df.iter_rows(named=True)}

    agg = (
        df.with_columns(pl.col(qty_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None).alias("_y"))
        .group_by([sku_col, date_col])
        .agg(pl.col("_y").sum().alias("_y"))
        .sort([sku_col, date_col])
    )

    # Strictly causal lags for tree routing
    feat = agg.with_columns(
        pl.col("_y").shift(1).over(sku_col).fill_null(0.0).alias("lag1"),
        pl.col("_y").shift(7).over(sku_col).fill_null(0.0).alias("lag7"),
        pl.col("_y").shift(1).rolling_mean(window_size=7, min_samples=1).over(sku_col).fill_null(0.0).alias("roll7"),
        pl.col("_y").shift(1).rolling_mean(window_size=28, min_samples=1).over(sku_col).fill_null(0.0).alias("roll28"),
        (pl.col("_y") <= 1e-9).cast(pl.Float64).shift(1).rolling_mean(window_size=14, min_samples=1).over(sku_col).fill_null(0.0).alias("zero_rate_14"),
    )

    tr_df = feat.filter(pl.col(date_col) <= cutoff_date)
    all_dates = sorted(feat[date_col].unique().to_list())
    fut_dates = [d for d in all_dates if d > cutoff_date][: max(1, int(horizon_days))]
    te_df = feat.filter(pl.col(date_col).is_in(fut_dates))

    xy_skus = {sk for sk, meta in class_map.items() if meta["xyz_class"] in ("X", "Y")}
    z_skus = {sk for sk, meta in class_map.items() if meta["xyz_class"] == "Z"}

    # 1. X/Y SKUs -> LightGBM Tweedie with strictly causal horizon-safe recursive rollout (zero teacher forcing!)
    f_cols = ["lag1", "lag7", "roll7", "roll28", "zero_rate_14"]
    tr_xy = tr_df.filter(pl.col(sku_col).is_in(list(xy_skus))) if xy_skus else tr_df.head(0)
    te_xy = te_df.filter(pl.col(sku_col).is_in(list(xy_skus))) if xy_skus else te_df.head(0)

    xy_preds = np.zeros(te_xy.height, dtype=np.float64)
    if tr_xy.height >= 15 and te_xy.height > 0:
        X_tr_xy = np.nan_to_num(tr_xy.select(f_cols).to_numpy().astype(np.float64))
        y_tr_xy = tr_xy["_y"].to_numpy().astype(np.float64)
        lgb_xy = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.25,
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=24,
            max_bin=255,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_tr_xy, y_tr_xy)

        # Build per-SKU history buffer strictly <= cutoff_date and step day-by-day with own predicted y_hat
        hist_buf: dict[str, list[float]] = {}
        for sk in xy_skus:
            arr_h = tr_xy.filter(pl.col(sku_col) == sk).sort(date_col)["_y"].to_numpy().astype(np.float64)
            hist_buf[sk] = arr_h[-28:].tolist()

        te_dates = te_xy[date_col].to_list()
        te_skus = te_xy[sku_col].to_list()
        date_pos: dict[Any, list[int]] = {}
        for pos, d in enumerate(te_dates):
            date_pos.setdefault(d, []).append(pos)

        for d in sorted(date_pos.keys()):
            idxs = date_pos[d]
            X_step = np.zeros((len(idxs), len(f_cols)), dtype=np.float64)
            for r_i, pos in enumerate(idxs):
                buf = hist_buf.get(str(te_skus[pos]), [])
                X_step[r_i, 0] = buf[-1] if buf else 0.0
                X_step[r_i, 1] = buf[-7] if len(buf) >= 7 else (buf[0] if buf else 0.0)
                X_step[r_i, 2] = float(np.mean(buf[-7:])) if buf else 0.0
                X_step[r_i, 3] = float(np.mean(buf[-28:])) if buf else 0.0
                X_step[r_i, 4] = float(np.mean([1.0 if v <= 1e-9 else 0.0 for v in buf[-14:]])) if buf else 0.0
            p_step = np.clip(lgb_xy.predict(X_step), 0.0, None)
            for r_i, pos in enumerate(idxs):
                yh = float(p_step[r_i])
                xy_preds[pos] = yh
                hist_buf.setdefault(str(te_skus[pos]), []).append(yh)

    # 2. Z SKUs -> Vectorized Croston-SBA & TSB selection strictly on historical tail <= cutoff_date
    z_list = sorted(z_skus)
    z_point_map: dict[str, float] = {}
    z_intervals_map: dict[str, tuple[float, float, float]] = {}
    z_winner_counts = {"CROSTON_SBA": 0, "TSB": 0}

    if z_list:
        tr_z = tr_df.filter(pl.col(sku_col).is_in(z_list)).sort([sku_col, date_col])
        series_list: list[np.ndarray] = []
        valid_z_skus: list[str] = []
        for sk in z_list:
            arr_s = tr_z.filter(pl.col(sku_col) == sk)["_y"].to_numpy().astype(np.float64)
            if arr_s.size > 0:
                series_list.append(arr_s)
                valid_z_skus.append(sk)

        if series_list:
            max_len = max(len(a) for a in series_list)
            mat = np.zeros((len(series_list), max_len), dtype=np.float64)
            for idx, a in enumerate(series_list):
                mat[idx, max_len - len(a) :] = a

            sba_res = croston_sba_forecast_batch(mat, horizon=1, alpha=0.10)
            tsb_res = tsb_forecast_batch(mat, horizon=1, alpha_d=0.10, alpha_p=0.10)

            tail_k = max(4, min(28, max_len // 3))
            y_tail = mat[:, -tail_k:]
            f_sba = sba_res["fitted"][:, -tail_k:]
            f_tsb = tsb_res["fitted"][:, -tail_k:]
            if tail_k >= 14:
                n_blk = tail_k // 7
                y_blk = y_tail[:, : n_blk * 7].reshape(len(series_list), n_blk, 7).sum(axis=2)
                sba_blk = f_sba[:, : n_blk * 7].reshape(len(series_list), n_blk, 7).sum(axis=2)
                tsb_blk = f_tsb[:, : n_blk * 7].reshape(len(series_list), n_blk, 7).sum(axis=2)
                err_sba = np.sum(np.abs(y_blk - sba_blk), axis=1)
                err_tsb = np.sum(np.abs(y_blk - tsb_blk), axis=1)
            else:
                err_sba = np.sum((y_tail - f_sba) ** 2, axis=1)
                err_tsb = np.sum((y_tail - f_tsb) ** 2, axis=1)
            use_tsb = err_tsb < err_sba

            chosen_point = np.where(use_tsb, tsb_res["point_forecast"][:, 0], sba_res["point_forecast"][:, 0])
            chosen_prob = np.where(use_tsb, tsb_res["demand_prob"], sba_res["demand_prob"])
            chosen_size = np.where(use_tsb, tsb_res["demand_size"], sba_res["demand_size"])

            size_std = np.array(
                [float(np.std(a[a > 1e-9])) if np.sum(a > 1e-9) > 1 else max(0.5, float(np.mean(a))) for a in series_list],
                dtype=np.float64,
            )
            zi_q = zero_inflated_quantile_intervals(chosen_prob, chosen_size, size_std)

            for idx, sk in enumerate(valid_z_skus):
                z_point_map[sk] = float(chosen_point[idx])
                z_intervals_map[sk] = (
                    float(zi_q["p10"][idx]),
                    float(zi_q["p50"][idx]),
                    float(zi_q["p90"][idx]),
                )
                if bool(use_tsb[idx]):
                    z_winner_counts["TSB"] += 1
                else:
                    z_winner_counts["CROSTON_SBA"] += 1

    # Assemble test predictions and evaluate strictly out-of-sample
    te_z = te_df.filter(pl.col(sku_col).is_in(z_list)) if z_list else te_df.head(0)
    z_true = te_z["_y"].to_numpy().astype(np.float64)
    z_preds = np.array([z_point_map.get(sk, 0.0) for sk in te_z[sku_col].to_list()], dtype=np.float64)
    z_naive = te_z["lag7"].to_numpy().astype(np.float64) if te_z.height > 0 else np.zeros(0, dtype=np.float64)

    all_y_true = np.concatenate([te_xy["_y"].to_numpy().astype(np.float64), z_true])
    all_y_pred = np.concatenate([xy_preds, z_preds])

    if te_z.height > 0:
        z_agg = (
            te_z.with_columns(pl.Series("_pred", z_preds), pl.Series("_naive", z_naive))
            .group_by(sku_col)
            .agg(
                pl.col("_y").sum().alias("y_sum"),
                pl.col("_pred").sum().alias("p_sum"),
                pl.col("_naive").sum().alias("n_sum"),
            )
        )
        z_horizon_wape = compute_wape(z_agg["y_sum"].to_numpy(), z_agg["p_sum"].to_numpy())
        z_naive_horizon_wape = compute_wape(z_agg["y_sum"].to_numpy(), z_agg["n_sum"].to_numpy())
    else:
        z_horizon_wape = 0.0
        z_naive_horizon_wape = 0.0

    return {
        "classification_summary": {
            "total_skus": len(class_map),
            "xy_count": len(xy_skus),
            "z_count": len(z_skus),
            "abc_counts": {c: sum(1 for v in class_map.values() if v["abc_class"] == c) for c in ("A", "B", "C")},
            "xyz_counts": {c: sum(1 for v in class_map.values() if v["xyz_class"] == c) for c in ("X", "Y", "Z")},
            "z_engine_winners": z_winner_counts,
        },
        "overall_wape": round(compute_wape(all_y_true, all_y_pred), 4),
        "overall_bias": round(compute_bias(all_y_true, all_y_pred), 4),
        "z_class_wape": round(compute_wape(z_true, z_preds), 4) if z_true.size else 0.0,
        "z_horizon_wape": round(z_horizon_wape, 4),
        "z_naive_horizon_wape": round(z_naive_horizon_wape, 4),
        "z_class_bias": round(compute_bias(z_true, z_preds), 4) if z_true.size else 0.0,
        "z_naive_wape": round(compute_wape(z_true, z_naive), 4) if z_true.size else 0.0,
        "z_intervals_sample": {k: z_intervals_map[k] for k in list(z_intervals_map.keys())[:10]},
        "abc_xyz_table": abc_xyz_df.to_dicts(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
