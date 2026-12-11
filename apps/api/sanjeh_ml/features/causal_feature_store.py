"""Causal, Point-in-Time Feature Store (9 Explicit Feature Families) for SOODIVA MVP.

Enforces:
- Strict point-in-time causality: every OBSERVED feature satisfies available_at <= origin_timestamp.
- Strict separation of origin_* and target_* dates and EX_ANTE vs OBSERVED roles.
- Dataset provenance & locale guard (Ecuador/Favorita vs Iran; never mix calendars/FX).
- Column-level lineage persisted to artifacts/feature_manifest.json.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

ROOT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_FEATURE_MANIFEST_PATH = ROOT_DIR / "artifacts" / "feature_manifest.json"
DEFAULT_FAVORITA_HOLIDAYS_CSV = (
    ROOT_DIR / "data" / "raw" / "favorita_store_sales" / "holidays_events.csv"
)


@dataclass(frozen=True)
class DatasetProvenance:
    dataset_name: str = "favorita_hierarchical_590d"
    country: str = "EC"
    currency: str = "USD"
    timezone: str = "America/Guayaquil"
    calendar_type: str = "ECUADOR_NATIONAL"
    week_convention: str = "ISO-8601"  # Monday=1 .. Sunday=7
    market_week_start_iso: int = 1  # Monday=1 for EC; Saturday=6 for IR
    weekend_isos: tuple[int, ...] = (6, 7)  # Sat/Sun for EC; Thu/Fri (4,5) for IR


EC_FAVORITA_PROVENANCE = DatasetProvenance()
IRAN_BENCHMARK_PROVENANCE = DatasetProvenance(
    dataset_name="iran_fmcg_benchmark",
    country="IR",
    currency="IRR_TOMAN",
    timezone="Asia/Tehran",
    calendar_type="IRAN_JALALI_HIJRI",
    week_convention="ISO-8601",
    market_week_start_iso=6,
    weekend_isos=(4, 5),
)


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()


def _to_polars(df: Any) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    return pl.from_pandas(df)


def load_iran_free_market_fx_gold_csv(
    fx_csv_path: Path | str | None = None,
    gold_csv_path: Path | str | None = None,
    provenance: DatasetProvenance = EC_FAVORITA_PROVENANCE,
) -> dict[str, Any]:
    """Offline CSV loader hook for Iran free-market USD (1 Toman = 10 IRR) and Gold.

    Strict Guard:
    - Returns NOT_APPLICABLE for non-Iranian datasets (e.g. Ecuador Favorita).
    - Never substitutes official/NIMA rates or zero-fills missing series.
    - Returns UNAVAILABLE_NEEDS_USER_SOURCE if Iranian dataset lacks verified CSVs.
    """
    if provenance.country != "IR":
        return {"status": "NOT_APPLICABLE", "data": None}
    if not fx_csv_path or not Path(fx_csv_path).exists():
        return {"status": "UNAVAILABLE_NEEDS_USER_SOURCE", "data": None}
    fx_df = pl.read_csv(fx_csv_path, try_parse_dates=True).sort("date")
    if "usd_toman" not in fx_df.columns:
        if "usd_irr" in fx_df.columns:
            fx_df = fx_df.with_columns((pl.col("usd_irr").cast(pl.Float64) / 10.0).alias("usd_toman"))
        else:
            return {"status": "UNAVAILABLE_NEEDS_USER_SOURCE", "data": None}
    if gold_csv_path and Path(gold_csv_path).exists():
        g_df = pl.read_csv(gold_csv_path, try_parse_dates=True).sort("date")
        if "xau_usd" in g_df.columns:
            fx_df = fx_df.join_asof(g_df.select(["date", "xau_usd"]), on="date", strategy="backward")
            fx_df = fx_df.with_columns(
                (pl.col("xau_usd").cast(pl.Float64) * pl.col("usd_toman").cast(pl.Float64)).alias(
                    "gold_local_per_troy_oz"
                )
            )
    return {"status": "ACTIVE", "data": fx_df}


def _build_ecuador_holiday_calendar(
    min_date: date,
    max_date: date,
    holidays_csv: Path | None = DEFAULT_FAVORITA_HOLIDAYS_CSV,
) -> dict[date, dict[str, Any]]:
    """Build EX_ANTE Ecuador holiday & block geometry lookup from holidays_events.csv."""
    hol_type_map = {
        "None": 0,
        "Holiday": 1,
        "Transfer": 2,
        "Additional": 3,
        "Bridge": 4,
        "Work Day": 5,
        "Event": 6,
    }
    raw_hols: dict[date, tuple[int, bool, bool]] = {}
    if holidays_csv and holidays_csv.exists():
        hdf = pl.read_csv(holidays_csv, try_parse_dates=True)
        for row in hdf.iter_rows(named=True):
            d = _to_date(row["date"])
            if d < min_date - timedelta(days=30) or d > max_date + timedelta(days=60):
                continue
            htype = str(row.get("type", "Holiday"))
            transferred = bool(row.get("transferred", False))
            locale = str(row.get("locale", "National"))
            # National holidays & non-transferred holidays are off-days
            is_work = htype == "Work Day"
            is_bridge = htype == "Bridge"
            is_hol = (not is_work) and (not transferred) and (locale in ("National", "Regional", "Local"))
            is_off = is_hol and (locale == "National")
            code = hol_type_map.get(htype, 1)
            prev = raw_hols.get(d)
            if prev is None or is_off:
                raw_hols[d] = (code, is_hol, is_off or (prev[2] if prev else False), is_bridge)  # type: ignore[assignment]

    all_days: list[date] = []
    cur = min_date - timedelta(days=15)
    end_d = max_date + timedelta(days=45)
    while cur <= end_d:
        all_days.append(cur)
        cur += timedelta(days=1)

    off_flags = []
    hol_flags = []
    for d in all_days:
        info = raw_hols.get(d)
        is_hol = bool(info[1]) if info else False
        is_off = bool(info[2]) if info else (d.isoweekday() in (6, 7))
        hol_flags.append(is_hol)
        off_flags.append(is_off)

    # Compute off-block geometry
    n = len(all_days)
    block_len = [0] * n
    pos_in_block = [0] * n
    i = 0
    while i < n:
        if off_flags[i]:
            j = i
            while j < n and off_flags[j]:
                j += 1
            blen = j - i
            for k in range(i, j):
                block_len[k] = blen
                pos_in_block[k] = k - i + 1
            i = j
        else:
            i += 1

    # Days to next holiday / next off-day
    days_to_hol = [30] * n
    days_to_off = [7] * n
    next_h = None
    next_o = None
    for idx in range(n - 1, -1, -1):
        if hol_flags[idx]:
            next_h = idx
        if off_flags[idx]:
            next_o = idx
        days_to_hol[idx] = min(30, next_h - idx) if next_h is not None else 30
        days_to_off[idx] = min(14, next_o - idx) if next_o is not None else 14

    cal: dict[date, dict[str, Any]] = {}
    for idx, d in enumerate(all_days):
        info = raw_hols.get(d)
        h_code = int(info[0]) if info else 0
        is_hol = 1.0 if hol_flags[idx] else 0.0
        is_off = 1.0 if off_flags[idx] else 0.0
        is_bridge = 1.0 if (info and len(info) > 3 and info[3]) else 0.0
        bl = block_len[idx]
        pib = pos_in_block[idx]
        cal[d] = {
            "is_holiday": is_hol,
            "holiday_type": float(h_code),
            "is_off": is_off,
            "block_len": float(bl),
            "pos_in_block": float(pib),
            "is_block_start": 1.0 if (bl > 0 and pib == 1) else 0.0,
            "is_block_end": 1.0 if (bl > 0 and pib == bl) else 0.0,
            "is_bridge": is_bridge,
            "days_to_holiday": float(days_to_hol[idx]),
            "days_to_off": float(days_to_off[idx]),
            "pre_holiday_1_3d": 1.0 if (1 <= days_to_hol[idx] <= 3) else 0.0,
        }
    return cal


def _fit_frozen_clusters(
    df: pl.DataFrame,
    fit_cutoff: date,
    id_col: str = "sku_id",
    date_col: str = "date",
    target_col: str = "units",
    n_clusters: int = 4,
) -> dict[str, dict[str, float]]:
    """Family 8: Fit deterministic KMeans clusters strictly on date <= fit_cutoff."""
    hist = df.filter(pl.col(date_col) <= fit_cutoff)
    if hist.height == 0:
        return {}
    stats = (
        hist.with_columns(
            pl.col(date_col).dt.weekday().is_in([6, 7]).cast(pl.Float64).alias("_is_wknd")
        )
        .group_by(id_col)
        .agg(
            pl.col(target_col).mean().alias("_mean"),
            pl.col(target_col).std().fill_null(0.0).alias("_std"),
            (pl.col(target_col) * pl.col("_is_wknd")).sum().alias("_wknd_sum"),
            pl.col(target_col).sum().alias("_tot_sum"),
        )
        .sort(id_col)
    )
    skus = stats[id_col].to_list()
    means = stats["_mean"].to_numpy().astype(np.float64)
    stds = stats["_std"].to_numpy().astype(np.float64)
    wknd_ratio = stats["_wknd_sum"].to_numpy().astype(np.float64) / np.maximum(
        stats["_tot_sum"].to_numpy().astype(np.float64), 1e-6
    )
    X_cl = np.column_stack(
        [
            np.log1p(np.maximum(0.0, means)),
            stds / np.maximum(means, 1e-6),
            wknd_ratio,
        ]
    )
    X_cl = np.nan_to_num(X_cl, nan=0.0, posinf=0.0, neginf=0.0)
    k = min(n_clusters, max(1, len(skus)))
    if k <= 1:
        return {str(s): {"primary_cluster_code": 0.0, **{f"cluster_flag_{i}": (1.0 if i == 0 else 0.0) for i in range(n_clusters)}} for s in skus}

    mu = X_cl.mean(axis=0)
    sd = np.where(X_cl.std(axis=0) > 1e-6, X_cl.std(axis=0), 1.0)
    X_norm = (X_cl - mu) / sd
    km = KMeans(n_clusters=k, random_state=42, n_init=3)
    labels = km.fit_predict(X_norm)
    # Canonicalize cluster IDs by ascending centroid scale so codes are deterministic
    order = np.argsort(km.cluster_centers_[:, 0])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    dists = np.linalg.norm(X_norm[:, None, :] - km.cluster_centers_[None, :, :], axis=2)

    out: dict[str, dict[str, float]] = {}
    for idx, s in enumerate(skus):
        code = remap[int(labels[idx])]
        entry: dict[str, float] = {"primary_cluster_code": float(code)}
        min_d = float(np.min(dists[idx]))
        for c_i in range(n_clusters):
            # Multi-label flag: primary or within 1.25x nearest centroid distance
            orig_c = [old for old, new in remap.items() if new == c_i]
            flag = 1.0 if (orig_c and dists[idx, orig_c[0]] <= max(1e-6, 1.25 * min_d)) else 0.0
            entry[f"cluster_flag_{c_i}"] = flag
        out[str(s)] = entry
    return out


class ForwardGaussianHMM3:
    """Family 9: 3-state Gaussian HMM (Low, Normal, High) with forward-only filtering."""

    def __init__(self) -> None:
        self.means = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        self.stds = np.array([0.8, 0.6, 0.8], dtype=np.float64)
        self.trans = np.array(
            [
                [0.75, 0.20, 0.05],
                [0.10, 0.80, 0.10],
                [0.05, 0.20, 0.75],
            ],
            dtype=np.float64,
        )
        self.init_probs = np.array([0.2, 0.6, 0.2], dtype=np.float64)

    def fit(self, z_series: np.ndarray) -> "ForwardGaussianHMM3":
        clean = z_series[np.isfinite(z_series)]
        if len(clean) < 15:
            return self
        q25, q50, q75 = np.quantile(clean, [0.20, 0.50, 0.80])
        self.means = np.array([float(q25), float(q50), float(q75)], dtype=np.float64)
        global_std = max(0.25, float(np.std(clean)))
        self.stds = np.array([global_std * 0.9, global_std * 0.7, global_std * 0.9], dtype=np.float64)
        # Estimate empirical transition matrix from quantile-assigned states
        states = np.where(clean <= (q25 + q50) / 2.0, 0, np.where(clean >= (q50 + q75) / 2.0, 2, 1))
        counts = np.ones((3, 3), dtype=np.float64) * 0.5
        for a, b in zip(states[:-1], states[1:]):
            counts[int(a), int(b)] += 1.0
        self.trans = counts / counts.sum(axis=1, keepdims=True)
        return self

    def forward_filter(self, z_series: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly forward-only filtering alpha_t = norm((alpha_{t-1} @ A) * p(z_t | s))."""
        n = len(z_series)
        p_low = np.zeros(n, dtype=np.float64)
        p_high = np.zeros(n, dtype=np.float64)
        exp_z = np.zeros(n, dtype=np.float64)
        alpha = self.init_probs.copy()

        for t in range(n):
            z = z_series[t]
            alpha = alpha @ self.trans
            if np.isfinite(z):
                diff = (z - self.means) / np.maximum(self.stds, 1e-3)
                log_lik = -0.5 * (diff ** 2) - np.log(np.maximum(self.stds, 1e-3))
                log_lik -= np.max(log_lik)
                lik = np.exp(log_lik)
                alpha = alpha * lik
            s = float(np.sum(alpha))
            if s > 1e-12 and np.isfinite(s):
                alpha = alpha / s
            else:
                alpha = self.init_probs.copy()
            p_low[t] = float(alpha[0])
            p_high[t] = float(alpha[2])
            exp_z[t] = float(np.dot(alpha, self.means))
        return p_low, p_high, exp_z


def build_feature_manifest(
    provenance: DatasetProvenance,
    fit_cutoff: date,
    has_stockout: bool,
    has_planned_promo: bool,
    iran_fx_status: str,
) -> dict[str, Any]:
    """Column-level lineage manifest (stored in artifacts/feature_manifest.json)."""
    entries: list[dict[str, str]] = []

    def add(name: str, family: str, role: str, rule: str, miss: str, status: str = "ACTIVE") -> None:
        entries.append(
            {
                "feature_name": name,
                "feature_family": family,
                "feature_role": role,
                "available_at_rule": rule,
                "fit_cutoff": fit_cutoff.isoformat(),
                "missingness_policy": miss,
                "applicability_status": status,
            }
        )

    # Family 1
    for c in (
        "hist_days", "entity_rate", "vol_28", "vol_91", "vol_364",
        "log_vol_28", "log_vol_364", "has_last_year", "last_year",
        "log_last_year", "yoy", "dow_index_all", "dow_index_season",
        "month_index", "season_pace_ratio", "baseline_all_season",
        "baseline_season_matched",
    ):
        add(c, "1_season_matched_baseline_scale", "OBSERVED", "available_at <= origin_timestamp", "empirical_bayes_shrink_to_1.0")

    # Family 2
    for c in (
        "target_dow_iso", "horizon_days", "market_weekday_index", "is_market_weekend",
        "day_of_month", "week_of_year", "month_progress_ratio", "dom_sin", "dom_cos",
        "days_to_payday", "days_since_payday", "is_payday_window",
        "is_holiday", "holiday_type", "is_off", "block_len", "pos_in_block",
        "is_block_start", "is_block_end", "is_bridge", "days_to_holiday",
        "days_to_off", "pre_holiday_1_3d",
    ):
        add(c, "2_calendar_liquidity_holiday", "EX_ANTE", "known_at_origin_calendar", "deterministic_calendar_zero_null")
    add("historical_post_holiday_effect", "2_calendar_liquidity_holiday", "OBSERVED", "completed_holidays <= origin_timestamp - 2d", "default_1.0")

    ir_cal_status = "ACTIVE" if provenance.country == "IR" else "NOT_APPLICABLE"
    for c in ("jm", "jd", "jdoy", "hm", "hd"):
        add(c, "2_calendar_liquidity_holiday", "EX_ANTE", "iran_solar_lunar_calendar", "clamped_tabular", status=ir_cal_status)

    # Family 3
    for c in (
        "lag_sw1", "lag_sw2", "lag_sw3", "lag_sw4", "lag_364", "lag_cutoff",
        "lag_sw1_rel", "roll_sw_mean_4", "roll_mean_7", "roll_mean_14",
        "roll_mean_28", "roll_mean_91", "roll_std_28", "roll_cv_28",
        "ewm_7", "ewm_28", "trend_7_28", "trend_28_91", "slope_28",
        "trend_yoy", "p10_28d", "p50_28d", "p90_28d", "days_since_last_sale",
        "nonzero_rate_28d",
    ):
        add(c, "3_same_weekday_lags_rolling_trend", "OBSERVED", "available_at <= origin_timestamp", "forward_or_baseline_fallback")
    so_status = "ACTIVE" if has_stockout else "NOT_APPLICABLE"
    for c in ("stockout_rate_28d", "instock_only_ewm_28d"):
        add(c, "3_same_weekday_lags_rolling_trend", "OBSERVED", "available_at <= origin_timestamp", "never_fabricated", status=so_status)

    # Family 4
    for c in (
        "fourier_7_sin1", "fourier_7_cos1", "fourier_7_sin2", "fourier_7_cos2",
        "fourier_14_sin1", "fourier_14_cos1", "fourier_30_sin1", "fourier_30_cos1",
        "fourier_365_sin1", "fourier_365_cos1", "fourier_365_sin2", "fourier_365_cos2",
    ):
        add(c, "4_fourier_seasonal_amplitude", "EX_ANTE", "known_at_origin_target_date", "exact_trigonometric")
    for c in ("same_dow_profile_ratio", "seasonal_peak_to_trough_ratio", "dow_amplitude_ratio", "seasonal_strength", "yoy_same_week_ratio"):
        add(c, "4_fourier_seasonal_amplitude", "OBSERVED", "available_at <= origin_timestamp", "default_1.0_or_0.0")

    # Family 5
    for c in ("price_change_pct_7d", "price_change_pct_28d", "discount_depth_pct", "days_since_last_promo", "price_to_90d_max"):
        add(c, "5_price_promotion_dynamics", "OBSERVED", "available_at <= origin_timestamp", "zero_when_no_promo_history")
    pp_status = "ACTIVE" if has_planned_promo else "NOT_APPLICABLE"
    for c in ("planned_promo_rate", "planned_price_ratio"):
        add(c, "5_price_promotion_dynamics", "EX_ANTE", "pre_scheduled_plan <= origin_timestamp", "neutral_0_or_1", status=pp_status)

    # Family 6
    oil_status = "ACTIVE" if provenance.country == "EC" else "NOT_APPLICABLE"
    for c in ("macro_oil_lagged", "macro_oil_pct_chg_7d", "macro_oil_pct_chg_30d", "macro_oil_vol_14d"):
        add(c, "6_macro_fx_gold_oil", "OBSERVED", "backward_asof <= origin_timestamp", "backward_ffill", status=oil_status)
    for c in (
        "fx_rate_lagged", "fx_return_7d", "fx_return_30d", "fx_acceleration",
        "fx_volatility_14d", "fx_shock_zscore", "fx_drawup_from_90d_min",
        "gold_local_lagged", "gold_return_7d", "gold_return_30d",
        "gold_to_fx_ratio", "real_price_fx_deflated",
    ):
        add(c, "6_macro_fx_gold_oil", "OBSERVED", "backward_asof <= origin_timestamp", "never_zero_fill", status=iran_fx_status)

    # Family 7
    for c in (
        "segment_demand_share_pct", "segment_demand_share_mom_28d",
        "sku_share_within_category", "category_share_of_store",
        "relative_price_index_vs_category", "category_promo_pressure",
        "substitution_inflow_prior",
    ):
        add(c, "7_product_demand_graph", "OBSERVED", "available_at <= origin_timestamp", "equal_share_fallback")

    # Family 8
    for c in ("primary_cluster_code", "cluster_flag_0", "cluster_flag_1", "cluster_flag_2", "cluster_flag_3"):
        add(c, "8_frozen_deterministic_clusters", "OBSERVED", f"fit_once <= {fit_cutoff.isoformat()}", "frozen_kmeans_code")

    # Family 9
    for c in ("hmm_nat_p_low", "hmm_nat_p_high", "hmm_nat_exp_z", "hmm_cl_p_low", "hmm_cl_p_high", "hmm_cl_exp_z"):
        add(c, "9_forward_filtered_hmm_regime", "OBSERVED", "forward_filter_only <= origin_timestamp", "prior_state_probs")

    return {
        "manifest_version": "2.0.0-causal-9fam",
        "provenance": asdict(provenance),
        "n_features": len(entries),
        "features": entries,
    }


def _compute_per_sku_causal_arrays(
    df: pl.DataFrame,
    fit_cutoff: date,
    id_col: str,
    date_col: str,
    target_col: str,
    cat_col: str,
    cal_map: dict[date, dict[str, Any]],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Vectorized per-SKU causal feature computation up to each row's date (origin_date)."""
    df = df.sort([id_col, date_col])
    dates_all = df[date_col].to_list()
    skus_all = df[id_col].to_list()
    cats_all = df[cat_col].to_list() if cat_col in df.columns else skus_all
    units_all = df[target_col].to_numpy().astype(np.float64)
    n = len(units_all)

    # Optional columns
    promo_all = df["promo_rate"].to_numpy().astype(np.float64) if "promo_rate" in df.columns else np.zeros(n)
    if "price_ratio" in df.columns:
        price_all = df["price_ratio"].to_numpy().astype(np.float64)
    elif "price_index" in df.columns:
        price_all = df["price_index"].to_numpy().astype(np.float64)
    else:
        price_all = np.ones(n, dtype=np.float64)
    has_stockout = "is_stockout" in df.columns
    so_all = df["is_stockout"].to_numpy().astype(bool) if has_stockout else np.zeros(n, dtype=bool)
    oil_all = df["macro_oil"].to_numpy().astype(np.float64) if "macro_oil" in df.columns else np.full(n, np.nan)

    # Precompute integer date ordinal, iso dow (1..7), month (1..12)
    ord_all = np.array([d.toordinal() for d in dates_all], dtype=np.int64)
    dow_all = np.array([d.isoweekday() for d in dates_all], dtype=np.int32)
    mon_all = np.array([d.month for d in dates_all], dtype=np.int32)
    is_hol_all = np.array([cal_map.get(d, {}).get("is_holiday", 0.0) > 0.5 for d in dates_all], dtype=bool)

    # Output arrays (origin-level OBSERVED <= date)
    hist_days = np.zeros(n, dtype=np.float64)
    entity_rate = np.zeros(n, dtype=np.float64)
    vol_28 = np.zeros(n, dtype=np.float64)
    vol_91 = np.zeros(n, dtype=np.float64)
    vol_364 = np.zeros(n, dtype=np.float64)
    has_last_year = np.zeros(n, dtype=np.float64)
    last_year = np.zeros(n, dtype=np.float64)
    yoy = np.zeros(n, dtype=np.float64)

    # Causal DOW (1..7) & Month (1..12) cumulative sums/counts per row for fast target lookup
    sku_dow_sum = np.zeros((n, 7), dtype=np.float64)
    sku_dow_cnt = np.zeros((n, 7), dtype=np.float64)
    sku_mon_sum = np.zeros((n, 12), dtype=np.float64)
    sku_mon_cnt = np.zeros((n, 12), dtype=np.float64)
    # Seasonal m+-1 DOW cumulative sums/counts: store per (month 0..11, dow 0..6) -> flattened 84?
    # Even cleaner & lighter: store per-SKU history lookup dict for fast (origin, target) expansion!
    sku_history_lookup: dict[str, dict[date, float]] = {}
    sku_cum_tables: dict[str, dict[str, np.ndarray]] = {}

    roll_mean_7 = np.zeros(n, dtype=np.float64)
    roll_mean_14 = np.zeros(n, dtype=np.float64)
    roll_mean_28 = np.zeros(n, dtype=np.float64)
    roll_mean_91 = np.zeros(n, dtype=np.float64)
    roll_std_28 = np.zeros(n, dtype=np.float64)
    ewm_7 = np.zeros(n, dtype=np.float64)
    ewm_28 = np.zeros(n, dtype=np.float64)
    slope_28 = np.zeros(n, dtype=np.float64)
    p10_28d = np.zeros(n, dtype=np.float64)
    p50_28d = np.zeros(n, dtype=np.float64)
    p90_28d = np.zeros(n, dtype=np.float64)
    days_since_last_sale = np.zeros(n, dtype=np.float64)
    nonzero_rate_28d = np.zeros(n, dtype=np.float64)
    stockout_rate_28d = np.zeros(n, dtype=np.float64)
    instock_only_ewm_28d = np.zeros(n, dtype=np.float64)
    lag_cutoff = units_all.copy()

    seasonal_peak_to_trough = np.ones(n, dtype=np.float64)
    dow_amp_ratio = np.ones(n, dtype=np.float64)
    seasonal_strength = np.zeros(n, dtype=np.float64)
    yoy_same_week_ratio = np.ones(n, dtype=np.float64)
    hist_post_hol_effect = np.ones(n, dtype=np.float64)

    price_chg_7d = np.zeros(n, dtype=np.float64)
    price_chg_28d = np.zeros(n, dtype=np.float64)
    discount_depth_pct = np.clip(1.0 - price_all, 0.0, 1.0)
    days_since_last_promo = np.zeros(n, dtype=np.float64)
    price_to_90d_max = np.ones(n, dtype=np.float64)

    # Identify SKU slice boundaries (df is sorted by [id_col, date_col])
    boundaries: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or skus_all[i] != skus_all[start]:
            boundaries.append((str(skus_all[start]), start, i))
            start = i

    a7 = 2.0 / (7.0 + 1.0)
    a28 = 2.0 / (28.0 + 1.0)
    x28_grid = np.arange(28, dtype=np.float64)

    for sku, s_idx, e_idx in boundaries:
        m = e_idx - s_idx
        u = np.maximum(0.0, units_all[s_idx:e_idx])
        p = price_all[s_idx:e_idx]
        pr = promo_all[s_idx:e_idx]
        so = so_all[s_idx:e_idx]
        d_slice = dates_all[s_idx:e_idx]
        dw = dow_all[s_idx:e_idx]
        mo = mon_all[s_idx:e_idx]
        hol = is_hol_all[s_idx:e_idx]

        sku_history_lookup[sku] = {d_slice[k]: float(u[k]) for k in range(m)}

        # Cumulative stats
        csum = np.cumsum(u)
        ccnt = np.arange(1, m + 1, dtype=np.float64)
        hist_days[s_idx:e_idx] = ccnt
        erate = csum / ccnt
        entity_rate[s_idx:e_idx] = erate

        # Prefix sum for fast rolling windows
        pref = np.concatenate(([0.0], csum))
        idx_arr = np.arange(m)
        for w, out_mean, out_vol in (
            (7, roll_mean_7, None),
            (14, roll_mean_14, None),
            (28, roll_mean_28, vol_28),
            (91, roll_mean_91, vol_91),
            (364, None, vol_364),
        ):
            lo = np.maximum(0, idx_arr + 1 - w)
            cnt_w = (idx_arr + 1 - lo).astype(np.float64)
            mean_w = (pref[idx_arr + 1] - pref[lo]) / np.maximum(cnt_w, 1.0)
            if out_mean is not None:
                out_mean[s_idx:e_idx] = mean_w
            if out_vol is not None:
                out_vol[s_idx:e_idx] = mean_w * float(w)

        if m > 364:
            has_last_year[s_idx + 364 : e_idx] = 1.0
            last_year[s_idx + 364 : e_idx] = u[: m - 364]
            v28_slice = vol_28[s_idx:e_idx]
            yoy[s_idx + 364 : e_idx] = (v28_slice[364:] + 1.0) / (v28_slice[: m - 364] + 1.0) - 1.0
            yoy_same_week_ratio[s_idx + 364 : e_idx] = (
                roll_mean_7[s_idx + 364 : e_idx] + 1.0
            ) / (roll_mean_7[s_idx : e_idx - 364] + 1.0)

        # Rolling 28d std, quantiles, slope, nonzero, stockout
        e7_val = u[0]
        e28_val = u[0]
        instock_ewm = u[0]
        last_sale_i = 0 if u[0] > 0 else -1
        last_promo_i = 0 if pr[0] > 0.05 else -1

        # Cumulative (month 0..11, dow 0..6) sums and counts for season-matched baseline
        md_sum = np.zeros((m, 12, 7), dtype=np.float64)
        md_cnt = np.zeros((m, 12, 7), dtype=np.float64)
        cur_md_sum = np.zeros((12, 7), dtype=np.float64)
        cur_md_cnt = np.zeros((12, 7), dtype=np.float64)

        post_hol_ratios: list[float] = []

        for k in range(m):
            uk = u[k]
            e7_val = a7 * uk + (1.0 - a7) * e7_val
            e28_val = a28 * uk + (1.0 - a28) * e28_val
            ewm_7[s_idx + k] = e7_val
            ewm_28[s_idx + k] = e28_val
            if not so[k]:
                instock_ewm = a28 * uk + (1.0 - a28) * instock_ewm
            instock_only_ewm_28d[s_idx + k] = instock_ewm

            if uk > 0.0:
                last_sale_i = k
            days_since_last_sale[s_idx + k] = float(k - last_sale_i) if last_sale_i >= 0 else float(k + 1)

            if pr[k] > 0.05:
                last_promo_i = k
            days_since_last_promo[s_idx + k] = float(k - last_promo_i) if last_promo_i >= 0 else float(k + 1)

            w0 = max(0, k + 1 - 28)
            win = u[w0 : k + 1]
            roll_std_28[s_idx + k] = float(np.std(win))
            q10, q50, q90 = np.quantile(win, [0.10, 0.50, 0.90])
            p10_28d[s_idx + k] = float(q10)
            p50_28d[s_idx + k] = float(q50)
            p90_28d[s_idx + k] = float(q90)
            nonzero_rate_28d[s_idx + k] = float(np.mean(win > 0.0))
            if has_stockout:
                stockout_rate_28d[s_idx + k] = float(np.mean(so[w0 : k + 1]))
            if len(win) >= 3:
                xk = x28_grid[: len(win)] - np.mean(x28_grid[: len(win)])
                denom_x = float(np.sum(xk ** 2))
                slope_28[s_idx + k] = float(np.sum(xk * (win - np.mean(win))) / denom_x) if denom_x > 1e-9 else 0.0

            # Price dynamics
            p7_prev = p[max(0, k - 7)]
            p28_prev = p[max(0, k - 28)]
            p90_max = float(np.max(p[max(0, k + 1 - 90) : k + 1]))
            price_chg_7d[s_idx + k] = (p[k] / max(p7_prev, 1e-6)) - 1.0
            price_chg_28d[s_idx + k] = (p[k] / max(p28_prev, 1e-6)) - 1.0
            price_to_90d_max[s_idx + k] = p[k] / max(p90_max, 1e-6)

            # Update causal month x dow table
            cur_md_sum[mo[k] - 1, dw[k] - 1] += uk
            cur_md_cnt[mo[k] - 1, dw[k] - 1] += 1.0
            md_sum[k] = cur_md_sum
            md_cnt[k] = cur_md_cnt

            # Seasonal amplitude summary from causal DOW profile
            d_cnts = cur_md_cnt.sum(axis=0)
            d_sums = cur_md_sum.sum(axis=0)
            sku_dow_sum[s_idx + k] = d_sums
            sku_dow_cnt[s_idx + k] = d_cnts
            sku_mon_sum[s_idx + k] = cur_md_sum.sum(axis=1)
            sku_mon_cnt[s_idx + k] = cur_md_cnt.sum(axis=1)

            valid_d = d_cnts >= 1.0
            if np.sum(valid_d) >= 2 and erate[k] > 1e-6:
                prof = (d_sums[valid_d] / d_cnts[valid_d]) / erate[k]
                p_max = float(np.max(prof))
                p_min = max(0.05, float(np.min(prof)))
                seasonal_peak_to_trough[s_idx + k] = min(10.0, p_max / p_min)
                dow_amp_ratio[s_idx + k] = float(p_max - p_min)
                seasonal_strength[s_idx + k] = min(1.0, float(np.std(prof)))

            # Historical post-holiday effect strictly from completed holidays <= date - 2d
            if k >= 2 and hol[k - 2] and not hol[k - 1] and erate[k] > 1e-6:
                post_hol_ratios.append(float(0.5 * (u[k - 1] + u[k]) / erate[k]))
            if post_hol_ratios:
                hist_post_hol_effect[s_idx + k] = float(np.clip(np.mean(post_hol_ratios), 0.5, 2.0))

        sku_cum_tables[sku] = {
            "dates": np.array(ord_all[s_idx:e_idx], dtype=np.int64),
            "md_sum": md_sum,
            "md_cnt": md_cnt,
            "entity_rate": erate,
        }

    # Macro Oil (EC) backward as-of <= origin_date
    macro_oil_lagged = np.where(np.isfinite(oil_all), oil_all, 45.0)
    macro_oil_chg_7 = np.zeros(n, dtype=np.float64)
    macro_oil_chg_30 = np.zeros(n, dtype=np.float64)
    macro_oil_vol_14 = np.zeros(n, dtype=np.float64)
    for _, s_idx, e_idx in boundaries:
        o_sl = macro_oil_lagged[s_idx:e_idx]
        m = e_idx - s_idx
        for k in range(m):
            macro_oil_chg_7[s_idx + k] = o_sl[k] / max(o_sl[max(0, k - 7)], 1e-6) - 1.0
            macro_oil_chg_30[s_idx + k] = o_sl[k] / max(o_sl[max(0, k - 30)], 1e-6) - 1.0
            w0 = max(0, k + 1 - 14)
            if k - w0 >= 2:
                rets = np.diff(np.log(np.maximum(o_sl[w0 : k + 1], 1e-6)))
                macro_oil_vol_14[s_idx + k] = float(np.std(rets))

    roll_cv_28 = roll_std_28 / np.maximum(roll_mean_28, 1e-6)
    trend_7_28 = (roll_mean_7 + 1.0) / (roll_mean_28 + 1.0) - 1.0
    trend_28_91 = (roll_mean_28 + 1.0) / (roll_mean_91 + 1.0) - 1.0
    trend_yoy = yoy.copy()

    # Attach origin-level columns to DataFrame
    out_df = df.with_columns(
        [
            pl.Series("hist_days", hist_days),
            pl.Series("entity_rate", entity_rate),
            pl.Series("vol_28", vol_28),
            pl.Series("vol_91", vol_91),
            pl.Series("vol_364", vol_364),
            pl.Series("log_vol_28", np.log1p(np.maximum(0.0, vol_28))),
            pl.Series("log_vol_364", np.log1p(np.maximum(0.0, vol_364))),
            pl.Series("has_last_year", has_last_year),
            pl.Series("last_year", last_year),
            pl.Series("log_last_year", np.log1p(np.maximum(0.0, last_year))),
            pl.Series("yoy", yoy),
            pl.Series("roll_mean_7", roll_mean_7),
            pl.Series("roll_mean_14", roll_mean_14),
            pl.Series("roll_mean_28", roll_mean_28),
            pl.Series("roll_mean_91", roll_mean_91),
            pl.Series("roll_std_28", roll_std_28),
            pl.Series("roll_cv_28", roll_cv_28),
            pl.Series("ewm_7", ewm_7),
            pl.Series("ewm_28", ewm_28),
            pl.Series("trend_7_28", trend_7_28),
            pl.Series("trend_28_91", trend_28_91),
            pl.Series("slope_28", slope_28),
            pl.Series("trend_yoy", trend_yoy),
            pl.Series("p10_28d", p10_28d),
            pl.Series("p50_28d", p50_28d),
            pl.Series("p90_28d", p90_28d),
            pl.Series("days_since_last_sale", days_since_last_sale),
            pl.Series("nonzero_rate_28d", nonzero_rate_28d),
            pl.Series("stockout_rate_28d", stockout_rate_28d),
            pl.Series("instock_only_ewm_28d", instock_only_ewm_28d),
            pl.Series("lag_cutoff", lag_cutoff),
            pl.Series("seasonal_peak_to_trough_ratio", seasonal_peak_to_trough),
            pl.Series("dow_amplitude_ratio", dow_amp_ratio),
            pl.Series("seasonal_strength", seasonal_strength),
            pl.Series("yoy_same_week_ratio", yoy_same_week_ratio),
            pl.Series("historical_post_holiday_effect", hist_post_hol_effect),
            pl.Series("price_change_pct_7d", price_chg_7d),
            pl.Series("price_change_pct_28d", price_chg_28d),
            pl.Series("discount_depth_pct", discount_depth_pct),
            pl.Series("days_since_last_promo", days_since_last_promo),
            pl.Series("price_to_90d_max", price_to_90d_max),
            pl.Series("macro_oil_lagged", macro_oil_lagged),
            pl.Series("macro_oil_pct_chg_7d", macro_oil_chg_7),
            pl.Series("macro_oil_pct_chg_30d", macro_oil_chg_30),
            pl.Series("macro_oil_vol_14d", macro_oil_vol_14),
        ]
    )

    # Family 7: Product/Series Demand Graph (OBSERVED <= origin_date)
    # Cross-sectional aggregations per date (strictly same-day <= origin_date)
    out_df = out_df.with_columns(
        [
            pl.col(target_col).sum().over(date_col).alias("_tot_day_units"),
            pl.col(target_col).sum().over([date_col, cat_col]).alias("_cat_day_units"),
            pl.col("roll_mean_28").sum().over(date_col).alias("_tot_28_units"),
        ]
    ).with_columns(
        [
            (pl.col(target_col) / pl.col("_tot_day_units").clip(lower_bound=1e-6)).alias(
                "segment_demand_share_pct"
            ),
            (pl.col("roll_mean_28") / pl.col("_tot_28_units").clip(lower_bound=1e-6)).alias(
                "_share_28"
            ),
            (pl.col(target_col) / pl.col("_cat_day_units").clip(lower_bound=1e-6)).alias(
                "sku_share_within_category"
            ),
            (pl.col("_cat_day_units") / pl.col("_tot_day_units").clip(lower_bound=1e-6)).alias(
                "category_share_of_store"
            ),
        ]
    )
    out_df = out_df.sort([id_col, date_col]).with_columns(
        [
            (
                pl.col("segment_demand_share_pct")
                - pl.col("_share_28")
            )
            .fill_null(0.0)
            .alias("segment_demand_share_mom_28d"),
            (
                pl.col("discount_depth_pct").mean().over([date_col, cat_col])
            )
            .fill_null(0.0)
            .alias("category_promo_pressure"),
            (
                1.0 - pl.col("discount_depth_pct")
            )
            .truediv(
                (1.0 - pl.col("discount_depth_pct")).mean().over([date_col, cat_col]).clip(lower_bound=1e-6)
            )
            .fill_null(1.0)
            .alias("relative_price_index_vs_category"),
        ]
    ).drop(["_tot_day_units", "_cat_day_units", "_tot_28_units", "_share_28"])

    # Substitution inflow prior: pre-cutoff correlation between SKU & category promo pressure
    pre_cut = out_df.filter(pl.col(date_col) <= fit_cutoff)
    sub_prior_df = (
        pre_cut.group_by(id_col)
        .agg(
            pl.corr("units", "category_promo_pressure").fill_null(0.0).clip(-0.5, 0.5).alias("substitution_inflow_prior")
        )
    )
    out_df = out_df.join(sub_prior_df, on=id_col, how="left").with_columns(
        pl.col("substitution_inflow_prior").fill_null(0.0)
    )

    # Family 8: Frozen Deterministic Clusters
    clusters = _fit_frozen_clusters(df, fit_cutoff=fit_cutoff, id_col=id_col, date_col=date_col, target_col=target_col)
    cl_codes = [clusters.get(str(s), {}).get("primary_cluster_code", 0.0) for s in out_df[id_col].to_list()]
    cl_flags = {
        f"cluster_flag_{ci}": [clusters.get(str(s), {}).get(f"cluster_flag_{ci}", 0.0) for s in out_df[id_col].to_list()]
        for ci in range(4)
    }
    out_df = out_df.with_columns(
        [pl.Series("primary_cluster_code", cl_codes)]
        + [pl.Series(k, v) for k, v in cl_flags.items()]
    )

    # Family 9: Forward-Filtered 3-State Gaussian HMM Regime (fit <= fit_cutoff, forward-filter only)
    nat_daily = (
        out_df.group_by(date_col)
        .agg(pl.col(target_col).sum().alias("_nat_u"))
        .sort(date_col)
        .with_columns(
            (pl.col("_nat_u") / pl.col("_nat_u").rolling_mean(28, min_samples=1).clip(lower_bound=1e-6) - 1.0).alias("_nat_z")
        )
    )
    nat_train = nat_daily.filter(pl.col(date_col) <= fit_cutoff)["_nat_z"].to_numpy()
    nat_hmm = ForwardGaussianHMM3().fit(nat_train)
    np_low, np_high, np_expz = nat_hmm.forward_filter(nat_daily["_nat_z"].to_numpy())
    nat_reg_df = pl.DataFrame(
        {
            date_col: nat_daily[date_col],
            "hmm_nat_p_low": np_low,
            "hmm_nat_p_high": np_high,
            "hmm_nat_exp_z": np_expz,
        }
    )
    out_df = out_df.join(nat_reg_df, on=date_col, how="left")

    cl_daily = (
        out_df.group_by(["primary_cluster_code", date_col])
        .agg(pl.col(target_col).sum().alias("_cl_u"))
        .sort(["primary_cluster_code", date_col])
        .with_columns(
            (
                pl.col("_cl_u")
                / pl.col("_cl_u").rolling_mean(28, min_samples=1).over("primary_cluster_code").clip(lower_bound=1e-6)
                - 1.0
            ).alias("_cl_z")
        )
    )
    cl_frames: list[pl.DataFrame] = []
    for cl_code in cl_daily["primary_cluster_code"].unique().sort().to_list():
        sub = cl_daily.filter(pl.col("primary_cluster_code") == cl_code).sort(date_col)
        cl_hmm = ForwardGaussianHMM3().fit(sub.filter(pl.col(date_col) <= fit_cutoff)["_cl_z"].to_numpy())
        cp_low, cp_high, cp_expz = cl_hmm.forward_filter(sub["_cl_z"].to_numpy())
        cl_frames.append(
            pl.DataFrame(
                {
                    "primary_cluster_code": sub["primary_cluster_code"],
                    date_col: sub[date_col],
                    "hmm_cl_p_low": cp_low,
                    "hmm_cl_p_high": cp_high,
                    "hmm_cl_exp_z": cp_expz,
                }
            )
        )
    cl_reg_df = pl.concat(cl_frames, how="vertical")
    out_df = out_df.join(cl_reg_df, on=["primary_cluster_code", date_col], how="left")

    context = {
        "sku_history_lookup": sku_history_lookup,
        "sku_cum_tables": sku_cum_tables,
        "cal_map": cal_map,
        "has_stockout": has_stockout,
    }
    return out_df, context


def expand_causal_horizon_features(
    origin_df: pl.DataFrame,
    context: dict[str, Any],
    horizons: Sequence[int],
    provenance: DatasetProvenance = EC_FAVORITA_PROVENANCE,
    id_col: str = "sku_id",
    date_col: str = "date",
) -> pl.DataFrame:
    """Expand origin rows across horizons with target_date EX_ANTE & point-in-time OBSERVED features."""
    sku_history = context["sku_history_lookup"]
    sku_cum = context["sku_cum_tables"]
    cal_map = context["cal_map"]

    # Build category-level DOW/Month empirical Bayes priors from origin_df
    blocks: list[pl.DataFrame] = []
    for h in horizons:
        h_int = int(h)
        k_sw = max(1, math.ceil(h_int / 7.0))
        block = origin_df.with_columns(
            [
                pl.lit(h_int, dtype=pl.Int32).alias("horizon_days"),
                (pl.col(date_col) + pl.duration(days=h_int)).cast(pl.Date).alias("target_date"),
            ]
        ).with_columns(
            [
                pl.col("target_date").dt.weekday().cast(pl.Int32).alias("target_dow_iso"),
                pl.col("target_date").dt.month().cast(pl.Int32).alias("target_month"),
                pl.col("target_date").dt.day().cast(pl.Int32).alias("day_of_month"),
                pl.col("target_date").dt.iso_year().cast(pl.Int32).alias("_iso_year"),
                pl.col("target_date").dt.week().cast(pl.Float64).alias("week_of_year"),
            ]
        )

        n_rows = block.height
        skus_b = block[id_col].to_list()
        orig_dates = block[date_col].to_list()
        targ_dates = block["target_date"].to_list()
        tdows = block["target_dow_iso"].to_numpy()
        tmons = block["target_month"].to_numpy()
        doms = block["day_of_month"].to_numpy()

        # Family 1 target-aligned causal shrinkage (kappa = 1.0, V_i = observation count)
        kappa = 1.0
        dow_idx_all = np.ones(n_rows, dtype=np.float64)
        dow_idx_season = np.ones(n_rows, dtype=np.float64)
        mon_idx = np.ones(n_rows, dtype=np.float64)

        # Family 3 same-weekday lags
        lag_sw1 = np.zeros(n_rows, dtype=np.float64)
        lag_sw2 = np.zeros(n_rows, dtype=np.float64)
        lag_sw3 = np.zeros(n_rows, dtype=np.float64)
        lag_sw4 = np.zeros(n_rows, dtype=np.float64)
        lag_364 = np.zeros(n_rows, dtype=np.float64)

        # Family 2 calendar & holiday geometry
        mkt_wd = np.zeros(n_rows, dtype=np.float64)
        is_mkt_wknd = np.zeros(n_rows, dtype=np.float64)
        mon_prog = np.zeros(n_rows, dtype=np.float64)
        days_to_pay = np.zeros(n_rows, dtype=np.float64)
        days_since_pay = np.zeros(n_rows, dtype=np.float64)
        is_pay_win = np.zeros(n_rows, dtype=np.float64)
        hol_cols = {
            k: np.zeros(n_rows, dtype=np.float64)
            for k in (
                "is_holiday", "holiday_type", "is_off", "block_len", "pos_in_block",
                "is_block_start", "is_block_end", "is_bridge", "days_to_holiday",
                "days_to_off", "pre_holiday_1_3d",
            )
        }

        # Family 4 Fourier harmonics on target_date
        t_ord = np.array([d.toordinal() for d in targ_dates], dtype=np.float64)

        for r in range(n_rows):
            sku = str(skus_b[r])
            od = orig_dates[r]
            td = targ_dates[r]
            td_dow = int(tdows[r]) - 1
            td_mon = int(tmons[r]) - 1
            dom = int(doms[r])

            # Same-weekday lags strictly <= origin_date
            hist_map = sku_history.get(sku, {})
            d1 = td - timedelta(days=7 * k_sw)
            d2 = td - timedelta(days=7 * (k_sw + 1))
            d3 = td - timedelta(days=7 * (k_sw + 2))
            d4 = td - timedelta(days=7 * (k_sw + 3))
            d364 = td - timedelta(days=364)
            if d364 > od:
                d364 = od - timedelta(days=364)
            fallback_u = hist_map.get(od, 0.0)
            lag_sw1[r] = hist_map.get(d1, fallback_u)
            lag_sw2[r] = hist_map.get(d2, lag_sw1[r])
            lag_sw3[r] = hist_map.get(d3, lag_sw2[r])
            lag_sw4[r] = hist_map.get(d4, lag_sw3[r])
            lag_364[r] = hist_map.get(d364, fallback_u)

            # Causal Empirical Bayes DOW & Month indices at origin_date
            ct = sku_cum.get(sku)
            if ct is not None:
                o_idx = int(np.searchsorted(ct["dates"], od.toordinal(), side="right")) - 1
                if o_idx >= 0:
                    erate = max(1e-6, float(ct["entity_rate"][o_idx]))
                    md_s = ct["md_sum"][o_idx]
                    md_c = ct["md_cnt"][o_idx]
                    v_dow = float(md_c[:, td_dow].sum())
                    if v_dow >= 1.0:
                        raw_dow = (float(md_s[:, td_dow].sum()) / v_dow) / erate
                        dow_idx_all[r] = float(np.clip((v_dow * raw_dow + kappa * 1.0) / (v_dow + kappa), 0.25, 4.0))

                    # Season-matched month m +- 1
                    m_set = ((td_mon - 1) % 12, td_mon, (td_mon + 1) % 12)
                    v_seas = float(md_c[m_set, td_dow].sum())
                    tot_seas_cnt = float(md_c[m_set, :].sum())
                    if v_seas >= 1.0 and tot_seas_cnt >= 1.0:
                        seas_rate = max(1e-6, float(md_s[m_set, :].sum()) / tot_seas_cnt)
                        raw_seas = (float(md_s[m_set, td_dow].sum()) / v_seas) / seas_rate
                        dow_idx_season[r] = float(np.clip((v_seas * raw_seas + kappa * dow_idx_all[r]) / (v_seas + kappa), 0.25, 4.0))
                    else:
                        dow_idx_season[r] = dow_idx_all[r]

                    v_mon = float(md_c[td_mon, :].sum())
                    if v_mon >= 1.0:
                        raw_mon = (float(md_s[td_mon, :].sum()) / v_mon) / erate
                        mon_idx[r] = float(np.clip((v_mon * raw_mon + kappa * 1.0) / (v_mon + kappa), 0.35, 3.0))

            # Market calendar & liquidity
            mkt_wd[r] = float((int(tdows[r]) - provenance.market_week_start_iso) % 7)
            is_mkt_wknd[r] = 1.0 if int(tdows[r]) in provenance.weekend_isos else 0.0
            dim = 30.0 if td.month in (4, 6, 9, 11) else (28.0 if td.month == 2 else 31.0)
            mon_prog[r] = float(dom) / dim
            # Payday (15th and end of month for EC)
            days_to_pay[r] = float(15 - dom) if dom <= 15 else float(int(dim) - dom)
            days_since_pay[r] = float(dom - 1) if dom < 15 else float(dom - 15)
            is_pay_win[r] = 1.0 if (dom in (14, 15, 16, 28, 29, 30, 31, 1, 2)) else 0.0

            cinfo = cal_map.get(td)
            if cinfo:
                for ck, arr in hol_cols.items():
                    arr[r] = float(cinfo[ck])

        erate_b = block["entity_rate"].to_numpy().astype(np.float64)
        base_all = np.maximum(0.0, erate_b * dow_idx_all * mon_idx)
        base_seas = np.maximum(0.0, erate_b * dow_idx_season * mon_idx)
        roll_sw4 = 0.25 * (lag_sw1 + lag_sw2 + lag_sw3 + lag_sw4)
        lag_sw1_rel = (lag_sw1 + 1.0) / (base_seas + 1.0) - 1.0

        # Planned EX_ANTE price/promo (zero/neutral unless explicit planned_* column provided)
        planned_promo = (
            block["planned_promo_rate"].to_numpy().astype(np.float64)
            if "planned_promo_rate" in block.columns
            else np.zeros(n_rows, dtype=np.float64)
        )
        planned_price = (
            block["planned_price_ratio"].to_numpy().astype(np.float64)
            if "planned_price_ratio" in block.columns
            else np.ones(n_rows, dtype=np.float64)
        )

        block = block.with_columns(
            [
                pl.Series("dow_index_all", dow_idx_all),
                pl.Series("dow_index_season", dow_idx_season),
                pl.Series("month_index", mon_idx),
                pl.Series("season_pace_ratio", dow_idx_season / np.maximum(dow_idx_all, 1e-6)),
                pl.Series("baseline_all_season", base_all),
                pl.Series("baseline_season_matched", base_seas),
                pl.Series("same_dow_profile_ratio", dow_idx_season),
                pl.Series("lag_sw1", lag_sw1),
                pl.Series("lag_sw2", lag_sw2),
                pl.Series("lag_sw3", lag_sw3),
                pl.Series("lag_sw4", lag_sw4),
                pl.Series("lag_364", lag_364),
                pl.Series("lag_sw1_rel", lag_sw1_rel),
                pl.Series("roll_sw_mean_4", roll_sw4),
                pl.Series("market_weekday_index", mkt_wd),
                pl.Series("is_market_weekend", is_mkt_wknd),
                pl.Series("month_progress_ratio", mon_prog),
                pl.Series("dom_sin", np.sin(2.0 * math.pi * doms / 31.0)),
                pl.Series("dom_cos", np.cos(2.0 * math.pi * doms / 31.0)),
                pl.Series("days_to_payday", days_to_pay),
                pl.Series("days_since_payday", days_since_pay),
                pl.Series("is_payday_window", is_pay_win),
                pl.Series("planned_promo_rate", planned_promo),
                pl.Series("planned_price_ratio", planned_price),
                pl.Series("fourier_7_sin1", np.sin(2.0 * math.pi * t_ord / 7.0)),
                pl.Series("fourier_7_cos1", np.cos(2.0 * math.pi * t_ord / 7.0)),
                pl.Series("fourier_7_sin2", np.sin(4.0 * math.pi * t_ord / 7.0)),
                pl.Series("fourier_7_cos2", np.cos(4.0 * math.pi * t_ord / 7.0)),
                pl.Series("fourier_14_sin1", np.sin(2.0 * math.pi * t_ord / 14.0)),
                pl.Series("fourier_14_cos1", np.cos(2.0 * math.pi * t_ord / 14.0)),
                pl.Series("fourier_30_sin1", np.sin(2.0 * math.pi * t_ord / 30.44)),
                pl.Series("fourier_30_cos1", np.cos(2.0 * math.pi * t_ord / 30.44)),
                pl.Series("fourier_365_sin1", np.sin(2.0 * math.pi * t_ord / 365.25)),
                pl.Series("fourier_365_cos1", np.cos(2.0 * math.pi * t_ord / 365.25)),
                pl.Series("fourier_365_sin2", np.sin(4.0 * math.pi * t_ord / 365.25)),
                pl.Series("fourier_365_cos2", np.cos(4.0 * math.pi * t_ord / 365.25)),
            ]
            + [pl.Series(ck, arr) for ck, arr in hol_cols.items()]
        ).drop("_iso_year")
        blocks.append(block)

    return pl.concat(blocks, how="vertical") if blocks else pl.DataFrame()


MODEL_FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "1_season_matched_baseline_scale": (
        "hist_days", "entity_rate", "vol_28", "vol_91", "vol_364",
        "log_vol_28", "log_vol_364", "has_last_year", "last_year",
        "log_last_year", "yoy", "dow_index_all", "dow_index_season",
        "month_index", "season_pace_ratio", "baseline_all_season",
        "baseline_season_matched",
    ),
    "2_calendar_liquidity_holiday": (
        "target_dow_iso", "horizon_days", "market_weekday_index", "is_market_weekend",
        "day_of_month", "week_of_year", "month_progress_ratio", "dom_sin", "dom_cos",
        "days_to_payday", "days_since_payday", "is_payday_window",
        "is_holiday", "holiday_type", "is_off", "block_len", "pos_in_block",
        "is_block_start", "is_block_end", "is_bridge", "days_to_holiday",
        "days_to_off", "pre_holiday_1_3d", "historical_post_holiday_effect",
    ),
    "3_same_weekday_lags_rolling_trend": (
        "lag_sw1", "lag_sw2", "lag_sw3", "lag_sw4", "lag_364", "lag_cutoff",
        "lag_sw1_rel", "roll_sw_mean_4", "roll_mean_7", "roll_mean_14",
        "roll_mean_28", "roll_mean_91", "roll_std_28", "roll_cv_28",
        "ewm_7", "ewm_28", "trend_7_28", "trend_28_91", "slope_28",
        "trend_yoy", "p10_28d", "p50_28d", "p90_28d", "days_since_last_sale",
        "nonzero_rate_28d",
    ),
    "4_fourier_seasonal_amplitude": (
        "fourier_7_sin1", "fourier_7_cos1", "fourier_7_sin2", "fourier_7_cos2",
        "fourier_14_sin1", "fourier_14_cos1", "fourier_30_sin1", "fourier_30_cos1",
        "fourier_365_sin1", "fourier_365_cos1", "fourier_365_sin2", "fourier_365_cos2",
        "same_dow_profile_ratio", "seasonal_peak_to_trough_ratio",
        "dow_amplitude_ratio", "seasonal_strength", "yoy_same_week_ratio",
    ),
    "5_price_promotion_dynamics": (
        "price_change_pct_7d", "price_change_pct_28d", "discount_depth_pct",
        "days_since_last_promo", "price_to_90d_max", "planned_promo_rate", "planned_price_ratio",
    ),
    "6_macro_fx_gold_oil": (
        "macro_oil_lagged", "macro_oil_pct_chg_7d", "macro_oil_pct_chg_30d", "macro_oil_vol_14d",
    ),
    "7_product_demand_graph": (
        "segment_demand_share_pct", "segment_demand_share_mom_28d",
        "sku_share_within_category", "category_share_of_store",
        "relative_price_index_vs_category", "category_promo_pressure",
        "substitution_inflow_prior",
    ),
    "8_frozen_deterministic_clusters": (
        "primary_cluster_code", "cluster_flag_0", "cluster_flag_1", "cluster_flag_2", "cluster_flag_3",
    ),
    "9_forward_filtered_hmm_regime": (
        "hmm_nat_p_low", "hmm_nat_p_high", "hmm_nat_exp_z",
        "hmm_cl_p_low", "hmm_cl_p_high", "hmm_cl_exp_z",
    ),
}

ALL_CAUSAL_FEATURE_COLS: tuple[str, ...] = tuple(
    col for cols in MODEL_FEATURE_FAMILIES.values() for col in cols
)


def build_causal_feature_store(
    df: Any,
    fit_cutoff: date | datetime | str,
    origin_date: date | datetime | str | None = None,
    provenance: DatasetProvenance = EC_FAVORITA_PROVENANCE,
    id_col: str = "sku_id",
    date_col: str = "date",
    target_col: str = "units",
    cat_col: str = "category_group",
    holidays_csv: Path | None = DEFAULT_FAVORITA_HOLIDAYS_CSV,
    manifest_path: Path | None = DEFAULT_FEATURE_MANIFEST_PATH,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build point-in-time origin feature table + write column-level feature_manifest.json."""
    frame = _to_polars(df).with_columns(pl.col(date_col).cast(pl.Date))
    if origin_date is not None:
        od = _to_date(origin_date)
        frame = frame.filter(pl.col(date_col) <= od)
    fc = _to_date(fit_cutoff)

    min_d = frame[date_col].min()
    max_d = frame[date_col].max()
    cal_map = _build_ecuador_holiday_calendar(min_d, max_d, holidays_csv=holidays_csv)
    out_df, context = _compute_per_sku_causal_arrays(
        frame,
        fit_cutoff=fc,
        id_col=id_col,
        date_col=date_col,
        target_col=target_col,
        cat_col=cat_col,
        cal_map=cal_map,
    )

    iran_fx_status = load_iran_free_market_fx_gold_csv(provenance=provenance)["status"]
    manifest = build_feature_manifest(
        provenance=provenance,
        fit_cutoff=fc,
        has_stockout=bool(context["has_stockout"]),
        has_planned_promo=("planned_promo_rate" in frame.columns),
        iran_fx_status=iran_fx_status,
    )
    context["feature_manifest"] = manifest
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return out_df, context
