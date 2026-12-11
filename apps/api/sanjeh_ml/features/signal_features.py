"""Generalizable Signal-Processing, Fourier Harmonic, SeasonxDOW Baseline & Deterministic Encoder (v6.0).

Fixes:
- B2 (Dynamic Category Code Drift): DeterministicCategoryEncoder fit on train, persisted/reused cleanly (-1 OOV).
- B3 (Partial-Window Scale Distortion): Always emits `hist_days` and `has_last_year` coverage indicators.
- B4 (Multiplicative Seasonal Index Default): SeasonDowBaseline strictly defaults unobserved indices to 1.0 (never 0.0).
- Zero Future Leakage: Every lag, rolling, Winsorized prior, amplitude envelope, and velocity uses strict `.shift(horizon)`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl


class DeterministicCategoryEncoder:
    """Deterministic sorted category->int mapping shared across train & inference (fixes B2)."""

    def __init__(self, unknown_code: int = -1) -> None:
        self.unknown_code = int(unknown_code)
        self.mapping: dict[str, int] = {}

    def fit(self, values: list[Any] | np.ndarray | pl.Series) -> "DeterministicCategoryEncoder":
        if isinstance(values, pl.Series):
            raw = values.drop_nulls().to_list()
        elif isinstance(values, np.ndarray):
            raw = [v for v in values.tolist() if v is not None]
        else:
            raw = [v for v in values if v is not None]
        uniq = sorted({str(v) for v in raw})
        self.mapping = {k: idx for idx, k in enumerate(uniq)}
        return self

    def transform(self, values: list[Any] | np.ndarray | pl.Series) -> np.ndarray:
        if isinstance(values, pl.Series):
            raw = values.to_list()
        elif isinstance(values, np.ndarray):
            raw = values.tolist()
        else:
            raw = list(values)
        return np.array(
            [self.mapping.get(str(v), self.unknown_code) if v is not None else self.unknown_code for v in raw],
            dtype=np.int32,
        )

    def fit_transform(self, values: list[Any] | np.ndarray | pl.Series) -> np.ndarray:
        return self.fit(values).transform(values)

    def to_dict(self) -> dict[str, Any]:
        return {"unknown_code": self.unknown_code, "mapping": dict(self.mapping)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DeterministicCategoryEncoder":
        enc = cls(unknown_code=int(payload.get("unknown_code", -1)))
        enc.mapping = {str(k): int(v) for k, v in payload.get("mapping", {}).items()}
        return enc


def add_fourier_and_modulation_features(
    df: pl.DataFrame,
    date_col: str,
    orders: tuple[int, ...] = (1, 2, 3, 4),
) -> pl.DataFrame:
    """Add cyclical Fourier harmonics (k=1..4) for weekly/monthly/Jalali/Hijri + Season x DOW modulation."""
    if date_col not in df.columns or df.height == 0:
        return df

    work = df
    # Ensure calendar columns exist if not already attached
    if "jalali_doy" not in work.columns or "hijri_doy" not in work.columns:
        from apps.api.sanjeh_ml.features.calendar_engine import attach_calendar_features

        work = attach_calendar_features(work, date_col=date_col)

    d_expr = pl.col(date_col).cast(pl.Date, strict=False)
    dow_expr = (d_expr.dt.weekday() - 1).cast(pl.Float64)  # 0..6
    dom_expr = (d_expr.dt.day() - 1).cast(pl.Float64)
    jdoy_expr = pl.col("jalali_doy").cast(pl.Float64).fill_null(1.0) - 1.0
    hdoy_expr = pl.col("hijri_doy").cast(pl.Float64).fill_null(1.0) - 1.0

    exprs: list[pl.Expr] = []
    for k in orders:
        w_ang = 2.0 * math.pi * k * dow_expr / 7.0
        m_ang = 2.0 * math.pi * k * dom_expr / 30.44
        j_ang = 2.0 * math.pi * k * jdoy_expr / 365.25
        h_ang = 2.0 * math.pi * k * hdoy_expr / 354.37
        exprs.extend(
            [
                w_ang.sin().alias(f"fourier_dow_sin_{k}"),
                w_ang.cos().alias(f"fourier_dow_cos_{k}"),
                m_ang.sin().alias(f"fourier_dom_sin_{k}"),
                m_ang.cos().alias(f"fourier_dom_cos_{k}"),
                j_ang.sin().alias(f"fourier_jalali_sin_{k}"),
                j_ang.cos().alias(f"fourier_jalali_cos_{k}"),
                h_ang.sin().alias(f"fourier_hijri_sin_{k}"),
                h_ang.cos().alias(f"fourier_hijri_cos_{k}"),
            ]
        )

    work = work.with_columns(exprs)
    # Seasonal Amplitude Modulation: Jalali annual k=1 x Weekly DOW k=1,2 (solves seasonal weekend skew shift)
    mod_exprs = [
        (pl.col("fourier_jalali_sin_1") * pl.col("fourier_dow_sin_1")).alias("mod_j1s_w1s"),
        (pl.col("fourier_jalali_sin_1") * pl.col("fourier_dow_cos_1")).alias("mod_j1s_w1c"),
        (pl.col("fourier_jalali_cos_1") * pl.col("fourier_dow_sin_1")).alias("mod_j1c_w1s"),
        (pl.col("fourier_jalali_cos_1") * pl.col("fourier_dow_cos_1")).alias("mod_j1c_w1c"),
        (pl.col("fourier_jalali_sin_1") * pl.col("fourier_dow_sin_2")).alias("mod_j1s_w2s"),
        (pl.col("fourier_jalali_cos_1") * pl.col("fourier_dow_cos_2")).alias("mod_j1c_w2c"),
    ]
    return work.with_columns(mod_exprs)


def add_horizon_safe_signal_features(
    df: pl.DataFrame,
    group_cols: list[str],
    date_col: str,
    target_col: str,
    horizon: int = 1,
) -> pl.DataFrame:
    """Compute strictly causal horizon-safe lags, Winsorized priors, amplitude envelopes & velocity/accel."""
    h = max(1, int(horizon))
    sw_step = 7 * math.ceil(h / 7)
    work = df.sort(group_cols + [date_col])
    t = pl.col(target_col).cast(pl.Float64, strict=False).fill_null(0.0)

    # Coverage indicators (B3: prevents partial-window scale distortion)
    work = work.with_columns(
        (pl.int_range(0, pl.len()).over(group_cols)).cast(pl.Float64).alias("hist_days"),
    ).with_columns(
        (pl.col("hist_days") >= 364.0).cast(pl.Int8).alias("has_last_year"),
    )

    # Causal rolling statistics shifted strictly by h (or 1 for 1-step-ahead)
    lag_cut = t.shift(h).over(group_cols)
    lag_sw1 = t.shift(sw_step).over(group_cols)
    lag_sw2 = t.shift(sw_step + 7).over(group_cols)
    lag_sw3 = t.shift(sw_step + 14).over(group_cols)
    lag_sw4 = t.shift(sw_step + 21).over(group_cols)
    lag_364 = t.shift(max(364, sw_step)).over(group_cols)

    # Winsorized target: causally clip >2.5 sigma shocks based on past 28d mean/std shifted by h
    p_mean_28 = t.shift(h).rolling_mean(window_size=28, min_samples=1).over(group_cols)
    p_std_28 = t.shift(h).rolling_std(window_size=28, min_samples=2).over(group_cols).fill_null(0.0)
    t_win = t.clip(
        (p_mean_28 - 2.5 * p_std_28).fill_null(0.0).clip(0.0, None),
        (p_mean_28 + 2.5 * p_std_28).fill_null(1e12),
    )

    work = work.with_columns(
        lag_cut.alias("lag_cutoff"),
        lag_sw1.alias("lag_sw1"),
        lag_sw2.alias("lag_sw2"),
        lag_sw3.alias("lag_sw3"),
        lag_sw4.alias("lag_sw4"),
        lag_364.alias("lag_364"),
        t.shift(h).rolling_mean(window_size=7, min_samples=1).over(group_cols).alias("sig_roll_mean_7"),
        t.shift(h).rolling_mean(window_size=14, min_samples=1).over(group_cols).alias("sig_roll_mean_14"),
        p_mean_28.alias("sig_roll_mean_28"),
        t.shift(h).rolling_mean(window_size=91, min_samples=1).over(group_cols).alias("sig_roll_mean_91"),
        p_std_28.alias("sig_roll_std_28"),
        t.shift(h).ewm_mean(span=7, min_samples=1).over(group_cols).alias("sig_ewm_7"),
        t_win.shift(sw_step).rolling_mean(window_size=4, min_samples=1).over(group_cols).alias("_win_sw_tmp"),
        t.shift(h).rolling_max(window_size=28, min_samples=1).over(group_cols).alias("_rmax_28"),
        t.shift(h).rolling_min(window_size=28, min_samples=1).over(group_cols).alias("_rmin_28"),
    )

    # Winsorized causal same-weekday 4-occurrence average
    work = work.with_columns(
        pl.col(date_col).dt.weekday().alias("_sig_dow_tmp"),
    )
    dow_grp = group_cols + ["_sig_dow_tmp"]
    work = work.with_columns(
        t_win.shift(max(1, math.ceil(h / 7))).rolling_mean(window_size=4, min_samples=1).over(dow_grp).alias("winsor_same_dow_4w"),
    )

    # Weekend vs weekday amplitude envelope (causal over past 28d / 364d shifted by h)
    is_wknd = pl.col(date_col).dt.weekday().is_in([4, 5, 6])  # Thu/Fri/Sat-Sun cross-dataset envelope
    work = work.with_columns(
        pl.when(is_wknd).then(t).otherwise(None).shift(h).rolling_mean(window_size=28, min_samples=1).over(group_cols).alias("_wknd_28"),
        pl.when(~is_wknd).then(t).otherwise(None).shift(h).rolling_mean(window_size=28, min_samples=1).over(group_cols).alias("_wkdy_28"),
        pl.when(is_wknd).then(t).otherwise(None).shift(h).rolling_mean(window_size=364, min_samples=1).over(group_cols).alias("_wknd_364"),
        pl.when(~is_wknd).then(t).otherwise(None).shift(h).rolling_mean(window_size=364, min_samples=1).over(group_cols).alias("_wkdy_364"),
    )

    # Global causal mean at date t (excluding current date via group-shifted roll mean -> mean over date)
    work = work.with_columns(
        pl.col("sig_roll_mean_28").mean().over(date_col).alias("_global_roll_mean_28"),
    )

    work = work.with_columns(
        (pl.col("lag_sw1") / (pl.col("sig_roll_mean_28") + 1e-3)).clip(0.0, 6.0).alias("lag_sw1_rel"),
        (pl.col("sig_roll_std_28") / (pl.col("sig_roll_mean_28") + 1e-3)).clip(0.0, 5.0).alias("roll_cv_28"),
        (pl.col("sig_roll_mean_7") / (pl.col("sig_roll_mean_28") + 1e-3)).clip(0.0, 5.0).alias("trend_7_28"),
        (pl.col("sig_roll_mean_28") / (pl.col("sig_roll_mean_91") + 1e-3)).clip(0.0, 5.0).alias("trend_28_91"),
        ((pl.col("sig_roll_mean_7") - pl.col("sig_roll_mean_28")) / (pl.col("sig_roll_mean_28") + 1e-3)).clip(-2.0, 3.0).alias("slope_28d"),
        ((pl.col("lag_sw1") - pl.col("lag_364")) / (pl.col("lag_364") + 1e-3)).fill_null(0.0).clip(-0.9, 5.0).alias("yoy_trend"),
        ((pl.col("sig_roll_mean_7") - pl.col("sig_roll_mean_14")) / (pl.col("sig_roll_mean_14") + 1e-3)).clip(-2.0, 3.0).alias("pace_velocity_7d"),
        (
            (pl.col("sig_roll_mean_7") - 2.0 * pl.col("sig_roll_mean_14") + pl.col("sig_roll_mean_28"))
            / (pl.col("sig_roll_mean_28") + 1e-3)
        )
        .clip(-3.0, 3.0)
        .alias("pace_accel_2nd"),
        ((pl.col("_rmax_28") - pl.col("_rmin_28")) / (pl.col("sig_roll_mean_28") + 1e-3)).clip(0.0, 8.0).alias("rolling_peak_to_trough_28"),
        (pl.col("_wknd_28") / (pl.col("_wkdy_28") + 1e-3)).fill_null(1.0).clip(0.2, 4.0).alias("weekend_to_weekday_ratio_28d"),
        (pl.col("_wknd_364") / (pl.col("_wkdy_364") + 1e-3)).fill_null(1.0).clip(0.2, 4.0).alias("weekend_to_weekday_ratio_364d"),
        (pl.col("sig_roll_mean_28") / (pl.col("_global_roll_mean_28") + 1e-3)).clip(0.05, 10.0).alias("entity_vs_global_disagreement"),
    ).drop(["_win_sw_tmp", "_rmax_28", "_rmin_28", "_sig_dow_tmp", "_wknd_28", "_wkdy_28", "_wknd_364", "_wkdy_364", "_global_roll_mean_28"])

    return work


class SeasonDowBaseline:
    """Hierarchically shrunk multiplicative Season x DOW baseline (fixes B4: default index == 1.0, never 0.0)."""

    def __init__(self, prior_strength: float = 14.0) -> None:
        self.prior_strength = float(prior_strength)
        self.entity_means: dict[str, float] = {}
        self.global_mean: float = 1.0
        self.season_dow_idx: dict[tuple[int, int], float] = {}
        self.entity_season_dow_idx: dict[tuple[str, int, int], float] = {}

    @staticmethod
    def _entity_key(row_vals: tuple[Any, ...]) -> str:
        return "|".join(str(v) for v in row_vals)

    def fit(
        self,
        df: pl.DataFrame,
        entity_cols: list[str],
        date_col: str,
        target_col: str,
    ) -> "SeasonDowBaseline":
        if df.height == 0:
            return self

        work = df
        if "jalali_season" not in work.columns:
            from apps.api.sanjeh_ml.features.calendar_engine import attach_calendar_features

            work = attach_calendar_features(work, date_col=date_col)

        work = work.with_columns(
            pl.col(date_col).dt.weekday().cast(pl.Int32).alias("_sd_dow"),
            pl.col("jalali_season").cast(pl.Int32).fill_null(0).alias("_sd_seas"),
            pl.col(target_col).cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, None).alias("_sd_y"),
        )

        # Winsorize target at 99th percentile on train so one-off shocks never distort seasonal indices
        q99 = float(work["_sd_y"].quantile(0.99) or 1.0)
        work = work.with_columns(pl.col("_sd_y").clip(0.0, max(q99, 1e-3)).alias("_sd_yw"))
        self.global_mean = max(1e-3, float(work["_sd_yw"].mean() or 1.0))

        # Entity baseline mean
        ent_df = work.group_by(entity_cols).agg(pl.col("_sd_yw").mean().alias("em"))
        self.entity_means = {
            self._entity_key(tuple(r[c] for c in entity_cols)): max(1e-3, float(r["em"]))
            for r in ent_df.iter_rows(named=True)
        }

        # Normalize by entity mean to get scale-free multiplicative ratios
        work = work.join(ent_df, on=entity_cols, how="left").with_columns(
            (pl.col("_sd_yw") / (pl.col("em") + 1e-6)).clip(0.15, 4.0).alias("_ratio")
        )

        # Level 1: Global (jalali_season, dow) index shrunk toward 1.0
        sd_df = work.group_by(["_sd_seas", "_sd_dow"]).agg(
            pl.col("_ratio").sum().alias("_s"),
            pl.len().alias("_n"),
        )
        self.season_dow_idx = {
            (int(r["_sd_seas"]), int(r["_sd_dow"])): float(
                np.clip((r["_s"] + self.prior_strength * 1.0) / (r["_n"] + self.prior_strength), 0.35, 2.8)
            )
            for r in sd_df.iter_rows(named=True)
        }

        # Level 2: Entity x (jalali_season, dow) shrunk toward Level 1 index (defaulting to 1.0)
        esd_df = work.group_by(entity_cols + ["_sd_seas", "_sd_dow"]).agg(
            pl.col("_ratio").sum().alias("_s"),
            pl.len().alias("_n"),
        )
        self.entity_season_dow_idx = {}
        for r in esd_df.iter_rows(named=True):
            ek = self._entity_key(tuple(r[c] for c in entity_cols))
            seas = int(r["_sd_seas"])
            dow = int(r["_sd_dow"])
            prior_idx = self.season_dow_idx.get((seas, dow), 1.0)
            shrunk = (float(r["_s"]) + self.prior_strength * prior_idx) / (float(r["_n"]) + self.prior_strength)
            self.entity_season_dow_idx[(ek, seas, dow)] = float(np.clip(shrunk, 0.35, 2.8))

        return self

    def get_index(self, entity_key: str, season: int, dow: int) -> float:
        """Strictly return 1.0 for unobserved combinations (NEVER 0.0)."""
        if (entity_key, season, dow) in self.entity_season_dow_idx:
            return self.entity_season_dow_idx[(entity_key, season, dow)]
        return self.season_dow_idx.get((season, dow), 1.0)

    def predict_baseline(
        self,
        df: pl.DataFrame,
        entity_cols: list[str],
        date_col: str,
        causal_level_col: str | None = "sig_roll_mean_28",
    ) -> np.ndarray:
        """Predict multiplicative baseline b_season = causal_level * seasonal_index (never zero-corrupted)."""
        if df.height == 0:
            return np.zeros(0, dtype=np.float64)

        work = df
        if "jalali_season" not in work.columns:
            from apps.api.sanjeh_ml.features.calendar_engine import attach_calendar_features

            work = attach_calendar_features(work, date_col=date_col)

        dows = work[date_col].dt.weekday().cast(pl.Int32).to_list()
        seass = work["jalali_season"].cast(pl.Int32).fill_null(0).to_list()
        ent_vals = [work[c].to_list() for c in entity_cols]
        levels = (
            work[causal_level_col].cast(pl.Float64, strict=False).to_list()
            if causal_level_col and causal_level_col in work.columns
            else [None] * work.height
        )

        out = np.zeros(work.height, dtype=np.float64)
        for i in range(work.height):
            ek = self._entity_key(tuple(col[i] for col in ent_vals))
            lvl = levels[i]
            if lvl is None or not np.isfinite(lvl) or lvl <= 0.0:
                lvl = self.entity_means.get(ek, self.global_mean)
            idx_mult = self.get_index(ek, int(seass[i]), int(dows[i]))
            out[i] = max(0.0, float(lvl) * idx_mult)
        return out

    @staticmethod
    def to_log_residual(y: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(0.0, y)) - np.log1p(np.maximum(0.0, baseline))

    @staticmethod
    def from_log_residual(z_hat: np.ndarray, baseline: np.ndarray, floor: np.ndarray | float = 0.0) -> np.ndarray:
        pred = np.expm1(np.clip(z_hat, -4.0, 4.0) + np.log1p(np.maximum(0.0, baseline)))
        return np.maximum(floor, np.clip(pred, 0.0, None))
