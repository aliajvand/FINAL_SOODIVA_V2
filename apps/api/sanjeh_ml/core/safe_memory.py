"""SAFE 3-tier causal memory system: Episodic, Working (Residual), and ACI."""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Mapping

import numpy as np
import polars as pl

CATEGORY_HALF_LIVES: dict[str, float] = {
    "fast_moving": 6.0,
    "standard": 9.0,
    "seasonal": 18.0,
}
DEFAULT_HALF_LIFE_MONTHS: float = 9.0
DAYS_PER_MONTH: float = 30.4375
SALIENCE_CAP: float = 3.0


def _to_datetime(value: date | datetime | str | Any) -> datetime:
    """Convert a date-like value to a naive UTC/local datetime for comparison."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=None)
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime().replace(tzinfo=None)
    raise TypeError(f"Unsupported date-like value: {value!r}")


def _extract_datetime_array(series_or_col: Any) -> np.ndarray:
    """Convert a Polars/Pandas date or datetime column into datetime64[us]."""
    if isinstance(series_or_col, pl.Series):
        arr = series_or_col.cast(pl.Datetime("us")).to_numpy()
        return arr.astype("datetime64[us]")
    return np.asarray(series_or_col, dtype="datetime64[us]")


def _parse_horizon_days(horizon_bucket: int | str) -> int:
    """Parse horizon bucket into integer days (e.g. 7, '30d', 'h14')."""
    if isinstance(horizon_bucket, (int, np.integer)):
        return int(horizon_bucket)
    text = str(horizon_bucket).strip().lower()
    matches = re.findall(r"\d+", text)
    if not matches:
        raise ValueError(f"Cannot parse horizon_bucket={horizon_bucket!r} into days")
    return int(matches[-1])


def assert_causal_availability(
    df: Any,
    origin_date: date | datetime | str,
    available_at_col: str = "available_at",
    date_col: str = "date",
    availability_lag_days: int = 0,
) -> None:
    """Assert every row satisfies available_at <= origin_date, else raise ValueError."""
    origin_dt = np.datetime64(_to_datetime(origin_date), "us")
    is_polars = isinstance(df, pl.DataFrame)
    cols = df.columns if hasattr(df, "columns") else []

    if available_at_col in cols:
        col_data = df[available_at_col]
        avail_arr = _extract_datetime_array(col_data)
    elif date_col in cols:
        col_data = df[date_col]
        date_arr = _extract_datetime_array(col_data)
        lag = np.timedelta64(int(availability_lag_days), "D")
        avail_arr = date_arr + lag
    else:
        raise ValueError(
            f"Neither {available_at_col!r} nor {date_col!r} present for causal check"
        )

    violations = avail_arr > origin_dt
    if np.any(violations):
        n_bad = int(np.sum(violations))
        max_avail = avail_arr[violations].max()
        raise ValueError(
            f"Causal availability violation: {n_bad} row(s) have "
            f"available_at ({max_avail}) > origin_date ({origin_dt})"
        )


def apply_memory_weights(
    df: Any,
    cutoff_date: date | datetime | str,
    category_col: str = "category_group",
    date_col: str = "date",
    quality_col: str = "quality_weight",
    salience_col: str = "salience_ex_ante",
    alpha: float = 0.5,
    weight_col: str = "sample_weight",
    available_at_col: str = "available_at",
    availability_lag_days: int = 0,
) -> Any:
    """Compute Tier-1 episodic decay weights normalized to mean == 1.0 on training slice."""
    is_polars = isinstance(df, pl.DataFrame)
    n_rows = df.height if is_polars else len(df)
    if n_rows == 0:
        if is_polars:
            return df.with_columns(pl.lit([], dtype=pl.Float64).alias(weight_col))
        out = df.copy()
        out[weight_col] = np.empty(0, dtype=np.float64)
        return out

    cols = set(df.columns)
    if available_at_col in cols or availability_lag_days > 0:
        assert_causal_availability(
            df,
            origin_date=cutoff_date,
            available_at_col=available_at_col,
            date_col=date_col,
            availability_lag_days=availability_lag_days,
        )

    cutoff_dt = np.datetime64(_to_datetime(cutoff_date), "us")
    date_arr = _extract_datetime_array(df[date_col])
    age_days = (cutoff_dt - date_arr).astype("timedelta64[s]").astype(np.float64) / 86400.0
    age_months = np.maximum(0.0, age_days / DAYS_PER_MONTH)

    if category_col in cols:
        cats = df[category_col].to_list() if is_polars else df[category_col].tolist()
        half_lives = np.array(
            [CATEGORY_HALF_LIVES.get(str(c), DEFAULT_HALF_LIFE_MONTHS) for c in cats],
            dtype=np.float64,
        )
    else:
        half_lives = np.full(n_rows, DEFAULT_HALF_LIFE_MONTHS, dtype=np.float64)

    if quality_col in cols:
        quality = np.asarray(
            df[quality_col].to_numpy() if is_polars else df[quality_col],
            dtype=np.float64,
        )
    else:
        quality = np.ones(n_rows, dtype=np.float64)

    if salience_col in cols:
        salience = np.asarray(
            df[salience_col].to_numpy() if is_polars else df[salience_col],
            dtype=np.float64,
        )
    else:
        salience = np.zeros(n_rows, dtype=np.float64)

    decay = np.exp(-math.log(2.0) * age_months / half_lives)
    salience_boost = np.minimum(SALIENCE_CAP, 1.0 + float(alpha) * np.maximum(0.0, salience))
    raw_weights = np.maximum(0.0, quality) * decay * salience_boost

    mean_w = float(np.mean(raw_weights))
    if mean_w > 0.0 and np.isfinite(mean_w):
        norm_weights = raw_weights / mean_w
    else:
        norm_weights = np.ones(n_rows, dtype=np.float64)

    if is_polars:
        return df.with_columns(pl.Series(name=weight_col, values=norm_weights))
    out = df.copy()
    out[weight_col] = norm_weights
    return out


class ResidualMemory:
    """Tier-2 Working Memory: log-space EWMA residual bias for short horizons (<= 30d).

    Supports hierarchical fallback (series -> category -> global) and a minimum
    sample count guard before applying corrections.
    """

    def __init__(
        self,
        ewma_alpha: float = 0.25,
        max_horizon_days: int = 30,
        clip_log_bias: float = 2.0,
        min_samples: int = 1,
    ) -> None:
        if not 0.0 < ewma_alpha <= 1.0:
            raise ValueError("ewma_alpha must be in (0, 1]")
        self.ewma_alpha = float(ewma_alpha)
        self.max_horizon_days = int(max_horizon_days)
        self.clip_log_bias = float(clip_log_bias)
        self.min_samples = max(1, int(min_samples))
        self._bias: dict[tuple[str, Any], float] = {}
        self._counts: dict[tuple[str, Any], int] = {}

    def is_active(self, horizon_bucket: int | str) -> bool:
        return _parse_horizon_days(horizon_bucket) <= self.max_horizon_days

    def _category_from_series(self, category_group: str) -> str:
        text = str(category_group)
        if "__" in text:
            return text.split("__", 1)[1]
        return text

    def get_log_bias(
        self,
        category_group: str,
        horizon_bucket: int | str,
        series_id: str | None = None,
    ) -> float:
        if not self.is_active(horizon_bucket):
            return 0.0
        candidates: list[tuple[str, Any]] = []
        if series_id is not None:
            candidates.append((f"series:{series_id}", horizon_bucket))
        candidates.append((str(category_group), horizon_bucket))
        cat_only = self._category_from_series(category_group)
        if cat_only != str(category_group):
            candidates.append((f"cat:{cat_only}", horizon_bucket))
        candidates.append(("__global__", horizon_bucket))

        for key in candidates:
            if self._counts.get(key, 0) >= self.min_samples:
                return float(self._bias.get(key, 0.0))
        return 0.0

    def update(
        self,
        category_group: str,
        horizon_bucket: int | str,
        actual: float,
        raw_p50: float,
        is_stockout: bool = False,
        series_id: str | None = None,
    ) -> float:
        """Update log-space EWMA strictly from log1p(actual) - log1p(raw_p50)."""
        if is_stockout or not self.is_active(horizon_bucket):
            return self.get_log_bias(category_group, horizon_bucket, series_id=series_id)

        act = float(actual)
        raw = float(raw_p50)
        if not (np.isfinite(act) and np.isfinite(raw)) or act < 0.0 or raw < 0.0:
            return self.get_log_bias(category_group, horizon_bucket, series_id=series_id)

        err = float(np.log1p(act) - np.log1p(raw))
        keys_to_update: list[tuple[str, Any]] = [
            (str(category_group), horizon_bucket),
            ("__global__", horizon_bucket),
        ]
        if series_id is not None:
            keys_to_update.insert(0, (f"series:{series_id}", horizon_bucket))
        cat_only = self._category_from_series(category_group)
        if cat_only != str(category_group):
            keys_to_update.append((f"cat:{cat_only}", horizon_bucket))

        primary_updated = 0.0
        for idx, k in enumerate(keys_to_update):
            prev = self._bias.get(k, 0.0)
            cnt = self._counts.get(k, 0) + 1
            self._counts[k] = cnt
            upd = (1.0 - self.ewma_alpha) * prev + self.ewma_alpha * err
            upd = float(np.clip(upd, -self.clip_log_bias, self.clip_log_bias))
            self._bias[k] = upd
            if idx == 0:
                primary_updated = upd
        return primary_updated

    def adjust(
        self,
        category_group: str,
        horizon_bucket: int | str,
        raw_p50: float | np.ndarray,
        raw_p10: float | np.ndarray | None = None,
        raw_p90: float | np.ndarray | None = None,
        series_id: str | None = None,
    ) -> float | np.ndarray | tuple[Any, Any, Any]:
        """Apply residual log-bias correction to raw_p50 (and optional raw quantiles)."""
        bias = self.get_log_bias(category_group, horizon_bucket, series_id=series_id)

        def _shift(val: float | np.ndarray) -> float | np.ndarray:
            arr = np.asarray(val, dtype=np.float64)
            shifted = np.maximum(0.0, np.expm1(np.log1p(np.maximum(0.0, arr)) + bias))
            return float(shifted) if np.ndim(val) == 0 else shifted

        corr_p50 = _shift(raw_p50)
        if raw_p10 is None and raw_p90 is None:
            return corr_p50
        corr_p10 = _shift(raw_p10) if raw_p10 is not None else corr_p50
        corr_p90 = _shift(raw_p90) if raw_p90 is not None else corr_p50
        return corr_p10, corr_p50, corr_p90


class ACIState:
    """Tier-3 Asymmetric Adaptive Conformal Inference per (category_group, horizon_bucket)."""

    def __init__(
        self,
        target_alpha_l: float = 0.10,
        target_alpha_u: float = 0.10,
        gamma: float = 0.05,
        window_size: int = 90,
        min_alpha: float = 0.005,
        max_alpha: float = 0.45,
    ) -> None:
        self.target_alpha_l = float(target_alpha_l)
        self.target_alpha_u = float(target_alpha_u)
        self.gamma = float(gamma)
        self.window_size = int(window_size)
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self._state: dict[tuple[str, Any], dict[str, Any]] = {}

    def _get_bucket(self, category_group: str, horizon_bucket: int | str) -> dict[str, Any]:
        key = (str(category_group), horizon_bucket)
        if key not in self._state:
            self._state[key] = {
                "alpha_l": self.target_alpha_l,
                "alpha_u": self.target_alpha_u,
                "scores_l": deque(maxlen=self.window_size),
                "scores_u": deque(maxlen=self.window_size),
            }
        return self._state[key]

    def get_alphas(self, category_group: str, horizon_bucket: int | str) -> tuple[float, float]:
        bucket = self._get_bucket(category_group, horizon_bucket)
        return float(bucket["alpha_l"]), float(bucket["alpha_u"])

    def observe(
        self,
        category_group: str,
        horizon_bucket: int | str,
        actual: float,
        corrected_q10: float,
        corrected_q90: float,
        is_stockout: bool = False,
        issued_p10: float | None = None,
        issued_p90: float | None = None,
    ) -> tuple[float, float]:
        """Update asymmetric alpha_l / alpha_u against exact issued interval;
        store nonconformity scores strictly on post-residual (corrected_q10, corrected_q90).
        """
        bucket = self._get_bucket(category_group, horizon_bucket)
        if is_stockout:
            return float(bucket["alpha_l"]), float(bucket["alpha_u"])

        act = float(actual)
        q10 = float(corrected_q10)
        q90 = float(corrected_q90)
        if not (np.isfinite(act) and np.isfinite(q10) and np.isfinite(q90)) or act < 0.0:
            return float(bucket["alpha_l"]), float(bucket["alpha_u"])

        iss_l = float(issued_p10) if issued_p10 is not None else q10
        iss_u = float(issued_p90) if issued_p90 is not None else q90

        err_l = 1.0 if act < iss_l else 0.0
        err_u = 1.0 if act > iss_u else 0.0

        alpha_l = float(
            np.clip(
                bucket["alpha_l"] + self.gamma * (self.target_alpha_l - err_l),
                self.min_alpha,
                self.max_alpha,
            )
        )
        alpha_u = float(
            np.clip(
                bucket["alpha_u"] + self.gamma * (self.target_alpha_u - err_u),
                self.min_alpha,
                self.max_alpha,
            )
        )
        bucket["alpha_l"] = alpha_l
        bucket["alpha_u"] = alpha_u
        bucket["scores_l"].append(q10 - act)
        bucket["scores_u"].append(act - q90)
        return alpha_l, alpha_u

    def bounds(
        self,
        category_group: str,
        horizon_bucket: int | str,
        corrected_q10: float,
        corrected_p50: float,
        corrected_q90: float,
    ) -> tuple[float, float, float]:
        """Compute calibrated (p10, p50, p90) from post-residual quantiles with non-crossing."""
        bucket = self._get_bucket(category_group, horizon_bucket)
        scores_l = bucket["scores_l"]
        scores_u = bucket["scores_u"]

        q_l = (
            float(np.quantile(np.asarray(scores_l, dtype=np.float64), 1.0 - bucket["alpha_l"]))
            if len(scores_l) >= 5
            else 0.0
        )
        q_u = (
            float(np.quantile(np.asarray(scores_u, dtype=np.float64), 1.0 - bucket["alpha_u"]))
            if len(scores_u) >= 5
            else 0.0
        )

        p50 = max(0.0, float(corrected_p50))
        p10 = max(0.0, float(corrected_q10) - q_l)
        p90 = max(0.0, float(corrected_q90) + q_u)

        p10 = min(p10, p50)
        p90 = max(p90, p50)
        return p10, p50, p90


@dataclass(frozen=True)
class PendingForecast:
    forecast_id: str
    origin_date: datetime
    target_end: datetime
    label_available_at: datetime
    category_group: str
    horizon_bucket: int | str
    raw_p50: float
    corrected_q10: float
    corrected_q90: float
    issued_p10: float
    issued_p90: float
    raw_p10: float = 0.0
    raw_p90: float = 0.0
    corrected_p50: float = 0.0
    issued_p50: float = 0.0
    series_id: str | None = None
    calibration_version: str = "aci-v2"


class PendingForecastQueue:
    """Delayed feedback queue releasing updates only when target_end <= current_origin AND label_available_at <= current_origin."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingForecast] = {}
        self._revealed_ids: set[str] = set()

    def __len__(self) -> int:
        return len(self._pending)

    def enqueue(
        self,
        forecast_id: str,
        origin_date: date | datetime | str,
        target_end: date | datetime | str,
        category_group: str,
        horizon_bucket: int | str,
        raw_p50: float,
        corrected_q10: float,
        corrected_q90: float,
        issued_p10: float,
        issued_p90: float,
        label_available_at: date | datetime | str | None = None,
        raw_p10: float | None = None,
        raw_p90: float | None = None,
        corrected_p50: float | None = None,
        issued_p50: float | None = None,
        series_id: str | None = None,
        calibration_version: str = "aci-v2",
    ) -> PendingForecast:
        t_end = _to_datetime(target_end)
        l_avail = _to_datetime(label_available_at) if label_available_at is not None else t_end
        item = PendingForecast(
            forecast_id=str(forecast_id),
            origin_date=_to_datetime(origin_date),
            target_end=t_end,
            label_available_at=l_avail,
            category_group=str(category_group),
            horizon_bucket=horizon_bucket,
            raw_p50=float(raw_p50),
            corrected_q10=float(corrected_q10),
            corrected_q90=float(corrected_q90),
            issued_p10=float(issued_p10),
            issued_p90=float(issued_p90),
            raw_p10=float(raw_p10) if raw_p10 is not None else float(raw_p50),
            raw_p90=float(raw_p90) if raw_p90 is not None else float(raw_p50),
            corrected_p50=float(corrected_p50) if corrected_p50 is not None else float(raw_p50),
            issued_p50=float(issued_p50) if issued_p50 is not None else float(raw_p50),
            series_id=series_id,
            calibration_version=calibration_version,
        )
        if item.forecast_id not in self._revealed_ids:
            self._pending[item.forecast_id] = item
        return item

    def reveal_matured(
        self,
        current_origin: date | datetime | str,
        actuals_map: Mapping[str, Any],
        residual_memory: ResidualMemory | None = None,
        aci_state: ACIState | None = None,
    ) -> list[PendingForecast]:
        """Reveal matured forecasts (target_end <= current_origin AND label_available_at <= current_origin)."""
        cutoff = _to_datetime(current_origin)
        matured: list[PendingForecast] = []

        for fid in list(self._pending.keys()):
            if fid in self._revealed_ids:
                del self._pending[fid]
                continue
            item = self._pending[fid]
            if item.target_end > cutoff or item.label_available_at > cutoff or fid not in actuals_map:
                continue

            obs = actuals_map[fid]
            if isinstance(obs, Mapping):
                actual = float(obs["actual"])
                is_stockout = bool(obs.get("is_stockout", False))
                obs_avail = obs.get("label_available_at")
                if obs_avail is not None and _to_datetime(obs_avail) > cutoff:
                    continue
            elif isinstance(obs, tuple):
                actual = float(obs[0])
                is_stockout = bool(obs[1]) if len(obs) > 1 else False
            else:
                actual = float(obs)
                is_stockout = False

            if residual_memory is not None:
                residual_memory.update(
                    category_group=item.category_group,
                    horizon_bucket=item.horizon_bucket,
                    actual=actual,
                    raw_p50=item.raw_p50,
                    is_stockout=is_stockout,
                    series_id=item.series_id,
                )

            if aci_state is not None:
                aci_state.observe(
                    category_group=item.category_group,
                    horizon_bucket=item.horizon_bucket,
                    actual=actual,
                    corrected_q10=item.corrected_q10,
                    corrected_q90=item.corrected_q90,
                    is_stockout=is_stockout,
                    issued_p10=item.issued_p10,
                    issued_p90=item.issued_p90,
                )

            del self._pending[fid]
            self._revealed_ids.add(fid)
            matured.append(item)

        return matured
