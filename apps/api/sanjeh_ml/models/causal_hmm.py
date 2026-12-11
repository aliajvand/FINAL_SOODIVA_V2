"""Causal Multi-Level Gaussian HMM with Strict Online Forward Filtering (v6.0).

Guarantees ZERO future leakage:
1. Parameters (transition matrix, means, variances, initial probs) fit ONLY on t <= cutoff.
2. State probabilities computed strictly via online causal forward filtering:
       alpha_t(k) = P(z_t = k | x_{1:t})
   NEVER calls Viterbi `.predict()` or forward-backward smoothing over evaluation slices.
3. States are sorted canonically by ascending emission mean (0=Low, 1=Normal, 2=High)
   so state identities never switch across cutoffs (B5-safe).
4. Panel attachment lags all HMM outputs by `.shift(1)` so features at time t depend only on x_{1:t-1}.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM


def _logsumexp_1d(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not np.isfinite(m):
        return -1e12
    return m + float(np.log(np.sum(np.exp(a - m))))


class CausalGaussianHMM:
    """3-State Diagonal Gaussian HMM with strictly online causal forward filtering."""

    def __init__(self, n_states: int = 3, cov_floor: float = 1e-2, random_state: int = 42) -> None:
        self.n_states = int(n_states)
        self.cov_floor = float(cov_floor)
        self.random_state = int(random_state)
        self.means_: np.ndarray = np.linspace(-1.0, 1.0, self.n_states)
        self.vars_: np.ndarray = np.ones(self.n_states)
        self.transmat_: np.ndarray = np.full((self.n_states, self.n_states), 1.0 / self.n_states)
        self.startprob_: np.ndarray = np.full(self.n_states, 1.0 / self.n_states)
        self._fitted = False

    def fit(self, obs_1d: np.ndarray) -> "CausalGaussianHMM":
        """Fit HMM strictly on training sequence obs_1d (t <= cutoff)."""
        x = np.nan_to_num(np.asarray(obs_1d, dtype=np.float64).ravel(), nan=0.0, posinf=3.0, neginf=-3.0)
        if len(x) < max(12, self.n_states * 4) or float(np.std(x)) < 1e-6:
            self.means_ = np.linspace(-1.0, 1.0, self.n_states)
            self.vars_ = np.ones(self.n_states)
            self.transmat_ = np.eye(self.n_states) * 0.8 + (1.0 - np.eye(self.n_states)) * (0.2 / max(1, self.n_states - 1))
            self.startprob_ = np.full(self.n_states, 1.0 / self.n_states)
            self._fitted = True
            return self

        # Tiny deterministic jitter prevents degenerate zero-variance collapse on sparse series
        rng = np.random.default_rng(self.random_state)
        x_fit = (x + rng.normal(0.0, 1e-4, size=len(x))).reshape(-1, 1)

        try:
            # Deterministic 1D quantile mean seed avoids non-deterministic OpenMP KMeans thread races on Windows MKL
            hmm = GaussianHMM(
                n_components=self.n_states,
                covariance_type="diag",
                n_iter=60,
                min_covar=self.cov_floor,
                init_params="stc",
                params="stmc",
                random_state=self.random_state,
            )
            hmm.means_ = np.quantile(x_fit, np.linspace(0.15, 0.85, self.n_states)).reshape(-1, 1)
            hmm.fit(x_fit)
            means = hmm.means_.ravel()
            vars_ = np.maximum(self.cov_floor, hmm.covars_.ravel())
            trans = np.maximum(1e-6, hmm.transmat_)
            trans = trans / trans.sum(axis=1, keepdims=True)
            sp = np.maximum(1e-6, hmm.startprob_)
            sp = sp / sp.sum()
        except Exception:
            q = np.quantile(x, np.linspace(0.15, 0.85, self.n_states))
            means = q
            vars_ = np.full(self.n_states, max(self.cov_floor, float(np.var(x))))
            trans = np.eye(self.n_states) * 0.8 + (1.0 - np.eye(self.n_states)) * (0.2 / max(1, self.n_states - 1))
            sp = np.full(self.n_states, 1.0 / self.n_states)

        # Canonical ordering by ascending mean (0=Low, 1=Normal, 2=High) -> prevents B5 label switching
        order = np.argsort(means)
        self.means_ = means[order]
        self.vars_ = vars_[order]
        self.transmat_ = trans[np.ix_(order, order)]
        self.startprob_ = sp[order]
        self._fitted = True
        return self

    def forward_filter(self, obs_1d: np.ndarray) -> dict[str, np.ndarray]:
        """Online causal forward filter: alpha_t(k) = P(z_t = k | x_{1:t}) strictly in log-space."""
        if not self._fitted:
            raise RuntimeError("CausalGaussianHMM must be fit before calling forward_filter")

        x = np.nan_to_num(np.asarray(obs_1d, dtype=np.float64).ravel(), nan=0.0, posinf=4.0, neginf=-4.0)
        n = len(x)
        k_cnt = self.n_states

        alpha = np.zeros((n, k_cnt), dtype=np.float64)
        expected_z = np.zeros(n, dtype=np.float64)
        entropy = np.zeros(n, dtype=np.float64)
        surprise = np.zeros(n, dtype=np.float64)
        dwell = np.zeros(n, dtype=np.float64)

        log_trans = np.log(np.maximum(1e-12, self.transmat_))
        log_start = np.log(np.maximum(1e-12, self.startprob_))
        inv_2v = 0.5 / np.maximum(self.cov_floor, self.vars_)
        log_norm = -0.5 * np.log(2.0 * np.pi * np.maximum(self.cov_floor, self.vars_))

        prev_log_alpha: np.ndarray | None = None
        prev_map_state = -1
        curr_dwell = 0

        for t in range(n):
            # Log-Gaussian emission probability for observation x[t]
            log_emit = log_norm - ((x[t] - self.means_) ** 2) * inv_2v
            if prev_log_alpha is None:
                log_prior = log_start
            else:
                # logsumexp_i (log_alpha_{t-1}(i) + log A_{i, j})
                log_prior = np.array(
                    [_logsumexp_1d(prev_log_alpha + log_trans[:, j]) for j in range(k_cnt)],
                    dtype=np.float64,
                )

            log_joint = log_prior + log_emit
            log_z = _logsumexp_1d(log_joint)
            log_a = log_joint - log_z
            probs = np.exp(log_a)
            probs = probs / (np.sum(probs) + 1e-12)
            alpha[t] = probs

            # Predicted distribution before seeing x[t] vs filtered distribution after seeing x[t]
            prior_probs = np.exp(log_prior - _logsumexp_1d(log_prior))
            prior_probs = prior_probs / (np.sum(prior_probs) + 1e-12)
            surprise[t] = float(np.sum(probs * np.log((probs + 1e-9) / (prior_probs + 1e-9))))

            expected_z[t] = float(np.dot(probs, self.means_))
            entropy[t] = float(-np.sum(probs * np.log(probs + 1e-9)))

            map_state = int(np.argmax(probs))
            if map_state == prev_map_state:
                curr_dwell += 1
            else:
                curr_dwell = 1
                prev_map_state = map_state
            dwell[t] = float(curr_dwell)
            prev_log_alpha = log_a

        return {
            "hmm_p_low": alpha[:, 0] if k_cnt >= 1 else np.zeros(n),
            "hmm_p_high": alpha[:, -1] if k_cnt >= 2 else np.zeros(n),
            "hmm_expected_z": expected_z,
            "hmm_regime_entropy": entropy,
            "hmm_transition_surprise": surprise,
            "hmm_dwell_time": dwell,
        }


def attach_multilevel_causal_hmm(
    df: pl.DataFrame,
    group_col: str | None,
    date_col: str,
    value_col: str,
    cutoff_date: Any,
    prefix: str = "",
    lag_steps: int = 1,
) -> pl.DataFrame:
    """Fit global & per-group CausalGaussianHMM strictly on t <= cutoff_date, forward-filter causally, and shift(lag_steps)."""
    if df.height == 0 or date_col not in df.columns or value_col not in df.columns:
        return df

    lag_k = max(1, int(lag_steps))
    # 1. Global series anomaly sequence (daily total vs 28-day causal rolling mean)
    glob_daily = (
        df.sort([date_col])
        .group_by(date_col, maintain_order=True)
        .agg(pl.col(value_col).cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("_gv"))
        .sort(date_col)
        .with_columns(
            (
                (pl.col("_gv") - pl.col("_gv").shift(1).rolling_mean(window_size=28, min_samples=1))
                / (pl.col("_gv").shift(1).rolling_std(window_size=28, min_samples=2).fill_null(1.0) + 1e-3)
            )
            .fill_null(0.0)
            .clip(-4.0, 4.0)
            .alias("_gz")
        )
    )
    g_tr = glob_daily.filter(pl.col(date_col) <= cutoff_date)["_gz"].to_numpy()
    g_hmm = CausalGaussianHMM(n_states=3, cov_floor=0.05, random_state=42).fit(g_tr)
    g_out = g_hmm.forward_filter(glob_daily["_gz"].to_numpy())

    # Lag by lag_k steps so features on date t only observe states filtered up to t-lag_k (strict zero future leak)
    glob_feats = glob_daily.select([date_col]).with_columns(
        *[
            pl.Series(f"{prefix}global_{k}", v).shift(lag_k).fill_null(0.33 if "p_" in k else 0.0)
            for k, v in g_out.items()
        ]
    )

    work = df.join(glob_feats, on=date_col, how="left")

    # 2. Per-group (cluster/store) CausalGaussianHMM if group_col provided
    if group_col and group_col in work.columns:
        grp_daily = (
            work.sort([group_col, date_col])
            .group_by([group_col, date_col], maintain_order=True)
            .agg(pl.col(value_col).cast(pl.Float64, strict=False).fill_null(0.0).sum().alias("_cv"))
            .sort([group_col, date_col])
            .with_columns(
                (
                    (pl.col("_cv") - pl.col("_cv").shift(1).rolling_mean(window_size=28, min_samples=1).over(group_col))
                    / (pl.col("_cv").shift(1).rolling_std(window_size=28, min_samples=2).over(group_col).fill_null(1.0) + 1e-3)
                )
                .fill_null(0.0)
                .clip(-4.0, 4.0)
                .alias("_cz")
            )
        )
        # Fit a shared cluster-anomaly HMM across all training group-days (strictly <= cutoff_date)
        c_tr = grp_daily.filter(pl.col(date_col) <= cutoff_date)["_cz"].to_numpy()
        c_hmm = CausalGaussianHMM(n_states=3, cov_floor=0.05, random_state=43).fit(c_tr)

        parts: list[pl.DataFrame] = []
        for _, sub_df in grp_daily.partition_by(group_col, as_dict=True).items():
            sub_sorted = sub_df.sort(date_col)
            c_out = c_hmm.forward_filter(sub_sorted["_cz"].to_numpy())
            parts.append(
                sub_sorted.select([group_col, date_col]).with_columns(
                    *[
                        pl.Series(f"{prefix}cluster_{k}", v).shift(lag_k).fill_null(0.33 if "p_" in k else 0.0)
                        for k, v in c_out.items()
                    ]
                )
            )
        if parts:
            c_feat_df = pl.concat(parts)
            work = work.join(c_feat_df, on=[group_col, date_col], how="left")

    return work
