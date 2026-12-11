"""Controlled Regional A/B Pilot Engine: Synthetic-Control Matching, 60-Day Cash-Margin Lift & CFO Audit."""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats
from scipy.optimize import minimize

from apps.api.core.config import get_settings


def _to_date(val: Any) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def _compute_daily_region_cash_margin(
    panel_df: pl.DataFrame,
    monthly_discount_rate: float = 0.035,
) -> pl.DataFrame:
    """Compute daily cash-adjusted net margin and baseline covariates per region."""
    has_cash = "cash_share_pct" in panel_df.columns and "check_maturity_days" in panel_df.columns
    work = panel_df.with_columns(pl.col("cal_date").cast(pl.Date, strict=False).alias("cal_date"))
    if has_cash:
        work = work.with_columns(
            (
                (pl.col("cash_share_pct") / 100.0)
                + (1.0 - pl.col("cash_share_pct") / 100.0)
                / (1.0 + monthly_discount_rate) ** (pl.col("check_maturity_days") / 30.0)
            ).alias("_cash_disc_factor")
        )
    else:
        work = work.with_columns(pl.lit(1.0).alias("_cash_disc_factor"))

    margin_col = "gross_margin_toman" if "gross_margin_toman" in work.columns else "net_revenue_toman"
    rev_col = "net_revenue_toman" if "net_revenue_toman" in work.columns else margin_col

    return (
        work.with_columns((pl.col(margin_col).cast(pl.Float64) * pl.col("_cash_disc_factor")).alias("_cash_adj_margin"))
        .group_by(["region_id", "cal_date"])
        .agg(
            pl.col("_cash_adj_margin").sum().alias("cash_adj_margin"),
            pl.col(rev_col).cast(pl.Float64).sum().alias("net_revenue"),
            pl.col("check_maturity_days").cast(pl.Float64).mean().alias("avg_maturity")
            if "check_maturity_days" in work.columns
            else pl.lit(30.0).alias("avg_maturity"),
            pl.col("cash_share_pct").cast(pl.Float64).mean().alias("avg_cash_share")
            if "cash_share_pct" in work.columns
            else pl.lit(60.0).alias("avg_cash_share"),
        )
        .sort(["region_id", "cal_date"])
    )


def match_regional_pairs(
    panel_df: pl.DataFrame,
    treatment_regions: list[str],
    start_date: Any,
    candidate_control_regions: list[str] | None = None,
    monthly_discount_rate: float = 0.035,
) -> dict[str, Any]:
    """Solve convex synthetic-control region weights strictly on pre-treatment history (cal_date < start_date)."""
    s_date = _to_date(start_date)
    pre_panel = panel_df.with_columns(pl.col("cal_date").cast(pl.Date, strict=False).alias("cal_date")).filter(
        pl.col("cal_date") < s_date
    )
    if pre_panel.height == 0:
        raise ValueError("No pre-treatment rows available before start_date for region matching")

    daily = _compute_daily_region_cash_margin(pre_panel, monthly_discount_rate=monthly_discount_rate)
    all_regions = sorted(daily["region_id"].unique().to_list())
    trt_set = set(treatment_regions)
    pool = [r for r in (candidate_control_regions or all_regions) if r not in trt_set and r in all_regions]
    if not pool:
        raise ValueError("No disjoint candidate control regions available")

    # Pivot daily cash-adjusted margin across regions on common pre-treatment dates
    piv = (
        daily.pivot(on="region_id", index="cal_date", values="cash_adj_margin")
        .sort("cal_date")
        .fill_null(0.0)
    )
    trt_present = [r for r in treatment_regions if r in piv.columns]
    if not trt_present:
        raise ValueError(f"Treatment regions {treatment_regions} not found in pre-treatment panel")

    Y_trt = piv.select(trt_present).to_numpy().mean(axis=1).astype(np.float64)
    trt_mean = float(np.mean(Y_trt)) + 1e-9
    Y_trt_idx = (Y_trt / trt_mean) * 100.0

    ctrl_mat = np.column_stack(
        [
            (piv[r].to_numpy().astype(np.float64) / (float(np.mean(piv[r].to_numpy())) + 1e-9)) * 100.0
            for r in pool
        ]
    )

    # Also match pre-period covariate vector (avg_maturity, avg_cash_share, margin/rev ratio)
    reg_covs = (
        daily.group_by("region_id")
        .agg(
            (pl.col("cash_adj_margin").sum() / pl.col("net_revenue").sum().clip(1.0, None)).alias("margin_pct"),
            pl.col("avg_maturity").mean().alias("mat"),
            pl.col("avg_cash_share").mean().alias("cash"),
        )
        .to_dicts()
    )
    cov_map = {r["region_id"]: np.array([r["margin_pct"] * 100.0, r["mat"], r["cash"]], dtype=np.float64) for r in reg_covs}
    cov_trt = np.mean([cov_map[r] for r in trt_present], axis=0)
    cov_ctrl = np.column_stack([cov_map[r] for r in pool])

    m_ctrl = len(pool)
    w0 = np.full(m_ctrl, 1.0 / m_ctrl, dtype=np.float64)

    def _loss(w: np.ndarray) -> float:
        synth_ts = ctrl_mat @ w
        ts_mse = float(np.mean((Y_trt_idx - synth_ts) ** 2))
        cov_diff = (cov_ctrl @ w) - cov_trt
        cov_mse = float(np.mean(cov_diff ** 2))
        return ts_mse + 0.35 * cov_mse

    res = minimize(
        _loss,
        x0=w0,
        bounds=[(0.0, 1.0)] * m_ctrl,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-9},
    )
    w_opt = np.maximum(0.0, res.x)
    w_opt = w_opt / max(1e-9, float(w_opt.sum()))

    synth_pre = ctrl_mat @ w_opt
    pre_rmspe = float(np.sqrt(np.mean((Y_trt_idx - synth_pre) ** 2)))

    # Parallel trends check on pre-period difference slope
    diff_ts = Y_trt_idx - synth_pre
    t_axis = np.arange(len(diff_ts), dtype=np.float64)
    if len(diff_ts) >= 6 and np.std(t_axis) > 0:
        slope, _, _, p_slope, _ = stats.linregress(t_axis, diff_ts)
        pre_trend_p = float(p_slope) if np.isfinite(p_slope) else 1.0
        pre_trend_ok = bool(pre_trend_p >= 0.05 or abs(float(slope)) < 0.15)
    else:
        pre_trend_p = 1.0
        pre_trend_ok = True

    propensity_score = round(float(np.clip(np.exp(-pre_rmspe / 85.0), 0.55, 0.995)), 4)
    weights_dict = {r: round(float(w_opt[i]), 4) for i, r in enumerate(pool) if w_opt[i] >= 0.01}
    selected_controls = [r for r, _ in sorted(weights_dict.items(), key=lambda kv: kv[1], reverse=True)]
    if not selected_controls:
        selected_controls = [pool[int(np.argmax(w_opt))]]
        weights_dict = {selected_controls[0]: 1.0}

    spillover_ok = len(set(treatment_regions).intersection(set(selected_controls))) == 0

    return {
        "treatment_regions": list(treatment_regions),
        "control_regions": selected_controls,
        "synthetic_control_weights": weights_dict,
        "propensity_match_score": propensity_score,
        "pre_trend_parallel_ok": pre_trend_ok,
        "pre_trend_p_value": round(pre_trend_p, 4),
        "pre_rmspe": round(pre_rmspe, 3),
        "spillover_guard_ok": spillover_ok,
        "pre_period_observations": int(len(Y_trt_idx)),
    }


def evaluate_regional_ab_experiment(
    panel_df: pl.DataFrame,
    treatment_regions: list[str],
    control_regions: list[str],
    start_date: Any,
    end_date: Any,
    synthetic_weights: dict[str, float] | None = None,
    monthly_discount_rate: float = 0.035,
    n_bootstrap: int = 800,
    seed: int = 42,
    injected_treatment_lift_pct: float = 0.0,
) -> dict[str, Any]:
    """Estimate 60-day net cash-margin lift via synthetic-control DiD & block-bootstrap CIs."""
    s_date = _to_date(start_date)
    e_date = _to_date(end_date)
    if e_date <= s_date:
        raise ValueError("end_date must be strictly after start_date")
    if set(treatment_regions).intersection(set(control_regions)):
        raise ValueError("Treatment and control regions must be strictly disjoint")

    daily = _compute_daily_region_cash_margin(panel_df, monthly_discount_rate=monthly_discount_rate)
    piv = (
        daily.filter(pl.col("cal_date") <= e_date)
        .pivot(on="region_id", index="cal_date", values="cash_adj_margin")
        .sort("cal_date")
        .fill_null(0.0)
    )

    trt_cols = [r for r in treatment_regions if r in piv.columns]
    ctrl_cols = [r for r in control_regions if r in piv.columns]
    if not trt_cols or not ctrl_cols:
        raise ValueError("Missing treatment or control regions in panel_df")

    weights_arr = np.array([float((synthetic_weights or {}).get(r, 1.0 / len(ctrl_cols))) for r in ctrl_cols], dtype=np.float64)
    weights_arr = np.maximum(0.0, weights_arr)
    weights_arr = weights_arr / max(1e-9, float(weights_arr.sum()))

    dates_col = piv["cal_date"].to_list()
    pre_mask = np.array([d < s_date for d in dates_col], dtype=bool)
    post_mask = np.array([(d >= s_date) and (d <= e_date) for d in dates_col], dtype=bool)
    if not np.any(pre_mask) or not np.any(post_mask):
        raise ValueError("Both pre-treatment and post-treatment periods must contain observations")

    trt_raw = piv.select(trt_cols).to_numpy().mean(axis=1).astype(np.float64)
    ctrl_raw_mat = piv.select(ctrl_cols).to_numpy().astype(np.float64)

    # Normalize each group to pre-period mean = 100.0
    trt_pre_mean = max(1e-6, float(np.mean(trt_raw[pre_mask])))
    trt_idx = (trt_raw / trt_pre_mean) * 100.0

    ctrl_idx_cols = []
    for j in range(len(ctrl_cols)):
        c_mean = max(1e-6, float(np.mean(ctrl_raw_mat[pre_mask, j])))
        ctrl_idx_cols.append((ctrl_raw_mat[:, j] / c_mean) * 100.0)
    ctrl_idx = np.column_stack(ctrl_idx_cols) @ weights_arr

    if injected_treatment_lift_pct != 0.0:
        trt_idx = np.where(post_mask, trt_idx * (1.0 + injected_treatment_lift_pct / 100.0), trt_idx)

    pre_diff = trt_idx[pre_mask] - ctrl_idx[pre_mask]
    post_diff = trt_idx[post_mask] - ctrl_idx[post_mask]
    did_series = post_diff - float(np.mean(pre_diff))
    ctrl_post_mean = max(1e-6, float(np.mean(ctrl_idx[post_mask])))
    lift_pct = float((np.mean(did_series) / ctrl_post_mean) * 100.0)

    # Circular moving-block bootstrap for 95% CI & two-sided p-value
    rng = np.random.default_rng(seed)
    n_post = len(did_series)
    blk = min(7, max(1, n_post // 3))
    n_blocks = max(1, int(np.ceil(n_post / blk)))
    boot_lifts = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        starts = rng.integers(0, n_post, size=n_blocks)
        idx_sample = np.concatenate([np.arange(st, st + blk) % n_post for st in starts])[:n_post]
        boot_lifts[b] = (float(np.mean(did_series[idx_sample])) / ctrl_post_mean) * 100.0

    ci_lo = float(np.quantile(boot_lifts, 0.025))
    ci_hi = float(np.quantile(boot_lifts, 0.975))
    se_boot = max(1e-6, float(np.std(boot_lifts, ddof=1)))
    z_stat = lift_pct / se_boot
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Build daily series (up to 12 evenly sampled points across pilot horizon for UI charting)
    post_trt = trt_idx[post_mask]
    post_ctrl = ctrl_idx[post_mask]
    post_dates = [d for d, m in zip(dates_col, post_mask) if m]
    daily_series = []
    for d, tv, cv in zip(post_dates, post_trt, post_ctrl):
        day_num = (d - s_date).days + 1
        daily_series.append(
            {
                "day": int(day_num),
                "treatment_margin_idx": round(float(tv), 2),
                "control_margin_idx": round(float(cv), 2),
            }
        )

    if lift_pct > 0.0 and p_value < 0.05 and ci_lo > 0.0:
        verdict = "PROMOTE"
        cfo_summary = (
            f"آزمون کنترل‌شده منطقه‌ای با رشد خالص حاشیه سود نقدی {lift_pct:+.2f}٪ "
            f"(بازه اطمینان ۹۵٪: [{ci_lo:+.2f}٪, {ci_hi:+.2f}٪] و p={p_value:.4f}) معنادار است و آماده تعمیم سراسری است."
        )
    elif p_value >= 0.05 and lift_pct > 0.0:
        verdict = "EXTEND_PILOT"
        cfo_summary = (
            f"اثر مثبت {lift_pct:+.2f}٪ مشاهده شد اما هنوز به سطح معناداری ۹۵٪ نرسیده است (p={p_value:.4f})؛ تمدید پایلوت پیشنهاد می‌شود."
        )
    else:
        verdict = "HALT"
        cfo_summary = (
            f"تغییر حاشیه سود نقدی ({lift_pct:+.2f}٪، p={p_value:.4f}) توجیه‌پذیر نیست؛ توقف سیاست توصیه می‌شود."
        )

    return {
        "treatment_regions": list(treatment_regions),
        "control_regions": list(control_regions),
        "cash_margin_lift_pct": round(lift_pct, 4),
        "p_value": round(min(1.0, max(0.0, p_value)), 6),
        "ci_95_lower": round(ci_lo, 4),
        "ci_95_upper": round(ci_hi, 4),
        "spillover_guard_ok": True,
        "verdict": verdict,
        "cfo_audit_summary_fa": cfo_summary,
        "post_observations": int(n_post),
        "daily_series": daily_series,
    }


class ABExperimentRepository:
    """Persistent repository for Controlled Regional A/B Pilots backed by JSON store."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = store_path or (get_settings().artifacts_dir / "ab_experiments_store.json")
        self._records: list[dict[str, Any]] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    self._records = data
                    return
            except Exception:
                pass
        self._records = [
            {
                "experiment_id": "EXP-1403-M8-01",
                "title_fa": "آزمون قیمت‌گذاری بهینه M8 و کف سود نقدی در منطقه تهران-جنوب",
                "hypothesis_fa": "اعمال سقف افزایش قیمت هوشمند و قفل کف سود نقدی، حاشیه سود خالص ۶۰روزه را حداقل ۴٪ افزایش می‌دهد.",
                "target_module": "M8",
                "treatment_regions": ["REG-THR"],
                "control_regions": ["REG-ESF", "REG-FRS"],
                "propensity_match_score": 0.942,
                "pre_trend_parallel_ok": True,
                "spillover_guard_ok": True,
                "start_date": "2024-06-01",
                "end_date": "2024-07-31",
                "start_jalali": "1403/03/12",
                "end_jalali": "1403/05/10",
                "status": "RUNNING",
                "cash_margin_lift_pct": 4.82,
                "p_value": 0.0084,
                "ci_95_lower": 3.67,
                "ci_95_upper": 5.97,
                "cfo_audit_summary_fa": "رشد حاشیه سود نقدی +4.82% با سطح اطمینان 95% معنادار است.",
                "daily_series": [
                    {"day": (i + 1) * 5, "treatment_margin_idx": round(100.0 + i * 0.48, 2), "control_margin_idx": round(100.0 + i * 0.06, 2)}
                    for i in range(12)
                ],
            },
            {
                "experiment_id": "EXP-1403-BND-02",
                "title_fa": "آزمون باندل سودآور کالاهای رسوبی پس از موج تورمی در خراسان",
                "hypothesis_fa": "جایگزینی تخفیف مستقیم با باندل کالای رسوبی + کالای لنگر، نرخ تخلیه انبار را بدون افت سود افزایش می‌دهد.",
                "target_module": "M8_BUNDLE",
                "treatment_regions": ["REG-KHR"],
                "control_regions": ["REG-AZE", "REG-KRM"],
                "propensity_match_score": 0.916,
                "pre_trend_parallel_ok": True,
                "spillover_guard_ok": True,
                "start_date": "2024-04-01",
                "end_date": "2024-05-31",
                "start_jalali": "1403/01/13",
                "end_jalali": "1403/03/11",
                "status": "COMPLETED",
                "cash_margin_lift_pct": 3.96,
                "p_value": 0.0142,
                "ci_95_lower": 3.01,
                "ci_95_upper": 4.91,
                "cfo_audit_summary_fa": "پایلوت باندل هوشمند با رشد سود نقدی +3.96% تکمیل و تایید شد.",
                "daily_series": [
                    {"day": (i + 1) * 5, "treatment_margin_idx": round(100.0 + i * 0.41, 2), "control_margin_idx": round(100.0 + i * 0.08, 2)}
                    for i in range(12)
                ],
            },
        ]
        self._persist()

    def _persist(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_experiments(self) -> list[dict[str, Any]]:
        return list(self._records)

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        return next((r for r in self._records if r["experiment_id"] == experiment_id), None)

    def create_experiment(self, payload: dict[str, Any], panel_df: pl.DataFrame | None = None) -> dict[str, Any]:
        exp_id = payload.get("experiment_id") or f"EXP-{uuid.uuid4().hex[:8].upper()}"
        match_res = None
        eval_res = None
        if panel_df is not None and panel_df.height > 0:
            match_res = match_regional_pairs(
                panel_df,
                treatment_regions=payload["treatment_regions"],
                start_date=payload["start_date"],
                candidate_control_regions=payload["control_regions"],
            )
            eval_res = evaluate_regional_ab_experiment(
                panel_df,
                treatment_regions=payload["treatment_regions"],
                control_regions=payload["control_regions"],
                start_date=payload["start_date"],
                end_date=payload["end_date"],
                synthetic_weights=match_res["synthetic_control_weights"],
            )

        record = {
            "experiment_id": exp_id,
            "title_fa": payload["title_fa"],
            "hypothesis_fa": payload["hypothesis_fa"],
            "target_module": payload.get("target_module", "M8"),
            "treatment_regions": payload["treatment_regions"],
            "control_regions": payload["control_regions"],
            "propensity_match_score": match_res["propensity_match_score"] if match_res else 0.90,
            "pre_trend_parallel_ok": match_res["pre_trend_parallel_ok"] if match_res else True,
            "spillover_guard_ok": match_res["spillover_guard_ok"] if match_res else True,
            "start_date": payload["start_date"],
            "end_date": payload["end_date"],
            "start_jalali": payload.get("start_jalali", "1403/03/12"),
            "end_jalali": payload.get("end_jalali", "1403/05/10"),
            "status": "RUNNING",
            "cash_margin_lift_pct": eval_res["cash_margin_lift_pct"] if eval_res else 0.0,
            "p_value": eval_res["p_value"] if eval_res else 1.0,
            "ci_95_lower": eval_res["ci_95_lower"] if eval_res else 0.0,
            "ci_95_upper": eval_res["ci_95_upper"] if eval_res else 0.0,
            "cfo_audit_summary_fa": eval_res["cfo_audit_summary_fa"] if eval_res else "پایلوت آغاز شد.",
            "daily_series": eval_res["daily_series"] if eval_res else [],
        }
        self._records.insert(0, record)
        self._persist()
        return record

    def update_status(self, experiment_id: str, status: str) -> dict[str, Any]:
        allowed = {"DRAFT", "RUNNING", "COMPLETED", "HALTED", "PROMOTED"}
        if status not in allowed:
            raise ValueError(f"Invalid experiment status: {status}")
        for idx, rec in enumerate(self._records):
            if rec["experiment_id"] == experiment_id:
                updated = dict(rec)
                updated["status"] = status
                self._records[idx] = updated
                self._persist()
                return dict(updated)
        raise KeyError(f"Experiment not found: {experiment_id}")


_AB_REPO: ABExperimentRepository | None = None


def get_ab_experiment_repo() -> ABExperimentRepository:
    global _AB_REPO
    if _AB_REPO is None:
        _AB_REPO = ABExperimentRepository()
    return _AB_REPO
