"""Determinism, Windows-safe GBDT threading, provenance hashing, and block-bootstrap CI utilities."""
from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.core.metrics import compute_bias, compute_wape

DEFAULT_SEED = 42

_NON_DETERMINISTIC_TIMING_KEYS = frozenset(
    {
        "trained_at",
        "timestamp",
        "generated_at",
        "created_at",
        "train_seconds",
        "total_train_seconds",
        "train_ms",
        "train_time_s",
        "solve_time_ms",
        "inference_p50_ms",
        "what_if_p50_ms",
        "what_if_p95_ms",
        "adaptive_365d_ms",
        "milp_solve_ms",
        "latency_ms",
        "latency_sla_benchmarks",
        "_tournament_objects",
    }
)


def set_all_seeds(seed: int = DEFAULT_SEED) -> None:
    """Pin Python, NumPy, and (if already loaded) PyTorch RNGs for deterministic execution."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        try:
            torch_mod.manual_seed(seed)
            if torch_mod.cuda.is_available():
                torch_mod.cuda.manual_seed_all(seed)
        except Exception:
            pass


def lgbm_deterministic_params(**overrides: Any) -> dict[str, Any]:
    """Return Windows-safe, bit-deterministic LightGBM parameters (single-thread row-wise)."""
    params: dict[str, Any] = {
        "force_row_wise": True,
        "deterministic": True,
        "num_threads": 1,
        "random_state": DEFAULT_SEED,
        "verbose": -1,
    }
    params.update(overrides)
    return params


def _hash_paths(paths: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_provenance_hashes(tuned_on_max_date: str | None = None) -> dict[str, Any]:
    """Compute SHA-256 provenance stamps for code, data, config, and tuned_on_max_date."""
    settings = get_settings()
    mvp_root = settings.root_dir
    ml_dir = mvp_root / "apps" / "api" / "sanjeh_ml"
    code_files = [p for p in ml_dir.rglob("*.py") if "__pycache__" not in p.parts]
    code_hash = _hash_paths(code_files, mvp_root)

    config_files = [
        mvp_root / "apps" / "api" / "core" / "config.py",
        mvp_root / "apps" / "api" / "sanjeh_ml" / "core" / "regime_router.py",
    ]
    config_hash = _hash_paths([p for p in config_files if p.exists()], mvp_root)

    data_h = hashlib.sha256()
    data_dir = mvp_root / "data"
    if data_dir.exists():
        data_files = sorted(
            p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".parquet", ".csv", ".json"}
        )
        for p in data_files:
            rel = str(p.relative_to(mvp_root)).replace("\\", "/")
            st = p.stat()
            data_h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}|".encode("utf-8"))
    data_hash = data_h.hexdigest()

    return {
        "code_hash": code_hash,
        "data_hash": data_hash,
        "config_hash": config_hash,
        "tuned_on_max_date": str(tuned_on_max_date or "unknown"),
        "determinism_profile": {
            "force_row_wise": True,
            "deterministic": True,
            "num_threads": 1,
            "seed": DEFAULT_SEED,
        },
    }


def stamp_artifact_provenance(
    payload: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Attach code_hash, data_hash, config_hash, and tuned_on_max_date to an artifact dict."""
    payload["code_hash"] = provenance["code_hash"]
    payload["data_hash"] = provenance["data_hash"]
    payload["config_hash"] = provenance["config_hash"]
    payload["tuned_on_max_date"] = provenance["tuned_on_max_date"]
    payload["determinism_profile"] = provenance["determinism_profile"]
    return payload


def canonicalize_json_for_determinism(obj: Any) -> Any:
    """Strip non-deterministic timestamps and runtime durations for canonical equality checks."""
    if isinstance(obj, dict):
        return {
            k: canonicalize_json_for_determinism(v)
            for k, v in sorted(obj.items())
            if k not in _NON_DETERMINISTIC_TIMING_KEYS and not k.endswith(("_sec", "_ms", "_seconds"))
        }
    if isinstance(obj, list):
        return [canonicalize_json_for_determinism(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 10)
    return str(obj) if hasattr(obj, "isoformat") else obj


def block_bootstrap_ci(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    *,
    p10: np.ndarray | list[float] | None = None,
    p90: np.ndarray | list[float] | None = None,
    stockout_mask: np.ndarray | list[bool] | None = None,
    block_size: int = 7,
    n_boot: int = 400,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute moving-block bootstrap 95% CIs for all days and non-stockout days."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo = np.asarray(p10, dtype=np.float64) if p10 is not None else None
    hi = np.asarray(p90, dtype=np.float64) if p90 is not None else None

    def _ci_for_slice(
        yt_s: np.ndarray,
        yp_s: np.ndarray,
        lo_s: np.ndarray | None,
        hi_s: np.ndarray | None,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        n = int(yt_s.size)
        if n == 0:
            return {"n": 0, "wape": None, "mae": None, "bias": None, "cqr_coverage_pct": None}
        b_len = max(1, min(int(block_size), n))
        n_blocks = max(1, int(np.ceil(n / b_len)))
        max_start = max(1, n - b_len + 1)

        wapes = np.empty(n_boot, dtype=np.float64)
        maes = np.empty(n_boot, dtype=np.float64)
        biases = np.empty(n_boot, dtype=np.float64)
        covs = np.empty(n_boot, dtype=np.float64) if (lo_s is not None and hi_s is not None) else None

        for b in range(n_boot):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b_len) for s in starts])[:n]
            yt_b = yt_s[idx]
            yp_b = yp_s[idx]
            wapes[b] = compute_wape(yt_b, yp_b)
            maes[b] = float(np.mean(np.abs(yt_b - yp_b)))
            biases[b] = compute_bias(yt_b, yp_b)
            if covs is not None and lo_s is not None and hi_s is not None:
                covs[b] = float(np.mean((yt_b >= lo_s[idx]) & (yt_b <= hi_s[idx])) * 100.0)

        def _fmt(point: float, arr: np.ndarray) -> dict[str, float]:
            q_lo, q_hi = np.percentile(arr, [2.5, 97.5])
            return {"point": round(float(point), 4), "ci95_low": round(float(q_lo), 4), "ci95_high": round(float(q_hi), 4)}

        res: dict[str, Any] = {
            "n": n,
            "wape": _fmt(compute_wape(yt_s, yp_s), wapes),
            "mae": _fmt(float(np.mean(np.abs(yt_s - yp_s))), maes),
            "bias": _fmt(compute_bias(yt_s, yp_s), biases),
        }
        if covs is not None and lo_s is not None and hi_s is not None:
            pt_cov = float(np.mean((yt_s >= lo_s) & (yt_s <= hi_s)) * 100.0)
            res["cqr_coverage_pct"] = _fmt(pt_cov, covs)
        return res

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "all_days": _ci_for_slice(yt, yp, lo, hi, rng),
    }
    if stockout_mask is not None:
        sm = np.asarray(stockout_mask, dtype=bool)
        non_so = ~sm
    else:
        non_so = yt > 0.0
    out["non_stockout_days"] = _ci_for_slice(
        yt[non_so],
        yp[non_so],
        lo[non_so] if lo is not None else None,
        hi[non_so] if hi is not None else None,
        rng,
    )
    return out
