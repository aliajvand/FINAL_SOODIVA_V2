"""Hardware acceleration detection and deterministic parameter helpers."""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Any

import numpy as np

_VALID_DEVICES = {"auto", "gpu", "cpu"}
_VALID_MODES = {"fast", "strict"}


def _resolve_device_setting() -> str:
    raw = os.environ.get("SANJEH_DEVICE", "auto").strip().lower()
    return raw if raw in _VALID_DEVICES else "auto"


def _resolve_mode_setting(mode: str | None = None) -> str:
    raw = (
        mode if mode is not None else os.environ.get("SANJEH_DETERMINISM_MODE", "fast")
    )
    normalized = str(raw).strip().lower()
    return normalized if normalized in _VALID_MODES else "fast"


@lru_cache(maxsize=1)
def _probe_cuda_once() -> tuple[bool, str | None, str]:
    """Probe NVIDIA CUDA availability in < 1s without hanging or crashing."""
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return True, first_line, "nvidia-smi"
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            name = None
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "CUDA GPU"
            return True, name, "torch"
    except Exception:
        pass

    return False, None, "none"


def detect_compute_backend(mode: str | None = None) -> dict[str, Any]:
    """Detect active compute backend from env vars and CUDA probe."""
    requested_device = _resolve_device_setting()
    resolved_mode = _resolve_mode_setting(mode)
    cuda_available, gpu_name, probe_source = _probe_cuda_once()

    use_gpu = (
        resolved_mode != "strict"
        and requested_device != "cpu"
        and cuda_available
    )
    active_device = "gpu" if use_gpu else "cpu"

    return {
        "device": active_device,
        "requested_device": requested_device,
        "mode": resolved_mode,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "probe_source": probe_source,
    }


def get_lgbm_params(
    alpha: float | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Return ready-to-use LightGBM CPU parameters for fast or strict mode."""
    resolved_mode = _resolve_mode_setting(mode)

    if resolved_mode == "strict":
        params: dict[str, Any] = {
            "device": "cpu",
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
    else:
        params = {
            "device": "cpu",
            "num_threads": 4,
            "force_row_wise": True,
            "verbose": -1,
        }

    if alpha is not None:
        params["objective"] = "quantile"
        params["alpha"] = float(alpha)

    return params


def get_catboost_params(mode: str | None = None) -> dict[str, Any]:
    """Return ready-to-use CatBoost parameters for fast or strict mode."""
    backend = detect_compute_backend(mode=mode)
    resolved_mode = backend["mode"]

    if backend["device"] == "gpu" and resolved_mode != "strict":
        return {
            "task_type": "GPU",
            "verbose": 0,
        }

    thread_count = 1 if resolved_mode == "strict" else 4
    return {
        "task_type": "CPU",
        "thread_count": thread_count,
        "verbose": 0,
    }


def get_xgboost_params(mode: str | None = None) -> dict[str, Any]:
    """Return ready-to-use XGBoost parameters for fast or strict mode."""
    backend = detect_compute_backend(mode=mode)
    resolved_mode = backend["mode"]

    if backend["device"] == "gpu" and resolved_mode != "strict":
        return {
            "device": "cuda",
            "tree_method": "hist",
        }

    n_jobs = 1 if resolved_mode == "strict" else 4
    return {
        "device": "cpu",
        "tree_method": "hist",
        "n_jobs": n_jobs,
    }
