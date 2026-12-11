"""Compatibility wrapper re-exporting unified SANJEH P09 training pipeline."""
from __future__ import annotations

from apps.api.sanjeh_ml.train_all import compute_v60_rubric_scores, train_all_models

__all__ = ["compute_v60_rubric_scores", "train_all_models"]

if __name__ == "__main__":
    train_all_models()
