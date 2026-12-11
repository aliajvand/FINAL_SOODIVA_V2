"""Modular ML core primitives: temporal guards, unified metrics, conformal calibration, and manifest builder."""
from __future__ import annotations

from apps.api.sanjeh_ml.core.calibration import (
    apply_delayed_aci_intervals,
    calibrate_cqr_bc_aci,
    enforce_non_crossing_quantiles,
    horizon_width_scale,
)
from apps.api.sanjeh_ml.core.hierarchical_reconciler import (
    build_summing_matrix,
    middle_out_reconcile,
    mint_shrink_reconcile,
    verify_hierarchy_coherence,
)
from apps.api.sanjeh_ml.core.manifest_builder import (
    ACTIVE_MODEL_KEYS,
    build_model_manifest,
    build_multi_horizon_manifest_entry,
    compute_rubric_scores,
    extract_confidence_interval_meta,
    save_manifest,
    validate_manifest_schema,
)
from apps.api.sanjeh_ml.core.memory_optimizer import (
    causal_expanding_target_encode,
    collect_lazy_streaming,
    downcast_polars_frame,
)
from apps.api.sanjeh_ml.core.metrics import (
    compute_auc_pr,
    compute_bias,
    compute_cash_margin_metrics,
    compute_cqr_coverage,
    compute_pinball_loss,
    compute_smape,
    compute_uplift_qini,
    compute_wape,
)
from apps.api.sanjeh_ml.core.newsvendor import (
    build_sku_newsvendor_plan,
    compute_newsvendor_critical_ratio,
    evaluate_newsvendor_realized_profit,
    interpolate_cqr_quantile_demand,
)
from apps.api.sanjeh_ml.core.regime_router import (
    DatasetProfile,
    RegimePlan,
    profile_dataset_for_routing,
    route_execution_regime,
    run_tier1_regularized_baselines,
    run_tier4_duckdb_out_of_core_rollup,
)
from apps.api.sanjeh_ml.core.temporal_guards import (
    TemporalSplit,
    assert_causal_ordering,
    enforce_embargo_mask,
    strict_chronological_split,
    verify_shift1_no_future_leakage,
)

__all__ = [
    "ACTIVE_MODEL_KEYS",
    "DatasetProfile",
    "RegimePlan",
    "TemporalSplit",
    "apply_delayed_aci_intervals",
    "assert_causal_ordering",
    "build_model_manifest",
    "build_multi_horizon_manifest_entry",
    "build_sku_newsvendor_plan",
    "build_summing_matrix",
    "calibrate_cqr_bc_aci",
    "causal_expanding_target_encode",
    "collect_lazy_streaming",
    "compute_auc_pr",
    "compute_bias",
    "compute_cash_margin_metrics",
    "compute_cqr_coverage",
    "compute_newsvendor_critical_ratio",
    "compute_pinball_loss",
    "compute_rubric_scores",
    "compute_smape",
    "compute_uplift_qini",
    "compute_wape",
    "downcast_polars_frame",
    "enforce_embargo_mask",
    "enforce_non_crossing_quantiles",
    "evaluate_newsvendor_realized_profit",
    "extract_confidence_interval_meta",
    "horizon_width_scale",
    "interpolate_cqr_quantile_demand",
    "middle_out_reconcile",
    "mint_shrink_reconcile",
    "profile_dataset_for_routing",
    "route_execution_regime",
    "run_tier1_regularized_baselines",
    "run_tier4_duckdb_out_of_core_rollup",
    "save_manifest",
    "strict_chronological_split",
    "validate_manifest_schema",
    "verify_hierarchy_coherence",
    "verify_shift1_no_future_leakage",
]
