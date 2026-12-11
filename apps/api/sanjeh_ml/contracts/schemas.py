"""Pydantic v2 API contracts matching 05_API_Specification_OpenAPI.yaml (v3.2) & P02/P05 Moat Specs."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class DataHealthReport(BaseModel):
    job_id: str
    overall_score: float = Field(ge=0, le=100)
    row_count: int = Field(ge=0)
    module_readiness: dict[str, Literal["READY", "DEGRADED", "BLOCKED"]]
    warnings: list[str]
    schema_columns: list[str] = Field(default_factory=list)
    dataset_name: str = "active_benchmark"
    history_depth_months: int = 36


class PlotlyFigureItem(BaseModel):
    chart_id: str
    title_fa: str
    insight_fa: str
    plotly_json: dict[str, Any]


class PlotlyAnalyticsResponse(BaseModel):
    scope: Literal["CUSTOMER_EDA", "MODEL_DIAGNOSTICS", "AGENT_GENERATED"]
    dataset_summary: dict[str, Any]
    figures: list[PlotlyFigureItem]
    data_transparency: dict[str, Any] | None = None


class WhyAttributionDrivers(BaseModel):
    stockout_pct: float = Field(ge=0.0, le=100.0)
    price_gap_pct: float = Field(ge=0.0, le=100.0)
    trend_campaign_pct: float = Field(ge=0.0, le=100.0)
    seasonality_pct: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_sum_100(self) -> "WhyAttributionDrivers":
        total = round(
            self.stockout_pct + self.price_gap_pct + self.trend_campaign_pct + self.seasonality_pct,
            2,
        )
        if abs(total - 100.0) > 0.1:
            raise ValueError(f"Why-attribution drivers must sum to 100%, got {total}")
        return self


class ProductTopologyNode(BaseModel):
    sku_id: str
    sku_name_fa: str
    category: str
    brand: str = "برند پایه"
    price_tier: Literal["ECONOMY", "MAINSTREAM", "PREMIUM"] = "MAINSTREAM"
    pack_size_usage: str = "استاندارد"
    substitute_group_id: str = "SUB-001"
    current_price_toman: float = Field(ge=0.0)
    days_of_cover: float = Field(ge=0.0)
    is_stockout: bool = False
    own_price_elasticity: float = Field(le=0.0)
    velocity_tier: Literal["A_CORE", "B_EMERGING", "C_SLOW_MOVING"]
    x: float
    y: float
    why_attribution: WhyAttributionDrivers


class TransferenceEdge(BaseModel):
    source_sku_id: str
    source_sku_name_fa: str = ""
    target_sku_id: str
    target_sku_name_fa: str = ""
    transfer_probability: float = Field(ge=0.0, le=1.0)
    migrated_volume_units: float = Field(ge=0.0)
    migrated_value_toman: float = Field(ge=0.0)
    why_attribution: WhyAttributionDrivers
    flow_type: str = "COMPETITOR_OR_STOCKOUT_RECAPTURE"
    same_brand: bool = False


class MigrationTimeBucket(BaseModel):
    jalali_period: str
    source_sku_id: str
    target_sku_id: str
    migrated_volume_units: float = Field(ge=0.0)
    migrated_value_toman: float = Field(ge=0.0)
    dominant_driver: Literal["stockout", "price_gap", "trend_campaign", "seasonality"]


class TopologyGraphResponse(BaseModel):
    mode: Literal["network_churn", "demand_shocks", "price_cannibalization", "demand_transference"]
    period_month: str
    clusters: list[dict[str, Any]]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    impact_ranking: list[dict[str, Any]]
    timeline_months: list[str]
    focal_dual_wing: dict[str, Any]
    detail_rows: list[dict[str, Any]]
    product_nodes: list[ProductTopologyNode] = Field(default_factory=list)
    transference_edges: list[TransferenceEdge] = Field(default_factory=list)
    migration_timeline: list[MigrationTimeBucket] = Field(default_factory=list)
    transition_matrix_summary: dict[str, Any] = Field(default_factory=dict)
    why_attribution_summary: WhyAttributionDrivers | None = None
    data_transparency: dict[str, Any] | None = None


class GlobalFilterParams(BaseModel):
    jalali_from: str | None = None
    jalali_to: str | None = None
    region_id: str | None = "ALL"
    category_id: str | None = "ALL"
    cluster_id: str | None = "ALL"
    sku_id: str | None = "ALL"


class HorizonAvailability(BaseModel):
    horizon_days: Literal[7, 14, 30, 90, 180, 365]
    tier: Literal["SHORT_TERM", "MID_TERM", "LONG_TERM", "EXTENDED_MULTI_YEAR"]
    unlocked: bool
    required_history_days: int = Field(ge=0)
    required_history_months: int = Field(ge=0)
    lock_reason_fa: str | None = None


class WhatIfRequest(BaseModel):
    sku_id: str
    region_or_cluster: str = "ALL"
    horizon_days: int = Field(default=30, ge=7, le=365)
    price_change_pct: float = Field(default=0.0, ge=-0.5, le=1.0)
    promo_discount_pct: float = Field(default=0.0, ge=0.0, le=0.6)
    include_cannibalization: bool = True
    history_depth_months: float | None = Field(default=None, ge=0.0, le=120.0)
    cpi_scenario: Literal["baseline", "mild_disinflation", "high_inflation", "fx_shock"] = "baseline"
    cpi_yoy_override_pct: float | None = Field(default=None, ge=0.0, le=150.0)
    fx_shock_pct: float = Field(default=0.0, ge=-0.30, le=1.50)
    macro_available: bool = True


class AdaptiveForecastRequest(BaseModel):
    sku_id: str
    horizon_days: Literal[7, 14, 30, 90, 180, 365] = 30
    history_depth_months: float | None = Field(default=None, ge=0.0, le=120.0)
    history_depth_days: int | None = Field(default=None, ge=0, le=4000)
    price_change_pct: float = Field(default=0.0, ge=-0.5, le=1.0)
    promo_discount_pct: float = Field(default=0.0, ge=0.0, le=0.6)
    include_cannibalization: bool = True
    cpi_scenario: Literal["baseline", "mild_disinflation", "high_inflation", "fx_shock"] = "baseline"
    cpi_yoy_override_pct: float | None = Field(default=None, ge=0.0, le=150.0)
    fx_shock_pct: float = Field(default=0.0, ge=-0.30, le=1.50)
    macro_available: bool = True
    filters: GlobalFilterParams = Field(default_factory=GlobalFilterParams)


class AdaptiveForecastSeriesPoint(BaseModel):
    date: str
    jalali_date: str
    baseline_p50: float
    p10: float = Field(ge=0.0)
    p50: float = Field(ge=0.0)
    p90: float = Field(ge=0.0)
    band_width_pct: float = Field(ge=0.0)
    jalali_seasonal_mult: float = Field(gt=0.0)
    hijri_lunar_mult: float = Field(gt=0.0)
    macro_scenario_mult: float = Field(gt=0.0)
    event_tag: str | None = None


class OptimizeRunRequest(BaseModel):
    scenario_name: str = "سناریوی بهینه ماه آینده"
    horizon_days: int = Field(default=30, ge=7, le=180)
    max_price_increase_pct: float = Field(default=0.12, ge=0.0, le=0.5)
    max_price_decrease_pct: float = Field(default=0.05, ge=0.0, le=0.5)
    min_portfolio_margin_pct: float = Field(default=0.18, ge=0.0, le=0.8)
    enable_cannibalization: bool = True
    respect_inventory_cap: bool = True
    cvar_risk_weight: float = Field(default=0.18, ge=0.0, le=0.8)
    locked_sku_prices: dict[str, float] = Field(default_factory=dict)
    enable_smart_bundling: bool = True
    cash_floor_locked: bool = True
    enable_abc_capital_allocation: bool = True
    abc_tier_a_bounds: tuple[float, float] = (0.60, 0.70)
    abc_tier_b_bounds: tuple[float, float] = (0.20, 0.30)
    abc_tier_c_bounds: tuple[float, float] = (0.05, 0.15)
    enable_fair_pricing_guardrail: bool = True
    max_inter_cluster_spread_pct: float = Field(default=0.06, ge=0.0, le=0.25)
    max_markup_over_cost_pct: float = Field(default=0.65, ge=0.05, le=2.0)
    individual_price_overrides: dict[str, float] = Field(default_factory=dict)


class WhisperQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    channel: Literal["WEB", "ANALYTICS_COPILOT", "MOBILE_PWA"] = "WEB"
    active_context: dict[str, Any] = Field(default_factory=dict)


class ABMatchPairsRequest(BaseModel):
    treatment_regions: list[str] = Field(min_length=1)
    candidate_control_regions: list[str] | None = None
    start_date: str = "2024-06-01"
    target_module: Literal["M6", "M8", "M8_BUNDLE"] = "M8"


class ABExperimentCreateRequest(BaseModel):
    title_fa: str = Field(min_length=3)
    hypothesis_fa: str = Field(min_length=3)
    target_module: Literal["M6", "M8", "M8_BUNDLE"] = "M8"
    treatment_regions: list[str] = Field(min_length=1)
    control_regions: list[str] = Field(min_length=1)
    start_date: str = "2024-06-01"
    end_date: str = "2024-07-31"
    start_jalali: str = "1403/03/12"
    end_jalali: str = "1403/05/10"


class DecisionContextCreate(BaseModel):
    org_id: str = "00000000-0000-4000-8000-000000000001"
    actor_user_id: str = "00000000-0000-4000-8000-000000000010"
    actor_role: Literal["cfo", "sales_manager", "category_manager", "visitor", "admin"] = "cfo"
    source_module: Literal["M4", "M5", "M8", "TOPOLOGY_M4", "MOBILE_PWA"] = "M8"
    entity_type: Literal["SKU", "BUNDLE", "NODE", "CLUSTER", "REGION"] = "SKU"
    entity_id: str = Field(min_length=1)
    entity_name_fa: str = ""
    scenario_id: str | None = None
    model_recommended_json: dict[str, Any] = Field(default_factory=dict)
    human_decision_json: dict[str, Any] = Field(default_factory=dict)
    model_recommended_fa: str = ""
    human_decision_fa: str = ""
    decision_action: Literal["APPROVED", "MODIFIED", "REJECTED"]
    why_tags: list[str] = Field(default_factory=list)
    rationale_fa: str = Field(min_length=3, max_length=2000)
    expected_margin_delta: float = 0.0


class DecisionOutcomeUpdate(BaseModel):
    org_id: str = "00000000-0000-4000-8000-000000000001"
    actual_margin_30d: float | None = None
    actual_margin_60d: float | None = None


class ExternalTrendIngestRequest(BaseModel):
    org_id: str | None = None
    signal_source: Literal["SOCIAL_VIRAL", "FX_IME_COMMODITY", "SEARCH_VELOCITY", "COMPETITOR_INDEX"]
    category_tag: str = Field(min_length=1, max_length=100)
    signal_title_fa: str = Field(min_length=2, max_length=300)
    signal_strength: float = Field(ge=0.0, le=100.0)
    estimated_lifespan_wks: int = Field(ge=1, le=104)
    fad_classification: Literal["SHORT_FAD_6_8W", "SUSTAINED_TREND", "MACRO_SHOCK"]
    observed_at: str
    observed_jalali: str = "1403/11/12"
    impact_note_fa: str = ""
    payload_json: dict[str, Any] = Field(default_factory=dict)
    signature_hmac: str = Field(min_length=16)


class ExternalTrendToggleItem(BaseModel):
    feed_id: str
    is_enabled_for_models: bool


class ABExperimentStatusUpdate(BaseModel):
    status: Literal["DRAFT", "RUNNING", "COMPLETED", "HALTED", "PROMOTED"]


class WorkflowExceptionActionRequest(BaseModel):
    action: Literal["APPROVED", "DISMISSED", "ACTIONED"]
    rationale_fa: str = Field(default="", max_length=1000)
    log_decision: bool = False


class WebhookToggleRequest(BaseModel):
    id: str
    enabled: bool


class MlopsRetrainRequest(BaseModel):
    mode: Literal["fast_verify", "fast_refit", "full_tournament", "full_bounded"] = "fast_verify"
    dataset_id: str | None = Field(default=None, max_length=128)
    org_id: str = Field(default="00000000-0000-4000-8000-000000000001", max_length=64)
    triggered_by_user_id: str = Field(default="00000000-0000-4000-8000-000000000010", max_length=64)


class ColdStartPreviewRequest(BaseModel):
    sku_id: str = Field(default="SKU-NEW-COLD", max_length=64)
    sku_name_fa: str = Field(default="محصول جدید سنجه (شروع سرد)", max_length=160)
    category: str = Field(default="روغن و خواربار", max_length=80)
    brand: str = Field(default="طبیعت", max_length=64)
    pack_size_label: str = Field(default="خانواده ۱.۸ لیتری", max_length=80)
    unit_price: float = Field(default=145_000.0, gt=0.0, le=50_000_000.0)
    store_cluster: int = Field(default=0, ge=0, le=20)
    live_sales_days: list[float] = Field(default_factory=list, max_length=30)
    horizon_days: int = Field(default=30, ge=1, le=30)
    prior_strength_k: float = Field(default=14.0, ge=1.0, le=90.0)


class MlopsRollbackRequest(BaseModel):
    version_id: str = Field(min_length=1, max_length=64)
    reason_fa: str = Field(default="بازگشت اتمیک به نسخه تاییدشده قبلی", max_length=500)
    org_id: str = Field(default="00000000-0000-4000-8000-000000000001", max_length=64)


class ErpPipelineRunResponse(BaseModel):
    run_id: str
    dataset_id: str
    created_at: str
    source_filename: str
    erp_vendor: str
    gate_status: Literal["READY", "DEGRADED", "BLOCKED"]
    quality_score: float = Field(ge=0.0, le=100.0)
    ready_for_retrain: bool
    cleaning_report: dict[str, Any]
    engineering_report: dict[str, Any]
    data_health: dict[str, Any]
    cache_invalidated: bool = False


class ErpPipelineRunsListResponse(BaseModel):
    runs: list[dict[str, Any]]
    total_runs: int = Field(ge=0)
    active_dataset_id: str | None = None
    available_fixtures: list[dict[str, str]]
