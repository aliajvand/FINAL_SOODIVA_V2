-- ============================================================================
-- SANJEH Decision Intelligence Platform (Modular 8-Module + Analytics + Graph)
-- Supabase / PostgreSQL 16 + TimescaleDB Ready Schema DDL
-- Version: 3.2.0
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ----------------------------------------------------------------------------
-- 1. DIMENSION TABLES
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS dim_distribution_nodes (
    node_id             VARCHAR(64) PRIMARY KEY,
    node_name           VARCHAR(255) NOT NULL,
    region              VARCHAR(100) NOT NULL,
    province            VARCHAR(100) NOT NULL,
    city                VARCHAR(100) NOT NULL,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    channel_type        VARCHAR(64) NOT NULL,
    territory_manager   VARCHAR(128),
    is_active           BOOLEAN DEFAULT TRUE,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nodes_region_channel ON dim_distribution_nodes(region, channel_type);

CREATE TABLE IF NOT EXISTS dim_products (
    sku_id              VARCHAR(64) PRIMARY KEY,
    sku_name            VARCHAR(255) NOT NULL,
    category            VARCHAR(100) NOT NULL,
    sub_category        VARCHAR(100),
    brand               VARCHAR(100),
    substitute_group_id VARCHAR(64),
    storability_index   NUMERIC(5, 2) DEFAULT 0.50,
    unit_cost_cogs      NUMERIC(18, 2) NOT NULL CHECK (unit_cost_cogs >= 0),
    base_list_price     NUMERIC(18, 2) NOT NULL CHECK (base_list_price > 0),
    min_allowed_price   NUMERIC(18, 2),
    max_allowed_price   NUMERIC(18, 2),
    min_margin_pct      NUMERIC(6, 4) DEFAULT 0.10,
    is_anchor_sku       BOOLEAN DEFAULT FALSE,
    is_active           BOOLEAN DEFAULT TRUE,
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_products_category_subgrp ON dim_products(category, substitute_group_id);

CREATE TABLE IF NOT EXISTS dim_calendar_macro (
    cal_date            DATE PRIMARY KEY,
    jalali_date         VARCHAR(10) NOT NULL,
    jalali_year         SMALLINT NOT NULL,
    jalali_month        SMALLINT NOT NULL,
    jalali_day          SMALLINT NOT NULL,
    day_of_week         SMALLINT NOT NULL,
    is_weekend          BOOLEAN DEFAULT FALSE,
    is_public_holiday   BOOLEAN DEFAULT FALSE,
    local_event_tag     VARCHAR(64),
    days_to_ramadan     SMALLINT,
    days_to_nowruz      SMALLINT,
    cpi_index           NUMERIC(10, 4),
    fx_free_rate        NUMERIC(14, 2),
    fx_nima_rate        NUMERIC(14, 2),
    price_hike_flag     BOOLEAN DEFAULT FALSE,
    announced_hike_pct  NUMERIC(6, 4) DEFAULT 0.0
);

-- ----------------------------------------------------------------------------
-- 2. FACT TABLES (SALES, INVENTORY, CAMPAIGNS)
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fact_sales_daily (
    sale_date           DATE NOT NULL REFERENCES dim_calendar_macro(cal_date),
    node_id             VARCHAR(64) NOT NULL REFERENCES dim_distribution_nodes(node_id),
    sku_id              VARCHAR(64) NOT NULL REFERENCES dim_products(sku_id),
    qty_sold            NUMERIC(14, 3) NOT NULL DEFAULT 0,
    qty_returned        NUMERIC(14, 3) NOT NULL DEFAULT 0,
    unit_price          NUMERIC(18, 2) NOT NULL,
    regular_price       NUMERIC(18, 2),
    gross_revenue       NUMERIC(20, 2) NOT NULL,
    discount_amount     NUMERIC(20, 2) NOT NULL DEFAULT 0,
    net_revenue         NUMERIC(20, 2) NOT NULL,
    promo_flag          BOOLEAN NOT NULL DEFAULT FALSE,
    order_count         INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (sale_date, node_id, sku_id)
);

CREATE INDEX IF NOT EXISTS idx_sales_sku_date ON fact_sales_daily(sku_id, sale_date DESC);
CREATE INDEX IF NOT EXISTS idx_sales_node_date ON fact_sales_daily(node_id, sale_date DESC);

CREATE TABLE IF NOT EXISTS fact_inventory_daily (
    inv_date            DATE NOT NULL REFERENCES dim_calendar_macro(cal_date),
    warehouse_or_node   VARCHAR(64) NOT NULL,
    sku_id              VARCHAR(64) NOT NULL REFERENCES dim_products(sku_id),
    stock_on_hand       NUMERIC(14, 3) NOT NULL DEFAULT 0,
    is_stockout         BOOLEAN NOT NULL DEFAULT FALSE,
    inferred_stockout   BOOLEAN NOT NULL DEFAULT FALSE,
    stockout_hour       SMALLINT,
    lead_time_days      SMALLINT,
    PRIMARY KEY (inv_date, warehouse_or_node, sku_id)
);

CREATE INDEX IF NOT EXISTS idx_inv_sku_stockout ON fact_inventory_daily(sku_id, is_stockout, inv_date DESC);

CREATE TABLE IF NOT EXISTS fact_campaigns (
    campaign_id         VARCHAR(64) PRIMARY KEY,
    campaign_name       VARCHAR(255) NOT NULL,
    channel             VARCHAR(64) NOT NULL,
    influencer_handle   VARCHAR(128),
    promo_type          VARCHAR(64),
    start_date          DATE NOT NULL,
    end_date            DATE NOT NULL,
    target_scope_json   JSONB NOT NULL,
    spend_amount        NUMERIC(20, 2) NOT NULL DEFAULT 0,
    media_exposure_grp  NUMERIC(14, 3),
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 3. MODEL OUTPUT TABLES (M1 - M8)
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ml_node_segments (
    run_id              UUID NOT NULL,
    period_month        VARCHAR(7) NOT NULL,
    node_id             VARCHAR(64) NOT NULL REFERENCES dim_distribution_nodes(node_id),
    cluster_id          SMALLINT NOT NULL,
    cluster_label       VARCHAR(100) NOT NULL,
    prev_cluster_id     SMALLINT,
    membership_prob     NUMERIC(5, 4),
    umap_x              DOUBLE PRECISION,
    umap_y              DOUBLE PRECISION,
    hoarding_index      NUMERIC(6, 4),
    promo_dependency    NUMERIC(6, 4),
    loyalty_score       NUMERIC(6, 2),
    real_margin_contrib NUMERIC(20, 2),
    computed_at         TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (period_month, node_id)
);

CREATE TABLE IF NOT EXISTS ml_demand_decomposition (
    cal_date                DATE NOT NULL,
    node_id                 VARCHAR(64) NOT NULL,
    sku_id                  VARCHAR(64) NOT NULL,
    observed_qty            NUMERIC(14, 3) NOT NULL,
    reconstructed_demand    NUMERIC(14, 3) NOT NULL,
    imputation_variance     NUMERIC(14, 4) DEFAULT 0,
    lost_sales_qty          NUMERIC(14, 3) NOT NULL,
    lost_sales_value        NUMERIC(20, 2) NOT NULL,
    organic_demand          NUMERIC(14, 3) NOT NULL,
    forward_buy_qty         NUMERIC(14, 3) NOT NULL,
    post_hike_dip_qty       NUMERIC(14, 3) NOT NULL,
    forward_buy_index       NUMERIC(5, 2),
    model_version           VARCHAR(32) NOT NULL,
    PRIMARY KEY (cal_date, node_id, sku_id)
);

CREATE TABLE IF NOT EXISTS ml_silent_churn_scores (
    score_date          DATE NOT NULL,
    node_id             VARCHAR(64) NOT NULL REFERENCES dim_distribution_nodes(node_id),
    p_alive             NUMERIC(6, 4) NOT NULL,
    expected_clv        NUMERIC(20, 2),
    churn_risk_score    NUMERIC(5, 2) NOT NULL CHECK (churn_risk_score BETWEEN 0 AND 100),
    risk_tier           VARCHAR(16) NOT NULL,
    basket_depth_delta  NUMERIC(6, 4),
    dropped_skus_json   JSONB NOT NULL,
    shap_reasons_json   JSONB NOT NULL,
    action_status       VARCHAR(32) DEFAULT 'OPEN',
    PRIMARY KEY (score_date, node_id)
);

CREATE TABLE IF NOT EXISTS ml_probabilistic_forecasts (
    forecast_run_id       UUID NOT NULL,
    target_date           DATE NOT NULL,
    region_or_cluster     VARCHAR(64) NOT NULL,
    sku_id                VARCHAR(64) NOT NULL REFERENCES dim_products(sku_id),
    p10_demand            NUMERIC(14, 3) NOT NULL,
    p50_demand            NUMERIC(14, 3) NOT NULL,
    p90_demand            NUMERIC(14, 3) NOT NULL,
    own_price_elasticity  NUMERIC(8, 4) NOT NULL CHECK (own_price_elasticity <= 0),
    promo_lift_factor     NUMERIC(8, 4) NOT NULL,
    cqr_calibrated        BOOLEAN DEFAULT TRUE,
    fallback_level        VARCHAR(32) DEFAULT 'SKU_CLUSTER',
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (forecast_run_id, target_date, region_or_cluster, sku_id)
);

CREATE TABLE IF NOT EXISTS ml_campaign_impact (
    campaign_id              VARCHAR(64) PRIMARY KEY REFERENCES fact_campaigns(campaign_id),
    organic_baseline_rev     NUMERIC(20, 2) NOT NULL,
    incremental_sales_rev    NUMERIC(20, 2) NOT NULL,
    incremental_gross_profit NUMERIC(20, 2) NOT NULL,
    incremental_roas         NUMERIC(10, 4) NOT NULL,
    ci_95_lower_profit       NUMERIC(20, 2),
    persuadables_share_pct   NUMERIC(6, 2),
    adstock_decay_alpha      NUMERIC(6, 4),
    saturation_half_point    NUMERIC(20, 2),
    compounding_margin_30d   NUMERIC(20, 2),
    compounding_margin_90d   NUMERIC(20, 2),
    compounding_margin_180d  NUMERIC(20, 2),
    pantry_loading_penalty   NUMERIC(20, 2),
    verdict_tag              VARCHAR(32) NOT NULL,
    computed_at              TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ml_cross_elasticity (
    sku_affected        VARCHAR(64) NOT NULL REFERENCES dim_products(sku_id),
    sku_driver          VARCHAR(64) NOT NULL REFERENCES dim_products(sku_id),
    cross_elasticity    NUMERIC(8, 4) NOT NULL,
    confidence_score    NUMERIC(5, 4),
    updated_at          TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (sku_affected, sku_driver)
);

CREATE TABLE IF NOT EXISTS opt_scenarios (
    scenario_id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    scenario_name        VARCHAR(255) NOT NULL,
    created_by_user      VARCHAR(128) NOT NULL,
    status               VARCHAR(32) NOT NULL,
    solve_time_ms        INTEGER,
    mip_gap              NUMERIC(8, 5),
    constraints_json     JSONB NOT NULL,
    summary_diff_json    JSONB,
    recommendations_json JSONB,
    infeasibility_report JSONB,
    model_version        VARCHAR(32) NOT NULL,
    created_at           TIMESTAMPTZ DEFAULT NOW(),
    approved_at          TIMESTAMPTZ
);

-- ----------------------------------------------------------------------------
-- 4. ANALYTICS STUDIO, TOPOLOGY SNAPSHOTS, MODEL REGISTRY & WHISPER AGENT
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS analytics_saved_views (
    view_id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    created_by          VARCHAR(128) NOT NULL,
    view_scope          VARCHAR(32) NOT NULL,
    title_fa            VARCHAR(255) NOT NULL,
    filters_json        JSONB NOT NULL,
    plotly_figure_json  JSONB NOT NULL,
    ai_summary_fa       TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS topology_graph_snapshots (
    snapshot_id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    graph_mode          VARCHAR(32) NOT NULL,
    period_month        VARCHAR(7) NOT NULL,
    payload_json        JSONB NOT NULL,
    computed_at         TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ml_model_registry (
    model_key           VARCHAR(64) NOT NULL,
    model_version       VARCHAR(32) NOT NULL,
    dataset_source      VARCHAR(128) NOT NULL,
    device_used         VARCHAR(32) NOT NULL,
    metrics_json        JSONB NOT NULL,
    leakage_tests_pass  BOOLEAN NOT NULL DEFAULT FALSE,
    trained_at          TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (model_key, model_version)
);

CREATE TABLE IF NOT EXISTS whisper_sessions (
    session_id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             VARCHAR(128) NOT NULL,
    channel             VARCHAR(32) NOT NULL DEFAULT 'WEB',
    query_text          TEXT NOT NULL,
    agent_trace_json    JSONB NOT NULL,
    response_text_fa    TEXT NOT NULL,
    plotly_figure_json  JSONB,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS alert_actions (
    alert_id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    module_key          VARCHAR(16) NOT NULL,
    severity            VARCHAR(16) NOT NULL,
    title_fa            VARCHAR(255) NOT NULL,
    deep_link           VARCHAR(255) NOT NULL,
    status              VARCHAR(32) NOT NULL DEFAULT 'OPEN',
    decision_reason     TEXT,
    acted_by            VARCHAR(128),
    acted_at            TIMESTAMPTZ,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS system_audit_logs (
    log_id              BIGSERIAL PRIMARY KEY,
    event_time          TIMESTAMPTZ DEFAULT NOW(),
    user_id             VARCHAR(128) NOT NULL,
    user_role           VARCHAR(64) NOT NULL,
    action_type         VARCHAR(64) NOT NULL,
    entity_id           VARCHAR(128),
    payload_hash        VARCHAR(64),
    metadata_json       JSONB
);

ALTER TABLE opt_scenarios ENABLE ROW LEVEL SECURITY;
ALTER TABLE analytics_saved_views ENABLE ROW LEVEL SECURITY;
ALTER TABLE whisper_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE alert_actions ENABLE ROW LEVEL SECURITY;
