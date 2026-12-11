-- ============================================================================
-- SANJEH v4/v6.3 Enterprise Moat Migration (P05)
-- Tables: decision_context_logs, ab_experiments, external_trend_feeds, mlops_retrain_jobs
-- Security & Performance Standards:
--   * Strict multi-tenant org_id isolation via JWT app_metadata claims only
--   * Explicit TO authenticated role scoping on all tenant policies
--   * InitPlan optimization via (select auth.uid()) & (select sanjeh_auth.*)
--   * ENABLE + FORCE ROW LEVEL SECURITY on all 4 tables
--   * Indexed RLS filter columns + Foreign Key partial index + GIN on why_tags
--   * SECURITY INVOKER views & helper functions with locked search_path = ''
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE SCHEMA IF NOT EXISTS sanjeh_auth;

REVOKE ALL ON SCHEMA sanjeh_auth FROM PUBLIC, anon;
GRANT USAGE ON SCHEMA sanjeh_auth TO authenticated, service_role;

CREATE OR REPLACE FUNCTION sanjeh_auth.current_org_id()
RETURNS UUID
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = ''
AS $$
  SELECT NULLIF((auth.jwt() -> 'app_metadata' ->> 'org_id'), '')::uuid;
$$;

CREATE OR REPLACE FUNCTION sanjeh_auth.current_sanjeh_role()
RETURNS TEXT
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = ''
AS $$
  SELECT COALESCE(NULLIF(auth.jwt() -> 'app_metadata' ->> 'sanjeh_role', ''), 'viewer');
$$;

CREATE OR REPLACE FUNCTION sanjeh_auth.set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = ''
AS $$
BEGIN
  NEW.updated_at := NOW();
  RETURN NEW;
END;
$$;

-- ----------------------------------------------------------------------------
-- 1. DECISION CONTEXT LOGS (Organizational Memory & 30/60-Day Closed Loop)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.decision_context_logs (
    decision_id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    actor_user_id           UUID NOT NULL,
    actor_role              TEXT NOT NULL CHECK (actor_role IN ('cfo', 'sales_manager', 'category_manager', 'visitor', 'admin')),
    source_module           TEXT NOT NULL CHECK (source_module IN ('M4', 'M5', 'M8', 'TOPOLOGY_M4', 'MOBILE_PWA')),
    entity_type             TEXT NOT NULL CHECK (entity_type IN ('SKU', 'BUNDLE', 'NODE', 'CLUSTER', 'REGION')),
    entity_id               VARCHAR(128) NOT NULL,
    scenario_id             UUID REFERENCES public.opt_scenarios(scenario_id) ON DELETE SET NULL,
    model_recommended_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
    human_decision_json     JSONB NOT NULL DEFAULT '{}'::jsonb,
    decision_action         TEXT NOT NULL CHECK (decision_action IN ('APPROVED', 'MODIFIED', 'REJECTED')),
    why_tags                TEXT[] NOT NULL DEFAULT '{}',
    rationale_fa            TEXT NOT NULL CHECK (char_length(trim(rationale_fa)) >= 3),
    expected_margin_delta   NUMERIC(20, 2) NOT NULL DEFAULT 0,
    actual_margin_30d       NUMERIC(20, 2),
    actual_margin_60d       NUMERIC(20, 2),
    outcome_status          TEXT NOT NULL DEFAULT 'PENDING_30D' CHECK (outcome_status IN ('PENDING_30D', 'EVALUATED_30D', 'EVALUATED_60D', 'CANCELLED')),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    evaluated_at            TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_dcl_org_created ON public.decision_context_logs (org_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_dcl_actor ON public.decision_context_logs (actor_user_id);
CREATE INDEX IF NOT EXISTS idx_dcl_entity ON public.decision_context_logs (org_id, entity_type, entity_id);
CREATE INDEX IF NOT EXISTS idx_dcl_scenario ON public.decision_context_logs (scenario_id) WHERE scenario_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_dcl_why_tags_gin ON public.decision_context_logs USING GIN (why_tags);

ALTER TABLE public.decision_context_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.decision_context_logs FORCE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.decision_context_logs FROM PUBLIC, anon;
GRANT SELECT, INSERT, UPDATE ON TABLE public.decision_context_logs TO authenticated;
GRANT ALL ON TABLE public.decision_context_logs TO service_role;

DROP POLICY IF EXISTS dcl_select_org ON public.decision_context_logs;
CREATE POLICY dcl_select_org ON public.decision_context_logs
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

DROP POLICY IF EXISTS dcl_insert_actor ON public.decision_context_logs;
CREATE POLICY dcl_insert_actor ON public.decision_context_logs
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND actor_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'category_manager', 'visitor')
    );

DROP POLICY IF EXISTS dcl_update_org_managers ON public.decision_context_logs;
CREATE POLICY dcl_update_org_managers ON public.decision_context_logs
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            actor_user_id = (select auth.uid())
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            actor_user_id = (select auth.uid())
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    );

-- ----------------------------------------------------------------------------
-- 2. CONTROLLED REGIONAL A/B EXPERIMENTS (60-Day Cash Margin Proof)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.ab_experiments (
    experiment_id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    created_by_user_id      UUID NOT NULL,
    title_fa                VARCHAR(255) NOT NULL,
    hypothesis_fa           TEXT NOT NULL,
    target_module           TEXT NOT NULL CHECK (target_module IN ('M6', 'M8', 'M8_BUNDLE')),
    treatment_regions       TEXT[] NOT NULL CHECK (cardinality(treatment_regions) >= 1),
    control_regions         TEXT[] NOT NULL CHECK (cardinality(control_regions) >= 1),
    propensity_match_score  NUMERIC(6, 4) NOT NULL CHECK (propensity_match_score BETWEEN 0 AND 1),
    pre_trend_parallel_ok   BOOLEAN NOT NULL DEFAULT FALSE,
    start_date              DATE NOT NULL,
    end_date                DATE NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT', 'RUNNING', 'COMPLETED', 'HALTED', 'PROMOTED')),
    cash_margin_lift_pct    NUMERIC(8, 4),
    p_value                 NUMERIC(10, 6),
    ci_95_lower             NUMERIC(8, 4),
    ci_95_upper             NUMERIC(8, 4),
    metrics_snapshot_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_ab_dates CHECK (end_date > start_date),
    CONSTRAINT chk_ab_disjoint_regions CHECK (NOT (treatment_regions && control_regions))
);

CREATE INDEX IF NOT EXISTS idx_ab_org_status ON public.ab_experiments (org_id, status, start_date DESC);
CREATE INDEX IF NOT EXISTS idx_ab_creator ON public.ab_experiments (created_by_user_id);

DROP TRIGGER IF EXISTS trg_ab_experiments_updated_at ON public.ab_experiments;
CREATE TRIGGER trg_ab_experiments_updated_at
    BEFORE UPDATE ON public.ab_experiments
    FOR EACH ROW
    EXECUTE FUNCTION sanjeh_auth.set_updated_at();

ALTER TABLE public.ab_experiments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ab_experiments FORCE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.ab_experiments FROM PUBLIC, anon;
GRANT SELECT, INSERT, UPDATE ON TABLE public.ab_experiments TO authenticated;
GRANT ALL ON TABLE public.ab_experiments TO service_role;

DROP POLICY IF EXISTS ab_select_org ON public.ab_experiments;
CREATE POLICY ab_select_org ON public.ab_experiments
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

DROP POLICY IF EXISTS ab_insert_org_lead ON public.ab_experiments;
CREATE POLICY ab_insert_org_lead ON public.ab_experiments
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND created_by_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'analyst')
    );

DROP POLICY IF EXISTS ab_update_org_lead ON public.ab_experiments;
CREATE POLICY ab_update_org_lead ON public.ab_experiments
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager')
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager')
    );

-- ----------------------------------------------------------------------------
-- 3. EXTERNAL ONE-WAY TREND FEEDS (Zero ERP Egress, Read-Only for Tenants)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.external_trend_feeds (
    feed_id                 UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID,
    signal_source           TEXT NOT NULL CHECK (signal_source IN ('SOCIAL_VIRAL', 'FX_IME_COMMODITY', 'SEARCH_VELOCITY', 'COMPETITOR_INDEX')),
    category_tag            VARCHAR(100) NOT NULL,
    signal_title_fa         VARCHAR(255) NOT NULL,
    signal_strength         NUMERIC(6, 3) NOT NULL CHECK (signal_strength >= 0),
    estimated_lifespan_wks  SMALLINT NOT NULL CHECK (estimated_lifespan_wks BETWEEN 1 AND 104),
    fad_classification      TEXT NOT NULL CHECK (fad_classification IN ('SHORT_FAD_6_8W', 'SUSTAINED_TREND', 'MACRO_SHOCK')),
    signature_hmac          VARCHAR(128) NOT NULL,
    is_enabled_for_models   BOOLEAN NOT NULL DEFAULT TRUE,
    observed_at             TIMESTAMPTZ NOT NULL,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    payload_json            JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_etf_org_source ON public.external_trend_feeds (org_id, signal_source, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_etf_category ON public.external_trend_feeds (category_tag, fad_classification);

ALTER TABLE public.external_trend_feeds ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.external_trend_feeds FORCE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.external_trend_feeds FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.external_trend_feeds TO authenticated;
GRANT UPDATE (is_enabled_for_models) ON TABLE public.external_trend_feeds TO authenticated;
GRANT ALL ON TABLE public.external_trend_feeds TO service_role;

DROP POLICY IF EXISTS etf_select_tenant_or_global ON public.external_trend_feeds;
CREATE POLICY etf_select_tenant_or_global ON public.external_trend_feeds
    FOR SELECT TO authenticated
    USING (org_id IS NULL OR org_id = (select sanjeh_auth.current_org_id()));

DROP POLICY IF EXISTS etf_update_toggle_org ON public.external_trend_feeds;
CREATE POLICY etf_update_toggle_org ON public.external_trend_feeds
    FOR UPDATE TO authenticated
    USING (
        org_id IS NOT NULL
        AND org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'category_manager', 'analyst')
    )
    WITH CHECK (
        org_id IS NOT NULL
        AND org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'category_manager', 'analyst')
    );

-- ----------------------------------------------------------------------------
-- 4. MLOPS RETRAIN & ROLLBACK JOBS (27 Leakage Tests Gate)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.mlops_retrain_jobs (
    job_id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    org_id                  UUID NOT NULL,
    triggered_by_user_id    UUID NOT NULL,
    dataset_name            VARCHAR(255) NOT NULL,
    dataset_row_count       BIGINT NOT NULL CHECK (dataset_row_count >= 0),
    history_depth_months    SMALLINT NOT NULL CHECK (history_depth_months >= 0),
    prev_manifest_version   VARCHAR(32) NOT NULL,
    new_manifest_version    VARCHAR(32),
    status                  TEXT NOT NULL DEFAULT 'QUEUED' CHECK (status IN ('QUEUED', 'PANDERA_GATE', 'TRAINING', 'LEAKAGE_AUDIT', 'PROMOTED', 'ROLLED_BACK', 'FAILED')),
    pandera_score           NUMERIC(5, 2),
    leakage_tests_passed    SMALLINT NOT NULL DEFAULT 0,
    leakage_tests_total     SMALLINT NOT NULL DEFAULT 27,
    metrics_diff_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    rollback_reason_fa      TEXT,
    started_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at             TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_mrj_org_started ON public.mlops_retrain_jobs (org_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_mrj_status ON public.mlops_retrain_jobs (org_id, status);
CREATE INDEX IF NOT EXISTS idx_mrj_triggered_by ON public.mlops_retrain_jobs (triggered_by_user_id);

ALTER TABLE public.mlops_retrain_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mlops_retrain_jobs FORCE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.mlops_retrain_jobs FROM PUBLIC, anon;
GRANT SELECT, INSERT ON TABLE public.mlops_retrain_jobs TO authenticated;
GRANT UPDATE (status, rollback_reason_fa, finished_at) ON TABLE public.mlops_retrain_jobs TO authenticated;
GRANT ALL ON TABLE public.mlops_retrain_jobs TO service_role;

DROP POLICY IF EXISTS mrj_select_org ON public.mlops_retrain_jobs;
CREATE POLICY mrj_select_org ON public.mlops_retrain_jobs
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));

DROP POLICY IF EXISTS mrj_insert_engineer ON public.mlops_retrain_jobs;
CREATE POLICY mrj_insert_engineer ON public.mlops_retrain_jobs
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND triggered_by_user_id = (select auth.uid())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'data_engineer')
    );

DROP POLICY IF EXISTS mrj_update_admin_rollback ON public.mlops_retrain_jobs;
CREATE POLICY mrj_update_admin_rollback ON public.mlops_retrain_jobs
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) = 'admin'
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) = 'admin'
        AND status IN ('ROLLED_BACK')
    );

-- ----------------------------------------------------------------------------
-- 5. SECURITY INVOKER ANALYTICAL VIEW (Closed-Loop Decision ROI)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW public.v_decision_roi_summary
WITH (security_invoker = true) AS
SELECT
    org_id,
    source_module,
    decision_action,
    COUNT(*) AS total_decisions,
    COALESCE(SUM(expected_margin_delta), 0) AS expected_margin_sum,
    COALESCE(SUM(actual_margin_30d), 0) AS realized_30d_margin_sum,
    COALESCE(SUM(actual_margin_60d), 0) AS realized_60d_margin_sum
FROM public.decision_context_logs
GROUP BY org_id, source_module, decision_action;

REVOKE ALL ON TABLE public.v_decision_roi_summary FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.v_decision_roi_summary TO authenticated, service_role;
