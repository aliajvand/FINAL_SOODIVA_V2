-- ============================================================================
-- SANJEH v4/v6.4 Enterprise Security & Multi-Tenant RLS Hardening Migration (P11)
-- Covers ALL 23 tables across 001 + 002 migrations:
--   * Locks function execution on sanjeh_auth.* (REVOKE PUBLIC/anon, GRANT authenticated/service_role)
--   * Adds tenant org_id + B-tree indexes to all 18 v3.2 tenant tables
--   * Enforces ENABLE + FORCE ROW LEVEL SECURITY across all 23 tables
--   * Zero user_metadata, zero auth.role(), zero USING (true), zero SECURITY DEFINER
--   * Strict InitPlan optimization via (select auth.uid()) & (select sanjeh_auth.current_org_id())
-- ============================================================================

-- Ensure sanjeh_auth helper functions remain locked from PUBLIC & anon
REVOKE ALL ON FUNCTION sanjeh_auth.current_org_id() FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION sanjeh_auth.current_org_id() TO authenticated, service_role;

REVOKE ALL ON FUNCTION sanjeh_auth.current_sanjeh_role() FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION sanjeh_auth.current_sanjeh_role() TO authenticated, service_role;

REVOKE ALL ON FUNCTION sanjeh_auth.set_updated_at() FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION sanjeh_auth.set_updated_at() TO authenticated, service_role;

-- ----------------------------------------------------------------------------
-- 1. ADD MULTI-TENANT org_id COLUMNS + INDEXES TO ALL 18 TENANT TABLES FROM 001
-- ----------------------------------------------------------------------------
ALTER TABLE public.dim_distribution_nodes ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.dim_products ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.fact_sales_daily ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.fact_inventory_daily ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.fact_campaigns ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_node_segments ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_demand_decomposition ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_silent_churn_scores ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_probabilistic_forecasts ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_campaign_impact ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_cross_elasticity ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.opt_scenarios ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.analytics_saved_views ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.topology_graph_snapshots ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.ml_model_registry ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.whisper_sessions ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.alert_actions ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;
ALTER TABLE public.system_audit_logs ADD COLUMN IF NOT EXISTS org_id UUID NOT NULL DEFAULT '00000000-0000-4000-8000-000000000001'::uuid;

CREATE INDEX IF NOT EXISTS idx_dim_nodes_org_id ON public.dim_distribution_nodes (org_id);
CREATE INDEX IF NOT EXISTS idx_dim_products_org_id ON public.dim_products (org_id);
CREATE INDEX IF NOT EXISTS idx_fact_sales_org_id ON public.fact_sales_daily (org_id);
CREATE INDEX IF NOT EXISTS idx_fact_inv_org_id ON public.fact_inventory_daily (org_id);
CREATE INDEX IF NOT EXISTS idx_fact_campaigns_org_id ON public.fact_campaigns (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_segments_org_id ON public.ml_node_segments (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_decomp_org_id ON public.ml_demand_decomposition (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_churn_org_id ON public.ml_silent_churn_scores (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_fc_org_id ON public.ml_probabilistic_forecasts (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_camp_org_id ON public.ml_campaign_impact (org_id);
CREATE INDEX IF NOT EXISTS idx_ml_ce_org_id ON public.ml_cross_elasticity (org_id);
CREATE INDEX IF NOT EXISTS idx_opt_scen_org_id ON public.opt_scenarios (org_id);
CREATE INDEX IF NOT EXISTS idx_saved_views_org_id ON public.analytics_saved_views (org_id);
CREATE INDEX IF NOT EXISTS idx_topo_snap_org_id ON public.topology_graph_snapshots (org_id);
CREATE INDEX IF NOT EXISTS idx_model_reg_org_id ON public.ml_model_registry (org_id);
CREATE INDEX IF NOT EXISTS idx_whisper_org_id ON public.whisper_sessions (org_id, user_id);
CREATE INDEX IF NOT EXISTS idx_alert_act_org_id ON public.alert_actions (org_id, status);
CREATE INDEX IF NOT EXISTS idx_sys_audit_org_id ON public.system_audit_logs (org_id, event_time DESC);

-- ----------------------------------------------------------------------------
-- 2. ENABLE + FORCE ROW LEVEL SECURITY ACROSS ALL 23 TABLES (001 + 002)
-- ----------------------------------------------------------------------------
ALTER TABLE public.dim_distribution_nodes ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.dim_distribution_nodes FORCE ROW LEVEL SECURITY;

ALTER TABLE public.dim_products ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.dim_products FORCE ROW LEVEL SECURITY;

ALTER TABLE public.dim_calendar_macro ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.dim_calendar_macro FORCE ROW LEVEL SECURITY;

ALTER TABLE public.fact_sales_daily ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.fact_sales_daily FORCE ROW LEVEL SECURITY;

ALTER TABLE public.fact_inventory_daily ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.fact_inventory_daily FORCE ROW LEVEL SECURITY;

ALTER TABLE public.fact_campaigns ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.fact_campaigns FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_node_segments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_node_segments FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_demand_decomposition ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_demand_decomposition FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_silent_churn_scores ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_silent_churn_scores FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_probabilistic_forecasts ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_probabilistic_forecasts FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_campaign_impact ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_campaign_impact FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_cross_elasticity ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_cross_elasticity FORCE ROW LEVEL SECURITY;

ALTER TABLE public.opt_scenarios ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.opt_scenarios FORCE ROW LEVEL SECURITY;

ALTER TABLE public.analytics_saved_views ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analytics_saved_views FORCE ROW LEVEL SECURITY;

ALTER TABLE public.topology_graph_snapshots ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.topology_graph_snapshots FORCE ROW LEVEL SECURITY;

ALTER TABLE public.ml_model_registry ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ml_model_registry FORCE ROW LEVEL SECURITY;

ALTER TABLE public.whisper_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.whisper_sessions FORCE ROW LEVEL SECURITY;

ALTER TABLE public.alert_actions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.alert_actions FORCE ROW LEVEL SECURITY;

ALTER TABLE public.system_audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.system_audit_logs FORCE ROW LEVEL SECURITY;

-- Re-assert FORCE RLS on the 4 v4 moat tables from 002
ALTER TABLE public.decision_context_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.decision_context_logs FORCE ROW LEVEL SECURITY;
ALTER TABLE public.ab_experiments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ab_experiments FORCE ROW LEVEL SECURITY;
ALTER TABLE public.external_trend_feeds ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.external_trend_feeds FORCE ROW LEVEL SECURITY;
ALTER TABLE public.mlops_retrain_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mlops_retrain_jobs FORCE ROW LEVEL SECURITY;

-- ----------------------------------------------------------------------------
-- 3. LEAST-PRIVILEGE GRANTS & STRICT TENANT POLICIES (001 TABLES)
-- ----------------------------------------------------------------------------
-- 3A. Read-only tenant analytical & ERP tables (mutations strictly via service_role)
REVOKE ALL ON TABLE public.dim_distribution_nodes FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.dim_distribution_nodes TO authenticated;
GRANT ALL ON TABLE public.dim_distribution_nodes TO service_role;
DROP POLICY IF EXISTS dim_nodes_select_org ON public.dim_distribution_nodes;
CREATE POLICY dim_nodes_select_org ON public.dim_distribution_nodes
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.dim_products FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.dim_products TO authenticated;
GRANT ALL ON TABLE public.dim_products TO service_role;
DROP POLICY IF EXISTS dim_products_select_org ON public.dim_products;
CREATE POLICY dim_products_select_org ON public.dim_products
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.fact_sales_daily FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.fact_sales_daily TO authenticated;
GRANT ALL ON TABLE public.fact_sales_daily TO service_role;
DROP POLICY IF EXISTS fact_sales_select_org ON public.fact_sales_daily;
CREATE POLICY fact_sales_select_org ON public.fact_sales_daily
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.fact_inventory_daily FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.fact_inventory_daily TO authenticated;
GRANT ALL ON TABLE public.fact_inventory_daily TO service_role;
DROP POLICY IF EXISTS fact_inventory_select_org ON public.fact_inventory_daily;
CREATE POLICY fact_inventory_select_org ON public.fact_inventory_daily
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.fact_campaigns FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.fact_campaigns TO authenticated;
GRANT ALL ON TABLE public.fact_campaigns TO service_role;
DROP POLICY IF EXISTS fact_campaigns_select_org ON public.fact_campaigns;
CREATE POLICY fact_campaigns_select_org ON public.fact_campaigns
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_node_segments FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_node_segments TO authenticated;
GRANT ALL ON TABLE public.ml_node_segments TO service_role;
DROP POLICY IF EXISTS ml_segments_select_org ON public.ml_node_segments;
CREATE POLICY ml_segments_select_org ON public.ml_node_segments
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_demand_decomposition FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_demand_decomposition TO authenticated;
GRANT ALL ON TABLE public.ml_demand_decomposition TO service_role;
DROP POLICY IF EXISTS ml_decomp_select_org ON public.ml_demand_decomposition;
CREATE POLICY ml_decomp_select_org ON public.ml_demand_decomposition
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_silent_churn_scores FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_silent_churn_scores TO authenticated;
GRANT ALL ON TABLE public.ml_silent_churn_scores TO service_role;
DROP POLICY IF EXISTS ml_churn_select_org ON public.ml_silent_churn_scores;
CREATE POLICY ml_churn_select_org ON public.ml_silent_churn_scores
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_probabilistic_forecasts FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_probabilistic_forecasts TO authenticated;
GRANT ALL ON TABLE public.ml_probabilistic_forecasts TO service_role;
DROP POLICY IF EXISTS ml_forecasts_select_org ON public.ml_probabilistic_forecasts;
CREATE POLICY ml_forecasts_select_org ON public.ml_probabilistic_forecasts
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_campaign_impact FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_campaign_impact TO authenticated;
GRANT ALL ON TABLE public.ml_campaign_impact TO service_role;
DROP POLICY IF EXISTS ml_camp_impact_select_org ON public.ml_campaign_impact;
CREATE POLICY ml_camp_impact_select_org ON public.ml_campaign_impact
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_cross_elasticity FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_cross_elasticity TO authenticated;
GRANT ALL ON TABLE public.ml_cross_elasticity TO service_role;
DROP POLICY IF EXISTS ml_cross_elast_select_org ON public.ml_cross_elasticity;
CREATE POLICY ml_cross_elast_select_org ON public.ml_cross_elasticity
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.topology_graph_snapshots FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.topology_graph_snapshots TO authenticated;
GRANT ALL ON TABLE public.topology_graph_snapshots TO service_role;
DROP POLICY IF EXISTS topo_snap_select_org ON public.topology_graph_snapshots;
CREATE POLICY topo_snap_select_org ON public.topology_graph_snapshots
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

REVOKE ALL ON TABLE public.ml_model_registry FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.ml_model_registry TO authenticated;
GRANT ALL ON TABLE public.ml_model_registry TO service_role;
DROP POLICY IF EXISTS ml_registry_select_org ON public.ml_model_registry;
CREATE POLICY ml_registry_select_org ON public.ml_model_registry
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()) AND (select auth.uid()) IS NOT NULL);

-- 3B. Shared reference calendar table (authenticated read-only)
REVOKE ALL ON TABLE public.dim_calendar_macro FROM PUBLIC, anon;
GRANT SELECT ON TABLE public.dim_calendar_macro TO authenticated;
GRANT ALL ON TABLE public.dim_calendar_macro TO service_role;
DROP POLICY IF EXISTS dim_calendar_select_auth ON public.dim_calendar_macro;
CREATE POLICY dim_calendar_select_auth ON public.dim_calendar_macro
    FOR SELECT TO authenticated
    USING ((select auth.uid()) IS NOT NULL);

-- 3C. Interactive tenant tables
REVOKE ALL ON TABLE public.opt_scenarios FROM PUBLIC, anon;
GRANT SELECT, INSERT, UPDATE ON TABLE public.opt_scenarios TO authenticated;
GRANT ALL ON TABLE public.opt_scenarios TO service_role;
DROP POLICY IF EXISTS opt_scenarios_select_org ON public.opt_scenarios;
CREATE POLICY opt_scenarios_select_org ON public.opt_scenarios
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));
DROP POLICY IF EXISTS opt_scenarios_insert_org ON public.opt_scenarios;
CREATE POLICY opt_scenarios_insert_org ON public.opt_scenarios
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND created_by_user = (select auth.uid())::text
    );
DROP POLICY IF EXISTS opt_scenarios_update_org ON public.opt_scenarios;
CREATE POLICY opt_scenarios_update_org ON public.opt_scenarios
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            created_by_user = (select auth.uid())::text
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (
            created_by_user = (select auth.uid())::text
            OR (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
        )
    );

REVOKE ALL ON TABLE public.analytics_saved_views FROM PUBLIC, anon;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.analytics_saved_views TO authenticated;
GRANT ALL ON TABLE public.analytics_saved_views TO service_role;
DROP POLICY IF EXISTS saved_views_select_org ON public.analytics_saved_views;
CREATE POLICY saved_views_select_org ON public.analytics_saved_views
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));
DROP POLICY IF EXISTS saved_views_insert_owner ON public.analytics_saved_views;
CREATE POLICY saved_views_insert_owner ON public.analytics_saved_views
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND created_by = (select auth.uid())::text
    );
DROP POLICY IF EXISTS saved_views_update_owner ON public.analytics_saved_views;
CREATE POLICY saved_views_update_owner ON public.analytics_saved_views
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (created_by = (select auth.uid())::text OR (select sanjeh_auth.current_sanjeh_role()) = 'admin')
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (created_by = (select auth.uid())::text OR (select sanjeh_auth.current_sanjeh_role()) = 'admin')
    );
DROP POLICY IF EXISTS saved_views_delete_owner ON public.analytics_saved_views;
CREATE POLICY saved_views_delete_owner ON public.analytics_saved_views
    FOR DELETE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (created_by = (select auth.uid())::text OR (select sanjeh_auth.current_sanjeh_role()) = 'admin')
    );

REVOKE ALL ON TABLE public.whisper_sessions FROM PUBLIC, anon;
GRANT SELECT, INSERT ON TABLE public.whisper_sessions TO authenticated;
GRANT ALL ON TABLE public.whisper_sessions TO service_role;
DROP POLICY IF EXISTS whisper_select_own ON public.whisper_sessions;
CREATE POLICY whisper_select_own ON public.whisper_sessions
    FOR SELECT TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND user_id = (select auth.uid())::text
    );
DROP POLICY IF EXISTS whisper_insert_own ON public.whisper_sessions;
CREATE POLICY whisper_insert_own ON public.whisper_sessions
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND user_id = (select auth.uid())::text
    );

REVOKE ALL ON TABLE public.alert_actions FROM PUBLIC, anon;
GRANT SELECT, INSERT, UPDATE ON TABLE public.alert_actions TO authenticated;
GRANT ALL ON TABLE public.alert_actions TO service_role;
DROP POLICY IF EXISTS alert_actions_select_org ON public.alert_actions;
CREATE POLICY alert_actions_select_org ON public.alert_actions
    FOR SELECT TO authenticated
    USING (org_id = (select sanjeh_auth.current_org_id()));
DROP POLICY IF EXISTS alert_actions_insert_ops ON public.alert_actions;
CREATE POLICY alert_actions_insert_ops ON public.alert_actions
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'category_manager')
    );
DROP POLICY IF EXISTS alert_actions_update_ops ON public.alert_actions;
CREATE POLICY alert_actions_update_ops ON public.alert_actions
    FOR UPDATE TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'category_manager')
    )
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo', 'sales_manager', 'category_manager')
    );

-- 3D. Immutable audit log table (SELECT for admin/cfo, INSERT for own user_id, zero UPDATE/DELETE)
REVOKE ALL ON TABLE public.system_audit_logs FROM PUBLIC, anon;
GRANT SELECT, INSERT ON TABLE public.system_audit_logs TO authenticated;
GRANT ALL ON TABLE public.system_audit_logs TO service_role;
DROP POLICY IF EXISTS sys_audit_select_privileged ON public.system_audit_logs;
CREATE POLICY sys_audit_select_privileged ON public.system_audit_logs
    FOR SELECT TO authenticated
    USING (
        org_id = (select sanjeh_auth.current_org_id())
        AND (select sanjeh_auth.current_sanjeh_role()) IN ('admin', 'cfo')
    );
DROP POLICY IF EXISTS sys_audit_insert_self ON public.system_audit_logs;
CREATE POLICY sys_audit_insert_self ON public.system_audit_logs
    FOR INSERT TO authenticated
    WITH CHECK (
        org_id = (select sanjeh_auth.current_org_id())
        AND user_id = (select auth.uid())::text
    );
