import { apiGet, apiPatch, apiPost, clearApiCache, resolveApiBase } from "@/lib/api";

export interface AbExperimentRecord {
  experiment_id: string;
  title_fa: string;
  hypothesis_fa: string;
  target_module: "M6" | "M8" | "M8_BUNDLE";
  treatment_regions: string[];
  control_regions: string[];
  propensity_match_score: number;
  pre_trend_parallel_ok: boolean;
  spillover_guard_ok: boolean;
  start_date?: string;
  end_date?: string;
  start_jalali: string;
  end_jalali: string;
  status: "DRAFT" | "RUNNING" | "COMPLETED" | "HALTED" | "PROMOTED";
  cash_margin_lift_pct: number;
  p_value: number;
  ci_95_lower: number;
  ci_95_upper: number;
  cfo_audit_summary_fa?: string;
  daily_series: { day: number; treatment_margin_idx: number; control_margin_idx: number }[];
}

export interface AbMatchPairsResult {
  treatment_regions: string[];
  control_regions: string[];
  synthetic_control_weights: Record<string, number>;
  propensity_match_score: number;
  pre_trend_parallel_ok: boolean;
  pre_trend_p_value: number;
  pre_rmspe: number;
  spillover_guard_ok: boolean;
  pre_period_observations: number;
}

export interface DecisionContextRecord {
  decision_id: string;
  org_id?: string;
  created_jalali: string;
  created_at?: string;
  actor_role: "cfo" | "sales_manager" | "category_manager" | "visitor" | "admin";
  actor_label_fa: string;
  source_module: "M4" | "M5" | "M8" | "TOPOLOGY_M4" | "MOBILE_PWA";
  entity_type?: "SKU" | "BUNDLE" | "NODE" | "CLUSTER" | "REGION";
  entity_id: string;
  entity_name_fa: string;
  model_recommended_fa: string;
  human_decision_fa: string;
  decision_action: "APPROVED" | "MODIFIED" | "REJECTED";
  why_tags: string[];
  rationale_fa: string;
  expected_margin_delta?: number;
  expected_margin_delta_m: number;
  actual_margin_30d_m: number | null;
  actual_margin_60d_m: number | null;
  outcome_status: "PENDING_30D" | "EVALUATED_30D" | "EVALUATED_60D" | "CANCELLED";
}

export interface DecisionRoiSummary {
  org_id: string;
  total_decisions: number;
  evaluated_decisions: number;
  human_override_avg_alpha: number;
  groups: {
    source_module: string;
    decision_action: string;
    total_decisions: number;
    expected_margin_sum: number;
    realized_30d_margin_sum: number;
    realized_60d_margin_sum: number;
  }[];
}

export interface ExternalTrendSignal {
  feed_id: string;
  signal_source: "SOCIAL_VIRAL" | "FX_IME_COMMODITY" | "SEARCH_VELOCITY" | "COMPETITOR_INDEX";
  source_label_fa: string;
  category_tag: string;
  signal_title_fa: string;
  signal_strength: number;
  estimated_lifespan_wks: number;
  fad_classification: "SHORT_FAD_6_8W" | "SUSTAINED_TREND" | "MACRO_SHOCK";
  cold_start_ready: boolean;
  is_enabled_for_models: boolean;
  observed_jalali: string;
  impact_note_fa: string;
  signature_hmac?: string;
}

export interface ExternalTrendsFeedResponse {
  signals: ExternalTrendSignal[];
  macro: { fxFree: number; fxSpread: number; foodInflPct: number };
  zero_erp_egress: boolean;
  hmac_verified?: boolean;
  cold_start_fusion_preview?: {
    category_tag: string;
    m5_cold_start_multiplier: number;
    m3_fad_prior_prob: number;
    m6_viral_campaign_prior: number;
    m8_replacement_cost_pressure_pct: number;
    zero_erp_egress_verified: boolean;
  };
}

export interface ErpConnectorStatus {
  id: string;
  vendor_fa: string;
  protocol: string;
  status: "READY" | "DEGRADED";
  last_sync_jalali: string;
  rows_synced: number;
  read_only_verified: boolean;
}

export interface WorkflowExceptionRule {
  id: string;
  module: "M2" | "M4" | "M8";
  severity: "CRITICAL" | "HIGH";
  entity_id?: string;
  entity_name_fa?: string;
  title_fa: string;
  reason_fa: string;
  channel_fa: string;
  status: "OPEN" | "APPROVED" | "DISMISSED" | "ACTIONED";
}

export interface WebhookEndpointConfig {
  id: string;
  name_fa: string;
  event_key: string;
  target_type: "n8n_webhook" | "telegram_bale" | "email_digest" | "mcp_readonly";
  endpoint_masked: string;
  enabled: boolean;
  last_status: "DELIVERED" | "IDLE";
  last_ping_at?: string | null;
}

export interface WorkflowsStatusResponse {
  connectors: ErpConnectorStatus[];
  exceptions: WorkflowExceptionRule[];
  webhooks: WebhookEndpointConfig[];
  security_posture: {
    air_gap_pass: boolean;
    zero_erp_egress: boolean;
    force_rls_tables: number;
    anti_leakage_passed: number;
    anti_leakage_total: number;
    dataset_name?: string;
  };
}

const OFFLINE_CACHE_KEYS = {
  experiments: "sanjeh_offline_experiments_v2",
  decisions: "sanjeh_offline_decisions_v2",
  trends: "sanjeh_offline_trends_v2",
  workflows: "sanjeh_offline_workflows_v2",
} as const;

function writeOfflineMirror<T>(key: string, val: T): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(val));
  } catch {
    /* ignore storage quota */
  }
}

function readOfflineMirror<T>(key: string): T | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

const MOAT_CACHE_TTL_MS = 15_000;

export async function fetchExperimentsData(): Promise<AbExperimentRecord[]> {
  try {
    const res = await apiGet<AbExperimentRecord[]>("/experiments", { ttlMs: MOAT_CACHE_TTL_MS });
    writeOfflineMirror(OFFLINE_CACHE_KEYS.experiments, res);
    return res;
  } catch (err) {
    const cached = readOfflineMirror<AbExperimentRecord[]>(OFFLINE_CACHE_KEYS.experiments);
    if (cached) return cached;
    throw err;
  }
}

export async function matchExperimentPairs(payload: {
  treatment_regions: string[];
  candidate_control_regions?: string[];
  start_date?: string;
  target_module: "M6" | "M8" | "M8_BUNDLE";
}): Promise<AbMatchPairsResult> {
  return apiPost<AbMatchPairsResult>("/experiments/match-pairs", payload);
}

export async function createExperiment(payload: {
  title_fa: string;
  hypothesis_fa: string;
  target_module: "M6" | "M8" | "M8_BUNDLE";
  treatment_regions: string[];
  control_regions: string[];
  start_date: string;
  end_date: string;
  start_jalali: string;
  end_jalali: string;
}): Promise<AbExperimentRecord> {
  const created = await apiPost<AbExperimentRecord>("/experiments", payload);
  clearApiCache();
  return created;
}

export async function updateExperimentStatus(
  experimentId: string,
  status: AbExperimentRecord["status"],
): Promise<AbExperimentRecord> {
  const updated = await apiPatch<AbExperimentRecord>(`/experiments/${encodeURIComponent(experimentId)}/status`, {
    status,
  });
  clearApiCache();
  return updated;
}

export async function fetchDecisionsData(): Promise<DecisionContextRecord[]> {
  try {
    const res = await apiGet<DecisionContextRecord[]>("/decisions", { ttlMs: MOAT_CACHE_TTL_MS });
    writeOfflineMirror(OFFLINE_CACHE_KEYS.decisions, res);
    return res;
  } catch (err) {
    const cached = readOfflineMirror<DecisionContextRecord[]>(OFFLINE_CACHE_KEYS.decisions);
    if (cached) return cached;
    throw err;
  }
}

export async function createDecision(payload: {
  actor_role?: DecisionContextRecord["actor_role"];
  source_module: DecisionContextRecord["source_module"];
  entity_type?: "SKU" | "BUNDLE" | "NODE" | "CLUSTER" | "REGION";
  entity_id: string;
  entity_name_fa: string;
  model_recommended_fa: string;
  human_decision_fa: string;
  decision_action: DecisionContextRecord["decision_action"];
  why_tags: string[];
  rationale_fa: string;
  expected_margin_delta: number;
}): Promise<DecisionContextRecord> {
  const created = await apiPost<DecisionContextRecord>("/decisions", payload);
  clearApiCache();
  return created;
}

export async function fetchDecisionRoiSummary(): Promise<DecisionRoiSummary> {
  return apiGet<DecisionRoiSummary>("/decisions/roi-summary", { ttlMs: MOAT_CACHE_TTL_MS });
}

export async function fetchTrendsData(): Promise<ExternalTrendsFeedResponse> {
  try {
    const res = await apiGet<ExternalTrendsFeedResponse>("/trends/feeds", { ttlMs: MOAT_CACHE_TTL_MS });
    writeOfflineMirror(OFFLINE_CACHE_KEYS.trends, res);
    return res;
  } catch (err) {
    const cached = readOfflineMirror<ExternalTrendsFeedResponse>(OFFLINE_CACHE_KEYS.trends);
    if (cached) return cached;
    throw err;
  }
}

export async function toggleTrendsData(
  items: { feed_id: string; is_enabled_for_models: boolean }[],
): Promise<ExternalTrendSignal[]> {
  const updated = await apiPost<ExternalTrendSignal[]>("/trends/toggle", items);
  clearApiCache();
  return updated;
}

export async function fetchWorkflowsData(): Promise<WorkflowsStatusResponse> {
  try {
    const res = await apiGet<WorkflowsStatusResponse>("/workflows/status", { ttlMs: MOAT_CACHE_TTL_MS });
    writeOfflineMirror(OFFLINE_CACHE_KEYS.workflows, res);
    return res;
  } catch (err) {
    const cached = readOfflineMirror<WorkflowsStatusResponse>(OFFLINE_CACHE_KEYS.workflows);
    if (cached) return cached;
    throw err;
  }
}

export async function actionWorkflowException(
  exceptionId: string,
  action: "APPROVED" | "DISMISSED" | "ACTIONED",
  rationaleFa = "",
  logDecision = true,
): Promise<WorkflowExceptionRule> {
  const res = await apiPost<WorkflowExceptionRule>(`/workflows/exceptions/${encodeURIComponent(exceptionId)}/action`, {
    action,
    rationale_fa: rationaleFa,
    log_decision: logDecision,
  });
  clearApiCache();
  return res;
}

export async function toggleWorkflowWebhook(id: string, enabled: boolean): Promise<WebhookEndpointConfig> {
  const res = await apiPost<WebhookEndpointConfig>("/workflows/webhooks/toggle", { id, enabled });
  clearApiCache();
  return res;
}

export async function pingWorkflowWebhook(id: string): Promise<WebhookEndpointConfig> {
  const res = await apiPost<WebhookEndpointConfig>(`/workflows/webhooks/${encodeURIComponent(id)}/ping`, {});
  clearApiCache();
  return res;
}

export type MlopsRetrainMode = "fast_verify" | "fast_refit" | "full_tournament" | "full_bounded";
export type MlopsStage =
  | "VALIDATING_DATA"
  | "SNAPSHOTTING"
  | "TRAINING_MODELS"
  | "RUBRIC_GATE"
  | "PROMOTING"
  | "COMPLETED"
  | "FAILED_ROLLED_BACK";

export interface MlopsJobEvent {
  seq: number;
  job_id: string;
  timestamp: string;
  stage: MlopsStage;
  status: string;
  progress_pct: number;
  message_fa: string;
  detail?: Record<string, unknown>;
}

export interface MlopsJobRecord {
  job_id: string;
  org_id: string;
  mode: MlopsRetrainMode | "rollback" | string;
  dataset_id?: string | null;
  dataset_name: string;
  dataset_row_count: number;
  history_depth_months: number;
  prev_manifest_version: string;
  new_manifest_version?: string | null;
  snapshot_id?: string | null;
  status: string;
  stage: MlopsStage | string;
  progress_pct: number;
  pandera_score?: number | null;
  leakage_tests_passed: number;
  leakage_tests_total: number;
  metrics_diff_json?: Record<string, unknown>;
  rollback_reason_fa?: string | null;
  events?: MlopsJobEvent[];
  event_count?: number;
  started_at: string;
  finished_at?: string | null;
}

export interface MlopsSnapshotRecord {
  version_id: string;
  manifest_version: string;
  trained_at: string;
  created_at: string;
  reason: string;
  files: string[];
  manifest_sha256?: string;
  is_active?: boolean;
}

export interface MlopsJobsResponse {
  active_manifest_version: string;
  active_trained_at: string;
  active_job_id: string | null;
  is_running: boolean;
  jobs: MlopsJobRecord[];
  snapshots: MlopsSnapshotRecord[];
}

export interface MlopsRetrainStartResponse extends MlopsJobRecord {
  stream_url: string;
}

export interface MlopsRollbackResponse {
  status: "ROLLED_BACK";
  restored_snapshot_id: string;
  prev_manifest_version: string;
  active_manifest_version: string;
  active_trained_at: string;
  cache_cleared: boolean;
  reason_fa: string;
}

export async function fetchMlopsJobs(): Promise<MlopsJobsResponse> {
  return apiGet<MlopsJobsResponse>("/mlops/jobs", { ttlMs: 5_000 });
}

export async function startMlopsRetrain(payload: {
  mode: MlopsRetrainMode;
  dataset_id?: string | null;
}): Promise<MlopsRetrainStartResponse> {
  const res = await fetch(`${resolveApiBase()}/api/v1/mlops/retrain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let errMsg = `شروع بازآموزش ناموفق بود (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: { message_fa?: string } | string };
      if (typeof body?.detail === "string") errMsg = body.detail;
      else if (body?.detail && typeof body.detail === "object" && body.detail.message_fa) {
        errMsg = body.detail.message_fa;
      }
    } catch {
      /* ignore parse error */
    }
    throw new Error(errMsg);
  }
  return (await res.json()) as MlopsRetrainStartResponse;
}

export function getMlopsStreamUrl(jobId: string): string {
  return `${resolveApiBase()}/api/v1/mlops/retrain/${encodeURIComponent(jobId)}/stream`;
}

export async function rollbackMlopsSnapshot(
  versionId: string,
  reasonFa = "بازگشت اتمیک از کنسول MLOps",
): Promise<MlopsRollbackResponse> {
  const res = await apiPost<MlopsRollbackResponse>("/mlops/rollback", {
    version_id: versionId,
    reason_fa: reasonFa,
  });
  clearApiCache();
  return res;
}

export interface ErpAnomalyCounts {
  persian_arabic_digits_fixed: number;
  arabic_ye_kaf_fixed: number;
  invisible_chars_stripped: number;
  formula_injections_neutralized: number;
  jalali_dates_parsed: number;
  gregorian_dates_parsed: number;
  rial_rows_converted: number;
  duplicates_removed: number;
  returns_separated: number;
  stockout_rows_detected: number;
  rejected_orders_detected: number;
  quarantined_row_count: number;
}

export interface ErpQuarantinedRow {
  source_row_number: number;
  reason_code: string;
  reason_fa: string;
  raw_preview: string;
}

export interface ErpAuditStep {
  step: string;
  title_fa: string;
  detail_fa: string;
}

export interface ErpColumnMapping {
  source_col: string;
  target_col: string;
  match_method: string;
  confidence: number;
  dtype_fa: string;
  contract_status: string;
}

export interface ErpHorizonEligibility {
  horizon_days: number;
  tier: string;
  label_fa: string;
  unlocked: boolean;
  required_history_days: number;
  required_history_months: number;
  lock_reason_fa?: string | null;
}

export interface ErpCleaningReport {
  dataset_id: string;
  source_filename: string;
  erp_vendor: string;
  gate_status: "READY" | "DEGRADED" | "BLOCKED";
  quality_score: number;
  raw_row_count: number;
  cleaned_row_count: number;
  quarantined_row_count: number;
  anomalies_fixed: ErpAnomalyCounts;
  currency_normalization: {
    detected_currency: string;
    normalized_currency: string;
    conversion_factor: number;
    rial_rows_converted: number;
    detection_method: string;
    explanation_fa: string;
  };
  column_mappings: ErpColumnMapping[];
  quarantined_rows: ErpQuarantinedRow[];
  returns_summary: {
    count: number;
    total_qty: number;
    total_value_toman: number;
  };
  module_readiness: Record<string, "READY" | "DEGRADED" | "BLOCKED">;
  warnings_fa: string[];
  audit_trace: ErpAuditStep[];
  cleaned_parquet_path?: string | null;
  returns_parquet_path?: string | null;
  pandera_validated: boolean;
  elapsed_ms: number;
}

export interface ErpEngineeringReport {
  dataset_id: string;
  feature_mart_path?: string | null;
  row_count: number;
  feature_count: number;
  engineered_columns: string[];
  history_depth_days: number;
  history_depth_months: number;
  date_range?: {
    min_date: string;
    max_date: string;
    min_jalali: string;
    max_jalali: string;
  } | null;
  horizon_eligibility: ErpHorizonEligibility[];
  unlocked_horizons: number[];
  module_feature_coverage: Record<string, string[]>;
  anti_leakage_gate: {
    passed: boolean;
    max_abs_diff: number;
    checked_columns: number;
    violating_columns: string[];
    cutoff?: string;
  };
  lineage_steps: ErpAuditStep[];
  ready_for_retrain: boolean;
  elapsed_ms: number;
}

export interface ErpPipelineResponse {
  run_id: string;
  dataset_id: string;
  created_at: string;
  source_filename: string;
  erp_vendor: string;
  gate_status: "READY" | "DEGRADED" | "BLOCKED";
  quality_score: number;
  ready_for_retrain: boolean;
  cleaning_report: ErpCleaningReport;
  engineering_report: ErpEngineeringReport;
  data_health: {
    job_id: string;
    overall_score: number;
    row_count: number;
    history_depth_months: number;
    module_readiness: Record<string, "READY" | "DEGRADED" | "BLOCKED">;
    warnings: string[];
    schema_columns: string[];
    dataset_name: string;
  };
  cache_invalidated: boolean;
}

export interface ErpPipelineRunSummary {
  run_id: string;
  dataset_id: string;
  created_at: string;
  source_filename: string;
  erp_vendor: string;
  gate_status: "READY" | "DEGRADED" | "BLOCKED";
  quality_score: number;
  raw_row_count: number;
  cleaned_row_count: number;
  quarantined_row_count: number;
  anomalies_fixed: ErpAnomalyCounts;
  history_depth_months: number;
  unlocked_horizons: number[];
  anti_leakage_passed: boolean;
  ready_for_retrain: boolean;
}

export interface ErpPipelineRunsResponse {
  runs: ErpPipelineRunSummary[];
  total_runs: number;
  active_dataset_id?: string | null;
  available_fixtures: { id: string; vendor: string; label_fa: string; filename: string }[];
}

export async function runErpAgentPipeline(opts: {
  file?: File;
  sampleFixture?: string;
  erpVendor?: string;
}): Promise<ErpPipelineResponse> {
  const form = new FormData();
  if (opts.file) {
    form.append("file", opts.file);
  }
  if (opts.sampleFixture) {
    form.append("sample_fixture", opts.sampleFixture);
  }
  form.append("erp_vendor", opts.erpVendor ?? "auto");

  const res = await fetch(`${resolveApiBase()}/api/v1/agents/erp-pipeline`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    let errMsg = `اجرای پایپلاین ایجنت‌های ERP ناموفق بود (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: { message_fa?: string } | string };
      if (typeof body?.detail === "string") errMsg = body.detail;
      else if (body?.detail && typeof body.detail === "object" && body.detail.message_fa) {
        errMsg = body.detail.message_fa;
      }
    } catch {
      /* ignore parse error */
    }
    throw new Error(errMsg);
  }
  const data = (await res.json()) as ErpPipelineResponse;
  clearApiCache();
  return data;
}

export async function fetchErpPipelineRuns(limit = 15): Promise<ErpPipelineRunsResponse> {
  return apiGet<ErpPipelineRunsResponse>(`/agents/erp-pipeline/runs?limit=${limit}`, { ttlMs: 5_000 });
}

export interface RegimeStatusResponse {
  source?: string;
  manifest_version?: string;
  tier_id: number;
  tier_code: string;
  tier_label_fa: string;
  tier_label_en: string;
  selected_strategy: string;
  rationale_fa: string;
  estimated_ram_mb: number;
  downcast_applied: boolean;
  streaming_enabled: boolean;
  out_of_core_duckdb: boolean;
  decomposition_mode: string;
  abc_xyz_routing: boolean;
  hierarchical_reconciler: string;
  newsvendor_enabled: boolean;
  profile?: {
    row_count: number;
    active_sku_count: number;
    store_count: number;
    history_depth_days: number;
    history_depth_months: number;
    zero_sales_sparsity_ratio: number;
  };
}

export interface DriftStatusResponse {
  status: "HEALTHY" | "WARNING_DRIFT" | "CRITICAL_REGIME_SHIFT";
  indicator_label_fa: string;
  retrain_recommended: boolean;
  max_psi: number;
  drifted_features: string[];
  per_feature_psi: Record<string, { psi: number; status: string }>;
  page_hinkley: {
    triggered: boolean;
    max_statistic: number;
    threshold: number;
    mean_residual_bias: number;
    direction: string;
  };
  summary_fa: string;
  source?: string;
  manifest_version?: string;
}

export interface ColdStartTwinItem {
  rank: number;
  sku_id: string;
  sku_name: string;
  category: string;
  brand: string;
  cosine_similarity: number;
  weight: number;
  baseline_daily_p50: number;
}

export interface ColdStartPreviewResponse {
  target_sku: {
    sku_id: string;
    sku_name_fa: string;
    category: string;
    unit_price: number;
    store_cluster: number;
  };
  twins: ColdStartTwinItem[];
  shrinkage: {
    n_live_days: number;
    prior_strength_k: number;
    live_weight: number;
    twin_weight: number;
    live_mean_daily: number;
    twin_mean_daily: number;
    blended_mean_daily: number;
  };
  projected_30d_total_p50: number;
  daily_curve: { day_index: number; p10: number; p50: number; p90: number; twin_prior: number }[];
  zero_nan_verified: boolean;
}

export async function fetchRegimeStatus(): Promise<RegimeStatusResponse> {
  return apiGet<RegimeStatusResponse>("/mlops/regime-status", { ttlMs: 15_000 });
}

export async function fetchDriftStatus(): Promise<DriftStatusResponse> {
  return apiGet<DriftStatusResponse>("/mlops/drift-status", { ttlMs: 15_000 });
}

export async function previewColdStartForecast(payload: {
  sku_name_fa?: string;
  category?: string;
  brand?: string;
  pack_size_label?: string;
  unit_price?: number;
  store_cluster?: number;
  live_sales_days?: number[];
  horizon_days?: number;
}): Promise<ColdStartPreviewResponse> {
  return apiPost<ColdStartPreviewResponse>("/forecast/cold-start-preview", payload);
}
