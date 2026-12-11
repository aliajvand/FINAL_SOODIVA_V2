export type SemanticTone = "profit" | "leakage" | "warning" | "ai" | "neutral" | "accent";

export type LegacyTone = "accent" | "profit" | "amber" | "danger" | "cyan" | "neutral";

export type ModuleId = "M1" | "M2" | "M3" | "M4" | "M5" | "M6" | "M7" | "M8" | "M9";

export type DataHealthStatus =
  | "READY"
  | "DEGRADED"
  | "BLOCKED"
  | "VERIFIED_ZERO_LEAK"
  | "SYNCING";

export interface GlobalFilterParams {
  jalali_from?: string;
  jalali_to?: string;
  region_id?: string;
  category_id?: string;
  cluster_id?: string;
  sku_id?: string;
}

export interface DataTransparencyMeta {
  active_dataset_name: string;
  dataset_source: string;
  last_erp_sync_at: string;
  total_row_count: number;
  filtered_row_count: number;
  filter_scale_factor?: number;
  history_depth_months: number;
  applied_filters: GlobalFilterParams;
}

export interface LiveModelProvenance {
  module_id: ModuleId;
  champion_model: string;
  dataset_source: string;
  trained_at: string;
  train_seconds: number;
  latency_sla_ms?: number;
  measured_latency_ms?: number;
  out_of_sample_metric: {
    name: string;
    label_fa: string;
    value: number;
    aggregate_name?: string;
    aggregate_value?: number;
  };
  confidence_interval: {
    label_fa: string;
    coverage_pct?: number;
    halfwidth?: number;
  };
  leakage_audit: {
    status: "VERIFIED_ZERO_LEAK" | "DEGRADED" | "BLOCKED";
    passed_tests: number;
    total_tests: number;
  };
  diagnostics_drawer_ref: {
    walk_forward_cutoffs: number;
    cutoff_values_sample: string[];
    cutoff_metrics_sample: number[];
    tournament_url: string;
  };
}

export interface WhyAttributionDrivers {
  stockout_pct: number;
  price_gap_pct: number;
  trend_campaign_pct: number;
  seasonality_pct: number;
}

export function normalizeTone(tone: SemanticTone | LegacyTone = "neutral"): SemanticTone {
  switch (tone) {
    case "amber":
      return "warning";
    case "danger":
      return "leakage";
    case "cyan":
      return "ai";
    default:
      return tone;
  }
}

export const SEMANTIC_BADGE_CLASSES: Record<SemanticTone, string> = {
  profit: "bg-[var(--finance-profit-soft)] text-[var(--finance-profit)] border-[var(--finance-profit-border)]",
  leakage: "bg-[var(--finance-leakage-soft)] text-[var(--finance-leakage)] border-[var(--finance-leakage-border)]",
  warning: "bg-[var(--finance-warning-soft)] text-[var(--finance-warning)] border-[var(--finance-warning-border)]",
  ai: "bg-[var(--finance-ai-soft)] text-[var(--finance-ai)] border-[var(--finance-ai-border)]",
  neutral: "bg-[var(--finance-neutral-soft)] text-[var(--text-secondary)] border-[var(--finance-neutral-border)]",
  accent: "bg-[var(--brand-accent-soft)] text-[var(--brand-accent)] border-[var(--brand-accent-border)]",
};

export const SEMANTIC_DOT_CLASSES: Record<SemanticTone, string> = {
  profit: "bg-[var(--finance-profit)]",
  leakage: "bg-[var(--finance-leakage)]",
  warning: "bg-[var(--finance-warning)]",
  ai: "bg-[var(--finance-ai)]",
  neutral: "bg-[var(--finance-neutral)]",
  accent: "bg-[var(--brand-accent)]",
};

export const SEMANTIC_BORDER_ACCENT_CLASSES: Record<SemanticTone, string> = {
  profit: "border-[var(--finance-profit-border)]",
  leakage: "border-[var(--finance-leakage-border)]",
  warning: "border-[var(--finance-warning-border)]",
  ai: "border-[var(--finance-ai-border)]",
  neutral: "border-[var(--border-hairline)]",
  accent: "border-[var(--brand-accent-border)]",
};

export const SEMANTIC_TEXT_CLASSES: Record<SemanticTone, string> = {
  profit: "text-[var(--finance-profit)]",
  leakage: "text-[var(--finance-leakage)]",
  warning: "text-[var(--finance-warning)]",
  ai: "text-[var(--finance-ai)]",
  neutral: "text-[var(--text-secondary)]",
  accent: "text-[var(--brand-accent)]",
};
