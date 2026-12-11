import { apiGet, peekApiCache } from "@/lib/api";
import type { DataTransparencyMeta, GlobalFilterParams } from "@/components/ui/tokens";

export const DEFAULT_GLOBAL_FILTERS: GlobalFilterParams = {
  jalali_from: "1403-01-01",
  jalali_to: "1403-12-29",
  region_id: "ALL",
  category_id: "ALL",
  cluster_id: "ALL",
  sku_id: "ALL",
};

export function buildFilterQueryString(filters: GlobalFilterParams): string {
  const params = new URLSearchParams();
  if (filters.jalali_from) params.set("start_date", filters.jalali_from);
  if (filters.jalali_to) params.set("end_date", filters.jalali_to);
  if (filters.region_id && filters.region_id !== "ALL") params.set("region", filters.region_id);
  if (filters.category_id && filters.category_id !== "ALL") params.set("category", filters.category_id);
  if (filters.cluster_id && filters.cluster_id !== "ALL") params.set("cluster", filters.cluster_id);
  if (filters.sku_id && filters.sku_id !== "ALL") params.set("sku", filters.sku_id);
  return params.toString();
}

export function isGlobalFilterDirty(filters: GlobalFilterParams): boolean {
  return (
    (filters.jalali_from ?? DEFAULT_GLOBAL_FILTERS.jalali_from) !== DEFAULT_GLOBAL_FILTERS.jalali_from ||
    (filters.jalali_to ?? DEFAULT_GLOBAL_FILTERS.jalali_to) !== DEFAULT_GLOBAL_FILTERS.jalali_to ||
    (filters.region_id ?? "ALL") !== "ALL" ||
    (filters.category_id ?? "ALL") !== "ALL" ||
    (filters.cluster_id ?? "ALL") !== "ALL" ||
    (filters.sku_id ?? "ALL") !== "ALL"
  );
}

export function peekFilterSummary(filters: GlobalFilterParams): DataTransparencyMeta | null {
  const qs = buildFilterQueryString(filters);
  return peekApiCache<DataTransparencyMeta>(`/data/filter-summary${qs ? `?${qs}` : ""}`);
}

export async function fetchFilterSummary(filters: GlobalFilterParams): Promise<DataTransparencyMeta> {
  const qs = buildFilterQueryString(filters);
  return apiGet<DataTransparencyMeta>(`/data/filter-summary${qs ? `?${qs}` : ""}`);
}
