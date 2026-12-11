/** Typed API client with shared bounded LRU/TTL cache, in-flight dedup & staggered prefetch for SANJEH v6.3 */

import {
  cachedRequest,
  getRequestCacheStats,
  invalidateRequestCache,
  normalizeRequestKey,
  peekRequestCache,
  subscribeCacheInvalidation,
} from "@/lib/requestCache";

export {
  getRequestCacheStats,
  invalidateRequestCache,
  normalizeRequestKey,
  subscribeCacheInvalidation,
};

export function resolveApiBase(): string {
  if (typeof window !== "undefined") {
    if (window.location.port === "3001") {
      return "http://127.0.0.1:8001";
    }
    if (!process.env.NEXT_PUBLIC_API_URL) {
      const host = window.location.hostname || "127.0.0.1";
      return `http://${host}:8000`;
    }
  }
  return process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";
}

export const API_BASE = resolveApiBase();

export const DASH_URL =
  typeof window !== "undefined" && window.location.port === "3001"
    ? "http://127.0.0.1:8001/dash/"
    : process.env.NEXT_PUBLIC_DASH_URL || `${API_BASE}/dash/`;

const CACHE_TTL_MS = 600_000;
let _prefetchedOnce = false;

export function clearApiCache(prefixes?: string | string[]): void {
  invalidateRequestCache(prefixes);
  if (!prefixes) {
    _prefetchedOnce = false;
  }
}

export function peekApiCache<T>(path: string): T | null {
  return peekRequestCache<T>(path, CACHE_TTL_MS);
}

export async function apiGet<T>(
  path: string,
  opts?: { fresh?: boolean; ttlMs?: number },
): Promise<T> {
  return cachedRequest<T>(
    path,
    async () => {
      const res = await fetch(`${resolveApiBase()}/api/v1${path}`, {
        cache: "no-store",
      });
      if (!res.ok) {
        throw new Error(`API GET ${path} failed (${res.status})`);
      }
      return (await res.json()) as T;
    },
    { ttlMs: opts?.ttlMs ?? CACHE_TTL_MS, fresh: opts?.fresh },
  );
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${resolveApiBase()}/api/v1${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API POST ${path} failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export async function apiPatch<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${resolveApiBase()}/api/v1${path}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API PATCH ${path} failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export function prefetchCoreEndpoints(): void {
  if (typeof window === "undefined" || _prefetchedOnce) return;
  _prefetchedOnce = true;

  const batches: string[][] = [
    ["/health", "/manifest", "/optimize/default", "/network/segments"],
    ["/network/silent-churn", "/demand/censored", "/demand/inflationary"],
    ["/forecast/skus", "/campaigns/attribution", "/briefing/cinematic"],
    [
      "/topology/graph?mode=network_churn",
      "/topology/graph?mode=demand_shocks",
      "/topology/graph?mode=price_cannibalization",
      "/topology/graph?mode=demand_transference",
    ],
    [
      "/analytics/customer-eda?region=ALL&category=ALL",
      "/analytics/model-diagnostics",
      "/analytics/feature-blueprints",
    ],
    ["/ingestion/health", "/mobile/pulse"],
  ];

  const runStaggered = () => {
    batches.forEach((group, idx) => {
      window.setTimeout(() => {
        for (const path of group) {
          apiGet(path).catch(() => {});
        }
      }, idx * 80);
    });
  };

  const win = window as unknown as {
    requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => void;
  };
  if (typeof win.requestIdleCallback === "function") {
    win.requestIdleCallback(runStaggered, { timeout: 450 });
  } else {
    window.setTimeout(runStaggered, 200);
  }
}

export function formatNum(val: number | string | null | undefined, suffix = ""): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    return `${val.toLocaleString("en-US")}${suffix}`;
  }
  return `${val}${suffix}`;
}

export function formatTomanM(val: number): string {
  const m = val / 1_000_000;
  return `${m.toLocaleString("en-US", { maximumFractionDigits: 1 })}M`;
}
