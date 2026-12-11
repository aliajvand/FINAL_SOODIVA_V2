/**
 * Shared bounded LRU + TTL + in-flight deduplication request cache for SANJEH v6.3.
 * Eliminates duplicate concurrent requests across AppShell, LiveModelProvenanceBar,
 * GlobalFilterBar, and analytical page components while supporting instant invalidation.
 */

export const DEFAULT_TTL_MS = 300_000; // 5 minutes
export const MAX_CACHE_ENTRIES = 256;

interface CacheEntry {
  ts: number;
  ttlMs: number;
  data: unknown;
}

const _cache = new Map<string, CacheEntry>();
const _inflight = new Map<string, Promise<unknown>>();
const _listeners = new Set<() => void>();

let _hits = 0;
let _misses = 0;
let _deduped = 0;
let _invalidations = 0;

/** Canonicalize query parameter ordering so identical filter URLs share one cache key. */
export function normalizeRequestKey(path: string): string {
  const qIdx = path.indexOf("?");
  if (qIdx === -1) return path;
  const base = path.slice(0, qIdx);
  const rawQuery = path.slice(qIdx + 1);
  if (!rawQuery) return base;
  const params = new URLSearchParams(rawQuery);
  const sorted = Array.from(params.entries()).sort(([ka, va], [kb, vb]) =>
    ka === kb ? va.localeCompare(vb) : ka.localeCompare(kb),
  );
  const canonical = new URLSearchParams();
  for (const [k, v] of sorted) {
    canonical.append(k, v);
  }
  const qs = canonical.toString();
  return qs ? `${base}?${qs}` : base;
}

export function peekRequestCache<T>(key: string, ttlMs?: number): T | null {
  const normKey = normalizeRequestKey(key);
  const hit = _cache.get(normKey);
  if (!hit) return null;
  const effectiveTtl = ttlMs ?? hit.ttlMs;
  if (effectiveTtl > 0 && Date.now() - hit.ts >= effectiveTtl) {
    _cache.delete(normKey);
    return null;
  }
  // Refresh LRU order
  _cache.delete(normKey);
  _cache.set(normKey, hit);
  return hit.data as T;
}

export async function cachedRequest<T>(
  key: string,
  fetcher: () => Promise<T>,
  opts?: { ttlMs?: number; fresh?: boolean },
): Promise<T> {
  const normKey = normalizeRequestKey(key);
  const ttlMs = opts?.ttlMs ?? DEFAULT_TTL_MS;
  const isFresh = Boolean(opts?.fresh);

  if (!isFresh) {
    const cached = peekRequestCache<T>(normKey, ttlMs);
    if (cached !== null) {
      _hits += 1;
      return cached;
    }
    const existing = _inflight.get(normKey);
    if (existing) {
      _deduped += 1;
      return (await existing) as T;
    }
  } else {
    const existingFresh = _inflight.get(`fresh:${normKey}`);
    if (existingFresh) {
      _deduped += 1;
      return (await existingFresh) as T;
    }
  }

  _misses += 1;
  const inflightKey = isFresh ? `fresh:${normKey}` : normKey;

  const promise = (async () => {
    const data = await fetcher();
    _cache.delete(normKey);
    _cache.set(normKey, { ts: Date.now(), ttlMs, data });
    while (_cache.size > MAX_CACHE_ENTRIES) {
      const oldestKey = _cache.keys().next().value;
      if (oldestKey === undefined) break;
      _cache.delete(oldestKey);
    }
    return data;
  })();

  _inflight.set(inflightKey, promise);
  if (!isFresh) {
    // Also allow fresh readers? No, keep fresh isolated, only normal key shared.
  }
  try {
    return await promise;
  } finally {
    _inflight.delete(inflightKey);
  }
}

export function invalidateRequestCache(prefixes?: string | string[]): void {
  if (!prefixes) {
    _cache.clear();
    _inflight.clear();
  } else {
    const list = Array.isArray(prefixes) ? prefixes : [prefixes];
    for (const k of Array.from(_cache.keys())) {
      if (list.some((p) => k.startsWith(p))) {
        _cache.delete(k);
      }
    }
    for (const k of Array.from(_inflight.keys())) {
      const cleanK = k.startsWith("fresh:") ? k.slice(6) : k;
      if (list.some((p) => cleanK.startsWith(p))) {
        _inflight.delete(k);
      }
    }
  }
  _invalidations += 1;
  _listeners.forEach((listener) => {
    try {
      listener();
    } catch {
      /* ignore subscriber errors */
    }
  });
}

export function subscribeCacheInvalidation(listener: () => void): () => void {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

export function getRequestCacheStats(): {
  size: number;
  hits: number;
  misses: number;
  deduped: number;
  invalidations: number;
} {
  return {
    size: _cache.size,
    hits: _hits,
    misses: _misses,
    deduped: _deduped,
    invalidations: _invalidations,
  };
}
