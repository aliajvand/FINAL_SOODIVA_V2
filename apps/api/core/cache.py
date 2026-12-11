"""Thread-safe bounded LRU/TTL cache and invalidation hook registry for SANJEH."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class BoundedTTLCache:
    """Thread-safe bounded LRU + TTL in-memory cache."""

    def __init__(self, maxsize: int = 256, default_ttl_sec: float = 300.0) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = int(maxsize)
        self.default_ttl_sec = float(default_ttl_sec)
        self._lock = threading.RLock()
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._invalidations = 0

    def get_entry(self, key: Hashable) -> tuple[bool, Any]:
        """Return (found, value) while respecting TTL and refreshing LRU order."""
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return False, None
            expires_at, val = entry
            if expires_at > 0.0 and now > expires_at:
                self._data.pop(key, None)
                self._misses += 1
                return False, None
            self._data.move_to_end(key)
            self._hits += 1
            return True, val

    def get(self, key: Hashable) -> Any | None:
        """Return cached value on hit or None on miss/expiry."""
        found, val = self.get_entry(key)
        return val if found else None

    def set(self, key: Hashable, value: Any, ttl_sec: float | None = None) -> None:
        """Insert or update an entry with optional TTL override and LRU eviction."""
        eff_ttl = self.default_ttl_sec if ttl_sec is None else float(ttl_sec)
        expires_at = (time.monotonic() + eff_ttl) if eff_ttl > 0.0 else 0.0
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (expires_at, value)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
                self._evictions += 1

    def delete(self, key: Hashable) -> bool:
        """Remove a single key from the cache."""
        with self._lock:
            existed = self._data.pop(key, None) is not None
            if existed:
                self._invalidations += 1
            return existed

    def clear(self) -> int:
        """Clear all entries and return the number of evicted items."""
        with self._lock:
            count = len(self._data)
            self._data.clear()
            self._invalidations += 1
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def stats(self) -> dict[str, Any]:
        """Return cache telemetry for diagnostics and SLA verification."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "size": len(self._data),
                "maxsize": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
                "hit_rate": hit_rate,
            }


_HOOKS_LOCK = threading.RLock()
_CACHE_CLEAR_HOOKS: dict[str, Callable[[], None]] = {}


def register_cache_clear_hook(name: str, hook: Callable[[], None]) -> None:
    """Register an idempotent invalidation callback invoked by clear_caches()."""
    with _HOOKS_LOCK:
        _CACHE_CLEAR_HOOKS[name] = hook


def run_registered_cache_clear_hooks() -> list[str]:
    """Execute all registered cache clear hooks in registration order."""
    with _HOOKS_LOCK:
        items = list(_CACHE_CLEAR_HOOKS.items())
    executed: list[str] = []
    for name, hook in items:
        hook()
        executed.append(name)
    return executed
