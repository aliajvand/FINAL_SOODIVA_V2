"use client";

import { useCallback, useRef, useState } from "react";

function shallowEqualJson<T>(a: T, b: T): boolean {
  try {
    return JSON.stringify(a) === JSON.stringify(b);
  } catch {
    return a === b;
  }
}

/**
 * Strictly page-scoped undoable state hook.
 * Isolated inside each route component so filters never leak across pages.
 */
export function usePageHistory<T>(initialState: T, maxHistory = 25) {
  const initRef = useRef<T>(initialState);
  const [state, setStateInternal] = useState<T>(initialState);
  const [past, setPast] = useState<T[]>([]);

  const push = useCallback(
    (updater: T | ((prev: T) => T)) => {
      setStateInternal((prev) => {
        const next = typeof updater === "function" ? (updater as (p: T) => T)(prev) : updater;
        if (shallowEqualJson(prev, next)) return prev;
        setPast((h) => [...h.slice(-(maxHistory - 1)), prev]);
        return next;
      });
    },
    [maxHistory],
  );

  const patch = useCallback(
    (partial: Partial<T>) => {
      push((prev) => ({ ...prev, ...partial }));
    },
    [push],
  );

  const undo = useCallback(() => {
    setPast((h) => {
      if (h.length === 0) return h;
      const previous = h[h.length - 1];
      setStateInternal(previous);
      return h.slice(0, -1);
    });
  }, []);

  const reset = useCallback(() => {
    setStateInternal((prev) => {
      if (shallowEqualJson(prev, initRef.current)) return prev;
      setPast((h) => [...h.slice(-(maxHistory - 1)), prev]);
      return initRef.current;
    });
  }, [maxHistory]);

  const isDirty = !shallowEqualJson(state, initRef.current);

  return {
    state,
    push,
    patch,
    undo,
    reset,
    canUndo: past.length > 0,
    isDirty,
    stepCount: past.length,
  };
}
