"use client";

import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useTheme } from "@/components/ui/ThemeProvider";
import { ensurePlotlyLoaded, preloadPlotly, type PlotlyInstance } from "@/lib/plotlyLoader";

export { ensurePlotlyLoaded, preloadPlotly };

export interface PlotlyClickPoint {
  label?: string;
  x?: unknown;
  y?: unknown;
  pointIndex?: number;
  curveNumber?: number;
  customdata?: unknown;
}

export interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  height?: number;
  fillHeight?: boolean;
  className?: string;
  onPointClick?: (pt: PlotlyClickPoint) => void;
}

const SANJEH_PLOTLY_FONT = "Dana, Vazirmatn, Inter, Tahoma, system-ui, sans-serif";

function readCssToken(name: string, fallback: string): string {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return fallback;
  }
  const val = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

function resolvePlotlyThemeTokens(isDark: boolean) {
  return {
    gridColor: readCssToken("--grid-hairline", isDark ? "rgba(148, 163, 184, 0.11)" : "rgba(15, 23, 42, 0.075)"),
    textColor: readCssToken("--text-secondary", isDark ? "rgb(203, 213, 225)" : "rgb(51, 65, 85)"),
    hoverBg: readCssToken("--hover-tooltip-bg", isDark ? "rgba(12, 18, 32, 0.96)" : "rgba(255, 255, 255, 0.97)"),
    hoverBorder: readCssToken("--border-strong", isDark ? "rgba(255, 255, 255, 0.16)" : "rgba(15, 23, 42, 0.15)"),
    hoverInk: readCssToken("--text-primary", isDark ? "rgb(248, 250, 252)" : "rgb(11, 18, 32)"),
    colorway: [
      readCssToken("--finance-ai", "rgb(56, 189, 248)"),
      readCssToken("--finance-profit", "rgb(16, 185, 129)"),
      readCssToken("--brand-accent", "rgb(255, 107, 74)"),
      readCssToken("--finance-warning", "rgb(245, 158, 11)"),
      readCssToken("--finance-leakage", "rgb(244, 63, 94)"),
      readCssToken("--finance-neutral", "rgb(148, 163, 184)"),
    ],
  };
}

export function PlotlyChart({
  data,
  layout = {},
  height = 280,
  fillHeight = false,
  className = "",
  onPointClick,
}: PlotlyChartProps) {
  const { theme } = useTheme();
  const isDark = theme === "dark";
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotlyInstanceRef = useRef<PlotlyInstance | null>(null);
  const clickListenerBoundRef = useRef(false);
  const clickCbRef = useRef(onPointClick);
  clickCbRef.current = onPointClick;

  const [measuredHeight, setMeasuredHeight] = useState<number>(height);
  const [ready, setReady] = useState<boolean>(false);

  // Measure container once before initial Plotly paint & debounce subsequent resizes at 120ms
  useLayoutEffect(() => {
    if (!fillHeight || !containerRef.current) return;
    const el = containerRef.current;
    const initialH = Math.floor(el.clientHeight);
    if (initialH > 80) {
      setMeasuredHeight((prev) => (Math.abs(prev - initialH) >= 4 ? initialH : prev));
    }

    let timer: ReturnType<typeof setTimeout> | null = null;
    const ro = new ResizeObserver(() => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        const nextH = Math.floor(el.clientHeight);
        if (nextH > 80) {
          setMeasuredHeight((prev) => (Math.abs(prev - nextH) >= 4 ? nextH : prev));
        }
      }, 120);
    });
    ro.observe(el);
    return () => {
      if (timer) clearTimeout(timer);
      ro.disconnect();
    };
  }, [fillHeight]);

  const effectiveHeight = fillHeight ? measuredHeight : height;

  const themedLayout = useMemo(() => {
    const t = resolvePlotlyThemeTokens(isDark);
    const baseMargin = (layout.margin as Record<string, unknown>) || {};
    const rawX = (typeof layout.xaxis === "object" && layout.xaxis ? layout.xaxis : {}) as Record<string, unknown>;
    const rawY = (typeof layout.yaxis === "object" && layout.yaxis ? layout.yaxis : {}) as Record<string, unknown>;
    const rawY2 = (typeof layout.yaxis2 === "object" && layout.yaxis2 ? layout.yaxis2 : null) as Record<string, unknown> | null;
    const rawLegend = (typeof layout.legend === "object" && layout.legend ? layout.legend : {}) as Record<string, unknown>;

    const normalizeTitle = (titleVal: unknown) => {
      if (typeof titleVal === "string") {
        return { text: titleVal, standoff: 8, font: { family: SANJEH_PLOTLY_FONT, color: t.textColor, size: 11 } };
      }
      if (titleVal && typeof titleVal === "object") {
        const obj = titleVal as Record<string, unknown>;
        const tf = (typeof obj.font === "object" && obj.font ? obj.font : {}) as Record<string, unknown>;
        return { standoff: 8, ...obj, font: { family: SANJEH_PLOTLY_FONT, size: 11, ...tf, color: t.textColor } };
      }
      return undefined;
    };

    const {
      font: _f,
      hoverlabel: _hl,
      xaxis: _x,
      yaxis: _y,
      yaxis2: _y2,
      legend: _lg,
      margin: _m,
      paper_bgcolor: _pb,
      plot_bgcolor: _pl,
      colorway: _cw,
      ...restLayout
    } = layout;

    const out: Record<string, unknown> = {
      autosize: true,
      colorway: t.colorway,
      ...restLayout,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: {
        family: SANJEH_PLOTLY_FONT,
        size: 11,
        color: t.textColor,
      },
      hoverlabel: {
        bgcolor: t.hoverBg,
        bordercolor: t.hoverBorder,
        font: {
          family: SANJEH_PLOTLY_FONT,
          size: 11.5,
          color: t.hoverInk,
        },
      },
      xaxis: {
        gridcolor: t.gridColor,
        zerolinecolor: t.gridColor,
        automargin: true,
        ...rawX,
        tickfont: {
          family: SANJEH_PLOTLY_FONT,
          size: 10.5,
          ...((typeof rawX.tickfont === "object" && rawX.tickfont ? rawX.tickfont : {}) as Record<string, unknown>),
          color: t.textColor,
        },
        ...(rawX.title ? { title: normalizeTitle(rawX.title) } : {}),
      },
      yaxis: {
        gridcolor: t.gridColor,
        zerolinecolor: t.gridColor,
        automargin: true,
        ...rawY,
        tickfont: {
          family: SANJEH_PLOTLY_FONT,
          size: 10.5,
          ...((typeof rawY.tickfont === "object" && rawY.tickfont ? rawY.tickfont : {}) as Record<string, unknown>),
          color: t.textColor,
        },
        ...(rawY.title ? { title: normalizeTitle(rawY.title) } : {}),
      },
      legend: {
        ...rawLegend,
        font: {
          family: SANJEH_PLOTLY_FONT,
          size: 11,
          ...((typeof rawLegend.font === "object" && rawLegend.font ? rawLegend.font : {}) as Record<string, unknown>),
          color: t.textColor,
        },
      },
      margin: { t: 22, r: 20, b: 38, l: 46, ...baseMargin },
      height: effectiveHeight,
    };

    if (rawY2) {
      out.yaxis2 = {
        automargin: true,
        ...rawY2,
        tickfont: {
          family: SANJEH_PLOTLY_FONT,
          size: 10.5,
          ...((typeof rawY2.tickfont === "object" && rawY2.tickfont ? rawY2.tickfont : {}) as Record<string, unknown>),
          color: t.textColor,
        },
        ...(rawY2.title ? { title: normalizeTitle(rawY2.title) } : {}),
      };
    }

    return out;
  }, [isDark, layout, effectiveHeight]);

  // In-place Plotly.react updates ONLY (zero teardown/purge on filter or theme changes)
  useEffect(() => {
    let cancelled = false;
    const el = containerRef.current;

    async function render() {
      if (!el) return;
      const Plotly = await ensurePlotlyLoaded();
      if (cancelled || !el) return;
      plotlyInstanceRef.current = Plotly;

      if (!data || data.length === 0) {
        return;
      }

      await Plotly.react(el, data, themedLayout, {
        displayModeBar: false,
        responsive: true,
        scrollZoom: false,
      });
      if (!cancelled) {
        setReady(true);
      }

      if (!clickListenerBoundRef.current) {
        const plotlyEl = el as unknown as {
          on?: (ev: string, fn: (evData: { points?: Array<Record<string, unknown>> }) => void) => void;
        };
        if (typeof plotlyEl.on === "function") {
          clickListenerBoundRef.current = true;
          plotlyEl.on("plotly_click", (evData) => {
            const p = evData?.points?.[0];
            if (!p || !clickCbRef.current) return;
            clickCbRef.current({
              label:
                typeof p.label === "string"
                  ? p.label
                  : typeof p.x === "string"
                    ? p.x
                    : typeof p.y === "string"
                      ? p.y
                      : undefined,
              x: p.x,
              y: p.y,
              pointIndex: typeof p.pointIndex === "number" ? p.pointIndex : undefined,
              curveNumber: typeof p.curveNumber === "number" ? p.curveNumber : undefined,
              customdata: p.customdata,
            });
          });
        }
      }
    }

    render();

    return () => {
      cancelled = true;
    };
  }, [data, themedLayout]);

  // Purge WebGL/SVG DOM nodes strictly on component unmount
  useEffect(() => {
    const el = containerRef.current;
    return () => {
      clickListenerBoundRef.current = false;
      const plotlyEl = el as unknown as { removeAllListeners?: (ev: string) => void } | null;
      if (plotlyEl?.removeAllListeners) {
        try {
          plotlyEl.removeAllListeners("plotly_click");
        } catch {
          /* ignore */
        }
      }
      if (plotlyInstanceRef.current?.purge && el) {
        try {
          plotlyInstanceRef.current.purge(el);
        } catch {
          /* unmount cleanup */
        }
      }
    };
  }, []);

  const showSkeleton = !ready || data.length === 0;

  return (
    <div
      className={`relative w-full overflow-hidden ${fillHeight ? "h-full min-h-0 flex-1" : ""} ${className}`}
      style={fillHeight ? undefined : { height }}
    >
      {showSkeleton && (
        <div
          aria-hidden="true"
          className="absolute inset-1.5 rounded-[18px] glass-shimmer pointer-events-none flex flex-col justify-between p-4"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="h-2.5 w-24 rounded-full bg-[var(--border-hairline)]" />
            <div className="h-2.5 w-16 rounded-full bg-[var(--border-hairline)]" />
          </div>
          <div className="flex-1 my-3 flex items-end gap-2 opacity-60">
            <div className="flex-1 h-[38%] rounded-t-[8px] bg-[var(--border-hairline)]" />
            <div className="flex-1 h-[62%] rounded-t-[8px] bg-[var(--border-hairline)]" />
            <div className="flex-1 h-[82%] rounded-t-[8px] bg-[var(--border-hairline)]" />
            <div className="flex-1 h-[54%] rounded-t-[8px] bg-[var(--border-hairline)]" />
            <div className="flex-1 h-[74%] rounded-t-[8px] bg-[var(--border-hairline)]" />
            <div className="flex-1 h-[48%] rounded-t-[8px] bg-[var(--border-hairline)]" />
          </div>
          <div className="h-2 w-full rounded-full bg-[var(--border-hairline)]" />
        </div>
      )}
      <div
        ref={containerRef}
        dir="ltr"
        className={`w-full h-full transition-opacity duration-[var(--duration-fast)] ${showSkeleton ? "opacity-0" : "opacity-100"} ${
          onPointClick ? "cursor-pointer" : ""
        }`}
      />
    </div>
  );
}
