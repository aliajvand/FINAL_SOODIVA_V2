"use client";

import React from "react";
import dynamic from "next/dynamic";
import type { PlotlyChartProps, PlotlyClickPoint } from "@/components/ui/PlotlyChart";

export type { PlotlyChartProps, PlotlyClickPoint };

const DynamicPlotlyInner = dynamic<PlotlyChartProps>(
  () => import("@/components/ui/PlotlyChart").then((m) => m.PlotlyChart),
  {
    ssr: false,
    loading: () => (
      <div
        aria-hidden="true"
        className="h-full w-full min-h-[160px] rounded-[18px] glass-shimmer"
      />
    ),
  },
);

export function DynamicPlotlyChart(props: PlotlyChartProps) {
  const { height = 280, fillHeight = false, className = "" } = props;
  return (
    <div
      className={`relative w-full overflow-hidden ${fillHeight ? "h-full min-h-0 flex-1" : ""} ${className}`}
      style={fillHeight ? undefined : { height }}
    >
      <DynamicPlotlyInner {...props} className="" />
    </div>
  );
}
