/**
 * Module-level singleton preloader for plotly.js-dist-min so layouts and shells
 * can warm Plotly during browser idle time without statically importing PlotlyChart.
 */

export type PlotlyInstance = {
  react: (el: HTMLElement, data: unknown[], layout: unknown, config: unknown) => Promise<unknown>;
  purge: (el: HTMLElement) => void;
};

let _plotlyLoaderPromise: Promise<PlotlyInstance> | null = null;

export function ensurePlotlyLoaded(): Promise<PlotlyInstance> {
  if (!_plotlyLoaderPromise) {
    _plotlyLoaderPromise = import("plotly.js-dist-min").then(
      (mod) => ((mod.default || mod) as unknown as PlotlyInstance),
    );
  }
  return _plotlyLoaderPromise;
}

export const preloadPlotly = ensurePlotlyLoaded;
