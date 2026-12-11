declare module "plotly.js-dist-min" {
  interface PlotlyInstance {
    react(
      root: HTMLElement,
      data: unknown[],
      layout?: Record<string, unknown>,
      config?: Record<string, unknown>
    ): Promise<HTMLElement>;
    downloadImage(
      root: HTMLElement,
      opts: { format: string; width?: number; height?: number; filename?: string }
    ): Promise<string>;
  }
  const Plotly: PlotlyInstance & { default?: PlotlyInstance };
  export default Plotly;
}
