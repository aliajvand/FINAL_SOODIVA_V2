import type { Theme } from "@/components/ui/ThemeProvider";

export interface SanjehChartColors {
  profit: string;
  profitSoft: string;
  leakage: string;
  leakageSoft: string;
  warning: string;
  warningSoft: string;
  ai: string;
  aiSoft: string;
  neutral: string;
  neutralSoft: string;
  accent: string;
  accentSoft: string;
  borderStrong: string;
  textPrimary: string;
  textMuted: string;
}

function readToken(name: string, fallback: string): string {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return fallback;
  }
  const val = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

export function getChartColors(theme: Theme = "dark"): SanjehChartColors {
  const isDark = theme === "dark";
  return {
    profit: readToken("--finance-profit", isDark ? "rgb(16, 185, 129)" : "rgb(4, 120, 87)"),
    profitSoft: readToken(
      "--finance-profit-soft",
      isDark ? "rgba(16, 185, 129, 0.14)" : "rgba(4, 120, 87, 0.12)",
    ),
    leakage: readToken("--finance-leakage", isDark ? "rgb(244, 63, 94)" : "rgb(190, 18, 60)"),
    leakageSoft: readToken(
      "--finance-leakage-soft",
      isDark ? "rgba(244, 63, 94, 0.14)" : "rgba(190, 18, 60, 0.12)",
    ),
    warning: readToken("--finance-warning", isDark ? "rgb(245, 158, 11)" : "rgb(180, 83, 9)"),
    warningSoft: readToken(
      "--finance-warning-soft",
      isDark ? "rgba(245, 158, 11, 0.14)" : "rgba(180, 83, 9, 0.12)",
    ),
    ai: readToken("--finance-ai", isDark ? "rgb(56, 189, 248)" : "rgb(29, 78, 216)"),
    aiSoft: readToken(
      "--finance-ai-soft",
      isDark ? "rgba(56, 189, 248, 0.14)" : "rgba(29, 78, 216, 0.12)",
    ),
    neutral: readToken("--finance-neutral", isDark ? "rgb(148, 163, 184)" : "rgb(71, 85, 105)"),
    neutralSoft: readToken(
      "--finance-neutral-soft",
      isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(71, 85, 105, 0.12)",
    ),
    accent: readToken("--brand-accent", isDark ? "rgb(255, 107, 74)" : "rgb(217, 68, 32)"),
    accentSoft: readToken(
      "--brand-accent-soft",
      isDark ? "rgba(255, 107, 74, 0.14)" : "rgba(217, 68, 32, 0.12)",
    ),
    borderStrong: readToken(
      "--border-strong",
      isDark ? "rgba(255, 255, 255, 0.16)" : "rgba(15, 23, 42, 0.15)",
    ),
    textPrimary: readToken("--text-primary", isDark ? "rgb(248, 250, 252)" : "rgb(11, 18, 32)"),
    textMuted: readToken("--text-muted", isDark ? "rgb(139, 155, 180)" : "rgb(82, 98, 122)"),
  };
}
