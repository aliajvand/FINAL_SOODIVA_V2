"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  BarChart3,
  BellRing,
  CalendarClock,
  ChevronLeft,
  ChevronRight,
  Database,
  Film,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  Megaphone,
  Menu,
  Mic,
  Monitor,
  Moon,
  Network,
  PackageSearch,
  Radio,
  RefreshCw,
  Share2,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Sun,
  UploadCloud,
  X,
} from "lucide-react";
import { useTheme } from "@/components/ui/ThemeProvider";
import { ensurePlotlyLoaded } from "@/lib/plotlyLoader";
import { DataHealthBadge } from "@/components/ui/DataHealthBadge";
import { LiveModelProvenanceBar } from "@/components/ui/LiveModelProvenanceBar";
import {
  apiGet,
  peekApiCache,
  prefetchCoreEndpoints,
  subscribeCacheInvalidation,
} from "@/lib/api";
import type { DataHealthStatus, ModuleId } from "@/components/ui/tokens";

interface NavItem {
  href: string;
  title: string;
  matchPaths: string[];
  icon: React.ComponentType<{ className?: string }>;
  aurora?: boolean;
  futureRoute?: boolean;
}

interface NavSection {
  id: string;
  label: string;
  items: NavItem[];
}

const NAV_SECTIONS: NavSection[] = [
  {
    id: "core",
    label: "هوش تصمیم‌یار هسته",
    items: [
      { href: "/", title: "نمای کلان اجرایی", matchPaths: ["/"], icon: LayoutDashboard },
      { href: "/briefing", title: "روایت ۵ پرده‌ای", matchPaths: ["/briefing"], icon: Film },
      { href: "/topology", title: "گراف تصمیم ۴حالته", matchPaths: ["/topology"], icon: Share2 },
      { href: "/network", title: "شبکه و ریزش", matchPaths: ["/network"], icon: Network },
      { href: "/demand", title: "بازیابی و تورم", matchPaths: ["/demand"], icon: PackageSearch },
      { href: "/forecast", title: "تقاضا و شبیه‌ساز", matchPaths: ["/forecast"], icon: CalendarClock },
      { href: "/optimizer", title: "بهینه‌ساز و باندل", matchPaths: ["/optimizer"], icon: SlidersHorizontal },
      { href: "/campaigns", title: "کمپین و سود مرکب", matchPaths: ["/campaigns"], icon: Megaphone },
    ],
  },
  {
    id: "defensibility",
    label: "اثبات، حافظه و ترند",
    items: [
      { href: "/experiments", title: "آزمایشگاه A/B", matchPaths: ["/experiments"], icon: FlaskConical },
      { href: "/decisions", title: "گراف تصمیم", matchPaths: ["/decisions"], icon: GitBranch },
      { href: "/trends", title: "سرور ترند خارجی", matchPaths: ["/trends"], icon: Radio },
    ],
  },
  {
    id: "ops",
    label: "داده، ایجنت و عملیات",
    items: [
      { href: "/analytics", title: "استودیوی تحلیل", matchPaths: ["/analytics"], icon: BarChart3 },
      { href: "/data-health", title: "سلامت داده و Retrain", matchPaths: ["/data-health"], icon: Database },
      { href: "/whisper", title: "ویسپر و MCP", matchPaths: ["/whisper"], icon: Mic, aurora: true },
      { href: "/settings/workflows", title: "کارتابل و اتوماسیون", matchPaths: ["/settings/workflows"], icon: BellRing },
    ],
  },
];

const PREFETCH_ROUTES = [
  "/",
  "/briefing",
  "/topology",
  "/network",
  "/demand",
  "/forecast",
  "/optimizer",
  "/campaigns",
  "/experiments",
  "/decisions",
  "/trends",
  "/analytics",
  "/data-health",
  "/whisper",
  "/settings/workflows",
];

interface IngestionSummary {
  dataset_name?: string;
  overall_score?: number;
  row_count?: number;
  module_readiness?: Record<string, string>;
}

let _shellPrefetchedOnce = false;

export interface AppShellProps {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
  activeModuleId?: ModuleId;
  showProvenanceBar?: boolean;
  filterBar?: React.ReactNode;
  onTriggerRetrain?: () => void;
  datasetName?: string;
  datasetRowCount?: number;
  children: React.ReactNode;
}

export function AppShell({
  title,
  subtitle,
  actions,
  activeModuleId,
  showProvenanceBar = false,
  filterBar,
  onTriggerRetrain,
  datasetName,
  datasetRowCount,
  children,
}: AppShellProps) {
  const pathname = usePathname();
  const router = useRouter();
  const { theme, toggleTheme } = useTheme();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );

  const showFloatingWhisper = pathname !== "/whisper" && pathname !== "/briefing";

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("sanjeh-sidebar-collapsed");
      if (saved === "true") setCollapsed(true);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    if (datasetName) return;
    let active = true;
    const loadIngestion = () => {
      apiGet<IngestionSummary>("/ingestion/health")
        .then((res) => {
          if (active) setIngestion(res);
        })
        .catch(() => {});
    };
    loadIngestion();
    const unsub = subscribeCacheInvalidation(loadIngestion);
    return () => {
      active = false;
      unsub();
    };
  }, [datasetName]);

  useEffect(() => {
    if (_shellPrefetchedOnce) return;
    _shellPrefetchedOnce = true;

    const runWarmup = () => {
      ensurePlotlyLoaded().catch(() => {});
      prefetchCoreEndpoints();
      PREFETCH_ROUTES.forEach((route, idx) => {
        window.setTimeout(() => {
          try {
            router.prefetch(route);
          } catch {
            /* ignore */
          }
        }, idx * 45);
      });
    };

    const win = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => void;
    };
    if (typeof win.requestIdleCallback === "function") {
      win.requestIdleCallback(runWarmup, { timeout: 400 });
    } else {
      window.setTimeout(runWarmup, 200);
    }
  }, [router]);

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("sanjeh-sidebar-collapsed", String(next));
      } catch {
        /* ignore */
      }
      return next;
    });
  };

  const resolvedDataset =
    datasetName ??
    (ingestion?.dataset_name
      ? ingestion.dataset_name.split("(")[0].trim()
      : "بنچمارک ایران ۳۶ماهه");

  const resolvedRowCount = datasetRowCount ?? ingestion?.row_count;
  const readinessValues = Object.values(ingestion?.module_readiness ?? {});
  const datasetHealthStatus: DataHealthStatus = readinessValues.includes("BLOCKED")
    ? "BLOCKED"
    : readinessValues.includes("DEGRADED")
      ? "DEGRADED"
      : "READY";

  const renderNavLinks = (isCollapsed: boolean, onSelect?: () => void) => (
    <nav
      data-nav-primary="true"
      aria-label="ناوبری اصلی پلتفرم سَنجه"
      className="flex-1 min-h-0 overflow-y-auto glass-scroll space-y-3 pe-0.5 pt-2"
    >
      {NAV_SECTIONS.map((section) => (
        <div key={section.id} className="space-y-1">
          {!isCollapsed && (
            <div className="px-2.5 pb-0.5 text-[9.5px] font-bold text-[var(--text-muted)] tracking-tight">
              {section.label}
            </div>
          )}
          <div className="space-y-0.5">
            {section.items.map((item) => {
              const active = item.matchPaths.includes(pathname);
              const Icon = item.icon;
              const toneCls = item.aurora
                ? active
                  ? "bg-[var(--brand-accent)] text-white shadow-sm"
                  : "liquid-pill border-[var(--brand-accent-border)] text-[var(--text-primary)] hover:bg-[var(--brand-accent-soft)]"
                : active
                  ? "bg-[var(--brand-accent)] text-white shadow-sm"
                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]";

              return (
                <Link
                  key={item.href}
                  href={item.href}
                  prefetch={item.futureRoute ? false : undefined}
                  onClick={onSelect}
                  title={item.title}
                  aria-current={active ? "page" : undefined}
                  data-nav-item="true"
                  className={`flex items-center ${
                    isCollapsed ? "justify-center px-2" : "justify-between px-2.5"
                  } gap-2 rounded-[var(--radius-md)] py-1.5 text-[11.5px] font-bold whitespace-nowrap transition-[background-color,color,border-color] duration-[var(--duration-fast)] ${toneCls}`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <Icon className="h-4 w-4 shrink-0" />
                    {!isCollapsed && <span className="truncate">{item.title}</span>}
                  </span>
                  {!isCollapsed && item.aurora && (
                    <Sparkles
                      className={`h-3.5 w-3.5 shrink-0 ${
                        active ? "text-white" : "text-[var(--brand-accent)]"
                      }`}
                    />
                  )}
                </Link>
              );
            })}
          </div>
        </div>
      ))}
    </nav>
  );

  return (
    <div className="aurora-canvas h-dvh w-screen overflow-hidden flex text-[var(--text-primary)]">
      {/* Slim Collapsible RTL Right Sidebar */}
      <aside
        style={{
          width: collapsed
            ? "var(--shell-sidebar-collapsed-w)"
            : "var(--shell-sidebar-w)",
        }}
        className="hidden lg:flex shrink-0 flex-col p-2.5 pe-0 transition-[width] duration-[var(--duration-base)] ease-[var(--ease-out)]"
      >
        <div className="liquid-glass h-full rounded-[var(--radius-xl)] px-2 py-2.5 flex flex-col justify-between overflow-hidden">
          <div className="flex flex-col min-h-0 flex-1">
            {/* Brand Header + Collapse Toggle */}
            <div className="flex items-center justify-between gap-1.5 px-1.5 pb-2.5 border-b border-[var(--border-hairline)] shrink-0">
              <Link href="/" className="flex items-center gap-2 min-w-0">
                <img
                  src="/sanjeh-logo.jpg"
                  alt="نشان سَنجه"
                  className="h-8 w-8 rounded-[10px] object-cover ring-1 ring-[var(--border-strong)] shrink-0"
                />
                {!collapsed && (
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[14.5px] font-black text-[var(--text-primary)]">
                        سَنجه
                      </span>
                      <span className="rounded-full bg-[var(--brand-accent-soft)] border border-[var(--brand-accent-border)] px-1.5 py-0.5 text-[9px] font-bold text-[var(--brand-accent)] tabular-num">
                        6.3
                      </span>
                    </div>
                    <p className="text-[9.5px] text-[var(--text-muted)] truncate">
                      هوش تصمیم‌یار پخش
                    </p>
                  </div>
                )}
              </Link>

              <button
                type="button"
                onClick={toggleCollapsed}
                aria-label={collapsed ? "باز کردن منوی کناری" : "جمع کردن منوی کناری"}
                title={collapsed ? "باز کردن منو" : "جمع کردن منو"}
                className="liquid-pill h-7 w-7 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] shrink-0 cursor-pointer transition-colors duration-[var(--duration-fast)]"
              >
                {collapsed ? (
                  <ChevronLeft className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
              </button>
            </div>

            {renderNavLinks(collapsed)}
          </div>

          {/* Mobile PWA Shortcut */}
          <div className="pt-2 border-t border-[var(--border-hairline)] shrink-0">
            <Link
              href="/app"
              title="نسخه موبایل PWA"
              className={`liquid-pill w-full rounded-[var(--radius-md)] py-2 flex items-center ${
                collapsed ? "justify-center px-2" : "justify-between px-2.5"
              } text-[11px] font-bold text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)] whitespace-nowrap`}
            >
              <span className="flex items-center gap-2">
                <Smartphone className="h-3.5 w-3.5 text-[var(--finance-ai)] shrink-0" />
                {!collapsed && <span>نسخه موبایل PWA</span>}
              </span>
              {!collapsed && <span className="h-2 w-2 rounded-full bg-[var(--finance-profit)]" />}
            </Link>
          </div>
        </div>
      </aside>

      {/* Main Bento Stage */}
      <div className="flex-1 min-w-0 h-full flex flex-col p-2.5 gap-2 overflow-hidden">
        {/* Top Floating Obsidian Glass Header */}
        <header className="liquid-glass min-h-[var(--shell-header-h)] shrink-0 rounded-[var(--radius-lg)] px-3.5 py-1.5 flex items-center justify-between gap-2">
          <div className="min-w-0 flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="باز کردن فهرست صفحات"
              className="lg:hidden liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-primary)] shrink-0 cursor-pointer"
            >
              <Menu className="h-4 w-4" />
            </button>
            <Link href="/" className="lg:hidden shrink-0">
              <img
                src="/sanjeh-logo.jpg"
                alt="نشان سَنجه"
                className="h-8 w-8 rounded-[10px] object-cover"
              />
            </Link>
            <div className="min-w-0">
              <h1 className="text-[13.5px] xl:text-[14px] font-extrabold text-[var(--text-primary)] truncate leading-tight">
                {title}
              </h1>
              {subtitle && (
                <p
                  className={`text-[10px] text-[var(--text-muted)] truncate leading-tight ${
                    actions ? "hidden 2xl:block" : "hidden sm:block"
                  }`}
                >
                  {subtitle}
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0 flex-wrap justify-end">
            {/* Active Dataset Pill */}
            <Link
              href="/data-health"
              title="جزئیات دیتاست فعال و سلامت داده"
              className="hidden md:inline-flex items-center gap-1.5 liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold text-[var(--text-secondary)] hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)] whitespace-nowrap"
            >
              <Database className="h-3 w-3 text-[var(--finance-ai)] shrink-0" />
              <span className="max-w-[140px] truncate">{resolvedDataset}</span>
              {typeof resolvedRowCount === "number" && (
                <span dir="ltr" className="tabular-num text-[10px] text-[var(--text-muted)]">
                  ({resolvedRowCount.toLocaleString("en-US")})
                </span>
              )}
              <DataHealthBadge
                status={datasetHealthStatus}
                score={ingestion?.overall_score}
                label=""
                className="!px-1.5 !py-0 !border-0 !bg-transparent"
              />
            </Link>

            {/* Quick ERP Upload */}
            <Link
              href="/data-health"
              className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold whitespace-nowrap inline-flex items-center gap-1.5 text-[var(--text-primary)] hover:border-[var(--finance-profit-border)] transition-colors duration-[var(--duration-fast)]"
            >
              <UploadCloud className="h-3.5 w-3.5 text-[var(--finance-profit)] shrink-0" />
              <span className="hidden sm:inline">آپلود ERP</span>
            </Link>

            {/* Quick Retrain Trigger */}
            {onTriggerRetrain ? (
              <button
                type="button"
                data-testid="header-retrain-trigger"
                onClick={onTriggerRetrain}
                className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold whitespace-nowrap inline-flex items-center gap-1.5 text-[var(--text-primary)] hover:border-[var(--finance-ai-border)] transition-colors duration-[var(--duration-fast)] cursor-pointer"
              >
                <RefreshCw className="h-3 w-3 text-[var(--finance-ai)] shrink-0" />
                <span className="hidden xl:inline">بازآموزش</span>
              </button>
            ) : (
              <Link
                href="/data-health?action=retrain"
                data-testid="header-retrain-trigger"
                className="liquid-pill rounded-full px-2.5 py-1 text-[10.5px] font-bold whitespace-nowrap inline-flex items-center gap-1.5 text-[var(--text-primary)] hover:border-[var(--finance-ai-border)] transition-colors duration-[var(--duration-fast)]"
              >
                <RefreshCw className="h-3 w-3 text-[var(--finance-ai)] shrink-0" />
                <span className="hidden xl:inline">بازآموزش</span>
              </Link>
            )}

            {/* Desktop <-> Mobile Preview Switch */}
            <div
              role="group"
              aria-label="تغییر نمای دسکتاپ و موبایل"
              className="hidden sm:inline-flex items-center rounded-full p-0.5 liquid-pill"
            >
              <span className="rounded-full px-2 py-0.5 text-[10px] font-bold bg-[var(--brand-accent)] text-white inline-flex items-center gap-1">
                <Monitor className="h-3 w-3" />
                <span className="hidden xl:inline">دسکتاپ</span>
              </span>
              <Link
                href="/app"
                title="پیش‌نمایش نسخه موبایل PWA"
                className="rounded-full px-2 py-0.5 text-[10px] font-bold text-[var(--text-muted)] hover:text-[var(--text-primary)] inline-flex items-center gap-1 transition-colors duration-[var(--duration-fast)]"
              >
                <Smartphone className="h-3 w-3" />
                <span className="hidden xl:inline">موبایل</span>
              </Link>
            </div>

            {actions}

            {/* Theme Toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              aria-label="تغییر تم تاریک و روشن"
              title={theme === "dark" ? "تغییر به تم روشن" : "تغییر به تم تاریک"}
              className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)] cursor-pointer shrink-0"
            >
              {theme === "dark" ? (
                <Sun className="h-3.5 w-3.5 text-[var(--finance-warning)]" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
              )}
            </button>
          </div>
        </header>

        {filterBar}
        {showProvenanceBar && <LiveModelProvenanceBar moduleId={activeModuleId} />}

        {/* Main Content Area */}
        <main className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden glass-scroll flex flex-col pe-0.5">
          {children}
        </main>
      </div>

      {/* Mobile Navigation Drawer (< lg) */}
      {mobileMenuOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="فهرست صفحات سَنجه"
          className="fixed inset-0 z-[var(--z-drawer)] lg:hidden flex justify-start bg-black/55 backdrop-blur-xs"
          onClick={() => setMobileMenuOpen(false)}
        >
          <aside
            className="sanjeh-drawer-panel liquid-glass-elevated h-full w-72 p-3 flex flex-col justify-between border-e border-[var(--border-strong)]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-2.5 border-b border-[var(--border-hairline)]">
              <div className="flex items-center gap-2">
                <img
                  src="/sanjeh-logo.jpg"
                  alt="نشان سَنجه"
                  className="h-8 w-8 rounded-[10px] object-cover"
                />
                <span className="text-[14px] font-black text-[var(--text-primary)]">
                  سَنجه ۶.۳
                </span>
              </div>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="بستن منو"
                className="liquid-pill h-8 w-8 rounded-full flex items-center justify-center text-[var(--text-muted)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {renderNavLinks(false, () => setMobileMenuOpen(false))}
          </aside>
        </div>
      )}

      {/* Compact Circular Glowing Liquid Glass Whisper Launcher */}
      {showFloatingWhisper && (
        <Link
          href="/whisper"
          title="دستیار صوتی ویسپر"
          aria-label="دستیار صوتی ویسپر"
          className="fixed bottom-2.5 end-2.5 z-[var(--z-floating)] liquid-glass-elevated h-10 w-10 rounded-full flex items-center justify-center hover:scale-[1.06] transition-transform duration-[var(--duration-fast)] ring-1 ring-[var(--brand-accent-border)]"
        >
          <img
            src="/sanjeh-logo.jpg"
            alt="ویسپر سَنجه"
            className="h-7 w-7 rounded-full object-cover"
          />
          <span className="absolute -top-0.5 -start-0.5 flex h-2.5 w-2.5">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[var(--brand-accent)] opacity-75" />
            <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-[var(--brand-accent)] ring-1 ring-white/80" />
          </span>
        </Link>
      )}
    </div>
  );
}
