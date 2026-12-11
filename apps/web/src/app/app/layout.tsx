"use client";

import React, { useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Mic,
  Monitor,
  Moon,
  Share2,
  SlidersHorizontal,
  Sun,
  UserX,
} from "lucide-react";
import { useTheme } from "@/components/ui/ThemeProvider";
import { ensurePlotlyLoaded } from "@/lib/plotlyLoader";
import { prefetchCoreEndpoints } from "@/lib/api";

const MOBILE_TABS = [
  { href: "/app", label: "نبض", icon: Activity },
  { href: "/app/graph", label: "شبکه", icon: Share2 },
  { href: "/app/churn", label: "ریزش", icon: UserX },
  { href: "/app/simulator", label: "شبیه‌ساز", icon: SlidersHorizontal },
  { href: "/app/whisper", label: "ویسپر", icon: Mic },
];

export default function MobileAppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();

  useEffect(() => {
    ensurePlotlyLoaded().catch(() => {});
    prefetchCoreEndpoints();
  }, []);

  return (
    <div className="aurora-canvas min-h-dvh w-full flex flex-col items-center overflow-x-hidden text-[var(--text-primary)]">
      <div className="w-full max-w-[430px] min-h-dvh flex flex-col px-3 pt-2.5 pb-28 min-w-0">
        {/* Compact iOS Floating Obsidian Glass Header */}
        <header className="liquid-glass rounded-[var(--card-radius)] px-3 py-2 flex items-center justify-between gap-2 mb-3 sticky top-2 z-30">
          <Link href="/app" className="flex items-center gap-2 min-w-0">
            <img
              src="/sanjeh-logo.jpg"
              alt="نشان سَنجه"
              className="h-8 w-8 rounded-[10px] object-cover ring-1 ring-[var(--border-strong)] shrink-0"
            />
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="text-[13.5px] font-black leading-tight truncate">
                  سَنجه موبایل
                </span>
                <span className="h-2 w-2 rounded-full bg-[var(--finance-profit)] shrink-0" />
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)] truncate">
                همراه مدیران پخش ۶.۳
              </div>
            </div>
          </Link>

          <div className="flex items-center gap-1.5 shrink-0">
            <Link
              href="/app/analytics"
              className={`liquid-pill min-h-[44px] rounded-full px-3 inline-flex items-center gap-1 text-[10.5px] font-bold transition-colors duration-[var(--duration-fast)] ${
                pathname === "/app/analytics"
                  ? "border-[var(--brand-accent-border)] text-[var(--brand-accent)]"
                  : "text-[var(--text-primary)]"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              <span>گزارش</span>
            </Link>
            <Link
              href="/"
              aria-label="نسخه دسکتاپ"
              title="بازگشت به دسکتاپ"
              className="liquid-pill h-[44px] w-[44px] rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors duration-[var(--duration-fast)]"
            >
              <Monitor className="h-4 w-4" />
            </Link>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label="تغییر تم تاریک و روشن"
              className="liquid-pill h-[44px] w-[44px] rounded-full flex items-center justify-center cursor-pointer transition-colors duration-[var(--duration-fast)]"
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4 text-[var(--finance-warning)]" />
              ) : (
                <Moon className="h-4 w-4 text-[var(--finance-ai)]" />
              )}
            </button>
          </div>
        </header>

        {/* Mobile Scrollable Feed */}
        <main className="flex-1 flex flex-col gap-3 min-w-0">{children}</main>
      </div>

      {/* Floating iOS 5-Tab Frosted Pill Dock (>= 44px touch targets) */}
      <div className="fixed bottom-3 inset-x-0 z-40 px-3 flex justify-center pointer-events-none">
        <nav
          aria-label="ناوبری موبایل سَنجه"
          className="pointer-events-auto liquid-glass-elevated w-full max-w-[406px] rounded-full p-1.5 grid grid-cols-5 gap-1"
        >
          {MOBILE_TABS.map((t) => {
            const active = pathname === t.href;
            const Icon = t.icon;
            return (
              <Link
                key={t.href}
                href={t.href}
                aria-current={active ? "page" : undefined}
                className={`min-h-[46px] rounded-full flex flex-col items-center justify-center gap-0.5 text-[10px] font-bold transition-[background-color,color] duration-[var(--duration-fast)] ${
                  active
                    ? "bg-[var(--brand-accent)] text-white shadow-sm"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{t.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>
    </div>
  );
}
