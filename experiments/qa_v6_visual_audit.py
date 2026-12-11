"""Holistic Playwright Visual & Zero-Scroll QA Audit for SANJEH v6.0."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

WEB_BASE = "http://127.0.0.1:3001"
API_BASE = "http://127.0.0.1:8001"
OUT_DIR = Path(__file__).resolve().parent / "qa_screenshots_v6"
REPORT_PATH = Path(__file__).resolve().parent / "qa_v6_report.json"

DESKTOP_ROUTES = [
    ("home", "/"),
    ("briefing", "/briefing"),
    ("topology", "/topology"),
    ("network", "/network"),
    ("demand", "/demand"),
    ("forecast", "/forecast"),
    ("campaigns", "/campaigns"),
    ("optimizer", "/optimizer"),
    ("analytics", "/analytics"),
    ("data_health", "/data-health"),
    ("whisper", "/whisper"),
]

MOBILE_ROUTES = [
    ("m_pulse", "/app"),
    ("m_graph", "/app/graph"),
    ("m_churn", "/app/churn"),
    ("m_simulator", "/app/simulator"),
    ("m_analytics", "/app/analytics"),
    ("m_whisper", "/app/whisper"),
]


def _set_theme(page: Any, target_theme: str) -> str:
    """Ensure document theme matches target ('light' or 'dark') using ThemeProvider toggle."""
    cur = page.evaluate("document.documentElement.classList.contains('dark') ? 'dark' : 'light'")
    if cur != target_theme:
        btn = page.locator("button[aria-label*='تم']").first
        if btn.count() > 0:
            btn.click()
            page.wait_for_timeout(450)
    return page.evaluate("document.documentElement.classList.contains('dark') ? 'dark' : 'light'")


def _audit_desktop_viewport(browser: Any, width: int, height: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    ctx = browser.new_context(viewport={"width": width, "height": height}, locale="fa-IR")
    page = ctx.new_page()

    for theme in ("dark", "light"):
        for slug, route in DESKTOP_ROUTES:
            console_errs: list[str] = []
            page_errs: list[str] = []
            http_errs: list[str] = []

            def _on_console(msg):
                if msg.type == "error":
                    console_errs.append(msg.text)

            def _on_pageerr(err):
                page_errs.append(str(err))

            def _on_resp(resp):
                if resp.status >= 400 and not resp.url.endswith("favicon.ico"):
                    http_errs.append(f"{resp.status} {resp.url}")

            page.on("console", _on_console)
            page.on("pageerror", _on_pageerr)
            page.on("response", _on_resp)

            page.goto(f"{WEB_BASE}{route}", wait_until="networkidle", timeout=35000)
            page.wait_for_timeout(1200)
            actual_theme = _set_theme(page, theme)
            page.wait_for_timeout(700)

            metrics = page.evaluate(
                """() => {
                    const doc = document.documentElement;
                    const modebars = Array.from(document.querySelectorAll('.modebar, .modebar-container'))
                        .filter(el => {
                            const s = getComputedStyle(el);
                            return s.display !== 'none' && s.visibility !== 'hidden' && el.getBoundingClientRect().width > 0;
                        }).length;
                    const primaryLinks = Array.from(document.querySelectorAll('nav[data-nav-primary] a[data-nav-item]'));
                    const asideLinks = Array.from(document.querySelectorAll('aside nav a'));
                    const navWrapCount = primaryLinks.filter(a => {
                        const r = a.getBoundingClientRect();
                        return r.height > 44;
                    }).length;
                    return {
                        dir: doc.getAttribute('dir'),
                        lang: doc.getAttribute('lang'),
                        innerWidth: window.innerWidth,
                        scrollWidth: doc.scrollWidth,
                        innerHeight: window.innerHeight,
                        scrollHeight: doc.scrollHeight,
                        visibleModebars: modebars,
                        plotCount: document.querySelectorAll('.js-plotly-plot').length,
                        navItemCount: primaryLinks.length,
                        asideNavCount: asideLinks.length,
                        navWrapCount: navWrapCount,
                    };
                }"""
            )

            shot = OUT_DIR / f"desktop_{slug}_{width}x{height}_{actual_theme}.png"
            page.screenshot(path=str(shot), full_page=False)

            page.remove_listener("console", _on_console)
            page.remove_listener("pageerror", _on_pageerr)
            page.remove_listener("response", _on_resp)

            v_ok = metrics["scrollHeight"] <= metrics["innerHeight"] + 2
            h_ok = metrics["scrollWidth"] <= metrics["innerWidth"] + 2
            nav_ok = (
                metrics["navItemCount"] == 7
                and metrics["asideNavCount"] == 7
                and metrics["navWrapCount"] == 0
            )
            passed = (
                v_ok
                and h_ok
                and nav_ok
                and metrics["dir"] == "rtl"
                and metrics["lang"] == "fa"
                and metrics["visibleModebars"] == 0
                and len(console_errs) == 0
                and len(page_errs) == 0
                and len(http_errs) == 0
            )
            records.append(
                {
                    "kind": "desktop",
                    "route": route,
                    "viewport": f"{width}x{height}",
                    "theme": actual_theme,
                    "passed": passed,
                    "v_scroll_ok": v_ok,
                    "h_overflow_ok": h_ok,
                    "nav_ok": nav_ok,
                    "metrics": metrics,
                    "console_errors": console_errs,
                    "page_errors": page_errs,
                    "http_errors": http_errs,
                    "screenshot": str(shot),
                }
            )
    ctx.close()
    return records


def _audit_dash(browser: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa-IR")
    page = ctx.new_page()
    for theme in ("dark", "light"):
        console_errs: list[str] = []
        page_errs: list[str] = []
        http_errs: list[str] = []

        def _on_console(msg):
            if msg.type == "error":
                console_errs.append(msg.text)

        def _on_pageerr(err):
            page_errs.append(str(err))

        def _on_resp(resp):
            if resp.status >= 400 and not resp.url.endswith("favicon.ico"):
                http_errs.append(f"{resp.status} {resp.url}")

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerr)
        page.on("response", _on_resp)

        page.goto(f"{API_BASE}/dash/?theme={theme}", wait_until="networkidle", timeout=35000)
        page.wait_for_timeout(1600)
        metrics = page.evaluate(
            """() => ({
                innerWidth: window.innerWidth,
                scrollWidth: document.documentElement.scrollWidth,
                plotCount: document.querySelectorAll('.js-plotly-plot').length,
            })"""
        )
        shot = OUT_DIR / f"dash_{theme}_1440x900.png"
        page.screenshot(path=str(shot), full_page=False)

        page.remove_listener("console", _on_console)
        page.remove_listener("pageerror", _on_pageerr)
        page.remove_listener("response", _on_resp)

        passed = (
            metrics["scrollWidth"] <= metrics["innerWidth"] + 2
            and len(console_errs) == 0
            and len(page_errs) == 0
            and len(http_errs) == 0
        )
        records.append(
            {
                "kind": "dash",
                "route": f"/dash/?theme={theme}",
                "viewport": "1440x900",
                "theme": theme,
                "passed": passed,
                "metrics": metrics,
                "console_errors": console_errs,
                "page_errors": page_errs,
                "http_errors": http_errs,
                "screenshot": str(shot),
            }
        )
    ctx.close()
    return records


def _audit_mobile(browser: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    ctx = browser.new_context(
        viewport={"width": 390, "height": 844},
        is_mobile=True,
        has_touch=True,
        locale="fa-IR",
    )
    page = ctx.new_page()
    for theme in ("dark", "light"):
        for slug, route in MOBILE_ROUTES:
            console_errs: list[str] = []
            page_errs: list[str] = []
            http_errs: list[str] = []

            def _on_console(msg):
                if msg.type == "error":
                    console_errs.append(msg.text)

            def _on_pageerr(err):
                page_errs.append(str(err))

            def _on_resp(resp):
                if resp.status >= 400 and not resp.url.endswith("favicon.ico"):
                    http_errs.append(f"{resp.status} {resp.url}")

            page.on("console", _on_console)
            page.on("pageerror", _on_pageerr)
            page.on("response", _on_resp)

            page.goto(f"{WEB_BASE}{route}", wait_until="networkidle", timeout=35000)
            page.wait_for_timeout(1100)
            actual_theme = _set_theme(page, theme)
            page.wait_for_timeout(600)

            metrics = page.evaluate(
                """() => {
                    const navLinks = Array.from(document.querySelectorAll('nav a'));
                    const minTapH = navLinks.length
                        ? Math.min(...navLinks.map(a => a.getBoundingClientRect().height))
                        : 44;
                    return {
                        innerWidth: window.innerWidth,
                        scrollWidth: document.documentElement.scrollWidth,
                        minNavTapHeight: minTapH,
                    };
                }"""
            )
            shot = OUT_DIR / f"mobile_{slug}_390x844_{actual_theme}.png"
            page.screenshot(path=str(shot), full_page=False)

            page.remove_listener("console", _on_console)
            page.remove_listener("pageerror", _on_pageerr)
            page.remove_listener("response", _on_resp)

            h_ok = metrics["scrollWidth"] <= metrics["innerWidth"] + 2
            tap_ok = metrics["minNavTapHeight"] >= 44
            passed = (
                h_ok
                and tap_ok
                and len(console_errs) == 0
                and len(page_errs) == 0
                and len(http_errs) == 0
            )
            records.append(
                {
                    "kind": "mobile",
                    "route": route,
                    "viewport": "390x844",
                    "theme": actual_theme,
                    "passed": passed,
                    "h_overflow_ok": h_ok,
                    "tap_ok": tap_ok,
                    "metrics": metrics,
                    "console_errors": console_errs,
                    "page_errors": page_errs,
                    "http_errors": http_errs,
                    "screenshot": str(shot),
                }
            )
    ctx.close()
    return records


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        all_records.extend(_audit_desktop_viewport(browser, 1440, 900))
        all_records.extend(_audit_desktop_viewport(browser, 1366, 768))
        all_records.extend(_audit_dash(browser))
        all_records.extend(_audit_mobile(browser))
        browser.close()

    total = len(all_records)
    passed = sum(1 for r in all_records if r["passed"])
    failed = [r for r in all_records if not r["passed"]]
    report = {
        "total_checks": total,
        "passed": passed,
        "failed_count": len(failed),
        "failed": failed,
        "records": all_records,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"QA_V6_SUMMARY: {passed}/{total} passed, {len(failed)} failed.")
    for f in failed:
        print(
            "  FAIL:",
            f["kind"],
            f["route"],
            f["viewport"],
            f["theme"],
            "metrics=",
            f.get("metrics"),
            "http=",
            f.get("http_errors"),
            "console=",
            f.get("console_errors"),
            "page=",
            f.get("page_errors"),
        )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
