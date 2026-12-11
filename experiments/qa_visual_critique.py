"""Playwright Visual Critique & RTL/Theme QA Suite for SANJEH v5.5."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

WEB_BASE = "http://127.0.0.1:3001"
API_BASE = "http://127.0.0.1:8001"
SHOT_DIR = Path(__file__).resolve().parent / "qa_screenshots"

DESKTOP_ROUTES = [
    ("/", "desktop_home"),
    ("/analytics", "desktop_analytics"),
    ("/network", "desktop_network"),
    ("/demand", "desktop_demand"),
    ("/forecast", "desktop_forecast"),
    ("/campaigns", "desktop_campaigns"),
    ("/optimizer", "desktop_optimizer"),
    ("/topology", "desktop_topology"),
    ("/briefing", "desktop_briefing"),
    ("/whisper", "desktop_whisper"),
    ("/data-health", "desktop_data_health"),
]

MOBILE_ROUTES = [
    ("/app", "mobile_app"),
    ("/app/graph", "mobile_graph"),
    ("/app/analytics", "mobile_analytics"),
    ("/app/churn", "mobile_churn"),
    ("/app/simulator", "mobile_simulator"),
    ("/app/whisper", "mobile_whisper"),
]

CAPTURE_SCREENSHOT_KEYS = {
    ("desktop_home", "light"),
    ("desktop_home", "dark"),
    ("desktop_analytics", "dark"),
    ("desktop_forecast", "light"),
    ("desktop_optimizer", "light"),
    ("desktop_topology", "dark"),
    ("mobile_app", "dark"),
    ("mobile_churn", "light"),
}


def run_qa(round_num: int = 1) -> int:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"round": round_num, "checks": [], "failures": []}
    failures: list[str] = []

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True, channel="chrome")
        except Exception:
            browser = p.chromium.launch(headless=True, channel="msedge")

        # Desktop 1440x900 Light & Dark
        for theme in ("light", "dark"):
            context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa-IR")
            page = context.new_page()
            console_errs: list[str] = []
            page_errs: list[str] = []
            http_errs: list[str] = []

            page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errs.append(str(err)))
            page.on("response", lambda res: http_errs.append(f"{res.status} {res.url}") if res.status >= 400 and "favicon" not in res.url else None)

            # Set theme via localStorage + .dark class before visiting pages
            page.goto(f"{WEB_BASE}/", wait_until="networkidle", timeout=30000)
            page.evaluate(f"() => {{ localStorage.setItem('sanjeh-theme', '{theme}'); document.documentElement.classList.toggle('dark', {'true' if theme == 'dark' else 'false'}); }}")

            for route, key in DESKTOP_ROUTES:
                console_errs.clear()
                page_errs.clear()
                http_errs.clear()

                resp = page.goto(f"{WEB_BASE}{route}", wait_until="networkidle", timeout=30000)
                page.evaluate(f"() => document.documentElement.classList.toggle('dark', {'true' if theme == 'dark' else 'false'})")
                page.wait_for_timeout(1200)

                diag = page.evaluate(
                    """() => {
                        const doc = document.documentElement;
                        const dir = doc.getAttribute('dir');
                        const lang = doc.getAttribute('lang');
                        const overflow = doc.scrollWidth - window.innerWidth;
                        const modebars = Array.from(document.querySelectorAll('.modebar, .js-plotly-plot .modebar'));
                        const visibleModebars = modebars.filter(el => {
                            const cs = getComputedStyle(el);
                            return cs.display !== 'none' && cs.visibility !== 'hidden' && cs.opacity !== '0' && el.getBoundingClientRect().width > 0;
                        }).length;
                        const bodyLen = (document.body.innerText || '').trim().length;
                        return { dir, lang, overflow, visibleModebars, bodyLen };
                    }"""
                )

                ok = (
                    resp is not None
                    and resp.status == 200
                    and len(console_errs) == 0
                    and len(page_errs) == 0
                    and len(http_errs) == 0
                    and diag["dir"] == "rtl"
                    and diag["lang"] == "fa"
                    and diag["overflow"] <= 2
                    and diag["visibleModebars"] == 0
                    and diag["bodyLen"] > 40
                )
                entry = {
                    "viewport": "desktop",
                    "theme": theme,
                    "route": route,
                    "status": resp.status if resp else 0,
                    "ok": ok,
                    "console_errors": list(console_errs),
                    "page_errors": list(page_errs),
                    "http_errors": list(http_errs),
                    **diag,
                }
                report["checks"].append(entry)  # type: ignore[attr-defined]
                if not ok:
                    failures.append(f"desktop {theme} {route}: {entry}")

                if (key, theme) in CAPTURE_SCREENSHOT_KEYS:
                    page.screenshot(path=str(SHOT_DIR / f"{key}_{theme}.png"), full_page=False)

            # Verify live Light <-> Dark toggle on '/'
            if theme == "light":
                page.goto(f"{WEB_BASE}/", wait_until="networkidle", timeout=30000)
                btn = page.locator("button[aria-label*='تم']").first
                if btn.count() > 0:
                    before = page.evaluate("() => document.documentElement.classList.contains('dark')")
                    btn.click()
                    page.wait_for_timeout(350)
                    after = page.evaluate("() => document.documentElement.classList.contains('dark')")
                    if before == after:
                        failures.append(f"Theme toggle failed: stayed dark={before}")
                else:
                    failures.append("Theme toggle button not found on /")

            context.close()

        # Dash mounted app Light & Dark
        for theme in ("light", "dark"):
            context = browser.new_context(viewport={"width": 1280, "height": 820}, locale="fa-IR")
            page = context.new_page()
            console_errs, page_errs, http_errs = [], [], []
            page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errs.append(str(err)))
            page.on("response", lambda res: http_errs.append(f"{res.status} {res.url}") if res.status >= 400 and "favicon" not in res.url else None)

            resp = page.goto(f"{API_BASE}/dash/?theme={theme}", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1800)
            diag = page.evaluate(
                """() => {
                    const modebars = Array.from(document.querySelectorAll('.modebar'));
                    const visibleModebars = modebars.filter(el => {
                        const cs = getComputedStyle(el);
                        return cs.display !== 'none' && cs.visibility !== 'hidden' && el.getBoundingClientRect().width > 0;
                    }).length;
                    return {
                        dataTheme: document.documentElement.getAttribute('data-theme'),
                        visibleModebars,
                        bodyLen: (document.body.innerText || '').trim().length,
                    };
                }"""
            )
            ok = resp is not None and resp.status == 200 and len(console_errs) == 0 and len(page_errs) == 0 and len(http_errs) == 0 and diag["visibleModebars"] == 0 and diag["bodyLen"] > 20
            report["checks"].append({"viewport": "dash", "theme": theme, "route": f"/dash/?theme={theme}", "ok": ok, **diag, "console_errors": console_errs, "http_errors": http_errs})  # type: ignore[attr-defined]
            if not ok:
                failures.append(f"dash {theme}: {diag} errs={console_errs + page_errs + http_errs}")
            page.screenshot(path=str(SHOT_DIR / f"dash_{theme}.png"), full_page=False)
            context.close()

        # Mobile 390x844 Light & Dark
        for theme in ("light", "dark"):
            context = browser.new_context(viewport={"width": 390, "height": 844}, locale="fa-IR")
            page = context.new_page()
            console_errs, page_errs, http_errs = [], [], []
            page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errs.append(str(err)))
            page.on("response", lambda res: http_errs.append(f"{res.status} {res.url}") if res.status >= 400 and "favicon" not in res.url else None)

            page.goto(f"{WEB_BASE}/app", wait_until="networkidle", timeout=30000)
            page.evaluate(f"() => {{ localStorage.setItem('sanjeh-theme', '{theme}'); document.documentElement.setAttribute('data-theme', '{theme}'); }}")

            for route, key in MOBILE_ROUTES:
                console_errs.clear()
                page_errs.clear()
                http_errs.clear()
                resp = page.goto(f"{WEB_BASE}{route}", wait_until="networkidle", timeout=30000)
                page.evaluate(f"() => document.documentElement.setAttribute('data-theme', '{theme}')")
                page.wait_for_timeout(900)
                diag = page.evaluate(
                    """() => {
                        const doc = document.documentElement;
                        return {
                            dir: doc.getAttribute('dir'),
                            lang: doc.getAttribute('lang'),
                            overflow: doc.scrollWidth - window.innerWidth,
                            bodyLen: (document.body.innerText || '').trim().length,
                        };
                    }"""
                )
                ok = resp is not None and resp.status == 200 and len(console_errs) == 0 and len(page_errs) == 0 and len(http_errs) == 0 and diag["dir"] == "rtl" and diag["lang"] == "fa" and diag["overflow"] <= 2 and diag["bodyLen"] > 30
                entry = {"viewport": "mobile", "theme": theme, "route": route, "ok": ok, **diag, "console_errors": list(console_errs), "http_errors": list(http_errs)}
                report["checks"].append(entry)  # type: ignore[attr-defined]
                if not ok:
                    failures.append(f"mobile {theme} {route}: {entry}")
                if (key, theme) in CAPTURE_SCREENSHOT_KEYS:
                    page.screenshot(path=str(SHOT_DIR / f"{key}_{theme}.png"), full_page=False)
            context.close()

        browser.close()

    report["failures"] = failures
    report_path = SHOT_DIR / f"qa_report_r{round_num}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(report["checks"])  # type: ignore[arg-type]
    passed = total - len(failures)
    print(f"[Playwright Visual QA Round {round_num}] {passed}/{total} checks PASSED | {len(failures)} failures")
    for f in failures:
        print("  FAIL:", f[:220])
    return 0 if not failures else 1


if __name__ == "__main__":
    rnd = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    raise SystemExit(run_qa(rnd))
