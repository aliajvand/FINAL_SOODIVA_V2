"""P10 Full-Stack Live Playwright E2E Verification Script (FastAPI 127.0.0.1:8000 <-> Next.js 127.0.0.1:3000)."""
from __future__ import annotations

import json
import pathlib
import sys
import time
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

BASE_WEB = "http://127.0.0.1:3000"
WEB_ROUTES = [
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
]
MOBILE_ROUTES = [
    "/app",
    "/app/analytics",
    "/app/churn",
    "/app/graph",
    "/app/simulator",
    "/app/whisper",
]

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


def _is_external(url: str) -> bool:
    if url.startswith(("data:", "blob:", "about:")):
        return False
    parsed = urlparse(url)
    return parsed.hostname not in ALLOWED_HOSTS


def _launch_browser(p):
    import os

    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        pathlib.Path(local) / "ms-playwright" / "chromium_headless_shell-1243" / "chrome-headless-shell-win64" / "chrome-headless-shell.exe",
        pathlib.Path(local) / "ms-playwright" / "chromium-1243" / "chrome-win64" / "chrome.exe",
    ]
    for exe in candidates:
        if exe.exists():
            return p.chromium.launch(headless=True, executable_path=str(exe))
    return p.chromium.launch(headless=True, channel="chrome")


def main() -> int:
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    external_reqs: list[str] = []
    overflows: list[str] = []

    with sync_playwright() as p:
        browser = _launch_browser(p)

        # 1. Desktop Web Routes (1440x900)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa-IR")
        page = ctx.new_page()

        def attach_listeners(pg, label_fn):
            pg.on(
                "console",
                lambda msg: console_errors.append(f"[{label_fn()}] console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            pg.on("pageerror", lambda err: page_errors.append(f"[{label_fn()}] pageerror: {err}"))
            pg.on(
                "request",
                lambda req: external_reqs.append(f"[{label_fn()}] external: {req.url}")
                if _is_external(req.url)
                else None,
            )
            pg.on(
                "response",
                lambda res: http_errors.append(f"[{label_fn()}] HTTP {res.status}: {res.url}")
                if res.status >= 400
                else None,
            )

        current_route = {"r": "init"}
        attach_listeners(page, lambda: current_route["r"])

        for route in WEB_ROUTES:
            current_route["r"] = route
            page.goto(f"{BASE_WEB}{route}", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(450)
            overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2"
            )
            if overflow:
                overflows.append(f"desktop:{route}")
            # Verify LiveModelProvenanceBar shows 55/55 on analytical pages
            body_text = page.locator("body").inner_text()
            if "55/55" not in body_text:
                raise AssertionError(f"[{route}] Expected live 55/55 anti-leakage badge in LiveModelProvenanceBar")

        # 2. Journey 1: GlobalFilterBar live filtering on /demand
        current_route["r"] = "/demand#filter-journey"
        page.goto(f"{BASE_WEB}/demand", wait_until="networkidle", timeout=30000)
        page.wait_for_selector('[data-testid="filtered-row-count"]', timeout=10000)
        before_txt = page.locator('[data-testid="filtered-row-count"]').inner_text()
        with page.expect_response(
            lambda r: "/api/v1/demand/censored" in r.url and "region=TEHRAN" in r.url and r.status == 200,
            timeout=10000,
        ):
            page.locator('select[aria-label="انتخاب منطقه"]').select_option("TEHRAN")
        page.wait_for_timeout(350)
        after_txt = page.locator('[data-testid="filtered-row-count"]').inner_text()
        assert before_txt != after_txt, f"Expected filtered_row_count to change, stayed: {before_txt}"
        print(f"[PASS] GlobalFilterBar /demand: {before_txt} -> {after_txt}")

        # 3. Journey 2: /forecast horizons (7d -> 180d -> 365d) + What-If slider (<500ms)
        current_route["r"] = "/forecast#adaptive-journey"
        page.goto(f"{BASE_WEB}/forecast", wait_until="networkidle", timeout=30000)
        for btn_label, expected_h in [("۷ روزه", 7), ("۱۸۰ روزه (۶ ماه)", 180), ("۳۶۵ روزه (۱۲ ماه)", 365)]:
            with page.expect_response(
                lambda r, h=expected_h: "/api/v1/forecast/adaptive" in r.url
                and r.status == 200
                and f'"horizon_days":{h}' in (r.request.post_data or "").replace(" ", ""),
                timeout=10000,
            ) as resp_info:
                page.get_by_role("tab", name=btn_label).click()
            payload = resp_info.value.json()
            assert len(payload["series"]) == expected_h
            assert payload["latency_ms"] < 500.0, f"Latency {payload['latency_ms']}ms >= 500ms"

        # Adjust What-If slider preset (+12%)
        with page.expect_response(
            lambda r: "/api/v1/forecast/what-if" in r.url and r.status == 200,
            timeout=10000,
        ) as wi_info:
            page.get_by_role("button", name="+12%").click()
        wi_payload = wi_info.value.json()
        assert wi_payload["latency_ms"] < 500.0
        print(f"[PASS] /forecast adaptive (7/180/365d) + What-If latency={wi_payload['latency_ms']}ms < 500ms")

        # 4. Journey 3: /topology Mode 4 (demand_transference -> M9)
        current_route["r"] = "/topology#mode4"
        page.goto(f"{BASE_WEB}/topology", wait_until="networkidle", timeout=30000)
        with page.expect_response(
            lambda r: "/api/v1/topology/graph" in r.url and "mode=demand_transference" in r.url and r.status == 200,
            timeout=10000,
        ) as topo_info:
            page.get_by_role("tab", name="۴. انتقال تقاضا (M9)").click()
        topo_data = topo_info.value.json()
        assert len(topo_data.get("transference_edges", [])) > 0
        page.wait_for_timeout(400)
        assert "100%" in page.locator("body").inner_text() and "موتور چراگرایی انتقال تقاضا" in page.locator("body").inner_text()
        print(f"[PASS] /topology Mode 4 live M9 edges={len(topo_data['transference_edges'])} + WhyAttributionBar")

        # 5. Journey 4: /decisions Create + Reload Persistence Round-Trip
        current_route["r"] = "/decisions#create-persist"
        page.goto(f"{BASE_WEB}/decisions", wait_until="networkidle", timeout=30000)
        unique_rationale = f"تایید E2E پایش حاشیه سود {int(time.time())}"
        page.get_by_role("button", name="ثبت تصمیم جدید").click()
        page.locator("textarea").fill(unique_rationale)
        with page.expect_response(
            lambda r: "/api/v1/decisions" in r.url and r.request.method == "POST" and r.status == 200,
            timeout=10000,
        ) as dec_info:
            page.get_by_role("button", name="ثبت در گراف تصمیم").click()
        created_dec_id = dec_info.value.json()["decision_id"]
        page.wait_for_timeout(400)
        assert unique_rationale in page.locator("body").inner_text()

        # Reload and confirm it survives from FastAPI repo
        page.reload(wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(400)
        assert unique_rationale in page.locator("body").inner_text()
        print(f"[PASS] /decisions POST + reload persistence verified ({created_dec_id})")

        # 6. Journey 5: /whisper Zero-LLM-Math live trace
        current_route["r"] = "/whisper#chat"
        page.goto(f"{BASE_WEB}/whisper", wait_until="networkidle", timeout=30000)
        with page.expect_response(
            lambda r: "/api/v1/whisper/chat" in r.url and r.status == 200,
            timeout=10000,
        ) as wh_info:
            page.get_by_role("button", name="سود خالص چیدمان پیشنهادی سبد چقدر است؟").click()
        wh_data = wh_info.value.json()
        assert wh_data.get("zero_llm_math_verified") is True
        assert len(wh_data.get("agent_trace", [])) >= 2
        print("[PASS] /whisper Zero-LLM-Math trace verified")

        # 7. Mobile PWA Routes (390x844)
        m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, locale="fa-IR")
        m_page = m_ctx.new_page()
        attach_listeners(m_page, lambda: current_route["r"])
        mobile_ok_urls: list[str] = []
        m_page.on("response", lambda r: mobile_ok_urls.append(r.url) if r.status == 200 else None)

        for route in MOBILE_ROUTES:
            current_route["r"] = route
            m_page.goto(f"{BASE_WEB}{route}", wait_until="networkidle", timeout=30000)
            m_page.wait_for_timeout(400)
            overflow = m_page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth + 2"
            )
            if overflow:
                overflows.append(f"mobile:{route}")

        # Test mobile /app/graph Mode M9 toggle
        current_route["r"] = "/app/graph#m9"
        m_page.goto(f"{BASE_WEB}/app/graph", wait_until="networkidle", timeout=30000)
        m_page.get_by_role("tab", name="انتقال تقاضا (M9)").click()
        m_page.wait_for_timeout(450)
        m_body = m_page.locator("body").inner_text()
        assert "کریدورهای فعال انتقال تقاضا (M9)" in m_body
        assert "100%" in m_body
        assert any("mode=demand_transference" in u for u in mobile_ok_urls)
        print("[PASS] Mobile /app/* (6 routes) + /app/graph M9 verified")

        browser.close()

    # Clean up the E2E decision record so artifacts/decision_context_store.json remains pristine
    store_file = pathlib.Path(r"D:\sanjeh\MVP\artifacts\decision_context_store.json")
    if store_file.exists():
        rows = json.loads(store_file.read_text(encoding="utf-8"))
        cleaned = [r for r in rows if not str(r.get("rationale_fa", "")).startswith("تایید E2E پایش حاشیه سود")]
        store_file.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Summary:")
    print(f"  console_errors={len(console_errors)}")
    print(f"  page_errors={len(page_errors)}")
    print(f"  http_errors={len(http_errors)}")
    print(f"  external_reqs={len(external_reqs)}")
    print(f"  overflows={len(overflows)}")

    for lst_name, lst in [
        ("console_errors", console_errors),
        ("page_errors", page_errors),
        ("http_errors", http_errors),
        ("external_reqs", external_reqs),
        ("overflows", overflows),
    ]:
        for item in lst:
            print(f"  [{lst_name}] {item}")

    if console_errors or page_errors or http_errors or external_reqs or overflows:
        return 1
    print("ALL P10 PLAYWRIGHT E2E CHECKS PASSED (ZERO DEFECTS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
