"""Interactive E2E Playwright Verification for SANJEH v6.2.

Verifies:
(a) /optimizer slider/filter triggers POST /optimize/run (200 OK) + Undo restores
(b) /campaigns separates M6 vs M7 180d Compounding Margin + Hill slider + Undo
(c) /topology switches all 3 modes (network_churn, demand_shocks, price_cannibalization) with 0 HTTP 400s
(d) Page-scoped filter isolation: /network filter does NOT bleed into /optimizer or /demand
(e) /analytics defaults to Customer EDA & Region filter calls customer-eda?region=... reducing analyzed_rows
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

WEB_BASE = "http://127.0.0.1:3001"
OUT_REPORT = Path(__file__).resolve().parent / "qa_v62_e2e_report.json"


def _move_slider(page: Any, slider_locator: Any, steps: int = 5) -> None:
    slider_locator.focus()
    for _ in range(steps):
        page.keyboard.press("ArrowRight")


def main() -> int:
    results: dict[str, Any] = {}
    all_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa-IR")
        page = ctx.new_page()

        console_errs: list[str] = []
        http_errs: list[str] = []

        page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" else None)
        page.on(
            "response",
            lambda r: http_errs.append(f"{r.status} {r.url}")
            if r.status >= 400 and not r.url.endswith("favicon.ico")
            else None,
        )

        # (a) /optimizer: slider -> POST /optimize/run 200 OK + Undo
        page.goto(f"{WEB_BASE}/optimizer", wait_until="networkidle", timeout=35000)
        undo_btn = page.get_by_role("button", name="بازگشت به قبلی")
        assert undo_btn.is_disabled(), "Undo should initially be disabled on /optimizer"

        slider = page.locator("input[type='range']").first
        init_slider_val = slider.input_value()
        with page.expect_response(
            lambda r: "/api/v1/optimize/run" in r.url and r.request.method == "POST",
            timeout=15000,
        ) as opt_resp_info:
            _move_slider(page, slider, steps=4)
        opt_resp = opt_resp_info.value
        assert opt_resp.status == 200, f"Expected 200 from POST /optimize/run, got {opt_resp.status}"
        page.wait_for_timeout(300)
        changed_slider_val = slider.input_value()
        assert changed_slider_val != init_slider_val, "Slider value did not change on /optimizer"
        assert undo_btn.is_enabled(), "Undo should be enabled after slider move on /optimizer"

        # Undo restores previous slider state
        undo_btn.click()
        page.wait_for_timeout(450)
        restored_slider_val = slider.input_value()
        assert restored_slider_val != changed_slider_val, "Undo did not move slider back"

        # Category cross-filter on /optimizer
        cat_btn = page.locator("button", has_text="نوشیدنی").first
        if cat_btn.count() == 0:
            # pick any category button after همه دسته‌ها
            cat_btn = page.locator("button:near(:text('همه دسته‌ها'))").first
        cat_btn.click()
        page.wait_for_timeout(300)
        assert page.get_by_text("رشد سود بخش فیلترشده").count() > 0, "Category KPI label did not update"

        results["optimizer"] = {
            "post_optimize_run_status": opt_resp.status,
            "init_slider": init_slider_val,
            "changed_slider": changed_slider_val,
            "restored_slider": restored_slider_val,
            "passed": True,
        }

        # (b) /campaigns: M6 vs M7 180d Compounding Margin + Hill budgetMultiplier + Undo
        page.goto(f"{WEB_BASE}/campaigns", wait_until="networkidle", timeout=35000)
        m7_btn = page.get_by_role("button", name="سود مرکب ۱۸۰ روزه (M7)")
        assert m7_btn.count() > 0, "M7 Compounding Margin tab not found"
        m7_btn.click()
        page.wait_for_timeout(400)

        m7_kpi_card = page.locator("div", has_text="سود مرکب ۱۸۰ روزه (تعدیل بودجه)").first
        before_m7_text = m7_kpi_card.inner_text()

        m7_slider = page.locator("input[type='range']").first
        init_mult = m7_slider.input_value()
        _move_slider(page, m7_slider, steps=5)
        page.wait_for_timeout(300)
        after_mult = m7_slider.input_value()
        after_m7_text = m7_kpi_card.inner_text()
        assert after_mult != init_mult, "M7 budget multiplier slider did not move"
        assert after_m7_text != before_m7_text, "M7 180d compounding margin KPI did not update"

        camp_undo = page.get_by_role("button", name="بازگشت به قبلی")
        assert camp_undo.is_enabled(), "Campaigns Undo should be enabled"
        camp_undo.click()
        page.wait_for_timeout(300)
        assert m7_slider.input_value() != after_mult, "Campaigns Undo did not restore multiplier"

        results["campaigns"] = {
            "init_multiplier": init_mult,
            "changed_multiplier": after_mult,
            "restored_multiplier": m7_slider.input_value(),
            "passed": True,
        }

        # (c) /topology: switch all 3 modes cleanly
        topo_seen: dict[str, int] = {}

        def _capture_topo(r: Any) -> None:
            if "/api/v1/topology/graph" in r.url:
                for mode in ("network_churn", "demand_shocks", "price_cannibalization"):
                    if f"mode={mode}" in r.url:
                        topo_seen[mode] = r.status

        page.on("response", _capture_topo)
        page.goto(f"{WEB_BASE}/topology", wait_until="networkidle", timeout=35000)
        page.get_by_role("button", name="کمبود و موج تورمی").click()
        page.wait_for_load_state("networkidle")
        page.get_by_role("button", name="هم‌خواری و جانشینی").click()
        page.wait_for_load_state("networkidle")
        page.get_by_role("button", name="خوشه‌ها و ریزش").click()
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(300)
        page.remove_listener("response", _capture_topo)

        for mode in ("network_churn", "demand_shocks", "price_cannibalization"):
            assert topo_seen.get(mode) == 200, f"Topology mode {mode} failed: {topo_seen}"
        results["topology"] = {"modes": topo_seen, "passed": True}

        # (d) Page-scoped filter isolation: /network -> /optimizer -> /demand
        page.goto(f"{WEB_BASE}/network", wait_until="networkidle", timeout=35000)
        cluster_btn = page.locator("button:has-text('همه خوشه‌ها') + button").first
        assert cluster_btn.count() > 0, "Cluster filter pill not found on /network"
        cluster_btn.click()
        page.wait_for_timeout(250)
        assert page.get_by_role("button", name="بازگشت به قبلی").is_enabled(), "Network filter did not mark dirty"

        page.goto(f"{WEB_BASE}/optimizer", wait_until="networkidle", timeout=35000)
        assert page.get_by_role("button", name="بازگشت به قبلی").is_disabled(), "Network filter leaked to /optimizer!"

        page.goto(f"{WEB_BASE}/demand", wait_until="networkidle", timeout=35000)
        assert page.get_by_role("button", name="بازگشت به قبلی").is_disabled(), "Network filter leaked to /demand!"
        results["isolation"] = {"network_cluster_isolated": True, "passed": True}

        # (e) /analytics: default EDA + region filter calls customer-eda?region=...
        page.goto(f"{WEB_BASE}/analytics", wait_until="networkidle", timeout=35000)
        assert page.get_by_text("کاوشگر داده و رفتار مشتریان").count() > 0, "Analytics default title missing"

        rows_card = page.locator("div", has_text="رکوردهای فعال در کاوشگر").first
        all_rows_text = rows_card.inner_text()
        all_payload = page.evaluate(
            "async () => (await fetch('http://127.0.0.1:8001/api/v1/analytics/customer-eda?region=ALL&category=ALL')).json()"
        )
        all_rows = int(all_payload["dataset_summary"]["analyzed_rows"])

        region_btn = page.get_by_role("button", name="تهران بزرگ", exact=True)
        assert region_btn.count() > 0, "Region button 'تهران بزرگ' missing on /analytics"

        with page.expect_response(
            lambda r: "/api/v1/analytics/customer-eda" in r.url and "region=" in r.url and r.status == 200,
            timeout=15000,
        ) as eda_tehran_info:
            region_btn.click()
        tehran_payload = eda_tehran_info.value.json()
        tehran_rows = int(tehran_payload["dataset_summary"]["analyzed_rows"])
        page.wait_for_timeout(250)
        assert tehran_rows < all_rows, f"Expected fewer rows for تهران ({tehran_rows} vs {all_rows})"
        assert rows_card.inner_text() != all_rows_text, "Analytics KPI row count text did not update for تهران"

        ana_undo = page.get_by_role("button", name="بازگشت به قبلی")
        assert ana_undo.is_enabled(), "Analytics Undo should be enabled after region filter"
        ana_undo.click()
        page.wait_for_timeout(350)
        assert ana_undo.is_disabled(), "Analytics Undo should restore initial ALL state"

        results["analytics"] = {
            "all_rows": all_rows,
            "tehran_rows": tehran_rows,
            "passed": True,
        }

        if console_errs:
            all_errors.extend([f"console:{e}" for e in console_errs])
        if http_errs:
            all_errors.extend([f"http:{e}" for e in http_errs])

        browser.close()

    results["console_errors"] = all_errors
    OUT_REPORT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if all_errors:
        print("ERRORS:", all_errors, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
