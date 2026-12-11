"""P15 Live Playwright E2E Verification: Regime Tier Badge, Drift Pill, Fast Refit vs Full Tournament, Newsvendor & Cold-Start in Dark & Light Modes."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_API = "http://127.0.0.1:8000"
BASE_WEB = "http://127.0.0.1:3000"
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


def _is_external(url: str) -> bool:
    if url.startswith(("data:", "blob:", "about:")):
        return False
    return urlparse(url).hostname not in ALLOWED_HOSTS


def _wait_http(url: str, timeout_sec: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status < 400:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"Service did not become ready: {url}")


def _launch_browser(p):
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        pathlib.Path(local) / "ms-playwright" / "chromium_headless_shell-1243" / "chrome-headless-shell-win64" / "chrome-headless-shell.exe",
        pathlib.Path(local) / "ms-playwright" / "chromium-1243" / "chrome-win64" / "chrome.exe",
    ]
    for exe in candidates:
        if exe.exists():
            return p.chromium.launch(headless=True, executable_path=str(exe))
    return p.chromium.launch(headless=True, channel="chrome")


def _verify_page_theme(page, url: str, theme: str, check_fn) -> None:
    page.goto(url, wait_until="load", timeout=30000)
    page.evaluate(f"document.documentElement.setAttribute('data-theme', '{theme}')")
    page.wait_for_timeout(300)
    check_fn(page, theme)
    overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
    assert not overflow, f"Horizontal RTL overflow detected on {url} ({theme})"


def main() -> int:
    jobs_file = ROOT / "artifacts" / "mlops_retrain_jobs.json"
    had_jobs_file = jobs_file.exists()
    jobs_backup = jobs_file.read_text(encoding="utf-8") if had_jobs_file else None

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "apps.api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    web_proc = subprocess.Popen(
        "npm run start -- -p 3000 -H 127.0.0.1",
        cwd=str(ROOT / "apps" / "web"),
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    external_reqs: list[str] = []

    try:
        _wait_http(f"{BASE_API}/api/v1/health", timeout_sec=45.0)
        _wait_http(f"{BASE_WEB}/data-health", timeout_sec=45.0)

        with sync_playwright() as p:
            browser = _launch_browser(p)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fa-IR")
            page = ctx.new_page()

            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("request", lambda r: external_reqs.append(r.url) if _is_external(r.url) else None)
            page.on("response", lambda res: http_errors.append(f"HTTP {res.status}: {res.url}") if res.status >= 400 else None)

            def _check_data_health(pg, theme: str) -> None:
                pg.wait_for_selector('[data-testid="provenance-regime-badge"]', timeout=15000)
                pg.wait_for_selector('[data-testid="provenance-drift-pill"]', timeout=15000)
                pg.wait_for_selector('[data-testid="regime-drift-strip"]', timeout=15000)
                reg_text = pg.locator('[data-testid="provenance-regime-badge"]').inner_text().strip()
                drf_text = pg.locator('[data-testid="provenance-drift-pill"]').inner_text().strip()
                assert "رده" in reg_text, f"Missing Persian tier badge ({theme}): {reg_text}"
                assert drf_text in ("پایدار", "هشدار رانش داده (پایش فعال)", "تغییر رژیم — توصیه به بازآموزش"), drf_text

                # Open Retrain drawer via UI button and verify Fast Refit vs Full Tournament buttons
                pg.get_by_role("button", name="کنسول بازآموزش").click()
                pg.wait_for_selector('[data-testid="retrain-mode-fast_refit"]', timeout=15000)
                pg.wait_for_selector('[data-testid="retrain-mode-full_tournament"]', timeout=15000)
                pg.locator('[data-testid="retrain-mode-fast_refit"]').click()
                pg.wait_for_timeout(150)
                print(f"[PASS] /data-health ({theme}): Regime='{reg_text}', Drift='{drf_text}', FastRefit selector OK.")

            def _check_forecast(pg, theme: str) -> None:
                pg.wait_for_selector('[data-testid="provenance-regime-badge"]', timeout=15000)
                pg.wait_for_selector('[data-testid="provenance-drift-pill"]', timeout=15000)
                pg.wait_for_selector('[data-testid="newsvendor-abc-panel"]', timeout=15000)
                pg.wait_for_selector('[data-testid="cold-start-preview-panel"]', timeout=15000)
                pg.wait_for_function(
                    "() => { const el = document.querySelector('[data-testid=\"cold-start-preview-panel\"]'); return el && !el.textContent.includes('— واحد'); }",
                    timeout=15000,
                )
                nv_text = pg.locator('[data-testid="newsvendor-abc-panel"]').inner_text()
                cs_text = pg.locator('[data-testid="cold-start-preview-panel"]').inner_text()
                assert "q*" in nv_text and "Croston-SBA/TSB" in nv_text, nv_text
                assert "واحد" in cs_text and "%" in cs_text, cs_text
                pg.locator('[data-testid="newsvendor-toggle-btn"]').click()
                pg.wait_for_timeout(150)
                print(f"[PASS] /forecast ({theme}): Newsvendor & Cold-Start Twin panels rendered cleanly.")

            for theme in ("dark", "light"):
                _verify_page_theme(page, f"{BASE_WEB}/data-health", theme, _check_data_health)
                _verify_page_theme(page, f"{BASE_WEB}/forecast", theme, _check_forecast)

            ctx.close()
            browser.close()
    finally:
        for proc in (web_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if had_jobs_file and jobs_backup is not None:
            jobs_file.write_text(jobs_backup, encoding="utf-8")
        elif jobs_file.exists():
            jobs_file.unlink()
        if console_errors or page_errors or http_errors or external_reqs:
            print("DIAGNOSTICS:", {"console": console_errors, "page": page_errors, "http": http_errors, "ext": external_reqs})

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not http_errors, f"HTTP >=400 errors: {http_errors}"
    assert not external_reqs, f"External network requests detected: {external_reqs}"
    print("[PASS] P15 Live Playwright QA (Dark & Light on /data-health & /forecast): 0 console/HTTP/external/RTL errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
