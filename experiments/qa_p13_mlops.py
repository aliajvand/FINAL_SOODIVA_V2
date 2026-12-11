"""P13 Live Playwright Verification for One-Click Retrain SSE Drawer & Atomic Rollback UI."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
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


def main() -> int:
    # Isolate QA snapshots/jobs backup cleanly so baseline artifacts stay pristine afterward
    snap_dir = ROOT / "artifacts" / "snapshots"
    jobs_file = ROOT / "artifacts" / "mlops_retrain_jobs.json"
    pre_existing_snaps = {p.name for p in snap_dir.iterdir()} if snap_dir.exists() else set()
    had_jobs_file = jobs_file.exists()
    jobs_backup = jobs_file.read_text(encoding="utf-8") if had_jobs_file else None

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "apps.api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    web_proc = subprocess.Popen(
        "npm run start -- -p 3000 -H 127.0.0.1",
        cwd=str(ROOT / "apps" / "web"),
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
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

            sse_headers_checked = {"ok": False}

            def _on_response(res):
                if res.status >= 400:
                    http_errors.append(f"HTTP {res.status}: {res.url}")
                if "/api/v1/mlops/retrain/" in res.url and res.url.endswith("/stream"):
                    hdrs = {k.lower(): v for k, v in res.headers.items()}
                    assert res.status == 200
                    assert "text/event-stream" in hdrs.get("content-type", "")
                    assert "content-encoding" not in hdrs, f"SSE must not be gzipped: {hdrs}"
                    assert hdrs.get("x-content-type-options") == "nosniff"
                    assert hdrs.get("x-frame-options") == "SAMEORIGIN"
                    assert "content-security-policy" in hdrs
                    sse_headers_checked["ok"] = True

            page.on("response", _on_response)

            # 1. Start at /settings/workflows and navigate via Retrain shortcut
            page.goto(f"{BASE_WEB}/settings/workflows", wait_until="networkidle", timeout=30000)
            page.locator('[data-testid="workflows-retrain-shortcut"]').click()
            page.wait_for_url("**/data-health?action=retrain", timeout=15000)
            page.wait_for_selector('[data-testid="mlops-active-version"]', timeout=15000)
            page.wait_for_selector('[data-testid="provenance-version"]', timeout=15000)

            base_prov_ver = page.locator('[data-testid="provenance-version"]').inner_text().strip()
            base_drawer_ver = page.locator('[data-testid="mlops-active-version"]').inner_text().strip()
            assert base_prov_ver == base_drawer_ver, f"Mismatch: {base_prov_ver} vs {base_drawer_ver}"
            print(f"[INFO] Initial active version: {base_prov_ver}")

            # 2. Trigger One-Click fast_verify Retrain via SSE drawer
            with page.expect_response(
                lambda r: r.url.endswith("/api/v1/mlops/retrain") and r.request.method == "POST",
                timeout=15000,
            ) as start_resp:
                page.locator('[data-testid="start-retrain-btn"]').click()
            assert start_resp.value.status == 202

            # Wait for live SSE completion banner and live provenance bar update WITHOUT page reload
            page.wait_for_selector('[data-testid="retrain-result-banner"]', timeout=25000)
            page.wait_for_function(
                f"() => document.querySelector('[data-testid=\"provenance-version\"]')?.textContent?.trim() !== '{base_prov_ver}'",
                timeout=10000,
            )
            promoted_prov_ver = page.locator('[data-testid="provenance-version"]').inner_text().strip()
            promoted_drawer_ver = page.locator('[data-testid="mlops-active-version"]').inner_text().strip()
            assert promoted_prov_ver == promoted_drawer_ver
            assert sse_headers_checked["ok"], "SSE response headers were not verified"
            print(f"[PASS] Live SSE Promotion updated provenance bar without reload: {base_prov_ver} -> {promoted_prov_ver}")

            # 3. Trigger Atomic Rollback back to base_prov_ver via UI confirmation
            rollback_btns = page.locator('[data-testid^="rollback-btn-"]:not([disabled])')
            assert rollback_btns.count() >= 1, "Expected at least one enabled rollback snapshot button"
            first_rb_testid = rollback_btns.first.get_attribute("data-testid")
            assert first_rb_testid
            snap_id = first_rb_testid.replace("rollback-btn-", "")
            rollback_btns.first.click()

            with page.expect_response(
                lambda r: r.url.endswith("/api/v1/mlops/rollback") and r.request.method == "POST",
                timeout=15000,
            ) as rb_resp:
                page.locator(f'[data-testid="confirm-rollback-{snap_id}"]').click()
            assert rb_resp.value.status == 200

            page.wait_for_selector('[data-testid="rollback-result-banner"]', timeout=15000)
            page.wait_for_function(
                f"() => document.querySelector('[data-testid=\"provenance-version\"]')?.textContent?.trim() === '{base_prov_ver}'",
                timeout=10000,
            )
            restored_prov_ver = page.locator('[data-testid="provenance-version"]').inner_text().strip()
            assert restored_prov_ver == base_prov_ver
            print(f"[PASS] Live Atomic Rollback restored provenance bar without reload: {promoted_prov_ver} -> {restored_prov_ver}")

            overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
            assert not overflow, "Horizontal RTL overflow detected on /data-health"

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

        # Clean up temporary QA snapshots/jobs created during this QA run
        if snap_dir.exists():
            for entry in snap_dir.iterdir():
                if entry.name not in pre_existing_snaps:
                    shutil.rmtree(entry, ignore_errors=True)
        if had_jobs_file and jobs_backup is not None:
            jobs_file.write_text(jobs_backup, encoding="utf-8")
        elif jobs_file.exists():
            jobs_file.unlink()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not http_errors, f"HTTP >=400 errors: {http_errors}"
    assert not external_reqs, f"External network requests detected: {external_reqs}"
    print("[PASS] P13 Live Playwright QA: 0 console errors, 0 HTTP errors, 0 external calls, 0 RTL overflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
