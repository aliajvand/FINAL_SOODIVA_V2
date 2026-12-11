"""P14 Live Playwright E2E Verification: Messy Iranian ERP Upload -> 2-Agent Cleaning & Feature Mart -> 1-Click MLOps Retrain & Rollback."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.api.agents.erp_cleaning_agent import generate_sample_messy_erp_csv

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
    snap_dir = ROOT / "artifacts" / "snapshots"
    jobs_file = ROOT / "artifacts" / "mlops_retrain_jobs.json"
    runs_file = ROOT / "artifacts" / "erp_pipeline_runs.json"
    cleaned_dir = ROOT / "data" / "processed" / "erp_cleaned"

    pre_snaps = {p.name for p in snap_dir.iterdir()} if snap_dir.exists() else set()
    pre_cleaned = {p.name for p in cleaned_dir.iterdir()} if cleaned_dir.exists() else set()
    had_jobs_file = jobs_file.exists()
    jobs_backup = jobs_file.read_text(encoding="utf-8") if had_jobs_file else None
    had_runs_file = runs_file.exists()
    runs_backup = runs_file.read_text(encoding="utf-8") if had_runs_file else None

    _, fname, raw_bytes = generate_sample_messy_erp_csv("rahkaran_messy")
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="sanjeh_p14_qa_"))
    csv_path = tmp_dir / fname
    csv_path.write_bytes(raw_bytes)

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
    pipeline_headers_checked = {"ok": False}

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

            def _on_response(res):
                if res.status >= 400:
                    http_errors.append(f"HTTP {res.status}: {res.url}")
                if res.url.endswith("/api/v1/agents/erp-pipeline") and res.request.method == "POST":
                    hdrs = {k.lower(): v for k, v in res.headers.items()}
                    assert res.status == 200, f"Unexpected status {res.status}"
                    assert hdrs.get("x-content-type-options") == "nosniff"
                    assert hdrs.get("x-frame-options") == "SAMEORIGIN"
                    assert "content-security-policy" in hdrs
                    pipeline_headers_checked["ok"] = True

            page.on("response", _on_response)

            page.goto(f"{BASE_WEB}/data-health", wait_until="networkidle", timeout=30000)
            page.wait_for_selector('[data-testid="provenance-version"]', timeout=15000)
            page.wait_for_selector('[data-testid="erp-agent-stepper"]', timeout=15000)

            base_prov_ver = page.locator('[data-testid="provenance-version"]').inner_text().strip()
            print(f"[INFO] Initial active version: {base_prov_ver}")

            # 1. Upload realistic messy Iranian ERP CSV via UI file input
            with page.expect_response(
                lambda r: r.url.endswith("/api/v1/agents/erp-pipeline") and r.request.method == "POST",
                timeout=30000,
            ) as pipe_resp:
                page.locator('[data-testid="erp-file-input"]').set_input_files(str(csv_path))
            assert pipe_resp.value.status == 200
            assert pipeline_headers_checked["ok"]

            # 2. Verify live 2-agent Persian diagnostics & stepper render cleanly
            page.wait_for_selector('[data-testid="erp-agent-diagnostics"]', timeout=15000)
            page.wait_for_selector('[data-testid="retrain-cleaned-dataset-btn"]', timeout=15000)

            diag_text = page.locator('[data-testid="erp-agent-diagnostics"]').inner_text()
            for expected_token in ("VERIFIED_ZERO_LEAK", "RIAL", "7d", "30d", "90d", "ردیف"):
                assert expected_token in diag_text, f"Missing expected diagnostic '{expected_token}' in UI"

            runs_text = page.locator('[data-testid="erp-pipeline-runs"]').inner_text()
            assert fname in runs_text, f"Uploaded filename {fname} not shown in pipeline runs history"
            print("[PASS] Live 2-Agent ERP cleaning & anti-leakage diagnostics verified in UI.")

            # 3. Click 1-click Retrain on newly cleaned dataset -> verify P13 SSE promotion without reload
            with page.expect_response(
                lambda r: r.url.endswith("/api/v1/mlops/retrain") and r.request.method == "POST",
                timeout=15000,
            ) as start_resp:
                page.locator('[data-testid="retrain-cleaned-dataset-btn"]').click()
            assert start_resp.value.status == 202

            page.wait_for_selector('[data-testid="retrain-result-banner"]', timeout=25000)
            page.wait_for_function(
                f"() => document.querySelector('[data-testid=\"provenance-version\"]')?.textContent?.trim() !== '{base_prov_ver}'",
                timeout=10000,
            )
            promoted_ver = page.locator('[data-testid="provenance-version"]').inner_text().strip()
            print(f"[PASS] Cleaned dataset handed off to P13 SSE Retrain: {base_prov_ver} -> {promoted_ver}")

            # 4. Atomic Rollback back to base_prov_ver
            rollback_btns = page.locator('[data-testid^="rollback-btn-"]:not([disabled])')
            assert rollback_btns.count() >= 1
            snap_id = (rollback_btns.first.get_attribute("data-testid") or "").replace("rollback-btn-", "")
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
            print(f"[PASS] Atomic Rollback restored base version: {promoted_ver} -> {base_prov_ver}")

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

        shutil.rmtree(tmp_dir, ignore_errors=True)
        if snap_dir.exists():
            for entry in snap_dir.iterdir():
                if entry.name not in pre_snaps:
                    shutil.rmtree(entry, ignore_errors=True)
        if cleaned_dir.exists():
            for entry in cleaned_dir.iterdir():
                if entry.name not in pre_cleaned:
                    shutil.rmtree(entry, ignore_errors=True)
        if had_jobs_file and jobs_backup is not None:
            jobs_file.write_text(jobs_backup, encoding="utf-8")
        elif jobs_file.exists():
            jobs_file.unlink()
        if had_runs_file and runs_backup is not None:
            runs_file.write_text(runs_backup, encoding="utf-8")
        elif runs_file.exists():
            runs_file.unlink()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not http_errors, f"HTTP >=400 errors: {http_errors}"
    assert not external_reqs, f"External network requests detected: {external_reqs}"
    print("[PASS] P14 Live Playwright QA: 0 console errors, 0 HTTP errors, 0 external calls, 0 RTL overflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
