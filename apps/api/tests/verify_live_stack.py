"""Live HTTP Sweep Verification across running FastAPI (:8001) & Next.js (:3001)."""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

API = "http://127.0.0.1:8001"
WEB = "http://127.0.0.1:3001"

API_GET_PATHS = [
    "/api/v1/health",
    "/api/v1/ingestion/health",
    "/api/v1/network/segments",
    "/api/v1/network/silent-churn",
    "/api/v1/demand/censored",
    "/api/v1/demand/inflationary",
    "/api/v1/forecast/skus",
    "/api/v1/campaigns/attribution",
    "/api/v1/optimize/default",
    "/api/v1/analytics/customer-eda",
    "/api/v1/analytics/model-diagnostics",
    "/api/v1/analytics/feature-blueprints",
    "/api/v1/topology/graph?mode=network_churn",
    "/api/v1/briefing/cinematic",
    "/api/v1/mobile/pulse",
    "/dash/",
    "/dash/?theme=light",
    "/dash/?theme=dark",
]

WEB_ROUTES = [
    "/",
    "/analytics",
    "/network",
    "/demand",
    "/forecast",
    "/campaigns",
    "/optimizer",
    "/topology",
    "/briefing",
    "/whisper",
    "/data-health",
    "/app",
    "/app/graph",
    "/app/analytics",
    "/app/churn",
    "/app/simulator",
    "/app/whisper",
]


def _check_get(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read(200).decode("utf-8", errors="ignore")


def _check_post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main() -> int:
    failures = 0
    for p in API_GET_PATHS:
        try:
            st, _ = _check_get(f"{API}{p}")
            if st != 200:
                failures += 1
            print(f"[API GET {st}] {p}")
        except Exception as exc:
            failures += 1
            print(f"[API GET ERR] {p}: {exc}")

    for p, body in [
        ("/api/v1/forecast/what-if", {"sku_id": "SKU-4021", "horizon_days": 30, "price_change_pct": 0.08, "promo_discount_pct": 0.0, "include_cannibalization": True}),
        ("/api/v1/analytics/agent-query", {"query": "خلاصه وضعیت مدل M5 و پیش‌بینی", "channel": "WEB"}),
        ("/api/v1/whisper/chat", {"query": "بهینه‌سازی قیمت M8", "channel": "WEB"}),
    ]:
        try:
            st, _ = _check_post(f"{API}{p}", body)
            if st != 200:
                failures += 1
            print(f"[API POST {st}] {p}")
        except Exception as exc:
            failures += 1
            print(f"[API POST ERR] {p}: {exc}")

    for r in WEB_ROUTES:
        try:
            st, _ = _check_get(f"{WEB}{r}")
            if st != 200:
                failures += 1
            print(f"[WEB {st}] {r}")
        except Exception as exc:
            failures += 1
            print(f"[WEB ERR] {r}: {exc}")

    print(f"\nLive Verification Complete: {len(API_GET_PATHS) + 3 + len(WEB_ROUTES) - failures} passed, {failures} failed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
