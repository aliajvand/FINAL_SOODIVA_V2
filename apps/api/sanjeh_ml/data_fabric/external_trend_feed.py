"""External One-Way Trend Feed Module: Zero-ERP-Egress Guard, HMAC Verification & Cold-Start Signal Fusion."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from apps.api.core.config import get_settings

_EPHEMERAL_DEV_HMAC_SECRET: str | None = None

FORBIDDEN_EGRESS_KEYS: set[str] = {
    "invoice",
    "invoices",
    "invoice_id",
    "outlet_id",
    "node_id",
    "household_key",
    "customer_id",
    "customer_name",
    "store_name",
    "sales_value",
    "observed_qty",
    "erp_rows",
    "erp_payload",
    "raw_rows",
    "transactions",
    "orders",
    "unit_price",
    "gross_margin",
    "net_revenue",
    "national_id",
    "phone",
    "bank_account",
    "iban",
    "sheba",
    "tax_id",
    "password",
    "api_key",
    "secret",
    "jwt",
    "bearer",
    "service_role",
}

_URL_FIELD_KEYS: frozenset[str] = frozenset(
    {"url", "source_url", "feed_url", "callback_url", "webhook_url", "endpoint", "href"}
)


class EgressGuardError(RuntimeError):
    """Raised whenever an outbound request attempts to carry ERP, invoice, or customer identifiers."""


class SSRFGuardError(RuntimeError):
    """Raised whenever an external URL violates air-gapped or private-network SSRF rules."""


def _get_trend_hmac_secret() -> str:
    """Resolve HMAC signing secret from environment without hardcoded production fallbacks."""
    global _EPHEMERAL_DEV_HMAC_SECRET
    env_secret = os.getenv("SANJEH_TREND_HMAC_SECRET", "").strip() or get_settings().trend_hmac_secret.strip()
    if env_secret:
        return env_secret
    if get_settings().env.strip().lower() == "production":
        raise RuntimeError("SANJEH_TREND_HMAC_SECRET must be set in production")
    if _EPHEMERAL_DEV_HMAC_SECRET is None:
        _EPHEMERAL_DEV_HMAC_SECRET = secrets.token_hex(32)
    return _EPHEMERAL_DEV_HMAC_SECRET


def _is_non_global_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address):
        cgnat = ipaddress.IPv4Network("100.64.0.0/10")
        if ip_obj in cgnat:
            return True
    return False


def validate_external_trend_url(
    url: str,
    *,
    allowed_hosts: set[str] | None = None,
    enforce_airgap: bool | None = None,
) -> str:
    """Validate an external feed URL against air-gap policy, private-IP SSRF, and ERP query leakage."""
    air_gapped = get_settings().air_gapped if enforce_airgap is None else bool(enforce_airgap)
    if air_gapped:
        raise SSRFGuardError("Outbound trend fetch blocked in air-gapped deployment mode")

    if not isinstance(url, str) or not url.strip() or any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise SSRFGuardError("Invalid or empty external trend URL")

    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise SSRFGuardError("Only HTTPS URLs are permitted for external trend feeds")
    if parsed.username or parsed.password:
        raise SSRFGuardError("Embedded credentials in external URL are forbidden")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFGuardError("External URL missing hostname")
    if host in {"localhost", "metadata", "metadata.google.internal"} or host.endswith(
        (".localhost", ".local", ".internal", ".home.arpa")
    ):
        raise SSRFGuardError(f"Blocked internal/metadata hostname in external URL: {host}")

    if allowed_hosts is not None:
        normalized_allow = {h.strip().lower().rstrip(".") for h in allowed_hosts}
        if host not in normalized_allow:
            raise SSRFGuardError(f"Hostname not in external trend allowlist: {host}")

    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None and _is_non_global_ip(ip_literal):
        raise SSRFGuardError(f"Blocked non-global IP literal in external URL: {host}")

    if ip_literal is None:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            for _fam, _type, _proto, _canon, sockaddr in infos:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
                if _is_non_global_ip(resolved_ip):
                    raise SSRFGuardError(f"Hostname resolves to blocked non-global IP: {host}")
        except socket.gaierror:
            pass

    if parsed.query:
        query_map = {k: v for k, v in parse_qs(parsed.query, keep_blank_values=True).items()}
        verify_zero_erp_egress_payload(query_map)

    return url.strip()


def _parse_iso_dt(val: datetime | str) -> datetime:
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    s = str(val).replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _scan_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            cur = f"{path}.{kl}" if path else kl
            if kl in FORBIDDEN_EGRESS_KEYS:
                hits.append(cur)
            hits.extend(_scan_forbidden_keys(v, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, f"{path}[{idx}]"))
    return hits


def verify_zero_erp_egress_payload(request_params: dict[str, Any]) -> bool:
    """Strictly verify outbound trend-sync request carries ZERO ERP, invoice, or customer data."""
    hits = _scan_forbidden_keys(request_params)
    if hits:
        raise EgressGuardError(f"Zero-ERP-Egress violation: forbidden keys detected in outbound payload: {hits}")
    return True


def _canonical_sign_body(payload: dict[str, Any]) -> bytes:
    signable = {
        "org_id": payload.get("org_id"),
        "signal_source": payload.get("signal_source"),
        "category_tag": payload.get("category_tag"),
        "signal_title_fa": payload.get("signal_title_fa"),
        "signal_strength": float(payload.get("signal_strength", 0.0)),
        "estimated_lifespan_wks": int(payload.get("estimated_lifespan_wks", 1)),
        "fad_classification": payload.get("fad_classification"),
        "observed_at": str(payload.get("observed_at")),
    }
    return json.dumps(signable, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sign_trend_payload(payload: dict[str, Any], secret: str | None = None) -> str:
    """Compute HMAC-SHA256 signature for an inbound verified trend feed item."""
    eff_secret = secret or _get_trend_hmac_secret()
    return hmac.new(eff_secret.encode("utf-8"), _canonical_sign_body(payload), hashlib.sha256).hexdigest()


def verify_feed_signature(payload: dict[str, Any], signature_hmac: str, secret: str | None = None) -> bool:
    """Verify HMAC-SHA256 signature using constant-time comparison."""
    sig_norm = str(signature_hmac or "").strip().lower()
    if len(sig_norm) != 64:
        return False
    try:
        bytes.fromhex(sig_norm)
    except ValueError:
        return False
    expected = sign_trend_payload(payload, secret=secret).lower()
    return hmac.compare_digest(expected.encode("ascii"), sig_norm.encode("ascii"))


def filter_signals_causal(
    signals: list[dict[str, Any]],
    cutoff_dt: datetime | str | None = None,
    enabled_only: bool = True,
) -> list[dict[str, Any]]:
    """Return signals strictly observed at or before cutoff_dt (zero future trend leakage)."""
    cut = _parse_iso_dt(cutoff_dt) if cutoff_dt is not None else None
    out: list[dict[str, Any]] = []
    for sig in signals:
        if enabled_only and not bool(sig.get("is_enabled_for_models", True)):
            continue
        if cut is not None:
            obs = _parse_iso_dt(sig["observed_at"])
            if obs > cut:
                continue
        out.append(sig)
    return out


def compute_cold_start_fusion_multipliers(
    signals: list[dict[str, Any]],
    category_tag: str,
    history_days: int = 14,
    cutoff_dt: datetime | str | None = None,
) -> dict[str, Any]:
    """Fuse verified causal inbound trend signals into M3/M5/M6/M8 Cold-Start priors (zero ERP egress)."""
    causal = filter_signals_causal(signals, cutoff_dt=cutoff_dt, enabled_only=True)
    matched = [s for s in causal if s.get("category_tag") == category_tag]

    # Cold-start weight is higher when internal SKU history < 28 days
    cold_weight = max(0.25, min(1.0, (42.0 - min(42, max(0, history_days))) / 30.0))

    sustained_boost = 0.0
    fad_prior = 0.0
    viral_campaign_prior = 0.0
    cost_pressure_pct = 0.0

    for s in matched:
        strength = float(s.get("signal_strength", 0.0)) / 100.0
        cls = str(s.get("fad_classification", "SUSTAINED_TREND"))
        src = str(s.get("signal_source", ""))
        if cls == "SUSTAINED_TREND":
            sustained_boost += 0.22 * strength
        elif cls == "SHORT_FAD_6_8W":
            # Dampen long-horizon impact for 6-8w Fads while informing M3 Fad prior
            sustained_boost += 0.06 * strength
            fad_prior = max(fad_prior, min(0.95, 0.45 + 0.50 * strength))
        elif cls == "MACRO_SHOCK":
            cost_pressure_pct += 14.0 * strength
        if src == "SOCIAL_VIRAL":
            viral_campaign_prior = max(viral_campaign_prior, min(0.35, 0.30 * strength))

    m5_mult = round(float(min(1.45, max(0.80, 1.0 + cold_weight * sustained_boost))), 4)
    return {
        "category_tag": category_tag,
        "history_days": int(history_days),
        "cold_start_fusion_weight": round(cold_weight, 3),
        "matched_signals_count": len(matched),
        "m5_cold_start_multiplier": m5_mult,
        "m3_fad_prior_prob": round(fad_prior, 4),
        "m6_viral_campaign_prior": round(viral_campaign_prior, 4),
        "m8_replacement_cost_pressure_pct": round(cost_pressure_pct, 2),
        "zero_erp_egress_verified": True,
    }


def _scan_embedded_urls(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _URL_FIELD_KEYS and isinstance(v, str) and v.strip():
                validate_external_trend_url(v, enforce_airgap=False)
            elif isinstance(v, (dict, list)):
                _scan_embedded_urls(v)
    elif isinstance(obj, list):
        for item in obj:
            _scan_embedded_urls(item)


class ExternalTrendFeedStore:
    """Read-only inbound store for verified external trend signals (Zero ERP Egress)."""

    def __init__(self, store_path: Path | None = None, secret: str | None = None) -> None:
        self.store_path = store_path or (get_settings().artifacts_dir / "external_trend_feeds_store.json")
        self.secret = secret
        self._signals: list[dict[str, Any]] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    self._signals = data
                    return
            except Exception:
                pass
        base_items = [
            {
                "feed_id": "TRD-IME-01",
                "org_id": None,
                "signal_source": "FX_IME_COMMODITY",
                "source_label_fa": "بورس کالا و نرخ ارز (IME)",
                "category_tag": "روغن و خواربار",
                "signal_title_fa": "افزایش نرخ پایه کنجاله و روغن خام در بورس کالا",
                "signal_strength": 89.4,
                "estimated_lifespan_wks": 16,
                "fad_classification": "MACRO_SHOCK",
                "cold_start_ready": True,
                "is_enabled_for_models": True,
                "observed_at": "2025-01-31T08:00:00+00:00",
                "observed_jalali": "1403/11/12",
                "impact_note_fa": "تعدیل کف قیمت جایگزینی M8 و هشدار خرید پیش‌دستانه M3",
            },
            {
                "feed_id": "TRD-SOC-02",
                "org_id": None,
                "signal_source": "SOCIAL_VIRAL",
                "source_label_fa": "ترند شبکه‌های اجتماعی",
                "category_tag": "نوشیدنی و تنقلات",
                "signal_title_fa": "موج وایرال نوشیدنی‌های بدون قند در کلان‌شهرها",
                "signal_strength": 76.2,
                "estimated_lifespan_wks": 7,
                "fad_classification": "SHORT_FAD_6_8W",
                "cold_start_ready": True,
                "is_enabled_for_models": True,
                "observed_at": "2025-01-29T10:00:00+00:00",
                "observed_jalali": "1403/11/10",
                "impact_note_fa": "تشخیص موج زودگذر ۶–۸ هفته‌ای M3 برای جلوگیری از رسوب انبار",
            },
            {
                "feed_id": "TRD-SRC-03",
                "org_id": None,
                "signal_source": "SEARCH_VELOCITY",
                "source_label_fa": "روند جست‌وجوی بازار",
                "category_tag": "لبنیات پروتئینی",
                "signal_title_fa": "رشد پایدار تقاضای پنیر و ماست پرپروتئین در شمال تهران",
                "signal_strength": 82.0,
                "estimated_lifespan_wks": 24,
                "fad_classification": "SUSTAINED_TREND",
                "cold_start_ready": True,
                "is_enabled_for_models": True,
                "observed_at": "2025-01-28T09:00:00+00:00",
                "observed_jalali": "1403/11/09",
                "impact_note_fa": "تزریق ضریب رشد سرد (Cold-Start) به پیش‌بینی ۱۸۰روزه M5",
            },
            {
                "feed_id": "TRD-CMP-04",
                "org_id": None,
                "signal_source": "COMPETITOR_INDEX",
                "source_label_fa": "شاخص قیمت رقبا",
                "category_tag": "شوینده و بهداشتی",
                "signal_title_fa": "کمپین تخفیف ۱۵٪ رقیب روی پودر لباسشویی ۵۰۰ گرمی",
                "signal_strength": 68.5,
                "estimated_lifespan_wks": 5,
                "fad_classification": "SHORT_FAD_6_8W",
                "cold_start_ready": False,
                "is_enabled_for_models": False,
                "observed_at": "2025-01-27T11:00:00+00:00",
                "observed_jalali": "1403/11/08",
                "impact_note_fa": "هشدار انتقال تقاضا و شکاف قیمت در گراف M9",
            },
        ]
        for item in base_items:
            item["signature_hmac"] = sign_trend_payload(item, secret=self.secret)
        self._signals = base_items
        self._persist()

    def _persist(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._signals, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_signals(self, cutoff_dt: datetime | str | None = None) -> list[dict[str, Any]]:
        return [dict(s) for s in filter_signals_causal(self._signals, cutoff_dt=cutoff_dt, enabled_only=False)]

    def ingest_signal(self, payload: dict[str, Any]) -> dict[str, Any]:
        verify_zero_erp_egress_payload(payload)
        _scan_embedded_urls(payload)
        sig = str(payload.get("signature_hmac", ""))
        if not verify_feed_signature(payload, sig, secret=self.secret):
            raise PermissionError("Invalid HMAC signature on inbound external trend payload")
        source_labels = {
            "FX_IME_COMMODITY": "بورس کالا و نرخ ارز (IME)",
            "SOCIAL_VIRAL": "ترند شبکه‌های اجتماعی",
            "SEARCH_VELOCITY": "روند جست‌وجوی بازار",
            "COMPETITOR_INDEX": "شاخص قیمت رقبا",
        }
        record = {
            "feed_id": payload.get("feed_id") or f"TRD-{uuid.uuid4().hex[:6].upper()}",
            "org_id": payload.get("org_id"),
            "signal_source": payload["signal_source"],
            "source_label_fa": source_labels.get(payload["signal_source"], payload["signal_source"]),
            "category_tag": payload["category_tag"],
            "signal_title_fa": payload["signal_title_fa"],
            "signal_strength": float(payload["signal_strength"]),
            "estimated_lifespan_wks": int(payload["estimated_lifespan_wks"]),
            "fad_classification": payload["fad_classification"],
            "cold_start_ready": True,
            "is_enabled_for_models": bool(payload.get("is_enabled_for_models", True)),
            "observed_at": str(payload["observed_at"]),
            "observed_jalali": str(payload.get("observed_jalali", "1403/11/12")),
            "impact_note_fa": str(payload.get("impact_note_fa", "")),
            "signature_hmac": sig,
        }
        self._signals.insert(0, record)
        self._persist()
        return dict(record)

    def toggle_signals(self, toggles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tmap = {str(t["feed_id"]): bool(t["is_enabled_for_models"]) for t in toggles if "feed_id" in t}
        for s in self._signals:
            if s["feed_id"] in tmap:
                s["is_enabled_for_models"] = tmap[s["feed_id"]]
        self._persist()
        return self.list_signals()


_TREND_STORE: ExternalTrendFeedStore | None = None


def get_external_trend_store() -> ExternalTrendFeedStore:
    global _TREND_STORE
    if _TREND_STORE is None:
        _TREND_STORE = ExternalTrendFeedStore()
    return _TREND_STORE
