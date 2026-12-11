"""Enterprise API Security Middlewares, Upload/Path Guards & Input Validators (P11 Strix Hardening)."""
from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

ALLOWED_UPLOAD_EXTENSIONS = frozenset({".csv", ".parquet", ".xlsx"})
ALLOWED_UPLOAD_MIMES = frozenset(
    {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/octet-stream",
        "application/vnd.apache.parquet",
        "application/x-parquet",
    }
)
ALLOWED_MODULES = frozenset({"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "CUSTOM", "ALL"})

_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9_\-\u0600-\u06FF.]+$")
_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SQLI_PATTERN = re.compile(
    r"(?i)(--|/\*|\*/|;\s*(?:drop|delete|insert|update|alter|exec|select|create|truncate)\b"
    r"|'\s*(?:or|and)\s+['0-9]|\"\s*(?:or|and)\s+[\"0-9]|\bunion\s+(?:all\s+)?select\b"
    r"|\binformation_schema\b|\bpg_catalog\b|\bsleep\s*\(|\bpg_sleep\s*\()"
)
_PATH_TRAVERSAL_PATTERN = re.compile(r"(\.\.|\\|/etc/|/proc/|/var/|/windows/)", re.I)
_REDOS_PATTERN = re.compile(r"\([^)]*[+*][^)]*\)[+*]")

_BINARY_MAGIC_PREFIXES = (b"MZ", b"\x7fELF", b"PK\x03\x04", b"%PDF", b"\x89PNG", b"\xff\xd8\xff")
_XXE_PATTERN = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.I)

MAX_XLSX_ENTRIES = 200
MAX_XLSX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded file or request body exceeds the configured byte limit."""


async def _send_json_error(
    send: Any,
    status_code: int,
    payload: dict[str, Any],
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class SecurityHeadersMiddleware:
    """Pure ASGI middleware injecting hardened OWASP security headers and X-Request-Id."""

    def __init__(self, app: Any, *, allowed_frame_origins: list[str] | None = None) -> None:
        self.app = app
        clean_origins = [o for o in (allowed_frame_origins or []) if o and o != "*"]
        self._frame_ancestors = " ".join(["'self'", *clean_origins]) if clean_origins else "'self'"
        self._api_csp = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'self'"
        )
        self._dash_csp = (
            "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; "
            f"connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors {self._frame_ancestors}"
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        req_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        incoming_id = req_headers.get("x-request-id", "").strip()
        try:
            req_id = str(uuid.UUID(incoming_id)) if incoming_id else str(uuid.uuid4())
        except ValueError:
            req_id = str(uuid.uuid4())

        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = req_id

        path = scope.get("path", "")
        csp = self._dash_csp if path.startswith("/dash") else self._api_csp
        sec_headers: list[tuple[bytes, bytes]] = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"SAMEORIGIN"),
            (b"referrer-policy", b"strict-origin-when-cross-origin"),
            (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
            (b"cross-origin-resource-policy", b"same-site"),
            (b"x-xss-protection", b"0"),
            (b"x-request-id", req_id.encode("ascii")),
            (b"content-security-policy", csp.encode("ascii")),
        ]
        sec_names = {k for k, _ in sec_headers}

        async def send_wrapped(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = [(k, v) for k, v in message.get("headers", []) if k.lower() not in sec_names]
                message["headers"] = existing + sec_headers
            await send(message)

        await self.app(scope, receive, send_wrapped)


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing hard byte limits on both Content-Length and streamed request bodies."""

    def __init__(self, app: Any, *, max_json_bytes: int, max_upload_bytes: int) -> None:
        self.app = app
        self.max_json_bytes = int(max_json_bytes)
        self.max_upload_bytes = int(max_upload_bytes)

    def _resolve_limit(self, scope: dict[str, Any]) -> int:
        app_obj = scope.get("app")
        state = getattr(app_obj, "state", None) if app_obj is not None else None
        path = scope.get("path", "")
        if path.startswith("/api/v1/ingestion/upload") or path.startswith("/api/v1/agents/erp-pipeline"):
            override = getattr(state, "max_upload_bytes", None)
            return int(override) if override is not None else self.max_upload_bytes
        override = getattr(state, "max_json_bytes", None)
        return int(override) if override is not None else self.max_json_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        limit = self._resolve_limit(scope)
        req_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        cl_raw = req_headers.get("content-length")
        if cl_raw is not None:
            try:
                if int(cl_raw) > limit:
                    await _send_json_error(
                        send,
                        413,
                        {"detail": "حجم درخواست بیش از حد مجاز است.", "code": "PAYLOAD_TOO_LARGE"},
                    )
                    return
            except ValueError:
                await _send_json_error(
                    send,
                    400,
                    {"detail": "هدر طول درخواست نامعتبر است.", "code": "INVALID_CONTENT_LENGTH"},
                )
                return

        seen_bytes = 0
        response_started = False

        async def send_track(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        async def receive_bounded() -> dict[str, Any]:
            nonlocal seen_bytes
            msg = await receive()
            if msg.get("type") == "http.request":
                seen_bytes += len(msg.get("body", b""))
                if seen_bytes > limit:
                    raise PayloadTooLargeError("Streamed request body exceeded maximum allowed bytes")
            return msg

        try:
            await self.app(scope, receive_bounded, send_track)
        except PayloadTooLargeError:
            if not response_started:
                await _send_json_error(
                    send,
                    413,
                    {"detail": "حجم درخواست بیش از حد مجاز است.", "code": "PAYLOAD_TOO_LARGE"},
                )


class RateLimiterStore:
    """Thread-safe shared sliding-window rate limiter state."""

    def __init__(self, max_tracked_ips: int = 10_000) -> None:
        self.max_tracked_ips = max_tracked_ips
        self.lock = threading.Lock()
        self.buckets: dict[str, deque[float]] = {}

    def reset(self) -> None:
        with self.lock:
            self.buckets.clear()


class SlidingWindowRateLimitMiddleware:
    """Thread-safe per-IP 60-second sliding-window rate limiter (pure ASGI)."""

    def __init__(
        self,
        app: Any,
        *,
        rpm: int = 300,
        max_tracked_ips: int = 10_000,
        store: RateLimiterStore | None = None,
    ) -> None:
        self.app = app
        self.rpm = int(rpm)
        self.store = store or RateLimiterStore(max_tracked_ips=max_tracked_ips)

    def reset(self) -> None:
        self.store.reset()

    def _effective_rpm(self, scope: dict[str, Any]) -> int:
        app_obj = scope.get("app")
        state = getattr(app_obj, "state", None) if app_obj is not None else None
        override = getattr(state, "rate_limit_rpm", None)
        return max(1, int(override)) if override is not None else self.rpm

    @staticmethod
    def _client_ip(scope: dict[str, Any]) -> str:
        client = scope.get("client")
        if isinstance(client, (tuple, list)) and client and client[0]:
            return str(client[0])
        return "local"

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        rpm = self._effective_rpm(scope)
        ip = self._client_ip(scope)
        now = time.monotonic()
        cutoff = now - 60.0

        with self.store.lock:
            if ip not in self.store.buckets and len(self.store.buckets) >= self.store.max_tracked_ips:
                oldest_ip = next(iter(self.store.buckets))
                self.store.buckets.pop(oldest_ip, None)
            bucket = self.store.buckets.setdefault(ip, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= rpm:
                retry_after = max(1, int(60.0 - (now - bucket[0])) + 1) if bucket else 60
                allowed = False
                remaining = 0
            else:
                bucket.append(now)
                allowed = True
                remaining = max(0, rpm - len(bucket))

        if not allowed:
            await _send_json_error(
                send,
                429,
                {"detail": "تعداد درخواست‌ها بیش از حد مجاز است.", "code": "RATE_LIMIT_EXCEEDED"},
                extra_headers=[
                    (b"retry-after", str(retry_after).encode("ascii")),
                    (b"x-ratelimit-limit", str(rpm).encode("ascii")),
                    (b"x-ratelimit-remaining", b"0"),
                ],
            )
            return

        rate_headers = [
            (b"x-ratelimit-limit", str(rpm).encode("ascii")),
            (b"x-ratelimit-remaining", str(remaining).encode("ascii")),
        ]
        rate_names = {k for k, _ in rate_headers}

        async def send_with_rate(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = [(k, v) for k, v in message.get("headers", []) if k.lower() not in rate_names]
                message["headers"] = existing + rate_headers
            await send(message)

        await self.app(scope, receive, send_with_rate)


def sanitize_upload_filename(filename: str | None) -> tuple[str, str]:
    """Validate and sanitize uploaded ERP dataset filenames against path traversal and unsafe extensions."""
    if not filename or not isinstance(filename, str):
        raise ValueError("نام فایل ورودی الزامی است.")
    raw = filename.strip()
    if not raw or len(raw) > 128 or _CONTROL_CHARS_RE.search(raw):
        raise ValueError("نام فایل ورودی نامعتبر است.")
    if "/" in raw or "\\" in raw or ".." in raw or ":" in raw:
        raise ValueError("مسیر غیرمجاز در نام فایل شناسایی شد.")

    p = Path(raw)
    ext = p.suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("فرمت فایل مجاز نیست؛ فقط CSV، Parquet یا XLSX پذیرفته می‌شود.")

    stem = p.stem.strip()
    if not stem or stem.startswith(".") or not _SAFE_STEM_RE.match(stem):
        raise ValueError("نام فایل شامل کاراکترهای غیرمجاز است.")

    return f"{stem}{ext}", ext


def validate_upload_payload(
    raw_bytes: bytes,
    ext: str,
    content_type: str | None,
    max_bytes: int,
) -> None:
    """Verify upload payload size, MIME whitelist, magic bytes, and anti-zip-bomb / anti-XXE invariants."""
    if not raw_bytes:
        raise ValueError("فایل ارسالی خالی است.")
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError("حجم فایل ارسالی بیش از حد مجاز است.")

    if content_type:
        base_mime = content_type.split(";", 1)[0].strip().lower()
        if base_mime and base_mime not in ALLOWED_UPLOAD_MIMES:
            raise ValueError("نوع محتوای فایل (MIME) مجاز نیست.")

    if ext == ".parquet":
        if len(raw_bytes) < 8 or not (raw_bytes.startswith(b"PAR1") and raw_bytes.endswith(b"PAR1")):
            raise ValueError("ساختار باینری فایل Parquet نامعتبر است.")
    elif ext == ".xlsx":
        if not raw_bytes.startswith(b"PK\x03\x04"):
            raise ValueError("ساختار فایل Excel (.xlsx) نامعتبر است.")
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                infos = zf.infolist()
                if len(infos) > MAX_XLSX_ENTRIES:
                    raise ValueError("تعداد اجزای داخلی فایل Excel بیش از حد مجاز است.")
                total_uncompressed = 0
                for info in infos:
                    if ".." in info.filename or info.filename.startswith("/") or "\\" in info.filename:
                        raise ValueError("مسیر ناامن درون آرشیو Excel شناسایی شد.")
                    total_uncompressed += int(info.file_size)
                    if total_uncompressed > MAX_XLSX_UNCOMPRESSED_BYTES:
                        raise ValueError("حجم بازشده فایل Excel بیش از حد مجاز است.")
                    low = info.filename.lower()
                    if low.endswith(".xml") or low.endswith(".rels"):
                        sample = zf.read(info)[:65536]
                        if _XXE_PATTERN.search(sample):
                            raise ValueError("الگوی XML غیرمجاز در فایل Excel شناسایی شد.")
        except zipfile.BadZipFile as exc:
            raise ValueError("فایل Excel مخدوش است.") from exc
    elif ext == ".csv":
        if b"\x00" in raw_bytes[:8192]:
            raise ValueError("فایل CSV نباید شامل بایت‌های باینری باشد.")
        for magic in _BINARY_MAGIC_PREFIXES:
            if raw_bytes.startswith(magic):
                raise ValueError("محتوای باینری غیرمجاز در فایل CSV شناسایی شد.")
        try:
            raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("کدگذاری فایل CSV باید UTF-8 معتبر باشد.") from exc


def sanitize_module_name(module: str, *, allow_all: bool = False) -> str:
    """Strictly allowlist SANJEH module identifiers to prevent path traversal."""
    if not isinstance(module, str):
        raise ValueError("شناسه ماژول نامعتبر است.")
    clean = module.strip().upper()
    if "/" in clean or "\\" in clean or ".." in clean or _CONTROL_CHARS_RE.search(clean):
        raise ValueError("شناسه ماژول شامل کاراکترهای غیرمجاز است.")
    allowed = ALLOWED_MODULES if allow_all else (ALLOWED_MODULES - {"ALL"})
    if clean not in allowed:
        raise ValueError("شناسه ماژول در فهرست مجاز نیست.")
    return clean


def sanitize_identifier(val: str | None, max_len: int = 32, fallback: str = "export") -> str:
    """Sanitize arbitrary IDs for safe inclusion in Content-Disposition headers and logs."""
    if not val or not isinstance(val, str):
        return fallback
    cleaned = _SAFE_IDENT_RE.sub("", val.strip())[:max_len]
    return cleaned or fallback


def csv_neutralize_cell(val: Any) -> Any:
    """Prefix leading formula triggers (=, +, -, @, tab, CR) with single quote to stop spreadsheet injection."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{val}"
    return val


def validate_safe_filter_value(
    val: str | None,
    *,
    field_name: str,
    max_len: int = 96,
) -> str | None:
    """Validate query filter inputs against SQL/Polars injection, path traversal, and ReDoS payloads."""
    if val is None:
        return None
    clean = val.strip()
    if not clean:
        return None
    if len(clean) > max_len or _CONTROL_CHARS_RE.search(clean):
        raise ValueError(f"طول یا کاراکتر فیلتر {field_name} نامعتبر است.")
    if _PATH_TRAVERSAL_PATTERN.search(clean) or _SQLI_PATTERN.search(clean) or _REDOS_PATTERN.search(clean):
        raise ValueError(f"الگوی غیرمجاز در فیلتر {field_name} شناسایی شد.")
    return clean


def sanitize_validation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip echoed raw user inputs and internal context objects from 422 validation errors."""
    safe_list: list[dict[str, Any]] = []
    for err in errors[:20]:
        loc = [str(part) for part in err.get("loc", ())]
        safe_list.append(
            {
                "loc": loc,
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return safe_list
