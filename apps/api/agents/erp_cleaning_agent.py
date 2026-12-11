"""Deterministic, Zero-LLM-Math Iranian ERP Data-Cleaning Agent (P14).

Handles messy exports from Iranian ERPs (Rahkaran, Sepidar, Varangar, Mabna, raw CSV/XLSX/Parquet):
- Fuzzy Persian/English ERP header auto-mapping
- Persian/Arabic digit & character normalization + invisible ZWJ/RTL-override stripping
- Spreadsheet formula-injection neutralization (=, +, -, @, tab, CR)
- Mixed Jalali & Gregorian date parsing into canonical ISO Date + Jalali calendar fields
- Automatic Rial vs. Toman currency magnitude detection & consistent Toman normalization
- Duplicate invoice line deduplication, negative/return invoice separation, stockout/rejected-order extraction
- Corrupt row quarantine with exact 1-based row-level Persian diagnostics
- Strict Pandera schema gate returning READY / DEGRADED / BLOCKED + cleaned Parquet output
"""
from __future__ import annotations

import csv
import difflib
import io
import math
import os
import re
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import jdatetime
import pandera.polars as pa
import polars as pl

from apps.api.core.config import get_settings
from apps.api.core.security import sanitize_identifier

MAX_ERP_ROWS = 250_000
MAX_ERP_COLS = 200

SAMPLE_MESSY_ERP_FIXTURES: dict[str, dict[str, str]] = {
    "rahkaran_messy": {
        "vendor": "rahkaran",
        "label_fa": "همکاران سیستم · راهکاران (خروجی واقعی به هم‌ریخته)",
        "filename": "rahkaran_messy_1402_1403.csv",
    },
    "sepidar_messy": {
        "vendor": "sepidar",
        "label_fa": "سپیدار سیستم (فاکتور فروش و چک به هم‌ریخته)",
        "filename": "sepidar_messy_1403.csv",
    },
    "varangar_messy": {
        "vendor": "varangar",
        "label_fa": "پخش مویرگی ورآنگار (سفارش ردشده + ریال/تومان)",
        "filename": "varangar_messy_1403.csv",
    },
    "mabna_messy": {
        "vendor": "mabna",
        "label_fa": "نرم‌افزار مبنا (داده بدون موجودی قفسه + تزریق فرمول)",
        "filename": "mabna_messy_1403.csv",
    },
}

_PERSIAN_ARABIC_DIGIT_TRANS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫",
    "01234567890123456789.",
)
_ARABIC_LETTER_TRANS = str.maketrans(
    "يكىةۀ",
    "یکیهه",
)
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
_PERSIAN_DIGIT_RE = re.compile(r"[۰-۹٠-٩]")
_ARABIC_YE_KAF_RE = re.compile(r"[يكىةۀ]")
_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_DATE_EXTRACT_RE = re.compile(r"(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})")
_NUMBER_EXTRACT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_REJECTED_NUM_RE = re.compile(r"(?:ردشده|rejected|unfulfilled|کمبود|کسری)[^0-9]*(\d+(?:\.\d+)?)", re.I)

_HEADER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "date_raw": (
        "تاریخ فاکتور",
        "تاریخ شمسی",
        "تاریخ",
        "تاریخ سند",
        "تاریخ فروش",
        "تاریخ میلادی",
        "sale_date",
        "cal_date",
        "date",
        "invoice_date",
        "dt",
        "doc_date",
    ),
    "sku_id": (
        "کد کالا",
        "شناسه کالا",
        "کد محصول",
        "کد قلم",
        "sku_id",
        "product_id",
        "item_code",
        "item_id",
        "sku",
    ),
    "sku_name_fa": (
        "نام کالا",
        "شرح کالا",
        "عنوان کالا",
        "نام محصول",
        "sku_name",
        "sku_name_fa",
        "product_name",
        "item_name",
    ),
    "outlet_id": (
        "کد مشتری",
        "کد شعبه",
        "کد فروشگاه",
        "کد خریدار",
        "کد مشتری سوپرمارکت",
        "کد شعبه فروشگاه",
        "کد مرکز",
        "outlet_id",
        "node_id",
        "customer_id",
        "store_id",
        "store_nbr",
        "buyer_id",
    ),
    "region_id": (
        "منطقه",
        "کد منطقه",
        "استان",
        "شهر",
        "ناحیه",
        "region",
        "region_id",
        "province",
        "city",
    ),
    "category": (
        "گروه کالا",
        "دسته کالا",
        "دسته بندی",
        "طبقه کالا",
        "category",
        "family",
        "product_group",
    ),
    "qty": (
        "تعداد",
        "تعداد فروش",
        "مقدار",
        "مقدار فروش",
        "تعداد خالص",
        "qty",
        "qty_sold",
        "quantity",
        "observed_qty",
        "sales",
        "sale_amount",
    ),
    "unit_price": (
        "قیمت واحد",
        "فی",
        "فی فروش",
        "فی فروش ریال",
        "فی فروش تومان",
        "قیمت فروش",
        "نرخ واحد",
        "unit_price",
        "price",
        "list_price",
    ),
    "line_total": (
        "مبلغ کل",
        "مبلغ خالص",
        "مبلغ خالص فاکتور",
        "جمع کل",
        "مبلغ ریال",
        "مبلغ تومان",
        "مبلغ ردیف",
        "total_amount",
        "net_revenue",
        "net_revenue_toman",
        "sales_value",
        "gross_amount",
    ),
    "replacement_cost": (
        "بهای جایگزینی",
        "قیمت تمام شده",
        "بهای تمام شده",
        "بهای جایگزینی ریال",
        "بهای جایگزینی تومان",
        "هزینه جایگزینی",
        "replacement_cost",
        "daily_replacement_cost",
        "cogs",
        "unit_cost",
    ),
    "check_maturity_days": (
        "سررسید چک",
        "روز سررسید چک",
        "مدت چک",
        "مهلت تسویه",
        "سررسید تسویه",
        "check_maturity_days",
        "maturity_days",
        "payment_term_days",
    ),
    "stock_status": (
        "وضعیت قفسه",
        "سفارش ردشده",
        "وضعیت قفسه سفارش ردشده",
        "موجودی قفسه",
        "کسری موجودی",
        "تعداد سفارش ردشده",
        "is_stockout",
        "stock_on_hand",
        "rejected_visitor_orders_qty",
        "rejected_qty",
        "stock_status",
    ),
    "invoice_id": (
        "شماره فاکتور",
        "کد فاکتور",
        "شماره سند",
        "شماره برگه",
        "invoice_id",
        "invoice_no",
        "doc_no",
    ),
    "promo_discount_pct": (
        "درصد تخفیف",
        "نرخ تخفیف",
        "تخفیف",
        "promo_discount_pct",
        "discount_pct",
        "discount",
    ),
    "return_flag": (
        "نوع فاکتور",
        "مرجوعی",
        "برگشت از فروش",
        "is_return",
        "invoice_type",
    ),
    "currency_col": (
        "واحد پول",
        "ارز",
        "نوع ارز",
        "currency",
    ),
}

_CANONICAL_FIELD_DTYPE_FA: dict[str, str] = {
    "date_raw": "تاریخ جلالی/میلادی ← ISO Date",
    "sku_id": "شناسه استاندارد کالا (String)",
    "sku_name_fa": "شرح فارسی نرمال‌شده (String)",
    "outlet_id": "شناسه مشتری/شعبه (String)",
    "region_id": "منطقه جغرافیایی (String)",
    "category": "گروه کالایی (String)",
    "qty": "تعداد فروش (Float >= 0)",
    "unit_price": "قیمت واحد تومان (Float > 0)",
    "line_total": "مبلغ کل تومان (Float >= 0)",
    "replacement_cost": "بهای جایگزینی تومان (Float > 0)",
    "check_maturity_days": "سررسید چک روز (Int [0..365])",
    "stock_status": "وضعیت قفسه و سفارش ردشده (M2)",
    "invoice_id": "شناسه یکتای فاکتور (Deduplication)",
    "promo_discount_pct": "نرخ تخفیف [0..0.95]",
    "return_flag": "تفکیک فاکتور مرجوعی",
    "currency_col": "واحد پول ردیف (ریال/تومان)",
}

CLEANED_ERP_PANEL_SCHEMA = pa.DataFrameSchema(
    columns={
        "cal_date": pa.Column(pl.Date, nullable=False),
        "jalali_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}/\d{2}/\d{2}$"), nullable=False),
        "jalali_year": pa.Column(pl.Int32, pa.Check.in_range(1350, 1450), nullable=False),
        "jalali_month": pa.Column(pl.Int32, pa.Check.in_range(1, 12), nullable=False),
        "jalali_day": pa.Column(pl.Int32, pa.Check.in_range(1, 31), nullable=False),
        "outlet_id": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "sku_id": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "sku_name_fa": pa.Column(str, nullable=False),
        "region_id": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "category": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "observed_qty": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=False),
        "unit_price": pa.Column(pl.Float64, pa.Check.gt(0.0), nullable=False),
        "net_revenue_toman": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=False),
        "daily_replacement_cost": pa.Column(pl.Float64, pa.Check.gt(0.0), nullable=False),
        "is_stockout": pa.Column(pl.Boolean, nullable=False),
        "rejected_visitor_orders_qty": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=False),
        "check_maturity_days": pa.Column(pl.Int32, pa.Check.in_range(0, 365), nullable=False),
        "promo_discount_pct": pa.Column(pl.Float64, pa.Check.in_range(0.0, 0.95), nullable=False),
    },
    strict=False,
)


def normalize_persian_text(val: Any) -> tuple[str, dict[str, int]]:
    """Normalize Persian/Arabic digits, Arabic letters (ي/ك), and strip invisible RTL/ZWJ characters."""
    stats = {
        "persian_arabic_digits_fixed": 0,
        "arabic_ye_kaf_fixed": 0,
        "invisible_chars_stripped": 0,
    }
    if val is None:
        return "", stats
    s = str(val)
    if not s:
        return "", stats

    inv_matches = _INVISIBLE_CHARS_RE.findall(s)
    if inv_matches:
        stats["invisible_chars_stripped"] = len(inv_matches)
        s = _INVISIBLE_CHARS_RE.sub("", s)

    dig_matches = _PERSIAN_DIGIT_RE.findall(s)
    if dig_matches:
        stats["persian_arabic_digits_fixed"] = len(dig_matches)
    s = s.translate(_PERSIAN_ARABIC_DIGIT_TRANS)

    yk_matches = _ARABIC_YE_KAF_RE.findall(s)
    if yk_matches:
        stats["arabic_ye_kaf_fixed"] = len(yk_matches)
    s = s.translate(_ARABIC_LETTER_TRANS)

    s = re.sub(r"\s+", " ", s).strip()
    return s, stats


def sanitize_formula_injection_text(val: str) -> tuple[str, bool]:
    """Neutralize spreadsheet formula injection payloads (=, +, -, @, tab, CR)."""
    if not val:
        return val, False
    stripped = val.strip()
    if not stripped:
        return "", False
    if stripped[0] in _FORMULA_TRIGGER_PREFIXES:
        cleaned = stripped.lstrip("=+-@\t\r ").replace("|", " ").strip()
        return (cleaned if cleaned else "SANITIZED_CELL"), True
    return stripped, False


def _normalize_header_token(header: str) -> str:
    clean, _ = normalize_persian_text(header)
    clean = clean.lower()
    clean = re.sub(r"[_\-\/\\\(\)\[\]:\.]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def auto_map_erp_columns(columns: list[str]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Deterministically fuzzy-map Persian/English ERP headers to canonical SANJEH fields."""
    norm_synonyms: dict[str, dict[str, str]] = {}
    for canonical, aliases in _HEADER_SYNONYMS.items():
        norm_synonyms[canonical] = {_normalize_header_token(a): a for a in aliases}

    assigned: dict[str, str] = {}
    used_sources: set[str] = set()
    mappings: list[dict[str, Any]] = []

    # Pass 1: exact normalized matches (prioritize high-specificity columns)
    for col in columns:
        norm_col = _normalize_header_token(col)
        for canonical, syn_map in norm_synonyms.items():
            if canonical in assigned:
                continue
            if norm_col in syn_map:
                assigned[canonical] = col
                used_sources.add(col)
                mappings.append(
                    {
                        "source_col": col,
                        "target_col": canonical,
                        "match_method": "EXACT_ALIAS",
                        "confidence": 1.0,
                        "dtype_fa": _CANONICAL_FIELD_DTYPE_FA.get(canonical, "فیلد استاندارد"),
                        "contract_status": "تبدیل جلالی" if canonical == "date_raw" else "تاییدشده",
                    }
                )
                break

    # Pass 2: fuzzy / substring matching for unseen Iranian ERP column variants
    for col in columns:
        if col in used_sources:
            continue
        norm_col = _normalize_header_token(col)
        if not norm_col:
            continue
        best_canonical: str | None = None
        best_score = 0.0
        for canonical, syn_map in norm_synonyms.items():
            if canonical in assigned:
                continue
            for syn in syn_map:
                if len(syn) >= 4 and (syn in norm_col or norm_col in syn):
                    score = 0.88 if len(norm_col) >= 4 else 0.72
                else:
                    score = difflib.SequenceMatcher(None, norm_col, syn).ratio()
                if score > best_score:
                    best_score = score
                    best_canonical = canonical
        if best_canonical and best_score >= 0.78:
            assigned[best_canonical] = col
            used_sources.add(col)
            mappings.append(
                {
                    "source_col": col,
                    "target_col": best_canonical,
                    "match_method": "FUZZY_MATCH",
                    "confidence": round(best_score, 3),
                    "dtype_fa": _CANONICAL_FIELD_DTYPE_FA.get(best_canonical, "فیلد استاندارد"),
                    "contract_status": "تبدیل جلالی" if best_canonical == "date_raw" else "تاییدشده",
                }
            )

    return assigned, mappings


def parse_messy_number(raw: Any) -> float | None:
    """Parse messy Persian/Arabic/formatted numbers (e.g. '۱,۸۹۰,۰۰۰ ریال') into finite float."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None

    s, _ = normalize_persian_text(str(raw))
    if not s:
        return None
    s = s.replace(",", "").replace("٬", "").replace(" ", "")
    for token in ("ریال", "تومان", "rial", "toman", "irr", "irt", "%"):
        s = re.sub(re.escape(token), "", s, flags=re.I)
    m = _NUMBER_EXTRACT_RE.search(s)
    if not m:
        return None
    try:
        val = float(m.group(0))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_mixed_iran_date(raw: Any) -> tuple[date, str, int, int, int, str] | None:
    """Parse mixed Jalali ('1403/08/15', '1403-8-5') and Gregorian ('2024-11-05') dates safely."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        g = raw.date()
        jd = jdatetime.date.fromgregorian(date=g)
        return g, f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}", int(jd.year), int(jd.month), int(jd.day), "gregorian"
    if isinstance(raw, date):
        jd = jdatetime.date.fromgregorian(date=raw)
        return raw, f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}", int(jd.year), int(jd.month), int(jd.day), "gregorian"

    s, _ = normalize_persian_text(str(raw))
    if not s:
        return None

    m = _DATE_EXTRACT_RE.search(s)
    if not m:
        return None
    y, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))

    if 1300 <= y <= 1499:
        try:
            jd = jdatetime.date(y, mo, dy)
            g = jd.togregorian()
            return g, f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}", int(jd.year), int(jd.month), int(jd.day), "jalali"
        except Exception:
            return None

    if 1900 <= y <= 2100:
        try:
            g = date(y, mo, dy)
            jd = jdatetime.date.fromgregorian(date=g)
            return g, f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}", int(jd.year), int(jd.month), int(jd.day), "gregorian"
        except Exception:
            return None

    return None


def _parse_stock_and_rejected(raw: Any, source_col_name: str | None) -> tuple[bool, float]:
    """Extract (is_stockout, rejected_visitor_orders_qty) from Persian/English status text or numeric value."""
    if raw is None:
        return False, 0.0
    s, _ = normalize_persian_text(str(raw))
    if not s:
        return False, 0.0

    low = s.lower()
    col_norm = _normalize_header_token(source_col_name or "")

    # Explicitly handle numeric-only stock_status columns
    num_only = parse_messy_number(s) if re.fullmatch(r"[\s0-9.,+\-۰-۹٠-٩]+", s) else None
    if num_only is not None:
        if any(tok in col_norm for tok in ("ردشده", "rejected", "unfulfilled", "کسری", "کمبود")):
            return (num_only > 0.0), max(0.0, float(num_only))
        if any(tok in col_norm for tok in ("stockout", "is stockout")):
            return (num_only > 0.0), 0.0
        # Assume stock_on_hand: 0 means stockout
        return (num_only <= 0.0), 0.0

    is_out = any(tok in low for tok in ("ناموجود", "اتمام", "کسری", "ردشده", "stockout", "out_of_stock", "out of stock", "true", "yes"))
    rej_match = _REJECTED_NUM_RE.search(s)
    rej_qty = float(rej_match.group(1)) if rej_match else (1.0 if ("ردشده" in low or "rejected" in low) else 0.0)
    if rej_qty > 0.0:
        is_out = True
    return is_out, max(0.0, rej_qty)


def _detect_csv_delimiter(sample_text: str) -> str:
    first_lines = "\n".join(sample_text.splitlines()[:5])
    counts = {sep: first_lines.count(sep) for sep in (",", ";", "\t")}
    best_sep = max(counts, key=lambda k: counts[k])
    return best_sep if counts[best_sep] > 0 else ","


def load_raw_erp_bytes(raw_bytes: bytes, ext: str) -> pl.DataFrame:
    """Safely load CSV/XLSX/Parquet bytes preserving messy string values for cleaning."""
    norm_ext = ext.lower()
    if norm_ext == ".parquet":
        return pl.read_parquet(io.BytesIO(raw_bytes))

    if norm_ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        try:
            ws = wb.active
            if ws is None:
                raise ValueError("برگ فعال در فایل اکسل یافت نشد.")
            rows: list[list[str | None]] = []
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx > MAX_ERP_ROWS:
                    raise ValueError("تعداد ردیف‌های فایل بیش از سقف مجاز است.")
                rows.append([None if c is None else str(c) for c in row[:MAX_ERP_COLS]])
        finally:
            wb.close()
        if len(rows) < 2:
            raise ValueError("فایل اکسل خالی یا بدون ردیف داده است.")
        raw_headers = [c if c is not None and str(c).strip() else f"col_{i}" for i, c in enumerate(rows[0])]
        # Deduplicate duplicate column names deterministically
        seen_h: dict[str, int] = {}
        headers: list[str] = []
        for h in raw_headers:
            cnt = seen_h.get(h, 0)
            seen_h[h] = cnt + 1
            headers.append(h if cnt == 0 else f"{h}_{cnt}")
        padded = [r + [None] * (len(headers) - len(r)) for r in rows[1:]]
        return pl.DataFrame(padded, schema={h: pl.Utf8 for h in headers}, orient="row")

    # CSV path: decode UTF-8-SIG and parse all columns as Utf8 so Jalali/Persian values are never lost
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    sep = _detect_csv_delimiter(text[:8192])
    df = pl.read_csv(
        io.BytesIO(text.encode("utf-8")),
        separator=sep,
        infer_schema_length=0,
        truncate_ragged_lines=True,
        ignore_errors=True,
        n_rows=MAX_ERP_ROWS,
    )
    if df.width > MAX_ERP_COLS:
        raise ValueError("تعداد ستون‌های فایل بیش از سقف مجاز است.")
    return df


def _resolve_safe_cleaned_dir(dataset_id: str, output_root: Path | None = None) -> tuple[str, Path]:
    safe_id = sanitize_identifier(dataset_id, max_len=48, fallback=f"erp_{uuid.uuid4().hex[:8]}")
    base_dir = (output_root or (get_settings().root_dir / "data" / "processed" / "erp_cleaned")).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    target_dir = (base_dir / safe_id).resolve()
    if not target_dir.is_relative_to(base_dir) or target_dir == base_dir:
        raise ValueError("مسیر ذخیره‌سازی دیتاست پاک‌سازی‌شده خارج از محدوده مجاز است.")
    target_dir.mkdir(parents=True, exist_ok=True)
    return safe_id, target_dir


def generate_sample_messy_erp_csv(preset_name: str = "rahkaran_messy") -> tuple[str, str, bytes]:
    """Generate deterministic realistic messy Iranian ERP CSV exports for live testing & Selection-Day demo."""
    if preset_name not in SAMPLE_MESSY_ERP_FIXTURES:
        raise ValueError(f"فیکسچر نمونه نامعتبر است: {preset_name}")

    meta = SAMPLE_MESSY_ERP_FIXTURES[preset_name]
    vendor = meta["vendor"]
    filename = meta["filename"]

    p_digits = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
    a_digits = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

    def to_persian_num(v: int | float | str) -> str:
        return str(v).translate(p_digits)

    def to_arabic_num(v: int | float | str) -> str:
        return str(v).translate(a_digits)

    if vendor == "rahkaran":
        headers = [
            "تاریخ فاکتور",
            "کد کالا",
            "نام کالا",
            "کد مشتری",
            "منطقه",
            "گروه کالا",
            "تعداد",
            "فی فروش ریال",
            "مبلغ کل",
            "بهای جایگزینی",
            "سررسید چک",
            "وضعیت قفسه/سفارش ردشده",
            "شماره فاکتور",
            "درصد تخفیف",
        ]
        span_days = 380  # Unlocks 7d / 14d / 30d / 90d horizons cleanly
    elif vendor == "sepidar":
        headers = [
            "تاریخ سند",
            "شناسه کالا",
            "شرح کالا",
            "کد خریدار",
            "استان",
            "دسته کالا",
            "مقدار فروش",
            "قیمت واحد",
            "جمع کل",
            "بهای تمام شده",
            "مدت چک",
            "موجودی قفسه",
            "شماره سند",
            "نرخ تخفیف",
        ]
        span_days = 195
    elif vendor == "varangar":
        headers = [
            "تاریخ شمسی",
            "کد کالا",
            "نام کالا",
            "کد مشتری سوپرمارکت",
            "ناحیه",
            "گروه کالا",
            "تعداد فروش",
            "فی فروش ریال",
            "مبلغ خالص فاکتور",
            "بهای جایگزینی ریال",
            "سررسید چک",
            "سفارش ردشده",
            "کد فاکتور",
            "تخفیف",
        ]
        span_days = 140
    else:  # mabna
        headers = [
            "تاریخ",
            "کد محصول",
            "عنوان کالا",
            "کد مشتری",
            "شهر",
            "دسته بندی",
            "تعداد",
            "قیمت فروش",
            "مبلغ کل",
            "بهای جایگزینی",
            "مهلت تسویه",
            "شماره فاکتور",
            "درصد تخفیف",
        ]
        span_days = 110

    skus = [
        ("SKU-4021", "روغن سرخ‌كردني آفتاب ۱.۸ ليتري", "روغن و خواربار", 189_000, 145_000),
        ("SKU-5011", "مايع ظرفشويي ليمويي ۱ ليتري", "شوینده و بهداشتی", 74_000, 54_000),
        ("SKU-6011", "شير كم‌چرب بطري ۱ ليتري", "لبنیات", 36_500, 27_500),
        ("SKU-7011", "نوشابه گازدار ۱.۵ ليتري", "نوشیدنی", 41_000, 29_000),
    ]
    outlets = [
        ("OUT-001", "تهران\u200cبزرگ"),
        ("OUT-002", "اصفهان\u200dمركزي"),
        ("OUT-003", "خراسان\u200fرضوي"),
    ]

    start_g = date(2024, 2, 10)
    rows: list[list[str]] = []
    step_days = 2 if span_days > 250 else 1
    row_seq = 0
    for day_offset in range(0, span_days, step_days):
        cur_g = date.fromordinal(start_g.toordinal() + day_offset)
        jd = jdatetime.date.fromgregorian(date=cur_g)
        for out_idx, (out_id, reg_name) in enumerate(outlets):
            sku_idx = (day_offset + out_idx) % len(skus)
            sku_id, sku_name, cat, base_toman, base_cogs = skus[sku_idx]
            row_seq += 1

            # Mix Jalali (Persian digits, short dash, standard) and Gregorian formats
            if row_seq % 5 == 0:
                date_str = cur_g.strftime("%Y-%m-%d")
            elif row_seq % 3 == 0:
                date_str = to_persian_num(f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}")
            else:
                date_str = f"{jd.year}-{jd.month}-{jd.day}"

            qty_val = 6 + ((row_seq * 3 + out_idx) % 18)
            disc_pct = 5 if row_seq % 7 == 0 else 0
            unit_toman = int(base_toman * (1.0 + 0.04 * (day_offset / max(1, span_days))))
            cogs_toman = int(base_cogs * (1.0 + 0.04 * (day_offset / max(1, span_days))))

            # Rial vs Toman formatting
            use_rial = vendor in {"rahkaran", "varangar"}
            mult = 10 if use_rial else 1
            price_val = unit_toman * mult
            total_val = qty_val * price_val
            cogs_val = cogs_toman * mult

            qty_str = to_persian_num(qty_val) if row_seq % 4 == 0 else (to_arabic_num(qty_val) if row_seq % 6 == 0 else str(qty_val))
            price_str = f"{price_val:,}" if row_seq % 2 == 0 else to_persian_num(f"{price_val:,}")
            total_str = f"{total_val:,}"
            cogs_str = f"{cogs_val:,}"
            chk_str = to_persian_num(30 + (out_idx * 15))
            inv_id = f"INV-{10000 + row_seq}"

            # Inject realistic anomalies on deterministic rows
            eff_sku_name = sku_name
            if row_seq == 4:
                eff_sku_name = f"=CMD|' /C calc'!A0 {sku_name}"
            elif row_seq == 8:
                eff_sku_name = f"@SUM(1+1) {sku_name}"

            stock_str = "موجود"
            if vendor != "mabna":
                if row_seq % 11 == 0:
                    stock_str = f"سفارش ردشده:{to_persian_num(4)}"
                elif row_seq % 17 == 0:
                    stock_str = "ناموجود"

            rec = [
                date_str,
                sku_id,
                eff_sku_name,
                out_id,
                reg_name,
                cat,
                qty_str,
                price_str,
                total_str,
                cogs_str,
                chk_str,
            ]
            if vendor != "mabna":
                rec.append(stock_str)
            rec.extend([inv_id, f"{disc_pct}%"])
            rows.append(rec)

            # Duplicate invoice line (should be deduplicated)
            if row_seq in (6, 18):
                rows.append(list(rec))

            # Return/negative invoice line (should be separated cleanly without corrupting gross demand)
            if row_seq in (10, 22):
                ret_rec = list(rec)
                ret_rec[6] = "-3"
                ret_rec[8] = f"-{3 * price_val}"
                ret_rec[-2] = f"RET-{10000 + row_seq}"
                rows.append(ret_rec)

    # Inject 3 corrupt rows to verify exact Persian row-level quarantine diagnostics
    bad_row_date = list(rows[0])
    bad_row_date[0] = "۱۴۰۳/۱۳/۴۵"  # Invalid Jalali month/day
    bad_row_date[-2] = "BAD-DATE-1"
    rows.insert(5, bad_row_date)

    bad_row_qty = list(rows[1])
    bad_row_qty[6] = "نامشخص"
    bad_row_qty[-2] = "BAD-QTY-2"
    rows.insert(12, bad_row_qty)

    bad_row_sku = list(rows[2])
    bad_row_sku[1] = ""
    bad_row_sku[-2] = "BAD-SKU-3"
    rows.insert(19, bad_row_sku)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return vendor, filename, buf.getvalue().encode("utf-8-sig")


class ERPCleaningAgent:
    """Deterministic Polars + Pandera Iranian ERP Data-Cleaning Agent."""

    def run(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        erp_vendor: str = "auto",
        dataset_id: str | None = None,
        output_root: Path | None = None,
    ) -> tuple[pl.DataFrame | None, pl.DataFrame | None, dict[str, Any]]:
        t0 = time.perf_counter()
        ext = Path(filename).suffix.lower()
        raw_df = load_raw_erp_bytes(raw_bytes, ext)

        raw_row_count = int(raw_df.height)
        raw_col_count = int(raw_df.width)
        assigned, mappings = auto_map_erp_columns(list(raw_df.columns))

        audit_steps: list[dict[str, Any]] = [
            {
                "step": "header_auto_mapping",
                "title_fa": "نگاشت هوشمند سرستون‌های ERP ایران",
                "detail_fa": f"{len(assigned)} ستون استاندارد از {raw_col_count} ستون فایل شناسایی و نگاشت شد.",
                "mapped_count": len(assigned),
            }
        ]

        missing_required = [k for k in ("date_raw", "sku_id", "outlet_id", "qty") if k not in assigned]
        ds_id = dataset_id or f"erp_{Path(filename).stem}_{uuid.uuid4().hex[:6]}"
        safe_ds_id, cleaned_dir = _resolve_safe_cleaned_dir(ds_id, output_root=output_root)

        anomalies: dict[str, int] = {
            "persian_arabic_digits_fixed": 0,
            "arabic_ye_kaf_fixed": 0,
            "invisible_chars_stripped": 0,
            "formula_injections_neutralized": 0,
            "jalali_dates_parsed": 0,
            "gregorian_dates_parsed": 0,
            "rial_rows_converted": 0,
            "duplicates_removed": 0,
            "returns_separated": 0,
            "stockout_rows_detected": 0,
            "rejected_orders_detected": 0,
            "quarantined_row_count": 0,
        }

        if missing_required:
            missing_fa = ", ".join(missing_required)
            report = {
                "dataset_id": safe_ds_id,
                "source_filename": filename,
                "erp_vendor": erp_vendor,
                "gate_status": "BLOCKED",
                "quality_score": 20.0,
                "raw_row_count": raw_row_count,
                "cleaned_row_count": 0,
                "quarantined_row_count": raw_row_count,
                "anomalies_fixed": anomalies,
                "currency_normalization": {
                    "detected_currency": "UNKNOWN",
                    "normalized_currency": "TOMAN",
                    "conversion_factor": 1.0,
                    "rial_rows_converted": 0,
                    "detection_method": "SKIPPED",
                    "explanation_fa": "به‌دلیل نبود ستون‌های الزامی تاریخ، کالا، مشتری یا تعداد، تشخیص واحد پول متوقف شد.",
                },
                "column_mappings": mappings,
                "quarantined_rows": [],
                "returns_summary": {"count": 0, "total_qty": 0.0, "total_value_toman": 0.0},
                "module_readiness": {f"M{i}": "BLOCKED" for i in range(1, 10)},
                "warnings_fa": [
                    f"ستون‌های الزامی ERP در فایل یافت نشدند: {missing_fa}"
                ],
                "audit_trace": audit_steps,
                "cleaned_parquet_path": None,
                "returns_parquet_path": None,
                "pandera_validated": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return None, None, report

        # Inspect currency signals from column names and sample prices
        price_col_src = assigned.get("unit_price")
        total_col_src = assigned.get("line_total")
        cogs_col_src = assigned.get("replacement_cost")
        currency_col_src = assigned.get("currency_col")

        header_norm_price = _normalize_header_token(price_col_src or total_col_src or "")
        header_mentions_rial = any(tok in header_norm_price for tok in ("ریال", "rial", "irr"))
        header_mentions_toman = any(tok in header_norm_price for tok in ("تومان", "toman", "irt"))

        # Pre-scan positive prices to determine magnitude-based Rial vs Toman
        sample_prices: list[float] = []
        if price_col_src:
            for v in raw_df[price_col_src].head(300).to_list():
                num = parse_messy_number(v)
                if num is not None and num > 0:
                    sample_prices.append(num)
        elif total_col_src and assigned.get("qty"):
            for tot_v, qty_v in zip(raw_df[total_col_src].head(300).to_list(), raw_df[assigned["qty"]].head(300).to_list()):
                t_num = parse_messy_number(tot_v)
                q_num = parse_messy_number(qty_v)
                if t_num is not None and q_num is not None and q_num > 0 and t_num > 0:
                    sample_prices.append(t_num / q_num)

        median_raw_price = sorted(sample_prices)[len(sample_prices) // 2] if sample_prices else 0.0
        global_rial_mode = False
        detection_method = "TOMAN_BASELINE"
        if header_mentions_rial and not header_mentions_toman:
            global_rial_mode = True
            detection_method = "HEADER_KEYWORD_RIAL"
        elif header_mentions_toman:
            global_rial_mode = False
            detection_method = "HEADER_KEYWORD_TOMAN"
        elif median_raw_price >= 1_000_000.0:
            global_rial_mode = True
            detection_method = "MAGNITUDE_HEURISTIC_GE_1M"

        # Iterate rows deterministically for Persian cleaning, date conversion, injection neutralization, and quarantine
        valid_records: list[dict[str, Any]] = []
        return_records: list[dict[str, Any]] = []
        quarantined_rows: list[dict[str, Any]] = []
        row_currencies_seen: set[str] = set()

        def _clean_text_field(raw_val: Any) -> str:
            txt, st = normalize_persian_text(raw_val)
            anomalies["persian_arabic_digits_fixed"] += st["persian_arabic_digits_fixed"]
            anomalies["arabic_ye_kaf_fixed"] += st["arabic_ye_kaf_fixed"]
            anomalies["invisible_chars_stripped"] += st["invisible_chars_stripped"]
            cleaned, injected = sanitize_formula_injection_text(txt)
            if injected:
                anomalies["formula_injections_neutralized"] += 1
            return cleaned

        def _clean_num_field(raw_val: Any) -> float | None:
            if raw_val is not None:
                _, st = normalize_persian_text(raw_val)
                anomalies["persian_arabic_digits_fixed"] += st["persian_arabic_digits_fixed"]
                anomalies["arabic_ye_kaf_fixed"] += st["arabic_ye_kaf_fixed"]
                anomalies["invisible_chars_stripped"] += st["invisible_chars_stripped"]
                if isinstance(raw_val, str) and raw_val.strip().startswith(("=", "@")):
                    anomalies["formula_injections_neutralized"] += 1
            return parse_messy_number(raw_val)

        dicts = raw_df.to_dicts()
        for row_idx, row in enumerate(dicts, start=1):
            # Date
            parsed_date = parse_mixed_iran_date(row.get(assigned["date_raw"]))
            if parsed_date is None:
                quarantined_rows.append(
                    {
                        "source_row_number": row_idx,
                        "reason_code": "INVALID_DATE",
                        "reason_fa": "تاریخ جلالی یا میلادی نامعتبر یا غیرقابل تبدیل است.",
                        "raw_preview": str(row.get(assigned["date_raw"]) or "")[:64],
                    }
                )
                continue
            cal_d, j_str, jy, jm, jd, date_fmt = parsed_date
            if date_fmt == "jalali":
                anomalies["jalali_dates_parsed"] += 1
            else:
                anomalies["gregorian_dates_parsed"] += 1

            # Keys
            sku_id = _clean_text_field(row.get(assigned["sku_id"]))
            outlet_id = _clean_text_field(row.get(assigned["outlet_id"]))
            if not sku_id or not outlet_id:
                quarantined_rows.append(
                    {
                        "source_row_number": row_idx,
                        "reason_code": "MISSING_KEY",
                        "reason_fa": "کد کالا یا کد مشتری خالی است.",
                        "raw_preview": f"sku={sku_id or '-'} | outlet={outlet_id or '-'}",
                    }
                )
                continue

            sku_name_fa = _clean_text_field(row.get(assigned["sku_name_fa"])) if "sku_name_fa" in assigned else sku_id
            if not sku_name_fa:
                sku_name_fa = sku_id
            region_id = _clean_text_field(row.get(assigned["region_id"])) if "region_id" in assigned else "تهران بزرگ"
            if not region_id:
                region_id = "تهران بزرگ"
            category = _clean_text_field(row.get(assigned["category"])) if "category" in assigned else "کالای مصرفی"
            if not category:
                category = "کالای مصرفی"
            invoice_id = _clean_text_field(row.get(assigned["invoice_id"])) if "invoice_id" in assigned else f"ROW-{row_idx}"

            qty_val = _clean_num_field(row.get(assigned["qty"]))
            if qty_val is None:
                quarantined_rows.append(
                    {
                        "source_row_number": row_idx,
                        "reason_code": "INVALID_NUMERIC",
                        "reason_fa": "مقدار تعداد فروش عددی نیست یا مخدوش است.",
                        "raw_preview": str(row.get(assigned["qty"]) or "")[:64],
                    }
                )
                continue

            # Stock status & rejected orders
            is_stockout = False
            rejected_qty = 0.0
            if "stock_status" in assigned:
                raw_stock = row.get(assigned["stock_status"])
                if raw_stock is not None:
                    txt_stock, st_s = normalize_persian_text(raw_stock)
                    anomalies["persian_arabic_digits_fixed"] += st_s["persian_arabic_digits_fixed"]
                    anomalies["arabic_ye_kaf_fixed"] += st_s["arabic_ye_kaf_fixed"]
                    anomalies["invisible_chars_stripped"] += st_s["invisible_chars_stripped"]
                    is_stockout, rejected_qty = _parse_stock_and_rejected(txt_stock, assigned["stock_status"])

            # Price & total
            unit_price_raw = _clean_num_field(row.get(price_col_src)) if price_col_src else None
            line_total_raw = _clean_num_field(row.get(total_col_src)) if total_col_src else None
            cogs_raw = _clean_num_field(row.get(cogs_col_src)) if cogs_col_src else None

            # Row currency check
            row_is_rial = global_rial_mode
            if currency_col_src and row.get(currency_col_src) is not None:
                c_txt = _clean_text_field(row.get(currency_col_src)).lower()
                if any(tok in c_txt for tok in ("ریال", "rial", "irr")):
                    row_is_rial = True
                    row_currencies_seen.add("RIAL")
                elif any(tok in c_txt for tok in ("تومان", "toman", "irt")):
                    row_is_rial = False
                    row_currencies_seen.add("TOMAN")
            else:
                row_currencies_seen.add("RIAL" if row_is_rial else "TOMAN")

            # Check row-level explicit Rial unit suffix in price cell
            if price_col_src and isinstance(row.get(price_col_src), str):
                p_low = _clean_text_field(row.get(price_col_src)).lower()
                if "ریال" in p_low or "rial" in p_low:
                    row_is_rial = True
                    row_currencies_seen.add("RIAL")
                elif "تومان" in p_low or "toman" in p_low:
                    row_is_rial = False
                    row_currencies_seen.add("TOMAN")

            scale = 0.1 if row_is_rial else 1.0
            if row_is_rial:
                anomalies["rial_rows_converted"] += 1

            unit_price = (unit_price_raw * scale) if unit_price_raw is not None else None
            line_total = (line_total_raw * scale) if line_total_raw is not None else None
            cogs_val = (cogs_raw * scale) if cogs_raw is not None else None

            if (unit_price is None or unit_price <= 0) and line_total is not None and abs(qty_val) > 1e-9:
                unit_price = abs(line_total) / abs(qty_val)

            # Check return/credit invoice separation
            is_return_flag = False
            if "return_flag" in assigned and row.get(assigned["return_flag"]) is not None:
                rf_txt = _clean_text_field(row.get(assigned["return_flag"])).lower()
                is_return_flag = any(tok in rf_txt for tok in ("مرجوع", "برگشت", "return", "credit"))

            if qty_val < 0 or (line_total is not None and line_total < 0) or is_return_flag:
                abs_qty = abs(float(qty_val))
                eff_p = float(unit_price) if (unit_price is not None and unit_price > 0) else 0.0
                eff_tot = abs(float(line_total)) if line_total is not None else (abs_qty * eff_p)
                anomalies["returns_separated"] += 1
                return_records.append(
                    {
                        "cal_date": cal_d,
                        "jalali_date": j_str,
                        "outlet_id": outlet_id,
                        "sku_id": sku_id,
                        "invoice_id": invoice_id,
                        "return_qty": abs_qty,
                        "return_value_toman": eff_tot,
                    }
                )
                continue

            if unit_price is None or unit_price <= 0:
                if is_stockout and qty_val == 0 and sample_prices:
                    unit_price = max(1.0, median_raw_price * scale)
                else:
                    quarantined_rows.append(
                        {
                            "source_row_number": row_idx,
                            "reason_code": "INVALID_NUMERIC",
                            "reason_fa": "قیمت واحد یا مبلغ فاکتور نامعتبر است.",
                            "raw_preview": f"price={row.get(price_col_src) if price_col_src else None} | total={row.get(total_col_src) if total_col_src else None}",
                        }
                    )
                    continue

            if line_total is None or line_total < 0:
                line_total = float(qty_val) * float(unit_price)

            if cogs_val is None or cogs_val <= 0:
                cogs_val = round(float(unit_price) * 0.76, 2)

            chk_days_raw = _clean_num_field(row.get(assigned["check_maturity_days"])) if "check_maturity_days" in assigned else 30.0
            chk_days = int(max(0, min(365, round(chk_days_raw if chk_days_raw is not None else 30.0))))

            disc_raw = _clean_num_field(row.get(assigned["promo_discount_pct"])) if "promo_discount_pct" in assigned else 0.0
            disc_val = float(disc_raw) if disc_raw is not None else 0.0
            if disc_val > 1.0:
                disc_val = disc_val / 100.0
            disc_val = max(0.0, min(0.95, disc_val))

            if is_stockout:
                anomalies["stockout_rows_detected"] += 1
            if rejected_qty > 0.0:
                anomalies["rejected_orders_detected"] += 1

            valid_records.append(
                {
                    "cal_date": cal_d,
                    "jalali_date": j_str,
                    "jalali_year": jy,
                    "jalali_month": jm,
                    "jalali_day": jd,
                    "invoice_id": invoice_id,
                    "outlet_id": outlet_id,
                    "sku_id": sku_id,
                    "sku_name_fa": sku_name_fa,
                    "region_id": region_id,
                    "category": category,
                    "observed_qty": float(qty_val),
                    "unit_price": float(unit_price),
                    "net_revenue_toman": float(line_total),
                    "daily_replacement_cost": float(cogs_val),
                    "is_stockout": bool(is_stockout),
                    "rejected_visitor_orders_qty": float(rejected_qty),
                    "check_maturity_days": chk_days,
                    "promo_discount_pct": float(disc_val),
                }
            )

        anomalies["quarantined_row_count"] = len(quarantined_rows)
        detected_currency = (
            "MIXED"
            if len(row_currencies_seen) > 1
            else (next(iter(row_currencies_seen)) if row_currencies_seen else ("RIAL" if global_rial_mode else "TOMAN"))
        )
        currency_norm = {
            "detected_currency": detected_currency,
            "normalized_currency": "TOMAN",
            "conversion_factor": 0.1 if detected_currency == "RIAL" else 1.0,
            "rial_rows_converted": anomalies["rial_rows_converted"],
            "detection_method": detection_method,
            "explanation_fa": (
                f"واحد پول {'ریال (تبدیل ÷ ۱۰ به تومان)' if detected_currency == 'RIAL' else ('ترکیبی ریال/تومان' if detected_currency == 'MIXED' else 'تومان')} شناسایی و برای {anomalies['rial_rows_converted']} ردیف ریالی به تومان استاندارد شد."
            ),
        }

        audit_steps.append(
            {
                "step": "persian_text_and_security_normalization",
                "title_fa": "نرمال‌سازی متون فارسی، ارقام و خنثی‌سازی تزریق فرمول",
                "detail_fa": (
                    f"{anomalies['persian_arabic_digits_fixed']} رقم فارسی/عربی، "
                    f"{anomalies['arabic_ye_kaf_fixed']} حرف ي/ك عربی، "
                    f"{anomalies['invisible_chars_stripped']} کاراکتر نامرئی و "
                    f"{anomalies['formula_injections_neutralized']} تزریق فرمول خنثی شد."
                ),
            }
        )
        audit_steps.append(
            {
                "step": "mixed_jalali_currency_and_returns",
                "title_fa": "تبدیل تقویم ترکیبی جلالی/میلادی، یکسان‌سازی ریال/تومان و تفکیک مرجوعی",
                "detail_fa": (
                    f"{anomalies['jalali_dates_parsed']} تاریخ جلالی + {anomalies['gregorian_dates_parsed']} تاریخ میلادی تبدیل شد؛ "
                    f"{anomalies['returns_separated']} فاکتور مرجوعی تفکیک و {anomalies['quarantined_row_count']} ردیف معیوب قرنطینه شد."
                ),
            }
        )

        returns_df: pl.DataFrame | None = None
        returns_parquet_path: str | None = None
        if return_records:
            returns_df = pl.DataFrame(return_records)
            ret_path = (cleaned_dir / "returns_erp.parquet").resolve()
            if ret_path.is_relative_to(cleaned_dir):
                returns_df.write_parquet(ret_path)
                returns_parquet_path = str(ret_path)

        returns_summary = {
            "count": len(return_records),
            "total_qty": round(sum(r["return_qty"] for r in return_records), 2),
            "total_value_toman": round(sum(r["return_value_toman"] for r in return_records), 2),
        }

        if len(valid_records) < 20:
            warnings_fa = [
                f"تعداد ردیف‌های معتبر پس از قرنطینه ({len(valid_records)}) کمتر از حداقل ۲۰ ردیف است؛ دروازه سلامت مسدود شد."
            ]
            report = {
                "dataset_id": safe_ds_id,
                "source_filename": filename,
                "erp_vendor": erp_vendor,
                "gate_status": "BLOCKED",
                "quality_score": round(max(5.0, min(55.0, (len(valid_records) / max(1, raw_row_count)) * 55.0)), 1),
                "raw_row_count": raw_row_count,
                "cleaned_row_count": len(valid_records),
                "quarantined_row_count": len(quarantined_rows),
                "anomalies_fixed": anomalies,
                "currency_normalization": currency_norm,
                "column_mappings": mappings,
                "quarantined_rows": quarantined_rows[:50],
                "returns_summary": returns_summary,
                "module_readiness": {f"M{i}": "BLOCKED" for i in range(1, 10)},
                "warnings_fa": warnings_fa,
                "audit_trace": audit_steps,
                "cleaned_parquet_path": None,
                "returns_parquet_path": returns_parquet_path,
                "pandera_validated": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return None, returns_df, report

        # Deduplicate exact duplicate invoice lines before panel aggregation
        valid_df = pl.DataFrame(valid_records)
        dedup_keys = ["invoice_id", "cal_date", "outlet_id", "sku_id", "observed_qty", "unit_price"]
        before_dedup = int(valid_df.height)
        valid_df = valid_df.unique(subset=dedup_keys, maintain_order=True)
        anomalies["duplicates_removed"] = before_dedup - int(valid_df.height)

        # Aggregate to unique daily panel grain (cal_date, outlet_id, sku_id)
        cleaned_df = (
            valid_df.with_columns(
                (pl.col("observed_qty") * pl.col("unit_price")).alias("_qty_x_price"),
                (pl.col("observed_qty") * pl.col("daily_replacement_cost")).alias("_qty_x_cogs"),
            )
            .group_by(["cal_date", "jalali_date", "jalali_year", "jalali_month", "jalali_day", "outlet_id", "sku_id"])
            .agg(
                pl.col("sku_name_fa").first(),
                pl.col("region_id").first(),
                pl.col("category").first(),
                pl.col("observed_qty").sum().cast(pl.Float64),
                pl.col("_qty_x_price").sum().alias("_sum_pxq"),
                pl.col("_qty_x_cogs").sum().alias("_sum_cxq"),
                pl.col("unit_price").mean().alias("_mean_price"),
                pl.col("daily_replacement_cost").mean().alias("_mean_cogs"),
                pl.col("net_revenue_toman").sum().cast(pl.Float64),
                pl.col("is_stockout").any().cast(pl.Boolean),
                pl.col("rejected_visitor_orders_qty").sum().cast(pl.Float64),
                pl.col("check_maturity_days").mean().round(0).cast(pl.Int32).clip(0, 365),
                pl.col("promo_discount_pct").mean().cast(pl.Float64).clip(0.0, 0.95),
            )
            .with_columns(
                pl.when(pl.col("observed_qty") > 0.0)
                .then(pl.col("_sum_pxq") / pl.col("observed_qty"))
                .otherwise(pl.col("_mean_price"))
                .cast(pl.Float64)
                .alias("unit_price"),
                pl.when(pl.col("observed_qty") > 0.0)
                .then(pl.col("_sum_cxq") / pl.col("observed_qty"))
                .otherwise(pl.col("_mean_cogs"))
                .cast(pl.Float64)
                .alias("daily_replacement_cost"),
            )
            .drop(["_sum_pxq", "_sum_cxq", "_mean_price", "_mean_cogs"])
            .with_columns(
                pl.col("cal_date").cast(pl.Date),
                pl.col("jalali_date").cast(pl.Utf8),
                pl.col("jalali_year").cast(pl.Int32),
                pl.col("jalali_month").cast(pl.Int32),
                pl.col("jalali_day").cast(pl.Int32),
                pl.col("outlet_id").cast(pl.Utf8),
                pl.col("sku_id").cast(pl.Utf8),
                pl.col("sku_name_fa").cast(pl.Utf8),
                pl.col("region_id").cast(pl.Utf8),
                pl.col("category").cast(pl.Utf8),
                pl.col("observed_qty").cast(pl.Float64),
                pl.col("unit_price").cast(pl.Float64),
                pl.col("net_revenue_toman").cast(pl.Float64),
                pl.col("daily_replacement_cost").cast(pl.Float64),
                pl.col("is_stockout").cast(pl.Boolean),
                pl.col("rejected_visitor_orders_qty").cast(pl.Float64),
                pl.col("check_maturity_days").cast(pl.Int32),
                pl.col("promo_discount_pct").cast(pl.Float64),
            )
            .select(
                [
                    "cal_date",
                    "jalali_date",
                    "jalali_year",
                    "jalali_month",
                    "jalali_day",
                    "outlet_id",
                    "sku_id",
                    "sku_name_fa",
                    "region_id",
                    "category",
                    "observed_qty",
                    "unit_price",
                    "net_revenue_toman",
                    "daily_replacement_cost",
                    "is_stockout",
                    "rejected_visitor_orders_qty",
                    "check_maturity_days",
                    "promo_discount_pct",
                ]
            )
            .sort(["outlet_id", "sku_id", "cal_date"])
        )

        # Strict Pandera Schema Validation
        pandera_validated = False
        pandera_errors: list[str] = []
        try:
            CLEANED_ERP_PANEL_SCHEMA.validate(cleaned_df, lazy=True)
            pandera_validated = True
        except pa.errors.SchemaErrors as exc:
            pandera_errors = [str(exc.failure_cases.head(5))]
        except Exception as exc:
            pandera_errors = [type(exc).__name__]

        has_stock_col = "stock_status" in assigned
        has_cogs_col = "replacement_cost" in assigned
        has_check_col = "check_maturity_days" in assigned
        has_promo_col = "promo_discount_pct" in assigned
        n_skus = int(cleaned_df["sku_id"].n_unique())
        n_outlets = int(cleaned_df["outlet_id"].n_unique())

        warnings_fa: list[str] = []
        if not has_stock_col:
            warnings_fa.append("ستون وضعیت قفسه/سفارش ردشده در فایل نبود؛ ماژول M2 با تشخیص صفرهای متوالی (DEGRADED) اجرا می‌شود.")
        if not has_cogs_col:
            warnings_fa.append("ستون بهای جایگزینی غایب بود و به‌صورت قطعی با نسبت ۰.۷۶ قیمت فروش برآورد شد.")
        if not has_check_col:
            warnings_fa.append("ستون سررسید چک غایب بود و مقدار پیش‌فرض ۳۰ روز لحاظ شد.")
        if anomalies["quarantined_row_count"] > 0:
            warnings_fa.append(
                f"{anomalies['quarantined_row_count']} ردیف معیوب (تاریخ/عدد/کلید نامعتبر) با گزارش دقیق قرنطینه شد."
            )
        if pandera_errors:
            warnings_fa.append("خطای قرارداد اسکیمای Pandera روی بخشی از ردیف‌ها مشاهده شد.")

        module_readiness = {
            "M1": "READY" if n_outlets >= 2 else "DEGRADED",
            "M2": "READY" if has_stock_col else "DEGRADED",
            "M3": "READY",
            "M4": "READY" if n_outlets >= 2 else "DEGRADED",
            "M5": "READY",
            "M6": "READY" if has_promo_col else "DEGRADED",
            "M7": "READY" if has_promo_col else "DEGRADED",
            "M8": "READY" if (has_stock_col and has_cogs_col) else "DEGRADED",
            "M9": "READY" if n_skus >= 2 else "DEGRADED",
        }
        if not pandera_validated:
            module_readiness = {k: "BLOCKED" for k in module_readiness}

        ready_pts = sum(1.0 if v == "READY" else (0.72 if v == "DEGRADED" else 0.0) for v in module_readiness.values())
        quarantine_penalty = min(20.0, (anomalies["quarantined_row_count"] / max(1, raw_row_count)) * 40.0)
        quality_score = round(max(0.0, min(100.0, (ready_pts / 9.0) * 100.0 - quarantine_penalty)), 1)

        if not pandera_validated:
            gate_status = "BLOCKED"
        elif any(v == "DEGRADED" for v in module_readiness.values()) or anomalies["quarantined_row_count"] > 0:
            gate_status = "DEGRADED"
        else:
            gate_status = "READY"

        cleaned_parquet_path: str | None = None
        if pandera_validated:
            pq_path = (cleaned_dir / "cleaned_erp.parquet").resolve()
            if not pq_path.is_relative_to(cleaned_dir):
                raise ValueError("مسیر فایل خروجی Parquet مجاز نیست.")
            tmp_pq = pq_path.with_name(f".cleaned_erp.{uuid.uuid4().hex[:8]}.parquet")
            cleaned_df.write_parquet(tmp_pq)
            os.replace(tmp_pq, pq_path)
            cleaned_parquet_path = str(pq_path)

        audit_steps.append(
            {
                "step": "dedup_and_pandera_gate",
                "title_fa": "حذف فاکتورهای تکراری، اعتبارسنجی Pandera و ذخیره Parquet امن",
                "detail_fa": (
                    f"{anomalies['duplicates_removed']} ردیف تکراری حذف شد؛ {cleaned_df.height} رکورد نهایی "
                    f"در اسکیمای سخت‌گیرانه Pandera تایید شد (امتیاز {quality_score}% · وضعیت {gate_status})."
                ),
            }
        )

        report = {
            "dataset_id": safe_ds_id,
            "source_filename": filename,
            "erp_vendor": erp_vendor,
            "gate_status": gate_status,
            "quality_score": quality_score,
            "raw_row_count": raw_row_count,
            "cleaned_row_count": int(cleaned_df.height),
            "quarantined_row_count": anomalies["quarantined_row_count"],
            "anomalies_fixed": anomalies,
            "currency_normalization": currency_norm,
            "column_mappings": mappings,
            "quarantined_rows": quarantined_rows[:50],
            "returns_summary": returns_summary,
            "module_readiness": module_readiness,
            "warnings_fa": warnings_fa,
            "audit_trace": audit_steps,
            "cleaned_parquet_path": cleaned_parquet_path,
            "returns_parquet_path": returns_parquet_path,
            "pandera_validated": pandera_validated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return cleaned_df, returns_df, report
