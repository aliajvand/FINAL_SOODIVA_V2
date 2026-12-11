"""Pure Polars data loaders for D:\\sanjeh\\data\\raw\\, Iran Macro/CPI alignment, and Data Health Gate."""
from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import Any

import jdatetime
import numpy as np
import polars as pl

from apps.api.core.config import get_settings
from apps.api.sanjeh_ml.features.calendar_engine import compute_calendar_features_for_date

JALALI_MONTHS_FA = {
    1: "فروردین",
    2: "اردیبهشت",
    3: "خرداد",
    4: "تیر",
    5: "مرداد",
    6: "شهریور",
    7: "مهر",
    8: "آبان",
    9: "آذر",
    10: "دی",
    11: "بهمن",
    12: "اسفند",
}

PERSIAN_SKU_CATALOG = [
    ("SKU-4021", "روغن سرخ‌کردنی آفتاب ۱.۸ لیتری", "روغن و خواربار", "SUB-OIL", 148000, 189000, True),
    ("SKU-4022", "روغن پخت‌وپز ذرت ۹۰۰ گرمی", "روغن و خواربار", "SUB-OIL", 92000, 118000, True),
    ("SKU-4023", "برنج طارم هاشمی ۵ کیلویی", "روغن و خواربار", "SUB-RICE", 410000, 520000, True),
    ("SKU-5011", "مایع ظرفشویی لیمویی ۱ لیتری", "شوینده و بهداشتی", "SUB-DET", 54000, 74000, True),
    ("SKU-5012", "پودر لباسشویی ماشینی ۵۰۰ گرمی", "شوینده و بهداشتی", "SUB-DET", 42000, 58000, False),
    ("SKU-5013", "نرم‌کننده حوله و لباس ۲ لیتری", "شوینده و بهداشتی", "SUB-SOFT", 86000, 119000, False),
    ("SKU-6011", "شیر کم‌چرب بطری ۱ لیتری", "لبنیات", "SUB-DAIRY", 28000, 36500, True),
    ("SKU-6012", "ماست سون پرچرب ۱.۵ کیلویی", "لبنیات", "SUB-DAIRY", 64000, 84000, True),
    ("SKU-6013", "پنیر سفید ایرانی ۴۰۰ گرمی", "لبنیات", "SUB-DAIRY", 52000, 69000, False),
    ("SKU-7011", "نوشابه گازدار ۱.۵ لیتری", "نوشیدنی", "SUB-BEV", 29000, 41000, True),
    ("SKU-7012", "آب‌میوه پرتقال طبیعی ۱ لیتری", "نوشیدنی", "SUB-BEV", 48000, 67000, False),
    ("SKU-7013", "چای سیاه ممتاز ۵۰۰ گرمی", "نوشیدنی", "SUB-TEA", 165000, 225000, True),
]

IRAN_REGIONS_FA = ["تهران بزرگ", "غرب مرکزی", "خراسان و شرق", "اصفهان و مرکز", "فارس و جنوب", "آذربایجان و شمال‌غرب"]
TERRITORY_MANAGERS_FA = [
    "مهدی کریمی",
    "سارا نوری",
    "رضا فرهادی",
    "الهام شریفی",
    "امیرحسین رضایی",
    "نگار محمدی",
]

RAMADAN_STARTS = {
    2015: date(2015, 6, 18),
    2016: date(2016, 6, 6),
    2017: date(2017, 5, 27),
    2018: date(2018, 5, 17),
    2024: date(2024, 3, 12),
    2025: date(2025, 3, 1),
    2026: date(2026, 2, 18),
    2027: date(2027, 2, 8),
}

MUHARRAM_STARTS = {
    2016: date(2016, 10, 3),
    2017: date(2017, 9, 22),
    2025: date(2025, 6, 27),
    2026: date(2026, 6, 16),
    2027: date(2027, 6, 6),
}


def to_jalali_str(d: date) -> str:
    jd = jdatetime.date.fromgregorian(date=d)
    return f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}"


def to_jalali_month_label(d: date) -> str:
    jd = jdatetime.date.fromgregorian(date=d)
    return f"{JALALI_MONTHS_FA[jd.month]} {jd.year}"


def compute_persian_lunar_calendar_features(d: date) -> dict[str, float | int]:
    """Compute exact Persian Solar (Jalali) & Lunar (Hijri) calendar signals via calendar_engine."""
    return compute_calendar_features_for_date(d)


def load_iran_cpi_series() -> pl.DataFrame:
    """Load processed Iran CPI & Food Inflation annual series (WorldBank + IMF DataMapper)."""
    settings = get_settings()
    processed_path = settings.root_dir / "data" / "processed" / "iran_cpi_food_inflation.csv"
    if not processed_path.exists():
        raw_matches = list(
            (settings.data_raw_dir / "golrang_ofogh" / "07_iran_macro_and_fmcg" / "iran_cpi_food_inflation").rglob(
                "iran_cpi_food_inflation.csv"
            )
        )
        if not raw_matches:
            raise FileNotFoundError("iran_cpi_food_inflation.csv not found in data/processed or data/raw")
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        processed_path.write_bytes(raw_matches[0].read_bytes())

    df = pl.read_csv(processed_path, ignore_errors=True).with_columns(
        pl.col("year").cast(pl.Int32),
        pl.col("cpi_index_2010_100").cast(pl.Float64),
        pl.col("cpi_inflation_yoy_pct").cast(pl.Float64),
        pl.col("food_inflation_yoy_pct").cast(pl.Float64),
    )
    return df.filter(pl.col("year").is_not_null() & pl.col("cpi_index_2010_100").is_not_null()).sort("year")


def load_iran_nima_fx_series() -> pl.DataFrame | None:
    """Load real Iran NIMA USD rate series (`tgju_nima_buy_usd-1397-1404.csv`)."""
    settings = get_settings()
    base = settings.data_raw_dir / "golrang_ofogh" / "07_iran_macro_and_fmcg"
    matches = list(base.rglob("tgju_nima_buy_usd*.csv"))
    if not matches:
        return None
    df = pl.read_csv(matches[0], ignore_errors=True)
    if "Date_Gregorian" not in df.columns or "Price" not in df.columns:
        return None
    return (
        df.with_columns(
            pl.col("Date_Gregorian").str.strptime(pl.Date, "%Y/%m/%d", strict=False).alias("cal_date"),
            pl.col("Price").cast(pl.Utf8).str.replace_all(",", "").cast(pl.Float64, strict=False).alias("fx_nima"),
        )
        .filter(pl.col("cal_date").is_not_null() & pl.col("fx_nima").is_not_null())
        .sort("cal_date")
        .select(["cal_date", "fx_nima"])
    )


def load_iran_fx_series() -> pl.DataFrame:
    """Load real Iran Free-Market USD/IRR daily price series."""
    settings = get_settings()
    base = settings.data_raw_dir / "golrang_ofogh" / "07_iran_macro_and_fmcg"
    matches = list(base.rglob("Dollar_Rial_Price_Dataset.csv"))
    if not matches:
        raise FileNotFoundError("Dollar_Rial_Price_Dataset.csv not found in data/raw/")
    df = pl.read_csv(matches[0], ignore_errors=True)
    df = df.rename(
        {
            "Gregorian Date": "cal_date",
            "Persian Date": "jalali_date",
            "Close Price": "fx_close",
            "Change Percent": "fx_change_pct",
        }
    )
    df = (
        df.with_columns(
            pl.col("cal_date").str.strptime(pl.Date, "%Y/%m/%d", strict=False).alias("cal_date"),
            pl.col("fx_close")
            .cast(pl.Utf8)
            .str.replace_all(",", "")
            .cast(pl.Float64, strict=False)
            .alias("fx_close"),
            pl.col("fx_change_pct")
            .cast(pl.Utf8)
            .str.replace_all("%", "")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("fx_change_pct"),
        )
        .filter(pl.col("cal_date").is_not_null() & pl.col("fx_close").is_not_null())
        .sort("cal_date")
    )
    return df.select(["cal_date", "jalali_date", "fx_close", "fx_change_pct"])


def load_iran_macro_aligned(refresh: bool = False) -> pl.DataFrame:
    """Build & load leakage-free Iran Free FX + NIMA FX + CPI aligned daily macro table."""
    settings = get_settings()
    out_path = settings.root_dir / "data" / "processed" / "iran_macro_aligned.parquet"
    if out_path.exists() and not refresh:
        existing = pl.read_parquet(out_path)
        if "fx_vel_7d" in existing.columns and existing["fx_spread_ratio"].null_count() == 0:
            return existing

    fx_df = load_iran_fx_series().rename({"fx_close": "fx_free"})
    nima_df = load_iran_nima_fx_series()
    cpi_df = load_iran_cpi_series().with_columns(pl.col("cpi_index_2010_100").alias("cpi_index"))

    merged = fx_df.with_columns(pl.col("cal_date").dt.year().cast(pl.Int32).alias("year"))
    if nima_df is not None:
        merged = merged.join(nima_df, on="cal_date", how="left")
    else:
        merged = merged.with_columns(pl.lit(None).cast(pl.Float64).alias("fx_nima"))

    # Strictly causal forward fill ONLY for NIMA (never bfill future data into past!)
    merged = merged.sort("cal_date").with_columns(
        pl.col("fx_nima").is_not_null().cast(pl.Int8).alias("has_nima_quote"),
        pl.col("fx_nima").forward_fill().alias("fx_nima_ffill"),
    )
    # Pre-2018 era before NIMA existed uses contemporaneous official-to-free baseline ratio (0.85 * fx_free)
    merged = merged.with_columns(
        pl.coalesce([pl.col("fx_nima_ffill"), pl.col("fx_free") * 0.85]).alias("fx_nima_eff"),
    ).with_columns(
        (pl.col("fx_free") / (pl.col("fx_nima_eff") + 1e-6)).clip(0.8, 4.5).alias("fx_spread_ratio"),
        ((pl.col("fx_free") - pl.col("fx_nima_eff")) / (pl.col("fx_nima_eff") + 1e-6))
        .clip(-0.3, 3.0)
        .alias("fx_spread_pct"),
    )

    # Causal FX velocity & volatility (strictly lagged .shift(1))
    merged = merged.with_columns(
        ((pl.col("fx_free").shift(1) / (pl.col("fx_free").shift(8) + 1e-6)) - 1.0)
        .fill_null(0.0)
        .clip(-0.5, 0.8)
        .alias("fx_vel_7d"),
        ((pl.col("fx_free").shift(1) / (pl.col("fx_free").shift(15) + 1e-6)) - 1.0)
        .fill_null(0.0)
        .clip(-0.5, 1.0)
        .alias("fx_vel_14d"),
        (
            ((pl.col("fx_free") / (pl.col("fx_free").shift(1) + 1e-6)) - 1.0)
            .shift(1)
            .rolling_std(window_size=14, min_samples=2)
        )
        .fill_null(0.0)
        .alias("fx_vol_14d"),
    )

    merged = merged.join(
        cpi_df.select(["year", "cpi_index_2010_100", "cpi_inflation_yoy_pct", "food_inflation_yoy_pct", "cpi_index"]),
        on="year",
        how="left",
    ).with_columns(
        pl.col("cpi_index").forward_fill().fill_null(float(cpi_df["cpi_index"].head(1).item()) if cpi_df.height > 0 else 100.0),
        pl.col("cpi_index_2010_100").forward_fill().fill_null(float(cpi_df["cpi_index_2010_100"].head(1).item()) if cpi_df.height > 0 else 100.0),
        pl.col("cpi_inflation_yoy_pct").forward_fill().fill_null(20.0),
        pl.col("food_inflation_yoy_pct").forward_fill().fill_null(20.0),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(out_path)
    return merged


def load_iran_fmcg_okala_digikala() -> pl.DataFrame:
    """Load real Iranian FMCG Okala/Snapp/Digikala category price trends."""
    settings = get_settings()
    base = settings.data_raw_dir / "golrang_ofogh" / "07_iran_macro_and_fmcg" / "iran_fmcg_okala_snapp"
    matches = list(base.rglob("*پرفروش*.csv"))
    if not matches:
        return pl.DataFrame()
    df = pl.read_csv(matches[0], ignore_errors=True)
    if "date_miladi" in df.columns and "avg_price" in df.columns:
        return (
            df.with_columns(
                pl.col("date_miladi").cast(pl.Utf8).str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("cal_date"),
                pl.col("avg_price").cast(pl.Float64, strict=False),
            )
            .filter(pl.col("cal_date").is_not_null() & pl.col("avg_price").is_not_null())
            .sort("cal_date")
        )
    return df


def load_dunnhumby_sample(max_rows: int = 250_000) -> pl.DataFrame:
    """Load real Dunnhumby household-basket panel from data/raw/dunnhumby."""
    settings = get_settings()
    path = settings.data_raw_dir / "dunnhumby" / "dunnhumby.parquet"
    if not path.exists():
        path = settings.data_raw_dir / "golrang_ofogh" / "03_dunnhumby_pricing" / "dunnhumby.parquet"
    lf = pl.scan_parquet(path)
    df = lf.filter((pl.col("QUANTITY") > 0) & (pl.col("SALES_VALUE") > 0)).head(max_rows).collect()
    return df


def load_freshretail_sample(max_rows: int = 240_000, include_hourly: bool = True) -> pl.DataFrame:
    """Load real FreshRetailNet-50K stockout & hourly demand dataset."""
    settings = get_settings()
    path = settings.data_raw_dir / "freshretailnet_50k" / "train.parquet"
    if not path.exists():
        path = settings.data_raw_dir / "golrang_ofogh" / "01_freshretail_stockout" / "freshretail_train.parquet"
    cols = [
        "city_id",
        "store_id",
        "first_category_id",
        "second_category_id",
        "product_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ]
    if include_hourly:
        cols.extend(["hours_sale", "hours_stock_status"])
    lf = pl.scan_parquet(path)
    avail = set(lf.collect_schema().names())
    selected = [c for c in cols if c in avail]
    return lf.select(selected).head(max_rows).collect()


def load_favorita_sales(max_rows: int = 300_000) -> pl.DataFrame:
    """Load real Corporación Favorita daily store-family sales + promotions."""
    settings = get_settings()
    train_path = settings.data_raw_dir / "favorita_store_sales" / "train.csv"
    stores_path = settings.data_raw_dir / "favorita_store_sales" / "stores.csv"
    oil_path = settings.data_raw_dir / "favorita_store_sales" / "oil.csv"

    df = (
        pl.scan_csv(train_path, try_parse_dates=True)
        .filter(pl.col("date") >= pl.date(2016, 1, 1))
        .head(max_rows)
        .collect()
    )
    if stores_path.exists():
        stores = pl.read_csv(stores_path)
        df = df.join(stores.select(["store_nbr", "city", "state", "cluster"]), on="store_nbr", how="left")
    if oil_path.exists():
        oil = pl.read_csv(oil_path, try_parse_dates=True).with_columns(
            pl.col("dcoilwtico").cast(pl.Float64, strict=False).forward_fill().fill_null(37.0).alias("macro_oil")
        )
        df = df.join(oil.select(["date", "macro_oil"]), on="date", how="left")
    return df


def load_favorita_hierarchical_panel(start_date: date = date(2016, 1, 1)) -> pl.DataFrame:
    """Lazy-aggregate full Favorita 2016-2017 panel to (cluster, family, date) with oil & holiday signals."""
    settings = get_settings()
    train_path = settings.data_raw_dir / "favorita_store_sales" / "train.csv"
    stores_path = settings.data_raw_dir / "favorita_store_sales" / "stores.csv"
    oil_path = settings.data_raw_dir / "favorita_store_sales" / "oil.csv"
    hol_path = settings.data_raw_dir / "favorita_store_sales" / "holidays_events.csv"

    lf = pl.scan_csv(train_path, try_parse_dates=True).filter(pl.col("date") >= pl.lit(start_date))
    if stores_path.exists():
        stores_lf = pl.scan_csv(stores_path).select(["store_nbr", "cluster"])
        lf = lf.join(stores_lf, on="store_nbr", how="left")
    else:
        lf = lf.with_columns(pl.lit(1).alias("cluster"))

    panel = (
        lf.group_by(["cluster", "family", "date"])
        .agg(
            pl.col("sales").sum().cast(pl.Float64).alias("sales"),
            pl.col("onpromotion").mean().cast(pl.Float64).alias("promo_rate"),
            pl.len().alias("store_count"),
        )
        .sort(["cluster", "family", "date"])
        .collect()
    )

    if oil_path.exists():
        oil = pl.read_csv(oil_path, try_parse_dates=True).with_columns(
            pl.col("dcoilwtico").cast(pl.Float64, strict=False).forward_fill().fill_null(37.0).alias("macro_oil")
        )
        panel = panel.join(oil.select(["date", "macro_oil"]), on="date", how="left").with_columns(
            pl.col("macro_oil").forward_fill().fill_null(48.0)
        )
    else:
        panel = panel.with_columns(pl.lit(48.0).alias("macro_oil"))

    if hol_path.exists():
        hol = (
            pl.read_csv(hol_path, try_parse_dates=True)
            .filter(pl.col("transferred") == False)
            .group_by("date")
            .agg(pl.lit(1).cast(pl.Int8).alias("is_holiday"))
        )
        panel = panel.join(hol, on="date", how="left").with_columns(pl.col("is_holiday").fill_null(0))
    else:
        panel = panel.with_columns(pl.lit(0).cast(pl.Int8).alias("is_holiday"))

    return panel


def load_meridian_mmm() -> pl.DataFrame:
    """Load real Google Meridian geo-channel MMM dataset."""
    settings = get_settings()
    path = settings.data_raw_dir / "google_meridian_mmm" / "geo_all_channels.csv"
    if not path.exists():
        path = settings.data_raw_dir / "golrang_ofogh" / "05_meridian_mmm_campaigns" / "geo_all_channels.csv"
    return pl.read_csv(path, try_parse_dates=True, ignore_errors=True)


def load_criteo_uplift_sample(max_rows: int = 60_000) -> pl.DataFrame:
    """Stream a representative strided RCT slice preserving true ~85/15 treatment assignment."""
    settings = get_settings()
    path = settings.data_raw_dir / "criteo" / "uplift_v2_1" / "criteo-uplift-v2.1.csv"
    lf = pl.scan_csv(path)
    total_rows = int(lf.select(pl.len()).collect().item())
    step = max(1, total_rows // max(1, max_rows))
    return lf.gather_every(step).head(max_rows).collect()


def evaluate_data_health(
    df: pl.DataFrame,
    dataset_name: str = "uploaded_dataset",
) -> dict[str, Any]:
    """Run Data Quality & Contract Testing Gate across M1-M8 with Drift/Granularity Transparency."""
    cols = {c.lower(): c for c in df.columns}
    cols_set = set(cols.keys())
    row_count = int(df.height)
    warnings: list[str] = []

    has_sales = bool(cols_set & {"qty_sold", "sales", "quantity", "sale_amount", "sales_value", "net_revenue"})
    has_date = bool(cols_set & {"sale_date", "date", "dt", "day", "cal_date", "time"})
    has_node = bool(cols_set & {"node_id", "store_id", "store_nbr", "household_key", "customer_id", "geo"})
    has_sku = bool(cols_set & {"sku_id", "product_id", "family", "item_id", "category"})
    has_price = bool(cols_set & {"unit_price", "price", "sales_value", "discount", "retail_disc"})
    has_stockout = bool(cols_set & {"is_stockout", "stock_on_hand", "stock_hour6_22_cnt"})
    has_campaign = bool(cols_set & {"campaign_id", "spend_amount", "channel0_spend", "onpromotion", "treatment"})

    if row_count < 100:
        warnings.append("تعداد ردیف‌ها کمتر از ۱۰۰ است؛ دقت کالیبراسیون احتمالی کاهش می‌یابد.")
    if not has_stockout:
        warnings.append("ستون موجودی روزانه یافت نشد؛ ماژول M2 در حالت DEGRADED با تشخیص خودکار صفرهای متوالی اجرا می‌شود.")
    if not has_campaign:
        warnings.append("ستون هزینه کمپین یافت نشد؛ ماژول‌های M6/M7 در حالت DEGRADED با پروموشن داخلی اجرا می‌شوند.")
    if not has_price:
        warnings.append("ستون قیمت واحد یافت نشد؛ کشش قیمتی M5 و بهینه‌سازی M8 نیازمند داده قیمت هستند.")

    # Contract & quality assertions (applied from data-quality-and-contract-testing & file-and-partner-feed-ingestion)
    sales_col = next((cols[k] for k in ["qty_sold", "sales", "quantity", "sale_amount", "sales_value", "net_revenue"] if k in cols), None)
    date_col = next((cols[k] for k in ["sale_date", "date", "dt", "day", "cal_date", "time"] if k in cols), None)
    node_col = next((cols[k] for k in ["node_id", "store_id", "store_nbr", "household_key", "customer_id", "geo"] if k in cols), None)
    sku_col = next((cols[k] for k in ["sku_id", "product_id", "family", "item_id", "category"] if k in cols), None)

    if sales_col and row_count > 0:
        s_vals = df[sales_col].cast(pl.Float64, strict=False)
        neg_cnt = int((s_vals < 0).sum() or 0)
        if neg_cnt > 0:
            warnings.append(f"قرارداد داده: {neg_cnt} ردیف با مقدار فروش منفی در ستون {sales_col} شناسایی شد (نیازمند اصلاح/مرجوعی‌زدایی).")
        non_null_s = s_vals.drop_nulls()
        if non_null_s.len() >= 10:
            q99 = float(non_null_s.quantile(0.99) or 0.0)
            max_s = float(non_null_s.max() or 0.0)
            if q99 > 0.0 and max_s > q99 * 25.0:
                warnings.append(f"ناهنجاری آماری: بیشینه فروش ({max_s:,.0f}) بیش از ۲۵ برابر صدک ۹۹ ({q99:,.0f}) است.")

    key_cols = [c for c in [date_col, node_col, sku_col] if c]
    if len(key_cols) >= 2 and row_count > 0:
        dup_cnt = int(row_count - df.select(key_cols).unique().height)
        if dup_cnt > 0:
            warnings.append(f"نقض یکتایی کلید ({' × '.join(key_cols)}): {dup_cnt} ردیف تکراری مشاهده شد.")

    null_ratio = 0.0
    if row_count > 0 and len(df.columns) > 0:
        null_counts = sum(int(df[c].null_count()) for c in df.columns)
        null_ratio = null_counts / float(row_count * len(df.columns))
        if null_ratio > 0.15:
            warnings.append(f"نرخ مقادیر گمشده {null_ratio * 100:.1f}٪ است و نیاز به پاکسازی خودکار دارد.")

    def status_for(req: bool, opt: bool = True) -> str:
        if not req or row_count < 20:
            return "BLOCKED"
        return "READY" if opt else "DEGRADED"

    readiness = {
        "M1": status_for(has_sales and has_node, row_count >= 100),
        "M2": status_for(has_sales and has_date and has_sku, has_stockout),
        "M3": status_for(has_sales and has_date, has_price),
        "M4": status_for(has_sales and has_node and has_date, has_sku),
        "M5": status_for(has_sales and has_date and has_sku, has_price),
        "M6": status_for(has_sales and has_date, has_campaign),
        "M7": status_for(has_sales and has_date, has_campaign),
        "M8": status_for(has_sales and has_sku, has_price and has_stockout),
    }

    ready_pts = sum(1.0 if v == "READY" else (0.65 if v == "DEGRADED" else 0.0) for v in readiness.values())
    score = max(0.0, min(100.0, round((ready_pts / 8.0) * 100.0 * (1.0 - min(0.4, null_ratio)), 1)))

    return {
        "job_id": str(uuid.uuid4()),
        "overall_score": score,
        "row_count": row_count,
        "module_readiness": readiness,
        "warnings": warnings,
        "schema_columns": list(df.columns),
        "dataset_name": dataset_name,
    }
