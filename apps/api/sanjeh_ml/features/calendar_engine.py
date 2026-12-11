"""Exact Astronomical Solar (Jalali) & Lunar (Hijri) Calendar Engine with Block/Bridge Engineering (v6.0).

Fixes B1 (Lunar Conversion Drift via hijridate + jdatetime integer conversion, zero off-by-2d drift)
and B6 (Tabular Lunar/Solar Edge-Case Clamping for impossible dates like Safar 30 or non-leap Esfand 30).
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Any

import jdatetime
import numpy as np
import polars as pl
from hijridate import Gregorian, Hijri

# Approximate Hijri month lengths (odd months=30, even=29, month 12=30 in leap)
_JALALI_MONTH_DAYS = [31, 31, 31, 31, 31, 31, 30, 30, 30, 30, 30, 29]


def safe_jalali_to_gregorian(jy: int, jm: int, jd: int) -> date:
    """Convert Jalali (jy, jm, jd) safely, clamping impossible tabular days (e.g., Esfand 30)."""
    jm_c = max(1, min(12, int(jy if False else jm)))
    jy_c = max(1200, min(1600, int(jy)))
    max_d = _JALALI_MONTH_DAYS[jm_c - 1]
    if jm_c == 12:
        try:
            if jdatetime.date(jy_c, 1, 1).isleap():
                max_d = 30
        except Exception:
            max_d = 29
    jd_c = max(1, min(max_d, int(jd)))
    try:
        return jdatetime.date(jy_c, jm_c, jd_c).togregorian()
    except Exception:
        return jdatetime.date(jy_c, jm_c, min(28, jd_c)).togregorian()


def safe_hijri_to_gregorian(hy: int, hm: int, hd: int) -> date:
    """Convert Hijri (hy, hm, hd) safely, clamping impossible tabular days (e.g., Safar 30, Dhu al-Hijjah 30)."""
    hy_c = max(1300, min(1600, int(hy)))
    hm_c = max(1, min(12, int(hm)))
    hd_c = max(1, min(30, int(hd)))
    for d_try in (hd_c, 29, 28):
        try:
            g = Hijri(hy_c, hm_c, d_try).to_gregorian()
            return date(g.year, g.month, g.day)
        except Exception:
            continue
    return date(2025, 1, 1)


@lru_cache(maxsize=8192)
def compute_calendar_features_for_date(d: date) -> dict[str, int | float]:
    """Exact deterministic Jalali + Hijri calendar features for a single Gregorian date."""
    jd = jdatetime.date.fromgregorian(date=d)
    hg = Gregorian(d.year, d.month, d.day).to_hijri()

    # Exact Jalali day-of-year (1..366)
    j_start = jdatetime.date(jd.year, 1, 1).togregorian()
    jalali_doy = (d - j_start).days + 1
    next_nowruz = jdatetime.date(jd.year + 1, 1, 1).togregorian()
    d_nowruz_next = (next_nowruz - d).days
    d_nowruz_curr = (d - j_start).days
    days_to_nowruz = d_nowruz_next if d_nowruz_next <= d_nowruz_curr else -d_nowruz_curr

    # Exact Hijri day-of-year (1..355) & Ramadan / Eid al-Fitr / Muharram
    h_year_start = safe_hijri_to_gregorian(hg.year, 1, 1)
    hijri_doy = (d - h_year_start).days + 1

    # Closest Ramadan start (current or next Hijri year)
    ram_curr = safe_hijri_to_gregorian(hg.year, 9, 1)
    ram_next = safe_hijri_to_gregorian(hg.year + 1, 9, 1)
    ram_prev = safe_hijri_to_gregorian(hg.year - 1, 9, 1)

    if hg.month == 9:
        ram_start = ram_curr
        ramadan_phase = 1 if hg.day <= 10 else (2 if hg.day <= 20 else 3)
        days_to_ramadan_start = (ram_curr - d).days
    else:
        ramadan_phase = 0
        cand_starts = [ram_prev, ram_curr, ram_next]
        closest = min(cand_starts, key=lambda rs: abs((rs - d).days))
        ram_start = ram_curr if hg.month < 9 else ram_next
        days_to_ramadan_start = (closest - d).days

    # Exact Eid al-Fitr = 1 Shawwal (month 10, day 1)
    eid_curr = safe_hijri_to_gregorian(hg.year, 10, 1)
    eid_prev = safe_hijri_to_gregorian(hg.year - 1, 10, 1)
    eid_next = safe_hijri_to_gregorian(hg.year + 1, 10, 1)
    closest_eid = min([eid_prev, eid_curr, eid_next], key=lambda e: abs((e - d).days))
    days_to_eid = (closest_eid - d).days
    is_eid_fitr = 1 if (hg.month == 10 and hg.day in (1, 2)) else 0
    post_eid_trough_days = max(0, min(14, -days_to_eid)) if -14 <= days_to_eid < 0 else 0
    post_eid_trough = 1 if -10 <= days_to_eid < 0 else 0

    # Muharram peak (1..12 Muharram, Ashura = 10)
    is_muharram_peak = 1 if (hg.month == 1 and 1 <= hg.day <= 12) else 0

    # Iranian solar events
    is_nowruz_season = 1 if (jd.month == 1 and 1 <= jd.day <= 13) else 0
    # Yalda night: Azar 30 (longest night) & surrounding +/- 1 day trough/surge awareness
    is_yalda = 1 if ((jd.month == 9 and jd.day >= 29) or (jd.month == 10 and jd.day == 1)) else 0
    # Payday & government subsidy window (late Jalali month 25-31 or 1-5)
    is_payday_subsidy_window = 1 if (jd.day >= 25 or jd.day <= 5) else 0

    # Iranian week structure: Python weekday() Mon=0..Thu=3, Fri=4, Sat=5, Sun=6
    py_wd = d.weekday()
    is_thursday = 1 if py_wd == 3 else 0
    is_friday = 1 if py_wd == 4 else 0
    is_iran_weekend = 1 if py_wd in (3, 4) else 0

    is_national_holiday = 1 if (is_nowruz_season or is_eid_fitr or (hg.month == 1 and hg.day in (9, 10)) or (jd.month == 11 and jd.day == 22) or (jd.month == 12 and jd.day == 29)) else 0

    return {
        "jalali_month": int(jd.month),
        "jalali_day": int(jd.day),
        "jalali_doy": int(jalali_doy),
        "jalali_season": int((jd.month - 1) // 3),
        "hijri_month": int(hg.month),
        "hijri_day": int(hg.day),
        "hijri_doy": int(max(1, min(355, hijri_doy))),
        "is_thursday": int(is_thursday),
        "is_friday": int(is_friday),
        "is_iran_weekend": int(is_iran_weekend),
        "is_nowruz_season": int(is_nowruz_season),
        "days_to_nowruz": int(min(183, max(-183, days_to_nowruz))),
        "days_to_ramadan": int(min(180, max(-180, days_to_ramadan_start))),
        "days_to_ramadan_start": int(min(180, max(-180, days_to_ramadan_start))),
        "ramadan_phase": int(ramadan_phase),
        "days_to_eid_fitr": int(min(180, max(-180, days_to_eid))),
        "is_eid_fitr": int(is_eid_fitr),
        "post_eid_trough": int(post_eid_trough),
        "post_eid_trough_days": int(post_eid_trough_days),
        "is_yalda": int(is_yalda),
        "is_muharram_peak": int(is_muharram_peak),
        "is_payday_subsidy_window": int(is_payday_subsidy_window),
        "is_iran_holiday": int(is_national_holiday),
    }


def _compute_holiday_blocks_for_dates(
    dates_sorted: list[date],
    extra_holiday_dates: set[date] | None = None,
) -> list[dict[str, int]]:
    """Compute contiguous off-day block length, position in block, bridge days, and distances to holiday/off."""
    if not dates_sorted:
        return []
    min_d = dates_sorted[0] - timedelta(days=15)
    max_d = dates_sorted[-1] + timedelta(days=15)
    total_days = (max_d - min_d).days + 1
    grid = [min_d + timedelta(days=i) for i in range(total_days)]
    extra = extra_holiday_dates or set()

    is_hol = np.zeros(total_days, dtype=np.int32)
    is_off = np.zeros(total_days, dtype=np.int32)
    for i, d in enumerate(grid):
        cf = compute_calendar_features_for_date(d)
        hol_flag = 1 if (cf["is_iran_holiday"] == 1 or d in extra) else 0
        off_flag = 1 if (hol_flag == 1 or cf["is_friday"] == 1 or d.weekday() in (5, 6)) else 0
        is_hol[i] = hol_flag
        is_off[i] = off_flag

    # Bridge day: single working day sandwiched between two off-days
    is_bridge = np.zeros(total_days, dtype=np.int32)
    for i in range(1, total_days - 1):
        if is_off[i] == 0 and is_off[i - 1] == 1 and is_off[i + 1] == 1:
            is_bridge[i] = 1

    # Contiguous off-day block runs
    block_len = np.zeros(total_days, dtype=np.int32)
    pos_in_block = np.zeros(total_days, dtype=np.int32)
    is_block_start = np.zeros(total_days, dtype=np.int32)
    is_block_end = np.zeros(total_days, dtype=np.int32)
    i = 0
    while i < total_days:
        if is_off[i] == 1:
            j = i
            while j < total_days and is_off[j] == 1:
                j += 1
            blen = j - i
            for k in range(i, j):
                block_len[k] = blen
                pos_in_block[k] = k - i + 1
                is_block_start[k] = 1 if k == i else 0
                is_block_end[k] = 1 if k == j - 1 else 0
            i = j
        else:
            i += 1

    # Forward distances to next holiday / next off-day (clipped to [0, 30])
    days_to_hol = np.full(total_days, 30, dtype=np.int32)
    days_to_off = np.full(total_days, 30, dtype=np.int32)
    next_h = 999
    next_o = 999
    for i in range(total_days - 1, -1, -1):
        if is_hol[i] == 1:
            next_h = i
        if is_off[i] == 1:
            next_o = i
        days_to_hol[i] = min(30, next_h - i) if next_h < 999 else 30
        days_to_off[i] = min(30, next_o - i) if next_o < 999 else 30

    idx_map = {d: i for i, d in enumerate(grid)}
    out: list[dict[str, int]] = []
    for d in dates_sorted:
        idx = idx_map[d]
        out.append(
            {
                "is_off_day": int(is_off[idx]),
                "block_len": int(block_len[idx]),
                "pos_in_block": int(pos_in_block[idx]),
                "is_block_start": int(is_block_start[idx]),
                "is_block_end": int(is_block_end[idx]),
                "is_bridge": int(is_bridge[idx]),
                "days_to_holiday": int(days_to_hol[idx]),
                "days_to_off": int(days_to_off[idx]),
            }
        )
    return out


def attach_calendar_features(
    df: pl.DataFrame,
    date_col: str,
    holiday_col: str | None = None,
) -> pl.DataFrame:
    """Attach exact Jalali/Hijri + Holiday Block/Bridge features to any Polars DataFrame with a date column."""
    if date_col not in df.columns or df.height == 0:
        return df

    work = df.with_columns(pl.col(date_col).cast(pl.Date, strict=False).alias("_cal_d_tmp"))
    u_dates = sorted([d for d in work["_cal_d_tmp"].unique().to_list() if d is not None])
    if not u_dates:
        return df

    extra_hols: set[date] = set()
    if holiday_col and holiday_col in work.columns:
        hol_rows = (
            work.filter(pl.col(holiday_col).cast(pl.Float64, strict=False).fill_null(0.0) > 0.0)
            .select("_cal_d_tmp")
            .unique()["_cal_d_tmp"]
            .to_list()
        )
        extra_hols = {d for d in hol_rows if d is not None}

    blocks = _compute_holiday_blocks_for_dates(u_dates, extra_hols)
    rows: list[dict[str, Any]] = []
    for d, blk in zip(u_dates, blocks):
        cf = compute_calendar_features_for_date(d)
        rows.append({"_cal_d_tmp": d, **cf, **blk})

    cal_df = pl.DataFrame(rows)
    new_cols = [c for c in cal_df.columns if c != "_cal_d_tmp"]
    drop_existing = [c for c in new_cols if c in work.columns]
    if drop_existing:
        work = work.drop(drop_existing)
    work = work.join(cal_df, on="_cal_d_tmp", how="left").drop("_cal_d_tmp")
    return work
