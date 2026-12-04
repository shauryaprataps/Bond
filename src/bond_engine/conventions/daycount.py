"""Exact day-count fraction implementations and month-rolling utilities."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Context, Decimal
from fractions import Fraction
from functools import lru_cache
from typing import Sequence

from bond_engine.conventions.enums import DayCount, Frequency
from bond_engine.errors import BondValidationError
from bond_engine.precision import CTX, fraction_to_decimal


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in (year, month)."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_end_of_month(d)


@lru_cache(maxsize=131072)
def add_months(d: date, months: int, eom: bool = False) -> date:
    """
    Shift `d` by `months` (positive or negative).
    If `eom` is True and `d` is the last day of its month, preserve month-end.
    """
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    max_day = days_in_month(target_year, target_month)
    target_day = max_day if (eom and is_end_of_month(d)) else min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _thirty_360_us(start: date, end: date) -> Fraction:
    """
    30/360 US (SIA/NASD Bond Basis, including February EOM rules):
    1. If start is last day of Feb and end is last day of Feb -> d2 = 30.
    2. If start is last day of Feb -> d1 = 30.
    3. If d2 == 31 and d1 >= 30 -> d2 = 30.
    4. If d1 == 31 -> d1 = 30.
    """
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
        d2 = 30
    if _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30

    num = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Fraction(num, 360)


def _thirty_e_360(start: date, end: date) -> Fraction:
    """30E/360 (Eurobond Basis, ISDA 2006 Section 4.16(g))."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    num = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Fraction(num, 360)


def _act_act_isda(start: date, end: date) -> Fraction:
    """ACT/ACT ISDA (ISDA 2006 Section 4.16(b)): splits across leap/non-leap years."""
    if start == end:
        return Fraction(0)
    if start.year == end.year:
        denom = 366 if calendar.isleap(start.year) else 365
        return Fraction((end - start).days, denom)

    first_jan1 = date(start.year + 1, 1, 1)
    denom_first = 366 if calendar.isleap(start.year) else 365
    total = Fraction((first_jan1 - start).days, denom_first)

    # Every complete intermediate calendar year contributes exactly 1 (365/365 or 366/366).
    full_years = end.year - start.year - 1
    if full_years > 0:
        total += Fraction(full_years)

    last_jan1 = date(end.year, 1, 1)
    denom_last = 366 if calendar.isleap(end.year) else 365
    total += Fraction((end - last_jan1).days, denom_last)
    return total


def _build_icma_notional_periods(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    freq_int: int,
    eom: bool,
) -> tuple[tuple[date, date], ...]:
    """
    Tile [start, end) with regular notional ICMA reference periods when [start, end)
    extends outside [ref_start, ref_end] (long front/back stub).
    """
    if start >= ref_start and end <= ref_end:
        return ((ref_start, ref_end),)

    step_months = 12 // freq_int
    periods: list[tuple[date, date]] = []

    if start < ref_start:
        # Front stub: step backward from ref_end (anchor) until covering start
        anchor = ref_end
        k = 1
        while True:
            p_end = add_months(anchor, -(k - 1) * step_months, eom=eom)
            p_start = add_months(anchor, -k * step_months, eom=eom)
            periods.append((p_start, p_end))
            if p_start <= start:
                break
            k += 1
        periods.reverse()
        return tuple(periods)

    # Back stub: step forward from ref_start (anchor) until covering end
    anchor = ref_start
    k = 1
    while True:
        p_start = add_months(anchor, (k - 1) * step_months, eom=eom)
        p_end = add_months(anchor, k * step_months, eom=eom)
        periods.append((p_start, p_end))
        if p_end >= end:
            break
        k += 1
    return tuple(periods)


def _act_act_icma(
    start: date,
    end: date,
    frequency: Frequency | int,
    ref_start: date | None,
    ref_end: date | None,
    notional_periods: Sequence[tuple[date, date]] | None,
    eom: bool,
) -> Fraction:
    """
    ACT/ACT ICMA (ICMA Rule 251 / ISDA 2006 Section 4.16(c)).
    Supports regular periods, short stubs, and multi-period long stubs.
    """
    freq_int = int(frequency)
    if freq_int <= 0:
        raise BondValidationError("ACT/ACT ICMA requires a positive coupon frequency (>= 1)")
    if 12 % freq_int != 0:
        raise BondValidationError(f"Unsupported ICMA frequency: {freq_int}")
    if start == end:
        return Fraction(0)

    if notional_periods is not None and len(notional_periods) > 0:
        periods = tuple(notional_periods)
    else:
        if ref_start is None or ref_end is None:
            raise BondValidationError("ACT/ACT ICMA requires ref_start and ref_end")
        if ref_end <= ref_start:
            raise BondValidationError(f"ICMA ref_end ({ref_end}) must be after ref_start ({ref_start})")
        periods = _build_icma_notional_periods(start, end, ref_start, ref_end, freq_int, eom)

    total = Fraction(0)
    for p_start, p_end in periods:
        if p_end <= p_start:
            raise BondValidationError(f"Invalid ICMA notional period ({p_start}, {p_end})")
        overlap_start = max(start, p_start)
        overlap_end = min(end, p_end)
        if overlap_end > overlap_start:
            total += Fraction((overlap_end - overlap_start).days, freq_int * (p_end - p_start).days)
    return total


@lru_cache(maxsize=131072)
def _day_count_fraction_cached(
    start: date,
    end: date,
    convention: DayCount,
    freq_int: int,
    ref_start: date | None,
    ref_end: date | None,
    notional_periods: tuple[tuple[date, date], ...] | None,
    eom: bool,
) -> Fraction:
    if convention == DayCount.US_30_360:
        return _thirty_360_us(start, end)
    if convention == DayCount.EURO_30E_360:
        return _thirty_e_360(start, end)
    if convention == DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if convention == DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if convention == DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention == DayCount.ACT_ACT_ICMA:
        return _act_act_icma(start, end, freq_int, ref_start, ref_end, notional_periods, eom)

    raise BondValidationError(f"Unsupported day-count convention: {convention}")


def day_count_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    frequency: Frequency | int = Frequency.SEMI_ANNUAL,
    ref_start: date | None = None,
    ref_end: date | None = None,
    notional_periods: Sequence[tuple[date, date]] | None = None,
    eom: bool = False,
) -> Fraction:
    """Compute the exact year fraction between `start` and `end` as a `Fraction`."""
    if end < start:
        raise BondValidationError(f"Day-count end date ({end}) precedes start date ({start})")
    if start == end:
        return Fraction(0)

    np_tuple = tuple(notional_periods) if notional_periods is not None else None
    return _day_count_fraction_cached(
        start,
        end,
        convention,
        int(frequency),
        ref_start,
        ref_end,
        np_tuple,
        eom,
    )


def decimal_year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    frequency: Frequency | int = Frequency.SEMI_ANNUAL,
    ref_start: date | None = None,
    ref_end: date | None = None,
    notional_periods: Sequence[tuple[date, date]] | None = None,
    eom: bool = False,
    ctx: Context = CTX,
) -> Decimal:
    """Compute the year fraction as a `Decimal` under `ctx`."""
    frac = day_count_fraction(
        start,
        end,
        convention,
        frequency=frequency,
        ref_start=ref_start,
        ref_end=ref_end,
        notional_periods=notional_periods,
        eom=eom,
    )
    return fraction_to_decimal(frac, ctx=ctx)
