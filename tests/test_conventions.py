"""Unit tests for day-count conventions, holiday calendars, and date-rolling rules."""

from __future__ import annotations

from datetime import date
from fractions import Fraction
from pathlib import Path

import pytest

from bond_engine.conventions import (
    TARGET_CALENDAR,
    WEEKEND_ONLY_CALENDAR,
    BusinessDayConvention,
    DayCount,
    Frequency,
    add_months,
    calendar_from_dates,
    calendar_from_file,
    day_count_fraction,
    get_calendar,
    gregorian_easter,
)
from bond_engine.errors import BondValidationError, CalendarError


def test_gregorian_easter_known_dates() -> None:
    assert gregorian_easter(2024) == date(2024, 3, 31)
    assert gregorian_easter(2025) == date(2025, 4, 20)
    assert gregorian_easter(2026) == date(2026, 4, 5)
    assert gregorian_easter(2000) == date(2000, 4, 23)


def test_target_calendar_holidays_and_bdc() -> None:
    # 2024 Good Friday = Mar 29, Easter Monday = Apr 1
    assert not TARGET_CALENDAR.is_business_day(date(2024, 3, 29))
    assert not TARGET_CALENDAR.is_business_day(date(2024, 4, 1))
    assert TARGET_CALENDAR.is_business_day(date(2024, 4, 2))
    assert not TARGET_CALENDAR.is_business_day(date(2024, 5, 1))
    assert not TARGET_CALENDAR.is_business_day(date(2024, 12, 25))
    assert not TARGET_CALENDAR.is_business_day(date(2024, 12, 26))

    # Modified Following across month boundary:
    # 2024-03-31 is Easter Sunday; Following is Apr 1 (Easter Mon) -> Apr 2 (next month!),
    # so Modified Following rolls back to Thursday 2024-03-28 (since Mar 29 is Good Friday).
    d = date(2024, 3, 31)
    assert TARGET_CALENDAR.adjust(d, BusinessDayConvention.UNADJUSTED) == d
    assert TARGET_CALENDAR.adjust(d, BusinessDayConvention.FOLLOWING) == date(2024, 4, 2)
    assert TARGET_CALENDAR.adjust(d, BusinessDayConvention.PRECEDING) == date(2024, 3, 28)
    assert TARGET_CALENDAR.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 3, 28)


def test_calendar_shift_and_file_loading(tmp_path: Path) -> None:
    assert get_calendar("TARGET") == TARGET_CALENDAR
    assert get_calendar("weekend_only") == WEEKEND_ONLY_CALENDAR

    # Shift T+2 from Thursday 2024-03-28 on TARGET skips Mar 29, Mar 30, Mar 31, Apr 1 -> Apr 3
    assert TARGET_CALENDAR.shift_business_days(date(2024, 3, 28), 2) == date(2024, 4, 3)
    assert TARGET_CALENDAR.shift_business_days(date(2024, 4, 3), -2) == date(2024, 3, 28)

    json_file = tmp_path / "custom.json"
    json_file.write_text('{"name": "TEST_CAL", "holidays": ["2025-07-04", "2025-11-11"]}', encoding="utf-8")
    cal_json = calendar_from_file(json_file)
    assert cal_json.name == "TEST_CAL"
    assert not cal_json.is_business_day(date(2025, 7, 4))
    assert cal_json.is_business_day(date(2025, 7, 3))

    csv_file = tmp_path / "holidays.csv"
    csv_file.write_text("date\n2025-01-01\n2025-12-25\n", encoding="utf-8")
    cal_csv = calendar_from_file(csv_file)
    assert not cal_csv.is_business_day(date(2025, 1, 1))

    with pytest.raises(CalendarError):
        get_calendar("UNKNOWN")
    with pytest.raises(CalendarError):
        calendar_from_file(tmp_path / "missing.json")
    with pytest.raises(CalendarError):
        calendar_from_dates("BAD", [], weekend_days=frozenset(range(7)))


def test_add_months_eom_and_leap_year() -> None:
    assert add_months(date(2024, 1, 31), 1, eom=False) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 1, eom=True) == date(2024, 3, 31)
    assert add_months(date(2024, 2, 29), 1, eom=False) == date(2024, 3, 29)
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), -12, eom=True) == date(2024, 2, 29)


def test_daycount_30_360_us_isda_fixtures() -> None:
    # 30/360 US with February EOM rules
    assert day_count_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.US_30_360) == Fraction(60, 360)
    assert day_count_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCount.US_30_360) == Fraction(30, 360)
    assert day_count_fraction(date(2024, 2, 28), date(2024, 3, 31), DayCount.US_30_360) == Fraction(33, 360)
    assert day_count_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCount.US_30_360) == Fraction(1)
    assert day_count_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCount.US_30_360) == Fraction(30, 360)
    assert day_count_fraction(date(2024, 1, 15), date(2024, 7, 15), DayCount.US_30_360) == Fraction(1, 2)


def test_daycount_30e_360_act360_act365f() -> None:
    # 30E/360 does not apply the Feb EOM rule
    assert day_count_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCount.EURO_30E_360) == Fraction(31, 360)
    assert day_count_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.EURO_30E_360) == Fraction(60, 360)

    assert day_count_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_360) == Fraction(182, 360)
    assert day_count_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_365F) == Fraction(366, 365)


def test_daycount_act_act_isda_published_examples() -> None:
    # ISDA 2006 Section 4.16(b) example across non-leap 2003 -> leap 2004
    yf = day_count_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCount.ACT_ACT_ISDA)
    assert yf == Fraction(61, 365) + Fraction(121, 366)

    # Full leap year
    assert day_count_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_ACT_ISDA) == Fraction(1)

    # Multi-year span 2023-06-01 to 2025-06-01 = 214/365 + 1 + 151/365 = 2
    assert day_count_fraction(date(2023, 6, 1), date(2025, 6, 1), DayCount.ACT_ACT_ISDA) == Fraction(2)


def test_daycount_act_act_icma_published_examples() -> None:
    # ICMA Rule 251 published example: short front stub 1999-02-01 to 1999-07-01, annual
    yf_short = day_count_fraction(
        date(1999, 2, 1),
        date(1999, 7, 1),
        DayCount.ACT_ACT_ICMA,
        frequency=Frequency.ANNUAL,
        ref_start=date(1998, 7, 1),
        ref_end=date(1999, 7, 1),
    )
    assert yf_short == Fraction(150, 365)

    # Regular semi-annual period
    yf_reg = day_count_fraction(
        date(2024, 1, 15),
        date(2024, 7, 15),
        DayCount.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
    )
    assert yf_reg == Fraction(1, 2)

    # Long front stub: 2024-01-15 to 2024-10-15 (semi-annual, notional ref 2024-04-15..2024-10-15)
    yf_long_front = day_count_fraction(
        date(2024, 1, 15),
        date(2024, 10, 15),
        DayCount.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2024, 4, 15),
        ref_end=date(2024, 10, 15),
    )
    assert yf_long_front == Fraction(91, 2 * 183) + Fraction(183, 2 * 183)

    # Long back stub: 2028-04-15 to 2029-01-15 (semi-annual, notional ref 2028-04-15..2028-10-15)
    yf_long_back = day_count_fraction(
        date(2028, 4, 15),
        date(2029, 1, 15),
        DayCount.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2028, 4, 15),
        ref_end=date(2028, 10, 15),
    )
    assert yf_long_back == Fraction(183, 2 * 183) + Fraction(92, 2 * 182)


def test_daycount_validation_errors() -> None:
    with pytest.raises(BondValidationError):
        day_count_fraction(date(2024, 5, 1), date(2024, 4, 1), DayCount.ACT_365F)
    with pytest.raises(BondValidationError):
        day_count_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_ACT_ICMA, frequency=Frequency.ZERO)
