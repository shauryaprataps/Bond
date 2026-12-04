"""Pluggable holiday calendars and business-day adjustment logic."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from bond_engine.conventions.enums import BusinessDayConvention
from bond_engine.errors import CalendarError

_DEFAULT_WEEKENDS = frozenset({5, 6})  # Saturday=5, Sunday=6


@lru_cache(maxsize=512)
def gregorian_easter(year: int) -> date:
    """Return Gregorian Easter Sunday for `year` using Anonymous Gregorian Computus."""
    if year < 1583:
        raise CalendarError(f"Gregorian Easter requires year >= 1583, got {year}")
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=512)
def target_holidays_for_year(year: int) -> frozenset[date]:
    """Return standard TARGET fixed + Easter holidays for a single calendar year."""
    easter = gregorian_easter(year)
    return frozenset(
        {
            date(year, 1, 1),          # New Year's Day
            easter - timedelta(days=2),  # Good Friday
            easter + timedelta(days=1),  # Easter Monday
            date(year, 5, 1),          # Labour Day
            date(year, 12, 25),        # Christmas Day
            date(year, 12, 26),        # Boxing Day
        }
    )


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable holiday calendar with deterministic weekend and holiday checks."""

    name: str
    weekend_days: frozenset[int] = field(default=_DEFAULT_WEEKENDS)
    holidays: frozenset[date] = field(default_factory=frozenset)
    include_target_easter: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise CalendarError("Calendar name must be non-empty")
        for wd in self.weekend_days:
            if wd < 0 or wd > 6:
                raise CalendarError(f"Invalid weekday index {wd}; expected 0..6")
        if len(self.weekend_days) == 7:
            raise CalendarError("Calendar cannot mark all 7 weekdays as non-business days")

    def is_holiday(self, d: date) -> bool:
        """Return True if `d` is a holiday (excluding weekends)."""
        if d in self.holidays:
            return True
        if self.include_target_easter and d in target_holidays_for_year(d.year):
            return True
        return False

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is neither a weekend nor a holiday."""
        if d.weekday() in self.weekend_days:
            return False
        return not self.is_holiday(d)

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        """Adjust `d` according to `bdc` on this calendar."""
        return _cached_adjust(self, d, bdc)

    def _adjust_uncached(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc == BusinessDayConvention.UNADJUSTED:
            return d
        if bdc == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur
        if bdc == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur
        if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur
        raise CalendarError(f"Unsupported BusinessDayConvention: {bdc}")

    def shift_business_days(self, d: date, n: int) -> date:
        """
        Shift `d` by `n` business days.
        - If `n == 0`: return `d` if it is a business day, else adjust FOLLOWING.
        - If `n > 0`: step forward counting `n` business days.
        - If `n < 0`: step backward counting `abs(n)` business days.
        """
        if n == 0:
            return d if self.is_business_day(d) else self.adjust(d, BusinessDayConvention.FOLLOWING)

        step = timedelta(days=1) if n > 0 else timedelta(days=-1)
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += step
            if self.is_business_day(cur):
                remaining -= 1
        return cur


@lru_cache(maxsize=65536)
def _cached_adjust(cal: HolidayCalendar, d: date, bdc: BusinessDayConvention) -> date:
    return cal._adjust_uncached(d, bdc)


WEEKEND_ONLY_CALENDAR = HolidayCalendar(name="WEEKEND_ONLY")
TARGET_CALENDAR = HolidayCalendar(name="TARGET", include_target_easter=True)


def calendar_from_dates(
    name: str,
    dates: Iterable[date],
    weekend_days: frozenset[int] = _DEFAULT_WEEKENDS,
) -> HolidayCalendar:
    """Create a custom HolidayCalendar from an iterable of holiday dates."""
    return HolidayCalendar(
        name=name,
        weekend_days=weekend_days,
        holidays=frozenset(dates),
    )


def calendar_from_file(path: str | Path, name: str | None = None) -> HolidayCalendar:
    """
    Load a custom HolidayCalendar from JSON or CSV.
    - JSON: {"name": "...", "holidays": ["YYYY-MM-DD", ...]} or ["YYYY-MM-DD", ...]
    - CSV: header with `date` column or single-column ISO dates.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise CalendarError(f"Calendar file not found: {file_path}")

    suffix = file_path.suffix.lower()
    parsed_dates: list[date] = []
    cal_name = name or file_path.stem

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(raw_text)
            if isinstance(payload, dict):
                if name is None and isinstance(payload.get("name"), str):
                    cal_name = payload["name"]
                raw_dates = payload.get("holidays", [])
            elif isinstance(payload, list):
                raw_dates = payload
            else:
                raise CalendarError("JSON calendar must be a list or object with 'holidays'")
            parsed_dates = [date.fromisoformat(str(item).strip()) for item in raw_dates]
        else:
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not lines:
                return calendar_from_dates(cal_name, [])
            reader = csv.reader(lines)
            rows = list(reader)
            start_idx = 0
            date_col = 0
            header = [col.strip().lower() for col in rows[0]]
            if "date" in header:
                date_col = header.index("date")
                start_idx = 1
            for row in rows[start_idx:]:
                if not row or not row[date_col].strip():
                    continue
                parsed_dates.append(date.fromisoformat(row[date_col].strip()))
    except CalendarError:
        raise
    except Exception as exc:
        raise CalendarError(f"Failed to parse holiday calendar {file_path}: {exc}") from exc

    return calendar_from_dates(cal_name, parsed_dates)


def get_calendar(name: str) -> HolidayCalendar:
    """Look up a built-in holiday calendar by canonical name."""
    key = name.strip().upper()
    if key == "WEEKEND_ONLY":
        return WEEKEND_ONLY_CALENDAR
    if key == "TARGET":
        return TARGET_CALENDAR
    raise CalendarError(f"Unknown built-in calendar '{name}'. Supported: WEEKEND_ONLY, TARGET")
