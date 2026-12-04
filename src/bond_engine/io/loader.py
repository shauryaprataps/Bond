"""Load and validate bond pricing requests from JSON or CSV."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bond_engine.conventions.calendars import (
    WEEKEND_ONLY_CALENDAR,
    HolidayCalendar,
    calendar_from_dates,
    get_calendar,
)
from bond_engine.conventions.enums import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
    QuoteType,
)
from bond_engine.errors import BondValidationError
from bond_engine.schedule.models import BondSpec


@dataclass(frozen=True, slots=True)
class ParsedBondRequest:
    """Validated bond term sheet paired with settlement and quote inputs."""

    bond: BondSpec
    trade_date: date | None
    settlement_date: date | None
    quote_type: QuoteType
    quote_value: Decimal


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    raise BondValidationError(f"Invalid boolean value: {val!r}")


def _parse_date_opt(val: Any) -> date | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "null":
        return None
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise BondValidationError(f"Invalid ISO date: {val!r}") from exc


def _parse_decimal(val: Any, field_name: str) -> Decimal:
    try:
        return Decimal(str(val).strip())
    except (InvalidOperation, ValueError) as exc:
        raise BondValidationError(f"Invalid Decimal for {field_name}: {val!r}") from exc


def _parse_frequency(val: Any) -> Frequency:
    if isinstance(val, Frequency):
        return val
    if isinstance(val, int):
        try:
            return Frequency(val)
        except ValueError as exc:
            raise BondValidationError(f"Unsupported frequency: {val}") from exc
    s = str(val).strip().upper()
    if s.isdigit():
        try:
            return Frequency(int(s))
        except ValueError as exc:
            raise BondValidationError(f"Unsupported frequency: {val}") from exc
    try:
        return Frequency[s]
    except KeyError as exc:
        raise BondValidationError(f"Unsupported frequency: {val!r}") from exc


def _parse_calendar(val: Any) -> HolidayCalendar:
    if val is None or str(val).strip() == "":
        return WEEKEND_ONLY_CALENDAR
    if isinstance(val, HolidayCalendar):
        return val
    if isinstance(val, dict):
        name = str(val.get("name", "CUSTOM"))
        dates = [date.fromisoformat(str(d)) for d in val.get("holidays", [])]
        return calendar_from_dates(name, dates)
    return get_calendar(str(val))


def _parse_schedule_pairs(val: Any, field_name: str) -> tuple[tuple[date, Decimal], ...]:
    if val is None or val == "" or val == []:
        return ()
    raw = json.loads(val) if isinstance(val, str) else val
    if not isinstance(raw, list):
        raise BondValidationError(f"{field_name} must be a list of [date, value] pairs")
    pairs: list[tuple[date, Decimal]] = []
    for item in raw:
        if isinstance(item, dict):
            d_raw = item.get("date")
            v_raw = item.get("rate", item.get("amount"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            d_raw, v_raw = item
        else:
            raise BondValidationError(f"Invalid entry in {field_name}: {item!r}")
        pairs.append((date.fromisoformat(str(d_raw)), _parse_decimal(v_raw, field_name)))
    return tuple(pairs)


def parse_bond_request(raw: dict[str, Any]) -> ParsedBondRequest:
    """Parse and strictly validate a raw dictionary into a `ParsedBondRequest`."""
    try:
        bond_id = str(raw["bond_id"])
        inst_type = InstrumentType(str(raw["instrument_type"]).strip().upper())
        face_value = _parse_decimal(raw["face_value"], "face_value")
        coupon_rate = _parse_decimal(raw.get("coupon_rate", "0"), "coupon_rate")
        frequency = _parse_frequency(raw.get("frequency", "ZERO" if inst_type == InstrumentType.ZERO_COUPON else "SEMI_ANNUAL"))
        day_count = DayCount(str(raw["day_count"]).strip())
        bdc = BusinessDayConvention(str(raw.get("bdc", "MODIFIED_FOLLOWING")).strip().upper())
        issue_date = _parse_date_opt(raw["issue_date"])
        maturity_date = _parse_date_opt(raw["maturity_date"])
        if issue_date is None or maturity_date is None:
            raise BondValidationError("issue_date and maturity_date are required")

        dated_date = _parse_date_opt(raw.get("dated_date"))
        first_coupon_date = _parse_date_opt(raw.get("first_coupon_date"))
        last_coupon_date = _parse_date_opt(raw.get("last_coupon_date"))
        eom = _parse_bool(raw.get("eom", False))
        settlement_lag = int(raw.get("settlement_lag", 2))
        ex_coupon_days = int(raw.get("ex_coupon_days", 0))
        calendar = _parse_calendar(raw.get("calendar"))
        step_schedule = _parse_schedule_pairs(raw.get("step_schedule"), "step_schedule")
        amort_schedule = _parse_schedule_pairs(raw.get("amortization_schedule"), "amortization_schedule")

        bond = BondSpec(
            bond_id=bond_id,
            instrument_type=inst_type,
            face_value=face_value,
            coupon_rate=coupon_rate,
            frequency=frequency,
            day_count=day_count,
            bdc=bdc,
            issue_date=issue_date,
            maturity_date=maturity_date,
            dated_date=dated_date,
            first_coupon_date=first_coupon_date,
            last_coupon_date=last_coupon_date,
            eom=eom,
            settlement_lag=settlement_lag,
            ex_coupon_days=ex_coupon_days,
            calendar=calendar,
            step_schedule=step_schedule,
            amortization_schedule=amort_schedule,
        )

        trade_date = _parse_date_opt(raw.get("trade_date"))
        settlement_date = _parse_date_opt(raw.get("settlement_date"))
        quote_type = QuoteType(str(raw["quote_type"]).strip().upper())
        quote_value = _parse_decimal(raw["quote_value"], "quote_value")

        return ParsedBondRequest(
            bond=bond,
            trade_date=trade_date,
            settlement_date=settlement_date,
            quote_type=quote_type,
            quote_value=quote_value,
        )
    except BondValidationError:
        raise
    except KeyError as exc:
        raise BondValidationError(f"Missing required bond field: {exc}") from exc
    except Exception as exc:
        raise BondValidationError(f"Invalid bond input: {exc}") from exc


def load_raw_bond_records(path: str | Path) -> list[dict[str, Any]]:
    """Load raw bond request records from a JSON or CSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise BondValidationError(f"Bonds input file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, dict) and "bonds" in payload:
            records = payload["bonds"]
        elif isinstance(payload, list):
            records = payload
        else:
            raise BondValidationError("JSON bonds file must be a list or object with 'bonds' list")
        if not isinstance(records, list):
            raise BondValidationError("'bonds' field must be a list")
        return [dict(r) for r in records]

    lines = [ln for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []
    reader = csv.DictReader(lines)
    return [dict(row) for row in reader]
