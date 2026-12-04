"""Immutable term-sheet and cash-flow dataclasses with strict validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from fractions import Fraction

from bond_engine.conventions.calendars import WEEKEND_ONLY_CALENDAR, HolidayCalendar
from bond_engine.conventions.enums import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
)
from bond_engine.errors import BondValidationError


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Immutable bond term sheet validated at construction."""

    bond_id: str
    instrument_type: InstrumentType
    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCount
    bdc: BusinessDayConvention
    issue_date: date
    maturity_date: date
    dated_date: date | None = None
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    eom: bool = False
    settlement_lag: int = 2
    ex_coupon_days: int = 0
    calendar: HolidayCalendar = field(default=WEEKEND_ONLY_CALENDAR)
    step_schedule: tuple[tuple[date, Decimal], ...] = ()
    amortization_schedule: tuple[tuple[date, Decimal], ...] = ()

    def __post_init__(self) -> None:
        if not self.bond_id or not self.bond_id.strip():
            raise BondValidationError("bond_id must be a non-empty string")
        if not isinstance(self.face_value, Decimal) or not self.face_value.is_finite() or self.face_value <= 0:
            raise BondValidationError(f"face_value must be finite and > 0, got {self.face_value}")
        if not isinstance(self.coupon_rate, Decimal) or not self.coupon_rate.is_finite() or self.coupon_rate < 0:
            raise BondValidationError(f"coupon_rate must be finite and >= 0, got {self.coupon_rate}")

        if self.settlement_lag < 0:
            raise BondValidationError(f"settlement_lag must be >= 0, got {self.settlement_lag}")
        if self.ex_coupon_days < 0:
            raise BondValidationError(f"ex_coupon_days must be >= 0, got {self.ex_coupon_days}")

        accrual_start = self.effective_dated_date
        if self.maturity_date <= self.issue_date:
            raise BondValidationError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )
        if self.maturity_date <= accrual_start:
            raise BondValidationError(
                f"maturity_date ({self.maturity_date}) must be after dated_date ({accrual_start})"
            )

        if self.instrument_type == InstrumentType.ZERO_COUPON:
            if self.coupon_rate != Decimal("0"):
                raise BondValidationError("ZERO_COUPON bond must have coupon_rate == 0")
            if self.frequency != Frequency.ZERO:
                raise BondValidationError("ZERO_COUPON bond must have frequency == Frequency.ZERO")
            if self.day_count == DayCount.ACT_ACT_ICMA:
                raise BondValidationError("ACT/ACT ICMA is not defined for ZERO_COUPON bonds (frequency == 0)")
            if self.first_coupon_date is not None or self.last_coupon_date is not None:
                raise BondValidationError("ZERO_COUPON bond cannot specify first_coupon_date or last_coupon_date")
            if self.ex_coupon_days != 0:
                raise BondValidationError("ZERO_COUPON bond cannot have ex_coupon_days > 0")
        else:
            if self.frequency == Frequency.ZERO:
                raise BondValidationError(f"{self.instrument_type.value} bond requires positive coupon frequency")

        if self.first_coupon_date is not None:
            if not (accrual_start < self.first_coupon_date <= self.maturity_date):
                raise BondValidationError(
                    f"first_coupon_date ({self.first_coupon_date}) must satisfy "
                    f"dated_date ({accrual_start}) < first_coupon_date <= maturity_date ({self.maturity_date})"
                )

        if self.last_coupon_date is not None:
            if not (accrual_start <= self.last_coupon_date < self.maturity_date):
                raise BondValidationError(
                    f"last_coupon_date ({self.last_coupon_date}) must satisfy "
                    f"dated_date ({accrual_start}) <= last_coupon_date < maturity_date ({self.maturity_date})"
                )

        if self.first_coupon_date is not None and self.last_coupon_date is not None:
            if self.first_coupon_date > self.last_coupon_date:
                raise BondValidationError(
                    f"first_coupon_date ({self.first_coupon_date}) cannot be after "
                    f"last_coupon_date ({self.last_coupon_date})"
                )

        if self.instrument_type == InstrumentType.STEP_UP:
            if not self.step_schedule:
                raise BondValidationError("STEP_UP bond requires non-empty step_schedule")
            prev_d: date | None = None
            for step_date, step_rate in self.step_schedule:
                if not isinstance(step_rate, Decimal) or not step_rate.is_finite() or step_rate < 0:
                    raise BondValidationError(f"Step coupon rate must be finite and >= 0, got {step_rate}")
                if prev_d is not None and step_date <= prev_d:
                    raise BondValidationError("step_schedule dates must be strictly increasing")
                prev_d = step_date
        elif self.step_schedule:
            raise BondValidationError(f"step_schedule is only valid for STEP_UP bonds, got {self.instrument_type}")

        if self.instrument_type == InstrumentType.AMORTIZING:
            if not self.amortization_schedule:
                raise BondValidationError("AMORTIZING bond requires non-empty amortization_schedule")
            prev_d = None
            total_principal = Decimal("0")
            for amort_date, amort_amt in self.amortization_schedule:
                if not isinstance(amort_amt, Decimal) or not amort_amt.is_finite() or amort_amt <= 0:
                    raise BondValidationError(f"Amortization amount must be finite and > 0, got {amort_amt}")
                if prev_d is not None and amort_date <= prev_d:
                    raise BondValidationError("amortization_schedule dates must be strictly increasing")
                prev_d = amort_date
                total_principal += amort_amt
            if total_principal != self.face_value:
                raise BondValidationError(
                    f"Amortization amounts must sum exactly to face_value ({self.face_value}), "
                    f"got {total_principal}"
                )
        elif self.amortization_schedule:
            raise BondValidationError(
                f"amortization_schedule is only valid for AMORTIZING bonds, got {self.instrument_type}"
            )

    @property
    def effective_dated_date(self) -> date:
        """Return the accrual start date (`dated_date` or `issue_date`)."""
        return self.dated_date if self.dated_date is not None else self.issue_date


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Immutable scheduled cash flow with unadjusted accrual period and adjusted payment date."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_coupon_date: date | None
    notional_periods: tuple[tuple[date, date], ...]
    year_fraction: Fraction
    outstanding_principal: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal

    @property
    def ref_start(self) -> date:
        """Start of the first ICMA notional reference period."""
        return self.notional_periods[0][0]

    @property
    def ref_end(self) -> date:
        """End of the last ICMA notional reference period."""
        return self.notional_periods[-1][1]

    def is_ex_coupon_on(self, settlement_date: date) -> bool:
        """Return True if `settlement_date` falls inside this cash flow's ex-coupon window."""
        if self.ex_coupon_date is None:
            return False
        return self.ex_coupon_date <= settlement_date < self.payment_date
