"""Deterministic cash-flow schedule generation and accrued interest calculation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from bond_engine.conventions.daycount import add_months, day_count_fraction
from bond_engine.conventions.enums import Frequency, InstrumentType
from bond_engine.errors import (
    BondValidationError,
    ScheduleError,
    SettlementAfterMaturityError,
)
from bond_engine.precision import CTX, fraction_to_decimal
from bond_engine.schedule.models import BondSpec, CashFlow


def resolve_settlement_date(
    bond: BondSpec,
    *,
    trade_date: date | None = None,
    settlement_date: date | None = None,
) -> date:
    """
    Resolve settlement date from either `settlement_date` or `trade_date + T+n` business days.
    Raises SettlementAfterMaturityError if settlement >= maturity_date.
    """
    if (trade_date is None) == (settlement_date is None):
        raise BondValidationError("Specify exactly one of trade_date or settlement_date")

    if settlement_date is not None:
        resolved = settlement_date
    else:
        assert trade_date is not None
        resolved = bond.calendar.shift_business_days(trade_date, bond.settlement_lag)

    adjusted_maturity = bond.calendar.adjust(bond.maturity_date, bond.bdc)
    if resolved >= bond.maturity_date or resolved >= adjusted_maturity:
        raise SettlementAfterMaturityError(
            f"Settlement date ({resolved}) is on or after maturity ({bond.maturity_date} / adj {adjusted_maturity})"
        )
    return resolved


def _generate_backward(
    start_date: date,
    end_date: date,
    step_months: int,
    eom: bool,
) -> tuple[list[tuple[date, date, tuple[tuple[date, date], ...]]],]:
    """
    Generate unadjusted periods stepping backward from `end_date` to `start_date`.
    Returns list of (accrual_start, accrual_end, notional_periods) in chronological order.
    """
    periods: list[tuple[date, date, tuple[tuple[date, date], ...]]] = []
    k = 1
    while True:
        p_end = add_months(end_date, -(k - 1) * step_months, eom=eom)
        p_start = add_months(end_date, -k * step_months, eom=eom)
        if p_start <= start_date:
            periods.append((start_date, p_end, ((p_start, p_end),)))
            break
        periods.append((p_start, p_end, ((p_start, p_end),)))
        k += 1
    periods.reverse()
    return (periods,)


def _generate_forward_regular(
    start_date: date,
    end_date: date,
    step_months: int,
    eom: bool,
    *,
    require_exact: bool,
) -> list[tuple[date, date, tuple[tuple[date, date], ...]]]:
    """Generate unadjusted periods stepping forward from `start_date` to `end_date`."""
    periods: list[tuple[date, date, tuple[tuple[date, date], ...]]] = []
    k = 1
    while True:
        p_start = add_months(start_date, (k - 1) * step_months, eom=eom)
        p_end = add_months(start_date, k * step_months, eom=eom)
        if p_end == end_date:
            periods.append((p_start, p_end, ((p_start, p_end),)))
            return periods
        if p_end > end_date:
            if require_exact:
                raise ScheduleError(
                    f"Regular coupon body between {start_date} and {end_date} "
                    f"does not align with {step_months}M frequency"
                )
            periods.append((p_start, end_date, ((p_start, p_end),)))
            return periods
        periods.append((p_start, p_end, ((p_start, p_end),)))
        k += 1


def _notional_front_stub(
    start_date: date,
    first_coupon_date: date,
    step_months: int,
    eom: bool,
) -> tuple[tuple[date, date], ...]:
    """Tile [start_date, first_coupon_date) backward from first_coupon_date."""
    notionals: list[tuple[date, date]] = []
    k = 1
    while True:
        p_end = add_months(first_coupon_date, -(k - 1) * step_months, eom=eom)
        p_start = add_months(first_coupon_date, -k * step_months, eom=eom)
        notionals.append((p_start, p_end))
        if p_start <= start_date:
            break
        k += 1
    notionals.reverse()
    return tuple(notionals)


def _notional_back_stub(
    last_coupon_date: date,
    maturity_date: date,
    step_months: int,
    eom: bool,
) -> tuple[tuple[date, date], ...]:
    """Tile [last_coupon_date, maturity_date) forward from last_coupon_date."""
    notionals: list[tuple[date, date]] = []
    k = 1
    while True:
        p_start = add_months(last_coupon_date, (k - 1) * step_months, eom=eom)
        p_end = add_months(last_coupon_date, k * step_months, eom=eom)
        notionals.append((p_start, p_end))
        if p_end >= maturity_date:
            break
        k += 1
    return tuple(notionals)


def _build_unadjusted_periods(
    bond: BondSpec,
) -> list[tuple[date, date, tuple[tuple[date, date], ...]]]:
    """Build unadjusted accrual periods and ICMA notional reference periods."""
    start = bond.effective_dated_date
    end = bond.maturity_date
    step_months = 12 // int(bond.frequency)

    if bond.first_coupon_date is None and bond.last_coupon_date is None:
        return _generate_backward(start, end, step_months, bond.eom)[0]

    if bond.first_coupon_date is not None and bond.last_coupon_date is None:
        fc = bond.first_coupon_date
        front = (start, fc, _notional_front_stub(start, fc, step_months, bond.eom))
        if fc == end:
            return [front]
        body = _generate_forward_regular(fc, end, step_months, bond.eom, require_exact=False)
        return [front, *body]

    if bond.first_coupon_date is None and bond.last_coupon_date is not None:
        lc = bond.last_coupon_date
        if lc == start:
            return [(lc, end, _notional_back_stub(lc, end, step_months, bond.eom))]
        body = _generate_backward(start, lc, step_months, bond.eom)[0]
        back = (lc, end, _notional_back_stub(lc, end, step_months, bond.eom))
        return [*body, back]

    # Both first_coupon_date and last_coupon_date provided
    assert bond.first_coupon_date is not None and bond.last_coupon_date is not None
    fc = bond.first_coupon_date
    lc = bond.last_coupon_date
    front = (start, fc, _notional_front_stub(start, fc, step_months, bond.eom))
    back = (lc, end, _notional_back_stub(lc, end, step_months, bond.eom))
    if fc == lc:
        return [front, back]
    body = _generate_forward_regular(fc, lc, step_months, bond.eom, require_exact=True)
    return [front, *body, back]


def _coupon_rate_for_period(bond: BondSpec, accrual_start: date) -> Decimal:
    """Determine applicable annualized coupon rate for a period."""
    if bond.instrument_type != InstrumentType.STEP_UP:
        return bond.coupon_rate
    rate = bond.coupon_rate
    for step_date, step_rate in bond.step_schedule:
        if accrual_start >= step_date:
            rate = step_rate
        else:
            break
    return rate


def generate_schedule(bond: BondSpec) -> tuple[CashFlow, ...]:
    """
    Generate the complete deterministic cash-flow schedule for `bond`.
    Cash flow payment dates are strictly increasing and business-day adjusted.
    """
    with localcontext(CTX):
        start = bond.effective_dated_date
        end = bond.maturity_date

        if bond.instrument_type == InstrumentType.ZERO_COUPON:
            pay_date = bond.calendar.adjust(end, bond.bdc)
            yf = day_count_fraction(start, end, bond.day_count)
            return (
                CashFlow(
                    period_index=0,
                    accrual_start=start,
                    accrual_end=end,
                    payment_date=pay_date,
                    ex_coupon_date=None,
                    notional_periods=((start, end),),
                    year_fraction=yf,
                    outstanding_principal=bond.face_value,
                    coupon_rate=Decimal("0"),
                    coupon_amount=Decimal("0"),
                    principal_amount=bond.face_value,
                    total_amount=bond.face_value,
                ),
            )

        raw_periods = _build_unadjusted_periods(bond)
        amort_map: dict[date, Decimal] = {}
        if bond.instrument_type == InstrumentType.AMORTIZING:
            for amort_date, amort_amt in bond.amortization_schedule:
                amort_map[amort_date] = amort_map.get(amort_date, Decimal("0")) + amort_amt

        cash_flows: list[CashFlow] = []
        outstanding = bond.face_value
        prev_payment_date: date | None = None

        for idx, (acc_start, acc_end, notionals) in enumerate(raw_periods):
            pay_date = bond.calendar.adjust(acc_end, bond.bdc)
            if prev_payment_date is not None and pay_date <= prev_payment_date:
                raise ScheduleError(
                    f"Adjusted payment dates must be strictly increasing: "
                    f"{prev_payment_date} followed by {pay_date}"
                )
            prev_payment_date = pay_date

            ex_date: date | None = None
            if bond.ex_coupon_days > 0:
                ex_date = bond.calendar.shift_business_days(pay_date, -bond.ex_coupon_days)

            yf = day_count_fraction(
                acc_start,
                acc_end,
                bond.day_count,
                frequency=bond.frequency,
                notional_periods=notionals,
                eom=bond.eom,
            )
            yf_dec = fraction_to_decimal(yf, ctx=CTX)
            rate = _coupon_rate_for_period(bond, acc_start)
            coupon_amt = outstanding * rate * yf_dec

            if bond.instrument_type == InstrumentType.AMORTIZING:
                principal_amt = amort_map.pop(acc_end, Decimal("0"))
                if principal_amt > outstanding:
                    raise ScheduleError(
                        f"Amortization {principal_amt} exceeds outstanding principal {outstanding} on {acc_end}"
                    )
            else:
                principal_amt = bond.face_value if idx == len(raw_periods) - 1 else Decimal("0")

            total_amt = coupon_amt + principal_amt
            cash_flows.append(
                CashFlow(
                    period_index=idx,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_date,
                    ex_coupon_date=ex_date,
                    notional_periods=notionals,
                    year_fraction=yf,
                    outstanding_principal=outstanding,
                    coupon_rate=rate,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=total_amt,
                )
            )
            outstanding -= principal_amt

        if amort_map:
            unmatched = ", ".join(str(d) for d in sorted(amort_map))
            raise ScheduleError(
                f"Amortization dates must align with coupon accrual end dates; unmatched: {unmatched}"
            )

        return tuple(cash_flows)


def accrued_interest_at(
    bond: BondSpec,
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
) -> Decimal:
    """
    Compute exact unrounded accrued interest in `CTX` at `settlement_date`.
    - For cum-coupon settlement: `0 <= accrued <= period_coupon`.
    - For ex-coupon settlement (`ex_coupon_date <= settlement < payment_date`): negative rebate.
    """
    if settlement_date >= bond.maturity_date:
        raise SettlementAfterMaturityError(
            f"Settlement date ({settlement_date}) is on or after maturity_date ({bond.maturity_date})"
        )
    if bond.instrument_type == InstrumentType.ZERO_COUPON:
        return Decimal("0")

    with localcontext(CTX):
        if settlement_date <= bond.effective_dated_date:
            return Decimal("0")

        # Find the first cash flow whose adjusted payment date is strictly after settlement_date.
        current_cf: CashFlow | None = None
        for cf in schedule:
            if cf.payment_date > settlement_date:
                current_cf = cf
                break

        if current_cf is None:
            raise SettlementAfterMaturityError(
                f"No cash flow after settlement_date ({settlement_date})"
            )

        if current_cf.is_ex_coupon_on(settlement_date):
            # Ex-coupon: buyer forfeits upcoming coupon, accrued is negative from settlement to accrual_end
            if settlement_date >= current_cf.accrual_end:
                return Decimal("0")
            rem_yf = day_count_fraction(
                settlement_date,
                current_cf.accrual_end,
                bond.day_count,
                frequency=bond.frequency,
                notional_periods=current_cf.notional_periods,
                eom=bond.eom,
            )
            return -current_cf.outstanding_principal * current_cf.coupon_rate * fraction_to_decimal(rem_yf, ctx=CTX)

        # Cum-coupon: if settlement falls on or after accrual_end (when payment rolled forward), cap at accrual_end
        accrued_end = min(settlement_date, current_cf.accrual_end)
        if accrued_end <= current_cf.accrual_start:
            return Decimal("0")

        acc_yf = day_count_fraction(
            current_cf.accrual_start,
            accrued_end,
            bond.day_count,
            frequency=bond.frequency,
            notional_periods=current_cf.notional_periods,
            eom=bond.eom,
        )
        return current_cf.outstanding_principal * current_cf.coupon_rate * fraction_to_decimal(acc_yf, ctx=CTX)
