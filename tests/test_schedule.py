"""Schedule generation, stub, calendar, ex-coupon, and validation tests."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.conventions import (
    TARGET_CALENDAR,
    WEEKEND_ONLY_CALENDAR,
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
)
from bond_engine.errors import (
    BondValidationError,
    ScheduleError,
    SettlementAfterMaturityError,
)
from bond_engine.schedule import (
    BondSpec,
    accrued_interest_at,
    generate_schedule,
    resolve_settlement_date,
)


def _sample_fixed_bond(**overrides) -> BondSpec:
    defaults = dict(
        bond_id="UST-TEST",
        instrument_type=InstrumentType.FIXED,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        eom=False,
        settlement_lag=2,
        ex_coupon_days=0,
        calendar=WEEKEND_ONLY_CALENDAR,
    )
    defaults.update(overrides)
    return BondSpec(**defaults)


def test_regular_fixed_bond_schedule_and_coupon_date_accrued() -> None:
    bond = _sample_fixed_bond()
    sched = generate_schedule(bond)
    assert len(sched) == 4
    assert [cf.accrual_end for cf in sched] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    ]
    assert sum(cf.principal_amount for cf in sched) == Decimal("100")
    assert all(cf.coupon_amount == Decimal("2.5") for cf in sched)

    # Settlement exactly on coupon date -> accrued == 0
    assert accrued_interest_at(bond, sched, date(2024, 7, 15)) == Decimal("0")
    # Settlement mid-period -> 0 < accrued < 2.5
    acc = accrued_interest_at(bond, sched, date(2024, 10, 15))
    assert Decimal("0") < acc < Decimal("2.5")


def test_zero_coupon_schedule() -> None:
    bond = BondSpec(
        bond_id="ZCB-1",
        instrument_type=InstrumentType.ZERO_COUPON,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.FOLLOWING,
        issue_date=date(2024, 1, 10),
        maturity_date=date(2026, 1, 10),  # Saturday -> adjusts to Monday 2026-01-12
    )
    sched = generate_schedule(bond)
    assert len(sched) == 1
    assert sched[0].payment_date == date(2026, 1, 12)
    assert sched[0].coupon_amount == Decimal("0")
    assert sched[0].principal_amount == Decimal("100")
    assert accrued_interest_at(bond, sched, date(2025, 6, 1)) == Decimal("0")


def test_odd_front_and_back_stubs() -> None:
    # Short front stub + long back stub
    bond = _sample_fixed_bond(
        issue_date=date(2024, 1, 15),
        first_coupon_date=date(2024, 4, 15),   # 3M short front
        last_coupon_date=date(2025, 4, 15),    # 9M long back
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.06"),
    )
    sched = generate_schedule(bond)
    assert [(cf.accrual_start, cf.accrual_end) for cf in sched] == [
        (date(2024, 1, 15), date(2024, 4, 15)),
        (date(2024, 4, 15), date(2024, 10, 15)),
        (date(2024, 10, 15), date(2025, 4, 15)),
        (date(2025, 4, 15), date(2026, 1, 15)),
    ]
    # Short front coupon < regular 3.0; long back coupon > regular 3.0
    assert sched[0].coupon_amount < Decimal("3.0")
    assert sched[1].coupon_amount == Decimal("3.0")
    assert sched[3].coupon_amount > Decimal("3.0")


def test_leap_year_feb29_and_eom_rolls() -> None:
    bond_eom = _sample_fixed_bond(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        frequency=Frequency.SEMI_ANNUAL,
        eom=True,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    sched_eom = generate_schedule(bond_eom)
    assert [cf.accrual_end for cf in sched_eom] == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]


def test_settlement_on_holiday_and_maturity_in_settlement_lag() -> None:
    # 2024-03-29 is Good Friday on TARGET
    bond = _sample_fixed_bond(
        issue_date=date(2023, 5, 1),
        maturity_date=date(2026, 5, 1),
        calendar=TARGET_CALENDAR,
        settlement_lag=2,
    )
    sched = generate_schedule(bond)
    # Explicit settlement on a holiday succeeds cleanly
    acc = accrued_interest_at(bond, sched, date(2024, 3, 29))
    assert Decimal("0") < acc < sched[1].coupon_amount

    # Maturity inside settlement lag: trade_date=2026-04-29, T+2 on TARGET -> 2026-05-04 > 2026-05-01
    with pytest.raises(SettlementAfterMaturityError):
        resolve_settlement_date(bond, trade_date=date(2026, 4, 29))

    # Settlement on maturity date rejected
    with pytest.raises(SettlementAfterMaturityError):
        resolve_settlement_date(bond, settlement_date=date(2026, 5, 1))


def test_ex_coupon_window_accrued() -> None:
    bond = _sample_fixed_bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        ex_coupon_days=5,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    first_cf = sched[0]
    assert first_cf.ex_coupon_date is not None
    # One day before ex-coupon date: cum-coupon (positive accrued)
    cum_date = first_cf.ex_coupon_date - timedelta(days=1)
    assert accrued_interest_at(bond, sched, cum_date) > Decimal("0")
    # On ex-coupon date: negative accrued
    assert accrued_interest_at(bond, sched, first_cf.ex_coupon_date) < Decimal("0")


def test_malformed_bond_specs_rejected() -> None:
    with pytest.raises(BondValidationError):
        _sample_fixed_bond(face_value=Decimal("-100"))
    with pytest.raises(BondValidationError):
        _sample_fixed_bond(coupon_rate=Decimal("-0.01"))
    with pytest.raises(BondValidationError):
        _sample_fixed_bond(maturity_date=date(2023, 1, 1))
    with pytest.raises(BondValidationError):
        _sample_fixed_bond(
            instrument_type=InstrumentType.ZERO_COUPON,
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ZERO,
        )
    with pytest.raises(BondValidationError):
        _sample_fixed_bond(
            instrument_type=InstrumentType.ZERO_COUPON,
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_ACT_ICMA,
        )
    with pytest.raises(ScheduleError):
        generate_schedule(
            _sample_fixed_bond(
                first_coupon_date=date(2024, 4, 15),
                last_coupon_date=date(2025, 5, 15),  # Misaligned with 6M steps from Apr 15
                maturity_date=date(2026, 1, 15),
            )
        )


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]),
    day_count=st.sampled_from(list(DayCount)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    coupon_pct=st.decimals(min_value="0", max_value="15", places=3),
    offset_days=st.integers(min_value=1, max_value=300),
)
def test_schedule_invariants_hypothesis(
    years: int,
    freq: Frequency,
    day_count: DayCount,
    bdc: BusinessDayConvention,
    coupon_pct: Decimal,
    offset_days: int,
) -> None:
    issue = date(2024, 2, 29)
    maturity = date(2024 + years, 2, 28)
    bond = BondSpec(
        bond_id="HYP-1",
        instrument_type=InstrumentType.FIXED,
        face_value=Decimal("100"),
        coupon_rate=coupon_pct / Decimal("100"),
        frequency=freq,
        day_count=day_count,
        bdc=bdc,
        issue_date=issue,
        maturity_date=maturity,
        eom=True,
        calendar=TARGET_CALENDAR,
    )
    sched = generate_schedule(bond)
    assert len(sched) >= 1

    # Strictly increasing adjusted payment dates
    for prev_cf, cur_cf in zip(sched, sched[1:]):
        assert cur_cf.payment_date > prev_cf.payment_date
        assert cur_cf.accrual_start == prev_cf.accrual_end

    # Last cash flow == business-day adjusted maturity, principal sums to face
    assert sched[-1].payment_date == TARGET_CALENDAR.adjust(maturity, bdc)
    assert sum(cf.principal_amount for cf in sched) == bond.face_value

    # 0 <= accrued <= active period coupon for cum-coupon settlement
    settlement = issue + timedelta(days=offset_days)
    if settlement < maturity and settlement < sched[-1].payment_date:
        acc = accrued_interest_at(bond, sched, settlement)
        active_cf = next(cf for cf in sched if cf.payment_date > settlement)
        assert Decimal("0") <= acc <= active_cf.coupon_amount
