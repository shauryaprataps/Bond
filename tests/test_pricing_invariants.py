"""Mathematical invariant, independent textbook oracle, and thread-safety tests."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Context, Decimal, setcontext

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.analytics import price_and_analyze
from bond_engine.conventions import (
    WEEKEND_ONLY_CALENDAR,
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
    QuoteType,
)
from bond_engine.curves import DiscountCurve
from bond_engine.errors import SolverConvergenceError
from bond_engine.pricing import price_from_curve, price_from_yield, solve_ytm
from bond_engine.schedule import generate_schedule
from bond_engine.schedule.models import BondSpec


def _fixed_bond(
    *,
    coupon_rate: Decimal = Decimal("0.06"),
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    day_count: DayCount = DayCount.US_30_360,
    issue_date: date = date(2025, 1, 15),
    maturity_date: date = date(2027, 1, 15),
    bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED,
    ex_coupon_days: int = 0,
) -> BondSpec:
    return BondSpec(
        bond_id="REF-TEST",
        instrument_type=InstrumentType.FIXED,
        face_value=Decimal("100"),
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        bdc=bdc,
        issue_date=issue_date,
        maturity_date=maturity_date,
        ex_coupon_days=ex_coupon_days,
        calendar=WEEKEND_ONLY_CALENDAR,
    )


@pytest.mark.smoke
def test_independent_textbook_zero_coupon_example() -> None:
    """
    Independent analytical check (Fabozzi/Tuckman standard TVM formula):
    5Y zero-coupon bond, 30/360_US (t=5.0), annual compounding yield y=6%:
      P = 100 / 1.06^5 = 74.7258172866...
      MacDur = 5.0, ModDur = 5 / 1.06 = 4.7169811321..., Convexity = 5*6 / 1.06^2 = 26.6998932005...
    """
    zcb = BondSpec(
        bond_id="ZCB-TEXTBOOK",
        instrument_type=InstrumentType.ZERO_COUPON,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCount.US_30_360,
        bdc=BusinessDayConvention.UNADJUSTED,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    res = price_and_analyze(
        zcb,
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.06"),
        settlement_date=date(2025, 1, 15),
    )
    expected_p = 100.0 / (1.06 ** 5)
    expected_mac = 5.0
    expected_mod = 5.0 / 1.06
    expected_conv = (5.0 * 6.0) / (1.06 ** 2)

    assert abs(float(res.dirty_price) - expected_p) < 1e-12
    assert res.clean_price == res.dirty_price
    assert res.accrued_interest == Decimal("0")
    assert abs(float(res.macaulay_duration) - expected_mac) < 1e-12
    assert abs(float(res.modified_duration) - expected_mod) < 1e-12
    assert abs(float(res.convexity) - expected_conv) < 1e-12
    assert res.current_yield == Decimal("0")


@pytest.mark.smoke
def test_independent_textbook_fixed_coupon_example() -> None:
    """
    Independent analytical check (Fabozzi Fixed Income Analysis):
    2Y 6% semi-annual bond, 30/360_US, settling on issue/coupon date 2025-01-15:
      1) At y = 6% (coupon): dirty = clean = 100, accrued = 0.
      2) At y = 8% (4% per half-year): P = 3 * (1 - 1.04^-4)/0.04 + 100 * 1.04^-4.
      3) Halfway through first period (2025-04-15, w = 0.5) at y = 6%:
         accrued = 1.5, dirty = 100 * 1.03^0.5, clean = dirty - 1.5.
    """
    bond = _fixed_bond()

    par_res = price_and_analyze(
        bond,
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.06"),
        settlement_date=date(2025, 1, 15),
    )
    assert abs(par_res.dirty_price - Decimal("100")) < Decimal("1e-14")
    assert abs(par_res.clean_price - Decimal("100")) < Decimal("1e-14")
    assert par_res.accrued_interest == Decimal("0")
    assert abs(par_res.current_yield - Decimal("0.06")) < Decimal("1e-14")

    disc_res = price_and_analyze(
        bond,
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.08"),
        settlement_date=date(2025, 1, 15),
    )
    expected_p = 3.0 * (1.0 - 1.04 ** -4) / 0.04 + 100.0 * (1.04 ** -4)
    expected_mac = sum((k / 2.0) * (103.0 if k == 4 else 3.0) * (1.04 ** -k) for k in range(1, 5)) / expected_p
    assert abs(float(disc_res.clean_price) - expected_p) < 1e-11
    assert abs(float(disc_res.macaulay_duration) - expected_mac) < 1e-11
    assert abs(float(disc_res.modified_duration) - expected_mac / 1.04) < 1e-11

    # Mid-period (2025-04-15): under 30/360_US, elapsed=90, period=180 -> w = 1 - 90/180 = 0.5.
    # Accrued = 1.5, dirty = 100 * 1.03^0.5, clean = dirty - 1.5.
    mid_res = price_and_analyze(
        bond,
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.06"),
        settlement_date=date(2025, 4, 15),
    )
    expected_dirty_mid = 100.0 * math.sqrt(1.03)
    assert mid_res.accrued_interest == Decimal("1.5")
    assert abs(float(mid_res.dirty_price) - expected_dirty_mid) < 1e-11
    assert abs(float(mid_res.clean_price) - (expected_dirty_mid - 1.5)) < 1e-11


def test_one_coupon_left_and_w_plus_accrued_fraction_all_daycounts() -> None:
    from bond_engine.conventions import day_count_fraction
    from bond_engine.precision import fraction_to_decimal
    from bond_engine.pricing.reference import _discount_exponents

    settle = date(2025, 4, 10)
    y = Decimal("0.0525")
    for dc in (
        DayCount.US_30_360,
        DayCount.EURO_30E_360,
        DayCount.ACT_360,
        DayCount.ACT_365F,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_ACT_ICMA,
    ):
        bond = _fixed_bond(
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=dc,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2025, 7, 15),
        )
        sched = generate_schedule(bond)
        w = _discount_exponents(bond, list(sched), settle, 2)[0]
        elapsed_yf = day_count_fraction(
            sched[0].accrual_start,
            settle,
            dc,
            frequency=bond.frequency,
            notional_periods=sched[0].notional_periods,
        )
        acc_frac = fraction_to_decimal(elapsed_yf / sched[0].year_fraction)
        assert abs((w + acc_frac) - Decimal("1")) <= Decimal("1e-30")

        res = price_and_analyze(bond, quote_type=QuoteType.YIELD, quote_value=y, settlement_date=settle)
        expected_dirty = (100.0 + float(sched[0].coupon_amount)) / ((1.0 + float(y) / 2.0) ** float(w))
        assert abs(float(res.dirty_price) - expected_dirty) < 1e-11


@pytest.mark.smoke
def test_microsoft_excel_price_documented_example() -> None:
    """
    Microsoft Excel PRICE() documented example:
    settlement=2008-02-15, maturity=2017-11-15, coupon=5.75%, yield=6.5%,
    frequency=2 (semiannual), basis=0 (30/360 US), redemption=100 -> clean=94.63436162.
    """
    bond = BondSpec(
        bond_id="EXCEL-PRICE-DOC",
        instrument_type=InstrumentType.FIXED,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0575"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.US_30_360,
        bdc=BusinessDayConvention.UNADJUSTED,
        issue_date=date(2007, 11, 15),
        maturity_date=date(2017, 11, 15),
    )
    res = price_and_analyze(
        bond,
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.065"),
        settlement_date=date(2008, 2, 15),
    )
    assert round(float(res.clean_price), 8) == 94.63436162


def test_curve_and_zspread_analytical_consistency() -> None:
    as_of = date(2025, 1, 15)
    d_mat = date(2027, 1, 15)
    curve = DiscountCurve.from_zero_rates(as_of, [(d_mat, Decimal("0.05"))])
    zcb = BondSpec(
        bond_id="ZCB-CRV",
        instrument_type=InstrumentType.ZERO_COUPON,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
        issue_date=as_of,
        maturity_date=d_mat,
    )
    dirty, clean, acc = price_from_curve(zcb, as_of, curve, z_spread=Decimal("0.01"))
    t = (d_mat - as_of).days / 365.0
    expected = 100.0 * math.exp(-0.06 * t)
    assert acc == Decimal("0")
    assert clean == dirty
    assert abs(float(dirty) - expected) < 1e-11


@pytest.mark.smoke
@pytest.mark.parametrize(
    "y_val",
    [
        Decimal("-0.50"),
        Decimal("-0.025"),
        Decimal("-1e-7"),
        Decimal("0"),
        Decimal("1e-9"),
        Decimal("0.05"),
        Decimal("1.50"),
        Decimal("4.00"),
    ],
)
def test_extreme_near_zero_and_negative_yields_converge(y_val: Decimal) -> None:
    bond = _fixed_bond(coupon_rate=Decimal("0.04"), maturity_date=date(2030, 1, 15))
    settle = date(2025, 4, 1)
    dirty, _, _ = price_from_yield(bond, settle, y_val)
    solved = solve_ytm(bond, settle, dirty)
    assert abs(solved - y_val) <= Decimal("1e-12")


def test_solver_rejects_nonpositive_price() -> None:
    bond = _fixed_bond()
    with pytest.raises(SolverConvergenceError):
        solve_ytm(bond, date(2025, 1, 15), Decimal("0"))
    with pytest.raises(SolverConvergenceError):
        solve_ytm(bond, date(2025, 1, 15), Decimal("-5"))


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    years=st.integers(min_value=1, max_value=20),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    day_count=st.sampled_from([DayCount.US_30_360, DayCount.EURO_30E_360, DayCount.ACT_ACT_ICMA]),
    cpn_pct=st.decimals(min_value="0", max_value="12", places=3),
    y_pct=st.decimals(min_value="-40", max_value="80", places=3),
    offset_days=st.integers(min_value=0, max_value=300),
)
def test_pricing_invariants_hypothesis(
    years: int,
    freq: Frequency,
    day_count: DayCount,
    cpn_pct: Decimal,
    y_pct: Decimal,
    offset_days: int,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + years, 1, 15)
    bond = _fixed_bond(
        coupon_rate=cpn_pct / Decimal("100"),
        frequency=freq,
        day_count=day_count,
        issue_date=issue,
        maturity_date=maturity,
        bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    settle = issue + timedelta(days=offset_days)
    if settle >= maturity:
        return
    y = y_pct / Decimal("100")

    res = price_and_analyze(bond, quote_type=QuoteType.YIELD, quote_value=y, settlement_date=settle)

    # 1. dirty == clean + accrued
    assert res.dirty_price == res.clean_price + res.accrued_interest

    # 2. price(yield(price)) == price within 1e-10
    rt = price_and_analyze(
        bond,
        quote_type=QuoteType.CLEAN_PRICE,
        quote_value=res.clean_price,
        settlement_date=settle,
    )
    assert abs(rt.clean_price - res.clean_price) <= Decimal("1e-10")
    assert abs(rt.ytm - y) <= Decimal("1e-10")

    # 3. Convexity >= 0 for plain option-free bonds
    assert res.convexity >= Decimal("0")

    # 4. Price strictly decreasing in yield
    y_hi = y + Decimal("0.005")
    res_hi = price_and_analyze(bond, quote_type=QuoteType.YIELD, quote_value=y_hi, settlement_date=settle)
    assert res_hi.dirty_price < res.dirty_price

    # 5. Zero-yield price == sum of undiscounted future cash flows
    res_zero = price_and_analyze(bond, quote_type=QuoteType.YIELD, quote_value=Decimal("0"), settlement_date=settle)
    sched = generate_schedule(bond)
    undiscounted = sum(cf.total_amount for cf in sched if cf.payment_date > settle)
    assert abs(res_zero.dirty_price - undiscounted) <= Decimal("1e-12")


def test_par_bond_on_coupon_date_invariant() -> None:
    for dc in (DayCount.US_30_360, DayCount.EURO_30E_360, DayCount.ACT_ACT_ICMA):
        for freq in (Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY):
            bond = _fixed_bond(
                coupon_rate=Decimal("0.055"),
                frequency=freq,
                day_count=dc,
                issue_date=date(2025, 1, 15),
                maturity_date=date(2030, 1, 15),
            )
            res = price_and_analyze(
                bond,
                quote_type=QuoteType.YIELD,
                quote_value=Decimal("0.055"),
                settlement_date=date(2025, 1, 15),
            )
            assert abs(res.clean_price - Decimal("100")) <= Decimal("1e-12")
            assert abs(res.dirty_price - Decimal("100")) <= Decimal("1e-12")


def test_thread_safety_under_poisoned_global_decimal_context() -> None:
    bonds = [
        _fixed_bond(coupon_rate=Decimal("0.045"), maturity_date=date(2028 + i, 1, 15))
        for i in range(6)
    ]
    settle = date(2025, 3, 10)
    expected = [
        price_and_analyze(b, quote_type=QuoteType.YIELD, quote_value=Decimal("0.051"), settlement_date=settle).to_quantized_dict()
        for b in bonds
    ]

    def worker(b: BondSpec) -> dict[str, object]:
        # Intentionally poison this worker thread's active decimal context
        setcontext(Context(prec=4))
        return price_and_analyze(
            b, quote_type=QuoteType.YIELD, quote_value=Decimal("0.051"), settlement_date=settle
        ).to_quantized_dict()

    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(worker, bonds))

    assert actual == expected
