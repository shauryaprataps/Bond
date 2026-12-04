"""Seeded deterministic synthetic bond portfolio and curve generators."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from bond_engine.conventions.daycount import add_months
from bond_engine.conventions.enums import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
    QuoteType,
)
from bond_engine.curves.discount_curve import DiscountCurve
from bond_engine.schedule.generator import generate_schedule
from bond_engine.schedule.models import BondSpec


def generate_sample_curve(as_of_date: date = date(2025, 1, 15)) -> DiscountCurve:
    """Generate a smooth upward-sloping deterministic zero/discount curve."""
    tenors_months_and_rates = [
        (1, Decimal("0.0410")),
        (3, Decimal("0.0420")),
        (6, Decimal("0.0430")),
        (12, Decimal("0.0445")),
        (24, Decimal("0.0460")),
        (36, Decimal("0.0475")),
        (60, Decimal("0.0495")),
        (84, Decimal("0.0510")),
        (120, Decimal("0.0525")),
        (240, Decimal("0.0545")),
        (360, Decimal("0.0550")),
    ]
    z_nodes = [(add_months(as_of_date, m, eom=False), r) for m, r in tenors_months_and_rates]
    return DiscountCurve.from_zero_rates(as_of_date=as_of_date, zero_nodes=z_nodes)


def generate_synthetic_portfolio(
    n: int,
    *,
    seed: int = 42,
    as_of_date: date = date(2025, 1, 15),
    include_curve_quotes: bool = True,
) -> list[dict[str, Any]]:
    """
    Generate `n` deterministic synthetic bond request dicts covering FIXED, ZERO_COUPON,
    STEP_UP, and AMORTIZING instruments across conventions and tenors.
    """
    rng = random.Random(seed)
    day_counts_coupon = [
        DayCount.US_30_360,
        DayCount.EURO_30E_360,
        DayCount.ACT_360,
        DayCount.ACT_365F,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_ACT_ICMA,
    ]
    day_counts_zero = [
        DayCount.ACT_365F,
        DayCount.ACT_360,
        DayCount.ACT_ACT_ISDA,
        DayCount.US_30_360,
        DayCount.EURO_30E_360,
    ]
    bdcs = list(BusinessDayConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    tenors_years = [2, 3, 5, 7, 10, 15, 20, 30]

    records: list[dict[str, Any]] = []
    for i in range(n):
        roll = rng.random()
        if roll < 0.65:
            inst = InstrumentType.FIXED
        elif roll < 0.80:
            inst = InstrumentType.ZERO_COUPON
        elif roll < 0.90:
            inst = InstrumentType.STEP_UP
        else:
            inst = InstrumentType.AMORTIZING

        issue_offset_days = rng.randint(30, 720)
        issue_date = as_of_date - timedelta(days=issue_offset_days)
        tenor_y = rng.choice(tenors_years)
        maturity_date = add_months(issue_date, tenor_y * 12, eom=False)
        if maturity_date <= as_of_date + timedelta(days=30):
            maturity_date = add_months(as_of_date, 24, eom=False)

        bdc = rng.choice(bdcs)
        cal_name = "TARGET" if rng.random() < 0.4 else "WEEKEND_ONLY"
        eom = rng.random() < 0.2

        if inst == InstrumentType.ZERO_COUPON:
            dc = rng.choice(day_counts_zero)
            freq = Frequency.ZERO
            cpn = Decimal("0")
            step_sched: list[list[str]] = []
            amort_sched: list[list[str]] = []
        else:
            dc = rng.choice(day_counts_coupon)
            freq = rng.choice(freqs)
            cpn = Decimal(str(round(rng.uniform(0.02, 0.085), 4)))
            step_sched = []
            amort_sched = []

            if inst == InstrumentType.STEP_UP:
                mid_date = add_months(issue_date, max(12, (tenor_y // 2) * 12), eom=eom)
                step_sched = [
                    [issue_date.isoformat(), str(cpn)],
                    [mid_date.isoformat(), str(cpn + Decimal("0.0100"))],
                ]
            elif inst == InstrumentType.AMORTIZING:
                # Generate schedule first to place equal amortization amounts on final 4 coupon dates
                temp_bond = BondSpec(
                    bond_id=f"TMP-{i}",
                    instrument_type=InstrumentType.FIXED,
                    face_value=Decimal("100"),
                    coupon_rate=cpn,
                    frequency=freq,
                    day_count=dc,
                    bdc=bdc,
                    issue_date=issue_date,
                    maturity_date=maturity_date,
                    eom=eom,
                )
                temp_sched = generate_schedule(temp_bond)
                k_parts = min(4, len(temp_sched))
                if k_parts == 1:
                    amort_sched = [[temp_sched[-1].accrual_end.isoformat(), "100"]]
                else:
                    chunk = Decimal("100") / Decimal(k_parts)
                    chunk_q = chunk.quantize(Decimal("0.01"))
                    rem = Decimal("100") - chunk_q * Decimal(k_parts - 1)
                    selected = temp_sched[-k_parts:]
                    for j, cf in enumerate(selected):
                        amt = rem if j == len(selected) - 1 else chunk_q
                        amort_sched.append([cf.accrual_end.isoformat(), str(amt)])

        if include_curve_quotes and rng.random() < 0.25:
            q_type = QuoteType.CURVE_SPREAD.value
            q_val = str(round(rng.uniform(-0.005, 0.025), 5))
        else:
            q_type = QuoteType.YIELD.value
            q_val = str(round(rng.uniform(0.015, 0.09), 5))

        rec: dict[str, Any] = {
            "bond_id": f"BOND-{i:06d}",
            "instrument_type": inst.value,
            "face_value": "100",
            "coupon_rate": str(cpn),
            "frequency": freq.name,
            "day_count": dc.value,
            "bdc": bdc.value,
            "issue_date": issue_date.isoformat(),
            "maturity_date": maturity_date.isoformat(),
            "eom": eom,
            "settlement_lag": 2,
            "ex_coupon_days": 0,
            "calendar": cal_name,
            "trade_date": as_of_date.isoformat(),
            "quote_type": q_type,
            "quote_value": q_val,
        }
        if step_sched:
            rec["step_schedule"] = step_sched
        if amort_sched:
            rec["amortization_schedule"] = amort_sched
        records.append(rec)

    return records
