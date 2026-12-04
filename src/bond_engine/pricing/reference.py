"""
Reference Decimal/Fraction bond pricing from yield or discount curve.

Conventions:
- Yield compounding: periodic at coupon frequency `f` (street/ICMA convention).
  For ZERO_COUPON bonds (`frequency == 0`), default compounding frequency is `1` (annual).
- Discount exponent for each future cash flow `cf` (`cf.payment_date > settlement_date`):
  `w + sum(step_k)`, where for a regular active period
  `w = 1 - elapsed_yf / full_yf` computed under the bond's own day-count convention
  (so `w + accrued_fraction == 1`). For odd front stubs, `w = stub_periods * (1 - elapsed_yf / full_yf)`
  with `stub_periods = f * ACT/ACT_ICMA(acc_start, acc_end)` using ICMA notional reference periods.
  Each subsequent period adds `step_k = f * ACT/ACT_ICMA(acc_start, acc_end)` (= 1 for regular periods,
  fractional for odd back stubs).
- Ex-coupon: if `settlement_date` lies in `[ex_coupon_date, payment_date)`, the coupon
  component of that cash flow belongs to the seller and is excluded from PV.
- Curve + Z-spread: `DF_s(d) = DF(d) * exp(-s * t_ACT365F)`, discounted back to `settlement_date`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.conventions.daycount import day_count_fraction
from bond_engine.conventions.enums import DayCount, InstrumentType
from bond_engine.curves.discount_curve import DiscountCurve
from bond_engine.errors import BondValidationError, CurveError, SettlementAfterMaturityError
from bond_engine.precision import CTX, fraction_to_decimal
from bond_engine.schedule.generator import accrued_interest_at, generate_schedule
from bond_engine.schedule.models import BondSpec, CashFlow


@dataclass(frozen=True, slots=True)
class CashFlowPV:
    """Discounted cash-flow breakdown for reference pricing and analytics."""

    cash_flow: CashFlow
    effective_amount: Decimal
    exponent_periods: Decimal
    time_years: Decimal
    pv: Decimal


def effective_compounding_frequency(bond: BondSpec, compounding_freq: int | None = None) -> int:
    """Return yield compounding frequency (`1` default for ZERO_COUPON)."""
    if compounding_freq is not None:
        if compounding_freq <= 0:
            raise BondValidationError(f"compounding_freq must be > 0, got {compounding_freq}")
        return compounding_freq
    if bond.instrument_type == InstrumentType.ZERO_COUPON:
        return 1
    return int(bond.frequency)


def _future_cash_flows(schedule: tuple[CashFlow, ...], settlement_date: date) -> list[CashFlow]:
    return [cf for cf in schedule if cf.payment_date > settlement_date]


def _effective_amount(cf: CashFlow, settlement_date: date) -> Decimal:
    if cf.is_ex_coupon_on(settlement_date):
        return cf.principal_amount
    return cf.total_amount


def _discount_exponents(
    bond: BondSpec,
    future_cfs: list[CashFlow],
    settlement_date: date,
    comp_freq: int,
) -> list[Decimal]:
    """Compute remaining discount exponents in compounding periods for each future cash flow."""
    if not future_cfs:
        raise SettlementAfterMaturityError(
            f"No cash flows strictly after settlement_date ({settlement_date})"
        )

    if bond.instrument_type == InstrumentType.ZERO_COUPON:
        yf = day_count_fraction(settlement_date, bond.maturity_date, bond.day_count)
        return [fraction_to_decimal(yf, ctx=CTX) * Decimal(comp_freq)]

    f = int(bond.frequency)
    cf0 = future_cfs[0]
    if settlement_date >= cf0.accrual_end:
        w = Decimal("0")
    else:
        is_regular_cf0 = (
            len(cf0.notional_periods) == 1
            and cf0.accrual_start == cf0.notional_periods[0][0]
            and cf0.accrual_end == cf0.notional_periods[0][1]
        )
        if settlement_date <= cf0.accrual_start:
            elapsed_frac = Decimal("0")
        else:
            elapsed_yf = day_count_fraction(
                cf0.accrual_start,
                settlement_date,
                bond.day_count,
                frequency=bond.frequency,
                notional_periods=cf0.notional_periods,
                eom=bond.eom,
            )
            elapsed_frac = fraction_to_decimal(elapsed_yf / cf0.year_fraction, ctx=CTX)

        one_minus_acc = Decimal("1") - elapsed_frac
        if is_regular_cf0:
            w = one_minus_acc
        else:
            stub_periods_frac = day_count_fraction(
                cf0.accrual_start,
                cf0.accrual_end,
                DayCount.ACT_ACT_ICMA,
                frequency=bond.frequency,
                notional_periods=cf0.notional_periods,
                eom=bond.eom,
            )
            stub_periods = fraction_to_decimal(stub_periods_frac, ctx=CTX) * Decimal(f)
            w = stub_periods * one_minus_acc

    exponents: list[Decimal] = [w]
    acc = w
    for cf in future_cfs[1:]:
        step_frac = day_count_fraction(
            cf.accrual_start,
            cf.accrual_end,
            DayCount.ACT_ACT_ICMA,
            frequency=bond.frequency,
            notional_periods=cf.notional_periods,
            eom=bond.eom,
        )
        acc = acc + fraction_to_decimal(step_frac, ctx=CTX) * Decimal(f)
        exponents.append(acc)

    if comp_freq != f:
        scale = Decimal(comp_freq) / Decimal(f)
        return [e * scale for e in exponents]
    return exponents


def evaluate_yield_pv_and_derivatives(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    compounding_freq: int | None = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal, list[CashFlowPV]]:
    """
    Evaluate `(dirty_price, dP/dy, d2P/dy2, accrued, breakdown)` at `ytm` under `CTX`.
    Requires `ytm > -comp_freq`.
    """
    if not isinstance(ytm, Decimal) or not ytm.is_finite():
        raise BondValidationError(f"Yield must be a finite Decimal, got {ytm}")

    comp_freq = effective_compounding_frequency(bond, compounding_freq)
    if ytm <= -Decimal(comp_freq):
        raise BondValidationError(
            f"Yield ({ytm}) must satisfy y > -{comp_freq} for compounding frequency {comp_freq}"
        )

    with localcontext(CTX):
        sched = schedule if schedule is not None else generate_schedule(bond)
        if settlement_date >= bond.maturity_date or settlement_date >= sched[-1].payment_date:
            raise SettlementAfterMaturityError(
                f"Settlement date ({settlement_date}) is on or after maturity/final payment"
            )

        future_cfs = _future_cash_flows(sched, settlement_date)
        exponents = _discount_exponents(bond, future_cfs, settlement_date, comp_freq)
        accrued = accrued_interest_at(bond, sched, settlement_date)

        freq_dec = Decimal(comp_freq)
        base = Decimal("1") + ytm / freq_dec

        dirty = Decimal("0")
        dp_dy = Decimal("0")
        d2p_dy2 = Decimal("0")
        breakdown: list[CashFlowPV] = []

        for cf, tau in zip(future_cfs, exponents):
            amt = _effective_amount(cf, settlement_date)
            t_years = tau / freq_dec
            df = CTX.power(base, -tau)
            pv = amt * df
            dirty += pv
            if tau != Decimal("0"):
                dp_dy -= (t_years / base) * pv
                d2p_dy2 += (t_years * (t_years + Decimal("1") / freq_dec) / (base * base)) * pv
            breakdown.append(
                CashFlowPV(
                    cash_flow=cf,
                    effective_amount=amt,
                    exponent_periods=tau,
                    time_years=t_years,
                    pv=pv,
                )
            )

        return dirty, dp_dy, d2p_dy2, accrued, breakdown


def price_from_yield(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    compounding_freq: int | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return `(dirty_price, clean_price, accrued_interest)` at `ytm` under `CTX`."""
    with localcontext(CTX):
        dirty, _, _, accrued, _ = evaluate_yield_pv_and_derivatives(
            bond,
            settlement_date,
            ytm,
            schedule=schedule,
            compounding_freq=compounding_freq,
        )
        clean = dirty - accrued
        return dirty, clean, accrued


def price_from_curve(
    bond: BondSpec,
    settlement_date: date,
    curve: DiscountCurve,
    *,
    z_spread: Decimal = Decimal("0"),
    schedule: tuple[CashFlow, ...] | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """
    Price `bond` at `settlement_date` off `curve` + optional continuous `z_spread` (ACT/365F).
    Returns `(dirty_price, clean_price, accrued_interest)` under `CTX`.
    """
    if settlement_date < curve.as_of_date:
        raise CurveError(
            f"Settlement date ({settlement_date}) precedes curve as_of_date ({curve.as_of_date})"
        )
    if not isinstance(z_spread, Decimal) or not z_spread.is_finite():
        raise CurveError(f"z_spread must be a finite Decimal, got {z_spread}")

    with localcontext(CTX):
        sched = schedule if schedule is not None else generate_schedule(bond)
        if settlement_date >= bond.maturity_date or settlement_date >= sched[-1].payment_date:
            raise SettlementAfterMaturityError(
                f"Settlement date ({settlement_date}) is on or after maturity/final payment"
            )

        future_cfs = _future_cash_flows(sched, settlement_date)
        accrued = accrued_interest_at(bond, sched, settlement_date)
        df_settle = curve.df_with_spread(settlement_date, z_spread)

        dirty = Decimal("0")
        for cf in future_cfs:
            amt = _effective_amount(cf, settlement_date)
            df_cf = curve.df_with_spread(cf.payment_date, z_spread)
            dirty += amt * (df_cf / df_settle)

        clean = dirty - accrued
        return dirty, clean, accrued
