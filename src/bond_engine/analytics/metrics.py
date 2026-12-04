"""Full bond pricing and risk analytics on the reference Decimal path."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.conventions.enums import InstrumentType, QuoteType
from bond_engine.curves.discount_curve import DiscountCurve
from bond_engine.errors import BondValidationError, CurveError
from bond_engine.precision import (
    CTX,
    quantize_analytics,
    quantize_price,
    quantize_rate,
)
from bond_engine.pricing.reference import (
    effective_compounding_frequency,
    evaluate_yield_pv_and_derivatives,
    price_from_curve,
)
from bond_engine.pricing.solver import solve_ytm
from bond_engine.schedule.generator import (
    accrued_interest_at,
    generate_schedule,
    resolve_settlement_date,
)
from bond_engine.schedule.models import BondSpec, CashFlow


@dataclass(frozen=True, slots=True)
class AnalyticsResult:
    """Complete immutable pricing and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    accrued_interest: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    ytm: Decimal
    current_yield: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    cash_flows: tuple[CashFlow, ...]

    def to_quantized_dict(self) -> dict[str, object]:
        """Return canonical fixed-precision string mapping preserving dirty == clean + accrued."""
        with localcontext(CTX):
            acc_q = quantize_price(self.accrued_interest)
            dirty_q = quantize_price(self.dirty_price)
            clean_q = CTX.subtract(dirty_q, acc_q)
            return {
                "accrued_interest": str(acc_q),
                "bond_id": self.bond_id,
                "clean_price": str(clean_q),
                "convexity": str(quantize_analytics(self.convexity)),
                "current_yield": str(quantize_rate(self.current_yield)),
                "dirty_price": str(dirty_q),
                "dv01": str(quantize_analytics(self.dv01)),
                "macaulay_duration": str(quantize_analytics(self.macaulay_duration)),
                "modified_duration": str(quantize_analytics(self.modified_duration)),
                "num_cash_flows": len(self.cash_flows),
                "settlement_date": self.settlement_date.isoformat(),
                "ytm": str(quantize_rate(self.ytm)),
            }


def _current_annual_coupon(bond: BondSpec, schedule: tuple[CashFlow, ...], settlement_date: date) -> Decimal:
    if bond.instrument_type == InstrumentType.ZERO_COUPON:
        return Decimal("0")
    for cf in schedule:
        if cf.payment_date > settlement_date:
            return cf.outstanding_principal * cf.coupon_rate
    return Decimal("0")


def price_and_analyze(
    bond: BondSpec,
    *,
    quote_type: QuoteType,
    quote_value: Decimal,
    trade_date: date | None = None,
    settlement_date: date | None = None,
    curve: DiscountCurve | None = None,
    compounding_freq: int | None = None,
) -> AnalyticsResult:
    """
    Price a bond and compute full risk analytics on the Decimal reference path.

    Supported `quote_type` values:
    - `YIELD`: `quote_value` is annualized YTM in decimal (e.g., `0.05` = 5%).
    - `CLEAN_PRICE`: `quote_value` is clean price; YTM is solved from dirty = clean + accrued.
    - `DIRTY_PRICE`: `quote_value` is dirty price; YTM is solved directly.
    - `CURVE_SPREAD`: `quote_value` is continuous Z-spread (decimal) over `curve` (ACT/365F).
    """
    if not isinstance(quote_value, Decimal) or not quote_value.is_finite():
        raise BondValidationError(f"quote_value must be a finite Decimal, got {quote_value}")

    with localcontext(CTX):
        resolved_settle = resolve_settlement_date(
            bond, trade_date=trade_date, settlement_date=settlement_date
        )
        sched = generate_schedule(bond)
        comp_freq = effective_compounding_frequency(bond, compounding_freq)

        if quote_type == QuoteType.YIELD:
            ytm = quote_value
            dirty, dp_dy, d2p_dy2, accrued, breakdown = evaluate_yield_pv_and_derivatives(
                bond,
                resolved_settle,
                ytm,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            clean = dirty - accrued
        elif quote_type == QuoteType.CLEAN_PRICE:
            accrued = accrued_interest_at(bond, sched, resolved_settle)
            target_dirty = quote_value + accrued
            ytm = solve_ytm(
                bond,
                resolved_settle,
                target_dirty,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            dirty, dp_dy, d2p_dy2, accrued, breakdown = evaluate_yield_pv_and_derivatives(
                bond,
                resolved_settle,
                ytm,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            clean = dirty - accrued
        elif quote_type == QuoteType.DIRTY_PRICE:
            ytm = solve_ytm(
                bond,
                resolved_settle,
                quote_value,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            dirty, dp_dy, d2p_dy2, accrued, breakdown = evaluate_yield_pv_and_derivatives(
                bond,
                resolved_settle,
                ytm,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            clean = dirty - accrued
        elif quote_type == QuoteType.CURVE_SPREAD:
            if curve is None:
                raise CurveError("CURVE_SPREAD quoting requires a DiscountCurve")
            curve_dirty, _, curve_accrued = price_from_curve(
                bond,
                resolved_settle,
                curve,
                z_spread=quote_value,
                schedule=sched,
            )
            ytm = solve_ytm(
                bond,
                resolved_settle,
                curve_dirty,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            _, dp_dy, d2p_dy2, _, breakdown = evaluate_yield_pv_and_derivatives(
                bond,
                resolved_settle,
                ytm,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            dirty = curve_dirty
            accrued = curve_accrued
            clean = dirty - accrued
        else:
            raise BondValidationError(f"Unsupported QuoteType: {quote_type}")

        if dirty <= Decimal("0"):
            raise BondValidationError(f"Dirty price must be > 0 for duration/convexity, got {dirty}")

        weighted_time = sum((item.time_years * item.pv for item in breakdown), Decimal("0"))
        mac_dur = weighted_time / dirty
        mod_dur = -dp_dy / dirty
        convexity = d2p_dy2 / dirty
        dv01 = -dp_dy * Decimal("0.0001")

        annual_cpn = _current_annual_coupon(bond, sched, resolved_settle)
        if bond.instrument_type == InstrumentType.ZERO_COUPON or annual_cpn == Decimal("0"):
            curr_yield = Decimal("0")
        elif clean <= Decimal("0"):
            raise BondValidationError(f"Clean price must be > 0 for current_yield, got {clean}")
        else:
            curr_yield = annual_cpn / clean

        # Quantize public outputs to 1e-12 so dirty == clean + accrued holds under caller default prec=28
        out_q = Decimal("1e-12")
        accrued_out = CTX.quantize(accrued, out_q)
        dirty_out = CTX.quantize(dirty, out_q)
        clean_out = CTX.subtract(dirty_out, accrued_out)
        return AnalyticsResult(
            bond_id=bond.bond_id,
            settlement_date=resolved_settle,
            accrued_interest=accrued_out,
            clean_price=clean_out,
            dirty_price=dirty_out,
            ytm=CTX.quantize(ytm, out_q),
            current_yield=CTX.quantize(curr_yield, out_q),
            macaulay_duration=CTX.quantize(mac_dur, out_q),
            modified_duration=CTX.quantize(mod_dur, out_q),
            convexity=CTX.quantize(convexity, out_q),
            dv01=CTX.quantize(dv01, out_q),
            cash_flows=sched,
        )
