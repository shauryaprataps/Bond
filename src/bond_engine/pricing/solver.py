"""YTM root-finding solver: Newton-Raphson with bracketed bisection/Brent fallback."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bond_engine.errors import SolverConvergenceError
from bond_engine.precision import CTX
from bond_engine.pricing.reference import (
    effective_compounding_frequency,
    evaluate_yield_pv_and_derivatives,
)
from bond_engine.schedule.generator import generate_schedule
from bond_engine.schedule.models import BondSpec, CashFlow


def solve_ytm(
    bond: BondSpec,
    settlement_date: date,
    target_dirty_price: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    compounding_freq: int | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
) -> Decimal:
    """
    Solve for YTM `y > -comp_freq` such that `dirty_price(y) == target_dirty_price`
    within `tol` (default `1e-12`).

    Uses analytical Newton steps safeguarded inside a dynamically expanded bracket,
    falling back to secant/bisection whenever Newton steps outside the active bracket
    or derivative magnitude is insufficient.
    """
    if not isinstance(target_dirty_price, Decimal) or not target_dirty_price.is_finite():
        raise SolverConvergenceError(f"target_dirty_price must be finite, got {target_dirty_price}")
    if target_dirty_price <= Decimal("0"):
        raise SolverConvergenceError(
            f"target_dirty_price must be > 0 to solve YTM, got {target_dirty_price}"
        )
    if tol <= Decimal("0"):
        raise SolverConvergenceError(f"Solver tolerance must be > 0, got {tol}")

    comp_freq = effective_compounding_frequency(bond, compounding_freq)
    min_domain = -Decimal(comp_freq)

    with localcontext(CTX):
        sched = schedule if schedule is not None else generate_schedule(bond)

        def eval_fn(y: Decimal) -> tuple[Decimal, Decimal]:
            p, dp, _, _, _ = evaluate_yield_pv_and_derivatives(
                bond,
                settlement_date,
                y,
                schedule=sched,
                compounding_freq=comp_freq,
            )
            return p - target_dirty_price, dp

        # Establish guaranteed sign-changing bracket [lo, hi] with f(lo) >= 0 >= f(hi)
        lo = max(Decimal("-0.25"), min_domain + Decimal("0.01"))
        hi = Decimal("0.25")

        f_lo, _ = eval_fn(lo)
        for _ in range(120):
            if f_lo >= Decimal("0"):
                break
            lo = (lo + min_domain) / Decimal("2")
            if lo <= min_domain:
                raise SolverConvergenceError("Failed to bracket lower YTM bound above -frequency")
            f_lo, _ = eval_fn(lo)
        else:
            raise SolverConvergenceError(
                f"Target dirty price {target_dirty_price} exceeds maximum representable PV near y -> -{comp_freq}"
            )

        if f_lo == Decimal("0"):
            return lo

        f_hi, _ = eval_fn(hi)
        for _ in range(120):
            if f_hi <= Decimal("0"):
                break
            hi = hi * Decimal("2") + Decimal("0.5")
            f_hi, _ = eval_fn(hi)
        else:
            raise SolverConvergenceError(
                f"Target dirty price {target_dirty_price} is below minimum PV at high yield"
            )

        if f_hi == Decimal("0"):
            return hi

        # Initial guess near coupon rate if inside (lo, hi)
        guess = bond.coupon_rate if bond.coupon_rate > Decimal("0") else Decimal("0.05")
        if lo < guess < hi:
            y = guess
        else:
            y = (lo + hi) / Decimal("2")

        prev_step = hi - lo
        price_tol = min(tol * Decimal("1e-2"), Decimal("1e-14")) * max(Decimal("1"), target_dirty_price)

        for _ in range(max_iter):
            f_y, df_y = eval_fn(y)
            if abs(f_y) <= price_tol:
                return y

            if f_y > Decimal("0"):
                lo = y
                f_lo = f_y
            else:
                hi = y
                f_hi = f_y

            if (hi - lo) <= tol:
                return (lo + hi) / Decimal("2")

            # Try safeguarded Newton step; fall back to bisection if outside (lo, hi) or sluggish
            use_bisect = False
            if df_y == Decimal("0"):
                use_bisect = True
            else:
                newton_step = f_y / df_y
                y_cand = y - newton_step
                if not (lo < y_cand < hi):
                    use_bisect = True
                elif abs(newton_step) > Decimal("0.9") * prev_step:
                    # Ensure strict bracket progress; alternate/bisect if Newton stalls
                    y_cand_mid = (lo + hi) / Decimal("2")
                    y_next = y_cand if abs(y_cand - y) < abs(hi - lo) else y_cand_mid
                    prev_step = abs(y_next - y)
                    y = y_next
                    continue
                else:
                    prev_step = abs(newton_step)
                    y = y_cand
                    continue

            if use_bisect:
                y_next = (lo + hi) / Decimal("2")
                prev_step = abs(hi - lo) / Decimal("2")
                y = y_next

        raise SolverConvergenceError(
            f"YTM solver did not converge within {max_iter} iterations (bracket=[{lo}, {hi}])"
        )
