"""
Vectorized NumPy batch bond pricing and analytics (fast path).

Scope & Determinism Guarantees:
- Reference path (`pricing/reference.py`) is bit-exact Decimal/Fraction arithmetic everywhere.
- Fast path (`pricing/batch.py`) compiles validated bonds to float64 ONCE, freezes converged
  rows in the vectorized solver via a boolean mask, and accumulates cash flows using an
  explicit left-to-right loop over the cash-flow axis (never `np.sum` over the padded axis).
- In a fixed environment (single-threaded BLAS), outputs are deterministic, invariant to
  batch size, other bonds in the batch, and input permutation (bit-exact), and agree with
  the Decimal reference path within `1e-10` on price/analytics.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, localcontext
from typing import Any, Sequence

import numpy as np

from bond_engine.conventions.daycount import day_count_fraction
from bond_engine.conventions.enums import DayCount, InstrumentType, QuoteType
from bond_engine.curves.discount_curve import DiscountCurve
from bond_engine.errors import BondEngineError, BondValidationError, CurveError, SolverConvergenceError
from bond_engine.io.loader import ParsedBondRequest, parse_bond_request
from bond_engine.precision import CTX, quantize_analytics, quantize_price, quantize_rate
from bond_engine.pricing.reference import (
    _effective_amount,
    _future_cash_flows,
    effective_compounding_frequency,
)
from bond_engine.schedule.generator import (
    accrued_interest_at,
    generate_schedule,
    resolve_settlement_date,
)
from bond_engine.schedule.models import BondSpec, CashFlow


@dataclass(frozen=True, slots=True)
class BatchCompileError:
    """Per-bond compilation or pricing failure returned without aborting the batch."""

    index: int
    bond_id: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class CompiledBatch:
    """Padded contiguous float64 representation of validated bonds."""

    total_count: int
    valid_indices: np.ndarray        # (M,) int64 mapping back to input order
    bond_ids: tuple[str, ...]
    settlement_dates: tuple[date, ...]
    num_cash_flows: np.ndarray       # (M,) int64 total schedule CF count
    cf_amounts: np.ndarray           # (M, max_cf) float64 contiguous
    cf_exponents: np.ndarray         # (M, max_cf) float64 contiguous (in periods)
    cf_mask: np.ndarray              # (M, max_cf) bool contiguous
    comp_freq: np.ndarray            # (M,) float64
    accrued: np.ndarray              # (M,) float64
    annual_coupon: np.ndarray        # (M,) float64
    coupon_rate: np.ndarray          # (M,) float64
    quote_kind: np.ndarray           # (M,) int8: 0=YIELD, 1=CLEAN, 2=DIRTY, 3=CURVE_SPREAD
    quote_value: np.ndarray          # (M,) float64
    curve_dirty_targets: np.ndarray  # (M,) float64 (populated for CURVE_SPREAD)
    errors: tuple[BatchCompileError, ...]


@dataclass(frozen=True, slots=True)
class BatchBondResult:
    """Single-bond result item from batch pricing (success or typed error)."""

    index: int
    bond_id: str
    status: str
    settlement_date: date | None = None
    accrued_interest: float | None = None
    clean_price: float | None = None
    dirty_price: float | None = None
    ytm: float | None = None
    current_yield: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None
    num_cash_flows: int | None = None
    error_type: str | None = None
    message: str | None = None

    def to_quantized_dict(self) -> dict[str, object]:
        """Serialize identically to the reference path with fixed-precision strings."""
        if self.status != "ok":
            return {
                "bond_id": self.bond_id,
                "error_type": self.error_type,
                "message": self.message,
                "status": "error",
            }
        assert self.settlement_date is not None
        assert self.accrued_interest is not None
        assert self.dirty_price is not None
        assert self.ytm is not None
        assert self.current_yield is not None
        assert self.macaulay_duration is not None
        assert self.modified_duration is not None
        assert self.convexity is not None
        assert self.dv01 is not None
        assert self.num_cash_flows is not None

        with localcontext(CTX):
            acc_q = quantize_price(Decimal.from_float(self.accrued_interest))
            dirty_q = quantize_price(Decimal.from_float(self.dirty_price))
            clean_q = CTX.subtract(dirty_q, acc_q)
            return {
                "accrued_interest": str(acc_q),
                "bond_id": self.bond_id,
                "clean_price": str(clean_q),
                "convexity": str(quantize_analytics(Decimal.from_float(self.convexity))),
                "current_yield": str(quantize_rate(Decimal.from_float(self.current_yield))),
                "dirty_price": str(dirty_q),
                "dv01": str(quantize_analytics(Decimal.from_float(self.dv01))),
                "macaulay_duration": str(quantize_analytics(Decimal.from_float(self.macaulay_duration))),
                "modified_duration": str(quantize_analytics(Decimal.from_float(self.modified_duration))),
                "num_cash_flows": self.num_cash_flows,
                "settlement_date": self.settlement_date.isoformat(),
                "status": "ok",
                "ytm": str(quantize_rate(Decimal.from_float(self.ytm))),
            }


def _discount_exponents_float(
    bond: BondSpec,
    future_cfs: list[CashFlow],
    settlement_date: date,
    comp_freq: int,
) -> list[float]:
    """Compute float64 discount exponents directly from exact Fractions (no Decimal round-trip)."""
    if bond.instrument_type == InstrumentType.ZERO_COUPON:
        yf = day_count_fraction(settlement_date, bond.maturity_date, bond.day_count)
        return [float(yf) * float(comp_freq)]

    f = int(bond.frequency)
    cf0 = future_cfs[0]
    if settlement_date >= cf0.accrual_end:
        w = 0.0
    else:
        is_regular_cf0 = (
            len(cf0.notional_periods) == 1
            and cf0.accrual_start == cf0.notional_periods[0][0]
            and cf0.accrual_end == cf0.notional_periods[0][1]
        )
        if settlement_date <= cf0.accrual_start:
            elapsed_frac = 0.0
        else:
            elapsed_yf = day_count_fraction(
                cf0.accrual_start,
                settlement_date,
                bond.day_count,
                frequency=bond.frequency,
                notional_periods=cf0.notional_periods,
                eom=bond.eom,
            )
            elapsed_frac = float(elapsed_yf / cf0.year_fraction)

        one_minus_acc = 1.0 - elapsed_frac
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
            w = float(stub_periods_frac) * float(f) * one_minus_acc

    exponents: list[float] = [w]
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
        acc += float(step_frac) * float(f)
        exponents.append(acc)

    if comp_freq != f:
        scale = float(comp_freq) / float(f)
        return [e * scale for e in exponents]
    return exponents


def _current_annual_coupon_float(bond: BondSpec, schedule: tuple[CashFlow, ...], settlement_date: date) -> float:
    for cf in schedule:
        if cf.payment_date > settlement_date:
            return float(cf.outstanding_principal * cf.coupon_rate)
    return 0.0


def compile_batch(
    requests: Sequence[ParsedBondRequest | dict[str, Any]],
    *,
    curve: DiscountCurve | None = None,
) -> CompiledBatch:
    """
    Validate and compile bond requests into padded contiguous float64 arrays.
    Fractions and Decimals are converted to float64 once here.
    Per-bond errors are collected into `CompiledBatch.errors`.
    """
    valid_indices: list[int] = []
    bond_ids: list[str] = []
    settlement_dates: list[date] = []
    num_cfs_list: list[int] = []
    rows_amt: list[list[float]] = []
    rows_exp: list[list[float]] = []
    comp_freqs: list[float] = []
    accrueds: list[float] = []
    annual_cpns: list[float] = []
    cpn_rates: list[float] = []
    quote_kinds: list[int] = []
    quote_vals: list[float] = []
    curve_targets: list[float] = []
    errors: list[BatchCompileError] = []

    max_cf = 0

    with localcontext(CTX):
        for idx, item in enumerate(requests):
            if isinstance(item, ParsedBondRequest):
                raw_id = item.bond.bond_id
            elif isinstance(item, dict):
                raw_id = str(item.get("bond_id", f"ROW-{idx}"))
            else:
                errors.append(
                    BatchCompileError(idx, f"ROW-{idx}", "BondValidationError", f"Unsupported item type: {type(item)}")
                )
                continue

            try:
                req = item if isinstance(item, ParsedBondRequest) else parse_bond_request(item)
                bond = req.bond
                if not req.quote_value.is_finite():
                    raise BondValidationError(f"quote_value must be finite, got {req.quote_value}")

                settle = resolve_settlement_date(
                    bond, trade_date=req.trade_date, settlement_date=req.settlement_date
                )
                sched = generate_schedule(bond)
                future_cfs = _future_cash_flows(sched, settle)
                comp_f = effective_compounding_frequency(bond)
                exps = _discount_exponents_float(bond, future_cfs, settle, comp_f)
                acc = accrued_interest_at(bond, sched, settle)

                amts = [float(_effective_amount(cf, settle)) for cf in future_cfs]

                q_kind = {
                    QuoteType.YIELD: 0,
                    QuoteType.CLEAN_PRICE: 1,
                    QuoteType.DIRTY_PRICE: 2,
                    QuoteType.CURVE_SPREAD: 3,
                }[req.quote_type]

                if req.quote_type == QuoteType.YIELD and float(req.quote_value) <= -float(comp_f):
                    raise BondValidationError(
                        f"Yield ({req.quote_value}) must satisfy y > -{comp_f}"
                    )

                curve_dirty = 0.0
                if req.quote_type == QuoteType.CURVE_SPREAD:
                    if curve is None:
                        raise CurveError("CURVE_SPREAD quoting requires a DiscountCurve")
                    if settle < curve.as_of_date:
                        raise CurveError(f"Settlement date ({settle}) precedes curve as_of_date ({curve.as_of_date})")
                    z_f = float(req.quote_value)
                    df_settle = curve.df_with_spread_float(settle, z_f)
                    pv_curve = 0.0
                    for cf, amt_f in zip(future_cfs, amts):
                        df_cf = curve.df_with_spread_float(cf.payment_date, z_f)
                        pv_curve += amt_f * (df_cf / df_settle)
                    curve_dirty = pv_curve

                max_cf = max(max_cf, len(amts))
                valid_indices.append(idx)
                bond_ids.append(bond.bond_id)
                settlement_dates.append(settle)
                num_cfs_list.append(len(sched))
                rows_amt.append(amts)
                rows_exp.append(exps)
                comp_freqs.append(float(comp_f))
                accrueds.append(float(acc))
                annual_cpns.append(_current_annual_coupon_float(bond, sched, settle))
                cpn_rates.append(float(bond.coupon_rate))
                quote_kinds.append(q_kind)
                quote_vals.append(float(req.quote_value))
                curve_targets.append(curve_dirty)
            except BondEngineError as exc:
                errors.append(BatchCompileError(idx, raw_id, type(exc).__name__, str(exc)))

    m = len(valid_indices)
    cf_amounts = np.zeros((m, max_cf), dtype=np.float64, order="C")
    cf_exponents = np.zeros((m, max_cf), dtype=np.float64, order="C")
    cf_mask = np.zeros((m, max_cf), dtype=bool, order="C")

    for r_idx, (amts, exps) in enumerate(zip(rows_amt, rows_exp)):
        k = len(amts)
        cf_amounts[r_idx, :k] = amts
        cf_exponents[r_idx, :k] = exps
        cf_mask[r_idx, :k] = True

    return CompiledBatch(
        total_count=len(requests),
        valid_indices=np.asarray(valid_indices, dtype=np.int64),
        bond_ids=tuple(bond_ids),
        settlement_dates=tuple(settlement_dates),
        num_cash_flows=np.asarray(num_cfs_list, dtype=np.int64),
        cf_amounts=cf_amounts,
        cf_exponents=cf_exponents,
        cf_mask=cf_mask,
        comp_freq=np.asarray(comp_freqs, dtype=np.float64),
        accrued=np.asarray(accrueds, dtype=np.float64),
        annual_coupon=np.asarray(annual_cpns, dtype=np.float64),
        coupon_rate=np.asarray(cpn_rates, dtype=np.float64),
        quote_kind=np.asarray(quote_kinds, dtype=np.int8),
        quote_value=np.asarray(quote_vals, dtype=np.float64),
        curve_dirty_targets=np.asarray(curve_targets, dtype=np.float64),
        errors=tuple(errors),
    )


def _eval_pv_and_deriv(
    cf_amounts: np.ndarray,
    cf_exponents: np.ndarray,
    cf_mask: np.ndarray,
    comp_freq: np.ndarray,
    y: np.ndarray,
    *,
    with_second_deriv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate `(dirty, dp_dy, d2p_dy2, weighted_time)` using an explicit left-to-right
    loop over the cash-flow axis (no `np.sum` over the padded axis).
    """
    n_rows, max_cf = cf_amounts.shape
    ratio = y / comp_freq
    base = 1.0 + ratio
    log_base = np.log1p(ratio)
    inv_base = 1.0 / base
    inv_freq = 1.0 / comp_freq

    dirty = np.zeros(n_rows, dtype=np.float64)
    dp_dy = np.zeros(n_rows, dtype=np.float64)
    d2p_dy2 = np.zeros(n_rows, dtype=np.float64)
    weighted_time = np.zeros(n_rows, dtype=np.float64)

    for j in range(max_cf):
        mask_j = cf_mask[:, j]
        tau_j = cf_exponents[:, j]
        amt_j = cf_amounts[:, j]
        pv_j = np.where(mask_j, amt_j * np.exp(-tau_j * log_base), 0.0)
        t_j = tau_j * inv_freq
        dirty += pv_j
        dp_dy -= (t_j * inv_base) * pv_j
        if with_second_deriv:
            weighted_time += t_j * pv_j
            d2p_dy2 += (t_j * (t_j + inv_freq) * inv_base * inv_base) * pv_j

    return dirty, dp_dy, d2p_dy2, weighted_time


def _solve_ytm_vectorized(
    cf_amounts: np.ndarray,
    cf_exponents: np.ndarray,
    cf_mask: np.ndarray,
    comp_freq: np.ndarray,
    coupon_rate: np.ndarray,
    target_dirty: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Vectorized safeguarded Newton + bisection solver with per-row convergence freezing.
    Returns `(ytm, failed_mask, failure_reasons)`.
    """
    m = len(target_dirty)
    ytm = np.zeros(m, dtype=np.float64)
    failed = np.zeros(m, dtype=bool)
    reasons = [""] * m

    if m == 0:
        return ytm, failed, reasons

    bad_target = ~np.isfinite(target_dirty) | (target_dirty <= 0.0)
    if np.any(bad_target):
        for r in np.flatnonzero(bad_target):
            failed[r] = True
            reasons[r] = f"target_dirty_price must be > 0 to solve YTM, got {target_dirty[r]}"

    min_domain = -comp_freq
    lo = np.maximum(-0.25, min_domain + 0.01)
    hi = np.full(m, 0.25, dtype=np.float64)

    # Expand lower bracket for active rows where P(lo) < target_dirty
    need_lo = ~failed
    for _ in range(120):
        idx_lo = np.flatnonzero(need_lo)
        if len(idx_lo) == 0:
            break
        p_lo, _, _, _ = _eval_pv_and_deriv(
            cf_amounts[idx_lo], cf_exponents[idx_lo], cf_mask[idx_lo], comp_freq[idx_lo], lo[idx_lo]
        )
        still = p_lo < target_dirty[idx_lo]
        need_lo[idx_lo[~still]] = False
        if not np.any(still):
            break
        upd = idx_lo[still]
        lo[upd] = 0.5 * (lo[upd] + min_domain[upd])
        too_close = lo[upd] <= min_domain[upd]
        if np.any(too_close):
            for r in upd[too_close]:
                failed[r] = True
                need_lo[r] = False
                reasons[r] = "Failed to bracket lower YTM bound above -frequency"

    if np.any(need_lo):
        for r in np.flatnonzero(need_lo):
            failed[r] = True
            reasons[r] = "Target dirty price exceeds representable PV near lower yield bound"

    # Expand upper bracket for active rows where P(hi) > target_dirty
    need_hi = ~failed
    for _ in range(120):
        idx_hi = np.flatnonzero(need_hi)
        if len(idx_hi) == 0:
            break
        p_hi, _, _, _ = _eval_pv_and_deriv(
            cf_amounts[idx_hi], cf_exponents[idx_hi], cf_mask[idx_hi], comp_freq[idx_hi], hi[idx_hi]
        )
        still = p_hi > target_dirty[idx_hi]
        need_hi[idx_hi[~still]] = False
        if not np.any(still):
            break
        upd = idx_hi[still]
        hi[upd] = hi[upd] * 2.0 + 0.5

    if np.any(need_hi):
        for r in np.flatnonzero(need_hi):
            failed[r] = True
            reasons[r] = "Target dirty price below minimum PV at high yield"

    # Initialize guess inside (lo, hi)
    guess = np.where(coupon_rate > 0.0, coupon_rate, 0.05)
    y = np.where((guess > lo) & (guess < hi), guess, 0.5 * (lo + hi))
    prev_step = hi - lo
    converged = failed.copy()  # already-failed rows are excluded from active loop
    price_tol = min(tol * 1e-2, 1e-14) * np.maximum(1.0, target_dirty)

    for _ in range(max_iter):
        active = np.flatnonzero(~converged)
        if len(active) == 0:
            break

        p_a, dp_a, _, _ = _eval_pv_and_deriv(
            cf_amounts[active],
            cf_exponents[active],
            cf_mask[active],
            comp_freq[active],
            y[active],
        )
        err_a = p_a - target_dirty[active]

        # Update brackets on active rows
        gt_mask = err_a > 0.0
        lo_a = lo[active]
        hi_a = hi[active]
        lo[active[gt_mask]] = y[active[gt_mask]]
        hi[active[~gt_mask]] = y[active[~gt_mask]]
        lo_a = lo[active]
        hi_a = hi[active]

        # Freeze newly converged rows immediately
        err_done = np.abs(err_a) <= price_tol[active]
        bracket_done = (hi_a - lo_a) <= tol
        done_a = err_done | bracket_done

        if np.any(done_a):
            done_rows = active[done_a]
            # For rows hitting bracket tolerance without exact err_done, use midpoint
            mid_only = done_a & ~err_done
            if np.any(mid_only):
                mid_rows = active[mid_only]
                y[mid_rows] = 0.5 * (lo[mid_rows] + hi[mid_rows])
            converged[done_rows] = True

        rem_mask = ~done_a
        if not np.any(rem_mask):
            break

        rem_rows = active[rem_mask]
        err_r = err_a[rem_mask]
        dp_r = dp_a[rem_mask]
        lo_r = lo[rem_rows]
        hi_r = hi[rem_rows]
        y_r = y[rem_rows]
        prev_r = prev_step[rem_rows]

        with np.errstate(divide="ignore", invalid="ignore"):
            step_r = err_r / dp_r
            cand_r = y_r - step_r

        valid_newton = (
            (dp_r != 0.0)
            & np.isfinite(cand_r)
            & (cand_r > lo_r)
            & (cand_r < hi_r)
            & (np.abs(step_r) <= 0.9 * prev_r)
        )
        mid_r = 0.5 * (lo_r + hi_r)
        next_r = np.where(valid_newton, cand_r, mid_r)
        prev_step[rem_rows] = np.abs(next_r - y_r)
        y[rem_rows] = next_r

    still_unconv = ~converged & ~failed
    if np.any(still_unconv):
        for r in np.flatnonzero(still_unconv):
            failed[r] = True
            reasons[r] = f"YTM solver did not converge within {max_iter} iterations"

    return y, failed, reasons


def _price_batch_worker(args: tuple[int, Sequence[ParsedBondRequest | dict[str, Any]], DiscountCurve | None]) -> list[BatchBondResult]:
    offset, chunk, curve = args
    local_res = _price_batch_serial(chunk, curve=curve)
    return [replace(r, index=offset + r.index) for r in local_res]


def price_batch(
    requests: Sequence[ParsedBondRequest | dict[str, Any]],
    *,
    curve: DiscountCurve | None = None,
    workers: int = 1,
) -> list[BatchBondResult]:
    """
    Price and analyze a batch of bonds via the vectorized NumPy fast path.
    Returns `list[BatchBondResult]` strictly ordered by input index.
    Per-bond errors are captured as `status == "error"` items, never raised.
    When `workers > 1`, shards `requests` into contiguous chunks across worker processes
    and merges outputs strictly in input order.
    """
    if workers < 1:
        raise BondValidationError(f"workers must be >= 1, got {workers}")
    n = len(requests)
    if workers == 1 or n < workers * 2:
        return _price_batch_serial(requests, curve=curve)

    chunk_size = (n + workers - 1) // workers
    tasks = [
        (start, requests[start : min(start + chunk_size, n)], curve)
        for start in range(0, n, chunk_size)
    ]
    merged: list[BatchBondResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_res in pool.map(_price_batch_worker, tasks):
            merged.extend(chunk_res)
    return merged


def _price_batch_serial(
    requests: Sequence[ParsedBondRequest | dict[str, Any]],
    *,
    curve: DiscountCurve | None = None,
) -> list[BatchBondResult]:
    """Single-process batch pricing implementation."""
    compiled = compile_batch(requests, curve=curve)
    results: list[BatchBondResult | None] = [None] * compiled.total_count

    for err in compiled.errors:
        results[err.index] = BatchBondResult(
            index=err.index,
            bond_id=err.bond_id,
            status="error",
            error_type=err.error_type,
            message=err.message,
        )

    m = len(compiled.valid_indices)
    if m == 0:
        return [r for r in results if r is not None]

    ytm = np.zeros(m, dtype=np.float64)
    solve_mask = compiled.quote_kind != 0
    yield_mask = ~solve_mask
    if np.any(yield_mask):
        ytm[yield_mask] = compiled.quote_value[yield_mask]

    row_failed = np.zeros(m, dtype=bool)
    row_fail_msgs = [""] * m

    if np.any(solve_mask):
        s_idx = np.flatnonzero(solve_mask)
        q_kind_s = compiled.quote_kind[s_idx]
        q_val_s = compiled.quote_value[s_idx]
        target_dirty_s = np.where(
            q_kind_s == 1,
            q_val_s + compiled.accrued[s_idx],
            np.where(q_kind_s == 2, q_val_s, compiled.curve_dirty_targets[s_idx]),
        )
        solved_y, s_failed, s_reasons = _solve_ytm_vectorized(
            compiled.cf_amounts[s_idx],
            compiled.cf_exponents[s_idx],
            compiled.cf_mask[s_idx],
            compiled.comp_freq[s_idx],
            compiled.coupon_rate[s_idx],
            target_dirty_s,
        )
        ytm[s_idx] = solved_y
        for pos, r_idx in enumerate(s_idx):
            if s_failed[pos]:
                row_failed[r_idx] = True
                row_fail_msgs[r_idx] = s_reasons[pos]

    # Evaluate final price + analytics on non-failed rows
    ok_idx = np.flatnonzero(~row_failed)
    if len(ok_idx) > 0:
        dirty_ok, dp_ok, d2p_ok, wtime_ok = _eval_pv_and_deriv(
            compiled.cf_amounts[ok_idx],
            compiled.cf_exponents[ok_idx],
            compiled.cf_mask[ok_idx],
            compiled.comp_freq[ok_idx],
            ytm[ok_idx],
            with_second_deriv=True,
        )
        # Preserve exact curve dirty price for CURVE_SPREAD quotes
        is_curve_ok = compiled.quote_kind[ok_idx] == 3
        dirty_final = np.where(is_curve_ok, compiled.curve_dirty_targets[ok_idx], dirty_ok)
        acc_ok = compiled.accrued[ok_idx]
        clean_ok = dirty_final - acc_ok

        mac_dur_ok = wtime_ok / dirty_ok
        mod_dur_ok = -dp_ok / dirty_ok
        conv_ok = d2p_ok / dirty_ok
        dv01_ok = -dp_ok * 0.0001
        ann_cpn_ok = compiled.annual_coupon[ok_idx]

        for pos, r_idx in enumerate(ok_idx):
            orig_idx = int(compiled.valid_indices[r_idx])
            b_id = compiled.bond_ids[r_idx]
            d_val = float(dirty_final[pos])
            c_val = float(clean_ok[pos])
            ann_c = float(ann_cpn_ok[pos])

            if d_val <= 0.0:
                results[orig_idx] = BatchBondResult(
                    index=orig_idx,
                    bond_id=b_id,
                    status="error",
                    error_type="BondValidationError",
                    message=f"Dirty price must be > 0, got {d_val}",
                )
                continue

            if ann_c == 0.0:
                cy_val = 0.0
            elif c_val <= 0.0:
                results[orig_idx] = BatchBondResult(
                    index=orig_idx,
                    bond_id=b_id,
                    status="error",
                    error_type="BondValidationError",
                    message=f"Clean price must be > 0 for current_yield, got {c_val}",
                )
                continue
            else:
                cy_val = ann_c / c_val

            results[orig_idx] = BatchBondResult(
                index=orig_idx,
                bond_id=b_id,
                status="ok",
                settlement_date=compiled.settlement_dates[r_idx],
                accrued_interest=float(acc_ok[pos]),
                clean_price=c_val,
                dirty_price=d_val,
                ytm=float(ytm[r_idx]),
                current_yield=cy_val,
                macaulay_duration=float(mac_dur_ok[pos]),
                modified_duration=float(mod_dur_ok[pos]),
                convexity=float(conv_ok[pos]),
                dv01=float(dv01_ok[pos]),
                num_cash_flows=int(compiled.num_cash_flows[r_idx]),
            )

    for r_idx in np.flatnonzero(row_failed):
        orig_idx = int(compiled.valid_indices[r_idx])
        results[orig_idx] = BatchBondResult(
            index=orig_idx,
            bond_id=compiled.bond_ids[r_idx],
            status="error",
            error_type=SolverConvergenceError.__name__,
            message=row_fail_msgs[r_idx],
        )

    return [r for r in results if r is not None]
