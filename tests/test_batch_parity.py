"""Batch fast-path parity, permutation/size invariance, determinism, and thread-safety tests."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.analytics import price_and_analyze
from bond_engine.conventions import (
    TARGET_CALENDAR,
    WEEKEND_ONLY_CALENDAR,
    BusinessDayConvention,
    DayCount,
    Frequency,
    InstrumentType,
    QuoteType,
)
from bond_engine.io import (
    ParsedBondRequest,
    generate_sample_curve,
    generate_synthetic_portfolio,
    sha256_canonical,
)
from bond_engine.pricing import price_batch


def _make_fixed_req(
    bond_id: str,
    *,
    years: int,
    freq: Frequency,
    day_count: DayCount,
    cpn: Decimal,
    quote_type: QuoteType,
    quote_value: Decimal,
    issue_date: date = date(2024, 2, 29),
    first_coupon_date: date | None = None,
    last_coupon_date: date | None = None,
    eom: bool = True,
    settle_offset: int = 30,
) -> ParsedBondRequest:
    maturity = date(issue_date.year + years, 2, 28) if (issue_date.month == 2 and issue_date.day == 29) else date(issue_date.year + years, issue_date.month, issue_date.day)
    bond = ParsedBondRequest(
        bond=type_bond_spec(
            bond_id=bond_id,
            instrument_type=InstrumentType.FIXED,
            face_value=Decimal("100"),
            coupon_rate=cpn,
            frequency=freq,
            day_count=day_count,
            bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=issue_date,
            maturity_date=maturity,
            first_coupon_date=first_coupon_date,
            last_coupon_date=last_coupon_date,
            eom=eom,
            calendar=TARGET_CALENDAR,
        ),
        trade_date=None,
        settlement_date=issue_date + timedelta(days=settle_offset),
        quote_type=quote_type,
        quote_value=quote_value,
    )
    return bond


def type_bond_spec(**kwargs):
    from bond_engine.schedule import BondSpec

    return BondSpec(**kwargs)


@pytest.mark.smoke
def test_mixed_1cf_and_60cf_batch_parity_and_neighbor_invariance() -> None:
    curve = generate_sample_curve(date(2025, 1, 15))
    short_zcb = ParsedBondRequest(
        bond=type_bond_spec(
            bond_id="SHORT-1CF",
            instrument_type=InstrumentType.ZERO_COUPON,
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
            bdc=BusinessDayConvention.FOLLOWING,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
        ),
        trade_date=None,
        settlement_date=date(2025, 2, 1),
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.045"),
    )
    long_quarterly = _make_fixed_req(
        "LONG-60CF",
        years=15,
        freq=Frequency.QUARTERLY,
        day_count=DayCount.ACT_ACT_ICMA,
        cpn=Decimal("0.055"),
        quote_type=QuoteType.CLEAN_PRICE,
        quote_value=Decimal("98.75"),
    )
    stub_bond = _make_fixed_req(
        "STUB-BOND",
        years=4,
        freq=Frequency.SEMI_ANNUAL,
        day_count=DayCount.US_30_360,
        cpn=Decimal("0.06"),
        quote_type=QuoteType.CURVE_SPREAD,
        quote_value=Decimal("0.0125"),
        issue_date=date(2025, 1, 15),
        first_coupon_date=date(2025, 4, 15),
        last_coupon_date=date(2028, 4, 15),
        eom=False,
        settle_offset=45,
    )

    batch = [short_zcb, long_quarterly, stub_bond]
    batch_res = price_batch(batch, curve=curve)
    assert len(batch_res) == 3

    for req, fast in zip(batch, batch_res):
        ref = price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            settlement_date=req.settlement_date,
            curve=curve,
        )
        assert fast.status == "ok"
        assert abs(fast.clean_price - float(ref.clean_price)) <= 1e-10
        assert abs(fast.dirty_price - float(ref.dirty_price)) <= 1e-10
        assert abs(fast.ytm - float(ref.ytm)) <= 1e-10
        assert abs(fast.modified_duration - float(ref.modified_duration)) <= 1e-10
        assert abs(fast.convexity - float(ref.convexity)) <= 1e-10
        assert abs(fast.dv01 - float(ref.dv01)) <= 1e-10

        # Batch-size / neighbor invariance: pricing [req] alone is bit-exact with mixed batch
        solo = price_batch([req], curve=curve)[0]
        assert solo.clean_price == fast.clean_price
        assert solo.dirty_price == fast.dirty_price
        assert solo.ytm == fast.ytm
        assert solo.modified_duration == fast.modified_duration
        assert solo.convexity == fast.convexity
        assert solo.dv01 == fast.dv01


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    day_count=st.sampled_from(list(DayCount)),
    cpn_pct=st.decimals(min_value="0", max_value="12", places=3),
    y_pct=st.decimals(min_value="-30", max_value="120", places=3),
    offset_days=st.integers(min_value=0, max_value=250),
    use_clean_quote=st.booleans(),
)
def test_scalar_vs_batch_parity_hypothesis(
    years: int,
    freq: Frequency,
    day_count: DayCount,
    cpn_pct: Decimal,
    y_pct: Decimal,
    offset_days: int,
    use_clean_quote: bool,
) -> None:
    y = y_pct / Decimal("100")
    req_y = _make_fixed_req(
        "HYP-BATCH",
        years=years,
        freq=freq,
        day_count=day_count,
        cpn=cpn_pct / Decimal("100"),
        quote_type=QuoteType.YIELD,
        quote_value=y,
        settle_offset=offset_days,
    )
    if req_y.settlement_date >= req_y.bond.maturity_date:
        return

    ref_y = price_and_analyze(
        req_y.bond,
        quote_type=QuoteType.YIELD,
        quote_value=y,
        settlement_date=req_y.settlement_date,
    )

    if use_clean_quote:
        req = ParsedBondRequest(
            bond=req_y.bond,
            trade_date=None,
            settlement_date=req_y.settlement_date,
            quote_type=QuoteType.CLEAN_PRICE,
            quote_value=ref_y.clean_price,
        )
        ref = price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            settlement_date=req.settlement_date,
        )
    else:
        req = req_y
        ref = ref_y

    # Pair with a 60-CF bond in the same batch to verify padding neutrality
    pad_bond = _make_fixed_req(
        "PAD-60",
        years=15,
        freq=Frequency.QUARTERLY,
        day_count=DayCount.US_30_360,
        cpn=Decimal("0.05"),
        quote_type=QuoteType.YIELD,
        quote_value=Decimal("0.05"),
    )
    fast = price_batch([req, pad_bond])[0]
    assert fast.status == "ok"
    assert abs(fast.dirty_price - float(ref.dirty_price)) <= 1e-10
    assert abs(fast.clean_price - float(ref.clean_price)) <= 1e-10
    assert abs(fast.ytm - float(ref.ytm)) <= 1e-10
    assert abs(fast.macaulay_duration - float(ref.macaulay_duration)) <= 1e-10
    assert abs(fast.modified_duration - float(ref.modified_duration)) <= 1e-10
    assert abs(fast.convexity - float(ref.convexity)) <= 1e-10
    assert abs(fast.dv01 - float(ref.dv01)) <= 1e-10


@pytest.mark.smoke
def test_permutation_invariance_and_repeat_run_sha256() -> None:
    curve = generate_sample_curve(date(2025, 1, 15))
    records = generate_synthetic_portfolio(120, seed=99, as_of_date=date(2025, 1, 15))

    res1 = price_batch(records, curve=curve)
    res2 = price_batch(records, curve=curve)
    q1 = [r.to_quantized_dict() for r in res1]
    q2 = [r.to_quantized_dict() for r in res2]
    assert sha256_canonical(q1) == sha256_canonical(q2)

    rng = random.Random(12345)
    perm = list(range(len(records)))
    rng.shuffle(perm)
    shuffled = [records[p] for p in perm]
    shuf_res = price_batch(shuffled, curve=curve)

    # Unshuffle and verify bit-exact float64 equality
    unshuffled = [None] * len(records)
    for pos, orig_idx in enumerate(perm):
        unshuffled[orig_idx] = shuf_res[pos]

    for orig, unshuf in zip(res1, unshuffled):
        assert unshuf is not None
        assert orig.clean_price == unshuf.clean_price
        assert orig.dirty_price == unshuf.dirty_price
        assert orig.ytm == unshuf.ytm
        assert orig.modified_duration == unshuf.modified_duration
        assert orig.convexity == unshuf.convexity
        assert orig.dv01 == unshuf.dv01


def test_batch_thread_safety_and_per_bond_error_isolation() -> None:
    curve = generate_sample_curve(date(2025, 1, 15))
    base_records = generate_synthetic_portfolio(60, seed=7, as_of_date=date(2025, 1, 15))

    # Inject malformed bonds into the batch
    bad_mat = dict(base_records[0], bond_id="BAD-MAT", maturity_date="2020-01-01")
    bad_price = dict(base_records[1], bond_id="BAD-SOLVE", quote_type="DIRTY_PRICE", quote_value="-10")
    mixed = [bad_mat, *base_records[:25], bad_price, *base_records[25:]]

    expected_dicts = [r.to_quantized_dict() for r in price_batch(mixed, curve=curve)]
    expected_sha = sha256_canonical(expected_dicts)

    by_id = {d["bond_id"]: d for d in expected_dicts}
    assert by_id["BAD-MAT"]["status"] == "error"
    assert by_id["BAD-MAT"]["error_type"] == "BondValidationError"
    assert by_id["BAD-SOLVE"]["status"] == "error"
    assert by_id["BAD-SOLVE"]["error_type"] == "SolverConvergenceError"
    assert sum(1 for d in expected_dicts if d["status"] == "ok") == 60

    def worker(_: int) -> str:
        res = price_batch(mixed, curve=curve)
        return sha256_canonical([r.to_quantized_dict() for r in res])

    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(worker, range(8)))

    assert all(d == expected_sha for d in digests)
