"""
Stage-separated latency, throughput, speedup, and parity benchmark harness.

Measures:
- Pipeline stage breakdown on `BENCH_N` seeded synthetic bonds:
  parse+validate, schedule compile, vectorized price-from-yield, vectorized YTM solve,
  and full end-to-end batch execution.
- Warm-up + repeated-trial scalar latency (p50, IQR, p95, p99 via `perf_counter_ns`) for
  both Decimal reference scalar path and batch fast path called with batch size 1.
- Batch-call latency and amortized per-bond cost at sizes 1, 100, 10,000, and `BENCH_N`.
- Reference-vs-fast speedup and max parity error on a deterministic 1,000-bond slice.
"""

from __future__ import annotations

import os
import platform
import time
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from bond_engine.analytics.metrics import price_and_analyze
from bond_engine.conventions.calendars import (
    _cached_adjust,
    gregorian_easter,
    target_holidays_for_year,
)
from bond_engine.conventions.daycount import _day_count_fraction_cached, add_months
from bond_engine.conventions.enums import DayCount, Frequency, InstrumentType, QuoteType
from bond_engine.curves.discount_curve import _curve_df_cached
from bond_engine.io.generator import generate_sample_curve, generate_synthetic_portfolio
from bond_engine.io.loader import ParsedBondRequest, parse_bond_request
from bond_engine.io.serializer import canonical_dumps, resolve_writable_out_dir, sha256_canonical
from bond_engine.precision import _fraction_to_decimal_ctx
from bond_engine.pricing.batch import (
    _eval_pv_and_deriv,
    _solve_ytm_vectorized,
    compile_batch,
    price_batch,
)


def _clear_memo_caches() -> None:
    gregorian_easter.cache_clear()
    target_holidays_for_year.cache_clear()
    _cached_adjust.cache_clear()
    add_months.cache_clear()
    _day_count_fraction_cached.cache_clear()
    _fraction_to_decimal_ctx.cache_clear()
    _curve_df_cached.cache_clear()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                return val.strip()
    return platform.processor() or platform.machine() or "unknown"


def _summary_stats_ns(samples_ns: list[int]) -> dict[str, Any]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1_000_000.0  # ms
    p25, p50, p75, p95, p99 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0, 99.0])
    return {
        "iqr_ms": Decimal(f"{float(p75 - p25):.6f}"),
        "n_samples": len(samples_ns),
        "p50_ms": Decimal(f"{float(p50):.6f}"),
        "p95_ms": Decimal(f"{float(p95):.6f}"),
        "p99_ms": Decimal(f"{float(p99):.6f}"),
    }


def _collect_environment(
    *,
    bench_n: int,
    trials: int,
    workers: int,
    seed: int,
    records: list[dict[str, Any]],
    max_cf: int,
) -> dict[str, Any]:
    inst_counts: dict[str, int] = {}
    quote_counts: dict[str, int] = {}
    for rec in records:
        inst = str(rec["instrument_type"])
        qt = str(rec["quote_type"])
        inst_counts[inst] = inst_counts.get(inst, 0) + 1
        quote_counts[qt] = quote_counts.get(qt, 0) + 1

    return {
        "bench_n": bench_n,
        "cpu_count": os.cpu_count() or 1,
        "cpu_model": _cpu_model(),
        "data_assumptions": {
            "instrument_mix": inst_counts,
            "max_cash_flows_per_bond": max_cf,
            "quote_mix": quote_counts,
            "tenor_years_choices": [2, 3, 5, 7, 10, 15, 20, 30],
        },
        "numpy_version": np.__version__,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "seed": seed,
        "thread_env": {
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "unset"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "unset"),
        },
        "trials": trials,
        "workers": workers,
    }


def _measure_scalar_latencies(
    parsed_sample: list[ParsedBondRequest],
    curve: Any,
    *,
    trials: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Warm-up both paths
    for req in parsed_sample[:5]:
        price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            trade_date=req.trade_date,
            settlement_date=req.settlement_date,
            curve=curve,
        )
        price_batch([req], curve=curve)

    ref_ns: list[int] = []
    batch1_ns: list[int] = []

    for req in parsed_sample:
        for _ in range(trials):
            t0 = time.perf_counter_ns()
            price_and_analyze(
                req.bond,
                quote_type=req.quote_type,
                quote_value=req.quote_value,
                trade_date=req.trade_date,
                settlement_date=req.settlement_date,
                curve=curve,
            )
            t1 = time.perf_counter_ns()
            ref_ns.append(t1 - t0)

            b0 = time.perf_counter_ns()
            price_batch([req], curve=curve)
            b1 = time.perf_counter_ns()
            batch1_ns.append(b1 - b0)

    return _summary_stats_ns(ref_ns), _summary_stats_ns(batch1_ns)


def _measure_batch_scaling(
    records: list[dict[str, Any]],
    curve: Any,
    *,
    bench_n: int,
    trials: int,
    workers: int,
) -> list[dict[str, Any]]:
    candidate_sizes = [1, 100, 10_000, bench_n]
    sizes: list[int] = []
    for sz in candidate_sizes:
        if sz <= bench_n and sz not in sizes:
            sizes.append(sz)

    scaling_rows: list[dict[str, Any]] = []
    for sz in sizes:
        sub = records[:sz]
        n_trials = trials if sz <= 100 else (min(trials, 5) if sz <= 10_000 else min(trials, 3))
        # Warm-up
        price_batch(sub, curve=curve, workers=workers)

        call_ns: list[int] = []
        for _ in range(n_trials):
            t0 = time.perf_counter_ns()
            price_batch(sub, curve=curve, workers=workers)
            t1 = time.perf_counter_ns()
            call_ns.append(t1 - t0)

        stats = _summary_stats_ns(call_ns)
        med_sec = float(stats["p50_ms"]) / 1000.0
        throughput = sz / med_sec if med_sec > 0 else 0.0
        amortized_us = (float(stats["p50_ms"]) * 1000.0) / sz
        scaling_rows.append(
            {
                "amortized_per_bond_us": Decimal(f"{amortized_us:.4f}"),
                "batch_size": sz,
                "iqr_ms": stats["iqr_ms"],
                "n_trials": n_trials,
                "p50_ms": stats["p50_ms"],
                "p95_ms": stats["p95_ms"],
                "p99_ms": stats["p99_ms"],
                "throughput_bonds_per_sec": Decimal(f"{throughput:.2f}"),
            }
        )
    return scaling_rows


def _measure_workers_comparison(
    records: list[dict[str, Any]],
    curve: Any,
    *,
    bench_n: int,
) -> dict[str, Any]:
    """Measure workers=1 vs 2 vs 4 (capped at available CPUs) and verify identical SHA-256."""
    cpu_avail = os.cpu_count() or 1
    worker_counts = [w for w in (1, 2, 4) if w <= cpu_avail]
    if not worker_counts:
        worker_counts = [1]

    rows: list[dict[str, Any]] = []
    baseline_ms: float | None = None
    digests: set[str] = set()

    for w in worker_counts:
        _clear_memo_caches()
        t0 = time.perf_counter_ns()
        res = price_batch(records, curve=curve, workers=w)
        t1 = time.perf_counter_ns()
        elapsed_ms = (t1 - t0) / 1_000_000.0
        elapsed_sec = elapsed_ms / 1000.0
        throughput = bench_n / elapsed_sec if elapsed_sec > 0 else 0.0
        digest = sha256_canonical([r.to_quantized_dict() for r in res])
        digests.add(digest)

        if baseline_ms is None:
            baseline_ms = elapsed_ms
        speedup = (baseline_ms / elapsed_ms) if elapsed_ms > 0 else 0.0
        rows.append(
            {
                "ms": Decimal(f"{elapsed_ms:.3f}"),
                "sha256": digest,
                "speedup_vs_1_worker": Decimal(f"{speedup:.3f}"),
                "throughput_bonds_per_sec": Decimal(f"{throughput:.2f}"),
                "workers": w,
            }
        )

    return {
        "bench_n": bench_n,
        "cpu_count": cpu_avail,
        "runs": rows,
        "sha256_identical": len(digests) == 1,
    }


def _generate_distinct_date_portfolio(
    n: int,
    *,
    as_of_date: date,
) -> list[dict[str, Any]]:
    """Build `n` valid bonds with strictly distinct issue/maturity dates to defeat date-cache reuse."""
    day_counts = [
        DayCount.US_30_360,
        DayCount.EURO_30E_360,
        DayCount.ACT_360,
        DayCount.ACT_365F,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_ACT_ICMA,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    records: list[dict[str, Any]] = []
    for i in range(n):
        issue_date = as_of_date - timedelta(days=30 + i)
        tenor_days = 730 + (i * 3) % 7300
        maturity_date = as_of_date + timedelta(days=tenor_days)
        is_zero = (i % 5 == 1)
        dc = DayCount.ACT_365F if is_zero else day_counts[i % len(day_counts)]
        freq = Frequency.ZERO if is_zero else freqs[i % len(freqs)]
        cpn = "0" if is_zero else f"{0.03 + (i % 50) * 0.001:.4f}"
        qt = QuoteType.CURVE_SPREAD.value if (i % 4 == 0) else QuoteType.YIELD.value
        qv = f"{0.005 + (i % 20) * 0.001:.5f}" if qt == QuoteType.CURVE_SPREAD.value else f"{0.04 + (i % 30) * 0.001:.5f}"
        records.append(
            {
                "bond_id": f"DIST-{i:06d}",
                "instrument_type": InstrumentType.ZERO_COUPON.value if is_zero else InstrumentType.FIXED.value,
                "face_value": "100",
                "coupon_rate": cpn,
                "frequency": freq.name,
                "day_count": dc.value,
                "bdc": "MODIFIED_FOLLOWING",
                "issue_date": issue_date.isoformat(),
                "maturity_date": maturity_date.isoformat(),
                "eom": False,
                "settlement_lag": 2,
                "ex_coupon_days": 0,
                "calendar": "TARGET" if (i % 2 == 0) else "WEEKEND_ONLY",
                "trade_date": as_of_date.isoformat(),
                "quote_type": qt,
                "quote_value": qv,
            }
        )
    return records


def _measure_cache_sensitivity(
    records: list[dict[str, Any]],
    curve: Any,
    *,
    as_of_date: date,
) -> dict[str, Any]:
    """Compare throughput on the standard synthetic slice vs an all-distinct-date portfolio."""
    sample_n = min(2000, len(records))
    normal_slice = records[:sample_n]
    varied_slice = _generate_distinct_date_portfolio(sample_n, as_of_date=as_of_date)

    _clear_memo_caches()
    tn0 = time.perf_counter_ns()
    _ = price_batch(normal_slice, curve=curve, workers=1)
    tn1 = time.perf_counter_ns()

    _clear_memo_caches()
    tv0 = time.perf_counter_ns()
    _ = price_batch(varied_slice, curve=curve, workers=1)
    tv1 = time.perf_counter_ns()

    normal_ms = (tn1 - tn0) / 1_000_000.0
    varied_ms = (tv1 - tv0) / 1_000_000.0
    normal_bps = sample_n / (normal_ms / 1000.0) if normal_ms > 0 else 0.0
    varied_bps = sample_n / (varied_ms / 1000.0) if varied_ms > 0 else 0.0
    ratio = (normal_bps / varied_bps) if varied_bps > 0 else 0.0

    return {
        "cache_speedup_ratio": Decimal(f"{ratio:.3f}"),
        "normal_bonds_per_sec": Decimal(f"{normal_bps:.2f}"),
        "normal_ms": Decimal(f"{normal_ms:.3f}"),
        "sample_count": sample_n,
        "varied_dates_bonds_per_sec": Decimal(f"{varied_bps:.2f}"),
        "varied_dates_ms": Decimal(f"{varied_ms:.3f}"),
    }


def run_benchmark(
    *,
    bench_n: int | None = None,
    trials: int | None = None,
    workers: int = 1,
    seed: int = 42,
    out_path: Path | None = Path("out/bench.json"),
) -> dict[str, Any]:
    """
    Execute the complete stage-separated benchmark and optionally write canonical `out_path`.
    """
    n = bench_n if bench_n is not None else int(os.environ.get("BENCH_N", "100000"))
    n_trials = trials if trials is not None else int(os.environ.get("BENCH_TRIALS", "30"))
    if n < 1:
        raise ValueError(f"BENCH_N must be >= 1, got {n}")
    if n_trials < 1:
        raise ValueError(f"trials must be >= 1, got {n_trials}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    as_of = date(2025, 1, 15)
    curve = generate_sample_curve(as_of_date=as_of)
    records = generate_synthetic_portfolio(n, seed=seed, as_of_date=as_of)

    # Warm-up imports/JIT paths on small slice, then clear memo caches for fair cold-start batch stage timings
    _ = price_batch(records[: min(32, n)], curve=curve, workers=workers)
    _clear_memo_caches()

    # 1. Stage-separated measurements on full N
    t0 = time.perf_counter_ns()
    parsed = [parse_bond_request(r) for r in records]
    t1 = time.perf_counter_ns()
    compiled = compile_batch(parsed, curve=curve)
    t2 = time.perf_counter_ns()

    # Kernel timings: pure price-from-yield across all M compiled rows
    y_vec = np.where(compiled.quote_kind == 0, compiled.quote_value, compiled.coupon_rate)
    t_pfy0 = time.perf_counter_ns()
    dirty_k, _, _, _ = _eval_pv_and_deriv(
        compiled.cf_amounts,
        compiled.cf_exponents,
        compiled.cf_mask,
        compiled.comp_freq,
        y_vec,
        with_second_deriv=True,
    )
    t_pfy1 = time.perf_counter_ns()

    # Kernel timings: pure vectorized YTM solve across all M compiled rows
    t_sol0 = time.perf_counter_ns()
    _solve_ytm_vectorized(
        compiled.cf_amounts,
        compiled.cf_exponents,
        compiled.cf_mask,
        compiled.comp_freq,
        compiled.coupon_rate,
        dirty_k,
    )
    t_sol1 = time.perf_counter_ns()

    # Full end-to-end batch call from fresh cache state (respecting --workers)
    _clear_memo_caches()
    t_e2e0 = time.perf_counter_ns()
    _ = price_batch(records, curve=curve, workers=workers)
    t_e2e1 = time.perf_counter_ns()

    parse_ms = (t1 - t0) / 1_000_000.0
    compile_ms = (t2 - t1) / 1_000_000.0
    price_yield_ms = (t_pfy1 - t_pfy0) / 1_000_000.0
    ytm_solve_ms = (t_sol1 - t_sol0) / 1_000_000.0
    e2e_ms = (t_e2e1 - t_e2e0) / 1_000_000.0
    e2e_sec = e2e_ms / 1000.0

    def _share(ms: float) -> Decimal:
        pct = (ms / e2e_ms * 100.0) if e2e_ms > 0 else 0.0
        return Decimal(f"{pct:.2f}")

    stage_timings = {
        "end_to_end_ms": Decimal(f"{e2e_ms:.3f}"),
        "end_to_end_throughput_bonds_per_sec": Decimal(f"{(n / e2e_sec) if e2e_sec > 0 else 0.0:.2f}"),
        "parse_validate": {"ms": Decimal(f"{parse_ms:.3f}"), "pct_of_e2e": _share(parse_ms)},
        "price_from_yield_kernel": {"ms": Decimal(f"{price_yield_ms:.3f}"), "pct_of_e2e": _share(price_yield_ms)},
        "schedule_compile": {"ms": Decimal(f"{compile_ms:.3f}"), "pct_of_e2e": _share(compile_ms)},
        "ytm_solve_kernel": {"ms": Decimal(f"{ytm_solve_ms:.3f}"), "pct_of_e2e": _share(ytm_solve_ms)},
    }

    # 2. Scalar latency (warm-up + repeated trials on deterministic stratified sample)
    sample_cap = 10 if n_trials <= 5 else 20
    scalar_sample = parsed[: min(sample_cap, n)]
    ref_scalar_stats, batch1_scalar_stats = _measure_scalar_latencies(
        scalar_sample, curve, trials=n_trials
    )

    # 3. Batch scaling at 1, 100, 10k, BENCH_N
    batch_scaling = _measure_batch_scaling(
        records, curve, bench_n=n, trials=n_trials, workers=workers
    )

    # 4. Speedup vs reference on deterministic 1,000-bond slice + max parity error
    slice_n = min(1000, n)
    slice_records = records[:slice_n]
    slice_parsed = parsed[:slice_n]

    # Reference end-to-end (parse + price_and_analyze)
    tr_e2e0 = time.perf_counter_ns()
    for raw in slice_records:
        req = parse_bond_request(raw)
        price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            trade_date=req.trade_date,
            settlement_date=req.settlement_date,
            curve=curve,
        )
    tr_e2e1 = time.perf_counter_ns()

    # Reference price/solve only (pre-parsed)
    tr_ps0 = time.perf_counter_ns()
    ref_slice = [
        price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            trade_date=req.trade_date,
            settlement_date=req.settlement_date,
            curve=curve,
        )
        for req in slice_parsed
    ]
    tr_ps1 = time.perf_counter_ns()

    # Fast end-to-end on same slice
    tf_e2e0 = time.perf_counter_ns()
    fast_slice = price_batch(slice_records, curve=curve, workers=workers)
    tf_e2e1 = time.perf_counter_ns()

    # Fast price+solve kernel only on pre-compiled slice
    comp_slice = compile_batch(slice_parsed, curve=curve)
    tf_ps0 = time.perf_counter_ns()
    y_sl = np.where(comp_slice.quote_kind == 0, comp_slice.quote_value, comp_slice.coupon_rate)
    d_sl, _, _, _ = _eval_pv_and_deriv(
        comp_slice.cf_amounts, comp_slice.cf_exponents, comp_slice.cf_mask, comp_slice.comp_freq, y_sl, with_second_deriv=True
    )
    s_mask = comp_slice.quote_kind != 0
    if np.any(s_mask):
        s_idx = np.flatnonzero(s_mask)
        tgt = np.where(
            comp_slice.quote_kind[s_idx] == 1,
            comp_slice.quote_value[s_idx] + comp_slice.accrued[s_idx],
            np.where(comp_slice.quote_kind[s_idx] == 2, comp_slice.quote_value[s_idx], comp_slice.curve_dirty_targets[s_idx]),
        )
        _solve_ytm_vectorized(
            comp_slice.cf_amounts[s_idx],
            comp_slice.cf_exponents[s_idx],
            comp_slice.cf_mask[s_idx],
            comp_slice.comp_freq[s_idx],
            comp_slice.coupon_rate[s_idx],
            tgt,
        )
    tf_ps1 = time.perf_counter_ns()

    max_clean_diff = 0.0
    max_dirty_diff = 0.0
    max_ytm_diff = 0.0
    for ref, fast in zip(ref_slice, fast_slice):
        assert fast.status == "ok" and fast.clean_price is not None and fast.dirty_price is not None and fast.ytm is not None
        max_clean_diff = max(max_clean_diff, abs(fast.clean_price - float(ref.clean_price)))
        max_dirty_diff = max(max_dirty_diff, abs(fast.dirty_price - float(ref.dirty_price)))
        max_ytm_diff = max(max_ytm_diff, abs(fast.ytm - float(ref.ytm)))

    ref_e2e_ms = (tr_e2e1 - tr_e2e0) / 1_000_000.0
    fast_e2e_ms = (tf_e2e1 - tf_e2e0) / 1_000_000.0
    ref_ps_ms = (tr_ps1 - tr_ps0) / 1_000_000.0
    fast_ps_ms = (tf_ps1 - tf_ps0) / 1_000_000.0

    speedup_section = {
        "fast_e2e_ms": Decimal(f"{fast_e2e_ms:.3f}"),
        "fast_price_solve_ms": Decimal(f"{fast_ps_ms:.4f}"),
        "max_clean_diff": Decimal(f"{max_clean_diff:.12e}"),
        "max_dirty_diff": Decimal(f"{max_dirty_diff:.12e}"),
        "max_ytm_diff": Decimal(f"{max_ytm_diff:.12e}"),
        "ref_e2e_ms": Decimal(f"{ref_e2e_ms:.3f}"),
        "ref_price_solve_ms": Decimal(f"{ref_ps_ms:.3f}"),
        "slice_count": slice_n,
        "speedup_end_to_end": Decimal(f"{(ref_e2e_ms / fast_e2e_ms) if fast_e2e_ms > 0 else 0.0:.2f}"),
        "speedup_price_solve_stage": Decimal(f"{(ref_ps_ms / fast_ps_ms) if fast_ps_ms > 0 else 0.0:.2f}"),
    }

    # 5. Workers comparison (1 vs 2 vs 4, capped at CPU count, SHA-256 parity check)
    workers_comparison = _measure_workers_comparison(records, curve, bench_n=n)

    # 6. Cache sensitivity (normal synthetic vs all-distinct issue/maturity dates)
    cache_sensitivity = _measure_cache_sensitivity(records, curve, as_of_date=as_of)

    report: dict[str, Any] = {
        "batch_scaling": batch_scaling,
        "cache_sensitivity": cache_sensitivity,
        "environment": _collect_environment(
            bench_n=n,
            trials=n_trials,
            workers=workers,
            seed=seed,
            records=records,
            max_cf=int(compiled.cf_amounts.shape[1]) if compiled.cf_amounts.ndim == 2 else 0,
        ),
        "scalar_latency": {
            "batch_size_1": batch1_scalar_stats,
            "reference_scalar": ref_scalar_stats,
        },
        "speedup_vs_reference": speedup_section,
        "stage_timings": stage_timings,
        "workers_comparison": workers_comparison,
    }

    if out_path is not None:
        actual_dir = resolve_writable_out_dir(out_path.parent)
        actual_out = actual_dir / out_path.name
        actual_out.write_text(canonical_dumps(report, pretty=True), encoding="utf-8", newline="\n")
        report["_written_path"] = str(actual_out)

    return report
