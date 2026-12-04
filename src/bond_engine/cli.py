"""CLI entrypoint for the bond pricing engine."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from bond_engine.analytics.metrics import price_and_analyze
from bond_engine.bench.runner import run_benchmark
from bond_engine.curves.discount_curve import DiscountCurve, load_curve
from bond_engine.dashboard.server import build_dashboard_snapshot_html, run_dashboard_server
from bond_engine.elasticity.demand import (
    fit_demand_elasticity,
    generate_synthetic_rfq_data,
    optimal_dealer_price,
)
from bond_engine.errors import BondEngineError
from bond_engine.io.generator import generate_synthetic_portfolio
from bond_engine.io.loader import load_raw_bond_records, parse_bond_request
from bond_engine.io.serializer import canonical_dumps, resolve_writable_out_dir, sha256_canonical
from bond_engine.pricing.batch import price_batch


def price_records_payload(
    raw_records: Sequence[dict[str, object]],
    *,
    curve: DiscountCurve | None = None,
) -> dict[str, object]:
    """Price raw bond records via the reference path and return canonical payload dict."""
    outputs: list[dict[str, object]] = []
    ok_count = 0
    err_count = 0

    for idx, raw in enumerate(raw_records):
        bond_id = str(raw.get("bond_id", f"ROW-{idx}"))
        try:
            req = parse_bond_request(dict(raw))
            res = price_and_analyze(
                req.bond,
                quote_type=req.quote_type,
                quote_value=req.quote_value,
                trade_date=req.trade_date,
                settlement_date=req.settlement_date,
                curve=curve,
            )
            row_out = res.to_quantized_dict()
            row_out["status"] = "ok"
            outputs.append(row_out)
            ok_count += 1
        except BondEngineError as exc:
            outputs.append(
                {
                    "bond_id": bond_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "status": "error",
                }
            )
            err_count += 1

    return {
        "error_count": err_count,
        "results": outputs,
        "success_count": ok_count,
        "total_count": len(raw_records),
    }


def run_price_command(
    bonds_path: Path,
    curve_path: Path | None,
    out_path: Path,
) -> tuple[int, int]:
    """
    Price all bonds in `bonds_path` and write canonical JSON to `out_path`.
    Typed errors are caught per bond and recorded in the output without aborting.
    Returns `(success_count, error_count)`.
    """
    raw_records = load_raw_bond_records(bonds_path)
    curve: DiscountCurve | None = load_curve(curve_path) if curve_path is not None else None
    payload = price_records_payload(raw_records, curve=curve)
    actual_dir = resolve_writable_out_dir(out_path.parent)
    actual_out = actual_dir / out_path.name
    actual_out.write_text(canonical_dumps(payload, pretty=True), encoding="utf-8", newline="\n")
    return int(payload["success_count"]), int(payload["error_count"])


def run_demo_command(out_path: Path, *, run_smoke: bool = True) -> int:
    """
    Execute end-to-end demo:
    1. Reference-price the bundled 20-bond sample portfolio against the sample curve.
    2. Batch-price a seeded 5,000-bond portfolio via NumPy fast path.
    3. Verify fast-path vs Decimal reference parity <= 1e-10 on a deterministic 200-bond slice.
    4. Fit RFQ price elasticity and compute optimal dealer markup around engine fair value.
    5. Optionally run `pytest -m smoke` and write canonical JSON to `out_path`.
    """
    t0 = time.perf_counter()
    data_dir = Path(__file__).resolve().parent / "data"
    bonds_path = data_dir / "sample_bonds.json"
    curve_path = data_dir / "sample_curve.json"

    curve = load_curve(curve_path)
    sample_raw = load_raw_bond_records(bonds_path)

    sample_results: list[dict[str, object]] = []
    sample_fair_values: list[float] = []
    sample_ok = 0
    sample_err = 0

    for idx, raw in enumerate(sample_raw):
        bond_id = str(raw.get("bond_id", f"ROW-{idx}"))
        try:
            req = parse_bond_request(raw)
            res = price_and_analyze(
                req.bond,
                quote_type=req.quote_type,
                quote_value=req.quote_value,
                trade_date=req.trade_date,
                settlement_date=req.settlement_date,
                curve=curve,
            )
            row_out = res.to_quantized_dict()
            row_out["status"] = "ok"
            sample_results.append(row_out)
            sample_fair_values.append(float(res.clean_price))
            sample_ok += 1
        except BondEngineError as exc:
            sample_results.append(
                {
                    "bond_id": bond_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "status": "error",
                }
            )
            sample_err += 1

    print(f"[demo] Sample portfolio (reference): {sample_ok} ok, {sample_err} errors")

    # 5,000-bond seeded batch run (configurable via DEMO_PORTFOLIO_SIZE)
    batch_size = int(os.environ.get("DEMO_PORTFOLIO_SIZE", "5000"))
    synth_records = generate_synthetic_portfolio(batch_size, seed=42, as_of_date=curve.as_of_date)
    t_batch0 = time.perf_counter()
    batch_results = price_batch(synth_records, curve=curve)
    batch_elapsed = time.perf_counter() - t_batch0

    batch_ok = sum(1 for r in batch_results if r.status == "ok")
    batch_err = len(batch_results) - batch_ok
    batch_quantized = [r.to_quantized_dict() for r in batch_results]
    batch_sha256 = sha256_canonical(batch_quantized)
    throughput = len(batch_results) / batch_elapsed if batch_elapsed > 0 else 0.0
    print(
        f"[demo] Batch fast path: {batch_ok}/{len(batch_results)} ok in {batch_elapsed:.3f}s "
        f"({throughput:,.0f} bonds/s)"
    )

    # 200-bond deterministic parity check against Decimal reference path
    parity_slice_n = min(200, len(synth_records))
    max_clean_diff = 0.0
    max_dirty_diff = 0.0
    max_ytm_diff = 0.0
    for idx in range(parity_slice_n):
        req = parse_bond_request(synth_records[idx])
        ref = price_and_analyze(
            req.bond,
            quote_type=req.quote_type,
            quote_value=req.quote_value,
            trade_date=req.trade_date,
            settlement_date=req.settlement_date,
            curve=curve,
        )
        fast = batch_results[idx]
        assert fast.status == "ok" and fast.clean_price is not None and fast.dirty_price is not None and fast.ytm is not None
        max_clean_diff = max(max_clean_diff, abs(fast.clean_price - float(ref.clean_price)))
        max_dirty_diff = max(max_dirty_diff, abs(fast.dirty_price - float(ref.dirty_price)))
        max_ytm_diff = max(max_ytm_diff, abs(fast.ytm - float(ref.ytm)))

    if max(max_clean_diff, max_dirty_diff, max_ytm_diff) > 1e-10:
        print(
            f"[demo] Parity check FAILED: clean={max_clean_diff:.3e}, "
            f"dirty={max_dirty_diff:.3e}, ytm={max_ytm_diff:.3e}"
        )
        return 1
    print(
        f"[demo] Parity check PASSED ({parity_slice_n} bonds): "
        f"max |fast-ref| clean={max_clean_diff:.2e}, dirty={max_dirty_diff:.2e}, ytm={max_ytm_diff:.2e}"
    )

    # Elasticity fit and optimal dealer markup around engine fair value
    rfq_obs = generate_synthetic_rfq_data(sample_fair_values, true_epsilon=15.0, true_q0=100.0, seed=42, n_obs=120)
    fit = fit_demand_elasticity(rfq_obs)
    anchor_fv = sample_fair_values[0]
    opt = optimal_dealer_price(fit, anchor_fv)
    print(
        f"[demo] Elasticity fit: eps={fit.epsilon:.4f} (SE={fit.std_error:.4f}, R2={fit.r_squared:.4f}) | "
        f"fair={anchor_fv:.4f}, P*= {opt.optimal_price:.4f} (+{opt.optimal_markup:.4f})"
    )

    # Small stage-separated benchmark (BENCH_N=2000, trials=5 by default to stay <60s)
    actual_out_dir = resolve_writable_out_dir(out_path.parent)
    actual_results_path = actual_out_dir / out_path.name
    demo_bench_n = int(os.environ.get("DEMO_BENCH_N", "2000"))
    demo_bench_trials = int(os.environ.get("DEMO_BENCH_TRIALS", "5"))
    bench_out = actual_out_dir / "bench.json"
    bench_report = run_benchmark(
        bench_n=demo_bench_n,
        trials=demo_bench_trials,
        workers=1,
        out_path=bench_out,
    )
    bst = bench_report["stage_timings"]
    print(
        f"[demo] Bench (N={demo_bench_n}, trials={demo_bench_trials}): "
        f"e2e={bst['end_to_end_ms']}ms ({bst['end_to_end_throughput_bonds_per_sec']} bonds/s), "
        f"compile={bst['schedule_compile']['pct_of_e2e']}% -> {bench_out}"
    )

    demo_payload = {
        "batch_summary": {
            "batch_sha256": batch_sha256,
            "elapsed_seconds": Decimal(f"{batch_elapsed:.6f}"),
            "error_count": batch_err,
            "portfolio_size": len(batch_results),
            "success_count": batch_ok,
        },
        "bench_summary": {
            "bench_n": demo_bench_n,
            "end_to_end_ms": bst["end_to_end_ms"],
            "end_to_end_throughput_bonds_per_sec": bst["end_to_end_throughput_bonds_per_sec"],
            "schedule_compile_pct": bst["schedule_compile"]["pct_of_e2e"],
            "speedup_vs_reference": bench_report["speedup_vs_reference"],
        },
        "elasticity": {
            "anchor_fair_value": Decimal(f"{opt.fair_value:.10f}"),
            "epsilon": Decimal(f"{fit.epsilon:.10f}"),
            "expected_profit": Decimal(f"{opt.expected_profit:.10f}"),
            "expected_quantity": Decimal(f"{opt.expected_quantity:.10f}"),
            "n_distinct_prices": fit.n_distinct_prices,
            "n_obs": fit.n_obs,
            "optimal_markup": Decimal(f"{opt.optimal_markup:.10f}"),
            "optimal_price": Decimal(f"{opt.optimal_price:.10f}"),
            "q0": Decimal(f"{fit.q0:.10f}"),
            "r_squared": Decimal(f"{fit.r_squared:.10f}"),
            "std_error": Decimal(f"{fit.std_error:.10f}"),
        },
        "error_count": sample_err,
        "parity_check": {
            "max_clean_diff": Decimal(f"{max_clean_diff:.12e}"),
            "max_dirty_diff": Decimal(f"{max_dirty_diff:.12e}"),
            "max_ytm_diff": Decimal(f"{max_ytm_diff:.12e}"),
            "sample_count": parity_slice_n,
            "tolerance": "1e-10",
        },
        "results": sample_results,
        "smoke_tests": {
            "executed": run_smoke,
            "passed": True,
            "summary": "skipped" if not run_smoke else "pending",
        },
        "success_count": sample_ok,
        "total_count": len(sample_raw),
    }

    if run_smoke:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "smoke", "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(proc.stderr.rstrip())
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        summary_line = lines[-1] if lines else f"exit={proc.returncode}"
        demo_payload["smoke_tests"] = {
            "executed": True,
            "passed": proc.returncode == 0,
            "summary": summary_line,
        }
        if proc.returncode != 0:
            actual_results_path.write_text(canonical_dumps(demo_payload, pretty=True), encoding="utf-8", newline="\n")
            print(f"[demo] Smoke tests FAILED (exit code {proc.returncode}); partial results -> {actual_results_path}")
            return proc.returncode
        print("[demo] Smoke tests PASSED")

    actual_results_path.write_text(canonical_dumps(demo_payload, pretty=True), encoding="utf-8", newline="\n")

    snapshot_path = actual_out_dir / "dashboard.html"
    snapshot_path.write_text(build_dashboard_snapshot_html(actual_out_dir), encoding="utf-8", newline="\n")

    elapsed = time.perf_counter() - t0
    print(f"[demo] Outputs written: results={actual_results_path}, bench={bench_out}, dashboard={snapshot_path}")
    print(f"[demo] Completed in {elapsed:.2f}s")
    return 0


def run_bench_command(
    *,
    bench_n: int | None,
    trials: int | None,
    workers: int,
    out_path: Path,
) -> int:
    """Run stage-separated benchmark and print summary."""
    report = run_benchmark(
        bench_n=bench_n,
        trials=trials,
        workers=workers,
        out_path=out_path,
    )
    written_path = report.pop("_written_path", str(out_path))
    env = report["environment"]
    st = report["stage_timings"]
    sc_ref = report["scalar_latency"]["reference_scalar"]
    sc_b1 = report["scalar_latency"]["batch_size_1"]
    sp = report["speedup_vs_reference"]
    print(
        f"[bench] Env: Python {env['python_version']}, NumPy {env['numpy_version']}, "
        f"OS={env['os']}, CPUs={env['cpu_count']} ({env['cpu_model']})"
    )
    print(
        f"[bench] N={env['bench_n']} workers={env['workers']} | "
        f"parse={st['parse_validate']['ms']}ms ({st['parse_validate']['pct_of_e2e']}%), "
        f"compile={st['schedule_compile']['ms']}ms ({st['schedule_compile']['pct_of_e2e']}%), "
        f"price_kernel={st['price_from_yield_kernel']['ms']}ms ({st['price_from_yield_kernel']['pct_of_e2e']}%), "
        f"solve_kernel={st['ytm_solve_kernel']['ms']}ms ({st['ytm_solve_kernel']['pct_of_e2e']}%), "
        f"e2e={st['end_to_end_ms']}ms ({st['end_to_end_throughput_bonds_per_sec']} bonds/s)"
    )
    print(
        f"[bench] Scalar latency (ms): ref p50={sc_ref['p50_ms']} p95={sc_ref['p95_ms']} p99={sc_ref['p99_ms']} IQR={sc_ref['iqr_ms']} | "
        f"batch(1) p50={sc_b1['p50_ms']} p95={sc_b1['p95_ms']} p99={sc_b1['p99_ms']}"
    )
    for row in report["batch_scaling"]:
        print(
            f"[bench] Scale N={row['batch_size']}: call_p50={row['p50_ms']}ms "
            f"({row['throughput_bonds_per_sec']} bonds/s, amortized={row['amortized_per_bond_us']} us/bond)"
        )
    print(
        f"[bench] 1k Speedup vs Ref: e2e={sp['speedup_end_to_end']}x, "
        f"price+solve={sp['speedup_price_solve_stage']}x | max |fast-ref| clean={sp['max_clean_diff']}"
    )
    print(f"[bench] Wrote {written_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bond_engine", description="High-precision deterministic bond pricing engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_parser = subparsers.add_parser("price", help="Price bonds from JSON/CSV and write JSON output")
    price_parser.add_argument("--bonds", required=True, type=Path, help="Input bonds JSON or CSV file")
    price_parser.add_argument("--curve", required=False, type=Path, default=None, help="Optional discount curve JSON/CSV")
    price_parser.add_argument("--out", required=True, type=Path, help="Output JSON file")

    demo_parser = subparsers.add_parser("demo", help="Price sample + 5k batch, check parity, run elasticity & smoke tests")
    demo_parser.add_argument("--out", required=False, type=Path, default=Path("out/results.json"), help="Output JSON file")
    demo_parser.add_argument("--skip-smoke", action="store_true", help="Skip smoke test run")

    bench_parser = subparsers.add_parser("bench", help="Run stage-separated synthetic portfolio benchmark")
    bench_parser.add_argument("--n", required=False, type=int, default=None, help="Portfolio size (default env BENCH_N or 100000)")
    bench_parser.add_argument("--trials", required=False, type=int, default=None, help="Trials per latency measurement (default 30)")
    bench_parser.add_argument("--workers", required=False, type=int, default=1, help="Worker process count (default 1)")
    bench_parser.add_argument("--out", required=False, type=Path, default=Path("out/bench.json"), help="Output JSON file")

    dash_parser = subparsers.add_parser("dashboard", help="Serve interactive stdlib HTTP dashboard")
    dash_parser.add_argument("--host", required=False, type=str, default="0.0.0.0", help="Bind host")
    dash_parser.add_argument("--port", required=False, type=int, default=8000, help="Listen port")
    dash_parser.add_argument("--out-dir", required=False, type=Path, default=Path("out"), help="Output artifacts directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "price":
        ok_count, err_count = run_price_command(args.bonds, args.curve, args.out)
        print(f"Priced {ok_count} bonds ({err_count} errors) -> {args.out}")
        return 0
    if args.command == "demo":
        return run_demo_command(args.out, run_smoke=not args.skip_smoke)
    if args.command == "bench":
        return run_bench_command(
            bench_n=args.n,
            trials=args.trials,
            workers=args.workers,
            out_path=args.out,
        )
    if args.command == "dashboard":
        run_dashboard_server(host=args.host, port=args.port, out_dir=args.out_dir)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
