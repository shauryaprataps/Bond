"""CLI entrypoint for the bond pricing engine."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from bond_engine.analytics.metrics import price_and_analyze
from bond_engine.curves.discount_curve import DiscountCurve, load_curve
from bond_engine.errors import BondEngineError
from bond_engine.io.loader import load_raw_bond_records, parse_bond_request
from bond_engine.io.serializer import canonical_dumps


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

    outputs: list[dict[str, object]] = []
    ok_count = 0
    err_count = 0

    for idx, raw in enumerate(raw_records):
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

    payload = {
        "error_count": err_count,
        "results": outputs,
        "success_count": ok_count,
        "total_count": len(raw_records),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(canonical_dumps(payload, pretty=True), encoding="utf-8")
    return ok_count, err_count


def run_demo_command(out_path: Path, *, run_smoke: bool = True) -> int:
    """
    Run bundled sample portfolio pricing, execute smoke tests, and write canonical JSON output.
    """
    t0 = time.perf_counter()
    data_dir = Path(__file__).resolve().parent / "data"
    bonds_path = data_dir / "sample_bonds.json"
    curve_path = data_dir / "sample_curve.json"

    ok_count, err_count = run_price_command(bonds_path, curve_path, out_path)
    print(f"[demo] Priced sample portfolio: {ok_count} ok, {err_count} errors -> {out_path}")

    smoke_rc = 0
    if run_smoke:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "smoke", "-q"],
            check=False,
        )
        smoke_rc = proc.returncode
        if smoke_rc != 0:
            print(f"[demo] Smoke tests FAILED (exit code {smoke_rc})")
            return smoke_rc
        print("[demo] Smoke tests PASSED")

    elapsed = time.perf_counter() - t0
    print(f"[demo] Completed in {elapsed:.2f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bond_engine", description="High-precision deterministic bond pricing engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_parser = subparsers.add_parser("price", help="Price bonds from JSON/CSV and write JSON output")
    price_parser.add_argument("--bonds", required=True, type=Path, help="Input bonds JSON or CSV file")
    price_parser.add_argument("--curve", required=False, type=Path, default=None, help="Optional discount curve JSON/CSV")
    price_parser.add_argument("--out", required=True, type=Path, help="Output JSON file")

    demo_parser = subparsers.add_parser("demo", help="Price bundled sample portfolio and run smoke tests")
    demo_parser.add_argument("--out", required=False, type=Path, default=Path("out/results.json"), help="Output JSON file")
    demo_parser.add_argument("--skip-smoke", action="store_true", help="Skip smoke test run")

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
