"""End-to-end CLI tests for `python -m bond_engine price` and sample data."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from bond_engine.cli import main
from bond_engine.io import resolve_writable_out_dir, sha256_canonical


@pytest.mark.smoke
def test_cli_price_sample_data_and_determinism(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bonds_file = repo_root / "src" / "bond_engine" / "data" / "sample_bonds.json"
    curve_file = repo_root / "src" / "bond_engine" / "data" / "sample_curve.json"

    out1 = tmp_path / "out1.json"
    out2 = tmp_path / "out2.json"

    assert main(["price", "--bonds", str(bonds_file), "--curve", str(curve_file), "--out", str(out1)]) == 0
    assert main(["price", "--bonds", str(bonds_file), "--curve", str(curve_file), "--out", str(out2)]) == 0

    text1 = out1.read_text(encoding="utf-8")
    text2 = out2.read_text(encoding="utf-8")
    assert text1 == text2

    payload = json.loads(text1)
    assert payload["total_count"] == 20
    assert payload["success_count"] == 20
    assert payload["error_count"] == 0
    assert sha256_canonical(payload) == sha256_canonical(json.loads(text2))


def test_cli_reports_per_bond_typed_errors_without_aborting(tmp_path: Path) -> None:
    bonds_file = tmp_path / "mixed.csv"
    bonds_file.write_text(
        "\n".join(
            [
                "bond_id,instrument_type,face_value,coupon_rate,frequency,day_count,bdc,issue_date,maturity_date,trade_date,quote_type,quote_value",
                "OK-1,FIXED,100,0.05,SEMI_ANNUAL,30/360_US,UNADJUSTED,2025-01-15,2027-01-15,2025-01-15,YIELD,0.05",
                "BAD-MAT,FIXED,100,0.05,SEMI_ANNUAL,30/360_US,UNADJUSTED,2025-01-15,2024-01-15,2025-01-15,YIELD,0.05",
                "BAD-LAG,FIXED,100,0.05,SEMI_ANNUAL,30/360_US,UNADJUSTED,2024-01-15,2025-01-16,2025-01-15,YIELD,0.05",
                "OK-2,ZERO_COUPON,100,0,ZERO,ACT/365F,FOLLOWING,2025-01-15,2028-01-15,2025-01-15,YIELD,0.04",
            ]
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "mixed_out.json"

    assert main(["price", "--bonds", str(bonds_file), "--out", str(out_file)]) == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["total_count"] == 4
    assert payload["success_count"] == 2
    assert payload["error_count"] == 2

    by_id = {r["bond_id"]: r for r in payload["results"]}
    assert by_id["OK-1"]["status"] == "ok"
    assert by_id["BAD-MAT"]["status"] == "error"
    assert by_id["BAD-MAT"]["error_type"] == "BondValidationError"
    assert by_id["BAD-LAG"]["status"] == "error"
    assert by_id["BAD-LAG"]["error_type"] == "SettlementAfterMaturityError"
    assert by_id["OK-2"]["status"] == "ok"


def test_cli_demo_skip_smoke_writes_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_PORTFOLIO_SIZE", "300")
    monkeypatch.setenv("DEMO_BENCH_N", "100")
    monkeypatch.setenv("DEMO_BENCH_TRIALS", "3")
    out_file = tmp_path / "demo_results.json"
    assert main(["demo", "--out", str(out_file), "--skip-smoke"]) == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["total_count"] == 20
    assert payload["success_count"] == 20
    assert payload["error_count"] == 0
    assert payload["batch_summary"]["portfolio_size"] == 300
    assert payload["batch_summary"]["success_count"] == 300
    assert payload["bench_summary"]["bench_n"] == 100
    assert (tmp_path / "bench.json").exists()
    snap = tmp_path / "dashboard.html"
    assert snap.exists()
    snap_text = snap.read_text(encoding="utf-8")
    assert "http://" not in snap_text
    assert "https://" not in snap_text
    assert float(payload["parity_check"]["max_clean_diff"]) <= 1e-10
    assert float(payload["elasticity"]["epsilon"]) > 1.0


@pytest.mark.smoke
def test_output_dir_fallback_on_unwritable_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import tempfile

    expected_fallback = Path(tempfile.gettempdir()) / "bond_engine_out"

    # Case 1: POSIX chmod 555 read-only directory (enforced on Linux/CI non-root)
    if os.name != "nt" and os.geteuid() != 0:
        ro_dir = tmp_path / "readonly"
        ro_dir.mkdir()
        ro_dir.chmod(0o555)
        try:
            resolved = resolve_writable_out_dir(ro_dir)
            assert resolved == expected_fallback
            captured = capsys.readouterr().out
            assert "WARNING:" in captured
            assert str(expected_fallback) in captured

            nested_under_ro = ro_dir / "child"
            resolved2 = resolve_writable_out_dir(nested_under_ro)
            assert resolved2 == expected_fallback
        finally:
            ro_dir.chmod(0o755)

    # Case 2: Cross-platform unwritable path (directory path blocked by an existing file)
    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a dir", encoding="utf-8")
    unwritable = blocker / "out"
    resolved3 = resolve_writable_out_dir(unwritable)
    assert resolved3 == expected_fallback
    captured3 = capsys.readouterr().out
    assert "WARNING:" in captured3
    assert str(expected_fallback) in captured3
