"""Tests for stage-separated benchmark schema, timing bounds, and multiprocess determinism."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bond_engine.bench import run_benchmark
from bond_engine.io import generate_sample_curve, generate_synthetic_portfolio, sha256_canonical
from bond_engine.pricing import price_batch


@pytest.mark.smoke
def test_benchmark_output_schema_and_stage_timing_bounds(tmp_path: Path) -> None:
    out_file = tmp_path / "bench.json"
    report = run_benchmark(bench_n=120, trials=5, workers=1, seed=42, out_path=out_file)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    for key in (
        "environment",
        "stage_timings",
        "scalar_latency",
        "batch_scaling",
        "speedup_vs_reference",
        "workers_comparison",
        "cache_sensitivity",
    ):
        assert key in loaded

    wc = loaded["workers_comparison"]
    assert wc["sha256_identical"] is True
    assert len(wc["runs"]) >= 1

    cs = loaded["cache_sensitivity"]
    assert float(cs["normal_bonds_per_sec"]) > 0.0
    assert float(cs["varied_dates_bonds_per_sec"]) > 0.0

    env = loaded["environment"]
    assert env["bench_n"] == 120
    assert env["trials"] == 5
    assert env["workers"] == 1
    assert "cpu_model" in env and "python_version" in env and "numpy_version" in env

    st = loaded["stage_timings"]
    e2e_ms = float(st["end_to_end_ms"])
    parse_ms = float(st["parse_validate"]["ms"])
    compile_ms = float(st["schedule_compile"]["ms"])
    price_ms = float(st["price_from_yield_kernel"]["ms"])
    solve_ms = float(st["ytm_solve_kernel"]["ms"])

    assert e2e_ms > 0.0
    # parse + compile + kernels represent individual stages (kernels run over all N,
    # whereas e2e solves ~25% of N), so sum of stage times must be bounded reasonably vs e2e.
    stage_sum = parse_ms + compile_ms + price_ms + solve_ms
    assert 0.5 * e2e_ms <= stage_sum <= 3.0 * e2e_ms

    sp = loaded["speedup_vs_reference"]
    assert float(sp["max_clean_diff"]) <= 1e-10
    assert float(sp["max_dirty_diff"]) <= 1e-10
    assert float(sp["max_ytm_diff"]) <= 1e-10

    for row in loaded["batch_scaling"]:
        assert "amortized_per_bond_us" in row
        assert float(row["throughput_bonds_per_sec"]) > 0.0


def test_multiprocess_workers_byte_identical_to_single_worker() -> None:
    curve = generate_sample_curve(date(2025, 1, 15))
    records = generate_synthetic_portfolio(200, seed=17, as_of_date=date(2025, 1, 15))

    res_w1 = price_batch(records, curve=curve, workers=1)
    res_w4 = price_batch(records, curve=curve, workers=4)

    q_w1 = [r.to_quantized_dict() for r in res_w1]
    q_w4 = [r.to_quantized_dict() for r in res_w4]

    assert [r.index for r in res_w4] == list(range(len(records)))
    assert sha256_canonical(q_w1) == sha256_canonical(q_w4)
    assert q_w1 == q_w4
