"""API endpoint tests, byte-identical CLI parity, body-limit checks, and offline snapshot tests."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from bond_engine.cli import main as cli_main
from bond_engine.dashboard.server import (
    MAX_BODY_BYTES,
    build_dashboard_snapshot_html,
    create_dashboard_server,
)


def _http_request(url: str, *, method: str = "GET", body: bytes | None = None, content_type: str = "application/json") -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


@pytest.mark.smoke
def test_dashboard_api_endpoints_and_cli_byte_parity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sample_bonds = json.loads((repo_root / "src" / "bond_engine" / "data" / "sample_bonds.json").read_text(encoding="utf-8"))["bonds"]
    one_bond = sample_bonds[0]

    # Pre-generate CLI price output for exact byte comparison
    one_bond_in = tmp_path / "one_bond.json"
    one_bond_in.write_text(json.dumps([one_bond]), encoding="utf-8")
    cli_out = tmp_path / "cli_price.json"
    curve_file = repo_root / "src" / "bond_engine" / "data" / "sample_curve.json"
    assert cli_main(["price", "--bonds", str(one_bond_in), "--curve", str(curve_file), "--out", str(cli_out)]) == 0
    expected_cli_bytes = cli_out.read_bytes()

    # Seed out_dir with results.json and bench.json for /api/invariants and /api/bench
    (tmp_path / "results.json").write_text('{"total_count":20,"success_count":20,"error_count":0,"results":[]}', encoding="utf-8")
    (tmp_path / "bench.json").write_text('{"environment":{"bench_n":100}}', encoding="utf-8")

    server = create_dashboard_server(host="127.0.0.1", port=0, out_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /
        code, html = _http_request(f"{base}/")
        assert code == 200
        assert b"High-Precision Bond Pricing Engine" in html

        # 2. POST /api/price == CLI output byte-for-byte
        code, api_price_bytes = _http_request(
            f"{base}/api/price",
            method="POST",
            body=json.dumps(one_bond).encode("utf-8"),
        )
        assert code == 200
        assert api_price_bytes == expected_cli_bytes

        # 3. GET /api/curve & GET /api/yield-curve-chart
        code, curve_bytes = _http_request(f"{base}/api/curve")
        assert code == 200
        assert len(json.loads(curve_bytes)["nodes"]) >= 5

        code, chart_bytes = _http_request(f"{base}/api/yield-curve-chart?bond={one_bond['bond_id']}")
        assert code == 200
        chart_json = json.loads(chart_bytes)
        assert len(chart_json["points"]) == 21
        assert len(chart_json["cash_flows"]) >= 1

        # 4. POST /api/portfolio with mixed valid + invalid bond
        bad_bond = dict(one_bond, bond_id="BAD-MAT", maturity_date="2020-01-01")
        code, port_bytes = _http_request(
            f"{base}/api/portfolio",
            method="POST",
            body=json.dumps({"bonds": [one_bond, bad_bond]}).encode("utf-8"),
        )
        assert code == 200
        port_json = json.loads(port_bytes)
        assert port_json["summary"]["success_count"] == 1
        assert port_json["summary"]["error_count"] == 1
        assert port_json["errors"][0]["error_type"] == "BondValidationError"

        # 5. POST /api/elasticity
        code, el_bytes = _http_request(
            f"{base}/api/elasticity",
            method="POST",
            body=json.dumps({"use_sample": True, "true_epsilon": 14.0}).encode("utf-8"),
        )
        assert code == 200
        el_json = json.loads(el_bytes)
        assert abs(el_json["fit"]["epsilon"] - 14.0) < 0.5

        # 6. GET /api/bench & /api/invariants
        assert _http_request(f"{base}/api/bench")[0] == 200
        assert _http_request(f"{base}/api/invariants")[0] == 200

        # 7. Malformed JSON rejected cleanly without traceback
        code, err_bytes = _http_request(f"{base}/api/price", method="POST", body=b"{not-valid-json")
        assert code == 400
        err_json = json.loads(err_bytes)
        assert err_json["error_type"] == "BondValidationError"
        assert "Traceback" not in err_bytes.decode("utf-8")

        # 8. Oversized body (> 5 MB) rejected with 413
        oversized = b'{"x":"' + (b"a" * (MAX_BODY_BYTES + 10)) + b'"}'
        code, big_bytes = _http_request(f"{base}/api/price", method="POST", body=oversized)
        assert code == 413
        assert json.loads(big_bytes)["error_type"] == "PayloadTooLargeError"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dashboard_snapshot_has_no_external_urls(tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text('{"total_count":20,"success_count":20,"error_count":0,"results":[],"batch_summary":{"success_count":20,"portfolio_size":20},"smoke_tests":{"passed":true}}', encoding="utf-8")
    html = build_dashboard_snapshot_html(tmp_path)
    assert '<script id="embedded-snapshot" type="application/json">' in html
    assert "http://" not in html
    assert "https://" not in html
