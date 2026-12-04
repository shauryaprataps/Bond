"""
Stdlib HTTP JSON API server and static HTML snapshot generator for the bond pricing dashboard.

All pricing, schedule, curve, elasticity, and benchmark operations invoke the exact same
engine functions used by the CLI. Request payloads are strictly validated and bounded to
5 MB, and errors return typed `{error_type, message}` JSON without stack traces.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from bond_engine.analytics.metrics import price_and_analyze
from bond_engine.conventions.enums import QuoteType
from bond_engine.curves.discount_curve import DiscountCurve, load_curve
from bond_engine.elasticity.demand import (
    DemandObservation,
    fit_demand_elasticity,
    generate_synthetic_rfq_data,
    optimal_dealer_price,
)
from bond_engine.errors import (
    BondEngineError,
    BondValidationError,
    CurveError,
    ElasticityError,
    SolverConvergenceError,
)
from bond_engine.io.loader import load_raw_bond_records, parse_bond_request
from bond_engine.io.serializer import canonical_dumps, sha256_canonical
from bond_engine.precision import quantize_price, quantize_rate
from bond_engine.pricing.batch import price_batch
from bond_engine.pricing.reference import effective_compounding_frequency, price_from_yield

MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MB hard cap

_PACKAGE_DIR = Path(__file__).resolve().parent
_STATIC_INDEX = _PACKAGE_DIR / "static" / "index.html"
_DATA_DIR = _PACKAGE_DIR.parent / "data"


class PayloadTooLargeError(BondEngineError):
    """Raised when an HTTP request body exceeds MAX_BODY_BYTES."""


class NotFoundError(BondEngineError):
    """Raised when a requested resource or output artifact does not exist."""


def _default_curve() -> DiscountCurve:
    return load_curve(_DATA_DIR / "sample_curve.json")


def _default_sample_bonds() -> list[dict[str, Any]]:
    return load_raw_bond_records(_DATA_DIR / "sample_bonds.json")


def _curve_payload(curve: DiscountCurve) -> dict[str, Any]:
    nodes_out: list[dict[str, Any]] = []
    for node_date, df_val in curve.nodes:
        if node_date == curve.as_of_date:
            zr = Decimal("0")
        else:
            zr = quantize_rate(curve.zero_rate(node_date))
        nodes_out.append(
            {
                "date": node_date.isoformat(),
                "df": str(quantize_price(df_val)),
                "zero_rate": str(zr),
            }
        )
    return {
        "as_of_date": curve.as_of_date.isoformat(),
        "nodes": nodes_out,
    }


def _build_price_yield_chart_data(
    raw_bond: dict[str, Any],
    curve: DiscountCurve,
) -> dict[str, Any]:
    req = parse_bond_request(raw_bond)
    res = price_and_analyze(
        req.bond,
        quote_type=req.quote_type,
        quote_value=req.quote_value,
        trade_date=req.trade_date,
        settlement_date=req.settlement_date,
        curve=curve,
    )
    comp_f = effective_compounding_frequency(req.bond)
    y0 = res.ytm
    p0 = res.dirty_price
    mod_dur = res.modified_duration
    min_y = -Decimal(comp_f) + Decimal("0.01")

    step = Decimal("0.004")
    points: list[dict[str, Any]] = []
    for k in range(-10, 11):
        yk = max(min_y, y0 + Decimal(k) * step)
        dirty_k, clean_k, _ = price_from_yield(
            req.bond,
            res.settlement_date,
            yk,
            schedule=res.cash_flows,
            compounding_freq=comp_f,
        )
        # Duration-based linear tangent approximation around (y0, p0)
        lin_dirty = p0 - mod_dur * p0 * (yk - y0)
        points.append(
            {
                "clean_price": float(clean_k),
                "dirty_price": float(dirty_k),
                "duration_approx_dirty": float(lin_dirty),
                "yield_pct": float(yk * Decimal("100")),
            }
        )

    cash_flows_out = [
        {
            "accrual_end": cf.accrual_end.isoformat(),
            "accrual_start": cf.accrual_start.isoformat(),
            "coupon_amount": str(quantize_price(cf.coupon_amount)),
            "coupon_rate": str(quantize_rate(cf.coupon_rate)),
            "ex_coupon_date": cf.ex_coupon_date.isoformat() if cf.ex_coupon_date else None,
            "outstanding_principal": str(quantize_price(cf.outstanding_principal)),
            "payment_date": cf.payment_date.isoformat(),
            "period_index": cf.period_index,
            "principal_amount": str(quantize_price(cf.principal_amount)),
            "total_amount": str(quantize_price(cf.total_amount)),
        }
        for cf in res.cash_flows
    ]

    return {
        "anchor": {
            "convexity": float(res.convexity),
            "dirty_price": float(p0),
            "modified_duration": float(mod_dur),
            "ytm_pct": float(y0 * Decimal("100")),
        },
        "bond_id": req.bond.bond_id,
        "cash_flows": cash_flows_out,
        "metrics": res.to_quantized_dict(),
        "points": points,
    }


def _handle_price_request(body: dict[str, Any]) -> dict[str, Any]:
    from bond_engine.cli import price_records_payload

    curve = _default_curve()
    if "bond" in body and isinstance(body["bond"], dict):
        raw_bond = dict(body["bond"])
    else:
        raw_bond = dict(body)

    # Validate eagerly so invalid single-bond input returns typed 400/422 error
    req = parse_bond_request(raw_bond)
    _ = price_and_analyze(
        req.bond,
        quote_type=req.quote_type,
        quote_value=req.quote_value,
        trade_date=req.trade_date,
        settlement_date=req.settlement_date,
        curve=curve,
    )
    return price_records_payload([raw_bond], curve=curve)


def _handle_portfolio_request(body: dict[str, Any]) -> dict[str, Any]:
    curve = _default_curve()
    records: list[dict[str, Any]]
    if "csv" in body and isinstance(body["csv"], str):
        lines = [ln for ln in body["csv"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            raise BondValidationError("CSV portfolio payload is empty")
        records = [dict(r) for r in csv.DictReader(io.StringIO("\n".join(lines)))]
    elif "bonds" in body and isinstance(body["bonds"], list):
        records = [dict(r) if isinstance(r, dict) else {} for r in body["bonds"]]
    else:
        raise BondValidationError("Portfolio payload must contain 'bonds' list or 'csv' text")

    if not records:
        raise BondValidationError("Portfolio contains 0 bond records")

    batch_res = price_batch(records, curve=curve)
    quantized_all = [r.to_quantized_dict() for r in batch_res]
    ok_rows = [r for r in quantized_all if r.get("status") == "ok"]
    err_rows = [r for r in quantized_all if r.get("status") == "error"]

    return {
        "errors": err_rows,
        "results": ok_rows,
        "summary": {
            "batch_sha256": sha256_canonical(quantized_all),
            "error_count": len(err_rows),
            "success_count": len(ok_rows),
            "total_count": len(batch_res),
        },
    }


def _handle_elasticity_request(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("use_sample", False):
        true_eps = float(body.get("true_epsilon", 15.0))
        seed = int(body.get("seed", 42))
        sample_bonds = _default_sample_bonds()
        curve = _default_curve()
        fair_vals: list[float] = []
        for raw in sample_bonds[:5]:
            req = parse_bond_request(raw)
            res = price_and_analyze(
                req.bond,
                quote_type=req.quote_type,
                quote_value=req.quote_value,
                trade_date=req.trade_date,
                settlement_date=req.settlement_date,
                curve=curve,
            )
            fair_vals.append(float(res.clean_price))
        obs = generate_synthetic_rfq_data(fair_vals, true_epsilon=true_eps, seed=seed, n_obs=120)
        fair_value = float(body.get("fair_value", fair_vals[0]))
    else:
        raw_obs = body.get("observations")
        if not isinstance(raw_obs, list):
            raise ElasticityError("Elasticity request requires 'observations' list or 'use_sample': true")
        obs = [
            DemandObservation(
                price=float(item["price"]),
                fair_value=float(item["fair_value"]),
                quantity=float(item["quantity"]),
            )
            for item in raw_obs
        ]
        fair_value = float(body.get("fair_value", obs[0].fair_value if obs else 100.0))

    min_p = float(body["min_price"]) if body.get("min_price") is not None else None
    max_p = float(body["max_price"]) if body.get("max_price") is not None else None

    fit = fit_demand_elasticity(obs)
    opt = optimal_dealer_price(fit, fair_value, min_price=min_p, max_price=max_p)

    rels = [o.price / o.fair_value for o in obs]
    min_rel = min(rels) * 0.99
    max_rel = max(max(rels), opt.optimal_price / opt.fair_value) * 1.01
    curve_pts = []
    for i in range(25):
        r_val = min_rel + (max_rel - min_rel) * (i / 24.0)
        curve_pts.append(
            {
                "price": r_val * fair_value,
                "quantity": fit.q0 * (r_val ** (-fit.epsilon)),
                "rel_price": r_val,
            }
        )

    return {
        "curve_points": curve_pts,
        "fit": {
            "epsilon": fit.epsilon,
            "n_distinct_prices": fit.n_distinct_prices,
            "n_obs": fit.n_obs,
            "q0": fit.q0,
            "r_squared": fit.r_squared,
            "std_error": fit.std_error,
        },
        "observations": [
            {
                "fair_value": o.fair_value,
                "price": o.price,
                "quantity": o.quantity,
                "rel_price": o.price / o.fair_value,
            }
            for o in obs
        ],
        "optimal": {
            "bounded": opt.bounded,
            "epsilon": opt.epsilon,
            "expected_profit": opt.expected_profit,
            "expected_quantity": opt.expected_quantity,
            "fair_value": opt.fair_value,
            "optimal_markup": opt.optimal_markup,
            "optimal_price": opt.optimal_price,
        },
    }


def _read_out_json(out_dir: Path, filename: str) -> dict[str, Any]:
    target = out_dir / filename
    if not target.exists():
        raise NotFoundError(f"Output artifact not generated yet: {filename}. Run `demo` or `bench` first.")
    return dict(json.loads(target.read_text(encoding="utf-8")))


def _status_for_error(exc: Exception) -> int:
    if isinstance(exc, PayloadTooLargeError):
        return int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    if isinstance(exc, NotFoundError):
        return int(HTTPStatus.NOT_FOUND)
    if isinstance(exc, (SolverConvergenceError, CurveError, ElasticityError)):
        return int(HTTPStatus.UNPROCESSABLE_ENTITY)
    if isinstance(exc, BondEngineError):
        return int(HTTPStatus.BAD_REQUEST)
    return int(HTTPStatus.INTERNAL_SERVER_ERROR)


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    out_dir: Path = Path("out"),
) -> ThreadingHTTPServer:
    """Create a configured stdlib ThreadingHTTPServer for the bond pricing dashboard."""
    resolved_out = Path(out_dir)

    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes, *, close_conn: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if close_conn:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: Any, *, close_conn: bool = False) -> None:
            raw = canonical_dumps(payload, pretty=True).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw, close_conn=close_conn)

        def _send_error_json(self, status: int, error_type: str, message: str) -> None:
            self._send_json(
                status,
                {"error_type": error_type, "message": message},
                close_conn=(status == int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)),
            )

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise BondValidationError("Missing Content-Length header")
            try:
                content_len = int(raw_len)
            except ValueError as exc:
                raise BondValidationError("Invalid Content-Length header") from exc
            if content_len < 0:
                raise BondValidationError("Negative Content-Length header")
            if content_len > MAX_BODY_BYTES:
                # Drain modest over-limit payloads without buffering so HTTP/1.1 clients read 413 cleanly
                if content_len <= MAX_BODY_BYTES + 1024 * 1024:
                    remaining = content_len
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 65536))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                self.close_connection = True
                raise PayloadTooLargeError(
                    f"Request body ({content_len} bytes) exceeds limit of {MAX_BODY_BYTES} bytes"
                )
            data = self.rfile.read(content_len)
            if len(data) > MAX_BODY_BYTES:
                raise PayloadTooLargeError(f"Request body exceeds limit of {MAX_BODY_BYTES} bytes")
            try:
                parsed = json.loads(data.decode("utf-8"))
            except Exception as exc:
                raise BondValidationError(f"Malformed JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise BondValidationError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    html_bytes = _STATIC_INDEX.read_bytes()
                    self._send_bytes(int(HTTPStatus.OK), "text/html; charset=utf-8", html_bytes)
                    return
                if path == "/api/health":
                    self._send_json(int(HTTPStatus.OK), {"status": "ok"})
                    return
                if path == "/api/curve":
                    self._send_json(int(HTTPStatus.OK), _curve_payload(_default_curve()))
                    return
                if path == "/api/sample-bonds":
                    self._send_json(int(HTTPStatus.OK), {"bonds": _default_sample_bonds()})
                    return
                if path == "/api/yield-curve-chart":
                    qs = parse_qs(parsed.query)
                    sample_bonds = _default_sample_bonds()
                    bond_id = qs.get("bond", [None])[0]
                    if bond_id:
                        matches = [b for b in sample_bonds if b.get("bond_id") == bond_id]
                        if not matches:
                            raise NotFoundError(f"Unknown sample bond_id: {bond_id}")
                        target_bond = matches[0]
                    else:
                        target_bond = sample_bonds[0]
                    self._send_json(int(HTTPStatus.OK), _build_price_yield_chart_data(target_bond, _default_curve()))
                    return
                if path == "/api/bench":
                    self._send_json(int(HTTPStatus.OK), _read_out_json(resolved_out, "bench.json"))
                    return
                if path == "/api/invariants":
                    self._send_json(int(HTTPStatus.OK), _read_out_json(resolved_out, "results.json"))
                    return
                self._send_error_json(int(HTTPStatus.NOT_FOUND), "NotFoundError", f"Unknown endpoint: {path}")
            except BondEngineError as exc:
                self._send_error_json(_status_for_error(exc), type(exc).__name__, str(exc))
            except Exception:
                self._send_error_json(
                    int(HTTPStatus.INTERNAL_SERVER_ERROR),
                    "InternalServerError",
                    "Unexpected server error",
                )

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/price":
                    self._send_json(int(HTTPStatus.OK), _handle_price_request(body))
                    return
                if path == "/api/yield-curve-chart":
                    raw_bond = dict(body["bond"]) if isinstance(body.get("bond"), dict) else body
                    self._send_json(int(HTTPStatus.OK), _build_price_yield_chart_data(raw_bond, _default_curve()))
                    return
                if path == "/api/portfolio":
                    self._send_json(int(HTTPStatus.OK), _handle_portfolio_request(body))
                    return
                if path == "/api/elasticity":
                    self._send_json(int(HTTPStatus.OK), _handle_elasticity_request(body))
                    return
                self._send_error_json(int(HTTPStatus.NOT_FOUND), "NotFoundError", f"Unknown endpoint: {path}")
            except BondEngineError as exc:
                self._send_error_json(_status_for_error(exc), type(exc).__name__, str(exc))
            except Exception:
                self._send_error_json(
                    int(HTTPStatus.INTERNAL_SERVER_ERROR),
                    "InternalServerError",
                    "Unexpected server error",
                )

    return ThreadingHTTPServer((host, port), DashboardHandler)


def run_dashboard_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    out_dir: Path = Path("out"),
) -> None:
    """Start the blocking HTTP dashboard server."""
    server = create_dashboard_server(host=host, port=port, out_dir=out_dir)
    print(f"[dashboard] Listening on http://{host}:{port} (out_dir={out_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def build_dashboard_snapshot_html(out_dir: Path) -> str:
    """
    Build a self-contained static HTML dashboard (`out/dashboard.html`) with live
    demo results, benchmark data, curve, price-yield chart, and elasticity embedded.
    Contains zero external URLs.
    """
    template = _STATIC_INDEX.read_text(encoding="utf-8")
    sample_bonds = _default_sample_bonds()
    curve = _default_curve()
    chart_data = _build_price_yield_chart_data(sample_bonds[0], curve)
    elasticity_data = _handle_elasticity_request({"use_sample": True, "true_epsilon": 15.0, "seed": 42})

    invariants_data: dict[str, Any] = {}
    results_file = out_dir / "results.json"
    if results_file.exists():
        invariants_data = json.loads(results_file.read_text(encoding="utf-8"))

    bench_data: dict[str, Any] = {}
    bench_file = out_dir / "bench.json"
    if bench_file.exists():
        bench_data = json.loads(bench_file.read_text(encoding="utf-8"))

    snapshot = {
        "bench": bench_data,
        "chart": chart_data,
        "curve": _curve_payload(curve),
        "elasticity": elasticity_data,
        "invariants": invariants_data,
        "mode": "snapshot",
        "sample_bonds": sample_bonds,
    }
    encoded = canonical_dumps(snapshot, pretty=False).replace("</", "<\\/")
    marker = "<!-- EMBEDDED_SNAPSHOT_PLACEHOLDER -->"
    replacement = f'<script id="embedded-snapshot" type="application/json">{encoded}</script>'
    if marker not in template:
        raise BondValidationError("Snapshot placeholder missing in dashboard index.html")
    return template.replace(marker, replacement, 1)
