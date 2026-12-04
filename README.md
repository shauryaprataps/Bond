# High-Precision Bond Pricing Engine

Deterministic, reproducible bond pricing, cash-flow schedule generation, risk analytics, RFQ demand elasticity, and batch benchmarking engine (`yubi-challenge-1-bond-pricing-engine`). A 50-digit `Decimal`/`Fraction` reference path provides bit-exact truth across worker threads, while a padded `float64` NumPy batch path matches it within `1e-10`.

## Architecture & Execution Flow

```text
  CLI / HTTP API (JSON / CSV)
           │
           ▼
   io/ (parse, validate, canonical_dumps, resolve_writable_out_dir)
           │
     ┌─────┴──────────────────────────┐
     ▼                                ▼
  Reference Path (Scalar)        Fast Path (Batch)
  conventions/ ─▶ schedule/      pricing/batch.py (compile once to float64)
     │               │           left-to-right CF loop + masked Newton/bisect
     ▼               ▼                │
  curves/ ─▶ pricing/ ─▶ analytics/   │
     │               │                │
     └───────┬───────┴────────────────┘
             ▼
  Parity Check (|fast - ref| <= 1e-10) + elasticity/ + bench/ + dashboard/
```

**Execution flow (`demo` / `make run`)**:
1. Price the bundled 20-bond sample portfolio against `sample_curve.json` on the reference path.
2. Batch-price a seeded 5,000-bond portfolio on the NumPy fast path and verify `<= 1e-10` parity against reference on a 200-bond slice.
3. Fit the constant-elasticity RFQ demand model and compute dealer optimal markup `P*`.
4. Run a stage-separated benchmark (`BENCH_N=2000`, `5` trials, `workers` comparison + cache sensitivity).
5. Execute `pytest -m smoke` and write `out/results.json`, `out/bench.json`, and self-contained `out/dashboard.html`.

## Run Commands

### Makefile Targets (Linux / macOS / WSL)
```sh
make run        # Build Docker image and run end-to-end demo -> out/
make test       # Run full test suite inside the container
make bench      # Run BENCH_N=100000 benchmark -> out/bench.json (override BENCH_N=...)
make dashboard  # Serve interactive web UI on http://localhost:8000
make lock       # Regenerate hashed requirements.lock and requirements-dev.lock inside Linux
```

### Plain Docker Commands

With a host `out/` mount (writes `results.json`, `bench.json`, and `dashboard.html` to `./out`):

- **Linux / macOS**:
  ```sh
  mkdir -p out && chmod 777 out
  docker build -t bond-engine .
  docker run --rm -v "$(pwd)/out:/app/out" bond-engine
  ```
- **Windows PowerShell**:
  ```powershell
  New-Item -ItemType Directory -Force -Path out | Out-Null
  docker build -t bond-engine .
  docker run --rm -v "${PWD}/out:/app/out" bond-engine
  ```

Without any volume mount (outputs stay inside container `/app/out`; full summary is printed to stdout):

```sh
docker build -t bond-engine .
docker run --rm bond-engine
```

Full test suite inside the container:

```sh
docker run --rm bond-engine python -m pytest
```

### Demo Outputs & Fallback Behavior
`make run` completes in **~44–48 s** locally (cached layers) / **~75–85 s** cold build and writes `out/results.json`, `out/bench.json`, and `out/dashboard.html` (offline 7-tab SPA snapshot). If the requested output directory is missing or unwritable (e.g., bind-mount UID mismatch), `resolve_writable_out_dir` falls back cleanly to `/tmp/bond_engine_out` and prints a one-line `WARNING:` instead of failing.

## Financial & Numerical Conventions

- **Yield & Discount Exponent**: Street/ICMA compounding at coupon frequency `f` (default `1` annual for `ZERO_COUPON`). For regular periods, `w = 1 - elapsed_yf / full_yf` under the bond's own day-count convention (matching Excel `PRICE` / ICMA); for odd front stubs, `w = stub_periods * (1 - elapsed_yf / full_yf)` using ICMA notional reference periods (`step_k = f * ACT/ACT_ICMA` thereafter).
- **Day Counts**: Exact `Fraction` arithmetic for `30/360_US` (including Feb EOM rules), `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, and `ACT/ACT_ICMA` (with notional tiling for short and long stubs).
- **Curve & Z-Spread**: Log-linear `ln(DF)` interpolation between nodes (`DF(as_of) = 1`), flat instantaneous log-forward extrapolation beyond the final node, and continuous `Z-spread` (`DF(d) * exp(-s * t_ACT365F)`).
- **Amortizing & Step-Up**: `amortization_schedule` specifies positive principal redemption amounts aligning with coupon end dates and summing strictly to `face_value`; `step_schedule` updates coupon rates on effective dates.
- **Settlement & Ex-Coupon**: `settlement_date = trade_date + settlement_lag` business days on the bond's calendar (`WEEKEND_ONLY`, `TARGET`, or custom JSON/CSV). Settling on or after maturity (`resolved >= maturity_date` or `adjusted_maturity`) raises `SettlementAfterMaturityError`. Inside `[ex_coupon_date, payment_date)`, the upcoming coupon belongs to the seller and accrued interest is negative.
- **Rounding & Precision**: Internal `Decimal` `CTX` uses `prec=50, ROUND_HALF_EVEN`. Public outputs quantize prices/accrued/analytics to `1e-10` (rates/yields to `1e-12`) with `clean = dirty - accrued` preserved identically and canonical JSON written with sorted keys and LF endings.
- **Per-Bond Error Handling**: CLI `price` and `/api/portfolio` catch typed `BondEngineError`s per bond and emit `{bond_id, status: "error", error_type, message}` without aborting the batch.
- **Elasticity Model**: Microeconomic constant-elasticity RFQ demand `Q(P) = Q0 * (P / fair_value)^(-epsilon)` estimated via log-log OLS (`>= 3` distinct relative price points), maximizing dealer profit `Pi(P) = (P - c) * Q(P)` with `c = fair_value` (`P* = eps/(eps-1) * c` for `eps > 1`, `ElasticityError` otherwise). Strictly separate from duration/convexity.
- **Thread Safety & Determinism**: All domain models are frozen dataclasses and functions are pure with an explicit `CTX` (`localcontext(CTX)`). The reference path is bit-exact across threads; the `float64` fast path is deterministic in a fixed single-threaded BLAS environment (`PYTHONHASHSEED=0`, `*_NUM_THREADS=1`), accumulates cash flows left-to-right, freezes converged solver rows, and agrees with reference within `1e-10`.

## Repository Map

```text
yubi-challenge-1-bond-pricing-engine/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock / requirements-dev.lock
├── .github/workflows/ci.yml
├── src/bond_engine/
│   ├── conventions/   # Day counts, BDC, EOM, WEEKEND_ONLY/TARGET/custom calendars
│   ├── schedule/      # BondSpec, CashFlow, stub/amortizing/step-up schedule, accrued
│   ├── curves/        # DiscountCurve, log-linear DF, flat-forward extrapolation
│   ├── pricing/       # Reference Decimal pricer, Newton/bisection solver, NumPy batch
│   ├── analytics/     # Clean/dirty, YTM, current yield, Mac/Mod duration, convexity, DV01
│   ├── elasticity/    # Log-log OLS demand fit, optimal dealer markup, seeded RFQ generator
│   ├── io/            # CSV/JSON loader, canonical serializer, out-dir fallback, synthetic gen
│   ├── bench/         # Stage-separated latency, scaling, workers & cache-sensitivity harness
│   ├── dashboard/     # Stdlib HTTP JSON API + single-file offline HTML/SVG SPA
│   ├── data/          # Bundled sample_curve.json and 20-bond sample_bonds.json
│   └── cli.py         # Subcommands: price, demo, bench, dashboard
└── tests/
```

## Test Coverage Map

| Test File | Invariants & Conditions Covered |
| :--- | :--- |
| `tests/test_conventions.py` | ISDA/ICMA day-count fixtures (`30/360_US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` short/long stubs), Easter/TARGET, BDC, EOM, custom files |
| `tests/test_schedule.py` | Hypothesis schedule invariants: strictly increasing dates, adjusted maturity match, principal sum == face, `0 <= accrued <= coupon`, Feb 29, ex-coupon, settlement lag |
| `tests/test_curves.py` | Log-linear DF interpolation, flat-forward extrapolation, Z-spread, zero-rate round-trip, malformed curve rejection |
| `tests/test_pricing_invariants.py` | Hypothesis invariants (`price(yield(price)) == price <= 1e-10`, par=100, `dirty == clean+accrued`, monotone yield, `convexity >= 0`, `y=0` undiscounted sum), Excel `PRICE`, negative/extreme yields, poisoned-context thread safety |
| `tests/test_batch_parity.py` | Hypothesis scalar-vs-batch parity (`<= 1e-10`), 1-CF vs 60-CF padding neutrality, bit-exact permutation invariance, repeat-run SHA-256, thread safety, per-bond errors |
| `tests/test_elasticity.py` | Log-log OLS parameter recovery, analytical `P*` & bounded clamp, `< 3` price points & `epsilon <= 1` `ElasticityError` |
| `tests/test_bench.py` | Benchmark JSON schema, stage timing bounds, `workers=4` vs `workers=1` SHA-256 byte-identical determinism |
| `tests/test_dashboard.py` | All HTTP API routes, `/api/price` CLI byte-parity, 5 MB payload rejection (`413`), malformed JSON (`400`), zero-external-URL snapshot |
| `tests/test_cli_e2e.py` | `price` determinism, per-bond typed error isolation, `demo` outputs, unwritable directory fallback (`chmod 555` / blocked path) |
