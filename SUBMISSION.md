# Submission: Problem 1 – High-Precision Bond Pricing Engine

- **Candidate Name**: [PLACEHOLDER: Candidate Name]
- **Institution & Roll Identifier**: [PLACEHOLDER: Institution | Roll Number]
- **GitHub Repository Link**: [PLACEHOLDER: GitHub Repository Link]
- **Target Commit Hash**: [PLACEHOLDER: Commit SHA]

## 1. Problem Definition
Build a deterministic, reproducible bond pricing engine handling fixed-rate, zero-coupon, step-up, and amortizing bonds with full term-sheet conventions (six day-count bases, odd stubs, EOM, pluggable holiday calendars, T+n settlement, ex-coupon windows), log-linear discount curves with Z-spreads, full risk analytics, vectorized batch evaluation, and an independent RFQ price elasticity of demand optimizer.

## 2. Solution Approach with usecase
A bit-exact 50-digit `Decimal`/`Fraction` scalar reference path pairs with a contiguous `float64` NumPy batch engine verified within `1e-10`. **Use case**: a desk prices incoming CSV/JSON portfolios against a curve (`cli.py price` or `/api/portfolio`), isolates malformed rows per bond, inspects duration/convexity, and fits RFQ demand `Q(P)=Q0·(P/fair_value)^(-ε)` to quote optimal prices `P*`. Trade-off: compiling schedules in pure Python `Decimal` preserves stub/calendar exactness before converting once to `float64`, trading compile overhead for zero drift.

## 3. User Interface Design
Two zero-dependency interfaces share the same engine core:
- **CLI**: `python -m bond_engine {price|demo|bench|dashboard}` (`make run` runs `demo` inside Docker, producing `out/results.json`, `out/bench.json`, and offline `out/dashboard.html`).
- **Web Dashboard**: stdlib `ThreadingHTTPServer` (`make dashboard`) serving a 7-tab vanilla JS/SVG SPA (Pricer + cash flows, Price-Yield + duration tangent, Curve, Portfolio upload with separated errors, Elasticity, Benchmarks, Invariants) with 5 MB body limits and typed errors.

## 4. System Architecture & Technical Approach
Immutable frozen dataclasses (`BondSpec`, `CashFlow`, `DiscountCurve`) feed pure functions across `conventions/`, `schedule/`, `curves/`, `pricing/`, `analytics/`, `elasticity/`, `io/`, and `bench/`.
- **Discounting**: periodic street/ICMA exponents `w = 1 - elapsed_yf/full_yf` under the bond's day count (scaled by ICMA notional periods on stubs) plus `f * ACT/ACT_ICMA` steps.
- **YTM Solver**: analytical Newton safeguarded inside a dynamically expanded `(−f, +∞)` bracket with bisection fallback (`tol=1e-12`).
- **Fast Path Determinism**: left-to-right cash-flow accumulation loop (never `np.sum` across padded columns), convergence-masked solver freezing finished rows, single-threaded BLAS env pins, and identical `1e-10`/`1e-12` quantization.
- **Elasticity**: log-log OLS on `>=3` distinct `P/fair_value` ratios, solving `P* = (ε/(ε−1))·c` for `ε > 1` (`ElasticityError` otherwise), strictly decoupled from duration/convexity.

## 5. Invariants, Concurrency & Edge Conditions
51 tests (`pytest`, including derandomized Hypothesis properties) prove: `price(yield(price))==price <= 1e-10`, par=100 on coupon dates, `dirty==clean+accrued`, monotone decreasing price in yield, `convexity >= 0`, `y=0` undiscounted sum, Excel `PRICE` (`94.63436162`), ISDA/ICMA fixtures, leap-year Feb 29, stubs, ex-coupon, maturity-in-lag (`SettlementAfterMaturityError`), and poisoned-context thread safety via explicit `localcontext(CTX)`. Both `ThreadPoolExecutor` and `ProcessPoolExecutor` (`workers=1,2,4`) produce identical SHA-256 outputs.

## 6. Empirical Benchmarks & Performance Metrics
Measured inside `python:3.12.10-slim` (`Linux-7.0.14-linuxkit`, `13th Gen Intel Core i3-1315U`, 8 CPUs, Python `3.12.10`, NumPy `2.2.3`, `seed=42`, `max_cf=120`; synthetic portfolio reuses dates, so out-of-sample throughput can differ—see cache sensitivity):
- **100k Run (`BENCH_N=100000`, `workers=1`)**: `e2e=59131.22ms` (`1691.15 bonds/s`), stages: `parse=1778.17ms` (`3.01%`), `compile=50822.49ms` (`85.95%`), `price_kernel=736.79ms` (`1.25%`), `solve_kernel=4473.10ms` (`7.56%`). Scalar latency: reference `p50=1.758ms`, `p95=28.324ms`, `p99=33.683ms`; `batch(1)` `p50=0.661ms`, `p95=4.387ms`, `p99=5.328ms`. Scaling (`call_p50` / amortized): `N=1` `3.446ms` (`3446us/b`), `N=100` `49.601ms` (`496us/b`), `N=10k` `5878.63ms` (`587.9us/b`), `N=100k` `60780.61ms` (`607.8us/b`). 1k slice speedup vs reference: `15.81x` e2e, `82.70x` price+solve (`max |fast-ref|=9.66e-13`).
- **Demo (`BENCH_N=2000`, `trials=5`, `out/bench.json`)**: `e2e=1654.47ms` (`1208.84 bonds/s`, `compile=91.33%`); 1k speedup `20.30x` e2e, `339.29x` price+solve; workers scaling: `1w=1762.54ms` (`1134.73 b/s`), `2w=1328.09ms` (`1505.92 b/s`, `1.327x`), `4w=928.63ms` (`2153.71 b/s`, `1.898x`, `sha256_identical=true`); cache sensitivity (`N=2000`): normal mixed `1172.71 b/s` vs distinct-date fixed/zero `1352.45 b/s` (shorter average tenors). Demo 5k batch: `3.600s` (`1389 b/s`), 200-bond parity max diff `8.81e-13`, elasticity `eps=15.0263` (`P*=121.5109`).

## 7. Trade-Off Analysis & Scalability Limits
Stage profiling proved Python schedule compilation (`85.95%–91.33%` of `e2e`), not NumPy math (`1.25%` price kernel), is the bottleneck. Pure `@lru_cache` memoization lifted 5k throughput from `758` to `3924 b/s` locally, and `ProcessPoolExecutor` chunk sharding provides `1.898x` speedup at `4` workers with identical SHA-256. At 10x scale (`1M+` bonds), remediation is: (1) multi-process/distributed chunking, (2) persistent pre-compiled schedule caching keyed by term-sheet hash, or (3) porting schedule generation to compiled Cython/Rust.

## 8. AI Assistance Audit Log
**Tools/Models**: [I will fill in AI tools and models used]
**Incident**: On Ubuntu CI, `make run` failed with `PermissionError: [Errno 13] Permission denied: 'out/bench.json'` even though Windows Docker Desktop succeeded. **Diagnosis**: Linux CI's `mkdir -p out` created `./out` owned by the host runner UID, whereas the container runs as non-root `appuser` with a different UID; Docker Desktop on Windows masked this by not enforcing POSIX UIDs across bind mounts. **Fix**: Set `/app/out` ownership in `Dockerfile`, added `chmod 777 out` in `Makefile`/`ci.yml`, added `resolve_writable_out_dir` falling back to `/tmp/bond_engine_out` with a warning, and verified no-mount `docker run` in CI. **Guard**: `tests/test_cli_e2e.py::test_output_dir_fallback_on_unwritable_dir`.
