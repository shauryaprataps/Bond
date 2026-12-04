# High-Precision Bond Pricing Engine

Deterministic, reproducible bond pricing, schedule generation, risk analytics, RFQ demand elasticity, and benchmarking engine (`yubi-challenge-1-bond-pricing-engine`).

## Quick Run Commands

### Using `Makefile` (Linux / macOS / WSL)
```sh
make run        # Build Docker image and run end-to-end demo -> out/
make test       # Run full test suite inside the container
make bench      # Run BENCH_N=100000 benchmark -> out/bench.json
make dashboard  # Launch web dashboard on http://localhost:8000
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

Without any volume mount (outputs stay inside the ephemeral container `/app/out`; full summary is still printed to stdout):

```sh
docker build -t bond-engine .
docker run --rm bond-engine
```

Full test suite inside the container:

```sh
docker run --rm bond-engine python -m pytest
```
