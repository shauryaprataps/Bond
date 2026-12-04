.PHONY: run test lock bench dashboard

IMAGE_NAME ?= bond-engine
BENCH_N ?= 100000

run:
	docker build -t $(IMAGE_NAME) .
	mkdir -p "$(CURDIR)/out" && chmod 777 "$(CURDIR)/out"
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE_NAME)

test:
	docker run --rm $(IMAGE_NAME) python -m pytest

lock:
	docker run --rm -v "$(CURDIR):/app" -w /app python:3.12.10-slim sh -c "pip install --no-cache-dir pip-tools==7.4.1 && pip-compile --generate-hashes --output-file requirements.lock pyproject.toml && pip-compile --generate-hashes --extra dev --output-file requirements-dev.lock pyproject.toml"

bench:
	mkdir -p "$(CURDIR)/out" && chmod 777 "$(CURDIR)/out"
	docker run --rm -e BENCH_N=$(BENCH_N) -v "$(CURDIR)/out:/app/out" $(IMAGE_NAME) python -m bond_engine bench

dashboard:
	mkdir -p "$(CURDIR)/out" && chmod 777 "$(CURDIR)/out"
	docker run --rm -p 8000:8000 -v "$(CURDIR)/out:/app/out" $(IMAGE_NAME) python -m bond_engine dashboard --host 0.0.0.0 --port 8000
