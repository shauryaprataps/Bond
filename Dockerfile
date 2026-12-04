FROM python:3.12.10-slim

ENV PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock requirements-dev.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements.lock \
    && pip install --no-cache-dir --require-hashes --no-deps -r requirements-dev.lock

COPY pyproject.toml ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/out \
    && chown -R appuser:appuser /app \
    && chmod 755 /app/out

USER appuser

CMD ["python", "-m", "bond_engine", "demo"]
