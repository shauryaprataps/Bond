"""I/O utilities: canonical JSON serialization, CSV/JSON loaders, and seeded synthetic generators."""

from bond_engine.io.generator import generate_sample_curve, generate_synthetic_portfolio
from bond_engine.io.loader import (
    ParsedBondRequest,
    load_raw_bond_records,
    parse_bond_request,
)
from bond_engine.io.serializer import canonical_dumps, sha256_canonical

__all__ = [
    "ParsedBondRequest",
    "canonical_dumps",
    "generate_sample_curve",
    "generate_synthetic_portfolio",
    "load_raw_bond_records",
    "parse_bond_request",
    "sha256_canonical",
]
