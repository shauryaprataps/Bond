"""Deterministic canonical JSON serializer for Decimal, Fraction, and date objects."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any


def resolve_writable_out_dir(requested_dir: Path) -> Path:
    """
    Ensure `requested_dir` exists and is writable.
    If creating or writing a probe file in `requested_dir` fails (e.g., bind-mount UID mismatch
    on Linux CI), fall back to `<tempdir>/bond_engine_out` and emit a one-line warning.
    """
    try:
        requested_dir.mkdir(parents=True, exist_ok=True)
        probe = requested_dir / f".write_probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return requested_dir
    except OSError as exc:
        fallback = Path(tempfile.gettempdir()) / "bond_engine_out"
        fallback.mkdir(parents=True, exist_ok=True)
        print(
            f"WARNING: Output directory '{requested_dir}' is not writable ({exc}); "
            f"falling back to '{fallback}'"
        )
        return fallback


def _normalize_for_json(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        # Format non-scientific normalized string preserving exact value
        return format(obj.normalize(), "f") if obj != Decimal("0") else "0"
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(item) for item in obj]
    return obj


def canonical_dumps(obj: Any, *, pretty: bool = False) -> str:
    """Serialize `obj` deterministically with sorted keys and stringified Decimals."""
    normalized = _normalize_for_json(obj)
    if pretty:
        return json.dumps(normalized, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_canonical(obj: Any) -> str:
    """Return SHA-256 hex digest of the canonical JSON representation of `obj`."""
    return hashlib.sha256(canonical_dumps(obj, pretty=False).encode("utf-8")).hexdigest()
