"""Deterministic canonical JSON serializer for Decimal, Fraction, and date objects."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from typing import Any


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
