"""
Immutable DiscountCurve using exact Decimal log-linear DF interpolation
and flat-forward extrapolation beyond the final curve node.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from bond_engine.conventions.daycount import day_count_fraction
from bond_engine.conventions.enums import DayCount
from bond_engine.errors import CurveError
from bond_engine.precision import CTX, fraction_to_decimal


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    """
    Term structure of discount factors anchored at `as_of_date`.

    Conventions:
    - Nodes must have strictly increasing dates >= `as_of_date` and `0 < DF <= 1`.
    - `DF(as_of_date) == 1`. If `as_of_date` is present in `nodes`, its DF must be 1;
      if `nodes` starts strictly after `as_of_date`, `(as_of_date, Decimal("1"))` is
      anchored automatically.
    - Interpolation: linear on `ln(DF)` between adjacent node dates (exact calendar day ratio).
    - Extrapolation beyond the last node: flat instantaneous forward rate equal to the
      log-linear forward rate of the final segment `[d_{n-1}, d_n]`.
    """

    as_of_date: date
    nodes: tuple[tuple[date, Decimal], ...]

    def __post_init__(self) -> None:
        if not self.nodes:
            raise CurveError("DiscountCurve requires at least one node")

        with localcontext(CTX):
            cleaned: list[tuple[date, Decimal]] = []
            prev_date: date | None = None
            for node_date, df_val in self.nodes:
                if not isinstance(df_val, Decimal) or not df_val.is_finite():
                    raise CurveError(f"Discount factor must be a finite Decimal, got {df_val}")
                if df_val <= Decimal("0") or df_val > Decimal("1"):
                    raise CurveError(f"Discount factor on {node_date} must satisfy 0 < DF <= 1, got {df_val}")
                if node_date < self.as_of_date:
                    raise CurveError(f"Curve node date ({node_date}) precedes as_of_date ({self.as_of_date})")
                if prev_date is not None and node_date <= prev_date:
                    raise CurveError(
                        f"Curve dates must be strictly increasing: {prev_date} followed by {node_date}"
                    )
                if node_date == self.as_of_date and df_val != Decimal("1"):
                    raise CurveError(f"DF(as_of_date) must equal 1, got {df_val}")
                cleaned.append((node_date, df_val))
                prev_date = node_date

            if cleaned[0][0] > self.as_of_date:
                cleaned.insert(0, (self.as_of_date, Decimal("1")))

            object.__setattr__(self, "nodes", tuple(cleaned))

    @property
    def dates(self) -> tuple[date, ...]:
        """Sorted node dates starting with `as_of_date`."""
        return tuple(d for d, _ in self.nodes)

    def df(self, target_date: date) -> Decimal:
        """Return interpolated or flat-forward extrapolated discount factor at `target_date`."""
        return _curve_df_cached(self, target_date)

    def _df_uncached(self, target_date: date) -> Decimal:
        if target_date < self.as_of_date:
            raise CurveError(f"Target date ({target_date}) precedes curve as_of_date ({self.as_of_date})")
        if target_date == self.as_of_date:
            return Decimal("1")

        with localcontext(CTX):
            node_dates = [d for d, _ in self.nodes]
            if target_date > node_dates[-1]:
                if len(self.nodes) < 2:
                    raise CurveError("Cannot extrapolate beyond as_of_date with no future nodes")
                d_prev, df_prev = self.nodes[-2]
                d_last, df_last = self.nodes[-1]
                span_days = Decimal((d_last - d_prev).days)
                extra_days = Decimal((target_date - d_last).days)
                ln_prev = CTX.ln(df_prev)
                ln_last = CTX.ln(df_last)
                # Flat-forward slope in log(DF) per calendar day
                slope = (ln_last - ln_prev) / span_days
                return CTX.exp(ln_last + slope * extra_days)

            idx = bisect.bisect_left(node_dates, target_date)
            if node_dates[idx] == target_date:
                return self.nodes[idx][1]

            d_lo, df_lo = self.nodes[idx - 1]
            d_hi, df_hi = self.nodes[idx]
            w = Decimal((target_date - d_lo).days) / Decimal((d_hi - d_lo).days)
            ln_lo = CTX.ln(df_lo)
            ln_hi = CTX.ln(df_hi)
            return CTX.exp(ln_lo + w * (ln_hi - ln_lo))

    def df_with_spread_float(self, target_date: date, z_spread: float) -> float:
        """Fast-path float64 spread-adjusted DF using memoized curve DF."""
        base_df = float(_curve_df_cached(self, target_date))
        if z_spread == 0.0 or target_date == self.as_of_date:
            return base_df
        t = (target_date - self.as_of_date).days / 365.0
        return base_df * math.exp(-z_spread * t)

    def df_with_spread(self, target_date: date, z_spread: Decimal) -> Decimal:
        """
        Return spread-adjusted discount factor `DF(t) * exp(-s * t)`,
        where `t` is ACT/365F year fraction from `as_of_date` to `target_date`.
        """
        if not z_spread.is_finite():
            raise CurveError(f"z_spread must be finite, got {z_spread}")
        with localcontext(CTX):
            base_df = self.df(target_date)
            if z_spread == Decimal("0") or target_date == self.as_of_date:
                return base_df
            t = fraction_to_decimal(day_count_fraction(self.as_of_date, target_date, DayCount.ACT_365F), ctx=CTX)
            return base_df * CTX.exp(-z_spread * t)

    def zero_rate(
        self,
        target_date: date,
        day_count: DayCount = DayCount.ACT_365F,
    ) -> Decimal:
        """
        Return continuously compounded zero rate `-ln(DF(d)) / t` at `target_date`.
        """
        if target_date <= self.as_of_date:
            raise CurveError(f"zero_rate requires target_date ({target_date}) > as_of_date ({self.as_of_date})")
        if day_count == DayCount.ACT_ACT_ICMA:
            raise CurveError("ACT/ACT ICMA is not supported for curve zero_rate; use ACT/365F, ACT/360, or ACT/ACT_ISDA")
        with localcontext(CTX):
            df_val = self.df(target_date)
            t = fraction_to_decimal(day_count_fraction(self.as_of_date, target_date, day_count), ctx=CTX)
            return -CTX.ln(df_val) / t

    @classmethod
    def from_zero_rates(
        cls,
        as_of_date: date,
        zero_nodes: Iterable[tuple[date, Decimal]],
        day_count: DayCount = DayCount.ACT_365F,
    ) -> "DiscountCurve":
        """Construct a DiscountCurve from continuously compounded `(date, zero_rate)` nodes."""
        if day_count == DayCount.ACT_ACT_ICMA:
            raise CurveError("ACT/ACT ICMA is not supported for zero-rate curve construction")
        with localcontext(CTX):
            df_nodes: list[tuple[date, Decimal]] = []
            for d, r in zero_nodes:
                if not isinstance(r, Decimal) or not r.is_finite():
                    raise CurveError(f"Zero rate must be a finite Decimal, got {r}")
                if d < as_of_date:
                    raise CurveError(f"Curve node date ({d}) precedes as_of_date ({as_of_date})")
                if d == as_of_date:
                    df_nodes.append((d, Decimal("1")))
                else:
                    t = fraction_to_decimal(day_count_fraction(as_of_date, d, day_count), ctx=CTX)
                    df_nodes.append((d, CTX.exp(-r * t)))
            return cls(as_of_date=as_of_date, nodes=tuple(df_nodes))


@lru_cache(maxsize=65536)
def _curve_df_cached(curve: DiscountCurve, target_date: date) -> Decimal:
    return curve._df_uncached(target_date)


def load_curve(path: str | Path) -> DiscountCurve:
    """
    Load a DiscountCurve from JSON or CSV.

    JSON formats:
    - {"as_of_date": "YYYY-MM-DD", "nodes": [{"date": "...", "df": "..."}, ...]}
    - {"as_of_date": "YYYY-MM-DD", "zero_rates": [{"date": "...", "rate": "..."}, ...]}
    CSV formats:
    - Columns `as_of_date,date,df` or `date,df` (first row with df=1 or as_of_date column)
    - Columns `as_of_date,date,zero_rate`
    """
    file_path = Path(path)
    if not file_path.exists():
        raise CurveError(f"Curve file not found: {file_path}")

    try:
        raw = file_path.read_text(encoding="utf-8")
        if file_path.suffix.lower() == ".json":
            payload = json.loads(raw)
            as_of = date.fromisoformat(str(payload["as_of_date"]))
            if "nodes" in payload:
                nodes = tuple(
                    (date.fromisoformat(str(n["date"])), Decimal(str(n["df"])))
                    for n in payload["nodes"]
                )
                return DiscountCurve(as_of_date=as_of, nodes=nodes)
            if "zero_rates" in payload:
                z_nodes = tuple(
                    (date.fromisoformat(str(n["date"])), Decimal(str(n["rate"])))
                    for n in payload["zero_rates"]
                )
                return DiscountCurve.from_zero_rates(as_of_date=as_of, zero_nodes=z_nodes)
            raise CurveError("Curve JSON must contain 'nodes' or 'zero_rates'")

        lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(lines) < 2:
            raise CurveError("Curve CSV must include header and at least one node row")
        reader = csv.DictReader(lines)
        rows = list(reader)
        if not reader.fieldnames:
            raise CurveError("Empty CSV header in curve file")
        fields = {f.strip().lower(): f for f in reader.fieldnames}
        if "date" not in fields:
            raise CurveError("Curve CSV must contain 'date' column")

        as_of_val: date | None = None
        if "as_of_date" in fields:
            as_of_val = date.fromisoformat(rows[0][fields["as_of_date"]].strip())

        if "df" in fields:
            nodes_list = [
                (date.fromisoformat(r[fields["date"]].strip()), Decimal(r[fields["df"]].strip()))
                for r in rows
            ]
            if as_of_val is None:
                as_of_val = nodes_list[0][0]
            return DiscountCurve(as_of_date=as_of_val, nodes=tuple(nodes_list))

        if "zero_rate" in fields:
            if as_of_val is None:
                raise CurveError("Curve CSV with 'zero_rate' requires 'as_of_date' column")
            z_list = [
                (date.fromisoformat(r[fields["date"]].strip()), Decimal(r[fields["zero_rate"]].strip()))
                for r in rows
            ]
            return DiscountCurve.from_zero_rates(as_of_date=as_of_val, zero_nodes=z_list)

        raise CurveError("Curve CSV must contain 'df' or 'zero_rate' column")
    except CurveError:
        raise
    except Exception as exc:
        raise CurveError(f"Failed to load curve from {file_path}: {exc}") from exc
