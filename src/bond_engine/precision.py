"""Explicit thread-safe Decimal context and rounding helpers."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction
from functools import lru_cache

# Fixed internal working context (50 significant digits, round-half-even).
# Never rely on global decimal.setcontext(); always pass CTX or use localcontext(CTX).
CTX = Context(prec=50, rounding=ROUND_HALF_EVEN)

# Explicit output quantization steps
PRICE_QUANT = Decimal("1e-10")
RATE_QUANT = Decimal("1e-12")
ANALYTICS_QUANT = Decimal("1e-10")


@lru_cache(maxsize=65536)
def _fraction_to_decimal_ctx(value: Fraction) -> Decimal:
    return CTX.divide(Decimal(value.numerator), Decimal(value.denominator))


def fraction_to_decimal(value: Fraction, ctx: Context = CTX) -> Decimal:
    """Convert an exact Fraction to Decimal using the given Context."""
    if ctx is CTX:
        return _fraction_to_decimal_ctx(value)
    return ctx.divide(Decimal(value.numerator), Decimal(value.denominator))


def quantize_price(value: Decimal, ctx: Context = CTX) -> Decimal:
    """Quantize monetary/price outputs to 10 decimal places."""
    return ctx.quantize(value, PRICE_QUANT)


def quantize_rate(value: Decimal, ctx: Context = CTX) -> Decimal:
    """Quantize yields and rates to 12 decimal places."""
    return ctx.quantize(value, RATE_QUANT)


def quantize_analytics(value: Decimal, ctx: Context = CTX) -> Decimal:
    """Quantize duration, convexity, and DV01 to 10 decimal places."""
    return ctx.quantize(value, ANALYTICS_QUANT)
