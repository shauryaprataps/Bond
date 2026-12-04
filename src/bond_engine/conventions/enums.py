"""Canonical enumerations for bond term sheets and quoting conventions."""

from __future__ import annotations

from enum import Enum, IntEnum


class InstrumentType(str, Enum):
    """Supported bond instrument structures."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"


class DayCount(str, Enum):
    """Supported day-count fraction conventions."""

    US_30_360 = "30/360_US"
    EURO_30E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class BusinessDayConvention(str, Enum):
    """Business-day adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class QuoteType(str, Enum):
    """Input quoting basis for pricing or yield solving."""

    YIELD = "YIELD"
    CLEAN_PRICE = "CLEAN_PRICE"
    DIRTY_PRICE = "DIRTY_PRICE"
    CURVE_SPREAD = "CURVE_SPREAD"
