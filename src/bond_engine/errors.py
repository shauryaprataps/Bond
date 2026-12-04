"""Typed exception hierarchy for the bond pricing engine."""

from __future__ import annotations


class BondEngineError(Exception):
    """Base error for all bond pricing engine failures."""


class BondValidationError(BondEngineError):
    """Raised when term-sheet inputs or parameters fail validation."""


class CalendarError(BondEngineError):
    """Raised when holiday calendar parsing or lookup fails."""


class ScheduleError(BondEngineError):
    """Raised when a cash-flow schedule cannot be validly constructed."""


class SettlementAfterMaturityError(ScheduleError):
    """Raised when settlement date falls after maturity date (e.g. inside settlement lag)."""


class CurveError(BondEngineError):
    """Raised on invalid discount/zero curve data or unsupported extrapolation."""


class SolverConvergenceError(BondEngineError):
    """Raised when yield or spread root-finding fails to converge."""


class ElasticityError(BondEngineError):
    """Raised when demand elasticity estimation or pricing optimization is invalid."""
