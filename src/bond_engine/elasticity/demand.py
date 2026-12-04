"""
Constant-elasticity RFQ demand model and revenue/profit-optimal dealer pricing.

Conceptual Separation:
- This module models client order quantity Q(P) as a function of quoted price P relative
  to the pricing engine's model fair value P_fair:
      Q(P) = Q_0 * (P / P_fair)^(-epsilon)
- It is strictly separate from fixed-income yield-price sensitivity (duration, convexity,
  DV01), which measures dP/dy of a bond's discounted cash flows.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from bond_engine.errors import ElasticityError


@dataclass(frozen=True, slots=True)
class DemandObservation:
    """Single observed RFQ trade/quote response."""

    price: float
    fair_value: float
    quantity: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.price) and self.price > 0.0):
            raise ElasticityError(f"Observation price must be finite and > 0, got {self.price}")
        if not (math.isfinite(self.fair_value) and self.fair_value > 0.0):
            raise ElasticityError(f"Observation fair_value must be finite and > 0, got {self.fair_value}")
        if not (math.isfinite(self.quantity) and self.quantity > 0.0):
            raise ElasticityError(f"Observation quantity must be finite and > 0, got {self.quantity}")


@dataclass(frozen=True, slots=True)
class ElasticityFit:
    """Fitted constant-elasticity demand parameters from log-log OLS."""

    epsilon: float
    q0: float
    r_squared: float
    std_error: float
    n_obs: int
    n_distinct_prices: int


@dataclass(frozen=True, slots=True)
class OptimalPriceResult:
    """Dealer profit-optimal quote and expected demand given model fair value as cost."""

    optimal_price: float
    fair_value: float
    optimal_markup: float
    expected_quantity: float
    expected_profit: float
    epsilon: float
    bounded: bool


def fit_demand_elasticity(observations: Sequence[DemandObservation]) -> ElasticityFit:
    """
    Estimate constant-elasticity demand `ln(Q) = ln(Q0) - epsilon * ln(P / fair_value)`
    via ordinary least squares. Requires >= 3 observations and >= 3 distinct relative
    price points (`P / fair_value`).
    """
    n = len(observations)
    if n < 3:
        raise ElasticityError(f"At least 3 observations are required, got {n}")

    xs: list[float] = []
    ys: list[float] = []
    distinct_rel: set[float] = set()

    for obs in observations:
        rel = obs.price / obs.fair_value
        distinct_rel.add(round(rel, 12))
        xs.append(math.log(rel))
        ys.append(math.log(obs.quantity))

    n_distinct = len(distinct_rel)
    if n_distinct < 3:
        raise ElasticityError(
            f"At least 3 distinct relative price levels (P / fair_value) are required, got {n_distinct}"
        )

    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    ss_tot = sum((y - y_mean) ** 2 for y in ys)

    if ss_xx <= 0.0:
        raise ElasticityError("Degenerate design matrix: zero variance in ln(P / fair_value)")

    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    epsilon = -slope
    q0 = math.exp(intercept)

    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    std_error = math.sqrt((ss_res / (n - 2)) / ss_xx)

    return ElasticityFit(
        epsilon=epsilon,
        q0=q0,
        r_squared=r_squared,
        std_error=std_error,
        n_obs=n,
        n_distinct_prices=n_distinct,
    )


def optimal_dealer_price(
    fit: ElasticityFit,
    fair_value: float,
    *,
    min_price: float | None = None,
    max_price: float | None = None,
) -> OptimalPriceResult:
    """
    Compute the profit-maximizing dealer quote `P*` given unit cost `c = fair_value`.

    Objective: `Pi(P) = (P - c) * Q_0 * (P / c)^(-epsilon)`.
    - For `epsilon > 1`: unconstrained interior optimum is `P* = (epsilon / (epsilon - 1)) * c`.
      If optional `[min_price, max_price]` bounds are provided, `P*` is clamped to the bounds
      (exact constrained optimum by strict quasiconcavity of `Pi(P)` on `P > c`).
    - For `epsilon <= 1`: raises `ElasticityError` because expected profit has no finite
      unconstrained maximum under constant elasticity.
    """
    if not (math.isfinite(fair_value) and fair_value > 0.0):
        raise ElasticityError(f"fair_value must be finite and > 0, got {fair_value}")
    if min_price is not None and not (math.isfinite(min_price) and min_price > 0.0):
        raise ElasticityError(f"min_price must be finite and > 0, got {min_price}")
    if max_price is not None and not (math.isfinite(max_price) and max_price > 0.0):
        raise ElasticityError(f"max_price must be finite and > 0, got {max_price}")
    if min_price is not None and max_price is not None and min_price > max_price:
        raise ElasticityError(f"min_price ({min_price}) cannot exceed max_price ({max_price})")

    if fit.epsilon <= 1.0:
        raise ElasticityError(
            f"Optimal markup requires elastic demand (epsilon > 1); got epsilon={fit.epsilon:.6f}"
        )

    p_star = (fit.epsilon / (fit.epsilon - 1.0)) * fair_value
    bounded = False
    if min_price is not None and p_star < min_price:
        p_star = min_price
        bounded = True
    if max_price is not None and p_star > max_price:
        p_star = max_price
        bounded = True

    expected_q = fit.q0 * ((p_star / fair_value) ** (-fit.epsilon))
    expected_profit = (p_star - fair_value) * expected_q

    return OptimalPriceResult(
        optimal_price=p_star,
        fair_value=fair_value,
        optimal_markup=p_star - fair_value,
        expected_quantity=expected_q,
        expected_profit=expected_profit,
        epsilon=fit.epsilon,
        bounded=bounded,
    )


def generate_synthetic_rfq_data(
    fair_values: Sequence[float],
    *,
    true_epsilon: float = 12.0,
    true_q0: float = 100.0,
    noise_std: float = 0.015,
    seed: int = 42,
    n_obs: int = 120,
) -> list[DemandObservation]:
    """
    Generate deterministic seeded synthetic RFQ demand observations around `fair_values`.
    Relative quote levels span `0.98` to `1.12` of `fair_value` across multiple distinct levels.
    """
    if not fair_values:
        raise ElasticityError("fair_values must be non-empty")
    if true_epsilon <= 0.0:
        raise ElasticityError(f"true_epsilon must be > 0, got {true_epsilon}")
    if n_obs < 3:
        raise ElasticityError(f"n_obs must be >= 3, got {n_obs}")

    rng = random.Random(seed)
    rel_levels = [0.985, 0.995, 1.005, 1.015, 1.030, 1.050, 1.080, 1.110]
    observations: list[DemandObservation] = []

    for i in range(n_obs):
        fv = float(fair_values[i % len(fair_values)])
        rel = rel_levels[i % len(rel_levels)]
        price = fv * rel
        noise = math.exp(rng.gauss(0.0, noise_std)) if noise_std > 0.0 else 1.0
        qty = true_q0 * (rel ** (-true_epsilon)) * noise
        observations.append(DemandObservation(price=price, fair_value=fv, quantity=qty))

    return observations
