"""Tests for constant-elasticity RFQ demand estimation and optimal dealer pricing."""

from __future__ import annotations

import pytest

from bond_engine.elasticity import (
    DemandObservation,
    ElasticityFit,
    fit_demand_elasticity,
    generate_synthetic_rfq_data,
    optimal_dealer_price,
)
from bond_engine.errors import ElasticityError


@pytest.mark.smoke
def test_elasticity_recovery_and_optimal_price() -> None:
    fair_values = [98.5, 100.0, 102.25]

    # Exact noiseless recovery
    exact_obs = generate_synthetic_rfq_data(
        fair_values, true_epsilon=12.5, true_q0=150.0, noise_std=0.0, seed=7, n_obs=64
    )
    fit_exact = fit_demand_elasticity(exact_obs)
    assert abs(fit_exact.epsilon - 12.5) < 1e-10
    assert abs(fit_exact.q0 - 150.0) < 1e-10
    assert abs(fit_exact.r_squared - 1.0) < 1e-12
    assert fit_exact.std_error < 1e-12
    assert fit_exact.n_distinct_prices == 8

    # Optimal price P* = eps / (eps - 1) * fair_value
    fv = 100.0
    opt = optimal_dealer_price(fit_exact, fv)
    expected_p = (12.5 / 11.5) * fv
    assert abs(opt.optimal_price - expected_p) < 1e-10
    assert abs(opt.optimal_markup - (expected_p - fv)) < 1e-10
    assert not opt.bounded

    # Bounded clamp when max_price < P*
    opt_bounded = optimal_dealer_price(fit_exact, fv, min_price=99.0, max_price=103.0)
    assert opt_bounded.optimal_price == 103.0
    assert opt_bounded.bounded

    # Noisy seeded RFQ recovery within tight tolerance
    noisy_obs = generate_synthetic_rfq_data(
        fair_values, true_epsilon=14.0, true_q0=100.0, noise_std=0.01, seed=42, n_obs=160
    )
    fit_noisy = fit_demand_elasticity(noisy_obs)
    assert abs(fit_noisy.epsilon - 14.0) < 0.25
    assert fit_noisy.r_squared > 0.99


def test_elasticity_validation_and_inelastic_error() -> None:
    # Fewer than 3 observations
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(
            [
                DemandObservation(100.0, 100.0, 50.0),
                DemandObservation(101.0, 100.0, 45.0),
            ]
        )

    # Fewer than 3 distinct relative price points
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(
            [
                DemandObservation(100.0, 100.0, 50.0),
                DemandObservation(100.0, 100.0, 52.0),
                DemandObservation(101.0, 100.0, 45.0),
                DemandObservation(101.0, 100.0, 44.0),
            ]
        )

    # Inelastic demand (epsilon <= 1) raises ElasticityError
    inelastic = ElasticityFit(epsilon=0.85, q0=100.0, r_squared=0.95, std_error=0.05, n_obs=20, n_distinct_prices=5)
    with pytest.raises(ElasticityError):
        optimal_dealer_price(inelastic, 100.0)

    # Invalid observation or bounds
    with pytest.raises(ElasticityError):
        DemandObservation(-1.0, 100.0, 10.0)
    with pytest.raises(ElasticityError):
        optimal_dealer_price(
            ElasticityFit(epsilon=5.0, q0=100.0, r_squared=0.99, std_error=0.01, n_obs=20, n_distinct_prices=5),
            100.0,
            min_price=105.0,
            max_price=101.0,
        )
