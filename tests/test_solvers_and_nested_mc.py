"""Unit tests for Jacobi SDE Feller boundaries, moments, implicit-Lamperti solver, and nested MC."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulation import (
    classify_feller_boundaries,
    compute_chain_preserving_nested_mc,
    compute_nested_mc_variance,
    exact_jacobi_first_four_moments,
    solve_fokker_planck_chang_cooper,
    stationary_beta_parameters,
    step_feller_consistent_lamperti_jacobi,
    step_implicit_lamperti_entrance,
)


def test_feller_boundary_classification_and_equality_vs_angular_drift() -> None:
    # Strict entrance: 2a > sigma^2, 2b > sigma^2
    b1 = classify_feller_boundaries(a=0.25, b=0.35, sigma=0.40)
    assert b1 == {"zero_boundary": "entrance_non_attainable", "one_boundary": "entrance_non_attainable"}

    # Critical equality entrance: 2a == sigma^2, 2b == sigma^2 (sigma=0.50 -> sigma^2=0.25 -> a=b=0.125)
    b_eq = classify_feller_boundaries(a=0.125, b=0.125, sigma=0.50)
    assert b_eq == {"zero_boundary": "entrance_non_attainable", "one_boundary": "entrance_non_attainable"}

    # Regular attainable despite positive angular Ito drift: sigma^2/4 < a < sigma^2/2 (0.0625 < 0.09 < 0.125)
    b_reg = classify_feller_boundaries(a=0.09, b=0.09, sigma=0.50)
    assert b_reg == {"zero_boundary": "regular_reflecting", "one_boundary": "regular_reflecting"}

    # Entrance domain enforcement MUST reject sigma^2/4 < a < sigma^2/2
    with pytest.raises(ValueError, match="2a >= sigma\\^2"):
        step_implicit_lamperti_entrance(np.array([0.5]), a=0.09, b=0.09, sigma=0.50, dt=0.01, dW=np.array([0.0]))
    with pytest.raises(ValueError, match="Regular attainable"):
        step_feller_consistent_lamperti_jacobi(np.array([0.5]), a=0.09, b=0.09, sigma=0.50, dt=0.01, dW=np.array([0.0]))

    # Absorbing at 0, entrance at 1
    b2 = classify_feller_boundaries(a=0.0, b=0.20, sigma=0.50)
    assert b2["zero_boundary"] == "absorbing_exit"
    assert b2["one_boundary"] == "entrance_non_attainable"

    # Degenerate deterministic
    b_det = classify_feller_boundaries(a=0.20, b=0.30, sigma=0.0)
    assert b_det == {"zero_boundary": "deterministic", "one_boundary": "deterministic"}

    alpha, beta = stationary_beta_parameters(0.20, 0.30, 0.50)
    assert pytest.approx(alpha) == 1.6
    assert pytest.approx(beta) == 2.4


def test_chang_cooper_positivity_and_mass_conservation_across_regimes() -> None:
    for a, b, sig in [(0.35, 0.30, 0.50), (0.125, 0.125, 0.50), (0.09, 0.09, 0.50), (0.04, 0.05, 0.50)]:
        res = solve_fokker_planck_chang_cooper(a, b, sig, t_final=1.5, n_grid=250, n_steps=400)
        assert res["min_density"] > 0.0
        assert abs(res["conserved_mass"] - 1.0) < 1e-12


def test_implicit_lamperti_moments_and_absorbing_exit() -> None:
    rng = np.random.default_rng(12345)
    m1, m2, m3, m4 = exact_jacobi_first_four_moments(0.30, 0.25, 0.35, 0.40, 1.0)
    assert 0.0 < m4 < m3 < m2 < m1 < 1.0

    k = np.full(12_000, 0.30, dtype=np.float64)
    dt = 1.0 / 32
    for _ in range(32):
        k = step_feller_consistent_lamperti_jacobi(k, 0.25, 0.35, 0.40, dt, rng.normal(0.0, np.sqrt(dt), size=12_000))
    assert np.all((k > 0.0) & (k < 1.0))
    assert abs(float(np.mean(k)) - m1) < 0.008
    assert abs(float(np.mean(k**2)) - m2) < 0.008

    # Absorbing boundary at a = 0
    m1_abs, _, _, _ = exact_jacobi_first_four_moments(0.10, 0.0, 0.30, 0.45, 1.5)
    k_abs = np.full(10_000, 0.10, dtype=np.float64)
    dt_a = 1.5 / 32
    for _ in range(32):
        k_abs = step_feller_consistent_lamperti_jacobi(k_abs, 0.0, 0.30, 0.45, dt_a, rng.normal(0.0, np.sqrt(dt_a), size=10_000))
    assert np.mean(k_abs == 0.0) > 0.50
    assert abs(float(np.mean(k_abs)) - m1_abs) < 0.008


def test_two_stage_nested_mc_variance_decomposition() -> None:
    rng = np.random.default_rng(2026)
    outer_effects = rng.normal(-0.01, 0.03, size=400)
    nested = outer_effects[:, None] + rng.normal(0.0, 0.02, size=(400, 150))
    res = compute_nested_mc_variance(nested, mcmc_ess_bulk=250.0)
    assert abs(res["epistemic_sd"] - 0.03) < 0.004
    assert abs(res["within_sd"] - 0.02) < 0.002
    assert res["full_nested_mcse"] > res["inner_simulation_mcse"] * 5.0

    chain_arr = rng.normal(-0.01, 0.03, size=(4, 100, 1)) + rng.normal(0.0, 0.02, size=(4, 100, 80))
    c_res = compute_chain_preserving_nested_mc(chain_arr)
    assert c_res["estimand_ess_bulk"] > 200.0
    assert 0.98 < c_res["estimand_split_rhat"] < 1.05
