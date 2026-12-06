"""Exact Jacobi diffusion moments, Feller boundary classification, entrance-enforced
implicit-Lamperti Newton integrator, positivity-preserving Chang-Cooper Fokker-Planck PDE,
and two-stage nested Monte Carlo variance accounting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from scipy.linalg import expm, solve_banded
from scipy.stats import beta as sp_beta


def classify_feller_boundaries(a: float, b: float, sigma: float) -> dict[str, str]:
    """Classify K=0 and K=1 boundaries of dK = [a(1-K) - bK]dt + sigma*sqrt(K(1-K))dW.

    By Feller's scale s'(x) ~ x^{-2a/sigma^2}(1-x)^{-2b/sigma^2} and speed
    m(x) ~ x^{2a/sigma^2 - 1}(1-x)^{2b/sigma^2 - 1} integrals:
      - `2a >= sigma^2` (including equality `2a == sigma^2`): entrance (non-attainable)
      - `0 < 2a < sigma^2`: regular attainable (reflecting under zero probability flux)
      - `a == 0, sigma > 0`: exit (absorbing)
      - `sigma == 0`: deterministic ODE limit.
    Note: `a > sigma^2 / 4` only makes the transformed angular Ito drift positive; it does NOT
    prevent boundary attainment when `sigma^2 / 4 < a < sigma^2 / 2`.
    """
    if a < 0.0 or b < 0.0 or sigma < 0.0:
        raise ValueError("Parameters a, b, sigma must be non-negative.")
    if sigma == 0.0:
        return {"zero_boundary": "deterministic", "one_boundary": "deterministic"}
    s2 = sigma * sigma

    def _side(rate: float) -> str:
        if rate == 0.0:
            return "absorbing_exit"
        if 2.0 * rate >= s2 - 1e-12:
            return "entrance_non_attainable"
        return "regular_reflecting"

    return {"zero_boundary": _side(a), "one_boundary": _side(b)}


def stationary_beta_parameters(a: float, b: float, sigma: float) -> tuple[float, float]:
    """Return stationary Beta(2a/sigma^2, 2b/sigma^2) shape parameters when a, b, sigma > 0."""
    if a <= 0.0 or b <= 0.0 or sigma <= 0.0:
        raise ValueError("Stationary Beta law requires strictly positive a, b, sigma.")
    s2 = sigma * sigma
    return 2.0 * a / s2, 2.0 * b / s2


def exact_jacobi_first_four_moments(
    k0: float,
    a: float,
    b: float,
    sigma: float,
    t: float,
) -> tuple[float, float, float, float]:
    """Exact conditional moments E[K_t^n | K_0 = k0] (n = 1..4) via 5x5 polynomial generator."""
    if not (0.0 <= k0 <= 1.0) or a < 0.0 or b < 0.0 or sigma < 0.0 or t < 0.0:
        raise ValueError("Invalid Jacobi state or parameter domain.")
    gen = np.zeros((5, 5), dtype=np.float64)
    s2 = sigma * sigma
    for n in range(1, 5):
        gen[n, n - 1] = n * a + 0.5 * n * (n - 1) * s2
        gen[n, n] = -(n * (a + b) + 0.5 * n * (n - 1) * s2)
    init_poly = np.array([1.0, k0, k0**2, k0**3, k0**4], dtype=np.float64)
    mom = expm(gen * t) @ init_poly
    return float(mom[1]), float(mom[2]), float(mom[3]), float(mom[4])


def solve_fokker_planck_chang_cooper(
    a: float,
    b: float,
    sigma: float,
    t_final: float,
    k0_mean: float = 0.35,
    k0_conc: float = 40.0,
    n_grid: int = 400,
    n_steps: int = 800,
) -> dict[str, Any]:
    """Strictly positivity-preserving, mass-conserving Chang-Cooper (1970) implicit finite-volume
    Fokker-Planck solver valid across both entrance (`2a, 2b >= sigma^2`) and regular (`0 < 2a, 2b < sigma^2`)
    zero-flux Jacobi regimes.
    """
    if a <= 0.0 or b <= 0.0 or sigma <= 0.0 or t_final <= 0.0:
        raise ValueError("Chang-Cooper zero-flux PDE solver requires a > 0, b > 0, sigma > 0, t_final > 0.")
    edges = np.linspace(0.0, 1.0, n_grid + 1)
    dk = 1.0 / n_grid
    centers = 0.5 * (edges[:-1] + edges[1:])
    dt = t_final / n_steps
    s2 = sigma * sigma

    a0 = max(1.5, k0_mean * k0_conc)
    b0 = max(1.5, (1.0 - k0_mean) * k0_conc)
    p = sp_beta.pdf(centers, a0, b0)
    p = p / (np.sum(p) * dk)

    kf = edges[1:-1]
    D_f = np.maximum(0.5 * s2 * kf * (1.0 - kf), 1e-15)
    u_eff_f = (a - 0.5 * s2) - (a + b - s2) * kf
    w = np.clip(-u_eff_f * dk / D_f, -50.0, 50.0)
    w_safe = np.where(np.abs(w) < 1e-4, 1.0, w)
    delta_cc = np.where(
        np.abs(w) < 1e-4,
        0.5 - w / 12.0 + (w**3) / 720.0,
        (1.0 / w_safe) - (1.0 / np.expm1(w_safe)),
    )
    delta_cc = np.clip(delta_cc, 0.0, 1.0)

    F_plus = u_eff_f * delta_cc + D_f / dk
    F_minus = -u_eff_f * (1.0 - delta_cc) + D_f / dk

    main_diag = np.ones(n_grid, dtype=np.float64)
    upper_diag = np.zeros(n_grid - 1, dtype=np.float64)
    lower_diag = np.zeros(n_grid - 1, dtype=np.float64)
    main_diag[:-1] += (dt / dk) * F_plus
    upper_diag[:] -= (dt / dk) * F_minus
    lower_diag[:] -= (dt / dk) * F_plus
    main_diag[1:] += (dt / dk) * F_minus

    ab = np.zeros((3, n_grid), dtype=np.float64)
    ab[0, 1:] = upper_diag
    ab[1, :] = main_diag
    ab[2, :-1] = lower_diag

    for _ in range(n_steps):
        p = solve_banded((1, 1), ab, p)

    return {
        "centers": centers,
        "density": p,
        "dk": dk,
        "min_density": float(np.min(p)),
        "conserved_mass": float(np.sum(p) * dk),
        "pde_m1": float(np.sum(centers * p) * dk),
        "pde_m2": float(np.sum((centers**2) * p) * dk),
    }


def step_implicit_lamperti_entrance(
    k_curr: np.ndarray,
    a: float,
    b: float,
    sigma: float,
    dt: float,
    dW: np.ndarray,
) -> np.ndarray:
    """Implicit-Lamperti Newton step on Z = 2*arcsin(sqrt(K)), strictly restricted to the true
    Feller non-attainment entrance domain `2a >= sigma^2` and `2b >= sigma^2` (plus `sigma == 0`).
    """
    k_arr = np.clip(np.asarray(k_curr, dtype=np.float64), 0.0, 1.0)
    if a < 0.0 or b < 0.0 or sigma < 0.0 or dt <= 0.0:
        raise ValueError("Require a >= 0, b >= 0, sigma >= 0, dt > 0.")
    if sigma == 0.0:
        kap = a + b
        return np.clip((a / kap) + (k_arr - a / kap) * np.exp(-kap * dt), 0.0, 1.0) if kap > 0.0 else k_arr

    s2 = sigma * sigma
    if (2.0 * a < s2 - 1e-12) or (2.0 * b < s2 - 1e-12):
        raise ValueError(
            f"Implicit-Lamperti Newton solver is valid only on the Feller entrance domain "
            f"2a >= sigma^2 and 2b >= sigma^2; got 2a={2.0 * a:.6g}, 2b={2.0 * b:.6g}, sigma^2={s2:.6g}."
        )

    c0 = a - 0.25 * s2
    c1 = b - 0.25 * s2
    k_safe = np.clip(k_arr, 1e-14, 1.0 - 1e-14)
    z_curr = 2.0 * np.arcsin(np.sqrt(k_safe))
    rhs = z_curr + sigma * dW

    z_asymp_0 = 0.5 * (rhs + np.sqrt(rhs * rhs + 8.0 * max(c0, 1e-12) * dt))
    w_pi = np.pi - rhs
    z_asymp_pi = np.pi - 0.5 * (w_pi + np.sqrt(w_pi * w_pi + 8.0 * max(c1, 1e-12) * dt))
    z = np.where(rhs <= 0.05, z_asymp_0, np.where(rhs >= np.pi - 0.05, z_asymp_pi, rhs))
    z = np.clip(z, 1e-12, np.pi - 1e-12)

    for _ in range(10):
        hz = 0.5 * z
        s, c = np.sin(hz), np.cos(hz)
        f_val = z - dt * (c0 * (c / s) - c1 * (s / c)) - rhs
        df_val = 1.0 + 0.5 * dt * (c0 / (s * s) + c1 / (c * c))
        z_cand = z - f_val / df_val
        z = np.where((z_cand > 0.0) & (z_cand < np.pi), z_cand, np.where(z_cand <= 0.0, 0.5 * z, 0.5 * (z + np.pi)))
    return np.clip(np.sin(0.5 * z) ** 2, 0.0, 1.0)


def step_feller_consistent_lamperti_jacobi(
    k_curr: np.ndarray,
    a: float,
    b: float,
    sigma: float,
    dt: float,
    dW: np.ndarray,
    *,
    allow_approximate_regular_reflection: bool = False,
) -> np.ndarray:
    """Integrate one step of the Jacobi SDE:
      - Deterministic ODE (`sigma == 0`): exact exponential flow.
      - Feller entrance domain (`2a >= sigma^2` and `2b >= sigma^2`): exact implicit-Lamperti Newton step.
      - Absorbing exit boundaries (`a == 0` or `b == 0`): Strang drift-Milstein step with exact absorption.
      - Regular attainable boundaries (`0 < 2a < sigma^2` or `0 < 2b < sigma^2` with `a, b > 0`): raises
        `ValueError` by default unless `allow_approximate_regular_reflection=True` (for distribution evolution
        in regular regimes, use `solve_fokker_planck_chang_cooper` instead of unreflected Lamperti steps).
    """
    k_arr = np.clip(np.asarray(k_curr, dtype=np.float64), 0.0, 1.0)
    if sigma == 0.0:
        return step_implicit_lamperti_entrance(k_arr, a, b, 0.0, dt, dW)

    s2 = sigma * sigma
    if (2.0 * a >= s2 - 1e-12) and (2.0 * b >= s2 - 1e-12):
        return step_implicit_lamperti_entrance(k_arr, a, b, sigma, dt, dW)

    if (a > 0.0 and 2.0 * a < s2 - 1e-12) or (b > 0.0 and 2.0 * b < s2 - 1e-12):
        if not allow_approximate_regular_reflection and a > 0.0 and b > 0.0:
            raise ValueError(
                f"Regular attainable Jacobi boundary detected (2a={2.0 * a:.6g}, 2b={2.0 * b:.6g}, sigma^2={s2:.6g}). "
                f"Use `solve_fokker_planck_chang_cooper` for exact zero-flux density evolution or pass "
                f"`allow_approximate_regular_reflection=True` for approximate split-Milstein reflection."
            )

    abs_zero = (a == 0.0) & (k_arr <= 1e-15)
    abs_one = (b == 0.0) & (k_arr >= 1.0 - 1e-15)
    kap = a + b
    h_dt = 0.5 * dt
    k_h = (a / kap) + (k_arr - a / kap) * np.exp(-kap * h_dt) if kap > 1e-12 else k_arr.copy()
    k_pos = np.clip(k_h, 0.0, 1.0)
    k_diff = k_pos + sigma * np.sqrt(k_pos * (1.0 - k_pos)) * dW + 0.25 * s2 * (1.0 - 2.0 * k_pos) * (dW * dW - dt)

    k_diff = np.where(k_diff <= 0.0, 0.0 if a == 0.0 else -k_diff, k_diff)
    k_diff = np.where(k_diff >= 1.0, 1.0 if b == 0.0 else 2.0 - k_diff, k_diff)
    k_diff = np.clip(k_diff, 0.0, 1.0)
    k_next = (a / kap) + (k_diff - a / kap) * np.exp(-kap * h_dt) if kap > 1e-12 else k_diff
    if a == 0.0:
        k_next = np.where(abs_zero | (k_diff <= 0.0), 0.0, k_next)
    if b == 0.0:
        k_next = np.where(abs_one | (k_diff >= 1.0), 1.0, k_next)
    return np.clip(k_next, 0.0, 1.0)


def compute_nested_mc_variance(
    nested_matrix: np.ndarray,
    mcmc_ess_bulk: float | None = None,
) -> dict[str, Any]:
    """Unbiased two-stage nested ANOVA variance and MCSE decomposition for an [S_outer, M_inner]
    simulation array, accounting for estimand-specific MCMC autocorrelation via min(S_outer, ESS_bulk).
    """
    arr = np.asarray(nested_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("nested_matrix must be 2D with S_outer >= 2 and M_inner >= 2.")
    s_outer, m_inner = arr.shape
    draw_means = np.mean(arr, axis=1)
    within_vars = np.var(arr, axis=1, ddof=1)
    mean_within_var = float(np.mean(within_vars))
    raw_between_var = float(np.var(draw_means, ddof=1))
    epistemic_var = max(raw_between_var - mean_within_var / m_inner, 0.0)

    n_eff = float(s_outer) if mcmc_ess_bulk is None else min(float(s_outer), float(mcmc_ess_bulk))
    inner_mcse = float(np.sqrt(mean_within_var / (s_outer * m_inner)))
    nested_mcse = float(np.sqrt(epistemic_var / max(n_eff, 1.0) + mean_within_var / (s_outer * m_inner)))
    return {
        "grand_mean": float(np.mean(draw_means)),
        "cri95": [float(np.quantile(draw_means, 0.025)), float(np.quantile(draw_means, 0.975))],
        "epistemic_sd": float(np.sqrt(epistemic_var)),
        "within_sd": float(np.sqrt(mean_within_var)),
        "effective_outer_draws": n_eff,
        "inner_simulation_mcse": inner_mcse,
        "full_nested_mcse": nested_mcse,
    }


def compute_chain_preserving_nested_mc(chain_nested_array: np.ndarray) -> dict[str, Any]:
    """Compute two-stage nested Monte Carlo variance and estimand-specific ESS directly from
    a 3D ``[n_chains, n_draws_per_chain, m_inner]`` common-random-number trajectory array.
    """
    arr3 = np.asarray(chain_nested_array, dtype=np.float64)
    if arr3.ndim != 3 or arr3.shape[0] < 2 or arr3.shape[1] < 4 or arr3.shape[2] < 2:
        raise ValueError("Require 3D array [n_chains >= 2, n_draws >= 4, m_inner >= 2].")
    chain_draw_means = np.mean(arr3, axis=2)
    ess_est = float(effective_sample_size(chain_draw_means))
    rhat_est = float(split_gelman_rubin(chain_draw_means))
    flat_nested = arr3.reshape(-1, arr3.shape[2])
    out = compute_nested_mc_variance(flat_nested, mcmc_ess_bulk=ess_est)
    out["estimand_ess_bulk"] = ess_est
    out["estimand_split_rhat"] = rhat_est
    return out
