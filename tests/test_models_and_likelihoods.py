"""Unit and mathematical verification tests for hierarchical Bayesian models and rubric likelihoods."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

from src.datasets import generate_synthetic_cluster_rct
from src.inference import run_nuts_calibration
from src.models import (
    apply_formulation_I_convex_error_transition,
    build_zero_sum_helmert_basis,
    encode_cohort_for_numpyro,
    fit_glm_ordered_hurdle_baseline,
    ordered_hurdle_rubric_logpmf,
    ordered_hurdle_rubric_moments,
)


def test_helmert_zero_sum_and_orthonormality() -> None:
    H = build_zero_sum_helmert_basis(48)
    assert H.shape == (48, 47)
    np.testing.assert_allclose(np.sum(H, axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(H.T @ H, np.eye(47), atol=1e-5)

    sess = np.repeat([1.0, 2.0, 3.0, 4.0], 12)
    H_s = build_zero_sum_helmert_basis(48, session_vec=sess)
    assert H_s.shape == (48, 46)
    np.testing.assert_allclose(H_s.T @ (sess - np.mean(sess)), 0.0, atol=1e-5)


def test_ordered_hurdle_pmf_normalization_and_moments() -> None:
    c0 = jnp.asarray(-1.35, dtype=jnp.float32)
    dc = jnp.asarray(2.45, dtype=jnp.float32)
    phi = jnp.asarray(3.80, dtype=jnp.float32)

    for M_val in (6, 7, 8, 9, 10, 12):
        m_support = jnp.arange(0, M_val + 1, dtype=jnp.int32)
        M_arr = jnp.full_like(m_support, M_val)
        Mi = jnp.maximum(M_arr - 2, 1)
        mi = jnp.clip(m_support - 1, 0, Mi)
        lc = jnp.asarray(
            gammaln(np.asarray(Mi) + 1.0) - gammaln(np.asarray(mi) + 1.0) - gammaln(np.asarray(Mi - mi) + 1.0),
            dtype=jnp.float32,
        )

        for eta_v in (-3.5, -1.0, 0.0, 1.2, 3.5):
            eta_arr = jnp.full_like(m_support, eta_v, dtype=jnp.float32)
            lp = np.asarray(ordered_hurdle_rubric_logpmf(m_support, M_arr, mi, Mi, lc, eta_arr, c0, dc, phi), dtype=np.float64)
            probs = np.exp(lp)
            assert abs(np.sum(probs) - 1.0) < 2e-6

            ey, p0, pM = ordered_hurdle_rubric_moments(jnp.asarray(M_val, dtype=jnp.float32), jnp.asarray(eta_v, dtype=jnp.float32), c0, dc)
            num_ey = float(np.sum(probs * (np.arange(M_val + 1) / M_val)))
            assert abs(float(ey) - num_ey) < 2e-6
            assert abs(float(p0) - probs[0]) < 2e-6
            assert abs(float(pM) - probs[-1]) < 2e-6


def test_delta0_c0_interior_identification_breaks_shift_invariance() -> None:
    M = jnp.asarray(10.0, dtype=jnp.float32)
    eta = jnp.asarray(-0.2, dtype=jnp.float32)
    c0 = jnp.asarray(-1.4, dtype=jnp.float32)
    dc = jnp.asarray(2.5, dtype=jnp.float32)

    ey_base, p0_base, pM_base = ordered_hurdle_rubric_moments(M, eta, c0, dc)
    # Shift both eta and c0 by +0.5 -> boundaries stay identical, but expected score strictly increases!
    ey_shift, p0_shift, pM_shift = ordered_hurdle_rubric_moments(M, eta + 0.5, c0 + 0.5, dc)
    assert abs(float(p0_base - p0_shift)) < 1e-6
    assert abs(float(pM_base - pM_shift)) < 1e-6
    assert float(ey_shift) > float(ey_base) + 0.02


def test_formulation_I_convex_bounds_and_glm_baseline() -> None:
    eta = jnp.linspace(-5.0, 5.0, 25)
    for shock in (-0.6, 0.0, 0.6):
        k_plus, th_plus = apply_formulation_I_convex_error_transition(eta, jnp.full_like(eta, shock))
        assert bool(jnp.all((k_plus > 0.0) & (k_plus < 1.0)))
        assert bool(jnp.all(jnp.isfinite(th_plus)))

    df = generate_synthetic_cluster_rct(n_classrooms_per_arm=2, students_per_classroom=6, n_items=8, seed=42)
    enc = encode_cohort_for_numpyro(df)
    assert enc.n_obs == len(df)
    res = fit_glm_ordered_hurdle_baseline(df.iloc[:200], df.iloc[200:])
    assert np.isfinite(res["elpd_total"]) and 0.05 < res["rmse"] < 0.60


def test_float64_orthogonal_and_teacher_sensitivity_modes() -> None:
    df = generate_synthetic_cluster_rct(n_classrooms_per_arm=2, students_per_classroom=5, n_items=6, seed=101)
    # Assign 3 multi-classroom teachers across the 6 classrooms
    cls_unique = sorted(df["class_id"].unique())
    t_map = {c: f"T_{i % 3}" for i, c in enumerate(cls_unique)}
    df["teacher_id"] = df["class_id"].map(t_map)
    enc = encode_cohort_for_numpyro(df)
    assert enc.n_teachers == 3
    assert enc.gpa_z.dtype == np.float64

    for t_mode in ("none", "fixed_zero_sum", "random_nested"):
        samples, diag = run_nuts_calibration(
            enc,
            model_name="Model_C",
            teacher_mode=t_mode,
            num_chains=1,
            num_warmup=15,
            num_samples=15,
            seed=2026,
        )
        assert samples["tau_base"].dtype == np.float64
        assert np.all(np.isfinite(samples["zeta_class"]))
        assert diag["num_divergences"] >= 0
