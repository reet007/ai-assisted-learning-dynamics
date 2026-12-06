"""Hierarchical Bayesian joint psychometric observation models (Models A-F).

Implements Manuscript Equations (1)-(5) and Supplementary Equations (S1)-(S2) in
64-bit floating-point precision:
  - Eq. (1): Baseline student proficiency with student, classroom, and optional teacher blocks.
  - Eq. (2): Binary Part-2 practice response model separating active AI scaffolding from baseline skill.
  - Eq. (3): Bounded C^infinity convex probability transition for AI error x offloading interaction.
  - Eqs. (4)-(5): Three-regime ordered-hurdle Beta-Binomial discrete rubric likelihood on {0, ..., M_j}.

Posterior geometry is conditioned via centered orthonormal zero-sum Helmert item
difficulties and the unit-Jacobian classroom-student sufficient-statistic decomposition
of Gelfand, Sahu & Carlin (1995) and Papaspiliopoulos, Roberts & Skold (2007).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.scipy.special import gammaln
import numpy as np
from numpy.polynomial.hermite import hermgauss
import numpyro
import numpyro.distributions as dist
import pandas as pd
from scipy import optimize
from scipy.special import expit, gammaln as sp_gammaln

REQUIRED_COHORT_COLUMNS: frozenset[str] = frozenset(
    {
        "student_id",
        "class_id",
        "grader_id",
        "session",
        "treatment_arm",
        "problem_p2",
        "problem_p3",
        "gpa_prev",
        "score_p2",
        "rubric_max_m",
        "rubric_pts_earned",
        "score_p3",
        "actual_ai_used",
        "q_hat",
        "q_sd",
        "gpt4_acc_rate",
    }
)


@dataclass(frozen=True)
class EncodedCohortData:
    """Immutable 64-bit array container for NumPyro NUTS sampling and quadrature evaluation."""

    n_obs: int
    n_classes: int
    n_students: int
    n_graders: int
    n_items: int
    n_teachers: int
    class_idx: np.ndarray
    student_idx: np.ndarray
    student_class_idx: np.ndarray
    class_arm_idx: np.ndarray
    class_student_counts: np.ndarray
    class_to_teacher_idx: np.ndarray
    obs_teacher_idx: np.ndarray
    grader_idx: np.ndarray
    item_p2_idx: np.ndarray
    item_p3_idx: np.ndarray
    arm_idx: np.ndarray
    is_ai_arm: np.ndarray
    gpa_z: np.ndarray
    gpa_miss: np.ndarray
    session_zero_based: np.ndarray
    y_p2: np.ndarray
    m_p3: np.ndarray
    M_p3: np.ndarray
    m_int_p3: np.ndarray
    M_int_p3: np.ndarray
    log_choose_int_p3: np.ndarray
    y_p3: np.ndarray
    u_used: np.ndarray
    a_acc: np.ndarray
    a_acc_centered: np.ndarray
    err_total: np.ndarray
    q_logit_loc: np.ndarray
    q_logit_sd: np.ndarray
    q_eff_gh: np.ndarray
    q_bar_stu_gh: np.ndarray
    q_bar_train_gh: float
    helmert_basis_p2: np.ndarray
    helmert_basis_p3_f: np.ndarray
    within_class_stu_basis: tuple[np.ndarray, ...]
    within_class_stu_indices: tuple[np.ndarray, ...]
    teacher_zero_sum_basis: np.ndarray


def build_zero_sum_helmert_basis(n_items: int, session_vec: np.ndarray | None = None) -> np.ndarray:
    """Construct an orthonormal float64 basis in R^{n_items x k} orthogonal to 1
    (and optionally to centered session index s(j) - mean(s) for Model F).
    """
    if n_items < 1:
        raise ValueError(f"n_items must be >= 1; got {n_items}.")
    if n_items == 1:
        return np.zeros((1, 0), dtype=np.float64)
    if session_vec is None:
        null_cols = np.ones((n_items, 1), dtype=np.float64)
    else:
        s_arr = np.asarray(session_vec, dtype=np.float64)
        if s_arr.shape != (n_items,):
            raise ValueError(f"session_vec length {s_arr.shape} must match n_items={n_items}.")
        s_centered = s_arr - float(np.mean(s_arr))
        if float(np.linalg.norm(s_centered)) < 1e-10:
            null_cols = np.ones((n_items, 1), dtype=np.float64)
        else:
            null_cols = np.column_stack([np.ones(n_items, dtype=np.float64), s_centered])
    q_full, _ = np.linalg.qr(np.column_stack([null_cols, np.eye(n_items, dtype=np.float64)]), mode="reduced")
    return q_full[:, null_cols.shape[1] :].astype(np.float64)


def ordered_hurdle_rubric_logpmf(
    m: jnp.ndarray,
    M: jnp.ndarray,
    m_int: jnp.ndarray,
    M_int: jnp.ndarray,
    log_choose_int: jnp.ndarray,
    eta: jnp.ndarray,
    c0: jnp.ndarray,
    delta_c: jnp.ndarray,
    phi_bb: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate log P(m | eta) for the three-regime ordered-hurdle Beta-Binomial PMF
    defined in Manuscript Equations (4)-(5) on support m in {0, 1, ..., M_j}.
    """
    c1 = c0 + delta_c
    log_p0 = jax.nn.log_sigmoid(c0 - eta)
    log_pM = jax.nn.log_sigmoid(eta - c1)
    log_interior_gate = (
        jax.nn.log_sigmoid(eta - c0)
        + jax.nn.log_sigmoid(c1 - eta)
        + jnp.log(-jnp.expm1(-jnp.maximum(delta_c, 1e-12)))
    )

    mu_int = jnp.clip(jax.nn.sigmoid(eta), 1e-12, 1.0 - 1e-12)
    alpha = mu_int * phi_bb
    beta = (1.0 - mu_int) * phi_bb
    log_bb = (
        log_choose_int
        + gammaln(m_int + alpha)
        + gammaln(M_int - m_int + beta)
        - gammaln(M_int + phi_bb)
        + gammaln(phi_bb)
        - gammaln(alpha)
        - gammaln(beta)
    )
    return jnp.where(m == 0, log_p0, jnp.where(m == M, log_pM, log_interior_gate + log_bb))


def ordered_hurdle_rubric_moments(
    M: jnp.ndarray,
    eta: jnp.ndarray,
    c0: jnp.ndarray,
    delta_c: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Closed-form normalized expectation E[m / M_j], zero-score probability P(m = 0),
    and full-credit probability P(m = M_j) under Manuscript Equations (4)-(5).
    """
    c1 = c0 + delta_c
    p0 = jax.nn.sigmoid(c0 - eta)
    pM = jax.nn.sigmoid(eta - c1)
    p_int = jnp.clip(jax.nn.sigmoid(eta - c0) - pM, 0.0, 1.0)
    mu_int = jax.nn.sigmoid(eta)
    expected_m = pM * M + p_int * (1.0 + (M - 2.0) * mu_int)
    return expected_m / M, p0, pM


def apply_formulation_I_convex_error_transition(
    eta_pre: jnp.ndarray,
    signed_shock: jnp.ndarray,
    eps: float = 1e-6,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate the smooth C^infinity bounded convex transition of Manuscript Equation (3)."""
    k_pre = jnp.clip(jax.nn.sigmoid(eta_pre), 1e-12, 1.0 - 1e-12)
    abs_s = jnp.sqrt(signed_shock * signed_shock + eps * eps)
    s_pos = jnp.clip(0.5 * (abs_s + signed_shock), 0.0, 0.999)
    s_neg = jnp.clip(0.5 * (abs_s - signed_shock), 0.0, 0.999)
    k_plus = jnp.clip(k_pre * (1.0 - s_pos) + (1.0 - k_pre) * s_neg, 1e-12, 1.0 - 1e-12)
    theta_plus = jnp.log(k_plus) - jnp.log1p(-k_plus)
    return k_plus, theta_plus


def encode_cohort_for_numpyro(df: pd.DataFrame, train_anchor: pd.DataFrame | None = None) -> EncodedCohortData:
    """Validate and encode a matched item-pair DataFrame into 64-bit NumPyro design arrays."""
    missing_cols = sorted(REQUIRED_COHORT_COLUMNS - set(df.columns))
    if missing_cols:
        raise KeyError(f"Cohort DataFrame is missing required columns: {missing_cols}")
    if df.empty:
        raise ValueError("Cannot encode an empty cohort DataFrame.")

    ref = df if train_anchor is None else train_anchor
    gpa_mean = float(ref["gpa_prev"].mean())
    gpa_sd = max(float(ref["gpa_prev"].std()), 1e-6)
    a_mean = float(ref["gpt4_acc_rate"].mean())

    cls_vocab = sorted(df["class_id"].astype(str).unique())
    stu_vocab = sorted(df["student_id"].unique())
    grd_vocab = sorted(ref["grader_id"].dropna().astype(str).unique())
    it2_vocab = sorted(ref["problem_p2"].astype(str).unique())
    it3_vocab = sorted(ref["problem_p3"].astype(str).unique())

    cls_map = {c: i for i, c in enumerate(cls_vocab)}
    stu_map = {s: i for i, s in enumerate(stu_vocab)}
    grd_map = {g: i for i, g in enumerate(grd_vocab)}
    it2_map = {p: i for i, p in enumerate(it2_vocab)}
    it3_map = {p: i for i, p in enumerate(it3_vocab)}
    arm_map = {"control": 0, "vanilla": 1, "augmented": 2}

    class_idx = np.array([cls_map[str(c)] for c in df["class_id"]], dtype=np.int32)
    stu_idx = np.array([stu_map[s] for s in df["student_id"]], dtype=np.int32)
    arm_idx = np.array([arm_map[str(a)] for a in df["treatment_arm"]], dtype=np.int32)

    stu_cls_df = df[["student_id", "class_id"]].drop_duplicates("student_id")
    stu_cls_map = {stu_map[r["student_id"]]: cls_map[str(r["class_id"])] for _, r in stu_cls_df.iterrows()}
    student_class_idx = np.array([stu_cls_map[i] for i in range(len(stu_vocab))], dtype=np.int32)
    class_student_counts = np.maximum(np.bincount(student_class_idx, minlength=len(cls_vocab)), 1).astype(np.float64)

    cls_arm_df = df[["class_id", "treatment_arm"]].drop_duplicates("class_id")
    cls_arm_map = {cls_map[str(r["class_id"])]: arm_map[str(r["treatment_arm"])] for _, r in cls_arm_df.iterrows()}
    class_arm_idx = np.array([cls_arm_map[c] for c in range(len(cls_vocab))], dtype=np.int32)

    tch_col = "teacher_id" if "teacher_id" in df.columns else ("teacher" if "teacher" in df.columns else None)
    if tch_col is not None:
        tch_vocab = sorted(df[tch_col].astype(str).unique())
        tch_map = {t: i for i, t in enumerate(tch_vocab)}
        cls_tch_df = df[["class_id", tch_col]].drop_duplicates("class_id")
        cls_tch_map = {cls_map[str(r["class_id"])]: tch_map[str(r[tch_col])] for _, r in cls_tch_df.iterrows()}
        class_to_teacher_idx = np.array([cls_tch_map[c] for c in range(len(cls_vocab))], dtype=np.int32)
    else:
        tch_vocab = list(cls_vocab)
        class_to_teacher_idx = np.arange(len(cls_vocab), dtype=np.int32)
    obs_teacher_idx = class_to_teacher_idx[class_idx]

    within_bases: list[np.ndarray] = []
    within_indices: list[np.ndarray] = []
    for c in range(len(cls_vocab)):
        idx_c = np.where(student_class_idx == c)[0].astype(np.int32)
        within_indices.append(idx_c)
        within_bases.append(build_zero_sum_helmert_basis(len(idx_c)))

    u_used = df["actual_ai_used"].to_numpy(dtype=np.int32)
    q_clip = np.clip(df["q_hat"].fillna(0.5).to_numpy(dtype=np.float64), 0.01, 0.99)
    q_loc = np.where(u_used == 1, np.log(q_clip / (1.0 - q_clip)), 0.0).astype(np.float64)
    q_sd = np.where(u_used == 1, np.clip(df["q_sd"].fillna(0.12).to_numpy(dtype=np.float64), 0.02, 0.60), 0.0).astype(np.float64)

    gh_x, gh_w = hermgauss(10)
    gh_z = (np.sqrt(2.0) * gh_x)[None, :]
    gh_wn = (gh_w / np.sqrt(np.pi))[None, :]
    q_gh = np.where(u_used == 1, np.sum(gh_wn * expit(q_loc[:, None] + q_sd[:, None] * gh_z), axis=1), 0.0).astype(np.float64)

    stu_counts = np.maximum(np.bincount(stu_idx, minlength=len(stu_vocab)), 1)
    stu_sums = np.bincount(stu_idx, weights=q_gh, minlength=len(stu_vocab))
    q_bar_stu = (stu_sums / stu_counts)[stu_idx].astype(np.float64)

    m_p3 = df["rubric_pts_earned"].to_numpy(dtype=np.int32)
    M_p3 = df["rubric_max_m"].to_numpy(dtype=np.int32)
    M_int = np.maximum(M_p3 - 2, 1).astype(np.int32)
    m_int = np.clip(m_p3 - 1, 0, M_int).astype(np.int32)
    lc_int = (sp_gammaln(M_int + 1.0) - sp_gammaln(m_int + 1.0) - sp_gammaln(M_int - m_int + 1.0)).astype(np.float64)

    a_acc = df["gpt4_acc_rate"].to_numpy(dtype=np.float64)
    it3_sess_df = ref.groupby("problem_p3")["session"].first().reindex(it3_vocab)
    sess_vec_items = it3_sess_df.fillna(1.0).to_numpy(dtype=np.float64)

    return EncodedCohortData(
        n_obs=len(df),
        n_classes=len(cls_vocab),
        n_students=len(stu_vocab),
        n_graders=max(len(grd_vocab), 1),
        n_items=len(it3_vocab),
        n_teachers=len(tch_vocab),
        class_idx=class_idx,
        student_idx=stu_idx,
        student_class_idx=student_class_idx,
        class_arm_idx=class_arm_idx,
        class_student_counts=class_student_counts,
        class_to_teacher_idx=class_to_teacher_idx,
        obs_teacher_idx=obs_teacher_idx,
        grader_idx=np.array([grd_map.get(str(g), -1) for g in df["grader_id"]], dtype=np.int32),
        item_p2_idx=np.array([it2_map[str(p)] for p in df["problem_p2"]], dtype=np.int32),
        item_p3_idx=np.array([it3_map[str(p)] for p in df["problem_p3"]], dtype=np.int32),
        arm_idx=arm_idx,
        is_ai_arm=(arm_idx > 0).astype(np.float64),
        gpa_z=((df["gpa_prev"].fillna(gpa_mean).to_numpy(dtype=np.float64) - gpa_mean) / gpa_sd),
        gpa_miss=df["gpa_prev"].isna().to_numpy(dtype=np.float64),
        session_zero_based=(df["session"].to_numpy(dtype=np.float64) - 1.0),
        y_p2=df["score_p2"].to_numpy(dtype=np.int32),
        m_p3=m_p3,
        M_p3=M_p3,
        m_int_p3=m_int,
        M_int_p3=M_int,
        log_choose_int_p3=lc_int,
        y_p3=df["score_p3"].to_numpy(dtype=np.float64),
        u_used=u_used,
        a_acc=a_acc,
        a_acc_centered=(a_acc - a_mean).astype(np.float64),
        err_total=np.clip(1.0 - a_acc, 0.0, 1.0).astype(np.float64),
        q_logit_loc=q_loc,
        q_logit_sd=q_sd,
        q_eff_gh=q_gh,
        q_bar_stu_gh=q_bar_stu,
        q_bar_train_gh=float(np.mean(q_gh[arm_idx > 0])) if np.any(arm_idx > 0) else 0.0,
        helmert_basis_p2=build_zero_sum_helmert_basis(len(it2_vocab)),
        helmert_basis_p3_f=build_zero_sum_helmert_basis(len(it3_vocab), session_vec=sess_vec_items),
        within_class_stu_basis=tuple(within_bases),
        within_class_stu_indices=tuple(within_indices),
        teacher_zero_sum_basis=build_zero_sum_helmert_basis(len(tch_vocab)),
    )


def hierarchical_offloading_model(
    data: EncodedCohortData,
    model_name: str = "Model_E",
    teacher_mode: str = "none",
    teacher_fe_sd: float = 1.5,
) -> None:
    """NumPyro generative model for Models A-F (Supplementary Table S1).

    Parameters
    ----------
    data:
        Pre-encoded 64-bit cohort arrays from :func:`encode_cohort_for_numpyro`.
    model_name:
        Model tier in ``{"Model_A", "Model_B", "Model_C", "Model_D", "Model_E", "Model_F"}``.
    teacher_mode:
        ``"none"`` for exchangeable classrooms (primary specification), ``"fixed_zero_sum"``
        for zero-sum teacher fixed effects nested over classrooms, or ``"random_nested"``
        for hierarchical teacher random intercepts nested over classrooms.
    teacher_fe_sd:
        Prior standard deviation on orthonormal teacher fixed-effect coordinates.
    """
    if model_name not in ("Model_A", "Model_B", "Model_C", "Model_D", "Model_E", "Model_F"):
        raise ValueError(f"Unsupported model_name: {model_name}")
    if teacher_mode not in ("none", "fixed_zero_sum", "random_nested"):
        raise ValueError(f"Unsupported teacher_mode: {teacher_mode}")

    mu_0 = numpyro.sample("mu_0", dist.Normal(-0.80, 1.00))
    beta_gpa = numpyro.sample("beta_gpa", dist.Normal(0.65, 0.70))
    beta_miss = numpyro.sample("beta_miss", dist.Normal(0.0, 0.50))
    beta_sess = numpyro.sample("beta_sess", dist.Normal(0.0, 0.35)) if model_name == "Model_F" else jnp.asarray(0.0)

    sigma_class = numpyro.sample("sigma_class", dist.HalfNormal(0.65))
    sigma_stu = numpyro.sample("sigma_stu", dist.HalfNormal(0.65))
    sigma_grader = numpyro.sample("sigma_grader", dist.HalfNormal(0.30))
    z_grader = numpyro.sample("z_grader", dist.Normal(0.0, 1.0).expand([data.n_graders]))

    if teacher_mode == "none" or data.n_teachers <= 1:
        eta_teacher_cls = jnp.zeros(data.n_classes, dtype=jnp.float64)
    elif teacher_mode == "fixed_zero_sum":
        Qt = jnp.asarray(data.teacher_zero_sum_basis)
        c_tch = numpyro.sample("c_teacher_fe", dist.Normal(0.0, teacher_fe_sd).expand([Qt.shape[1]]))
        eta_tch = numpyro.deterministic("eta_teacher", Qt @ c_tch)
        eta_teacher_cls = eta_tch[jnp.asarray(data.class_to_teacher_idx)]
    else:
        sigma_teacher = numpyro.sample("sigma_teacher", dist.HalfNormal(0.50))
        z_tch = numpyro.sample("z_teacher", dist.Normal(0.0, 1.0).expand([data.n_teachers]))
        eta_tch = numpyro.deterministic("eta_teacher", sigma_teacher * z_tch)
        eta_teacher_cls = eta_tch[jnp.asarray(data.class_to_teacher_idx)]

    # Unit-Jacobian classroom-student sufficient-statistic decomposition:
    # S_c = zeta_c + mean_{i in c}(u_i) ~ Normal(0, sqrt(sigma_class^2 + sigma_stu^2 / n_c))
    n_c = jnp.asarray(data.class_student_counts)
    var_S_c = sigma_class**2 + (sigma_stu**2) / n_c
    sd_S_c = jnp.sqrt(var_S_c)
    S_c = numpyro.sample("S_class_total", dist.Normal(0.0, sd_S_c))
    w_split = numpyro.sample("w_class_split", dist.Normal(0.0, 1.0).expand([data.n_classes]))
    cond_mean_zeta = ((sigma_class**2) / var_S_c) * S_c
    cond_sd_zeta = (sigma_class * sigma_stu) / jnp.sqrt(n_c * var_S_c)
    zeta_class = numpyro.deterministic("zeta_class", cond_mean_zeta + cond_sd_zeta * w_split)
    u_bar_class = S_c - zeta_class

    n_perp = data.n_students - data.n_classes
    z_stu_perp = numpyro.sample("z_stu_perp", dist.Normal(0.0, 1.0).expand([max(n_perp, 1)]))
    u_stu = jnp.zeros(data.n_students, dtype=jnp.float64)
    offset = 0
    for c_idx in range(data.n_classes):
        idx_c = data.within_class_stu_indices[c_idx]
        H_c = data.within_class_stu_basis[c_idx]
        k_c = H_c.shape[1]
        if k_c > 0:
            dev_c = jnp.asarray(H_c) @ (sigma_stu * z_stu_perp[offset : offset + k_c])
            offset += k_c
        else:
            dev_c = jnp.zeros(len(idx_c), dtype=jnp.float64)
        u_stu = u_stu.at[jnp.asarray(idx_c)].set(u_bar_class[c_idx] + dev_c)

    # Centered orthonormal Helmert item difficulties avoid strong-data funnels (n_j ~ 195)
    H_p2 = jnp.asarray(data.helmert_basis_p2)
    sigma_b2 = numpyro.sample("sigma_b2", dist.HalfNormal(1.00))
    c_b2 = numpyro.sample("c_b2", dist.Normal(0.0, sigma_b2).expand([H_p2.shape[1]]))
    b_prac = numpyro.deterministic("b_prac", H_p2 @ c_b2)

    H_p3 = jnp.asarray(data.helmert_basis_p3_f if model_name == "Model_F" else data.helmert_basis_p2)
    sigma_b3 = numpyro.sample("sigma_b3", dist.HalfNormal(1.00))
    c_b3 = numpyro.sample("c_b3", dist.Normal(0.0, sigma_b3).expand([H_p3.shape[1]]))
    b_exam = numpyro.deterministic("b_exam", H_p3 @ c_b3)

    gr_vec = sigma_grader * z_grader
    gr_obs = jnp.where(data.grader_idx >= 0, gr_vec[jnp.maximum(data.grader_idx, 0)], 0.0)

    # Manuscript Eq. (1): Baseline student proficiency
    theta = (
        mu_0
        + eta_teacher_cls[data.class_idx]
        + beta_gpa * jnp.asarray(data.gpa_z)
        + beta_miss * jnp.asarray(data.gpa_miss)
        + beta_sess * jnp.asarray(data.session_zero_based)
        + zeta_class[data.class_idx]
        + u_stu[data.student_idx]
    )

    gamma_base = numpyro.sample("gamma_base", dist.Normal(0.0, 1.50))
    gamma_tutor = numpyro.sample("gamma_tutor", dist.Normal(0.0, 1.75))
    arm_j = jnp.asarray(data.arm_idx)
    g_arm = jnp.where(arm_j == 1, gamma_base, jnp.where(arm_j == 2, gamma_tutor, 0.0))

    # Manuscript Eq. (2): Binary Part-2 practice response likelihood
    if model_name == "Model_A":
        eta_p2 = theta - b_prac[data.item_p2_idx] + gr_obs + g_arm
    else:
        gamma_base_u0 = numpyro.sample("gamma_base_u0", dist.Normal(0.0, 1.25))
        gamma_tutor_u0 = numpyro.sample("gamma_tutor_u0", dist.Normal(0.0, 1.25))
        gamma_acc = numpyro.sample("gamma_acc", dist.Normal(0.0, 0.875))
        g_u0 = jnp.where(arm_j == 1, gamma_base_u0, jnp.where(arm_j == 2, gamma_tutor_u0, 0.0))
        u_f = jnp.asarray(data.u_used, dtype=jnp.float64)
        eta_p2 = theta - b_prac[data.item_p2_idx] + gr_obs + (1.0 - u_f) * g_u0 + u_f * (g_arm + gamma_acc * jnp.asarray(data.a_acc_centered))

    numpyro.sample("obs_p2", dist.Bernoulli(logits=eta_p2), obs=jnp.asarray(data.y_p2))

    delta_0 = numpyro.sample("delta_0", dist.Normal(0.0, 0.80))
    tau_base = numpyro.sample("tau_base", dist.Normal(0.0, 0.80)) if model_name in ("Model_C", "Model_D", "Model_E", "Model_F") else jnp.asarray(0.0)
    tau_tutor = numpyro.sample("tau_tutor", dist.Normal(0.0, 0.80)) if model_name in ("Model_C", "Model_D", "Model_E", "Model_F") else jnp.asarray(0.0)
    beta_between = numpyro.sample("beta_between", dist.Normal(0.0, 0.80)) if model_name in ("Model_D", "Model_F") else jnp.asarray(0.0)
    beta_within = numpyro.sample("beta_within", dist.Normal(0.0, 0.80)) if model_name in ("Model_D", "Model_F") else jnp.asarray(0.0)
    beta_err_tilde = numpyro.sample("beta_err_tilde", dist.Normal(0.0, 0.80)) if model_name in ("Model_E", "Model_F") else jnp.asarray(0.0)
    beta_err = numpyro.deterministic("beta_err", 0.999 * jnp.tanh(beta_err_tilde))

    c0 = numpyro.sample("hurdle_c0", dist.Normal(-0.25, 0.85))
    delta_c = numpyro.sample("hurdle_delta_c", dist.LogNormal(0.55, 0.45))
    phi_bb = numpyro.sample("phi_bb", dist.LogNormal(1.45, 0.45))

    tau_j = jnp.where(arm_j == 1, tau_base, jnp.where(arm_j == 2, tau_tutor, 0.0))
    q_eff = jnp.asarray(data.q_eff_gh)
    q_bar = jnp.asarray(data.q_bar_stu_gh)
    is_ai = jnp.asarray(data.is_ai_arm)

    eta_pre = theta + delta_0 + tau_j + is_ai * (beta_between * (q_bar - data.q_bar_train_gh) + beta_within * (q_eff - q_bar))
    if model_name in ("Model_E", "Model_F"):
        _, theta_plus = apply_formulation_I_convex_error_transition(eta_pre, beta_err * jnp.asarray(data.err_total) * q_eff)
    else:
        theta_plus = eta_pre

    # Manuscript Eqs. (4)-(5): Ordered-hurdle Beta-Binomial Part-3 rubric likelihood
    eta_p3 = theta_plus - b_exam[data.item_p3_idx] + gr_obs
    ll_p3 = ordered_hurdle_rubric_logpmf(
        jnp.asarray(data.m_p3),
        jnp.asarray(data.M_p3),
        jnp.asarray(data.m_int_p3),
        jnp.asarray(data.M_int_p3),
        jnp.asarray(data.log_choose_int_p3),
        eta_p3,
        c0,
        delta_c,
        phi_bb,
    )
    numpyro.factor("obs_p3", jnp.sum(ll_p3))


def fit_glm_ordered_hurdle_baseline(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict[str, Any]:
    """Fit a non-hierarchical penalized maximum-likelihood ordered-hurdle rubric baseline."""
    gpa_m = float(train_df["gpa_prev"].mean())
    gpa_s = max(float(train_df["gpa_prev"].std()), 1e-6)

    def _design(d: pd.DataFrame) -> np.ndarray:
        gz = (d["gpa_prev"].fillna(gpa_m).to_numpy(dtype=np.float64) - gpa_m) / gpa_s
        ib = (d["treatment_arm"] == "vanilla").to_numpy(dtype=np.float64)
        it = (d["treatment_arm"] == "augmented").to_numpy(dtype=np.float64)
        y2 = d["score_p2"].to_numpy(dtype=np.float64)
        qh = np.where(d["actual_ai_used"] == 1, d["q_hat"].fillna(0.5).to_numpy(dtype=np.float64), 0.0)
        er = (1.0 - d["gpt4_acc_rate"].to_numpy(dtype=np.float64)) * qh
        return np.column_stack([np.ones(len(d)), gz, ib, it, y2, qh, er])

    X_tr, X_ev = _design(train_df), _design(eval_df)
    p = X_tr.shape[1]
    m_tr = train_df["rubric_pts_earned"].to_numpy(dtype=np.int32)
    M_tr = train_df["rubric_max_m"].to_numpy(dtype=np.int32)
    Mi_tr = np.maximum(M_tr - 2, 1)
    mi_tr = np.clip(m_tr - 1, 0, Mi_tr)
    lc_tr = sp_gammaln(Mi_tr + 1.0) - sp_gammaln(mi_tr + 1.0) - sp_gammaln(Mi_tr - mi_tr + 1.0)

    def _loss(theta_vec: np.ndarray) -> float:
        b, c0 = theta_vec[:p], theta_vec[p]
        dc = np.exp(np.clip(theta_vec[p + 1], -4.0, 4.0))
        phi = np.exp(np.clip(theta_vec[p + 2], -3.0, 5.0))
        eta = np.clip(X_tr @ b, -12.0, 12.0)
        lp = np.asarray(
            ordered_hurdle_rubric_logpmf(
                jnp.asarray(m_tr),
                jnp.asarray(M_tr),
                jnp.asarray(mi_tr),
                jnp.asarray(Mi_tr),
                jnp.asarray(lc_tr, dtype=jnp.float64),
                jnp.asarray(eta, dtype=jnp.float64),
                jnp.asarray(c0, dtype=jnp.float64),
                jnp.asarray(dc, dtype=jnp.float64),
                jnp.asarray(phi, dtype=jnp.float64),
            ),
            dtype=np.float64,
        )
        return -float(np.sum(lp)) + 1e-3 * float(np.sum(b[1:] ** 2))

    init = np.zeros(p + 3)
    init[p], init[p + 1], init[p + 2] = -0.25, 0.55, 1.45
    opt = optimize.minimize(_loss, init, method="BFGS", options={"maxiter": 200})
    ph = opt.x
    eta_ev = jnp.asarray(np.clip(X_ev @ ph[:p], -12.0, 12.0), dtype=jnp.float64)
    m_ev = jnp.asarray(eval_df["rubric_pts_earned"].to_numpy(dtype=np.int32))
    M_ev = jnp.asarray(eval_df["rubric_max_m"].to_numpy(dtype=np.int32))
    Mi_ev = jnp.maximum(M_ev - 2, 1)
    mi_ev = jnp.clip(m_ev - 1, 0, Mi_ev)
    lc_ev = jnp.asarray(
        sp_gammaln(np.asarray(Mi_ev) + 1.0) - sp_gammaln(np.asarray(mi_ev) + 1.0) - sp_gammaln(np.asarray(Mi_ev - mi_ev) + 1.0),
        dtype=jnp.float64,
    )
    c0_h = jnp.asarray(ph[p], dtype=jnp.float64)
    dc_h = jnp.asarray(np.exp(np.clip(ph[p + 1], -4.0, 4.0)), dtype=jnp.float64)
    phi_h = jnp.asarray(np.exp(np.clip(ph[p + 2], -3.0, 5.0)), dtype=jnp.float64)

    lp_ev = np.asarray(ordered_hurdle_rubric_logpmf(m_ev, M_ev, mi_ev, Mi_ev, lc_ev, eta_ev, c0_h, dc_h, phi_h), dtype=np.float64)
    ey_ev, _, _ = ordered_hurdle_rubric_moments(M_ev, eta_ev, c0_h, dc_h)
    y_true = eval_df["score_p3"].to_numpy(dtype=np.float64)
    return {
        "elpd_total": float(np.sum(lp_ev)),
        "rmse": float(np.sqrt(np.mean((np.asarray(ey_ev) - y_true) ** 2))),
    }
