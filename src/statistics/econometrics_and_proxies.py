"""Cluster-robust linear estimators, Mundlak decomposition, equivalence testing, and retention tests.

Implements classroom-clustered HC1 covariance regression, correlated random-effects
(Mundlak, 1978) decomposition of between-student versus within-student conversational
offloading associations, plug-in and errors-in-variables (EIV) disattenuated two
one-sided tests (TOST), and exact within-subject paired retention t-tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf


def cluster_robust_ols(
    formula: str,
    df: pd.DataFrame,
    cluster_col: str = "class_id",
    weights: np.ndarray | None = None,
) -> tuple[Any, int, int]:
    """Fit OLS or WLS with small-sample HC1 cluster-robust covariance over ``cluster_col``."""
    if cluster_col not in df.columns:
        raise KeyError(f"Cluster column {cluster_col!r} not found in DataFrame.")
    model = smf.ols(formula, data=df) if weights is None else smf.wls(formula, data=df, weights=weights)
    used_idx = model.data.row_labels
    clusters = df.loc[used_idx, cluster_col]
    n_clusters = int(clusters.nunique())
    if n_clusters < 2:
        raise ValueError(f"Cluster-robust covariance requires >= 2 clusters; got {n_clusters}.")
    fitted = model.fit(cov_type="cluster", cov_kwds={"groups": clusters, "use_correction": True})
    return fitted, int(len(used_idx)), n_clusters


def compute_mundlak_and_tost(
    df: pd.DataFrame,
    proxy_col: str = "q_hat",
    margins_pp: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0),
    reliability_ratio: float = 0.7678,
) -> dict[str, Any]:
    """Decompose between-student and within-student offloading slopes on active AI items
    and evaluate cluster-robust TOST bounds across ``margins_pp``.
    """
    if not (0.0 < reliability_ratio <= 1.0):
        raise ValueError(f"reliability_ratio must lie in (0, 1]; got {reliability_ratio}.")
    act = df[df["actual_ai_used"] == 1].dropna(subset=[proxy_col, "score_p3", "gpa_prev"]).copy()
    if act.empty:
        raise ValueError("No active AI observations available for Mundlak decomposition.")

    act["q_bar_stu"] = act.groupby("student_id")[proxy_col].transform("mean")
    act["q_within"] = act[proxy_col] - act["q_bar_stu"]
    res, n_obs, n_cls = cluster_robust_ols(
        "score_p3 ~ q_bar_stu + q_within + gpa_prev + C(treatment_arm) + C(problem_p3)",
        act,
        cluster_col="class_id",
    )
    b_pp = 100.0 * float(res.params["q_bar_stu"])
    w_pp = 100.0 * float(res.params["q_within"])
    w_se_pp = 100.0 * float(res.bse["q_within"])
    df_c = max(n_cls - 1, 1)

    w_eiv = w_pp / reliability_ratio
    se_eiv = w_se_pp / reliability_ratio
    tost_table = []
    for m in margins_pp:
        if m <= 0.0:
            raise ValueError(f"Equivalence margin must be positive; got {m}.")
        tp1 = (w_pp - (-m)) / w_se_pp
        tp2 = (m - w_pp) / w_se_pp
        p_plug = float(max(1.0 - stats.t.cdf(tp1, df=df_c), 1.0 - stats.t.cdf(tp2, df=df_c)))

        te1 = (w_eiv - (-m)) / se_eiv
        te2 = (m - w_eiv) / se_eiv
        p_eiv = float(max(1.0 - stats.t.cdf(te1, df=df_c), 1.0 - stats.t.cdf(te2, df=df_c)))
        tost_table.append({"margin_pp": float(m), "p_tost_plugin": p_plug, "p_tost_eiv": p_eiv})

    return {
        "n_obs": n_obs,
        "n_clusters": n_cls,
        "between_pp": b_pp,
        "within_pp": w_pp,
        "within_se_pp": w_se_pp,
        "tost_eiv": tost_table,
    }


def paired_within_subject_retention_test(
    df: pd.DataFrame,
    subject_col: str,
    is_ai_col: str,
    day1_col: str,
    day7_col: str,
) -> dict[str, Any]:
    """Evaluate exact within-subject paired t-tests (df = n - 1) separating final Day-7
    unaided recall differences from Day-1-to-Day-7 assisted-to-unaided differential shifts.
    """
    d = df.dropna(subset=[subject_col, is_ai_col, day1_col, day7_col]).copy()
    d["drop"] = d[day1_col].astype(float) - d[day7_col].astype(float)
    piv = d.groupby([subject_col, is_ai_col])[[day1_col, day7_col, "drop"]].mean().unstack(is_ai_col)
    diff_d7 = (piv[day7_col][1] - piv[day7_col][0]).dropna().to_numpy(dtype=np.float64)
    did_drop = (piv["drop"][1] - piv["drop"][0]).dropna().to_numpy(dtype=np.float64)
    if len(diff_d7) < 2:
        raise ValueError("Paired retention test requires >= 2 complete within-subject pairs.")
    df_s = len(diff_d7) - 1
    t_crit = float(stats.t.ppf(0.975, df=df_s))
    se_d7 = float(np.std(diff_d7, ddof=1) / np.sqrt(len(diff_d7)))
    _, p_d7 = stats.ttest_1samp(diff_d7, 0.0)
    _, p_did = stats.ttest_1samp(did_drop, 0.0)
    return {
        "n_subjects": int(len(diff_d7)),
        "df": int(df_s),
        "day7_unaided_diff_pp": 100.0 * float(np.mean(diff_d7)),
        "day7_ci95_pp": [
            100.0 * (float(np.mean(diff_d7)) - t_crit * se_d7),
            100.0 * (float(np.mean(diff_d7)) + t_crit * se_d7),
        ],
        "day7_p": float(p_d7),
        "assisted_to_unaided_did_pp": 100.0 * float(np.mean(did_drop)),
        "did_p": float(p_did),
    }
