"""Integration tests for holdout guard, econometrics, paired retention, NUTS smoke, and privacy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.audit_public_release_privacy import scan_repository
from src.datasets import DataLeakageGuardError, generate_synthetic_cluster_rct, verify_holdout_access_allowed
from src.inference import run_nuts_calibration
from src.models import encode_cohort_for_numpyro
from src.statistics import compute_mundlak_and_tost, paired_within_subject_retention_test


def test_holdout_guard_blocks_unauthorized_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALLOW_HELDOUT_ACCESS", raising=False)
    monkeypatch.delenv("ALLOW_LOCKED_TEST_ACCESS", raising=False)
    with pytest.raises(DataLeakageGuardError):
        verify_holdout_access_allowed(allow_flag=False)
    verify_holdout_access_allowed(allow_flag=True)


def test_mundlak_tost_and_paired_retention() -> None:
    df = generate_synthetic_cluster_rct(n_classrooms_per_arm=3, students_per_classroom=8, n_items=8, seed=99)
    res = compute_mundlak_and_tost(df)
    assert res["between_pp"] < -3.0
    assert len(res["tost_eiv"]) == 4

    # Synthetic paired within-subject retention check
    rng = np.random.default_rng(7)
    rows = []
    for s in range(30):
        base = rng.normal(0.65, 0.10)
        eps = rng.normal(0.0, 0.015)
        rows.append({"subj": s, "is_ai": 0, "y1": np.clip(base - 0.15, 0, 1), "y7": np.clip(base, 0, 1)})
        rows.append({"subj": s, "is_ai": 1, "y1": np.clip(base + 0.25, 0, 1), "y7": np.clip(base - 0.03 + eps, 0, 1)})
    ret = paired_within_subject_retention_test(pd.DataFrame(rows), "subj", "is_ai", "y1", "y7")
    assert ret["df"] == 29
    assert ret["assisted_to_unaided_did_pp"] > 35.0
    assert abs(ret["day7_unaided_diff_pp"] - (-3.0)) < 2.0


def test_short_nuts_calibration_and_repository_privacy() -> None:
    df = generate_synthetic_cluster_rct(n_classrooms_per_arm=3, students_per_classroom=6, n_items=8, seed=11)
    enc = encode_cohort_for_numpyro(df)
    samples, diag = run_nuts_calibration(
        enc, model_name="Model_E", num_chains=2, num_warmup=80, num_samples=40, target_accept_prob=0.92, seed=11
    )
    assert samples["mu_0"].shape == (80,)
    assert diag["num_divergences"] == 0
    assert np.isfinite(diag["max_split_rhat_unrounded"])

    violations, scanned = scan_repository()
    assert scanned >= 15
    assert violations == [], f"Privacy/security violations detected: {violations}"
