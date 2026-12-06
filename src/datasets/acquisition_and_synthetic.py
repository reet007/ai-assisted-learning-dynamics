"""Dataset checksum verification, holdout access governance, and synthetic cohort generation.

Provides cryptographic SHA-256 verification for authorized upstream empirical datasets
without redistributing participant-level records, an explicit runtime guard preventing
accidental evaluation-set access during model calibration, and a synthetic cluster-randomized
trial generator matching the empirical item-pair schema for continuous integration.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

logger = logging.getLogger(__name__)


class DataLeakageGuardError(RuntimeError):
    """Raised when calibration routines attempt unauthorized access to held-out data."""


UPSTREAM_DATASETS_MANIFEST: dict[str, dict[str, Any]] = {
    "bastani_pnas2025": {
        "citation": "Bastani et al. (2025), PNAS, 122(26), e2422633122",
        "doi": "10.1073/pnas.2422633122",
        "url": "https://github.com/obastani/GenAICanHarmLearning",
        "commit": "2f63dae",
        "paper_license": "CC BY-NC-ND 4.0",
        "repo_license": "None specified (all rights reserved; raw files not redistributed)",
        "key_files_sha256": {
            "main_regressions/final_data.csv": "430055B4633EAAF87879BB38EB4B1C9425B91E1D7F529029DC1883E33D91DF0A",
            "main_regressions/problem_part2.csv": "7A6A3D95B2375435600ECE0B266A83813D0A8C8689E197F6558767F1C8200745",
            "main_regressions/problem_part3.csv": "11BFA5753D9AFEA8185A724EA2EBF940A435D7D860D43BE3DCFC2EFD09DD191B",
            "main_regressions/problem_mapping.csv": "D8B86277EC97BA0BBCA7A094304F2B98129015D52B7170937EAC4F28F0D9D4B6",
            "main_regressions/gpt_answers_full.csv": "728858E1009B8719DD325993BADC56E8363085E429316CB0ED04EAEFDAE3820B",
            "text_analysis/data/raw/valid_student_data_w_time_stamp.csv": "D53061D3C986DE64B81452E3ECC8DA531E8FF05A3CBB2A3E72686DE72829F08F",
        },
    },
    "kestin_scirep2025": {
        "citation": "Kestin et al. (2025), Scientific Reports, 15(1), 17458",
        "doi": "10.1038/s41598-025-97652-6",
        "repo_license": "CC BY 4.0",
        "key_files_sha256": {
            "Harvard_AI_Tutor_Study_Data.dta": "362B26D84D01024E3C77E172D929E2BF8CBB3C7B09A9ACD64757B9C0C1BD117E",
        },
    },
    "heshmati_zenodo2026": {
        "citation": "Heshmati (2026), Zenodo",
        "doi": "10.5281/zenodo.23749606",
        "repo_license": "CC BY 4.0",
        "key_files_sha256": {
            "heshmati_exp1.xlsx": "9EEEB54EC1C54C66BAE6706A8E0398620EEB00E2B740155E605CFBFE8983D56B",
            "heshmati_exp2.xlsx": "EC412385DB43ACA6E72B9EA098B087BA5CD1D365578F3A379F6FD62CDCA02108",
        },
    },
}


def compute_file_sha256(path: Path) -> str:
    """Compute the uppercase SHA-256 hexadecimal digest of ``path`` in 1 MiB chunks."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256 for missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_holdout_access_allowed(allow_flag: bool = False) -> None:
    """Enforce explicit opt-in before accessing the held-out evaluation cohort."""
    env_ok = os.environ.get("ALLOW_HELDOUT_ACCESS", "0") == "1" or os.environ.get("ALLOW_LOCKED_TEST_ACCESS", "0") == "1"
    if not (allow_flag or env_ok):
        raise DataLeakageGuardError(
            "Access to the held-out evaluation cohort is disabled by default. "
            "Pass allow_flag=True or set ALLOW_HELDOUT_ACCESS=1 only during post-calibration evaluation."
        )


def verify_upstream_sha256_manifest(raw_root: Path) -> dict[str, Any]:
    """Compare locally staged upstream files under ``raw_root`` against ``UPSTREAM_DATASETS_MANIFEST``."""
    report: dict[str, Any] = {"verified": [], "missing": [], "mismatched": []}
    for ds_key, meta in UPSTREAM_DATASETS_MANIFEST.items():
        for rel_file, expected_sha in meta["key_files_sha256"].items():
            target = raw_root / ds_key / rel_file
            if not target.exists():
                report["missing"].append(f"{ds_key}/{rel_file}")
                continue
            actual_sha = compute_file_sha256(target)
            if actual_sha == expected_sha:
                report["verified"].append(f"{ds_key}/{rel_file}")
            else:
                logger.warning("SHA-256 mismatch on %s/%s", ds_key, rel_file)
                report["mismatched"].append(
                    {"file": f"{ds_key}/{rel_file}", "expected": expected_sha, "actual": actual_sha}
                )
    return report


def generate_synthetic_cluster_rct(
    n_classrooms_per_arm: int = 4,
    students_per_classroom: int = 10,
    n_items: int = 12,
    seed: int = 20261205,
) -> pd.DataFrame:
    """Synthesize a cluster-randomized educational dataset matching the empirical schema.

    Simulates three experimental arms (``control``, ``vanilla``, ``augmented``) nested within
    multi-classroom teachers, binary Part-2 practice scores :math:`y_{i,j}^{(2)} \\in \\{0, 1\\}`,
    and discrete Part-3 ordered-hurdle Beta-Binomial rubric counts
    :math:`m_{i,j}^{(3)} \\in \\{0, \\dots, M_j\\}`. Contains zero real participant records.
    """
    if n_classrooms_per_arm < 2 or students_per_classroom < 2 or n_items < 4:
        raise ValueError("Require n_classrooms_per_arm >= 2, students_per_classroom >= 2, and n_items >= 4.")

    rng = np.random.default_rng(seed)
    arms = ["control", "vanilla", "augmented"]
    denoms = np.array([6, 8, 10, 12] * ((n_items + 3) // 4), dtype=np.int32)[:n_items]
    b_prac = rng.normal(0.0, 0.7, size=n_items)
    b_prac -= np.mean(b_prac)
    b_exam = rng.normal(0.0, 0.7, size=n_items)
    b_exam -= np.mean(b_exam)
    gpt_acc = rng.uniform(0.30, 0.95, size=n_items)

    rows: list[dict[str, Any]] = []
    stu_counter = 1000
    cls_counter = 1

    for arm in arms:
        for _ in range(n_classrooms_per_arm):
            cls_code = f"SYN-{arm[:3].upper()}-{cls_counter:02d}"
            teacher_id = f"T-{(cls_counter % 4) + 1:02d}"
            cls_counter += 1
            zeta_c = float(rng.normal(0.0, 0.35))

            for _ in range(students_per_classroom):
                stu_counter += 1
                gpa_prev = float(np.clip(rng.normal(78.0, 10.0), 45.0, 99.0))
                gpa_z = (gpa_prev - 78.0) / 10.0
                u_i = float(rng.normal(0.0, 0.50))
                # Induce realistic negative baseline selection into conversational offloading
                stu_q_tendency = float(expit(-0.55 * (gpa_z + u_i) + rng.normal(0.0, 0.4)))

                for j in range(n_items):
                    session = (j // max(n_items // 4, 1)) % 4 + 1
                    theta = -1.1 + 0.65 * gpa_z + zeta_c + u_i
                    if arm == "control":
                        used_ai = 0
                        q_hat = 0.0
                        q_sd = 0.0
                        eta2 = theta - b_prac[j]
                    else:
                        used_ai = int(rng.uniform() < 0.80)
                        q_hat = float(np.clip(stu_q_tendency + rng.normal(0.0, 0.14), 0.03, 0.97)) if used_ai else 0.0
                        q_sd = 0.12 if used_ai else 0.0
                        g_arm = 1.25 if arm == "vanilla" else 2.45
                        eta2 = theta - b_prac[j] + (g_arm + 1.3 * (gpt_acc[j] - 0.6)) * used_ai + 0.6 * (1 - used_ai)

                    y_p2 = int(rng.uniform() < expit(eta2))

                    tau = -0.05 if arm == "vanilla" else (0.08 if arm == "augmented" else 0.0)
                    k_pre = float(expit(theta + 0.10 + tau))
                    shock = 0.26 * (1.0 - gpt_acc[j]) * used_ai * q_hat if arm != "control" else 0.0
                    k_plus = float(np.clip(k_pre * (1.0 - shock), 1e-5, 1.0 - 1e-5))
                    eta3 = float(np.log(k_plus / (1.0 - k_plus)) - b_exam[j])

                    c0, dc, phi_bb = -1.40, 2.50, 3.80
                    p0 = float(expit(c0 - eta3))
                    pM = float(expit(eta3 - (c0 + dc)))
                    M_j = int(denoms[j])
                    u_draw = float(rng.uniform())
                    if u_draw < p0:
                        m_pts = 0
                    elif u_draw > 1.0 - pM:
                        m_pts = M_j
                    else:
                        mu_int = float(expit(eta3))
                        p_beta = float(rng.beta(max(mu_int * phi_bb, 1e-3), max((1.0 - mu_int) * phi_bb, 1e-3)))
                        m_pts = 1 + int(rng.binomial(M_j - 2, p_beta))

                    rows.append(
                        {
                            "student_id": stu_counter,
                            "class_id": cls_code,
                            "teacher_id": teacher_id,
                            "teacher": teacher_id,
                            "grader_id": f"G-{(j % 3) + 1}",
                            "grade": 10,
                            "session": session,
                            "treatment_arm": arm,
                            "problem_p2": f"P2_{j + 1:02d}",
                            "problem_p3": f"P3_{j + 1:02d}",
                            "gpa_prev": gpa_prev,
                            "score_p2": y_p2,
                            "rubric_max_m": M_j,
                            "rubric_pts_earned": m_pts,
                            "score_p3": m_pts / float(M_j),
                            "actual_ai_used": used_ai,
                            "q_hat": q_hat,
                            "q_sd": q_sd,
                            "gpt4_acc_rate": float(gpt_acc[j]),
                        }
                    )
    return pd.DataFrame(rows)
