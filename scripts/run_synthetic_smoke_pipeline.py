#!/usr/bin/env python3
"""End-to-end synthetic continuous-integration smoke pipeline requiring zero restricted data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.datasets import generate_synthetic_cluster_rct
from src.inference import run_nuts_calibration
from src.models import encode_cohort_for_numpyro, fit_glm_ordered_hurdle_baseline
from src.simulation import (
    compute_nested_mc_variance,
    exact_jacobi_first_four_moments,
    solve_fokker_planck_chang_cooper,
    step_feller_consistent_lamperti_jacobi,
)
from src.statistics import compute_mundlak_and_tost
from src.visualization import render_smoke_summary_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("smoke_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic CI smoke pipeline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "synthetic_ci.yaml")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])

    logger.info("Generating synthetic cluster-randomized cohort...")
    sc = cfg["synthetic_cohort"]
    df = generate_synthetic_cluster_rct(
        n_classrooms_per_arm=int(sc["n_classrooms_per_arm"]),
        students_per_classroom=int(sc["students_per_classroom"]),
        n_items=int(sc["n_items"]),
        seed=seed,
    )

    # Split 3 classrooms/arm train, 1 classroom/arm held-out
    heldout_cls = set(df.groupby("treatment_arm")["class_id"].first().tolist())
    train_df = df[~df["class_id"].isin(heldout_cls)].reset_index(drop=True)
    eval_df = df[df["class_id"].isin(heldout_cls)].reset_index(drop=True)

    logger.info("Running Mundlak decomposition & exploratory TOST on synthetic cohort...")
    mund = compute_mundlak_and_tost(train_df)
    logger.info("Synthetic Mundlak between=%.2f pp, within=%.2f pp", mund["between_pp"], mund["within_pp"])

    logger.info("Fitting non-IRT GLM_OrderedHurdle baseline...")
    glm_res = fit_glm_ordered_hurdle_baseline(train_df, eval_df)
    logger.info("GLM_OrderedHurdle held-out ELPD=%.2f, RMSE=%.4f", glm_res["elpd_total"], glm_res["rmse"])

    logger.info("Running short NumPyro NUTS calibration on Model_E...")
    enc = encode_cohort_for_numpyro(train_df)
    samples, diag = run_nuts_calibration(
        enc,
        model_name="Model_E",
        num_chains=int(cfg["mcmc"]["num_chains"]),
        num_warmup=int(cfg["mcmc"]["num_warmup"]),
        num_samples=int(cfg["mcmc"]["num_samples"]),
        seed=seed,
    )
    logger.info("MCMC diagnostics: max_rhat=%.4f, divs=%d", diag["max_split_rhat_unrounded"], diag["num_divergences"])

    logger.info("Verifying implicit-Lamperti Jacobi solver & nested MC variance...")
    rng = np.random.default_rng(seed)
    m1_exact, _, _, _ = exact_jacobi_first_four_moments(0.35, 0.22, 0.30, 0.35, 1.0)
    k_paths = np.full(4000, 0.35, dtype=np.float64)
    n_st = int(cfg["simulation"]["jacobi_steps"])
    dt = 1.0 / n_st
    for _ in range(n_st):
        k_paths = step_feller_consistent_lamperti_jacobi(k_paths, 0.22, 0.30, 0.35, dt, rng.normal(0.0, np.sqrt(dt), size=4000))
    assert abs(float(np.mean(k_paths)) - m1_exact) < 0.015

    logger.info("Verifying Chang-Cooper Fokker-Planck strict positivity & mass conservation...")
    fp_res = solve_fokker_planck_chang_cooper(0.09, 0.09, 0.50, t_final=1.0, n_grid=200, n_steps=400)
    assert fp_res["min_density"] > 0.0 and abs(fp_res["conserved_mass"] - 1.0) < 1e-11

    s_out = min(int(cfg["simulation"]["outer_draws"]), len(samples["tau_base"]))
    m_in = int(cfg["simulation"]["inner_trajectories"])
    nested = samples["tau_base"][:s_out, None] * 0.15 + rng.normal(0.0, 0.02, size=(s_out, m_in))
    mc_sum = compute_nested_mc_variance(nested)

    fig_path = render_smoke_summary_figure(df, mc_sum, ROOT / str(cfg["output_dir"]))
    elapsed = time.perf_counter() - t0
    logger.info("Smoke pipeline succeeded in %.2fs -> %s", elapsed, fig_path.name)


if __name__ == "__main__":
    main()
