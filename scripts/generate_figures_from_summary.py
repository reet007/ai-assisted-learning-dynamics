#!/usr/bin/env python3
"""Regenerate verification plots from non-identifiable summary outputs in ``results/``.

Reproduces key reconciliation, teacher-sensitivity, and 16,000-draw MCMC convergence
diagnostics directly from ``results/manuscript_results.json`` and ``results/mcmc_diagnostics_16k.csv``
without requiring restricted student-level transcripts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization import OKABE_ITO, configure_publication_style


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate summary verification figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures" / "reproduced_check",
        help="Target directory for reproduced verification PDFs.",
    )
    args = parser.parse_args()

    configure_publication_style()
    reg_path = ROOT / "results" / "manuscript_results.json"
    if not reg_path.exists():
        raise FileNotFoundError(f"Missing summary registry: {reg_path}")

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rec_df = pd.DataFrame(reg["pnas_reconciliation_key_stages"]["full_12_stages"])
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    y = np.arange(len(rec_df))[::-1]
    ax.axvline(0.0, color="#555555", linestyle="--", lw=0.9)
    ax.axvline(-5.435, color=OKABE_ITO["base"], linestyle=":", lw=1.0)
    est = rec_df["gpt_base_vs_ctrl_pp"].to_numpy(dtype=float)
    lo = rec_df["gpt_base_ci95_low_pp"].to_numpy(dtype=float)
    hi = rec_df["gpt_base_ci95_high_pp"].to_numpy(dtype=float)
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="o", color=OKABE_ITO["tutor"], markersize=4.5, capsize=2.5)
    ax.set_yticks(y)
    ax.set_yticklabels(rec_df["stage_id"].tolist())
    ax.set_xlabel("GPT Base vs. Control unaided exam difference (pp)")
    ax.set_title("Reproduced 12-Stage Treatment-Effect Reconciliation")
    fig.tight_layout()
    fig.savefig(out_dir / "reproduced_12stage_reconciliation.pdf")
    plt.close(fig)

    tch_df = pd.DataFrame(reg["pnas_reconciliation_key_stages"]["bayesian_teacher_sensitivity"])
    fig2, ax2 = plt.subplots(figsize=(8.2, 4.6))
    y2 = np.arange(len(tch_df))[::-1]
    ax2.axvline(0.0, color="#555555", linestyle="--", lw=0.9)
    ax2.axvline(-5.435, color=OKABE_ITO["base"], linestyle=":", lw=1.0)
    est2 = tch_df["exam_base_vs_ctrl_mean_pp"].to_numpy(dtype=float)
    lo2 = tch_df["exam_base_vs_ctrl_ci95_low_pp"].to_numpy(dtype=float)
    hi2 = tch_df["exam_base_vs_ctrl_ci95_high_pp"].to_numpy(dtype=float)
    ax2.errorbar(est2, y2, xerr=[est2 - lo2, hi2 - est2], fmt="s", color=OKABE_ITO["green"], markersize=4.5, capsize=2.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([s.replace("_", " ") for s in tch_df["model_label"].tolist()], fontsize=7.5)
    ax2.set_xlabel("Bayesian G-computed GPT Base vs. Control contrast (pp; 95% CrI)")
    ax2.set_title("Reproduced Bayesian Teacher-Block Sensitivity Suite")
    fig2.tight_layout()
    fig2.savefig(out_dir / "reproduced_teacher_sensitivity.pdf")
    plt.close(fig2)

    mcmc_df = pd.read_csv(ROOT / "results" / "mcmc_diagnostics_16k.csv")
    fig3, ax3 = plt.subplots(figsize=(6.8, 3.6))
    x3 = np.arange(len(mcmc_df))
    ax3.bar(x3 - 0.16, mcmc_df["max_rhat_scalars"] - 1.0, width=0.32, color=OKABE_ITO["tutor"], label="Max scalar split R-hat − 1")
    ax3.bar(
        x3 + 0.16,
        mcmc_df["max_rhat_canonical_model_params"] - 1.0,
        width=0.32,
        color=OKABE_ITO["sky"],
        label="Max canonical split R-hat − 1",
    )
    ax3.axhline(0.01, color=OKABE_ITO["base"], linestyle="--", lw=1.0, label="0.01 threshold (R-hat = 1.01)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([m.replace("_", " ") for m in mcmc_df["model_label"].tolist()])
    ax3.set_ylabel("Split R-hat excess above 1.000")
    ax3.set_title("Reproduced 16,000-Draw Float64 MCMC Split R-hat Summary")
    ax3.legend(frameon=False, fontsize=7.5)
    fig3.tight_layout()
    fig3.savefig(out_dir / "reproduced_16k_mcmc_diagnostics.pdf")
    plt.close(fig3)

    print(f"Reproduced 3 verification figures in {out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else out_dir}.")


if __name__ == "__main__":
    main()
