"""Publication-quality matplotlib configuration and synthetic smoke-test plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OKABE_ITO: dict[str, str] = {
    "control": "#4D4D4D",
    "base": "#D55E00",
    "tutor": "#0072B2",
    "green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
}


def configure_publication_style() -> None:
    """Apply journal-compliant vector font embedding and clean axes styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def render_smoke_summary_figure(df: pd.DataFrame, mc_summary: dict[str, Any], out_dir: Path) -> Path:
    """Render a synthetic smoke-test decoupling figure (PDF + PNG) for CI verification."""
    configure_publication_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))

    arms = ["control", "vanilla", "augmented"]
    labels = ["Control", "GPT Base", "GPT Tutor"]
    p2 = [100.0 * float(df.loc[df["treatment_arm"] == a, "score_p2"].mean()) for a in arms]
    p3 = [100.0 * float(df.loc[df["treatment_arm"] == a, "score_p3"].mean()) for a in arms]
    x = np.arange(3)
    ax1.bar(x - 0.17, p2, width=0.32, label="Part 2 (Assisted)", color="#90A4AE")
    ax1.bar(x + 0.17, p3, width=0.32, label="Part 3 (Unaided)", color=OKABE_ITO["tutor"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean score (%)")
    ax1.set_title("Synthetic Cohort Decoupling")
    ax1.legend()

    gm = 100.0 * mc_summary["grand_mean"]
    lo, hi = 100.0 * mc_summary["cri95"][0], 100.0 * mc_summary["cri95"][1]
    ax2.axvline(0.0, color="#666666", linestyle="--")
    ax2.errorbar([gm], [0], xerr=[[gm - lo], [hi - gm]], fmt="o", color=OKABE_ITO["base"], capsize=4)
    ax2.set_yticks([0])
    ax2.set_yticklabels(["GPT Base - Control"])
    ax2.set_xlabel("Posterior-predictive exam contrast (pp)")
    ax2.set_title("Nested MC Smoke Verification")

    fig.tight_layout()
    pdf_path = out_dir / "synthetic_smoke_summary.pdf"
    fig.savefig(pdf_path)
    fig.savefig(out_dir / "synthetic_smoke_summary.png", dpi=200)
    plt.close(fig)
    return pdf_path
