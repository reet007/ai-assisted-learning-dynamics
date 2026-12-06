"""No-U-Turn Sampler (NUTS) calibration driver and unrounded MCMC convergence diagnostics."""

from __future__ import annotations

import logging
from typing import Any

import jax
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS

from src.models.bayesian_hierarchy import EncodedCohortData, hierarchical_offloading_model

logger = logging.getLogger(__name__)


def run_nuts_calibration(
    data: EncodedCohortData,
    model_name: str = "Model_E",
    teacher_mode: str = "none",
    num_chains: int = 2,
    num_warmup: int = 100,
    num_samples: int = 100,
    target_accept_prob: float = 0.95,
    max_tree_depth: int = 10,
    seed: int = 20261205,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Execute 64-bit NumPyro NUTS sampling and return flattened draws plus MCMC diagnostics."""
    if num_chains < 1 or num_warmup < 1 or num_samples < 1:
        raise ValueError("num_chains, num_warmup, and num_samples must each be >= 1.")
    if not (0.50 <= target_accept_prob < 1.0):
        raise ValueError(f"target_accept_prob must lie in [0.50, 1.0); got {target_accept_prob}.")
    if max_tree_depth < 1:
        raise ValueError(f"max_tree_depth must be >= 1; got {max_tree_depth}.")

    kernel = NUTS(
        hierarchical_offloading_model,
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
    )
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential" if num_chains == 1 else "vectorized",
        progress_bar=False,
    )
    logger.debug(
        "Starting NUTS calibration: model=%s teacher_mode=%s chains=%d warmup=%d samples=%d",
        model_name,
        teacher_mode,
        num_chains,
        num_warmup,
        num_samples,
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        data=data,
        model_name=model_name,
        teacher_mode=teacher_mode,
        extra_fields=("diverging", "potential_energy", "num_steps"),
    )
    grouped = {k: np.asarray(v, dtype=np.float64) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    extra = {k: np.asarray(v) for k, v in mcmc.get_extra_fields(group_by_chain=True).items()}
    diag = compute_unrounded_mcmc_diagnostics(grouped, extra, max_tree_depth=max_tree_depth)
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in grouped.items()}
    return flat, diag


def compute_unrounded_mcmc_diagnostics(
    posterior_by_chain: dict[str, np.ndarray],
    sample_stats_by_chain: dict[str, np.ndarray],
    max_tree_depth: int = 10,
) -> dict[str, Any]:
    """Compute unrounded split-Rhat, bulk ESS, divergences, tree-depth saturations, and E-BFMI."""
    max_rhat = 1.0
    min_ess = float("inf")
    for _, val in posterior_by_chain.items():
        arr = np.asarray(val, dtype=np.float64)
        if float(np.std(arr)) <= 1e-12:
            continue
        rh = np.asarray(split_gelman_rubin(arr), dtype=np.float64).ravel()
        es = np.asarray(effective_sample_size(arr), dtype=np.float64).ravel()
        if np.any(np.isfinite(rh)):
            max_rhat = max(max_rhat, float(np.nanmax(rh)))
        if np.any(np.isfinite(es)):
            min_ess = min(min_ess, float(np.nanmin(es)))

    divs = int(np.sum(sample_stats_by_chain.get("diverging", 0)))
    max_steps = (1 << max_tree_depth) - 1
    num_steps = np.asarray(sample_stats_by_chain.get("num_steps", 0))
    saturations = int(np.sum(num_steps >= max_steps)) if num_steps.ndim > 0 else 0

    if "potential_energy" in sample_stats_by_chain:
        pe = np.asarray(sample_stats_by_chain["potential_energy"], dtype=np.float64)
        ebfmi = [float(np.mean(np.diff(pe[c]) ** 2) / max(np.var(pe[c], ddof=1), 1e-12)) for c in range(pe.shape[0])]
    else:
        ebfmi = [1.0]

    return {
        "max_split_rhat_unrounded": max_rhat,
        "min_ess_bulk": min_ess,
        "num_divergences": divs,
        "num_treedepth_saturations": saturations,
        "min_chain_ebfmi": float(min(ebfmi)),
        "chain_ebfmis": ebfmi,
    }
