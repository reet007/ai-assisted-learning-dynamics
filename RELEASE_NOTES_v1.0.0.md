# Release Notes — `v1.0.0`

**Repository:** `ai-assisted-learning-dynamics`  
**Title:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Status:** Verified release candidate (prepared locally; awaiting explicit author release authorization prior to public push)

---

## Summary of `v1.0.0`

1. **64-Bit Hierarchical Bayesian Joint Psychometric Models (`src/models/bayesian_hierarchy.py`):**
   - Implements `Models A–F` coupling binary assisted practice (`Bernoulli`) with a three-regime ordered-hurdle Beta–Binomial exam rubric likelihood (`L2_ordered_hurdle_rubric`), centered zero-sum Helmert item difficulties, and a unit-Jacobian orthogonal classroom–student sufficient-statistic parameterization.
   - Calibrated across `16,000` `float64` NUTS posterior draws per primary model (`4` chains $\times$ `[2,000 warmup + 4,000 post-warmup]`, `target_accept = 0.95`) with `0` divergences and unrounded rank-normalized split-$\hat{R} \le 1.0038$ across all scalar parameters (`<= 1.0070` across all canonical coordinates).
2. **Teacher-Block Sensitivity Suite (`teacher_mode` in `src/models/bayesian_hierarchy.py`):**
   - Supports zero-sum teacher fixed effects and hierarchical teacher random effects nested over classrooms, reconciling exchangeable-classroom predictions with published within-teacher intention-to-treat contrasts.
3. **Jacobi Diffusion & Chang–Cooper Fokker–Planck Solvers (`src/simulation/jacobi_and_nested_mc.py`):**
   - Enforces exact Feller entrance boundaries ($2a \ge \sigma^2, 2b \ge \sigma^2$, including critical equality $2a = \sigma^2$), absorbing exit boundaries ($a = 0$ or $b = 0$), unconditionally positivity-preserving implicit backward-Euler Chang–Cooper Fokker–Planck evolution, and chain-preserving nested Monte Carlo variance decomposition.
4. **Clean-Environment Reproducibility & Privacy Governance (`scripts/`, `tests/`, `docs/`):**
   - Includes a synthetic cluster-randomized educational cohort generator, 12-item `pytest` suite, upstream SHA-256 dataset verifier, summary figure reproduction script, automated privacy/identifier/secrets scanner (`0` violations), consolidated technical documentation (`docs/`), and compiled LaTeX manuscript and supplementary PDFs.
