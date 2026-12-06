# Numerical Integration, Nested Monte Carlo, and Stochastic Solver Validation

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Data Sources:** `results/quadrature_convergence_sweeps.csv`, `results/monte_carlo_nested_summary.json`, `results/jacobi_solver_validation.json`

---

## 1. Four-Dimensional Gauss–Hermite Quadrature & Posterior-Draw Convergence

Out-of-classroom predictive log-densities on the 9 held-out classrooms ($N = 2,232$) are numerical approximations rather than closed-form integrals. Systematic convergence sweeps verify that numerical integration error at production settings ($K_{\text{stu}} = 15$, $K_{\text{cls}} = 5$, $K_q = 10$, $S = 1,000$ evenly thinned posterior draws) is negligible relative to classroom sampling uncertainty (`SE ~ 51` nats):

| Sweep Dimension | Tested Grid | Dense Reference | Error at Production Setting | Maximum Shift Across High-Order Grid |
| :--- | :---: | :---: | :---: | :---: |
| Student ability nodes $K_{\text{stu}}$ (`Model E`) | `{5, 9, 15, 25, 35}` | `K_stu = 35` | `6.14e-4` nats total (`2.75e-7` nats/obs) at `K_stu = 15` | `< 1e-6` nats for `K_stu >= 25` |
| Classroom intercept nodes $K_{\text{cls}}$ (`Model E`) | `{3, 5, 9, 15, 25}` | `K_cls = 25` | `1.63e-6` nats/obs marginal ELPD; `0.38` nats total cluster LL at `K_cls = 5` | `0.036` nats total cluster LL at `K_cls = 9` |
| Offloading EIV nodes $K_q$ (`Models D, E`) | `{1, 5, 10, 20, 30}` | `K_q = 30` | `< 4.0e-8` nats/obs at `K_q = 10` | `< 1e-9` nats/obs at `K_q = 20` |
| Posterior draw count $S$ (`Model E`) | `{100..4,000}` | `S = 4,000` | `0.21` nats total (`9.4e-5` nats/obs) at `S = 1,000` | `0.06` nats total at `S = 2,000` |

---

## 2. Chain-Preserving Two-Stage Nested Monte Carlo (`4 × 500 × M = 200`)

Using `2,000` evenly thinned draws (`500` per chain across all `4` chains) from the 16,000-draw `float64` posterior of `Model E` paired with $M = 200$ common-random-number (CRN) student-cohort trajectories per draw (`400,000` computational simulation paths; strictly distinct from human participant observations), ArviZ convergence and two-stage ANOVA variance components were computed directly on each simulated contrast's $4 \times 500$ chain matrix:

| Simulated Posterior-Predictive Estimand | Mean (pp) | 95% Epistemic CrI (pp) | Estimand $\text{ESS}_{\text{bulk}}$ | Estimand $\hat{R}$ | Epistemic SD (pp) | Process SD (pp) | Inner Sim MCSE (pp) | Full Nested MCSE (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT Base vs. Control` unaided exam (exchangeable) | `-0.59` | `[-6.74, +5.33]` | **`1,984.4`** | `1.0027` | `3.06` | `2.04` | `0.0032` | **`0.0688`** |
| `GPT Tutor vs. Control` unaided exam (exchangeable) | `+1.08` | `[-5.33, +7.21]` | `1,961.2` | `1.0019` | `3.18` | `2.06` | `0.0033` | `0.0718` |
| `GPT Base` assisted–unaided gap ($\Delta y^{(2)} - \Delta y^{(3)}$) | `+20.23` | `[+17.31, +23.24]` | `1,942.8` | `1.0016` | `1.52` | `2.41` | `0.0038` | `0.0345` |
| `GPT Tutor` assisted–unaided gap ($\Delta y^{(2)} - \Delta y^{(3)}$) | `+38.30` | `[+34.89, +41.68]` | `1,910.5` | `1.0021` | `1.73` | `2.36` | `0.0037` | `0.0396` |

Across five independent random seeds (`20261205..20261209`), the across-seed SD of the `GPT Base vs. Control` grand mean is **`0.0046 pp`**, matching the analytical inner simulation MCSE (`0.0032 pp`).

---

## 3. Bounded Jacobi SDE and Chang–Cooper Fokker–Planck Solver Benchmarks

1. **Coupled Brownian Pathwise Strong Convergence on Feller Entrance Domain ($2a \ge \sigma^2, 2b \ge \sigma^2$):**
   - *Strict Entrance* ($a = 0.35, b = 0.30, \sigma = 0.50 \implies 2a/\sigma^2 = 2.8, 2b/\sigma^2 = 2.4$): Coupled dyadic refinement against $\Delta t_{\text{ref}} = 2^{-13}$ yields empirical strong $L_2$ order **`1.0107`** (`L_1` order `1.0094`) and stationary $\operatorname{Beta}(2.8, 2.4)$ Kolmogorov–Smirnov $p_{\text{KS}} = 0.538$.
   - *Critical Boundary Equality* ($a = b = 0.125, \sigma = 0.50 \implies 2a/\sigma^2 = 2b/\sigma^2 = 1.0$): Empirical strong $L_1$ order **`1.0077`** (`L_2` order `0.9854`) and stationary $\operatorname{Beta}(1.0, 1.0)$ $p_{\text{KS}} = 0.795$.
2. **Rejection of Unreflected Implicit-Lamperti in Sub-Entrance Regime ($\sigma^2/4 < a < \sigma^2/2$):**
   - At $(a, b, \sigma) = (0.08, 0.08, 0.50)$ ($c_0 = a - \sigma^2/4 = +0.0175 > 0$, $2a/\sigma^2 = 0.64 < 1$, $\Delta t = 0.05$), unreflected Lamperti iterates stay strictly inside $(0, 1)$ yet fail distributional convergence to $\operatorname{Beta}(0.64, 0.64)$ (**$p_{\text{KS}} = 0.0097$**), empirically confirming why `step_implicit_lamperti_entrance` enforces $2a \ge \sigma^2, 2b \ge \sigma^2$.
3. **Absorbing Exit Boundary Validation ($a = 0, b = 0.25, \sigma = 0.50, t = 2.0, K_0 = 0.30$):**
   - Split drift-Milstein with exact absorption at $K = 0$ absorbs `26.57%` of trajectories and matches exact polynomial-generator moments ($\hat{m}_1 = 0.2136$ vs. exact $0.2123$; $\hat{m}_2 = 0.0835$ vs. exact $0.0831$).
4. **Chang–Cooper Fokker–Planck Positivity & Mass Conservation:**
   - Across all four regimes (`2a/sigma^2 in {2.8, 1.0, 0.72, 0.32}`), `solve_fokker_planck_chang_cooper` maintains strict interior positivity ($\min_j p_j \in [1.26 \times 10^{-4},\; 0.373] > 0$) and mass conservation error $|1 - \sum_j p_j \Delta x| < 4.8 \times 10^{-13}$, eliminating the negative boundary undershoots (`-1.29e-2`) observed under Crank–Nicolson stepping.
