# Statistical Validation, MCMC Convergence, and Econometric Reconciliation

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Data Sources:** `results/mcmc_diagnostics_16k.csv`, `results/posterior_parameters_16k.csv`, `results/teacher_sensitivity_contrasts.csv`, `results/pnas_12stage_reconciliation.csv`, `results/heldout_models_a_to_f_16k.csv`

---

## 1. Production 16,000-Draw `float64` MCMC Convergence (`Models A–F`)

Each primary model was estimated on the 35-classroom development cohort ($N = 9,364$ matched item pairs, `679` students) in `float64` precision using `4` independently initialized NUTS chains $\times$ (`2,000` warmup + `4,000` post-warmup) $=$ `16,000` posterior draws (`target_accept = 0.95`, `max_tree_depth = 10`).

| Model | Chains × Draws | Divergences / Saturations | Max Scalar Split-$\hat{R}$ (Param) | Max Canonical Split-$\hat{R}$ (Param) | Min Scalar $\text{ESS}_{\text{bulk}}$ | Min Scalar $\text{ESS}_{\text{tail}}$ | Max Scalar MCSE (% SD) | Chain E-BFMI Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Model A` | `4 × 4,000` | `0 / 0` | `1.00087` (`mu_0`) | `1.00209` (`z_stu[481]`) | `2,634.3` | `4,433.5` | `1.95%` | `0.740–0.791` |
| `Model B` | `4 × 4,000` | `0 / 0` | `1.00233` (`mu_0`) | `1.00233` (`mu_0`) | `1,755.5` | `3,173.8` | `2.39%` | `0.716–0.792` |
| `Model C` | `4 × 4,000` | `0 / 0` | `1.00147` (`beta_miss`) | `1.00395` (`b_exam[23]`) | `1,920.2` | `3,616.5` | `2.28%` | `0.728–0.798` |
| `Model D` | `4 × 4,000` | `0 / 0` | `1.00138` (`beta_miss`) | `1.00238` (`b_exam[21]`) | `2,953.8` | `4,696.3` | `1.85%` | `0.758–0.804` |
| `Model E` | `4 × 4,000` | `0 / 0` | `1.00377` (`mu_0`) | `1.00699` (`z_grader[9]`) | `1,896.1` | `2,843.3` | `2.30%` | `0.735–0.844` |
| `Model F` | `4 × 4,000` | `0 / 0` | `1.00148` (`mu_0`) | `1.00181` (`zeta_class[16]`) | `2,204.5` | `4,693.6` | `2.14%` | `0.766–0.839` |

**Comparison with Earlier 2,000-Draw Runs:** Across all `139` scalar parameter rows (`Models A–F`), the maximum difference between the original 2,000-draw (`float32`, `4 × 500`) posterior means and the 16,000-draw `float64` posterior means is **`0.1351` posterior SD units**, confirming that every substantive conclusion is invariant to eliminating finite-sample MCMC autocorrelation.

---

## 2. Twelve-Stage Econometric & 10-Model Bayesian Teacher-Block Sensitivity

Auditing the `18`-teacher $\times$ `3`-arm non-honors randomization matrix (`44` classrooms) shows that **7 teachers taught only 1 classroom**—including **6 of the 13 `GPT Base` classrooms**—and **only 4 teachers directly paired `Control` with `GPT Base`** (`3` taught all three arms). Because those 6 single-classroom `GPT Base` teachers taught higher-baseline sections, omitting teacher fixed effects pools cross-teacher baseline differences into the treatment contrast (`-5.44 pp` published session ITT and `-4.34 pp` 48-item Teacher-FE OLS vs. `-1.33 pp` OLS without Teacher FE).

| Sensitivity Model (Post-Evaluation, `4,000` `float64` Draws) | Teacher Specification | $N$ / Classes | $\sigma_{\text{class}}$ | $\sigma_{\text{teacher}}$ | GPT Base vs. Ctrl (pp) | GPT Tutor vs. Ctrl (pp) | Base Gap (pp) | Divs | Max Scalar $\hat{R}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full44_Model_C_Exchangeable` | None (exchangeable) | `11,596 / 44` | `0.382` | --- | `-1.10 [-6.57, +4.12]` | `+0.11 [-4.48, +5.15]` | `+22.36` | `0` | `1.0074` |
| `Full44_Model_C_TeacherFE_Nested` | Zero-sum FE (`SD=1.5`) | `11,596 / 44` | `0.324` | --- | **`-4.73 [-10.34, +1.50]`** | `-0.90 [-5.87, +4.00]` | `+22.30` | `0` | `1.0060` |
| `Full44_Model_C_TeacherFE_Diffuse3` | Zero-sum FE (`SD=3.0`) | `11,596 / 44` | `0.332` | --- | **`-4.88 [-11.77, +1.17]`** | `-0.84 [-5.84, +4.21]` | `+22.29` | `0` | `1.0121` |
| `Full44_Model_C_TeacherRE_Nested` | Nested Teacher RE | `11,596 / 44` | `0.315` | `0.225` | `-2.91 [-8.18, +2.16]` | `-0.40 [-4.96, +4.34]` | `+22.35` | `0` | `1.0039` |
| `Full44_Model_E_TeacherRE_Nested` | Nested Teacher RE | `11,596 / 44` | `0.318` | `0.232` | `-3.12 [-8.07, +1.81]` | `-0.38 [-4.84, +4.15]` | `+22.37` | `0` | `1.0062` |
| `Dev35_Model_C_TeacherFE_Nested` | Zero-sum FE (`SD=1.5`) | `9,364 / 35` | `0.334` | --- | `-4.85 [-11.04, +1.54]` | `-0.66 [-6.04, +5.28]` | `+20.11` | `0` | `1.0083` |
| `Dev35_Model_C_TeacherRE_Nested` | Nested Teacher RE | `9,364 / 35` | `0.323` | `0.277` | `-2.59 [-7.79, +3.04]` | `+0.28 [-4.65, +5.40]` | `+20.14` | `0` | `1.0043` |
| `Dev35_Model_E_TeacherFE_Nested` | Zero-sum FE (`SD=1.5`) | `9,364 / 35` | `0.338` | --- | **`-4.78 [-10.78, +1.61]`** | `-0.54 [-6.33, +4.83]` | `+20.09` | `0` | `1.0071` |
| `Dev35_Model_E_TeacherRE_Nested` | Nested Teacher RE | `9,364 / 35` | `0.335` | `0.268` | `-2.55 [-8.34, +3.34]` | `+0.45 [-4.89, +6.57]` | `+20.10` | `0` | `1.0109` |
| `MultiBlock37_Model_C_TeacherRandSlopes` | Teacher RE + Rand. Slopes | `9,944 / 37` | `0.422` | `0.383` | `-4.66 [-13.86, +6.05]` | `-0.13 [-8.13, +7.77]` | `+24.66` | **`53`** | `1.0096` |

**Negative / Unidentifiable Result Preserved:** `MultiBlock37_Model_C_TeacherRandSlopes` exhibits `53` boundary-funnel divergences as $\sigma_{\tau,\text{teacher}} \to 0$ because only 4 teachers directly pair `Control` and `GPT Base`, demonstrating that heterogeneous teacher treatment slopes are not empirically supported by the block design.

---

## 3. Conversational Offloading Decompositions (`M1–M9`) & Equivalence Bounds

- **Bayesian `Model D` (`16k` draws, `GH10` measurement-error marginalization):** Observable between-student offloading contrast (`0 -> 1` in $\bar{q}_i$) = **`-13.73 pp [-18.26, -9.21]`** ($\Pr(<0) = 1.000$; `-3.23 pp` per `1 SD`), versus within-student item-deviation contrast = **`-0.63 pp [-2.49, +1.28]`** ($\Pr(<0) = 0.738$; `-0.20 pp` per `1 SD`).
- **Cluster-Robust TOST (`df = 20` treated classrooms, EIV reliability ratio `0.7678`):**
  - $\Delta = \pm 5\text{ pp}$: plug-in $p = 0.0009$, disattenuated $p_{\text{TOST,EIV}} = 0.0060$, `Model D` ROPE $= 100.0\%$.
  - $\Delta = \pm 3\text{ pp}$ (`~0.10 SD` / `0.30` pts on a 10-point item): plug-in $p = 0.0218$, disattenuated $p_{\text{TOST,EIV}} = 0.0573$, `Model D` ROPE $= 99.8\%$.
  - $\Delta = \pm 2\text{ pp}$: $p_{\text{TOST,EIV}} = 0.1439$, ROPE $= 91.6\%$; $\Delta = \pm 1\text{ pp}$: $p_{\text{TOST,EIV}} = 0.2994$, ROPE $= 59.3\%$.

---

## 4. Held-Out Evaluation (`9` Classrooms, $N = 2,232$) and Parsimony Conclusions

1. **Continuous Point Error:** Information-matched `OLS (H3)` and `Rubric GLM (H3)` achieve lower continuous RMSE (`0.3040`) than hierarchical `Models B–E` (`0.3150–0.3153`), because unconstrained regression directly targets conditional means without shrinking unseen classrooms toward zero.
2. **Discrete Rubric Calibration & `Model B` Sufficiency:** Hierarchical `Models B–E` improve discrete rubric marginal ELPD over `Rubric GLM` by `+34.0` to `+34.8` nats (`+121.0` to `+124.2` nats on quadrature cluster log-density). Relative to `Model A` (`-3747.57`), `Model B` (`-3724.84`) gains **`+22.73` nats** (`8/9` classrooms positive, exact $2^9$ sign-flip $p = 0.0352$) and `+11.92` nats on cluster log-density ($p = 0.0156$).
3. **Practical Tie Among `Models B, C, and E`:** `Model B` (`-3724.84`), `Model C` (`-3724.39`), and `Model E` (`-3725.20`, or `-3724.72` with 3D $q$-GH10) lie within **`0.81` nats total** across $2,232$ items ($p > 0.50$), while `Model D` (`-3728.09`) and `Model F` (`-3727.95`) slightly trail due to extra parameter variance across unseen clusters.
