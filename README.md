# Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study

**Author:** Priya  
**Release:** `v1.0.0` (Pre-submission research manuscript and computational reproducibility package; *Scientific Reports* submission candidate)  
**Software Licence:** MIT Licence (applies to original source code only; third-party empirical datasets are excluded and not redistributed)

> **Note & Dedication**  
> The original idea of this work comes from Priya, and Duck (I) found it so interesting that I decided to work on this, so I would like to thank Priya.
>
> *This project is dedicated to Priya from Duck.*

---

## 1. Scientific Motivation

Large language models (LLMs) substantially elevate immediate problem-solving performance while learners have access to the tool, yet classroom randomized trials report contrasting post-withdrawal outcomes—ranging from closed-book examination penalties under unrestricted chatbot access to positive learning transfer under guided Socratic tutoring. Standard single-equation regressions across raw practice and exam percentages leave three distinct mechanisms entangled: (i) psychometric scale differences between binary practice completion and zero-inflated partial-credit exam rubrics; (ii) preexisting between-student selection into direct answer seeking versus within-student variation in prompt phrasing across items; and (iii) exposure to LLM mathematical reasoning errors on multi-step problems.

---

## 2. Research Objectives

1. Formulate hierarchical Bayesian joint psychometric observation models separating transient AI-assisted practice inflation from immediate unaided examination proficiency across discrete partial-credit rubrics.
2. Reconcile exchangeable-classroom hierarchical Bayesian treatment predictions with teacher-stratified econometric intention-to-treat (ITT) estimates under unbalanced teacher randomization blocks.
3. Decompose between-student and within-student associations of a weakly supervised bilingual conversational offloading proxy across confounding, selection, measurement-error, and equivalence-margin sensitivity checks.
4. Quantify the out-of-classroom predictive value and parsimony limits of dialogue and AI-reliability terms relative to linear and generalized linear baselines, alongside standardized reanalyses of four external datasets.

---

## 3. Principal Validated Findings

- **Decoupling of Assisted and Unaided Performance:** Across `839` non-honors high-school mathematics students in `44` classrooms (`11,596` matched practice-to-exam pairs; Bastani et al., 2025), unrestricted `GPT Base` raises assisted practice accuracy by `+20.2` percentage points (pp) and `GPT Tutor` raises it by `+38.9` pp, whereas immediate unaided exam averages remain near `Control` (`32.1%` Control, `28.7%` GPT Base, `31.5%` GPT Tutor).
- **Reconciliation Across Teacher Randomization Blocks:** Seven of the `18` teachers taught only a single classroom—including six of the `13` `GPT Base` classrooms—and only four teachers paired `Control` directly with `GPT Base`. Incorporating zero-sum teacher fixed effects and nested classroom random effects into the Bayesian ordered-hurdle hierarchy yields **`-4.73 pp [-10.34, +1.50]`** across all `44` classrooms and **`-4.78 pp [-10.78, +1.61]`** on the `35`-classroom development cohort, reconciling exchangeable-classroom predictions (`-0.75 pp [-7.03, +5.18]`) with the published within-teacher ITT penalty (`-5.44 pp [-9.83, -1.04]`, $p = 0.0197$) while leaving the `+20.1` pp assisted–unaided gap invariant.
- **Between-Student vs. Within-Student Conversational Offloading:** In 16,000-draw `Model D` (with 10-node Gauss–Hermite measurement-error marginalization), between-student mean conversational offloading ($\bar{q}_i$) strongly predicts lower exam scores (**`-13.73 pp [-18.26, -9.21]`**), whereas within-student variation across problems ($q_{i,j} - \bar{q}_i$) is near zero (**`-0.63 pp [-2.49, +1.28]`**, $\Pr(<0) = 0.738$), ruling out immediate within-student penalties exceeding `±5 pp` ($p_{\text{TOST,EIV}} = 0.0060$) while remaining compatible with modest (`1–3 pp`) effects.
- **AI Mathematical Reliability & Predictive Parsimony:** Mutually exclusive transcript classification identifies flagged erroneous, contradictory, or non-matching conclusions in `30.34%` (`670 / 2,208`; `83.58%` uncontested in recorded dialogue) of active development-cohort `GPT Base` chats versus `7.79%` (`181 / 2,323`) under `GPT Tutor`. Out of sample across `9` held-out classrooms (`2,232` pairs), discounting Part-2 inflation alone (`Model B`) accounts for nearly all discrete-rubric log-predictive density gains over naive ability pooling (`+22.73` nats marginal ELPD, exact sign-flip $p = 0.0352$; `+11.92` nats quadrature cluster log-density, $p = 0.0156$), `Models B, C, and E` tie within `0.81` nats total, and unconstrained linear `OLS` achieves lower continuous point RMSE (`0.3040` vs. `0.3150–0.3155`).

---

## 4. Mathematical Methodology

- **Hierarchical Joint Psychometric Observation Models (`Models A–F`):** Couple a Bernoulli logit model for Part-2 practice (`Eq. 2`) with a three-regime ordered-hurdle Beta–Binomial probability mass function (`Eqs. 4–5`) on exact integer rubric counts $m_{i,j}^{(3)} \in \{0, \dots, M_j\}$ ($M_j \in \{6, 7, 8, 9, 10, 12\}$) and a smooth $C^\infty$ bounded convex probability transition (`Eq. 3`).
- **64-Bit NUTS Inference & Orthogonal Geometry:** Sampled in `NumPyro`/`JAX` (`float64`, `4` chains $\times$ `[2,000 warmup + 4,000 post-warmup] = 16,000` draws, `target_accept = 0.95`) using centered zero-sum orthonormal Helmert item difficulties and a unit-Jacobian classroom–student sufficient-statistic decomposition (`0` divergences; unrounded split-$\hat{R} \le 1.0038$ across all scalars).
- **Nested Monte Carlo & Bounded Jacobi Diffusion:** Chain-preserving `[4 × 500 × 200]` common-random-number simulation (`estimand ESS = 1,984.4`, full nested MCSE `0.069 pp`), complemented by an entrance-enforced implicit-Lamperti Newton solver ($2a \ge \sigma^2, 2b \ge \sigma^2$, `Eq. 6`) and an unconditionally positivity-preserving Chang–Cooper implicit Fokker–Planck PDE solver.

---

## 5. Experimental Datasets

1. **Bastani et al. (2025, *PNAS*):** Turkish high-school mathematics cluster-randomized trial (`839` non-honors students, `44` classrooms, `18` teachers, `11,596` matched item pairs, `7,089` conversation threads; `DOI: 10.1073/pnas.2422633122`).
2. **Kestin et al. (2025, *Scientific Reports*):** University physics Socratic AI tutor crossover trial (`194` students, `122` complete crossover participants, `316` sessions; `DOI: 10.1038/s41598-025-97652-6`).
3. **ProgFeed (2026, UMass CS110):** Introductory programming LLM feedback and withdrawal logs (`215` total students, `205` withdrawal students across `1,415` unit-test trajectories).
4. **Heshmati (2026, Zenodo):** Within-subject prose comprehension and 7-day delayed recall (`n = 34` in Exp 1; `n = 45` in Exp 2; `DOI: 10.5281/zenodo.23749606`).
5. **FLoRA (2026, Figshare):** Four-condition academic writing interface logs (`117` total participants; `n = 29` in the strict GPT-4 AI condition; `DOI: 10.6084/m9.figshare.33112322.v1`).

---

## 6. Installation Instructions

Requires **Python `>= 3.11`** (`3.12` recommended).

### Using `uv` (Deterministic Lockfile)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv -e ".[dev]"
```

### Using Standard `venv` and `pip`
```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 7. Data Acquisition Instructions

No third-party raw participant records or conversation transcripts are redistributed in this repository. To run full empirical recalibration, download the public archives directly from their upstream custodians into `data/raw/` (ignored by `.gitignore`) following the exact URLs, target paths, and SHA-256 checksums in [`data/README.md`](data/README.md), then verify integrity:

```bash
python scripts/verify_upstream_datasets.py --data-root data/raw
```

---

## 8. Reproduction Commands

All unit tests, synthetic smoke pipelines, summary figure regenerations, privacy audits, and LaTeX builds run immediately **without** restricted participant data:

```bash
# Run end-to-end synthetic cohort smoke pipeline (econometrics, GLM, NUTS, Jacobi SDE, Chang-Cooper PDE, nested MC)
python scripts/run_synthetic_smoke_pipeline.py --config configs/synthetic_ci.yaml

# Regenerate verification plots from non-identifiable summary outputs in results/
python scripts/generate_figures_from_summary.py

# Compile manuscript and supplementary information PDFs (requires Tectonic or TeX Live)
cd manuscript && tectonic -X compile main.tex && cd ..
cd supplementary && tectonic -X compile supplementary_information.tex && cd ..
```

---

## 9. Repository Structure

```text
ai-assisted-learning-dynamics/
├── README.md                        # Project overview, setup, reproduction, and governance
├── LICENSE                          # MIT software licence (original code only) + dataset notices
├── CITATION.cff                     # Citation metadata (v1.0.0, author: Priya)
├── RELEASE_NOTES_v1.0.0.md          # Release summary for v1.0.0
├── pyproject.toml                   # Package metadata, dependencies, and pytest configuration
├── uv.lock                          # Deterministic dependency lockfile
├── Makefile                         # Targets: test, smoke, verify-data, privacy-audit, figures, manuscript
├── .gitignore                       # Excludes raw datasets, NetCDF chains, and local artifacts
├── configs/                         # Synthetic CI, GitHub Actions CI template, & 16k YAML configs
├── src/
│   ├── datasets/                    # SHA-256 manifest verifier, holdout guard, & synthetic RCT generator
│   ├── models/                      # Float64 Models A-F, orthogonal split, teacher modes, & L2 rubric PMF
│   ├── inference/                   # NumPyro NUTS driver & unrounded split-Rhat / ESS / E-BFMI diagnostics
│   ├── statistics/                  # Cluster-robust OLS, Mundlak/TOST bounds, & paired retention tests
│   ├── simulation/                  # Feller 2a>=sigma^2 Jacobi solver, Chang-Cooper PDE, & nested MC
│   └── visualization/               # Publication-grade colorblind-safe Okabe-Ito plotting utilities
├── scripts/                         # Executable smoke, checksum, figure-reproduction, & privacy scripts
├── tests/                           # Automated unit, mathematical, solver, & privacy test suite
├── data/README.md                   # Upstream dataset URLs, DOIs, licences, & SHA-256 checksums
├── results/                         # Non-identifiable aggregated CSV/JSON summaries & manuscript_results.json
├── figures/                         # Main Figures 1-6 & Supplementary Figures S1-S7 (PDF, SVG, PNG)
├── manuscript/                      # LaTeX manuscript (main.tex, main.pdf), macros, bib, & cover letter
├── supplementary/                   # Supplementary Information LaTeX source & compiled PDF
└── docs/                            # Consolidated methodology, math, validation, limitations, & licensing docs
```

---

## 10. Testing Instructions

```bash
pytest tests/ -v
python scripts/audit_public_release_privacy.py
```

The automated test suite (`12` test modules/cases) verifies orthonormal zero-sum Helmert bases, `float64` ordered-hurdle Beta–Binomial PMF normalization (`< 1e-14`), $\delta_0$–$c_0$ interior identification, Formulation-I convex bounds, `float64` NUTS calibration across exchangeable and teacher-block modes, Feller $2a \ge \sigma^2$ boundary enforcement, Chang–Cooper PDE strict positivity and mass conservation (`< 1e-12`), chain-preserving nested Monte Carlo variance decomposition, holdout leakage blocking, and repository-wide privacy compliance.

---

## 11. Computational Requirements

- **Automated Tests & Synthetic Smoke Pipeline:** `~45–60 seconds` on a standard 4-core CPU (`< 2 GB` RAM; no GPU required).
- **Summary Figure Regeneration & LaTeX Compilation:** `< 5 seconds` on CPU.
- **Full 16,000-Draw `float64` Empirical Calibration (`Models A–F` + 10-Model Teacher Sensitivity Suite):** `~15–35 minutes` per primary model across 4 parallel CPU chains (`8 GB` RAM).

---

## 12. Scientific Limitations

1. Part-3 exams in Bastani et al. (2025) occurred within the same 90-minute class period as Part-2 practice, measuring immediate post-practice skill rather than multi-day retention.
2. Conversational offloading ($q_{i,j}$) is a weakly supervised textual proxy without human gold-standard annotations (`n_human = 0`), and uncontested chat endings do not demonstrate internal cognitive acceptance of AI errors.
3. Between-student, within-student, and $(1 - A_j)U\tilde{q}$ slopes are observational associations rather than randomized causal mechanisms.
4. Frozen psychometric parameters fail zero-shot transfer across domains, and continuous-time decay ($b$) and volatility ($\sigma$) in Jacobi SDE scenarios are unidentified without longitudinal delayed testing. See [`docs/limitations.md`](docs/limitations.md).

---

## 13. Citation Information

See [`CITATION.cff`](CITATION.cff). Please cite both the software package (`ai-assisted-learning-dynamics`, `v1.0.0`, author: Priya) and the original upstream experimental publications when building on these analyses.

---

## 14. Software Licence and Third-Party Data Restrictions

Original software code in this repository is licensed under the **MIT Licence** ([`LICENSE`](LICENSE)). Third-party datasets are **not** covered by this licence and are **not** redistributed; in particular, the upstream GitHub archive of Bastani et al. (2025) specifies no open data redistribution licence (`license: null`). Full attribution and licensing details are documented in [`docs/licensing.md`](docs/licensing.md).

---

## 15. Research Provenance

During the preparation of this study, large language models (Google Gemini and OpenAI ChatGPT) were used to assist with literature search, mathematical derivation verification, Python/`NumPyro`/`JAX` software implementation, statistical reanalysis scripting, figure formatting, and manuscript editing. All empirical counts, statistical estimates, and figures were generated deterministically from executable scripts verified against archived outputs, with scholarly accountability resting with the author (**Priya**; pre-submission verification checklist in [`docs/author_verification_checklist.md`](docs/author_verification_checklist.md)).
