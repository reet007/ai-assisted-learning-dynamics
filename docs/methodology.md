# Experimental Design, Holdout Governance, and NLP Methodology

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Release:** `v1.0.0`

---

## 1. Experimental Protocol and Analytic Partitioning

The primary field experiment (Bastani et al., 2025, *PNAS*) randomized classrooms within teachers across Grades 9–11 mathematics over four 90-minute instructional sessions into three arms:
1. **Control (`17` non-honors classes, `n = 320`):** Textbook and notes during Part-2 practice; no AI access.
2. **GPT Base (`13` non-honors classes, `n = 242`):** Standard GPT-4 chat interface during Part-2 practice.
3. **GPT Tutor (`14` non-honors classes, `n = 277`):** Prompt-engineered Socratic assistant supplied with teacher step-by-step solutions during Part-2 practice.

Each 90-minute session comprised:
- **Part 1 (`~15 min`):** Teacher-led review of previously taught curriculum concepts.
- **Part 2 (`Assisted Practice`):** Four to five practice problems scored binarily in $\{0, 1\}$, after which final answers were briefly displayed on the board upon worksheet collection.
- **Part 3 (`Immediate Unaided Exam`, `~25–30 min`):** Four open-ended isomorphic problems completed closed-book without AI or notes, scored on exact integer partial-credit rubrics $m_{i,j}^{(3)} \in \{0, 1, \dots, M_j\}$ ($M_j \in \{6, 7, 8, 9, 10, 12\}$).

### Stratified Classroom Partitioning and Holdout Governance

Prior to fitting final hierarchical Bayesian models, the `44` non-honors classrooms (`839` students, `11,596` matched practice-to-exam pairs across `48` mapped items) were partitioned by stratified random sampling (`Grade × Treatment Arm`):
- **Development Cohort (`35` classrooms, `679` students, `9,364` pairs, `15` teachers):**
  - *Calibration Subset:* `28` classrooms (`545` students, `7,492` pairs, `14` teachers).
  - *Model-Selection Subset:* `7` classrooms (`134` students, `1,872` pairs, `5` teachers).
- **Held-Out Evaluation Cohort (`9` classrooms, `160` students, `2,232` pairs, `8` teachers):** `3` Control (`Ctrl-C1..C3`), `3` GPT Base (`Base-B1..B3`), and `3` GPT Tutor (`Tutor-T1..T3`) classrooms (`1` per `Grade × Arm` cell).

**Holdout Provenance Rule:** Zero observations from the 9-classroom held-out cohort were used to fit weak-supervision NLP parameters, select observation likelihoods, tune priors, or calibrate MCMC chains (`verify_holdout_access_allowed` in `src/datasets/acquisition_and_synthetic.py`). Because full-cohort econometric table reproductions and descriptive checks preceded the frozen statistical analysis plan (`2026-12-05T09:37:14Z`), the 9-classroom partition is strictly designated as an **out-of-classroom predictive evaluation benchmark** rather than a blind prospective confirmatory sample. Initial single-shot evaluation outputs were sealed under SHA-256 checksums; subsequent 16,000-draw stability checks, linear/GLM baseline comparisons, teacher-block models, and leave-one-classroom-out (LOCO) folds are explicitly designated as post-evaluation analyses.

---

## 2. Prespecified Prediction Horizons and Evaluation Metrics

Out-of-classroom evaluation integrates over 5-node Gauss–Hermite classroom random effects ($\zeta_c$) and updates 15-node Gauss–Hermite student ability distributions ($u_i$) via Bayes' rule conditioning strictly on information available at each sequential horizon:
- **Horizon H1 (`Pre-Practice`):** Baseline covariates (`gpa_prev`, missing-GPA indicator, treatment arm, item identifiers) only.
- **Horizon H2 (`Practice Scores Only`):** `H1` plus binary Part-2 practice scores $y_{i,j}^{(2)}$.
- **Horizon H3 (`Primary Matched Horizon`):** `H2` plus observed AI engagement $U_{i,j} \in \{0, 1\}$ and outcome-blind Part-2 conversational features $(\hat{q}_{i,j}, s_{q,i,j})$.
- **Horizon H4 (`Longitudinal Session-4 Forecast`):** Predicts Session-4 closed-book exams ($s = 4$, $N = 500$) conditioning on `H3` plus past closed-book exam scores from Sessions 1–3 ($s \le 3$).

Evaluation metrics comprise summed marginal pointwise log-predictive density ($\text{ELPD}_{\text{marginal}}$), quadrature-approximated joint classroom-cluster log-predictive density across the nine clusters, continuous normalized $[0, 1]$ root-mean-square error (`RMSE`), mean absolute error (`MAE`), predicted zero-score probability $P(m = 0)$, randomized probability-integral-transform (`PIT`) 90% coverage, `4,000`-resample cluster-bootstrap confidence intervals, and exact two-sided $2^9 = 512$ classroom sign-flip randomization $p$-values.

---

## 3. Weakly Supervised Conversational Offloading Proxy & Blinded Annotation Protocol

### 3.1 Bilingual Structural Indicators and Dawid–Skene EM

Across the `4,531` active development-cohort dialogues (`3,617` English-dominant, `914` Turkish-dominant), six outcome-blind structural indicators were extracted from student turns:
1. Explicit direct-solution request phrases (English and Turkish imperatives, e.g., *"solve this"*, *"give me the final answer"*, *"bunu çöz"*, *"cevap kaç"*);
2. Unedited KaTeX / DOM copy-paste markup artifacts;
3. High token containment of the verbatim problem stem;
4. Absence of student intermediate algebraic equations or candidate reasoning;
5. Minimal student prompt length relative to stem length; and
6. Multi-turn persistence requesting final numerical answers.

These indicators were combined via a Covariate-Guided Dawid–Skene expectation–maximization (EM) model fitted exclusively on the development cohort to produce posterior offloading probabilities $\hat{q}_{i,j} \in (0, 1)$ and logit-scale measurement standard deviations $s_{q,i,j}$ (propagated via 10-node Gauss–Hermite quadrature in `Models D–F`). Binary agreement with deterministic bilingual rules is `87.9%` (`F1 = 0.882`: `88.1%` in English-dominant and `87.1%` in Turkish-dominant dialogues; `88.3%` under a reduced non-overlapping indicator set).

### 3.2 Blinded Human-Validation Protocol (`n_human = 0` in Current Study)

No human gold-standard offloading annotations exist in the upstream dataset, and zero synthetic labels are reported as human validation. For future validation by authorized bilingual raters under institutional ethics review, a stratified sample of $N_{\text{audit}} = 240$ active development conversations (`2` languages $\times$ `2` conclusion statuses $\times$ `3` proxy tertiles $\times$ `20` threads, seed `20261205`) should be coded blind to treatment arm, student/classroom IDs, GPA, scores, and automated $q_{i,j}$ values:
- **Domain A (Conversational Offloading, 3-level ordinal):** `0` = autonomous attempt / conceptual verification; `1` = brief procedural query or mixed interaction; `2` = verbatim stem delegation or direct final-answer demand (reporting quadratic-weighted Cohen's $\kappa_w$, Krippendorff's $\alpha$, and empirical calibration $\Pr(\text{Code}=2 \mid \hat{q}_{i,j})$).
- **Domain B (AI Conclusion & Observable Follow-Up):** Classifies assistant output into `V1_Correct_Final`, `V2_Explicit_Mathematical_Error`, `V3_Formatting_or_Ambiguous_Equivalent`, or `V4_Inconclusive_Socratic_Withheld`, and observable student follow-up into `S1_Visibly_Challenged`, `S2_Uncontested_Termination`, or `S3_Continued_Unchallenged`.
