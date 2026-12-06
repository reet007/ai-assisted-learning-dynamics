# Scientific Limitations and Scope Boundaries

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya

---

## 1. Measurement Horizon: Same-Session Testing vs. Multi-Day Retention

1. **Immediate Within-Session Examinations:** In Bastani et al. (2025), closed-book Part-3 exams occurred immediately after Part-2 assisted practice within the same 90-minute class period (following an approximately 15-minute teacher review in Part 1 and brief board display of final answers upon collecting Part-2 worksheets). Parameters calibrated on this dataset ($\delta_0, \tau_{\text{Base}}, \tau_{\text{Tutor}}, \beta_{\text{err}}$) therefore quantify **immediate post-practice independent performance**, not multi-day memory consolidation or biological forgetting.
2. **Delayed-Retention Identifiability:** In Heshmati (2026), Experiment 1 ($n = 34$) exhibits a large differential shift from assisted Day-1 comprehension to unaided Day-7 recall (`+47.65 pp`, $p = 2.32 \times 10^{-14}$) alongside a non-significant final Day-7 unaided recall difference (`-3.09 pp [-8.66, +2.48]`, $p = 0.2672$), whereas Experiment 2 ($n = 45$) shows a modest Day-7 unaided deficit (`-6.00 pp [-10.92, -1.08]`, $p = 0.0179$). Because Day-1 scores in the AI arm are assisted while Day-7 scores are unaided, biological forgetting hazards cannot be identified from raw Day-1-to-Day-7 drops without separately measuring initial unaided encoding.

---

## 2. Observational Post-Treatment Proxies vs. Randomized Treatment Contrasts

1. **Self-Selected Engagement and Prompting:** While classroom assignment (`Control`, `GPT Base`, `GPT Tutor`) was randomized within teachers (`-5.435 pp`, $p = 0.0197$, in Bastani et al.'s teacher-FE specification; `-4.73 pp` to `-4.78 pp` in our Bayesian teacher-FE models), student chat initiation ($U_{i,j}$), prompt phrasing ($q_{i,j}$), and item-level GPT-4 error susceptibility ($1 - A_j$) are **observational post-treatment or cross-item variables**.
2. **Interpretation of Mundlak Slopes:** In 16,000-draw `Model D`, the strong between-student offloading association (`-13.73 pp [-18.26, -9.21]`) attenuates sharply within students (`-0.63 pp [-2.49, +1.28]`, $\Pr(<0) = 0.738$). This neither establishes immutable psychological traits nor proves that direct solution copying is harmless: modest immediate within-student penalties of `1–3 pp` remain statistically compatible with the data ($p_{\text{TOST,EIV}} = 0.1439$ at $\pm 2\text{ pp}$ and $0.0573$ at $\pm 3\text{ pp}$).
3. **Interpretation of $\beta_{\text{err}}$:** Item-level GPT-4 benchmark error rates ($1 - A_j$) co-vary with multi-step mathematical complexity, and absence of a recorded student challenge in `83.58%` (`560 / 670`) of flagged `GPT Base` dialogues indicates only that the response ended uncontested in recorded text—not that the student accepted an erroneous derivation off-screen. Accordingly, $\beta_{\text{err}} = 0.115$ (`[0.027, 0.203]`, `-3.21 pp` at $A_j = 0, q = 1$) is strictly an **observational predictive interaction**.

---

## 3. Weak-Supervision NLP Proxy Without Human Gold Labels

Internal cognitive load and memory processes were not directly measured. Our NLP measure ($q_{i,j}$) is a **weakly supervised conversational offloading proxy** (`n_human = 0`); its `87.9%` binary concordance (`F1 = 0.882`) reflects agreement between Covariate-Guided Dawid–Skene EM and deterministic bilingual structural rules rather than human-validated accuracy. Future validation using the blinded bilingual protocol in [`docs/methodology.md`](methodology.md) is required before treating $q_{i,j}$ as a validated psychometric instrument.

---

## 4. Cluster Sample Size, Holdout Governance, and Predictive Parsimony

1. **Cluster Precision & Teacher-Block Sparsity:** Classroom inference rests on $G = 44$ non-honors classrooms (`35` development, `9` held-out), where 7 of 18 teachers taught only a single classroom and only 4 teachers paired `Control` directly with `GPT Base`. Teacher-specific random treatment slopes are empirically unidentifiable (`53` boundary-funnel divergences), and exchangeable classroom credible intervals remain wide (`[-7.03, +5.18] pp`).
2. **Held-Out Partition Role:** Because full-cohort table reproductions preceded the frozen statistical analysis plan, the 9-classroom held-out partition serves as an **out-of-classroom predictive evaluation benchmark**, not a blind prospective confirmatory sample.
3. **Out-of-Sample Tie & Linear Point-Prediction Baseline:** Across the $2,232$ held-out pairs, `Model B` captures nearly all discrete-rubric ELPD gains over `Model A` (`+22.73` nats), `Models B, C, and E` are practically tied within `0.81` nats total (`-3724.84`, `-3724.39`, `-3725.20`), and unconstrained linear `OLS` achieves lower continuous point RMSE (`0.3040` vs. `0.3150–0.3155`).

---

## 5. External Generalizability & Continuous-Time SDE Scope

1. **Domain Specificity:** Frozen high-school mathematics parameters fail zero-shot (`Tier 1`) transfer to university physics (`RMSE = 0.471`), introductory programming (`RMSE = 0.625`), and prose recall (`RMSE = 0.435`).
2. **External Modality & Power Limits:** Public Kestin et al. (2025) data omit explicit week/topic indicators (`122/194` complete crossover students); ProgFeed (`205` withdrawal students) rules out large (`> 11 pp`) post-withdrawal drops (`-0.78 pp [-10.63, +9.08]`) rather than proving exact zero effect; and FLoRA's strict GPT-4 AI interface-transition slope (`n = 29`, `+16.75 pp [-18.32, +51.82]`, $p = 0.358$) is exploratory and underpowered.
3. **Unidentified SDE Scenario Parameters:** Continuous-time passive decay ($b$) and diffusion volatility ($\sigma$) in the bounded Jacobi SDE are **unidentified scenario parameters** without multi-wave delayed testing; implicit-Lamperti trajectory stepping is valid only on Feller's entrance domain $2a \ge \sigma^2, 2b \ge \sigma^2$, and discrete log-odds shifts correspond to affine Jacobi drift only locally around interior mastery levels.
