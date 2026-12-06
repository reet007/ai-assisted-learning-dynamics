# Empirical Dataset Accounting, Transcript Taxonomy, and External Benchmarks

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Data Sources:** `data/README.md`, `results/dataset_cohort_summary.json`, `results/manuscript_results.json`

---

## 1. Primary Field Experiment — Bastani et al. (2025, *PNAS*)

All participant, classroom, teacher, item-pair, and transcript counts were verified deterministically against the upstream replication tables (`commit 2f63dae`):

| Cohort / Observational Stratum | Unique Students | Classrooms | Teachers | Student-Sessions | Matched Item Pairs (`48` items) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw enrolled cohort (`Honors in {0, 1}`) | `943` | `50` | `20` | `3,255` | `13,020` (`+2,395` unmapped practice rows) |
| Honors track excluded (`Honors == 1`) | `104` | `6` | `4` (`2` shared) | `356` | `1,424` |
| **Non-honors analytic cohort (`Honors == 0`)** | **`839`** | **`44`** | **`18`** | **`2,899`** (`2,848` complete GPA/grader) | **`11,596`** (`11,392` complete-case; `+2,131` unmapped) |
| — `Control` arm | `320` | `17` | --- | `1,076` | `4,304` |
| — `GPT Base` arm | `242` | `13` | --- | `866` | `3,464` |
| — `GPT Tutor` arm | `277` | `14` | --- | `957` | `3,828` |
| **Development cohort (`train + selection`)** | **`679`** | **`35`** | **`15`** | `2,341` | **`9,364`** |
| — Calibration subset (`28` classes) | `545` | `28` | `14` | `1,873` | `7,492` |
| — Model-selection subset (`7` classes) | `134` | `7` | `5` | `468` | `1,872` |
| **Held-out evaluation cohort (`3` per arm)** | **`160`** | **`9`** | **`8`** (`3` unseen) | `558` | **`2,232`** |

### Treated Item-Pair & Dialogue Log Accounting

- **Treated Matched Item Pairs (`GPT Base` + `GPT Tutor`):** `7,292` total = **`5,740` active AI pairs** ($\ge 1$ logged student turn) + **`1,552` zero-chat pairs** (`92` late-laptop session rows + `292` whole-session non-use + `1,168` selective item skips within active sessions).
- **Raw Dialogue CSV (`64,486` rows):** `7,089` `system` headers + `28,666` `user` turns + `28,731` `assistant` turns across `7,089` threads (`5,900` threads on the `48` mapped problems = `5,740` unique pairs + `160` thread reopens; `1,039` threads on the `9` unmapped practice items; `150` threads outside graded worksheets).

### Mutually Exclusive Transcript Conclusion Taxonomy (Development Cohort, `4,531` Active Chats)

| Mutually Exclusive Category | `GPT Base` (`N = 2,208` active) | `GPT Tutor` (`N = 2,323` active) | Classification Rule |
| :--- | ---: | ---: | :--- |
| `1. Non-conclusive / Socratic hint` | `1,040` (`47.10%`) | `1,880` (`80.93%`) | Assistant withholds final answer or ends mid-scaffolding |
| `2. Verified correct conclusion` | `439` (`19.88%`) | `248` (`10.68%`) | Final conclusion matches verified mathematical solution |
| `3. Non-matching on high-accuracy item` ($1 - A_j < 0.30$) | `59` (`2.67%`) | `14` (`0.60%`) | Treated conservatively as benign algebraic/formatting variant |
| `4. Explicit known-wrong derivation` | `236` (`10.69%`) | `49` (`2.11%`) | Matches documented GPT-4 error derivation (`-2.23 ± 2.07 pp` on Part 2) |
| `5. Contradictory / hedged conclusion` | `38` (`1.72%`) | `19` (`0.82%`) | Matches both correct and erroneous candidates across turns |
| `6. Non-matching on error-prone item` ($1 - A_j \ge 0.30$) | `396` (`17.93%`) | `113` (`4.86%`) | Unmatched final answer on error-susceptible problem (`-9.85 ± 3.10 pp` overall non-matching) |
| **Sum of Flagged Error Strata (`4 + 5 + 6`)** | **`670` (`30.34%` active / `57.36%` conclusive)** | **`181` (`7.79%` active)** | `560 / 670` (`83.58%`) uncontested and `110 / 670` (`16.42%`) visibly challenged in `GPT Base` |

*(Note: Summing all non-matching conclusions `396 + 59 = 455` with explicit known-wrong `236` yields `691` because `59` high-accuracy formatting variants are not counted as flagged errors while `38` contradictory threads are included in the `670` flagged total: `236 + 38 + 396 = 670`.)*

---

## 2. External Evaluation Datasets and Cross-Domain Reconciliations

1. **Kestin et al. (2025, *Scientific Reports*, University Physics):**
   - `316` valid student-session observations across `194` unique students (`122` complete two-arm crossover students, `52` control-only, `20` AI-only).
   - Student-clustered ANCOVA: **`+11.67 pp [+7.75, +15.59]`** ($p = 5.27 \times 10^{-9}$); complete-crossover within-student FE: **`+10.32 pp [+4.39, +16.24]`** ($p = 6.50 \times 10^{-4}$). Public Stata file omits explicit week/topic indicators.
2. **ProgFeed (2026, UMass CS110 Introductory Programming):**
   - `17,385` code submissions across **`215` unique students overall** (`12` labs). On unassisted withdrawal labs 10–11, **`205` unique students** contributed `386` student–lab pairs and `1,415` unit-test trajectories (an earlier `491` figure reflected maximum sparse numeric student ID `S489` rather than unique participants).
   - Student-clustered withdrawal final-score slope on prior AI-explanation exposure: **`-0.78 pp [-10.63, +9.08]`** ($p = 0.877$; student-collapsed slope `-2.77 pp`, $p = 0.614$).
3. **Heshmati (2026, Zenodo Delayed 7-Day Prose Recall):**
   - *Experiment 1* (`n = 34` within-subject participants, `1,360` trials): Day-1 assisted comprehension `91.9%` vs. `47.4%` self-reliant; Day-7 unaided recall `66.9%` vs. `70.0%`; exact paired $t_{33}$ assisted-to-unaided differential shift **`+47.65 pp [+40.08, +55.21]`** ($p = 2.32 \times 10^{-14}$), versus final Day-7 unaided recall difference **`-3.09 pp [-8.66, +2.48]`** ($p = 0.2672$).
   - *Experiment 2* (`n = 45`, `1,800` trials): Day-7 unaided recall difference **`-6.00 pp [-10.92, -1.08]`** (paired $t_{44} = -2.46$, $p = 0.0179$; differential shift `+53.56 pp`).
4. **FLoRA (Li et al., 2026, Figshare Multimodal Academic Writing):**
   - `117` total participants across four conditions: `31` Control (`CN`), **`29` GPT-4 AI (`AI`)**, `29` rule-based scaffolding (`CL`), and `28` human-educator chat (`HE`). Multi-resolution scrolling invalidated static pixel gaze areas of interest and pupillometry was excluded.
   - Restricting strictly to the **`n = 29` GPT-4 AI participants** (excluding `HE` human-educator chat logs that shared Moodle `CHATGPT_*` container labels), the post-test transfer slope on interface transitions from ChatGPT back to source readings is **`+16.75 pp [-18.32, +51.82]`** ($p = 0.358$; vs. `+12.62 pp`, $p = 0.600$ in `HE` $n = 26$).
5. **Failed Zero-Shot Parameter Transfer (`Tier 1`):** Applying frozen high-school mathematics parameters without recalibration failed across physics (`RMSE = 0.471`), programming (`RMSE = 0.625`), and prose recall (`RMSE = 0.435`).
