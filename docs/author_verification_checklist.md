# Author Verification, Ethics, and Pre-Submission Checklist

**Manuscript Title:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Target Journal:** *Scientific Reports* (Nature Portfolio)

> **Provenance Note:** No surname, academic qualification, institutional affiliation, email address, ORCID, funding grant, local ethics protocol number, or completed human sign-off has been invented. All institutional and author-verification statements in `manuscript/main.tex`, `supplementary/supplementary_information.tex`, and `manuscript/cover_letter_scientific_reports.md` remain explicitly conditional until **Priya** completes the six checklists below.

---

## 1. Author Metadata Checklist

- [ ] **Full Publishing Name:** Confirm full legal/publishing name format in `manuscript/main.tex`, `supplementary/supplementary_information.tex`, `manuscript/cover_letter_scientific_reports.md`, and `CITATION.cff`.
- [ ] **Institutional Affiliation & Postal Address:** Replace `[Institutional Affiliation and Postal Address --- Pending Author Confirmation]`.
- [ ] **Corresponding Email & ORCID iD:** Replace `[Corresponding Email --- Pending Author Confirmation]` and provide authenticated ORCID iD in the submission portal.
- [ ] **Funding & Competing Interests:** Replace `[Pending Author Confirmation Prior to Submission.]` with confirmed statements (e.g., *"The author received no specific funding for this work."* and *"The author declares no competing interests."*).
- [ ] **Author Contributions:** Confirm that the Author Contributions statement accurately reflects activities performed and verified by Priya.

---

## 2. Secondary-Data Ethics Confirmation Checklist

- [ ] **Home-Institution Ethics Determination:** Confirm with the author's institutional review board / research ethics office whether computational secondary analysis of publicly downloadable de-identified datasets requires a formal exemption / Not Human Subjects Research determination or requires no separate review.
- [ ] **Upstream Ethics Citations Verified:** Bastani et al. (2025, University of Pennsylvania IRB `#853745` exempt); Kestin et al. (2025, Harvard CUHS); ProgFeed (2026, UMass Amherst IRB); Heshmati (2026, institutional ethics review); FLoRA (2026, Peking University ethics review).
- [ ] **Update Declarations Placeholder:** Replace `[Pending Author Institutional Confirmation Prior to Submission]` in `manuscript/main.tex` and `manuscript/cover_letter_scientific_reports.md`.

---

## 3. Data-Use & Privacy Compliance Checklist

- [ ] Run `python scripts/audit_public_release_privacy.py` and confirm `PASS` (`0` violations).
- [ ] Confirm zero raw participant CSVs, conversation transcripts, or student-level `.nc` posterior archives exist in the repository (`data/raw/` contains `.gitkeep` only).
- [ ] Confirm `LICENSE` scopes the MIT software licence strictly to original code and excludes third-party datasets (noting `obastani/GenAICanHarmLearning` specifies `license: null`).

---

## 4. Independent Scientific Verification Checklist

- [ ] **Dataset & Transcript Counts (`docs/dataset_documentation.md`):** Verify Bastani (`839` non-honors students, `44` classes, `18` teachers, `11,596` pairs = `9,364` development + `2,232` held-out; `670` flagged `GPT Base` threads = `236` explicit-wrong + `38` contradictory + `396` error-prone non-matching), ProgFeed (`215` total / `205` withdrawal students), and FLoRA (`117` total / `n = 29` strict GPT-4 AI arm).
- [ ] **Bayesian Convergence & Teacher Sensitivity (`docs/statistical_validation.md`):** Verify `16,000` `float64` posterior draws (`0` divergences, scalar split-$\hat{R} \le 1.0038$) across `Models A–F` and teacher fixed-effect reconciliation (`-4.73 pp` Full 44; `-4.78 pp` Dev 35 vs. `-5.44 pp` published *PNAS* ITT).
- [ ] **Mathematical & Solver Proofs (`docs/mathematical_framework.md`, `docs/numerical_validation.md`):** Verify `Models A–F` equations, Feller $2a \ge \sigma^2, 2b \ge \sigma^2$ boundary conditions, Chang–Cooper Fokker–Planck positivity, quadrature sweeps, and nested Monte Carlo variance decomposition.
- [ ] **Clean-Environment Reproduction (`docs/reproducibility.md`):** Execute tests, smoke pipeline, summary figures, and LaTeX builds in a clean environment.
- [ ] **Full Manuscript & Supplement Review:** Read every page of `manuscript/main.pdf` and `supplementary/supplementary_information.pdf` and update Author Contributions to past tense *only after* completing independent verification.

---

## 5. Generative AI Disclosure Verification

- [ ] Review and approve the concise disclosure in the **Methods** section of `manuscript/main.tex` (*Use of generative AI and computational provenance*), confirming compliance with *Scientific Reports* / Nature Portfolio editorial policy.

---

## 6. Final Release & Submission Sign-Off

- [ ] Recompile `manuscript/main.pdf` and `supplementary/supplementary_information.pdf` after replacing all bracketed placeholders and verify zero placeholders remain.
- [ ] Authorize public push of `ai-assisted-learning-dynamics` (`v1.0.0`), mint archival DOI (e.g., Zenodo), and insert code DOI into **Code availability** prior to journal submission.
