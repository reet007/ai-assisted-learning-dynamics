# Software Licensing, Third-Party Attribution, and Privacy Audit

**Repository:** `ai-assisted-learning-dynamics` (`v1.0.0`)  
**Author:** Priya  
**Audit Verdict:** **PASS (`0` privacy, identifier, local-path, credential, or licensing violations)**

---

## 1. Scope of the MIT Software Licence

All Python source modules (`src/`), executable scripts (`scripts/`), automated test suites (`tests/`), YAML configurations (`configs/`), synthetic cohort generators, figure-rendering scripts, and LaTeX manuscript and supplementary files in `ai-assisted-learning-dynamics` were written originally for this study. No code was copied from copyleft (`GPL`/`AGPL`/`LGPL`) or proprietary sources. Accordingly, the **MIT Licence** in [`LICENSE`](../LICENSE) and [`CITATION.cff`](../CITATION.cff) applies validly and exclusively to the original software code in this repository.

---

## 2. Third-Party Empirical Dataset Licensing & Non-Redistribution Compliance

Publication licences on journal articles do not automatically grant redistribution rights over companion data repositories. Zero third-party raw participant files are redistributed in this repository:

| Dataset | Upstream Source & Persistent Identifier | Article Licence | Data Repository Licence | Redistributed Here? | Repository Compliance |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Bastani et al. (2025)** | *PNAS* `10.1073/pnas.2422633122`; `github.com/obastani/GenAICanHarmLearning` (`commit 2f63dae`) | CC BY-NC-ND 4.0 | **`license: null`** (All rights reserved; no open data licence) | **No (`0` files)** | Raw CSVs, student conversation transcripts, and participant-level `.nc` posteriors excluded; acquisition & SHA-256 verification in [`data/README.md`](../data/README.md). |
| **Kestin et al. (2025)** | *Scientific Reports* `10.1038/s41598-025-97652-6`; `github.com/HarvardAItutor/Study-Data-v4` | CC BY 4.0 | CC BY 4.0 (Supplementary `.dta`) | **No (`0` files)** | Excluded from repository; full attribution in `LICENSE`, `data/README.md`, and `references.bib`. |
| **ProgFeed (2026)** | `github.com/umass-ml4ed/progFeed-dataset-public` | Companion preprint | CC BY 4.0 | **No (`0` files)** | Excluded from repository; full attribution in `LICENSE`, `data/README.md`, and `references.bib`. |
| **Heshmati (2026)** | Zenodo `10.5281/zenodo.23749606` | Dataset record | CC BY 4.0 | **No (`0` files)** | Excluded from repository; SHA-256 hashes & attribution in `LICENSE` and `data/README.md`. |
| **FLoRA (2026)** | Figshare `10.6084/m9.figshare.33112322.v1` | Companion preprint | CC BY 4.0 | **No (`0` files)** | Excluded from repository; full attribution in `LICENSE`, `data/README.md`, and `references.bib`. |

---

## 3. Open-Source Dependency Compatibility

All runtime and development Python packages declared in [`pyproject.toml`](../pyproject.toml) and [`uv.lock`](../uv.lock) carry permissive OSI-approved licences compatible with MIT software distribution:
- **BSD-3-Clause:** `numpy`, `scipy`, `pandas`, `statsmodels`
- **Apache-2.0:** `jax`, `jaxlib`, `numpyro`, `arviz`, `pyarrow`
- **PSF / Matplotlib Permissive:** `matplotlib`
- **MIT:** `pyyaml`, `pytest`, `openpyxl`

---

## 4. Automated Privacy, Identifier, and Secrets Verification

Running `python scripts/audit_public_release_privacy.py` enforces four automated checks across every file in the repository (with a ready-to-enable GitHub Actions CI template in `configs/github_actions_ci.yml`):
1. **Forbidden Extensions Blocked:** Verifies `0` files matching `.nc`, `.parquet`, `.dta`, `.xlsx`, `.omv`, `.gz`, `.pkl`, `.secret`, `.key`, or `.env`.
2. **Zero Participant-Specific Posteriors:** Individual student (`z_stu`) and classroom (`zeta_class`) MCMC chains are excluded; only aggregated population parameter summaries are distributed in `results/`.
3. **Classroom Identifier Anonymization:** School section codes from Bastani et al. (2025) are mapped to anonymized arm-indexed labels (`Ctrl-C1..C3`, `Base-B1..B3`, `Tutor-T1..T3`) across all public CSVs, JSON registries, and figures.
4. **Zero Local Paths or Credentials:** Verifies `0` matches for workstation user paths (`C:\Users\...`, `C:/Users/...`, `/Users/...`) and API/OAuth tokens.
