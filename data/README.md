# Deterministic Data Acquisition, Licences, & Privacy Guide

> **Important Legal & Privacy Notice:**  
> In compliance with upstream repository terms and minor-participant privacy protections, **zero raw third-party datasets, zero student conversation transcripts, and zero participant-level posterior random-effect archives (`*.nc`) are redistributed in this repository**.

---

## 1. Upstream Datasets, Persistent Identifiers, Licences, and Checksums

Stage downloaded files locally under `data/raw/` (which is excluded from Git via `.gitignore`) and run `python scripts/verify_upstream_datasets.py --data-root data/raw` to verify SHA-256 checksums before executing empirical analyses.

### 1.1 Primary Field Experiment — Bastani et al. (2025, *PNAS*)
- **Publication DOI:** `10.1073/pnas.2422633122` (Article text: CC BY-NC-ND 4.0; University of Pennsylvania IRB `#853745` exempt).
- **Upstream GitHub Archive:** `https://github.com/obastani/GenAICanHarmLearning` (`commit 2f63dae`).
- **Repository Data Licence:** **None specified (`license: null`)** — all rights reserved by upstream authors; **redistribution prohibited**.
- **Target Local Path:** `data/raw/bastani_pnas2025/`
- **Required Files & Expected SHA-256 Checksums:**
  - `main_regressions/final_data.csv` (`470,993` bytes): `430055B4633EAAF87879BB38EB4B1C9425B91E1D7F529029DC1883E33D91DF0A`
  - `main_regressions/problem_part2.csv` (`1,398,720` bytes): `7A6A3D95B2375435600ECE0B266A83813D0A8C8689E197F6558767F1C8200745`
  - `main_regressions/problem_part3.csv` (`1,211,266` bytes): `11BFA5753D9AFEA8185A724EA2EBF940A435D7D860D43BE3DCFC2EFD09DD191B`
  - `main_regressions/problem_mapping.csv` (`825` bytes): `D8B86277EC97BA0BBCA7A094304F2B98129015D52B7170937EAC4F28F0D9D4B6`
  - `main_regressions/gpt_answers_full.csv` (`730,555` bytes): `728858E1009B8719DD325993BADC56E8363085E429316CB0ED04EAEFDAE3820B`
  - `text_analysis/data/raw/valid_student_data_w_time_stamp.csv` (`40,795,546` bytes): `D53061D3C986DE64B81452E3ECC8DA531E8FF05A3CBB2A3E72686DE72829F08F`

### 1.2 External Evaluation Datasets
1. **Kestin et al. (2025, *Scientific Reports*):** `10.1038/s41598-025-97652-6` (CC BY 4.0) $\to$ `data/raw/kestin_scirep2025/Harvard_AI_Tutor_Study_Data.dta` (`SHA-256: 362B26D84D01024E3C77E172D929E2BF8CBB3C7B09A9ACD64757B9C0C1BD117E`).
2. **ProgFeed (2026, UMass CS110):** `https://github.com/umass-ml4ed/progFeed-dataset-public` (CC BY 4.0) $\to$ `data/raw/progfeed_2026/`.
3. **Heshmati (2026, Delayed 7-Day Retention):** Zenodo `10.5281/zenodo.23749606` (CC BY 4.0) $\to$ `data/raw/heshmati_zenodo2026/heshmati_exp1.xlsx` (`9EEEB54EC1C54C66BAE6706A8E0398620EEB00E2B740155E605CFBFE8983D56B`) and `heshmati_exp2.xlsx` (`EC412385DB43ACA6E72B9EA098B087BA5CD1D365578F3A379F6FD62CDCA02108`).
4. **FLoRA Multimodal Writing Dataset (2026):** Figshare `10.6084/m9.figshare.33112322.v1` (CC BY 4.0) $\to$ `data/raw/flora_2026/`.

---

## 2. Public Continuous Integration Without Restricted Data

Ordinary automated tests (`pytest tests/ -v` and `python scripts/run_synthetic_smoke_pipeline.py`) use `src.datasets.generate_synthetic_cluster_rct` to synthesize realistic cluster-randomized educational datasets in memory, requiring **zero restricted participant files**.
