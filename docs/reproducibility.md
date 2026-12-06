# Computational Reproducibility and Clean-Environment Verification

**Repository:** `ai-assisted-learning-dynamics` (`v1.0.0`)  
**Author:** Priya  
**Verification Status:** **PASS (`12 / 12` clean-room stages exited with code `0`; zero numerical drift from validated archive)**

---

## 1. Clean-Environment Verification Protocol

To verify standalone reproducibility without relying on the development workspace, all public tracked files of `ai-assisted-learning-dynamics` were copied into a fresh temporary directory outside the repository (`0` cached `.pyc` files, `0` pre-existing virtual environments, `0` raw participant CSVs, `0` conversation transcripts, and `0` NetCDF `.nc` student-posterior archives), and a new isolated CPython `3.12.16` virtual environment was created and tested end-to-end.

### Exact Execution Commands

```bash
# 1. Create fresh isolated Python 3.12 virtual environment and install package + dev extras
uv venv .venv --python 3.12
uv pip install --python .venv -e ".[dev]"

# 2. Verify all scientific subpackages and 64-bit JAX precision
.venv/bin/python -c "import src.datasets, src.models, src.inference, src.statistics, src.simulation, src.visualization, jax; print('JAX_X64=', jax.config.read('jax_enable_x64'))"

# 3. Execute automated unit, mathematical, solver, teacher-mode NUTS, and privacy test suite
.venv/bin/python -m pytest tests/ -v

# 4. Run end-to-end synthetic cluster-RCT smoke pipeline (zero restricted data required)
.venv/bin/python scripts/run_synthetic_smoke_pipeline.py --config configs/synthetic_ci.yaml

# 5. Verify upstream dataset SHA-256 checksums
.venv/bin/python scripts/verify_upstream_datasets.py --data-root data/raw

# 6. Regenerate verification figures directly from non-identifiable summary outputs
.venv/bin/python scripts/generate_figures_from_summary.py

# 7. Run automated privacy, classroom-identifier, local-path, and secrets scanner
.venv/bin/python scripts/audit_public_release_privacy.py

# 8. Compile main manuscript and supplementary information PDFs
cd manuscript && tectonic -X compile main.tex && cd ..
cd supplementary && tectonic -X compile supplementary_information.tex && cd ..
```

*(On Windows PowerShell, substitute `.venv\Scripts\python.exe` for `.venv/bin/python` and `;` for `&&`.)*

---

## 2. Recorded Clean-Environment Stage Timings and Results

| Stage | Verification Scope | Exit Code | Wall Time (s) | Verified Result |
| :--- | :--- | :---: | :---: | :--- |
| `01_create_fresh_venv` | Isolated CPython `3.12.16` virtual environment (`uv venv .venv`) | `0` | `0.04` | Clean `.venv` created outside workspace |
| `02_install_package_dev` | Editable build + dependency installation (`uv pip install -e ".[dev]"`) | `0` | `4.47` | `44` packages installed cleanly from `pyproject.toml` |
| `03_module_imports` | Import all 6 subpackages + verify `jax_enable_x64` | `0` | `22.92` | `JAX_X64= True` verified |
| `04_pytest_suite` | `12` automated unit, mathematical, solver, NUTS, and privacy tests | `0` | `38.03` | **`12 passed`** (`0` failures, `0` errors) |
| `05_synthetic_smoke_pipeline` | Synthetic cluster-RCT $\to$ Mundlak/TOST $\to$ `GLM_OrderedHurdle` $\to$ `float64` NUTS (`Model_E`) $\to$ Feller `2a >= sigma^2` Jacobi solver $\to$ Chang–Cooper PDE positivity (`min p_j > 0`, mass error `< 1e-11`) $\to$ nested MC $\to$ PDF plot | `0` | `29.12` | Generated `synthetic_smoke_summary.pdf` cleanly |
| `06a_verify_upstream_empty_raw_dir` | Graceful reporting when restricted raw files are absent | `0` | `0.66` | Reported `9 missing`, `0 mismatched` |
| `06b_verify_upstream_staged_checksums` | Read-only SHA-256 verification against staged upstream archives | `0` | `0.82` | **`9 / 9` upstream files SHA-256 verified (`0` mismatched)** |
| `07_generate_summary_figures` | Summary figure reproduction from `results/manuscript_results.json` | `0` | `1.27` | Reproduced 3 verification PDFs (`12-stage`, `teacher sensitivity`, `16k R-hat`) |
| `08_privacy_and_secrets_audit` | Repository-wide extension, path, identifier, and credential scan | `0` | `0.79` | **`PASS` (`0` violations)** |
| `09_compile_manuscript_pdf` | `tectonic -X compile main.tex` (`BibTeX` + 3 TeX passes) | `0` | `1.28` | Wrote 14-page `main.pdf` (`442.2 KiB`, `0` TeX warnings) |
| `10_compile_supplementary_pdf` | `tectonic -X compile supplementary_information.tex` | `0` | `1.22` | Wrote 9-page `supplementary_information.pdf` (`526.7 KiB`, `0` TeX warnings) |
| `11_numerical_consistency_vs_archive` | Exact numerical comparison against archived validation registry | `0` | `0.01` | **`0.0` discrepancy across all validated estimands, ELPDs, and counts** |

---

## 3. Deterministic Seeds and Numerical Consistency Notes

1. **Zero Drift Relative to Validated Release Candidate:** All empirical counts (`839` students, `44` classes, `11,596` pairs, `7,089` threads), 16,000-draw posterior summaries (`-0.75 pp` exchangeable `Model E`, `-4.73 pp` Full-44 Teacher FE, `-13.73 pp` between-student offloading, `-0.63 pp` within-student offloading, $\beta_{\text{err}} = 0.115$), held-out metrics (`-3724.84` `Model B`, `-3724.39` `Model C`, `-3725.20` `Model E`, `OLS` RMSE `0.3040`), nested Monte Carlo contrasts (`-0.59 pp`, `ESS = 1,984.4`, `MCSE = 0.069 pp`), and external dataset estimates are **bit-for-bit identical** to the validated research archive, and all sealed single-shot evaluation hashes remain untouched.
2. **Expected Cross-Platform Floating-Point Tolerances:** Re-running full 16,000-draw `float64` NUTS chains from scratch across different CPU SIMD instruction sets (`AVX2` vs. `ARM Neon`) with fixed PRNG seed `20261205` reproduces posterior means within standard Monte Carlo standard error (`MCSE <= 2.39%` of posterior SD; `< 0.07 pp` on treatment contrasts) and Gauss–Hermite predictive integrals to `< 3e-7` nats per observation.
