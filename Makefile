PYTHON ?= python
PYTEST ?= pytest

.PHONY: test smoke verify-data privacy-audit figures manuscript

test:
	$(PYTEST) tests/ -v

smoke:
	$(PYTHON) scripts/run_synthetic_smoke_pipeline.py --config configs/synthetic_ci.yaml

verify-data:
	$(PYTHON) scripts/verify_upstream_datasets.py --data-root data/raw

privacy-audit:
	$(PYTHON) scripts/audit_public_release_privacy.py

figures:
	$(PYTHON) scripts/generate_figures_from_summary.py

manuscript:
	cd manuscript && tectonic -X compile main.tex
	cd supplementary && tectonic -X compile supplementary_information.tex
