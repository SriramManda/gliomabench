PYTHON ?= python3
CONFIG ?= configs/default.yaml

.PHONY: install test lint run real diagram digest app clean all

install:
	pip install -e ".[app,dev]"

test:
	pytest -v

lint:
	ruff check src tests scripts app

run:
	gliomabench run --config $(CONFIG)

real:
	gliomabench fetch --config configs/real_tcga.yaml
	gliomabench run --config configs/real_tcga.yaml

diagram:
	$(PYTHON) scripts/build_diagram.py

digest:
	$(PYTHON) scripts/build_digest.py

app:
	streamlit run app/dashboard.py

clean:
	rm -rf reports/metrics reports/biomarkers reports/figures .pytest_cache .ruff_cache

all: lint test run diagram digest
