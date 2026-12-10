SHELL := /bin/bash
PYTHON ?= python3.11

install:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -e ".[dev]"
	cd simulation && npm ci && npm run build

start:
	@test -f data/processed/swat_test.parquet || .venv/bin/python -m swatad.convert
	@scripts/start.sh

.PHONY: install start
