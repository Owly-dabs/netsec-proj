SHELL := /bin/bash
PYTHON ?= python3.11

install:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -e ".[dev]"
	cd simulation && npm ci && npm run build

start:
	@test -f data/processed/swat_test.parquet || .venv/bin/python -m swatad.convert
	trap 'kill 0' INT TERM EXIT; .venv/bin/python -m swatad.serve & \
	until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 1; done; \
	cd simulation && DETECTOR_URL=http://127.0.0.1:8000 npm start

.PHONY: install start
