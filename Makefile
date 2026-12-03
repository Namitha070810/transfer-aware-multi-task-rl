PY=PYTHONPATH=. ./.venv/bin/python
.PHONY: smoke test test-fast lint repro repro-fast pipeline-smoke figures
smoke:            ## step real Fetch and Meta-World environments
	$(PY) scripts/smoke.py
test:             ## full test suite (~1.5 min)
	$(PY) -m pytest -q tests
test-fast:        ## skip the slow end-to-end tests
	$(PY) -m pytest -q tests -m "not slow"
lint:
	./.venv/bin/ruff check src tests scripts
repro:            ## rebuild every report + figure from saved runs and verify against the committed numbers
	$(PY) scripts/reproduce.py
repro-fast:       ## same without figures
	$(PY) scripts/reproduce.py --no-figures
pipeline-smoke:   ## tiny end-to-end sweep -> metrics -> report in a temp folder
	$(PY) -m pytest -q tests/test_pipeline_e2e.py
figures:
	$(PY) scripts/make_figures.py
