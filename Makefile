# Thin wrapper: every target calls the Python CLI, which also works on Windows
# without make (e.g. `python -m forecast data --sample`).
PY ?= python
ARGS ?=

.PHONY: data eda train quantiles simulate test

data:
	$(PY) -m forecast data $(ARGS)

eda:
	$(PY) -m forecast eda $(ARGS)

train:
	$(PY) -m forecast train $(ARGS)

quantiles:
	$(PY) -m forecast quantiles $(ARGS)

simulate:
	$(PY) -m forecast simulate $(ARGS)

test:
	$(PY) -m pytest -q
