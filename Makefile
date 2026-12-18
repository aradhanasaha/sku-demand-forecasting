# Thin wrapper: every target calls the Python CLI, which also works on Windows
# without make (e.g. `python -m forecast data --sample`).
PY ?= python
ARGS ?=

.PHONY: data eda train simulate test

data:
	$(PY) -m forecast data $(ARGS)

eda:
	$(PY) -m forecast eda $(ARGS)

train:
	$(PY) -m forecast train $(ARGS)

simulate:
	$(PY) -m forecast simulate $(ARGS)

test:
	$(PY) -m pytest -q
