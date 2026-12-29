# AfriFlood pipelines. Personal settings (cluster user, allocation) go in an
# untracked local.mk, e.g.:
#   NARVAL_USER = jdoe
#   ACCOUNT     = def-mypi
-include local.mk

NARVAL      ?= $(NARVAL_USER)@narval.alliancecan.ca
REMOTE_CODE  = projects/$(ACCOUNT)/$(NARVAL_USER)/AfriFlood
REMOTE_WORK  = /scratch/$(NARVAL_USER)/afriflood
BASINS       = benoue logone niger_niamey inner_niger_delta sudd ubangi tana shabelle shire okavango

.PHONY: install test lint format api africa figures videos paper robustness-summary \
        narval-check narval-sync narval-sync-data narval-robustness narval-fetch

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	black --check .

format:
	ruff check --fix .
	black .

api:
	uvicorn afriflood.api.app:app --reload

# ---------------------------------------------------------------- analysis
# Pan-African label-bias table (extracts nothing; reads data/raw/ee/<basin>/)
africa:
	python scripts/africa_summary.py

# Excalidraw scenes from run outputs (export to SVG/PNG: python scripts/figure_server.py)
# README animations: flood season (from the model) and app tour (needs `afriflood serve`)
videos:
	python scripts/make_video.py --basin benoue
	python scripts/make_ui_tour.py --basin benoue

figures:
	python scripts/make_figures.py

# Local paper build, only if a paper/overleaf/ folder exists (it is not tracked)
paper: africa figures
	@if [ -d paper/overleaf ]; then \
	  python paper/overleaf/make_tables.py >/dev/null && \
	  cd paper/overleaf && latexmk -pdf -interaction=nonstopmode -quiet main.tex >/dev/null && \
	  rm -f afriflood-overleaf.zip && \
	  zip -q -r afriflood-overleaf.zip main.tex references.bib tables figures OVERLEAF.md && \
	  echo "paper/overleaf/main.pdf + afriflood-overleaf.zip updated"; \
	else echo "no paper/overleaf/ folder: skipped"; fi

robustness-summary:
	python scripts/robustness_summary.py

# ---------------------------------------------------------------- Narval
narval-check:
	@test -n "$(NARVAL_USER)" || (echo "set NARVAL_USER in local.mk" && false)
	@test -n "$(ACCOUNT)" || (echo "set ACCOUNT in local.mk" && false)

# Code only (no data, runs or paper)
narval-sync: narval-check
	rsync -av --exclude data --exclude runs --exclude paper --exclude '.*' \
	  --exclude local.mk --exclude TASKS.md ./ $(NARVAL):$(REMOTE_CODE)/

# Raw Earth Engine extractions (about 15 MB per basin)
narval-sync-data: narval-check
	ssh $(NARVAL) 'mkdir -p $(REMOTE_WORK)/data/raw/ee'
	rsync -av --exclude logs data/raw/ee/ $(NARVAL):$(REMOTE_WORK)/data/raw/ee/

# Print the command to run on Narval (submission stays a deliberate step)
narval-robustness: narval-check
	@echo "On Narval:  sbatch --account=$(ACCOUNT) ~/$(REMOTE_CODE)/cluster/narval/run_robustness.sbatch"

# Bring sweep results back, then summarise
narval-fetch: narval-check
	mkdir -p runs/robustness
	rsync -av $(NARVAL):$(REMOTE_WORK)/runs/robustness/ runs/robustness/
	python scripts/robustness_summary.py
