.PHONY: install test lint format api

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

