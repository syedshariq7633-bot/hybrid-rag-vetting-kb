.PHONY: install dev run test test-unit test-eval eval-report lint format docker-up docker-down clean

install:
	pip install -e ".[dev]"

install-pgvector:
	pip install -e ".[pgvector,dev]"

run:
	uvicorn hybrid_rag_kb.api.app:app --reload --port 8080

test:
	pytest

test-unit:
	pytest -m "unit or integration"

test-eval:
	pytest -m eval

eval-report:
	python -m hybrid_rag_kb.evals.runner --output-dir evals/reports

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
