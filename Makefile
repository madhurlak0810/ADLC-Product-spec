.PHONY: install deps migrate migrate-new test lint format format-check typecheck ci run-edge run-gateway compile-basekit

install:
	pip install -e '.[dev,orchestrator]'

deps:
	docker compose up -d

# Migrations run as the migration role, never the app role or the superuser.
MIGRATION_DATABASE_URL ?= postgresql://adlc_migrator:adlc_migrator@localhost:5432/adlc
export MIGRATION_DATABASE_URL

migrate:
	alembic upgrade head

migrate-new:
	@test -n "$(name)" || { echo "usage: make migrate-new name=add_something"; exit 1; }
	PYTHONPATH=src python -m adlc.common.migrations new $(name)

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests

format-check:
	ruff format --check src tests

typecheck:
	mypy src

# Same steps, same order, as .github/workflows/ci.yml.
ci: lint format-check typecheck test

run-edge:
	uvicorn adlc.edge.app:app --app-dir src --port 8080 --reload

run-gateway:
	uvicorn adlc.model.gateway.app:app --app-dir src --port 8090 --reload

compile-basekit:
	PYTHONPATH=src python -m adlc.control.basekit.cli examples/base-kit.yaml
