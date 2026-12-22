.PHONY: install deps dev dev-reset seed migrate migrate-new test lint format format-check typecheck \
	ci run-edge run-gateway compile-basekit

# Local config. `make dev` creates .env from .env.example on first run; every target then sees
# its variables (DATABASE_URL, MINIO_ROOT_USER, ...). Nothing here needs .env to exist.
ifneq ($(wildcard .env),)
include .env
export $(shell sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' .env)
endif

install:
	pip install -e '.[dev,orchestrator]'

deps:
	docker compose up -d

# One command from a clean checkout to a seeded local stack. Safe to run again: compose leaves
# running services alone, migrations are no-ops at head and the seed skips what exists.
dev:
	@test -f .env || { cp .env.example .env && echo "created .env from .env.example"; }
	docker compose up -d --wait --wait-timeout 180
	$(MAKE) migrate
	$(MAKE) seed

# Stops the stack and deletes its volumes (all local data). `make dev` starts from scratch.
dev-reset:
	docker compose down -v --remove-orphans

seed:
	PYTHONPATH=src python scripts/seed_dev.py

# Migrations run as the migration role, never the app role or the superuser.
MIGRATION_DATABASE_URL ?= postgresql://adlc_migrator:adlc_migrator@localhost:5432/adlc
export MIGRATION_DATABASE_URL

migrate:
	alembic upgrade head

migrate-new:
	@test -n "$(name)" || { echo "usage: make migrate-new name=add_something"; exit 1; }
	PYTHONPATH=src python -m adlc.common.migrations new $(name)

# Database tests use the compose Postgres when it is running (each run gets its own throwaway
# database, so dev data is untouched), and otherwise start one with testcontainers.
COMPOSE_PG_ADMIN_URL := postgresql://adlc:adlc@localhost:5432/postgres

test:
	@if [ -z "$$ADLC_TEST_ADMIN_URL" ] && command -v docker >/dev/null 2>&1 \
		&& docker compose ps --status running --services 2>/dev/null | grep -qx postgres; then \
		export ADLC_TEST_ADMIN_URL=$(COMPOSE_PG_ADMIN_URL); \
	fi; \
	python -m pytest -q

lint:
	ruff check src tests scripts

format:
	ruff format src tests scripts

format-check:
	ruff format --check src tests scripts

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
