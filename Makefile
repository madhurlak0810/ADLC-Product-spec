.PHONY: install deps dev dev-reset seed secret-scan migrate migrate-new test lint format format-check typecheck \
	ci run-edge run-gateway compile-basekit \
	benchmark benchmark-validate benchmark-dry-run benchmark-report \
	inference-local inference-check-prefix inference-check-load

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

# Fails if any configured secret (from .env / the environment) appears in the given logs.
#   make run-gateway 2>&1 | tee gateway.log   (exercise it, stop it)   then:
#   make secret-scan LOGS='gateway.log edge.log'
secret-scan:
	@test -n "$(LOGS)" || { echo "usage: make secret-scan LOGS='a.log b.log'"; exit 1; }
	PYTHONPATH=src python scripts/check_secret_leaks.py $(LOGS)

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
# Vault tests likewise use the compose Vault (dev root token `dev`) when it is running; each run
# writes under its own tenant id and deletes what it wrote.
COMPOSE_VAULT_ADDR := http://localhost:8200
# And the compose MinIO. Tests only add objects to its `skills` bucket, under their sha256.
COMPOSE_S3_URL := http://localhost:9000

test:
	@running=$$(command -v docker >/dev/null 2>&1 \
		&& docker compose ps --status running --services 2>/dev/null); \
	if [ -z "$$ADLC_TEST_ADMIN_URL" ] && echo "$$running" | grep -qx postgres; then \
		export ADLC_TEST_ADMIN_URL=$(COMPOSE_PG_ADMIN_URL); \
	fi; \
	if [ -z "$$ADLC_TEST_VAULT_ADDR" ] && echo "$$running" | grep -qx vault; then \
		export ADLC_TEST_VAULT_ADDR=$(COMPOSE_VAULT_ADDR) ADLC_TEST_VAULT_TOKEN=dev; \
	fi; \
	if [ -z "$$ADLC_TEST_S3_URL" ] && echo "$$running" | grep -qx minio; then \
		export ADLC_TEST_S3_URL=$(COMPOSE_S3_URL) \
			ADLC_TEST_S3_ACCESS_KEY=$${MINIO_ROOT_USER:-adlc} \
			ADLC_TEST_S3_SECRET_KEY=$${MINIO_ROOT_PASSWORD:-adlc-dev-secret}; \
	fi; \
	python -m pytest -q

lint:
	ruff check src tests scripts evals

format:
	ruff format src tests scripts evals

format-check:
	ruff format --check src tests scripts evals

typecheck:
	mypy src evals/benchmark/adlc_bench

# Same steps, same order, as .github/workflows/ci.yml.
ci: lint format-check typecheck test

run-edge:
	uvicorn adlc.edge.app:app --app-dir src --port 8080 --reload

run-gateway:
	uvicorn adlc.model.gateway.app:app --app-dir src --port 8090 --reload

compile-basekit:
	PYTHONPATH=src python -m adlc.control.basekit.cli examples/base-kit.yaml

# P0-02 model benchmark (evals/benchmark/README.md). `benchmark` runs everything on a GPU host:
# every self-hosted model on vLLM and SGLang, the frontier reference, the embedding models,
# then writes evals/benchmark/results/<run>/results.md. Resume a run with RUN_ID=<id>.
BENCH_ENV := PYTHONPATH=src:evals/benchmark

benchmark:
	evals/benchmark/run_all.sh

# Checks the eval set (no GPU, no API keys): every task's reference passes, nothing passes free.
benchmark-validate:
	$(BENCH_ENV) python -m adlc_bench validate

# The whole pipeline with built-in oracle/null models, to check the harness and the report.
benchmark-dry-run:
	$(BENCH_ENV) python -m adlc_bench run --dry-run --samples 1 --quiet

benchmark-report:
	@test -n "$(run)" || { echo "usage: make benchmark-report run=evals/benchmark/results/<id>"; exit 1; }
	$(BENCH_ENV) python -m adlc_bench report $(run)

# Self-hosted tier acceptance checks (tracker 1-02, infra/k8s/README.md), straight to an engine.
#   make inference-local                     one small model on this GPU, serving all three tiers
#   make inference-check-prefix MODEL=coder-medium URL=http://localhost:8000/v1
#   make inference-check-load   MODEL=coder-medium URL=... CONCURRENCY=16
MODEL ?= coder-medium
URL ?= $(or $(SELF_HOSTED_BASE_URL),http://localhost:8000/v1)
CONCURRENCY ?= 16
LOCAL_MODEL ?= Qwen/Qwen2.5-Coder-7B-Instruct
VLLM_IMAGE ?= vllm/vllm-openai:v0.10.1.1

inference-local:
	docker run --rm --gpus all --ipc=host -p 8000:8000 \
		-v $(or $(HF_HOME),$(HOME)/.cache/huggingface):/root/.cache/huggingface \
		$(VLLM_IMAGE) \
		--model $(LOCAL_MODEL) --served-model-name small coder-medium coder-large \
		--max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 16 \
		--enable-prefix-caching --enable-prompt-tokens-details \
		--guided-decoding-backend xgrammar --disable-log-requests

inference-check-prefix:
	$(BENCH_ENV) python scripts/inference_check.py prefix --base-url $(URL) --model $(MODEL)

inference-check-load:
	$(BENCH_ENV) python scripts/inference_check.py load --base-url $(URL) --model $(MODEL) \
		--concurrency $(CONCURRENCY)
