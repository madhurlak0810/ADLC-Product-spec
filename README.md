# ADLC Cloud

[![CI](https://github.com/madhurlak0810/ADLC-Product-spec/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/madhurlak0810/ADLC-Product-spec/actions/workflows/ci.yml)

Code skeleton for the ADLC Cloud architecture (Nov 17, 2026). The code is split into a control
plane, an execution plane and a model plane. Every model call goes through one gateway.

**Status:** the pure logic is implemented and tested: autorouter, Base Kit compiler, context
assembly, skills engine repair loop, signed usage events, dedupe, rating and budget guard.
External systems (Temporal, Kafka, ClickHouse, Stripe, Firecracker, vLLM, Vault, the IdP) sit
behind interfaces with stubs or `TODO`s.

## Quick start

```bash
pip install -e '.[dev,orchestrator]'
make ci                                     # ruff, ruff format, mypy, pytest (same as CI)
python -m adlc.control.basekit.cli examples/base-kit.yaml
make dev                                    # local stack, migrated and seeded (see below)
uvicorn adlc.model.gateway.app:app --app-dir src --port 8090
```

## Local development

You need Docker (with Compose v2) and Python 3.12+.

```bash
pip install -e '.[dev,orchestrator]'
make dev          # start the stack, wait until every service is healthy, migrate, seed
make test         # database tests use the compose Postgres (a throwaway database per run)
make run-edge     # API edge on :8080
make dev-reset    # stop the stack and delete its volumes; the next `make dev` starts fresh
```

`make dev` creates `.env` from `.env.example` the first time; edit `.env`, not the example.
Running it again is safe: services that are running stay up, migrations at head do nothing,
and the seed skips rows that already exist.

What the stack gives you:

| Service | Port | Set up on start |
| --- | --- | --- |
| Postgres + pgvector | 5432 | roles `adlc_migrator` and `adlc_app` (`infra/postgres/init/`) |
| Redis | 6379 | |
| Redpanda (Kafka API) | 19092 | topic `adlc.usage.v1` |
| ClickHouse | 8123 | DDL from `infra/clickhouse/` |
| Temporal | 7233 | namespace `default` (in its own databases) |
| MinIO | 9000 | buckets `skills` and `artifacts`; credentials from `.env` |
| Vault (dev mode, token `dev`) | 8200 | KV v2 mounts `tenants/` (tenant secrets) and `platform/` |

`scripts/seed_dev.py` (`make seed`) adds the demo tenant `t_dev` (the tenant the edge resolves
every dev token to) with owner `u_dev`, a Base Kit version compiled from
`examples/base-kit.yaml`, and the `adlc-spec` skill published to the `skills` bucket. The hosted
model endpoints come from migration 0003. Vault in dev mode keeps everything in memory, so its data is gone after a
restart; the KV mounts come back by themselves.

### Settings and secrets

- **Settings** (`src/adlc/common/config.py`) are read from the environment and `.env`, typed
  with pydantic-settings. In dev everything has a local default or comes from `.env`. With
  `ADLC_ENV=staging` or `prod`, a service stops at start-up with one message naming every
  missing value (`DATABASE_URL`, `VAULT_ADDR` and Vault auth, `OBJECT_STORE_*`, and
  `STRIPE_API_KEY` in prod). `.env.example` lists them all.
- **Tenant secrets** (BYO model keys, Git tokens) go through `adlc.common.secrets.VaultSecrets`:
  `put(tenant_id, name, value)` and `get(tenant_id, name)`, stored in Vault KV v2 at
  `tenants/<tenant_id>/<name>`. Vault auth is a token (`VAULT_TOKEN`) or AppRole
  (`VAULT_AUTH_METHOD=approle`, `VAULT_ROLE_ID`, `VAULT_SECRET_ID`).
- **Usage signing key**: `USAGE_SIGNING_KEY` in dev only (empty means a throwaway key). Outside
  dev it must be unset, and the gateway reads it from Vault at `platform/usage-signing-key`.
- **Usage spool**: the gateway writes each usage event to `USAGE_SPOOL_DIR` (default
  `.adlc/usage-spool`) and deletes it once Kafka has it, so it starts and serves with Kafka down
  and sends the backlog later. Outside dev, mount a volume there that outlives the pod.
- **Redaction**: secrets are `SecretStr`, URLs print with the password masked, and every secret
  value the process loads is masked in log lines and span attributes
  (`src/adlc/common/redaction.py`). To check a run, save its logs and run
  `make secret-scan LOGS='gateway.log edge.log'`.

### Skills

```bash
adlc-skill eval skills/adlc-spec        # run its golden cases on a live endpoint, print a table
adlc-skill publish skills/adlc-spec     # run its evals, upload the package, record the version
adlc-skill list                         # the latest version of each skill; --owner t_dev adds a tenant's
```

A published version never changes: to change a skill, raise `version` in its `skill.yaml`.
Metadata is in Postgres (`skill`, `skill_version`), and the package is in the object store at
`skills/sha256/<digest>.tar.gz`. `SkillRegistry.load` keeps downloads in `SKILL_CACHE_DIR` and
refuses a package whose digest is not the published one. Runs take versions from
`SkillRegistry.pin`, which refuses any whose evals did not pass.

**Evals.** Each file in a skill's `evals/golden/` is a case: an `input` and an `expect` block
(the checks are listed in `src/adlc/control/skill_registry/evals.py`). `adlc-skill eval` runs each
case 3 times (`--samples`) through the skills engine on the endpoint the router picks for the
skill's tier (`--model` for another) and saves pass rate, tokens, credits and latency per case in
Postgres (`skill_eval_run`, `skill_eval_case`). It needs `DATABASE_URL`, migrated to head, and
`SELF_HOSTED_*`, pointing at staging or at a local model (`infra/k8s/README.md`).

- Publishing is refused when the pass rate is under `eval_pass_rate` in `skill.yaml` (default
  0.9). In dev, `publish` needs no model: it only checks that the package has golden cases.
- A case fails if the skill's gates still fail after two repairs. It never escalates to a bigger
  model, so a result is about one model. If the endpoint fails, nothing is recorded.
- `.github/workflows/evals.yml` runs every skill in `skills/` nightly and fails when a pass rate
  is more than 10 points below the last nightly run. Each run becomes the next one's baseline, so
  re-running a failed job compares with the failed run.

The nightly job needs a GitHub environment named `staging` with the secret `DATABASE_URL` and the
variables `SELF_HOSTED_SMALL_URL`, `SELF_HOSTED_MEDIUM_URL` and `SELF_HOSTED_LARGE_URL`. The
engines accept traffic only from inside the cluster, so set the repository variable `EVAL_RUNNER`
to the label of a runner that `infra/k8s/inference-network.yaml` lets through.

### Endpoints and model policy

The gateway routes on two things in Postgres (`src/adlc/model/gateway/registry.py`): the
`model_endpoint` rows a tenant can see, and the `policies` block of its latest Base Kit. Both are
cached for up to 30 s. A trigger also notifies running gateways of each change, so it normally
applies at once, without a redeploy:

```sql
UPDATE model_endpoint SET price_in = 0.15 WHERE id = 'hosted/coder-medium';
UPDATE model_endpoint SET enabled = false WHERE id = 'hosted/coder-large';
```

If Postgres is unreachable once the cache has expired, or a tenant's Base Kit is invalid, calls
get a 503 rather than a default policy. Callers send the credits left when the edge admitted the
run as `X-ADLC-Budget-Left`; without it no budget applies.

## Component map

| Plane | Component | Code | State |
| --- | --- | --- | --- |
| Edge | API edge (ext-authz: auth, tenant, budget) | `src/adlc/edge/` | Budget guard done; auth stubbed |
| Control | Tenants and identity | `src/adlc/control/identity/` | In-memory; IdP behind a protocol |
| Control | Skill registry | `src/adlc/control/skill_registry/` | Versions in Postgres, packages in S3 by digest, `adlc-skill` CLI, eval runner; KMS signing is a stub |
| Control | Base Kit service | `src/adlc/control/basekit/` | Compiler to profile (≤1,500 tokens), configs and gate set |
| Control | Plans and billing | `src/adlc/control/billing/` | Rating formula (**placeholder numbers**), Stripe nightly push |
| Execution | Workflow orchestrator | `src/adlc/execution/orchestrator/workflow.py` | Temporal workflow with approval signal; activities are stubs |
| Execution | Skills engine | `src/adlc/execution/skills_engine/` | Context assembly, selection, 2 repairs then escalate |
| Execution | Tool runners | `src/adlc/execution/runners/` | Local subprocess runner (dev only); Firecracker stub |
| Execution | Context store | `src/adlc/execution/context_store/` | Tag-scoped retrieval (in-memory), regex repo map |
| Model | Model gateway | `src/adlc/model/gateway/` | OpenAI-compatible API, streaming, JSON-schema output, retries, usage events |
| Model | Autorouter | `src/adlc/model/autorouter/` | v1 rules + circuit breaker |
| Model | Self-hosted / BYO / frontier | `src/adlc/model/adapters/` | One OpenAI-compatible adapter, Vault key injection |
| Cross-cutting | Metering pipeline | `src/adlc/metering/` + `infra/clickhouse/` | Kafka sink with on-disk spool, verify+dedupe consumer |
| Cross-cutting | Observability | `src/adlc/observability/` | Span wrapper stub |

Other parts of the repo:

- `migrations/`: Alembic revisions, each running a raw SQL file from `migrations/sql/`.
  `0001_init.sql` is the full data model, with Postgres row-level security on `tenant_id`.
  Apply with `make migrate`; add one with `make migrate-new name=add_something`.
  `infra/postgres/init/00_roles.sql` creates the two roles once per database: `adlc_migrator`
  (owns the schema) and `adlc_app` (what services use; RLS applies to it). A Postgres volume
  created before this needs `docker compose down -v` once so the bootstrap runs.
- `src/adlc/common/db.py`: async engine and `tenant_session(ctx)`, which sets `app.tenant_id`
  for the transaction. Without it, tenant tables return no rows.
- `skills/adlc-spec/`: a reference skill package.
- `examples/base-kit.yaml`: an example Base Kit.
- `infra/`: Terraform outline, vLLM deployment scaled by KEDA, ClickHouse DDL.
- `web/`: Next.js stubs for the workspace and admin console.
- `evals/benchmark/`: the P0-02 model benchmark (50-task eval set, serving and cost
  measurement, licence record). `make benchmark-validate` checks the eval set without a GPU.

## Invariants the code enforces

- **Byte-identical cached prefix.** The prefix is platform text followed by the org profile.
  `assert_stable_prefix` rejects timestamps and run/step ids inside it.
- **Fixed context order.** Over budget, knowledge and the repo map are trimmed first. The
  prefix, skill instructions and step input are never trimmed.
- **Deterministic gates first.** Gates run as code before any model review: `schema_valid`,
  `criteria_testable`, and the Base Kit's lint, typecheck and tests.
- **Escalation.** A step gets two repair attempts. After that it escalates one tier, and
  Frontier is used only when the tenant's policy allows it.
- **BYO endpoints stay with their tenant.** The router and the SQL policy both stop one tenant
  from using another tenant's endpoint.
- **Usage events.** Each event is Ed25519-signed and carries an idempotency key. The consumer
  rejects bad signatures and drops duplicates. A streamed call emits its one event when the
  stream ends, also when it fails half-way or the client disconnects.
- **Schema-checked output.** A call with a JSON-schema `response_format` returns matching output
  or an error (502, or an `error` event in a stream), never output that does not match.
- **Retries only on timeouts and 5xx.** Never on a 4xx, and never once a stream has started.
- **Budget caps.** A budget cap blocks new runs only, never one in flight. Alerts fire at 80%
  and 100%.

## Open items carried from the spec

- Credit formula `v1` in `control/billing/rating.py` uses the Product Spec Sheet constants.
  Still open, for the pricing owner: `credits_per_1k_tokens`, `usd_per_credit` and
  `frontier_margin`.
- Model catalogue, prices and tokenizer: pending P0-02. The prices migration 0003 seeds are
  placeholders. See `common/tokens.py` and `migrations/sql/0003_model_endpoint_routing.sql`.
- Serving engine (vLLM or SGLang) and embedding dimension (`vector(1024)`): pending P0-02.
  The benchmark that decides these is in `evals/benchmark/` (`make benchmark`); the decision
  goes in `docs/decisions/0001-base-model.md`.
- Open questions from the spec: LoRA adapters per tenant, the IDE plugin's metering path, repo
  hosts beyond GitHub, and the minimum GPU footprint.
