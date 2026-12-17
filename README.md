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
docker compose up -d                        # Postgres+pgvector, Redis, Redpanda, ClickHouse, Temporal, MinIO, Vault
make migrate                                # apply migrations/ as adlc_migrator
uvicorn adlc.model.gateway.app:app --app-dir src --port 8090
```

## Component map

| Plane | Component | Code | State |
| --- | --- | --- | --- |
| Edge | API edge (ext-authz: auth, tenant, budget) | `src/adlc/edge/` | Budget guard done; auth stubbed |
| Control | Tenants and identity | `src/adlc/control/identity/` | In-memory; IdP behind a protocol |
| Control | Skill registry | `src/adlc/control/skill_registry/` | Manifest, progressive loading, eval-gated immutable publish |
| Control | Base Kit service | `src/adlc/control/basekit/` | Compiler to profile (≤1,500 tokens), configs and gate set |
| Control | Plans and billing | `src/adlc/control/billing/` | Rating formula (**placeholder numbers**), Stripe nightly push |
| Execution | Workflow orchestrator | `src/adlc/execution/orchestrator/workflow.py` | Temporal workflow with approval signal; activities are stubs |
| Execution | Skills engine | `src/adlc/execution/skills_engine/` | Context assembly, selection, 2 repairs then escalate |
| Execution | Tool runners | `src/adlc/execution/runners/` | Local subprocess runner (dev only); Firecracker stub |
| Execution | Context store | `src/adlc/execution/context_store/` | Tag-scoped retrieval (in-memory), regex repo map |
| Model | Model gateway | `src/adlc/model/gateway/` | OpenAI-compatible API, retries, usage events |
| Model | Autorouter | `src/adlc/model/autorouter/` | v1 rules + circuit breaker |
| Model | Self-hosted / BYO / frontier | `src/adlc/model/adapters/` | One OpenAI-compatible adapter, Vault key injection |
| Cross-cutting | Metering pipeline | `src/adlc/metering/` + `infra/clickhouse/` | Kafka sink, verify+dedupe consumer |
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
  rejects bad signatures and drops duplicates.
- **Budget caps.** A budget cap blocks new runs only, never one in flight. Alerts fire at 80%
  and 100%.

## Open items carried from the spec

- The credit formula constants in `control/billing/rating.py` must be copied from the Product
  Spec Sheet.
- Model catalogue, prices and tokenizer: pending P0-02. See `common/tokens.py` and
  `model/gateway/registry.py`.
- Serving engine (vLLM or SGLang) and embedding dimension (`vector(1024)`): pending P0-02.
- Open questions from the spec: LoRA adapters per tenant, the IDE plugin's metering path, repo
  hosts beyond GitHub, and the minimum GPU footprint.
