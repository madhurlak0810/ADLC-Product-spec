-- Append-only usage events. ReplacingMergeTree collapses duplicate idempotency keys.
CREATE TABLE IF NOT EXISTS usage_event
(
    idempotency_key String,
    kind            LowCardinality(String),   -- model_call | skill_run
    tenant_id       LowCardinality(String),
    project_id      String,
    step_run_id     String,
    skill           String,
    model           String,
    tier            LowCardinality(String),
    byo             Bool,
    tokens_in       UInt32,
    tokens_cached   UInt32,
    tokens_out      UInt32,
    premium_fee     Float64,
    ts              DateTime64(3, 'UTC'),
    sig             String
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (tenant_id, idempotency_key);

CREATE TABLE IF NOT EXISTS rated_usage
(
    tenant_id  LowCardinality(String),
    project_id String,
    skill      String,
    user_id    String,
    day        Date,
    credits    Float64
)
ENGINE = SummingMergeTree
ORDER BY (tenant_id, day, project_id, skill, user_id);
