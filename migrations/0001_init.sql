-- ADLC Cloud data model. Every tenant-owned table carries tenant_id and has row-level security.
-- Services connect as role adlc_app and set `app.tenant_id` per transaction:
--   SET LOCAL app.tenant_id = 't_acme';

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE tenant (
  id            text PRIMARY KEY,
  tier          text NOT NULL CHECK (tier IN ('starter','growth','scale','enterprise')),
  region        text NOT NULL,
  kms_key_id    text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE app_user (
  id            text PRIMARY KEY,
  tenant_id     text NOT NULL REFERENCES tenant(id),
  role          text NOT NULL CHECK (role IN ('owner','admin','builder','viewer')),
  sso_subject   text NOT NULL UNIQUE
);

CREATE TABLE base_kit (
  id            text PRIMARY KEY,
  tenant_id     text NOT NULL REFERENCES tenant(id),
  version       int  NOT NULL,
  yaml          text NOT NULL,
  profile_hash  text NOT NULL,          -- prefix-cache key
  UNIQUE (tenant_id, version)
);

CREATE TABLE project (
  id               text PRIMARY KEY,
  tenant_id        text NOT NULL REFERENCES tenant(id),
  repo_url         text NOT NULL,
  base_kit_version int  NOT NULL
);

CREATE TABLE skill (
  id        text PRIMARY KEY,
  owner     text NOT NULL,              -- 'platform' or a tenant id
  name      text NOT NULL,
  phase     text NOT NULL,
  UNIQUE (owner, name)
);

CREATE TABLE skill_version (
  skill_id     text NOT NULL REFERENCES skill(id),
  semver       text NOT NULL,
  package_uri  text NOT NULL,
  signature    text NOT NULL,
  eval_status  text NOT NULL CHECK (eval_status IN ('pending','passed','failed')),
  published_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (skill_id, semver)
);
-- Immutable once published.
CREATE RULE skill_version_no_update AS ON UPDATE TO skill_version DO INSTEAD NOTHING;
CREATE RULE skill_version_no_delete AS ON DELETE TO skill_version DO INSTEAD NOTHING;

CREATE TABLE workflow_run (
  id            text PRIMARY KEY,
  tenant_id     text NOT NULL REFERENCES tenant(id),
  project_id    text NOT NULL REFERENCES project(id),
  goal          text NOT NULL,
  status        text NOT NULL,
  current_phase text NOT NULL,
  pinned        jsonb NOT NULL           -- base kit + skill versions for reproducibility
);

CREATE TABLE step_run (
  id               text PRIMARY KEY,
  tenant_id        text NOT NULL REFERENCES tenant(id),
  run_id           text NOT NULL REFERENCES workflow_run(id),
  skill_version    text NOT NULL,        -- "adlc-spec@1.3.0"
  model_id         text,
  tokens_in        int  NOT NULL DEFAULT 0,
  tokens_cached    int  NOT NULL DEFAULT 0,
  tokens_out       int  NOT NULL DEFAULT 0,
  credits          numeric(14,6) NOT NULL DEFAULT 0,
  gate_results     jsonb NOT NULL DEFAULT '[]',
  router_reason    text
);

CREATE TABLE artifact (
  id         text PRIMARY KEY,
  tenant_id  text NOT NULL REFERENCES tenant(id),
  run_id     text NOT NULL REFERENCES workflow_run(id),
  type       text NOT NULL CHECK (type IN ('requirement','spec','adr','plan','pr')),
  tags       jsonb NOT NULL DEFAULT '{}', -- component, domain, stack
  uri        text NOT NULL
);

CREATE TABLE lesson (
  id               text PRIMARY KEY,
  tenant_id        text NOT NULL REFERENCES tenant(id),
  tags             jsonb NOT NULL DEFAULT '{}',
  text             text NOT NULL,
  promoted_rule_id text
);

CREATE TABLE context_chunk (
  id         text PRIMARY KEY,
  tenant_id  text NOT NULL REFERENCES tenant(id),
  source_id  text NOT NULL,              -- artifact or lesson id
  tags       jsonb NOT NULL DEFAULT '{}',
  text       text NOT NULL,
  embedding  vector(1024)                -- TODO: dimension of chosen embedding model
);
CREATE INDEX ON context_chunk USING gin (tags);
CREATE INDEX ON context_chunk USING hnsw (embedding vector_cosine_ops);

CREATE TABLE model_endpoint (
  id         text PRIMARY KEY,
  tenant_id  text REFERENCES tenant(id),  -- NULL for platform models
  provider   text NOT NULL CHECK (provider IN ('hosted','byo','frontier')),
  tier       text NOT NULL CHECK (tier IN ('small','medium','large','frontier')),
  price_in   numeric(12,6) NOT NULL,
  price_out  numeric(12,6) NOT NULL,
  health     text NOT NULL DEFAULT 'healthy',
  vault_path text
);

CREATE TABLE subscription (
  tenant_id        text PRIMARY KEY REFERENCES tenant(id),
  tier             text NOT NULL,
  period           text NOT NULL,
  included_credits numeric(14,2) NOT NULL,
  budget_caps      jsonb NOT NULL DEFAULT '{}'
);

CREATE TABLE audit_log (
  id         bigserial PRIMARY KEY,
  tenant_id  text NOT NULL REFERENCES tenant(id),
  actor_id   text NOT NULL,
  action     text NOT NULL,
  detail     jsonb NOT NULL,
  at         timestamptz NOT NULL DEFAULT now()
);

-- Row-level security on every tenant-owned table.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['app_user','base_kit','project','workflow_run','step_run','artifact',
                           'lesson','context_chunk','subscription','audit_log'] LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
    EXECUTE format($p$CREATE POLICY tenant_isolation ON %I
                      USING (tenant_id = current_setting('app.tenant_id', true))
                      WITH CHECK (tenant_id = current_setting('app.tenant_id', true))$p$, t);
  END LOOP;
END $$;

-- Platform models (tenant_id NULL) are visible to everyone; BYO endpoints only to their tenant.
ALTER TABLE model_endpoint ENABLE ROW LEVEL SECURITY;
CREATE POLICY endpoint_visibility ON model_endpoint
  USING (tenant_id IS NULL OR tenant_id = current_setting('app.tenant_id', true));
