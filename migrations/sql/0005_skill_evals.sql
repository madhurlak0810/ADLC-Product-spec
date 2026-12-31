-- Eval results per skill version and model (adlc.control.skill_registry.evals).
--
-- They do not reference skill_version: evals run before a version is published, and a version
-- that fails them never is. Like skill, no row-level security; queries filter on owner.
CREATE TABLE skill_eval_run (
  id         text PRIMARY KEY,
  owner      text NOT NULL,              -- 'platform' or a tenant id
  skill      text NOT NULL,
  semver     text NOT NULL,
  model      text NOT NULL,              -- model_endpoint.id; not a reference, so results outlive it
  source     text NOT NULL CHECK (source IN ('local','publish','nightly')),
  threshold  double precision NOT NULL,  -- eval_pass_rate in skill.yaml at the time
  pass_rate  double precision NOT NULL CHECK (pass_rate BETWEEN 0 AND 1),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON skill_eval_run (owner, skill, created_at DESC);

CREATE TABLE skill_eval_case (
  run_id        text NOT NULL REFERENCES skill_eval_run(id) ON DELETE CASCADE,
  name          text NOT NULL,           -- the case's file name without .yaml
  samples       int  NOT NULL CHECK (samples > 0),
  passed        int  NOT NULL CHECK (passed BETWEEN 0 AND samples),
  -- Totals over the samples, including repairs. tokens_in includes tokens_cached.
  tokens_in     bigint NOT NULL,
  tokens_cached bigint NOT NULL,
  tokens_out    bigint NOT NULL,
  credits       numeric(18,6) NOT NULL,  -- what the calls would have cost; evals are not billed
  latency_ms    double precision NOT NULL,  -- mean time per sample
  failures      text[] NOT NULL,
  PRIMARY KEY (run_id, name)
);
