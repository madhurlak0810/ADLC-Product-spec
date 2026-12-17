-- Database bootstrap. Run once per database by a superuser, before `make migrate`.
-- docker-compose mounts this directory into docker-entrypoint-initdb.d, so a fresh volume gets
-- it automatically; the pytest fixture runs it against each test database. It is idempotent.
--
-- Two roles, because superusers and table owners bypass row-level security:
--   adlc_migrator  owns the schema and every table; runs migrations only.
--   adlc_app       what services connect as; DML only, every RLS policy applies.
-- The passwords below are for local development only. Real environments create these roles
-- from Terraform with secrets from Vault.

DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'adlc_migrator') THEN
    CREATE ROLE adlc_migrator LOGIN PASSWORD 'adlc_migrator'
      NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
  END IF;
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'adlc_app') THEN
    CREATE ROLE adlc_app LOGIN PASSWORD 'adlc_app'
      NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
  END IF;
  EXECUTE format('GRANT CONNECT ON DATABASE %I TO adlc_migrator, adlc_app', current_database());
END $$;

-- Since Postgres 15 only the schema owner may create objects in public.
ALTER SCHEMA public OWNER TO adlc_migrator;

-- pgvector is not a trusted extension, so a superuser has to create it. The baseline migration's
-- CREATE EXTENSION IF NOT EXISTS is then a no-op.
CREATE EXTENSION IF NOT EXISTS vector;
