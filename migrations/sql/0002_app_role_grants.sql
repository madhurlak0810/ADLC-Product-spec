-- The application connects as adlc_app: not a superuser, not BYPASSRLS and not the table owner,
-- so every row-level security policy applies to it. It gets DML only, never DDL.
-- The role itself is created by infra/postgres/init/00_roles.sql (cluster-level, run once).

GRANT USAGE ON SCHEMA public TO adlc_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO adlc_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO adlc_app;

-- The app has no business with migration bookkeeping.
REVOKE ALL ON alembic_version FROM adlc_app;

-- Tables and sequences created by later migrations (run as adlc_migrator) get the same grants.
ALTER DEFAULT PRIVILEGES FOR ROLE adlc_migrator IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO adlc_app;
ALTER DEFAULT PRIVILEGES FOR ROLE adlc_migrator IN SCHEMA public
  GRANT USAGE, SELECT ON SEQUENCES TO adlc_app;
