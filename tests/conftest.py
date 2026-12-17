import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import make_url

from adlc.model.tiers import ModelEndpoint, Tier

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def endpoints() -> list[ModelEndpoint]:
    return [
        ModelEndpoint("hosted/small", "hosted", Tier.SMALL, 0.05, 0.10, 32_000),
        ModelEndpoint("hosted/coder-medium", "hosted", Tier.MEDIUM, 0.20, 0.60, 128_000),
        ModelEndpoint("hosted/coder-medium-b", "hosted", Tier.MEDIUM, 0.30, 0.90, 128_000),
        ModelEndpoint("hosted/coder-large", "hosted", Tier.LARGE, 0.60, 1.80, 128_000),
        ModelEndpoint("byo/acme-azure", "byo", Tier.LARGE, 0.0, 0.0, 128_000, tenant_id="t_acme"),
        ModelEndpoint(
            "byo/other-tenant", "byo", Tier.LARGE, 0.0, 0.0, 128_000, tenant_id="t_other"
        ),
        ModelEndpoint("frontier/vendor", "frontier", Tier.FRONTIER, 3.0, 15.0, 200_000),
    ]


# --- Postgres ------------------------------------------------------------------------------
#
# `pg` gives a throwaway database, bootstrapped and migrated to head, on a real Postgres:
#   1. ADLC_TEST_ADMIN_URL, a superuser URL to an existing server (e.g. the compose service:
#      postgresql://adlc:adlc@localhost:5432/postgres), or else
#   2. a pgvector container started with testcontainers (needs Docker).
# With neither, database tests are skipped, unless ADLC_REQUIRE_DB=1 (as in CI), which turns
# that into an error so CI can never pass by skipping them.


@dataclass(frozen=True)
class PgUrls:
    admin: str  # superuser, connected to the test database
    migrator: str  # adlc_migrator: owns the schema, runs migrations
    app: str  # adlc_app: what services use; RLS applies


def _libpq(url: str, **parts: str) -> str:
    """URL psycopg.connect accepts, with user/password/database swapped as asked."""
    return make_url(url).set(drivername="postgresql", **parts).render_as_string(hide_password=False)


@contextmanager
def _admin_url() -> Iterator[str]:
    if url := os.environ.get("ADLC_TEST_ADMIN_URL"):
        yield url
        return
    try:
        from testcontainers.postgres import PostgresContainer

        container = PostgresContainer("pgvector/pgvector:pg16", driver=None)
        container.start()
    except Exception as exc:  # noqa: BLE001 - no testcontainers, or no Docker daemon
        message = f"no Postgres for database tests (set ADLC_TEST_ADMIN_URL or run Docker): {exc}"
        if os.environ.get("ADLC_REQUIRE_DB") == "1":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture(scope="session")
def pg() -> Iterator[PgUrls]:
    import psycopg

    from adlc.common import migrations

    with _admin_url() as server_url:
        dbname = f"adlc_test_{secrets.token_hex(4)}"
        with psycopg.connect(_libpq(server_url), autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{dbname}"')
        urls = PgUrls(
            admin=_libpq(server_url, database=dbname),
            migrator=_libpq(
                server_url, username="adlc_migrator", password="adlc_migrator", database=dbname
            ),
            app=_libpq(server_url, username="adlc_app", password="adlc_app", database=dbname),
        )
        try:
            with psycopg.connect(urls.admin, autocommit=True) as conn:
                conn.execute(migrations.BOOTSTRAP_SQL.read_text())
            migrations.upgrade(urls.migrator)
            yield urls
        finally:
            with psycopg.connect(_libpq(server_url), autocommit=True) as conn:
                conn.execute(f'DROP DATABASE IF EXISTS "{dbname}" WITH (FORCE)')
