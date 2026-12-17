"""Row-level security, end to end on a real Postgres migrated with `make migrate`'s code path."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

import psycopg
import pytest
import pytest_asyncio
from conftest import PgUrls
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common import migrations
from adlc.common.db import create_engine, create_session_factory, tenant_session
from adlc.common.tenancy import PlanTier, Role, TenantContext

pytestmark = pytest.mark.db
# Async tests share the event loop of the module-scoped engine below.
module_loop = pytest.mark.asyncio(loop_scope="module")

TENANT_A, TENANT_B = "t_alpha", "t_beta"

# Every table with a tenant_id and an RLS policy in 0001_init.sql.
RLS_TABLES = [
    "app_user",
    "base_kit",
    "project",
    "workflow_run",
    "step_run",
    "artifact",
    "lesson",
    "context_chunk",
    "subscription",
    "audit_log",
    "model_endpoint",
]

SEED = """
INSERT INTO app_user VALUES (:user, :t, 'owner', :sso);
INSERT INTO base_kit VALUES (:kit, :t, 1, 'name: kit', 'hash');
INSERT INTO project VALUES (:project, :t, 'https://example.com/repo.git', 1);
INSERT INTO workflow_run VALUES (:run, :t, :project, 'goal', 'running', 'spec', '{}');
INSERT INTO step_run (id, tenant_id, run_id, skill_version)
  VALUES (:step, :t, :run, 'adlc-spec@1.3.0');
INSERT INTO artifact (id, tenant_id, run_id, type, uri)
  VALUES (:artifact, :t, :run, 'spec', 's3://bucket/spec.md');
INSERT INTO lesson (id, tenant_id, text) VALUES (:lesson, :t, 'a lesson');
INSERT INTO context_chunk (id, tenant_id, source_id, text) VALUES (:chunk, :t, :lesson, 'a chunk');
INSERT INTO subscription (tenant_id, tier, period, included_credits)
  VALUES (:t, 'growth', '2026-12', 100);
INSERT INTO audit_log (tenant_id, actor_id, action, detail) VALUES (:t, :user, 'seed', '{}');
INSERT INTO model_endpoint (id, tenant_id, provider, tier, price_in, price_out)
  VALUES (:endpoint, :t, 'byo', 'large', 0, 0);
"""


def seed_params(t: str) -> dict[str, str]:
    names = ["user", "sso", "kit", "project", "run", "step", "artifact", "lesson", "chunk"]
    return {"t": t, **{n: f"{n}_{t}" for n in names}, "endpoint": f"byo/{t}"}


def ctx(tenant_id: str) -> TenantContext:
    return TenantContext(tenant_id, f"u_{tenant_id}", Role.OWNER, PlanTier.GROWTH, "us")


@pytest.fixture(scope="module")
def seeded(pg: PgUrls) -> PgUrls:
    # The tenant rows and one platform model are platform data, written by the owning role.
    with psycopg.connect(pg.migrator, autocommit=True) as conn:
        for t in (TENANT_A, TENANT_B):
            conn.execute(
                "INSERT INTO tenant (id, tier, region, kms_key_id) VALUES (%s, 'growth', 'us', %s)",
                (t, f"kms_{t}"),
            )
        conn.execute(
            "INSERT INTO model_endpoint (id, tenant_id, provider, tier, price_in, price_out)"
            " VALUES ('hosted/small', NULL, 'hosted', 'small', 0.05, 0.10)"
        )
    return pg


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def factory(seeded: PgUrls) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    # One pooled connection, so every test reuses the connection earlier tests set a tenant on.
    engine = create_engine(seeded.app, pool_size=1, max_overflow=0)
    factory = create_session_factory(engine)
    # Tenant data is written through tenant_session as the app role, so WITH CHECK applies.
    for t in (TENANT_A, TENANT_B):
        async with tenant_session(ctx(t), factory) as session:
            for statement in filter(str.strip, SEED.split(";")):
                await session.execute(text(statement), seed_params(t))
    yield factory
    await engine.dispose()


def test_migrate_creates_every_table_in_baseline(pg: PgUrls) -> None:
    baseline = (migrations.SQL_DIR / "0001_init.sql").read_text()
    expected = set(re.findall(r"^CREATE TABLE (\w+)", baseline, re.MULTILINE))
    assert set(RLS_TABLES) <= expected
    with psycopg.connect(pg.migrator) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
        version = conn.execute("SELECT version_num FROM alembic_version").fetchone()
        rls = {
            row[0]
            for row in conn.execute(
                "SELECT relname FROM pg_class WHERE relrowsecurity AND relkind = 'r'"
            ).fetchall()
        }
    assert expected <= tables
    assert set(RLS_TABLES) <= rls
    head = max(p.stem.split("_")[0] for p in migrations.VERSIONS_DIR.glob("[0-9]*.py"))
    assert version == (head,)


@module_loop
async def test_app_role_is_subject_to_rls(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as session:
        row = (
            await session.execute(
                text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).one()
        owned = (
            await session.execute(
                text(
                    "SELECT count(*) FROM pg_tables"
                    " WHERE schemaname = 'public' AND tableowner = current_user"
                )
            )
        ).scalar_one()
    assert tuple(row) == (False, False)
    assert owned == 0


@module_loop
@pytest.mark.parametrize("table", RLS_TABLES)
@pytest.mark.parametrize("me,other", [(TENANT_A, TENANT_B), (TENANT_B, TENANT_A)])
async def test_tenant_sees_none_of_other_tenants_rows(
    factory: async_sessionmaker[AsyncSession], table: str, me: str, other: str
) -> None:
    async with tenant_session(ctx(me), factory) as session:
        mine = await _count(session, table, me)
        theirs = await _count(session, table, other)
        unscoped = (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
    assert mine == 1
    assert theirs == 0
    # Everything visible is mine (plus platform models, which have no tenant).
    assert unscoped == mine + (1 if table == "model_endpoint" else 0)


@module_loop
@pytest.mark.parametrize("table", RLS_TABLES)
async def test_query_without_tenant_session_fails_closed(
    factory: async_sessionmaker[AsyncSession], table: str
) -> None:
    # Prime the single pooled connection with a tenant first, to prove SET LOCAL did not leak.
    async with tenant_session(ctx(TENANT_A), factory) as session:
        assert await _count(session, table, TENANT_A) == 1

    async with factory() as session:
        rows = (
            await session.execute(text(f"SELECT count(*) FROM {table} WHERE tenant_id IS NOT NULL"))
        ).scalar_one()
        setting = (
            await session.execute(text("SELECT current_setting('app.tenant_id', true)"))
        ).scalar_one()
    assert rows == 0
    assert not setting


@module_loop
async def test_cannot_write_rows_for_another_tenant(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    with pytest.raises(DBAPIError, match="row-level security"):
        async with tenant_session(ctx(TENANT_A), factory) as session:
            await session.execute(
                text("INSERT INTO lesson (id, tenant_id, text) VALUES ('les_x', :t, 'x')"),
                {"t": TENANT_B},
            )


@module_loop
async def test_tenant_session_requires_a_tenant(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    with pytest.raises(ValueError):
        async with tenant_session(ctx(""), factory):
            pass


async def _count(session: AsyncSession, table: str, tenant_id: str) -> int:
    result = await session.execute(
        text(f"SELECT count(*) FROM {table} WHERE tenant_id = :t"), {"t": tenant_id}
    )
    return int(result.scalar_one())
