"""Endpoints and policies from Postgres: what the gateway routes on, how fresh it is, and that
tenants stay apart. Reads go through the app role, so row-level security applies."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator

import psycopg
import pytest
import pytest_asyncio
from conftest import PgUrls
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.config import load_settings
from adlc.common.db import create_engine, create_session_factory
from adlc.model.autorouter.router import (
    Autorouter,
    NoRouteError,
    RouteDecision,
    RouteRequest,
    StaticPassRates,
)
from adlc.model.gateway.registry import (
    CACHE_TTL_S,
    EndpointRegistry,
    PolicyStore,
    RoutingChangeListener,
    RoutingDataError,
)
from adlc.model.tiers import Tier

pytestmark = pytest.mark.db

A, B = "t_reg_a", "t_reg_b"
SETTINGS = load_settings(
    _env_file=None,
    self_hosted_base_url="http://all/v1",
    self_hosted_medium_url="http://medium/v1",
    self_hosted_model_names={"hosted/small": "vendor/qwen-7b"},
)
KIT = """
org: x
language: {{primary: python}}
app_context: {{domain: d}}
policies: {{allowed_models: [{allowed}], data_residency: {region}}}
"""

Sessions = async_sessionmaker[AsyncSession]


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def db(pg: PgUrls) -> Iterator[psycopg.Connection]:
    """The owning role, as an operator would use it. Puts the tables back afterwards."""
    with psycopg.connect(pg.migrator, autocommit=True) as conn:
        for t in (A, B):
            conn.execute(
                "INSERT INTO tenant (id, tier, region, kms_key_id) VALUES (%s, 'growth', 'us', 'k')",
                (t,),
            )
            add_endpoint(conn, f"byo/{t}", t, "byo", "large")
        platform = "SELECT * FROM model_endpoint WHERE tenant_id IS NULL"
        conn.execute(f"CREATE TEMP TABLE saved AS {platform}")
        yield conn
        conn.execute("DELETE FROM model_endpoint WHERE tenant_id IS NULL OR tenant_id = ANY(%s)",
                     ([A, B],))  # fmt: skip
        conn.execute("INSERT INTO model_endpoint SELECT * FROM saved")
    with psycopg.connect(pg.admin, autocommit=True) as admin:  # base_kit has FORCE RLS
        admin.execute("DELETE FROM base_kit WHERE tenant_id = ANY(%s)", ([A, B],))
        admin.execute("DELETE FROM tenant WHERE id = ANY(%s)", ([A, B],))


@pytest_asyncio.fixture
async def sessions(pg: PgUrls) -> AsyncIterator[Sessions]:
    engine = create_engine(pg.app)
    yield create_session_factory(engine)
    await engine.dispose()


def add_endpoint(
    conn: psycopg.Connection, id: str, tenant: str | None, provider: str, tier: str
) -> None:
    conn.execute(
        "INSERT INTO model_endpoint (id, tenant_id, provider, tier, price_in, price_out, base_url)"
        " VALUES (%s, %s, %s, %s, 0, 0, 'http://elsewhere/v1')",
        (id, tenant, provider, tier),
    )


def set_kit(
    pg: PgUrls, tenant: str, version: int, allowed: str, region: str = "us", yaml: str | None = None
) -> None:
    kit = yaml or KIT.format(allowed=allowed, region=region)
    with psycopg.connect(pg.app) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
        conn.execute(
            "INSERT INTO base_kit (id, tenant_id, version, yaml, profile_hash)"
            " VALUES (%s, %s, %s, %s, 'h')",
            (f"bk_{tenant}_{version}", tenant, version, kit),
        )


async def route(
    registry: EndpointRegistry, policies: PolicyStore, tenant: str, tier: Tier = Tier.MEDIUM
) -> RouteDecision:
    return Autorouter(StaticPassRates()).route(
        RouteRequest(tenant, "adlc-spec@1.0.0", tier, 1000, 1000),
        await policies.get(tenant),
        await registry.for_tenant(tenant),
    )


async def eventually(check: Callable[[], object]) -> None:
    async with asyncio.timeout(10):
        while not check():
            await asyncio.sleep(0.02)


# --- what is read --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_platform_endpoints_come_from_the_migration(
    db: psycopg.Connection, sessions: Sessions
) -> None:
    eps = {e.id: e for e in await EndpointRegistry(SETTINGS, sessions).for_tenant("t_unknown")}
    assert set(eps) == {"hosted/small", "hosted/coder-medium", "hosted/coder-large"}
    medium, small = eps["hosted/coder-medium"], eps["hosted/small"]
    assert (medium.tier, medium.price_in, medium.price_out) == (Tier.MEDIUM, 0.20, 0.60)
    assert medium.healthy and medium.supports_json_schema and medium.tenant_id is None
    # URLs and dev model names come from the environment.
    assert (medium.base_url, medium.model_name) == ("http://medium/v1", "coder-medium")
    assert (small.base_url, small.model_name) == ("http://all/v1", "vendor/qwen-7b")


@pytest.mark.asyncio
async def test_endpoint_without_a_url_is_not_offered(
    db: psycopg.Connection, sessions: Sessions
) -> None:
    db.execute("UPDATE model_endpoint SET base_url = NULL WHERE id = %s", (f"byo/{A}",))
    eps = await EndpointRegistry(SETTINGS, sessions).for_tenant(A)
    assert {e.provider for e in eps} == {"hosted"}


# --- tenant isolation ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rls_hides_other_tenants_byo_endpoints(
    db: psycopg.Connection, sessions: Sessions
) -> None:
    registry = EndpointRegistry(SETTINGS, sessions)
    # The registry has no tenant filter of its own, so only RLS can be keeping these apart.
    for me in (A, B, A):
        byo = [e.id for e in await registry.for_tenant(me) if e.tenant_id is not None]
        assert byo == [f"byo/{me}"]
    async with sessions() as s:  # no tenant at all: platform rows only
        rows = await s.execute(text("SELECT count(*) FROM model_endpoint WHERE provider = 'byo'"))
        assert rows.scalar_one() == 0


def test_byo_endpoint_needs_a_tenant(db: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        add_endpoint(db, "byo/nobody", None, "byo", "large")


# --- policy --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hosted_only_tenant_never_reaches_frontier(
    pg: PgUrls, db: psycopg.Connection, sessions: Sessions
) -> None:
    add_endpoint(db, "frontier/vendor", None, "frontier", "frontier")
    set_kit(pg, A, 1, "'hosted:*'")
    set_kit(pg, B, 1, "'hosted:*', 'frontier:*'")
    registry, policies = EndpointRegistry(SETTINGS, sessions), PolicyStore(sessions)

    for tier in (Tier.SMALL, Tier.MEDIUM, Tier.LARGE):
        assert (await route(registry, policies, A, tier)).endpoint.provider == "hosted"
    with pytest.raises(NoRouteError):
        await route(registry, policies, A, Tier.FRONTIER)
    # Also when every hosted endpoint is down, which would otherwise push the call up a tier.
    db.execute("UPDATE model_endpoint SET health = 'down' WHERE provider = 'hosted'")
    registry.invalidate()
    with pytest.raises(NoRouteError):
        await route(registry, policies, A)
    # The endpoint is there: a tenant that allows it gets it.
    assert (await route(registry, policies, B)).endpoint.id == "frontier/vendor"


@pytest.mark.asyncio
async def test_policy_is_the_latest_base_kit_plus_budget(
    pg: PgUrls, db: psycopg.Connection, sessions: Sessions
) -> None:
    policies = PolicyStore(sessions)
    default = await policies.get(A)
    assert (default.allowed_models, default.data_residency) == (["hosted:*"], "us")
    assert default.budget_credits_left == float("inf")

    set_kit(pg, A, 1, "'*'")
    set_kit(pg, A, 2, "'hosted:*', 'byo:acme'", region="eu")
    policies.invalidate(A)
    p = await policies.get(A, 12.5)
    assert (p.allowed_models, p.data_residency) == (["hosted:*", "byo:acme"], "eu")
    assert p.budget_credits_left == 12.5
    assert (await policies.get(A, 3.0)).budget_credits_left == 3.0  # the budget is not cached
    with pytest.raises(NoRouteError):  # the platform endpoints are in `us`
        await route(EndpointRegistry(SETTINGS, sessions), policies, A)


@pytest.mark.asyncio
@pytest.mark.parametrize("yaml", ["org: only", "a: [", "just text"])
async def test_invalid_base_kit_does_not_fall_back_to_defaults(
    pg: PgUrls, db: psycopg.Connection, sessions: Sessions, yaml: str
) -> None:
    set_kit(pg, A, 1, "", yaml=yaml)
    with pytest.raises(RoutingDataError, match="v1"):
        await PolicyStore(sessions).get(A)


# --- freshness -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_price_and_enabled_changes_reach_routing_within_the_ttl(
    db: psycopg.Connection, sessions: Sessions
) -> None:
    clock = Clock()
    registry = EndpointRegistry(SETTINGS, sessions, clock=clock)
    policies = PolicyStore(sessions, clock=clock)
    db.execute(
        "INSERT INTO model_endpoint (id, provider, tier, price_in, price_out)"
        " VALUES ('hosted/medium-b', 'hosted', 'medium', 9, 9)"
    )

    async def chosen() -> str:
        return (await route(registry, policies, A)).endpoint.id

    assert await chosen() == "hosted/coder-medium"

    db.execute("UPDATE model_endpoint SET price_in = 0.01, price_out = 0.01"
               " WHERE id = 'hosted/medium-b'")  # fmt: skip
    clock.now += CACHE_TTL_S - 1
    assert await chosen() == "hosted/coder-medium"  # cached
    clock.now += 1
    assert await chosen() == "hosted/medium-b"

    db.execute("UPDATE model_endpoint SET enabled = false WHERE id = 'hosted/medium-b'")
    clock.now += CACHE_TTL_S
    assert await chosen() == "hosted/coder-medium"


@pytest.mark.asyncio
async def test_change_during_a_lookup_is_not_cached_over(
    db: psycopg.Connection, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = EndpointRegistry(SETTINGS, sessions, clock=Clock())
    load = registry._cache._load

    async def load_then_change(tenant_id: str):
        stale = await load(tenant_id)
        db.execute("UPDATE model_endpoint SET enabled = false WHERE id = 'hosted/small'")
        registry.invalidate()
        return stale

    monkeypatch.setattr(registry._cache, "_load", load_then_change)
    await registry.for_tenant(A)
    monkeypatch.setattr(registry._cache, "_load", load)
    assert "hosted/small" not in {e.id for e in await registry.for_tenant(A)}


@pytest.mark.asyncio
async def test_database_changes_invalidate_at_once(
    pg: PgUrls, db: psycopg.Connection, sessions: Sessions
) -> None:
    clock = Clock()  # never advances: nothing here expires by TTL
    registry = EndpointRegistry(SETTINGS, sessions, clock=clock)
    policies = PolicyStore(sessions, clock=clock)
    listener = RoutingChangeListener(pg.app, registry, policies, retry_s=0.05)

    def cached(store: EndpointRegistry | PolicyStore) -> set[str]:
        return set(store._cache._entries)

    async def fill() -> None:
        for t in (A, B):
            await registry.for_tenant(t)
            await policies.get(t)

    await fill()
    listener.start()
    try:
        await eventually(lambda: not cached(registry))  # connecting drops everything
        await fill()
        set_kit(pg, A, 1, "'byo:*'")
        await eventually(lambda: cached(policies) == {B})  # only the tenant that changed
        assert (await policies.get(A)).allowed_models == ["byo:*"]

        await fill()
        db.execute("UPDATE model_endpoint SET price_in = 7 WHERE id = 'hosted/small'")
        await eventually(lambda: not cached(registry))  # a platform row concerns everyone

        await fill()
        with psycopg.connect(pg.admin, autocommit=True) as admin:  # the connection drops
            admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
                          " WHERE datname = current_database() AND query LIKE 'LISTEN %'")  # fmt: skip
        await eventually(lambda: not cached(registry))  # reconnected
    finally:
        await listener.stop()


@pytest.mark.asyncio
async def test_unreachable_database_is_a_routing_data_error() -> None:
    engine = create_engine("postgresql://nobody@127.0.0.1:1/none")
    with pytest.raises(RoutingDataError):
        await EndpointRegistry(SETTINGS, create_session_factory(engine)).for_tenant(A)
    await engine.dispose()
