"""What the router may use for a tenant, from Postgres: its endpoints (model_endpoint) and the
`policies` block of its Base Kit (base_kit).

Both lookups are cached in-process for `CACHE_TTL_S`, the longest a change can take to reach
routing. Usually it is immediate: triggers (migrations/sql/0003_model_endpoint_routing.sql)
notify every gateway when an endpoint or Base Kit changes, and `RoutingChangeListener` drops the
cached entries.

Queries run in `tenant_session`, so row-level security decides which rows a tenant sees.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

import psycopg
import yaml
from pydantic import ValidationError
from sqlalchemy import make_url, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.config import ConfigError, Settings
from adlc.common.db import tenant_session
from adlc.control.basekit.compiler import CompiledPolicies, compile_policies, load_basekit
from adlc.control.basekit.schema import Policies
from adlc.model.autorouter.router import TenantModelPolicy
from adlc.model.tiers import ModelEndpoint, Tier

log = logging.getLogger(__name__)

CACHE_TTL_S = 30.0
MAX_CACHED_TENANTS = 10_000
CHANGE_CHANNEL = "adlc_model_routing"

Sessions = async_sessionmaker[AsyncSession]


class RoutingDataError(RuntimeError):
    """A tenant's endpoints or policy cannot be read, so its calls must not be routed."""


class _TenantCache[T]:
    def __init__(
        self,
        load: Callable[[str], Awaitable[T]],
        ttl_s: float,
        clock: Callable[[], float],
    ):
        self._load = load
        self._ttl_s = ttl_s
        self._clock = clock
        self._entries: dict[str, tuple[float, T]] = {}  # tenant id -> (expires at, value)
        self._generation = 0

    async def get(self, tenant_id: str) -> T:
        # The TTL runs from before the query: that is how old the data can be.
        now, generation = self._clock(), self._generation
        entry = self._entries.get(tenant_id)
        if entry and now < entry[0]:
            return entry[1]
        try:
            value = await self._load(tenant_id)
        except (SQLAlchemyError, OSError) as e:
            raise RoutingDataError("cannot read routing data from Postgres") from e
        # Something changed while the query ran: use the result once, but do not keep it.
        if generation == self._generation:
            self._entries.pop(tenant_id, None)
            if len(self._entries) >= MAX_CACHED_TENANTS:
                del self._entries[next(iter(self._entries))]  # the oldest
            self._entries[tenant_id] = (now + self._ttl_s, value)
        return value

    def invalidate(self, tenant_id: str | None) -> None:
        self._generation += 1
        if tenant_id is None:
            self._entries.clear()
        else:
            self._entries.pop(tenant_id, None)


class EndpointRegistry:
    """The enabled endpoints a tenant can see: the platform's, plus its own."""

    def __init__(
        self,
        settings: Settings,
        sessions: Sessions | None = None,  # default: the process-wide engine
        *,
        ttl_s: float = CACHE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._settings = settings
        self._sessions = sessions
        self._cache = _TenantCache(self._load, ttl_s, clock)

    async def for_tenant(self, tenant_id: str) -> list[ModelEndpoint]:
        return list(await self._cache.get(tenant_id))

    def invalidate(self, tenant_id: str | None = None) -> None:
        """Forget one tenant's endpoints, or everyone's (a platform endpoint changed)."""
        self._cache.invalidate(tenant_id)

    async def _load(self, tenant_id: str) -> list[ModelEndpoint]:
        async with tenant_session(tenant_id, self._sessions) as s:
            rows = await s.execute(
                text(
                    "SELECT id, tenant_id, provider, tier, price_in, price_out, context_window,"
                    "       region, health, base_url, served_model, supports_json_schema, vault_path"
                    " FROM model_endpoint"
                    # Without a URL there is nothing to call; hosted ones get theirs below.
                    " WHERE enabled AND (provider = 'hosted' OR base_url IS NOT NULL)"
                    " ORDER BY id"
                )
            )
            endpoints = []
            for r in rows:
                base_url, served_model = r.base_url, r.served_model
                if r.provider == "hosted":  # where the engines run is per environment
                    base_url = base_url or self._settings.self_hosted_url(r.tier)
                    served_model = self._settings.self_hosted_model_names.get(r.id, served_model)
                endpoints.append(
                    ModelEndpoint(
                        id=r.id,
                        provider=r.provider,
                        tier=Tier.parse(r.tier),
                        price_in=float(r.price_in),
                        price_out=float(r.price_out),
                        context_window=r.context_window,
                        region=r.region,
                        tenant_id=r.tenant_id,
                        healthy=r.health == "healthy",
                        base_url=base_url,
                        vault_secret_path=r.vault_path,
                        served_model=served_model,
                        supports_json_schema=r.supports_json_schema,
                    )
                )
            return endpoints


class PolicyStore:
    """A tenant's model policy, from the latest version of its Base Kit.

    The latest, not the version a run is pinned to: tightening a policy has to apply to runs
    already under way. A tenant without a Base Kit gets the schema's defaults.
    """

    def __init__(
        self,
        sessions: Sessions | None = None,
        *,
        ttl_s: float = CACHE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._sessions = sessions
        self._cache = _TenantCache(self._load, ttl_s, clock)

    async def get(
        self, tenant_id: str, budget_credits_left: float = float("inf")
    ) -> TenantModelPolicy:
        """`budget_credits_left` is what the API edge found when it admitted the run."""
        p = await self._cache.get(tenant_id)
        return TenantModelPolicy(list(p.allowed_models), p.data_residency, budget_credits_left)

    def invalidate(self, tenant_id: str | None = None) -> None:
        self._cache.invalidate(tenant_id)

    async def _load(self, tenant_id: str) -> CompiledPolicies:
        async with tenant_session(tenant_id, self._sessions) as s:
            row = (
                await s.execute(
                    text("SELECT version, yaml FROM base_kit ORDER BY version DESC LIMIT 1")
                )
            ).first()
        if row is None:
            return compile_policies(Policies())
        try:
            return compile_policies(load_basekit(row.yaml).policies)
        except (yaml.YAMLError, ValidationError) as e:
            # Not the defaults: they may allow what this tenant's kit forbids.
            raise RoutingDataError(f"Base Kit v{row.version} is not valid") from e


class RoutingChangeListener:
    """Drops cached lookups when Postgres reports a change (LISTEN/NOTIFY).

    Best effort: while it is disconnected, the cache TTL still bounds how old an entry gets.
    """

    def __init__(
        self,
        database_url: str,
        *caches: EndpointRegistry | PolicyStore,
        retry_s: float = 5.0,
    ):
        self._url = database_url
        self._caches = caches
        self._retry_s = retry_s
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if not self._url:
            raise ConfigError("the model gateway needs DATABASE_URL")
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _run(self) -> None:
        url = make_url(self._url).set(drivername="postgresql")
        conninfo = url.render_as_string(hide_password=False)
        while True:
            try:
                async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
                    await conn.execute(f"LISTEN {CHANGE_CHANNEL}")
                    self._invalidate(None)  # whatever changed before we were listening
                    async for n in conn.notifies():
                        self._invalidate(n.payload or None)
            except (psycopg.Error, OSError) as e:
                log.warning("not listening for routing changes, retrying: %s", e)
            await asyncio.sleep(self._retry_s)

    def _invalidate(self, tenant_id: str | None) -> None:
        for cache in self._caches:
            cache.invalidate(tenant_id)
