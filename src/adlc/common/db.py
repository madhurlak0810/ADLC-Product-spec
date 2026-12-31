"""Postgres access. Every tenant-owned query goes through `tenant_session`.

Row-level security in migrations/sql/0001_init.sql compares each row's tenant_id with the
`app.tenant_id` setting. `tenant_session` sets it with `SET LOCAL` semantics at the start of
every transaction, so it never outlives the transaction and never leaks to the next user of a
pooled connection. A session opened without it sees no tenant rows: the policies fail closed.

Services must connect as the application role (adlc_app). A superuser or the table owner
bypasses RLS, which is why migrations run as a separate role (adlc_migrator).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from sqlalchemy import Connection, event, make_url, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, SessionTransaction

from adlc.common.config import get_settings
from adlc.common.tenancy import TenantContext

DRIVER = "postgresql+psycopg"
_TENANT_KEY = "adlc_tenant_id"
_SET_TENANT = text("SELECT set_config('app.tenant_id', :tenant_id, true)")


def sync_url(url: str) -> str:
    """Use psycopg 3 for a plain postgres:// or postgresql:// URL; keep an explicit driver."""
    parsed = make_url(url)
    if parsed.drivername in ("postgres", "postgresql"):
        parsed = parsed.set(drivername=DRIVER)
    return parsed.render_as_string(hide_password=False)


def create_engine(url: str | None = None, **kwargs: Any) -> AsyncEngine:
    url = url or get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    kwargs.setdefault("pool_pre_ping", True)
    return create_async_engine(sync_url(url), **kwargs)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Process-wide engine built from Settings.database_url."""
    return create_engine()


@lru_cache(maxsize=1)
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    return create_session_factory(get_engine())


@asynccontextmanager
async def tenant_session(
    ctx: TenantContext | str, factory: async_sessionmaker[AsyncSession] | None = None
) -> AsyncIterator[AsyncSession]:
    """Open a session scoped to one tenant, inside a transaction that commits on exit.

    `ctx` may be a bare tenant id, for internal services that act for a tenant but no user.
    `app.tenant_id` is set before the first query of the transaction. Don't commit inside the
    block; if a caller does, any transaction the session begins afterwards is scoped the same.
    """
    tenant_id = ctx if isinstance(ctx, str) else ctx.tenant_id
    if not tenant_id:
        raise ValueError("tenant_session needs a non-empty tenant_id")
    factory = factory or get_session_factory()
    async with factory(info={_TENANT_KEY: tenant_id}) as session, session.begin():
        yield session


@event.listens_for(Session, "after_begin")
def _set_tenant_on_begin(
    session: Session, transaction: SessionTransaction, connection: Connection
) -> None:
    tenant_id = session.info.get(_TENANT_KEY)
    if tenant_id is not None:
        # set_config(..., is_local => true) is SET LOCAL, but takes a bound parameter.
        connection.execute(_SET_TENANT, {"tenant_id": tenant_id})
