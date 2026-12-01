"""Tenant context. Principle 5: every row, cache key, vector and sandbox is scoped to a tenant."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum


class PlanTier(StrEnum):
    STARTER = "starter"
    GROWTH = "growth"
    SCALE = "scale"
    ENTERPRISE = "enterprise"


class Role(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    BUILDER = "builder"
    VIEWER = "viewer"


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    user_id: str
    role: Role
    tier: PlanTier
    region: str
    project_id: str | None = None

    @property
    def dedicated_capable(self) -> bool:
        """Scale and Enterprise may add dedicated GPUs or a VPC deployment."""
        return self.tier in (PlanTier.SCALE, PlanTier.ENTERPRISE)


_current: ContextVar[TenantContext | None] = ContextVar("adlc_tenant", default=None)


def set_tenant(ctx: TenantContext) -> None:
    _current.set(ctx)


def current_tenant() -> TenantContext:
    ctx = _current.get()
    if ctx is None:
        raise RuntimeError("No tenant in context; every request must be tenant-scoped")
    return ctx


def tenant_scoped_key(tenant_id: str, *parts: str) -> str:
    """Cache/object/vector key that can never collide across tenants.

    The tenant id is hashed into a salt so keys also don't leak tenant ids in shared stores.
    """
    salt = hashlib.sha256(f"adlc-tenant-salt:{tenant_id}".encode()).hexdigest()[:16]
    return ":".join([salt, *parts])
