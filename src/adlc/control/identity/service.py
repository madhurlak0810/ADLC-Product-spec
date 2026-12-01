"""Tenants and identity. SSO is delegated (WorkOS, Auth0 or Keycloak); this service maps an
IdP subject to (tenant, user, role) and owns orgs, workspaces, projects and roles."""

from __future__ import annotations

from typing import Protocol

from adlc.common.tenancy import PlanTier, Role, TenantContext


class IdentityProvider(Protocol):
    def verify(self, bearer_token: str) -> str:
        """Return the SSO subject for a valid token or raise."""


class IdentityService:
    def __init__(self, idp: IdentityProvider):
        self.idp = idp
        # TODO: Postgres tables tenant, app_user (see migrations/0001_init.sql)
        self._users: dict[str, tuple[str, str, Role]] = {}
        self._tenants: dict[str, tuple[PlanTier, str]] = {}

    def register_tenant(self, tenant_id: str, tier: PlanTier, region: str) -> None:
        self._tenants[tenant_id] = (tier, region)

    def register_user(self, sso_subject: str, tenant_id: str, user_id: str, role: Role) -> None:
        self._users[sso_subject] = (tenant_id, user_id, role)

    def resolve(self, bearer_token: str, project_id: str | None = None) -> TenantContext:
        subject = self.idp.verify(bearer_token)
        tenant_id, user_id, role = self._users[subject]
        tier, region = self._tenants[tenant_id]
        return TenantContext(tenant_id, user_id, role, tier, region, project_id)
