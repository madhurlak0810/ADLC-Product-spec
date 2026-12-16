"""Endpoint and policy lookup. TODO: back with Postgres (model_endpoint table) and the compiled
Base Kit `policies` block; health comes from the observability pipeline."""

from __future__ import annotations

from adlc.model.autorouter.router import TenantModelPolicy
from adlc.model.tiers import ModelEndpoint, Tier


class EndpointRegistry:
    def __init__(self, endpoints: list[ModelEndpoint]):
        self._endpoints = endpoints

    @classmethod
    def default(cls, self_hosted_base_url: str) -> EndpointRegistry:
        # Placeholder catalogue; real models and prices are decided by the P0-02 benchmark.
        return cls(
            [
                ModelEndpoint(
                    "hosted/small",
                    "hosted",
                    Tier.SMALL,
                    0.05,
                    0.10,
                    32_000,
                    base_url=self_hosted_base_url,
                ),
                ModelEndpoint(
                    "hosted/coder-medium",
                    "hosted",
                    Tier.MEDIUM,
                    0.20,
                    0.60,
                    128_000,
                    base_url=self_hosted_base_url,
                ),
                ModelEndpoint(
                    "hosted/coder-large",
                    "hosted",
                    Tier.LARGE,
                    0.60,
                    1.80,
                    128_000,
                    base_url=self_hosted_base_url,
                ),
            ]
        )

    def for_tenant(self, tenant_id: str) -> list[ModelEndpoint]:
        return [e for e in self._endpoints if e.tenant_id in (None, tenant_id)]

    def add(self, endpoint: ModelEndpoint) -> None:
        self._endpoints.append(endpoint)


class PolicyStore:
    def __init__(self) -> None:
        self._policies: dict[str, TenantModelPolicy] = {}

    def set(self, tenant_id: str, policy: TenantModelPolicy) -> None:
        self._policies[tenant_id] = policy

    def get(self, tenant_id: str) -> TenantModelPolicy:
        return self._policies.get(
            tenant_id,
            TenantModelPolicy(
                allowed_models=["hosted:*"], data_residency="us", budget_credits_left=float("inf")
            ),
        )
