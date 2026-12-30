"""Endpoint and policy lookup. TODO: back with Postgres (model_endpoint table) and the compiled
Base Kit `policies` block; health comes from the observability pipeline."""

from __future__ import annotations

from collections.abc import Mapping

from adlc.common.config import Settings
from adlc.model.autorouter.router import TenantModelPolicy
from adlc.model.tiers import ModelEndpoint, Tier

HOSTED_TIERS = (Tier.SMALL, Tier.MEDIUM, Tier.LARGE)


class EndpointRegistry:
    def __init__(self, endpoints: list[ModelEndpoint]):
        self._endpoints = endpoints

    @classmethod
    def default(
        cls,
        self_hosted_base_url: str,
        *,
        tier_urls: Mapping[Tier, str] | None = None,
        model_names: Mapping[str, str] | None = None,
    ) -> EndpointRegistry:
        """The platform's self-hosted tiers (infra/k8s/inference-{small,medium,large}.yaml).

        Each tier goes to `tier_urls[tier]`, or else `self_hosted_base_url`. `model_names`
        overrides the `model` sent for an endpoint id (dev against a hosted API).

        context_window equals the engine's --max-model-len; tests/test_inference_manifests.py
        keeps the two (and the served model names) in step. Prices are placeholders until the
        P0-02 benchmark (decision record 0001) sets them from measured cost.
        """
        urls = tier_urls or {}
        names = model_names or {}
        specs = [
            ("hosted/small", Tier.SMALL, 0.05, 0.10, 32_768),
            ("hosted/coder-medium", Tier.MEDIUM, 0.20, 0.60, 65_536),
            ("hosted/coder-large", Tier.LARGE, 0.60, 1.80, 131_072),
        ]
        return cls(
            [
                ModelEndpoint(
                    id,
                    "hosted",
                    tier,
                    price_in,
                    price_out,
                    window,
                    base_url=urls.get(tier) or self_hosted_base_url,
                    served_model=names.get(id),
                    supports_json_schema=True,  # vLLM guided decoding (infra/k8s)
                )
                for id, tier, price_in, price_out, window in specs
            ]
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> EndpointRegistry:
        return cls.default(
            settings.self_hosted_base_url,
            tier_urls={t: settings.self_hosted_url(t.label()) for t in HOSTED_TIERS},
            model_names=settings.self_hosted_model_names,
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
