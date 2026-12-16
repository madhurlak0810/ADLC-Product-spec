"""Autorouter v1 (Phase 2): rules. Sends each step to the cheapest tier that meets the skill's
minimum and the tenant's policy; escalates only when a gate fails.

v2 (Phase 4) replaces `PassRateStore` lookups with a learned policy over (skill, model) arms.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Protocol

from adlc.model.autorouter.circuit_breaker import CircuitBreaker
from adlc.model.tiers import ModelEndpoint, Tier

COMFORTABLE_WINDOW_FRACTION = 0.6


@dataclass
class TenantModelPolicy:
    # Base Kit policies.allowed_models, e.g. ["hosted:*", "byo:acme-azure"]
    allowed_models: list[str]
    data_residency: str
    budget_credits_left: float

    def allows(self, m: ModelEndpoint) -> bool:
        return any(fnmatch.fnmatch(m.policy_key, pat) for pat in self.allowed_models)


@dataclass
class RouteRequest:
    tenant_id: str
    skill: str  # "adlc-spec@1.3.0"
    min_tier: Tier
    est_input_tokens: int
    est_output_tokens: int
    escalations: int = 0  # incremented after a gate fails twice through repairs
    cached_fraction: float = 0.0


@dataclass
class RouteDecision:
    endpoint: ModelEndpoint
    tier: Tier
    reason: list[str] = field(default_factory=list)

    @property
    def reason_text(self) -> str:
        return "; ".join(self.reason)


class NoRouteError(RuntimeError):
    pass


class PassRateStore(Protocol):
    """First-pass rate per (skill name, endpoint id), from StepRun gate_results telemetry."""

    def get(self, skill: str, endpoint_id: str) -> float | None: ...


class StaticPassRates:
    def __init__(self, rates: dict[tuple[str, str], float] | None = None):
        self.rates = rates or {}

    def get(self, skill: str, endpoint_id: str) -> float | None:
        return self.rates.get((skill.split("@")[0], endpoint_id))


class Autorouter:
    def __init__(
        self,
        pass_rates: PassRateStore,
        breaker: CircuitBreaker | None = None,
        target_pass_rate: float = 0.8,
    ):
        self.pass_rates = pass_rates
        self.breaker = breaker or CircuitBreaker()
        self.target_pass_rate = target_pass_rate

    def route(
        self, req: RouteRequest, policy: TenantModelPolicy, endpoints: list[ModelEndpoint]
    ) -> RouteDecision:
        reason: list[str] = []

        # 1. Filter by tenant policy (allowed models, residency, budget, tenant ownership).
        if policy.budget_credits_left <= 0:
            raise NoRouteError("budget exhausted")
        candidates = [
            m
            for m in endpoints
            if policy.allows(m)
            and m.region == policy.data_residency
            and (m.tenant_id is None or m.tenant_id == req.tenant_id)
        ]
        reason.append(f"policy kept {len(candidates)}/{len(endpoints)} endpoints")

        # 2. Start at min_tier (+ escalations); move up if context exceeds comfortable window.
        tier = Tier(min(req.min_tier + req.escalations, Tier.FRONTIER))
        if req.escalations:
            reason.append(f"escalated {req.escalations} tier(s) after gate failures")

        while tier <= Tier.FRONTIER:
            in_tier = [m for m in candidates if m.tier == tier]
            fits = [
                m
                for m in in_tier
                if req.est_input_tokens <= m.context_window * COMFORTABLE_WINDOW_FRACTION
            ]
            if in_tier and not fits:
                reason.append(f"context {req.est_input_tokens} too large for {tier.label()}")
            healthy = [m for m in fits if m.healthy and not self.breaker.is_open(m.id)]
            if healthy:
                return self._pick(req, tier, healthy, reason)
            if not in_tier:
                reason.append(f"no allowed {tier.label()} model")
            elif fits:
                reason.append(f"all {tier.label()} models unhealthy or circuit open")
            if tier == Tier.FRONTIER:
                break
            tier = Tier(tier + 1)

        raise NoRouteError("; ".join(reason))

    # 3. Lowest expected cost whose recorded first-pass rate meets target.
    def _pick(
        self, req: RouteRequest, tier: Tier, healthy: list[ModelEndpoint], reason: list[str]
    ) -> RouteDecision:
        def cost(m: ModelEndpoint) -> float:
            return m.expected_cost(req.est_input_tokens, req.est_output_tokens, req.cached_fraction)

        qualified = []
        for m in healthy:
            rate = self.pass_rates.get(req.skill, m.id)
            # Cold start: no data yet counts as qualified so the arm gets explored.
            if rate is None or rate >= self.target_pass_rate:
                qualified.append(m)
        pool = qualified or healthy
        if not qualified:
            reason.append("no model met target pass rate; using cheapest healthy")
        choice = min(pool, key=cost)
        reason.append(f"chose {choice.id} ({tier.label()}) at est ${cost(choice):.5f}")
        return RouteDecision(endpoint=choice, tier=tier, reason=reason)
