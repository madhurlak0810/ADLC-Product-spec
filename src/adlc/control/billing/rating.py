"""Rating service: turns usage events into credits, once.

The credit formula lives in the Product Spec Sheet (tier multiplier, cache discount, output
weight, BYO orchestration rate). The numbers below are PLACEHOLDERS until copied from there.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from adlc.common.events import ModelCallUsage, SkillRunUsage, UsageEventBase


@dataclass(frozen=True)
class CreditFormula:
    credits_per_1k_tokens: float = 1.0  # TODO(spec): base rate
    tier_multiplier: dict[str, float] = field(
        default_factory=lambda: {"small": 0.25, "medium": 1.0, "large": 3.0, "frontier": 0.0}
    )
    cache_discount: float = 0.9  # cached input tokens cost (1 - discount)
    output_weight: float = 3.0  # output tokens weigh more than input
    byo_orchestration_rate: float = 0.1  # BYO: tenant pays its own model; we charge orchestration
    frontier_margin: float = 0.2  # frontier: pass-through cost plus margin
    usd_per_credit: float = 0.01

    def rate_model_call(self, e: ModelCallUsage, frontier_cost_usd: float = 0.0) -> float:
        t = e.tokens
        uncached = t.in_ - t.cached
        weighted = uncached + t.cached * (1 - self.cache_discount) + t.out * self.output_weight
        base = weighted / 1000 * self.credits_per_1k_tokens
        if e.byo:
            return round(base * self.byo_orchestration_rate, 6)
        if e.tier == "frontier":
            return round(frontier_cost_usd * (1 + self.frontier_margin) / self.usd_per_credit, 6)
        return round(base * self.tier_multiplier[e.tier], 6)

    def rate_skill_run(self, e: SkillRunUsage) -> float:
        return e.premium_fee_credits


@dataclass
class RatedLine:
    tenant_id: str
    project_id: str
    skill: str
    credits: float
    event_keys: list[str]  # every invoice line traces back to its events


class RatingService:
    def __init__(self, formula: CreditFormula | None = None):
        self.formula = formula or CreditFormula()

    def rate(self, events: list[UsageEventBase]) -> list[RatedLine]:
        lines: dict[tuple[str, str, str], RatedLine] = {}
        acc: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        for e in events:
            key = (e.tenant_id, e.project_id, getattr(e, "skill", ""))
            if isinstance(e, ModelCallUsage):
                acc[key] += self.formula.rate_model_call(e)
            elif isinstance(e, SkillRunUsage):
                acc[key] += self.formula.rate_skill_run(e)
            lines.setdefault(key, RatedLine(*key, 0.0, [])).event_keys.append(e.idempotency_key)
        for k, line in lines.items():
            line.credits = round(acc[k], 6)
        return list(lines.values())
