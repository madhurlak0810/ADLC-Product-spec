"""Rating service: turns usage events into credits, once.

The credit formula comes from the Product Spec Sheet. Each set of constants is a numbered
version (``CreditFormula.v1()``). To change a price, add a new version; never edit an old one.
Every rated line records the version that priced it, so old invoices can always be re-derived.

Credits for a model call:

    weighted = uncached_in + cached_in * cached_input_weight + out * output_weight
    base     = weighted / 1000 * credits_per_1k_tokens
    hosted   : base * tier_multiplier[tier]
    BYO      : base * byo_orchestration_rate        (tenant pays its own model)
    frontier : frontier_cost_usd * (1 + frontier_margin) / usd_per_credit
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from adlc.common.events import ModelCallUsage, SkillRunUsage, UsageEventBase


@dataclass(frozen=True)
class CreditFormula:
    version: str
    credits_per_1k_tokens: float
    tier_multiplier: Mapping[str, float]
    cached_input_weight: float  # a cached input token costs this fraction of an uncached one
    output_weight: float  # w: an output token weighs this many input tokens
    byo_orchestration_rate: float  # BYO: share of base we charge for orchestration
    frontier_margin: float  # frontier: pass-through cost plus this margin
    usd_per_credit: float

    @classmethod
    def v1(cls) -> CreditFormula:
        return cls(
            version="v1",
            # OPEN DECISION (0-05): base rate and credit price are not set yet; they need the
            # pricing owner. 1.0 and $0.01 are working values only.
            credits_per_1k_tokens=1.0,
            tier_multiplier=MappingProxyType({"small": 0.3, "medium": 1.0, "large": 3.0}),
            cached_input_weight=0.1,
            output_weight=4.0,
            byo_orchestration_rate=0.2,
            # OPEN DECISION (0-05): not in the spec's constant table; confirm with pricing owner.
            frontier_margin=0.2,
            usd_per_credit=0.01,
        )

    @classmethod
    def get(cls, version: str) -> CreditFormula:
        try:
            return _VERSIONS[version]()
        except KeyError:
            raise KeyError(f"unknown credit formula version {version!r}") from None

    @classmethod
    def current(cls) -> CreditFormula:
        return cls.get(CURRENT_VERSION)

    def rate_model_call(self, e: ModelCallUsage, frontier_cost_usd: float = 0.0) -> float:
        t = e.tokens
        uncached = t.in_ - t.cached
        weighted = uncached + t.cached * self.cached_input_weight + t.out * self.output_weight
        base = weighted / 1000 * self.credits_per_1k_tokens
        if e.byo:
            return round(base * self.byo_orchestration_rate, 6)
        if e.tier == "frontier":
            return round(frontier_cost_usd * (1 + self.frontier_margin) / self.usd_per_credit, 6)
        return round(base * self.tier_multiplier[e.tier], 6)

    def rate_skill_run(self, e: SkillRunUsage) -> float:
        return e.premium_fee_credits


_VERSIONS = {"v1": CreditFormula.v1}
CURRENT_VERSION = "v1"


@dataclass
class RatedLine:
    tenant_id: str
    project_id: str
    skill: str
    credits: float
    event_keys: list[str]  # every invoice line traces back to its events
    formula_version: str  # the CreditFormula version that priced this line


class RatingService:
    def __init__(self, formula: CreditFormula | None = None):
        self.formula = formula or CreditFormula.current()

    def rate(self, events: list[UsageEventBase]) -> list[RatedLine]:
        lines: dict[tuple[str, str, str], RatedLine] = {}
        acc: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        for e in events:
            key = (e.tenant_id, e.project_id, getattr(e, "skill", ""))
            if isinstance(e, ModelCallUsage):
                acc[key] += self.formula.rate_model_call(e)
            elif isinstance(e, SkillRunUsage):
                acc[key] += self.formula.rate_skill_run(e)
            line = lines.setdefault(key, RatedLine(*key, 0.0, [], self.formula.version))
            line.event_keys.append(e.idempotency_key)
        for k, line in lines.items():
            line.credits = round(acc[k], 6)
        return list(lines.values())
