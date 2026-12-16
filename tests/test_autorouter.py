import pytest

from adlc.model.autorouter.circuit_breaker import CircuitBreaker
from adlc.model.autorouter.router import (
    Autorouter,
    NoRouteError,
    RouteRequest,
    StaticPassRates,
    TenantModelPolicy,
)
from adlc.model.tiers import Tier

POLICY = TenantModelPolicy(["hosted:*", "byo:acme-azure"], "us", 100.0)


def req(**kw):
    base = {
        "tenant_id": "t_acme",
        "skill": "adlc-spec@1.3.0",
        "min_tier": Tier.MEDIUM,
        "est_input_tokens": 5000,
        "est_output_tokens": 1000,
    }
    return RouteRequest(**{**base, **kw})


def test_picks_cheapest_in_min_tier(endpoints):
    d = Autorouter(StaticPassRates()).route(req(), POLICY, endpoints)
    assert d.endpoint.id == "hosted/coder-medium"
    assert d.tier is Tier.MEDIUM


def test_skips_model_below_target_pass_rate(endpoints):
    rates = StaticPassRates({("adlc-spec", "hosted/coder-medium"): 0.5})
    d = Autorouter(rates).route(req(), POLICY, endpoints)
    assert d.endpoint.id == "hosted/coder-medium-b"


def test_escalation_moves_up_one_tier_and_respects_byo_ownership(endpoints):
    d = Autorouter(StaticPassRates()).route(req(escalations=1), POLICY, endpoints)
    assert d.tier is Tier.LARGE
    assert d.endpoint.id == "byo/acme-azure"  # cheapest allowed Large; never t_other's endpoint


def test_frontier_requires_policy(endpoints):
    with pytest.raises(NoRouteError):
        Autorouter(StaticPassRates()).route(req(escalations=2), POLICY, endpoints)
    allow = TenantModelPolicy([*POLICY.allowed_models, "frontier:*"], "us", 100.0)
    d = Autorouter(StaticPassRates()).route(req(escalations=2), allow, endpoints)
    assert d.endpoint.id == "frontier/vendor"


def test_large_context_moves_up(endpoints):
    d = Autorouter(StaticPassRates()).route(
        req(min_tier=Tier.SMALL, est_input_tokens=25_000), POLICY, endpoints
    )
    assert d.tier is Tier.MEDIUM
    assert "too large for small" in d.reason_text


def test_open_circuit_is_skipped(endpoints):
    t = [0.0]
    cb = CircuitBreaker(min_calls=4, clock=lambda: t[0])
    for _ in range(4):
        cb.record("hosted/coder-medium", ok=False)
    d = Autorouter(StaticPassRates(), breaker=cb).route(req(), POLICY, endpoints)
    assert d.endpoint.id == "hosted/coder-medium-b"
    t[0] = 31.0  # cooldown elapsed -> half-open
    assert not cb.is_open("hosted/coder-medium")


def test_budget_exhausted_blocks():
    with pytest.raises(NoRouteError):
        Autorouter(StaticPassRates()).route(req(), TenantModelPolicy(["hosted:*"], "us", 0.0), [])
