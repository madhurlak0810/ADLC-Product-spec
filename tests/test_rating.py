"""Credit formula v1, checked against hand-calculated values.

Constants (Product Spec Sheet): small 0.3, medium 1, large 3, output weight w = 4,
cached input 0.1, BYO orchestration 0.2. Working values (open decision): 1 credit per 1k
weighted tokens, $0.01 per credit, frontier margin 0.2.
"""

import pytest

from adlc.common.events import ModelCallUsage, SkillRunUsage
from adlc.control.billing.rating import CreditFormula, RatingService

V1 = CreditFormula.v1()


def call(tier="medium", tokens_in=0, cached=0, out=0, byo=False, key="s:call_0"):
    return ModelCallUsage(
        idempotency_key=key,
        tenant_id="t",
        project_id="p",
        step_run_id="s",
        skill="adlc-spec@1.3.0",
        model=f"hosted/coder-{tier}",
        tier=tier,
        byo=byo,
        tokens={"in": tokens_in, "cached": cached, "out": out},
    )


def test_v1_constants_match_spec():
    assert V1.version == "v1"
    assert dict(V1.tier_multiplier) == {"small": 0.3, "medium": 1.0, "large": 3.0}
    assert V1.output_weight == 4.0
    assert V1.cached_input_weight == 0.1
    assert V1.byo_orchestration_rate == 0.2


def test_formula_versions_are_immutable():
    with pytest.raises(AttributeError):
        V1.output_weight = 5.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        V1.tier_multiplier["small"] = 1.0  # type: ignore[index]
    assert CreditFormula.get("v1") == V1
    assert CreditFormula.current().version == "v1"
    with pytest.raises(KeyError):
        CreditFormula.get("v0")


@pytest.mark.parametrize(
    ("name", "event", "frontier_cost_usd", "expected"),
    [
        # 2000 uncached + 250 out * 4 = 3000 weighted -> 3.0 base * 0.3 small
        ("uncached small", call("small", 2000, 0, 250), 0.0, 0.9),
        # 1000 uncached + 500 out * 4 = 3000 weighted -> 3.0 base * 1 medium
        ("uncached medium", call("medium", 1000, 0, 500), 0.0, 3.0),
        # 1110 uncached + 3010 cached * 0.1 + 860 out * 4 = 1110 + 301 + 3440 = 4851
        # -> 4.851 base * 3 large
        ("mostly cached large", call("large", 4120, 3010, 860), 0.0, 14.553),
        # same tokens, BYO: 4.851 base * 0.2 orchestration (tier is ignored)
        ("byo", call("large", 4120, 3010, 860, byo=True), 0.0, 0.9702),
        # frontier: $0.05 * 1.2 margin / $0.01 per credit (tokens are ignored)
        ("frontier", call("frontier", 4120, 3010, 860), 0.05, 6.0),
    ],
)
def test_model_call_credits(name, event, frontier_cost_usd, expected):
    got = V1.rate_model_call(event, frontier_cost_usd=frontier_cost_usd)
    assert got == pytest.approx(expected, abs=1e-6), name
    assert round(got, 6) == round(expected, 6), name


def test_premium_skill_fee():
    e = SkillRunUsage(
        idempotency_key="s:run",
        tenant_id="t",
        project_id="p",
        step_run_id="s",
        skill="adlc-spec@1.3.0",
        premium_fee_credits=2.5,
    )
    assert V1.rate_skill_run(e) == pytest.approx(2.5, abs=1e-6)


def test_rated_lines_carry_formula_version_and_sum():
    events = [
        call("large", 4120, 3010, 860, key="s:call_0"),  # 14.553
        call("large", 4120, 3010, 860, byo=True, key="s:call_1"),  # 0.9702
        SkillRunUsage(
            idempotency_key="s:run",
            tenant_id="t",
            project_id="p",
            step_run_id="s",
            skill="adlc-spec@1.3.0",
            premium_fee_credits=2.5,
        ),
    ]
    [line] = RatingService().rate(events)
    assert line.formula_version == "v1"
    assert line.credits == pytest.approx(14.553 + 0.9702 + 2.5, abs=1e-6)
    assert line.event_keys == ["s:call_0", "s:call_1", "s:run"]
