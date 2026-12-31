import asyncio
import json

import pytest

from adlc.common.events import EventSigner, InMemorySink, ModelCallUsage
from adlc.control.basekit.compiler import compile_basekit, load_basekit
from adlc.control.billing.rating import RatingService
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import (
    EvalStatus,
    ImmutableVersionError,
    SkillRegistry,
)
from adlc.edge.budget import BudgetCaps, BudgetGuard, InMemoryCounter
from adlc.execution.context_store.store import InMemoryContextStore
from adlc.execution.skills_engine.engine import SkillsEngine, StepInput
from adlc.metering.pipeline import InMemoryUsageStore, UsageConsumer
from adlc.model.adapters.base import FakeAdapter
from adlc.model.autorouter.router import Autorouter, StaticPassRates, TenantModelPolicy
from adlc.model.gateway.service import ModelGateway
from adlc.model.tiers import Tier

GOOD = json.dumps(
    {
        "spec": {
            "title": "Invoice approval",
            "summary": "Approve invoices over $10,000",
            "components": ["invoices"],
            "acceptance_criteria": [
                {
                    "id": "AC-1",
                    "given": "an invoice of $12,000",
                    "when": "finance submits it",
                    "then": "status is pending_approval",
                }
            ],
        }
    }
)
VAGUE = GOOD.replace("status is pending_approval", "it works correctly")
POLICY = TenantModelPolicy(["hosted:*"], "us", 100.0)


def _engine(responses):
    sink, signer = InMemorySink(), EventSigner.from_hex("")
    adapter = FakeAdapter(responses)
    gw = ModelGateway(Autorouter(StaticPassRates()), {"hosted": adapter}, sink, signer)
    return SkillsEngine(gw, InMemoryContextStore(), sink, signer), sink, signer, adapter


def _run(engine, root, endpoints):
    pkg = SkillPackage.load(root / "skills/adlc-spec")
    bk = compile_basekit(load_basekit((root / "examples/base-kit.yaml").read_text()))
    step = StepInput("t_acme", "p_invoices", "step_8f2c", "Approve invoices over $10,000")
    hosted = [e for e in endpoints if e.provider == "hosted"]
    return asyncio.run(engine.run_step(pkg, bk, step, POLICY, hosted))


def test_step_passes_first_try_and_meters(root, endpoints):
    engine, sink, *_ = _engine([GOOD])
    res = _run(engine, root, endpoints)
    assert res.attempts == 1 and res.final_tier is Tier.MEDIUM
    kinds = [e.kind for e in sink.events]
    assert kinds == ["model_call", "skill_run"]
    assert sink.events[0].idempotency_key == "step_8f2c:call_0"


def test_two_repairs_then_escalate(root, endpoints):
    engine, _sink, _, adapter = _engine([VAGUE, VAGUE, VAGUE, GOOD])
    res = _run(engine, root, endpoints)
    assert res.attempts == 4
    assert res.final_tier is Tier.LARGE
    assert [c[0] for c in adapter.calls][-1] == "hosted/coder-large"
    assert "untestable" in adapter.calls[1][1].messages[-1]["content"]


def test_consumer_dedupes_and_verifies(root, endpoints):
    engine, sink, signer, _ = _engine([GOOD])
    _run(engine, root, endpoints)
    store = InMemoryUsageStore()
    consumer = UsageConsumer(store, [signer.public_key])
    raw = sink.events[0].model_dump_json(by_alias=True)
    assert consumer.handle(raw) is True
    assert consumer.handle(raw) is False  # duplicate
    tampered = json.loads(raw)
    tampered["tokens"]["out"] = 1
    tampered["idempotency_key"] = "x"
    assert consumer.handle(json.dumps(tampered)) is False
    assert consumer.rejected == ["x"]


def test_rating_traces_back_to_events():
    e = ModelCallUsage(
        idempotency_key="s:call_0",
        tenant_id="t",
        project_id="p",
        step_run_id="s",
        skill="adlc-spec@1.3.0",
        model="hosted/coder-medium",
        tier="medium",
        tokens={"in": 4120, "cached": 3010, "out": 860},
    )
    [line] = RatingService().rate([e])
    assert line.credits > 0 and line.event_keys == ["s:call_0"]
    byo = e.model_copy(update={"byo": True})
    assert RatingService().rate([byo])[0].credits < line.credits


def test_registry_requires_evals_and_is_immutable(root):
    class Store:
        def put(self, key, data):
            return f"s3://skills/{key}"

    class Evals:
        def __init__(self, s):
            self.s = s

        def run(self, pkg):
            return self.s

    pkg = SkillPackage.load(root / "skills/adlc-spec")
    with pytest.raises(ValueError):
        SkillRegistry(Store(), Evals(EvalStatus.FAILED)).publish(pkg)
    reg = SkillRegistry(Store(), Evals(EvalStatus.PASSED))
    rec = reg.publish(pkg)
    assert rec.package_uri.endswith("adlc-spec/1.3.0.tar.gz")
    with pytest.raises(ImmutableVersionError):
        reg.publish(pkg)


def test_budget_blocks_new_runs_only():
    guard = BudgetGuard(InMemoryCounter())
    caps = BudgetCaps(tenant_pool=100, project_caps={"p2": 10})
    assert guard.check_new_run("t", "p1", "2026-12", caps).allowed
    guard.record("t", "p1", "2026-12", 85)
    d = guard.check_new_run("t", "p1", "2026-12", caps)
    assert d.allowed and d.alert == "80%" and d.credits_left == 15
    assert guard.check_new_run("t", "p2", "2026-12", caps).credits_left == 10  # the project's cap
    guard.record("t", "p1", "2026-12", 20)
    assert not guard.check_new_run("t", "p1", "2026-12", caps).allowed
