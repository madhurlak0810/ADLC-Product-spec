import pytest

from adlc.control.basekit.compiler import compile_basekit, load_basekit
from adlc.execution.context_store.store import ContextDoc
from adlc.execution.skills_engine.context import (
    BudgetExceededError,
    UnstablePrefixError,
    assemble_context,
)


def kit(root):
    return load_basekit((root / "examples/base-kit.yaml").read_text())


def test_policies_are_compiled_but_not_shown_to_models(root):
    c = compile_basekit(kit(root))
    assert c.policies.allowed_models == ("hosted:*", "byo:acme-azure")
    assert c.policies.data_residency == "us"
    assert "byo:acme-azure" not in c.profile


def test_compile_is_deterministic_and_small(root):
    a, b = compile_basekit(kit(root)), compile_basekit(kit(root))
    assert a.profile == b.profile and a.profile_hash == b.profile_hash
    assert "freight brokerage" in a.profile
    assert {g.name for g in a.gates} >= {"format", "lint", "typecheck", "tests", "security"}
    assert ".eslintrc.json" in a.configs and "ruff.toml" in a.configs


def _assemble(profile, docs=(), budget=4000, **kw):
    return assemble_context(
        platform_text="PLATFORM",
        org_profile=profile,
        skill_instructions="SKILL",
        retrieved=list(docs),
        repo_map=kw.get("repo_map", ""),
        step_input="INPUT",
        budget_tokens=budget,
    )


def test_fixed_order_and_stable_prefix(root):
    profile = compile_basekit(kit(root)).profile
    ctx = _assemble(profile, [ContextDoc("d1", "t", "spec", {}, "prior spec", 1.0)])
    contents = [m["content"] for m in ctx.messages]
    assert contents[0].startswith("PLATFORM") and profile.strip() in contents[0]
    assert contents[1] == "SKILL" and contents[-1] == "INPUT"
    assert _assemble(profile).prefix_hash == ctx.prefix_hash


def test_volatile_prefix_rejected():
    with pytest.raises(UnstablePrefixError):
        _assemble("profile built at 2026-11-17T14:03:22Z")


def test_knowledge_trimmed_to_budget():
    big = ContextDoc("big", "t", "spec", {}, "x " * 4000, 0.9)
    small = ContextDoc("small", "t", "lesson", {}, "keep me", 0.5)
    ctx = _assemble("profile", [big, small], budget=200)
    assert ctx.dropped_docs == ["big"]
    assert ctx.total_tokens <= 200


def test_budget_too_small_for_fixed_sections():
    with pytest.raises(BudgetExceededError):
        _assemble("p" * 4000, budget=100)
