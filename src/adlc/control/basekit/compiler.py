"""Base Kit compiler -> (org profile, lint/format configs, gate set, model policies).

The org profile is the second half of the cached prompt prefix, so rendering must be
deterministic: same Base Kit in, byte-identical profile out. No timestamps, ids or user names.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import yaml

from adlc.common.tokens import count_tokens
from adlc.control.basekit.schema import BaseKit, Policies

MAX_PROFILE_TOKENS = 1500


class ProfileTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class Gate:
    name: str
    command: str | None = None  # None for model-free checks done in-engine (e.g. schema_valid)
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledPolicies:
    """What the model gateway enforces. Not part of the profile: models never see it."""

    allowed_models: tuple[str, ...]  # patterns over ModelEndpoint.policy_key, e.g. "hosted:*"
    data_residency: str


@dataclass(frozen=True)
class CompiledBaseKit:
    profile: str
    profile_hash: str  # prefix-cache key
    configs: dict[str, str]  # filename -> content, written into runner sandboxes
    gates: tuple[Gate, ...]
    policies: CompiledPolicies


def compile_basekit(kit: BaseKit) -> CompiledBaseKit:
    profile = render_profile(kit)
    n = count_tokens(profile)
    if n > MAX_PROFILE_TOKENS:
        raise ProfileTooLargeError(f"org profile is {n} tokens; limit {MAX_PROFILE_TOKENS}")
    return CompiledBaseKit(
        profile=profile,
        profile_hash=hashlib.sha256(profile.encode()).hexdigest(),
        configs=render_configs(kit),
        gates=tuple(gate_set(kit)),
        policies=compile_policies(kit.policies),
    )


def compile_policies(policies: Policies) -> CompiledPolicies:
    """On its own because the gateway needs only this, not the profile and its tokenizer."""
    return CompiledPolicies(tuple(policies.allowed_models), policies.data_residency)


def render_profile(kit: BaseKit) -> str:
    s, st = kit.stack, kit.standards
    lines = [
        f"# Organisation profile: {kit.org}",
        f"Domain: {kit.app_context.domain}.",
    ]
    if kit.app_context.users:
        lines.append(f"Users: {', '.join(kit.app_context.users)}.")
    langs = [kit.language.primary, *kit.language.secondary]
    lines.append(f"Languages: {', '.join(langs)} (primary {kit.language.primary}).")
    stack = {k: v for k, v in s.model_dump().items() if v}
    if stack:
        lines.append("Stack: " + "; ".join(f"{k} {v}" for k, v in sorted(stack.items())) + ".")
    if st.style:
        lines.append(f"Code must pass: {', '.join(st.style)}.")
    if st.testing:
        lines.append(
            f"Tests use {st.testing.framework}; minimum coverage {st.testing.min_coverage}%."
        )
    if st.security:
        lines.append(f"Security baseline: {', '.join(st.security)}.")
    if st.conventions:
        lines.append(f"Conventions: see {st.conventions} (retrieved on demand).")
    if kit.app_context.glossary:
        lines.append(f"Glossary: see {kit.app_context.glossary} (retrieved on demand).")
    return "\n".join(lines) + "\n"


def render_configs(kit: BaseKit) -> dict[str, str]:
    out: dict[str, str] = {}
    style = set(kit.standards.style)
    if "eslint" in style:
        out[".eslintrc.json"] = json.dumps(
            {
                "root": True,
                "extends": ["eslint:recommended"],
                "parserOptions": {"ecmaVersion": "latest", "sourceType": "module"},
            },
            indent=2,
            sort_keys=True,
        )
    if "prettier" in style:
        out[".prettierrc.json"] = json.dumps({"singleQuote": True, "printWidth": 100}, indent=2)
    if "python" in [kit.language.primary, *kit.language.secondary]:
        out["ruff.toml"] = 'line-length = 100\n[lint]\nselect = ["E", "F", "I", "B"]\n'
    t = kit.standards.testing
    if t and t.framework == "vitest":
        out["vitest.coverage.json"] = json.dumps(
            {"thresholds": {"lines": t.min_coverage, "branches": t.min_coverage}}, indent=2
        )
    return out


def gate_set(kit: BaseKit) -> list[Gate]:
    """Deterministic gates every skill inherits (principle 3: deterministic first)."""
    gates: list[Gate] = []
    style = set(kit.standards.style)
    if "prettier" in style:
        gates.append(Gate("format", "npx prettier --check ."))
    if "eslint" in style:
        gates.append(Gate("lint", "npx eslint ."))
    if "python" in [kit.language.primary, *kit.language.secondary]:
        gates.append(Gate("lint_py", "ruff check ."))
    if kit.language.primary == "typescript":
        gates.append(Gate("typecheck", "npx tsc --noEmit"))
    t = kit.standards.testing
    if t:
        cmd = {"vitest": "npx vitest run --coverage", "pytest": "pytest --cov"}.get(
            t.framework, f"{t.framework}"
        )
        gates.append(Gate("tests", cmd, {"min_coverage": t.min_coverage}))
    if kit.standards.security:
        gates.append(
            Gate("security", "semgrep --config auto --error", {"baselines": kit.standards.security})
        )
    return gates


def load_basekit(text: str) -> BaseKit:
    return BaseKit.model_validate(yaml.safe_load(text))
