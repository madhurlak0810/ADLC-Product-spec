"""Context assembly (principle 4: smallest sufficient context).

Fixed order:
  1. platform system text          ┐ cached prefix — byte-identical across calls
  2. org profile (compiled Base Kit)┘ (platform text may be shared across tenants; profile on is tenant-scoped)
  3. skill instructions (SKILL.md)
  4. tag-matched specs and lessons + repo map
  5. step input

Cut to the skill's token budget by trimming (4) first, never (1)-(3) or (5).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from adlc.common.tokens import count_tokens, truncate_to_tokens
from adlc.execution.context_store.store import ContextDoc

# Anything that varies per run must never appear before the org profile ends.
_VOLATILE = [
    re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"),  # ISO timestamps
    re.compile(r"\b(?:run|step|call)_[0-9a-f]{4,}\b"),  # run/step ids
]


class UnstablePrefixError(ValueError):
    pass


def assert_stable_prefix(prefix: str) -> None:
    for pat in _VOLATILE:
        if m := pat.search(prefix):
            raise UnstablePrefixError(f"volatile token {m.group(0)!r} in cached prefix")


@dataclass
class AssembledContext:
    messages: list[dict]
    prefix_hash: str
    tokens_by_section: dict[str, int]
    dropped_docs: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens_by_section.values())


class BudgetExceededError(ValueError):
    pass


def assemble_context(
    *,
    platform_text: str,
    org_profile: str,
    skill_instructions: str,
    retrieved: list[ContextDoc],
    repo_map: str,
    step_input: str,
    budget_tokens: int,
) -> AssembledContext:
    prefix = platform_text.rstrip() + "\n\n" + org_profile.rstrip() + "\n"
    assert_stable_prefix(prefix)

    fixed = {
        "prefix": count_tokens(prefix),
        "skill": count_tokens(skill_instructions),
        "input": count_tokens(step_input),
    }
    room = budget_tokens - sum(fixed.values())
    if room < 0:
        raise BudgetExceededError(
            f"prefix+skill+input need {sum(fixed.values())} tokens; budget {budget_tokens}"
        )

    # Knowledge first (highest score first), then repo map with what remains.
    kept, dropped, used = [], [], 0
    for d in sorted(retrieved, key=lambda d: -d.score):
        if used + d.tokens <= room:
            kept.append(d)
            used += d.tokens
        else:
            dropped.append(d.id)
    rmap = (
        truncate_to_tokens(repo_map, max(0, room - used)) if repo_map and room - used > 32 else ""
    )

    knowledge = "\n\n".join(f"<{d.kind} id={d.id}>\n{d.text}\n</{d.kind}>" for d in kept)
    context_block = "\n\n".join(
        x for x in [knowledge, f"<repo_map>\n{rmap}\n</repo_map>" if rmap else ""] if x
    )

    messages = [
        {"role": "system", "content": prefix},
        {"role": "system", "content": skill_instructions},
    ]
    if context_block:
        messages.append({"role": "user", "content": context_block})
    messages.append({"role": "user", "content": step_input})

    return AssembledContext(
        messages=messages,
        prefix_hash=hashlib.sha256(prefix.encode()).hexdigest(),
        tokens_by_section={**fixed, "knowledge": used, "repo_map": count_tokens(rmap)},
        dropped_docs=dropped,
    )
