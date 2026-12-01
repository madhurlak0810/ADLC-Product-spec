"""Skill selection. The router sees only skill names and one-line descriptions
(progressive loading, level 1). Runs on the Small tier."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from adlc.control.skill_registry.registry import SkillVersionRecord

SELECT_PROMPT = (
    "Pick the single skill that best fits the goal for this phase. "
    'Reply as JSON: {"skill": "<name>"}.'
)


async def select_skill(
    goal: str,
    phase: str,
    candidates: list[SkillVersionRecord],
    complete: Callable[[list[dict]], Awaitable[str]],
) -> SkillVersionRecord:
    if len(candidates) == 1:
        return candidates[0]
    menu = "\n".join(f"- {c.name}: {c.description}" for c in candidates)
    reply = await complete(
        [
            {"role": "system", "content": SELECT_PROMPT},
            {"role": "user", "content": f"Phase: {phase}\nGoal: {goal}\nSkills:\n{menu}"},
        ]
    )
    name = json.loads(reply).get("skill")
    for c in candidates:
        if c.name == name:
            return c
    raise ValueError(f"router chose unknown skill {name!r}")
