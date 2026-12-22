"""Prompts for each task category.

The system prompt is the same for every task in a category and comes first, so serving engines
can reuse it from the prefix cache, as the product does with its platform text + org profile.
"""

from __future__ import annotations

import json
from typing import Any

from adlc_bench import REPO_ROOT
from adlc_bench.tasks import Task

_SPEC_SKILL = REPO_ROOT / "skills" / "adlc-spec"

CODE_SYSTEM = """You are a senior Python engineer working inside the ADLC platform.
You get a task and the full contents of a small repository. Make the change the task asks for.

Rules:
- Python 3.12, standard library only.
- Hidden tests will be run with pytest from the repository root; keep every public name the task
  mentions exactly as written.
- Do not add or edit test files.

Reply with a single JSON object and nothing else:
{"files": {"<path>": "<full new content of the file>", ...}}
Include every file you create or change, with its complete content. Leave out unchanged files."""

REVIEW_SYSTEM = """You are reviewing a pull request to the ADLC platform.
You get the purpose of the change, the diff, and the full post-change files with line numbers.

Report only real defects: wrong behaviour, security or tenant-isolation holes, data loss, crashes.
Do not report style, naming or missing docs. If the change is correct, report no findings.

Reply with a single JSON object and nothing else:
{"findings": [{"file": "<path>", "line": <line number in the post-change file>,
  "severity": "bug" | "nit", "summary": "<one sentence: what is wrong and why>"}]}"""


def spec_system() -> str:
    skill = (_SPEC_SKILL / "SKILL.md").read_text()
    schema = (_SPEC_SKILL / "schemas" / "spec.json").read_text()
    return f"{skill}\nOutput schema for `spec`:\n{schema}"


def _numbered(text: str) -> str:
    return "\n".join(f"{i:4d}| {line}" for i, line in enumerate(text.splitlines(), 1))


def _repo_dump(files: dict[str, str]) -> str:
    return "\n\n".join(f"=== {path} ===\n{body}" for path, body in sorted(files.items()))


def build_messages(task: Task) -> list[dict[str, Any]]:
    if task.category == "spec":
        user = (
            "Requirement:\n"
            f"{task.raw['requirement'].strip()}\n\n"
            "Repo map (component names you may use):\n"
            + "\n".join(f"- {c}" for c in task.raw["repo_map"])
        )
        return [{"role": "system", "content": spec_system()}, {"role": "user", "content": user}]
    if task.category == "code":
        user = (
            f"Task:\n{task.raw['instruction'].strip()}\n\nRepository:\n\n{_repo_dump(task.files)}"
        )
        return [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": user}]
    files = "\n\n".join(
        f"=== {path} ===\n{_numbered(body)}" for path, body in sorted(task.after.items())
    )
    user = (
        f"Purpose of the change:\n{task.raw['context'].strip()}\n\n"
        f"Diff:\n{task.diff()}\n\nPost-change files:\n\n{files}"
    )
    return [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": user}]


def repair_message(feedback: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": "Your answer failed these checks:\n"
        f"{feedback}\n\nFix it and reply again with the complete JSON object only.",
    }


def oracle_output(task: Task) -> str:
    """The task's reference answer, as a model would send it."""
    return json.dumps(task.reference)
