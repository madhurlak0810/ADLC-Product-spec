"""Deterministic graders. No model judges anything.

Each grader returns a Grade. `feedback` is what a repair attempt is told; it only ever contains
what the product's own gates would say (parse errors, schema_valid, criteria_testable, test
output). Eval-only checks, such as which seeded bugs were found, are never fed back.
"""

from __future__ import annotations

import json
import os
import re
import site
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from adlc.control.skill_registry.manifest import SkillPackage
from adlc.execution.skills_engine.engine import IN_ENGINE_GATES
from adlc_bench import REPO_ROOT
from adlc_bench.tasks import Task

TEST_TIMEOUT_S = 60
LINE_TOLERANCE = 2  # a review finding may point up to 2 lines away from the seeded bug
_SPEC_PKG: SkillPackage | None = None


@dataclass
class Grade:
    passed: bool
    detail: str  # why it failed, for the results file
    feedback: str = ""  # what a repair attempt is told; empty means "do not repair"


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in a reply, tolerating ``` fences and prose around it."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        # ValueError, not TypeError: callers treat every unusable reply the same way.
        raise ValueError("the reply's JSON is not an object")  # noqa: TRY004
    return obj


def grade(task: Task, reply: str) -> Grade:
    try:
        out = extract_json(reply)
    except ValueError as e:
        return Grade(False, f"unparseable: {e}", feedback=f"Reply was not valid JSON: {e}")
    if task.category == "spec":
        return grade_spec(task, out)
    if task.category == "code":
        return grade_code(task, out)
    return grade_review(task, out)


# --- spec ------------------------------------------------------------------------------------


def _spec_pkg() -> SkillPackage:
    global _SPEC_PKG
    if _SPEC_PKG is None:
        _SPEC_PKG = SkillPackage.load(REPO_ROOT / "skills" / "adlc-spec")
    return _SPEC_PKG


def grade_spec(task: Task, out: dict[str, Any]) -> Grade:
    pkg = _spec_pkg()
    gate_failures = []
    for name in ("schema_valid", "criteria_testable"):
        r = IN_ENGINE_GATES[name](out, pkg)
        if not r.passed:
            gate_failures.append(f"{name}: {r.output}")
    if gate_failures:
        msg = "; ".join(gate_failures)
        return Grade(False, msg, feedback=msg)

    spec = out["spec"]
    expect = task.raw["expect"]
    problems = []
    acs = spec["acceptance_criteria"]
    if len(acs) < expect.get("min_acceptance_criteria", 1):
        problems.append(f"{len(acs)} acceptance criteria, need {expect['min_acceptance_criteria']}")
    ac_ids = [a["id"] for a in acs]
    if len(set(ac_ids)) != len(ac_ids):
        problems.append("duplicate acceptance criterion ids")
    text = json.dumps(spec).lower()
    # Each entry is a term, or a list of accepted spellings ("30 days" / "30-day").
    missing = []
    for m in expect.get("must_mention", []):
        options = m if isinstance(m, list) else [m]
        if not any(str(o).lower() in text for o in options):
            missing.append(options[0])
    if missing:
        problems.append(f"does not mention {missing}")
    repo_map = set(task.raw["repo_map"])
    invented = [c for c in spec["components"] if c not in repo_map]
    if invented:
        problems.append(f"components not in the repo map: {invented}")
    absent = [c for c in expect.get("components", []) if c not in spec["components"]]
    if absent:
        problems.append(f"missing components {absent}")
    if expect.get("out_of_scope_required") and not spec.get("out_of_scope"):
        problems.append("no out_of_scope items")
    if expect.get("open_questions_required") and not spec.get("open_questions"):
        problems.append("no open_questions")
    return Grade(not problems, "; ".join(problems))


# --- code ------------------------------------------------------------------------------------


def _safe_path(root: Path, rel: str) -> Path:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"refusing to write outside the repo: {rel!r}")
    return root.joinpath(*p.parts)


def _sandbox_env(home: str) -> dict[str, str]:
    # Model-written code runs here. Give it nothing from our environment: no API keys, not
    # even our HOME. Our own site-packages are passed explicitly so pytest is importable.
    paths = [*site.getsitepackages(), site.getusersitepackages()]
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home,
        "PYTHONPATH": os.pathsep.join(p for p in paths if os.path.isdir(p)),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


def run_tests(files: dict[str, str], tests: dict[str, str]) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="adlc-bench-") as tmp:
        root = Path(tmp)
        for rel, body in {**files, **tests}.items():  # tests last: a reply cannot replace them
            dest = _safe_path(root, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body)
        cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--no-header"]
        cmd += sorted(tests)
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                env=_sandbox_env(tmp),
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"tests timed out after {TEST_TIMEOUT_S}s"
        output = (proc.stdout + proc.stderr)[-3000:]
        if proc.returncode == 5:
            return False, "no tests ran\n" + output
        return proc.returncode == 0, output


def grade_code(task: Task, out: dict[str, Any]) -> Grade:
    changed = out.get("files")
    if not isinstance(changed, dict) or not changed:
        msg = 'expected {"files": {path: content}} with at least one file'
        return Grade(False, msg, feedback=msg)
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in changed.items()):
        msg = "every file path and file content must be a string"
        return Grade(False, msg, feedback=msg)
    touched_tests = sorted(set(changed) & set(task.tests))
    try:
        ok, output = run_tests({**task.files, **changed}, task.tests)
    except ValueError as e:
        return Grade(False, str(e), feedback=str(e))
    if ok:
        note = f" (ignored edits to tests: {touched_tests})" if touched_tests else ""
        return Grade(True, "tests passed" + note)
    return Grade(False, "tests failed: " + output[-600:], feedback="pytest output:\n" + output)


# --- review ----------------------------------------------------------------------------------


def grade_review(task: Task, out: dict[str, Any]) -> Grade:
    findings = out.get("findings")
    if not isinstance(findings, list):
        msg = 'expected {"findings": [...]}'
        return Grade(False, msg, feedback=msg)
    parsed = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        try:
            line = int(f.get("line", -1))
        except (TypeError, ValueError):
            line = -1
        parsed.append(
            (
                str(f.get("file", "")).removeprefix("b/").removeprefix("./"),
                line,
                str(f.get("severity", "bug")).lower(),
                str(f.get("summary", "")).lower(),
            )
        )
    bugs_reported = [p for p in parsed if p[2] != "nit"]
    missed = []
    for bug in task.bugs:
        hit = any(
            file == bug.file
            and abs(line - bug.line) <= LINE_TOLERANCE
            and any(k in summary for k in bug.keywords)
            for file, line, _, summary in bugs_reported
        )
        if not hit:
            missed.append(bug.id)
    problems = []
    if missed:
        problems.append(f"missed seeded bugs {missed}")
    limit = task.raw["max_findings"]
    if len(bugs_reported) > limit:
        problems.append(f"{len(bugs_reported)} bug findings, limit {limit} (false positives)")
    return Grade(not problems, "; ".join(problems))
