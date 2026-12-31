"""Eval runners for publishing. The real one, which runs the golden cases, does not exist yet."""

from __future__ import annotations

from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import EvalStatus


class GoldenCasesPresent:
    """Dev stand-in for the eval runner: passes if the package ships golden cases.

    There is no model to run evals against locally, so this checks only that the evals the
    manifest points at exist. Never use it outside dev: it would record evals as passed that
    nobody ran.
    """

    def run(self, pkg: SkillPackage) -> EvalStatus:
        evals = pkg.manifest.evals
        cases = list((pkg.root / evals).glob("*.yaml")) if evals else []
        return EvalStatus.PASSED if cases else EvalStatus.FAILED
