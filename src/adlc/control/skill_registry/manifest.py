"""Skill package format (principle 2: skills are data, not code).

<skill>/
  SKILL.md       instructions the model reads once the skill is selected
  skill.yaml     manifest (this model)
  schemas/       JSON schemas for outputs
  templates/     scaffolds and document templates
  scripts/       deterministic helpers run in the sandbox
  references/    extra material loaded only on request
  evals/         golden cases that must pass before a version publishes
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from adlc.model.tiers import Tier

# Semantic Versioning 2.0.0 without build metadata: two versions that differ only in +build have
# the same precedence, so "latest" could not choose between them.
_ID = r"(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
_SEMVER = re.compile(
    rf"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-({_ID}(?:\.{_ID})*))?", re.ASCII
)


def semver_key(version: str) -> tuple:
    """Sort key with semver precedence. Raises ValueError for anything but X.Y.Z[-prerelease]."""
    m = _SEMVER.fullmatch(version)
    if not m:
        raise ValueError(f"version {version!r} is not MAJOR.MINOR.PATCH[-prerelease]")
    core = tuple(int(x) for x in m.group(1, 2, 3))
    if m.group(4) is None:
        return (core, 1, ())  # a release sorts after its pre-releases
    ids = ((0, int(i), "") if i.isdigit() else (1, 0, i) for i in m.group(4).split("."))
    return (core, 0, tuple(ids))


class Phase(StrEnum):
    REQUIREMENT = "requirement"
    SPEC = "spec"
    PLAN = "plan"
    BUILD = "build"
    REVIEW = "review"
    RELEASE = "release"
    LEARN = "learn"


class InputSpec(BaseModel):
    type: Literal["markdown", "json", "text", "artifact_ref"]
    required: bool = False


class OutputSpec(BaseModel):
    schema_: str = Field(alias="schema")


class ModelSpec(BaseModel):
    min_tier: str = "small"
    max_output_tokens: int = 1024

    @field_validator("min_tier")
    @classmethod
    def _tier(cls, v: str) -> str:
        Tier.parse(v)
        return v

    @property
    def tier(self) -> Tier:
        return Tier.parse(self.min_tier)


class RetrieveSpec(BaseModel):
    tags: list[str] = []
    top_k: int = 4
    max_tokens: int = 2000


class ContextSpec(BaseModel):
    retrieve: RetrieveSpec = RetrieveSpec()
    repo_map: bool = False
    budget_tokens: int = 12_000  # total input budget for the step (Phase 2: enforced+reported)


class SkillManifest(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    version: str
    phase: Phase
    description: str  # the only text the router sees during selection
    inputs: dict[str, InputSpec] = {}
    outputs: dict[str, OutputSpec] = {}
    model: ModelSpec = ModelSpec()
    context: ContextSpec = ContextSpec()
    gates: list[str] = []
    tools: list[str] = []  # tools this skill may call; engine refuses others (prompt injection)
    evals: str | None = None  # directory of golden cases (adlc.control.skill_registry.evals)
    # Publishing is refused when the evals pass less often than this.
    eval_pass_rate: float = Field(0.9, gt=0, le=1)

    @field_validator("version")
    @classmethod
    def _version(cls, v: str) -> str:
        semver_key(v)
        return v

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass
class SkillPackage:
    root: Path
    manifest: SkillManifest

    @classmethod
    def load(cls, root: str | Path) -> SkillPackage:
        root = Path(root)
        manifest = SkillManifest.model_validate(yaml.safe_load((root / "skill.yaml").read_text()))
        pkg = cls(root, manifest)
        pkg.validate_layout()
        return pkg

    def validate_layout(self) -> None:
        if not (self.root / "SKILL.md").is_file():
            raise ValueError(f"{self.manifest.ref}: missing SKILL.md")
        for name, out in self.manifest.outputs.items():
            p = self.root / out.schema_
            if not p.is_file():
                raise ValueError(f"{self.manifest.ref}: output {name} schema {p} not found")
            json.loads(p.read_text())

    # Progressive loading: metadata -> instructions -> references.
    def metadata(self) -> tuple[str, str]:
        return self.manifest.name, self.manifest.description

    def instructions(self) -> str:
        return (self.root / "SKILL.md").read_text()

    def reference(self, name: str) -> str:
        p = (self.root / "references" / name).resolve()
        if not p.is_relative_to((self.root / "references").resolve()):
            raise ValueError("reference path escapes package")
        return p.read_text()

    def output_schema(self, output: str) -> dict:
        return json.loads((self.root / self.manifest.outputs[output].schema_).read_text())
