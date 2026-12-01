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
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from adlc.model.tiers import Tier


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
    name: str
    version: str
    phase: Phase
    description: str  # the only text the router sees during selection
    inputs: dict[str, InputSpec] = {}
    outputs: dict[str, OutputSpec] = {}
    model: ModelSpec = ModelSpec()
    context: ContextSpec = ContextSpec()
    gates: list[str] = []
    tools: list[str] = []  # tools this skill may call; engine refuses others (prompt injection)
    evals: str | None = None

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
