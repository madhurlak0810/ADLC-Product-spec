"""ADLC run as a durable Temporal workflow (requires `pip install -e .[orchestrator]`).

Intake -> pin versions -> per phase: select skill, run step, checkpoint (wait for human
approval, possibly for days) -> release PR -> learn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from temporalio import activity, workflow

PHASES = ["requirement", "spec", "plan", "build", "review", "release", "learn"]
CHECKPOINT_PHASES = {"requirement", "spec", "plan", "build"}  # builder approves these artifacts


@dataclass
class RunInput:
    tenant_id: str
    project_id: str
    run_id: str
    goal: str


@dataclass
class PinnedVersions:
    base_kit_version: str
    skills: dict[str, str] = field(default_factory=dict)  # phase -> "name@semver"


@dataclass
class Approval:
    approved: bool
    comments: str = ""


@dataclass
class PhaseOutput:
    phase: str
    artifact_uri: str
    summary: str


# ---- activities (implemented by execution-plane workers) -------------------------------------

@activity.defn
async def pin_versions(inp: RunInput) -> PinnedVersions:
    raise NotImplementedError("read project.base_kit_version and registry catalogue")


@activity.defn
async def run_phase(inp: RunInput, pins: PinnedVersions, phase: str, feedback: str) -> PhaseOutput:
    raise NotImplementedError("SkillsEngine.run_step + persist Artifact + StepRun")


@activity.defn
async def open_pull_request(inp: RunInput, outputs: list[PhaseOutput]) -> str:
    raise NotImplementedError("release skill: PR with spec, test results and summary")


# ---- workflow ---------------------------------------------------------------------------------

@workflow.defn
class ADLCRunWorkflow:
    def __init__(self) -> None:
        self._approval: Approval | None = None
        self.current_phase: str = "intake"

    @workflow.signal
    def submit_approval(self, approval: Approval) -> None:
        self._approval = approval

    @workflow.query
    def phase(self) -> str:
        return self.current_phase

    @workflow.run
    async def run(self, inp: RunInput) -> str:
        opts = {"start_to_close_timeout": timedelta(minutes=30)}
        pins = await workflow.execute_activity(pin_versions, inp, **opts)
        outputs: list[PhaseOutput] = []
        pr_url = ""
        for phase in PHASES:
            self.current_phase = phase
            if phase == "release":
                pr_url = await workflow.execute_activity(open_pull_request, args=[inp, outputs], **opts)
                continue
            feedback = ""
            while True:
                out = await workflow.execute_activity(
                    run_phase, args=[inp, pins, phase, feedback], **opts
                )
                if phase not in CHECKPOINT_PHASES:
                    break
                self._approval = None
                await workflow.wait_condition(lambda: self._approval is not None,
                                              timeout=timedelta(days=14))
                if self._approval.approved:
                    break
                feedback = self._approval.comments
            outputs.append(out)
        self.current_phase = "done"
        return pr_url
