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
ACTIVITY_TIMEOUT = timedelta(minutes=30)


@dataclass
class RunInput:
    tenant_id: str
    project_id: str
    run_id: str
    goal: str
    # From the edge's budget check. Activities send it to the gateway as X-ADLC-Budget-Left.
    budget_credits_left: float | None = None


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
        pins = await workflow.execute_activity(
            pin_versions, inp, start_to_close_timeout=ACTIVITY_TIMEOUT
        )
        outputs: list[PhaseOutput] = []
        pr_url = ""
        for phase in PHASES:
            self.current_phase = phase
            if phase == "release":
                pr_url = await workflow.execute_activity(
                    open_pull_request, args=[inp, outputs], start_to_close_timeout=ACTIVITY_TIMEOUT
                )
                continue
            feedback = ""
            while True:
                out = await workflow.execute_activity(
                    run_phase,
                    args=[inp, pins, phase, feedback],
                    start_to_close_timeout=ACTIVITY_TIMEOUT,
                )
                if phase not in CHECKPOINT_PHASES:
                    break
                self._approval = None
                await workflow.wait_condition(
                    lambda: self._approval is not None, timeout=timedelta(days=14)
                )
                approval = self._approval
                assert approval is not None  # wait_condition guarantees this
                if approval.approved:
                    break
                feedback = approval.comments
            outputs.append(out)
        self.current_phase = "done"
        return pr_url
