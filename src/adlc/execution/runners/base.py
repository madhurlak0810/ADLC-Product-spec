"""Tool runners: lint, type checks, tests and builds for gates.

Production: one ephemeral Firecracker microVM (or gVisor pod) per gate run, no network beyond
allowlisted package registries, destroyed after the step.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from adlc.control.basekit.compiler import Gate


@dataclass
class GateResult:
    gate: str
    passed: bool
    output: str


@dataclass
class Workspace:
    tenant_id: str
    path: Path  # checked-out repo with generated Base Kit configs written in


class GateRunner(Protocol):
    def run(self, ws: Workspace, gates: list[Gate]) -> list[GateResult]: ...


class LocalSubprocessRunner:
    """DEV ONLY. No isolation. Never enable in a multi-tenant environment."""

    def __init__(self, timeout_s: int = 600):
        self.timeout_s = timeout_s

    def run(self, ws: Workspace, gates: list[Gate]) -> list[GateResult]:
        results = []
        for g in gates:
            if g.command is None:
                continue
            p = subprocess.run(
                g.command,
                shell=True,
                cwd=ws.path,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            results.append(GateResult(g.name, p.returncode == 0, (p.stdout + p.stderr)[-4000:]))
        return results


class FirecrackerRunner:
    """TODO(Phase 1): submit a job to the runner pool; poll; collect results."""

    def __init__(self, api_url: str, egress_allowlist: list[str]):
        self.api_url = api_url
        self.egress_allowlist = egress_allowlist

    def run(self, ws: Workspace, gates: list[Gate]) -> list[GateResult]:
        raise NotImplementedError
