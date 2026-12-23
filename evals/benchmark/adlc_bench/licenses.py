"""Licence check: every self-hosted candidate must be cleared for commercial hosting.

licenses.yaml is the record. An entry counts as cleared only when `commercial_hosting` is
`allowed` and a person has filled in `verified_by` and `verified_on` after reading the licence
at `source`. Anything else blocks the model from being chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from adlc_bench import BENCH_ROOT

LICENSES_FILE = BENCH_ROOT / "licenses.yaml"
STATUSES = ("allowed", "conditional", "forbidden", "unknown")


@dataclass
class LicenceStatus:
    hf_id: str
    license: str
    commercial_hosting: str
    conditions: str
    verified: bool
    cleared: bool  # may be chosen
    note: str


def load(path: Path = LICENSES_FILE) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text()) or {}
    entries = {e["hf_id"]: e for e in data.get("models", [])}
    for e in entries.values():
        if e.get("commercial_hosting") not in STATUSES:
            raise ValueError(f"{e['hf_id']}: commercial_hosting must be one of {STATUSES}")
    return entries


def check(hf_id: str | None, entries: dict[str, dict[str, Any]]) -> LicenceStatus:
    if not hf_id:
        return LicenceStatus("", "", "unknown", "", False, False, "no hf_id in config")
    e = entries.get(hf_id)
    if e is None:
        return LicenceStatus(hf_id, "", "unknown", "", False, False, "not in licenses.yaml")
    verified = bool(e.get("verified_by")) and bool(e.get("verified_on"))
    status = e["commercial_hosting"]
    # "conditional" (e.g. a user cap or use policy) is cleared only with a recorded sign-off.
    cleared = verified and (
        status == "allowed" or (status == "conditional" and bool(e.get("signed_off")))
    )
    if not verified:
        note = "licence not yet verified by a person"
    elif not cleared:
        note = f"commercial hosting is {status}"
    else:
        note = ""
    return LicenceStatus(
        hf_id, e.get("license", ""), status, e.get("conditions", ""), verified, cleared, note
    )
