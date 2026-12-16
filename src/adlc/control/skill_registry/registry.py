"""Skill registry: immutable versions with semver, signature and eval status.

Storage: Postgres (skill, skill_version) for metadata, S3-compatible store for package tarballs.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from adlc.control.skill_registry.manifest import SkillPackage


class EvalStatus(StrEnum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


@dataclass(frozen=True)
class SkillVersionRecord:
    name: str
    semver: str
    owner: str  # "platform" or a tenant id; platform skills are read-only to tenants
    package_uri: str
    digest: str
    signature: str
    eval_status: EvalStatus
    description: str


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...


class EvalRunner(Protocol):
    def run(self, pkg: SkillPackage) -> EvalStatus: ...


class ImmutableVersionError(RuntimeError):
    pass


class SkillRegistry:
    def __init__(
        self, store: ObjectStore, evals: EvalRunner, sign=lambda digest: f"sha256:{digest}"
    ):
        self.store = store
        self.evals = evals
        self.sign = sign  # TODO: KMS-backed signing
        self._versions: dict[tuple[str, str, str], SkillVersionRecord] = {}

    def publish(self, pkg: SkillPackage, owner: str = "platform") -> SkillVersionRecord:
        m = pkg.manifest
        key = (owner, m.name, m.version)
        if key in self._versions:
            raise ImmutableVersionError(f"{m.ref} already published for {owner}")
        status = self.evals.run(pkg)
        if status is not EvalStatus.PASSED:
            raise ValueError(f"{m.ref}: evals {status}; refusing to publish")
        blob = _tar(pkg)
        digest = hashlib.sha256(blob).hexdigest()
        uri = self.store.put(f"skills/{owner}/{m.name}/{m.version}.tar.gz", blob)
        rec = SkillVersionRecord(
            m.name, m.version, owner, uri, digest, self.sign(digest), status, m.description
        )
        self._versions[key] = rec
        return rec

    def catalogue(self, tenant_id: str) -> list[SkillVersionRecord]:
        """Latest version per skill visible to a tenant (platform + own forks; fork wins)."""
        latest: dict[str, SkillVersionRecord] = {}
        for (owner, name, _), rec in sorted(
            self._versions.items(), key=lambda kv: _semver(kv[0][2])
        ):
            visible = owner in ("platform", tenant_id)
            if visible and (
                name not in latest or owner == tenant_id or latest[name].owner == "platform"
            ):
                latest[name] = rec
        return list(latest.values())


def _semver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("-")[0].split("."))


def _tar(pkg: SkillPackage) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(pkg.root.rglob("*")):
            if p.is_file():
                info = tf.gettarinfo(str(p), arcname=str(p.relative_to(pkg.root)))
                info.mtime = 0  # reproducible digest
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with p.open("rb") as f:
                    tf.addfile(info, f)
    return buf.getvalue()
