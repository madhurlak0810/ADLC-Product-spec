"""Skill registry: immutable versions with semver, signature and eval status.

Metadata is in Postgres (skill, skill_version). Package tarballs are in an S3-compatible store
under their sha256 digest, so an object's key says what its bytes must be. `load` fetches a
tarball once, keeps it in a local cache, and checks the digest from Postgres on every load.

Neither table has row-level security, because everyone may read platform skills. The queries
here are what limits a tenant to platform skills and its own.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.db import get_session_factory
from adlc.common.ids import new_id
from adlc.control.skill_registry.manifest import Phase, SkillPackage, semver_key

PLATFORM = "platform"


class EvalStatus(StrEnum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


@dataclass(frozen=True)
class SkillVersionRecord:
    name: str
    semver: str
    owner: str  # "platform" or a tenant id; platform skills are read-only to tenants
    phase: Phase
    package_uri: str
    digest: str
    signature: str
    eval_status: EvalStatus
    description: str

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.semver}"


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> str:
        """Store `data` and return the URI that `get` takes."""
        ...

    def get(self, uri: str) -> bytes: ...


class EvalRunner(Protocol):
    def run(self, pkg: SkillPackage) -> EvalStatus: ...


class SkillRegistryError(RuntimeError):
    """Base of the errors below."""


class ImmutableVersionError(SkillRegistryError):
    """The version is already published."""


class EvalsNotPassedError(SkillRegistryError, ValueError):
    """The version's evals did not pass, so it cannot be published or pinned."""


class SkillNotFoundError(SkillRegistryError, LookupError):
    pass


class TamperedPackageError(SkillRegistryError):
    """The stored tarball is not the one that was published."""


class SkillRegistry:
    """`owner` is whose view of the registry to use: a tenant id, or "platform".

    A tenant sees platform skills and its own. Its own skill hides the platform's one of the same
    name (a fork), except that `get` still finds platform versions by their exact number.
    """

    def __init__(
        self,
        store: ObjectStore,
        evals: EvalRunner | None = None,  # only needed to publish
        *,
        cache_dir: str | Path,
        sessions: async_sessionmaker[AsyncSession] | None = None,  # default: the process-wide one
        sign: Callable[[str], str] = lambda digest: f"sha256:{digest}",
    ):
        self.store = store
        self.evals = evals
        self.cache_dir = Path(cache_dir)
        self.sign = sign  # TODO(4-08): KMS-backed signing
        self._sessions = sessions

    # --- publish -------------------------------------------------------------------------------

    async def publish(self, pkg: SkillPackage, owner: str = PLATFORM) -> SkillVersionRecord:
        """Run the evals and publish. A version can be published once and never changes."""
        if self.evals is None:
            raise SkillRegistryError("this registry has no eval runner, so it cannot publish")
        m = pkg.manifest
        # Before the evals, which are slow. The insert below is what guarantees it.
        for taken in await self._query(owner, name=m.name, semver=m.version):
            raise _already_published(taken, owner)

        status = await asyncio.to_thread(self.evals.run, pkg)
        if status is not EvalStatus.PASSED:
            raise EvalsNotPassedError(f"{m.ref}: evals {status}; refusing to publish")

        blob = _tar(pkg)
        digest = hashlib.sha256(blob).hexdigest()
        # Upload first: a row must never point at a missing object. If the insert then fails, the
        # orphan is harmless, and publishing the same content again reuses its key.
        uri = await asyncio.to_thread(self.store.put, f"skills/sha256/{digest}.tar.gz", blob)
        rec = SkillVersionRecord(
            name=m.name,
            semver=m.version,
            owner=owner,
            phase=m.phase,
            package_uri=uri,
            digest=digest,
            signature=self.sign(digest),
            eval_status=status,
            description=m.description,
        )
        await self._insert(rec)
        return rec

    async def _insert(self, rec: SkillVersionRecord) -> None:
        async with self._session() as s, s.begin():
            await s.execute(
                text(
                    "INSERT INTO skill (id, owner, name, phase) VALUES (:id, :owner, :name, :phase)"
                    " ON CONFLICT (owner, name) DO NOTHING"
                ),
                {"id": new_id("skill"), "owner": rec.owner, "name": rec.name, "phase": rec.phase},
            )
            skill = (
                await s.execute(
                    text("SELECT id, phase FROM skill WHERE owner = :owner AND name = :name"),
                    {"owner": rec.owner, "name": rec.name},
                )
            ).one()
            if skill.phase != rec.phase:
                raise SkillRegistryError(
                    f"{rec.ref}: {rec.name} is a {skill.phase} skill; a new version cannot move it"
                    f" to phase {rec.phase}"
                )
            inserted = await s.execute(
                text(
                    "INSERT INTO skill_version (skill_id, semver, package_uri, digest, signature,"
                    "                           eval_status, description)"
                    " VALUES (:skill_id, :semver, :uri, :digest, :signature, :status, :description)"
                    " ON CONFLICT (skill_id, semver) DO NOTHING RETURNING semver"
                ),
                {
                    "skill_id": skill.id,
                    "semver": rec.semver,
                    "uri": rec.package_uri,
                    "digest": rec.digest,
                    "signature": rec.signature,
                    "status": rec.eval_status,
                    "description": rec.description,
                },
            )
            if inserted.first() is None:  # someone else published it meanwhile
                raise _already_published(rec, rec.owner)

    # --- look up -------------------------------------------------------------------------------

    async def get(self, name: str, version: str, *, owner: str = PLATFORM) -> SkillVersionRecord:
        """One exact version, whatever its eval status."""
        rows = await self._query(owner, name=name, semver=version)
        if not rows:
            raise SkillNotFoundError(f"{name}@{version} is not published")
        return next((r for r in rows if r.owner == owner), rows[0])

    async def pin(self, name: str, version: str, *, owner: str = PLATFORM) -> SkillVersionRecord:
        """The exact version for a run to pin. Refuses one whose evals did not pass."""
        rec = await self.get(name, version, owner=owner)
        if rec.eval_status is not EvalStatus.PASSED:
            raise EvalsNotPassedError(f"{rec.ref}: evals {rec.eval_status}; a run cannot pin it")
        return rec

    async def latest(
        self, name: str, phase: Phase | str | None = None, *, owner: str = PLATFORM
    ) -> SkillVersionRecord:
        """The highest release that passed its evals. Pre-releases are only used by exact version."""
        for rec in _latest_per_skill(await self._query(owner, name=name), owner):
            if phase is None or rec.phase == phase:
                return rec
        where = f" for phase {phase}" if phase else ""
        raise SkillNotFoundError(f"no released version of {name}{where}")

    async def list_catalogue(self, owner: str = PLATFORM) -> list[SkillVersionRecord]:
        """The `latest` version of every skill `owner` can see, by name."""
        return _latest_per_skill(await self._query(owner), owner)

    async def _query(self, owner: str, **where: str) -> list[SkillVersionRecord]:
        columns = {"name": "k.name", "semver": "v.semver"}
        conditions = "".join(f" AND {columns[c]} = :{c}" for c in where)
        params: dict[str, Any] = {"owner": owner, "platform": PLATFORM, **where}
        async with self._session() as s:
            rows = await s.execute(
                text(
                    "SELECT k.name, v.semver, k.owner, k.phase, v.package_uri, v.digest,"
                    "       v.signature, v.eval_status, v.description"
                    " FROM skill_version v JOIN skill k ON k.id = v.skill_id"
                    f" WHERE k.owner IN (:owner, :platform){conditions}"
                ),
                params,
            )
            return [
                SkillVersionRecord(
                    name=r.name,
                    semver=r.semver,
                    owner=r.owner,
                    phase=Phase(r.phase),
                    package_uri=r.package_uri,
                    digest=r.digest,
                    signature=r.signature,
                    eval_status=EvalStatus(r.eval_status),
                    description=r.description,
                )
                for r in rows
            ]

    def _session(self) -> AsyncSession:
        return (self._sessions or get_session_factory())()

    # --- load ----------------------------------------------------------------------------------

    async def load(self, rec: SkillVersionRecord) -> SkillPackage:
        """The published package. Raises TamperedPackageError if its bytes have changed.

        Its files are in a private temporary directory that is deleted with the returned object.
        """
        return await asyncio.to_thread(self._load, rec)

    def _load(self, rec: SkillVersionRecord) -> SkillPackage:
        blob = self._tarball(rec)
        root = Path(tempfile.mkdtemp(prefix=f"adlc-skill-{rec.name}-"))
        try:
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
                tf.extractall(root, filter="data")
            pkg = SkillPackage.load(root)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        weakref.finalize(pkg, shutil.rmtree, root, ignore_errors=True)
        return pkg

    def _tarball(self, rec: SkillVersionRecord) -> bytes:
        cached = self.cache_dir / f"{rec.digest}.tar.gz"
        try:
            blob = cached.read_bytes()
        except FileNotFoundError:
            pass
        else:
            if _sha256(blob) == rec.digest:
                return blob
            # A damaged cache entry: fetch it again and replace it.

        blob = self.store.get(rec.package_uri)
        if (actual := _sha256(blob)) != rec.digest:
            raise TamperedPackageError(
                f"{rec.ref}: {rec.package_uri} has sha256 {actual}, published as {rec.digest};"
                " refusing to load it"
            )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Write then rename, so another process never reads half a file.
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            os.replace(tmp, cached)
        except BaseException:
            os.unlink(tmp)
            raise
        return blob


def _already_published(taken: SkillVersionRecord, owner: str) -> ImmutableVersionError:
    if taken.owner != owner:
        # Otherwise runs that pinned the platform's name@version would start to get the fork.
        return ImmutableVersionError(
            f"{taken.ref} is already published by {taken.owner};"
            " a fork needs a version number of its own"
        )
    return ImmutableVersionError(
        f"{taken.ref} is already published for {owner} and cannot change;"
        " raise `version` in skill.yaml to publish again"
    )


def _latest_per_skill(rows: list[SkillVersionRecord], owner: str) -> list[SkillVersionRecord]:
    usable = [r for r in rows if r.eval_status is EvalStatus.PASSED and "-" not in r.semver]
    # The owner's own versions sort last, so they win over the platform's.
    usable.sort(key=lambda r: (r.owner == owner, semver_key(r.semver)))
    latest = {r.name: r for r in usable}
    return [latest[name] for name in sorted(latest)]


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _tar(pkg: SkillPackage) -> bytes:
    """The package as a .tar.gz. The same files give the same bytes, so the same digest."""
    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tf,
    ):
        for p in sorted(pkg.root.rglob("*")):
            arcname = p.relative_to(pkg.root).as_posix()
            if p.is_symlink():
                raise ValueError(f"{pkg.manifest.ref}: {arcname} is a symlink; packages need files")
            if p.is_file():
                info = tf.gettarinfo(str(p), arcname=arcname)
                info.mtime = 0
                info.mode = 0o755 if info.mode & 0o100 else 0o644  # whatever the umask was
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with p.open("rb") as f:
                    tf.addfile(info, f)
    return buf.getvalue()
