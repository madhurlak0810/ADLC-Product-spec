"""Seed a local stack with demo data: `make seed` (run by `make dev`, after `make migrate`).

Creates, each only if it is missing:
  - tenant `t_dev` (the tenant the API edge resolves every dev token to) and its owner `u_dev`;
  - a Base Kit version compiled from examples/base-kit.yaml (a new version only if the YAML
    changed since the last one);
  - the platform skill skills/adlc-spec, packaged into the MinIO `skills` bucket;
  - the hosted model endpoints from EndpointRegistry.default.

Running it again changes nothing. It connects as adlc_app, like every service, so row-level
security applies: tenant-owned rows are written inside `tenant_session`.

Dev only. Credentials are the local ones from .env.example.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.config import ConfigError, get_settings
from adlc.common.db import create_engine, create_session_factory, tenant_session
from adlc.common.tenancy import PlanTier, Role, TenantContext
from adlc.control.basekit.compiler import compile_basekit, load_basekit
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import EvalStatus, SkillRegistry
from adlc.model.gateway.registry import EndpointRegistry

ROOT = Path(__file__).resolve().parents[1]
BASE_KIT = ROOT / "examples" / "base-kit.yaml"
SKILL_DIR = ROOT / "skills" / "adlc-spec"
BUCKETS = ("skills", "artifacts")

DEMO = TenantContext(
    tenant_id="t_dev", user_id="u_dev", role=Role.OWNER, tier=PlanTier.GROWTH, region="us"
)
DEMO_SSO_SUBJECT = "dev|u_dev"
DEMO_KMS_KEY = "dev-local"  # no KMS locally


def log(what: str, status: str) -> None:
    print(f"  {status:<8} {what}")


# --- Object store ------------------------------------------------------------------------------


class S3Store:
    """Minimal S3 client for MinIO (path-style, SigV4), enough for the seed.

    Implements the registry's ObjectStore protocol. The first segment of a key is the bucket:
    `skills/platform/adlc-spec/1.3.0.tar.gz` goes to bucket `skills`.
    """

    def __init__(self, endpoint: str, access_key: str, secret_key: str, region: str = "us-east-1"):
        self.endpoint = endpoint.rstrip("/")
        self.host = urlsplit(self.endpoint).netloc
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.http = httpx.Client(timeout=30)

    def put(self, key: str, data: bytes) -> str:
        bucket, _, obj = key.partition("/")
        if not obj:
            raise ValueError(f"object key {key!r} has no bucket prefix")
        self._request("PUT", f"/{bucket}/{obj}", data).raise_for_status()
        return f"s3://{bucket}/{obj}"

    def ensure_bucket(self, bucket: str) -> bool:
        """Create the bucket if it is missing. Returns True if it was created."""
        if self._request("HEAD", f"/{bucket}").status_code == 200:
            return False
        self._request("PUT", f"/{bucket}").raise_for_status()
        return True

    def _request(self, method: str, path: str, body: bytes = b"") -> httpx.Response:
        now = datetime.now(UTC)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        day = now.strftime("%Y%m%d")
        payload_hash = hashlib.sha256(body).hexdigest()
        headers = {"host": self.host, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
        signed = ";".join(sorted(headers))
        canonical = "\n".join(
            [
                method,
                path,  # keys here are plain [a-z0-9./-]; nothing to percent-encode
                "",
                "".join(f"{k}:{headers[k]}\n" for k in sorted(headers)),
                signed,
                payload_hash,
            ]
        )
        scope = f"{day}/{self.region}/s3/aws4_request"
        to_sign = "\n".join(
            ["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()]
        )
        key = f"AWS4{self.secret_key}".encode()
        for part in (day, self.region, "s3", "aws4_request"):
            key = hmac.new(key, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
        headers["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{scope}, "
            f"SignedHeaders={signed}, Signature={signature}"
        )
        return self.http.request(method, self.endpoint + path, content=body, headers=headers)


class GoldenCasesPresent:
    """Dev stand-in for the eval runner: passes if the package ships golden cases.

    There is no model to run evals against locally, so this checks only that the evals the
    manifest points at exist. Real publishes go through the eval service.
    """

    def run(self, pkg: SkillPackage) -> EvalStatus:
        evals = pkg.manifest.evals
        cases = list((pkg.root / evals).glob("*.yaml")) if evals else []
        return EvalStatus.PASSED if cases else EvalStatus.FAILED


# --- Seed steps --------------------------------------------------------------------------------


async def seed_tenant(factory: async_sessionmaker[AsyncSession]) -> None:
    # `tenant` itself has no RLS; `app_user` does.
    async with factory() as s, s.begin():
        r = await s.execute(
            text(
                "INSERT INTO tenant (id, tier, region, kms_key_id)"
                " VALUES (:id, :tier, :region, :kms) ON CONFLICT (id) DO NOTHING RETURNING id"
            ),
            {
                "id": DEMO.tenant_id,
                "tier": str(DEMO.tier),
                "region": DEMO.region,
                "kms": DEMO_KMS_KEY,
            },
        )
        created = r.first() is not None
    log(f"tenant {DEMO.tenant_id}", "created" if created else "exists")

    async with tenant_session(DEMO, factory) as s:
        r = await s.execute(
            text(
                "INSERT INTO app_user (id, tenant_id, role, sso_subject)"
                " VALUES (:id, :tenant, :role, :sub) ON CONFLICT DO NOTHING RETURNING id"
            ),
            {
                "id": DEMO.user_id,
                "tenant": DEMO.tenant_id,
                "role": str(DEMO.role),
                "sub": DEMO_SSO_SUBJECT,
            },
        )
        created = r.first() is not None
    log(
        f"user {DEMO.user_id} ({DEMO.role}, sso {DEMO_SSO_SUBJECT})",
        "created" if created else "exists",
    )


async def seed_base_kit(factory: async_sessionmaker[AsyncSession]) -> None:
    yaml_text = BASE_KIT.read_text()
    compiled = compile_basekit(load_basekit(yaml_text))  # fails loudly if the example is invalid
    async with tenant_session(DEMO, factory) as s:
        latest = (
            await s.execute(
                text("SELECT version, yaml FROM base_kit ORDER BY version DESC LIMIT 1")
            )
        ).first()
        if latest is not None and latest.yaml == yaml_text:
            log(f"base kit v{latest.version} ({BASE_KIT.name})", "exists")
            return
        version = 1 if latest is None else latest.version + 1
        await s.execute(
            text(
                "INSERT INTO base_kit (id, tenant_id, version, yaml, profile_hash)"
                " VALUES (:id, :tenant, :version, :yaml, :hash)"
            ),
            {
                "id": f"bk_{DEMO.tenant_id}_v{version}",
                "tenant": DEMO.tenant_id,
                "version": version,
                "yaml": yaml_text,
                "hash": compiled.profile_hash,
            },
        )
    log(f"base kit v{version} (profile {compiled.profile_hash[:12]})", "created")


async def seed_skill(factory: async_sessionmaker[AsyncSession], store: S3Store) -> None:
    pkg = SkillPackage.load(SKILL_DIR)
    m = pkg.manifest
    owner = "platform"
    skill_id = f"skill_{owner}_{m.name}"
    async with factory() as s, s.begin():
        exists = (
            await s.execute(
                text(
                    "SELECT 1 FROM skill_version v JOIN skill k ON k.id = v.skill_id"
                    " WHERE k.owner = :owner AND k.name = :name AND v.semver = :semver"
                ),
                {"owner": owner, "name": m.name, "semver": m.version},
            )
        ).first()
        if exists:
            log(f"skill {m.ref}", "exists")
            return

        rec = SkillRegistry(store, GoldenCasesPresent()).publish(pkg, owner=owner)
        await s.execute(
            text(
                "INSERT INTO skill (id, owner, name, phase) VALUES (:id, :owner, :name, :phase)"
                " ON CONFLICT (owner, name) DO NOTHING"
            ),
            {"id": skill_id, "owner": owner, "name": m.name, "phase": str(m.phase)},
        )
        # skill_version has rules that forbid UPDATE, so no ON CONFLICT here: the check above
        # already established this version is new.
        await s.execute(
            text(
                "INSERT INTO skill_version (skill_id, semver, package_uri, signature, eval_status)"
                " SELECT id, :semver, :uri, :sig, :status FROM skill"
                " WHERE owner = :owner AND name = :name"
            ),
            {
                "semver": m.version,
                "uri": rec.package_uri,
                "sig": rec.signature,
                "status": str(rec.eval_status),
                "owner": owner,
                "name": m.name,
            },
        )
    log(f"skill {m.ref} -> {rec.package_uri}", "created")


async def seed_endpoints(factory: async_sessionmaker[AsyncSession], base_url: str) -> None:
    # Platform endpoints have tenant_id NULL, which the RLS policy shows to every tenant.
    async with factory() as s, s.begin():
        for e in EndpointRegistry.default(base_url).for_tenant(DEMO.tenant_id):
            if e.tenant_id is not None:
                continue
            r = await s.execute(
                text(
                    "INSERT INTO model_endpoint (id, tenant_id, provider, tier, price_in, price_out)"
                    " VALUES (:id, NULL, :provider, :tier, :price_in, :price_out)"
                    " ON CONFLICT (id) DO UPDATE SET provider = EXCLUDED.provider,"
                    "   tier = EXCLUDED.tier, price_in = EXCLUDED.price_in,"
                    "   price_out = EXCLUDED.price_out"
                    " WHERE (model_endpoint.provider, model_endpoint.tier, model_endpoint.price_in,"
                    "        model_endpoint.price_out)"
                    "   IS DISTINCT FROM (EXCLUDED.provider, EXCLUDED.tier, EXCLUDED.price_in,"
                    "        EXCLUDED.price_out)"
                    " RETURNING (xmax = 0) AS inserted"
                ),
                {
                    "id": e.id,
                    "provider": e.provider,
                    "tier": e.tier.label(),
                    "price_in": e.price_in,
                    "price_out": e.price_out,
                },
            )
            row = r.first()
            status = "exists" if row is None else ("created" if row.inserted else "updated")
            log(f"endpoint {e.id} ({e.tier.label()})", status)


async def main() -> int:
    settings = get_settings()
    try:
        settings.require(
            "database_url", "object_store_url", "object_store_access_key", "object_store_secret_key"
        )
    except ConfigError as e:
        print(e)
        return 2
    store = S3Store(
        settings.object_store_url,
        settings.object_store_access_key,
        settings.object_store_secret_key.get_secret_value(),
    )
    engine = create_engine(settings.database_url)
    factory = create_session_factory(engine)
    print("Seeding local stack:")
    try:
        for bucket in BUCKETS:  # compose creates them; this covers a store started some other way
            log(f"bucket {bucket}", "created" if store.ensure_bucket(bucket) else "exists")
        await seed_tenant(factory)
        await seed_base_kit(factory)
        await seed_skill(factory, store)
        await seed_endpoints(factory, settings.self_hosted_base_url)
    finally:
        await engine.dispose()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
