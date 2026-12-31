"""Seed a local stack with demo data: `make seed` (run by `make dev`, after `make migrate`).

Creates, each only if it is missing:
  - tenant `t_dev` (the tenant the API edge resolves every dev token to) and its owner `u_dev`;
  - a Base Kit version compiled from examples/base-kit.yaml (a new version only if the YAML
    changed since the last one);
  - the platform skill skills/adlc-spec, packaged into the MinIO `skills` bucket.

The hosted model endpoints are not seeded here: migration 0003 creates them.

Running it again changes nothing. It connects as adlc_app, like every service, so row-level
security applies: tenant-owned rows are written inside `tenant_session`.

Dev only. Credentials are the local ones from .env.example.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.config import ConfigError, get_settings
from adlc.common.db import create_engine, create_session_factory, tenant_session
from adlc.common.object_store import S3Store
from adlc.common.tenancy import PlanTier, Role, TenantContext
from adlc.control.basekit.compiler import compile_basekit, load_basekit
from adlc.control.skill_registry.evals import GoldenCasesPresent
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import ImmutableVersionError, SkillRegistry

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


async def seed_skill(registry: SkillRegistry) -> None:
    pkg = SkillPackage.load(SKILL_DIR)
    try:
        rec = await registry.publish(pkg)
    except ImmutableVersionError:
        log(f"skill {pkg.manifest.ref}", "exists")
        return
    log(f"skill {rec.ref} -> {rec.package_uri}", "created")


async def main() -> int:
    settings = get_settings()
    try:
        settings.require("database_url")
        store = S3Store.from_settings(settings)
    except ConfigError as e:
        print(e)
        return 2
    engine = create_engine(settings.database_url)
    factory = create_session_factory(engine)
    registry = SkillRegistry(
        store, GoldenCasesPresent(), cache_dir=settings.skill_cache_dir, sessions=factory
    )
    print("Seeding local stack:")
    try:
        for bucket in BUCKETS:  # compose creates them; this covers a store started some other way
            log(f"bucket {bucket}", "created" if store.ensure_bucket(bucket) else "exists")
        await seed_tenant(factory)
        await seed_base_kit(factory)
        await seed_skill(registry)
    finally:
        await engine.dispose()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
