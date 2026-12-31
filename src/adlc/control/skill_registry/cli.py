"""`adlc-skill publish <dir>` and `adlc-skill list`: the skill registry from the command line."""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx
import yaml
from sqlalchemy.exc import SQLAlchemyError

from adlc.common.config import ConfigError, Settings, get_settings
from adlc.common.db import create_engine, create_session_factory
from adlc.common.object_store import S3Store
from adlc.control.skill_registry.evals import GoldenCasesPresent
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import PLATFORM, SkillRegistry, SkillRegistryError


async def _publish(registry: SkillRegistry, path: str, owner: str) -> None:
    rec = await registry.publish(SkillPackage.load(path), owner)
    print(f"published {rec.ref} for {rec.owner}")
    print(f"  package  {rec.package_uri}")
    print(f"  sha256   {rec.digest}")


async def _list(registry: SkillRegistry, owner: str) -> None:
    records = await registry.list_catalogue(owner)
    if not records:
        print("no skills published")
        return
    rows = [("SKILL", "PHASE", "OWNER", "DESCRIPTION")]
    rows += [(r.ref, str(r.phase), r.owner, r.description) for r in records]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for row in rows:
        print("  ".join([*(c.ljust(w) for c, w in zip(row, widths, strict=False)), row[3]]))


async def _run(args: argparse.Namespace, settings: Settings) -> None:
    settings.require("database_url")
    if args.command == "publish" and not settings.is_dev:
        raise ConfigError(
            f"ADLC_ENV={settings.env}: cannot publish, because there is no eval runner outside"
            " dev yet and a version must pass its evals first"
        )
    store = S3Store.from_settings(settings)
    engine = create_engine(settings.database_url)
    registry = SkillRegistry(
        store,
        GoldenCasesPresent() if settings.is_dev else None,
        cache_dir=settings.skill_cache_dir,
        sessions=create_session_factory(engine),
    )
    try:
        if args.command == "publish":
            await _publish(registry, args.path, args.owner)
        else:
            await _list(registry, args.owner)
    finally:
        await engine.dispose()
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adlc-skill", description="Publish and list skills.")
    sub = parser.add_subparsers(dest="command", required=True)
    publish = sub.add_parser("publish", help="run a package's evals and publish it")
    publish.add_argument("path", help="package directory, e.g. skills/adlc-spec")
    listing = sub.add_parser("list", help="the latest version of each skill")
    for p in (publish, listing):
        p.add_argument("--owner", default=PLATFORM, help="tenant id (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        asyncio.run(_run(args, get_settings()))
    except SQLAlchemyError as e:
        # `orig` is the driver's message, without the statement and its parameters.
        print(f"adlc-skill: database error: {getattr(e, 'orig', None) or e}", file=sys.stderr)
        return 1
    except httpx.HTTPError as e:
        print(f"adlc-skill: object store error: {e}", file=sys.stderr)
        return 1
    except (ConfigError, SkillRegistryError, ValueError, OSError, yaml.YAMLError) as e:
        print(f"adlc-skill: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
