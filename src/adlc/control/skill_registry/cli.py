"""`adlc-skill publish|eval|list`: the skill registry from the command line."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
import yaml
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool

from adlc.common.config import ConfigError, Settings, get_settings
from adlc.common.db import create_engine, create_session_factory
from adlc.common.object_store import S3Store
from adlc.control.skill_registry.evals import (
    DEFAULT_SAMPLES,
    MAX_DROP_POINTS,
    EvalReport,
    EvalSource,
    EvalStore,
    GoldenCasesPresent,
    LiveEvalRunner,
    dropped_too_far,
)
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import (
    PLATFORM,
    EvalRunner,
    EvalStatus,
    SkillRegistry,
    SkillRegistryError,
)

HEADER = ["CASE", "PASSED", "RATE", "TOKENS IN", "TOKENS OUT", "CREDITS", "LATENCY"]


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
    print("\n".join(_columns(rows)))


def _columns(rows: Sequence[Sequence[str]]) -> list[str]:
    """Rows as aligned text; the last column is not padded."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    return [
        "  ".join([*(c.ljust(w) for c, w in zip(row, widths, strict=False)), row[-1]])
        for row in rows
    ]


# --- eval --------------------------------------------------------------------------------------


def _headline(report: EvalReport) -> str:
    return (
        f"{report.ref} on {report.model}: {report.pass_rate:.1%} passed"
        f" (needs {report.threshold:.1%}): {report.status}"
    )


def _case_rows(report: EvalReport) -> list[list[str]]:
    """Tokens, credits and latency are means per sample."""
    return [
        [
            c.name,
            f"{c.passed}/{c.samples}",
            f"{c.pass_rate:.0%}",
            f"{c.tokens_in / c.samples:.0f}",
            f"{c.tokens_out / c.samples:.0f}",
            f"{c.credits / c.samples:.3f}",
            f"{c.latency_ms / 1000:.1f}s",
        ]
        for c in report.cases
    ]


def _print_report(report: EvalReport) -> None:
    print("\n".join(_columns([HEADER, *_case_rows(report)])))
    for c in report.cases:
        for failure in c.failures:
            print(f"  {c.name}: {failure}")
    print(_headline(report))


def _markdown(report: EvalReport) -> str:
    def row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [f"### {_headline(report)}", "", row(HEADER), row(["---"] * len(HEADER))]
    lines += [row(r) for r in _case_rows(report)]
    # Failures quote model output, so they go in a code block, where it cannot format anything.
    failures = [f"{c.name}: {' '.join(f.split())}" for c in report.cases for f in c.failures]
    if failures:
        lines += ["", *(f"    {f}" for f in failures)]
    return "\n".join(lines) + "\n"


async def _eval(
    args: argparse.Namespace, settings: Settings, sessions: async_sessionmaker[AsyncSession]
) -> int:
    """Exit code 1 if a skill is under its threshold or, with --nightly, if its pass rate fell
    too far since the last nightly run; and in both cases if its evals could not be run."""
    store = EvalStore(sessions, args.owner)
    runner = LiveEvalRunner.from_settings(
        settings,
        sessions,
        owner=args.owner,
        source=EvalSource.NIGHTLY if args.nightly else EvalSource.LOCAL,
        model=args.model,
        samples=args.samples,
    )
    failed = False
    for path in args.paths:
        try:
            pkg = SkillPackage.load(path)
            previous = await store.last_nightly_pass_rate(pkg.manifest.name)
            report = await runner.measure(pkg)
        except (SkillRegistryError, ValueError, OSError, yaml.YAMLError) as e:
            # One broken skill must not hide the results of the others.
            failed = True
            print(f"adlc-skill: {path}: {e}", file=sys.stderr)
            summary = f"### {path}: evals did not run\n\n    {' '.join(str(e).split())}\n"
        else:
            _print_report(report)
            summary = _markdown(report)
            if not args.nightly:
                failed |= report.status is not EvalStatus.PASSED
            elif previous is None:
                print("no earlier nightly run to compare with")
            else:
                change = f"last nightly run: {previous:.1%}, now {report.pass_rate:.1%}"
                if dropped_too_far(previous, report.pass_rate):
                    failed = True
                    change += f"; FAILED: dropped by more than {MAX_DROP_POINTS} points"
                print(change)
                summary += f"\n{change}\n"
        if args.markdown:
            with args.markdown.open("a") as f:
                f.write(summary + "\n")
    return 1 if failed else 0


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    settings.require("database_url")
    # No pool: publishing runs the evals in a thread with an event loop of its own, and a pooled
    # connection belongs to the loop that opened it.
    engine = create_engine(settings.database_url, poolclass=NullPool)
    sessions = create_session_factory(engine)
    try:
        if args.command == "eval":
            return await _eval(args, settings, sessions)
        store = S3Store.from_settings(settings)
        try:
            registry = SkillRegistry(
                store,
                _publish_evals(settings, sessions, args.owner),
                cache_dir=settings.skill_cache_dir,
                sessions=sessions,
            )
            if args.command == "publish":
                await _publish(registry, args.path, args.owner)
            else:
                await _list(registry, args.owner)
        finally:
            store.close()
        return 0
    finally:
        await engine.dispose()


def _publish_evals(
    settings: Settings, sessions: async_sessionmaker[AsyncSession], owner: str
) -> EvalRunner:
    if settings.is_dev:  # no model is needed to publish to the local stack
        return GoldenCasesPresent()
    return LiveEvalRunner.from_settings(
        settings, sessions, owner=owner, source=EvalSource.PUBLISH, on_report=_print_report
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="adlc-skill", description="Evaluate, publish and list skills."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    publish = sub.add_parser("publish", help="run a package's evals and publish it")
    publish.add_argument("path", help="package directory, e.g. skills/adlc-spec")
    evaluate = sub.add_parser("eval", help="run packages' golden cases on a live endpoint")
    evaluate.add_argument("paths", nargs="+", metavar="path", help="package directories")
    evaluate.add_argument(
        "--samples", type=int, default=DEFAULT_SAMPLES, help="runs per case (default: %(default)s)"
    )
    evaluate.add_argument("--model", help="endpoint id (default: what the router picks)")
    evaluate.add_argument(
        "--nightly",
        action="store_true",
        help="record as a nightly run, and fail on a drop since the last one, not on the threshold",
    )
    evaluate.add_argument("--markdown", type=Path, metavar="FILE", help="append a summary to FILE")
    listing = sub.add_parser("list", help="the latest version of each skill")
    for p in (publish, evaluate, listing):
        p.add_argument("--owner", default=PLATFORM, help="tenant id (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.command == "eval" and args.nightly and args.model:
        parser.error("--nightly compares runs on the router's choice of model; drop --model")
    try:
        return asyncio.run(_run(args, get_settings()))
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


if __name__ == "__main__":
    raise SystemExit(main())
