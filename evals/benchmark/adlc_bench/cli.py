"""`python -m adlc_bench {run,validate,report}`. `make benchmark` runs `run`."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from adlc_bench import BENCH_ROOT, report
from adlc_bench import embeddings as embmod
from adlc_bench import licenses as licmod
from adlc_bench import throughput as tpmod
from adlc_bench.client import ModelConfig
from adlc_bench.grading import grade
from adlc_bench.quality import run_model
from adlc_bench.tasks import Task, load_tasks

DEFAULT_CONFIG = BENCH_ROOT / "config.yaml"
RESULTS_DIR = BENCH_ROOT / "results"
STAGES = ("quality", "serving", "embeddings")


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())

    # ${VAR} in base_url values, so endpoints can differ per machine without editing the file.
    def expand(v: Any) -> Any:
        if isinstance(v, str):
            return os.path.expandvars(v)
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        return v

    return expand(cfg)


def _builtin_models() -> list[dict[str, Any]]:
    return [
        {"name": "oracle", "tier": "medium", "model": "oracle", "concurrency": 8},
        {"name": "null", "tier": "frontier", "model": "null", "concurrency": 8},
    ]


def _counts(tasks: list[Task]) -> dict[str, int]:
    return dict(Counter(t.category for t in tasks))


def summarise(
    run_id: str,
    cfg: dict[str, Any],
    tasks: list[Task],
    rows: list[dict[str, Any]],
    serving: list[dict[str, Any]],
    embeddings: list[dict[str, Any]],
) -> dict[str, Any]:
    models = {m["name"]: m for m in cfg["models"]}
    entries = licmod.load()
    lic: dict[str, dict[str, Any]] = {}
    for m in cfg["models"]:
        if m["tier"] != "frontier":
            lic[m["name"]] = asdict(licmod.check(m.get("hf_id"), entries))
    for e in cfg.get("embeddings", []):
        lic[e["name"]] = asdict(licmod.check(e.get("hf_id"), entries))
    quality = report.summarise_quality(rows)
    bar = report.quality_bar(quality, cfg["quality_bar"])
    costs = report.summarise_cost(quality, serving, models, cfg["cost"])
    decision = report.propose(
        quality,
        bar,
        costs,
        lic,
        embeddings,
        {
            "cost_bar": cfg["cost_bar"],
            "embedding_recall_tolerance": cfg["embedding_recall_tolerance"],
            "models_by_name": models,
        },
    )
    return {
        "run_id": run_id,
        "tasks": len(tasks),
        "task_counts": _counts(tasks),
        "config": {
            "samples": cfg["samples"],
            "max_repairs": cfg["max_repairs"],
            "quality_bar": cfg["quality_bar"],
            "cost_bar": cfg["cost_bar"],
            "cost": cfg["cost"],
        },
        "quality": quality,
        "quality_bar": bar,
        "cost": costs,
        "embeddings": embeddings,
        "licences": lic,
        "decision": decision,
    }


def _write_outputs(out: Path, summary: dict[str, Any]) -> Path:
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = out / "results.md"
    md.write_text(report.render(summary))
    shutil.copyfile(md, RESULTS_DIR / "latest.md")
    return md


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _latest(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Keep the last row for each key, so a re-measured target replaces the old one."""
    return list({r[key]: r for r in rows}.values())


def serving_targets(
    cfg: dict[str, Any], models: list[ModelConfig], engines: list[str]
) -> list[tpmod.ServingTarget]:
    s = cfg["serving"]
    return [
        tpmod.ServingTarget(
            name=f"{engine}/{m.name}",
            engine=engine,
            model=m.name,
            served_model=m.model,
            base_url=s["base_url"],
            metrics_url=s.get("metrics_url") or None,
            gpu=s["gpu"],
            gpus=m.gpus,
        )
        for m in models
        if m.tier != "frontier" and not m.is_builtin
        for engine in engines
    ]


def summarise_dir(out: Path) -> dict[str, Any]:
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    rows = _read_jsonl(out / "results.jsonl")
    # A task re-run in the same directory replaces its earlier row.
    seen: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in rows:
        seen[(r["model"], r["task_id"], r["sample"])] = r
    keep = list(seen.values())
    serving = _latest(_read_jsonl(out / "serving.jsonl"), "target")
    embs = _latest(_read_jsonl(out / "embeddings.jsonl"), "name")
    return summarise(out.name, cfg, load_tasks(), keep, serving, embs)


async def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    if args.samples:
        cfg["samples"] = args.samples
    stages = set(args.only.split(",")) if args.only else set(STAGES)
    unknown = stages - set(STAGES)
    if unknown:
        print(f"unknown stages {sorted(unknown)}; choose from {STAGES}", file=sys.stderr)
        return 2
    if args.dry_run:
        cfg["models"] = _builtin_models()
        stages = {"quality"}
    full_cfg = cfg
    tasks = load_tasks(args.tasks)
    models = [ModelConfig.from_dict(m) for m in cfg["models"]]
    if args.models:
        wanted = set(args.models.split(","))
        unknown_m = wanted - {m.name for m in models}
        if unknown_m:
            print(f"unknown models {sorted(unknown_m)}", file=sys.stderr)
            return 2
        models = [m for m in models if m.name in wanted]

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    # One run directory can be filled by several invocations (run_all.sh serves one model at
    # a time). The first one fixes the config; later ones must not change the rules.
    snap = out / "config.yaml"
    if snap.exists():
        prev = yaml.safe_load(snap.read_text())
        for key in ("quality_bar", "cost_bar", "samples", "max_repairs"):
            if prev.get(key) != cfg.get(key):
                print(f"config {key} differs from run {run_id}'s; refusing to mix", file=sys.stderr)
                return 2
    else:
        snap.write_text(yaml.safe_dump(full_cfg, sort_keys=False))
    print(f"run {run_id}: {len(tasks)} tasks {_counts(tasks)}, stages {sorted(stages)}")

    if "quality" in stages:
        for m in models:
            print(f"quality: {m.name} ({m.tier})")
            await run_model(
                m,
                tasks,
                samples=cfg["samples"],
                max_repairs=cfg["max_repairs"],
                out_file=out / "results.jsonl",
                progress=not args.quiet,
            )

    if "serving" in stages:
        engines = [args.engine] if args.engine else cfg["serving"]["engines"]
        for t in serving_targets(cfg, models, engines):
            print(f"serving: {t.name}")
            res = await tpmod.measure_target(t, tasks, cfg["throughput"])
            _append_jsonl(out / "serving.jsonl", asdict(res))

    if "embeddings" in stages:
        for e in cfg.get("embeddings", []):
            if args.embeddings and e["name"] not in args.embeddings.split(","):
                continue
            print(f"embeddings: {e['name']}")
            res_e = await embmod.evaluate(embmod.EmbeddingConfig.from_dict(e))
            _append_jsonl(out / "embeddings.jsonl", asdict(res_e))

    summary = summarise_dir(out)
    md = _write_outputs(out, summary)
    print(f"\nverdict: {summary['decision']['verdict']}")
    for r in summary["decision"]["reasons"]:
        print(f"  - {r}")
    print(f"results: {md}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(_write_outputs(Path(args.run_dir), summarise_dir(Path(args.run_dir))))
    return 0


async def cmd_validate(args: argparse.Namespace) -> int:
    """Every task is solvable (its reference passes) and not free (an empty reply fails)."""
    cfg = load_config(Path(args.config))
    tasks = load_tasks()
    counts = _counts(tasks)
    print(f"{len(tasks)} tasks: {counts}")
    problems = []
    want = cfg.get("expected_task_counts", {})
    for cat, n in want.items():
        if counts.get(cat, 0) != n:
            problems.append(f"expected {n} {cat} tasks, found {counts.get(cat, 0)}")
    tmp = RESULTS_DIR / "_validate"
    tmp.mkdir(parents=True, exist_ok=True)
    for m in _builtin_models():
        cfg_m = ModelConfig.from_dict(m)
        out_file = tmp / f"{m['name']}.jsonl"
        out_file.unlink(missing_ok=True)
        res = await run_model(
            cfg_m, tasks, samples=1, max_repairs=0, out_file=out_file, progress=False
        )
        expect_pass = m["name"] == "oracle"
        for r in res:
            if r.passed != expect_pass:
                problems.append(
                    f"{m['name']} {'failed' if expect_pass else 'passed'} {r.task_id}: {r.detail}"
                )
    # Doing nothing must not pass: unchanged code fails its tests, and an empty review fails
    # whenever bugs were seeded.
    for t in tasks:
        lazy = None
        if t.category == "code":
            lazy = json.dumps({"files": t.files})
        elif t.category == "review" and t.bugs:
            lazy = json.dumps({"findings": []})
        if lazy is not None and (await asyncio.to_thread(grade, t, lazy)).passed:
            problems.append(f"{t.id} passes without any change or finding")
    for p in problems:
        print(f"  - {p}")
    print("eval set OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_list(args: argparse.Namespace) -> int:
    """Tab-separated rows for run_all.sh: kind, name, hf model, gpus, max_model_len."""
    cfg = load_config(Path(args.config))
    for m in cfg["models"]:
        mc = ModelConfig.from_dict(m)
        kind = "frontier" if mc.tier == "frontier" else "self-hosted"
        print(f"{kind}\t{mc.name}\t{mc.model}\t{mc.gpus}\t{mc.max_model_len}")
    for e in cfg.get("embeddings", []):
        print(f"embedding\t{e['name']}\t{e['model']}\t1\t0")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="adlc_bench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the benchmark and write a results table")
    r.add_argument("--config", default=str(DEFAULT_CONFIG))
    r.add_argument("--only", help=f"comma-separated stages from {STAGES}")
    r.add_argument("--models", help="comma-separated model names from the config")
    r.add_argument("--tasks", help="only tasks whose id contains this text")
    r.add_argument("--samples", type=int, help="override samples per task")
    r.add_argument(
        "--dry-run", action="store_true", help="use the oracle/null models, no endpoints"
    )
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--run-id", help="add to an existing run directory instead of a new one")
    r.add_argument("--engine", help="serving stage: only this engine (the one now running)")
    r.add_argument("--embeddings", help="comma-separated embedding names from the config")
    v = sub.add_parser("validate", help="check the eval set with the oracle and null models")
    v.add_argument("--config", default=str(DEFAULT_CONFIG))
    rep = sub.add_parser("report", help="re-render results.md for an earlier run")
    rep.add_argument("run_dir")
    ls = sub.add_parser("list", help="list configured models (used by run_all.sh)")
    ls.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = p.parse_args(argv)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "run":
        return asyncio.run(cmd_run(args))
    if args.cmd == "validate":
        return asyncio.run(cmd_validate(args))
    return cmd_report(args)
