"""Loading the eval set. One YAML file per task under tasks/{spec,code,review}/."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from adlc_bench import BENCH_ROOT

CATEGORIES = ("spec", "code", "review")
TASKS_DIR = BENCH_ROOT / "tasks"


class TaskError(ValueError):
    pass


@dataclass
class SeededBug:
    id: str
    file: str
    line: int  # 1-based line in the post-change file, found from `anchor`
    keywords: list[str]


@dataclass
class Task:
    id: str
    category: str  # spec | code | review
    title: str
    source: str  # which piece of ADLC work the task comes from
    raw: dict[str, Any]
    kind: str = ""  # code: single-file | multi-file
    bugs: list[SeededBug] = field(default_factory=list)

    @property
    def reference(self) -> dict[str, Any]:
        return self.raw["reference"]

    # --- code tasks -------------------------------------------------------------------------
    @property
    def files(self) -> dict[str, str]:
        return dict(self.raw.get("files") or {})

    @property
    def tests(self) -> dict[str, str]:
        return dict(self.raw.get("tests") or {})

    # --- review tasks -----------------------------------------------------------------------
    @property
    def before(self) -> dict[str, str]:
        return dict(self.raw.get("before") or {})

    @property
    def after(self) -> dict[str, str]:
        return dict(self.raw.get("after") or {})

    def diff(self) -> str:
        out: list[str] = []
        for path in sorted(set(self.before) | set(self.after)):
            a = self.before.get(path, "").splitlines(keepends=True)
            b = self.after.get(path, "").splitlines(keepends=True)
            out.extend(
                difflib.unified_diff(
                    a, b, fromfile=f"a/{path}" if a else "/dev/null", tofile=f"b/{path}"
                )
            )
        return "".join(out)


def _require(d: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise TaskError(f"{where}: missing {', '.join(missing)}")


def _bug_line(text: str, anchor: str, where: str) -> int:
    hits = [i for i, line in enumerate(text.splitlines(), 1) if anchor in line]
    if len(hits) != 1:
        raise TaskError(f"{where}: anchor {anchor!r} matches {len(hits)} lines, need exactly 1")
    return hits[0]


def load_task(path: Path) -> Task:
    raw = yaml.safe_load(path.read_text())
    where = str(path.relative_to(BENCH_ROOT))
    _require(raw, ("id", "category", "title", "source", "reference"), where)
    if raw["category"] not in CATEGORIES:
        raise TaskError(f"{where}: unknown category {raw['category']!r}")
    if path.parent.name != raw["category"]:
        raise TaskError(f"{where}: category {raw['category']!r} but file is in {path.parent.name}/")
    if path.stem != raw["id"]:
        raise TaskError(f"{where}: id {raw['id']!r} must match the file name")
    task = Task(raw["id"], raw["category"], raw["title"], raw["source"], raw)

    if task.category == "spec":
        _require(raw, ("requirement", "repo_map", "expect"), where)
    elif task.category == "code":
        _require(raw, ("instruction", "files", "tests", "kind"), where)
        if raw["kind"] not in ("single-file", "multi-file"):
            raise TaskError(f"{where}: kind must be single-file or multi-file")
        task.kind = raw["kind"]
        if set(task.tests) & set(task.files):
            raise TaskError(f"{where}: hidden tests must not overlap the starting files")
        if task.kind == "multi-file" and len(raw["reference"]["files"]) < 2:
            raise TaskError(f"{where}: a multi-file task's reference must change 2+ files")
    else:
        _require(raw, ("context", "before", "after", "bugs", "max_findings"), where)
        for b in raw["bugs"]:
            _require(b, ("id", "file", "anchor", "keywords"), f"{where} bug")
            text = task.after.get(b["file"])
            if text is None:
                raise TaskError(f"{where}: bug {b['id']} names unknown file {b['file']}")
            line = _bug_line(text, b["anchor"], f"{where} bug {b['id']}")
            task.bugs.append(
                SeededBug(b["id"], b["file"], line, [k.lower() for k in b["keywords"]])
            )
    return task


def load_tasks(pattern: str | None = None, tasks_dir: Path = TASKS_DIR) -> list[Task]:
    """All tasks, sorted by id. `pattern` is a substring filter on the task id."""
    tasks = [load_task(p) for c in CATEGORIES for p in sorted((tasks_dir / c).glob("*.yaml"))]
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise TaskError(f"duplicate task ids: {sorted(dupes)}")
    if pattern:
        tasks = [t for t in tasks if pattern in t.id]
    return tasks
