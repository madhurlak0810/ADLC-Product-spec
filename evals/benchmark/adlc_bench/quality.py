"""Quality run: every task against every model, with the product's repair loop."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from adlc_bench.client import (
    AnthropicClient,
    ChatClient,
    Completion,
    ModelCallError,
    ModelConfig,
    make_client,
)
from adlc_bench.grading import Grade, grade
from adlc_bench.prompts import build_messages, oracle_output, repair_message
from adlc_bench.tasks import Task

DEFAULT_MAX_TOKENS = {"spec": 2500, "code": 6000, "review": 1500}


@dataclass
class TaskResult:
    model: str
    tier: str
    task_id: str
    category: str
    kind: str
    sample: int
    passed: bool
    passed_first_try: bool
    attempts: int  # model calls, including repairs
    retries: int  # transport retries (429, 5xx, timeouts) summed over attempts
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    latency_s: float  # summed over attempts
    usage_estimated: bool
    detail: str
    error: str = ""
    # Token-count check (1-01): our count vs the engine's prompt_tokens, summed over the calls
    # that reported usage and that we could count.
    count_check_ours: int = 0
    count_check_reported: int = 0


class _BuiltinClient:
    def __init__(self, cfg: ModelConfig, task: Task):
        self.cfg, self.task = cfg, task

    async def complete(self, messages: list[dict[str, Any]], max_tokens: int) -> Completion:
        content = oracle_output(self.task) if self.cfg.model == "oracle" else ""
        return Completion(content, 0, 0, 0, 0.0, 0)


async def run_task(
    client: ChatClient | AnthropicClient | _BuiltinClient,
    cfg: ModelConfig,
    task: Task,
    sample: int,
    max_repairs: int,
) -> TaskResult:
    messages = build_messages(task)
    max_tokens = cfg.max_tokens.get(task.category, DEFAULT_MAX_TOKENS[task.category])
    totals = {
        "tokens_in": 0,
        "tokens_cached": 0,
        "tokens_out": 0,
        "retries": 0,
        "count_check_ours": 0,
        "count_check_reported": 0,
    }
    latency, estimated, attempts = 0.0, False, 0
    first: bool | None = None
    g = Grade(False, "not run")
    error = ""
    while True:
        attempts += 1
        try:
            c = await client.complete(messages, max_tokens)
        except ModelCallError as e:
            totals["retries"] += e.retries
            error = str(e)
            g = Grade(False, "model call failed")
            break
        totals["tokens_in"] += c.tokens_in
        totals["tokens_cached"] += c.tokens_cached
        totals["tokens_out"] += c.tokens_out
        totals["retries"] += c.retries
        latency += c.latency_s
        estimated = estimated or c.usage_estimated
        if c.tokens_in_counted is not None and not c.usage_estimated:
            totals["count_check_ours"] += c.tokens_in_counted
            totals["count_check_reported"] += c.tokens_in
        # Grading runs tests in a subprocess; keep it off the event loop.
        g = await asyncio.to_thread(grade, task, c.content)
        if first is None:
            first = g.passed
        if g.passed or not g.feedback or attempts > max_repairs:
            break
        messages = [
            *messages,
            {"role": "assistant", "content": c.content},
            repair_message(g.feedback),
        ]
    return TaskResult(
        model=cfg.name,
        tier=cfg.tier,
        task_id=task.id,
        category=task.category,
        kind=task.kind,
        sample=sample,
        passed=g.passed,
        passed_first_try=bool(first),
        attempts=attempts,
        latency_s=round(latency, 3),
        usage_estimated=estimated,
        detail=g.detail[:1000],
        error=error,
        **totals,
    )


async def run_model(
    cfg: ModelConfig,
    tasks: list[Task],
    *,
    samples: int,
    max_repairs: int,
    out_file: Path,
    progress: bool = True,
) -> list[TaskResult]:
    client = None if cfg.is_builtin else make_client(cfg)
    sem = asyncio.Semaphore(max(1, cfg.concurrency))
    done = 0
    results: list[TaskResult] = []

    async def one(task: Task, sample: int) -> None:
        nonlocal done
        async with sem:
            c = client or _BuiltinClient(cfg, task)
            r = await run_task(c, cfg, task, sample, max_repairs)
        results.append(r)
        with out_file.open("a") as f:
            f.write(json.dumps(asdict(r)) + "\n")
        done += 1
        if progress:
            mark = "pass" if r.passed else "FAIL"
            print(f"  [{cfg.name}] {done}/{len(tasks) * samples} {task.id} #{sample}: {mark}")

    try:
        await asyncio.gather(*(one(t, s) for s in range(samples) for t in tasks))
    finally:
        if client:
            await client.aclose()
    return sorted(results, key=lambda r: (r.task_id, r.sample))
