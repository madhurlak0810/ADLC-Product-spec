"""Serving throughput and prefix-cache hit rate for one engine + model on one GPU.

The workload is the eval set's own prompts: each category shares one system prompt, the way
the product shares its platform text + org profile, so the prefix cache sees the real pattern.
Each concurrency level is measured separately; capacity is the best level that meets the SLO.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from adlc_bench.prompts import build_messages
from adlc_bench.tasks import Task

# Prometheus counters for prefix-cache hits / lookups. Names differ by engine and version; the
# config can override them. A gauge (SGLang's hit rate) is read directly.
DEFAULT_METRICS = {
    "vllm": {"hits": "vllm:prefix_cache_hits_total", "queries": "vllm:prefix_cache_queries_total"},
    "sglang": {"gauge": "sglang:cache_hit_rate"},
}


@dataclass
class ServingTarget:
    name: str  # e.g. "vllm/qwen3-coder-30b-a3b"
    engine: str  # vllm | sglang
    model: str  # matches a quality model's `name`
    served_model: str  # the `model` field sent to the endpoint
    base_url: str  # ends in /v1
    gpu: str  # e.g. "H100-80GB-SXM"; every target must use the same GPU type
    gpus: int = 1
    metrics_url: str | None = None  # Prometheus /metrics
    metrics: dict[str, str] = field(default_factory=dict)
    api_key_env: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ServingTarget:
        return cls(**d)


@dataclass
class LevelResult:
    concurrency: int
    requests: int
    errors: int
    wall_s: float
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    output_tps: float
    total_tps: float
    ttft_p50_s: float
    ttft_p95_s: float
    decode_tps_p50: float  # per stream
    prefix_hit_rate: float | None
    hit_rate_source: str  # usage | metrics | none
    meets_slo: bool = False


@dataclass
class TargetResult:
    target: str
    engine: str
    model: str
    gpu: str
    gpus: int
    levels: list[LevelResult]
    capacity_total_tps: float  # best level meeting the SLO, tokens in+out per second
    capacity_output_tps: float
    capacity_concurrency: int
    prefix_hit_rate: float | None  # at the capacity level
    error: str = ""


@dataclass
class _Req:
    ttft: float
    e2e: float
    tokens_in: int
    tokens_cached: int
    tokens_out: int


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum each metric over its label sets: {'vllm:prefix_cache_hits_total': 123.0, ...}."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


async def _stream_one(http: httpx.AsyncClient, body: dict[str, Any]) -> _Req:
    start = time.perf_counter()
    ttft = None
    usage: dict[str, Any] = {}
    async with http.stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft = time.perf_counter() - start
    e2e = time.perf_counter() - start
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return _Req(
        ttft if ttft is not None else e2e,
        e2e,
        int(usage.get("prompt_tokens", 0)),
        int(cached),
        int(usage.get("completion_tokens", 0)),
    )


async def _scrape(metrics_url: str | None) -> dict[str, float]:
    if not metrics_url:
        return {}
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(metrics_url)
            r.raise_for_status()
            return parse_prometheus(r.text)
    except httpx.HTTPError:
        return {}


def _metric_hit_rate(
    engine: str, overrides: dict[str, str], before: dict[str, float], after: dict[str, float]
) -> float | None:
    names = {**DEFAULT_METRICS.get(engine, {}), **overrides}
    if "gauge" in names and names["gauge"] in after:
        return after[names["gauge"]]
    h, q = names.get("hits"), names.get("queries")
    if h and q and h in after and q in after:
        dq = after[q] - before.get(q, 0.0)
        if dq > 0:
            return (after[h] - before.get(h, 0.0)) / dq
    return None


async def measure_level(
    target: ServingTarget,
    prompts: list[list[dict[str, Any]]],
    concurrency: int,
    n_requests: int,
    output_tokens: int,
) -> LevelResult:
    headers = {}
    if target.api_key_env and os.environ.get(target.api_key_env):
        headers["Authorization"] = f"Bearer {os.environ[target.api_key_env]}"
    sem = asyncio.Semaphore(concurrency)
    reqs: list[_Req] = []
    errors = 0
    before = await _scrape(target.metrics_url)
    async with httpx.AsyncClient(
        base_url=target.base_url.rstrip("/"), headers=headers, timeout=600
    ) as http:

        async def one(i: int) -> None:
            nonlocal errors
            body = {
                "model": target.served_model,
                "messages": prompts[i % len(prompts)],
                "max_tokens": output_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                # Fixed output length so engines are compared on the same work.
                "ignore_eos": True,
            }
            async with sem:
                try:
                    reqs.append(await _stream_one(http, body))
                except (httpx.HTTPError, json.JSONDecodeError):
                    errors += 1

        start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n_requests)))
        wall = time.perf_counter() - start
    after = await _scrape(target.metrics_url)

    t_in = sum(r.tokens_in for r in reqs)
    t_cached = sum(r.tokens_cached for r in reqs)
    t_out = sum(r.tokens_out for r in reqs)
    hit: float | None
    if t_cached and t_in:
        hit, src = t_cached / t_in, "usage"
    else:
        m = _metric_hit_rate(target.engine, target.metrics, before, after)
        hit, src = (m, "metrics") if m is not None else (None, "none")
    decode = [r.tokens_out / (r.e2e - r.ttft) for r in reqs if r.e2e > r.ttft and r.tokens_out]
    return LevelResult(
        concurrency=concurrency,
        requests=len(reqs),
        errors=errors,
        wall_s=round(wall, 3),
        tokens_in=t_in,
        tokens_cached=t_cached,
        tokens_out=t_out,
        output_tps=round(t_out / wall, 1) if wall else 0.0,
        total_tps=round((t_in + t_out) / wall, 1) if wall else 0.0,
        ttft_p50_s=round(_pct([r.ttft for r in reqs], 0.5), 3),
        ttft_p95_s=round(_pct([r.ttft for r in reqs], 0.95), 3),
        decode_tps_p50=round(statistics.median(decode), 1) if decode else 0.0,
        prefix_hit_rate=round(hit, 4) if hit is not None else None,
        hit_rate_source=src,
    )


def pick_capacity(levels: list[LevelResult], slo: dict[str, float]) -> LevelResult | None:
    """The level with the highest total throughput that meets the latency SLO."""
    for lv in levels:
        lv.meets_slo = (
            lv.requests > 0
            and lv.errors == 0
            and lv.ttft_p95_s <= slo["ttft_p95_s"]
            and lv.decode_tps_p50 >= slo["min_decode_tps"]
        )
    ok = [lv for lv in levels if lv.meets_slo]
    return max(ok, key=lambda lv: lv.total_tps) if ok else None


async def measure_target(
    target: ServingTarget, tasks: list[Task], cfg: dict[str, Any]
) -> TargetResult:
    prompts = [build_messages(t) for t in tasks]
    levels: list[LevelResult] = []
    error = ""
    try:
        # Warm-up: one request per category so every shared system prompt is cached once.
        seen: set[str] = set()
        warm = []
        for t, p in zip(tasks, prompts, strict=True):
            if t.category not in seen:
                seen.add(t.category)
                warm.append(p)
        await measure_level(target, warm, len(warm), len(warm), 16)
        for c in cfg["concurrency"]:
            n = max(c * cfg.get("requests_per_stream", 4), cfg.get("min_requests", 16))
            print(f"  [{target.name}] concurrency {c}: {n} requests")
            levels.append(await measure_level(target, prompts, c, n, cfg["output_tokens"]))
    except httpx.HTTPError as e:
        error = f"{type(e).__name__}: {e}"
    best = pick_capacity(levels, cfg["slo"])
    return TargetResult(
        target=target.name,
        engine=target.engine,
        model=target.model,
        gpu=target.gpu,
        gpus=target.gpus,
        levels=levels,
        capacity_total_tps=best.total_tps if best else 0.0,
        capacity_output_tps=best.output_tps if best else 0.0,
        capacity_concurrency=best.concurrency if best else 0,
        prefix_hit_rate=best.prefix_hit_rate if best else None,
        error=error or ("" if best else "no concurrency level met the SLO"),
    )


def to_json(results: list[TargetResult]) -> list[dict[str, Any]]:
    return [asdict(r) for r in results]
