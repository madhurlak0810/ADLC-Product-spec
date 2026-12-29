"""Acceptance checks for a self-hosted tier (tracker 1-02). Talks to the engine directly.

    # Two requests sharing a 2,000-token prefix: the second is a cache hit, and faster.
    python scripts/inference_check.py prefix --base-url http://localhost:8000/v1 --model coder-medium

    # Load at pilot traffic, checked against the 0-04 SLO (p95 TTFT <= 3 s, >= 20 tok/s/stream).
    python scripts/inference_check.py load --base-url ... --model coder-medium --concurrency 16

`make inference-check-prefix` / `make inference-check-load` wrap these (see infra/k8s/README.md).
Exits non-zero when a check fails. TTFT and cached-token counts are measured the same way as the
P0-02 benchmark (evals/benchmark/adlc_bench/throughput.py), so the numbers are comparable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import statistics
import sys
from typing import Any

import httpx
from adlc_bench.throughput import _pct, _Req, _stream_one, parse_prometheus

HITS, QUERIES = "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"

# Stands in for the platform text + org profile that open every real prompt. Varied wording,
# so it tokenizes like prose (~1 token per 4 characters), not like one repeated token.
_RULES = [
    "Every change ships behind a reviewed pull request with a linked tracker item.",
    "Specs name the owner, the acceptance criteria and the rollback plan before code starts.",
    "Database migrations are additive; destructive steps wait one release behind a flag.",
    "Secrets come from Vault at call time and never appear in prompts, logs or traces.",
    "Tenant data stays in its residency region; cross-region calls are refused, not retried.",
    "Generated code passes the project's linters, type checks and tests before review.",
    "Reviewers flag the file, the line and the reason; style nits are grouped at the end.",
    "Budgets are counted with the serving model's tokenizer, never a character heuristic.",
]


def shared_prefix(chars: int) -> str:
    """About chars/4 tokens of platform-like text, opened with a random nonce so the first
    request of each pair cannot hit a cache left by an earlier run."""
    out = [f"Run {secrets.token_hex(8)}. Platform rules for this organisation:"]
    i = 0
    while sum(len(s) + 1 for s in out) < chars:
        out.append(f"{i + 1:04d}. {_RULES[i % len(_RULES)]}")
        i += 1
    return "\n".join(out)


def _client(base_url: str) -> httpx.AsyncClient:
    key = os.environ.get("SELF_HOSTED_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=600)


def _body(model: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # fixed output length (vLLM extension)
    }


async def _metrics(url: str | None) -> dict[str, float]:
    if not url:
        return {}
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get(url)
        r.raise_for_status()
        return parse_prometheus(r.text)


def _metrics_url(args: argparse.Namespace) -> str | None:
    if args.no_metrics:
        return None
    return args.metrics_url or args.base_url.rstrip("/").removesuffix("/v1") + "/metrics"


# --- prefix ------------------------------------------------------------------------------------


async def check_prefix(args: argparse.Namespace) -> bool:
    murl = _metrics_url(args)
    before = await _metrics(murl)
    cold: list[_Req] = []
    warm: list[_Req] = []
    async with _client(args.base_url) as http:
        for i in range(args.pairs):
            prefix = shared_prefix(args.prefix_chars)
            # Same prefix, different question: only the prefix can come from the cache.
            cold.append(await _stream_one(http, _body(args.model, prefix, f"Question A{i}?", 8)))
            warm.append(await _stream_one(http, _body(args.model, prefix, f"Question B{i}?", 8)))
    after = await _metrics(murl)

    prompt = min(r.tokens_in for r in cold)
    cold_ttft = statistics.median(r.ttft for r in cold)
    warm_ttft = statistics.median(r.ttft for r in warm)
    speedup = 1 - warm_ttft / cold_ttft if cold_ttft else 0.0
    warm_cached = min(r.tokens_cached for r in warm)
    print(f"pairs: {args.pairs}   prompt tokens: {prompt}")
    print(f"cached tokens, 1st request: {max(r.tokens_cached for r in cold)}   2nd: {warm_cached}")
    print(f"median TTFT, 1st: {cold_ttft * 1000:.0f} ms   2nd: {warm_ttft * 1000:.0f} ms")
    print(f"second request faster by {speedup:.0%}")

    checks = {
        f"prompt is at least {args.prefix_tokens} tokens": prompt >= args.prefix_tokens,
        # vLLM caches whole KV blocks (16 tokens), so allow a block or two short of the prefix.
        "second request reuses the prefix (usage.cached_tokens)": (
            warm_cached >= args.prefix_tokens - 32
        ),
        f"second request at least {args.min_speedup:.0%} faster": speedup >= args.min_speedup,
    }
    if murl:
        hits = after.get(HITS, 0.0) - before.get(HITS, 0.0)
        queries = after.get(QUERIES, 0.0) - before.get(QUERIES, 0.0)
        print(f"metrics: {HITS} +{hits:.0f} of {QUERIES} +{queries:.0f}")
        checks[f"prefix-cache hit in the engine metrics ({HITS})"] = hits >= args.pairs * (
            args.prefix_tokens - 32
        )
    return _report(checks)


# --- load --------------------------------------------------------------------------------------


async def check_load(args: argparse.Namespace) -> bool:
    # A few orgs, each with its own shared prefix, as in production: most of every prompt is a
    # prefix some earlier request already computed.
    prefixes = [shared_prefix(args.prefix_chars) for _ in range(args.orgs)]
    sem = asyncio.Semaphore(args.concurrency)
    done: list[_Req] = []
    errors: list[str] = []
    murl = _metrics_url(args)
    before = await _metrics(murl)

    async with _client(args.base_url) as http:

        async def one(i: int) -> None:
            body = _body(
                args.model,
                prefixes[i % len(prefixes)],
                f"Task {i}: {secrets.token_hex(64)}. Summarise the rules that apply.",
                args.output_tokens,
            )
            async with sem:
                try:
                    done.append(await _stream_one(http, body))
                except (httpx.HTTPError, json.JSONDecodeError) as e:
                    errors.append(type(e).__name__)

        loop = asyncio.get_running_loop()
        start = loop.time()
        await asyncio.gather(*(one(i) for i in range(args.requests)))
        wall = loop.time() - start
    after = await _metrics(murl)

    ttft = [r.ttft for r in done]
    decode = [r.tokens_out / (r.e2e - r.ttft) for r in done if r.e2e > r.ttft and r.tokens_out]
    t_in = sum(r.tokens_in for r in done)
    t_cached = sum(r.tokens_cached for r in done)
    print(f"requests: {len(done)} ok, {len(errors)} failed, at concurrency {args.concurrency}")
    print(f"wall: {wall:.1f} s   throughput: {len(done) / wall:.2f} req/s")
    print(f"TTFT p50: {_pct(ttft, 0.5):.2f} s   p95: {_pct(ttft, 0.95):.2f} s")
    if decode:
        print(
            f"decode tok/s per stream p50: {statistics.median(decode):.1f}   "
            f"p5: {_pct(decode, 0.05):.1f}"
        )
    print(f"prefix reuse (usage): {t_cached / t_in:.0%}" if t_in else "prefix reuse: n/a")
    if murl and after.get(QUERIES, 0) > before.get(QUERIES, 0):
        rate = (after[HITS] - before.get(HITS, 0.0)) / (after[QUERIES] - before.get(QUERIES, 0.0))
        print(f"prefix-cache hit rate (metrics): {rate:.0%}")

    return _report(
        {
            "no failed requests": not errors,
            f"p95 TTFT <= {args.ttft_p95}s": bool(ttft) and _pct(ttft, 0.95) <= args.ttft_p95,
            # Same statistic as the benchmark's SLO (decode_tps_p50).
            f"per-stream decode >= {args.min_decode_tps} tok/s (p50)": (
                bool(decode) and statistics.median(decode) >= args.min_decode_tps
            ),
        }
    )


def _report(checks: dict[str, bool]) -> bool:
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return all(checks.values())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--base-url", default=os.environ.get("SELF_HOSTED_BASE_URL", "http://localhost:8000/v1")
    )
    common.add_argument("--model", default="coder-medium", help="served model name")
    common.add_argument("--metrics-url", help="default: <base-url without /v1>/metrics")
    common.add_argument("--no-metrics", action="store_true", help="e.g. against a hosted API")
    common.add_argument("--prefix-chars", type=int, default=9000, help="~4 chars per token")

    pp = sub.add_parser("prefix", parents=[common], help="prefix-cache hit and speed-up")
    pp.add_argument("--prefix-tokens", type=int, default=2000)
    pp.add_argument("--pairs", type=int, default=5, help="medians over this many pairs")
    pp.add_argument("--min-speedup", type=float, default=0.15, help="TTFT reduction, 0-1")

    lp = sub.add_parser("load", parents=[common], help="latency at pilot traffic")
    # Pilot traffic and the SLO come from decision record 0001 (tracker 0-04).
    lp.add_argument("--concurrency", type=int, default=16, help="concurrent streams (pilot)")
    lp.add_argument("--requests", type=int, default=200)
    lp.add_argument("--orgs", type=int, default=4, help="distinct shared prefixes")
    lp.add_argument("--output-tokens", type=int, default=512)
    lp.add_argument("--ttft-p95", type=float, default=3.0)
    lp.add_argument("--min-decode-tps", type=float, default=20.0)

    args = p.parse_args(argv)
    ok = asyncio.run(check_prefix(args) if args.cmd == "prefix" else check_load(args))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
