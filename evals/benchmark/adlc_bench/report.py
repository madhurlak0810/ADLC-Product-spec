"""Turn raw results into summary.json and results.md, including the proposed decision.

The decision rules are fixed in config.yaml (`quality_bar`, `cost_bar`) before a run, so the
numbers choose the models and nobody picks the rule after seeing them.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

from adlc_bench import cost as costmod
from adlc_bench.tasks import CATEGORIES

TIERS = ("small", "medium", "large")


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def _rate(rows: list[dict[str, Any]], key: str = "passed") -> float:
    return round(sum(1 for r in rows if r[key]) / len(rows), 4) if rows else 0.0


def _rate_or_none(rows: list[dict[str, Any]]) -> float | None:
    return _rate(rows) if rows else None


def _p(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(q * (len(xs) - 1)))], 2)


def summarise_quality(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    out = {}
    for model, rs in by_model.items():
        n, passed = len(rs), sum(1 for r in rs if r["passed"])
        out[model] = {
            "tier": rs[0]["tier"],
            "runs": n,
            "pass_rate": _rate(rs),
            "pass_rate_ci95": wilson(passed, n),
            "pass_rate_first_try": _rate(rs, "passed_first_try"),
            "by_category": {
                c: _rate_or_none([r for r in rs if r["category"] == c]) for c in CATEGORIES
            },
            "code_single_file": _rate_or_none([r for r in rs if r["kind"] == "single-file"]),
            "code_multi_file": _rate_or_none([r for r in rs if r["kind"] == "multi-file"]),
            "mean_tokens_in": round(statistics.mean(r["tokens_in"] for r in rs)),
            "mean_tokens_out": round(statistics.mean(r["tokens_out"] for r in rs)),
            "cached_fraction": round(
                sum(r["tokens_cached"] for r in rs) / max(1, sum(r["tokens_in"] for r in rs)), 4
            ),
            "mean_attempts": round(statistics.mean(r["attempts"] for r in rs), 2),
            "retries": sum(r["retries"] for r in rs),
            "errors": sum(1 for r in rs if r["error"]),
            "usage_estimated": any(r["usage_estimated"] for r in rs),
            "token_count_check": _token_count_check(rs),
            "latency_p50_s": _p([r["latency_s"] for r in rs], 0.5),
            "latency_p95_s": _p([r["latency_s"] for r in rs], 0.95),
        }
    return out


def _token_count_check(rs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """How far adlc.common.tokens' prompt counts are from the engine's (tracker 1-01: within
    1%). None when no run had both numbers (e.g. the frontier reference, builtin models)."""
    pairs = [
        (r["count_check_ours"], r["count_check_reported"])
        for r in rs
        if r.get("count_check_reported")
    ]
    if not pairs:
        return None
    ours, reported = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    worst = max(abs(o - t) / t for o, t in pairs)
    return {
        "runs": len(pairs),
        "error": round(abs(ours - reported) / reported, 5),
        "worst_run_error": round(worst, 5),
        "within_1pct": worst <= 0.01,
    }


def quality_bar(
    quality: dict[str, dict[str, Any]], bar: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Each Medium candidate against the frontier reference."""
    frontier = [m for m, q in quality.items() if q["tier"] == "frontier"]
    if not frontier:
        return {}
    ref_name = frontier[0]
    ref = quality[ref_name]
    out = {}
    for name, q in quality.items():
        if q["tier"] != "medium":
            continue
        gap = round(ref["pass_rate"] - q["pass_rate"], 4)
        # A category neither model ran (a partial run) has no gap; it cannot clear the bar.
        cat_gaps: dict[str, float | None] = {}
        for c in CATEGORIES:
            a, b = ref["by_category"][c], q["by_category"][c]
            cat_gaps[c] = None if a is None or b is None else round(a - b, 4)
        ok = (
            gap <= bar["max_gap_overall"]
            and all(g is not None for g in cat_gaps.values())
            and all(g <= bar["max_gap_per_category"] for g in cat_gaps.values() if g is not None)
        )
        out[name] = {"reference": ref_name, "gap": gap, "category_gaps": cat_gaps, "meets_bar": ok}
    return out


def summarise_cost(
    quality: dict[str, dict[str, Any]],
    serving: list[dict[str, Any]],
    models: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Cost per 1M tokens for each serving target at each utilisation, and per model."""
    gpu_prices = cfg["gpu_hour_usd"]
    utils = cfg["utilisation"]
    targets = []
    for t in serving:
        price = gpu_prices.get(t["gpu"])
        row = {
            "target": t["target"],
            "model": t["model"],
            "engine": t["engine"],
            "gpu": t["gpu"],
            "gpus": t["gpus"],
            "capacity_total_tps": t["capacity_total_tps"],
            "capacity_output_tps": t["capacity_output_tps"],
            "prefix_hit_rate": t["prefix_hit_rate"],
            "error": t["error"] or ("" if price else f"no gpu_hour_usd for {t['gpu']}"),
            "at": {},
        }
        if price and t["capacity_total_tps"] > 0:
            for u in utils:
                c = costmod.self_hosted_cost(
                    t["target"],
                    price,
                    t["gpus"],
                    t["capacity_total_tps"],
                    t["capacity_output_tps"],
                    u,
                )
                row["at"][str(u)] = {
                    "usd_per_1m_total": c.usd_per_1m_total,
                    "usd_per_1m_output": c.usd_per_1m_output,
                }
        targets.append(row)

    ref_u = str(cfg["reference_utilisation"])
    per_model: dict[str, dict[str, Any]] = {}
    for name, q in quality.items():
        m = models.get(name, {})
        if q["tier"] == "frontier":
            if m.get("price_in") is None or m.get("price_out") is None:
                continue
            tin = q["mean_tokens_in"]
            usd = costmod.blended_list_price(
                m["price_in"],
                m["price_out"],
                tin,
                q["mean_tokens_out"],
                round(tin * q["cached_fraction"]),
                m.get("price_cached_in"),
            )
            per_model[name] = {"usd_per_1m_total": usd, "source": "list price", "engine": None}
            continue
        mine = [t for t in targets if t["model"] == name and ref_u in t["at"]]
        if not mine:
            continue
        best = min(mine, key=lambda t: t["at"][ref_u]["usd_per_1m_total"])
        per_model[name] = {
            "usd_per_1m_total": best["at"][ref_u]["usd_per_1m_total"],
            "source": f"{best['target']} at {float(ref_u):.0%} utilisation",
            "engine": best["engine"],
        }
    for name, pm in per_model.items():
        q = quality[name]
        pm["usd_per_task"] = costmod.cost_per_task(
            pm["usd_per_1m_total"], q["mean_tokens_in"], q["mean_tokens_out"]
        )
    return {"targets": targets, "per_model": per_model}


def propose(
    quality: dict[str, dict[str, Any]],
    bar_check: dict[str, dict[str, Any]],
    costs: dict[str, Any],
    licences: dict[str, dict[str, Any]],
    embeddings: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    per_model = costs["per_model"]
    notes: list[str] = []

    def cleared(name: str) -> bool:
        return bool(licences.get(name, {}).get("cleared"))

    def cost_of(name: str) -> float:
        return per_model.get(name, {}).get("usd_per_1m_total", float("inf"))

    picks: dict[str, str | None] = {}
    for tier in TIERS:
        cands = [n for n, q in quality.items() if q["tier"] == tier]
        blocked = [n for n in cands if not cleared(n)]
        if blocked:
            notes.append(f"{tier}: not licence-cleared, excluded: {', '.join(blocked)}")
        cands = [n for n in cands if cleared(n)]
        if tier == "medium":
            cands = [n for n in cands if bar_check.get(n, {}).get("meets_bar")]
            # Among models that clear the bar, the cheapest wins; quality breaks ties.
            cands.sort(key=lambda n: (cost_of(n), -quality[n]["pass_rate"]))
        else:
            cands.sort(key=lambda n: (-quality[n]["pass_rate"], cost_of(n)))
        picks[tier] = cands[0] if cands else None

    medium = picks["medium"]
    engine = per_model.get(medium, {}).get("engine") if medium else None
    engine_row = None
    if medium:
        rows = [t for t in costs["targets"] if t["model"] == medium and t["capacity_total_tps"] > 0]
        if rows:
            engine_row = max(rows, key=lambda t: t["capacity_total_tps"])
            engine = engine_row["engine"]

    emb = None
    ok_emb = [
        e for e in embeddings if not e.get("error") and licences.get(e["name"], {}).get("cleared")
    ]
    if ok_emb:
        top = max(e["recall_at_5"] for e in ok_emb)
        near = [e for e in ok_emb if e["recall_at_5"] >= top - cfg["embedding_recall_tolerance"]]
        emb = min(near, key=lambda e: (e["dimension"], -e["recall_at_5"]))

    # GO / NO-GO
    reasons = []
    if not medium:
        reasons.append("no licence-cleared Medium model meets the quality bar")
    frontier = [n for n, q in quality.items() if q["tier"] == "frontier"]
    cost_ratio = None
    if medium and frontier and frontier[0] in per_model and medium in per_model:
        cost_ratio = round(cost_of(medium) / per_model[frontier[0]]["usd_per_1m_total"], 4)
        if cost_ratio > cfg["cost_bar"]["max_cost_vs_frontier"]:
            reasons.append(
                f"Medium costs {cost_ratio:.0%} of the frontier reference, bar is "
                f"{cfg['cost_bar']['max_cost_vs_frontier']:.0%}"
            )
    elif medium:
        reasons.append("cost not measured for the Medium model or the frontier reference")
    ceiling = cfg["cost_bar"].get("max_usd_per_1m_total")
    if medium and ceiling is not None and cost_of(medium) > ceiling:
        reasons.append(f"Medium costs ${cost_of(medium):.2f}/1M, ceiling ${ceiling:.2f}/1M")
    if medium and not engine:
        reasons.append("no serving measurement for the Medium model")
    if not emb:
        reasons.append("no licence-cleared embedding model measured")
    return {
        "small": picks["small"],
        "medium": medium,
        "large": picks["large"],
        "engine": engine,
        "engine_measurement": engine_row,
        "tokenizer": cfg["models_by_name"].get(medium, {}).get("hf_id") if medium else None,
        "embedding": emb,
        "medium_cost_vs_frontier": cost_ratio,
        "verdict": "GO" if not reasons else "NO-GO",
        "reasons": reasons,
        "notes": notes,
    }


# --- markdown --------------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _gap(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} pts"


def _usd(x: float | None) -> str:
    return "n/a" if x is None or x == float("inf") else f"${x:,.3f}"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def render(summary: dict[str, Any]) -> str:
    q = summary["quality"]
    bar = summary["quality_bar"]
    cfg_bar = summary["config"]["quality_bar"]
    costs = summary["cost"]
    d = summary["decision"]
    lic = summary["licences"]
    out = [
        f"# P0-02 model benchmark: run {summary['run_id']}",
        "",
        (
            f"Tasks: {summary['tasks']} ({summary['task_counts']}), samples per task: "
            f"{summary['config']['samples']}, repairs allowed: {summary['config']['max_repairs']}."
        ),
        (
            "Quality bar (fixed before the run): Medium pass rate at most "
            f"{cfg_bar['max_gap_overall'] * 100:.0f} points below the frontier reference "
            f"overall, and at most {cfg_bar['max_gap_per_category'] * 100:.0f} points below in "
            "each category."
        ),
        "",
        f"## Verdict: {d['verdict']}",
        "",
    ]
    if d["reasons"]:
        out += [f"- {r}" for r in d["reasons"]] + [""]
    emb = d["embedding"]
    out += [
        _table(
            ["Decision", "Choice"],
            [
                ["Small", d["small"] or "none"],
                ["Medium", d["medium"] or "none"],
                ["Large", d["large"] or "none"],
                ["Serving engine", d["engine"] or "none"],
                ["Tokenizer", d["tokenizer"] or "none"],
                [
                    "Embedding",
                    f"{emb['name']} ({emb['dimension']} dims, recall@5 {_pct(emb['recall_at_5'])})"
                    if emb
                    else "none",
                ],
                ["Medium cost vs frontier", _pct(d["medium_cost_vs_frontier"])],
            ],
        ),
        "",
    ]
    if d["notes"]:
        out += [f"- {n}" for n in d["notes"]] + [""]

    out += ["## Quality", ""]
    rows = []
    order = sorted(
        q,
        key=lambda n: (
            ["small", "medium", "large", "frontier"].index(q[n]["tier"])
            if q[n]["tier"] in ("small", "medium", "large", "frontier")
            else 9,
            n,
        ),
    )
    for n in order:
        s = q[n]
        lo, hi = s["pass_rate_ci95"]
        c = costs["per_model"].get(n, {})
        rows.append(
            [
                n,
                s["tier"],
                f"**{_pct(s['pass_rate'])}** ({_pct(lo)}–{_pct(hi)})",
                _pct(s["pass_rate_first_try"]),
                _pct(s["by_category"]["spec"]),
                _pct(s["by_category"]["code"]),
                _pct(s["by_category"]["review"]),
                f"{s['mean_tokens_in']:,} / {s['mean_tokens_out']:,}",
                f"{s['latency_p50_s']} / {s['latency_p95_s']}",
                s["retries"],
                s["errors"],
                _usd(c.get("usd_per_1m_total")),
                _usd(c.get("usd_per_task")),
                "yes"
                if lic.get(n, {}).get("cleared")
                else ("n/a" if s["tier"] == "frontier" else "**no**"),
            ]
        )
    out += [
        _table(
            [
                "Model",
                "Tier",
                "Pass (95% CI)",
                "First try",
                "Spec",
                "Code",
                "Review",
                "Tokens in/out per task",
                "Latency p50/p95 s",
                "Retries",
                "Errors",
                "$/1M tokens",
                "$/task",
                "Licence cleared",
            ],
            rows,
        ),
        "",
    ]
    if any(q[n]["usage_estimated"] for n in q):
        out += ["Some endpoints returned no usage; their token counts are estimates.", ""]

    checked = {n: q[n]["token_count_check"] for n in order if q[n].get("token_count_check")}
    if checked:
        out += [
            "## Token counts",
            "",
            (
                "Prompt tokens counted by `adlc.common.tokens` against the engine's "
                "`usage.prompt_tokens` (tracker 1-01 requires every run within 1%)."
            ),
            "",
            _table(
                ["Model", "Runs", "Overall error", "Worst run", "Within 1%"],
                [
                    [
                        n,
                        c["runs"],
                        f"{c['error']:.2%}",
                        f"{c['worst_run_error']:.2%}",
                        "yes" if c["within_1pct"] else "**no**",
                    ]
                    for n, c in checked.items()
                ],
            ),
            "",
        ]

    if bar:
        out += ["## Quality bar", ""]
        out += [
            _table(
                [
                    "Medium candidate",
                    "Reference",
                    "Gap",
                    "Spec gap",
                    "Code gap",
                    "Review gap",
                    "Meets bar",
                ],
                [
                    [
                        n,
                        b["reference"],
                        f"{b['gap'] * 100:+.1f} pts",
                        *(_gap(b["category_gaps"][c]) for c in CATEGORIES),
                        "yes" if b["meets_bar"] else "**no**",
                    ]
                    for n, b in bar.items()
                ],
            ),
            "",
        ]

    if costs["targets"]:
        utils = summary["config"]["cost"]["utilisation"]
        out += ["## Serving and cost", ""]
        out += [
            _table(
                [
                    "Target",
                    "GPU",
                    "Capacity tok/s (total / output)",
                    "Prefix hit rate",
                    *[f"$/1M at {u:.0%}" for u in utils],
                    "Note",
                ],
                [
                    [
                        t["target"],
                        f"{t['gpus']}x {t['gpu']}",
                        f"{t['capacity_total_tps']:,.0f} / {t['capacity_output_tps']:,.0f}",
                        _pct(t["prefix_hit_rate"]),
                        *[_usd(t["at"].get(str(u), {}).get("usd_per_1m_total")) for u in utils],
                        t["error"],
                    ]
                    for t in costs["targets"]
                ],
            ),
            "",
            (
                "$/1M is per million tokens processed (input + output) at the SLO-limited "
                "capacity. Per-level numbers are in serving.jsonl."
            ),
            "",
        ]

    if summary["embeddings"]:
        out += ["## Embeddings", ""]
        out += [
            _table(
                [
                    "Model",
                    "Dimension",
                    "Recall@5",
                    "MRR",
                    "Chunks",
                    "Seconds",
                    "Licence cleared",
                    "Error",
                ],
                [
                    [
                        e["name"],
                        e["dimension"],
                        _pct(e["recall_at_5"]),
                        e["mrr"],
                        e["chunks"],
                        e["seconds"],
                        "yes" if lic.get(e["name"], {}).get("cleared") else "**no**",
                        e["error"],
                    ]
                    for e in summary["embeddings"]
                ],
            ),
            "",
        ]

    out += ["## Licences", ""]
    out += [
        _table(
            ["Model", "HF id", "Licence", "Commercial hosting", "Verified", "Note"],
            [
                [
                    n,
                    s["hf_id"],
                    s["license"],
                    s["commercial_hosting"],
                    "yes" if s["verified"] else "no",
                    s["note"],
                ]
                for n, s in sorted(lic.items())
            ],
        ),
        "",
    ]
    return "\n".join(out)
