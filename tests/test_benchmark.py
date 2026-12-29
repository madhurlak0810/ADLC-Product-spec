"""P0-02 benchmark harness (evals/benchmark/). No model endpoints are needed."""

import asyncio
import json

import httpx
import pytest
from adlc_bench import cost, report
from adlc_bench.cli import cmd_validate, load_config
from adlc_bench.client import ChatClient, ModelCallError, ModelConfig
from adlc_bench.embeddings import score
from adlc_bench.grading import extract_json, grade
from adlc_bench.tasks import load_tasks
from adlc_bench.throughput import LevelResult, parse_prometheus, pick_capacity

# --- eval set --------------------------------------------------------------------------------


def test_eval_set_shape():
    tasks = load_tasks()
    by_cat = {c: [t for t in tasks if t.category == c] for c in ("spec", "code", "review")}
    assert {c: len(v) for c, v in by_cat.items()} == {"spec": 15, "code": 20, "review": 15}
    kinds = {t.kind for t in by_cat["code"]}
    assert kinds == {"single-file", "multi-file"}
    assert any(t.bugs for t in by_cat["review"]) and any(not t.bugs for t in by_cat["review"])


def test_every_task_is_solvable_and_not_free():
    """The oracle passes every task, the null model none, and doing nothing fails."""

    class Args:
        config = str(load_config.__globals__["DEFAULT_CONFIG"])

    assert asyncio.run(cmd_validate(Args())) == 0


# --- grading ---------------------------------------------------------------------------------


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json")


def test_code_reply_cannot_escape_or_replace_tests():
    task = next(t for t in load_tasks("code-04"))
    out = grade(task, json.dumps({"files": {"../evil.py": "x"}}))
    assert not out.passed and "outside" in out.detail
    # Overwriting the hidden test with a trivial one does not help: tests are written last.
    fake = {"files": {**task.files, "tests/test_budget.py": "def test_ok():\n    pass\n"}}
    assert not grade(task, json.dumps(fake)).passed


def test_review_needs_location_and_reason():
    task = next(t for t in load_tasks("review-02"))
    bug = task.bugs[0]
    right = {"file": bug.file, "line": bug.line + 1, "summary": "leaks another tenant's endpoint"}
    wrong_line = {**right, "line": bug.line + 10}
    vague = {**right, "summary": "looks odd"}
    assert grade(task, json.dumps({"findings": [right]})).passed
    assert not grade(task, json.dumps({"findings": [wrong_line]})).passed
    assert not grade(task, json.dumps({"findings": [vague]})).passed
    shotgun = [right] + [{**right, "line": i} for i in range(1, 6)]
    assert not grade(task, json.dumps({"findings": shotgun})).passed


def test_clean_review_fails_on_false_positive():
    task = next(t for t in load_tasks("review-13"))
    assert grade(task, '{"findings": []}').passed
    fp = {"file": "adlc/skill_registry/versions.py", "line": 2, "summary": "bug", "severity": "bug"}
    assert not grade(task, json.dumps({"findings": [fp]})).passed
    nit = {**fp, "severity": "nit"}
    assert grade(task, json.dumps({"findings": [nit]})).passed


def test_spec_gate_feedback_is_product_gates_only():
    task = next(t for t in load_tasks("spec-01"))
    ref = json.loads(json.dumps(task.reference))
    ref["spec"]["acceptance_criteria"][0]["then"] = "it works correctly"
    g = grade(task, json.dumps(ref))
    assert not g.passed and "criteria_testable" in g.feedback
    ref = json.loads(json.dumps(task.reference))
    ref["spec"]["components"].append("invented-service")
    g = grade(task, json.dumps(ref))
    assert not g.passed and "repo map" in g.detail and g.feedback == ""


# --- client ----------------------------------------------------------------------------------


def _client(handler, **kw):
    cfg = ModelConfig(name="m", tier="medium", model="m", base_url="http://x/v1", **kw)
    return ChatClient(cfg, transport=httpx.MockTransport(handler), sleep=lambda s: _noop())


async def _noop():
    return None


def test_client_retries_and_records_usage():
    calls = []

    def handler(req):
        calls.append(json.loads(req.content))
        if len(calls) < 3:
            return httpx.Response(429 if len(calls) == 1 else 503)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 64},
                },
            },
        )

    c = _client(handler, extra={"top_p": 0.9})
    out = asyncio.run(c.complete([{"role": "user", "content": "x"}], 50))
    assert (out.content, out.tokens_in, out.tokens_cached, out.tokens_out) == ("hi", 100, 64, 7)
    assert out.retries == 2 and not out.usage_estimated
    assert calls[0]["max_tokens"] == 50 and calls[0]["top_p"] == 0.9


def test_client_does_not_retry_client_errors():
    c = _client(lambda req: httpx.Response(400, text="bad"))
    with pytest.raises(ModelCallError) as e:
        asyncio.run(c.complete([{"role": "user", "content": "x"}], 5))
    assert e.value.retries == 0


def test_client_estimates_missing_usage():
    c = _client(
        lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "abcd"}}]})
    )
    out = asyncio.run(c.complete([{"role": "user", "content": "x" * 40}], 5))
    # Model "m" has no tokenizer, so the heuristic applies, to the ChatML-framed prompt:
    # "<|im_start|>user\n" + 40 chars + "<|im_end|>\n<|im_start|>assistant\n" = 90 chars.
    assert out.usage_estimated and out.tokens_in == 23 and out.tokens_out == 1
    assert out.tokens_in_counted == out.tokens_in


def test_api_key_comes_from_env_only(monkeypatch):
    monkeypatch.delenv("BENCH_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError):
        _client(lambda r: httpx.Response(200), api_key_env="BENCH_TEST_KEY")


# --- serving, cost, embeddings ---------------------------------------------------------------


def test_parse_prometheus_sums_label_sets():
    text = """# HELP x
vllm:prefix_cache_hits_total{model="a"} 30
vllm:prefix_cache_hits_total{model="b"} 10
vllm:prefix_cache_queries_total 80
"""
    m = parse_prometheus(text)
    assert m["vllm:prefix_cache_hits_total"] == 40 and m["vllm:prefix_cache_queries_total"] == 80


def _level(c, tps, ttft, decode, errors=0):
    return LevelResult(c, 10, errors, 1.0, 0, 0, 0, tps / 2, tps, ttft, ttft, decode, None, "none")


def test_capacity_is_best_level_within_slo():
    levels = [_level(1, 100, 0.2, 90), _level(16, 900, 1.0, 40), _level(64, 1500, 5.0, 10)]
    best = pick_capacity(levels, {"ttft_p95_s": 3.0, "min_decode_tps": 20})
    assert best is not None and best.concurrency == 16
    assert [lv.meets_slo for lv in levels] == [True, True, False]


def test_cost_per_million():
    # $3/h, 1000 tok/s at 60%: 3 / (1000 * 3600 * 0.6) * 1e6 = $1.3889
    c = cost.self_hosted_cost("t", 3.0, 1, 1000, 250, 0.6)
    assert c.usd_per_1m_total == pytest.approx(1.3889, abs=1e-4)
    assert c.usd_per_1m_output == pytest.approx(5.5556, abs=1e-4)
    # Halving utilisation doubles cost.
    assert cost.self_hosted_cost("t", 3.0, 1, 1000, 250, 0.3).usd_per_1m_total == pytest.approx(
        2 * c.usd_per_1m_total, abs=1e-3
    )
    with pytest.raises(ValueError):
        cost.self_hosted_cost("t", 3.0, 1, 1000, 250, 0)


def test_blended_list_price():
    # 900 in (300 cached) + 100 out at $4 / $20 / $0.20 per 1M
    usd = cost.blended_list_price(4.0, 20.0, 900, 100, 300, 0.2)
    assert usd == pytest.approx((600 * 4 + 300 * 0.2 + 100 * 20) / 1000, abs=1e-4)


def test_embedding_score():
    docs = [("a.py", [1.0, 0.0]), ("b.py", [0.0, 1.0]), ("a.py", [0.9, 0.1])]
    recall, mrr = score([[1.0, 0.0], [0.1, 1.0]], ["a.py", "a.py"], docs, k=1)
    assert recall == 0.5 and mrr == 0.75


# --- decision --------------------------------------------------------------------------------


def _q(tier, rate, cats=None):
    cats = cats or {"spec": rate, "code": rate, "review": rate}
    return {
        "tier": tier,
        "pass_rate": rate,
        "by_category": cats,
        "mean_tokens_in": 9000,
        "mean_tokens_out": 1000,
        "cached_fraction": 0.5,
    }


def _decide(quality, licences, serving_tps):
    cfg = {
        "gpu_hour_usd": {"H100": 3.0},
        "utilisation": [0.3, 0.6, 0.9],
        "reference_utilisation": 0.6,
    }
    models = {"frontier": {"price_in": 4.0, "price_out": 20.0, "price_cached_in": 0.2}}
    serving = [
        {
            "target": f"{eng}/{m}",
            "model": m,
            "engine": eng,
            "gpu": "H100",
            "gpus": 1,
            "capacity_total_tps": tps,
            "capacity_output_tps": tps / 10,
            "prefix_hit_rate": 0.7,
            "error": "",
        }
        for (m, eng), tps in serving_tps.items()
    ]
    bar = report.quality_bar(quality, {"max_gap_overall": 0.10, "max_gap_per_category": 0.15})
    costs = report.summarise_cost(quality, serving, models, cfg)
    embs = [
        {"name": "emb-a", "dimension": 1024, "recall_at_5": 0.9, "error": ""},
        {"name": "emb-b", "dimension": 768, "recall_at_5": 0.89, "error": ""},
    ]
    return report.propose(
        quality,
        bar,
        costs,
        {**licences, "emb-a": {"cleared": True}, "emb-b": {"cleared": True}},
        embs,
        {
            "cost_bar": {"max_cost_vs_frontier": 0.25},
            "embedding_recall_tolerance": 0.02,
            "models_by_name": {"med-a": {"hf_id": "org/med-a"}},
        },
    )


def test_decision_go_path():
    quality = {
        "small-a": _q("small", 0.5),
        "med-a": _q("medium", 0.82),
        "med-b": _q("medium", 0.86),
        "large-a": _q("large", 0.88),
        "frontier": _q("frontier", 0.90),
    }
    lic = {n: {"cleared": True} for n in quality if n != "frontier"}
    tps = {
        ("med-a", "vllm"): 3000,
        ("med-a", "sglang"): 3600,
        ("med-b", "vllm"): 1500,
        ("small-a", "vllm"): 9000,
        ("large-a", "vllm"): 900,
    }
    d = _decide(quality, lic, tps)
    # Both mediums clear the bar; med-a is cheaper on its best engine.
    assert (d["small"], d["medium"], d["large"]) == ("small-a", "med-a", "large-a")
    assert d["engine"] == "sglang" and d["tokenizer"] == "org/med-a"
    assert d["embedding"]["name"] == "emb-b"  # within 2 points, smaller vector wins
    assert d["verdict"] == "GO", d["reasons"]


def test_decision_no_go_on_margin_and_licence():
    quality = {
        "med-a": _q("medium", 0.70),
        "med-b": _q("medium", 0.88),
        "frontier": _q("frontier", 0.90),
    }
    tps = {("med-a", "vllm"): 3000, ("med-b", "vllm"): 3000}
    # med-a misses the bar; med-b clears it but is not licence-cleared.
    d = _decide(quality, {"med-a": {"cleared": True}, "med-b": {"cleared": False}}, tps)
    assert d["medium"] is None and d["verdict"] == "NO-GO"


def test_category_gap_blocks_even_if_overall_is_close():
    quality = {
        "med-a": _q("medium", 0.85, {"spec": 0.95, "code": 0.95, "review": 0.65}),
        "frontier": _q("frontier", 0.90),
    }
    bar = report.quality_bar(quality, {"max_gap_overall": 0.10, "max_gap_per_category": 0.15})
    assert bar["med-a"]["gap"] == pytest.approx(0.05) and not bar["med-a"]["meets_bar"]


def test_wilson_interval():
    lo, hi = report.wilson(120, 150)
    assert lo < 0.8 < hi and hi - lo < 0.14
