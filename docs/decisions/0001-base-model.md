# 0001. Base coding model, serving engine, tokenizer and embedding size

- **Status:** Proposed. The rules below are fixed; the benchmark has not been run yet.
- **Tracker:** 0-04 (P0-02), Phase 0 · Foundations
- **Decides:** the Small, Medium and Large models, the serving engine, the tokenizer and the
  embedding size
- **Blocks:** five Phase 1 issues

## Context

Five things are still placeholders in the code:

| Placeholder | Where |
| --- | --- |
| Tokenizer (real tokenizers since 1-01, provisionally the leading candidates; set `TOKENIZERS` to the picks) | `src/adlc/common/tokens.py` |
| Model catalogue and prices (provisional rows since 1-04) | `model_endpoint` table, seeded by `migrations/sql/0003_model_endpoint_routing.sql` |
| Serving engine and model (provisional picks since 1-02; values marked `P0-02`) | `infra/k8s/inference-{small,medium,large}.yaml`, `inference-models.yaml` |
| Embedding dimension | `migrations/sql/0001_init.sql` (`vector(1024)`) |
| Tier multipliers | `src/adlc/control/billing/rating.py` (placeholder constants) |

Self-hosting is the product's cost advantage. If no open-weight model is good enough at a
workable cost, the plan changes (see the stop rule below).

## Decision rules (fixed before the first run)

These rules are set in `evals/benchmark/config.yaml`, and `report.py` applies them
mechanically. If one of them changes, note the change and the reason here, then run the
benchmark again.

1. **Quality bar.** The headline metric is the pass rate after up to 2 repairs, the same repair
   loop the skills engine uses. A Medium candidate qualifies when:
   - its overall pass rate is **at most 10 points below** the frontier reference, and
   - it is **at most 15 points below** the reference in each category (spec, code, review).

   The run is 50 tasks × 3 samples = 150 graded runs per model. At that size the 95% interval
   on a pass rate is about ±8 points, so 10 points is the tightest bar the eval set can
   resolve.
2. **Cost bar.** At 60% GPU utilisation, the Medium model's self-hosted cost per 1M tokens must
   be **at most 25% of the frontier reference's** blended list price, measured on the same
   token mix. An optional absolute ceiling (`max_usd_per_1m_total`) is not set yet.
3. **Licence.** Only models whose licence a person has verified as allowing commercial hosting
   (`evals/benchmark/licenses.yaml`) can be chosen.
4. **Picks.**
   - Medium: the cheapest model that clears bars 1 and 3, with pass rate breaking ties.
   - Small and Large: the licence-cleared model in that tier with the highest pass rate, with
     cost breaking ties.
   - Engine: whichever of vLLM and SGLang gives the chosen Medium model higher SLO-limited
     throughput on the same GPU type. The SLO is p95 TTFT ≤ 3 s and ≥ 20 tokens/s per stream.
   - Tokenizer: the chosen Medium model's.
   - Embedding: the licence-cleared model with the best recall@5. A model within 2 points of
     the best with a smaller vector wins.
5. **Stop rule.** If no Medium model clears both the quality bar and the cost bar, the verdict
   is NO-GO. We then stop and revisit the plan, with bring-your-own-model first, before Phase 1
   starts.

To be agreed by: _engineering lead, product lead (names, date)_.

## Candidates

| Tier | Model | Licence (expected; verify) |
| --- | --- | --- |
| Small | Qwen2.5-Coder-7B-Instruct | Apache-2.0 |
| Medium | Devstral-Small-2507 (24B) | Apache-2.0 |
| Medium | Qwen3-Coder-30B-A3B-Instruct | Apache-2.0 |
| Large | gpt-oss-120b | Apache-2.0 + usage policy |
| Frontier reference | Claude Opus 5.5 (`claude-opus-5-5`, effort high), $4 / $20 per 1M, cached input $0.20 | n/a |
| Embedding | Qwen3-Embedding-0.6B, bge-m3, nomic-embed-code | Apache-2.0, MIT, Apache-2.0 |

Ruled out: Codestral-22B (non-production licence) and Qwen2.5-Coder-3B (research licence).

Before the decisive run, refresh this list with any newer open-weight coding models.

## Method

The benchmark lives in `evals/benchmark/`; its README covers the details. One command,
`make benchmark`, runs everything on the GPU host and writes `results/<run>/results.md`.

- **50 tasks drawn from ADLC work.**
  - 15 spec tasks, graded by the product's own gates plus required terms and components.
  - 20 code-change tasks (12 single-file, 8 multi-file), graded by hidden pytest tests.
  - 15 review tasks: 12 with seeded bugs and 3 clean, graded on file, line and reason, with a
    penalty for false positives.
- **Serving.** Every self-hosted candidate runs on vLLM and on SGLang, on the same GPU type,
  with the eval set's own prompts. Throughput is measured at concurrency 1–64. Prefix-cache hit
  rate is read from the engine.
- **Cost.** GPU $/hour divided by the SLO-limited tokens/s, at 30%, 60% and 90% utilisation.

## Results

_Not run yet. Paste the decisive run's `results.md` tables here. Also record the run id, the
date, the GPU type and price, and the vLLM, SGLang and text-embeddings-inference image tags._

| Model | Tier | Pass (95% CI) | Spec | Code | Review | $/1M tokens @60% | $/task |
| --- | --- | --- | --- | --- | --- | --- | --- |
| _TBD_ | | | | | | | |

| Engine | Model | Capacity tok/s | Prefix hit rate | $/1M @30% | @60% | @90% |
| --- | --- | --- | --- | --- | --- | --- |
| _TBD_ | | | | | | |

## Decision

_Filled in from the run's proposed decision, then reviewed by a person._

| | Choice | Score | Cost |
| --- | --- | --- | --- |
| Small | _TBD_ | | |
| Medium | _TBD_ | | |
| Large | _TBD_ | | |
| Serving engine | _TBD_ | | |
| Tokenizer | _TBD_ | | |
| Embedding (dimension) | _TBD_ | recall@5 | |
| **Verdict** | _GO / NO-GO_ | | |

## Consequences (on GO)

- `common/tokens.py`: point `TOKENIZERS` at the chosen models, pinned to a commit. The run's
  "Token counts" table must show every model within 1% (tracker 1-01).
- A new migration updates the platform rows of `model_endpoint` with the real model ids, context
  windows and prices.
- `rating.py` tier multipliers are set from the measured costs.
- `infra/k8s/inference-{small,medium,large}.yaml` and the download Jobs in
  `inference-models.yaml` get the chosen engine, image tag, models and sizing (context length,
  GPU memory, max sequences). The KEDA metrics in `inference-keda.yaml` change if the engine is
  SGLang. `tests/test_inference_manifests.py` keeps them in step with `model_endpoint`
  and `tokens.py`. Then run the acceptance checks in `infra/k8s/README.md`.
- A new migration sets `vector(N)` to the chosen embedding dimension.
