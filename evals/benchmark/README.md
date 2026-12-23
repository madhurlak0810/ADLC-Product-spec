# P0-02 model benchmark

This benchmark makes the go/no-go call on self-hosting. It chooses the Small, Medium and Large
coding models, the serving engine (vLLM or SGLang), the tokenizer and the embedding size, and
records the choice in [docs/decisions/0001-base-model.md](../../docs/decisions/0001-base-model.md).

```bash
make benchmark-validate   # check the eval set: no GPU, no keys, about 15 s
make benchmark-dry-run    # whole pipeline with built-in oracle/null models
make benchmark            # the real run, on a GPU host (see "Running it")
```

Each run writes `results/<run-id>/results.md` and copies it to `results/latest.md`.

## What it measures

| Stage | What | Where |
| --- | --- | --- |
| quality | 50 tasks × `samples` per model; pass/fail, tokens in/cached/out, latency, transport retries, repair attempts | `adlc_bench/quality.py` |
| serving | output and total tokens/s, TTFT p50/p95, per-stream decode speed and prefix-cache hit rate at each concurrency level, on vLLM and SGLang, same GPU type | `adlc_bench/throughput.py` |
| cost | $/1M tokens at 30%, 60% and 90% GPU utilisation from the SLO-limited capacity | `adlc_bench/cost.py` |
| embeddings | recall@5 and MRR on questions about this repo, and the vector size | `adlc_bench/embeddings.py` |
| licences | every self-hosted candidate must be verified as allowed for commercial hosting | `licenses.yaml`, `adlc_bench/licenses.py` |

`report.py` applies the rules in `config.yaml` (`quality_bar`, `cost_bar`) and proposes the
decision. **Those rules are fixed before the first run.** If one has to change, say why in the
decision record and run again. A run directory refuses to mix results produced under
different rules.

## The eval set

`tasks/` holds 50 YAML files, one per task. Each task includes its reference answer.

- **spec (15).** A requirement goes through the real `adlc-spec` skill prompt. The output must
  pass the product's own gates (`schema_valid`, `criteria_testable`). It must also mention the
  required terms, use only components from the repo map, include the required components, and
  have enough acceptance criteria. Twelve tasks come from ADLC's own backlog. Three come from
  the freight-brokerage design partner domain in `examples/base-kit.yaml`.
- **code (20; 12 single-file, 8 multi-file).** Each task is a small repo modelled on an ADLC
  module. The model returns full file contents as JSON. Hidden pytest tests then run in a temp
  directory, with no environment variables passed in (no API keys) and a 60 s timeout. Tests
  are written last, so a reply cannot replace them.
- **review (15; 12 with seeded bugs, 3 clean).** The model sees the purpose, the diff and the
  numbered post-change files. Each seeded bug must be reported in the right file, within 2
  lines, with a summary containing one of the bug's keywords. Too many `bug` findings fail the
  task, so a model that flags everything gets no credit. On a clean change, any `bug` finding
  fails.

Repairs work as in the skills engine: up to 2 attempts. A repair is told only what a product
gate would say: parse errors, gate messages and test output. It is never told which seeded
bugs it missed or which terms it left out. The results record pass-after-repairs (the headline
number) and pass-on-first-try.

`make benchmark-validate` checks that every reference answer passes, that an empty reply fails
everything, that unchanged code fails its tests, and that an empty review fails wherever bugs
were seeded. Run it after editing any task.

### Adding or changing a task

Copy a task in the same category. The file name must equal its `id`. A review bug is located by
an `anchor`: a substring that appears on exactly one line of the post-change file. Add
alternative spellings to `must_mention` as a list (`["30 days", "30-day"]`). Run
`make benchmark-validate`.

## Running it

On a host with the target GPU type (`serving.gpu` in `config.yaml`), Docker with the NVIDIA
runtime, `pip install -e '.[dev,bench]'`, and:

```bash
export ANTHROPIC_API_KEY=...     # frontier reference
export HF_TOKEN=...              # if a model is gated
make benchmark                   # RUN_ID=<id> make benchmark resumes into an earlier run
```

`run_all.sh` takes each self-hosted model in turn. It serves the model on vLLM (`serve.sh`) and
runs quality and serving, then serves it on SGLang and runs serving again. After that it runs
the frontier reference, then serves each embedding model with text-embeddings-inference, then
writes the report. Pin the engine image tags in `serve.sh` before the decisive run, and record
them in the decision record.

To run one stage by hand against an endpoint you already have:

```bash
export PYTHONPATH=src:evals/benchmark BENCH_ENGINE_URL=http://gpu-host:8000/v1
python -m adlc_bench run --only quality --models qwen3-coder-30b-a3b --samples 1
python -m adlc_bench run --only serving --models qwen3-coder-30b-a3b --engine vllm \
  --run-id <same id>
python -m adlc_bench report evals/benchmark/results/<id>
```

## Before the decisive run

1. Agree on `quality_bar` and `cost_bar` and copy them into the decision record.
2. Refresh the candidate list. Newer open-weight coding models may exist, so add them to
   `models`, `licenses.yaml` and the decision record.
3. Set `gpu_hour_usd` to the real quote for the cloud and region.
4. Have someone read each candidate's licence and fill in `verified_by` and `verified_on`.
   Until then, every self-hosted model shows as "not cleared" and cannot be chosen.
5. Use `samples: 3` (the default). With 150 graded runs per model the 95% interval is about
   ±8 points, which is why the bar is 10 points and not 5.

## Notes

- The frontier reference goes through the official Anthropic SDK (`provider: anthropic`).
  Every other model goes through any OpenAI-compatible `/chat/completions` endpoint.
  Server-side refusal fallbacks are off, so another model can't answer in the reference's
  place.
- Prefix-cache hit rate comes from `usage.prompt_tokens_details.cached_tokens`. `serve.sh`
  enables it on both engines. If an engine doesn't report it, the rate comes from its
  Prometheus counters instead. Metric names differ between engine versions and can be
  overridden in `throughput.DEFAULT_METRICS`.
- Code tasks run model-written code on the benchmark host. The environment is stripped, but
  this is not a sandbox. Run the benchmark on a throwaway host or in a container.
