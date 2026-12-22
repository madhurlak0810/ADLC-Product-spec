#!/usr/bin/env bash
# The whole P0-02 benchmark in one command (`make benchmark`). Run it on the GPU host.
#
# For each self-hosted model: serve it on vLLM, run the quality eval and the serving
# measurement, then serve it on SGLang and run the serving measurement again. Then the
# frontier reference, then each embedding model. Everything lands in one run directory and
# ends with results.md (also copied to results/latest.md).
#
# Needs: Docker with the NVIDIA runtime, ANTHROPIC_API_KEY for the frontier reference,
# HF_TOKEN if a model is gated. RUN_ID=<existing id> resumes into an earlier run directory.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export PYTHONPATH="$ROOT/src:$HERE${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
bench() { "$PY" -m adlc_bench "$@"; }
SERVE="$HERE/serve.sh"

PORT="${BENCH_PORT:-8000}"
export BENCH_ENGINE_URL="${BENCH_ENGINE_URL:-http://localhost:$PORT/v1}"
export BENCH_ENGINE_METRICS="${BENCH_ENGINE_METRICS:-http://localhost:$PORT/metrics}"
export BENCH_EMBED_URL="${BENCH_EMBED_URL:-http://localhost:${BENCH_EMBED_PORT:-8001}/v1}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
trap '"$SERVE" down' EXIT

echo "== checking the eval set"
bench validate

mapfile -t ROWS < <(bench list)

for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r kind name hf gpus maxlen <<<"$row"
  [[ "$kind" == "self-hosted" ]] || continue
  echo "== $name on vLLM: quality + serving"
  "$SERVE" up vllm "$hf" "$gpus" "$maxlen"
  bench run --run-id "$RUN_ID" --only quality,serving --models "$name" --engine vllm --quiet
  echo "== $name on SGLang: serving"
  "$SERVE" up sglang "$hf" "$gpus" "$maxlen"
  bench run --run-id "$RUN_ID" --only serving --models "$name" --engine sglang --quiet
  "$SERVE" down
done

for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r kind name _ _ _ <<<"$row"
  [[ "$kind" == "frontier" ]] || continue
  echo "== $name (frontier reference): quality"
  bench run --run-id "$RUN_ID" --only quality --models "$name" --quiet
done

for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r kind name hf _ _ <<<"$row"
  [[ "$kind" == "embedding" ]] || continue
  echo "== $name: embeddings"
  "$SERVE" embed "$hf"
  bench run --run-id "$RUN_ID" --only embeddings --embeddings "$name" --quiet
  "$SERVE" down
done

echo "== report"
bench report "$HERE/results/$RUN_ID"
