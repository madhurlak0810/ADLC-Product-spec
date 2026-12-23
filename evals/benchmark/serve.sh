#!/usr/bin/env bash
# Start or stop one inference engine with one model on this GPU host.
#
#   serve.sh up vllm   Qwen/Qwen3-Coder-30B-A3B-Instruct [gpus] [max_model_len]
#   serve.sh up sglang Qwen/Qwen3-Coder-30B-A3B-Instruct [gpus] [max_model_len]
#   serve.sh embed BAAI/bge-m3                       (text-embeddings-inference, :8001)
#   serve.sh down
#
# Both engines listen on :8000 with an OpenAI-compatible API under /v1 and Prometheus metrics
# at /metrics, with prefix caching on and cached-token counts reported in `usage`, so the
# harness measures them the same way. Pin image tags here before the decisive run.
set -euo pipefail

VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:latest}"
TEI_IMAGE="${TEI_IMAGE:-ghcr.io/huggingface/text-embeddings-inference:latest}"
EMBED_PORT="${BENCH_EMBED_PORT:-8001}"
PORT="${BENCH_PORT:-8000}"
NAME=adlc-bench-engine
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

cmd="${1:-}"
case "$cmd" in
  up)
    engine="$2"; model="$3"; gpus="${4:-1}"; maxlen="${5:-65536}"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    common=(--name "$NAME" --gpus all --ipc=host -p "$PORT:8000"
            -v "$HF_CACHE:/root/.cache/huggingface" -e HF_TOKEN="${HF_TOKEN:-}")
    case "$engine" in
      vllm)
        docker run -d "${common[@]}" "$VLLM_IMAGE" \
          --model "$model" --port 8000 \
          --tensor-parallel-size "$gpus" --max-model-len "$maxlen" \
          --enable-prefix-caching --enable-prompt-tokens-details \
          --max-num-seqs 64 >/dev/null
        ;;
      sglang)
        docker run -d "${common[@]}" "$SGLANG_IMAGE" \
          python3 -m sglang.launch_server --model-path "$model" \
          --host 0.0.0.0 --port 8000 \
          --tp "$gpus" --context-length "$maxlen" \
          --enable-metrics --enable-cache-report \
          --max-running-requests 64 >/dev/null
        ;;
      *) echo "engine must be vllm or sglang" >&2; exit 2 ;;
    esac
    wait_port="$PORT"
    ;;
  embed)
    model="$2"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --gpus all -p "$EMBED_PORT:80" \
      -v "$HF_CACHE:/data" -e HF_TOKEN="${HF_TOKEN:-}" \
      "$TEI_IMAGE" --model-id "$model" >/dev/null
    engine=tei; wait_port="$EMBED_PORT"
    ;;
  down)
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    exit 0
    ;;
  *)
    echo "usage: serve.sh up <vllm|sglang> <hf-model> [gpus] [max_model_len] | embed <hf-model> | down" >&2
    exit 2
    ;;
esac

echo "waiting for $engine ($model) on :$wait_port ..."
for _ in $(seq 1 180); do
  if curl -fs "http://localhost:$wait_port/v1/models" >/dev/null 2>&1 \
     || curl -fs "http://localhost:$wait_port/health" >/dev/null 2>&1; then
    echo "ready"; exit 0
  fi
  if ! docker ps -q -f "name=$NAME" | grep -q .; then
    echo "engine exited:" >&2; docker logs --tail 50 "$NAME" >&2 || true; exit 1
  fi
  sleep 10
done
echo "timed out waiting for the engine" >&2
docker logs --tail 50 "$NAME" >&2 || true
exit 1
