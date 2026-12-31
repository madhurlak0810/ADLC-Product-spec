# Self-hosted inference pool

The platform's Small, Medium and Large tiers, each a vLLM Deployment on the GPU node pool,
reached by the model gateway through an OpenAI-compatible `/v1/chat/completions`.

| Tier | Gateway endpoint | Served name | Model (pinned revision) | GPUs | Max context |
| --- | --- | --- | --- | --- | --- |
| Small | `hosted/small` | `small` | Qwen/Qwen2.5-Coder-7B-Instruct | 1 | 32,768 |
| Medium | `hosted/coder-medium` | `coder-medium` | Qwen/Qwen3-Coder-30B-A3B-Instruct | 1 | 65,536 |
| Large | `hosted/coder-large` | `coder-large` | openai/gpt-oss-120b | 1 | 131,072 |

> **Provisional.** Decision record [0001](../../docs/decisions/0001-base-model.md) (tracker 0-04)
> has not been run yet. The models are its leading candidates, the same ones and revisions that
> `src/adlc/common/tokens.py` pins. The sizing matches what the benchmark measures
> (`evals/benchmark/serve.sh`), and the engine is vLLM. Every value that the result can change
> is marked `P0-02` in the manifests. When 0001 is decided, update the tier files, the download
> Jobs and `tokens.py`, and add a migration for the `model_endpoint` rows, together. `tests/test_inference_manifests.py`
> fails if they disagree.

## Files

| File | What |
| --- | --- |
| `inference-models.yaml` | RWX volume for the weights, plus one download Job per model |
| `inference-{small,medium,large}.yaml` | Deployment + Service per tier |
| `inference-keda.yaml` | KEDA ScaledObjects on queued and running requests |
| `inference-monitoring.yaml` | PodMonitor, recording rules, TTFT alert |
| `inference-network.yaml` | only the gateway and Prometheus can reach the engines |
| `kustomization.yaml` | all of the above, in namespace `inference` |

What each engine has turned on, and why:

- **Prefix caching** (`--enable-prefix-caching`). The platform text and org profile open every
  prompt, so their KV is computed once per replica and then reused. The token-cost model
  depends on this.
- **Cached-token reporting** (`--enable-prompt-tokens-details`). `usage.prompt_tokens_details.cached_tokens`
  is what the gateway meters and bills as cached input.
- **Structured output** (`--guided-decoding-backend=xgrammar`). When a gateway call carries
  `response_schema`, the adapter sends `response_format: {type: json_schema, ...}` and the
  engine constrains decoding to that schema (needed by 1-03).
- **No prompt logging** (`--disable-log-requests`). Prompts are tenant data.
- **Weights from a volume** (`HF_HUB_OFFLINE=1`). Pods never download weights.
- **Readiness**. vLLM's `/health` answers only after the weights are on the GPU. A startup probe
  allows up to 10, 20 or 30 minutes (Small, Medium, Large) for loading. After that the readiness
  probe gates traffic, so a replica gets requests only once it can serve them.

## Prerequisites

- A GPU node pool labelled `adlc.io/pool=gpu`, tainted `nvidia.com/gpu:NoSchedule`, with the
  NVIDIA device plugin. The sizing assumes H100 80 GB, the benchmark's GPU.
- KEDA, and the Prometheus Operator with Prometheus at `prometheus.monitoring:9090`.
- An RWX storage class named `models-rwx`: EFS on EKS, Filestore on GKE (`infra/terraform`,
  still TODO).
- The gateway's namespace labelled `adlc.io/inference-client=true`, with its pods labelled
  `app: model-gateway` (see `inference-network.yaml`).
- Optional: a `hf-token` Secret (key `token`) in `inference`, if a model repo needs it.

## Deploy (staging)

```sh
kubectl apply -k infra/k8s
# Weights first. The serving pods' init container waits until each model's .complete file exists.
kubectl -n inference wait --for=condition=complete job --all --timeout=2h
kubectl -n inference rollout status deploy/inference-small deploy/inference-medium deploy/inference-large
```

Then point the gateway at the tiers:

```sh
SELF_HOSTED_SMALL_URL=http://inference-small.inference.svc:8000/v1
SELF_HOSTED_MEDIUM_URL=http://inference-medium.inference.svc:8000/v1
SELF_HOSTED_LARGE_URL=http://inference-large.inference.svc:8000/v1
```

A tier with no URL of its own uses `SELF_HOSTED_BASE_URL`.

**Changing a model or revision:** add the new revision to its download Job and run the Job (it
writes to a new directory, so the old one keeps serving). Then change `--model` in the tier
file, and roll out. The rollout brings a new pod up before it removes the old one
(`maxSurge: 1, maxUnavailable: 0`), so the cluster needs one spare GPU per tier while it runs.

**Pre-baked image instead of a volume:** build `FROM vllm/vllm-openai:<tag>`, `COPY` the snapshot
to the same `/models/<name>/<revision>` path, and remove the `models` volume and init container.
Start-up is then the image pull (15–65 GB per tier) instead of the volume read. This is worth
doing when the cluster has no RWX storage.

## Autoscaling

Each tier scales on two triggers, and the higher replica count wins:

- `vllm:num_requests_waiting`: one replica is added per 4 queued requests.
- `vllm:num_requests_running`: the average per replica is held at 48, which is 75% of
  `--max-num-seqs`.

Each tier keeps at least 1 replica, because a cold start takes minutes. Scale-down waits
10 minutes, so a short lull doesn't throw away warm prefix caches. Maximum replicas: Medium 8,
Small and Large 4. If 0001 picks SGLang, the metrics become `sglang:num_queue_reqs` and
`sglang:num_running_reqs`.

## Acceptance checks

These run against one engine directly, from a pod or a port-forward:

```sh
kubectl -n inference port-forward svc/inference-medium 8000:8000 &

# Two requests that share a 2,000-token prefix. The second must report cached_tokens for the
# prefix, show the hit in vllm:prefix_cache_hits_total, and have a lower TTFT (median of 5 pairs).
make inference-check-prefix MODEL=coder-medium URL=http://localhost:8000/v1

# Load at pilot traffic, checked against the 0-04 SLO: p95 TTFT <= 3 s, >= 20 tok/s per stream.
make inference-check-load MODEL=coder-medium URL=http://localhost:8000/v1 CONCURRENCY=16
```

Repeat for `small` (`svc/inference-small`) and `coder-large` (`svc/inference-large`). Set
`CONCURRENCY` (and `--requests`) to the pilot traffic agreed in 0-04. Both commands exit
non-zero when a check fails. They measure TTFT and cached tokens the same way the benchmark
does, so the numbers are comparable. To check all three tiers end to end through the gateway,
call its `/v1/chat/completions` with `"model": "small" | "medium" | "large"`. The response's
`model` field names the endpoint that served it.

In Prometheus, `model_name:vllm_prefix_cache_hit_ratio:rate5m` and
`model_name:vllm_ttft_seconds:p95_5m` track the same things continuously.

## Local development

There are two options. Neither needs the cluster.

**One small model on one GPU** (24 GB is enough):

```sh
make inference-local        # vLLM on :8000, Qwen2.5-Coder-7B served as small, coder-medium and coder-large
make run-gateway            # SELF_HOSTED_BASE_URL defaults to http://localhost:8000/v1
make inference-check-prefix MODEL=coder-medium
```

The same engine answers to all three served names, so the gateway's routing works unchanged.
Only quality differs. Use `LOCAL_MODEL=...` to try another model.

**A hosted OpenAI-compatible API** (no GPU). Point the tiers at it, map the gateway's endpoint
ids to that provider's model names, and give it the key. This is for dev only: the key is
sent only to the hosted tiers, and it's redacted from logs like every other secret.

```sh
SELF_HOSTED_BASE_URL=https://api.provider.example/v1
SELF_HOSTED_MODEL_NAMES='{"hosted/small": "<provider model>", "hosted/coder-medium": "<provider model>", "hosted/coder-large": "<provider model>"}'
SELF_HOSTED_API_KEY=...
```

Prefix-cache metrics and `ignore_eos` are vLLM features, so against a hosted API run the checks
with `--no-metrics` and expect the cache numbers to depend on the provider. Token counts in the
gateway still come from the pinned tokenizers, so they can differ slightly from what the
provider bills.
