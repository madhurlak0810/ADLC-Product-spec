"""infra/k8s inference manifests agree with the gateway registry and serve what the platform needs.

These are static checks (no cluster): a tier whose served name or context length drifts from
the registry would 404 or reject long prompts only once deployed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from pydantic import SecretStr

from adlc.common.config import load_settings
from adlc.common.tokens import TOKENIZERS
from adlc.model.adapters.base import ChatRequest, OpenAICompatibleAdapter
from adlc.model.gateway.registry import EndpointRegistry
from adlc.model.tiers import Tier

K8S = Path(__file__).resolve().parents[1] / "infra" / "k8s"
TIERS = {"small": "hosted/small", "medium": "hosted/coder-medium", "large": "hosted/coder-large"}


def _docs(name: str) -> list[dict[str, Any]]:
    return [d for d in yaml.safe_load_all((K8S / name).read_text()) if d]


def _deployment(tier: str) -> dict[str, Any]:
    (dep,) = [d for d in _docs(f"inference-{tier}.yaml") if d["kind"] == "Deployment"]
    return dep


def _args(tier: str) -> dict[str, str | None]:
    (c,) = _deployment(tier)["spec"]["template"]["spec"]["containers"]
    out: dict[str, str | None] = {}
    for a in c["args"]:
        k, _, v = a.partition("=")
        out[k] = v or None
    return out


def test_kustomization_lists_every_manifest() -> None:
    (k,) = _docs("kustomization.yaml")
    on_disk = {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert set(k["resources"]) == on_disk


@pytest.mark.parametrize("tier", TIERS)
def test_tier_matches_registry(tier: str) -> None:
    eps = {e.id: e for e in EndpointRegistry.default("http://x/v1").for_tenant("t")}
    ep = eps[TIERS[tier]]
    args = _args(tier)
    assert args["--served-model-name"] == ep.model_name
    assert int(args["--max-model-len"] or 0) == ep.context_window
    assert Tier.parse(tier) == ep.tier


@pytest.mark.parametrize("tier", TIERS)
def test_tier_serves_platform_requirements(tier: str) -> None:
    dep = _deployment(tier)
    pod = dep["spec"]["template"]["spec"]
    (c,) = pod["containers"]
    args = _args(tier)

    assert not c["image"].endswith(":latest"), "pin the engine image"
    for flag in (
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",  # cached_tokens in usage, which metering bills
        "--disable-log-requests",  # prompts are tenant data
    ):
        assert flag in args, flag
    assert args.get("--guided-decoding-backend")
    for flag in ("--gpu-memory-utilization", "--max-num-seqs", "--tensor-parallel-size"):
        assert args.get(flag), flag

    # Weights from the shared read-only volume, never downloaded by the serving pod.
    assert args["--model"], "model"
    assert args["--model"].startswith("/models/")
    env = {e["name"]: e.get("value") for e in c["env"]}
    assert env["HF_HUB_OFFLINE"] == "1"
    vols = {v["name"]: v for v in pod["volumes"]}
    assert vols["models"]["persistentVolumeClaim"] == {
        "claimName": "inference-models",
        "readOnly": True,
    }

    # Same revision as the tokenizer the gateway counts with.
    spec = TOKENIZERS[TIERS[tier]]
    assert args["--model"].endswith(f"/{spec.revision}")

    # Traffic only after the weights are loaded.
    for probe in ("startupProbe", "readinessProbe"):
        assert c[probe]["httpGet"]["path"] == "/health"
    assert c["resources"]["limits"]["nvidia.com/gpu"] == int(args["--tensor-parallel-size"] or 0)


@pytest.mark.parametrize("tier", TIERS)
def test_download_job_matches_deployment(tier: str) -> None:
    (job,) = [
        d
        for d in _docs("inference-models.yaml")
        if d["metadata"]["name"] == f"model-download-{tier}"
    ]
    env = {
        e["name"]: e.get("value") for e in job["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    spec = TOKENIZERS[TIERS[tier]]
    assert (env["MODEL_REPO"], env["MODEL_REVISION"]) == (spec.source, spec.revision)
    assert _args(tier)["--model"] == f"/models/{env['MODEL_DIR']}/{env['MODEL_REVISION']}"


@pytest.mark.parametrize("tier", TIERS)
def test_keda_scales_each_tier_on_its_own_queue(tier: str) -> None:
    (so,) = [
        d for d in _docs("inference-keda.yaml") if d["metadata"]["name"] == f"inference-{tier}"
    ]
    assert so["spec"]["scaleTargetRef"]["name"] == _deployment(tier)["metadata"]["name"]
    assert so["spec"]["minReplicaCount"] >= 1  # no scale to zero: cold start is minutes
    served = _args(tier)["--served-model-name"]
    queries = {t["name"]: t["metadata"]["query"] for t in so["spec"]["triggers"]}
    assert "vllm:num_requests_waiting" in queries["waiting"]
    assert "vllm:num_requests_running" in queries["running"]
    assert all(f'model_name="{served}"' in q for q in queries.values())


# --- gateway wiring ----------------------------------------------------------------------------


def test_registry_uses_per_tier_urls_and_falls_back() -> None:
    s = load_settings(
        _env_file=None,
        self_hosted_base_url="http://all/v1",
        self_hosted_medium_url="http://inference-medium.inference.svc:8000/v1",
        self_hosted_model_names={"hosted/small": "vendor/qwen-7b"},
    )
    eps = {e.id: e for e in EndpointRegistry.from_settings(s).for_tenant("t")}
    assert eps["hosted/coder-medium"].base_url == "http://inference-medium.inference.svc:8000/v1"
    assert eps["hosted/small"].base_url == "http://all/v1"
    assert eps["hosted/coder-large"].base_url == "http://all/v1"
    assert eps["hosted/small"].model_name == "vendor/qwen-7b"
    assert eps["hosted/coder-large"].model_name == "coder-large"


def test_adapter_sends_served_name_schema_and_dev_key(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(headers=dict(request.headers), body=json.loads(request.content))
        usage = {"prompt_tokens": 10, "completion_tokens": 1}
        usage["prompt_tokens_details"] = {"cached_tokens": 8}  # type: ignore[assignment]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "{}"}}], "usage": usage}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    ep = {e.id: e for e in EndpointRegistry.default("http://engine/v1").for_tenant("t")}[
        "hosted/coder-medium"
    ]
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    resp = asyncio.run(
        OpenAICompatibleAdapter(api_key=SecretStr("dev-key")).complete(
            ep, ChatRequest([{"role": "user", "content": "hi"}], 16, response_schema=schema)
        )
    )
    assert sent["body"]["model"] == "coder-medium"
    assert sent["body"]["response_format"]["json_schema"]["schema"] == schema
    assert sent["headers"]["authorization"] == "Bearer dev-key"
    assert resp.tokens_cached == 8

    asyncio.run(
        OpenAICompatibleAdapter().complete(ep, ChatRequest([{"role": "user", "content": "x"}], 1))
    )
    assert "authorization" not in sent["headers"]
