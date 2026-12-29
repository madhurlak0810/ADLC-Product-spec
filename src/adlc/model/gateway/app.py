"""OpenAI-compatible HTTP surface of the gateway (principle 1: model-agnostic).

Internal callers (skills engine) pass ADLC routing headers; the IDE plugin path is an open
question (does it share this gateway and metering?).
"""

from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from adlc.common.config import get_settings
from adlc.common.events import EventSigner, InMemorySink
from adlc.common.secrets import load_usage_signing_key
from adlc.model.adapters.base import ChatRequest, OpenAICompatibleAdapter
from adlc.model.autorouter.router import Autorouter, NoRouteError, RouteRequest, StaticPassRates
from adlc.model.gateway.registry import EndpointRegistry, PolicyStore
from adlc.model.gateway.service import CallContext, ModelGateway
from adlc.model.tiers import Tier

app = FastAPI(title="ADLC model gateway")

_settings = get_settings()  # stops start-up with a clear message if config is missing
_registry = EndpointRegistry.from_settings(_settings)
_policies = PolicyStore()
_adapter = OpenAICompatibleAdapter()
# Its own adapter, so SELF_HOSTED_API_KEY (dev only) is never sent to a BYO or frontier endpoint.
_hosted_adapter = OpenAICompatibleAdapter(api_key=_settings.self_hosted_api_key)
gateway = ModelGateway(
    router=Autorouter(StaticPassRates()),
    adapters={"hosted": _hosted_adapter, "byo": _adapter, "frontier": _adapter},
    sink=InMemorySink(),  # TODO: KafkaSink
    signer=EventSigner.from_hex(load_usage_signing_key(_settings).get_secret_value()),
)


class ChatCompletionBody(BaseModel):
    model: str = "auto"  # "auto" lets the autorouter decide; else a tier name
    messages: list[dict]
    max_tokens: int = 1024
    temperature: float = 0.2
    response_format: dict | None = None


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionBody,
    x_adlc_tenant: str = Header(...),
    x_adlc_project: str = Header(...),
    x_adlc_step_run: str = Header(...),
    x_adlc_call_index: int = Header(0),
    x_adlc_skill: str = Header("adhoc@0.0.0"),
):
    min_tier = Tier.SMALL if body.model == "auto" else Tier.parse(body.model)
    est_in = sum(len(str(m.get("content", ""))) for m in body.messages) // 4
    schema = (body.response_format or {}).get("json_schema", {}).get("schema")
    try:
        result = await gateway.call(
            CallContext(
                x_adlc_tenant, x_adlc_project, x_adlc_step_run, x_adlc_call_index, x_adlc_skill
            ),
            RouteRequest(x_adlc_tenant, x_adlc_skill, min_tier, est_in, body.max_tokens),
            _policies.get(x_adlc_tenant),
            _registry.for_tenant(x_adlc_tenant),
            ChatRequest(body.messages, body.max_tokens, schema, body.temperature),
        )
    except NoRouteError as e:
        raise HTTPException(status_code=422, detail=f"no route: {e}") from e
    r = result.response
    return {
        "object": "chat.completion",
        "model": result.decision.endpoint.id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": r.content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": r.tokens_in,
            "completion_tokens": r.tokens_out,
            "prompt_tokens_details": {"cached_tokens": r.tokens_cached},
        },
        "adlc": {
            "tier": result.decision.tier.label(),
            "router_reason": result.decision.reason_text,
        },
    }


@app.get("/healthz")
def healthz():
    return {"ok": True}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
