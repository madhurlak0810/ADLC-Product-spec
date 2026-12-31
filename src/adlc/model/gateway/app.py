"""OpenAI-compatible HTTP surface of the gateway (principle 1: model-agnostic).

Internal callers (skills engine) pass ADLC routing headers; the IDE plugin path is an open
question (does it share this gateway and metering?).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

from adlc.common.config import get_settings
from adlc.common.events import EventSigner
from adlc.common.redaction import scrub
from adlc.common.secrets import load_usage_signing_key
from adlc.metering.pipeline import KafkaSink
from adlc.model.adapters.base import (
    ChatRequest,
    ChatResponse,
    OpenAICompatibleAdapter,
    ProviderError,
)
from adlc.model.autorouter.router import (
    Autorouter,
    NoRouteError,
    RouteDecision,
    RouteRequest,
    StaticPassRates,
)
from adlc.model.gateway.registry import (
    EndpointRegistry,
    PolicyStore,
    RoutingChangeListener,
    RoutingDataError,
)
from adlc.model.gateway.schema import requested_schema
from adlc.model.gateway.service import (
    CallContext,
    GatewayStream,
    ModelGateway,
    SchemaMismatchError,
)
from adlc.model.tiers import Tier

log = logging.getLogger(__name__)

_settings = get_settings()  # stops start-up with a clear message if config is missing
_registry = EndpointRegistry(_settings)
_policies = PolicyStore()
_changes = RoutingChangeListener(_settings.database_url, _registry, _policies)
_adapter = OpenAICompatibleAdapter()
# Its own adapter, so SELF_HOSTED_API_KEY (dev only) is never sent to a BYO or frontier endpoint.
_hosted_adapter = OpenAICompatibleAdapter(api_key=_settings.self_hosted_api_key)
gateway = ModelGateway(
    router=Autorouter(StaticPassRates()),
    adapters={"hosted": _hosted_adapter, "byo": _adapter, "frontier": _adapter},
    sink=KafkaSink(_settings.kafka_brokers, spool_dir=_settings.usage_spool_dir),
    signer=EventSigner.from_hex(load_usage_signing_key(_settings).get_secret_value()),
)


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    _changes.start()
    try:
        await asyncio.to_thread(gateway.sink.start)
        yield
    finally:
        await _changes.stop()
        await gateway.drain()
        await asyncio.to_thread(gateway.sink.close)


app = FastAPI(title="ADLC model gateway", lifespan=_lifespan)


class ChatCompletionBody(BaseModel):
    model: str = "auto"  # "auto" lets the autorouter decide; else a tier name
    messages: list[dict]
    max_tokens: int = 1024
    temperature: float = 0.2
    response_format: dict | None = None
    stream: bool = False
    stream_options: dict | None = None  # {"include_usage": true} adds a last chunk with usage


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionBody,
    x_adlc_tenant: str = Header(..., min_length=1),
    x_adlc_project: str = Header(...),
    x_adlc_step_run: str = Header(...),
    x_adlc_call_index: int = Header(0),
    x_adlc_skill: str = Header("adhoc@0.0.0"),
    # Credits left when the edge admitted the run. Absent: no budget applies to this call.
    x_adlc_budget_left: Annotated[float | None, Header(allow_inf_nan=False)] = None,
):
    min_tier = Tier.SMALL if body.model == "auto" else Tier.parse(body.model)
    est_in = sum(len(str(m.get("content", ""))) for m in body.messages) // 4
    try:
        schema = requested_schema(body.response_format)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    budget_left = float("inf") if x_adlc_budget_left is None else x_adlc_budget_left
    try:
        policy = await _policies.get(x_adlc_tenant, budget_left)
        endpoints = await _registry.for_tenant(x_adlc_tenant)
    except RoutingDataError as e:
        log.exception("cannot route for tenant %s", x_adlc_tenant)
        raise HTTPException(status_code=503, detail=str(e)) from e
    call = (
        CallContext(
            x_adlc_tenant, x_adlc_project, x_adlc_step_run, x_adlc_call_index, x_adlc_skill
        ),
        RouteRequest(x_adlc_tenant, x_adlc_skill, min_tier, est_in, body.max_tokens),
        policy,
        endpoints,
        ChatRequest(body.messages, body.max_tokens, schema, body.temperature),
    )
    try:
        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage"))
            return _GatewayStreamingResponse(await gateway.stream(*call), include_usage)
        result = await gateway.call(*call)
    except NoRouteError as e:
        raise HTTPException(status_code=422, detail=f"no route: {e}") from e
    except ProviderError as e:
        raise HTTPException(status_code=_http_status(e), detail=scrub(str(e))) from e
    if result.schema_error:
        raise HTTPException(
            status_code=502, detail=f"output does not match the schema: {result.schema_error}"
        )
    r = result.response
    return {
        "object": "chat.completion",
        "model": result.decision.endpoint.id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": r.content},
                "finish_reason": r.finish_reason,
            }
        ],
        "usage": _usage(r),
        "adlc": _adlc(result.decision),
    }


class _GatewayStreamingResponse(StreamingResponse):
    """Server-sent events in the OpenAI chunk format."""

    def __init__(self, stream: GatewayStream, include_usage: bool):
        super().__init__(
            _sse(stream, include_usage),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # When the client disconnects Starlette drops the body iterator without closing it.
            await self._stream.aclose()


async def _sse(stream: GatewayStream, include_usage: bool) -> AsyncIterator[str]:
    base = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": stream.decision.endpoint.id,
    }

    def chunk(delta: dict[str, Any], finish_reason: str | None = None, **more: Any) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return _event({**base, "choices": [choice], **more})

    yield chunk({"role": "assistant", "content": ""}, adlc=_adlc(stream.decision))
    try:
        async for d in stream:
            yield chunk({"content": d.content} if d.content else {}, d.finish_reason)
    except (ProviderError, SchemaMismatchError) as e:
        # The 200 is already sent, so the error goes in the stream, and there is no [DONE].
        log.warning("stream failed: %s", e)
        if isinstance(e, SchemaMismatchError):
            code, message = 502, f"output does not match the schema: {e}"
        else:
            code, message = _http_status(e), str(e)
        yield _event({"error": {"message": scrub(message), "code": code}})
        return
    if include_usage:
        yield _event({**base, "choices": [], "usage": _usage(stream.response)})
    yield "data: [DONE]\n\n"


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n"


def _http_status(e: ProviderError) -> int:
    """What our caller sees: its own mistakes and rate limits as they are, the rest as ours."""
    if e.timeout:
        return 504
    if e.status is not None and (e.bad_request or e.status == 429):
        return e.status
    return 502


def _usage(r: ChatResponse) -> dict[str, Any]:
    return {
        "prompt_tokens": r.tokens_in,
        "completion_tokens": r.tokens_out,
        "total_tokens": r.tokens_in + r.tokens_out,
        "prompt_tokens_details": {"cached_tokens": r.tokens_cached},
    }


def _adlc(decision: RouteDecision) -> dict[str, str]:
    return {"tier": decision.tier.label(), "router_reason": decision.reason_text}


@app.get("/healthz")
def healthz():
    return {"ok": True}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
