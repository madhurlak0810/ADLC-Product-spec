"""Model gateway core: the only path to a model. Routes, retries, meters.

Decision (Phase 1 load test): start on LiteLLM for provider breadth, but own routing and metering
here. `ProviderAdapter` can wrap litellm.acompletion without changing callers.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from adlc.common.events import EventSigner, EventSink, ModelCallUsage, TokenCounts
from adlc.model.adapters.base import ChatRequest, ChatResponse, ProviderAdapter
from adlc.model.autorouter.router import (
    Autorouter,
    RouteDecision,
    RouteRequest,
    TenantModelPolicy,
)
from adlc.model.tiers import ModelEndpoint


@dataclass
class CallContext:
    tenant_id: str
    project_id: str
    step_run_id: str
    call_index: int
    skill: str  # "adlc-spec@1.3.0"


@dataclass
class GatewayResult:
    response: ChatResponse
    decision: RouteDecision


class ModelGateway:
    def __init__(
        self,
        router: Autorouter,
        adapters: dict[str, ProviderAdapter],  # keyed by ModelEndpoint.provider
        sink: EventSink,
        signer: EventSigner,
        max_retries: int = 2,
    ):
        self.router = router
        self.adapters = adapters
        self.sink = sink
        self.signer = signer
        self.max_retries = max_retries

    async def call(
        self,
        ctx: CallContext,
        route_req: RouteRequest,
        policy: TenantModelPolicy,
        endpoints: list[ModelEndpoint],
        chat: ChatRequest,
    ) -> GatewayResult:
        decision = self.router.route(route_req, policy, endpoints)
        ep = decision.endpoint
        adapter = self.adapters[ep.provider]

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await adapter.complete(ep, chat)
                self.router.breaker.record(ep.id, ok=True)
                break
            except Exception as exc:  # noqa: BLE001 - provider errors are heterogeneous
                last_exc = exc
                self.router.breaker.record(ep.id, ok=False)
                await asyncio.sleep(min(0.2 * 2**attempt, 2.0))
        else:
            raise RuntimeError(f"gateway: {ep.id} failed after retries") from last_exc

        self._emit(ctx, ep, decision, resp)
        return GatewayResult(response=resp, decision=decision)

    def _emit(
        self, ctx: CallContext, ep: ModelEndpoint, decision: RouteDecision, resp: ChatResponse
    ) -> None:
        event = ModelCallUsage(
            idempotency_key=f"{ctx.step_run_id}:call_{ctx.call_index}",
            tenant_id=ctx.tenant_id,
            project_id=ctx.project_id,
            step_run_id=ctx.step_run_id,
            skill=ctx.skill,
            model=ep.id,
            tier=decision.tier.label(),
            byo=ep.provider == "byo",
            tokens=TokenCounts(
                **{"in": resp.tokens_in}, cached=resp.tokens_cached, out=resp.tokens_out
            ),
        )
        self.sink.emit(self.signer.sign(event))
