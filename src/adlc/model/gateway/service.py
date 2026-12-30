"""Model gateway core: the only path to a model. Routes, retries, meters.

Decision (Phase 1 load test): start on LiteLLM for provider breadth, but own routing and metering
here. `ProviderAdapter` can wrap litellm.acompletion without changing callers.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from adlc.common.events import EventSigner, EventSink, ModelCallUsage, TokenCounts
from adlc.common.tokens import count_chat_tokens, count_tokens
from adlc.model.adapters.base import (
    ChatDelta,
    ChatRequest,
    ChatResponse,
    ProviderAdapter,
    ProviderError,
)
from adlc.model.autorouter.router import (
    Autorouter,
    RouteDecision,
    RouteRequest,
    TenantModelPolicy,
)
from adlc.model.gateway.schema import schema_error
from adlc.model.tiers import ModelEndpoint

log = logging.getLogger(__name__)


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
    # Why the output does not match the requested schema; None if it does, or none was asked for.
    # Not raised: the call is metered either way, and the skills engine repairs from the output.
    schema_error: str | None = None


class SchemaMismatchError(RuntimeError):
    """A streamed output, once complete, does not match the requested schema."""


class ModelGateway:
    def __init__(
        self,
        router: Autorouter,
        adapters: dict[str, ProviderAdapter],  # keyed by ModelEndpoint.provider
        sink: EventSink,
        signer: EventSigner,
        max_retries: int = 2,
        backoff_s: float = 0.2,  # doubles with each retry, up to 2 s
    ):
        self.router = router
        self.adapters = adapters
        self.sink = sink
        self.signer = signer
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._counting: set[asyncio.Task[None]] = set()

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
        resp = await self._with_retries(ep, lambda: adapter.complete(ep, chat))
        await self._meter(ctx, decision, chat, resp)
        return GatewayResult(resp, decision, schema_error(chat.response_schema, resp.content))

    async def stream(
        self,
        ctx: CallContext,
        route_req: RouteRequest,
        policy: TenantModelPolicy,
        endpoints: list[ModelEndpoint],
        chat: ChatRequest,
    ) -> GatewayStream:
        """Like `call`, streamed. Returns once the provider has sent its first piece, so routing
        errors, refusals and retries all happen before the caller commits to a response. From
        then on the call is metered, once, however the stream ends. The caller must iterate the
        result to the end or `aclose()` it."""
        decision = self.router.route(route_req, policy, endpoints)
        ep = decision.endpoint
        adapter = self.adapters[ep.provider]

        async def open_stream() -> tuple[ChatDelta, AsyncGenerator[ChatDelta]]:
            deltas = adapter.stream(ep, chat)
            try:
                return await anext(deltas), deltas
            except StopAsyncIteration:
                raise ProviderError(f"{ep.id}: empty stream") from None

        first, rest = await self._with_retries(ep, open_stream)
        return GatewayStream(self, ctx, decision, chat, first, rest)

    async def drain(self) -> None:
        """Wait for usage events still being counted. Call before closing the sink."""
        while self._counting:
            await asyncio.gather(*self._counting, return_exceptions=True)

    async def _with_retries[T](self, ep: ModelEndpoint, attempt: Callable[[], Awaitable[T]]) -> T:
        tries = 0
        while True:
            try:
                result = await attempt()
            except ProviderError as exc:
                if not exc.bad_request:  # a caller's bad request must not open the circuit
                    self.router.breaker.record(ep.id, ok=False)
                if not exc.retryable or tries >= self.max_retries:
                    raise
                await asyncio.sleep(min(self.backoff_s * 2**tries, 2.0))
                tries += 1
            else:
                self.router.breaker.record(ep.id, ok=True)
                return result

    def _meter(
        self, ctx: CallContext, decision: RouteDecision, chat: ChatRequest, resp: ChatResponse
    ) -> Awaitable[None]:
        """Emit the call's usage event. With counts from the provider that has happened when this
        returns. Without them (no usage in the response, or a stream cut short) the tokens are
        counted here in a task that runs even if nobody awaits the result."""
        if resp.usage_reported:
            self._emit(ctx, decision, resp)
            done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            done.set_result(None)
            return done
        task = asyncio.create_task(self._count_and_emit(ctx, decision, chat, resp))
        self._counting.add(task)
        task.add_done_callback(self._counting.discard)
        return asyncio.shield(task)

    async def _count_and_emit(
        self, ctx: CallContext, decision: RouteDecision, chat: ChatRequest, resp: ChatResponse
    ) -> None:
        model = decision.endpoint.id
        log.warning("no usage from %s; counting tokens for %s", model, ctx.step_run_id)
        try:
            # In a thread: the first use of a tokenizer loads it.
            resp.tokens_in, resp.tokens_out = await asyncio.to_thread(
                lambda: (count_chat_tokens(chat.messages, model), count_tokens(resp.content, model))
            )
        except Exception:  # an approximate event is better than an unbilled call
            log.exception("cannot count tokens for %s; using 4 characters per token", model)
            resp.tokens_in = sum(len(str(m.get("content") or "")) for m in chat.messages) // 4
            resp.tokens_out = len(resp.content) // 4
        self._emit(ctx, decision, resp)

    def _emit(self, ctx: CallContext, decision: RouteDecision, resp: ChatResponse) -> None:
        ep = decision.endpoint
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


class GatewayStream:
    """A streamed call: iterate for the pieces. Its usage event is emitted when the stream ends,
    whether it completes, fails half-way or is abandoned (`aclose`), and exactly once.

    The piece carrying `finish_reason` is held back until the event is emitted and the output has
    passed its schema, so a caller that has seen it knows both are done. Raises ProviderError if
    the provider fails and SchemaMismatchError if the output is wrong.
    """

    def __init__(
        self,
        gateway: ModelGateway,
        ctx: CallContext,
        decision: RouteDecision,
        chat: ChatRequest,
        first: ChatDelta,
        rest: AsyncGenerator[ChatDelta],
    ):
        self.decision = decision
        self.response = ChatResponse("", 0, 0, 0, usage_reported=False)
        self._gateway = gateway
        self._ctx = ctx
        self._chat = chat
        self._first = first
        self._rest = rest
        self._parts: list[str] = []
        self._metered = False

    async def __aiter__(self) -> AsyncIterator[ChatDelta]:
        try:
            delta: ChatDelta | None = self._first
            while delta is not None:
                self._absorb(delta)
                if delta.content:
                    yield ChatDelta(delta.content)
                delta = await anext(self._rest, None)
        except ProviderError:
            self._gateway.router.breaker.record(self.decision.endpoint.id, ok=False)
            raise
        finally:
            await self.aclose()
        if error := schema_error(self._chat.response_schema, self.response.content):
            raise SchemaMismatchError(error)
        yield ChatDelta(finish_reason=self.response.finish_reason)

    async def aclose(self) -> None:
        """Stop the provider and meter what was received. Safe to call more than once."""
        if not self._metered:
            self._metered = True
            self.response.content = "".join(self._parts)
            # Metered before anything is awaited, so cancellation cannot get in between.
            metered = self._gateway._meter(self._ctx, self.decision, self._chat, self.response)
            try:
                await self._rest.aclose()
            finally:
                await metered
        else:
            await self._rest.aclose()

    def _absorb(self, delta: ChatDelta) -> None:
        self._parts.append(delta.content)
        if delta.finish_reason:
            self.response.finish_reason = delta.finish_reason
        if delta.usage:
            self.response.tokens_in = delta.usage.tokens_in
            self.response.tokens_cached = delta.usage.tokens_cached
            self.response.tokens_out = delta.usage.tokens_out
            self.response.usage_reported = True
