"""Gateway over HTTP: streaming, structured output, retries, and one usage event per call.

The provider is a stand-in served through httpx.MockTransport, so the real adapter runs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from adlc.common.events import InMemorySink, ModelCallUsage
from adlc.model.adapters.base import (
    ChatRequest,
    OpenAICompatibleAdapter,
    ProviderError,
    _parse_usage,
)
from adlc.model.autorouter.circuit_breaker import CircuitBreaker
from adlc.model.autorouter.router import RouteRequest, TenantModelPolicy
from adlc.model.gateway import app as app_module
from adlc.model.gateway.registry import RoutingDataError
from adlc.model.gateway.schema import requested_schema, schema_error
from adlc.model.gateway.service import CallContext
from adlc.model.tiers import ModelEndpoint, Tier

HEADERS = {"x-adlc-tenant": "t_acme", "x-adlc-project": "p", "x-adlc-step-run": "step_1"}
USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 7,
    "prompt_tokens_details": {"cached_tokens": 64},
}
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
FORMAT = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}

RealClient = httpx.AsyncClient


def completion(content: str, usage: dict[str, Any] | None = USAGE) -> httpx.Response:
    choice = {"message": {"content": content}, "finish_reason": "stop"}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


def sse(*chunks: dict[str, Any] | str) -> bytes:
    lines = [c if isinstance(c, str) else json.dumps(c) for c in chunks]
    return "".join(f"data: {line}\n\n" for line in lines).encode()


def piece(content: str = "", finish: str | None = None) -> dict[str, Any]:
    return {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}


def streamed(*parts: str) -> httpx.Response:
    chunks = [piece(p) for p in parts]
    tail = {"choices": [], "usage": USAGE}
    return httpx.Response(200, content=sse(*chunks, piece(finish="stop"), tail, "[DONE]"))


@dataclass
class Provider:
    reply: Callable[[int], httpx.Response] = lambda _: completion("hi")
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return self.reply(len(self.requests))


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Provider:
    p = Provider()
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: RealClient(transport=httpx.MockTransport(p), **kw)
    )
    monkeypatch.setattr(app_module.gateway, "backoff_s", 0)
    return p


@pytest.fixture
def sink(monkeypatch: pytest.MonkeyPatch) -> InMemorySink:
    sink = InMemorySink()
    monkeypatch.setattr(app_module.gateway, "sink", sink)
    monkeypatch.setattr(app_module.gateway.router, "breaker", CircuitBreaker())
    return sink


@dataclass
class Routing:
    """Stands in for Postgres (tests/test_registry.py covers the real lookups)."""

    endpoints: list[ModelEndpoint]
    error: Exception | None = None

    async def for_tenant(self, tenant_id: str) -> list[ModelEndpoint]:
        if self.error:
            raise self.error
        return self.endpoints

    async def get(self, tenant_id: str, budget_credits_left: float) -> TenantModelPolicy:
        return TenantModelPolicy(["hosted:*"], "us", budget_credits_left)

    def start(self) -> None: ...

    async def stop(self) -> None: ...


@pytest.fixture(autouse=True)
def routing(monkeypatch: pytest.MonkeyPatch, hosted_endpoints: list[ModelEndpoint]) -> Routing:
    r = Routing(hosted_endpoints)
    for name in ("_registry", "_policies", "_changes"):
        monkeypatch.setattr(app_module, name, r)
    return r


@pytest.fixture
def client(provider: Provider, sink: InMemorySink) -> Iterator[TestClient]:
    with TestClient(app_module.app) as c:
        yield c


def post(client: TestClient, **body: Any) -> httpx.Response:
    messages = [{"role": "user", "content": "hello"}]
    return client.post("/v1/chat/completions", headers=HEADERS, json={"messages": messages, **body})


def events(r: httpx.Response) -> list[Any]:
    payloads = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


def one_event(sink: InMemorySink) -> ModelCallUsage:
    [event] = sink.events
    assert isinstance(event, ModelCallUsage)
    assert app_module.gateway.signer.verify(event, app_module.gateway.signer.public_key)
    return event


def counts(e: ModelCallUsage) -> tuple[int, int, int]:
    return e.tokens.in_, e.tokens.cached, e.tokens.out


# --- routing data --------------------------------------------------------------------------------


@pytest.mark.parametrize("left,status", [("5", 200), ("0", 422), ("-1", 422), ("nan", 422)])
def test_budget_left_from_the_edge(
    client: TestClient, provider: Provider, left: str, status: int
) -> None:
    body = {"messages": [{"role": "user", "content": "hello"}]}
    headers = {**HEADERS, "x-adlc-budget-left": left}
    assert client.post("/v1/chat/completions", headers=headers, json=body).status_code == status
    assert len(provider.requests) == (1 if status == 200 else 0)


def test_no_routing_data_is_unavailable(
    client: TestClient, provider: Provider, routing: Routing
) -> None:
    routing.error = RoutingDataError("cannot read routing data from Postgres")
    assert post(client).status_code == 503
    assert provider.requests == []


# --- plain calls ---------------------------------------------------------------------------------


def test_call_meters_provider_counts_with_cache(client: TestClient, sink: InMemorySink) -> None:
    r = post(client)
    assert r.json()["choices"][0]["message"]["content"] == "hi"
    assert r.json()["usage"]["prompt_tokens_details"] == {"cached_tokens": 64}
    assert counts(one_event(sink)) == (100, 64, 7)


@pytest.mark.parametrize(
    ("usage", "cached"),
    [
        ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 8}}, 8),
        ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": None}}, 0),
        ({"prompt_tokens": 10, "prompt_tokens_details": None}, 0),
        ({"prompt_tokens": 10, "prompt_cache_hit_tokens": 6}, 6),
        ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 99}}, 10),
    ],
)
def test_cached_token_shapes(usage: dict[str, Any], cached: int) -> None:
    parsed = _parse_usage(usage)
    assert parsed is not None and parsed.tokens_cached == cached


def test_missing_usage_is_counted_not_billed_as_zero(
    client: TestClient, provider: Provider, sink: InMemorySink
) -> None:
    provider.reply = lambda _: completion("a few words of output", usage=None)
    assert post(client).status_code == 200
    tokens_in, cached, out = counts(one_event(sink))
    assert tokens_in > 0 and out > 0 and cached == 0


# --- retries -------------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("status", "attempts", "seen"),
    [(400, 1, 400), (401, 1, 502), (404, 1, 502), (422, 1, 422), (429, 1, 429),
     (500, 3, 502), (503, 3, 502)],
)  # fmt: skip
def test_only_5xx_is_retried(
    client: TestClient, provider: Provider, sink: InMemorySink,
    status: int, attempts: int, seen: int, stream: bool,
) -> None:  # fmt: skip
    provider.reply = lambda _: httpx.Response(status, json={"error": {"message": "too long"}})
    r = post(client, stream=stream)
    assert r.status_code == seen and "too long" in r.json()["detail"]
    assert len(provider.requests) == attempts
    assert sink.events == []


@pytest.mark.parametrize("stream", [False, True])
def test_timeout_is_retried_and_metered_once(
    client: TestClient, provider: Provider, sink: InMemorySink, stream: bool
) -> None:
    def reply(n: int) -> httpx.Response:
        if n < 3:
            raise httpx.ReadTimeout("slow")
        return streamed("hi") if stream else completion("hi")

    provider.reply = reply
    assert post(client, stream=stream).status_code == 200
    assert len(provider.requests) == 3
    assert counts(one_event(sink)) == (100, 64, 7)


def test_timeout_on_every_try_is_504(client: TestClient, provider: Provider) -> None:
    def reply(_: int) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    provider.reply = reply
    assert post(client).status_code == 504
    assert len(provider.requests) == 3


def test_bad_requests_do_not_open_the_circuit(client: TestClient, provider: Provider) -> None:
    provider.reply = lambda _: httpx.Response(400, json={"error": {"message": "too long"}})
    for _ in range(25):
        post(client)
    assert not app_module.gateway.router.breaker.is_open("hosted/small")


# --- streaming -----------------------------------------------------------------------------------


def test_stream_end_to_end(client: TestClient, provider: Provider, sink: InMemorySink) -> None:
    provider.reply = lambda _: streamed("Hel", "lo")
    r = post(client, stream=True, stream_options={"include_usage": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    *chunks, usage, done = events(r)
    assert done == "[DONE]"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "Hello"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 64
    assert provider.requests[0]["stream_options"] == {"include_usage": True}
    assert counts(one_event(sink)) == (100, 64, 7)


def test_stream_that_fails_half_way_reports_and_meters(
    client: TestClient, provider: Provider, sink: InMemorySink
) -> None:
    provider.reply = lambda _: httpx.Response(
        200, content=sse(piece("some text"), {"error": {"message": "engine died"}})
    )
    got = events(post(client, stream=True))
    assert "engine died" in got[-1]["error"]["message"]  # and no [DONE]
    assert len(provider.requests) == 1  # text already sent, so no retry
    assert one_event(sink).tokens.out > 0


def test_truncated_stream_is_an_error(client: TestClient, provider: Provider) -> None:
    provider.reply = lambda _: httpx.Response(200, content=sse(piece("some")))
    assert "ended early" in events(post(client, stream=True))[-1]["error"]["message"]


class EndlessBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            yield sse(piece("word "))
            await asyncio.sleep(0.001)

    async def aclose(self) -> None:
        self.closed = True


def test_client_disconnect_stops_the_provider_and_meters_once(
    provider: Provider, sink: InMemorySink
) -> None:
    body = EndlessBody()
    provider.reply = lambda _: httpx.Response(200, stream=body)

    async def run() -> None:
        payload = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
        gone = asyncio.Event()
        inbox = [{"type": "http.request", "body": json.dumps(payload).encode()}]

        async def receive() -> dict[str, Any]:
            if inbox:
                return inbox.pop()
            await gone.wait()
            return {"type": "http.disconnect"}

        sent = 0

        async def send(_: Any) -> None:
            nonlocal sent
            sent += 1
            if sent == 10:
                gone.set()

        scope = {
            "type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"",
            "headers": [(b"content-type", b"application/json"),
                        *((k.encode(), v.encode()) for k, v in HEADERS.items())],
        }  # fmt: skip
        await asyncio.wait_for(app_module.app(scope, receive, send), 10)
        await app_module.gateway.drain()

    asyncio.run(run())
    assert body.closed
    assert one_event(sink).tokens.out > 0


def test_unread_stream_is_metered_on_close(
    provider: Provider, sink: InMemorySink, hosted_endpoints: list[ModelEndpoint]
) -> None:
    provider.reply = lambda _: streamed("Hel", "lo")

    async def run() -> None:
        stream = await app_module.gateway.stream(
            CallContext("t", "p", "s", 0, "x@1.0.0"),
            RouteRequest("t", "x@1.0.0", Tier.SMALL, 1, 1),
            TenantModelPolicy(["hosted:*"], "us", 1.0),
            hosted_endpoints,
            ChatRequest([{"role": "user", "content": "hello"}], 16),
        )
        await stream.aclose()
        await stream.aclose()

    asyncio.run(run())
    one_event(sink)


# --- structured output ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
def test_schema_reaches_the_provider(
    client: TestClient, provider: Provider, sink: InMemorySink, stream: bool
) -> None:
    provider.reply = lambda _: streamed('{"ok": ', "true}") if stream else completion('{"ok":true}')
    r = post(client, response_format=FORMAT, stream=stream)
    assert r.status_code == 200
    if stream:
        assert events(r)[-1] == "[DONE]"
    assert provider.requests[0]["response_format"]["json_schema"]["schema"] == SCHEMA


@pytest.mark.parametrize("output", ['{"ok": 1}', '{"ok": tr'])
def test_invalid_output_is_an_error_and_still_metered(
    client: TestClient, provider: Provider, sink: InMemorySink, output: str
) -> None:
    provider.reply = lambda _: completion(output)
    r = post(client, response_format=FORMAT)
    assert r.status_code == 502 and "schema" in r.json()["detail"]
    one_event(sink)


def test_invalid_streamed_output_has_no_finish_and_no_done(
    client: TestClient, provider: Provider, sink: InMemorySink
) -> None:
    provider.reply = lambda _: streamed('{"ok": 1}')
    got = events(post(client, response_format=FORMAT, stream=True))
    assert "schema" in got[-1]["error"]["message"]
    assert not any(c["choices"][0]["finish_reason"] for c in got[:-1])
    one_event(sink)


def test_schema_is_not_sent_to_an_endpoint_without_support(
    provider: Provider, hosted_endpoints: list[ModelEndpoint]
) -> None:
    [ep, *_] = hosted_endpoints
    req = ChatRequest([{"role": "user", "content": "x"}], 16, response_schema=SCHEMA)
    asyncio.run(OpenAICompatibleAdapter().complete(replace(ep, supports_json_schema=False), req))
    assert "response_format" not in provider.requests[0]


def test_bad_schema_is_refused_before_any_call(client: TestClient, provider: Provider) -> None:
    for spec in (None, {}, {"schema": {"type": "nonsense"}}):
        fmt = {"type": "json_schema", "json_schema": spec}
        assert post(client, response_format=fmt).status_code == 400
    assert provider.requests == []


def test_schema_helpers() -> None:
    assert requested_schema(None) is None
    assert requested_schema({"type": "json_object"}) is None
    assert schema_error(None, "not json") is None
    remote = {"$ref": "http://169.254.169.254/schema.json"}
    assert "unresolvable" in (schema_error(remote, "{}") or "")  # never fetched


def test_provider_error_classes() -> None:
    assert ProviderError("x", timeout=True).retryable
    assert not ProviderError("connection refused").retryable
