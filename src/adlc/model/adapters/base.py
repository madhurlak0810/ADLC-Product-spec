"""Provider adapters behind the gateway. Everything speaks the OpenAI chat-completions shape."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

from adlc.model.tiers import ModelEndpoint


@dataclass
class ChatRequest:
    messages: list[dict[str, Any]]
    max_tokens: int
    response_schema: dict | None = None  # constrained decoding where the backend supports it
    temperature: float = 0.2
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    """Token counts as the provider reported them. `tokens_in` includes `tokens_cached`."""

    tokens_in: int
    tokens_cached: int
    tokens_out: int


@dataclass
class ChatResponse:
    content: str
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    raw: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = "stop"
    usage_reported: bool = True  # False: the provider sent no usage and the counts are 0


@dataclass
class ChatDelta:
    """One piece of a streamed response. `usage` arrives once, on or after the last piece."""

    content: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


class ProviderError(RuntimeError):
    """A provider call failed. `status` is the HTTP status, or None if there was none."""

    def __init__(self, message: str, *, status: int | None = None, timeout: bool = False):
        super().__init__(message)
        self.status = status
        self.timeout = timeout

    @property
    def retryable(self) -> bool:
        """Only timeouts and 5xx. A 4xx fails the same way every time."""
        return self.timeout or (self.status is not None and self.status >= 500)

    @property
    def bad_request(self) -> bool:
        """The request itself was refused (malformed, context too long); the endpoint is fine."""
        return self.status in (400, 413, 422)


class ProviderAdapter(Protocol):
    """Both methods raise ProviderError when the provider fails."""

    async def complete(self, endpoint: ModelEndpoint, req: ChatRequest) -> ChatResponse: ...

    def stream(self, endpoint: ModelEndpoint, req: ChatRequest) -> AsyncGenerator[ChatDelta]: ...


class SecretResolver(Protocol):
    """Vault-backed. Keys are injected at call time and never logged."""

    async def get(self, path: str) -> str: ...


class OpenAICompatibleAdapter:
    """Works for vLLM/SGLang (self-hosted), most BYO endpoints and many frontier vendors."""

    def __init__(
        self,
        secrets: SecretResolver | None = None,
        timeout_s: float = 120.0,
        api_key: SecretStr | None = None,
    ):
        """`api_key` is sent to every endpoint this adapter serves that has no Vault secret.
        Only for the dev case of the hosted tiers pointing at a hosted API
        (SELF_HOSTED_API_KEY); in the cluster the engines take no key."""
        self.secrets = secrets
        self.timeout_s = timeout_s
        self.api_key = api_key

    async def complete(self, endpoint: ModelEndpoint, req: ChatRequest) -> ChatResponse:
        headers = await self._headers(endpoint)
        with _provider_errors(endpoint):
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                r = await client.post(
                    f"{endpoint.base_url}/chat/completions",
                    json=self._body(endpoint, req),
                    headers=headers,
                )
                _check_status(endpoint, r)
                data = r.json()
            choice = data["choices"][0]
            usage = _parse_usage(data.get("usage"))
            counts = usage or Usage(0, 0, 0)
            return ChatResponse(
                content=choice["message"].get("content") or "",
                tokens_in=counts.tokens_in,
                tokens_cached=counts.tokens_cached,
                tokens_out=counts.tokens_out,
                raw=data,
                finish_reason=choice.get("finish_reason") or "stop",
                usage_reported=usage is not None,
            )

    async def stream(self, endpoint: ModelEndpoint, req: ChatRequest) -> AsyncGenerator[ChatDelta]:
        headers = await self._headers(endpoint)
        body = self._body(endpoint, req)
        # Without this the engine streams no token counts at all.
        body |= {"stream": True, "stream_options": {"include_usage": True}}
        complete = False
        with _provider_errors(endpoint):
            async with (
                httpx.AsyncClient(timeout=self.timeout_s) as client,
                client.stream(
                    "POST", f"{endpoint.base_url}/chat/completions", json=body, headers=headers
                ) as r,
            ):
                if r.is_error:
                    await r.aread()
                _check_status(endpoint, r)
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        complete = True
                        break
                    chunk = json.loads(payload)
                    if chunk.get("error"):
                        raise ProviderError(f"{endpoint.id}: {_error_text(chunk)}")
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = ChatDelta(
                        content=(choice.get("delta") or {}).get("content") or "",
                        finish_reason=choice.get("finish_reason"),
                        usage=_parse_usage(chunk.get("usage")),
                    )
                    complete = complete or delta.finish_reason is not None
                    yield delta
        if not complete:
            raise ProviderError(f"{endpoint.id}: stream ended early")

    async def _headers(self, endpoint: ModelEndpoint) -> dict[str, str]:
        if endpoint.vault_secret_path:
            if self.secrets:
                key = await self.secrets.get(endpoint.vault_secret_path)
                return {"Authorization": f"Bearer {key}"}
        elif self.api_key and self.api_key.get_secret_value():
            return {"Authorization": f"Bearer {self.api_key.get_secret_value()}"}
        return {}

    def _body(self, endpoint: ModelEndpoint, req: ChatRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": endpoint.model_name,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            **req.extra,
        }
        if req.response_schema is not None and endpoint.supports_json_schema:
            # vLLM/SGLang guided decoding; vendor adapters translate to their own field.
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": req.response_schema},
            }
        return body


@contextmanager
def _provider_errors(endpoint: ModelEndpoint) -> Iterator[None]:
    """Turn transport failures and malformed responses into ProviderError."""
    try:
        yield
    except httpx.TimeoutException as e:
        raise ProviderError(f"{endpoint.id}: {type(e).__name__}", timeout=True) from e
    except httpx.HTTPError as e:
        raise ProviderError(f"{endpoint.id}: {type(e).__name__}: {e}") from e
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        raise ProviderError(f"{endpoint.id}: malformed response ({type(e).__name__})") from e


def _check_status(endpoint: ModelEndpoint, r: httpx.Response) -> None:
    if r.is_success:
        return
    try:
        text = _error_text(r.json())
    except ValueError:
        text = r.reason_phrase
    raise ProviderError(f"{endpoint.id}: {r.status_code} {text}", status=r.status_code)


def _error_text(data: Any) -> str:
    """The message of an OpenAI-style error body; vLLM also uses a flat `message`."""
    error = data.get("error", data) if isinstance(data, dict) else data
    message = error.get("message") if isinstance(error, dict) else error
    return str(message or "unknown error")[:500]


def _parse_usage(usage: dict[str, Any] | None) -> Usage | None:
    if not usage or usage.get("prompt_tokens") is None:
        return None
    tokens_in = int(usage["prompt_tokens"])
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")  # DeepSeek's name for it
    # Cached tokens are billed as a part of tokens_in, so they can never exceed it.
    return Usage(
        tokens_in, min(int(cached or 0), tokens_in), int(usage.get("completion_tokens") or 0)
    )


class FakeAdapter:
    """Deterministic adapter for tests and local dev without GPUs."""

    def __init__(self, responses: list[str] | None = None, fail_ids: set[str] | None = None):
        self.responses = list(responses or ['{"ok": true}'])
        self.fail_ids = fail_ids or set()
        self.calls: list[tuple[str, ChatRequest]] = []

    async def complete(self, endpoint: ModelEndpoint, req: ChatRequest) -> ChatResponse:
        self.calls.append((endpoint.id, req))
        if endpoint.id in self.fail_ids:
            raise ProviderError(f"provider error from {endpoint.id}", status=503)
        content = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        tin = sum(len(str(m.get("content", ""))) // 4 for m in req.messages)
        return ChatResponse(
            content, tokens_in=tin, tokens_cached=tin // 2, tokens_out=len(content) // 4
        )

    async def stream(self, endpoint: ModelEndpoint, req: ChatRequest) -> AsyncGenerator[ChatDelta]:
        r = await self.complete(endpoint, req)
        for i in range(0, len(r.content), 8):
            yield ChatDelta(r.content[i : i + 8])
        yield ChatDelta(finish_reason=r.finish_reason)
        yield ChatDelta(usage=Usage(r.tokens_in, r.tokens_cached, r.tokens_out))
