"""Provider adapters behind the gateway. Everything speaks the OpenAI chat-completions shape."""

from __future__ import annotations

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
class ChatResponse:
    content: str
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderAdapter(Protocol):
    async def complete(self, endpoint: ModelEndpoint, req: ChatRequest) -> ChatResponse: ...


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
        headers = {}
        if self.api_key and self.api_key.get_secret_value() and not endpoint.vault_secret_path:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        if endpoint.vault_secret_path and self.secrets:
            headers["Authorization"] = (
                f"Bearer {await self.secrets.get(endpoint.vault_secret_path)}"
            )
        body: dict[str, Any] = {
            "model": endpoint.model_name,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            **req.extra,
        }
        if req.response_schema:
            # vLLM/SGLang guided decoding; vendor adapters translate to their own field.
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": req.response_schema},
            }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            r = await client.post(
                f"{endpoint.base_url}/chat/completions", json=body, headers=headers
            )
            r.raise_for_status()
            data = r.json()
        usage = data.get("usage", {})
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return ChatResponse(
            content=data["choices"][0]["message"]["content"],
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_cached=cached,
            tokens_out=usage.get("completion_tokens", 0),
            raw=data,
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
            raise RuntimeError(f"provider error from {endpoint.id}")
        content = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        tin = sum(len(str(m.get("content", ""))) // 4 for m in req.messages)
        return ChatResponse(
            content, tokens_in=tin, tokens_cached=tin // 2, tokens_out=len(content) // 4
        )
