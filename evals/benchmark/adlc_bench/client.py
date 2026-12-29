"""A small OpenAI-compatible chat client that records tokens, latency and retries.

It talks to vLLM, SGLang and any vendor with an OpenAI-compatible /chat/completions endpoint.
Two built-in pseudo-models need no server: `oracle` replies with each task's reference answer
and `null` replies with nothing. `make benchmark-validate` uses them to check the eval set.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from adlc.common.tokens import count_chat_tokens, count_tokens, register_tokenizer

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class ModelConfig:
    name: str  # label in the results, e.g. "qwen3-coder-30b-a3b"
    tier: str  # small | medium | large | frontier
    model: str  # the `model` field sent to the endpoint
    base_url: str = ""  # ends in /v1
    api_key_env: str | None = None  # name of the env var holding the key; never the key itself
    hf_id: str | None = None  # Hugging Face id, for the licence check and the tokenizer
    temperature: float = 0.0
    max_tokens: dict[str, int] = field(default_factory=dict)  # per category
    concurrency: int = 4
    extra: dict[str, Any] = field(default_factory=dict)  # merged into the request body
    price_in: float | None = None  # USD per 1M tokens; frontier list price
    price_out: float | None = None
    price_cached_in: float | None = None
    engine: str | None = None  # vllm | sglang, for self-hosted models
    provider: str = "openai"  # openai (any OpenAI-compatible endpoint) | anthropic
    gpus: int = 1  # GPUs one replica needs, for serving and cost
    max_model_len: int = 65536  # context length serve.sh starts the engine with

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"model {d.get('name')}: unknown keys {sorted(unknown)}")
        return cls(**d)

    @property
    def is_builtin(self) -> bool:
        return self.model in ("oracle", "null")


@dataclass
class Completion:
    content: str
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    latency_s: float
    retries: int
    usage_estimated: bool = False
    # Our own count of the prompt (adlc.common.tokens), to check against tokens_in.
    tokens_in_counted: int | None = None


class ModelCallError(RuntimeError):
    def __init__(self, message: str, retries: int):
        super().__init__(message)
        self.retries = retries


class ChatClient:
    def __init__(
        self,
        cfg: ModelConfig,
        *,
        max_retries: int = 4,
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ):
        self.cfg = cfg
        self.max_retries = max_retries
        self.sleep = sleep
        if cfg.hf_id:
            register_tokenizer(cfg.name, cfg.hf_id)
        headers = {}
        if cfg.api_key_env:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise RuntimeError(f"model {cfg.name}: set ${cfg.api_key_env}")
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def complete(self, messages: list[dict[str, Any]], max_tokens: int) -> Completion:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.cfg.temperature,
            **self.cfg.extra,
        }
        retries = 0
        start = time.perf_counter()
        while True:
            try:
                r = await self._http.post("/chat/completions", json=body)
                if r.status_code in RETRY_STATUS and retries < self.max_retries:
                    raise _Retryable(f"HTTP {r.status_code}")
                if r.status_code >= 400:
                    raise ModelCallError(f"HTTP {r.status_code}: {r.text[:300]}", retries)
                data = r.json()
                break
            except (_Retryable, httpx.TransportError, json.JSONDecodeError) as e:
                if retries >= self.max_retries:
                    raise ModelCallError(f"gave up after {retries} retries: {e}", retries) from e
                retries += 1
                await self.sleep(min(60.0, 2.0**retries) * (0.5 + random.random() / 2))
        latency = time.perf_counter() - start
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        usage = data.get("usage") or {}
        estimated = "prompt_tokens" not in usage or "completion_tokens" not in usage
        counted_in = count_chat_tokens(messages, self.cfg.name)
        tokens_in = usage.get("prompt_tokens")
        if tokens_in is None:
            tokens_in = counted_in
        tokens_out = usage.get("completion_tokens")
        if tokens_out is None:
            tokens_out = count_tokens(content, self.cfg.name)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return Completion(
            content, tokens_in, cached, tokens_out, latency, retries, estimated, counted_in
        )


class _Retryable(Exception):
    pass


class AnthropicClient:
    """The frontier reference through the official Anthropic SDK (`pip install -e '.[bench]'`).

    Claude is called natively rather than through an OpenAI-compatible shim. Server-side
    refusal fallbacks are deliberately off: a fallback would answer with another model and
    contaminate the reference. A refusal is recorded as an empty reply, so the task fails.
    Effort comes from `extra.effort` (default "high"); sampling parameters are not sent
    because current Claude models reject them.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        max_retries: int = 4,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ):
        import anthropic

        self._anthropic = anthropic
        self.cfg = cfg
        self.max_retries = max_retries
        self.sleep = sleep
        key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
        # SDK retries off: we retry ourselves so the count lands in the results.
        self._client = anthropic.AsyncAnthropic(api_key=key, max_retries=0)

    async def aclose(self) -> None:
        await self._client.close()

    async def complete(self, messages: list[dict[str, Any]], max_tokens: int) -> Completion:
        a = self._anthropic
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [m for m in messages if m["role"] != "system"]
        effort = self.cfg.extra.get("effort", "high")
        retries = 0
        start = time.perf_counter()
        while True:
            try:
                resp = await self._client.messages.create(
                    model=self.cfg.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=convo,
                    output_config={"effort": effort},
                )
                break
            except a.RateLimitError as e:
                err: Exception = e
            except a.APIStatusError as e:
                if e.status_code < 500:
                    raise ModelCallError(f"HTTP {e.status_code}: {e.message}", retries) from e
                err = e
            except a.APIConnectionError as e:
                err = e
            if retries >= self.max_retries:
                raise ModelCallError(f"gave up after {retries} retries: {err}", retries) from err
            retries += 1
            await self.sleep(min(60.0, 2.0**retries) * (0.5 + random.random() / 2))
        latency = time.perf_counter() - start
        text = ""
        if resp.stop_reason != "refusal":
            text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        cached = u.cache_read_input_tokens or 0
        tokens_in = u.input_tokens + cached + (u.cache_creation_input_tokens or 0)
        return Completion(text, tokens_in, cached, u.output_tokens, latency, retries)


def make_client(cfg: ModelConfig) -> ChatClient | AnthropicClient:
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    return ChatClient(cfg)
