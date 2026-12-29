"""Token counting with the serving model's own tokenizer.

Every budget goes through this module: skill context budgets, the 1,500-token org profile
limit, retrieval caps and credit estimates. A wrong count means a wrong budget and a wrong
bill, so every caller must use these functions and nothing else.

Which tokenizer
---------------
Each function takes an optional `model`, the `ModelEndpoint.id` of the endpoint the text is
for (e.g. "hosted/coder-medium"). Without one, the Medium tier's tokenizer is used, because
decision record 0001 makes the Medium model's tokenizer the system's tokenizer.

`TOKENIZERS` maps endpoint ids to Hugging Face tokenizers, pinned to a commit. Each one is
downloaded once (into the Hugging Face cache) and loaded once per process. `ADLC_TOKENIZERS`
adds or overrides entries without a code change:

    ADLC_TOKENIZERS='{"hosted/coder-medium": "Qwen/Qwen3-Coder-30B-A3B-Instruct@<sha>",
                      "byo/acme-vllm": "/models/acme/tokenizer.json"}'

A value is `<hf repo>[@<revision>]` or a path to a `tokenizer.json`. Set `HF_HUB_OFFLINE=1`
to load from the cache only (e.g. in an air-gapped image that pre-fetched it).

Fallback
--------
An endpoint with no known tokenizer (typically BYO or a frontier vendor) uses the old
4-characters-per-token heuristic. That is logged once per endpoint, and `heuristic_uses()`
counts every call, so it can be exported as a metric. If a *known* tokenizer cannot be loaded,
dev logs an error and falls back. Staging and prod raise `TokenizerUnavailableError`, because
billing with the wrong counts is worse than failing.

TODO(P0-02): the Small/Medium/Large entries below follow the leading candidates in
evals/benchmark/config.yaml. When decision record 0001 picks the models, update them (and
`MEDIUM_ENDPOINT` if the id changes). Devstral ships only `tekken.json`, which `tokenizers`
cannot read; if it wins, point its entry at a converted `tokenizer.json`.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)

TRUNCATION_MARKER = "\n…[truncated]"


@dataclass(frozen=True)
class ChatFormat:
    """How a model's chat template frames messages, so prompt counts include the template's
    own tokens (the engine's `usage.prompt_tokens` counts them).

    `message` is applied to every message, with `{role}` and `{content}` substituted.
    `preamble` is text the template always emits first. `reply` primes the assistant turn
    (`add_generation_prompt=True`). `system_message` replaces `message` for system messages.
    """

    message: str
    reply: str
    preamble: str = ""
    system_message: str | None = None


CHATML = ChatFormat(
    message="<|im_start|>{role}\n{content}<|im_end|>\n",
    reply="<|im_start|>assistant\n",
)

# gpt-oss (Harmony). The template always emits a system block (with today's date) and turns
# the first system message into a developer message. NB: it drops any later system message;
# we still count those, so the estimate errs high, never low.
HARMONY = ChatFormat(
    preamble=(
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        "Knowledge cutoff: 2024-06\nCurrent date: 2026-01-01\n\nReasoning: medium\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every "
        "message.<|end|>"
    ),
    message="<|start|>{role}<|message|>{content}<|end|>",
    system_message="<|start|>developer<|message|># Instructions\n\n{content}\n\n<|end|>",
    reply="<|start|>assistant",
)


@dataclass(frozen=True)
class TokenizerSpec:
    source: str  # Hugging Face repo id, or a path to a tokenizer.json
    revision: str | None = None  # commit sha; pinned so counts (and bills) are reproducible
    chat: ChatFormat = CHATML

    @classmethod
    def parse(cls, value: str) -> TokenizerSpec:
        """`repo[@revision]` or a tokenizer.json path. A repo we already know keeps its chat
        format; anything else is assumed to use ChatML, as most open models do."""
        source, _, revision = value.partition("@")
        known = _KNOWN_FORMATS.get(source)
        return cls(source, revision or None, known or CHATML)


QWEN3_CODER_30B = TokenizerSpec(
    "Qwen/Qwen3-Coder-30B-A3B-Instruct", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
)
QWEN25_CODER_7B = TokenizerSpec(
    "Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242"
)
GPT_OSS_120B = TokenizerSpec(
    "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", HARMONY
)
_KNOWN_FORMATS = {s.source: s.chat for s in (QWEN3_CODER_30B, QWEN25_CODER_7B, GPT_OSS_120B)}

MEDIUM_ENDPOINT = "hosted/coder-medium"

# Endpoint id -> tokenizer. Ids match model/gateway/registry.py.
TOKENIZERS: dict[str, TokenizerSpec] = {
    "hosted/small": QWEN25_CODER_7B,
    MEDIUM_ENDPOINT: QWEN3_CODER_30B,
    "hosted/coder-large": GPT_OSS_120B,
}


class TokenizerUnavailableError(RuntimeError):
    """A known tokenizer could not be loaded (outside dev, where we refuse to guess)."""


# --- public API ------------------------------------------------------------------------------


def count_tokens(text: str, model: str | None = None) -> int:
    """Tokens in `text` for the endpoint `model` (default: the Medium tier), with no chat
    template and no special tokens added."""
    if not text:
        return 0
    tok = _tokenizer(model)
    if tok is None:
        return _heuristic_count(text)
    return len(tok.encode(text, add_special_tokens=False))


def count_chat_tokens(messages: Iterable[Mapping[str, Any]], model: str | None = None) -> int:
    """Prompt tokens for a chat request, including the chat template's framing and the
    assistant reply primer. This is what the engine reports as `usage.prompt_tokens`."""
    msgs = list(messages)
    if not msgs:
        return 0
    tok = _tokenizer(model)
    if tok is None:
        # Unknown template: content plus ChatML framing is the usual shape.
        return _heuristic_count(_render(msgs, CHATML))
    spec = _spec(model)
    text = _render(msgs, spec.chat if spec else CHATML)
    return len(tok.encode(text, add_special_tokens=False))


def truncate_to_tokens(text: str, max_tokens: int, model: str | None = None) -> str:
    """`text` cut on a token boundary so that it, plus TRUNCATION_MARKER, fits in
    `max_tokens`. Returned unchanged when it already fits; "" when not even the marker fits."""
    tok = _tokenizer(model)
    if tok is None:
        if _heuristic_count(text) <= max_tokens:
            return text
        return text[: max(0, max_tokens * 4 - 16)] + TRUNCATION_MARKER
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= max_tokens:
        return text
    k = max_tokens - len(tok.encode(TRUNCATION_MARKER, add_special_tokens=False))
    # Re-encoding the joined string can merge across the cut, so check and step back.
    while k > 0:
        head = tok.decode(ids[:k], skip_special_tokens=False).rstrip("\ufffd")  # split UTF-8
        out = head + TRUNCATION_MARKER
        if len(tok.encode(out, add_special_tokens=False)) <= max_tokens:
            return out
        k -= 1
    return ""


def register_tokenizer(model: str, spec: TokenizerSpec | str) -> None:
    """Add or replace the tokenizer for an endpoint id at runtime (e.g. a BYO endpoint whose
    owner named its tokenizer, or a benchmark model label)."""
    with _lock:
        _overrides[model] = TokenizerSpec.parse(spec) if isinstance(spec, str) else spec
        _loaded.pop(model, None)


def has_tokenizer(model: str | None = None) -> bool:
    """Whether `model` gets real counts (False means the heuristic is in use)."""
    return _tokenizer(model) is not None


def heuristic_uses() -> dict[str, int]:
    """Calls that fell back to the heuristic, per endpoint id, since the process started."""
    return dict(_heuristic_calls)


def reset_cache() -> None:
    """Forget loaded tokenizers, runtime registrations and fallback counts (for tests)."""
    with _lock:
        _loaded.clear()
        _overrides.clear()
        _warned.clear()
        _heuristic_calls.clear()
        _env_specs.cache_clear()


# --- internals -------------------------------------------------------------------------------

_lock = threading.Lock()
_loaded: dict[str, Any] = {}  # endpoint id -> CompiledTokenizer, or None for heuristic
_by_source: dict[tuple[str, str | None], Any] = {}  # share one tokenizer across endpoint ids
_overrides: dict[str, TokenizerSpec] = {}
_warned: set[str] = set()
_heuristic_calls: Counter[str] = Counter()


def _heuristic_count(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _render(messages: list[Mapping[str, Any]], fmt: ChatFormat) -> str:
    parts = [fmt.preamble]
    seen_system = False
    for m in messages:
        role, content = str(m.get("role", "user")), str(m.get("content") or "")
        if role == "system" and fmt.system_message and not seen_system:
            parts.append(fmt.system_message.format(content=content))
            seen_system = True
        else:
            parts.append(fmt.message.format(role=role, content=content))
    parts.append(fmt.reply)
    return "".join(parts)


def _key(model: str | None) -> str:
    return model or MEDIUM_ENDPOINT


def _spec(model: str | None) -> TokenizerSpec | None:
    key = _key(model)
    return _overrides.get(key) or _env_specs().get(key) or TOKENIZERS.get(key)


@lru_cache(maxsize=1)
def _env_specs() -> dict[str, TokenizerSpec]:
    """ADLC_TOKENIZERS, read once."""
    from adlc.common.config import get_settings  # lazy: config imports nothing from here

    return {k: TokenizerSpec.parse(v) for k, v in get_settings().tokenizers.items()}


def _tokenizer(model: str | None) -> Any:
    """The compiled tokenizer for `model`, or None to use the heuristic. Hot path: one dict
    lookup once loaded."""
    key = _key(model)
    try:
        tok = _loaded[key]
    except KeyError:
        with _lock:
            if key not in _loaded:
                _loaded[key] = _load(key)
            tok = _loaded[key]
    if tok is None:
        _heuristic_calls[key] += 1
    return tok


def _load(key: str) -> Any:
    spec = _spec(key)
    if spec is None:
        _warn_once(key, "no tokenizer is known for %s; token counts use the 4-chars heuristic")
        return None
    cache_key = (spec.source, spec.revision)
    if cache_key in _by_source:
        return _by_source[cache_key]
    try:
        from tokenizers import Tokenizer

        if os.path.isfile(spec.source):
            raw = Tokenizer.from_file(spec.source)
        else:
            raw = Tokenizer.from_pretrained(spec.source, revision=spec.revision or "main")
        tok = raw.compile()
    except Exception as e:
        from adlc.common.config import get_settings

        if not get_settings().is_dev:
            raise TokenizerUnavailableError(
                f"cannot load tokenizer {spec.source}@{spec.revision} for {key}: {e}"
            ) from e
        log.error(
            "cannot load tokenizer %s for %s (%s); falling back to the 4-chars heuristic",
            spec.source,
            key,
            e,
        )
        _warned.add(key)
        return None
    _by_source[cache_key] = tok
    log.info("tokenizer for %s: %s@%s", key, spec.source, spec.revision or "main")
    return tok


def _warn_once(key: str, msg: str) -> None:
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, key)
