"""adlc.common.tokens: real tokenizer counts, token-boundary truncation, the BYO fallback.

The tokenizer tests need the Medium tokenizer, which is downloaded from the Hugging Face Hub
once and then read from its cache. Without network or cache they are skipped, unless
ADLC_REQUIRE_TOKENIZER=1 (as in CI), which turns that into a failure.
"""

from __future__ import annotations

import logging
import os
import time

import pytest

from adlc.common import tokens as T


@pytest.fixture(autouse=True)
def _fresh():
    T.reset_cache()
    yield
    T.reset_cache()


@pytest.fixture
def medium():
    try:
        tok = T._load(T.MEDIUM_ENDPOINT)
    except T.TokenizerUnavailableError as e:  # outside dev _load raises, not returns None
        tok, err = None, e
    else:
        err = None
    if tok is None:
        msg = f"Medium tokenizer unavailable ({err or 'see log'})"
        if os.environ.get("ADLC_REQUIRE_TOKENIZER"):
            pytest.fail(msg)
        pytest.skip(msg)
    T.reset_cache()
    return tok


# Python source from this repo: the kind of text budgets are mostly spent on.
def _corpus(root, min_chars: int) -> str:
    parts, n = [], 0
    for p in sorted((root / "src").rglob("*.py")):
        parts.append(p.read_text())
        n += len(parts[-1])
        if n >= min_chars:
            break
    return "\n".join(parts)


def test_counts_match_the_tokenizer(medium):
    text = "def count_tokens(text: str) -> int:\n    return len(text)  # naïve ✓\n"
    assert T.count_tokens(text) == len(medium.encode(text, add_special_tokens=False))
    assert T.count_tokens(text, T.MEDIUM_ENDPOINT) == T.count_tokens(text)
    assert T.count_tokens("") == 0
    assert T.has_tokenizer() and T.heuristic_uses() == {}


def test_counts_differ_from_the_heuristic_where_it_matters(medium):
    # The 4-chars rule is wrong both ways: whitespace runs and common words merge into few
    # tokens, while JSON punctuation and CJK take far more than one token per 4 characters.
    assert T.count_tokens(" " * 4000) < 4000 // 40
    assert T.count_tokens("internationalization " * 200) < 4200 // 8
    assert T.count_tokens('{"a": 1, "b": [1, 2, 3]}\n' * 100) > 2 * 2500 // 4
    assert T.count_tokens("事件驱动的架构" * 100) > 2 * 700 // 4


def test_chat_count_includes_template_framing(medium):
    msgs = [
        {"role": "system", "content": "You write specs."},
        {"role": "user", "content": "Add invoice disputes."},
    ]
    rendered = (
        "<|im_start|>system\nYou write specs.<|im_end|>\n"
        "<|im_start|>user\nAdd invoice disputes.<|im_end|>\n<|im_start|>assistant\n"
    )
    assert T.count_chat_tokens(msgs) == len(medium.encode(rendered, add_special_tokens=False))
    assert T.count_chat_tokens(msgs) > sum(T.count_tokens(m["content"]) for m in msgs)
    assert T.count_chat_tokens([]) == 0


def test_truncate_cuts_on_token_boundaries(root, medium):
    text = _corpus(root, 20_000)
    ids = medium.encode(text, add_special_tokens=False).ids
    for limit in (1, 5, 64, 500, 3000):
        out = T.truncate_to_tokens(text, limit)
        assert T.count_tokens(out) <= limit
        if out:
            head = out.removesuffix(T.TRUNCATION_MARKER)
            assert out.endswith(T.TRUNCATION_MARKER) and text.startswith(head)
            # Uses the room: the head is the first k tokens, with k as large as fits.
            k = len(medium.encode(head, add_special_tokens=False))
            assert medium.decode(ids[:k], skip_special_tokens=False) == head
            assert k >= limit - T.count_tokens(T.TRUNCATION_MARKER) - 1
    assert T.truncate_to_tokens(text, len(ids)) == text
    assert T.truncate_to_tokens("short", 100) == "short"


def test_truncate_never_splits_a_character(medium):
    text = "€" * 3000  # several bytes per character, so token cuts can fall mid-character
    for limit in range(8, 40):
        out = T.truncate_to_tokens(text, limit)
        assert "�" not in out and T.count_tokens(out) <= limit


def test_counting_12k_tokens_takes_under_5ms(root, medium):
    text = medium.decode(
        medium.encode(_corpus(root, 80_000), add_special_tokens=False).ids[:12_000],
        skip_special_tokens=False,
    )
    assert abs(T.count_tokens(text) - 12_000) <= 2
    best = min(_time(T.count_tokens, text) for _ in range(20))
    assert best < 0.005, f"{best * 1000:.2f} ms"


def _time(fn, arg) -> float:
    t0 = time.perf_counter()
    fn(arg)
    return time.perf_counter() - t0


def test_tokenizer_loads_once_and_is_shared(medium):
    T.count_tokens("a")
    first = T._loaded[T.MEDIUM_ENDPOINT]
    T.register_tokenizer("byo/same-model", T.TOKENIZERS[T.MEDIUM_ENDPOINT])
    T.count_tokens("a", "byo/same-model")
    assert T._loaded["byo/same-model"] is first  # same source+revision: one copy per process


def test_unknown_endpoint_uses_heuristic_and_logs_once(caplog):
    with caplog.at_level(logging.WARNING, logger="adlc.common.tokens"):
        assert T.count_tokens("x" * 40, "byo/acme-azure") == 10
        assert T.truncate_to_tokens("x" * 400, 20, "byo/acme-azure").endswith(T.TRUNCATION_MARKER)
        assert not T.has_tokenizer("byo/acme-azure")
    warnings = [r for r in caplog.records if "byo/acme-azure" in r.getMessage()]
    assert len(warnings) == 1 and "heuristic" in warnings[0].getMessage()
    assert T.heuristic_uses()["byo/acme-azure"] == 3


def test_failed_load_falls_back_in_dev_and_raises_outside(monkeypatch, caplog):
    from adlc.common import config

    T.register_tokenizer("byo/broken", "/nonexistent/tokenizer.json@x")
    monkeypatch.setattr(T, "_by_source", {})
    with caplog.at_level(logging.ERROR, logger="adlc.common.tokens"):
        assert T.count_tokens("x" * 40, "byo/broken") == 10
    assert any("cannot load tokenizer" in r.getMessage() for r in caplog.records)

    T.reset_cache()
    T.register_tokenizer("byo/broken", "/nonexistent/tokenizer.json@x")
    prod = config.Settings(
        env="staging",
        database_url="postgresql://a@b/c",
        vault_addr="http://v",
        vault_token="t",
        object_store_url="http://s",
        object_store_access_key="k",
        object_store_secret_key="s",
    )
    monkeypatch.setattr(config, "get_settings", lambda: prod)
    with pytest.raises(T.TokenizerUnavailableError):
        T.count_tokens("x", "byo/broken")


def test_env_override(monkeypatch):
    from adlc.common import config

    monkeypatch.setattr(
        config, "get_settings", lambda: config.Settings(tokenizers={"byo/acme": "Org/Model@abc"})
    )
    spec = T._spec("byo/acme")
    assert spec == T.TokenizerSpec("Org/Model", "abc", T.CHATML)
    # A known repo keeps its chat format.
    assert T.TokenizerSpec.parse("openai/gpt-oss-120b").chat is T.HARMONY
