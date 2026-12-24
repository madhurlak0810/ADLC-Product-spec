"""Keeps secret values out of logs and spans.

Two layers, because neither is enough alone:
  - by name: span attributes whose key looks like a credential (`authorization`, `*_token`,
    `api_key`, ...) are dropped, whatever their value;
  - by value: every secret the process loads (Settings, Vault reads) is registered here, and
    any registered value is masked wherever it appears in a span attribute or a log line.

`install_log_redaction()` applies the value masking to every log record; adlc.common.config's
get_settings() calls it, so every service that loads its settings is covered.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import SecretStr

MASK = "**********"

# Shorter values are too likely to collide with ordinary text ("dev", "adlc") to mask by value.
# They are still masked by name and by SecretStr.
_MIN_VALUE_LEN = 6

# Key segments (split on . _ -) that mark an attribute as a credential.
_SECRET_SEGMENTS = {
    "authorization",
    "auth",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials",
    "cookie",
    "apikey",
}
# Whole-key suffixes for `*_key` names. Not every `_key` (idempotency_key is not a secret).
_SECRET_KEY_SUFFIXES = (
    "api_key",
    "signing_key",
    "private_key",
    "secret_key",
    "access_key",
    "secret_id",
)

_lock = threading.Lock()
_values: set[str] = set()
_pattern: re.Pattern[str] | None = None


def register_secret(value: str | SecretStr | None) -> None:
    """Mask this value wherever it appears in logs or span attributes from now on."""
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    if not value or len(value) < _MIN_VALUE_LEN:
        return
    global _pattern
    with _lock:
        if value in _values:
            return
        _values.add(value)
        # Longest first, so a secret that contains another is masked whole.
        alts = sorted(_values, key=len, reverse=True)
        _pattern = re.compile("|".join(re.escape(v) for v in alts))


def registered_secrets() -> frozenset[str]:
    with _lock:
        return frozenset(_values)


def scrub(text: str) -> str:
    """`text` with every registered secret value masked."""
    pattern = _pattern
    return pattern.sub(MASK, text) if pattern is not None else text


def is_secret_key(key: str) -> bool:
    k = key.lower()
    if k.endswith(_SECRET_KEY_SUFFIXES):
        return True
    return any(seg in _SECRET_SEGMENTS for seg in re.split(r"[._\-]", k))


def redact_value(value: Any) -> Any:
    if isinstance(value, SecretStr):
        return MASK
    if isinstance(value, str):
        return scrub(value)
    return value


def redact_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """Span attributes safe to export: credential-named keys masked, secret values scrubbed."""
    return {k: (MASK if is_secret_key(k) else redact_value(v)) for k, v in attrs.items()}


def mask_url(url: str) -> str:
    """A connection URL with its password masked (`postgresql://u:****@host/db`)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return MASK
    if parts.password is None:
        return url
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username}:{MASK}@{host}" if parts.username else f"{MASK}@{host}"
    return urlunsplit(parts._replace(netloc=netloc))


def _scrub_record(record: logging.LogRecord) -> None:
    if _pattern is None:
        return
    try:
        message = record.getMessage()
    except Exception:  # noqa: BLE001 - a bad format string is the logger's problem, not ours
        return
    cleaned = scrub(message)
    if cleaned != message:
        record.msg, record.args = cleaned, None
    if record.exc_info and record.exc_info[0] is not None:
        record.exc_text = scrub(logging.Formatter().formatException(record.exc_info))
    if record.stack_info:
        record.stack_info = scrub(record.stack_info)


_installed = False


def install_log_redaction() -> None:
    """Mask registered secrets in every log record the process creates. Idempotent.

    Done in the record factory rather than with a handler filter, so it covers every logger and
    every handler, including ones added later (uvicorn's, on start).
    """
    global _installed
    with _lock:
        if _installed:
            return
        previous = logging.getLogRecordFactory()

        def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = previous(*args, **kwargs)
            _scrub_record(record)
            return record

        logging.setLogRecordFactory(factory)
        _installed = True
