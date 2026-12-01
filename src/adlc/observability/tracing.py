"""OpenTelemetry setup. Traces per step (skill, model, tier, tokens, router reason) go to
Grafana; prompt and model traces go to Langfuse. Secrets never appear in spans."""

from __future__ import annotations

import contextlib
import logging

log = logging.getLogger("adlc")

REDACTED_ATTRS = {"authorization", "api_key", "git_token"}


@contextlib.contextmanager
def step_span(name: str, **attrs):
    """Thin wrapper so services don't import OTel directly. TODO: opentelemetry-sdk exporter."""
    safe = {k: v for k, v in attrs.items() if k.lower() not in REDACTED_ATTRS}
    log.debug("span start %s %s", name, safe)
    try:
        yield safe
    finally:
        log.debug("span end %s", name)
