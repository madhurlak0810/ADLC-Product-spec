"""OpenTelemetry setup. Traces per step (skill, model, tier, tokens, router reason) go to
Grafana; prompt and model traces go to Langfuse. Secrets never appear in spans: attributes go
through adlc.common.redaction (credential-named keys and known secret values are masked)."""

from __future__ import annotations

import contextlib
import logging

from adlc.common.redaction import redact_attrs

log = logging.getLogger("adlc")


@contextlib.contextmanager
def step_span(name: str, **attrs):
    """Thin wrapper so services don't import OTel directly. TODO: opentelemetry-sdk exporter."""
    safe = redact_attrs(attrs)
    log.debug("span start %s %s", name, safe)
    try:
        yield safe
    finally:
        log.debug("span end %s", name)
