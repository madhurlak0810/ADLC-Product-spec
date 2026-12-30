from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Tier(IntEnum):
    SMALL = 0
    MEDIUM = 1
    LARGE = 2
    FRONTIER = 3

    @classmethod
    def parse(cls, value: str) -> Tier:
        return cls[value.upper()]

    def label(self) -> str:
        return self.name.lower()


@dataclass
class ModelEndpoint:
    """Mirrors the ModelEndpoint table. tenant_id is None for platform models."""

    id: str  # "hosted/coder-medium", "byo/acme-azure", "frontier/vendor-x"
    provider: str  # "hosted" | "byo" | "frontier"
    tier: Tier
    price_in: float  # cost per 1M input tokens, USD
    price_out: float  # cost per 1M output tokens, USD
    context_window: int
    region: str = "us"
    tenant_id: str | None = None
    healthy: bool = True
    base_url: str | None = None
    vault_secret_path: str | None = None  # BYO/frontier keys live in Vault, never in prompts
    served_model: str | None = None  # `model` sent to the backend; default: the id after "/"
    # The backend constrains decoding to `response_format: json_schema`. When False the field is
    # not sent (some servers reject it) and the gateway only checks the finished output.
    supports_json_schema: bool = False

    @property
    def model_name(self) -> str:
        """The `model` field of a chat-completions request to this endpoint. Self-hosted engines
        serve each tier under its id suffix (vLLM --served-model-name)."""
        return self.served_model or self.id.split("/", 1)[-1]

    @property
    def policy_key(self) -> str:
        """Matches Base Kit `policies.allowed_models` entries like `hosted:*` or `byo:acme-azure`."""
        return f"{self.provider}:{self.id.split('/', 1)[-1]}"

    def expected_cost(self, tokens_in: int, tokens_out: int, cached_fraction: float = 0.0) -> float:
        billable_in = tokens_in * (1 - cached_fraction)
        return (billable_in * self.price_in + tokens_out * self.price_out) / 1_000_000
