"""Usage events. Principle 6: meter at the source; billing never estimates.

The gateway emits one ModelCallUsage per model call; the skills engine emits one SkillRunUsage
per skill run. Both are append-only, idempotent and Ed25519-signed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import BaseModel, Field


class TokenCounts(BaseModel):
    in_: int = Field(alias="in", ge=0)
    cached: int = Field(ge=0)
    out: int = Field(ge=0)

    model_config = {"populate_by_name": True}


class UsageEventBase(BaseModel):
    idempotency_key: str
    tenant_id: str
    project_id: str
    step_run_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sig: str = ""

    def canonical_bytes(self) -> bytes:
        body = self.model_dump(mode="json", by_alias=True, exclude={"sig"})
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


class ModelCallUsage(UsageEventBase):
    kind: Literal["model_call"] = "model_call"
    skill: str  # "adlc-build@1.4.0"
    model: str  # "hosted/coder-medium"
    tier: str
    byo: bool = False
    tokens: TokenCounts


class SkillRunUsage(UsageEventBase):
    kind: Literal["skill_run"] = "skill_run"
    skill: str
    premium_fee_credits: float = 0.0


UsageEvent = ModelCallUsage | SkillRunUsage


class EventSigner:
    def __init__(self, private_key: Ed25519PrivateKey):
        self._key = private_key
        self.public_key: Ed25519PublicKey = private_key.public_key()

    @classmethod
    def from_hex(cls, hex_key: str) -> EventSigner:
        if not hex_key:
            return cls(Ed25519PrivateKey.generate())  # dev only
        return cls(Ed25519PrivateKey.from_private_bytes(bytes.fromhex(hex_key)))

    def sign(self, event: UsageEventBase) -> UsageEventBase:
        event.sig = "ed25519:" + self._key.sign(event.canonical_bytes()).hex()
        return event

    @staticmethod
    def verify(event: UsageEventBase, public_key: Ed25519PublicKey) -> bool:
        if not event.sig.startswith("ed25519:"):
            return False
        try:
            public_key.verify(bytes.fromhex(event.sig[8:]), event.canonical_bytes())
            return True
        except (InvalidSignature, ValueError):
            return False


class EventSink(Protocol):
    def start(self) -> None: ...

    def emit(self, event: UsageEventBase) -> None:
        """Take responsibility for the event without waiting on the network."""

    def close(self) -> None:
        """Flush. Called once, at shutdown."""


class InMemorySink:
    """For tests. Services use adlc.metering.pipeline.KafkaSink."""

    def __init__(self) -> None:
        self.events: list[UsageEventBase] = []

    def start(self) -> None:
        pass

    def emit(self, event: UsageEventBase) -> None:
        self.events.append(event)

    def close(self) -> None:
        pass
