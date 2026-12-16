"""Metering pipeline: emit -> stream (Redpanda/Kafka) -> ClickHouse -> rate -> bill -> show.

Duplicates are dropped by idempotency key; unsigned or badly signed events are rejected.
"""

from __future__ import annotations

from typing import Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import TypeAdapter

from adlc.common.events import EventSigner, ModelCallUsage, SkillRunUsage, UsageEventBase

USAGE_TOPIC = "adlc.usage.v1"
_event_adapter: TypeAdapter[ModelCallUsage | SkillRunUsage] = TypeAdapter(
    ModelCallUsage | SkillRunUsage
)


class KafkaSink:
    """Producer side, used by the gateway and skills engine."""

    def __init__(self, brokers: str, topic: str = USAGE_TOPIC):
        from confluent_kafka import Producer  # optional dependency: .[metering]

        self._p = Producer({"bootstrap.servers": brokers, "enable.idempotence": True})
        self._topic = topic

    def emit(self, event: UsageEventBase) -> None:
        self._p.produce(
            self._topic, key=event.tenant_id, value=event.model_dump_json(by_alias=True)
        )
        self._p.poll(0)


class UsageStore(Protocol):
    def seen(self, idempotency_key: str) -> bool: ...
    def insert(self, event: UsageEventBase) -> None: ...


class InMemoryUsageStore:
    def __init__(self) -> None:
        self.rows: dict[str, UsageEventBase] = {}

    def seen(self, idempotency_key: str) -> bool:
        return idempotency_key in self.rows

    def insert(self, event: UsageEventBase) -> None:
        self.rows[event.idempotency_key] = event


class UsageConsumer:
    """Consumer side. In ClickHouse the table is ReplacingMergeTree on idempotency_key as a
    second line of defence (see infra/clickhouse/001_usage.sql)."""

    def __init__(self, store: UsageStore, trusted_keys: list[Ed25519PublicKey]):
        self.store = store
        self.trusted_keys = trusted_keys
        self.rejected: list[str] = []

    def handle(self, raw: bytes | str) -> bool:
        event = _event_adapter.validate_json(raw)
        if not any(EventSigner.verify(event, k) for k in self.trusted_keys):
            self.rejected.append(event.idempotency_key)
            return False
        if self.store.seen(event.idempotency_key):
            return False
        self.store.insert(event)
        return True
