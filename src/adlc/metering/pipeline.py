"""Metering pipeline: emit -> stream (Redpanda/Kafka) -> ClickHouse -> rate -> bill -> show.

Duplicates are dropped by idempotency key; unsigned or badly signed events are rejected.
"""

from __future__ import annotations

import itertools
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import TypeAdapter

from adlc.common.events import EventSigner, ModelCallUsage, SkillRunUsage, UsageEventBase
from adlc.metering.spool import EventSpool

log = logging.getLogger(__name__)

USAGE_TOPIC = "adlc.usage.v1"
_event_adapter: TypeAdapter[ModelCallUsage | SkillRunUsage] = TypeAdapter(
    ModelCallUsage | SkillRunUsage
)


class KafkaSink:
    """Producer side, used by the gateway and skills engine.

    `emit` writes the event to a local spool and returns; it never waits for Kafka. A background
    thread produces spooled events and deletes each one when a broker acknowledges it. While
    Kafka is down events stay on disk, and they are sent when it returns, in this process or
    the next one to open the spool.

    Delivery is at least once. Within one process librdkafka's idempotent producer keeps it to
    exactly one message per event; a process killed between the acknowledgement and the delete
    sends that event again, and the consumer drops it by idempotency key.
    """

    BATCH = 500
    RETRY_S = 1.0

    def __init__(
        self,
        brokers: str,
        topic: str = USAGE_TOPIC,
        *,
        spool_dir: str | Path,
        producer_factory: Callable[[dict[str, Any]], Any] | None = None,
    ):
        self._config = {
            "bootstrap.servers": brokers,
            "enable.idempotence": True,
            # Never give up on a message: with a timeout, one that did reach the broker could be
            # reported as failed and then be sent twice.
            "message.timeout.ms": 0,
            "linger.ms": 5,
            "error_cb": self._on_error,
        }
        self._topic = topic
        self._spool_dir = spool_dir
        self._new_producer = producer_factory or _confluent_producer
        self._start_lock = threading.Lock()
        self._spool: EventSpool | None = None
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._close_timeout_s = 0.0
        # Events the spool refused (e.g. disk full), held in memory until acknowledged. Their ids
        # are negative, so they never clash with spool ids.
        self._in_memory: dict[int, tuple[str, str]] = {}
        self._memory_ids = itertools.count(-1, -1)
        # Owned by the background thread.
        self._producer: Any = None
        self._cursor = 0  # last spool id read
        self._in_flight: set[int] = set()
        self._acked: set[int] = set()  # not deleted from the spool yet
        self._failed = 0
        self._retry_at: float | None = None
        self._fatal = False

    def start(self) -> None:
        """Open the spool and start sending, including what an earlier process left behind.
        Does not need Kafka to be up."""
        with self._start_lock:
            if self._thread is not None:
                return
            producer = self._new_producer(self._config)
            self._spool = EventSpool(self._spool_dir)
            self._producer = producer
            self._stop.clear()
            self._cursor = 0
            self._in_flight.clear()
            self._thread = threading.Thread(target=self._run, name="usage-sink", daemon=True)
            self._thread.start()

    def emit(self, event: UsageEventBase) -> None:
        if self._thread is None:
            self.start()
        assert self._spool is not None
        value = event.model_dump_json(by_alias=True)
        try:
            self._spool.append(event.tenant_id, value)
        except sqlite3.Error:
            log.exception(
                "cannot spool usage event %s; it is only in memory until Kafka has it",
                event.idempotency_key,
            )
            self._in_memory[next(self._memory_ids)] = (event.tenant_id, value)
        self._wake.set()

    def close(self, timeout_s: float = 10.0) -> None:
        """Send what is pending, for up to `timeout_s`. The rest stays spooled for next time."""
        with self._start_lock:
            if self._thread is None:
                return
            self._close_timeout_s = timeout_s
            self._stop.set()
            self._wake.set()
            self._thread.join()
            self._thread = None

    # --- background thread -------------------------------------------------------------------

    def _run(self) -> None:
        assert self._spool is not None
        deadline: float | None = None
        while True:
            if deadline is None and self._stop.is_set():
                deadline = time.monotonic() + self._close_timeout_s
            try:
                idle = self._pump()
                if deadline is not None and (idle or time.monotonic() >= deadline):
                    break
            except Exception:  # the thread must outlive any one failure; events are on disk
                log.exception("usage sink: retrying in %ss", self.RETRY_S)
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(self.RETRY_S)
                continue
            if idle:
                self._wake.wait(timeout=self.RETRY_S)
        try:
            if left := self._spool.count():
                log.warning("%d usage events not sent yet; kept in %s", left, self._spool.path)
            if self._in_memory:
                log.error("%d usage events lost: no disk and no Kafka", len(self._in_memory))
        finally:
            self._producer = None
            self._spool.close()

    def _pump(self) -> bool:
        """One round of send, poll and clean up. True when nothing is left to do."""
        assert self._spool is not None
        self._wake.clear()  # before reading, so an event added from here on wakes us again
        if self._fatal:
            self._replace_producer()
        if self._retry_at is not None and time.monotonic() >= self._retry_at:
            # Read again from the start; events still in flight are skipped below.
            self._cursor, self._retry_at = 0, None

        for id_, (key, value) in list(self._in_memory.items()):
            if id_ not in self._in_flight and not self._produce(id_, key, value):
                break
        rows = self._spool.after(self._cursor, self.BATCH)
        for id_, key, value in rows:
            sent = id_ in self._in_flight or id_ in self._acked
            if not sent and not self._produce(id_, key, value):
                break
            self._cursor = id_

        waiting = bool(self._in_flight or self._in_memory or self._retry_at is not None)
        self._producer.poll(0.05 if waiting else 0)
        if self._failed:
            log.warning("%d usage events not delivered; will retry", self._failed)
            self._failed = 0
            self._retry_at = time.monotonic() + self.RETRY_S
        if self._acked:
            self._spool.delete(self._acked)
            self._acked.clear()
        return not rows and not waiting

    def _produce(self, id_: int, key: str, value: str) -> bool:
        def on_delivery(err: Any, _msg: Any) -> None:
            self._in_flight.discard(id_)
            if err is not None:
                self._failed += 1
            elif id_ < 0:
                self._in_memory.pop(id_, None)
            else:
                self._acked.add(id_)

        try:
            self._producer.produce(self._topic, key=key, value=value, on_delivery=on_delivery)
        except BufferError:  # librdkafka's queue is full (long outage); the rest waits on disk
            return False
        self._in_flight.add(id_)
        return True

    def _on_error(self, err: Any) -> None:
        # librdkafka reconnects by itself; only a fatal error needs a new producer.
        if err.fatal():
            self._fatal = True
        log.warning("Kafka: %s", err)

    def _replace_producer(self) -> None:
        log.error("Kafka producer hit a fatal error; starting a new one")
        new = self._new_producer(self._config)
        self._producer.purge()
        self._producer.flush(1)  # runs the callbacks of messages already settled
        self._producer, self._fatal, self._failed = new, False, 0
        self._in_flight.clear()
        self._cursor, self._retry_at = 0, None


def _confluent_producer(config: dict[str, Any]) -> Any:
    from confluent_kafka import Producer

    return Producer(config)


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
