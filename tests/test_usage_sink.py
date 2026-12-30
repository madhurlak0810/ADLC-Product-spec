"""KafkaSink and its on-disk spool: nothing is lost, whatever Kafka or the process does.

Most tests use a stand-in producer whose broker can be switched off. The last ones use the real
client against librdkafka's built-in mock cluster, so none of this needs a running Kafka.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from confluent_kafka import Consumer, Producer

from adlc.common.events import EventSigner, ModelCallUsage, TokenCounts
from adlc.metering.pipeline import USAGE_TOPIC, InMemoryUsageStore, KafkaSink, UsageConsumer
from adlc.metering.spool import EventSpool

SIGNER = EventSigner.from_hex("")


def _event(n: int) -> ModelCallUsage:
    event = ModelCallUsage(
        idempotency_key=f"step:call_{n}",
        tenant_id="t_acme",
        project_id="p",
        step_run_id="step",
        skill="adlc-spec@1.3.0",
        model="hosted/small",
        tier="small",
        tokens=TokenCounts(**{"in": 10}, cached=4, out=2),
    )
    SIGNER.sign(event)
    return event


def _wait(cond: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


class Err:
    def __init__(self, fatal: bool = False):
        self._fatal = fatal

    def fatal(self) -> bool:
        return self._fatal


class Broker:
    """Shared by every producer made with `factory`."""

    def __init__(self) -> None:
        self.up = True
        self.reject = False  # deliveries fail with an error
        self.queue_limit = 100_000
        self.log: list[str] = []
        self.producers: list[FakeProducer] = []

    def factory(self, config: dict[str, Any]) -> FakeProducer:
        self.producers.append(FakeProducer(self, config))
        return self.producers[-1]

    @property
    def keys(self) -> list[str]:
        return [json.loads(v)["idempotency_key"] for v in self.log]


class FakeProducer:
    def __init__(self, broker: Broker, config: dict[str, Any]):
        self.broker, self.config = broker, config
        self.queue: list[tuple[str, Callable[[Any, Any], None]]] = []

    def produce(self, topic: str, key: str, value: str, on_delivery: Any) -> None:
        if len(self.queue) >= self.broker.queue_limit:
            raise BufferError
        self.queue.append((value, on_delivery))

    def poll(self, timeout: float) -> None:
        if not self.broker.up:
            time.sleep(min(timeout, 0.01))
            return
        queue, self.queue = self.queue, []
        for value, cb in queue:
            if self.broker.reject:
                cb(Err(), None)
            else:
                self.broker.log.append(value)
                cb(None, None)

    def purge(self) -> None:
        self.queue.clear()

    def flush(self, timeout: float) -> None:
        pass


@pytest.fixture
def broker() -> Broker:
    return Broker()


def _sink(broker: Broker, spool: Path) -> KafkaSink:
    sink = KafkaSink("unused", spool_dir=spool, producer_factory=broker.factory)
    sink.RETRY_S = 0.05
    return sink


def _spooled(spool: Path) -> int:
    with sqlite3.connect(spool / "usage-0.db") as db:
        return int(db.execute("SELECT count(*) FROM event").fetchone()[0])


def test_close_flushes_and_empties_the_spool(broker: Broker, tmp_path: Path) -> None:
    sink = _sink(broker, tmp_path)
    for n in range(50):
        sink.emit(_event(n))
    sink.close()
    assert broker.keys == [f"step:call_{n}" for n in range(50)]
    assert _spooled(tmp_path) == 0


def test_outage_buffers_on_disk_then_sends_each_event_once(broker: Broker, tmp_path: Path) -> None:
    broker.queue_limit = 7  # the client's own queue fills up long before the outage ends
    sink = _sink(broker, tmp_path)
    sink.emit(_event(0))
    _wait(lambda: len(broker.log) == 1)
    broker.up = False
    start = time.monotonic()
    for n in range(1, 40):
        sink.emit(_event(n))
    assert time.monotonic() - start < 1.0  # emitting does not wait for Kafka
    assert _spooled(tmp_path) == 39 and len(broker.log) == 1
    broker.up = True
    _wait(lambda: len(broker.log) == 40)
    sink.close()
    assert sorted(broker.keys) == sorted(f"step:call_{n}" for n in range(40))


def test_events_left_at_shutdown_are_sent_by_the_next_process(
    broker: Broker, tmp_path: Path
) -> None:
    broker.up = False
    sink = _sink(broker, tmp_path)
    for n in range(5):
        sink.emit(_event(n))
    sink.close(timeout_s=0.1)
    assert broker.log == [] and _spooled(tmp_path) == 5
    broker.up = True
    after = _sink(broker, tmp_path)
    after.start()  # no new event needed
    _wait(lambda: len(broker.log) == 5)
    after.close()
    assert _spooled(tmp_path) == 0


def test_failed_delivery_is_retried(broker: Broker, tmp_path: Path) -> None:
    broker.reject = True
    sink = _sink(broker, tmp_path)
    sink.emit(_event(0))
    time.sleep(0.2)
    assert _spooled(tmp_path) == 1
    broker.reject = False
    _wait(lambda: len(broker.log) == 1)
    sink.close()


def test_fatal_error_starts_a_new_producer(broker: Broker, tmp_path: Path) -> None:
    broker.up = False
    sink = _sink(broker, tmp_path)
    sink.emit(_event(0))
    _wait(lambda: bool(broker.producers and broker.producers[0].queue))
    broker.producers[0].config["error_cb"](Err(fatal=True))
    _wait(lambda: len(broker.producers) == 2)
    broker.up = True
    _wait(lambda: len(broker.log) == 1)
    sink.close()
    assert broker.keys == ["step:call_0"]


def test_unwritable_spool_still_sends(
    broker: Broker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(EventSpool, "append", full)
    broker.up = False
    sink = _sink(broker, tmp_path)
    sink.emit(_event(0))
    time.sleep(0.1)
    broker.up = True
    sink.close()
    assert broker.keys == ["step:call_0"]


def test_spools_are_exclusive_and_orphans_are_adopted(tmp_path: Path) -> None:
    a, b = EventSpool(tmp_path), EventSpool(tmp_path)
    assert a.path != b.path
    a.append("t", "from-a")
    b.append("t", "from-b")
    b.close()  # its process is gone
    a.close()
    c = EventSpool(tmp_path)
    assert sorted(r[2] for r in c.after(0, 10)) == ["from-a", "from-b"]
    c.close()


def test_spool_ids_are_never_reused(tmp_path: Path) -> None:
    s = EventSpool(tmp_path)
    s.append("t", "one")
    [(first, _, _)] = s.after(0, 10)
    s.delete([first])
    s.append("t", "two")
    assert [r[2] for r in s.after(first, 10)] == ["two"]
    s.close()


# --- the real client -----------------------------------------------------------------------------


def test_real_client_delivers_signed_events_exactly_once(tmp_path: Path) -> None:
    cluster = Producer({"bootstrap.servers": "unused", "test.mock.num.brokers": 1})
    [node] = cluster.list_topics(timeout=10).brokers.values()
    brokers = f"{node.host}:{node.port}"

    sink = KafkaSink(brokers, spool_dir=tmp_path)
    for n in range(20):
        sink.emit(_event(n))
    sink.close()
    assert _spooled(tmp_path) == 0

    consumer = Consumer(
        {"bootstrap.servers": brokers, "group.id": "test", "auto.offset.reset": "earliest"}
    )
    consumer.subscribe([USAGE_TOPIC])
    raw: list[bytes] = []
    try:
        _wait(lambda: _poll(consumer, raw) and len(raw) >= 20, timeout=30)
        _poll(consumer, raw)
    finally:
        consumer.close()
    store = InMemoryUsageStore()
    metering = UsageConsumer(store, [SIGNER.public_key])
    assert [metering.handle(m) for m in raw] == [True] * 20  # signed, and no duplicates


def _poll(consumer: Consumer, into: list[bytes]) -> bool:
    msg = consumer.poll(0.5)
    if msg is not None and msg.error() is None:
        value = msg.value()
        assert isinstance(value, bytes)
        into.append(value)
    return True


def test_unreachable_kafka_does_not_block_start_or_emit(tmp_path: Path) -> None:
    sink = KafkaSink("127.0.0.1:1", spool_dir=tmp_path)
    start = time.monotonic()
    sink.start()
    sink.emit(_event(0))
    assert time.monotonic() - start < 2.0
    sink.close(timeout_s=0.2)
    assert _spooled(tmp_path) == 1
