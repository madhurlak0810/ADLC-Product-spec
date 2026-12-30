"""On-disk spool of usage events that Kafka has not acknowledged yet.

Every event is written here before it is produced and deleted once a broker has it, so an event
survives a Kafka outage, a restart and a killed process. SQLite in WAL mode: a commit is a write
to the page cache (well under a millisecond, no fsync), so it is safe on the event loop. A power
loss or kernel crash can lose the last few events; a process crash cannot.

Each process owns one spool file, held with a file lock. On open it also takes over the events
of any file whose process is gone, so nothing is stranded when the number of workers changes.
"""

from __future__ import annotations

import fcntl
import itertools
import logging
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import IO

log = logging.getLogger(__name__)

# AUTOINCREMENT: ids are never reused, so a reader that remembers the last id it saw cannot
# skip a newer event.
_SCHEMA = """CREATE TABLE IF NOT EXISTS event (
    id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, value TEXT NOT NULL)"""

Row = tuple[int, str, str]  # id, message key, event JSON


class EventSpool:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock_file, self.path = self._claim_own()
        self._write_lock = threading.Lock()
        self._writer = _connect(self.path)
        # Checkpoints fsync, so they are left to the background reader, never to append().
        self._writer.execute("PRAGMA wal_autocheckpoint=0")
        self._reader = _connect(self.path)
        self._adopt_orphans()

    def append(self, key: str, value: str) -> None:
        with self._write_lock:
            self._writer.execute("INSERT INTO event (key, value) VALUES (?, ?)", (key, value))

    # The methods below are for one background thread.

    def after(self, last_id: int, limit: int) -> list[Row]:
        return self._reader.execute(
            "SELECT id, key, value FROM event WHERE id > ? ORDER BY id LIMIT ?", (last_id, limit)
        ).fetchall()

    def delete(self, ids: Iterable[int]) -> None:
        self._reader.execute("BEGIN IMMEDIATE")
        try:
            self._reader.executemany("DELETE FROM event WHERE id = ?", [(i,) for i in ids])
            self._reader.execute("COMMIT")
        except BaseException:
            self._reader.execute("ROLLBACK")
            raise

    def count(self) -> int:
        return int(self._reader.execute("SELECT count(*) FROM event").fetchone()[0])

    def close(self) -> None:
        with self._write_lock:
            self._writer.close()
        self._reader.close()
        self._lock_file.close()  # releases the lock

    def _claim_own(self) -> tuple[IO[str], Path]:
        for n in itertools.count():
            path = self.dir / f"usage-{n}.db"
            if lock := _try_lock(path):
                return lock, path
        raise AssertionError("unreachable")

    def _adopt_orphans(self) -> None:
        for path in sorted(self.dir.glob("usage-*.db")):
            if path == self.path or not (lock := _try_lock(path)):
                continue
            try:
                # Copied before they are deleted: if this is cut short in between, events are
                # sent twice (the consumer drops duplicates), never lost.
                other = _connect(path)
                try:
                    rows = other.execute("SELECT id, key, value FROM event ORDER BY id").fetchall()
                    with self._write_lock:
                        self._writer.execute("BEGIN IMMEDIATE")
                        self._writer.executemany(
                            "INSERT INTO event (key, value) VALUES (?, ?)", [r[1:] for r in rows]
                        )
                        self._writer.execute("COMMIT")
                    other.execute("DELETE FROM event")
                finally:
                    other.close()
                if rows:
                    log.info("took over %d unsent usage events from %s", len(rows), path)
            except sqlite3.Error:
                log.exception("cannot read usage spool %s; its events stay there", path)
            finally:
                lock.close()


def _try_lock(db: Path) -> IO[str] | None:
    f = open(db.with_suffix(".lock"), "w")  # noqa: SIM115 - held for the spool's lifetime
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def _connect(path: Path) -> sqlite3.Connection:
    # isolation_level=None: autocommit, transactions are explicit.
    conn = sqlite3.connect(path, timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(_SCHEMA)
    return conn
