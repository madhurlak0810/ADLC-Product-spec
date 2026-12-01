"""Per-provider circuit breaker (Autorouter step 4)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class _Window:
    results: deque[tuple[float, bool]] = field(default_factory=deque)
    opened_at: float | None = None


class CircuitBreaker:
    def __init__(
        self,
        error_threshold: float = 0.25,
        window_s: float = 60.0,
        min_calls: int = 20,
        cooldown_s: float = 30.0,
        clock=time.monotonic,
    ):
        self.error_threshold = error_threshold
        self.window_s = window_s
        self.min_calls = min_calls
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._windows: dict[str, _Window] = {}

    def record(self, endpoint_id: str, ok: bool) -> None:
        w = self._windows.setdefault(endpoint_id, _Window())
        now = self._clock()
        w.results.append((now, ok))
        while w.results and w.results[0][0] < now - self.window_s:
            w.results.popleft()
        errors = sum(1 for _, r in w.results if not r)
        if len(w.results) >= self.min_calls and errors / len(w.results) >= self.error_threshold:
            w.opened_at = now

    def is_open(self, endpoint_id: str) -> bool:
        w = self._windows.get(endpoint_id)
        if not w or w.opened_at is None:
            return False
        if self._clock() - w.opened_at >= self.cooldown_s:
            w.opened_at = None  # half-open: let traffic probe again
            w.results.clear()
            return False
        return True
