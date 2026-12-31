"""Live budget enforcement: per-tenant and per-project credit counters in Redis.

Checked before a run starts. A cap blocks new runs but never stops one midway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Counter(Protocol):
    def get(self, key: str) -> float: ...
    def incr(self, key: str, amount: float) -> float: ...


class InMemoryCounter:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def get(self, key: str) -> float:
        return self.values.get(key, 0.0)

    def incr(self, key: str, amount: float) -> float:
        self.values[key] = self.get(key) + amount
        return self.values[key]


class RedisCounter:
    def __init__(self, url: str):
        import redis

        self._r = redis.Redis.from_url(url)

    def get(self, key: str) -> float:
        v = self._r.get(key)
        return float(v) if v else 0.0

    def incr(self, key: str, amount: float) -> float:
        return float(self._r.incrbyfloat(key, amount))


@dataclass
class BudgetCaps:
    tenant_pool: float  # included credits + allowed overage for the period
    project_caps: dict[str, float]


@dataclass
class BudgetDecision:
    allowed: bool
    used_fraction: float
    alert: str | None  # "80%" | "100%" | None
    reason: str = ""
    # What the run may still spend, when it was admitted. Goes with the run to the gateway
    # (X-ADLC-Budget-Left) and is not refreshed: a cap never stops a run midway.
    credits_left: float = 0.0


class BudgetGuard:
    ALERT_THRESHOLDS = (1.0, 0.8)

    def __init__(self, counter: Counter):
        self.counter = counter

    @staticmethod
    def _keys(tenant_id: str, project_id: str, period: str) -> tuple[str, str]:
        return f"credits:{period}:{tenant_id}", f"credits:{period}:{tenant_id}:{project_id}"

    def check_new_run(
        self, tenant_id: str, project_id: str, period: str, caps: BudgetCaps
    ) -> BudgetDecision:
        tk, pk = self._keys(tenant_id, project_id, period)
        used = self.counter.get(tk)
        frac = used / caps.tenant_pool if caps.tenant_pool else 1.0
        alert = next((f"{int(t * 100)}%" for t in self.ALERT_THRESHOLDS if frac >= t), None)
        if frac >= 1.0:
            return BudgetDecision(False, frac, alert, "tenant credit pool exhausted")
        pcap = caps.project_caps.get(project_id)
        left = caps.tenant_pool - used
        if pcap is not None:
            left = min(left, pcap - self.counter.get(pk))
            if left <= 0:
                return BudgetDecision(False, frac, alert, "project budget cap reached")
        return BudgetDecision(True, frac, alert, credits_left=left)

    def record(self, tenant_id: str, project_id: str, period: str, credits: float) -> None:
        """Called by the metering consumer as rated usage arrives (in-flight runs keep going)."""
        tk, pk = self._keys(tenant_id, project_id, period)
        self.counter.incr(tk, credits)
        self.counter.incr(pk, credits)
