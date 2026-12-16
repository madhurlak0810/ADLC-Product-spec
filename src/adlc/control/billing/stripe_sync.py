"""Nightly push of rated usage above the included pool to Stripe metered billing.
The platform fee is a fixed subscription item and is not touched here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Subscription:
    tenant_id: str
    tier: str
    period: str  # "2026-11"
    included_credits: float
    stripe_subscription_item: str


class StripeClient(Protocol):
    def report_usage(self, subscription_item: str, quantity: int, idempotency_key: str) -> None: ...


def overage_credits(
    sub: Subscription, rated_total_to_date: float, already_reported: float
) -> float:
    overage = max(0.0, rated_total_to_date - sub.included_credits)
    return max(0.0, overage - already_reported)


def push_nightly(
    stripe: StripeClient, sub: Subscription, rated_total: float, already_reported: float, night: str
) -> float:
    delta = overage_credits(sub, rated_total, already_reported)
    if delta > 0:
        stripe.report_usage(
            sub.stripe_subscription_item,
            quantity=round(delta),
            idempotency_key=f"{sub.tenant_id}:{sub.period}:{night}",
        )
    return delta
