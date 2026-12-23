"""Cost per 1M tokens from measured throughput and the GPU's hourly price.

At utilisation u, a GPU that can serve `tps` tokens/s at the SLO serves tps * 3600 * u tokens
in each paid hour. Self-hosted cost is per 1M tokens processed (input + output, at the eval
set's own input:output mix), and per 1M output tokens for comparison with output-heavy work.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SelfHostedCost:
    target: str
    utilisation: float
    usd_per_1m_total: float
    usd_per_1m_output: float


def self_hosted_cost(
    target: str,
    gpu_hour_usd: float,
    gpus: int,
    capacity_total_tps: float,
    capacity_output_tps: float,
    utilisation: float,
) -> SelfHostedCost:
    if not 0 < utilisation <= 1:
        raise ValueError("utilisation must be in (0, 1]")
    hourly = gpu_hour_usd * gpus

    def per_1m(tps: float) -> float:
        return float("inf") if tps <= 0 else hourly / (tps * 3600 * utilisation) * 1_000_000

    return SelfHostedCost(
        target,
        utilisation,
        round(per_1m(capacity_total_tps), 4),
        round(per_1m(capacity_output_tps), 4),
    )


def blended_list_price(
    price_in: float,
    price_out: float,
    tokens_in: int,
    tokens_out: int,
    tokens_cached: int = 0,
    price_cached_in: float | None = None,
) -> float:
    """USD per 1M tokens for a vendor at a given token mix (to compare with self-hosted)."""
    total = tokens_in + tokens_out
    if total == 0:
        return 0.0
    cached_price = price_in if price_cached_in is None else price_cached_in
    usd = (
        (tokens_in - tokens_cached) * price_in
        + tokens_cached * cached_price
        + tokens_out * price_out
    )
    return round(usd / total, 4)


def cost_per_task(usd_per_1m_total: float, tokens_in: int, tokens_out: int) -> float:
    return round(usd_per_1m_total * (tokens_in + tokens_out) / 1_000_000, 6)
