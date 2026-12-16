from pathlib import Path

import pytest

from adlc.model.tiers import ModelEndpoint, Tier

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def endpoints() -> list[ModelEndpoint]:
    return [
        ModelEndpoint("hosted/small", "hosted", Tier.SMALL, 0.05, 0.10, 32_000),
        ModelEndpoint("hosted/coder-medium", "hosted", Tier.MEDIUM, 0.20, 0.60, 128_000),
        ModelEndpoint("hosted/coder-medium-b", "hosted", Tier.MEDIUM, 0.30, 0.90, 128_000),
        ModelEndpoint("hosted/coder-large", "hosted", Tier.LARGE, 0.60, 1.80, 128_000),
        ModelEndpoint("byo/acme-azure", "byo", Tier.LARGE, 0.0, 0.0, 128_000, tenant_id="t_acme"),
        ModelEndpoint(
            "byo/other-tenant", "byo", Tier.LARGE, 0.0, 0.0, 128_000, tenant_id="t_other"
        ),
        ModelEndpoint("frontier/vendor", "frontier", Tier.FRONTIER, 3.0, 15.0, 200_000),
    ]
