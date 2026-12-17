import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    env: str = field(default_factory=lambda: _env("ADLC_ENV", "dev"))
    region: str = field(default_factory=lambda: _env("ADLC_REGION", "us"))
    # The application role (adlc_app), so row-level security applies. See adlc.common.db.
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    kafka_brokers: str = field(default_factory=lambda: _env("KAFKA_BROKERS", "localhost:19092"))
    clickhouse_url: str = field(default_factory=lambda: _env("CLICKHOUSE_URL"))
    temporal_host: str = field(default_factory=lambda: _env("TEMPORAL_HOST", "localhost:7233"))
    vault_addr: str = field(default_factory=lambda: _env("VAULT_ADDR"))
    usage_signing_key: str = field(default_factory=lambda: _env("USAGE_SIGNING_KEY"))
    self_hosted_base_url: str = field(
        default_factory=lambda: _env("SELF_HOSTED_BASE_URL", "http://localhost:8000/v1")
    )


def get_settings() -> Settings:
    return Settings()
