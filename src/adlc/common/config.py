"""Process settings, from the environment (and `.env` in the working directory, if present).

In dev (`ADLC_ENV=dev`, the default) everything has a local default or comes from `.env`, which
`make dev` creates from `.env.example`. Outside dev the values in `_REQUIRED_OUTSIDE_DEV` must be
set, and the process stops at start-up with one message naming every missing one.

Secrets are `SecretStr` (repr and str print `**********`) and connection URLs print with their
password masked, so logging a Settings object is safe. Every secret value is also registered
with adlc.common.redaction, which masks it in log lines and span attributes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import AliasChoices, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from adlc.common.redaction import install_log_redaction, mask_url, register_secret

Env = Literal["dev", "staging", "prod"]

# Settings that are connection URLs and may carry a password.
_URL_FIELDS = (
    "database_url",
    "migration_database_url",
    "redis_url",
    "clickhouse_url",
    "object_store_url",
    "vault_addr",
)

# Env var name for each field that must be set outside dev.
_REQUIRED_OUTSIDE_DEV = {
    "database_url": "DATABASE_URL",
    "vault_addr": "VAULT_ADDR",
    "object_store_url": "OBJECT_STORE_URL",
    "object_store_access_key": "OBJECT_STORE_ACCESS_KEY",
    "object_store_secret_key": "OBJECT_STORE_SECRET_KEY",
}
_REQUIRED_IN_PROD = {"stripe_api_key": "STRIPE_API_KEY"}


class ConfigError(RuntimeError):
    """Settings are missing or invalid. The message names each env var to fix."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds values for docker compose and make
        frozen=True,
        populate_by_name=True,
    )

    env: Env = Field("dev", validation_alias=AliasChoices("ADLC_ENV", "env"))
    region: str = Field("us", validation_alias=AliasChoices("ADLC_REGION", "region"))

    # The application role (adlc_app), so row-level security applies. See adlc.common.db.
    database_url: str = ""
    # The migration role (adlc_migrator). Only Alembic and the test harness use it.
    migration_database_url: str = ""
    redis_url: str = "redis://localhost:6379/0"
    kafka_brokers: str = "localhost:19092"
    # Where usage events wait until Kafka has them (adlc.metering.spool). Outside dev this must
    # be a volume that outlives the container.
    usage_spool_dir: str = ".adlc/usage-spool"
    clickhouse_url: str = ""
    temporal_host: str = "localhost:7233"

    # S3-compatible object store (MinIO locally). In dev the MinIO root credentials stand in.
    object_store_url: str = ""
    object_store_access_key: str = Field(
        "", validation_alias=AliasChoices("OBJECT_STORE_ACCESS_KEY", "MINIO_ROOT_USER")
    )
    object_store_secret_key: SecretStr = Field(
        SecretStr(""),
        validation_alias=AliasChoices("OBJECT_STORE_SECRET_KEY", "MINIO_ROOT_PASSWORD"),
    )

    object_store_region: str = "us-east-1"  # part of the request signature; MinIO's default
    # Downloaded skill packages (adlc.control.skill_registry). Safe to delete at any time.
    skill_cache_dir: str = ".adlc/skill-cache"

    # Vault. `token` auth uses VAULT_TOKEN; `approle` logs in with VAULT_ROLE_ID/VAULT_SECRET_ID.
    vault_addr: str = ""
    vault_auth_method: Literal["token", "approle"] = "token"
    vault_token: SecretStr = SecretStr("")
    vault_role_id: str = ""
    vault_secret_id: SecretStr = SecretStr("")
    vault_namespace: str = ""  # Vault Enterprise / HCP only
    vault_tenant_mount: str = "tenants"  # KV v2, one subtree per tenant (adlc.common.secrets)
    vault_platform_mount: str = "platform"  # KV v2, the platform's own secrets
    usage_signing_key_path: str = "usage-signing-key"  # under vault_platform_mount

    # Hex Ed25519 private key for usage events. Dev only: outside dev it comes from Vault.
    usage_signing_key: SecretStr = SecretStr("")
    stripe_api_key: SecretStr = SecretStr("")

    # Self-hosted pool (infra/k8s/inference-*.yaml). One URL serves every tier unless a tier has
    # its own; in the cluster each tier is its own Service. See infra/k8s/README.md.
    self_hosted_base_url: str = "http://localhost:8000/v1"
    self_hosted_small_url: str = ""
    self_hosted_medium_url: str = ""
    self_hosted_large_url: str = ""
    # Dev against a hosted OpenAI-compatible API: endpoint id -> that API's model name, as JSON,
    # and its key. Empty in the cluster (the engines take the gateway's names and need no key).
    self_hosted_model_names: dict[str, str] = Field(default_factory=dict)
    self_hosted_api_key: SecretStr = SecretStr("")

    # Extra or replacement tokenizers, endpoint id -> "<hf repo>[@<revision>]" or a path to a
    # tokenizer.json, as JSON. See adlc.common.tokens.
    tokenizers: dict[str, str] = Field(
        default_factory=dict, validation_alias=AliasChoices("ADLC_TOKENIZERS", "tokenizers")
    )

    @property
    def is_dev(self) -> bool:
        return self.env == "dev"

    def self_hosted_url(self, tier: str) -> str:
        """Base URL (ending in /v1) of the self-hosted `tier`: small, medium or large."""
        return getattr(self, f"self_hosted_{tier}_url") or self.self_hosted_base_url

    @model_validator(mode="after")
    def _check_required(self) -> Settings:
        problems: list[str] = []
        if not self.is_dev:
            required = dict(_REQUIRED_OUTSIDE_DEV)
            if self.env == "prod":
                required |= _REQUIRED_IN_PROD
            if self.vault_auth_method == "token":
                required["vault_token"] = "VAULT_TOKEN"
            else:
                required |= {"vault_role_id": "VAULT_ROLE_ID", "vault_secret_id": "VAULT_SECRET_ID"}
            missing = [var for name, var in required.items() if not _present(getattr(self, name))]
            if missing:
                problems.append("missing " + ", ".join(missing))
            if _present(self.usage_signing_key):
                problems.append(
                    "USAGE_SIGNING_KEY must not be set outside dev; the key is read from Vault "
                    f"({self.vault_platform_mount}/{self.usage_signing_key_path})"
                )
        if problems:
            raise ValueError(f"ADLC_ENV={self.env}: " + "; ".join(problems))
        return self

    def require(self, *names: str) -> None:
        """Fail with a clear message unless each named setting is set (for values only some
        processes need, e.g. a script that needs DATABASE_URL even in dev)."""
        missing = [n.upper() for n in names if not _present(getattr(self, n))]
        if missing:
            raise ConfigError(
                f"missing required setting(s): {', '.join(missing)}. "
                "Set them in the environment or in .env (`make dev` creates it from .env.example)."
            )

    def secret_values(self) -> list[str]:
        """Every secret this object holds: SecretStr fields and passwords in URLs."""
        out = [
            v.get_secret_value()
            for v in (getattr(self, n) for n in type(self).model_fields)
            if isinstance(v, SecretStr) and v.get_secret_value()
        ]
        for name in _URL_FIELDS:
            if pw := _url_password(getattr(self, name)):
                out.append(pw)
        return out

    def __repr_args__(self) -> Any:
        for k, v in super().__repr_args__():
            yield k, (mask_url(v) if k in _URL_FIELDS and isinstance(v, str) else v)


def _present(value: object) -> bool:
    if isinstance(value, SecretStr):
        return bool(value.get_secret_value())
    return bool(value)


def _url_password(url: str) -> str | None:
    try:
        pw = urlsplit(url).password
    except ValueError:
        return None
    return unquote(pw) if pw else None


def load_settings(**overrides: Any) -> Settings:
    """Settings from the environment, with secrets registered for redaction.

    Raises ConfigError (not a pydantic traceback) naming every missing or invalid variable.
    """
    try:
        settings = Settings(**overrides)
    except ValidationError as e:
        lines = []
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"]).upper()
            msg = err["msg"].removeprefix("Value error, ")
            lines.append(f"  - {loc}: {msg}" if loc else f"  - {msg}")
        raise ConfigError("invalid settings:\n" + "\n".join(lines)) from None
    install_log_redaction()
    for value in settings.secret_values():
        register_secret(value)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process-wide Settings. Call at start-up so a bad config stops the service at once."""
    return load_settings()
