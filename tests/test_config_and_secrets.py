"""Settings (adlc.common.config), redaction (adlc.common.redaction) and Vault secrets
(adlc.common.secrets). The `vault`-marked tests run against a real Vault (see conftest)."""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from adlc.common import redaction
from adlc.common.config import ConfigError, Settings, load_settings
from adlc.common.secrets import (
    SecretNotFound,
    VaultError,
    VaultSecrets,
    load_usage_signing_key,
)
from adlc.observability.tracing import step_span

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests see only the env they set, not the developer's shell or .env."""
    fields = {f.upper() for f in Settings.model_fields}
    for name in list(os.environ):
        ours = name.startswith(("ADLC_", "VAULT_", "OBJECT_STORE_", "MINIO_")) or name in fields
        if ours and not name.startswith(("ADLC_TEST_", "ADLC_REQUIRE_")):
            monkeypatch.delenv(name, raising=False)


def settings(**kw: object) -> Settings:
    return load_settings(_env_file=None, **kw)


PROD_OK: dict[str, str] = {
    "env": "prod",
    "database_url": "postgresql://adlc_app:pg-pass-123@db:5432/adlc",
    "vault_addr": "https://vault:8200",
    "vault_token": "hvs.prod-token-abc",
    "object_store_url": "https://s3.example",
    "object_store_access_key": "AKIAEXAMPLE",
    "object_store_secret_key": "s3-secret-xyz",
    "stripe_api_key": "sk_live_example_123",
}


# --- Settings ----------------------------------------------------------------------------------


def test_dev_needs_nothing() -> None:
    s = settings()
    assert s.env == "dev" and s.is_dev
    assert s.redis_url == "redis://localhost:6379/0"
    assert s.vault_tenant_mount == "tenants"


def test_env_example_loads_in_dev() -> None:
    s = load_settings(_env_file=ROOT / ".env.example")
    assert s.database_url.startswith("postgresql://adlc_app:")
    assert s.object_store_url == "http://localhost:9000"
    # MinIO root credentials stand in for the object store ones in dev.
    assert s.object_store_access_key == "adlc"
    assert s.object_store_secret_key.get_secret_value() == "adlc-dev-secret"
    assert s.vault_token.get_secret_value() == "dev"


def test_env_vars_override_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("REDIS_URL=redis://from-file:6379/0\nKAFKA_BROKERS=file:9092\n")
    monkeypatch.setenv("KAFKA_BROKERS", "env:9092")
    s = load_settings(_env_file=env_file)
    assert s.redis_url == "redis://from-file:6379/0"
    assert s.kafka_brokers == "env:9092"


def test_prod_lists_every_missing_value() -> None:
    with pytest.raises(ConfigError) as e:
        settings(env="prod")
    msg = str(e.value)
    for var in (
        "DATABASE_URL",
        "VAULT_ADDR",
        "VAULT_TOKEN",
        "OBJECT_STORE_URL",
        "OBJECT_STORE_ACCESS_KEY",
        "OBJECT_STORE_SECRET_KEY",
        "STRIPE_API_KEY",
    ):
        assert var in msg
    assert "ADLC_ENV=prod" in msg


def test_staging_does_not_need_stripe() -> None:
    kw = {**PROD_OK, "env": "staging", "stripe_api_key": ""}
    assert settings(**kw).env == "staging"


def test_approle_needs_role_and_secret_id() -> None:
    kw = {**PROD_OK, "vault_auth_method": "approle", "vault_token": ""}
    with pytest.raises(ConfigError, match="VAULT_ROLE_ID, VAULT_SECRET_ID"):
        settings(**kw)
    s = settings(**kw, vault_role_id="role", vault_secret_id="sid-123456")
    assert s.vault_auth_method == "approle"


def test_signing_key_env_var_refused_outside_dev() -> None:
    with pytest.raises(ConfigError, match="USAGE_SIGNING_KEY must not be set outside dev"):
        settings(**PROD_OK, usage_signing_key="ab" * 32)


def test_invalid_env_is_a_clear_error() -> None:
    with pytest.raises(ConfigError, match="ADLC_ENV"):
        load_settings(_env_file=None, ADLC_ENV="production")


def test_repr_and_str_hide_secrets() -> None:
    s = settings(**PROD_OK)
    for text in (repr(s), str(s)):
        for secret in ("pg-pass-123", "hvs.prod-token-abc", "s3-secret-xyz", "sk_live_example_123"):
            assert secret not in text
    assert "postgresql://adlc_app:**********@db:5432/adlc" in repr(s)
    assert "AKIAEXAMPLE" in repr(s)  # access key ids are identifiers, not secrets


def test_require_names_missing_settings() -> None:
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        settings().require("database_url", "redis_url")


@pytest.mark.parametrize("module", ["adlc.edge.app", "adlc.model.gateway.app"])
def test_services_start_from_env_example_alone(tmp_path: Path, module: str) -> None:
    (tmp_path / ".env").write_text((ROOT / ".env.example").read_text())
    r = _import_in(tmp_path, module, {})
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("module", ["adlc.edge.app", "adlc.model.gateway.app"])
def test_services_fail_fast_outside_dev(tmp_path: Path, module: str) -> None:
    r = _import_in(tmp_path, module, {"ADLC_ENV": "prod"})
    assert r.returncode != 0
    assert "ConfigError" in r.stderr and "DATABASE_URL" in r.stderr


def _import_in(cwd: Path, module: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "SYSTEMROOT")}
    return subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=cwd,
        env={**base, "PYTHONPATH": str(SRC), **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# --- Redaction ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    ["authorization", "Authorization", "git_token", "api_key", "stripe_api_key", "x-vault-token",
     "db.password", "signing_key", "client_secret", "aws_secret_access_key"],
)  # fmt: skip
def test_secret_keys(key: str) -> None:
    assert redaction.is_secret_key(key)


@pytest.mark.parametrize(
    "key", ["tokens_in", "tokens_out", "idempotency_key", "skill", "model", "tier", "tenant_id"]
)
def test_ordinary_keys(key: str) -> None:
    assert not redaction.is_secret_key(key)


def test_span_attributes_are_redacted() -> None:
    leaked = "leaky-" + secrets.token_hex(8)
    redaction.register_secret(leaked)
    with step_span(
        "model.call",
        authorization="Bearer abc",
        git_token="ghp_x",
        error=f"upstream said: bad key {leaked}",
        key_obj=SecretStr("hidden"),
        tokens_in=12,
        model="hosted/small",
    ) as attrs:
        pass
    assert attrs["authorization"] == attrs["git_token"] == redaction.MASK
    assert attrs["key_obj"] == redaction.MASK
    assert leaked not in attrs["error"] and redaction.MASK in attrs["error"]
    assert attrs["tokens_in"] == 12 and attrs["model"] == "hosted/small"


def test_settings_secrets_are_masked_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    s = settings(**PROD_OK)
    log = logging.getLogger("adlc.test")
    with caplog.at_level(logging.INFO):
        log.info("connecting with %s and %s", s.database_url, s.stripe_api_key.get_secret_value())
        log.info("settings: %r", s)
        try:
            raise RuntimeError(f"boom {s.object_store_secret_key.get_secret_value()}")
        except RuntimeError:
            log.exception("failed")
    text = caplog.text + "".join(r.getMessage() for r in caplog.records)
    for secret in s.secret_values():
        assert secret not in text
    # (The user name may be masked too, if another test registered it as a password.)
    assert ":**********@db:5432/adlc and **********" in caplog.text


def test_short_values_are_not_masked_by_value() -> None:
    redaction.register_secret("dev")  # the dev root token; masking "dev" everywhere is noise
    assert redaction.scrub("dev mode") == "dev mode"


def test_mask_url() -> None:
    assert redaction.mask_url("redis://:pw@h:6379/0") == "redis://**********@h:6379/0"
    assert redaction.mask_url("http://localhost:8123") == "http://localhost:8123"


# --- VaultSecrets (no Vault: a fake transport) -------------------------------------------------


class FakeVault:
    """Just enough of the KV v2 and AppRole HTTP API."""

    def __init__(self, token: str = "root-token", approle: tuple[str, str] | None = None):
        self.token, self.approle = token, approle
        self.kv: dict[str, list[dict]] = {}
        self.logins = 0
        self.issued: set[str] = {token}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path.removeprefix("/v1/")
        if path == "auth/approle/login":
            body = json.loads(req.content)
            if self.approle != (body["role_id"], body["secret_id"]):
                return httpx.Response(400, json={"errors": ["invalid role or secret ID"]})
            self.logins += 1
            tok = f"approle-{self.logins}"
            self.issued.add(tok)
            return httpx.Response(200, json={"auth": {"client_token": tok}})
        if req.headers.get("X-Vault-Token") not in self.issued:
            return httpx.Response(403, json={"errors": ["permission denied"]})
        mount, kind, rest = path.split("/", 2)
        key = f"{mount}/{rest}"
        if kind == "data" and req.method == "POST":
            self.kv.setdefault(key, []).append(json.loads(req.content)["data"])
            return httpx.Response(200, json={"data": {"version": len(self.kv[key])}})
        if kind == "data" and req.method == "GET":
            if key not in self.kv:
                return httpx.Response(404, json={"errors": []})
            return httpx.Response(200, json={"data": {"data": self.kv[key][-1]}})
        if kind == "metadata" and req.method == "DELETE":
            self.kv.pop(key, None)
            return httpx.Response(204)
        return httpx.Response(405)


def fake_client(fake: FakeVault, **kw: object) -> VaultSecrets:
    kw.setdefault("token", fake.token)
    return VaultSecrets("http://vault.test", transport=httpx.MockTransport(fake), **kw)  # type: ignore[arg-type]


def test_paths_are_scoped_per_tenant() -> None:
    fake = FakeVault()
    v = fake_client(fake)
    v.put("t_acme", "openai-api-key", "sk-acme")
    v.put("t_other", "openai-api-key", "sk-other")
    assert set(fake.kv) == {"tenants/t_acme/openai-api-key", "tenants/t_other/openai-api-key"}
    assert v.get("t_acme", "openai-api-key").get_secret_value() == "sk-acme"


@pytest.mark.parametrize(
    ("tenant", "name"),
    [("../t_other", "k"), ("t_acme/../t_other", "k"), ("t_acme", "../k"), ("t_acme", "a/b"),
     ("", "k"), ("t_acme", ""), ("t_acme", ".hidden")],
)  # fmt: skip
def test_path_traversal_is_refused(tenant: str, name: str) -> None:
    v = fake_client(FakeVault())
    with pytest.raises(ValueError):
        v.get(tenant, name)
    with pytest.raises(ValueError):
        v.put(tenant, name, "x")


def test_missing_secret() -> None:
    v = fake_client(FakeVault())
    with pytest.raises(SecretNotFound, match="tenants/t_acme/nope"):
        v.get("t_acme", "nope")


def test_errors_do_not_include_values() -> None:
    fake = FakeVault()
    v = fake_client(fake, token="wrong-token-1")
    with pytest.raises(VaultError) as e:
        v.put("t_acme", "k", "the-value-123")
    assert e.value.status == 403
    assert "the-value-123" not in str(e.value) and "wrong-token-1" not in str(e.value)


def test_approle_logs_in_and_again_on_expiry() -> None:
    fake = FakeVault(approle=("role", "sid-abcdef"))
    v = fake_client(fake, token=None, role_id="role", secret_id="sid-abcdef")
    v.put("t_acme", "k", "v1")
    assert fake.logins == 1
    fake.issued.discard("approle-1")  # token expired
    assert v.get("t_acme", "k").get_secret_value() == "v1"
    assert fake.logins == 2


def test_needs_some_auth() -> None:
    with pytest.raises(ConfigError):
        VaultSecrets("http://vault.test")
    with pytest.raises(ConfigError, match="VAULT_ADDR"):
        VaultSecrets("", token="t")


def test_signing_key_from_env_in_dev() -> None:
    s = settings(usage_signing_key="ab" * 32)
    assert load_usage_signing_key(s).get_secret_value() == "ab" * 32


def test_signing_key_from_vault_outside_dev() -> None:
    fake = FakeVault()
    v = fake_client(fake)
    s = settings(**PROD_OK)
    with pytest.raises(ConfigError, match="platform/usage-signing-key"):
        load_usage_signing_key(s, v)
    v.put_platform("usage-signing-key", "cd" * 32)
    assert load_usage_signing_key(s, v).get_secret_value() == "cd" * 32


# --- VaultSecrets against a real Vault (the dev stack, or a container) -------------------------


@pytest.fixture
def tenant(vault: VaultSecrets) -> Iterator[tuple[str, list[str]]]:
    """A tenant id of its own per test, with its secrets deleted afterwards."""
    tid = f"t_test_{secrets.token_hex(4)}"
    names: list[str] = []
    yield tid, names
    for n in names:
        vault.delete(tid, n)


@pytest.mark.vault
def test_vault_round_trip(vault: VaultSecrets, tenant: tuple[str, list[str]]) -> None:
    tid, names = tenant
    names += ["git-token", "byo-model-key"]
    value = "ghp_" + secrets.token_hex(16)
    assert vault.put(tid, "git-token", value) == 1
    got = vault.get(tid, "git-token")
    assert isinstance(got, SecretStr) and got.get_secret_value() == value
    assert vault.put(tid, "git-token", value + "-rotated") == 2
    assert vault.get(tid, "git-token").get_secret_value() == value + "-rotated"
    assert value in redaction.registered_secrets()
    with pytest.raises(SecretNotFound):
        vault.get(tid, "byo-model-key")


@pytest.mark.vault
def test_vault_tenants_are_isolated(vault: VaultSecrets, tenant: tuple[str, list[str]]) -> None:
    tid, names = tenant
    names.append("k")
    vault.put(tid, "k", "mine-" + secrets.token_hex(4))
    with pytest.raises(SecretNotFound):
        vault.get(f"{tid}_other", "k")


@pytest.mark.vault
def test_vault_delete(vault: VaultSecrets, tenant: tuple[str, list[str]]) -> None:
    tid, _ = tenant
    vault.put(tid, "gone", "soon-" + secrets.token_hex(4))
    vault.delete(tid, "gone")
    with pytest.raises(SecretNotFound):
        vault.get(tid, "gone")
    vault.delete(tid, "gone")  # idempotent


@pytest.mark.vault
def test_vault_signing_key_outside_dev(vault: VaultSecrets) -> None:
    from adlc.common.events import EventSigner

    name = f"usage-signing-key-test-{secrets.token_hex(4)}"
    vault.put_platform(name, secrets.token_hex(32))
    try:
        s = settings(**PROD_OK, usage_signing_key_path=name)
        signer = EventSigner.from_hex(load_usage_signing_key(s, vault).get_secret_value())
        assert signer.public_key is not None
    finally:
        vault.delete_platform(name)
