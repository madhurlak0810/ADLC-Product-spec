"""Tenant and platform secrets in Vault (KV v2).

Tenant secrets (BYO model keys, Git tokens) live at `<tenant_mount>/<tenant_id>/<name>`, one
subtree per tenant, so a Vault policy can grant a service `tenants/data/{{identity}}/*` and
nothing wider. Platform secrets (the usage-event signing key) live under `<platform_mount>/`.
Each secret is one KV entry `{"value": "..."}`.

    vault = VaultSecrets.from_settings(get_settings())
    vault.put("t_acme", "openai-api-key", "sk-...")
    vault.get("t_acme", "openai-api-key").get_secret_value()

Values come back as SecretStr and are registered with adlc.common.redaction, so they are masked
if they ever reach a log line or span. Errors never include a secret value.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Self

import httpx
from pydantic import SecretStr

from adlc.common.config import ConfigError, Settings
from adlc.common.redaction import register_secret

# One path segment each: no `/`, cannot start with `.`, so no `..` and no way into another
# tenant's subtree.
_TENANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class VaultError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class SecretNotFound(VaultError, KeyError):
    def __str__(self) -> str:  # KeyError would repr() the message
        return str(self.args[0])


class VaultSecrets:
    def __init__(
        self,
        addr: str,
        *,
        token: str | SecretStr | None = None,
        role_id: str | None = None,
        secret_id: str | SecretStr | None = None,
        namespace: str = "",
        tenant_mount: str = "tenants",
        platform_mount: str = "platform",
        timeout_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ):
        if not addr:
            raise ConfigError("VAULT_ADDR is not set")
        self._token = _plain(token)
        self._role_id = role_id or ""
        self._secret_id = _plain(secret_id)
        if not self._token and not (self._role_id and self._secret_id):
            raise ConfigError("Vault needs VAULT_TOKEN, or VAULT_ROLE_ID and VAULT_SECRET_ID")
        register_secret(self._token)
        register_secret(self._secret_id)
        headers = {"X-Vault-Namespace": namespace} if namespace else {}
        self._http = httpx.Client(
            base_url=addr.rstrip("/") + "/v1/",
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )
        self.tenant_mount = tenant_mount.strip("/")
        self.platform_mount = platform_mount.strip("/")
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> VaultSecrets:
        approle = settings.vault_auth_method == "approle"
        return cls(
            settings.vault_addr,
            token=None if approle else settings.vault_token,
            role_id=settings.vault_role_id if approle else None,
            secret_id=settings.vault_secret_id if approle else None,
            namespace=settings.vault_namespace,
            tenant_mount=settings.vault_tenant_mount,
            platform_mount=settings.vault_platform_mount,
            **kwargs,
        )

    # --- tenant secrets ---------------------------------------------------------------------

    def get(self, tenant_id: str, name: str) -> SecretStr:
        """The latest version of a tenant's secret. Raises SecretNotFound if there is none."""
        return self._read(self.tenant_mount, _tenant_path(tenant_id, name))

    def put(self, tenant_id: str, name: str, value: str | SecretStr) -> int:
        """Store a new version of a tenant's secret. Returns the KV version number."""
        return self._write(self.tenant_mount, _tenant_path(tenant_id, name), value)

    def delete(self, tenant_id: str, name: str) -> None:
        """Remove the secret and all its versions. No error if it does not exist."""
        self._request("DELETE", f"{self.tenant_mount}/metadata/{_tenant_path(tenant_id, name)}")

    # --- platform secrets -------------------------------------------------------------------

    def get_platform(self, name: str) -> SecretStr:
        return self._read(self.platform_mount, _check(_NAME, name, "secret name"))

    def put_platform(self, name: str, value: str | SecretStr) -> int:
        return self._write(self.platform_mount, _check(_NAME, name, "secret name"), value)

    def delete_platform(self, name: str) -> None:
        self._request(
            "DELETE", f"{self.platform_mount}/metadata/{_check(_NAME, name, 'secret name')}"
        )

    # --- plumbing ---------------------------------------------------------------------------

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _read(self, mount: str, path: str) -> SecretStr:
        r = self._request("GET", f"{mount}/data/{path}", missing_ok=True)
        if r is None:
            raise SecretNotFound(f"no secret at {mount}/{path}", 404)
        data = (r.json().get("data") or {}).get("data") or {}
        if "value" not in data:  # deleted version, or written by something else
            raise SecretNotFound(f"no value at {mount}/{path}", 404)
        value = str(data["value"])
        register_secret(value)
        return SecretStr(value)

    def _write(self, mount: str, path: str, value: str | SecretStr) -> int:
        plain = _plain(value)
        register_secret(plain)
        r = self._request("POST", f"{mount}/data/{path}", json={"data": {"value": plain}})
        assert r is not None
        return int(r.json()["data"]["version"])

    def _request(
        self, method: str, path: str, *, json: Any = None, missing_ok: bool = False
    ) -> httpx.Response | None:
        for attempt in (1, 2):
            try:
                r = self._http.request(
                    method, path, json=json, headers={"X-Vault-Token": self._client_token()}
                )
            except httpx.HTTPError as e:
                raise VaultError(f"Vault {method} {path}: {type(e).__name__}") from None
            # An expired AppRole token: log in again once.
            if r.status_code == 403 and attempt == 1 and self._role_id:
                with self._lock:
                    self._token = ""
                continue
            break
        if r.status_code == 404 and missing_ok:
            return None
        if r.status_code >= 400:
            raise VaultError(f"Vault {method} {path}: {r.status_code} {_errors(r)}", r.status_code)
        return r

    def _client_token(self) -> str:
        with self._lock:
            if not self._token:
                self._token = self._approle_login()
            return self._token

    def _approle_login(self) -> str:
        try:
            r = self._http.post(
                "auth/approle/login", json={"role_id": self._role_id, "secret_id": self._secret_id}
            )
        except httpx.HTTPError as e:
            raise VaultError(f"Vault AppRole login: {type(e).__name__}") from None
        if r.status_code >= 400:
            raise VaultError(f"Vault AppRole login: {r.status_code} {_errors(r)}", r.status_code)
        token = str(r.json()["auth"]["client_token"])
        register_secret(token)
        return token


def load_usage_signing_key(settings: Settings, vault: VaultSecrets | None = None) -> SecretStr:
    """The hex Ed25519 key that signs usage events.

    Dev: USAGE_SIGNING_KEY (empty means EventSigner generates a throwaway key). Elsewhere: Vault,
    at `<platform_mount>/<usage_signing_key_path>`, and a missing key stops start-up.
    """
    if settings.is_dev:
        return settings.usage_signing_key
    owned = vault is None
    vault = vault or VaultSecrets.from_settings(settings)
    try:
        key = vault.get_platform(settings.usage_signing_key_path)
    except SecretNotFound:
        raise ConfigError(
            f"usage signing key not found in Vault at "
            f"{settings.vault_platform_mount}/{settings.usage_signing_key_path}"
        ) from None
    finally:
        if owned:
            vault.close()
    if not key.get_secret_value():
        raise ConfigError("usage signing key in Vault is empty")
    return key


def _tenant_path(tenant_id: str, name: str) -> str:
    return f"{_check(_TENANT_ID, tenant_id, 'tenant id')}/{_check(_NAME, name, 'secret name')}"


def _check(pattern: re.Pattern[str], value: str, what: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"invalid {what}: {value!r}")
    return value


def _plain(value: str | SecretStr | None) -> str:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return value or ""


def _errors(r: httpx.Response) -> str:
    try:
        return "; ".join(r.json().get("errors") or []) or r.reason_phrase
    except ValueError:
        return r.reason_phrase
