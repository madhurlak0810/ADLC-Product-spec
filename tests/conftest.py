from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import make_url

from adlc.model.tiers import ModelEndpoint, Tier

if TYPE_CHECKING:
    from adlc.common.object_store import S3Store
    from adlc.common.secrets import VaultSecrets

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


@pytest.fixture
def hosted_endpoints() -> list[ModelEndpoint]:
    """Like the platform endpoints of migration 0003, for tests that need no database."""
    return [
        ModelEndpoint(id, "hosted", tier, price_in, price_out, window,
                      base_url="http://engine/v1", supports_json_schema=True)
        for id, tier, price_in, price_out, window in (
            ("hosted/small", Tier.SMALL, 0.05, 0.10, 32_768),
            ("hosted/coder-medium", Tier.MEDIUM, 0.20, 0.60, 65_536),
            ("hosted/coder-large", Tier.LARGE, 0.60, 1.80, 131_072),
        )
    ]  # fmt: skip


# --- Postgres ------------------------------------------------------------------------------
#
# `pg` gives a throwaway database, bootstrapped and migrated to head, on a real Postgres:
#   1. ADLC_TEST_ADMIN_URL, a superuser URL to an existing server (e.g. the compose service:
#      postgresql://adlc:adlc@localhost:5432/postgres), or else
#   2. a pgvector container started with testcontainers (needs Docker).
# With neither, database tests are skipped, unless ADLC_REQUIRE_DB=1 (as in CI), which turns
# that into an error so CI can never pass by skipping them.


@dataclass(frozen=True)
class PgUrls:
    admin: str  # superuser, connected to the test database
    migrator: str  # adlc_migrator: owns the schema, runs migrations
    app: str  # adlc_app: what services use; RLS applies


def _libpq(url: str, **parts: str) -> str:
    """URL psycopg.connect accepts, with user/password/database swapped as asked."""
    return make_url(url).set(drivername="postgresql", **parts).render_as_string(hide_password=False)


@contextmanager
def _admin_url() -> Iterator[str]:
    if url := os.environ.get("ADLC_TEST_ADMIN_URL"):
        yield url
        return
    try:
        from testcontainers.postgres import PostgresContainer

        container = PostgresContainer("pgvector/pgvector:pg16", driver=None)
        container.start()
    except Exception as exc:  # noqa: BLE001 - no testcontainers, or no Docker daemon
        message = f"no Postgres for database tests (set ADLC_TEST_ADMIN_URL or run Docker): {exc}"
        if os.environ.get("ADLC_REQUIRE_DB") == "1":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture(scope="session")
def pg() -> Iterator[PgUrls]:
    import psycopg

    from adlc.common import migrations

    with _admin_url() as server_url:
        dbname = f"adlc_test_{secrets.token_hex(4)}"
        with psycopg.connect(_libpq(server_url), autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{dbname}"')
        urls = PgUrls(
            admin=_libpq(server_url, database=dbname),
            migrator=_libpq(
                server_url, username="adlc_migrator", password="adlc_migrator", database=dbname
            ),
            app=_libpq(server_url, username="adlc_app", password="adlc_app", database=dbname),
        )
        try:
            with psycopg.connect(urls.admin, autocommit=True) as conn:
                conn.execute(migrations.BOOTSTRAP_SQL.read_text())
            migrations.upgrade(urls.migrator)
            yield urls
        finally:
            with psycopg.connect(_libpq(server_url), autocommit=True) as conn:
                conn.execute(f'DROP DATABASE IF EXISTS "{dbname}" WITH (FORCE)')


# --- Vault ---------------------------------------------------------------------------------
#
# `vault` gives a VaultSecrets client on a real Vault with the `tenants/` and `platform/` KV v2
# mounts in place:
#   1. ADLC_TEST_VAULT_ADDR (+ ADLC_TEST_VAULT_TOKEN, default `dev`), which `make test` sets to
#      the compose Vault when it is running, or else
#   2. a hashicorp/vault dev-mode container started with testcontainers (needs Docker).
# With neither, Vault tests are skipped, unless ADLC_REQUIRE_VAULT=1 (as in CI).

VAULT_IMAGE = "hashicorp/vault:1.21.4"  # same tag as docker-compose.yml


@contextmanager
def _vault_server() -> Iterator[tuple[str, str]]:
    if addr := os.environ.get("ADLC_TEST_VAULT_ADDR"):
        yield addr, os.environ.get("ADLC_TEST_VAULT_TOKEN", "dev")
        return
    token = secrets.token_hex(16)
    try:
        from testcontainers.core.container import DockerContainer

        container = (
            DockerContainer(VAULT_IMAGE)
            .with_env("VAULT_DEV_ROOT_TOKEN_ID", token)
            .with_exposed_ports(8200)
            .with_kwargs(cap_add=["IPC_LOCK"])
        )
        container.start()
    except Exception as exc:  # noqa: BLE001 - no testcontainers, or no Docker daemon
        message = f"no Vault for Vault tests (set ADLC_TEST_VAULT_ADDR or run Docker): {exc}"
        if os.environ.get("ADLC_REQUIRE_VAULT") == "1":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    try:
        host, port = container.get_container_host_ip(), container.get_exposed_port(8200)
        yield f"http://{host}:{port}", token
    finally:
        container.stop()


def _ensure_kv_mounts(addr: str, token: str, mounts: tuple[str, ...]) -> None:
    import time

    import httpx

    with httpx.Client(base_url=addr, headers={"X-Vault-Token": token}, timeout=5) as http:
        deadline = time.monotonic() + 30
        while True:  # a fresh container takes a moment to come up
            try:
                if http.get("/v1/sys/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                pytest.fail(f"Vault at {addr} did not become ready", pytrace=False)
            time.sleep(0.5)
        existing = http.get("/v1/sys/mounts").raise_for_status().json()
        existing = existing.get("data", existing)
        for m in mounts:
            if f"{m}/" not in existing:
                http.post(
                    f"/v1/sys/mounts/{m}", json={"type": "kv", "options": {"version": "2"}}
                ).raise_for_status()


@pytest.fixture(scope="session")
def vault() -> Iterator[VaultSecrets]:
    from adlc.common.secrets import VaultSecrets

    with _vault_server() as (addr, token):
        _ensure_kv_mounts(addr, token, ("tenants", "platform"))
        with VaultSecrets(addr, token=token) as client:
            yield client


# --- MinIO ---------------------------------------------------------------------------------
#
# `s3` gives an S3Store on a real MinIO with the `skills` bucket in place:
#   1. ADLC_TEST_S3_URL (+ ADLC_TEST_S3_ACCESS_KEY and ADLC_TEST_S3_SECRET_KEY, default the
#      .env.example ones), which `make test` sets to the compose MinIO when it is running, or else
#   2. a MinIO container started with testcontainers (needs Docker).
# With neither, these tests are skipped, unless ADLC_REQUIRE_S3=1 (as in CI).

MINIO_IMAGE = "bitnamilegacy/minio:2025.7.23-debian-12-r5"  # same tag as docker-compose.yml


@contextmanager
def _s3_server() -> Iterator[tuple[str, str, str]]:
    access_key = os.environ.get("ADLC_TEST_S3_ACCESS_KEY", "adlc")
    secret_key = os.environ.get("ADLC_TEST_S3_SECRET_KEY", "adlc-dev-secret")
    if url := os.environ.get("ADLC_TEST_S3_URL"):
        yield url, access_key, secret_key
        return
    try:
        from testcontainers.core.container import DockerContainer

        container = (
            DockerContainer(MINIO_IMAGE)
            .with_env("MINIO_ROOT_USER", access_key)
            .with_env("MINIO_ROOT_PASSWORD", secret_key)
            .with_exposed_ports(9000)
        )
        container.start()
    except Exception as exc:  # noqa: BLE001 - no testcontainers, or no Docker daemon
        message = f"no MinIO for object store tests (set ADLC_TEST_S3_URL or run Docker): {exc}"
        if os.environ.get("ADLC_REQUIRE_S3") == "1":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    try:
        host, port = container.get_container_host_ip(), container.get_exposed_port(9000)
        yield f"http://{host}:{port}", access_key, secret_key
    finally:
        container.stop()


@pytest.fixture(scope="session")
def s3() -> Iterator[S3Store]:
    import time

    import httpx

    from adlc.common.object_store import S3Store

    with _s3_server() as (url, access_key, secret_key):
        store = S3Store(url, access_key, secret_key)
        deadline = time.monotonic() + 60
        while True:  # a fresh container takes a moment to come up
            try:
                store.ensure_bucket("skills")
                break
            except httpx.HTTPError as exc:
                if time.monotonic() > deadline:
                    pytest.fail(f"MinIO at {url} did not become ready: {exc}", pytrace=False)
                time.sleep(0.5)
        yield store
        store.close()
