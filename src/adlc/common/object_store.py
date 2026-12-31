"""S3-compatible object store: MinIO locally, S3 or a compatible service elsewhere."""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC, datetime
from urllib.parse import quote, urlsplit

import httpx

from adlc.common.config import Settings


class ObjectNotFoundError(LookupError):
    pass


class S3Store:
    """Minimal S3 client (path-style, SigV4). Safe to share between threads.

    The first segment of a key is the bucket: `skills/sha256/ab12.tar.gz` goes to bucket
    `skills`. `put` returns the object's `s3://bucket/key` URI, which is what `get` takes.
    """

    def __init__(self, endpoint: str, access_key: str, secret_key: str, region: str = "us-east-1"):
        self.endpoint = endpoint.rstrip("/")
        self.host = urlsplit(self.endpoint).netloc
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.http = httpx.Client(timeout=30)

    @classmethod
    def from_settings(cls, settings: Settings) -> S3Store:
        settings.require("object_store_url", "object_store_access_key", "object_store_secret_key")
        return cls(
            settings.object_store_url,
            settings.object_store_access_key,
            settings.object_store_secret_key.get_secret_value(),
            settings.object_store_region,
        )

    def close(self) -> None:
        self.http.close()

    def put(self, key: str, data: bytes) -> str:
        bucket, _, obj = key.partition("/")
        if not bucket or not obj:
            raise ValueError(f"object key {key!r} has no bucket prefix")
        self._request("PUT", f"/{bucket}/{obj}", data).raise_for_status()
        return f"s3://{bucket}/{obj}"

    def get(self, uri: str) -> bytes:
        scheme, _, path = uri.partition("://")
        if scheme != "s3" or "/" not in path:
            raise ValueError(f"not an s3://bucket/key URI: {uri!r}")
        r = self._request("GET", f"/{path}")
        if r.status_code == 404:
            raise ObjectNotFoundError(f"{uri} is not in the object store")
        return r.raise_for_status().content

    def ensure_bucket(self, bucket: str) -> bool:
        """Create the bucket if it is missing. Returns True if it was created."""
        if self._request("HEAD", f"/{bucket}").status_code == 200:
            return False
        self._request("PUT", f"/{bucket}").raise_for_status()
        return True

    def _request(self, method: str, path: str, body: bytes = b"") -> httpx.Response:
        path = quote(path, safe="/-_.~")
        now = datetime.now(UTC)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        day = now.strftime("%Y%m%d")
        payload_hash = hashlib.sha256(body).hexdigest()
        headers = {"host": self.host, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
        signed = ";".join(sorted(headers))
        canonical = "\n".join(
            [
                method,
                path,
                "",
                "".join(f"{k}:{headers[k]}\n" for k in sorted(headers)),
                signed,
                payload_hash,
            ]
        )
        scope = f"{day}/{self.region}/s3/aws4_request"
        to_sign = "\n".join(
            ["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()]
        )
        key = f"AWS4{self.secret_key}".encode()
        for part in (day, self.region, "s3", "aws4_request"):
            key = hmac.new(key, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
        headers["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{scope}, "
            f"SignedHeaders={signed}, Signature={signature}"
        )
        return self.http.request(method, self.endpoint + path, content=body, headers=headers)
