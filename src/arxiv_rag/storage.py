"""Raw-document storage: S3 in production, local filesystem in development."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import Settings, get_settings


class DocumentStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> str: ...
    def get(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def uri(self, key: str) -> str: ...


class LocalStore:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"invalid key: {key}")
        return p

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return str(p)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def uri(self, key: str) -> str:
        return str(self._path(key))


class S3Store:
    def __init__(self, bucket: str, prefix: str = "", region: str | None = None):
        import boto3

        self.bucket = bucket
        self.prefix = prefix
        self.s3 = boto3.client("s3", region_name=region)

    def _key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> str:
        self.s3.put_object(
            Bucket=self.bucket, Key=self._key(key), Body=data, ContentType=content_type
        )
        return f"s3://{self.bucket}/{self._key(key)}"

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._key(key)}"

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise


def get_store(settings: Settings | None = None) -> DocumentStore:
    s = settings or get_settings()
    if s.s3_bucket:
        return S3Store(s.s3_bucket, s.s3_prefix, s.aws_region)
    return LocalStore(s.local_storage_dir)
