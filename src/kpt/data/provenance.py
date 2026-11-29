"""Provenance manifests: every raw file the lab reads is recorded with its source, retrieval time, licence note and
SHA-256, so any exported number can be traced back to the bytes it came from."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Manifest:
    """JSON manifest {relative path: record} stored next to the raw files."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.records = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def add(self, rel: str, **record) -> None:
        self.records[rel] = record

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def digest(self) -> str:
        """One hash over all record hashes: identifies a dataset version."""
        parts = [f"{k}:{v.get('sha256', '')}" for k, v in sorted(self.records.items())]
        return sha256_bytes("\n".join(parts).encode())[:16]
