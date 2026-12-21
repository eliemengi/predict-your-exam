"""Content-addressed archive of annotation-related files (Phase 6.1).

Annotation files evolve (convention revisions, human review). Snapshots and evaluation runs record
the sha256 of the bytes they used; to keep them reproducible after a file changes, every version is
archived under ``data/annotations/archive/<sha256>.yaml`` (exclusive create, append-only) and can
be loaded back by its hash. Loading always re-verifies the hash.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from exampredict.config import Settings


class ArchiveError(RuntimeError):
    pass


def archive_dir(settings: Settings) -> Path:
    return settings.annotations_dir / "archive"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def interim_archive_dir(settings: Settings) -> Path:
    return settings.interim_dir / "archive"


def archive_bytes(settings: Settings, data: bytes, suffix: str = ".yaml", directory: Path | None = None) -> str:
    """Store ``data`` under its sha256 (idempotent; an existing entry must be byte-identical)."""
    sha = sha256_bytes(data)
    d = directory or archive_dir(settings)
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"{sha}{suffix}"
    if target.exists():
        if target.read_bytes() != data:
            raise ArchiveError(f"archive entry {sha[:12]} exists with different bytes")
        return sha
    with target.open("xb") as fh:
        fh.write(data)
    return sha


def archive_file(settings: Settings, path: Path) -> str:
    return archive_bytes(settings, path.read_bytes())


def archive_interim(settings: Settings, path: Path) -> str:
    """Archive a derived interim file (segments.json, manifest.json) by content; they carry
    timestamps, so every ingest yields a new version that snapshots may pin."""
    return archive_bytes(settings, path.read_bytes(), path.suffix, interim_archive_dir(settings))


def resolve(settings: Settings, path: Path, sha256: str | None, directory: Path | None = None) -> Path:
    """The file holding the requested version: ``path`` itself if it matches (or no pin is given),
    otherwise the archived copy. Raises if the pinned version is unavailable or corrupted."""
    if sha256 is None:
        return path
    if path.exists() and sha256_bytes(path.read_bytes()) == sha256:
        return path
    suffix = path.suffix if directory is not None else ".yaml"
    archived = (directory or archive_dir(settings)) / f"{sha256}{suffix}"
    if not archived.exists():
        raise ArchiveError(f"{path.name}: pinned version {sha256[:12]} is neither current nor archived")
    if sha256_bytes(archived.read_bytes()) != sha256:
        raise ArchiveError(f"archive entry {sha256[:12]} is corrupted (hash mismatch)")
    return archived
