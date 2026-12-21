"""Private local workspace: path safety, atomic and immutable writes, exclusive locks, semantic hashes.

The workspace (default ``<project>/data/pye``, override with ``PYE_HOME``) is git-ignored private
user data. It never contains copies of the course originals: sources are referenced by path and
sha256. Every path below the workspace is built from validated ids or fixed names, never from
document text.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import socket
import stat
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import yaml

from exampredict.config import PROJECT_ROOT

HOME_ENV = "PYE_HOME"
_SAFE_PART = set("abcdefghijklmnopqrstuvwxyz0123456789_-.")
_REPLACE_RETRIES = 20


class StoreError(RuntimeError):
    pass


class LockedError(StoreError):
    pass


def default_home() -> Path:
    env = os.environ.get(HOME_ENV)
    return Path(env) if env else PROJECT_ROOT / "data" / "pye"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# --------------------------------------------------------------------------- hashing
def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")


def semantic_hash(obj: Any) -> str:
    """sha256 of the canonical JSON. Callers pass only semantic content (no timestamps, no paths)."""
    return hashlib.sha256(canonical(obj)).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- link / reparse checks
def is_link_like(p: Path) -> bool:
    """Symlink, junction or any other reparse point (Windows)."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


class Workspace:
    """A private workspace root. All writes go through this object."""

    def __init__(self, home: Path | None = None):
        self.home = Path(home or default_home()).resolve()

    # ---------------------------------------------------------------- paths
    def path(self, *parts: str) -> Path:
        for part in parts:
            if not part or part in (".", "..") or not set(part.lower()) <= _SAFE_PART:
                raise StoreError(f"unsafe workspace path component {part!r}")
        p = self.home.joinpath(*parts)
        # refuse links anywhere between the workspace root and the target
        cur = self.home
        if is_link_like(cur):
            raise StoreError("workspace root is a link or reparse point")
        for part in parts:
            cur = cur / part
            if is_link_like(cur):
                raise StoreError(f"refusing to follow a link inside the workspace: {cur.name}")
        return p

    def guard_inputs(self, roots: list[Path]) -> None:
        """The workspace must not overlap any input root (never write into the input folders)."""
        for r in roots:
            if is_within(self.home, r) or is_within(r, self.home):
                raise StoreError("workspace and input folder overlap; choose separate locations")

    # ---------------------------------------------------------------- reads
    @staticmethod
    def read_json(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8"))

    @staticmethod
    def read_yaml(p: Path) -> Any:
        return yaml.safe_load(p.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- writes
    def write_atomic(self, p: Path, data: bytes) -> None:
        """Write to a unique temporary file next to the target, fsync, then replace (bounded retry on a
        transient Windows sharing violation)."""
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        with open(tmp, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        last: Exception | None = None
        for i in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp, p)
                return
            except PermissionError as exc:   # pragma: no cover - timing dependent
                last = exc
                time.sleep(0.05 * (i + 1))
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise StoreError(f"could not replace {p.name}: {last}")

    def write_json(self, p: Path, obj: Any) -> None:
        self.write_atomic(p, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")

    def write_yaml(self, p: Path, obj: Any) -> None:
        self.write_atomic(p, yaml.safe_dump(obj, allow_unicode=True, sort_keys=False, width=110).encode("utf-8"))

    def write_immutable(self, p: Path, data: bytes) -> bool:
        """Create-once write. Returns True if created, False if an identical file already exists; a different
        existing file is an error (immutable artifacts are never overwritten)."""
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            if p.read_bytes() == data:
                return False
            raise StoreError(f"immutable artifact {p.name} exists with different content")
        # complete temporary file first, then an atomic create-if-absent hard link: a crash never leaves a
        # truncated immutable artifact behind
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        with open(tmp, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, p)
            return True
        except FileExistsError:
            if p.read_bytes() == data:
                return False
            raise StoreError(f"immutable artifact {p.name} exists with different content") from None
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()

    def write_immutable_json(self, p: Path, obj: Any) -> bool:
        return self.write_immutable(p, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8")
                                    + b"\n")

    # ---------------------------------------------------------------- locks
    @contextlib.contextmanager
    def lock(self, name: str, purpose: str = "") -> Iterator[Path]:
        """Exclusive lock by create-exclusive. A concurrent writer fails safely with LockedError. Stale locks are
        never broken automatically (no process probing); see ``unlock``."""
        p = self.path("locks", f"{name}.lock")
        p.parent.mkdir(parents=True, exist_ok=True)
        info = {"pid": os.getpid(), "host": socket.gethostname(), "created_at": utcnow(), "purpose": purpose}
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = ""
            with contextlib.suppress(Exception):
                holder = p.read_text(encoding="utf-8")
            raise LockedError(f"{name} is locked by another writer: {holder.strip()} "
                              f"(if no other process is running, remove it with `unlock --force`)") from None
        try:
            os.write(fd, json.dumps(info).encode("utf-8"))
        finally:
            os.close(fd)
        try:
            yield p
        finally:
            with contextlib.suppress(FileNotFoundError):
                p.unlink()

    def unlock(self, name: str) -> bool:
        p = self.path("locks", f"{name}.lock")
        if p.exists():
            p.unlink()
            return True
        return False
