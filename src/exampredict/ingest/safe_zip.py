"""Safe ZIP handling: Unicode-correct names, traversal/size/ratio checks, never overwrite."""
from __future__ import annotations

import hashlib
import stat
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MAX_ENTRY_BYTES = 100 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_RATIO = 200.0          # uncompressed / compressed, zip-bomb guard
MAX_ENTRIES = 10_000
_FORBIDDEN_CHARS = set('<>:"|?*') | {chr(c) for c in range(32)}


class UnsafeArchiveError(ValueError):
    pass


@dataclass(frozen=True)
class ZipEntry:
    raw_name: str
    name: str               # decoded, NFC-normalised, POSIX separators
    encoding: str           # utf-8-flag | utf-8 | cp850 | cp437
    is_dir: bool
    file_size: int
    compress_size: int


def decode_entry_name(info: zipfile.ZipInfo) -> tuple[str, str]:
    """Return (name, encoding_used). ZIP names without the UTF-8 flag are stored in an OEM code page."""
    if info.flag_bits & 0x800:
        return unicodedata.normalize("NFC", info.filename), "utf-8-flag"
    raw = info.filename.encode("cp437")  # zipfile decoded with cp437; recover the original bytes
    for enc in ("utf-8", "cp850"):
        try:
            return unicodedata.normalize("NFC", raw.decode(enc)), enc
        except UnicodeDecodeError:
            continue
    return info.filename, "cp437"


def validate_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or name.startswith(("/", "\\")):
        raise UnsafeArchiveError(f"absolute path in archive: {name!r}")
    if any(part in ("..", "") for part in p.parts if part != "."):
        raise UnsafeArchiveError(f"path traversal in archive: {name!r}")
    if any(":" in part for part in p.parts):
        raise UnsafeArchiveError(f"drive/stream specifier in archive: {name!r}")
    if any(ch in _FORBIDDEN_CHARS for ch in name.replace("/", "")):
        raise UnsafeArchiveError(f"forbidden character in archive name: {name!r}")
    return p


def list_entries(archive: Path) -> list[ZipEntry]:
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ENTRIES:
            raise UnsafeArchiveError("too many entries")
        total = 0
        entries: list[ZipEntry] = []
        for info in infos:
            name, enc = decode_entry_name(info)
            validate_name(name.rstrip("/"))
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise UnsafeArchiveError(f"symlink in archive: {name!r}")
            if info.flag_bits & 0x1:
                raise UnsafeArchiveError(f"encrypted entry: {name!r}")
            if info.file_size > MAX_ENTRY_BYTES:
                raise UnsafeArchiveError(f"entry too large: {name!r}")
            if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
                raise UnsafeArchiveError(f"suspicious compression ratio: {name!r}")
            total += info.file_size
            if total > MAX_TOTAL_BYTES:
                raise UnsafeArchiveError("archive too large when extracted")
            entries.append(ZipEntry(info.filename, name, enc, info.is_dir(), info.file_size, info.compress_size))
        return entries


def read_entry(archive: Path, raw_name: str) -> bytes:
    with zipfile.ZipFile(archive) as zf:
        info = zf.getinfo(raw_name)
        data = zf.read(info)
        if len(data) != info.file_size:
            raise UnsafeArchiveError(f"size mismatch for {raw_name!r}")
        return data


def extract_all(archive: Path, dest: Path) -> list[tuple[ZipEntry, Path, str]]:
    """Extract files below `dest`, keeping the (validated) relative structure.

    Existing files are never overwritten; an existing file with identical hash is accepted,
    a differing one raises.
    """
    dest = dest.resolve()
    out: list[tuple[ZipEntry, Path, str]] = []
    for entry in list_entries(archive):
        if entry.is_dir:
            continue
        rel = validate_name(entry.name)
        target = (dest / Path(*rel.parts)).resolve()
        if dest not in target.parents:
            raise UnsafeArchiveError(f"entry escapes destination: {entry.name!r}")
        data = read_entry(archive, entry.raw_name)
        digest = hashlib.sha256(data).hexdigest()
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise FileExistsError(f"refusing to overwrite differing file: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as fh:
                fh.write(data)
        out.append((entry, target, digest))
    return out
