"""Discover source documents, extract archives safely, hash, scan, classify -> manifest.json.

Original files in the source directory are only ever opened read-only.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from exampredict.extract import pdf_text, security
from exampredict.ingest import classify, safe_zip

SUPPORTED_ARCHIVES = {".zip"}


@dataclass
class ManifestEntry:
    doc_key: str
    sha256: str
    size_bytes: int
    source_path: str               # relative to source dir, or path inside archive
    source_container: str | None   # archive file name if extracted from an archive
    container_sha256: str | None
    local_path: str                # where the bytes can be read (original or data/raw copy)
    name_encoding: str | None
    page_count: int
    pdf_metadata: dict[str, Any]
    security_scan: dict[str, Any]
    doc_type: str
    classification_confidence: float
    classification_evidence: str
    version_label: str | None
    title: str | None
    duplicate_of: str | None = None
    notes: list[str] = field(default_factory=list)
    first_observed_at: str | None = None  # first time these bytes were seen in the workspace (stable)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_STAND = re.compile(r"Stand:\s*([0-9]{1,2}\.\s*[A-Za-zäÄ]+\s+[0-9]{4})")


def _describe_pdf(path: Path) -> tuple[int, dict[str, Any], dict[str, Any], str, str | None, str | None]:
    doc = pdf_text.open_pdf(path)
    try:
        md = pdf_text.pdf_metadata(doc)
        scan = security.scan(doc)
        first = "\n".join(pdf_text.fix_tex_umlauts(doc[i].get_text())[0] for i in range(min(2, doc.page_count)))
        m = _STAND.search(first)
        title = next((ln.strip() for ln in first.splitlines() if ln.strip()), None)
        return doc.page_count, md, scan, first, (m.group(1) if m else None), title
    finally:
        doc.close()


def build_manifest(source_dir: Path, raw_dir: Path) -> list[ManifestEntry]:
    source_dir = source_dir.resolve()
    entries: list[ManifestEntry] = []
    for path in sorted(p for p in source_dir.iterdir() if p.is_file()):
        suffix = path.suffix.lower()
        rel = unicodedata.normalize("NFC", path.name)
        if suffix == ".pdf":
            entries.append(_entry_for(path, rel, None, None, None))
        elif suffix in SUPPORTED_ARCHIVES:
            container_sha = sha256_file(path)
            dest = raw_dir / unicodedata.normalize("NFC", path.stem)
            zentries = {e.raw_name: e for e in safe_zip.list_entries(path)}
            for zentry, target, _digest in safe_zip.extract_all(path, dest):
                if target.suffix.lower() != ".pdf":
                    entries.append(ManifestEntry(  # recorded, not processed
                        doc_key=f"{rel}:{zentry.name}", sha256=_digest, size_bytes=zentry.file_size,
                        source_path=zentry.name, source_container=rel, container_sha256=container_sha,
                        local_path=str(target), name_encoding=zentries[zentry.raw_name].encoding, page_count=0,
                        pdf_metadata={}, security_scan={}, doc_type="unsupported", classification_confidence=0.0,
                        classification_evidence="non-PDF archive member", version_label=None, title=None))
                    continue
                entries.append(_entry_for(target, zentry.name, rel, container_sha, zentry.encoding))
    # exact duplicates (same bytes in different places)
    seen: dict[str, str] = {}
    for e in entries:
        if e.sha256 in seen:
            e.duplicate_of = seen[e.sha256]
        else:
            seen[e.sha256] = e.doc_key
    return entries


def _entry_for(path: Path, rel: str, container: str | None, container_sha: str | None,
               encoding: str | None) -> ManifestEntry:
    pages, md, scan, first, stand, title = _describe_pdf(path)
    cls = classify.classify(first, rel)
    doc_key = f"{container}:{rel}" if container else f"root:{rel}"
    return ManifestEntry(
        doc_key=doc_key, sha256=sha256_file(path), size_bytes=path.stat().st_size, source_path=rel,
        source_container=container, container_sha256=container_sha, local_path=str(path),
        name_encoding=encoding, page_count=pages, pdf_metadata=md, security_scan=scan,
        doc_type=cls.doc_type, classification_confidence=cls.confidence,
        classification_evidence=cls.evidence, version_label=stand, title=title)


def _file_first_seen(path: Path) -> dt.datetime | None:
    """File-system creation time (st_birthtime) where the platform records it."""
    try:
        t = getattr(path.stat(), "st_birthtime", None)
    except OSError:
        return None
    return dt.datetime.fromtimestamp(t, dt.timezone.utc) if t else None


def write_manifest(entries: list[ManifestEntry], path: Path) -> None:
    """``first_observed_at`` is carried forward per content hash from the previous manifest, so
    re-running ingest never moves the first observation of a document (it proxies availability
    of undated material). New content: the earliest of file creation time and now."""
    now = dt.datetime.now(dt.timezone.utc)
    prev = {}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        prev = {e["sha256"]: e.get("first_observed_at") or old.get("generated_at") for e in old.get("entries", [])}
    for e in entries:
        if e.first_observed_at is None:
            cands = [now] + [t for t in (_file_first_seen(Path(e.local_path)),) if t is not None]
            if prev.get(e.sha256):
                cands.append(dt.datetime.fromisoformat(prev[e.sha256]))
            e.first_observed_at = min(cands).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": now.isoformat(),
        "n_entries": len(entries),
        "entries": [asdict(e) for e in entries],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def read_manifest(path: Path) -> list[ManifestEntry]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [ManifestEntry(**e) for e in data["entries"]]
