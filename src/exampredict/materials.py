"""Current-semester material registry (Phase 6.2): provenance and availability of new inputs.

Append-only JSON lines in ``data/materials/registry.jsonl`` (git-ignored). Registering a document
copies it, content-addressed, into ``data/materials/files/<sha256><suffix>`` (exclusive create;
the original is only read). Scope statements are recorded as their own entries and NEVER change the
target configuration automatically: official scope decisions stay separate from soft evidence.

Timestamps are kept apart on purpose:
* ``registered_at``      - when the application first observed the bytes (UTC; availability proxy);
* ``file_modified_at``   - file-system modification time of the original (local clock, informative);
* ``lecture_dates``      - dates of the teaching events the material records (with provenance);
* ``stated_on``          - date a scope statement was made (statements only).
None of these is cryptographic proof of when something existed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from exampredict.config import Settings

DOCUMENT_KINDS = ("lecture_notes", "slides", "exercise_sheet", "exercise_supplementary", "exercise_solution",
                  "script", "other_document")
STATEMENT_SOURCES = ("owner_reported_lecturer_statement", "official_document", "official_announcement")
SCOPE_VALUES = ("included", "excluded", "unknown")
MAX_BYTES = 1 << 30            # 1 GiB
ALLOWED_SUFFIXES = (".pdf",)


class MaterialError(ValueError):
    pass


def registry_path(settings: Settings) -> Path:
    return settings.data_dir / "materials" / "registry.jsonl"


def files_dir(settings: Settings) -> Path:
    return settings.data_dir / "materials" / "files"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def list_materials(settings: Settings) -> list[dict[str, Any]]:
    p = registry_path(settings)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(settings: Settings, entry: dict[str, Any]) -> None:
    p = registry_path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def check_source_file(path: Path) -> Path:
    """Refuse anything but a regular, readable PDF file (no links, devices, directories)."""
    if path.is_symlink():
        raise MaterialError(f"{path.name}: symbolic links are not accepted")
    if not path.is_file():
        raise MaterialError(f"{path}: not a regular file")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise MaterialError(f"{path.name}: only {ALLOWED_SUFFIXES} documents are accepted")
    size = path.stat().st_size
    if size == 0 or size > MAX_BYTES:
        raise MaterialError(f"{path.name}: size {size} outside (0, {MAX_BYTES}]")
    with path.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            raise MaterialError(f"{path.name}: missing PDF header")
    return path.resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_by_sha(settings: Settings, sha256: str) -> dict[str, Any] | None:
    return next((m for m in list_materials(settings) if m.get("sha256") == sha256), None)


def register_document(settings: Settings, path: Path, kind: str, provenance: str, semester: str,
                      lecture_dates: dict[str, str] | None = None, date_provenance: str | None = None,
                      note: str | None = None) -> dict[str, Any]:
    """Register (idempotently) a document; returns the registry entry (existing one if the same
    bytes were registered before - the first observation never moves)."""
    if kind not in DOCUMENT_KINDS:
        raise MaterialError(f"unknown kind {kind!r}; options {DOCUMENT_KINDS}")
    if not provenance or not provenance.strip():
        raise MaterialError("provenance is required (who produced the material, how it was obtained)")
    for k, v in (lecture_dates or {}).items():
        dt.date.fromisoformat(v)
        if not date_provenance:
            raise MaterialError("lecture dates need --date-provenance (owner_confirmed | document)")
    src = check_source_file(Path(path))
    sha = sha256_file(src)
    existing = find_by_sha(settings, sha)
    if existing:
        return existing | {"created": False}
    dest = files_dir(settings) / f"{sha}{src.suffix.lower()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        shutil.copyfile(src, tmp)
        if sha256_file(tmp) != sha:
            tmp.unlink()
            raise MaterialError("copy verification failed (hash mismatch)")
        os.replace(tmp, dest)
    st = src.stat()
    entry = {"material_id": f"M-{sha[:12]}", "entry": "document", "kind": kind, "sha256": sha,
             "size_bytes": st.st_size, "filename": src.name, "stored_path": str(dest), "semester": semester,
             "provenance": provenance.strip(), "registered_at": _now(),
             "file_modified_at": dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
             "lecture_dates": lecture_dates or {}, "date_provenance": date_provenance, "note": note,
             "human_verification": False}
    _append(settings, entry)
    return entry | {"created": True}


def record_scope_statement(settings: Settings, source: str, stated_on: str, summary: str,
                           topics: dict[str, str] | None = None, reported_by: str = "owner",
                           evidence_material_id: str | None = None) -> dict[str, Any]:
    """Record a statement about the examinable scope (append-only). ``topics``: taxonomy code or
    free label (e.g. 'vector_spaces') -> included | excluded | unknown. An owner-relayed oral
    statement is ``owner_reported_lecturer_statement`` - never independently verified evidence."""
    if source not in STATEMENT_SOURCES:
        raise MaterialError(f"unknown statement source {source!r}; options {STATEMENT_SOURCES}")
    dt.date.fromisoformat(stated_on)
    if not summary or not summary.strip():
        raise MaterialError("a short summary of the statement is required")
    bad = {k: v for k, v in (topics or {}).items() if v not in SCOPE_VALUES}
    if bad:
        raise MaterialError(f"topic values must be one of {SCOPE_VALUES}: {bad}")
    if source == "official_document" and not evidence_material_id:
        raise MaterialError("an official document statement must reference a registered material")
    blob = json.dumps([source, stated_on, summary, topics, reported_by, evidence_material_id], sort_keys=True)
    entry = {"material_id": f"S-{hashlib.sha256(blob.encode()).hexdigest()[:12]}", "entry": "scope_statement",
             "source": source, "stated_on": stated_on, "summary": summary.strip(), "topics": topics or {},
             "reported_by": reported_by, "evidence_material_id": evidence_material_id,
             "documentary_evidence": source != "owner_reported_lecturer_statement" and bool(evidence_material_id),
             "human_verification": False,
             "registered_at": _now()}
    if any(m["material_id"] == entry["material_id"] for m in list_materials(settings)):
        raise MaterialError("this statement is already recorded")
    _append(settings, entry)
    return entry


def available_at(entry: dict[str, Any], cutoff: dt.datetime) -> bool:
    """A material counts as information at ``cutoff`` only if the application had observed it."""
    if cutoff.tzinfo is None:
        raise MaterialError("cutoff must be timezone-aware")
    return dt.datetime.fromisoformat(entry["registered_at"]) <= cutoff


def materials_at(settings: Settings, cutoff: dt.datetime) -> list[dict[str, Any]]:
    return [m for m in list_materials(settings) if available_at(m, cutoff)]


def scope_statements(settings: Settings, cutoff: dt.datetime | None = None) -> list[dict[str, Any]]:
    ms = list_materials(settings) if cutoff is None else materials_at(settings, cutoff)
    return [m for m in ms if m["entry"] == "scope_statement"]
