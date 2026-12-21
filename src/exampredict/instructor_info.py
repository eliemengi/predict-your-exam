"""Instructor information (Phase 7.6): owner-reported statements about the target exam's scope and formats.

Recorded as their own append-only entries in the material registry (``data/materials/registry.jsonl``,
git-ignored), with the same availability rule as every other material (``registered_at`` <= cutoff).
The record is structured so that a future dashboard free-text field can produce it, but no dashboard
exists: the input is a YAML file (``exampredict materials instructor-info --file F``).

Separation of kinds of information (never merged):
* ``scope``    - confirmed examinable scope as relayed by the owner (lecture units, coarse topics);
* ``formats``  - task formats whose PRESENCE was relayed by the owner; their implementation
                 (placement, combination, frequency, difficulty, points) stays explicitly unknown;
* historical evidence, current course evidence and statistical predictions live elsewhere
  (engine labels, curriculum features, frozen predictions) and are only referenced, never written here.

Rules enforced here:
* an owner-relayed statement is never documentary evidence and never a verified transcript;
* ``stated_on`` (when the lecturer said it) may be unknown -> null; it is never invented;
* original German terms are stored verbatim (e.g. "geführter Beweis");
* the information is current-semester context: it is never used for historical rows or backtests
  (``historical_use: forbidden``; the feature/evaluation code does not import this module).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any

from exampredict.config import Settings
from exampredict.materials import (SCOPE_VALUES, STATEMENT_SOURCES, MaterialError, _append, _now, available_at,
                                   list_materials)

SCHEMA_VERSION = 1
ENTRY = "instructor_information"
FORMAT_KINDS = ("true_false", "error_finding", "parameter_question", "proof_with_given_steps")
PRESENCE = ("confirmed_by_owner_report",)
UNKNOWN_ASPECTS = ("placement", "combination", "frequency", "difficulty", "points")
ROLES = ("supplement",)          # the hints supplement ordinary content; never an exhaustive syllabus
_SPEC_KEYS = {"schema_version", "target_id", "source", "reported_by", "relayed_on", "stated_on", "free_text",
              "scope", "formats", "format_combination", "role", "supersedes", "evidence_material_id", "notes"}
_FORMAT_KEYS = {"kind", "original_term_de", "presence", "details", "details_de", "owner_understanding",
                "interpretation", "unknown"}


def _date_or_none(v: Any, name: str) -> str | None:
    if v is None:
        return None
    try:
        return dt.date.fromisoformat(str(v)).isoformat()
    except ValueError as e:
        raise MaterialError(f"{name} must be an ISO date (YYYY-MM-DD) or null: {v!r}") from e


def validate_spec(spec: dict[str, Any]) -> list[str]:
    """Problems of an instructor-information spec (empty list = valid)."""
    if not isinstance(spec, dict):
        return ["spec must be a mapping"]
    probs = [f"unknown field {k!r}" for k in sorted(set(spec) - _SPEC_KEYS)]
    if spec.get("schema_version") != SCHEMA_VERSION:
        probs.append(f"schema_version must be {SCHEMA_VERSION}")
    for k in ("target_id", "source", "reported_by", "relayed_on", "free_text", "scope", "formats", "role"):
        if spec.get(k) in (None, "", [], {}):
            probs.append(f"missing field {k}")
    if probs:
        return probs
    if spec["source"] not in STATEMENT_SOURCES:
        probs.append(f"source must be one of {STATEMENT_SOURCES}")
    if spec["source"] == "official_document" and not spec.get("evidence_material_id"):
        probs.append("an official document statement must reference a registered material")
    for k in ("relayed_on", "stated_on"):
        try:
            _date_or_none(spec.get(k), k)
        except MaterialError as e:
            probs.append(str(e))
    if spec.get("stated_on") is not None and spec.get("relayed_on") is not None:
        try:
            if dt.date.fromisoformat(str(spec["stated_on"])) > dt.date.fromisoformat(str(spec["relayed_on"])):
                probs.append("stated_on lies after relayed_on")
        except ValueError:
            pass
    if spec["role"] not in ROLES:
        probs.append(f"role must be one of {ROLES} (format hints never replace the ordinary content)")
    scope = spec["scope"]
    if not isinstance(scope, dict):
        probs.append("scope must be a mapping")
    else:
        topics = scope.get("topics") or {}
        bad = {k: v for k, v in topics.items() if v not in SCOPE_VALUES}
        if bad:
            probs.append(f"scope topic values must be one of {SCOPE_VALUES}: {bad}")
        lu = scope.get("lecture_units") or {}
        inc, exc = lu.get("included") or [], lu.get("excluded") or []
        if not all(isinstance(u, int) and u > 0 for u in [*inc, *exc]):
            probs.append("lecture_units.included/excluded must be positive integers")
        elif set(inc) & set(exc):
            probs.append(f"lecture units both included and excluded: {sorted(set(inc) & set(exc))}")
    formats = spec["formats"]
    if not isinstance(formats, list):
        return probs + ["formats must be a list"]
    kinds = [f.get("kind") for f in formats if isinstance(f, dict)]
    if len(kinds) != len(formats):
        probs.append("every format must be a mapping")
    if len(set(kinds)) != len(kinds):
        probs.append("format kinds must be unique")
    for f in (f for f in formats if isinstance(f, dict)):
        probs += [f"format {f.get('kind')}: unknown field {k!r}" for k in sorted(set(f) - _FORMAT_KEYS)]
        if f.get("kind") not in FORMAT_KINDS:
            probs.append(f"format kind must be one of {FORMAT_KINDS}: {f.get('kind')!r}")
        if not str(f.get("original_term_de") or "").strip():
            probs.append(f"format {f.get('kind')}: the original German term is required (stored verbatim)")
        if f.get("presence") not in PRESENCE:
            probs.append(f"format {f.get('kind')}: presence must be one of {PRESENCE}")
        unk = f.get("unknown") or []
        if set(unk) - set(UNKNOWN_ASPECTS):
            probs.append(f"format {f.get('kind')}: unknown aspects must be from {UNKNOWN_ASPECTS}")
    return probs


def record(settings: Settings, spec: dict[str, Any]) -> dict[str, Any]:
    """Validate and append one instructor-information record (append-only; duplicates rejected)."""
    from exampredict.features.config import validate_target_id

    probs = validate_spec(spec)
    if probs:
        raise MaterialError("; ".join(probs))
    validate_target_id(spec["target_id"])
    existing = list_materials(settings)
    sup = spec.get("supersedes")
    if sup is not None and not any(m.get("material_id") == sup and m.get("entry") == ENTRY
                                   and m.get("target_id") == spec["target_id"] for m in existing):
        raise MaterialError(f"supersedes {sup!r}: no instructor-information record for this target")
    content = {k: spec.get(k) for k in sorted(_SPEC_KEYS)}
    content["relayed_on"] = _date_or_none(spec["relayed_on"], "relayed_on")
    content["stated_on"] = _date_or_none(spec.get("stated_on"), "stated_on")
    content["free_text"] = str(spec["free_text"]).strip()
    blob = json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8")
    sha = hashlib.sha256(blob).hexdigest()
    rid = f"I-{sha[:12]}"
    if any(m.get("material_id") == rid for m in existing):
        raise MaterialError("this instructor information is already recorded")
    owner_reported = spec["source"] == "owner_reported_lecturer_statement"
    entry = {"material_id": rid, "entry": ENTRY, "schema_version": SCHEMA_VERSION,
             "target_id": spec["target_id"], "content": content, "content_sha256": sha,
             "documentary_evidence": (not owner_reported) and bool(spec.get("evidence_material_id")),
             "verified_transcript": False, "human_verification": False, "historical_use": "forbidden",
             "registered_at": _now()}
    _append(settings, entry)
    return entry


def records(settings: Settings, target_id: str, cutoff: dt.datetime | None = None) -> list[dict[str, Any]]:
    """Instructor-information records for a target known at ``cutoff`` (all if None), oldest first."""
    ms = [m for m in list_materials(settings) if m.get("entry") == ENTRY and m.get("target_id") == target_id]
    return [m for m in ms if cutoff is None or available_at(m, cutoff)]


def current(settings: Settings, target_id: str, cutoff: dt.datetime | None = None) -> list[dict[str, Any]]:
    """Records not superseded by another record known at the same cutoff."""
    rs = records(settings, target_id, cutoff)
    gone = {r["content"].get("supersedes") for r in rs}
    return [r for r in rs if r["material_id"] not in gone]


def check_integrity(entry: dict[str, Any]) -> list[str]:
    blob = json.dumps(entry["content"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    sha = hashlib.sha256(blob).hexdigest()
    out = []
    if sha != entry.get("content_sha256") or entry.get("material_id") != f"I-{sha[:12]}":
        out.append(f"{entry.get('material_id')}: content hash mismatch")
    if entry.get("verified_transcript") or entry.get("human_verification"):
        out.append(f"{entry.get('material_id')}: must never be marked verified")
    if entry.get("historical_use") != "forbidden":
        out.append(f"{entry.get('material_id')}: historical use must be forbidden")
    return out


def payload_block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """The block a target prediction carries (information only; no statistical number depends on it)."""
    return {
        "records": [{"record_id": r["material_id"], "content_sha256": r["content_sha256"],
                     "registered_at": r["registered_at"], "source": r["content"]["source"],
                     "relayed_on": r["content"]["relayed_on"], "stated_on": r["content"]["stated_on"],
                     "documentary_evidence": r["documentary_evidence"], "verified_transcript": False,
                     "scope": r["content"]["scope"], "formats": r["content"]["formats"],
                     "format_combination": r["content"].get("format_combination"),
                     "role": r["content"]["role"]} for r in recs],
        "use": "current-semester context for practice-exam formats only; B3/B5/F1 numbers do not depend on it; "
               "never used for historical rows or backtests",
        "status": "owner-reported; not documentary evidence; not a verified transcript",
    }
