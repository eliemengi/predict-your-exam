"""Typed, versioned contracts of the course engine (only what P1/P1b need).

Vocabularies are generic: no institution, course, lecturer, topic id, semester, language, page or
point assumptions. Confidence is categorical with reasons; numeric pseudo-confidences are not used.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = {
    "registry": ("pye_registry", 1),
    "course": ("pye_course", 1),
    "intake_declaration": ("pye_intake_declaration", 1),
    "source": ("pye_source", 1),
    "run": ("pye_run", 1),
    "extraction": ("pye_text_extraction", 1),
    "note_extraction": ("pye_note_extraction", 1),
    "taxonomy": ("pye_taxonomy_proposal", 1),
    "task_topics": ("pye_task_topics", 1),
    "regime": ("pye_evidence_regime", 1),
}

# what a user can declare for an uploaded file or folder
DECLARED_KINDS = ("script", "lecture_slides", "lecture_notes", "exercise_sheet", "exercise_solution",
                  "practice_exam", "authentic_exam", "exam_solution", "formula_sheet", "syllabus", "other",
                  "unsorted")
# what content analysis can propose (exam_like = exam-shaped but provenance undetermined)
DETECTED_KINDS = ("script", "lecture_slides", "handwritten_or_scanned", "exercise_sheet", "exercise_solution",
                  "practice_exam", "exam_like", "unknown")
EXAM_KINDS = ("practice_exam", "authentic_exam", "exam_solution")
CONFIDENCE = ("clear", "probable", "ambiguous", "none")
PROVENANCE = ("observed", "document_stated", "inferred", "user_configured", "owner_statement", "unknown")
EXAM_PROVENANCE = ("authentic", "practice_lecturer", "practice_tutor", "practice_unknown", "unknown")
RUN_STATES = ("draft", "partial", "complete", "failed")
REVIEW_STATUS = ("declared", "confirmed", "proposed", "conflict_pending", "pending_review")
SOURCE_STATUS = ("present", "missing", "changed", "unreadable", "rejected")
STATEMENT_FIELDS = ("origin", "authorship", "exam_provenance", "attribution_note", "scope_note")


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Fact:
    """A course fact with provenance. Unknown stays None; never invented."""
    value: Any = None
    provenance: str = "unknown"
    source: str | None = None
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        if self.provenance not in PROVENANCE:
            raise ContractError(f"invalid provenance {self.provenance!r}")
        return {"value": self.value, "provenance": self.provenance, "source": self.source, "note": self.note}


FACT_KEYS = ("exam_date", "exam_duration_minutes", "exam_total_points", "exam_aids", "exam_format",
             "exam_scope", "exam_language", "practice_session_date")


@dataclass
class IntakeDeclaration:
    roots: list[dict[str, Any]]
    categories: list[dict[str, Any]]
    statements: list[dict[str, Any]] = field(default_factory=list)
    declared_absent: list[str] = field(default_factory=list)
    order: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def root_paths(self) -> dict[str, Path]:
        return {r["label"]: Path(r["path"]) for r in self.roots}

    def declared_kind(self, root_label: str, rel: str) -> tuple[str | None, str | None]:
        """First matching category wins. Returns (kind, pattern) or (None, None) for undeclared files."""
        for c in self.categories:
            if c.get("root", root_label) == root_label and fnmatch.fnmatchcase(rel, c["match"]):
                return c["declared_kind"], c["match"]
        return None, None

    def statements_for(self, root_label: str, rel: str) -> list[dict[str, Any]]:
        return [s for s in self.statements
                if s.get("root", root_label) == root_label and fnmatch.fnmatchcase(rel, s["match"])]


def parse_declaration(raw: Any) -> IntakeDeclaration:
    name, ver = SCHEMA["intake_declaration"]
    if not isinstance(raw, dict) or raw.get("schema") != name or raw.get("version") != ver:
        raise ContractError(f"intake declaration must have schema {name} version {ver}")
    roots = raw.get("roots") or []
    if not roots:
        raise ContractError("at least one input root is required")
    labels = set()
    for r in roots:
        if not isinstance(r, dict) or not r.get("label") or not r.get("path"):
            raise ContractError("each root needs label and path")
        if r["label"] in labels:
            raise ContractError(f"duplicate root label {r['label']!r}")
        labels.add(r["label"])
    cats = raw.get("categories") or []
    for c in cats:
        if c.get("declared_kind") not in DECLARED_KINDS:
            raise ContractError(f"unknown declared_kind {c.get('declared_kind')!r}")
        if not isinstance(c.get("match"), str) or not c["match"]:
            raise ContractError("category needs a match pattern")
        if c.get("root") is not None and c["root"] not in labels:
            raise ContractError(f"category refers to unknown root {c['root']!r}")
    for s in raw.get("statements") or []:
        if s.get("field") not in STATEMENT_FIELDS:
            raise ContractError(f"unknown statement field {s.get('field')!r}")
        if s["field"] == "exam_provenance" and s.get("value") not in EXAM_PROVENANCE:
            raise ContractError(f"exam_provenance must be one of {EXAM_PROVENANCE}")
        if s.get("source") not in ("owner", "user"):
            raise ContractError("statement source must be owner or user")
    for k in raw.get("declared_absent") or []:
        if k not in DECLARED_KINDS:
            raise ContractError(f"declared_absent: unknown kind {k!r}")
    for o in raw.get("order") or []:
        if o.get("provenance") not in ("owner_approximate", "owner_confirmed", "user"):
            raise ContractError("order needs provenance owner_approximate|owner_confirmed|user")
        if not isinstance(o.get("sequence"), list) or not o["sequence"]:
            raise ContractError("order needs a non-empty sequence of file names")
    return IntakeDeclaration(roots, cats, raw.get("statements") or [], raw.get("declared_absent") or [],
                             raw.get("order") or [], raw)


def check_schema(obj: Any, key: str) -> None:
    name, ver = SCHEMA[key]
    if not isinstance(obj, dict) or obj.get("schema") != name or obj.get("version") != ver:
        raise ContractError(f"expected {name} v{ver}")
