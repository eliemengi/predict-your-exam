"""Module-agnostic document sections and task fragments (Phase 7.2/7.3, preparation for further modules such
as Technical Informatics; see docs/technical_informatics_readiness.md).

A *fragment* is one task-like piece of a document (exam task, exercise, worked example, slide example). It
stores **hashes only**: the sha256 of the normalised text, of the number-masked text and of word shingles of
the masked text. No document text is kept, so fragment records can be compared without copying content.

Rules (enforced here and tested):
- Near-duplicate detection masks every number (decimal, decimal fractions, hexadecimal ``0x..``, binary
  ``0b..`` and suffixed literals such as ``1011b`` / ``3Fh``), so the same task with other numbers is found.
- Fragments **never create exam events**. Exam occurrences come only from the registered exam documents
  (``exam_id`` on a section of kind ``exam``). A near-duplicate in an exercise sheet, a solution or the
  lecture notes links evidence to an exam task; it is never counted as a further occurrence, and copies of
  the same exam task inside one exam count once.
- Groups of near-duplicates are deduplicated evidence, not statistically independent observations.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

KINDS = ("exam", "exercise", "solution", "slide", "lecture_note", "script", "unknown")
_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")
_NUM = re.compile(
    r"\b0[xX][0-9a-fA-F]+\b"                 # hexadecimal 0x1F
    r"|\b0[bB][01]+\b"                       # binary 0b1010
    r"|\b[01]+[bB]\b"                        # binary with suffix 1011b
    r"|\b[0-9][0-9a-fA-F]*[hH]\b"            # hexadecimal with suffix 3Fh
    r"|\d+(?:[.,]\d+)?"                      # decimal integers / fractions
)
_WS = re.compile(r"\s+")


class FragmentError(ValueError):
    pass


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalise(text: str) -> str:
    """NFKC, lower case, collapsed whitespace (no other change)."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def mask_numbers(text: str) -> str:
    return _NUM.sub("#", normalise(text))


def shingles(text: str, k: int = 4) -> frozenset[str]:
    """Hashed word k-grams of the number-masked text (short texts: the whole text as one shingle)."""
    words = mask_numbers(text).split(" ")
    grams = [" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))]
    return frozenset(_sha(g)[:16] for g in grams if g)


@dataclass(frozen=True)
class DocumentSection:
    doc_id: str                         # material-registry id or file sha256 prefix
    module_id: str                      # e.g. HKA-IWI-MATH1; another module gets its own id
    kind: str                           # one of KINDS
    pages: tuple[int, ...] = ()
    exam_id: str | None = None          # only for kind == "exam": the registered exam this section belongs to
    semester: str | None = None         # unknown stays None (never inferred)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise FragmentError(f"unknown section kind {self.kind!r}")
        if not (_ID.match(self.doc_id) and _ID.match(self.module_id)):
            raise FragmentError("invalid doc_id / module_id")
        if (self.exam_id is not None) != (self.kind == "exam"):
            raise FragmentError("exam_id is required for exam sections and forbidden otherwise")


@dataclass(frozen=True)
class ExamFragment:
    fragment_id: str
    section: DocumentSection
    label: str | None                   # e.g. "Aufgabe 3 (b)"; free text is not stored
    text_sha256: str
    masked_sha256: str
    shingle_hashes: frozenset[str]
    topic_codes: tuple[str, ...] = ()   # proposed labels only; verification lives in the annotation files
    task_type: str | None = None
    points: float | None = None         # unknown stays None
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def module_id(self) -> str:
        return self.section.module_id


def make_fragment(fragment_id: str, section: DocumentSection, text: str, label: str | None = None,
                  topic_codes: Iterable[str] = (), task_type: str | None = None,
                  points: float | None = None) -> ExamFragment:
    """Build a fragment from text that is used for hashing only and not stored."""
    if not _ID.match(fragment_id):
        raise FragmentError("invalid fragment id")
    if not text.strip():
        raise FragmentError("empty fragment")
    return ExamFragment(fragment_id, section, label, _sha(normalise(text)), _sha(mask_numbers(text)),
                        shingles(text), tuple(topic_codes), task_type, points)


def similarity(a: ExamFragment, b: ExamFragment) -> float:
    if a.masked_sha256 == b.masked_sha256:
        return 1.0
    inter = len(a.shingle_hashes & b.shingle_hashes)
    union = len(a.shingle_hashes | b.shingle_hashes)
    return inter / union if union else 0.0


def near_duplicates(fragments: list[ExamFragment], threshold: float = 0.8,
                    same_module_only: bool = True) -> list[dict]:
    """Pairs with Jaccard similarity of masked shingles >= threshold (exact: identical text; masked: same text
    up to numbers). Cross-module pairs are skipped unless ``same_module_only`` is False."""
    out = []
    for i, a in enumerate(fragments):
        for b in fragments[i + 1:]:
            if same_module_only and a.module_id != b.module_id:
                continue
            s = similarity(a, b)
            if s >= threshold:
                kind = "exact" if a.text_sha256 == b.text_sha256 else "numbers_changed" \
                    if a.masked_sha256 == b.masked_sha256 else "near"
                out.append({"a": a.fragment_id, "b": b.fragment_id, "similarity": round(s, 4), "kind": kind})
    return out


def groups(fragments: list[ExamFragment], threshold: float = 0.8) -> list[dict]:
    """Connected components of the near-duplicate graph with the exam events they contain. Only sections of
    kind 'exam' contribute exam ids; other kinds are linked evidence and never create an exam event."""
    ids = [f.fragment_id for f in fragments]
    if len(set(ids)) != len(ids):
        raise FragmentError("duplicate fragment ids")
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in near_duplicates(fragments, threshold):
        parent[find(p["a"])] = find(p["b"])
    by = {f.fragment_id: f for f in fragments}
    comps: dict[str, list[str]] = {}
    for i in ids:
        comps.setdefault(find(i), []).append(i)
    out = []
    for members in comps.values():
        fs = [by[m] for m in sorted(members)]
        exams = sorted({f.section.exam_id for f in fs if f.section.kind == "exam" and f.section.exam_id})
        out.append({"members": [f.fragment_id for f in fs], "module_ids": sorted({f.module_id for f in fs}),
                    "exam_events": exams,                       # one per registered exam, copies count once
                    "linked_evidence": sorted(f.fragment_id for f in fs if f.section.kind != "exam"),
                    "kinds": sorted({f.section.kind for f in fs})})
    return sorted(out, key=lambda g: g["members"])


def exam_events(fragments: list[ExamFragment], threshold: float = 0.8) -> dict[str, set[str]]:
    """Registered exams per near-duplicate group (keyed by the group's first member). Groups without an exam
    section have no events: exercises, notes or slides alone never create an exam occurrence."""
    return {g["members"][0]: set(g["exam_events"]) for g in groups(fragments, threshold) if g["exam_events"]}
