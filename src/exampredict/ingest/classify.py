"""Rule-based document classification from first-page text + file name (transparent, testable)."""
from __future__ import annotations

import re
from dataclasses import dataclass

DOC_TYPES = (
    "exam_midterm", "exam_final", "exercise_sheet", "exercise_supplementary", "exercise_solution",
    "legacy_chapter_exercise", "legacy_chapter_solution", "lecture_slides", "legacy_lecture_slides",
    "lecture_script", "external_textbook", "worked_example", "unknown",
)


@dataclass(frozen=True)
class Classification:
    doc_type: str
    confidence: float
    evidence: str


_RULES: list[tuple[str, re.Pattern[str], re.Pattern[str] | None]] = [
    # (doc_type, content pattern on first page(s), filename pattern that corroborates)
    ("exam_midterm", re.compile(r"^\s*Midterm\b", re.M), re.compile(r"midterm", re.I)),
    ("exam_final", re.compile(r"Klausur Mathematik 1"), re.compile(r"klausur", re.I)),
    ("exercise_solution", re.compile(r"Übungen zu Woche \d+: Lösung"), re.compile(r"lösung", re.I)),
    ("exercise_supplementary", re.compile(r"Übungen zu Woche \d+ \(Zusatz\)"), re.compile(r"zusatz", re.I)),
    ("exercise_sheet", re.compile(r"Übungen zu Woche \d+"), re.compile(r"übung", re.I)),
    ("legacy_chapter_solution", re.compile(r"Übungen zu Kapitel \d+"), re.compile(r"(^|/)ml_kap\d", re.I)),
    ("legacy_chapter_exercise", re.compile(r"Übungen zu Kapitel \d+"), re.compile(r"(^|/)kap\d", re.I)),
    ("lecture_script", re.compile(r"Skript zur Vorlesung"), re.compile(r"skript", re.I)),
    ("lecture_slides", re.compile(r"Block \d+:"), re.compile(r"mathe1-\d+", re.I)),
    ("legacy_lecture_slides", re.compile(r"Material zur Vorlesung"), re.compile(r"folien", re.I)),
    ("external_textbook", re.compile(r"Linear Algebra Done Right|Sheldon Axler"), re.compile(r"LADR", re.I)),
    ("worked_example", re.compile(r"Diagonalisier", re.I), re.compile(r"beispiel", re.I)),
]


def classify(first_pages_text: str, rel_path: str) -> Classification:
    for doc_type, content_rx, name_rx in _RULES:
        if not content_rx.search(first_pages_text):
            continue
        name_ok = bool(name_rx and name_rx.search(rel_path))
        # Legacy chapter sheets: the solution/exercise split is only visible in the file name.
        if doc_type == "legacy_chapter_solution" and not name_ok:
            continue
        conf = 0.95 if name_ok else 0.75
        return Classification(doc_type, conf, f"content:{content_rx.pattern!r}; filename_match={name_ok}")
    return Classification("unknown", 0.0, "no rule matched")
