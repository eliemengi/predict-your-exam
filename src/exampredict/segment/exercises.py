"""Segment exercise sheets (weekly or legacy chapter-based) and lecture slide units."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# e.g. "Übungen zu Woche 3 (Zusatz) Stand: ...", "Übungen zu Woche 1: Lösung Stand: ...",
#      "Übungen zu Kapitel 2 und zu Relationen\nStand: ..."
_UNIT = re.compile(r"Übungen zu (Woche|Kapitel) (\d+)[^\n]*?\s*Stand:\s*([^\n]+)")
_HEADING = re.compile(r"^\s*(\d+)\.\s+(\S.*)$")
_NOISE = re.compile(r"^(Mathematik 1|Übungen zu |Seite \d+ von \d+)")


@dataclass
class ExerciseRecord:
    doc_key: str
    series: str
    unit_kind: str           # week | chapter
    unit_no: int
    number: int
    title: str
    page_no: int
    version_label: str | None
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def segment_exercises(doc_key: str, series: str, pages: list[tuple[int, str]]) -> tuple[list[ExerciseRecord], list[str]]:
    """Headings are accepted only in strict sequence (1., 2., ...) per unit, which rejects
    numbered list items inside exercise texts. Returns (records, warnings)."""
    out: list[ExerciseRecord] = []
    warnings: list[str] = []
    expected: dict[int, int] = {}
    unit_kind, unit_no, stand = "unknown", -1, None
    current: ExerciseRecord | None = None
    for pn, text in pages:
        m = _UNIT.search(text)
        if m:
            unit_kind = "week" if m.group(1) == "Woche" else "chapter"
            unit_no = int(m.group(2))
            stand = m.group(3).strip()
        elif not out:
            warnings.append(f"page {pn}: no unit header found")
        expected.setdefault(unit_no, 1)
        for line in text.splitlines():
            h = _HEADING.match(line)
            if h and int(h.group(1)) == expected[unit_no]:
                current = ExerciseRecord(doc_key, series, unit_kind, unit_no, expected[unit_no],
                                         h.group(2).strip()[:255], pn, stand, "")
                out.append(current)
                expected[unit_no] += 1
                continue
            if current is not None and current.unit_no == unit_no and not _NOISE.match(line.strip()):
                current.text += line + "\n"
    return out, warnings


@dataclass
class LectureUnitRecord:
    doc_key: str
    number: int
    title: str
    block: str | None
    page_start: int
    page_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BLOCK = re.compile(r"^Block\s+(\d+):\s*(.+)$")
_UNIT_TITLE = re.compile(r"^(\d{2})\s+(\S.*)$")


def segment_lecture_units(doc_key: str, pages: list[tuple[int, str]]) -> list[LectureUnitRecord]:
    """A title slide has 'Mathematik 1' / 'Block N: ...' / 'NN Title' in its first lines.
    Pages up to the next title slide belong to the unit (the merged file is not chronological)."""
    starts: list[tuple[int, int, str, str]] = []
    for pn, text in pages:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:4]
        if len(lines) >= 3 and lines[0].startswith("Mathematik 1"):
            b = _BLOCK.match(lines[1])
            u = _UNIT_TITLE.match(lines[2])
            if b and u:
                starts.append((pn, int(u.group(1)), u.group(2), f"Block {b.group(1)}: {b.group(2)}"))
    units: list[LectureUnitRecord] = []
    for i, (pn, num, title, block) in enumerate(starts):
        end = starts[i + 1][0] - 1 if i + 1 < len(starts) else pages[-1][0]
        units.append(LectureUnitRecord(doc_key, num, title, block, pn, end))
    return units
