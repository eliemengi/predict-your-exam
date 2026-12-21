"""Examination metadata extraction and task/subtask segmentation.

Everything produced here is `proposed`; inconsistencies become review flags, never silent fixes.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from exampredict.segment import points as pts

_DATE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_SEM = re.compile(r"\b(WS|SS)\s*(\d{2,4})(?:/(\d{2}))?\b")


@dataclass
class Flag:
    kind: str
    severity: str  # info | warning | error
    message: str
    page_no: int | None = None
    entity: str | None = None


@dataclass
class Subtask:
    label: str
    position: int
    points: float | None
    page_no: int
    is_bonus: bool = False   # "(+4 Zusatzpunkte)": not part of the regular point sum


@dataclass
class Task:
    number: int
    heading: str
    points: float | None
    points_expression: str | None
    page_no: int
    subtasks: list[Subtask] = field(default_factory=list)


@dataclass
class ExamRecord:
    exam_key: str
    doc_key: str
    kind: str
    attempt: str
    attempt_label: str | None
    exam_date: str
    semester: str
    semester_label: str | None
    duration_minutes: int | None
    total_points: float | None
    cover_points: dict[str, float]
    author_stated: str | None
    tasks: list[Task]
    flags: list[Flag]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def semester_for(date: dt.date, label: str | None) -> tuple[str, list[Flag]]:
    """Derive the canonical semester code from the exam date; cross-check the printed label."""
    flags: list[Flag] = []
    if date.month >= 10:
        code = f"WS{date.year}/{(date.year + 1) % 100:02d}"
    elif date.month <= 3:
        code = f"WS{date.year - 1}/{date.year % 100:02d}"
    else:
        code = f"SS{date.year}"
    if label:
        m = _SEM.search(label)
        if m:
            term, y = m.group(1), int(m.group(2))
            y = y + 2000 if y < 100 else y
            if not code.startswith(term) or str(y) not in code:
                flags.append(Flag("semester_mismatch", "warning",
                                  f"printed semester {label!r} vs date-derived {code}"))
    return code, flags


def _attempt(header: str) -> tuple[str, str | None]:
    m = re.search(r"\((Haupttermin|Nachtermin|Zweittermin|Ersttermin|Wiederholung\w*)\)", header)
    if not m:
        return "unknown", None
    return ("main" if m.group(1) in ("Haupttermin", "Ersttermin") else "resit"), m.group(1)


def parse_cover_table(lines: list[str]) -> tuple[dict[str, float], list[Flag]]:
    """Map header labels (Aufgabe row) to values (Punkte row) on the cover page."""
    flags: list[Flag] = []
    try:
        a = next(i for i, ln in enumerate(lines) if ln.strip() == "Aufgabe")
        p = next(i for i in range(a + 1, len(lines)) if lines[i].strip() == "Punkte")
    except StopIteration:
        return {}, [Flag("cover_table_missing", "warning", "no Aufgabe/Punkte table on cover page", 1)]
    header = [ln.strip() for ln in lines[a + 1:p] if ln.strip()]
    values: list[float] = []
    for ln in lines[p + 1:]:
        s = ln.strip()
        if not s:
            continue
        if not re.fullmatch(r"\d+(?:[.,]\d+)?", s):
            break
        values.append(float(s.replace(",", ".")))
    value_labels = [h for h in header if h != "Note"]
    if len(values) != len(value_labels):
        flags.append(Flag("cover_table_shape", "warning",
                          f"header {header} vs values {values}", 1))
    table: dict[str, float] = {}
    for h, v in zip(value_labels, values):
        key = h if h.isdigit() else ("bonus" if h.lower().startswith("bonus") else
                                     "total" if h.startswith("Σ") and "total" not in table else "total_with_bonus")
        table[key] = v
    return table, flags


_HEAD_PATTERNS = [
    re.compile(r"^Aufgabe\s+(?P<n>\d+)\s*:?\s*(?P<rest>.*)$"),
    re.compile(r"^(?P<n>\d+)\.\s+(?P<rest>[A-ZÄÖÜ(].*Punkte\).*)$"),
]
_SUBLABEL = re.compile(r"^\(([a-z])\)\.?\s*")
_PAREN = re.compile(r"\(([^()]*\d[^()]*)\)")


def _find_points(text: str) -> tuple[str | None, pts.PointExpression | None]:
    for m in _PAREN.finditer(text):
        pe = pts.parse(m.group(1))
        if pe is not None:
            return m.group(1).strip(), pe
    return None, None


def segment_tasks(pages: list[tuple[int, str]]) -> tuple[list[Task], list[Flag]]:
    """pages: list of (page_no, text_plain). The cover page (page 1) is skipped for headings."""
    lines: list[tuple[int, str]] = [(pn, ln.strip()) for pn, txt in pages for ln in txt.splitlines()]
    tasks: list[Task] = []
    flags: list[Flag] = []
    expected = 1
    i = 0
    while i < len(lines):
        pn, ln = lines[i]
        match = None
        heading = ln
        if pn > 1:
            for rx in _HEAD_PATTERNS:
                m = rx.match(ln)
                if m and int(m.group("n")) == expected:
                    match = m
                    break
            # Demo style: a line holding only the number, followed by "Aufgabe: Title (...)"
            if match is None and ln == str(expected) and i + 1 < len(lines) and lines[i + 1][1].startswith("Aufgabe:"):
                heading = f"{ln} {lines[i + 1][1]}"
                match = True
                i += 1
        if match is None:
            if tasks:
                _collect_subtask(tasks[-1], pn, ln)
            i += 1
            continue
        # heading may continue on the next line with the point expression
        expr, pe = _find_points(heading)
        if pe is None and i + 1 < len(lines) and lines[i + 1][1].startswith("("):
            expr, pe = _find_points(lines[i + 1][1])
            if pe is not None:
                heading = f"{heading} {lines[i + 1][1]}"
                i += 1
        task = Task(expected, heading, pe.total if pe else None, expr, pn)
        task._pe = pe  # type: ignore[attr-defined]
        tasks.append(task)
        if pe is None:
            flags.append(Flag("task_points_missing", "error", f"no point expression in heading {heading!r}",
                              pn, f"task {expected}"))
        elif not pe.consistent:
            flags.append(Flag("task_points_inconsistent", "error",
                              f"parts {pe.parts} sum to {sum(pe.parts or ())} but heading states {pe.total}",
                              pn, f"task {expected}"))
        expected += 1
        i += 1
    for t in tasks:
        _assign_subtask_points(t, flags)
    return tasks, flags


def _collect_subtask(task: Task, pn: int, ln: str) -> None:
    m = _SUBLABEL.match(ln)
    if not m:
        return
    label = m.group(1)
    expected = chr(ord("a") + len(task.subtasks))
    if label == expected:
        bonus = _BONUS.search(ln)
        task.subtasks.append(Subtask(label, len(task.subtasks) + 1,
                                     float(bonus.group(1)) if bonus else None, pn, is_bonus=bool(bonus)))


_BONUS = re.compile(r"\(\+\s*(\d+)\s*Zusatzpunkt")


def _assign_subtask_points(task: Task, flags: list[Flag]) -> None:
    pe: pts.PointExpression | None = getattr(task, "_pe", None)
    ent = f"task {task.number}"
    bonus = [s for s in task.subtasks if s.is_bonus]
    if bonus:
        flags.append(Flag("bonus_subtask", "info",
                          f"bonus part(s) {','.join(s.label for s in bonus)} excluded from the point sum",
                          task.page_no, ent))
    regular = [s for s in task.subtasks if not s.is_bonus]
    if not task.subtasks:
        task.subtasks.append(Subtask("", 1, task.points, task.page_no))
        if pe and pe.parts and len(pe.parts) > 1:
            flags.append(Flag("subtask_labels_missing", "error",
                              f"{len(pe.parts)} point parts but no (a)/(b) labels found", task.page_no, ent))
        return
    if pe is None or pe.parts is None or (len(pe.parts) == 1 and len(regular) > 1):
        flags.append(Flag("subtask_points_unknown", "warning",
                          f"{len(regular)} labelled parts, but points are not itemised ({task.points_expression!r})",
                          task.page_no, ent))
        return
    if len(pe.parts) != len(regular):
        flags.append(Flag("subtask_count_mismatch", "error",
                          f"{len(pe.parts)} point parts vs {len(regular)} labels "
                          f"({','.join(s.label for s in regular)})", task.page_no, ent))
        return
    for s, p in zip(regular, pe.parts):
        s.points = p


def parse_exam(doc_key: str, kind: str, pages: list[tuple[int, str]]) -> ExamRecord:
    cover = pages[0][1]
    cover_lines = cover.splitlines()
    flags: list[Flag] = []
    header = "\n".join(cover_lines[:8])
    dm = _DATE.search(cover)
    if not dm:
        raise ValueError(f"{doc_key}: no exam date on cover page")
    date = dt.date(int(dm.group(3)), int(dm.group(2)), int(dm.group(1)))
    sem_label_m = _SEM.search(header)
    sem_label = sem_label_m.group(0) if sem_label_m else None
    semester, f = semester_for(date, sem_label)
    flags += f
    attempt, attempt_label = _attempt(header)
    if attempt == "unknown":
        flags.append(Flag("attempt_unstated", "info", "document does not state Haupttermin/Nachtermin", 1))
    author = None
    for i, ln in enumerate(cover_lines):
        if ln.strip().startswith("Dozent:"):
            rest = ln.split(":", 1)[1].strip() or (cover_lines[i + 1].strip() if i + 1 < len(cover_lines) else "")
            author = rest or None
    if kind == "exam_midterm" and author is None:
        flags.append(Flag("author_unstated", "info", "no author/lecturer printed on the document", 1))
    dur = re.search(r"Dauer:\s*(\d+)\s*Minuten", cover.replace("\n", " "))
    cover_points, f = parse_cover_table(cover_lines)
    flags += f
    tasks, f = segment_tasks(pages)
    flags += f
    total = cover_points.get("total")
    # cross-checks: cover table vs task headings
    for t in tasks:
        cp = cover_points.get(str(t.number))
        if cp is not None and t.points is not None and abs(cp - t.points) > 1e-9:
            flags.append(Flag("cover_vs_heading_points", "error",
                              f"cover table says {cp}, heading says {t.points}", t.page_no, f"task {t.number}"))
    n_cover_tasks = len([k for k in cover_points if k.isdigit()])
    if n_cover_tasks and n_cover_tasks != len(tasks):
        flags.append(Flag("task_count_mismatch", "error", f"cover lists {n_cover_tasks} tasks, segmented {len(tasks)}"))
    heading_sum = sum(t.points or 0 for t in tasks)
    if total is not None and abs(heading_sum - total) > 1e-9:
        flags.append(Flag("total_points_mismatch", "error", f"task headings sum to {heading_sum}, cover total {total}"))
    prefix = "MT" if kind == "exam_midterm" else "KL"
    for t in tasks:
        if hasattr(t, "_pe"):
            delattr(t, "_pe")
    return ExamRecord(
        exam_key=f"{prefix}-{date.isoformat()}", doc_key=doc_key,
        kind="midterm" if kind == "exam_midterm" else "final", attempt=attempt, attempt_label=attempt_label,
        exam_date=date.isoformat(), semester=semester, semester_label=sem_label,
        duration_minutes=int(dur.group(1)) if dur else None, total_points=total, cover_points=cover_points,
        author_stated=author, tasks=tasks, flags=flags)
