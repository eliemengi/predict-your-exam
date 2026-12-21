"""Generic document structure: printed page labels, printed table of contents, parts and section anchors,
and course-membership proposals for multi-course documents (e.g. one script for two consecutive courses).

Membership is a document-stated proposal (from part annotations matched against the course's
user-configured designations). It is never exam scope: scope stays a G1 decision.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from exampredict.course.classify import VOCAB

_LEADER = re.compile(r"(?:\s*\.){3,}\s*")
_ROMAN = re.compile(r"^(?:(?:teil|part|partie|parte)\s+)?([IVX]+)\.?$", re.IGNORECASE)
_ROMAN_TITLE = re.compile(r"^(?:(?:teil|part|partie|parte)\s+)?([IVX]+)\.\s+(\D.*)$")
_NUMBERED = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.(?:\s+(.*))?$|^(\d+(?:\.\d+)+)\s+(.*)$")
_PAGE_ONLY = re.compile(r"^\d{1,4}$")
_TRAIL_PAGE = re.compile(r"^(.*?\S)\s+(\d{1,4})$")
_PAREN = re.compile(r"^\(.*\)$")
_DIVIDER = re.compile(r"^(?:teil|part|partie|parte)\s+([IVX]+)\.?\s*$", re.IGNORECASE)
EXCLUSION = re.compile(r"(nicht\s+(?:klausur|prüfungs)relevant|kein\s+prüfungsstoff|not\s+examinable|"
                       r"not\s+(?:exam|examination)[- ]relevant|not\s+relevant\s+for\s+the\s+exam|"
                       r"not\s+part\s+of\s+the\s+exam)", re.IGNORECASE)


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def page_label_offset(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Most common (pdf_page - printed_page) among bare arabic numbers in the first/last two lines."""
    votes: Counter[int] = Counter()
    for p in pages:
        ls = _lines(p["text"])
        for ln in ls[:2] + ls[-2:]:
            if _PAGE_ONLY.match(ln):
                votes[p["page"] - int(ln)] += 1
    if not votes:
        return {"offset": None, "support": 0, "confidence": "none"}
    (off, n), *rest = votes.most_common()
    second = rest[0][1] if rest else 0
    conf = "clear" if n >= 10 and n >= 5 * max(1, second) else "probable" if n > second else "ambiguous"
    return {"offset": off, "support": n, "runner_up_support": second, "confidence": conf}


def toc_pages(pages: list[dict[str, Any]], search_pages: int = 30) -> list[int]:
    out = []
    for p in pages[:search_pages]:
        ls = _lines(p["text"])
        if ls and VOCAB["toc"].match(ls[0]):
            out.append(p["page"])
    return out


def parse_toc(pages: list[dict[str, Any]], toc: list[int]) -> list[dict[str, Any]]:
    """Entries: {kind: part|entry, number, title, printed_page, annotation}. Robust to titles and page numbers
    on separate lines and to leader dots."""
    lines: list[str] = []
    by = {p["page"]: p for p in pages}
    for pg in toc:
        ls = _lines(by[pg]["text"])
        if ls and VOCAB["toc"].match(ls[0]):
            ls = ls[1:]
        if ls and _ROMAN.match(ls[-1]) and ls[-1].upper() == ls[-1] and not ls[-1].endswith("."):
            ls = ls[:-1]                      # roman page footer of the front matter
        lines += [_LEADER.sub(" ", ln).strip() for ln in ls]
    lines = [ln for ln in lines if ln]
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def close() -> None:
        nonlocal cur
        if cur is not None:
            cur["title"] = " ".join(cur["title"]).strip()
            entries.append(cur)
        cur = None

    for ln in lines:
        if cur is not None and cur["kind"] == "entry" and cur["printed_page"] is None and _PAGE_ONLY.match(ln):
            cur["printed_page"] = int(ln)
            close()
            continue
        m_roman = _ROMAN.match(ln)
        if m_roman and ln.endswith("."):
            close()
            cur = {"kind": "part", "number": m_roman.group(1).upper(), "title": [], "annotation": None,
                   "printed_page": None}
            continue
        m_rt = _ROMAN_TITLE.match(ln)
        if m_rt:
            close()
            cur = {"kind": "part", "number": m_rt.group(1).upper(), "title": [m_rt.group(2)], "annotation": None,
                   "printed_page": None}
            continue
        m = _NUMBERED.match(ln)
        if m and not _PAGE_ONLY.match(ln):
            close()
            num = m.group(1) or m.group(3)
            rest = (m.group(2) or m.group(4) or "").strip()
            cur = {"kind": "entry", "number": num, "title": [], "printed_page": None}
            if rest:
                t = _TRAIL_PAGE.match(rest)
                if t:
                    cur["title"].append(t.group(1))
                    cur["printed_page"] = int(t.group(2))
                    close()
                else:
                    cur["title"].append(rest)
            continue
        if cur is None:
            cur = {"kind": "entry", "number": None, "title": [], "printed_page": None}
        if cur["kind"] == "part" and _PAREN.match(ln):
            cur["annotation"] = ln
            continue
        if cur["kind"] == "part" and cur.get("annotation") and not cur["title"]:
            cur["title"].append(ln)
            continue
        t = _TRAIL_PAGE.match(ln)
        if cur["kind"] == "entry" and t:
            cur["title"].append(t.group(1))
            cur["printed_page"] = int(t.group(2))
            close()
        else:
            cur["title"].append(ln)
    close()
    # a part title may have been split: keep annotation lines out of titles
    for e in entries:
        e["level"] = 0 if e["kind"] == "part" else (e["number"].count(".") + 1 if e["number"] else 1)
        e["appendix"] = bool(e["kind"] == "entry" and e["number"] and e["number"][0].isalpha())
    return entries


def divider_pages(pages: list[dict[str, Any]]) -> dict[str, int]:
    """Body pages that start with a part divider heading ("Teil II.", "Part 2" ...): roman -> pdf page."""
    out: dict[str, int] = {}
    for p in pages:
        ls = _lines(p["text"])
        if ls and len(ls) <= 8:
            m = _DIVIDER.match(ls[0])
            if m and m.group(1).upper() not in out:
                out[m.group(1).upper()] = p["page"]
    return out


def _designation_rx(d: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w])" + re.escape(d) + r"(?![\w])", re.IGNORECASE)


def analyse(pages: list[dict[str, Any]], designations: list[str]) -> dict[str, Any]:
    """Structure of one long text document."""
    n = len(pages)
    off = page_label_offset(pages)
    toc = toc_pages(pages)
    entries = parse_toc(pages, toc) if toc else []
    divs = divider_pages(pages)
    offset = off["offset"]

    def pdf(printed: int | None) -> int | None:
        if printed is None or offset is None:
            return None
        v = printed + offset
        return v if 1 <= v <= n else None

    sections = []
    part = None
    for e in entries:
        if e["kind"] == "part":
            part = e["number"]
            continue
        sections.append({"number": e["number"], "title": e["title"], "level": e["level"],
                         "printed_page": e["printed_page"], "pdf_page": pdf(e["printed_page"]),
                         "part": "appendix" if e["appendix"] else "unnumbered" if e["number"] is None else part})
    # end pages: next section with a page at the same or higher level
    for i, s in enumerate(sections):
        nxt = next((t["pdf_page"] for t in sections[i + 1:] if t["pdf_page"] and t["level"] <= s["level"]), None)
        s["pdf_end"] = (nxt - 1 if nxt and nxt > (s["pdf_page"] or 0) else s["pdf_page"]) if s["pdf_page"] else None
    parts = []
    for e in [e for e in entries if e["kind"] == "part"]:
        secs = [s for s in sections if s["part"] == e["number"] and s["pdf_page"]]
        first = min((s["pdf_page"] for s in secs), default=None)
        start = divs.get(e["number"], first)
        parts.append({"part": e["number"], "title": e["title"], "annotation": e["annotation"],
                      "divider_pdf_page": divs.get(e["number"]), "first_section_pdf_page": first,
                      "pdf_start": start, "chapters": [s["number"] for s in secs if s["level"] == 1]})
    appendix_first = min((s["pdf_page"] for s in sections if s["part"] == "appendix" and s["pdf_page"]),
                         default=None)
    for i, p in enumerate(parts):
        nxt = parts[i + 1]["pdf_start"] if i + 1 < len(parts) else appendix_first
        p["pdf_end"] = (nxt - 1) if nxt else None
        p["membership"] = membership(p, designations)
    # a section never runs across a part boundary (divider and trailing blank pages belong to no section)
    ends = {p["part"]: p["pdf_end"] for p in parts}
    for s in sections:
        lim = ends.get(s["part"])
        if s["pdf_end"] and lim and s["pdf_end"] > lim:
            s["pdf_end"] = lim
    return {"page_count": n, "page_labels": off, "toc_pages": toc, "toc_entries": len(entries),
            "parts": parts, "sections": sections, "divider_pages": divs,
            "statement_labels": statement_labels(pages, skip_pages=set(toc)),
            "appendix": {"pdf_start": appendix_first,
                         "membership": {"proposal": "uncertain",
                                        "reason": "appendices carry no course annotation"}} if appendix_first else None}


def membership(part: dict[str, Any], designations: list[str]) -> dict[str, Any]:
    ann = part.get("annotation") or ""
    text = f"{' '.join([part.get('title') or ''])} {ann}"
    if EXCLUSION.search(text):
        return {"proposal": "document_marks_not_exam_relevant", "evidence": "part annotation",
                "provenance": "document_stated", "requires_confirmation": True}
    hits = [d for d in designations if _designation_rx(d).search(text)]
    if hits:
        return {"proposal": "member_candidate", "matched_designations": hits, "evidence": "part annotation",
                "provenance": "document_stated", "requires_confirmation": True}
    if ann:
        return {"proposal": "not_member_candidate", "evidence": "part annotation does not name this course's designation",
                "provenance": "document_stated", "requires_confirmation": True}
    return {"proposal": "uncertain", "evidence": "no annotation", "provenance": "unknown",
            "requires_confirmation": True}


_STATEMENT = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d{1,2}){2,})\s+([^\W\d][\w\-]*)")


def statement_labels(pages: list[dict[str, Any]], skip_pages: set[int] | None = None) -> dict[str, dict[str, Any]]:
    """Numbered statements in the body ("2.5.3 Definition", "1.2.2 Beispiel"): label -> first page and word.
    Table-of-contents pages are skipped; label components have at most two digits (no large numbers)."""
    out: dict[str, dict[str, Any]] = {}
    for p in pages:
        if skip_pages and p["page"] in skip_pages:
            continue
        for ln in _lines(p["text"]):
            m = _STATEMENT.match(ln)
            if m and m.group(1) not in out:
                out[m.group(1)] = {"pdf_page": p["page"], "word": m.group(2)[:24]}
    return out


def exam_statements(pages: list[dict[str, Any]], until_page: int | None) -> list[dict[str, Any]]:
    """Front-matter lines that talk about exams (anchors for G1; never interpreted automatically)."""
    out = []
    for p in pages[: (until_page - 1) if until_page else 12]:
        for i, ln in enumerate(_lines(p["text"])):
            if VOCAB["exam"].search(ln) or VOCAB["practice_exam"].search(ln):
                out.append({"pdf_page": p["page"], "line": i + 1, "text": ln[:200],
                            "provenance": "document_stated", "applicability": "unknown"})
    return out
