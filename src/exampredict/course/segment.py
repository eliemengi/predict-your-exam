"""Generic task segmentation for exercise sheets, solutions and exam-shaped documents.

Task headings, subparts and stated points are recognised with multilingual structural patterns.
The container number (sheet number) comes from the document content first; the file name is a
weaker fallback and a disagreement is a review flag. Difficulty markers or other heading
annotations are kept verbatim: their meaning is never invented.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from exampredict.course.classify import TASK_HEAD

_F = re.IGNORECASE | re.MULTILINE
HEAD = re.compile(r"^(?P<word>aufgabe|exercise|problem|task|question|frage|exercice|esercizio)\s+"
                  r"(?P<num>\d+(?:\.\d+)?)\s*(?P<meta>\([^)\n]*\))?\s*[:.]?", _F)
SUBPART = re.compile(r"^\(?(?P<l>[a-z])\)\s", re.MULTILINE)
ROMAN_SUB = re.compile(r"^\((?P<l>i{1,3}|iv|v|vi{0,3}|ix|x)\)\s", re.MULTILINE)
POINTS_SUM = re.compile(r"\(\s*(?P<parts>\d+(?:[.,]\d+)?(?:\s*\+\s*\d+(?:[.,]\d+)?)+)\s*=\s*(?P<total>\d+(?:[.,]\d+)?)"
                        r"\s*(?:punkte|pkt\.?|points?|pts\.?|p\.)\s*\)", _F)
POINTS = re.compile(r"\(\s*(?P<total>\d+(?:[.,]\d+)?)\s*(?:punkte|pkt\.?|points?|pts\.?)\s*\)", _F)
CONTAINER = [
    re.compile(r"(?P<n>\d+)\.\s*(?:übungsblatt|übung|aufgabenblatt|blatt|tutorium)\b", _F),
    re.compile(r"\b(?:übungsblatt|aufgabenblatt|blatt|sheet|exercise sheet|problem set|assignment|homework|"
               r"worksheet|serie|feuille)\s*(?:nr\.?|no\.?|#)?\s*(?P<n>\d+)\b", _F),
]
_NUM_IN_NAME = re.compile(r"\d+")


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def natural_key(name: str) -> tuple:
    """Numeric-aware ordering: 1, 2, ..., 10 (not 1, 10, 2)."""
    return tuple(int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", unicodedata.normalize("NFC", name)))


def container_number(first_page_text: str, file_name: str, use_file_name: bool = True) -> dict[str, Any]:
    head = first_page_text[:800]
    content = None
    for rx in CONTAINER:
        m = rx.search(head)
        if m:
            content = int(m.group("n"))
            break
    nums = _NUM_IN_NAME.findall(file_name.rsplit(".", 1)[0])
    from_name = int(nums[0]) if len(nums) == 1 and use_file_name else None
    out: dict[str, Any] = {"value": content if content is not None else from_name,
                           "provenance": "content" if content is not None else "file_name" if from_name else "unknown",
                           "content_value": content, "file_name_value": from_name, "conflict": False}
    if content is not None and from_name is not None and content != from_name:
        out["conflict"] = True
    return out


def _subparts(text: str) -> list[str]:
    """Letters that form the sequence a, b, c, ... (stray matches outside the sequence are ignored)."""
    seen = [m.group("l") for m in SUBPART.finditer(text)]
    out: list[str] = []
    for ch in seen:
        expect = chr(ord("a") + len(out))
        if ch == expect:
            out.append(ch)
    if not out:
        seen_r = [m.group("l") for m in ROMAN_SUB.finditer(text)]
        order = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]
        for r in seen_r:
            if len(out) < len(order) and r == order[len(out)]:
                out.append(r)
    return out


def _points(head_and_text: str) -> dict[str, Any] | None:
    m = POINTS_SUM.search(head_and_text[:300])
    if m:
        parts = [_num(x) for x in re.split(r"\s*\+\s*", m.group("parts"))]
        total = _num(m.group("total"))
        return {"total": total, "parts": parts, "consistent": abs(sum(parts) - total) < 1e-9,
                "provenance": "observed"}
    m = POINTS.search(head_and_text[:300])
    if m:
        return {"total": _num(m.group("total")), "parts": None, "consistent": True, "provenance": "observed"}
    return None


def _notation(text: str) -> list[str]:
    syms = {ch for ch in text if unicodedata.category(ch) == "Sm" or "Ͱ" <= ch <= "Ͽ"
            or "←" <= ch <= "⋿"}
    return sorted(syms)


def segment(ex: dict[str, Any], file_name: str, numbered_series: bool = True) -> dict[str, Any]:
    """``numbered_series``: the document belongs to a numbered series (exercise sheets and their solutions);
    only then may a single number in the file name serve as a fallback container number."""
    pages = ex.get("pages") or []
    if not pages:
        return {"container_number": container_number("", file_name, numbered_series), "tasks": [],
                "flags": ["no_text"]}
    joined, offsets = [], []
    pos = 0
    for p in pages:
        offsets.append((pos, p["page"]))
        joined.append(p["text"])
        pos += len(p["text"]) + 1
    text = "\n".join(joined)

    def page_at(i: int) -> int:
        pg = pages[0]["page"]
        for start, number in offsets:
            if start <= i:
                pg = number
        return pg

    heads = list(HEAD.finditer(text))
    tasks: list[dict[str, Any]] = []
    flags: list[str] = []
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        body = text[m.start():end]
        num = m.group("num")
        meta = m.group("meta")
        tasks.append({"number": num, "heading": m.group(0).strip()[:80], "marker_raw": meta,
                      "pages": sorted({page_at(m.start()), page_at(max(m.start(), end - 1))}),
                      "subparts": _subparts(body), "points": _points(body),
                      "notation": _notation(body), "chars": len(body.strip()),
                      "text_sha256": hashlib.sha256(" ".join(body.split()).encode("utf-8")).hexdigest(),
                      "text": body.strip()})
    nums = [t["number"] for t in tasks]
    if len(set(nums)) != len(nums):
        flags.append("duplicate_task_numbers")
    ints = [int(float(x)) for x in nums if x.replace(".", "", 1).isdigit()]
    if ints and ints != list(range(ints[0], ints[0] + len(ints))):
        flags.append("task_numbers_not_consecutive")
    # figures: vector drawings assigned to the task whose heading is the last one above them
    hlist = []
    for p in pages:
        for h in p.get("task_heads") or []:
            m = TASK_HEAD.match(h["text"])
            mm = HEAD.match(h["text"])
            if m and mm:
                hlist.append((p["page"], h["y"], mm.group("num")))
    for t in tasks:
        t["figure_paths"] = 0
    by_num = {t["number"]: t for t in tasks}
    for p in pages:
        for y0, _y1 in p.get("figure_y") or []:
            owner = None
            for pg, y, num in hlist:
                if (pg, y) <= (p["page"], y0):
                    owner = num
            if owner in by_num:
                by_num[owner]["figure_paths"] += 1
    for t in tasks:
        t["has_figure"] = t["figure_paths"] >= 3
    garbled_markers = [t["number"] for t in tasks if t["marker_raw"] and re.fullmatch(r"\(\s*(?:[a-z]\s*)+\)",
                                                                                     t["marker_raw"])]
    if garbled_markers:
        flags.append("heading_markers_need_visual_check")
    cn = container_number(pages[0]["text"], file_name, numbered_series)
    if cn["conflict"]:
        flags.append("container_number_conflict")
    totals = [t["points"]["total"] for t in tasks if t["points"]]
    return {"container_number": cn, "tasks": tasks, "flags": flags,
            "stated_points_total": sum(totals) if totals and len(totals) == len(tasks) else None,
            "tasks_with_points": len(totals)}
