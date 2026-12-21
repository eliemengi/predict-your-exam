"""Gates on generated documents: TeX-level leak checks and PDF checks (PyMuPDF) for page size, page count,
blank pages, embedded fonts, margins, required/forbidden text, private strings, links and active content."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

import pymupdf

from exampredict.capabilities.tasks import TaskInstance
from exampredict.extract.security import scan

A4 = (595.28, 841.89)
MARGIN_PT = 28.0                       # text must stay at least ~1 cm inside the page edge
_PRIVATE = [re.compile(p) for p in (r"(?:crs|src|prf|run|rev|bpr|pex)_[0-9a-f]{12}", r"[A-Za-z]:\\", r"/Users/",
                                       r"\\Users\\", r"data/pye", r"@[A-Za-z0-9-]+\.[a-z]{2,}")]


def tex_leaks(exam_tex: str, tasks: list[TaskInstance], markers: Iterable[str]) -> list[str]:
    """The exam source must not contain solution text: no solution marker, no complete solution or solution
    intro, and no solution math fragment (display or inline, >= 12 chars) that is not already part of the same
    task's student-facing text (statement data that a solution repeats is not a leak)."""
    probs = []
    for m in markers:
        if m in exam_tex:
            probs.append(f"solution marker {m!r} in exam")
    for i, t in enumerate(tasks):
        student = t.intro + t.figure + "".join(p.prompt for p in t.parts)
        for p in t.parts:
            sol = p.solution.strip()
            if len(sol) >= 12 and sol in exam_tex:
                probs.append(f"task {i + 1}{p.label}: solution text in exam")
            for frag in _math_fragments(sol):
                if frag in exam_tex and frag not in student:
                    probs.append(f"task {i + 1}{p.label}: solution fragment in exam")
                    break
        if t.solution_intro and len(t.solution_intro) >= 12 and t.solution_intro in exam_tex:
            probs.append(f"task {i + 1}: solution intro in exam")
    return probs


def _math_fragments(tex: str) -> list[str]:
    frags = re.findall(r"\\\[(.+?)\\\]", tex, flags=re.S) + re.findall(r"\$([^$]+)\$", tex)
    return [f.strip() for f in frags if len(f.strip()) >= 12]


def private_strings(text: str, extra: Iterable[str] = ()) -> list[str]:
    hits = [rx.pattern for rx in _PRIVATE if rx.search(text)]
    hits += [f"private term #{i}" for i, s in enumerate(extra) if s and s.lower() in text.lower()]
    return hits


def pdf_checks(data: bytes, *, required: Iterable[str], forbidden: Iterable[str], max_pages: int,
               private_terms: Iterable[str] = ()) -> dict[str, Any]:
    doc = pymupdf.open(stream=data, filetype="pdf")
    probs: list[str] = []
    text_all = []
    try:
        if doc.page_count == 0 or doc.page_count > max_pages:
            probs.append(f"page count {doc.page_count} outside 1..{max_pages}")
        unembedded: set[str] = set()
        for page in doc:
            w, h = page.rect.width, page.rect.height
            if abs(w - A4[0]) > 2 or abs(h - A4[1]) > 2:
                probs.append(f"page {page.number + 1} is not A4")
            txt = page.get_text("text")
            text_all.append(txt)
            if not txt.strip() and not page.get_drawings():
                probs.append(f"page {page.number + 1} is blank")
            for b in page.get_text("blocks"):
                x0, y0, x1, y1 = b[:4]
                if x0 < MARGIN_PT or y0 < MARGIN_PT * 0.8 or x1 > w - MARGIN_PT or y1 > h - MARGIN_PT * 0.8:
                    probs.append(f"page {page.number + 1}: content outside the margins")
                    break
            for f in page.get_fonts(full=True):
                if f[1] in ("n/a", ""):
                    unembedded.add(str(f[3]))
        if unembedded:
            probs.append(f"fonts not embedded: {sorted(unembedded)}")
        text = "\n".join(text_all)
        norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text))
        for r in required:
            if r not in norm:
                probs.append(f"required text missing: {r!r}")
        for f in forbidden:
            if f in norm:
                probs.append(f"forbidden text present: {f!r}")
        priv = private_strings(text, private_terms)
        meta = " ".join(str(v) for v in (doc.metadata or {}).values() if v)
        priv += [f"metadata: {p}" for p in private_strings(meta, private_terms)]
        if priv:
            probs.append(f"private strings: {priv}")
        sec = scan(doc)
        if sec.get("risky") or sec.get("uris"):
            probs.append(f"active content or links: {sec}")
        return {"ok": not probs, "problems": probs, "pages": doc.page_count, "chars": len(norm)}
    finally:
        doc.close()


def render_pngs(data: bytes, dpi: int = 70) -> list[bytes]:
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        return [p.get_pixmap(dpi=dpi).tobytes("png") for p in doc]
    finally:
        doc.close()
