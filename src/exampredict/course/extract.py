"""Content-addressed page extraction cache (per document sha256 and extractor version).

Reuses ``exampredict.extract.pdf_text`` (text layer), ``exampredict.extract.security`` (static scan)
and ``exampredict.lecture_notes.scan_pdf`` (ink / blank detection). Nothing here reads handwriting:
pages without a usable text layer are reported as such and routed to assisted visual reading.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from exampredict.course.classify import TASK_HEAD
from exampredict.course.contracts import SCHEMA, check_schema
from exampredict.course.registry import CourseContext
from exampredict.course.store import Workspace

EXTRACTOR_VERSION = "x1"
_PUA = re.compile(r"[-]")
LOW_TEXT_CHARS = 80          # a page with fewer text chars has no usable text layer
STROKE_DRAWINGS = 150        # many vector paths on a low-text page: handwriting strokes
MAX_FIGURE_PATHS = 600       # above this, vector paths are not recorded individually


def _garbled(text: str) -> dict[str, int]:
    return {"replacement_chars": text.count("�"), "private_use_chars": len(_PUA.findall(text)),
            "unassigned_chars": sum(1 for ch in text if unicodedata.category(ch) == "Cn")}


def cache_path(ctx: CourseContext, sha256: str) -> Path:
    return ctx.sub("cache", "extract", sha256[:2], f"{sha256}.{EXTRACTOR_VERSION}.json")


def extract_pdf(path: Path, sha256: str) -> dict[str, Any]:
    import pymupdf

    from exampredict.extract.pdf_text import extract_page, open_pdf, pdf_metadata
    from exampredict.extract.security import scan as security_scan
    from exampredict.lecture_notes import scan_pdf

    pymupdf.TOOLS.mupdf_warnings(reset=True)
    doc = open_pdf(path)
    try:
        if doc.is_encrypted:
            return {"readable": False, "reason": "encrypted", "page_count": doc.page_count}
        sec = security_scan(doc)
        meta = pdf_metadata(doc)
        pages = []
        for p in doc:
            pe = extract_page(p)
            area = p.rect.get_area() or 1.0
            cov = 0.0
            n_img = 0
            for info in p.get_image_info():
                n_img += 1
                bb = pymupdf.Rect(info["bbox"]) & p.rect
                cov = max(cov, bb.get_area() / area)
            drawings = p.get_drawings()
            n_draw = len(drawings)
            text = pe.text_plain
            chars = len(text.strip())
            heads, figs = [], []
            if chars >= LOW_TEXT_CHARS:
                for b in p.get_text("dict")["blocks"]:
                    for ln in b.get("lines", []):
                        t = "".join(sp["text"] for sp in ln["spans"]).strip()
                        if TASK_HEAD.match(t):
                            heads.append({"y": round(ln["bbox"][1], 1), "text": t[:80]})
                if n_draw <= MAX_FIGURE_PATHS:
                    for dr in drawings:
                        r = dr["rect"]
                        if r.height < 2 and r.width > 0.6 * p.rect.width:
                            continue          # horizontal rules (letterheads, separators)
                        figs.append([round(r.y0, 1), round(r.y1, 1)])
            pages.append({"page": p.number + 1, "width": round(p.rect.width, 1), "height": round(p.rect.height, 1),
                          "text": text, "text_chars": chars, "images": n_img, "max_image_coverage": round(cov, 3),
                          "drawings": n_draw, "garbled": _garbled(text), "task_heads": heads,
                          "figure_y": sorted(figs),
                          "extract_flags": {k: v for k, v in pe.flags.items() if v and k != "needs_review"}})
        warnings = pymupdf.TOOLS.mupdf_warnings()
    finally:
        doc.close()
    scan = scan_pdf(path)
    ink = {sp["page"]: sp for sp in scan["pages"]}
    for pg in pages:
        sp = ink[pg["page"]]
        pg["ink"] = sp["ink"]
        if pg["text_chars"] == 0 and sp["blank"]:
            pg["layer"] = "blank"
        elif pg["text_chars"] >= LOW_TEXT_CHARS:
            pg["layer"] = "text"
        elif pg["drawings"] >= STROKE_DRAWINGS:
            pg["layer"] = "vector_strokes"
        elif pg["max_image_coverage"] >= 0.9:
            pg["layer"] = "raster_only"
        else:
            pg["layer"] = "mixed_low_text"
    name, ver = SCHEMA["extraction"]
    return {"schema": name, "version": ver, "extractor_version": EXTRACTOR_VERSION, "sha256": sha256,
            "readable": True, "page_count": len(pages), "metadata": {k: meta.get(k) for k in
                                                                     ("creator", "producer", "format")},
            "security": sec, "mupdf_warnings": sorted({w for w in warnings.splitlines() if w}) if warnings else [],
            "pages": pages,
            "summary": {"text_layer_chars": sum(p["text_chars"] for p in pages),
                        "layers": {k: sum(1 for p in pages if p["layer"] == k)
                                   for k in sorted({p["layer"] for p in pages})},
                        "garbled_pages": [p["page"] for p in pages if any(p["garbled"].values())]}}


def get_extraction(ctx: CourseContext, path: Path, sha256: str) -> dict[str, Any]:
    """Cached by content hash; a cached file whose sha differs from the source is never reused."""
    cp = cache_path(ctx, sha256)
    if cp.exists():
        ex = Workspace.read_json(cp)
        check_schema(ex, "extraction")
        if ex.get("sha256") == sha256 and ex.get("extractor_version") == EXTRACTOR_VERSION:
            return ex
    try:
        ex = extract_pdf(path, sha256)
    except Exception as exc:  # noqa: BLE001 - a corrupt PDF is reported, never fatal for the run
        name, ver = SCHEMA["extraction"]
        ex = {"schema": name, "version": ver, "extractor_version": EXTRACTOR_VERSION, "sha256": sha256,
              "readable": False, "reason": f"{type(exc).__name__}", "page_count": 0, "pages": []}
    if "schema" not in ex:
        name, ver = SCHEMA["extraction"]
        ex = {"schema": name, "version": ver, "extractor_version": EXTRACTOR_VERSION, "sha256": sha256, **ex,
              "pages": []}
    ctx.ws.write_immutable_json(cp, ex)
    return ex


def doc_text(ex: dict[str, Any]) -> str:
    return "\n".join(p["text"] for p in ex.get("pages") or [])
