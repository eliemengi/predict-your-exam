"""PyMuPDF-based page extraction with script (super/subscript) preservation.

Two text layers per page:
- ``text_plain``: PyMuPDF reading-order text, only Unicode-normalised (TeX umlaut fix).
- ``text_math``:  same content, but smaller raised/lowered spans are marked as ``^{..}`` / ``_{..}``
  so that e.g. ``Z_{5}`` (residue ring) and ``X^{5}`` (power) stay distinguishable.

Nothing is "corrected": ambiguous layouts (matrices, large delimiters, unmapped glyphs,
orphan script lines) are recorded as flags and must be checked against the original PDF.
Documents are treated as untrusted data: no links are followed, nothing is executed.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# TeX fonts emit the diaeresis as a separate glyph before the vowel ("f¨ur").
_TEX_UMLAUT = re.compile(r"¨\s?([AOUaouEeIi])")
# Large-delimiter pieces from CMEX fonts land in the Unicode private use area (U+F8E5..U+F8FE).
_PUA_DELIMS = re.compile(r"[-]")
_PUA_ANY = re.compile(r"[-]")

SCRIPT_SIZE_RATIO = 0.85     # span is "small" if size < ratio * reference size
SUP_SHIFT_RATIO = 0.15       # raised by more than ratio * reference size  -> superscript
SUB_SHIFT_RATIO = 0.05       # lowered by more than ratio * reference size -> subscript


@dataclass
class PageExtraction:
    page_no: int
    text_plain: str
    text_math: str
    flags: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0


def fix_tex_umlauts(text: str) -> tuple[str, int]:
    """Compose TeX-style separated diaeresis with its vowel. Returns (text, n_replacements)."""
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return unicodedata.normalize("NFC", m.group(1) + "̈")

    return _TEX_UMLAUT.sub(repl, text), count


def _render_line(spans: list[dict[str, Any]]) -> tuple[str, int, int]:
    """Render one PyMuPDF line with script markup. Returns (text, n_sup, n_sub)."""
    spans = [s for s in spans if s["text"]]
    if not spans:
        return "", 0, 0
    ref_size = max(s["size"] for s in spans)
    main = [s for s in spans if s["size"] >= SCRIPT_SIZE_RATIO * ref_size]
    baseline = sorted(s["origin"][1] for s in main)[len(main) // 2] if main else spans[0]["origin"][1]
    out: list[str] = []
    n_sup = n_sub = 0
    for s in sorted(spans, key=lambda s: s["bbox"][0]):
        txt = s["text"]
        small = s["size"] < SCRIPT_SIZE_RATIO * ref_size
        dy = s["origin"][1] - baseline
        if small and txt.strip():
            if dy < -SUP_SHIFT_RATIO * ref_size or (s["flags"] & 1 and dy < 0):
                out.append("^{" + txt.strip() + "}")
                n_sup += 1
                continue
            if dy > SUB_SHIFT_RATIO * ref_size:
                out.append("_{" + txt.strip() + "}")
                n_sub += 1
                continue
        elif not txt.strip() and s["flags"] & 1:
            continue  # whitespace carried by a superscript span
        out.append(txt)
    return "".join(out), n_sup, n_sub


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def mask_control_chars(text: str) -> tuple[str, int]:
    """Some fonts map glyphs (e.g. large delimiters) to C0 control codes. They are not text and
    PostgreSQL rejects NUL; replace them with U+FFFD (visible, countable) instead of dropping them."""
    n = len(_CONTROL.findall(text))
    return _CONTROL.sub("�", text), n


def extract_page(page: pymupdf.Page) -> PageExtraction:
    plain_raw, n_ctrl = mask_control_chars(page.get_text("text"))
    plain, n_uml = fix_tex_umlauts(plain_raw)

    lines_out: list[str] = []
    n_sup = n_sub = orphan_script_lines = 0
    d = page.get_text("dict")
    sizes: list[float] = []
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    sizes.extend([s["size"]] * len(s["text"].strip()))
    body_size = sorted(sizes)[len(sizes) // 2] if sizes else 10.0
    all_lines = [ln for block in d.get("blocks", []) for ln in block.get("lines", [])]

    def is_small(line: dict[str, Any]) -> bool:
        spans = [s for s in line["spans"] if s["text"].strip()]
        return bool(spans) and all(s["size"] < SCRIPT_SIZE_RATIO * body_size for s in spans)

    main_boxes = [ln["bbox"] for ln in all_lines if not is_small(ln) and "".join(s["text"] for s in ln["spans"]).strip()]
    for line in all_lines:
        text, a, b = _render_line(line["spans"])
        n_sup += a
        n_sub += b
        stripped = text.strip()
        if stripped and len(stripped) <= 4 and is_small(line):
            # A short small-font line that sits right next to body text was most likely a script
            # (exponent/index) that PyMuPDF split off; footers/page numbers stand alone.
            x0, y0, x1, y1 = line["bbox"]
            for bx0, by0, bx1, by1 in main_boxes:
                if y0 < by1 and y1 > by0 and (abs(x0 - bx1) < body_size or abs(bx0 - x1) < body_size):
                    orphan_script_lines += 1
                    break
        lines_out.append(text)
    math, _ = fix_tex_umlauts(mask_control_chars("\n".join(lines_out))[0])

    n_delims = len(_PUA_DELIMS.findall(plain))
    n_pua_other = len(_PUA_ANY.findall(plain)) - n_delims
    n_replacement = plain.count("�") - n_ctrl
    flags: dict[str, Any] = {
        "control_glyphs": n_ctrl,                 # glyphs mapped to control codes, shown as U+FFFD
        "umlaut_fixes": n_uml,
        "superscripts": n_sup,
        "subscripts": n_sub,
        "large_delimiter_glyphs": n_delims,       # matrices / column vectors: layout not reconstructed
        "unmapped_private_glyphs": n_pua_other,
        "replacement_chars": n_replacement,
        "orphan_script_lines": orphan_script_lines,  # scripts PyMuPDF placed on their own line
        "body_font_size": round(body_size, 2),
        "empty": not plain.strip(),
    }
    confidence = 1.0
    if n_delims:
        confidence -= 0.2
    if n_pua_other or n_replacement or n_ctrl:
        confidence -= 0.3
    if orphan_script_lines:
        confidence -= 0.1
    if flags["empty"]:
        confidence = 0.0
    flags["needs_review"] = confidence < 1.0
    return PageExtraction(page.number + 1, plain, math, flags, round(max(confidence, 0.0), 2))


def open_pdf(path: Path | None = None, data: bytes | None = None) -> pymupdf.Document:
    if data is not None:
        return pymupdf.open(stream=data, filetype="pdf")
    assert path is not None
    return pymupdf.open(path)


def extract_document(doc: pymupdf.Document) -> list[PageExtraction]:
    return [extract_page(p) for p in doc]


def pdf_metadata(doc: pymupdf.Document) -> dict[str, Any]:
    md = {k: v for k, v in (doc.metadata or {}).items() if v}
    md["page_count"] = doc.page_count
    md["is_encrypted"] = bool(doc.is_encrypted)
    return md
