"""Layout gates of generator v3 on the rendered MockExam.pdf (Phase 7.5 §7, §24, §25.1; gates D, E, F, L).

Everything here is measured in the PDF (PyMuPDF text spans and vector drawings), never in the LaTeX source:
page count and A4 size, page roles and task placement (headings per page), single-line headings inside the text
block, check boxes, ruled justification lines and their pitch, the repeated proof steps with correction space,
the cover (title, identity fields, points table reconciled with the tasks, accurate answer-medium instructions,
no technical metadata), text inside the margins, answer lines not crossing text, footer page numbers.

These checks establish geometry and presence. They do NOT establish visual quality or natural language; the
page-by-page visual comparison with Demo remains a separate, documented inspection (Phase 7.5 §29)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from exampredict.generator.v3.model import MainTask
from exampredict.generator.v3.profile import Profile

PT_PER_MM = 72 / 25.4
HEAD_RE = re.compile(r"^(?P<num>\d+)\s*Aufgabe:\s*(?P<rest>.+)$")
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]


def _mm(pt: float) -> float:
    return pt / PT_PER_MM


LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


def clean(s: str) -> str:
    for k, v in LIGATURES.items():
        s = s.replace(k, v)
    return s


def _rows(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge PDF text lines that share a baseline (e.g. the section number and the heading text, which PyMuPDF
    reports as separate blocks) into visual rows, left to right."""
    rows: list[list[dict[str, Any]]] = []
    for ln in sorted(lines, key=lambda x: (round(x["base"], 0), x["bbox"][0])):
        if rows and abs(rows[-1][0]["base"] - ln["base"]) < 1.5 and ln["bbox"][0] > rows[-1][-1]["bbox"][0]:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    out = []
    for r in rows:
        out.append({"text": " ".join(x["text"] for x in r), "base": r[0]["base"],
                    "bbox": (min(x["bbox"][0] for x in r), min(x["bbox"][1] for x in r),
                             max(x["bbox"][2] for x in r), max(x["bbox"][3] for x in r)),
                    "size": max(x["size"] for x in r), "bold": all(x["bold"] for x in r),
                    "fonts": sorted({f for x in r for f in x["fonts"]})})
    return out


def analyse(pdf: Path) -> list[dict[str, Any]]:
    """Per page: visual text rows (text, bbox, max size, bold), spans with fonts, words and thin horizontal rules.
    Ligatures are normalised (Latin Modern sets 'ff' as one glyph)."""
    import pymupdf

    doc = pymupdf.open(pdf)
    pages = []
    try:
        for page in doc:
            lines, spans = [], []
            for b in page.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    sp = [s for s in ln["spans"] if s["text"].strip()]
                    if not sp:
                        continue
                    spans += [s | {"text": clean(s["text"])} for s in sp]
                    lines.append({"text": clean("".join(s["text"] for s in ln["spans"]).strip()),
                                  "bbox": tuple(ln["bbox"]), "base": sp[0]["origin"][1],
                                  "size": max(s["size"] for s in sp),
                                  "bold": any(s["flags"] & 16 or "Bold" in s["font"] for s in sp),
                                  "fonts": sorted({s["font"] for s in sp})})
            rules = []
            for d in page.get_drawings():
                r = d["rect"]
                if r.width > 50 * PT_PER_MM and r.height <= 1.2:
                    rules.append((r.x0, r.y0, r.x1, r.y1))
            pages.append({"width": page.rect.width, "height": page.rect.height, "lines": _rows(lines),
                          "spans": spans, "rules": sorted(rules, key=lambda x: x[1]),
                          "words": [w[:4] + (clean(w[4]),) + w[5:] for w in page.get_text("words")],
                          "text": clean(page.get_text())})
    finally:
        doc.close()
    return pages


def _headings(pg: dict[str, Any], min_size: float) -> list[dict[str, Any]]:
    return [ln for ln in pg["lines"] if ln["bold"] and ln["size"] >= min_size]


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def gates(pdf: Path, tasks: list[MainTask], page_plan: list[dict[str, Any]], P: Profile,
          heading_texts: dict[int, str]) -> dict[str, dict[str, Any]]:
    pages = analyse(pdf)
    by_num = {t.number: t for t in tasks}
    left, right = float(P.get("page.margins_mm.left")), float(P.get("page.margins_mm.right"))
    bottom = float(P.get("page.margins_mm.bottom"))
    out: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ D: architecture
    arch: list[str] = []
    if len(pages) != len(page_plan):
        arch.append(f"{len(pages)} pages, the page plan requires {len(page_plan)}")
    for i, pg in enumerate(pages, 1):
        w, h = round(_mm(pg["width"])), round(_mm(pg["height"]))
        if (w, h) != (210, 297):
            arch.append(f"page {i}: {w}x{h} mm is not A4")
        body = [ln for ln in pg["lines"] if ln["bbox"][3] < pg["height"] - _mm_to_pt(bottom) + 2]
        if not body:
            arch.append(f"page {i}: blank page")
        foot = [w for w in pg["words"] if w[1] > pg["height"] - _mm_to_pt(bottom) and w[4] == str(i)]
        mid = pg["width"] / 2
        if not foot or abs((foot[0][0] + foot[0][2]) / 2 - mid) > 3 * PT_PER_MM:
            arch.append(f"page {i}: centred page number {i} missing")
    head_size = 12.5
    found: dict[int, int] = {}
    head_lines: dict[int, dict[str, Any]] = {}
    for i, pg in enumerate(pages, 1):
        for ln in _headings(pg, head_size):
            m = HEAD_RE.match(ln["text"])
            if m:
                n = int(m.group("num"))
                if n in found:
                    arch.append(f"task {n}: heading appears twice")
                found[n] = i
                head_lines[n] = ln | {"page": i}
    for p in page_plan:
        for n in p["tasks"]:
            if found.get(n) != p["page"]:
                arch.append(f"task {n} ({by_num[n].role}) on page {found.get(n)}, required page {p['page']}")
        extra = [n for n, pg in found.items() if pg == p["page"] and n not in p["tasks"]]
        if extra:
            arch.append(f"page {p['page']} ({p['role']}) carries tasks {extra}")
    out["architecture"] = {"title": "Architektur: 4 Seiten, 6 Aufgaben, Seitenrollen, keine geteilten Aufgaben",
                           "problems": arch, "detail": f"{len(pages)} Seiten; Aufgaben je Seite "
                           + ", ".join(f"S.{p['page']}: {p['tasks']}" for p in page_plan)}

    # ------------------------------------------------------------------ E: headings
    hp: list[str] = []
    single = bool(P.get("heading.single_line"))
    text_right = pages[0]["width"] - _mm_to_pt(right) if pages else 0
    for n, ln in head_lines.items():
        m = HEAD_RE.match(ln["text"])
        if _norm("Aufgabe: " + m.group("rest")) != _norm(heading_texts[n]):
            hp.append(f"task {n}: heading text {ln['text']!r} differs from {heading_texts[n]!r}")
        if ln["bbox"][2] > text_right + 1.0:
            hp.append(f"task {n}: heading exceeds the text block by {_mm(ln['bbox'][2] - text_right):.1f} mm")
    task_pages = {p["page"] for p in page_plan if p["tasks"]}
    if single:
        for i, pg in enumerate(pages, 1):
            if i not in task_pages and i <= len(page_plan):
                continue                                    # cover: 'Hinweise' is not a task heading
            for ln in _headings(pg, head_size):
                if not HEAD_RE.match(ln["text"]):
                    hp.append(f"page {i}: heading continuation line {ln['text']!r} (wrapped heading)")
    out["headings"] = {"title": "Überschriften: Demo-Grammatik, einzeilig, im Satzspiegel", "problems": hp,
                       "detail": f"{len(head_lines)} Überschriften gefunden"}

    # ------------------------------------------------------------------ F: functional answer format
    fp: list[str] = []
    tf_page = next(p for p in page_plan if p["role"] == "true_false")
    tf_task = by_num[tf_page["tasks"][0]]
    n_st = len(tf_task.items)
    yes, no = P.get("true_false.checkbox_labels")
    n_lines = int(P.get("true_false.lines_per_statement"))
    if len(pages) >= tf_page["page"]:
        pg = pages[tf_page["page"] - 1]
        boxes = pg["text"].count("□")
        if boxes != 2 * n_st:
            fp.append(f"true/false page: {boxes} check boxes, expected {2 * n_st}")
        first = min([w[1] for w in pg["words"] if w[4] == "(a)."] or [0.0])
        words = [w[4].replace("□", "") for w in pg["words"] if w[1] >= first - 1]
        if words.count(yes) != n_st or words.count(no) != n_st:
            fp.append(f"true/false page: labels {yes}/{no} found {words.count(yes)}/{words.count(no)} times")
        rules = pg["rules"]
        if len(rules) != n_st * n_lines:
            fp.append(f"true/false page: {len(rules)} justification lines, expected {n_st * n_lines}")
        pitches = [_mm(b[1] - a[1]) for a, b in zip(rules, rules[1:])]
        if pitches and min(pitches) < 0.85 * float(P.get("true_false.line_spacing_mm")):
            fp.append(f"true/false page: line pitch {min(pitches):.1f} mm below the reference")
        for r in rules:
            for s in pg["spans"]:
                x0, y0, x1, y1 = s["bbox"]
                if x1 > r[0] and x0 < r[2] and y0 + 1.5 < r[1] < y1 - 1.5:
                    fp.append(f"true/false page: answer line crosses text {s['text'][:30]!r}")
    pr_page = next(p for p in page_plan if p["role"] == "proof_critique")
    pr_task = by_num[pr_page["tasks"][0]]
    n_steps = len(pr_task.data["proof"]["steps"])
    copy_gap = float(P.get("proof_critique.copy_gap_mm"))
    if P.get("proof_critique.copy_of_steps") and len(pages) >= pr_page["page"]:
        pg = pages[pr_page["page"] - 1]
        ys = {w[4]: w[1] for w in pg["words"] if w[4] in ("Beweisvorschlag:", "(a).", "(b).")}
        label_x = _mm_to_pt(left) + 15 * PT_PER_MM          # step labels sit in the left label column
        romans = {r + "." for r in ROMAN[:n_steps]}
        steps = [(w[4], w[1]) for w in pg["words"] if w[4] in romans and w[0] < label_x]
        if len(ys) < 3:
            fp.append("proof page: 'Beweisvorschlag:', (a). or (b). missing")
        else:
            prop = [s for s, y in steps if ys["Beweisvorschlag:"] < y < ys["(a)."]]
            copy = [(s, y) for s, y in steps if y > ys["(b)."]]
            want = [r + "." for r in ROMAN[:n_steps]]
            if prop != want:
                fp.append(f"proof page: proposed steps {prop} != {want}")
            if [s for s, _ in copy] != want:
                fp.append(f"proof page: correction copy {[s for s, _ in copy]} != {want}")
            else:
                gaps = [_mm(b[1] - a[1]) for a, b in zip(copy, copy[1:])]
                if gaps and min(gaps) < copy_gap:
                    fp.append(f"proof page: correction space {min(gaps):.1f} mm between copied steps < {copy_gap} mm")
    out["answer_format"] = {"title": "Antwortformat: Kästchen, Begründungslinien, Beweiskopie mit Korrekturraum",
                            "problems": fp}

    # ------------------------------------------------------------------ cover
    cp: list[str] = []
    if pages:
        pg = pages[0]
        text = pg["text"]
        for bad in P.get("cover.forbidden_content"):
            if bad in text:
                cp.append(f"cover contains technical metadata {bad!r}")
        if P.get("cover.title") not in text:
            cp.append("cover title missing")
        for f in P.get("cover.identity_fields"):
            if f not in [w[4] for w in pg["words"]]:
                cp.append(f"identity field {f!r} missing")
        if re.search(r"keine[nm]?\s+(Platz|Antwortraum)", text):
            cp.append("cover claims that there is no answer space")
        for phrase in ("separaten Blättern", "direkt auf dem Aufgabenblatt", "Kopie"):
            if phrase not in text.replace("\n", " "):
                cp.append(f"cover instructions lack the answer medium {phrase!r}")
        rows = P.get("cover.points_table_rows")
        pw = [w for w in pg["words"] if w[4] == rows[1]]
        if not pw:
            cp.append("points row missing")
        else:
            y = (pw[-1][1] + pw[-1][3]) / 2
            row = [w[4] for w in sorted(pg["words"], key=lambda w: w[0]) if abs((w[1] + w[3]) / 2 - y) < 3
                   and w[4] != rows[1]]
            want = [str(t.points) for t in tasks] + [str(sum(t.points for t in tasks))]
            if row != want:
                cp.append(f"points table row {row} does not reconcile with the tasks {want}")
        hw = [w for w in pg["words"] if w[4] == rows[0]]
        if hw:
            y = (hw[-1][1] + hw[-1][3]) / 2
            row = [w[4] for w in sorted(pg["words"], key=lambda w: w[0]) if abs((w[1] + w[3]) / 2 - y) < 3
                   and w[4] != rows[0]]
            if row[:len(tasks)] != [str(t.number) for t in tasks]:
                cp.append(f"points table header {row} does not list the tasks")
    out["cover"] = {"title": "Deckblatt: Titel, Felder, Punktetabelle abgeglichen, korrekte Hinweise, keine "
                             "technischen Metadaten", "problems": cp}

    # ------------------------------------------------------------------ L: geometry inside the text block
    gp: list[str] = []
    free: dict[int, float] = {}
    footer_words = set(str(P.get("footer.unofficial_mark")).split())
    for i, pg in enumerate(pages, 1):
        lo, hi = _mm_to_pt(left) - 2.5 * PT_PER_MM, pg["width"] - _mm_to_pt(right) + 2.5 * PT_PER_MM
        block_bottom = pg["height"] - _mm_to_pt(bottom)
        for s in pg["spans"]:
            x0, _, x1, y1 = s["bbox"]
            if y1 > block_bottom + 3:                      # below the text block: only the footer may sit here
                if not set(s["text"].split()) <= footer_words | {str(i)}:
                    gp.append(f"page {i}: text in the bottom margin {s['text'][:30]!r}")
                continue
            if x0 < lo or x1 > hi:
                gp.append(f"page {i}: text outside the text block {s['text'][:30]!r}")
        body = [ln["bbox"][3] for ln in pg["lines"] if ln["bbox"][3] < pg["height"] - _mm_to_pt(bottom) + 1]
        body += [r[3] for r in pg["rules"]]
        free[i] = round(_mm(pg["height"] - _mm_to_pt(bottom) - max(body)), 1) if body else 0.0
    out["geometry"] = {"title": "Geometrie: Text im Satzspiegel, kein Abschneiden", "problems": sorted(set(gp)),
                       "detail": "freier Raum unten je Seite (mm): " + ", ".join(f"S.{k} {v}" for k, v in free.items()),
                       "free_bottom_mm": free}
    return out


def _mm_to_pt(mm: float) -> float:
    return mm * PT_PER_MM


def overflow(results: dict[str, dict[str, Any]]) -> bool:
    """True if the PDF shows a capacity problem (more pages than the plan, or a task pushed off its page). Only
    then may a permitted typographic resolution be tried; every other failure fails the build immediately."""
    return any("pages, the page plan" in p or "required page" in p for p in results["architecture"]["problems"])
