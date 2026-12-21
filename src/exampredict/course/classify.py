"""Content-based kind proposals with categorical confidence and reasons.

A proposal never overrides a declared kind. Conflicts and every exam-shaped document become review
items; authentic-versus-practice is always a high-impact question that content alone cannot settle.
The vocabulary below is generic multilingual *structural* vocabulary (document-type words), not a
list of course, institution or topic terms.
"""
from __future__ import annotations

import re
from typing import Any

from exampredict.course.contracts import EXAM_KINDS

_F = re.IGNORECASE | re.MULTILINE
VOCAB = {
    "exercise_sheet": re.compile(r"(übungsblatt|aufgabenblatt|\bübung\b|\d+\.\s*übung|exercise sheet|problem set|"
                                 r"homework|assignment|worksheet|tutorial sheet|feuille d'exercices|esercitazione)", _F),
    "exercise_solution": re.compile(r"(musterlösung|lösungsvorschlag|lösungen|\blösung\b|sample solutions?|"
                                    r"model (?:solutions?|answers?)|\bsolutions?\b|corrigé)", _F),
    "practice_exam": re.compile(r"(probeklausur|übungsklausur|musterklausur|testklausur|mock exam|practice exam|"
                                r"sample exam|examen blanc)", _F),
    "exam": re.compile(r"(\bklausur\b|prüfung|zwischenklausur|\bexam(?:ination)?\b|midterm|final exam|"
                       r"\bexamen\b|\besame\b)", _F),
    "toc": re.compile(r"^(inhaltsverzeichnis|inhalt|contents|table of contents|sommaire|índice|indice)\s*$", _F),
}
TASK_HEAD = re.compile(r"^(aufgabe|exercise|problem|task|question|frage|exercice|esercizio)\s+\d+", _F)
EXAM_FORM = re.compile(r"(\bname\b|matrikel|student id|\bpunkte\b|\bpoints\b|hilfsmittel|permitted aids|"
                       r"bearbeitungszeit|time allowed|duration)", _F)


def _head(ex: dict[str, Any], chars: int = 600) -> str:
    pages = ex.get("pages") or []
    return (pages[0]["text"] if pages else "")[:chars]


def detect(ex: dict[str, Any]) -> dict[str, Any]:
    """Return {detected_kind, confidence, reasons, signals}. ``confidence`` is categorical."""
    if not ex.get("readable"):
        return {"detected_kind": "unknown", "confidence": "none", "reasons": ["document not readable"],
                "signals": {}}
    pages = ex["pages"]
    n = len(pages)
    layers = ex["summary"]["layers"]
    head = _head(ex)
    full = "\n".join(p["text"] for p in pages[: min(n, 12)])
    sig: dict[str, Any] = {
        "pages": n,
        "text_pages": layers.get("text", 0),
        "handwriting_like_pages": layers.get("raster_only", 0) + layers.get("vector_strokes", 0),
        "landscape_pages": sum(1 for p in pages if p["width"] > p["height"] * 1.15),
        "task_headings": len(TASK_HEAD.findall("\n".join(p["text"] for p in pages))),
        "toc": bool(VOCAB["toc"].search(full)),
    }
    for k in ("exercise_sheet", "exercise_solution", "practice_exam", "exam"):
        sig[f"head_{k}"] = bool(VOCAB[k].search(head))
    sig["exam_form_fields"] = len({m.lower() for m in EXAM_FORM.findall(head)})
    reasons: list[str] = []
    cands: list[tuple[str, str]] = []
    nonblank = n - layers.get("blank", 0)
    if nonblank and sig["handwriting_like_pages"] >= max(1, int(0.8 * nonblank)) and sig["text_pages"] == 0:
        cands.append(("handwritten_or_scanned", "clear"))
        reasons.append("no usable text layer; pages are raster images or vector strokes")
    if sig["head_practice_exam"]:
        cands.append(("practice_exam", "probable"))
        reasons.append("first page uses practice-exam vocabulary")
    elif sig["head_exam"] and (sig["exam_form_fields"] >= 2 or sig["task_headings"]):
        cands.append(("exam_like", "probable"))
        reasons.append("first page has exam vocabulary and exam-form fields or task headings")
    if sig["head_exercise_solution"] and sig["task_headings"]:
        cands.append(("exercise_solution", "probable"))
        reasons.append("solution vocabulary in the header and task headings")
    elif sig["head_exercise_sheet"] and sig["task_headings"] and not sig["head_exam"]:
        cands.append(("exercise_sheet", "probable"))
        reasons.append("exercise-sheet vocabulary in the header and task headings")
    if sig["toc"] and n >= 20 and sig["text_pages"] >= 0.8 * n:
        cands.append(("script", "probable"))
        reasons.append("long text document with a table of contents")
    if sig["landscape_pages"] >= 0.8 * n and n >= 5 and not cands:
        cands.append(("lecture_slides", "probable"))
        reasons.append("mostly landscape pages")
    kinds = sorted({k for k, _ in cands})
    if not kinds:
        return {"detected_kind": "unknown", "confidence": "none", "reasons": ["no structural signal"],
                "signals": sig}
    if len(kinds) > 1:
        # an exam-shaped document that also looks like a solution etc. stays ambiguous
        return {"detected_kind": "unknown", "confidence": "ambiguous",
                "candidates": kinds, "reasons": reasons, "signals": sig}
    kind = kinds[0]
    conf = dict(cands)[kind]
    if kind in ("exercise_sheet", "exercise_solution", "script") and conf == "probable" and \
            (sig["task_headings"] >= 2 or kind == "script"):
        conf = "clear"
    return {"detected_kind": kind, "confidence": conf, "reasons": reasons, "signals": sig}


_COMPATIBLE = {
    "lecture_notes": {"handwritten_or_scanned", "unknown", "script"},
    "script": {"script", "unknown"},
    "lecture_slides": {"lecture_slides", "unknown", "script"},
    "exercise_sheet": {"exercise_sheet", "unknown"},
    "exercise_solution": {"exercise_solution", "unknown"},
    "practice_exam": {"practice_exam", "exam_like", "unknown"},
    "authentic_exam": {"exam_like", "unknown"},
    "exam_solution": {"exercise_solution", "exam_like", "practice_exam", "unknown"},
    "formula_sheet": {"unknown", "handwritten_or_scanned"},
    "syllabus": {"unknown", "script"},
    "other": set(),
    "unsorted": set(),
}


def resolve(source: dict[str, Any], det: dict[str, Any], confirmed: dict[str, Any] | None) -> dict[str, Any]:
    """Combine declaration, detection and owner confirmation into an effective kind plus review flags.

    Precedence: owner confirmation > declaration > clear detection (never for exam kinds)."""
    declared = source.get("declared_kind")
    detected = det["detected_kind"]
    flags: list[dict[str, Any]] = []
    stmts = {s["field"]: s for s in source.get("statements") or []}
    if confirmed:
        effective, status = confirmed["kind"], "confirmed"
    elif declared and declared != "unsorted":
        effective, status = declared, "declared"
        if declared != "other" and detected not in _COMPATIBLE.get(declared, set()) and det["confidence"] != "none":
            status = "conflict_pending"
            flags.append({"flag": "declared_detected_conflict", "impact": "medium",
                          "detail": f"declared {declared}, content suggests {detected} ({det['confidence']})"})
    elif detected not in ("unknown", "exam_like") and det["confidence"] == "clear":
        effective, status = detected, "proposed"
    else:
        effective, status = "unknown", "pending_review"
        flags.append({"flag": "kind_undetermined", "impact": "medium",
                      "detail": f"no declaration and detection is {det['confidence']}"})
    if effective == "handwritten_or_scanned":
        effective = "lecture_notes"
    exam_prov = (stmts.get("exam_provenance") or {}).get("value")
    exam_shaped = effective in EXAM_KINDS or detected in ("exam_like", "practice_exam")
    if exam_shaped:
        if effective == "authentic_exam" and status != "confirmed":
            flags.append({"flag": "authentic_exam_unconfirmed", "impact": "high",
                          "detail": "declared authentic; counts as an exam event only after owner confirmation"})
        elif exam_prov is None and status != "confirmed":
            flags.append({"flag": "exam_provenance_unresolved", "impact": "high",
                          "detail": "exam-shaped document without a provenance statement (authentic vs practice)"})
    return {"declared_kind": declared, "detected_kind": detected, "confidence": det["confidence"],
            "reasons": det["reasons"], "effective_kind": effective, "review_status": status,
            "exam_provenance": exam_prov if exam_shaped else None,
            "confirmed_kind": confirmed["kind"] if confirmed else None, "flags": flags}
