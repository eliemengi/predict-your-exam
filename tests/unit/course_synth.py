"""Synthetic, test-only course material (English, invented topics). Generated at test time into a temporary
directory; never real course material, never an exam event, never training or calibration data."""
from __future__ import annotations

from pathlib import Path

import pymupdf

from exampredict.config import PROJECT_ROOT

MARK = "SYNTHETIC TEST FIXTURE - not course material"


def _guard(root: Path) -> None:
    root = root.resolve()
    for forbidden in (PROJECT_ROOT / "data", PROJECT_ROOT / "predictions", PROJECT_ROOT / "reports"):
        try:
            root.relative_to(forbidden.resolve())
        except ValueError:
            continue
        raise RuntimeError("synthetic fixtures must never be written into project data folders")


def text_pdf(path: Path, pages: list[str], width: float = 595, height: float = 842) -> Path:
    _guard(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for txt in pages:
        p = doc.new_page(width=width, height=height)
        y = 60
        for ln in txt.splitlines():
            p.insert_text((50, y), ln, fontsize=10)
            y += 14
    doc.set_metadata({"producer": MARK})
    doc.save(path)
    doc.close()
    return path


def raster_pdf(path: Path, n_pages: int, blank: tuple[int, ...] = ()) -> Path:
    """'Handwritten' pages: page-filling raster images with ink blocks, no text layer."""
    _guard(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for i in range(n_pages):
        p = doc.new_page(width=600, height=849)
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 300, 424), False)
        pix.clear_with(255)
        if i + 1 not in blank:
            for k in range(12):
                pix.set_rect(pymupdf.IRect(20 + 7 * k, 30 + 25 * k, 200 + 3 * k, 36 + 25 * k), (20,))
        p.insert_image(p.rect, pixmap=pix)
    doc.set_metadata({"producer": MARK})
    doc.save(path)
    doc.close()
    return path


def problem_set(n: int, topic: str, tasks: list[tuple[int, list[str]]]) -> list[str]:
    lines = [MARK, f"Graph Theory A - Problem Set {n}", ""]
    for k, (pts, subs) in enumerate(tasks, start=1):
        lines.append(f"Problem {k} ({pts} points): Consider a {topic} with property number {n}{k}.")
        lines.append(f"Explain the {topic} construction in detail for instance {k} of set {n}.")
        for j, s in enumerate(subs):
            lines.append(f"({chr(97 + j)}) {s} for the {topic} of problem {k}.")
    return ["\n".join(lines)]


def solutions(n: int, topic: str, tasks: list[list[str]]) -> list[str]:
    lines = [MARK, f"Problem Set {n} - Sample Solutions", ""]
    for k, subs in enumerate(tasks, start=1):
        lines.append(f"Problem {k}:")
        lines.append(f"The {topic} of problem {k} satisfies the property; we argue directly.")
        for j, s in enumerate(subs):
            lines.append(f"({chr(97 + j)}) {s} answer for problem {k}.")
    return ["\n".join(lines)]


def script_pages() -> list[str]:
    """30 pages; printed page number = pdf page - 2; three parts with annotations."""
    filler = ("This paragraph explains the material with enough words to form a text layer on the page, "
              "including definitions, examples and remarks.")
    contents = "\n".join(["Contents", "I.", "Basics", "(Content of the course Graph Theory A)",
                          "1. Graphs", "5", "1.1. Definitions . . . . . . . 5", "1.2. Paths . . . . . . 7",
                          "2. Trees", "9", "II.", "Advanced Topics", "(Content of the course Graph Theory B)",
                          "3. Flows", "13", "III.", "Further Reading", "(optional, not examinable)",
                          "4. Matroids", "19"])
    pages = [f"{MARK}\nGraph Theory Lecture Text\nfor the courses Graph Theory A and B\n{filler}", contents]
    for pdf in range(3, 31):
        printed = pdf - 2
        if pdf in (6, 14, 20):
            roman = {6: "I", 14: "II", 20: "III"}[pdf]
            pages.append(f"Part {roman}.\nPart title")
            continue
        head = {7: "1 Graphs", 9: "1.2. Paths", 11: "2 Trees", 15: "3 Flows", 21: "4 Matroids"}.get(pdf, "Section text")
        pages.append(f"{head}\n{filler}\n{filler}\n{printed}")
    return pages


def build_course(root: Path) -> dict[str, Path]:
    """Write a complete synthetic course below ``root`` (folder names differ from any real course)."""
    _guard(root)
    f = {}
    f["script"] = text_pdf(root / "book" / "lecture_text.pdf", script_pages())
    f["notes1"] = raster_pdf(root / "handwritten" / "week one.pdf", 3, blank=(3,))
    f["notes2"] = raster_pdf(root / "handwritten" / "Übung ä ß notes.pdf", 2)
    topics = {1: "graph", 2: "tree", 10: "flow network"}
    for n, topic in topics.items():
        f[f"ps{n}"] = text_pdf(root / "problem-sets" / f"Problem Set {n}.pdf",
                               problem_set(n, topic, [(4, ["Define it", "Prove it"]), (6, [])]))
    f["sol1"] = text_pdf(root / "answers" / "answers-1.pdf", solutions(1, "graph", [["Define it", "Prove it"], []]))
    # partial: only (a) of problem 1, problem 2 missing
    f["sol2"] = text_pdf(root / "answers" / "answers-2.pdf", solutions(2, "tree", [["Define it"]]))
    f["mock"] = text_pdf(root / "practice" / "mock.pdf", ["\n".join([
        MARK, "Practice Exam - Graph Theory A", "Name:", "Student ID:", "Time allowed: 90 minutes",
        "Problem 1 (10 points): Consider a graph with property number 11.",
        "Explain the graph construction in detail for instance 1 of set 1.",
        "(a) Define it for the graph of problem 1.", "(b) Prove it for the graph of problem 1.",
        "Problem 2 (5 points): Draw a spanning tree."])])
    return f


DECLARATION = """schema: pye_intake_declaration
version: 1
roots:
  - label: upload
    path: "{root}"
categories:
  - {{match: "book/*", declared_kind: script}}
  - {{match: "handwritten/*", declared_kind: lecture_notes}}
  - {{match: "problem-sets/*", declared_kind: exercise_sheet}}
  - {{match: "answers/*", declared_kind: exercise_solution}}
  - {{match: "practice/*", declared_kind: practice_exam}}
statements:
  - {{match: "practice/*", field: exam_provenance, value: practice_unknown, source: user}}
declared_absent: [authentic_exam]
"""


def declaration(root: Path, extra_categories: str = "", absent: bool = True) -> bytes:
    txt = DECLARATION.format(root=root.as_posix())
    if extra_categories:
        txt = txt.replace("statements:", extra_categories + "statements:")
    if not absent:
        txt = txt.replace("declared_absent: [authentic_exam]", "declared_absent: []")
    return txt.encode("utf-8")


TAXONOMY = """schema: pye_taxonomy_proposal
version: 1
taxonomy_id: synthetic_topics
taxonomy_version: 1
status: proposed
topics:
  - {code: G, name: Graphs, parent: null, script_refs: ["1"], scope_proposal: in_scope_candidate}
  - {code: G.BASIC, name: Graph basics, parent: G, task_types: [TT.DEFINE], script_refs: ["1.1"], match_terms: [graph]}
  - {code: G.TREE, name: Trees, parent: G, prerequisites: [G.BASIC], task_types: [TT.DRAW], script_refs: ["2"], match_terms: [tree]}
  - {code: G.FLOW, name: Flows, parent: null, task_types: [TT.DEFINE], script_refs: ["3"], match_terms: [flow], scope_proposal: uncertain}
task_types:
  - {code: TT.DEFINE, name: Define and prove, capabilities: [proof.general]}
  - {code: TT.DRAW, name: Draw a structure, capabilities: []}
"""
