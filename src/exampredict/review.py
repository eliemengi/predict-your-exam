"""Generate human review sheets (Markdown) for proposed exam annotations.

Output goes to data/annotations/review/ (git-ignored: contains examination text excerpts).
The sheet is an aid only — the original PDF page is authoritative.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from exampredict.annotation import load_annotation, load_taxonomy, subtask_ref
from exampredict.config import Settings
from exampredict.ingest.inventory import read_manifest


def task_texts(pages: list[dict], tasks: list[dict]) -> dict[int, str]:
    """Slice text_math between consecutive task headings (best effort, for reading only)."""
    full = ""
    offsets = []
    for p in pages[1:]:
        offsets.append((len(full), p["page_no"]))
        full += p["text_math"] + "\n"
    out: dict[int, str] = {}
    positions = []
    for t in tasks:
        num = t["number"]
        m = re.search(rf"(?m)^(Aufgabe\s+{num}\b|{num}\.\s|{num}\nAufgabe:)", full[positions[-1] if positions else 0:])
        positions.append((positions[-1] if positions else 0) + (m.start() if m else 0))
    for i, t in enumerate(tasks):
        end = positions[i + 1] if i + 1 < len(positions) else len(full)
        out[t["number"]] = full[positions[i]:end]
    return out


def split_subtasks(text: str, labels: list[str]) -> dict[str, str]:
    if labels == [""]:
        return {"": text}
    out: dict[str, str] = {}
    idx = [(lab, m.start()) for lab in labels if (m := re.search(rf"(?m)^\({lab}\)", text))]
    for i, (lab, start) in enumerate(idx):
        end = idx[i + 1][1] if i + 1 < len(idx) else len(text)
        out[lab] = text[start:end]
    return out


def write_review_sheets(settings: Settings) -> list[Path]:
    tax = load_taxonomy()
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    manifest = {e.doc_key: e for e in read_manifest(settings.manifest_path)}
    out_dir = settings.annotations_dir / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for x in seg["exams"]:
        path = settings.annotations_dir / tax.taxonomy_id / f"{x['exam_key']}.yaml"
        if x["kind"] != "midterm" or not path.exists():
            continue
        ann = load_annotation(path, tax)
        entry = manifest[x["doc_key"]]
        pages = json.loads((settings.interim_dir / "pages" / f"{entry.sha256}.json").read_text(encoding="utf-8"))
        texts = task_texts(pages, x["tasks"])
        lines = [f"# Review sheet {x['exam_key']} ({x['semester']}, {x['attempt']})", "",
                 f"Source: `{x['doc_key']}` — open `{entry.local_path}`", "",
                 "Check each row against the PDF; then edit the YAML (`status: verified`, `reviewer: <name>`).",
                 "Topic weights are primary-topic shares; vehicles are secondary skills.", ""]
        for t in x["tasks"]:
            lines += [f"## Task {t['number']} — {t['points']:g} points (page {t['page_no']})",
                      f"_Heading:_ {t['heading']}", ""]
            parts = split_subtasks(texts.get(t["number"], ""), [s["label"] for s in t["subtasks"]])
            for s in t["subtasks"]:
                ref = subtask_ref(t["number"], s["label"])
                item = ann.items.get(ref)
                topics = ", ".join(f"{c} ({w:g})" for c, w in item.topics.items()) if item else "—"
                vehicles = ", ".join(item.vehicles) if item and item.vehicles else "—"
                types = ", ".join(item.types) if item else "—"
                excerpt = " ".join(parts.get(s["label"], "").split())[:600]
                lines += [f"### {ref} — {s['points']:g} P., page {s['page_no']}"
                          + (" (BONUS)" if s["is_bonus"] else ""),
                          f"- proposed topics: **{topics}**; vehicles: {vehicles}",
                          f"- task types: {types}; confidence {item.confidence if item else '—'}; "
                          f"status `{item.status if item else '—'}`"
                          + (f"; note: {item.note}" if item and item.note else ""),
                          f"- extracted text: {excerpt or '(not sliced — read PDF)'}", "",
                          "- [ ] verified   correction: ______________________", ""]
        out = out_dir / f"{x['exam_key']}.md"
        out.write_text("\n".join(lines), encoding="utf-8")
        written.append(out)
    return written


# --------------------------------------------------------------------------- review table
REVIEW_COLUMNS = ["priority", "exam_id", "semester", "item", "points", "document", "page", "primary_topics",
                  "vehicle_topics", "task_types", "confidence", "status", "ai_verdict", "ai_note", "ambiguity",
                  "priority_reasons"]


def review_priority(item, points: float | None, exam_points: float | None, page_needs_review: bool,
                    is_conditional) -> tuple[float, list[str], list[str]]:
    """Heuristic review priority (not a probability). Returns (score, reasons, ambiguity markers)."""
    score, reasons, amb = 0.0, [], []
    conf = item.confidence if item.confidence is not None else 0.5
    if conf < 0.9:
        score += (1 - conf) * 4
        reasons.append(f"confidence {conf:g}")
    if points and exam_points:
        share = points / exam_points
        score += share * 10
        if share >= 0.1:
            reasons.append(f"{share:.0%} of exam points")
    if len(item.topics) > 1:
        score += 1.0
        amb.append("multi-primary")
    if item.note:
        score += 0.5
        amb.append("annotator note")
    if len(item.vehicles) >= 2:
        score += 0.5
        amb.append(">=2 vehicles")
    if item.ai_verdict == "uncertain":
        score += 2.0
        amb.append("AI review uncertain")
    if item.ai_verdict == "revised":
        score += 2.5
        amb.append("AI review revised label")
    if page_needs_review:
        score += 0.5
        reasons.append("page has extraction flags")
    if any(is_conditional(t) for t in item.topics):
        score += 0.5
        reasons.append("conditional topic (LA)")
    if set(item.types) & {"PROOF", "PROOF_CRITIQUE"}:
        score += 0.5
        reasons.append("proof task")
    return round(score, 3), reasons + amb, amb


def build_review_table(settings: Settings) -> list[dict]:
    tax = load_taxonomy()
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    manifest = {e.doc_key: e for e in read_manifest(settings.manifest_path)}
    rows = []
    for x in seg["exams"]:
        path = settings.annotations_dir / tax.taxonomy_id / f"{x['exam_key']}.yaml"
        if not path.exists():
            continue
        ann = load_annotation(path, tax)
        entry = manifest[x["doc_key"]]
        pages = json.loads((settings.interim_dir / "pages" / f"{entry.sha256}.json").read_text(encoding="utf-8"))
        flagged = {p["page_no"] for p in pages if p["flags"].get("needs_review")}
        regular = sum(s["points"] or 0 for t in x["tasks"] for s in t["subtasks"] if not s["is_bonus"])
        for t in x["tasks"]:
            for s in t["subtasks"]:
                ref = subtask_ref(t["number"], s["label"])
                item = ann.items.get(ref)
                if item is None:
                    rows.append({"priority": 99.0, "exam_id": x["exam_key"], "semester": x["semester"], "item": ref,
                                 "points": s["points"], "document": x["doc_key"], "page": s["page_no"],
                                 "status": "missing", "priority_reasons": "unannotated sub-part"})
                    continue
                score, reasons, amb = review_priority(item, s["points"], regular, s["page_no"] in flagged,
                                                      tax.is_conditional)
                rows.append({"priority": score, "exam_id": x["exam_key"], "semester": x["semester"], "item": ref,
                             "points": s["points"], "document": x["doc_key"], "page": s["page_no"],
                             "primary_topics": "; ".join(f"{c}={w:g}" for c, w in item.topics.items()),
                             "vehicle_topics": "; ".join(item.vehicles), "task_types": "; ".join(item.types),
                             "confidence": item.confidence, "status": item.status,
                             "ai_verdict": item.ai_verdict or "", "ai_note": item.ai_note or "",
                             "ambiguity": "; ".join(amb), "priority_reasons": "; ".join(reasons)})
    return sorted(rows, key=lambda r: (-r["priority"], r["exam_id"], r["item"]))


def write_review_table(settings: Settings) -> tuple[Path, Path]:
    import csv

    rows = build_review_table(settings)
    out_dir = settings.annotations_dir / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / "review_table.csv", out_dir / "review_table.md"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_ai = sum(1 for r in rows if r.get("ai_verdict"))
    lines = ["# Annotation review table (priority order)", "",
             "Priority is a review-ordering heuristic, not a probability. `ai_verdict` records an",
             "AI-assisted re-examination against rendered PDF pages and is **not** a human verification.",
             "To verify: edit the exam YAML, set item/global `status: verified` and `reviewer: <your name>`.", "",
             f"Items: {len(rows)}; with AI verdict: {n_ai}; human-verified: "
             f"{sum(1 for r in rows if r.get('status') == 'verified')}", "",
             "| # | prio | exam | item | P. | page | primary | vehicles | types | conf | status | AI | ambiguity / reasons |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['priority']:g} | {r['exam_id']} | {r['item']} | {r['points'] or ''} | "
                     f"{r['page']} | {r.get('primary_topics', '')} | {r.get('vehicle_topics', '')} | "
                     f"{r.get('task_types', '')} | {r.get('confidence', '')} | {r.get('status', '')} | "
                     f"{r.get('ai_verdict', '')} | {r.get('priority_reasons', '')} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------- compact priority report
def write_priority_report(settings: Settings, high_point_share: float = 0.15) -> Path:
    """Compact report: AI-revised and AI-uncertain items, high-point items, other ambiguities.
    Lists page images (data/annotations/review/pages/) instead of exam text."""
    rows = [r for r in build_review_table(settings) if r.get("status") != "missing"]
    pages_dir = settings.annotations_dir / "review" / "pages"
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    totals = {x["exam_key"]: sum(s["points"] or 0 for t in x["tasks"] for s in t["subtasks"] if not s["is_bonus"])
              for x in seg["exams"]}

    def share(r):
        return (r["points"] or 0) / totals[r["exam_id"]] if totals.get(r["exam_id"]) else 0.0

    sections = [
        ("AI review revised the label", [r for r in rows if r.get("ai_verdict") == "revised"]),
        ("AI review uncertain", [r for r in rows if r.get("ai_verdict") == "uncertain"]),
    ]
    listed = {(r["exam_id"], r["item"]) for _, rs in sections for r in rs}
    high = [r for r in rows if share(r) >= high_point_share and (r["exam_id"], r["item"]) not in listed]
    sections.append((f"High-point items (>= {high_point_share:.0%} of regular exam points)", high))
    listed |= {(r["exam_id"], r["item"]) for r in high}
    amb = [r for r in rows if (r["exam_id"], r["item"]) not in listed
           and (r.get("ambiguity") or (r.get("confidence") or 1) <= 0.7)]
    sections.append(("Other ambiguities (multi-primary, notes, >= 2 vehicles, confidence <= 0.7)", amb))
    lines = ["# Annotation review — priority report", "",
             "Verdicts are an AI-assisted re-examination, **not** human verification. Check each item against",
             "the page image, edit the exam YAML, then set `status: verified` and `reviewer: <your name>`.", "",
             f"Total items: {len(rows)}; human-verified: {sum(r.get('status') == 'verified' for r in rows)}. "
             f"Full list: `review_table.md`.", ""]
    for title, rs in sections:
        lines += [f"## {title} ({len(rs)})", "", "| exam | item | P. (% exam) | page image | primary | vehicles | "
                  "types | conf | AI note / reasons |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: (r["exam_id"], r["item"])):
            img = pages_dir / f"{r['exam_id']}_p{r['page']}.png"
            img_s = f"`pages/{img.name}`" if img.exists() else f"p{r['page']} (not rendered)"
            lines.append(f"| {r['exam_id']} | {r['item']} | {r['points'] or ''} ({share(r):.0%}) | {img_s} | "
                         f"{r.get('primary_topics', '')} | {r.get('vehicle_topics', '')} | {r.get('task_types', '')} | "
                         f"{r.get('confidence', '')} | {r.get('ai_note') or r.get('priority_reasons', '')} |")
        lines.append("")
    out = settings.annotations_dir / "review" / "priority_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
