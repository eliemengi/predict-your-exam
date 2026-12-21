"""G1 review package: a private, persistent snapshot of one complete run for the owner's decisions.

The package reports structure and evidence only. It never contains a generated task, a mock exam, a
solution or a frozen blueprint, and it never reproduces exam task text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from exampredict.course import pipeline
from exampredict.course.intake import load_sources
from exampredict.course.registry import CourseContext
from exampredict.course.store import semantic_hash, utcnow


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def _ranges(status: dict[str, str]) -> str:
    """'1-8 content_extracted; 9 confirmed_blank' from a page -> status map."""
    out, run = [], None
    for pg in sorted(status, key=int):
        st = status[pg]
        if run and run[2] == st and int(pg) == run[1] + 1:
            run[1] = int(pg)
        else:
            if run:
                out.append(run)
            run = [int(pg), int(pg), st]
    if run:
        out.append(run)
    return "; ".join(f"{a}-{b} {st}" if a != b else f"{a} {st}" for a, b, st in out)


def build(ctx: CourseContext) -> Path:
    run = pipeline.latest_run(ctx)
    if run is None:
        raise pipeline.RunError("no complete run")
    data = {s: pipeline.step_data(ctx, run, s) for s in pipeline.STEPS}
    src = load_sources(ctx)
    name = {sid: s["rel_path"] for sid, s in src.items()}
    out_dir = ctx.sub("review", "g1", run["run_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    md: list[str] = [f"# G1 review package - run {run['run_id']}", "",
                     f"Course: {ctx.manifest()['display_name']} ({ctx.course_id}); result hash "
                     f"{run['result_hash'][:16]}; generated {utcnow()}.", "",
                     "Proposals only. Nothing here is verified, frozen, generated or a prediction.", ""]
    # 1 inventory
    md += ["## 1. Inventory and classification", ""]
    rows = []
    for sid in sorted(data["classify"], key=lambda k: name.get(k, k)):
        c, e = data["classify"][sid], data["extract"].get(sid, {})
        rows.append([name.get(sid), sid, c["declared_kind"], f"{c['detected_kind']} ({c['confidence']})",
                     c["effective_kind"], c["review_status"], e.get("page_count", "-"),
                     ", ".join(f"{k}:{v}" for k, v in (e.get("layers") or {}).items()),
                     ", ".join(f["flag"] for f in c["flags"]) or "-"])
    md += _table(["file", "id", "declared", "detected", "effective", "status", "pages", "layers", "flags"], rows)
    inv = data["inventory"]
    md += ["", f"Sources: {len(inv['sources'])}; missing: {len(inv['missing'])}; identical-content groups: "
               f"{len(inv['identical_content_groups'])}.", ""]
    # 2 structure
    md += ["## 2. Script structure and course membership (document-stated proposals)", ""]
    for sid, st in data["structure"].items():
        md += [f"**{name.get(sid)}** - {st['page_count']} pages; printed page offset {st['page_labels']['offset']} "
               f"({st['page_labels']['confidence']}); TOC pages {st['toc_pages']}", ""]
        md += _table(["part", "title", "annotation", "PDF pages", "chapters", "membership proposal"],
                     [[p["part"], p["title"], p["annotation"], f"{p['pdf_start']}-{p['pdf_end']}",
                       ", ".join(str(c) for c in p["chapters"] if c), p["membership"]["proposal"]]
                      for p in st["parts"]])
        if st.get("appendix"):
            md += ["", f"Appendix from PDF page {st['appendix']['pdf_start']}: membership "
                       f"{st['appendix']['membership']['proposal']}."]
        md += ["", "Document statements about exams (front matter, applicability unknown):", ""]
        md += [f"- p.{s['pdf_page']}: {s['text']}" for s in st.get("exam_statements") or []] + [""]
    # 3 exercises / solutions / practice
    md += ["## 3. Exercise sheets, solutions and practice material", ""]
    kinds = {sid: data["classify"][sid]["effective_kind"] for sid in data["segment"]}
    rows = []
    for sid, seg in sorted(data["segment"].items(), key=lambda kv: (kinds[kv[0]], kv[1]["container_number"]["value"] or 0)):
        rows.append([name.get(sid), kinds[sid], seg["container_number"]["value"],
                     seg["container_number"]["provenance"], len(seg["tasks"]),
                     sum(len(t["subparts"]) for t in seg["tasks"]),
                     sum(1 for t in seg["tasks"] if t["has_figure"]),
                     seg.get("stated_points_total"), ", ".join(seg["flags"]) or "-"])
    md += _table(["file", "kind", "number", "number from", "tasks", "subparts", "tasks with figure",
                  "stated points", "flags"], rows)
    md += ["", "Solution links (matching is not correctness):", ""]
    md += _table(["solution", "sheet", "confidence", "number", "text", "structure", "task alignment", "task status"],
                 [[name.get(lk["solution"]), name.get(lk["sheet"]), lk["confidence"],
                   lk["signals"].get("number_match"), lk["signals"].get("text_best_match"),
                   lk["signals"].get("structure_equal"),
                   f"{lk['signals'].get('task_alignment', {}).get('aligned')}/{lk['signals'].get('task_alignment', {}).get('of')}",
                   ", ".join(f"{t['task']}:{t['status']}" for t in lk.get("tasks", []))]
                  for lk in data["solutions"]["links"]])
    md += ["", "Sheets without a solution: " + ", ".join(name.get(s, s) for s in
                                                         data["solutions"]["sheets_without_solution"]), ""]
    for sid, seg in data["segment"].items():
        if kinds[sid] in ("practice_exam", "authentic_exam"):
            md += [f"Practice/exam structure - {name.get(sid)} (structure only, no task text):", ""]
            md += _table(["task", "subparts", "stated points", "point parts", "figure"],
                         [[t["number"], "".join(t["subparts"]) or "-",
                           (t["points"] or {}).get("total"), (t["points"] or {}).get("parts"), t["has_figure"]]
                          for t in seg["tasks"]])
            md += [""]
    rel = data["relations"]
    md += [f"Relations: {len(rel['solution_of'])} solution_of, {len(rel['near_duplicate'])} near_duplicate, "
           f"{len(rel['related_text'])} related_text, exam events {rel['n_exam_events']}.", ""]
    # 4 notes
    nd = data["notes"]
    md += ["## 4. Lecture notes (assisted visual extraction)", ""]
    md += _table(["file", "pages", "done", "status counts", "items", "complete", "errors"],
                 [[d["file_name"], d["pages"], d["coverage"]["done"],
                   ", ".join(f"{k}:{v}" for k, v in d["coverage"]["status"].items()), d["coverage"]["items"],
                   d["coverage"]["complete"], len(d["errors"])] for d in nd["documents"].values()])
    md += ["", f"Totals: {nd['totals']}", "", f"Order report: {nd['order']}", ""]
    md += ["Per-page status (page ranges):", ""]
    md += _table(["file", "page status", "photos (primary/copy/uncertain)", "document relations"],
                 [[d["file_name"], _ranges(d.get("page_status") or {}),
                   "/".join(str((d.get("photos") or {}).get(k, 0)) for k in ("primary", "copy", "uncertain")),
                   ", ".join(f"{r['rel']} {name.get(r['other'], r['other'])}" for r in d.get("relations") or []) or "-"]
                  for d in nd["documents"].values()])
    md += ["", "Items for owner review (uncertain reading, high uncertainty, or a recorded written slip; "
               "kept as written, never corrected):", ""]
    md += _table(["file", "item", "pages", "kind", "topic", "reasons"],
                 [[d["file_name"], i["id"], i["pages"], i["kind"], i["topic"], ", ".join(i["reasons"])]
                  for d in nd["documents"].values() for i in d.get("review_items") or []])
    md += [""]
    # 5 taxonomy / capabilities
    tx = data["taxonomy"]
    md += ["## 5. Taxonomy proposal and capability mapping", ""]
    if tx.get("present"):
        md += [f"{tx['ref']} ({tx['status']}): {tx['n_topics']} topics, {tx['n_task_types']} task types; "
               f"errors {len(tx['errors'])}; task-topic errors {len(tx['task_topic_errors'])}; "
               f"annotation export loads: {tx['annotation_export']['loads']}.", "",
               f"Capability gaps (task types without a planned capability): {tx['capability_mapping']['gaps']}", ""]
        md += _table(["task type", "capabilities", "validation feasibility", "status"],
                     [[k, ", ".join(v["capabilities"]), v["validation_feasibility"], v["status"]]
                      for k, v in sorted(tx["capability_mapping"]["mapped"].items())])
    else:
        md += ["No taxonomy proposal yet."]
    # 6 evidence
    ev = data["evidence"]
    md += ["", "## 6. Evidence table (coverage vs. relative emphasis; not probabilities)", ""]
    if ev.get("present", True) and ev.get("rows"):
        md += _table(["topic", "name", "scope proposal", "coverage", "exercise tasks", "practice tasks",
                      "note groups", "emphasis w/o notes", "emphasis with notes"],
                     [[r["code"], r["name"], r["scope_proposal"], ",".join(r["coverage"]), len(r["exercise_tasks"]),
                       len(r["practice_tasks"]), r["note_independent_groups"], r["relative_emphasis_without_notes"],
                       r["relative_emphasis_with_notes"]] for r in ev["rows"]])
        md += ["", f"Ablation: {ev['ablation']}", "", "Transfer assumptions:", ""]
        md += [f"- {a['id']}: {a['assumption']} - {a['status']}" for a in ev["transfer_assumptions"]]
    # 7 regime
    rg = data["regime"]
    md += ["", "## 7. Evidence regime", "", f"Regime **{rg['regime']}** ({rg['status']}), n_eff = {rg['n_eff']}.", ""]
    md += [f"- {b}" for b in rg["basis"]]
    md += ["", f"Allowed terms: {rg['allowed_terms']}; thresholds: {rg['thresholds']}.", ""]
    # 8 flags
    md += ["## 8. Open review flags", ""]
    for sid, c in sorted(data["classify"].items(), key=lambda kv: name.get(kv[0], kv[0])):
        for f in c["flags"]:
            md += [f"- [{f['impact']}] {name.get(sid)}: {f['flag']} - {f['detail']}"]
    summary = {"run_id": run["run_id"], "result_hash": run["result_hash"], "regime": rg,
               "notes_totals": nd["totals"], "taxonomy": {k: tx.get(k) for k in ("ref", "status", "n_topics")},
               "flags": {sid: c["flags"] for sid, c in data["classify"].items() if c["flags"]}}
    ctx.ws.write_atomic(out_dir / "G1_review.md", ("\n".join(md) + "\n").encode("utf-8"))
    ctx.ws.write_json(out_dir / "g1_summary.json", summary)
    ctx.ws.write_json(out_dir / "package_hash.json", {"semantic_sha256": semantic_hash(summary)})
    return out_dir / "G1_review.md"
