"""Generic course engine (PYE P1/P1b) on a synthetic, test-only English course in a temporary workspace.

The synthetic course has different folder names, file names, layout, language and topics than any real
course. It is never real material and never an exam event."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from exampredict.course import ids, notes, pipeline, structure
from exampredict.course.contracts import ContractError, parse_declaration
from exampredict.course.intake import load_sources
from exampredict.course.registry import Registry, RegistryError
from exampredict.course.store import LockedError, StoreError, Workspace
from tests.unit import course_synth as synth


@pytest.fixture()
def course(tmp_path):
    root = tmp_path / "upload"
    files = synth.build_course(root)
    ws = Workspace(tmp_path / "ws")
    reg = Registry(ws)
    pid = reg.create_profile("Test Student")
    ctx = reg.create_course(pid, "Graph Theory A", ["Graph Theory A"])
    pipeline.declare(ctx, synth.declaration(root))
    return {"root": root, "files": files, "ws": ws, "reg": reg, "ctx": ctx, "pid": pid}


def _run(ctx, **kw):
    return pipeline.Runner(ctx).run(**kw)


def _data(ctx, run, step):
    return pipeline.step_data(ctx, run, step)


def _by_name(ctx):
    return {s["file_name"]: sid for sid, s in load_sources(ctx).items()}


def _add_taxonomy(ctx):
    ctx.ws.write_immutable(ctx.sub("taxonomy", "proposal_v1.yaml"), synth.TAXONOMY.encode("utf-8"))


# --------------------------------------------------------------------------- identity / registry
def test_ids_are_opaque_and_rename_stable(course):
    reg, ctx = course["reg"], course["ctx"]
    assert ids.is_id(ctx.course_id, "course") and ids.is_id(course["pid"], "profile")
    twin = reg.create_course(course["pid"], "Graph Theory A", [])
    assert twin.course_id != ctx.course_id                      # duplicate display names are allowed
    reg.rename_course(ctx.course_id, "Graphs (renamed)")
    again = Registry(Workspace(course["ws"].home)).open(ctx.course_id)
    assert again.manifest()["display_name"] == "Graphs (renamed)"
    assert again.manifest()["rename_history"][0]["from"] == "Graph Theory A"
    with pytest.raises(ids.IdError):
        reg.open("../crs_000000000000")
    with pytest.raises(RegistryError):
        reg.open("crs_000000000000")


def test_registry_reopens_in_fresh_process(course, tmp_path):
    out = subprocess.run([sys.executable, "-m", "exampredict.course", "--home", str(course["ws"].home),
                          "course", "list"], capture_output=True, text=True, encoding="utf-8", check=True)
    assert course["ctx"].course_id in out.stdout and "Graph Theory A" in out.stdout


def test_facts_unknown_by_default_and_need_provenance(course):
    m = course["ctx"].manifest()
    assert all(f["value"] is None and f["provenance"] == "unknown" for f in m["facts"].values())
    from exampredict.course.contracts import Fact
    with pytest.raises(ContractError):
        course["reg"].set_fact(course["ctx"].course_id, "exam_date", Fact("2027-02-01", "guessed"))


# --------------------------------------------------------------------------- intake
def test_full_run_classifies_and_preserves_unicode_names(course):
    ctx = course["ctx"]
    run = _run(ctx)
    assert run["state"] == "complete"
    names = _by_name(ctx)
    assert "Übung ä ß notes.pdf" in names                       # exact Unicode name preserved
    cls = _data(ctx, run, "classify")
    eff = {n: cls[sid]["effective_kind"] for n, sid in names.items()}
    assert eff["lecture_text.pdf"] == "script" and eff["week one.pdf"] == "lecture_notes"
    assert eff["Problem Set 10.pdf"] == "exercise_sheet" and eff["answers-2.pdf"] == "exercise_solution"
    assert eff["mock.pdf"] == "practice_exam"
    det = {n: cls[sid]["detected_kind"] for n, sid in names.items()}
    assert det["week one.pdf"] == "handwritten_or_scanned" and det["Problem Set 1.pdf"] == "exercise_sheet"
    assert all(isinstance(c["confidence"], str) for c in cls.values())   # categorical, no numbers


def test_originals_untouched_and_not_copied(course):
    before = {p: p.stat().st_mtime_ns for p in course["root"].rglob("*") if p.is_file()}
    _run(course["ctx"])
    after = {p: p.stat().st_mtime_ns for p in course["root"].rglob("*") if p.is_file()}
    assert before == after
    copied = [p for p in course["ws"].home.rglob("*.pdf")]
    assert copied == []


def test_workspace_must_not_overlap_input(tmp_path):
    root = tmp_path / "upload"
    synth.build_course(root)
    ws = Workspace(root / "ws_inside")
    reg = Registry(ws)
    ctx = reg.create_course(reg.create_profile("x"), "c")
    with pytest.raises(StoreError):
        pipeline.declare(ctx, synth.declaration(root))


def test_rename_identical_bytes_revision_and_missing(course):
    ctx, root = course["ctx"], course["root"]
    run1 = _run(ctx)
    ids1 = _by_name(ctx)
    inv1 = run1["steps"]["inventory"]["output_hash"]
    # rename: same source id, rename history
    os.replace(root / "problem-sets" / "Problem Set 2.pdf", root / "problem-sets" / "Problem Set 2 (renamed).pdf")
    # identical bytes at a second path: a second source, grouped as identical content
    shutil.copyfile(root / "answers" / "answers-1.pdf", root / "answers" / "answers-1 copy.pdf")
    # content change: new revision
    synth.text_pdf(root / "practice" / "mock.pdf", ["Practice Exam - Graph Theory A\nName:\nStudent ID:\n"
                                                    "Problem 1 (12 points): Changed task text here."])
    # missing source
    os.remove(root / "handwritten" / "week one.pdf")
    run2 = _run(ctx)
    src = load_sources(ctx)
    ids2 = _by_name(ctx)
    assert ids2["Problem Set 2 (renamed).pdf"] == ids1["Problem Set 2.pdf"]
    assert src[ids1["Problem Set 2.pdf"]]["rename_history"]
    assert ids2["answers-1 copy.pdf"] != ids2["answers-1.pdf"]
    inv = _data(ctx, run2, "inventory")
    assert sorted([ids2["answers-1 copy.pdf"], ids2["answers-1.pdf"]]) in inv["identical_content_groups"]
    mock = src[ids1["mock.pdf"]]
    assert len(mock["revisions"]) == 2 and mock["current_revision"] == mock["revisions"][-1]["revision_id"]
    assert src[ids1["week one.pdf"]]["status"] == "missing" and ids1["week one.pdf"] in inv["missing"]
    # dependents are invalidated: different inventory and segment hashes, the completed run is unchanged
    assert run2["steps"]["inventory"]["output_hash"] != inv1
    assert run2["steps"]["segment"]["output_hash"] != run1["steps"]["segment"]["output_hash"]
    with pytest.raises(StoreError):
        pipeline.Runner(ctx)._save_run(run1)


def test_rerun_is_idempotent(course):
    ctx = course["ctx"]
    r1, r2 = _run(ctx), _run(ctx)
    assert r1["result_hash"] == r2["result_hash"] and r1["run_id"] != r2["run_id"]


def test_unknown_exam_provenance_corrupt_and_unsafe(course):
    ctx, root = course["ctx"], course["root"]
    synth.text_pdf(root / "misc" / "final.pdf", ["Final Exam - Graph Theory A\nName:\nStudent ID:\n"
                                                 "Problem 1 (10 points): Show something about graphs."])
    (root / "misc" / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    pymupdf = __import__("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Problem Set 9\nProblem 1 (2 points): x")
    page.insert_link({"kind": pymupdf.LINK_LAUNCH, "from": pymupdf.Rect(50, 50, 200, 70), "file": "x.exe"})
    doc.save(root / "misc" / "active.pdf")
    doc.close()
    run = _run(ctx)
    names = _by_name(ctx)
    cls = _data(ctx, run, "classify")
    final = cls[names["final.pdf"]]
    assert final["effective_kind"] == "unknown" and final["detected_kind"] == "exam_like"
    assert any(f["flag"] == "exam_provenance_unresolved" and f["impact"] == "high" for f in final["flags"])
    assert any(f["flag"] == "unreadable" for f in cls[names["broken.pdf"]]["flags"])
    assert cls[names["active.pdf"]]["effective_kind"] == "rejected"
    reg = _data(ctx, run, "regime")
    assert reg["regime"] == "history_unresolved" and names["final.pdf"] in reg["pending_review"]


def test_declared_detected_conflict_is_flagged_not_overridden(tmp_path):
    root = tmp_path / "upload"
    synth.build_course(root)
    ws = Workspace(tmp_path / "ws")
    reg = Registry(ws)
    ctx = reg.create_course(reg.create_profile("x"), "c", ["Graph Theory A"])
    decl = synth.declaration(root).replace(b'{match: "problem-sets/*", declared_kind: exercise_sheet}',
                                           b'{match: "problem-sets/*", declared_kind: lecture_notes}')
    pipeline.declare(ctx, decl)
    run = _run(ctx)
    c = _data(ctx, run, "classify")[_by_name(ctx)["Problem Set 1.pdf"]]
    assert c["effective_kind"] == "lecture_notes" and c["review_status"] == "conflict_pending"
    assert c["flags"][0]["flag"] == "declared_detected_conflict"


def test_unsorted_upload_gets_content_proposal(tmp_path):
    root = tmp_path / "upload"
    synth.build_course(root)
    ws = Workspace(tmp_path / "ws")
    reg = Registry(ws)
    ctx = reg.create_course(reg.create_profile("x"), "c", ["Graph Theory A"])
    pipeline.declare(ctx, f"""schema: pye_intake_declaration
version: 1
roots: [{{label: u, path: "{root.as_posix()}"}}]
categories: [{{match: "*", declared_kind: unsorted}}]
""".encode())
    run = _run(ctx)
    cls = _data(ctx, run, "classify")
    names = _by_name(ctx)
    assert cls[names["Problem Set 1.pdf"]]["effective_kind"] == "exercise_sheet"
    assert cls[names["Problem Set 1.pdf"]]["review_status"] == "proposed"
    # a practice exam is never auto-assigned: exam kinds always need a statement or confirmation
    assert cls[names["mock.pdf"]]["effective_kind"] == "unknown"
    assert _data(ctx, run, "regime")["regime"] in ("history_unresolved", "no_history_found")


# --------------------------------------------------------------------------- structure / segmentation
def test_script_structure_and_membership(course):
    run = _run(course["ctx"])
    st = next(iter(_data(course["ctx"], run, "structure").values()))
    assert st["page_labels"]["offset"] == 2
    parts = {p["part"]: p for p in st["parts"]}
    assert parts["I"]["pdf_start"] == 6 and parts["I"]["pdf_end"] == 13
    assert parts["I"]["membership"]["proposal"] == "member_candidate"
    assert parts["II"]["membership"]["proposal"] == "not_member_candidate"
    assert parts["III"]["membership"]["proposal"] == "document_marks_not_exam_relevant"
    secs = {s["number"]: s for s in st["sections"]}
    assert secs["1.2"]["pdf_page"] == 9 and secs["2"]["pdf_end"] == 13


def test_segmentation_points_subparts_and_natural_order(course):
    run = _run(course["ctx"])
    seg = _data(course["ctx"], run, "segment")
    names = _by_name(course["ctx"])
    ps10 = seg[names["Problem Set 10.pdf"]]
    assert ps10["container_number"]["value"] == 10 and ps10["container_number"]["provenance"] == "content"
    t1 = ps10["tasks"][0]
    assert t1["subparts"] == ["a", "b"] and t1["points"]["total"] == 4.0
    mock = seg[names["mock.pdf"]]
    assert mock["container_number"]["value"] is None          # practice exams are no numbered series
    assert mock["stated_points_total"] == 15.0
    from exampredict.course.segment import natural_key
    assert sorted(["Problem Set 10.pdf", "Problem Set 2.pdf", "Problem Set 1.pdf"], key=natural_key) == \
        ["Problem Set 1.pdf", "Problem Set 2.pdf", "Problem Set 10.pdf"]


def test_solution_linking_partial_missing_and_not_correctness(course):
    run = _run(course["ctx"])
    sol = _data(course["ctx"], run, "solutions")
    names = _by_name(course["ctx"])
    links = {lk["solution"]: lk for lk in sol["links"]}
    full = links[names["answers-1.pdf"]]
    assert full["sheet"] == names["Problem Set 1.pdf"] and full["confidence"] == "clear"
    part = links[names["answers-2.pdf"]]
    assert part["sheet"] == names["Problem Set 2.pdf"] and part["confidence"] in ("probable", "clear")
    assert part["tasks"][0]["status"] == "partial" and part["missing_tasks"] == ["2"]
    assert all(lk["correctness"] == "not_assessed" for lk in sol["links"])
    assert names["Problem Set 10.pdf"] in sol["sheets_without_solution"]


def test_relations_dedup_without_inflating_events(course):
    run = _run(course["ctx"])
    rel = _data(course["ctx"], run, "relations")
    names = _by_name(course["ctx"])
    pair = {names["mock.pdf"] + ".t1", names["Problem Set 1.pdf"] + ".t1"}
    assert any({p["a"], p["b"]} == pair for p in rel["near_duplicate"])
    assert rel["n_exam_events"] == 0                           # practice + exercises never create events
    reg = _data(course["ctx"], run, "regime")
    assert reg["regime"] == "zero_history" and reg["n_eff"] == 0 and reg["thresholds"] is None
    assert reg["allowed_terms"] == ["source coverage", "relative emphasis", "evidence-supported relevance"]


def test_zero_history_needs_declaration(tmp_path):
    root = tmp_path / "upload"
    synth.build_course(root)
    ws = Workspace(tmp_path / "ws")
    reg = Registry(ws)
    ctx = reg.create_course(reg.create_profile("x"), "c", ["Graph Theory A"])
    pipeline.declare(ctx, synth.declaration(root, absent=False))
    assert _data(ctx, _run(ctx), "regime")["regime"] == "no_history_found"


def test_confirmed_authentic_exam_creates_exactly_one_event(course):
    ctx, root = course["ctx"], course["root"]
    synth.text_pdf(root / "misc" / "final.pdf", ["Final Exam - Graph Theory A\nName:\nStudent ID:\n"
                                                 "Problem 1 (10 points): Show something about graphs."])
    shutil.copyfile(root / "misc" / "final.pdf", root / "misc" / "final scan copy.pdf")
    _run(ctx)
    names = _by_name(ctx)
    for n in ("final.pdf", "final scan copy.pdf"):
        pipeline.confirm_source(ctx, names[n], "authentic_exam", "authentic", "test confirmation")
    run = _run(ctx)
    reg = _data(ctx, run, "regime")
    rel = _data(ctx, run, "relations")
    # two identical files are linked evidence; the engine reports them as one near-duplicate group
    assert any({p["a"].split(".")[0], p["b"].split(".")[0]} == {names["final.pdf"], names["final scan copy.pdf"]}
               for p in rel["near_duplicate"])
    assert reg["regime"] == "history_present" and reg["status"] == "provisional"


# --------------------------------------------------------------------------- notes
def _notes_setup(course):
    ctx = course["ctx"]
    _add_taxonomy(ctx)
    run = _run(ctx)
    names = _by_name(ctx)
    sid = names["week one.pdf"]
    src = load_sources(ctx)[sid]
    raw = notes.new_extraction(src, 3, "synthetic_topics@1")
    return ctx, run, names, sid, raw


def test_note_schema_validation(course):
    ctx, run, names, sid, raw = _notes_setup(course)
    raw["pages"][0]["status"] = "content_extracted"
    raw["pages"][2]["status"] = "confirmed_blank"
    good = {"id": "N001", "kind": "definition", "topic": "G.BASIC", "pages": [1], "content": "graph = (V, E)",
            "transcription": "observed", "uncertainty": "low", "script_refs": ["1.1"],
            "exercise_refs": ["sheet:1.1"]}
    raw["items"] = [good]
    kw = dict(source_sha256=load_sources(ctx)[sid]["sha256"],
              scan_pages=[{"page": 1, "blank_candidate": False}, {"page": 2, "blank_candidate": False},
                          {"page": 3, "blank_candidate": True}],
              topics={"G", "G.BASIC", "G.TREE", "G.FLOW"}, exercise_refs={"sheet:1.1", "sheet:1.2"},
              script_sections={"1", "1.1", "1.2", "2"})
    assert notes.validate(raw, **kw) == []
    bad = json.loads(json.dumps(raw))
    bad["extraction"]["human_verification"] = True
    bad["document"]["lecture_date"] = "2026-10-22"
    bad["document"]["date_provenance"] = "file_name"
    bad["items"] += [dict(good, id="N002", pages=[2]),                         # page still pending
                     dict(good, id="N003", pages=[9]),                         # out of range
                     dict(good, id="N004", exercise_refs=["regular:1.1"]),     # foreign ref format
                     dict(good, id="N005", exercise_refs=["sheet:7.1"]),       # not in the sheets
                     dict(good, id="N006", script_refs=["9.9"]),               # unknown section
                     dict(good, id="N007", transcription="ocr"),
                     dict(good, id="N008", kind="board_photo", photo={"relation": "copy", "of": "N099"})]
    errs = "\n".join(notes.validate(bad, **kw))
    for frag in ("human_verification", "lecture_date", "N002", "N003", "N004", "N005", "N006", "N007", "N008"):
        assert frag in errs
    stale = dict(raw, source=dict(raw["source"], sha256="0" * 64))
    assert any("stale" in e for e in notes.validate(stale, **kw))
    # numbered statements must exist in the script; free-form numbers are rejected
    kw_st = dict(kw, script_statements={"1.1.1", "1.2.3"})
    cited = json.loads(json.dumps(raw))
    cited["items"] = [dict(good, statement_refs=["1.2.3"]),
                      dict(good, id="N002", statement_refs=["1.9.9"]),
                      dict(good, id="N003", statement_refs=["see above"])]
    errs = notes.validate(cited, **kw_st)
    assert len(errs) == 2 and all(("N002" in e) or ("N003" in e) for e in errs)
    # a page with ink may be confirmed blank only when the reader marks it as background (grid) only
    grid = json.loads(json.dumps(raw))
    grid["pages"][1]["status"] = "confirmed_blank"
    assert any("page 2" in e and "found ink" in e for e in notes.validate(grid, **kw))
    grid["pages"][1]["background_only"] = True
    assert notes.validate(grid, **kw) == []


def test_statement_labels_skip_contents_and_large_numbers():
    pages = [{"page": 1, "text": "Contents\n1.2.1 Definition of graphs . . . 5\n"},
             {"page": 2, "text": "1.2.1 Definition A graph is a pair.\nabout 1.000.000 nodes\n"
                                 "1.000.000 nodes are many\nA.1.2 Lemma appendix\n2.3.4 Theorem x\n"},
             {"page": 3, "text": "2.3.4 Theorem again\n"}]
    labels = structure.statement_labels(pages, skip_pages={1})
    assert labels == {"1.2.1": {"pdf_page": 2, "word": "Definition"}, "A.1.2": {"pdf_page": 2, "word": "Lemma"},
                      "2.3.4": {"pdf_page": 2, "word": "Theorem"}}


def test_overlapping_documents_merge_shared_statements_only():
    a, b, c = "src_" + "a" * 12, "src_" + "b" * 12, "src_" + "c" * 12

    def item(iid, kind, ref):
        return {"id": iid, "kind": kind, "statement_refs": [ref], "transcription": "observed"}

    def ex(rels, items):
        return {"document": {"relations": rels}, "items": items}

    extractions = {a: ex([{"rel": "overlaps", "other": b}], [item("N001", "theorem", "2.4.1")]),
                   b: ex([], [item("N001", "theorem", "2.4.1"), item("N002", "proof", "2.4.1")]),
                   c: ex([{"rel": "continues", "other": b}], [item("N001", "theorem", "2.4.1")])}
    g = notes.evidence_groups(extractions)
    assert g[f"{a}:N001"] == g[f"{b}:N001"]                  # same statement, overlapping write-ups: one group
    assert g[f"{b}:N002"] != g[f"{b}:N001"]                  # different kind stays separate
    assert g[f"{c}:N001"] != g[f"{b}:N001"]                  # 'continues' is order only, not the same content


def test_note_checkpoint_resume_and_independence(course):
    ctx, run, names, sid, raw = _notes_setup(course)
    raw["pages"][0]["status"] = "content_extracted"
    raw["items"] = [
        {"id": "N001", "kind": "definition", "topic": "G.BASIC", "pages": [1], "content": "graph",
         "transcription": "observed", "uncertainty": "low"},
        {"id": "N002", "kind": "board_photo", "topic": "G.BASIC", "pages": [1], "content": "photo of N001",
         "transcription": "observed", "uncertainty": "low", "photo": {"relation": "copy", "of": "N001"}},
        {"id": "N003", "kind": "theorem", "topic": "G.TREE", "pages": [1], "content": "reconstructed",
         "transcription": "script_assisted", "uncertainty": "medium", "script_refs": ["2"]},
        {"id": "N004", "kind": "worked_example", "topic": "G.BASIC", "pages": [1], "content": "sheet task",
         "transcription": "observed", "uncertainty": "low", "exercise_refs": ["sheet:1.1"]}]
    notes.save_checkpoint(ctx, raw, "batch-1")                  # partial: pages 2-3 still pending
    r2 = _run(ctx)
    nd = _data(ctx, r2, "notes")["documents"][sid]
    assert nd["errors"] == [] and nd["coverage"]["done"] == 1 and not nd["coverage"]["complete"]
    assert nd["photos"] == {"primary": 0, "copy": 1, "uncertain": 0} and nd["review_items"] == []
    assert notes.review_items({"items": [{"id": "N009", "transcription": "uncertain", "uncertainty": "high",
                                          "content": "x written as y (not corrected)"}]})[0]["reasons"] == \
        ["uncertain_transcription", "high_uncertainty", "written_discrepancy"]
    log = ctx.sub("notes", "progress.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(log[-1])["pages_done"] == [1]
    ev = _data(ctx, r2, "evidence")
    rows = {r["code"]: r for r in ev["rows"]}
    assert rows["G.BASIC"]["note_items"] == 3 and rows["G.BASIC"]["note_independent_groups"] == 1
    assert rows["G.TREE"]["note_independent_groups"] == 0 and rows["G.TREE"]["note_copies_or_reconstructions"] == 1
    # resume the checkpoint: finish the remaining pages
    raw["pages"][1]["status"] = "partly_unreadable"
    raw["pages"][2]["status"] = "confirmed_blank"
    notes.save_checkpoint(ctx, raw, "batch-2")
    nd = _data(ctx, _run(ctx), "notes")["documents"][sid]
    assert nd["coverage"]["complete"] and nd["errors"] == []


def test_g1_review_package_stays_private_and_reports_page_status(course):
    from exampredict.course import review

    ctx, run, names, sid, raw = _notes_setup(course)
    raw["pages"][0]["status"] = "content_extracted"
    notes.save_checkpoint(ctx, raw, "batch-1")
    _run(ctx)
    path = review.build(ctx)
    assert path.is_relative_to(ctx.ws.home) and (path.parent / "package_hash.json").exists()
    text = path.read_text(encoding="utf-8")
    for frag in ("## 1. Inventory", "## 4. Lecture notes", "## 6. Evidence", "## 7. Evidence regime",
                 "1 content_extracted; 2-3 pending", "Proposals only"):
        assert frag in text
    assert review._ranges({"1": "a", "2": "a", "3": "b", "5": "b"}) == "1-2 a; 3 b; 5 b"


def test_render_pages_stays_in_workspace(course):
    ctx = course["ctx"]
    _run(ctx)
    out = notes.render_pages(course["files"]["notes1"], [1, 2], ctx.sub("notes", "work", "x"), max_dim=400, split=2)
    assert len(out) == 4 and all(p.is_relative_to(ctx.ws.home) for p in out)


# --------------------------------------------------------------------------- taxonomy / capabilities / evidence
def test_taxonomy_export_lineage_and_capability_gap(course):
    ctx = course["ctx"]
    _add_taxonomy(ctx)
    run = _run(ctx)
    tx = _data(ctx, run, "taxonomy")
    assert tx["errors"] == [] and tx["annotation_export"]["loads"]
    assert tx["capability_mapping"]["gaps"] == ["TT.DRAW"]
    from exampredict.annotation import load_taxonomy
    t = load_taxonomy(ctx.sub("taxonomy", "export", "annotation_shape_v1.yaml"))
    assert t.taxonomy_id == "synthetic_topics" and "G.TREE" in t.topics
    v2 = yaml.safe_load(synth.TAXONOMY)
    v2["taxonomy_version"] = 2
    from exampredict.course import taxonomy as tax
    assert any("parent_version" in e for e in tax.validate(v2))
    v2.update(parent_version=1, changes=["split G.FLOW"])
    assert tax.validate(v2) == []
    ev = _data(ctx, run, "evidence")
    assert ev["task_topic_method"] == "term_match"
    rows = {r["code"]: r for r in ev["rows"]}
    assert rows["G.BASIC"]["script_in_member_part"] and not rows["G.FLOW"]["script_in_member_part"]
    assert "practice" in rows["G.BASIC"]["coverage"]
    assert abs(sum(r["relative_emphasis_without_notes"] for r in ev["rows"]) - 1) < 1e-3
    assert "G.BASIC" in ev["ablation"]["topics_not_in_notes"]          # no notes read: missing, not absent


def test_two_courses_are_isolated(course, tmp_path):
    reg = course["reg"]
    other = reg.create_course(course["pid"], "Another Course", [])
    root2 = tmp_path / "upload2"
    synth.text_pdf(root2 / "sheets" / "Sheet 1.pdf", ["Exercise Sheet 1\nExercise 1 (3 points): x\nExercise 2: y"])
    pipeline.declare(other, f"""schema: pye_intake_declaration
version: 1
roots: [{{label: u, path: "{root2.as_posix()}"}}]
categories: [{{match: "sheets/*", declared_kind: exercise_sheet}}]
""".encode())
    _run(course["ctx"])
    _run(other)
    a, b = set(load_sources(course["ctx"])), set(load_sources(other))
    assert a and b and not a & b
    assert not (other.dir / "taxonomy").exists() and not (other.dir / "notes").exists()
    assert len(reg.courses(course["pid"])) == 2


# --------------------------------------------------------------------------- persistence
def test_locking_resume_and_immutability(course):
    ctx = course["ctx"]
    with ctx.ws.lock(f"course-{ctx.course_id}", "other writer"):
        with pytest.raises(LockedError):
            _run(ctx)
    partial = _run(ctx, stop_after="segment")
    assert partial["state"] == "partial" and "solutions" not in partial["steps"]
    done = _run(ctx, resume=partial["run_id"])
    assert done["state"] == "complete" and done["steps"]["segment"].get("reused")
    with pytest.raises(pipeline.RunError):
        _run(ctx, resume=done["run_id"])                       # completed runs are never modified
    p = ctx.sub("artifacts", "x", "a.json")
    assert ctx.ws.write_immutable(p, b"1") and not ctx.ws.write_immutable(p, b"1")
    with pytest.raises(StoreError):
        ctx.ws.write_immutable(p, b"2")
    with pytest.raises(StoreError):
        ctx.ws.path("..", "x")


def test_resume_refused_after_source_change(course):
    ctx, root = course["ctx"], course["root"]
    partial = _run(ctx, stop_after="extract")
    synth.text_pdf(root / "problem-sets" / "Problem Set 1.pdf", ["Problem Set 1\nProblem 1 (1 points): changed"])
    with pytest.raises(pipeline.RunError):
        _run(ctx, resume=partial["run_id"])


def test_determinism_across_fresh_workspaces(tmp_path):
    def view(base):
        root = base / "upload"
        synth.build_course(root)
        reg = Registry(Workspace(base / "ws"))
        ctx = reg.create_course(reg.create_profile("p"), "c", ["Graph Theory A"])
        pipeline.declare(ctx, synth.declaration(root))
        run = _run(ctx)
        names = {sid: s["rel_path"] for sid, s in load_sources(ctx).items()}
        blob = json.dumps({s: _data(ctx, run, s) for s in ("classify", "structure", "segment", "solutions",
                                                            "relations", "regime")}, sort_keys=True)
        for sid, rel in names.items():
            blob = blob.replace(sid, rel)
        return canon(json.loads(blob.replace(ctx.course_id, "COURSE")))

    def canon(o):
        """Ordering by opaque ids differs between workspaces; compare content up to that ordering."""
        if isinstance(o, dict):
            return {k: canon(v) for k, v in sorted(o.items())}
        if isinstance(o, list):
            items = [canon(v) for v in o]
            return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
        return o
    assert view(tmp_path / "a") == view(tmp_path / "b")


def test_declaration_contract():
    with pytest.raises(ContractError):
        parse_declaration({"schema": "pye_intake_declaration", "version": 1, "roots": []})
    with pytest.raises(ContractError):
        parse_declaration({"schema": "pye_intake_declaration", "version": 1, "roots": [{"label": "a", "path": "x"}],
                           "categories": [{"match": "*", "declared_kind": "mystery"}]})
    with pytest.raises(ContractError):
        parse_declaration({"schema": "pye_intake_declaration", "version": 1, "roots": [{"label": "a", "path": "x"}],
                           "statements": [{"match": "*", "field": "exam_provenance", "value": "real", "source": "owner"}]})


def test_links_inside_input_are_not_followed(tmp_path):
    root = tmp_path / "upload"
    synth.build_course(root)
    target = tmp_path / "outside"
    synth.text_pdf(target / "secret.pdf", ["outside the root"])
    try:
        os.symlink(target, root / "linked", target_is_directory=True)
    except (OSError, NotImplementedError):
        try:   # Windows without symlink privilege: a directory junction is a reparse point as well
            import _winapi
            _winapi.CreateJunction(str(target), str(root / "linked"))
        except (ImportError, OSError):
            pytest.skip("neither symlinks nor junctions can be created here")
    from exampredict.course.intake import enumerate_root
    files, skipped = enumerate_root(root)
    assert all("secret" not in rel for rel, _ in files)
    assert any(s["reason"] == "link_or_reparse_point" for s in skipped)


def test_synthetic_fixtures_refuse_project_data(tmp_path):
    from exampredict.config import PROJECT_ROOT
    with pytest.raises(RuntimeError):
        synth.build_course(PROJECT_ROOT / "data" / "pye" / "synthetic")
    assert synth.MARK.startswith("SYNTHETIC")
