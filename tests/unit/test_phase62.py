# Synthetic example documents and exam records.
"""Phase 6.2: annotation sources, unknown mass, chronological engine pools, unseen exams, lecture-note
evidence, material registry, prospective versions, readiness A/B, target config, workflow.

Synthetic fixtures only (no exam text, no lecture-note content)."""
import datetime as dt
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from exampredict.annotation import load_taxonomy
from exampredict.annotation_sources import (SourceError, completeness_of, create_engine_run, engine_annotation,
                                            load_engine_exams, resolve_engine_run, source_for_mode)
from exampredict.autoannotate.engine import EngineItem, Neighbours, normalise, run_engine
from exampredict.config import CONFIG_DIR, Settings
from exampredict.features.config import (DEFAULT_TARGET_CONFIG, LEGACY_TARGET_SHA256, TARGET_HISTORY_DIR,
                                         load_target, load_target_versioned, target_sha256)
from exampredict.features.dataset import (build_exam_topic, coarse_codes, leakage_checks, load_context,
                                          resolve_cutoff)
from exampredict.features.labels import Exam, Item, topic_labels

from tests.unit.test_features_dataset import CUTOFF, LABELS, _pages, workspace  # noqa: F401  (fixture)

TAX = load_taxonomy()
CODES = coarse_codes(TAX)
BERLIN = dt.timezone(dt.timedelta(hours=1))           # CET in December
UTC = dt.timezone.utc


# --------------------------------------------------------------------------- annotation sources
def test_source_for_mode_never_mixes_sources():
    assert source_for_mode("validated", None) == "verified"
    assert source_for_mode("exploratory", None) == "curated"
    assert source_for_mode("exploratory", "engine") == "engine"
    with pytest.raises(SourceError):
        source_for_mode("validated", "engine")       # engine labels are never research-grade
    with pytest.raises(SourceError):
        source_for_mode("validated", "curated")
    with pytest.raises(SourceError):
        source_for_mode("exploratory", "verified")


def _item(ref, pts, topics):
    return Item(ref, pts, False, 1, topics, (), (), "auto_classified" if topics else "unclassified", None)


def _exam(items, status="engine", problems=()):
    return Exam("MT-2025-01-01", "d", dt.date(2025, 1, 1), "WS2024/25", "midterm", "main", False, 20.0,
                tuple(items), status, None, tuple(problems))


def test_unknown_point_mass_is_missing_not_absent():
    e = _exam([_item("1a", 10, {"MOD.ARITH": 1.0}), _item("1b", 8, {"POLY.DIV": 1.0}), _item("2", 2, {})])
    labs = topic_labels(e, CODES, TAX, "exploratory")
    assert labs["MOD"].present == 1 and labs["MOD"].share == pytest.approx(0.5)   # share of the WHOLE exam
    assert labs["POLY"].share == pytest.approx(0.4)
    assert math.isnan(labs["LOGIC"].present) and math.isnan(labs["LOGIC"].share)  # unknown, never 0
    comp = completeness_of(e.items)
    assert comp["n_unclassified"] == 1 and comp["unknown_point_share"] == pytest.approx(0.1)


def test_fully_classified_exam_keeps_zero_labels():
    e = _exam([_item("1a", 10, {"MOD.ARITH": 1.0}), _item("1b", 10, {"POLY.DIV": 1.0})])
    labs = topic_labels(e, CODES, TAX, "exploratory")
    assert labs["LOGIC"].present == 0 and labs["LOGIC"].share == 0


def test_engine_exam_with_problems_is_not_usable():
    e = _exam([_item("1a", 10, {})], problems=("unknown point share 1.0 > 0.1 (abstain)",))
    assert not e.usable("exploratory") and not e.usable("validated")
    assert not _exam([_item("1a", 10, {"MOD.ARITH": 1.0})]).usable("validated")   # engine is never verified


# --------------------------------------------------------------------------- chronological pools
def _eitem(key, ref, text):
    return EngineItem(key, "midterm", ref, 2.0, 1, normalise(text), "")


DATES = {"MT-2024-01-10": "2024-01-10", "MT-2024-06-10": "2024-06-10", "MT-2025-01-10": "2025-01-10"}
TEXTS = ["Bestimmen Sie alle Elemente der Menge.", "Zeigen Sie die Aussage fuer alle Elemente.",
         "Untersuchen Sie die Abbildung auf Eigenschaften."]


def _items():
    return [_eitem(k, f"1{c}", t) for k in DATES for c, t in zip("abc", TEXTS)]


def test_prior_pool_excludes_same_and_later_exams():
    items = _items()
    labels = {(i.exam_key, i.ref): {"SETS.OPS": 1.0} for i in items}
    nb = Neighbours(items, labels, {"ngram_min": 3, "ngram_max": 5, "k": 5, "min_cosine": 0.0}, "prior", DATES)
    first, last = items[0], items[-1]
    assert not any(nb.in_pool(c, first) for c in items)                       # earliest exam: empty pool
    assert all(DATES[c.exam_key] < DATES[last.exam_key] for c in items if nb.in_pool(c, last))
    none = Neighbours(items, labels, {"ngram_min": 3, "ngram_max": 5, "k": 5, "min_cosine": 0.0}, "none", DATES)
    assert not any(none.in_pool(c, last) for c in items)
    with pytest.raises(ValueError):
        Neighbours(items, labels, {"ngram_min": 3, "ngram_max": 5, "k": 5, "min_cosine": 0.0}, "prior", None)


def test_prior_engine_labels_invariant_to_later_curated_labels(tmp_path):
    settings = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    items = _items()
    base = {(i.exam_key, i.ref): {"SETS.OPS": 1.0} for i in items}
    perturbed = {k: ({"LOGIC.PROP": 1.0} if k[0] == "MT-2025-01-10" else v) for k, v in base.items()}
    a, _ = run_engine(settings, TAX, base, pool_policy="prior", items=items, dates=DATES)
    b, _ = run_engine(settings, TAX, perturbed, pool_policy="prior", items=items, dates=DATES)
    for x, y in zip(a, b):
        if x.exam_key != "MT-2025-01-10":
            assert (x.topics, x.knn_coarse, x.support) == (y.topics, y.knn_coarse, y.support)


# --------------------------------------------------------------------------- unseen exam, engine dataset
UNSEEN = "MT-2026-09-01"


def _add_unseen_exam(settings):
    seg_p = settings.interim_dir / "segments.json"
    seg = json.loads(seg_p.read_text("utf-8"))
    sha = f"{999:064d}"
    text = ("Aufgabe 1 (10+10 = 20 Punkte)\n(a) Berechnen Sie den ggT von 84 und 36.\n"
            "(b) Bestimmen Sie die Zyklenzerlegung der Permutation.")
    (settings.interim_dir / "pages" / f"{sha}.json").write_text(json.dumps(_pages(["cover", text])), "utf-8")
    seg["exams"].append({"exam_key": UNSEEN, "doc_key": "synthetic:unseen.pdf", "kind": "midterm",
                         "attempt": "main", "attempt_label": None, "exam_date": "2026-09-01", "semester": "SS2026",
                         "total_points": 20.0, "author_stated": None, "duration_minutes": 90, "flags": [],
                         "tasks": [{"number": 1, "heading": "Aufgabe 1", "points": 20.0, "page_no": 2,
                                    "subtasks": [{"label": lab, "position": n, "points": 10.0, "page_no": 2,
                                                  "is_bonus": False} for n, lab in ((1, "a"), (2, "b"))]}]})
    seg_p.write_text(json.dumps(seg), "utf-8")
    man = json.loads(settings.manifest_path.read_text("utf-8"))
    man["entries"].append({"doc_key": "synthetic:unseen.pdf", "sha256": sha})
    settings.manifest_path.write_text(json.dumps(man), "utf-8")


def test_unseen_exam_is_processed_without_curated_labels(workspace):  # noqa: F811
    settings, tpath, ann_dir = workspace
    _add_unseen_exam(settings)
    assert not (ann_dir / f"{UNSEEN}.yaml").exists()
    run = create_engine_run(settings, "prior", kinds=("midterm",))
    assert run["created"] and run["pool_policy"] == "prior" and run["human_verification"] is False
    doc = yaml.safe_load((Path(run["path"]) / f"{UNSEEN}.yaml").read_text("utf-8"))
    assert doc["status"] == "auto_classified" and doc["human_verification"] is False
    assert {"1a", "1b"} <= set(doc["items"])
    # idempotent: same inputs -> same run, never rewritten
    again = create_engine_run(settings, "prior", kinds=("midterm",))
    assert again["run_id"] == run["run_id"] and again["created"] is False
    # curated files untouched; the engine never writes into the curated directory
    assert sorted(p.name for p in ann_dir.glob("*.yaml")) == sorted(f"{k}.yaml" for k in LABELS)
    ctx = load_context(settings, target_path=tpath, annotation_source="engine", engine_run_id=run["run_id"])
    assert all(e.annotation_status in ("engine", "missing") for e in ctx.exams)
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", with_curriculum=False)
    assert res.dataset_id == "exploratory_engine_exam_topic"
    assert res.params["annotation_source"] == "engine" and res.params["engine_run"] == run["run_id"]
    assert UNSEEN in set(res.rows.exam_id)
    checks = {c["check"]: c["status"] for c in leakage_checks(ctx, res, lambda c: build_exam_topic(
        c, "exploratory", CUTOFF, "cli", with_curriculum=False))}
    assert checks["engine_reference_pool_chronological"] == "pass"
    assert checks["engine_rules_hindsight"] == "warning"
    assert "annotation_completeness" in res.artifacts


def test_curated_params_unchanged_and_sources_separate(workspace):  # noqa: F811
    settings, tpath, _ = workspace
    res = build_exam_topic(load_context(settings, target_path=tpath), "exploratory", CUTOFF, "cli",
                           with_curriculum=False)
    assert res.dataset_id == "exploratory_exam_topic"
    assert "annotation_source" not in res.params        # old snapshot hashes stay valid


def test_loeo_engine_run_fails_the_chronology_check(workspace):  # noqa: F811
    settings, tpath, _ = workspace
    run = create_engine_run(settings, "loeo", kinds=("midterm",))
    ctx = load_context(settings, target_path=tpath, annotation_source="engine", engine_run_id=run["run_id"])
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", with_curriculum=False)
    checks = {c["check"]: c["status"] for c in leakage_checks(ctx, res, lambda c: build_exam_topic(
        c, "exploratory", CUTOFF, "cli", with_curriculum=False))}
    assert checks["engine_reference_pool_chronological"] == "fail"


def test_modified_engine_run_is_rejected(workspace):  # noqa: F811
    settings, _, _ = workspace
    run = create_engine_run(settings, "prior", kinds=("midterm",))
    f = next(Path(run["path"]).glob("MT-*.yaml"))
    f.write_text(f.read_text("utf-8") + "\n# edited\n", "utf-8")
    with pytest.raises(SourceError):
        resolve_engine_run(settings, run["run_id"])


def test_engine_annotation_claiming_verification_is_rejected(tmp_path):
    p = tmp_path / "MT-2025-01-01.yaml"
    p.write_text(yaml.safe_dump({"kind": "engine_annotation", "human_verification": True,
                                 "taxonomy": f"{TAX.taxonomy_id}@{TAX.version}", "items": {}}), "utf-8")
    with pytest.raises(SourceError):
        engine_annotation(p, TAX)


def test_missing_engine_file_gives_missing_status(tmp_path):
    seg = {"exams": [{"exam_key": "MT-2025-01-01", "doc_key": "d", "exam_date": "2025-01-01", "semester": "WS2024/25",
                      "kind": "midterm", "attempt": "main", "total_points": 10,
                      "tasks": [{"number": 1, "subtasks": [{"label": "", "points": 10, "is_bonus": False,
                                                            "page_no": 1}]}]}]}
    exams = load_engine_exams(seg, {"path": str(tmp_path), "files": {}}, TAX)
    assert exams[0].annotation_status == "missing" and not exams[0].usable("exploratory")


# --------------------------------------------------------------------------- target config, scenarios
def test_target_config_has_exam_date_and_owner_confirmed_scope():
    t = load_target()
    assert str(t["exam_date"]) == "2026-12-22" and t["exam_start_time"] is None
    assert t["information_cutoff"] is None
    assert t["responsible_author"] is None                       # owner-reported name kept separately
    # Phase 7.6 (2026-12-11): scope confirmed by an owner-relayed lecturer statement - never documentary evidence,
    # the statement date stays unknown (null), the confirming record is referenced
    s = t["scope"]
    assert s["confirmed"] is True and s["confirmed_scenario"] == "la_excluded"
    assert s["confirmation"]["source"] == "owner_reported_lecturer_statement"
    assert s["confirmation"]["documentary_evidence"] is False and s["confirmation"]["stated_on"] is None
    assert re.fullmatch(r"I-[0-9a-f]{12}", s["confirmation"]["record"])
    assert s["excluded_topics"] == ["LA"] and s["conditional_topics"] == [] and "LA" not in s["covered_topics"]
    assert s["lecture_units"]["included"] == list(range(1, 19)) and s["lecture_units"]["excluded"] == [19]
    assert s["lecture_units"]["excluded_material_preserved_for"] == "final_examination"
    sc = t["scope_scenarios"]                                    # kept so that earlier snapshots reproduce
    assert sc["la_covered_only"] == {"LA": "covered"} and sc["la_excluded"] == {"LA": "excluded"}
    assert set(t["scenario_restrictions"]["la_covered_only"]["LA"]["allowed_fine_topics"]) <= set(TAX.topics)


def test_every_target_config_version_is_archived():
    live = target_sha256(DEFAULT_TARGET_CONFIG.read_bytes())
    archived = {target_sha256(p.read_bytes()) for p in TARGET_HISTORY_DIR.glob("*.yaml")}
    assert live in archived, "copy the target config to config/targets/history/<stem>@<sha8>.yaml"
    assert LEGACY_TARGET_SHA256 in archived
    old, sha = load_target_versioned(sha256=LEGACY_TARGET_SHA256)
    assert sha == LEGACY_TARGET_SHA256 and old["exam_date"] is None
    with pytest.raises(ValueError):
        load_target_versioned(sha256="0" * 64)


def test_cutoff_never_passes_the_exam_day():
    t = {"exam_date": "2026-12-22", "information_cutoff": None}
    assert resolve_cutoff(t, None, dt.date(2026, 12, 10)) == (dt.date(2026, 12, 11), "build_date_end_of_day")
    assert resolve_cutoff(t, None, dt.date(2026, 12, 21)) == (dt.date(2026, 12, 22), "build_date_end_of_day")
    assert resolve_cutoff(t, None, dt.date(2026, 12, 22)) == (dt.date(2026, 12, 22), "exam_day_boundary")
    assert resolve_cutoff({"exam_date": None}, None, dt.date(2026, 12, 22))[1] == "build_date_end_of_day"


def test_both_la_scenarios(workspace):  # noqa: F811
    settings, tpath, _ = workspace
    t = yaml.safe_load(tpath.read_text("utf-8"))
    t["scope_scenarios"] = yaml.safe_load((CONFIG_DIR / "targets" / "hka_math1_ws2627_midterm.yaml")
                                          .read_text("utf-8"))["scope_scenarios"]
    tpath.write_text(yaml.safe_dump(t, allow_unicode=True), "utf-8")
    ctx = load_context(settings, target_path=tpath)
    cov = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", "la_covered_only", with_curriculum=False).rows
    assert cov[(cov.row_role == "target") & (cov.unit_id == "LA")].scope_status.item() == "covered"
    exc = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", "la_excluded", with_curriculum=False).rows
    assert exc[(exc.row_role == "target") & (exc.unit_id == "LA")].empty
    from exampredict.baselines.heuristic import SCENARIO_FACTORS
    assert SCENARIO_FACTORS["la_covered_only"] == 1.0 and SCENARIO_FACTORS["la_excluded"] == 0.0


# --------------------------------------------------------------------------- lecture notes
def _extraction(n_pages=6, blanks=(3,), human=False, extra_evidence=()):
    ev = [{"id": "E001", "kind": "worked_example", "topic": "MOD.ARITH", "pages": [1], "op": "inverse"},
          {"id": "E002", "kind": "slide_photo", "topic": "MOD.ARITH", "pages": [2], "slide_title": "Restklassen"},
          {"id": "E003", "kind": "recap", "topic": "MOD.ARITH", "pages": [4], "dup": {"rel": "recap_of", "ref": "E001"}},
          {"id": "E004", "kind": "exercise_solution", "topic": "POLY.DIV", "pages": [5],
           "dup": {"rel": "repeats_exercise", "ref": "regular:5.2"}},
          {"id": "E005", "kind": "proof", "topic": "LA.SPACE", "pages": [6]},
          *extra_evidence]
    return {"kind": "lecture_note_extraction", "schema_version": 1, "extraction_version": 1,
            "extraction": {"method": "ai_assisted_visual_review", "human_verification": human,
                           "taxonomy": f"{TAX.taxonomy_id}@{TAX.version}"},
            "document": {"sha256": "a" * 64, "page_count": n_pages},
            "blocks": [{"id": "B01", "pages": [1, 3], "official_units": [10], "blank_pages": list(blanks),
                        "topics": ["MOD"]},
                       {"id": "B02", "pages": [4, 6], "official_units": [17, 19], "topics": ["POLY", "LA"],
                        "lecture_date": "2026-11-30", "date_provenance": "owner_confirmed"}],
            "evidence": ev}


def test_extraction_validation_rules():
    from exampredict.lecture_notes import validate_extraction

    assert validate_extraction(_extraction(), TAX, {"page_count": 6, "blank_pages": [3]}, "a" * 64) == []
    errs = validate_extraction(_extraction(human=True), TAX)
    assert any("human_verification" in e for e in errs)           # an extraction is never a verification
    errs = validate_extraction(_extraction(), TAX, {"page_count": 6, "blank_pages": [2, 3]}, "b" * 64)
    assert any("blank pages differ" in e for e in errs) and any("sha256" in e for e in errs)
    bad = _extraction(extra_evidence=[{"id": "E006", "kind": "proof", "topic": "LA.SPACE", "pages": [3]},
                                      {"id": "E007", "kind": "guess", "topic": "NOPE", "pages": [1]}])
    errs = validate_extraction(bad, TAX)
    assert any("blank page" in e for e in errs) and any("unknown kind" in e for e in errs)
    assert any("unknown topic" in e for e in errs)
    raw = _extraction()
    raw["blocks"][1]["pages"] = [5, 6]
    assert any("not covered" in e for e in validate_extraction(raw, TAX))
    raw = _extraction()
    raw["blocks"][1]["date_provenance"] = "guessed"
    assert any("date_provenance" in e for e in validate_extraction(raw, TAX))


def test_duplicates_are_grouped_and_copies_not_counted():
    from exampredict.lecture_notes import duplicate_relations, evidence_groups, is_independent, topic_evidence

    raw = _extraction()
    matches = {"E002": [12]}
    groups = evidence_groups(raw, matches)
    assert groups["E003"] == groups["E001"]                       # recap joins the original
    assert not is_independent(raw["evidence"][1], matches)        # slide photo
    assert not is_independent(raw["evidence"][3], matches)        # exercise solution
    assert {r["rel"] for r in duplicate_relations(raw, matches)} == {"recap_of", "repeats_exercise",
                                                                     "photo_of_official_slide"}
    t = topic_evidence(raw, TAX, matches, {10: ["MOD"], 19: ["LA"]}, {"regular": {"POLY"}})
    assert t["MOD"]["note_worked_examples_n"] == 1 and t["MOD"]["note_copies_n"] == 2
    assert t["MOD"]["note_independent_items_n"] == 1
    assert t["POLY"]["note_independent_items_n"] == 0 and t["POLY"]["note_agrees_regular_exercises"] == 1
    assert t["LA"]["note_proofs_n"] == 1 and t["LA"]["note_latest_unit"] == 19
    assert t["LOGIC"]["note_observed"] == 0 and t["LOGIC"]["note_agrees_slides"] is None


def _pdf(path, ink_pages):
    import pymupdf

    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page()
        if i in ink_pages:
            page.draw_rect(pymupdf.Rect(50, 50, 400, 300), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save(path)
    doc.close()


def test_autonomous_scan_detects_blank_pages_only(tmp_path):
    from exampredict.lecture_notes import scan_pdf

    p = tmp_path / "notes.pdf"
    _pdf(p, {0, 1, 3})
    r = scan_pdf(p)
    assert r["page_count"] == 4 and r["blank_pages"] == [3]
    assert r["proposed_blocks"] == [[1, 3], [4, 4]]
    assert "no handwriting" in r["capability"]                    # structure only, never content


# --------------------------------------------------------------------------- materials
def _settings(tmp_path):
    return Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)


def test_material_registration_is_safe_and_idempotent(tmp_path):
    from exampredict.materials import MaterialError, available_at, check_source_file, list_materials, \
        register_document

    s = _settings(tmp_path)
    src = tmp_path / "in" / "notes.pdf"
    src.parent.mkdir()
    _pdf(src, {0})
    before = src.read_bytes()
    e = register_document(s, src, "lecture_notes", "owner export", "WS2026/27", {"B19": "2026-11-30"},
                          "owner_confirmed")
    assert e["created"] and src.read_bytes() == before                   # original only read
    assert Path(e["stored_path"]).read_bytes() == before and e["human_verification"] is False
    again = register_document(s, src, "lecture_notes", "other text", "WS2026/27")
    assert not again["created"] and again["registered_at"] == e["registered_at"]   # first observation kept
    assert len(list_materials(s)) == 1
    reg = dt.datetime.fromisoformat(e["registered_at"])
    assert available_at(e, reg) and not available_at(e, reg - dt.timedelta(seconds=1))
    with pytest.raises(MaterialError):
        available_at(e, reg.replace(tzinfo=None))
    bad = tmp_path / "in" / "fake.pdf"
    bad.write_bytes(b"not a pdf")
    for path in (bad, tmp_path / "in" / "x.txt", tmp_path / "in"):
        if path.suffix == ".txt":
            path.write_bytes(b"%PDF-1.4")
        with pytest.raises(MaterialError):
            check_source_file(path)
    with pytest.raises(MaterialError):
        register_document(s, src, "lecture_notes", "x", "WS2026/27", {"B01": "2026-10-01"})   # no provenance


def test_scope_statement_never_changes_the_target(tmp_path):
    from exampredict.materials import MaterialError, record_scope_statement, scope_statements

    s = _settings(tmp_path)
    before = DEFAULT_TARGET_CONFIG.read_bytes()
    e = record_scope_statement(s, "owner_reported_lecturer_statement", "2026-12-10", "synthetic summary",
                               {"LA": "included"})
    assert e["documentary_evidence"] is False and e["human_verification"] is False
    assert DEFAULT_TARGET_CONFIG.read_bytes() == before
    assert len(scope_statements(s)) == 1
    with pytest.raises(MaterialError):
        record_scope_statement(s, "owner_reported_lecturer_statement", "2026-12-10", "synthetic summary",
                               {"LA": "included"})                    # append-only, no duplicates
    with pytest.raises(MaterialError):
        record_scope_statement(s, "official_document", "2026-12-10", "x")   # needs a registered document
    with pytest.raises(MaterialError):
        record_scope_statement(s, "rumour", "2026-12-10", "x")


# --------------------------------------------------------------------------- prospective versions
TARGET = {"target_id": "hka_math1_ws2627_midterm", "exam_date": "2026-12-22", "exam_start_time": None}


def test_exam_boundary_is_conservative_and_timezone_aware():
    from exampredict.prospective import VersionError, exam_boundary, timing_problems

    b, how = exam_boundary(TARGET)
    assert b == dt.datetime(2026, 12, 21, 23, 0, tzinfo=UTC) and "conservative" in how
    b2, _ = exam_boundary(TARGET | {"exam_start_time": "08:30"})
    assert b2 == dt.datetime(2026, 12, 22, 7, 30, tzinfo=UTC)
    ok_cut = dt.datetime(2026, 12, 21, 20, 0, tzinfo=BERLIN)
    assert timing_problems(TARGET, ok_cut + dt.timedelta(hours=1), ok_cut) == []
    exam_morning = dt.datetime(2026, 12, 22, 6, 0, tzinfo=BERLIN)
    assert timing_problems(TARGET, exam_morning, ok_cut)              # created on the exam day
    assert timing_problems(TARGET, ok_cut, ok_cut + dt.timedelta(minutes=1))   # cutoff after creation
    with pytest.raises(VersionError):
        timing_problems(TARGET, dt.datetime(2026, 12, 10, 12, 0), ok_cut)       # naive timestamp
    with pytest.raises(VersionError):
        exam_boundary(TARGET | {"exam_date": None})


def _record(pid, payload, created, cutoff, wf="A", status="provisional"):
    import hashlib

    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return {"prediction_id": pid, "target_id": TARGET["target_id"], "workflow": wf, "status": status,
            "created_at": created.isoformat(), "information_cutoff": cutoff.isoformat(), "exam_date": "2026-12-22",
            "exam_start_time": None, "exam_boundary": "x", "scope_scenario": "la_covered_only",
            "annotation_source": "engine", "dataset": {}, "source_documents": {}, "materials": [],
            "lecture_note_extraction": None, "taxonomy_version": "math1_hka@1", "annotation_rules": "r",
            "model": {}, "code": {"commit": "abc", "dirty": False},
            "payload_sha256": hashlib.sha256(blob).hexdigest()}


def test_versions_are_append_only_and_verified(tmp_path):
    from exampredict.prospective import VersionError, freeze, list_versions, next_prediction_id, verify_versions

    cut = dt.datetime(2026, 12, 11, 18, 0, tzinfo=UTC)
    created = cut + dt.timedelta(minutes=5)
    pid = next_prediction_id(TARGET["target_id"], cut, tmp_path)
    assert pid.endswith("__v01__20261211T1800Z")
    payload = {"synthetic": True}
    out = freeze(_record(pid, payload, created, cut), payload, TARGET, tmp_path)
    assert (out / "payload.json").exists() and len(list_versions(TARGET["target_id"], tmp_path)) == 1
    with pytest.raises(FileExistsError):
        freeze(_record(pid, payload, created, cut), payload, TARGET, tmp_path)   # never overwritten
    assert next_prediction_id(TARGET["target_id"], cut, tmp_path).split("__")[1] == "v02"
    with pytest.raises(VersionError):
        freeze(_record("hka_math1_ws2627_midterm__v02__20261211T1800Z", {"other": 1}, created, cut) |
               {"payload_sha256": "0" * 64}, {"other": 1}, TARGET, tmp_path)
    (out / "payload.json").write_text('{"synthetic": false}', "utf-8")
    assert verify_versions(TARGET["target_id"], tmp_path)                 # tampering detected


def test_workflow_a_records_are_never_research_grade():
    from exampredict.prospective import validate_record

    cut = dt.datetime(2026, 12, 11, 18, 0, tzinfo=UTC)
    rec = _record("hka_math1_ws2627_midterm__v01__20261211T1800Z", {}, cut, cut, wf="A", status="validated")
    assert any("never research-grade" in p for p in validate_record(rec, TARGET))
    rec = _record("hka_math1_ws2627_midterm__v01__20261211T1800Z", {}, cut, cut) | {"research_grade": True}
    assert any("never be research-grade" in p for p in validate_record(rec, TARGET))
    late = dt.datetime(2026, 12, 22, 0, 30, tzinfo=BERLIN)
    rec = _record("hka_math1_ws2627_midterm__v01__20261211T1800Z", {}, late, cut)
    assert any("exam boundary" in p for p in validate_record(rec, TARGET))
    rec = _record("hka_math1_ws2627_midterm__v01__20261211T1800Z", {}, cut, cut) | \
        {"materials": [{"material_id": "M-1", "registered_at": "2026-12-12T10:00:00+00:00"}]}
    assert any("after the cutoff" in p for p in validate_record(rec, TARGET))


# --------------------------------------------------------------------------- readiness A vs B
def test_scope_and_timing_conditions():
    from exampredict.readiness import scope_condition, timing_condition

    t = {"scope": {"confirmed": False}, "scope_scenarios": {"la_covered_only": {}, "la_excluded": {}}}
    assert not scope_condition(t, None)["ok"]
    assert not scope_condition(t, "la_everything")["ok"]
    ok = scope_condition(t, "la_covered_only")
    assert ok["ok"] and "UNCONFIRMED" in ok["detail"]
    now = dt.datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
    assert timing_condition(TARGET, now, None)["ok"]
    assert not timing_condition(TARGET, dt.datetime(2026, 12, 22, 9, 0, tzinfo=UTC), None)["ok"]
    assert not timing_condition(TARGET | {"exam_date": None}, now, None)["ok"]


def test_product_readiness_blocks_without_inputs_and_never_requires_humans(tmp_path):
    from exampredict.readiness import PredictionBlocked, assert_prediction_ready, product_readiness, readiness

    s = _settings(tmp_path)
    r = product_readiness(s, scenario="la_covered_only", check_db=False, runs_dir=tmp_path / "runs")
    assert r["workflow"] == "A" and r["status"] == "provisional" and not r["ready"]
    names = {c["condition"] for c in r["conditions"]}
    assert {"inputs_ingested", "engine_run_chronological", "engine_snapshot", "statistical_defaults_evaluated",
            "exam_timing", "scope_assumption", "code_clean"} == names
    assert not ({"annotations_human_verified", "expert_assessment_frozen"} & names)   # info only for A
    assert {c["condition"] for c in r["info"]} >= {"expert_assessment", "human_verification"}
    assert "Phase 7" in r["note"]
    with pytest.raises(PredictionBlocked):
        assert_prediction_ready(s, check_db=False, workflow="A", scenario="la_covered_only",
                                runs_dir=tmp_path / "runs")
    with pytest.raises(ValueError):
        readiness(s, "C")


def test_research_readiness_keeps_its_requirements(tmp_path):
    from exampredict.readiness import prediction_readiness, target_conditions

    r = prediction_readiness(_settings(tmp_path), check_db=False)
    names = {c["condition"] for c in r["conditions"]}
    assert {"annotations_human_verified", "validated_snapshot", "binding_final_backtest",
            "expert_assessment_frozen", "target_dates", "scope_confirmed", "code_clean"} == names
    assert r["workflow"] == "B" and not r["ready"]
    conds = target_conditions({"exam_date": "2026-12-22", "scope": {"confirmed": True}}, dt.date(2026, 12, 12),
                              dt.date(2026, 12, 11))
    assert all(c["ok"] for c in conds)                     # a rolling version's own cutoff is accepted


# --------------------------------------------------------------------------- workflow
def test_workflow_fingerprint_state_and_failure(tmp_path, monkeypatch):
    from exampredict import workflow

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.pdf").write_bytes(b"%PDF-1")
    s = Settings(src, tmp_path / "data", "h", 1, "x", "x", None)
    fp = workflow.input_fingerprint(s)
    (src / "b.pdf").write_bytes(b"%PDF-2")
    assert workflow.input_fingerprint(s)["sha256"] != fp["sha256"]
    (s.interim_dir).mkdir(parents=True)
    (s.interim_dir / "segments.json").write_text("{}", "utf-8")       # as if ingested
    r = workflow.run(s, only=["model_selection"], register_db=False)
    assert r["status"] == "complete" and set(r["steps"]) == {"inventory", "model_selection"}
    assert r["steps"]["inventory"]["result"]["changed"] is True       # no manifest yet -> changed
    assert r["steps"]["model_selection"]["result"]["default_probability"] == "B3"

    def boom(settings, ctx):
        raise RuntimeError("synthetic failure")

    monkeypatch.setitem(workflow.FUNCS, "model_selection", boom)
    r = workflow.run(s, only=["model_selection"], register_db=False)
    assert r["status"] == "failed at model_selection"
    st = workflow.load_state(s)
    assert st["steps"]["model_selection"]["status"] == "failed" and len(st["history"]) == 2
    assert st["steps"]["inventory"]["result"]["changed"] is False          # unchanged inputs detected
    with pytest.raises(workflow.WorkflowError):
        workflow.run(s, only=["nonsense"])


def test_workflow_state_survives_a_transient_sharing_violation(tmp_path, monkeypatch):
    """Windows: a scanner may briefly hold state.json open, so os.replace raises PermissionError (seen in a full
    run). The state write retries with bounded backoff, and a persistent error still surfaces."""
    from exampredict import workflow

    s = Settings(tmp_path / "src", tmp_path / "data", "h", 1, "x", "x", None)
    monkeypatch.setattr(workflow, "REPLACE_BACKOFF", (0, 0, 0))
    real, calls = Path.replace, {"n": 0}

    def flaky(self, target, fail=2):
        calls["n"] += 1
        if calls["n"] <= fail:
            raise PermissionError(13, "sharing violation")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    workflow._save_state(s, {"steps": {"x": 1}, "history": []})
    assert calls["n"] == 3 and workflow.load_state(s)["steps"] == {"x": 1}
    assert not workflow.state_path(s).with_suffix(".tmp").exists()

    calls["n"] = 0
    monkeypatch.setattr(Path, "replace", lambda self, target: flaky(self, target, fail=99))
    with pytest.raises(PermissionError):
        workflow._save_state(s, {"steps": {"x": 2}, "history": []})
    assert calls["n"] == 4                                   # 3 retries + the final attempt, then raise
    assert workflow.load_state(s)["steps"] == {"x": 1}       # the previous state stays intact


def test_first_workflow_run_trusts_an_identical_manifest(tmp_path):
    from exampredict import workflow
    from exampredict.ingest.inventory import sha256_file

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.pdf").write_bytes(b"%PDF-1")
    s = Settings(src, tmp_path / "data", "h", 1, "x", "x", None)
    s.interim_dir.mkdir(parents=True)
    (s.interim_dir / "segments.json").write_text("{}", "utf-8")
    s.manifest_path.write_text(json.dumps({"entries": [{"source_path": "a.pdf", "source_container": None,
                                                        "sha256": sha256_file(src / "a.pdf")}]}), "utf-8")
    assert workflow.input_fingerprint(s)["matches_manifest"]
    r = workflow.run(s, only=["model_selection"], register_db=False)
    assert r["steps"]["inventory"]["result"]["changed"] is False
    (src / "a.pdf").write_bytes(b"%PDF-1 changed")
    assert not workflow.input_fingerprint(s)["matches_manifest"]
