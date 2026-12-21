# Synthetic example documents and exam records.
"""Phase 7 prediction pipeline on SYNTHETIC data (no corpus, no target output)."""
from __future__ import annotations

import datetime as dt
import json
import math

import pytest
import yaml

from exampredict.annotation import load_taxonomy
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.config import CONFIG_DIR

TAX = load_taxonomy()
UTC = dt.timezone.utc
TARGET = {"target_id": "hka_math1_ws2627_midterm", "exam_date": "2026-12-22", "exam_start_time": None,
          "semester": "WS2026/27", "attempt": "main",
          "scenario_restrictions": {"la_covered_only": {"LA": {"allowed_fine_topics": ["LA.VEC", "LA.SPACE"]}}}}
UNITS = ["ALG", "LA", "MOD", "POLY"]


def _fusion():
    from exampredict.predict import load_fusion

    return load_fusion()[0]


def _table() -> LabelTable:
    def ex(key, date, sem, pres, share):
        return ExamLabels(key, dt.date.fromisoformat(date), sem, "main", dict(zip(UNITS, pres)), dict(zip(UNITS, share)))

    exams = [ex("MT-1", "2024-01-10", "WS2023/24", [1, 0, 1, 1], [0.4, 0.0, 0.4, 0.2]),
             ex("MT-2", "2024-06-10", "SS2024", [1, 1, 1, 0], [0.3, 0.3, 0.4, 0.0]),
             ex("MT-3", "2025-01-10", "WS2024/25", [1, 0, 1, 1], [0.5, 0.0, 0.25, 0.25])]
    cur = {"ALG": [2, 1, 3, 2, 1], "LA": [0, 0, 1, 1, 0], "MOD": [5, 3, 4, 3, 2], "POLY": [1, 0, 1, 1, 1]}
    target = {u: {"cur_available": 1.0, "scope_status": "conditional" if u == "LA" else "covered",
                  **dict(zip(["cur_regular_n", "cur_supplementary_n", "cur_weeks_n", "cur_lecture_units_n",
                              "cur_struct_recurrence_n"], v)), "cur_exam_statements_n": 0.0}
              for u, v in cur.items()}
    return LabelTable("topic", UNITS, exams, target, {})


def _evidence():
    from exampredict.lecture_notes import topic_evidence
    from tests.unit.test_phase62 import _extraction

    raw = _extraction(extra_evidence=[{"id": "E006", "kind": "remark", "topic": "SETS.OPS", "pages": [1],
                                       "exam_hint": True, "uncertainty": "medium"}])
    matches = {"E002": [12]}
    topics = topic_evidence(raw, TAX, matches, {10: ["MOD"], 19: ["LA"]}, {"regular": {"POLY"}})
    ev = {"topics": topics, "slide_matches": matches, "content_sha256": "e" * 64, "evidence_version": 1,
          "extraction_version": 1, "extraction_method": "ai_assisted_visual_review", "source_sha256": "a" * 64,
          "summary": {}, "caveats": ["synthetic"], "available_at_cutoff": True}
    return raw, ev


# --------------------------------------------------------------------------- configuration
def test_fusion_config_is_fixed_and_consistent_with_h1():
    from exampredict.predict import load_fusion

    cfg, sha = load_fusion()
    assert len(sha) == 64 and cfg["status"] == "engineering_assumption"
    h1 = yaml.safe_load((CONFIG_DIR / "baselines" / "baselines_v1.yaml").read_text("utf-8"))["heuristic"]
    assert cfg["relevance"]["curriculum_components"] == h1["coverage_components"]      # B = H1 v1 unchanged
    assert cfg["relevance"]["weight_history"] == h1["weight_history"]
    notes = cfg["relevance"]["note_components"]
    assert notes["note_exam_hints_n"] == 0 and math.isclose(sum(notes.values()), 1.0)


def test_invalid_fusion_configs_are_rejected():
    from exampredict.predict import validate_fusion

    base = _fusion()
    assert validate_fusion(base) == []
    bad = json.loads(json.dumps(base))
    bad["relevance"]["note_components"]["note_exam_hints_n"] = 0.5
    assert any("exam_hints" in e for e in validate_fusion(bad))
    bad = json.loads(json.dumps(base))
    bad["relevance"]["weight_context"] = 0.7
    assert any("weight_history" in e for e in validate_fusion(bad))
    bad = json.loads(json.dumps(base))
    bad["variants"]["A"]["curriculum"] = True
    assert any("variants" in e for e in validate_fusion(bad))
    bad = json.loads(json.dumps(base))
    bad["operational"]["occurrence"] = "ML1-core"
    assert any("operational" in e for e in validate_fusion(bad))


# --------------------------------------------------------------------------- pure fusion
def test_context_index_is_scaled_and_missing_counts_as_zero():
    from exampredict.predict import context_index

    rows = {"A": {"x": 4, "y": None}, "B": {"x": 2, "y": 1}, "C": {"x": 0, "y": float("nan")}}
    ci = context_index(rows, {"x": 1.0, "y": 1.0, "z": 0.0})
    assert ci["A"]["index"] == pytest.approx(0.5) and ci["B"]["index"] == pytest.approx(0.75)
    assert ci["C"]["index"] == 0.0 and all(0 <= v["index"] <= 1 for v in ci.values())


def _scores(variant, cur=None, notes=None, **kw):
    from exampredict.predict import variant_scores

    p = {"ALG": 0.8, "LA": 0.4, "MOD": 0.8, "POLY": 0.6}
    s = {"ALG": 0.4, "LA": 0.1, "MOD": 0.35, "POLY": 0.15}
    t = _table()
    cur = cur or {u: dict(t.target[u]) for u in UNITS}
    notes = notes or {"ALG": {"note_independent_items_n": 1}, "LA": {"note_independent_items_n": 5,
                                                                     "note_proofs_n": 2},
                      "MOD": {"note_independent_items_n": 3, "note_worked_examples_n": 2}, "POLY": {}}
    return variant_scores(variant, p, s, cur, notes, _fusion(), **kw)


def test_controlled_variants_differ_only_in_their_evidence():
    a, b, c = _scores("A"), _scores("B"), _scores("C")
    assert a["relevance"] == {"ALG": 0.8, "LA": 0.4, "MOD": 0.8, "POLY": 0.6} and a["context"] is None
    assert a["allocation"]["LA"] == 0.1                                    # A = B5 shares
    other_cur = {u: {k: 0 for k in _table().target[u]} | {"cur_available": 1.0} for u in UNITS}
    assert _scores("A", cur=other_cur)["relevance"] == a["relevance"]      # A ignores the curriculum
    assert _scores("B", notes={u: {"note_independent_items_n": 9} for u in UNITS})["relevance"] == b["relevance"]
    assert c["relevance"] != b["relevance"]                                # notes do matter in C
    c0 = _scores("C", note_scale=0.0)                                      # C without note weight == B
    assert c0["relevance"] == pytest.approx(b["relevance"]) and c0["allocation"] == pytest.approx(b["allocation"])


def test_exam_hints_never_change_a_number():
    base = _scores("C")
    hinted = _scores("C", notes={"ALG": {"note_independent_items_n": 1, "note_exam_hints_n": 7},
                                 "LA": {"note_independent_items_n": 5, "note_proofs_n": 2},
                                 "MOD": {"note_independent_items_n": 3, "note_worked_examples_n": 2}, "POLY": {}})
    assert hinted["relevance"] == base["relevance"] and hinted["allocation"] == base["allocation"]


def test_allocation_is_normalised_and_never_invents_points():
    from exampredict.predict import PredictError, normalise_alloc, variant_scores

    p = {"ALG": 0.8, "COMB": 0.2}
    s = {"ALG": 1.0, "COMB": 0.0}
    cur = {"ALG": {"cur_regular_n": 1}, "COMB": {"cur_regular_n": 9}}
    out = variant_scores("B", p, s, cur, {}, _fusion())
    assert out["allocation"] == {"ALG": 1.0, "COMB": 0.0}                 # zero historical share stays zero
    assert out["relevance"]["COMB"] > 0.2                                  # but its relevance may rise
    assert math.isclose(sum(_scores("C")["allocation"].values()), 1.0)
    with pytest.raises(PredictError):
        normalise_alloc({"x": 0.0})


def test_ranking_flags_ties_and_breaks_them_alphabetically():
    from exampredict.predict import ranking

    r = ranking({"MOD": 0.8, "ALG": 0.8, "LA": 0.1})
    assert [x["unit"] for x in r] == ["ALG", "MOD", "LA"] and r[0]["tied"] and not r[2]["tied"]


def test_sensitivity_is_descriptive_and_contains_the_base_point():
    from exampredict.predict import sensitivity

    f = _fusion()
    base = _scores("C")
    t = _table()
    s = sensitivity("C", base, {"ALG": 0.8, "LA": 0.4, "MOD": 0.8, "POLY": 0.6},
                    {"ALG": 0.4, "LA": 0.1, "MOD": 0.35, "POLY": 0.15}, {u: dict(t.target[u]) for u in UNITS},
                    {"LA": {"note_independent_items_n": 5, "note_proofs_n": 2},
                     "MOD": {"note_independent_items_n": 3, "note_worked_examples_n": 2},
                     "ALG": {"note_independent_items_n": 1}}, f)
    at_base = next(x for x in s["weight_history"] if x["value"] == f["relevance"]["weight_history"])
    assert at_base["max_rank_shift"] == 0 and at_base["top_k_overlap"] == pytest.approx(1.0 if len(UNITS) >= 5
                                                                                       else len(UNITS) / 5)
    assert {"weight_history", "alpha", "note_scale"} <= set(s) and "never used" in s["note"]
    assert sensitivity("A", _scores("A"), {}, {}, {}, {}, f)["applicable"] is False


def test_la_excluded_drops_la_and_renormalises_shares():
    from exampredict.baselines.models import Context, b5_share

    t = _table().restrict_units({"LA"})
    assert "LA" not in t.units and "LA" not in t.target
    assert all(math.isclose(sum(v for v in e.share.values()), 1.0) for e in t.exams)
    sh = b5_share(t.exams, Context("x", "WS", tuple(t.units)), "mean")
    assert math.isclose(sum(p.share for p in sh.values()), 1.0) and "LA" not in sh


# --------------------------------------------------------------------------- lecture-note trace
def test_topic_trace_separates_independent_groups_copies_and_hints():
    from exampredict.lecture_notes import topic_trace

    raw, ev = _evidence()
    tr = topic_trace(raw, TAX, ev["slide_matches"])
    mod = tr["MOD"]
    assert len(mod["independent_groups"]) == 1 and mod["independent_groups"][0]["pages"] == [1]
    assert {c["evidence"] for c in mod["copies"]} == {"E002", "E003"}       # slide photo + recap
    assert any("recap_of" in c["reason"] for c in mod["copies"])
    hint = tr["SETS"]["exam_hints"][0]
    assert hint["speaker_recorded"] is False and "weight 0" in hint["treatment"]
    assert tr["POLY"]["independent_groups"] == [] and tr["POLY"]["copies"][0]["reason"].startswith("dup:")


# --------------------------------------------------------------------------- group freeze
def _group(tmp_path, monkeypatch, scenarios=("la_covered_only", "la_excluded"), created=None):
    from exampredict import prospective as pv
    from exampredict.features import dataset
    from exampredict.predict import assemble_group, assemble_scenario

    monkeypatch.setattr(dataset, "git_state", lambda: {"commit": "c" * 40, "dirty": False})
    raw, ev = _evidence()
    fusion = _fusion()
    per = {s: assemble_scenario(_table(), s, TARGET, fusion, ev, raw, TAX, [], with_ml=False) for s in scenarios}
    cutoff = dt.datetime(2026, 12, 8, 20, 0, tzinfo=UTC)
    created = created or cutoff + dt.timedelta(minutes=2)
    g = {"target": TARGET, "snapshot": {"dataset_id": "d", "version": "v", "content_sha256": "s" * 64,
                                        "created_at": "2026-12-08T18:00:00+00:00", "source_documents": {},
                                        "taxonomy_version": "math1_hka@1"},
         "engine_run": {"run_id": "prior-x", "rules": "r", "rules_sha256": "r" * 64},
         "notes_material": {"material_id": "M-1", "kind": "lecture_notes", "sha256": "a" * 64,
                            "registered_at": "2026-12-08T10:00:00+00:00"},
         "registry_sha": "m" * 64, "extraction_file": "x.yaml", "extraction": raw, "extraction_sha": "x" * 64,
         "evidence": ev, "target_sha": "t" * 64, "curriculum": {"by_unit": {}},
         "readiness": {s: {"conditions": [{"condition": "c", "ok": True}]} for s in scenarios}}
    gid = pv.next_prediction_id(TARGET["target_id"], cutoff, tmp_path / "v", tmp_path / "failed")
    items, group = assemble_group(g, per, fusion, "f" * 64, gid, cutoff, created, {})
    return items, group


def _roots(tmp_path):
    return {"root": tmp_path / "v", "groups_root": tmp_path / "g", "failed_root": tmp_path / "failed"}


def test_group_is_frozen_atomically_verified_and_never_overwritten(tmp_path, monkeypatch):
    from exampredict import prospective as pv
    from exampredict.predict import load_group, member
    from exampredict.predict_report import report_markdown

    items, group = _group(tmp_path, monkeypatch)
    assert len(items) == 6 and all(r["status"] == "provisional" and not r["research_grade"] for r, _ in items)
    c_rec = next(r for r, _ in items if r["variant"] == "C")
    a_rec = next(r for r, _ in items if r["variant"] == "A")
    assert c_rec["lecture_note_extraction"]["used"] and not a_rec["lecture_note_extraction"]["used"]
    assert c_rec["materials"] and not a_rec["materials"]
    a_pay = next(p for r, p in items if r["variant"] == "A")
    assert "lecture_notes" not in a_pay and a_pay["variant_output"]["curriculum_features"] is None
    pv.freeze_group(items, group, TARGET, now=dt.datetime(2026, 12, 8, 20, 5, tzinfo=UTC), **_roots(tmp_path))
    assert pv.verify_versions(TARGET["target_id"], tmp_path / "v", tmp_path / "g") == []
    grp = load_group(TARGET["target_id"], root=tmp_path / "v", groups_root=tmp_path / "g")
    pc = member(grp, "la_covered_only", "C")["payload"]
    assert pc["semantics"]["relevance"].startswith("ordering device")
    assert member(grp, "la_excluded", "B")["payload"]["scenario"]["dropped"] == ["LA"]
    md = report_markdown(grp)
    assert "PROVISORISCH" in md and "keine Wahrscheinlichkeiten" in md and "Gestaltungsentscheidung" in md
    with pytest.raises(pv.VersionError):
        pv.freeze_group(items, group, TARGET, now=dt.datetime(2026, 12, 8, 20, 5, tzinfo=UTC), **_roots(tmp_path))
    # tampering with one member is detected, also through the group manifest
    d = tmp_path / "v" / TARGET["target_id"] / items[0][0]["prediction_id"]
    (d / "payload.json").write_text("{}", "utf-8")
    assert pv.verify_versions(TARGET["target_id"], tmp_path / "v", tmp_path / "g")
    with pytest.raises(Exception):
        load_group(TARGET["target_id"], root=tmp_path / "v", groups_root=tmp_path / "g")


def test_failed_group_is_kept_separately_and_nothing_is_published(tmp_path, monkeypatch):
    from exampredict import prospective as pv

    items, group = _group(tmp_path, monkeypatch)
    items[3] = (items[3][0] | {"payload_sha256": "0" * 64}, items[3][1])      # corrupt one member
    with pytest.raises(pv.VersionError):
        pv.freeze_group(items, group, TARGET, now=dt.datetime(2026, 12, 8, 20, 5, tzinfo=UTC), **_roots(tmp_path))
    assert pv.list_versions(TARGET["target_id"], tmp_path / "v") == []        # all or nothing
    failed = tmp_path / "failed" / TARGET["target_id"] / group["comparison_group"]
    assert json.loads((failed / "error.json").read_text("utf-8"))["note"].startswith("failed attempt")
    nxt = pv.next_prediction_id(TARGET["target_id"], dt.datetime(2026, 12, 9, 8, 0, tzinfo=UTC), tmp_path / "v",
                                tmp_path / "failed")
    assert nxt.split("__")[1] == "v02"                                         # failed numbers are not reused


def test_exam_day_safeguard_blocks_late_freezing(tmp_path, monkeypatch):
    from exampredict import prospective as pv

    items, group = _group(tmp_path, monkeypatch)
    with pytest.raises(pv.VersionError, match="exam-day safeguard"):
        pv.freeze_group(items, group, TARGET, now=dt.datetime(2026, 12, 22, 0, 30, tzinfo=dt.timezone(
            dt.timedelta(hours=1))), **_roots(tmp_path))
    assert pv.list_versions(TARGET["target_id"], tmp_path / "v") == []


def test_group_records_need_group_fields_and_matching_ids(tmp_path, monkeypatch):
    from exampredict.prospective import validate_record

    items, _ = _group(tmp_path, monkeypatch, scenarios=("la_covered_only",))
    rec = items[0][0]
    assert validate_record(rec, TARGET) == []
    assert any("missing field fusion" in p for p in validate_record({k: v for k, v in rec.items() if k != "fusion"},
                                                                    TARGET))
    assert any("<comparison_group>" in p for p in validate_record(rec | {"variant": "B"}, TARGET))
    assert any("variant must be" in p for p in validate_record(rec | {"variant": "D"}, TARGET))


def test_payload_is_json_safe():
    from exampredict.predict import _r

    assert _r({"a": float("nan"), "b": [1.23456789, float("inf")], "c": {3}}) == {"a": None, "b": [1.234568, None],
                                                                                  "c": [3]}
