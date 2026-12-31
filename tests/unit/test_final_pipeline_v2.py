"""Final examination, second stage: OCR drafts, corpus schema 2, evidence models, diagnostics, production model, further
task families (synthetic data only)."""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import hashlib
import math
import random
import zipfile

import pytest
import yaml

from exampredict.baselines.models import Context
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.config import PROJECT_ROOT
from exampredict.evaluation.framework import FoldResult
from exampredict.finalexam import backtest as B
from exampredict.finalexam import corpus as C
from exampredict.finalexam import diagnostics as D
from exampredict.finalexam import evidence as E
from exampredict.finalexam import labels as L
from exampredict.finalexam import production as P
from exampredict.generator.final import checks, planner
from exampredict.generator.final.core import FORMS, make
from exampredict.ingest import local_ocr
from exampredict.studyscope import latest_version, load_catalogue, resolve

CAT = load_catalogue(latest_version(PROJECT_ROOT / "config" / "scope" / "math1_hka_ws2627_v1.yaml"))
LEGACY = """Klausur Mathematik I
WS 11/12 (20 Punkte, 90 Minuten)
Aufgabe 1: (8 = 3 + 5) Permutationen
Gegeben sei eine Abbildung auf den ersten zehn Zahlen und eine zweite Abbildung auf derselben Menge von Zahlen.
a) Erste Frage nach den Zykeln der ersten Abbildung und nach ihrem Vorzeichen.
b) Zweite Frage nach der Umkehrung der zweiten Abbildung und nach ihrer Ordnung.
Aufgabe 2:
(12 Punkte) Gleichungssystem
Eine Frage ohne Teile nach allen Loesungen des Systems.
"""


def _pdf(path, *pages: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for t in pages:
        doc.new_page().insert_text((50, 50), t, fontsize=9)
    doc.save(str(path))
    doc.close()
    return path.read_bytes()


# --------------------------------------------------------------------------- local OCR
def test_ocr_never_returns_silence(monkeypatch, tmp_path):
    blob = _pdf(tmp_path / "a.pdf", "x")
    monkeypatch.setattr(local_ocr.shutil, "which", lambda n: None)
    with pytest.raises(local_ocr.OcrUnavailable):
        local_ocr.ocr_pdf(blob)
    monkeypatch.setattr(local_ocr.shutil, "which", lambda n: "powershell")
    monkeypatch.setattr(local_ocr.sys, "platform", "win32")
    monkeypatch.setattr(local_ocr, "MAX_PAGES", 0)
    with pytest.raises(ValueError, match="OCR limit"):
        local_ocr.ocr_pdf(blob)


def test_ocr_has_no_network_and_no_download():
    text = (PROJECT_ROOT / "src/exampredict/ingest/local_ocr.py").read_text(encoding="utf-8").lower()
    assert not [w for w in ("http", "requests", "urllib", "socket", "invoke-webrequest") if w in text]


# --------------------------------------------------------------------------- corpus schema 2
def _src(tmp, name, role="final_exam", **kw):
    return {"path": name, "role": role, "era": "old", "layout": "legacy", "_file": tmp / name, **kw}


def test_transcription_makes_a_scan_readable_and_stays_unverified(tmp_path):
    blob = _pdf(tmp_path / "scan.pdf", " ")
    d = tmp_path / "transcriptions"
    d.mkdir()
    (d / "t.txt").write_bytes(LEGACY.encode())
    rec = {"sha256": hashlib.sha256(blob).hexdigest(), "file": "t.txt", "text_sha256": hashlib.sha256(LEGACY.encode()).hexdigest(),
           "human_verification": False}

    def index(**kw):
        (d / "index.yaml").write_text(yaml.safe_dump({"transcriptions": [rec | kw]}), encoding="utf-8")
        return C.load_transcriptions(tmp_path)
    src = [_src(tmp_path, "scan.pdf", semester="WS2011/12", unreadable="scan")]
    assert not C.build_corpus(src, set())["events"][0]["readable"]
    (e,) = C.build_corpus(src, set(), transcriptions=index())["events"]
    assert e["readable"] and e["item_source"] == "transcription" and e["total_points"] == 20
    with pytest.raises(C.CorpusError, match="human reviewer"):
        index(human_verification=True)
    with pytest.raises(C.CorpusError, match="outside"):
        index(file="../a.pdf")
    (d / "t.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(C.CorpusError, match="was changed"):
        index()


def test_reused_paper_is_a_sitting_but_not_independent(tmp_path):
    _pdf(tmp_path / "a.pdf", LEGACY)
    _pdf(tmp_path / "b.pdf", LEGACY.replace("WS 11/12", "SS 12"))
    _pdf(tmp_path / "c.pdf", LEGACY.replace("WS 11/12", "WS 12/13").replace("Abbildung", "Matrix").replace("Frage", "Rechnung"))
    c = C.build_corpus([_src(tmp_path, n) for n in ("a.pdf", "b.pdf", "c.pdf")], set())
    assert [(e["event"], e["same_content_as"]) for e in c["events"]] == [
        ("KL-WS2011/12", None), ("KL-SS2012", "KL-WS2011/12"), ("KL-WS2012/13", None)]
    assert c["summary"]["finals_repeating_an_earlier_paper"] == 1


def test_two_papers_never_become_one_event(tmp_path):
    _pdf(tmp_path / "a.pdf", LEGACY)
    _pdf(tmp_path / "b.pdf", LEGACY + "Anhang")
    with pytest.raises(C.CorpusError, match="already has a different paper"):
        C.build_corpus([_src(tmp_path, "a.pdf"), _src(tmp_path, "b.pdf")], set())


def test_archive_member_and_dated_sheet(tmp_path):
    text = "Mathematik 1\nStand: 5. November 2025\n1. Gleichungssysteme\nLoesen Sie.\n2. Abbildungen\nZeigen Sie.\n4. Keine Aufgabe\n"
    blob = _pdf(tmp_path / "s.pdf", text)
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("x/s.pdf", blob)
    s = {"path": "z.zip", "member": "x/s.pdf", "role": "exercise", "_file": tmp_path / "z.zip"}
    c = C.build_corpus([s, {"path": "s.pdf", "role": "exercise", "_file": tmp_path / "s.pdf"}], set())
    a, b = c["documents"]
    assert (a["name"], a["status"], b["status"], a["dated"]) == ("s.pdf", "used", "duplicate", "2025-11-05")
    assert [t["title"] for t in a["tasks"]] == ["Gleichungssysteme", "Abbildungen"] and "Loesen" in a["tasks"][0]["text"]
    with pytest.raises(C.CorpusError, match="no member"):
        C.build_corpus([{**s, "member": "x/none.pdf"}], set())
    assert C.fix_umlauts("¨Ubung f¨ ur M¨anner") == "Übung für Männer"


# --------------------------------------------------------------------------- evidence models
U = ("a", "b", "c")
PROTO, _ = B.load_protocol(2)


def _ex(k: str, y: int, share: tuple[float, ...]) -> ExamLabels:
    s = dict(zip(U, share))
    return ExamLabels(k, dt.date(y, 2, 1), f"SS{y}", "main", {u: float(v > 0) for u, v in s.items()}, s)


OLD = [_ex(f"o{i}", 2000 + i, (.2, .3, .5) if i % 2 else (.1, .4, .5)) for i in range(6)]
NOW = [_ex(f"n{i}", 2024 + i, (.7, .3, 0) if i % 2 else (.6, .3, .1)) for i in range(4)]
ERA = {e.exam_key: "old" if e.exam_key[0] == "o" else "now" for e in OLD + NOW}
CTX = Context("t", "SS", U, exam_date=dt.date(2029, 2, 1))


def _task(y: int, unit: str | None) -> E.SheetTask:
    return E.SheetTask(dt.date(y, 1, 1), f"s{y}", "x", unit)


def test_exercise_evidence_uses_only_earlier_sheets():
    past = [_task(2027, "a"), _task(2027, "a"), _task(2027, "b"), _task(2027, None)]
    later = [_task(2029, "c"), *[_task(2030, "c")] * 50]
    assert E.exercise_shares(past, CTX.exam_date) == E.exercise_shares([*past, _task(2030, "c")], CTX.exam_date) == \
        {"a": 2 / 3, "b": 1 / 3}                                           # c has no sheet: missing, not zero
    assert E.exercise_shares(past, None) == {} and E.exercise_shares(past, dt.date(2027, 1, 1)) == {}

    def pred(ts):
        (m,) = [p for p in E.build(PROTO["candidates"], ERA, ["now"], ts) if p.id == "E-exercise"]
        return {u: p.share for u, p in m.predict(OLD + NOW, CTX).items()}
    a = pred(past)
    assert a == pred(past + [t for t in later if t.dated >= CTX.exam_date])
    assert math.isclose(sum(a.values()), 1) and math.isclose(a["c"], .05)   # no evidence keeps the historical share


def test_every_candidate_is_a_valid_pure_function():
    for m in E.build(PROTO["candidates"], ERA, ["now"], [_task(2027, "a")]):
        snapshot = copy.deepcopy((OLD, NOW))
        one, two = m.predict(OLD + NOW, CTX), m.predict(OLD + NOW, CTX)
        assert repr(one) == repr(two) and (OLD, NOW) == snapshot, m.id
        if "share" in m.targets:
            assert math.isclose(sum(p.share for p in one.values()), 1, abs_tol=1e-6) and not m.probabilistic, m.id
        else:
            assert all(0 < p.p < 1 and math.isnan(p.share) for p in one.values()), m.id
        assert m.method_kind == {"S-stack": "ml", "O-logit": "ml"}.get(m.id, "statistical")
        m.predict([], CTX), m.predict(OLD, CTX), m.predict(NOW[:1], CTX)    # small histories must not fail
        if m.method_kind == "ml":
            m.predict(OLD + NOW, CTX)
            assert m.last_fit.diagnostics["status"] == "fitted" and m.last_fit.diagnostics["training_exams"] == 6


def test_shrinkage_and_similarity_formulas():
    by = {m.id: m for m in E.build(PROTO["candidates"], ERA, ["now"], [])}
    out = by["E-eb"].predict(OLD + NOW[:1], CTX)
    leg = sum(e.share["a"] for e in OLD) / 6
    assert math.isclose(out["a"].share, (NOW[0].share["a"] + 2 * leg) / 3)
    assert out["a"].details["prior_exams"] == PROTO["candidates"]["eb_prior"]["default"]
    s = by["E-similar"].predict(OLD + NOW, CTX)
    assert 0 < s["a"].details["legacy_weight"] <= PROTO["candidates"]["similarity"]["cap"] and .15 < s["a"].share < .65


# --------------------------------------------------------------------------- selection rule
def _fold(pid: str, key: str, v: float) -> FoldResult:
    kw = {f.name: None for f in dataclasses.fields(FoldResult)}
    return FoldResult(**{**kw, "predictor_id": pid, "test_key": key, "metrics": {"m": v}})


@pytest.mark.parametrize("new,leg_new,chosen", [
    ([.2, .2, .2, .4], .3, "N@current"),                                   # better, three wins, old era no worse
    ([.2, .2, .2, .4], .5, "D@current"),                                   # worse in the old era
    ([.295, .295, .295, .295], .3, "D@current"),                           # margin too small
    ([.1, .1, .4, .4], .3, "D@current"),                                   # two wins only
    ([.2, .2, .2, .4], None, "D@current"),                                 # not testable: must win every fold
    ([.2, .2, .2, .2], None, "N@current")])
def test_selection_rule(new, leg_new, chosen):
    rule = {"default": "D@current", "min_wins": 3, "margin": .01, "legacy_counterpart": {"N": "N"} if leg_new else {}}
    dev = [_fold("D@current", f"f{i}", .3) for i in range(4)] + [_fold("N@current", f"f{i}", v) for i, v in enumerate(new)]
    leg = [_fold("D@all", "g", .35)] + ([_fold("N@all", "g", leg_new)] if leg_new else [])
    r = B.select_v2(rule, "m", dev, leg)
    assert r["chosen"] == chosen and r["candidates"][0]["folds"] == 4


# --------------------------------------------------------------------------- diagnostics
def _event(k, semester, era, tasks, same=None):
    items = [{"ref": f"{n}", "task": n, "points": p, "bonus": False, "title": "", "text": "", "stem": ""}
             for n, p in enumerate(tasks, 1)]
    return {"event": k, "kind": "final", "era": era, "semester": semester, "items": items, "same_content_as": same}


def test_diagnostics_are_chronological_and_count_papers_once():
    tab = LabelTable("planning_unit", list(U), OLD + NOW)
    ev = [_event(e.exam_key, e.semester, ERA[e.exam_key], [60, 40]) for e in OLD + NOW]
    ev[1]["same_content_as"] = "o0"
    corpus = {"events": ev}
    occ = {e.exam_key: {u for u in U if e.present[u]} for e in OLD + NOW}
    rel = D.era_relevance(tab, ERA, occ, corpus, ["now"])
    assert rel["old"]["finals"] == 5 and rel["now"]["finals"] == 4 and rel["old"]["tvd_to_current"] > rel["now"]["tvd_within"]
    lim = D.limits_of_the_task(tab, ERA, ["now"])
    assert lim["independent_exams"] == {"current": 4, "legacy": 6}
    assert lim["best_constant_in_hindsight_tvd"]["current"] <= lim["leave_one_out_mean_tvd"]["current"]
    folds = [e.exam_key for e in NOW[1:]]
    r = D.structure_backtest(corpus, tab, ERA, occ, folds, ["now"])
    ev[-1]["items"][0]["points"] = 10                                      # the last exam cannot change earlier folds
    r2 = D.structure_backtest(corpus, tab, ERA, occ, folds[:-1], ["now"])
    assert r["mae"]["last"]["tasks"] == 0 and r2["mae"]["last"]["largest_task"] == 0
    t = D.type_backtest({k: {"x"} for k in ERA}, {e.exam_key: e.exam_date for e in OLD + NOW}, ERA, folds, ["now"])
    assert t["brier"]["last"] == 0 and "unverified" in t["reference"]


def test_evidence_labels_must_match_the_tasks():
    units = L.load_units()
    ev = {"events": [_event("n1", "SS2001", "legacy_b", [None, None])]}
    ok = {"events": {}, "evidence_events": {"n1": {"1": ["LA.DET"], "2": ["OUTSIDE"]}}}
    assert D.occurrence_sets(ok, units, ev) == {"n1": {"LA.DET"}}
    with pytest.raises(L.LabelError):
        D.occurrence_sets({"events": {}, "evidence_events": {"n1": {"1": ["LA.DET"]}}}, units, ev)


# --------------------------------------------------------------------------- production model
def test_production_needs_a_backtest_of_the_present_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(P.L, "load_proposals", lambda path=None: {"sha256": "s"})
    with pytest.raises(B.BacktestError, match="no backtest"):
        P.latest_backtest(tmp_path)
    with pytest.raises(B.BacktestError, match="no production implementation"):
        P.fit({"selection": {"chosen": "ML4-share@current"}, "occurrence_selection": {"chosen": "B3@current"}}, tmp_path)


# --------------------------------------------------------------------------- study scope
def test_scope_states_are_separate():
    taught, covered, full = (resolve(CAT, {"mode": m}) for m in ("taught", "covered", "full"))
    assert taught.concepts < covered.concepts < full.concepts
    assert taught.units[-1] < covered.units[-1] and taught.kind == "practice_selection"
    assert {"LA.VEC", "LA.MAP", "LA.MAT", "LA.LGS", "LA.DET", "LA.EIGEN"} <= set(full.topics) and full.kind == "full_final"
    later = resolve(CAT, {"mode": "covered"})
    assert covered == later                                                # selections leave no trace


# --------------------------------------------------------------------------- further task families
def _first(t, key):
    return next(p.answer for p in t.parts if key in p.answer)


@pytest.mark.parametrize("fid,key,change", [
    ("congruence/cases12", "solutions", lambda a: a["solutions"].pop()),
    ("congruence/cases12", "unit_inverse", lambda a: a.update(unit_inverse=a["unit_inverse"] + 1)),
    ("finite_function/modn10", "f_bijective", lambda a: a.update(f_bijective=not a["f_bijective"])),
    ("finite_function/modn10", "f", lambda a: a["f"].__setitem__(0, a["f"][0] + 1)),
    ("real_function/inverse10", "inverse", lambda a: a["inverse"].reverse()),
    ("relation_classes/classes10", "classes", lambda a: a["classes"].pop()),
    ("relation_classes/classes10", "pairs", lambda a: a.update(pairs=a["pairs"] + 1)),
    ("field_extension/tuple12", "product", lambda a: a["product"].reverse()),
    ("field_extension/tuple12", "field", lambda a: a.update(field=not a["field"])),
    ("power_permutation/table11", "sign", lambda a: a.update(sign=-a["sign"])),
    ("power_permutation/table11", "cycles", lambda a: a["cycles"][0].reverse()),
    ("subspaces/decide12", "subspace", lambda a: a.update(subspace=not a["subspace"])),
    ("subspaces/decide12", "directions", lambda a: a["directions"].pop()),
    ("plane/normal14", "area", lambda a: a["area"].__setitem__(0, a["area"][0] + 1)),
    ("plane/normal14", "rhs", lambda a: a.update(rhs=a["rhs"] + 1)),
    ("span/decide10", "rank", lambda a: a.update(rank=a["rank"] + 1)),
    ("span/decide10", "z_inside", lambda a: a.update(z_inside=not a["z_inside"])),
    ("basis/coordinates15", "coordinates", lambda a: a["coordinates"].__setitem__(0, a["coordinates"][0] + 1)),
    ("basis/coordinates15", "four_independent", lambda a: a.update(four_independent=True)),
    ("affine_map/compose17", "commute", lambda a: a.update(commute=not a["commute"])),
    ("affine_map/compose17", "shift", lambda a: a["shift"].__setitem__(0, a["shift"][0] + 1)),
    ("affine_map/compose17", "linear", lambda a: a.update(linear=not a["linear"])),
    ("matrix_product/rules10", "ab", lambda a: a.update(ab=a["ba"])),
    ("matrix_product/rules10", "defined", lambda a: a["defined"].reverse() or a["defined"].__setitem__(0, not a["defined"][0]))])
def test_new_validators_detect_wrong_answers(fid, key, change):
    for s in range(6):
        t = copy.deepcopy(make(FORMS[fid], random.Random(s)))
        assert checks.validate(t) == []
        change(_first(t, key))
        assert checks.validate(t), (fid, s)


def test_every_syllabus_topic_has_a_task_form_and_forms_know_their_concepts():
    assert {u for f in FORMS.values() for u in f.units} == set(CAT.topics)
    for f in FORMS.values():
        assert {CAT.concepts[c].topic for c in f.requires} & set(f.units), f.id
    unused = set(CAT.concepts) - {c for f in FORMS.values() for c in f.requires}
    assert unused == {"sets", "proof.methods"}                             # known gaps


def test_pruning_never_loses_a_plan():
    """The reachable optimum and the number of plans near it do not depend on the pruning limit."""
    cfg, _ = planner.load_config()
    prof = dict.fromkeys(CAT.topics, 1 / len(CAT.topics))
    s = resolve(CAT, {"mode": "units", "unit_from": "19"})
    a = planner.plan(s, prof, cfg, random.Random(0))
    wide = copy.deepcopy(cfg)
    wide["planner"]["tolerance"] = 1.0                                     # nothing is pruned
    b = planner.plan(s, prof, wide, random.Random(0))
    assert (a.points, a.best_tvd) == (b.points, b.best_tvd) and b.n_plans >= a.n_plans
    for p in (a, b):
        fams = [f.family for f in p.forms]
        assert not [g for g in planner.EXCLUSIVE if len(g & set(fams)) > 1]
