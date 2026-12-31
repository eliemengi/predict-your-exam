"""Final-examination pipeline: study scope, corpus, labels, backtest (synthetic data only)."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import random
import re
import subprocess

import pytest
import yaml

from exampredict.annotation import load_taxonomy
from exampredict.baselines.models import Context
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.config import PROJECT_ROOT
from exampredict.finalexam import backtest as B
from exampredict.finalexam import corpus as C
from exampredict.finalexam import labels as L
from exampredict.finalexam.models import EraPrior
from exampredict.studyscope import ScopeError, latest_version, load_catalogue, resolve

CAT = latest_version(PROJECT_ROOT / "config" / "scope" / "math1_hka_ws2627_v1.yaml")


# --------------------------------------------------------------------------- study scope
def test_default_scope_is_the_published_material():
    s = resolve(load_catalogue(CAT))
    assert s.kind == "practice_covered_material" and s.units[-1] == load_catalogue(CAT).units[-1].id
    assert {"LA.DET", "LA.EIGEN"} == set(s.missing_topics)
    assert any("Keine Prognose" in x for x in s.limitations_de)
    assert not {"la.determinant", "la.eigen", "la.matrix_product"} & s.concepts


def test_new_unit_extends_the_default_without_code_change(tmp_path):
    raw = yaml.safe_load(CAT.read_text(encoding="utf-8"))
    raw["units"].append({"id": "23", "title": "Determinanten", "topics": ["LA.DET"], "published_on": "2027-01-07"})
    next(c for c in raw["concepts"] if c["id"] == "la.determinant")["unit"] = "23"
    p = tmp_path / "cat.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    s = resolve(load_catalogue(p))
    assert s.units[-1] == "23" and "la.determinant" in s.concepts
    assert "la.determinant" not in resolve(load_catalogue(p), {"as_of": "2026-12-31"}).concepts


def test_no_unit_number_in_the_source_code():
    files = [PROJECT_ROOT / "src/exampredict/studyscope.py", *(PROJECT_ROOT / "src/exampredict/finalexam").glob("*.py"),
             *(PROJECT_ROOT / "src/exampredict/generator/final").glob("*.py")]
    assert len(files) > 10
    assert not [f.name for f in files if re.search(r"[\"']2[23][\"']|unit\w*\s*[=<>]+\s*2[23]\b", f.read_text("utf-8"))]


def test_manual_selection_and_errors():
    cat = load_catalogue(CAT)
    s = resolve(cat, {"mode": "units", "unit_from": "09", "unit_to": "12"})
    assert s.units == ("09", "10", "11", "12") and s.topics == ("NUMBER",)
    s = resolve(cat, {"exclude_topics": ["PERM"], "preview_topics": ["LA.DET"]})
    assert "PERM" not in s.topics and s.allows_preview({"la.determinant"}) and not s.allows({"la.determinant"})
    assert not any(x.startswith("Nicht enthalten") and "Determinanten" in x for x in s.limitations_de)
    for bad in ({"mode": "units", "units": ["23"]}, {"include_topics": ["LA.EIGEN"]}, {"mode": "topics"}, {"x": 1},
                {"preview_topics": ["POLY"]}, {"include_topics": ["POLY"], "exclude_topics": ["POLY"]}):
        with pytest.raises(ScopeError):
            resolve(cat, bad)


def test_prerequisites_only_for_manual_topics():
    cat = load_catalogue(CAT)
    need, pts = {"la.map", "la.matrix_vector"}, {"LA.MAP": 13, "LA.MAT": 3}
    s = resolve(cat, {"mode": "topics", "topics": ["LA.MAP"]})
    assert not s.allows(need) and s.allows_task(need, pts)
    assert not s.allows_task(need, {"LA.MAP": 3, "LA.MAT": 13})
    assert not resolve(cat, {"mode": "topics", "topics": ["LA.MAP"], "exclude_topics": ["LA.MAT"]}).allows_task(need, pts)
    assert not s.allows_task({"la.map", "la.matrix_product"}, pts)            # untaught stays excluded


# --------------------------------------------------------------------------- corpus
CURRENT = """Klausur Mathematik 1
Dozent: Test
Wintersemester 2030/31, 11.02.2031
\fAufgabe 1: Restklassen (2+()+3 = 5 Punkte)
(a) Erste Frage.
(b) Bonusfrage.
(c) Dritte Frage.
"""
LEGACY = """Klausur Mathematik I
WS 11/12 (20 Punkte, 90 Minuten)
Aufgabe 1: (8 = 3 + 5) Permutationen
Gegeben sei etwas.
a) Erste Frage.
b) Zweite Frage.
Aufgabe 2:
(12 Punkte) Gleichungssystem
Eine Frage ohne Teile.
"""


def _pages(text: str) -> list[dict]:
    return [{"page_no": i, "text_plain": t, "text_math": t} for i, t in enumerate(text.split("\f"), 1)]


def _pdf(path, text: str) -> None:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), text, fontsize=9)
    doc.save(str(path))
    doc.close()


def test_bonus_parts_are_not_regular_points():
    r = C.segment_current(_pages(CURRENT), "final")
    assert [(i["ref"], i["points"], i["bonus"]) for i in r["items"]] == [("1a", 2, False), ("1b", None, True), ("1c", 3, False)]
    assert {i["title"] for i in r["items"]} == {"Restklassen"}


def test_legacy_segmentation():
    r = C.segment_legacy(_pages(LEGACY))
    assert r["semester"] == "WS2011/12" and r["date_source"] == "semester_proxy" and not r["flags"]
    assert [(i["ref"], i["points"], i["title"]) for i in r["items"]] == [
        ("1a", 3, "Permutationen"), ("1b", 5, "Permutationen"), ("2", 12, "Gleichungssystem")]
    assert C.legacy_points("3+3+4=10 Punkte") == (10, [3, 3, 4]) and C.legacy_points("3 Fragen") == (None, [])
    assert C.proxy_date("WS2011/12") < C.proxy_date("SS2012") < C.proxy_date("WS2012/13")


def test_corpus_deduplicates_and_rejects_generated_papers(tmp_path):
    _pdf(tmp_path / "a.pdf", LEGACY)
    (tmp_path / "copy.pdf").write_bytes((tmp_path / "a.pdf").read_bytes())
    _pdf(tmp_path / "gen.pdf", "Inoffizielle Probeklausur\n" + LEGACY)
    _pdf(tmp_path / "known.pdf", LEGACY.replace("11/12", "13/14"))
    _pdf(tmp_path / "scan.pdf", "x")
    known = {C.hashlib.sha256((tmp_path / "known.pdf").read_bytes()).hexdigest()}
    src = [{"path": n, "role": "final_exam", "era": "old", "layout": "legacy", "_file": tmp_path / n, **kw} for n, kw in
           (("a.pdf", {}), ("copy.pdf", {}), ("gen.pdf", {}), ("known.pdf", {}), ("scan.pdf", {"semester": "SS2012"}))]
    c = C.build_corpus(src, known)
    assert [d["status"] for d in c["documents"]] == ["used", "duplicate", "excluded", "excluded", "unreadable"]
    assert [e["event"] for e in c["events"]] == ["KL-WS2011/12", "KL-SS2012"]
    missing = c["events"][1]
    assert not missing["readable"] and missing["items"] == [] and missing["total_points"] is None
    path, new = C.write_corpus(c, tmp_path)
    assert new and C.write_corpus(c, tmp_path)[1] is False
    assert C.load_corpus(c["corpus_id"], tmp_path)["events"] == c["events"]
    path.write_text(path.read_text(encoding="utf-8").replace("Permutationen", "Polynome"), encoding="utf-8")
    with pytest.raises(C.CorpusError):
        C.load_corpus(c["corpus_id"], tmp_path)


def test_solution_never_adds_a_second_event(tmp_path):
    _pdf(tmp_path / "p.pdf", LEGACY)
    _pdf(tmp_path / "s.pdf", LEGACY + "Loesung")
    c = C.build_corpus([{"path": n, "role": r, "era": "old", "layout": "legacy", "_file": tmp_path / n}
                        for n, r in (("s.pdf", "final_solution"), ("p.pdf", "final_exam"))], set())
    assert len(c["events"]) == 1 and len(c["events"][0]["documents"]) == 2
    assert c["events"][0]["item_source"] == "paper"                        # the paper replaces the solution text


# --------------------------------------------------------------------------- labels
def test_planning_units_partition_the_taxonomy():
    tax = load_taxonomy(L.TAXONOMY_PATH)
    u = L.load_units(tax=tax)
    assert u.unit("LA.SPACE") == "LA.VEC" and u.unit("MOD.POW") == "NUMBER" and len(u.names) == 12
    topics = {t["id"] for t in yaml.safe_load(CAT.read_text(encoding="utf-8"))["topics"]}
    assert set(u.names) == topics


def _corpus() -> dict:
    def item(ref, task, pts, bonus=False):
        return {"ref": ref, "task": task, "points": pts, "bonus": bonus, "title": "", "text": "", "stem": ""}
    base = {"kind": "final", "era": "now", "date_source": "printed"}
    return {"events": [
        {**base, "event": "E1", "semester": "SS2030", "exam_date": "2030-07-01",
         "items": [item("1a", 1, 30), item("1b", 1, None, True), item("2", 2, 10)]},
        {**base, "event": "E2", "semester": "WS2030/31", "exam_date": "2031-02-01", "items": []},
        {**base, "event": "M1", "kind": "midterm", "semester": "SS2030", "exam_date": "2030-05-01", "items": [item("1", 1, 5)]}]}


def test_table_ignores_bonus_midterms_and_missing_exams():
    prop = {"events": {"E1": {"1a": {"LA.DET": 1.0}, "1b": {"POLY": 1.0}, "2": {"LA.MAT": 0.5, "LA.MAP": 0.5}},
                       "M1": {"1": {"POLY": 1.0}}}}
    t, era = L.build_table(_corpus(), prop, L.load_units(), ["now"])
    assert list(era) == ["E1"]                                             # E2 is missing, not zero; M1 is no final
    s = t.exams[0].share
    assert s["LA.DET"] == 0.75 and s["LA.MAT"] == s["LA.MAP"] == 0.125 and s["POLY"] == 0 and math.isclose(sum(s.values()), 1)
    prop["events"]["E1"].pop("1b")
    with pytest.raises(L.LabelError):
        L.build_table(_corpus(), prop, L.load_units(), ["now"])


def test_verified_labels_need_a_reviewer(tmp_path):
    p = tmp_path / "proposals_v1.yaml"
    p.write_text("status: verified\nreviewer: null\nevents: {}\n", encoding="utf-8")
    with pytest.raises(L.LabelError):
        L.load_proposals(p)


def test_classifier_only_learns_from_earlier_exams():
    from exampredict.autoannotate.engine import EngineItem

    words = {"A": "matrix determinante laplace", "B": "polynom nullstelle division"}
    items, main, dates = [], {}, {}
    for e in range(7):
        dates[f"E{e}"] = f"20{30 + e}-01-01"
        for j in range(4):
            u = "AB"[j % 2]
            items.append(EngineItem(f"E{e}", "final", str(j), 1.0, None, f"{words[u]} teil {j}", ""))
            main[(f"E{e}", str(j))] = u
    a = L.classifier_labels(items, main, dates)
    assert {k[0] for k in a} == {"E4", "E5", "E6"} and all(a[k][0] == main[k] for k in a)
    later = {k: ("B" if v == "A" else "A") if k[0] in ("E5", "E6") else v for k, v in main.items()}
    b = L.classifier_labels(items, later, dates)
    assert all(a[k] == b[k] for k in a if k[0] in ("E4", "E5"))


# --------------------------------------------------------------------------- backtest
def _table(rng: random.Random) -> tuple[LabelTable, dict[str, str]]:
    proto, _ = B.load_protocol()
    units = sorted(L.load_units().names)
    keys = [(f"KL-OLD{i}", "legacy_a", dt.date(2010 + i // 2, 2 if i % 2 else 7, 10)) for i in range(10)]
    now = [*proto["development_folds"], proto["temporal_test"]]
    keys += [("KL-WS2023/24", "current_a", dt.date(2024, 2, 6))]
    keys += [(k, "current_b" if k == proto["temporal_test"] else "current_a", dt.date(2024 + (i + 1) // 2, 7 if i % 2 == 0 else 2, 20))
             for i, k in enumerate(now)]
    exams = []
    for k, _, d in keys:
        w = [rng.choice([0, 1, 2, 3]) + (0.01 if j == 0 else 0) for j in range(len(units))]
        s = dict(zip(units, (x / sum(w) for x in w)))
        sem = f"SS{d.year}" if d.month == 7 else f"WS{d.year - 1}/{d.year % 100:02d}"
        exams.append(ExamLabels(k, d, sem, "main", {u: float(s[u] > 0) for u in units}, s))
    exams.sort(key=lambda e: e.exam_date)
    return LabelTable("planning_unit", units, exams), {k: e for k, e, _ in keys}


@pytest.fixture(scope="module", params=[1, 2])
def computed(request):
    proto, _ = B.load_protocol(request.param)
    table, era = _table(random.Random(5))
    return proto, table, era, B.compute(table, era, proto)


def test_backtest_is_chronological_and_leak_free(computed):
    proto, _, _, r = computed
    assert {c["status"] for c in r["leakage_checks"]} == {"pass"} and len(r["leakage_checks"]) == 3
    assert r["n_folds"]["development"] == 4 and proto["temporal_test"] not in proto["development_folds"]
    kinds = set(r["method_kinds"].values())
    assert kinds == {"baseline", "ml", "statistical"}
    assert any("development:fitted" in v for v in r["models_fitted"].values())


def test_temporal_test_exam_cannot_change_the_choice(computed):
    proto, table, era, r = computed
    n = len(table.units)
    flat = dict.fromkeys(table.units, 1 / n)
    exams = [dataclasses.replace(e, share=flat, present=dict.fromkeys(table.units, 1.0))
             if e.exam_key == proto["temporal_test"] else e for e in table.exams]
    r2 = B.compute(LabelTable(table.unit_kind, table.units, exams), era, proto)
    assert r2["selection"] == r["selection"] and r2["development"] == r["development"]
    assert r2["temporal_test"] != r["temporal_test"]


def test_selection_keeps_the_default_without_clear_evidence(computed):
    proto, _, _, r = computed
    s = r["selection"]
    for c in s["candidates"]:
        if c["eligible"]:
            assert c["mean"] < s["default_mean"] and c["wins"] >= proto["selection"]["min_wins"]
            assert c["legacy_ok"] if proto["version"] == 1 else c["wins"] == c["folds"] or c["legacy"] <= s["legacy_default"]
    assert s["chosen"] == next((c["method"] for c in s["candidates"] if c["eligible"]), s["default"])


def test_era_prior_formula():
    def ex(k, y, a):
        return ExamLabels(k, dt.date(y, 1, 1), f"SS{y}", "main", {"a": 1.0, "b": 1.0}, {"a": a, "b": 1 - a})
    era = {"o1": "old", "o2": "old", "n1": "now"}
    m = EraPrior("E", era, ("now",), prior_exams=2.0)
    out = m.predict([ex("o1", 2001, 0.2), ex("o2", 2002, 0.4), ex("n1", 2003, 0.9)], Context("t", "SS", ("a", "b")))
    assert math.isclose(out["a"].share, (2 * 0.3 + 0.9) / 3)
    assert m.method_kind == "statistical" and not m.probabilistic


# --------------------------------------------------------------------------- protection and hygiene
@pytest.mark.parametrize("path", [
    "data/final_exam/sources_v1.yaml", "data/final_exam/corpus/corpus-0123/corpus.json",
    "data/final_exam/labels/proposals_v1.yaml", "data/final_exam/backtests/fbt-0/result.json",
    "data/final_exam/numbers/corpus-0.json", "reports/final_exams/demo1_s1/Exam.pdf",
    "reports/final_exam_analysis/label_review.md"])
def test_private_paths_are_ignored(path):
    res = subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT_ROOT, check=False)
    assert res.returncode == 0


def test_midterm_pipeline_keeps_its_defaults():
    from exampredict.autoannotate.engine import DEFAULT_RULES
    from exampredict.features.config import DEFAULT_TARGET_CONFIG
    from exampredict.generator.build import PRACTICE_DIR
    from exampredict.generator.final.build import OUT_ROOT

    assert DEFAULT_RULES.name == "math1_hka_rules_v1.yaml"
    assert DEFAULT_TARGET_CONFIG.name == "hka_math1_ws2627_midterm.yaml"
    assert OUT_ROOT != PRACTICE_DIR and PRACTICE_DIR not in OUT_ROOT.parents and OUT_ROOT not in PRACTICE_DIR.parents


def test_final_modules_never_name_midterm_outputs():
    files = [*(PROJECT_ROOT / "src/exampredict/finalexam").glob("*.py"),
             *(PROJECT_ROOT / "src/exampredict/generator/final").glob("*.py")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        for bad in ("predictions/", "practice_exams\"", "experiments/", "interim_dir", "annotations_dir"):
            assert bad not in text, (f.name, bad)


def test_no_exam_text_or_source_path_in_the_new_configuration():
    files = [f for pat in ("final_exam/*", "evaluation/final_exam*", "generator/final/*", "targets/hka_math1_ws2627_final*",
                           "scope/*", "schedule/*", "courses/*") for f in (PROJECT_ROOT / "config").glob(pat)]
    assert len(files) >= 12
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "Users" not in text and ".pdf" not in text.lower(), f.name


@pytest.mark.parametrize("version", [1, 2])
def test_protocol_is_declared_and_separate(version):
    proto, _ = B.load_protocol(version)
    assert proto["version"] == version
    assert proto["temporal_test"] == "KL-SS2026" and proto["selection"]["default"] == "B5-mean@current"
    assert json.dumps(proto["era_prior"]) == '{"prior_exams": 2.0, "half_life_exams": 2.0}'
