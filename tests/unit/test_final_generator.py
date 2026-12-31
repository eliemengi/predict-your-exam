"""Final-exam generator: task families, independent validators, planning, build gates."""
from __future__ import annotations

import ast
import copy
import json
import random
import re

import pytest

from exampredict.config import PROJECT_ROOT
from exampredict.generator import latex
from exampredict.generator.final import build as B
from exampredict.generator.final import checks, planner, render
from exampredict.generator.final.core import FAMILIES, FORMS, GenerationError, make
from exampredict.generator.final.originality import Index, variants
from exampredict.studyscope import latest_version, load_catalogue, resolve

CAT = load_catalogue(latest_version(PROJECT_ROOT / "config" / "scope" / "math1_hka_ws2627_v1.yaml"))
PROFILE = {"BASICS": .02, "NUMBER": .12, "FUNC": .02, "PERM": .11, "ALG": .06, "POLY": .12, "LA.VEC": .02, "LA.MAP": .13,
           "LA.MAT": .05, "LA.LGS": .06, "LA.DET": .11, "LA.EIGEN": .18}


@pytest.mark.parametrize("fid", sorted(FORMS))
def test_every_form_is_valid_and_typesettable(fid):
    for s in range(12):
        t = make(FORMS[fid], random.Random(f"{fid}-{s}"))
        assert checks.validate(t) == []
        t.number = 1
        meta = {"label": "t", "semester": "WS", "scope_label": "x", "minutes": 90, "points": 100, "aids": "x",
                "limitations": [], "unit_names": {}, "profile": {}, "target": {}, "achieved": {}, "n_finals": 1}
        for tex in (render.exam([t], meta), render.solutions([t], meta)):
            assert latex.safety_problems(tex) == [] and "«" not in tex and "None" not in tex
            body = tex.split(r"\begin{document}")[1]
            assert len(re.findall(r"(?<!\\)\\\[", body)) == len(re.findall(r"(?<!\\)\\\]", body))
            assert body.count("{") == body.count("}")
        json.dumps(t.to_dict())


def test_generation_is_deterministic():
    a, b = (make(FORMS["eigen2/full25"], random.Random(3)).to_dict() for _ in range(2))
    assert a == b


def test_linear_algebra_families_exist():
    units = {u for f in FORMS.values() for u in f.units}
    assert {"LA.MAT", "LA.LGS", "LA.DET", "LA.EIGEN", "LA.MAP", "LA.VEC"} <= units
    assert set(FAMILIES) == set(checks.CHECKS) == set(planner.ORDER)
    assert {c for f in FORMS.values() for c in f.requires} <= set(CAT.concepts)


@pytest.mark.parametrize("module", ["checks", "checks_extended"])
def test_validators_are_independent_of_the_construction(module):
    tree = ast.parse((PROJECT_ROOT / f"src/exampredict/generator/final/{module}.py").read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not [n for n in names if n and ("exact" in n or "linear" in n or "foundations" in n or n.endswith(".extended") or "v2" in n)]


@pytest.mark.parametrize("fid,key,change", [
    ("lgs_parameter/cases18", "none", lambda a: a.update(none=a["none"] + 1)),
    ("lgs_parameter/cases18", "d", lambda a: a["d"].__setitem__(0, a["d"][0] + 1)),
    ("lgs_solve/jordan18", "rank", lambda a: a.update(rank=a["rank"] + 1)),
    ("lgs_solve/jordan18", "dirs", lambda a: a["dirs"].pop()),
    ("matrices/inverse14", "inverse", lambda a: a["inverse"][0].__setitem__(0, 99)),
    ("determinants/laplace12", "det", lambda a: a.update(det=-a["det"])),
    ("determinants/rules24", "scaled", lambda a: a.update(scaled=a["alpha"] * a["d"])),
    ("eigen2/full25", "eigenvalues", lambda a: a["eigenvalues"].reverse()),
    ("eigen2/full25", "s_inv", lambda a: a["s"].reverse()),
    ("eigen3/given20", "chi", lambda a: a.update(chi=[-c for c in a["chi"]])),
    ("diagonal_critique/defect14", "double", lambda a: a.update(diagonalisable=True)),
    ("linear_map/compose24", "h", lambda a: a.update(fh=a["hf"], hf=a["fh"])),
    ("permutation/compose14", "composition", lambda a: a["composition"].reverse()),
    ("poly_z2/division13", "check", lambda a: a["check"].__setitem__(-1, 1 - a["check"][-1])),
    ("residue/long20", "x", lambda a: a.update(x=a["x"] + 1)),
    ("single_choice/sc18", "correct", lambda a: a.update(correct="A" if a["correct"] != "A" else "B"))])
def test_validators_detect_wrong_answers(fid, key, change):
    for s in range(4):
        t = copy.deepcopy(make(FORMS[fid], random.Random(s)))
        change(next(p.answer for p in t.parts if key in p.answer))
        assert checks.validate(t), (fid, s)


def test_reference_values_of_the_validator_arithmetic():
    assert checks.leibniz([[2, 0, 1], [1, 3, 2], [1, 1, 1]]) == 0
    assert checks.leibniz([[1, 2], [3, 4]]) == -2
    assert checks.rank([[1, 2, 3], [2, 4, 6], [1, 0, 1]]) == 2
    assert checks._spectrum([[2, 1, 0], [0, 2, 0], [0, 0, 3]]) == {2: 2, 3: 1}
    assert checks._truth("A \\Rightarrow B", True, False) is False and checks._truth("\\neg A \\vee B", False, False)


# --------------------------------------------------------------------------- planning
def _plan(scope: dict, seed: int = 1) -> planner.Plan:
    cfg, _ = planner.load_config()
    return planner.plan(resolve(CAT, scope), PROFILE, cfg, random.Random(seed))


@pytest.mark.parametrize("scope", [{"mode": "covered"}, {"mode": "full"}, {"preview_topics": ["LA.DET", "LA.EIGEN"]}])
def test_plans_respect_format_and_scope(scope):
    cfg, _ = planner.load_config()
    s = resolve(CAT, scope)
    for seed in range(3):
        p = _plan(scope, seed)
        assert sum(f.points for f in p.forms) == p.points == 100 and 5 <= len(p.forms) <= 7
        assert p.minutes <= cfg["planner"]["max_planned_minutes"] and p.tvd <= p.best_tvd + cfg["planner"]["tolerance"] + 1e-9
        assert len({f.family for f in p.forms}) == len(p.forms)
        for f in p.forms:
            assert s.allows(f.requires) or (f.id in p.preview and s.allows_preview(f.requires))


def test_default_scope_has_no_untaught_task():
    fams = {f.family for f in planner.usable_forms(resolve(CAT))[0]}
    assert not fams & {"determinants", "eigen2", "eigen3", "diagonal_critique"}
    assert "permutation/matrix13" not in {f.id for f in planner.usable_forms(resolve(CAT))[0]}


def test_short_exercise_only_for_a_manual_selection():
    p = _plan({"mode": "topics", "topics": ["LA.LGS"]})
    assert p.points < 100 and {f.family for f in p.forms} == {"lgs_parameter", "lgs_solve"}


def test_points_stay_inside_their_block():
    cfg, _ = planner.load_config()
    units = set(PROFILE) - {"LA.DET", "LA.EIGEN"}
    t = planner.scoped_profile(PROFILE, units, cfg)
    la = cfg["profile"]["blocks"]["linear_algebra"]
    assert t["LA.DET"] == t["LA.EIGEN"] == 0 and abs(sum(t.values()) - 1) < 1e-9
    assert abs(sum(t[u] for u in la) - sum(PROFILE[u] for u in la)) < 1e-9


# --------------------------------------------------------------------------- originality
def test_originality_finds_rows_columns_and_bits():
    ix = Index.from_texts({"D": "A = 1 -2 3 4 5 6 und p := 1010011", "E": "nichts 7 8"})
    assert [1, 3, 5, 2, 4, 6] in variants([1, 2, 3, 4, 5, 6])
    assert ix.hits([1, 2, 3, 4, 5, 6]) == ["D"] and ix.hits([1, 4, 2, 5, 3, 6]) == ["D"]      # row and column order
    assert ix.hits([1, 0, 1, 0, 0, 1, 1]) == ["D"] and ix.hits([9, 9, 9, 9]) == [] and ix.hits([1, 2]) == []
    ix.add_exam("earlier", [[9, 9, 9, 9]])
    assert ix.hits([9, -9, 9, 9]) == ["earlier#0"]


# --------------------------------------------------------------------------- build
def test_final_build_needs_declared_label_and_clean_tree(monkeypatch, tmp_path):
    with pytest.raises(GenerationError, match="not declared"):
        B.build("xx", out_root=tmp_path)
    monkeypatch.setattr(B, "uncommitted", lambda: ["src/x.py"])
    with pytest.raises(GenerationError, match="commit first"):
        B.build("demo1", out_root=tmp_path)
    cfg, _ = planner.load_config()
    with pytest.raises(GenerationError, match="reserved"):
        B.build(dev_seed=cfg["final_exams"][0]["seed"], out_root=tmp_path)
    with pytest.raises(GenerationError, match="output directory"):
        B.build(dev_seed=1)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from exampredict.finalexam.labels import load_units

    monkeypatch.setattr(B, "historical_profile", lambda cfg, root=None: {
        "shares": PROFILE, "names": load_units().names, "n_finals": 6, "exams": [], "backtest": "x", "corpus_id": "c",
        "label_status": "proposed"})
    Index.from_texts({"D": "1 2 3"}).save(tmp_path / "data" / "numbers" / "c.json")
    return tmp_path


@pytest.mark.skipif(latex.find_tectonic() is None, reason="Tectonic not installed")
def test_draft_build_end_to_end(synthetic):
    kw = {"out_root": synthetic / "out", "data_root": synthetic / "data"}
    m = B.build(dev_seed=11, dev_scope={"preview_topics": ["LA.DET"]}, **kw)
    out = synthetic / "out" / m["exam_id"]
    assert m["development"] and set(m["gates"].values()) == {"pass"} and sum(t["points"] for t in m["tasks"]) == 100
    assert {p.name for p in out.iterdir()} == {"Exam.pdf", "Exam.tex", "Solutions.pdf", "Solutions.tex", "manifest.json"}
    text = B._text(out / "Exam.pdf")
    assert "Inoffizielle Übungsklausur" in text and "Entwurf" in text and "Determinanten" in text
    if m["plan"]["preview"]:
        assert "noch nicht behandelter Stoff" in text
    assert B.list_exams(synthetic / "out")[0]["intact"]
    with pytest.raises(GenerationError, match="never overwritten"):
        B.build(dev_seed=11, **kw)
    (out / "Exam.tex").write_text("x", encoding="utf-8")
    assert not B.list_exams(synthetic / "out")[0]["intact"]


def test_failed_validation_stops_the_build(monkeypatch, synthetic):
    monkeypatch.setattr(B, "validate", lambda t: ["wrong"])
    if latex.find_tectonic() is None:
        monkeypatch.setattr(latex, "find_tectonic", lambda: PROJECT_ROOT)
    with pytest.raises(GenerationError, match="validation failed"):
        B.build(dev_seed=12, out_root=synthetic / "out", data_root=synthetic / "data")
    assert not (synthetic / "out").exists() or not list((synthetic / "out").glob("dev*"))
