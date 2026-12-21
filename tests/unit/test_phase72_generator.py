# Synthetic example documents and exam records.
"""Phase 7.2/7.3 generator v2 on SYNTHETIC data (no corpus, no exam text, no note content, no target output)."""
from __future__ import annotations

import copy
import json
from fractions import Fraction

import pytest

from exampredict.generator import latex
from exampredict.generator.blueprint import GenerationError
from exampredict.generator.v2 import blueprint as B
from exampredict.generator.v2 import core, latex2, notes, registry
from exampredict.generator.v2.core import LEVELS, PROOF_TYPES, REF, TASK_TYPES, Compound, structural_problems

CFG, _ = B.load_config()
ALLOC = {"MOD": 0.2, "DIV": 0.05, "ALG": 0.15, "POLY": 0.15, "FUNC": 0.15, "PERM": 0.07, "LOGIC": 0.02,
         "SETS": 0.01, "LA": 0.18, "REL": 0.02}
# solution fields where a different value is an equally correct answer or is the (re-evaluated) question spec
ESCAPE_OK = {"mod_function_permutation": {"z"}, "power_set_nested": {"statements", "pin"},
             "structure_classification": {"cx", "ncx"}, "subspaces_r3": {"u3_witness", "u4_witness"},
             "true_false_algebra": {"u"}}


def _payload(scenario: str = "la_covered_only", fine: dict | None = None, notes_trace: dict | None = None) -> dict:
    alloc = dict(ALLOC)
    if scenario == "la_excluded":
        alloc.pop("LA")
        tot = sum(alloc.values())
        alloc = {u: v / tot for u, v in alloc.items()}
    p = {"scenario": {"id": scenario}, "variant": {"id": "C"},
         "variant_output": {"blueprint_allocation": alloc},
         "historical": {"occurrence_B3": {u: {"p": 0.5} for u in ALLOC}}, "fine_topics": fine or {}}
    if notes_trace is not None:
        p["lecture_notes"] = {"trace": notes_trace, "exam_hints": [{"evidence": "E1", "topic": "MOD", "pages": [1],
                                                                    "speaker_recorded": False}]}
    return p


def _gen(tid: str, seed: int, scenario: str = "la_covered_only") -> Compound:
    lo, hi = registry.TEMPLATES[tid].points
    return core.generate(tid, seed, scenario, 1, 0, (lo + hi) // 2)


# --------------------------------------------------------------------------- templates
def test_registry_covers_every_family_and_has_proof_and_supplemental_templates():
    t = registry.TEMPLATES
    assert len(t) >= 24
    assert set(CFG["blueprint"]["families"]) <= {s.family for s in t.values()}
    assert any(s.proof_oriented and s.family == "A" for s in t.values())
    assert {s.family for s in t.values() if s.supplemental} == {"X"}
    for s in t.values():
        assert latex.safety_problems(r"\begin{document}" + s.title_de) == []
        assert 1 <= s.points[0] <= s.points[1]


@pytest.mark.parametrize("tid", sorted(registry.TEMPLATES))
def test_every_template_is_deterministic_connected_and_independently_validated(tid):
    for seed in range(6):
        c = _gen(tid, seed)
        assert c.validation["ok"] and c.validation["level"] in LEVELS, (tid, seed, c.validation)
        assert structural_problems(c) == []
        assert json.loads(json.dumps(c.to_dict(), default=str))                      # manifest-safe
        for p in c.parts:
            assert p.task_type in TASK_TYPES and p.verification in LEVELS and p.text and p.answer and p.steps
            assert abs(sum(float(s) for _, s in p.marking) - 1) < 1e-9
            if p.task_type in PROOF_TYPES:
                assert p.verification in ("template", "exhaustive")      # finite claims: all cases checked
        assert _gen(tid, seed).to_dict() == c.to_dict()                               # deterministic
    assert len({json.dumps(_gen(tid, s).params, default=str, sort_keys=True) for s in range(6)}) > 1


def _leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, path + (i,))
    else:
        yield path, x


def _perturb(v):
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, Fraction)):
        return v + 1
    if isinstance(v, str):
        try:
            return str(Fraction(v) + 1)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _set(sol, path, val):
    s = copy.deepcopy(sol)
    cur = s
    for p in path[:-1]:
        if isinstance(cur[p], tuple):
            cur[p] = list(cur[p])
        cur = cur[p]
    cur[path[-1]] = val
    return s


@pytest.mark.parametrize("tid", sorted(registry.TEMPLATES))
def test_checkers_reject_mutated_solution_values(tid):
    spec, n = registry.TEMPLATES[tid], 0
    for seed in range(3):
        c = _gen(tid, seed)
        for path, v in _leaves(c.solution):
            if path[0] == "template_checks" or path[0] in ESCAPE_OK.get(tid, set()):
                continue
            nv = _perturb(v)
            if nv is None:
                continue
            try:
                probs = spec.check(c.params, _set(c.solution, path, nv))[2]
            except Exception:                              # a crashing checker counts as rejection (regeneration)
                probs = ["crash"]
            assert probs, (tid, seed, path, v, nv)
            n += 1
    assert n > 0


def test_invalid_alternative_answers_are_rejected():
    for seed in range(4):
        c = _gen("mod_function_permutation", seed)
        img = c.solution["image_g"]
        assert registry.TEMPLATES[c.template].check(c.params, c.solution | {"z": img[0]})[2]
        assert registry.TEMPLATES[c.template].check(c.params, c.solution | {"z": c.params["n"]})[2]
        q = _gen("quantifier_negation", seed)
        assert registry.TEMPLATES[q.template].check(q.params, q.solution | {"witness": 10 ** 6})[2]


def test_structural_checks_catch_broken_compounds():
    c = _gen("rc_bezout_equations", 1)
    broken = copy.deepcopy(c)
    broken.parts[0].text += " @@ref:nowhere@@"
    assert any("nowhere" in p for p in structural_problems(broken))
    broken = copy.deepcopy(c)
    dep = next(p for p in broken.parts if p.depends_on)
    target = next(p for p in broken.parts if p.key == dep.depends_on[0])
    target.opt, dep.opt = 2, 0                                  # a required part depending on an optional one
    assert structural_problems(broken)


def test_trim_keeps_required_parts_and_dependencies():
    c = _gen("mod_function_permutation", 2)
    full = core.generate("mod_function_permutation", 2, "la_covered_only", 1, 0, 60)
    small = core.generate("mod_function_permutation", 2, "la_covered_only", 1, 0, 8)
    assert len(small.parts) <= len(c.parts) <= len(full.parts)
    keys = {p.key for p in small.parts}
    assert all(set(p.depends_on) <= keys for p in small.parts)


def test_la_templates_stay_inside_the_introduced_concepts():
    allowed = set(CFG["la_concepts"]["allowed"])
    for tid, s in registry.TEMPLATES.items():
        if "LA" in s.topics:
            for seed in range(4):
                c = _gen(tid, seed)
                assert {k for p in c.parts for k in p.concepts} <= allowed, tid


# --------------------------------------------------------------------------- blueprint
@pytest.mark.parametrize("scenario", ["la_covered_only", "la_excluded"])
@pytest.mark.parametrize("mode", ["prediction_faithful", "balanced", "supplemental"])
def test_blueprint_meets_every_exam_level_constraint(scenario, mode):
    for seed in (1, 2, 5):
        pay = _payload(scenario)
        tasks, pl = B.build_tasks(pay, CFG, seed, mode)
        assert B.exam_problems(tasks, CFG, scenario, pl, pay) == []
        assert sum(t.points for t in tasks) == 100 and [t.number for t in tasks] == list(range(1, len(tasks) + 1))
        assert any(p.task_type in PROOF_TYPES for t in tasks for p in t.parts)                 # proof constraint
        assert all(not REF.search(p.text + p.answer + " ".join(p.steps)) for t in tasks for p in t.parts)
        sup = [t for t in tasks if t.supplemental]
        assert (not sup) if mode == "prediction_faithful" else sum(t.points for t in sup) == pl["supplement_points"]
        if scenario == "la_excluded":
            assert not any("LA" in t.compound.topics or p.fine_topic.startswith("LA") for t in tasks for p in t.parts)
            assert all(t.family != "F" for t in tasks)


def test_blueprint_is_deterministic_and_seed_specific():
    a = [t.to_dict() for t in B.build_tasks(_payload(), CFG, 3)[0]]
    b = [t.to_dict() for t in B.build_tasks(_payload(), CFG, 3)[0]]
    c = [t.to_dict() for t in B.build_tasks(_payload(), CFG, 4)[0]]
    assert json.dumps(a, default=str) == json.dumps(b, default=str) != json.dumps(c, default=str)


def test_dominant_fine_topic_forces_a_matching_template():
    fine = {"POLY": {"historical": {"fine_topics": [{"code": "POLY.DIV", "share_within_unit": 0.6, "n_exams": 5},
                                                    {"code": "POLY.ROOTS", "share_within_unit": 0.1, "n_exams": 1}]}}}
    for seed in range(1, 7):
        tasks, pl = B.build_tasks(_payload("la_excluded", fine), CFG, seed)
        assert pl["selection"]["E"]["dominant_fine_topic"] == "POLY.DIV"
        e = [t for t in tasks if t.family == "E"]
        assert any("POLY.DIV" in registry.TEMPLATES[t.compound.template].fine_topics for t in e)
        assert any(p.fine_topic == "POLY.DIV" and p.opt == 0 for t in e for p in t.parts)       # mandatory division


def test_lecture_notes_count_deduplicated_groups_only_and_hints_keep_weight_zero():
    spec = registry.TEMPLATES["poly_division_zp"]
    tr = {"POLY": {"independent_groups": [{"group": "G1", "ops": ["polynomial_long_division"], "pages": [3],
                                           "kinds": ["example"], "evidence": ["E9"]}],
                   "ops_independent": ["polynomial_long_division"],
                   "copies": [{"evidence": "E10", "copy_of": "E9", "ops": ["residue_table"]}]}}
    pay = _payload("la_excluded", notes_trace=tr)
    cov, hit = notes.method_coverage(pay, spec.topics, spec.methods)
    assert hit == ["polynomial_long_division"] and cov == pytest.approx(1 / len(spec.methods))  # copy not counted
    assert [g["group"] for g in notes.groups_for(pay, spec.topics, spec.methods)] == ["G1"]
    assert notes.copies_ignored(pay, spec.topics) == 1
    w_notes, reasons = B.template_weight(pay, spec, CFG, {})
    w_plain, _ = B.template_weight(_payload("la_excluded"), spec, CFG, {})
    assert w_notes > w_plain and {r["kind"] for r in reasons} >= {"historical_frequency", "lecture_notes"}
    tasks, pl = B.build_tasks(pay, CFG, 2)
    assert all(h["weight"] == 0 for h in pl["lecture_notes"]["exam_hints_weight_0"])
    assert pl["lecture_notes"]["integrity"] is None                                 # no local files given
    # the hint must not change the selection: same build without the hint
    pay2 = copy.deepcopy(pay)
    pay2["lecture_notes"]["exam_hints"] = []
    assert [t.compound.template for t in B.build_tasks(pay2, CFG, 2)[0]] == [t.compound.template for t in tasks]


def test_payload_without_notes_or_fine_topics_still_works():
    pay = _payload("la_covered_only")
    pay.pop("fine_topics")
    tasks, pl = B.build_tasks(pay, CFG, 6)
    assert sum(t.points for t in tasks) == 100 and pl["lecture_notes"]["exam_hints_weight_0"] == []


def test_unknown_mode_is_rejected():
    with pytest.raises((GenerationError, KeyError)):
        B.build_tasks(_payload(), CFG, 1, "freestyle")


# --------------------------------------------------------------------------- LaTeX (historical style)
META = {"scenario_label": "Test", "prediction_id": "t__v01__x", "seed": "4", "cutoff": "2026-11-03T09:00:00+00:00",
        "style": "math1_hka_midterm@1", "mode": "prediction_faithful", "style_sha": "0" * 64, "config_sha": "1" * 64}


def test_exam_and_solution_documents_follow_the_style_and_keep_answers_apart():
    from exampredict.generator.v2.build import SOLUTION_MARKERS_V2, agreement_problems

    tasks, _ = B.build_tasks(_payload(), CFG, 4)
    mock, sol = latex2.mock_exam(tasks, CFG, META), latex2.solutions(tasks, CFG, META)
    assert latex.safety_problems(mock) == [] == latex.safety_problems(sol)
    assert agreement_problems(tasks, mock, sol) == []
    body = mock.split(r"\begin{document}")[1]
    assert not any(m in body for m in SOLUTION_MARKERS_V2)
    assert "Inoffizielle Probeklausur" in mock and r"label=(\alph*)." in mock and "a4paper,10pt" in mock
    assert "left=30mm,right=30mm" in mock and r"\cfoot{\thepage}" in mock and "hline\\hline" in mock
    for t in tasks:
        h = latex2.heading(t)
        assert h.startswith(f"Aufgabe {t.number}: ") and f"= {t.points} Punkte)" in h.replace("\\mbox{", "")
        assert "+".join(str(p.points) for p in t.parts) in h
    assert "Bewertungsvorschlag" in sol and "Prüfstufe" in sol and "Lösung:" in sol
    assert "Name" not in body and "Matrikel" not in body                       # no administrative fields
    assert latex.safety_problems(latex2.mock_exam(tasks, CFG, META, answer_space=True)) == []


def test_half_point_marking_adds_up():
    for shares, pts in [([0.5, 0.5], 3), ([0.3, 0.4, 0.3], 7), ([1.0], 1), ([0.6, 0.4], 5)]:
        hp = latex2.half_points(shares, pts)
        assert sum(hp) == 2 * pts and all(x >= 0 for x in hp)


def test_v2_warm_document_is_synthetic_and_safe():
    doc = latex2.warm_document()
    assert latex.safety_problems(doc) == [] and "Warm-up" in doc


# --------------------------------------------------------------------------- end-to-end (synthetic group)
def _tectonic_or_skip():
    exe = latex.find_tectonic()
    if exe is None:
        pytest.skip("tectonic not installed")
    return exe


def test_v2_build_end_to_end_with_geometry(tmp_path, monkeypatch):
    import pymupdf

    from exampredict.generator.build import list_exams, verify_exam
    from exampredict.generator.v2.build import build
    from tests.unit.test_phase71_generator import _frozen_group

    _tectonic_or_skip()
    tid, roots = _frozen_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    try:
        r = build(tid, "la_covered_only", "C", 11, label="pe9", out_root=out_root, with_previews=False,
                  data_dir=tmp_path / "nodata", **roots)
    except latex.RenderError as e:
        if "LaTeX Error" in str(e) or "Undefined control sequence" in str(e) or "overflow" in str(e):
            raise
        pytest.skip(f"Tectonic cache not warm (exampredict generate warm-cache): {str(e)[:200]}")
    path = out_root / r["exam_id"]
    m = json.loads((path / "manifest.json").read_text("utf-8"))
    assert m["generator"]["version"] == 2 and m["generator"]["style"]["sha256"] and m["validation"]["all_passed"]
    assert m["validation"]["llm_used"] is False and m["validation"]["human_verification"] is False
    assert m["checks"]["mock_exam_solution_markers"] == [] and m["checks"]["exam_level"] == []
    assert all(m["checks"]["fonts_embedded"].values())
    assert all(x["only_cached"] and x["untrusted"] for x in m["rendered"].values())
    assert verify_exam(path) == [] and [e["exam_id"] for e in list_exams(out_root)] == [r["exam_id"]]
    with pytest.raises(GenerationError, match="already exists"):
        build(tid, "la_covered_only", "C", 11, label="pe9", out_root=out_root, with_previews=False, **roots)
    # layout landmarks of the historical midterms (mm): heading cap top, labels, page-number baseline
    mm = 25.4 / 72
    doc = pymupdf.open(path / "MockExam.pdf")
    try:
        pg = doc[1]
        spans = [s for b in pg.get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"]
                 if s["text"].strip()]
        head = next(s for s in spans if s["text"].startswith("Aufgabe"))
        assert abs((head["origin"][1] - 0.683 * head["size"]) * mm - 19.8) < 0.8
        assert abs(head["bbox"][0] * mm - 30.0) < 0.3
        lab = next(s for s in spans if s["text"].strip().startswith("(a)."))
        assert abs(lab["bbox"][0] * mm - 31.6) < 0.3
        num = next(s for s in spans if s["text"].strip() == "2" and s["origin"][1] * mm > 270)
        assert abs(num["origin"][1] * mm - 288.3) < 0.5 and abs((num["bbox"][0] + num["bbox"][2]) / 2 * mm - 105) < 1
        assert round(pg.rect.width * mm) == 210 and round(pg.rect.height * mm) == 297
    finally:
        doc.close()
    # the same prediction + seed reproduces the same LaTeX sources
    r2 = build(tid, "la_covered_only", "C", 11, label="pe9b", out_root=out_root, with_previews=False,
               data_dir=tmp_path / "nodata", **roots)
    assert r2["manifest"]["files"]["sources/MockExam.tex"] == m["files"]["sources/MockExam.tex"]


def test_v2_failed_build_is_moved_aside(tmp_path, monkeypatch):
    from exampredict.generator.v2 import build as b2
    from tests.unit.test_phase71_generator import _frozen_group

    _tectonic_or_skip()
    tid, roots = _frozen_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    monkeypatch.setattr(b2, "agreement_problems", lambda *a: ["1a answer appears in the exam"])
    with pytest.raises(GenerationError, match="agreement"):
        b2.build(tid, "la_excluded", "C", 3, out_root=out_root, with_previews=False, **roots)
    assert [p.name for p in out_root.iterdir()] == [".failed"]


def test_v2_needs_tectonic(tmp_path, monkeypatch):
    from exampredict.generator.v2 import build as b2
    from tests.unit.test_phase71_generator import _frozen_group

    tid, roots = _frozen_group(tmp_path, monkeypatch)
    monkeypatch.setattr(b2.latex, "find_tectonic", lambda: None)
    with pytest.raises(GenerationError, match="needs Tectonic"):
        b2.build(tid, "la_excluded", "C", 3, out_root=tmp_path / "exams", with_previews=False, **roots)
    assert not (tmp_path / "exams").exists() or not any((tmp_path / "exams").iterdir())


def test_final_seeds_are_predeclared_in_the_config():
    fe = CFG["final_exams"]
    assert sorted(e["scenario"] for e in fe) == ["la_covered_only", "la_excluded"]      # exactly one per scenario
    assert all(e["variant"] == "C" and isinstance(e["seed"], int) and e["mode"] == "prediction_faithful" for e in fe)
    assert len({e["label"] for e in fe}) == len(fe)
