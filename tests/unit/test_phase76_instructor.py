# Synthetic example documents and exam records.
"""Phase 7.6 (owner-reported instructor information, generator v3.1) on SYNTHETIC data only (no corpus, no exam text,
no note content, no target output): the append-only instructor-information record, its separation from historical
data, the confirmed-scope handling in readiness/predict/reports, and generator v3.1 (format registry, gate, new
parts with independent validators and a mutation catalogue)."""
from __future__ import annotations

import copy
import datetime as dt
import functools
import json
import re
from pathlib import Path

import pytest
import yaml

from exampredict import instructor_info as ii
from exampredict.config import PROJECT_ROOT, Settings
from exampredict.generator.v3 import checks, gates, planner, render
from exampredict.generator.v3 import profile as profile_mod
from exampredict.materials import MaterialError, list_materials

UTC = dt.timezone.utc
FORMATS = [
    {"kind": "true_false", "original_term_de": "Wahr/Falsch-Fragen", "presence": "confirmed_by_owner_report",
     "unknown": ["placement", "points"]},
    {"kind": "error_finding", "original_term_de": "Fehlersuche", "presence": "confirmed_by_owner_report"},
    {"kind": "parameter_question", "original_term_de": "Parameteraufgaben", "presence": "confirmed_by_owner_report"},
    {"kind": "proof_with_given_steps", "original_term_de": "geführter Beweis", "presence": "confirmed_by_owner_report",
     "details_de": ["Beispiel mit Lücken im Beweis"],
     "owner_understanding": "no extensive unrestricted proof", "unknown": ["combination", "difficulty"]},
]


def _spec(**kw) -> dict:
    s = {"schema_version": 1, "target_id": "hka_math1_ws2627_midterm", "source": "owner_reported_lecturer_statement",
         "reported_by": "owner", "relayed_on": "2026-12-11", "stated_on": None, "role": "supplement",
         "free_text": "synthetic relayed statement", "formats": copy.deepcopy(FORMATS),
         "scope": {"lecture_units": {"included": list(range(1, 19)), "excluded": [19]}, "topics": {"LA": "excluded"}},
         "format_combination": "unknown", "supersedes": None}
    s.update(kw)
    return s


def _settings(tmp_path: Path) -> Settings:
    return Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)


# =============================================================================== instructor-information record
def test_valid_spec_is_recorded_append_only_and_never_verified(tmp_path):
    s = _settings(tmp_path)
    e = ii.record(s, _spec())
    assert re.fullmatch(r"I-[0-9a-f]{12}", e["material_id"]) and e["entry"] == "instructor_information"
    assert e["documentary_evidence"] is False and e["verified_transcript"] is False
    assert e["human_verification"] is False and e["historical_use"] == "forbidden"
    assert e["content"]["stated_on"] is None                       # unknown stays null, never invented
    terms = [f["original_term_de"] for f in e["content"]["formats"]]
    assert "geführter Beweis" in terms                           # original German term kept verbatim
    proof = next(f for f in e["content"]["formats"] if f["kind"] == "proof_with_given_steps")
    assert proof["details_de"] == ["Beispiel mit Lücken im Beweis"]
    assert ii.check_integrity(e) == []
    with pytest.raises(MaterialError, match="already recorded"):
        ii.record(s, _spec())
    assert len(list_materials(s)) == 1
    raw = (s.data_dir / "materials" / "registry.jsonl").read_text("utf-8")
    assert "geführter Beweis" in raw                             # stored as UTF-8, not escaped away


@pytest.mark.parametrize("change,match", [
    ({"stated_on": "11.12.2026"}, "ISO date"),
    ({"stated_on": "2026-12-12"}, "after relayed_on"),
    ({"role": "syllabus"}, "role must be"),
    ({"source": "rumour"}, "source must be"),
    ({"source": "official_document"}, "registered material"),
    ({"schema_version": 2}, "schema_version"),
    ({"free_text": ""}, "missing field free_text"),
    ({"verified": True}, "unknown field"),
])
def test_invalid_specs_are_rejected(tmp_path, change, match):
    with pytest.raises(MaterialError, match=match):
        ii.record(_settings(tmp_path), _spec(**change))
    assert list_materials(_settings(tmp_path)) == []


def test_format_level_rules():
    bad_kind = _spec(formats=[dict(FORMATS[0], kind="oral_exam")])
    assert any("format kind" in p for p in ii.validate_spec(bad_kind))
    no_term = _spec(formats=[dict(FORMATS[3], original_term_de="")])
    assert any("original German term" in p for p in ii.validate_spec(no_term))
    dup = _spec(formats=[FORMATS[0], FORMATS[0]])
    assert any("unique" in p for p in ii.validate_spec(dup))
    weird = _spec(formats=[dict(FORMATS[0], unknown=["colour"])])
    assert any("unknown aspects" in p for p in ii.validate_spec(weird))
    overlap = _spec(scope={"lecture_units": {"included": [1, 19], "excluded": [19]}, "topics": {}})
    assert any("both included and excluded" in p for p in ii.validate_spec(overlap))


def test_versioning_supersedes_and_cutoff(tmp_path):
    s = _settings(tmp_path)
    first = ii.record(s, _spec())
    with pytest.raises(MaterialError, match="supersedes"):
        ii.record(s, _spec(free_text="v2", supersedes="I-000000000000"))
    second = ii.record(s, _spec(free_text="corrected relay", supersedes=first["material_id"]))
    assert [r["material_id"] for r in ii.current(s, "hka_math1_ws2627_midterm")] == [second["material_id"]]
    before = dt.datetime.fromisoformat(first["registered_at"]) - dt.timedelta(seconds=1)
    assert ii.records(s, "hka_math1_ws2627_midterm", before) == []          # not known before registration
    assert ii.records(s, "other_target") == []


def test_tampering_is_detected(tmp_path):
    e = ii.record(_settings(tmp_path), _spec())
    bad = copy.deepcopy(e)
    bad["content"]["formats"][0]["original_term_de"] = "Ja/Nein"
    assert any("hash mismatch" in p for p in ii.check_integrity(bad))
    bad = copy.deepcopy(e) | {"verified_transcript": True}
    assert any("verified" in p for p in ii.check_integrity(bad))
    bad = copy.deepcopy(e) | {"historical_use": "allowed"}
    assert any("historical use" in p for p in ii.check_integrity(bad))


def test_payload_block_states_status_and_use(tmp_path):
    e = ii.record(_settings(tmp_path), _spec())
    b = ii.payload_block([e])
    assert b["records"][0]["record_id"] == e["material_id"] and b["records"][0]["verified_transcript"] is False
    assert "never used for historical rows or backtests" in b["use"] and "not documentary" in b["status"]


def test_historical_and_evaluation_code_never_reads_instructor_information():
    src = PROJECT_ROOT / "src" / "exampredict"
    for pkg in ("features", "evaluation", "baselines", "ml", "autoannotate"):
        for f in (src / pkg).rglob("*.py"):
            assert "instructor_info" not in f.read_text("utf-8"), f
    for f in ("annotation.py", "annotation_sources.py", "lecture_notes.py"):
        assert "instructor_info" not in (src / f).read_text("utf-8"), f


# =============================================================================== confirmed scope
CONFIRMED = {"scope": {"confirmed": True, "confirmed_scenario": "la_excluded", "excluded_topics": ["LA"],
                       "conditional_topics": [],
                       "confirmation": {"source": "owner_reported_lecturer_statement", "record": "I-abc",
                                        "relayed_on": "2026-12-11", "stated_on": None,
                                        "documentary_evidence": False},
                       "lecture_units": {"included": list(range(1, 19)), "excluded": [19]}},
             "scope_scenarios": {"la_covered_only": {}, "la_excluded": {}, "la_conditional": {}}}
UNCONFIRMED = {"scope": {"confirmed": False}, "scope_scenarios": {"la_covered_only": {}, "la_excluded": {}}}


def test_readiness_rejects_a_scenario_that_contradicts_the_confirmed_scope():
    from exampredict.readiness import scope_condition

    assert scope_condition(CONFIRMED, None)["ok"]
    ok = scope_condition(CONFIRMED, "la_excluded")
    assert ok["ok"] and "owner_reported_lecturer_statement" in ok["detail"]
    bad = scope_condition(CONFIRMED, "la_covered_only")
    assert not bad["ok"] and "contradicts" in bad["detail"]
    broken = copy.deepcopy(CONFIRMED)
    broken["scope"]["confirmed_scenario"] = "la_everything"
    assert not scope_condition(broken, None)["ok"]


def test_predict_scenarios_assumptions_and_scope_block():
    from exampredict import predict

    assert predict.default_scenarios(CONFIRMED) == ("la_excluded",)
    assert predict.default_scenarios(UNCONFIRMED) == predict.SCENARIOS
    broken = copy.deepcopy(CONFIRMED)
    broken["scope"]["confirmed_scenario"] = "la_conditional"
    with pytest.raises(predict.PredictError):
        predict.default_scenarios(broken)
    assert predict.assumptions(UNCONFIRMED) == predict.ASSUMPTIONS
    a = predict.assumptions(CONFIRMED)
    assert predict.SCOPE_UNCONFIRMED not in a and len(a) == len(predict.ASSUMPTIONS)
    sent = next(x for x in a if "scope is confirmed" in x)
    assert "documentary evidence: False" in sent and "statement date unknown" in sent and "1-18" in sent
    blk = predict.scope_block(CONFIRMED)
    assert blk["confirmed"] is True and blk["excluded_topics"] == ["LA"]
    assert predict.scope_block(UNCONFIRMED)["confirmed"] is False


def test_workflow_dataset_scenario_follows_the_confirmed_scope():
    from exampredict.workflow import default_scenario

    assert default_scenario(CONFIRMED) == "la_excluded"
    assert default_scenario(UNCONFIRMED) == "la_conditional"


def test_group_report_instructor_section():
    from exampredict.predict_report import instructor_section

    assert instructor_section({}) == []                          # payloads frozen before Phase 7.6 are unchanged
    pay = {"scope": {k: v for k, v in CONFIRMED["scope"].items()},
           "instructor_information": {"records": [{"formats": FORMATS, "format_combination": "unknown"}]}}
    pay["scope"]["confirmed"] = True
    txt = "\n".join(instructor_section(pay))
    assert "„geführter Beweis“" in txt and "Beispiel mit Lücken" in txt
    assert "kein verifiziertes Protokoll" in txt and "keine** Zahl" in txt and "Backtests" in txt
    assert "Vorlesungseinheiten 1–18" in txt


def test_scenario_label_is_confirmed_only_for_the_confirmed_scenario():
    assert render.scenario_label("la_excluded", CONFIRMED["scope"]).startswith("Umfang: Vorlesungseinheiten 1–18")
    assert render.scenario_label("la_excluded", None) == render.SCENARIO_LABEL["la_excluded"]
    assert render.scenario_label("la_covered_only", CONFIRMED["scope"]) == render.SCENARIO_LABEL["la_covered_only"]


# =============================================================================== generator v3.1
CFG31, _ = planner.load_config(planner.CONFIG_V31)
CFG30, _ = planner.load_config()
REG31, _ = planner.load_yaml(CFG31["registries"]["grammars"])
REG30, _ = planner.load_yaml(CFG30["registries"]["grammars"])
ALLOC = {"ALG": 0.19, "DIV": 0.05, "FUNC": 0.18, "LOGIC": 0.02, "MOD": 0.24, "PERM": 0.08, "POLY": 0.22, "SETS": 0.02}
II_BLOCK = {"records": [{"record_id": "I-synthetic", "formats": FORMATS}]}


def _payload31(alloc: dict | None = None, **extra) -> dict:
    a = dict(alloc or ALLOC)
    tot = sum(a.values())
    return {"scenario": {"id": "la_excluded"}, "variant_output": {"blueprint_allocation": {k: v / tot for k, v in a.items()}},
            "instructor_information": II_BLOCK} | extra


@functools.lru_cache(maxsize=None)
def _assembled31(seed: int):
    return planner.assemble(_payload31(), CFG31, "la_excluded", seed, profile_mod.load())


def _fresh31(seed: int):
    tasks, rec = _assembled31(seed)
    return copy.deepcopy(tasks), copy.deepcopy(rec)


def _task31(grammar: str, seed: int = 0):
    return next(t for t in _fresh31(seed)[0] if t.grammar == grammar)


def _item(t, part):
    return next(i for i in t.items if i.data.get("part") == part)


def test_v31_config_is_v3_plus_registries_and_predeclares_exactly_demo7():
    assert CFG31["generator_version"] == 3 and CFG31["generator_release"] == "3.1"
    for k in ("exam", "budget", "evidence", "true_false", "proof", "linear_algebra", "workload", "originality",
              "render", "style"):
        assert CFG31[k] == CFG30[k], k                                       # policies copied, not changed
    # demo7 plus its same-seed regeneration demo7r1 as a reproducibility check; no other seed
    assert CFG31["final_exams"] == [{"label": "demo7", "scenario": "la_excluded", "variant": "C", "seed": 3103},
                                    {"label": "demo7r1", "scenario": "la_excluded", "variant": "C", "seed": 3103,
                                     "supersedes": "demo7"}]
    assert {fe["label"] for fe in CFG30["final_exams"]} == {"demo5", "demo6", "demo6r1"}   # v3 config untouched
    assert CFG30["registries"]["grammars"].endswith("grammars_v1.yaml")


def test_grammars_v2_change_exactly_two_parts_and_methods_exist():
    g1, g2 = REG30["grammars"], REG31["grammars"]
    assert set(g1) == set(g2)
    changed = {(gid, i) for gid in g1 for i, (a, b) in enumerate(zip(g1[gid]["parts"], g2[gid]["parts"])) if a != b}
    assert changed == {("poly_division_zp", 4), ("euclid_congruence", 3)}
    assert g2["poly_division_zp"]["parts"][4]["id"] == "remainder_critique"
    assert g2["euclid_congruence"]["parts"][3]["id"] == "parameter"
    assert not any(p.get("optional") for p in g2["poly_division_zp"]["parts"] + g2["euclid_congruence"]["parts"])
    for k in ("true_false", "proof_critique"):
        assert REG31[k] == REG30[k]
    m1, _ = planner.load_yaml(CFG30["registries"]["methods"])
    m2, _ = planner.load_yaml(CFG31["registries"]["methods"])
    assert {k: v for k, v in m2["methods"].items() if k in m1["methods"]} == m1["methods"]
    assert set(m2["methods"]) - set(m1["methods"]) == {"mod.parameter_case_analysis", "poly.remainder_condition",
                                                       "assess.error_finding"}
    used = {m for g in g2.values() for p in g["parts"] for m in p["methods"]}
    assert used <= set(m2["methods"])


def test_format_registry_keeps_kinds_apart_and_marks_the_interpretation():
    freg, _ = planner.load_yaml(CFG31["registries"]["instructor_formats"])
    assert set(freg["formats"]) == set(ii.FORMAT_KINDS) and freg["requires_instructor_information"] is True
    for kind, f in freg["formats"].items():
        assert f["historical"]["frequency"] and f["current"] and f["interpretation"] and f["realization"], kind
    proof = freg["formats"]["proof_with_given_steps"]
    assert proof["original_term_de"] == "geführter Beweis" and "NOT established" in proof["interpretation"]
    assert freg["formats"]["parameter_question"]["historical"]["frequency"].startswith("0 of 6")


@pytest.mark.parametrize("seed", range(12))
def test_v31_exams_realise_every_format_within_the_caps_and_pass_all_gates(seed):
    tasks, rec = _fresh31(seed)
    res = gates.run_all(tasks, rec, CFG31, "la_excluded", REG31["grammars"], payload=_payload31())
    assert {k: v["problems"] for k, v in res.items() if v["problems"]} == {}
    f = res["instructor_formats"]["formats"]
    assert f["parameter_question"]["page2_points"] <= 6 and f["error_finding"]["page2_points"] <= 4
    assert f["_summary"]["page2_format_points"] <= 10
    parts = {i.data.get("part") for t in tasks for i in t.items}
    assert {"parameter", "remainder_critique"} <= parts and not {"roots", "several"} & parts


def test_v3_plans_never_contain_the_v31_parts():
    from tests.unit.test_phase75_generator import _assembled

    for sc in ("la_covered_only", "la_excluded"):
        for s in range(6):
            parts = {i.data.get("part") for t in _assembled(sc, s)[0] for i in t.items}
            assert not {"parameter", "remainder_critique"} & parts
            assert all("critique" not in t.data and "parameter_values" not in t.data for t in _assembled(sc, s)[0])


def test_format_gate_negative_cases():
    tasks, rec = _fresh31(1)
    probs, _ = gates.instructor_format_problems(tasks, CFG31, {"instructor_information": {}})
    assert probs == ["the frozen prediction carries no owner-reported instructor information"]
    renamed = copy.deepcopy(II_BLOCK)
    renamed["records"][0]["formats"][3]["original_term_de"] = "Beweis"
    probs, _ = gates.instructor_format_problems(tasks, CFG31, {"instructor_information": renamed})
    assert any("differs from the registry" in p for p in probs)
    unknown = copy.deepcopy(II_BLOCK)
    unknown["records"][0]["formats"].append({"kind": "oral_exam", "original_term_de": "mündlich"})
    probs, _ = gates.instructor_format_problems(tasks, CFG31, {"instructor_information": unknown})
    assert any("without a registered realisation" in p for p in probs)
    t = copy.deepcopy(tasks)
    for task in t:                                              # parameter part not realised any more
        for i in task.items:
            i.methods = [m for m in i.methods if m != "mod.parameter_case_analysis"]
    probs, _ = gates.instructor_format_problems(t, CFG31, {"instructor_information": II_BLOCK})
    assert "parameter_question: not realised in the exam" in probs
    t = copy.deepcopy(tasks)
    _item(next(x for x in t if x.grammar == "euclid_congruence"), "parameter").points = 9
    probs, _ = gates.instructor_format_problems(t, CFG31, {"instructor_information": II_BLOCK})
    assert any("parameter_question: 9 page-2 points > cap 6" in p for p in probs)
    t = copy.deepcopy(tasks)
    t[-1].data["proof"]["steps"] = t[-1].data["proof"]["steps"][:3]
    probs, _ = gates.instructor_format_problems(t, CFG31, {"instructor_information": II_BLOCK})
    assert any("prints fewer than" in p for p in probs)


def test_parameter_part_is_correct_and_reveals_nothing_on_the_exam():
    t = _task31("euclid_congruence")
    d, it = t.data, _item(t, "parameter")
    assert d["parameter_values"] == [s for s in range(d["m"]) if s % d["t"] == 0] and d["d"] % d["t"] == 0
    assert "Parameter" in it.text and r"\odot" in it.text and f"$s = {d['d']}$" in it.text
    assert all(f"[{s}]" not in it.text for s in d["solutions"])
    assert checks.validate_task(t) == []


def test_error_finding_part_is_symbolic_and_correct():
    t = _task31("poly_division_zp")
    d, it = t.data, _item(t, "remainder_critique")
    assert "assess.error_finding" in it.methods and it.depends_on
    assert r"\tilde q(X) := q(X) - " in it.text and "nicht eindeutig" in it.text
    q_tuple = "(" + ", ".join(map(str, d["q"])) + ")"
    assert q_tuple not in it.text                                  # the division result is not revealed
    assert checks.validate_task(t) == []


def _set(path, value):
    def f(t):
        obj = t.data
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value(t) if callable(value) else value
    return f


def _answer(part, old, new):
    def f(t):
        it = _item(t, part)
        o, n = old(t), new(t)
        assert o in it.answer, (part, o)
        it.answer = it.answer.replace(o, n)
    return f


MUTATIONS31 = [
    ("parameter_values", "euclid_congruence", _set(["parameter_values"], lambda t: t.data["parameter_values"][:-1])),
    ("parameter_values_shifted", "euclid_congruence", _set(["parameter_values"],
                                                             lambda t: [v + 1 for v in t.data["parameter_values"]])),
    ("parameter_count", "euclid_congruence", _set(["parameter_count"], lambda t: t.data["parameter_count"] + 1)),
    ("parameter_example_unsolvable", "euclid_congruence", lambda t: t.data.update(
        d=t.data["d"] + 1, solutions=[x for x in range(t.data["m"]) if (t.data["k"] * x - t.data["d"] - 1) %
                                      t.data["m"] == 0])),
    ("parameter_text_count", "euclid_congruence", _answer(
        "parameter", lambda t: f"genau ${t.data['t']}$ Lösungen in", lambda t: f"genau ${t.data['t'] + 1}$ Lösungen in")),
    ("parameter_text_range", "euclid_congruence", _answer(
        "parameter", lambda t: f"\\dots, {t.data['m'] - t.data['t']}\\}}$", lambda t: f"\\dots, {t.data['m']}\\}}$")),
    ("critique_zero", "poly_division_zp", _set(["critique", "c"], 0)),
    ("critique_r_tilde", "poly_division_zp", lambda t: t.data["critique"]["r_tilde"].__setitem__(
        0, (t.data["critique"]["r_tilde"][0] + 1) % t.data["p"])),
    ("critique_degree_text", "poly_division_zp", _answer(
        "remainder_critique", lambda t: r"\deg(\tilde r) = 2 = \deg(m)", lambda t: r"\deg(\tilde r) = 1 < \deg(m)")),
    ("critique_verdict_text", "poly_division_zp", _answer(
        "remainder_critique", lambda t: "Die Folgerung ist falsch", lambda t: "Die Folgerung ist richtig")),
    ("critique_lead_text", "poly_division_zp", _answer(
        "remainder_critique", lambda t: f"= {(t.data['critique']['c'] * t.data['m'][0]) % t.data['p']}$ in ",
        lambda t: f"= {(t.data['critique']['c'] * t.data['m'][0] + 1) % t.data['p']}$ in ")),
]


@pytest.mark.parametrize("mid,grammar,mutate", MUTATIONS31, ids=[m[0] for m in MUTATIONS31])
def test_v31_mutation_is_detected(mid, grammar, mutate):
    t = _task31(grammar)
    assert checks.validate_task(t) == []
    mutate(t)
    assert checks.validate_task(t), f"surviving mutant {mid}"


def test_marking_texts_never_contain_a_raw_tex_tie():
    tasks, _ = _fresh31(4)
    assert gates.marking_problems(tasks) == []
    assert all("~" not in c for t in tasks for i in t.items for c, _ in i.marking)
    it = next(i for t in tasks for i in t.items if i.data.get("part") == "remainder_critique")
    it.marking = [(c + " deg r~", p) for c, p in it.marking]        # regression case: LaTeX swallowed the '~'
    assert any("raw '~'" in m for m in gates.marking_problems(tasks))


def test_v31_notation_and_question_solution_agreement():
    from exampredict.generator.v3 import build as v3build, notation

    tasks, rec = _fresh31(2)
    assert {k: v for k, v in notation.lint(tasks).items() if v} == {}
    P = profile_mod.load()
    mock = render.mock_exam(tasks, rec["page_plan"], CFG31, P, ())
    sol = render.solutions(tasks, rec["page_plan"], CFG31, P, "la_excluded", (), scope=CONFIRMED["scope"])
    assert v3build.agreement_problems(tasks, mock, sol, ()) == []
    assert "Vorlesungseinheiten 1–18" in sol
    for part in ("parameter", "remainder_critique"):
        it = next(i for t in tasks for i in t.items if i.data.get("part") == part)
        assert it.answer not in mock and it.answer in sol


def test_v31_report_section_separates_the_kinds_of_information():
    tasks, rec = _fresh31(3)
    pay = _payload31(scope=CONFIRMED["scope"],
                     instructor_information={"records": [{"record_id": "I-synthetic", "source":
                                                          "owner_reported_lecturer_statement", "relayed_on":
                                                          "2026-12-11", "stated_on": None, "formats": FORMATS}]})
    res = gates.run_all(tasks, rec, CFG31, "la_excluded", REG31["grammars"], payload=pay)
    txt = "\n".join(render.instructor_section({"payload": pay, "cfg": CFG31, "tasks": tasks, "gates": res}))
    for needle in ("2a. Hinweise zur Klausur", "Datum der Aussage unbekannt", "kein verifiziertes Protokoll",
                   "Historisch:", "Aktueller Kurs:", "Umsetzung hier:", "„geführter Beweis“",
                   "NOT established", "kein Format erhält zusätzliches Themengewicht"):
        assert needle in txt, needle


def test_instructor_input_file_is_not_tracked():
    import subprocess

    tracked = subprocess.run(["git", "ls-files", "data"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout
    assert "instructor_information" not in tracked
    assert json.dumps(yaml.safe_load((PROJECT_ROOT / "config" / "generator" / "v3" / "instructor_formats_v1.yaml")
                                     .read_text("utf-8")))                # parses; holds references only
