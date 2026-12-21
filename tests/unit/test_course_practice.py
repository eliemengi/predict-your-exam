"""PYE P2 practice pipeline: G1 records, scoped practice target, emphasis views, planning/freeze, originality,
task families (determinism, independent checks, mutations), leak and PDF gates. Synthetic data only."""
from __future__ import annotations

import copy
import json
import random
import re

import pytest

from exampredict.capabilities import fa_verify as V
from exampredict.capabilities.families import FAMILIES
from exampredict.capabilities.tasks import GenerationError, Notation, rng_for
from exampredict.course.practice import blueprint as bp_mod
from exampredict.course.practice import emphasis, exam, g1, gates, originality, scope
from exampredict.course.practice.texdoc import RenderError, compile_pdf, find_tectonic, safety_problems, write_new
from exampredict.course.registry import Registry
from exampredict.course.store import StoreError, Workspace

NT = Notation()


# --------------------------------------------------------------------------- helpers
def _course(tmp_path):
    ws = Workspace(tmp_path / "ws")
    reg = Registry(ws)
    pid = reg.create_profile("Synthetic")
    return reg.create_course(pid, "Synthetic Automata Course")


VOCAB = {"Q1_history": ["confirm", "reject"], "Q2_scope": ["part_a", "part_b", "conditional"], "Q3_note": None}


def _decisions(**over):
    d = {k: {"value": (v[0] if v else "unknown"), "basis": "owner_supplied"} for k, v in VOCAB.items()}
    d.update(over)
    return d


def _template(ctx, run_id="run_000000000000"):
    p = ctx.sub("review", "g1", run_id, g1.TEMPLATE_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("schema: pye_g1_decisions\nversion: 1\ndecided_by: null\n"
                 "decisions: {Q1_history: null, Q2_scope: null, Q3_note: null}\n", encoding="utf-8")
    return run_id


def _rec(ctx, run, **kw):
    return g1.build(ctx, run, kw.pop("decisions", _decisions()), vocabulary=VOCAB, source=SRC,
                    recorded_by="agent on instruction", **kw)


SRC = {"kind": "owner_instruction", "title": "synthetic"}


# --------------------------------------------------------------------------- G1 records
def test_g1_record_is_append_only_and_never_signs(tmp_path):
    ctx = _course(tmp_path)
    run = _template(ctx)
    rec = _rec(ctx, run)
    assert rec["signature"] is None and rec["decided_by"] == "owner_via_instruction"
    assert rec["template"]["modified"] is False and rec["template"]["left_blank"] is True
    p = g1.write(ctx, rec)
    assert g1.write(ctx, rec) == p                      # identical content: no second file
    assert g1.latest(ctx, run)["record_hash"] == Workspace.read_json(p)["record_hash"]
    tampered = Workspace.read_json(p)
    tampered["decisions"]["Q1_history"]["value"] = "reject"
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(g1.G1Error):
        g1.load_all(ctx, run)


def test_g1_validation_rejects_forgery_and_bad_values(tmp_path):
    ctx = _course(tmp_path)
    run = _template(ctx)
    rec = _rec(ctx, run)
    for mutate in (lambda r: r.__setitem__("signature", "X"),
                   lambda r: r.__setitem__("decided_by", "Max Mustermann"),
                   lambda r: r["decisions"].pop("Q3_note"),
                   lambda r: r["decisions"].__setitem__("Q9_extra", {"value": "x", "basis": "owner_supplied"}),
                   lambda r: r["decisions"]["Q2_scope"].__setitem__("value", "maybe"),
                   lambda r: r["decisions"]["Q1_history"].__setitem__("basis", "guess"),
                   lambda r: r["template"].__setitem__("modified", True),
                   lambda r: r["decisions"]["Q2_scope"].__setitem__(
                       "delegated", {"x": {"basis": "owner_supplied", "value": 1}})):
        bad = copy.deepcopy(rec)
        mutate(bad)
        assert g1.validate(bad)


def test_g1_detects_template_edit(tmp_path):
    ctx = _course(tmp_path)
    run = _template(ctx)
    rec = _rec(ctx, run)
    assert g1.template_unmodified(ctx, rec)
    p = ctx.sub("review", "g1", run, g1.TEMPLATE_FILE)
    p.write_text(p.read_text(encoding="utf-8") + "decided_by: someone\n", encoding="utf-8")
    assert not g1.template_unmodified(ctx, rec)


# --------------------------------------------------------------------------- scope
TAX = {"topics": [{"code": c, "name": c, "script_refs": [s]} for c, s in
                  (("T.A", "1"), ("T.B", "2.1"), ("T.C", "2.2"), ("T.X", "3"))]}


def _units():
    u = {}
    for n in range(1, 5):
        for t in (1, 2):
            ref = f"sheet:{n}.{t}"
            u[ref] = {"ref": ref, "source_id": f"s{n}", "kind": "exercise_sheet", "container": n, "task": str(t),
                      "text_sha256": f"h{n}{t}", "points": None}
    u["mock.t1"] = {"ref": "mock.t1", "source_id": "m", "kind": "practice_exam", "container": None, "task": "1",
                    "text_sha256": "m1", "points": None}
    return u


TT = {"items": [{"ref": "sheet:1.1", "topics": ["T.A"]}, {"ref": "sheet:1.2", "topics": ["T.A", "T.B"]},
                {"ref": "sheet:2.1", "topics": ["T.B", "T.X"]}, {"ref": "sheet:2.2", "topics": ["T.X"]},
                {"ref": "sheet:3.1", "topics": ["T.C"]}, {"ref": "sheet:3.2", "topics": ["T.C"]},
                {"ref": "sheet:4.1", "topics": ["T.X"]}, {"ref": "sheet:4.2", "topics": ["T.C"]},
                {"ref": "mock.t1", "topics": ["T.C"]}]}


def _ledger(cutoff=3, **over):
    led = {"schema": "pye_practice_scope", "version": 1,
           "practice_target": {"id": "t", "kind": "exercise_sheet_max", "value": cutoff, "official": False,
                               "provenance": "owner_statement"},
           "reattributions": [], "excluded_topics": [{"topic": "T.X", "reason": "later chapter", "citations": ["c"]}],
           "method_topics": {"m1": "T.A"}, "format_reference": {"in_scope_tasks": ["mock.t1"]}}
    led.update(over)
    return led


def test_scope_cutoff_is_computed_from_sheet_numbers():
    res = scope.resolve_core("c", _ledger(cutoff=3), TAX, TT, _units(), {})
    st = {u["ref"]: u["status"] for u in res["units"]}
    assert st["sheet:4.2"] == "after_cutoff" and st["sheet:4.1"] == "after_cutoff"
    assert st["sheet:2.2"] == "excluded_topic_only" and st["sheet:2.1"] == "eligible"
    assert st["mock.t1"] == "format_reference"
    assert "T.X" not in res["topics_in_scope"] and res["topics_in_scope"] == ["T.A", "T.B", "T.C"]
    res2 = scope.resolve_core("c", _ledger(cutoff=2), TAX, TT, _units(), {})
    assert "T.C" not in res2["topics_in_scope"] and res2["topics_only_after_cutoff"] == ["T.C"]


def test_scope_requires_unofficial_target_and_lineage_matching_reattribution():
    with pytest.raises(scope.ScopeError):
        scope.resolve_core("c", _ledger(practice_target={"id": "t", "kind": "exercise_sheet_max", "value": 3,
                                                         "official": True, "provenance": "x"}), TAX, TT, _units(), {})
    good = {"ref": "sheet:2.1", "from": ["T.B", "T.X"], "to": ["T.B"], "rationale": "r", "citations": ["c"]}
    res = scope.resolve_core("c", _ledger(reattributions=[good]), TAX, TT, _units(), {})
    u = next(x for x in res["units"] if x["ref"] == "sheet:2.1")
    assert u["topics"] == ["T.B"] and u["reattributed"]
    stale = dict(good, **{"from": ["T.B"]})
    with pytest.raises(scope.ScopeError):
        scope.resolve_core("c", _ledger(reattributions=[stale]), TAX, TT, _units(), {})


def test_scope_hash_changes_with_source_text():
    a = scope.resolve_core("c", _ledger(), TAX, TT, _units(), {})
    u = _units()
    u["sheet:1.1"]["text_sha256"] = "changed"
    b = scope.resolve_core("c", _ledger(), TAX, TT, u, {})
    assert a["scope_hash"] != b["scope_hash"]


# --------------------------------------------------------------------------- emphasis
def test_emphasis_notes_only_reinforce_and_missing_is_not_negative():
    res = scope.resolve_core("c", _ledger(), TAX, TT, _units(), {})
    base = emphasis.compute_core(res, {"groups": {}, "excluded_items": {}, "documents": 0, "cited_sections": []})
    withn = emphasis.compute_core(res, {"groups": {"T.C": 50}, "excluded_items": {}, "documents": 1,
                                        "cited_sections": ["2.2"]})
    rb = {r["topic"]: r for r in base["rows"]}
    rn = {r["topic"]: r for r in withn["rows"]}
    assert all(r["note_factor"] == 1.0 for r in rb.values())
    assert rn["T.C"]["note_factor"] == pytest.approx(1.25)          # bounded: beta * min(1, g/G)
    assert all(r["note_factor"] >= 1.0 for r in rn.values())
    assert rn["T.A"]["notes_status"] == "not_covered_missing"
    for e in (base, withn):
        assert sum(r["share_baseline"] for r in e["rows"]) == pytest.approx(1.0)
        assert sum(r["share_notes"] for r in e["rows"]) == pytest.approx(1.0)
    assert rn["T.C"]["mock_factor"] > 1.0 and rn["T.A"]["mock_factor"] == 1.0
    assert "probab" not in json.dumps(withn["terms"]).lower()



def test_emphasis_history_view_is_optional_and_mixes_in_scope_only():
    res = scope.resolve_core("c", _ledger(), TAX, TT, _units(), {})
    ng = {"groups": {"T.C": 50}, "excluded_items": {}, "documents": 1, "cited_sections": ["2.2"]}
    plain = emphasis.compute_core(res, ng)
    assert "history" not in plain and all("share_history" not in r for r in plain["rows"])
    assert emphasis.compute_core(res, ng)["emphasis_hash"] == plain["emphasis_hash"]
    topics = list(res["topics_in_scope"])
    prof = {topics[0]: 0.6, "OUT.OF.SCOPE": 0.4}
    h = {"profile": prof, "weight": 0.75, "file": "h.json", "sha256": "h" * 64, "label": "synthetic"}
    withh = emphasis.compute_core(res, ng, history=h)
    rows = {r["topic"]: r for r in withh["rows"]}
    assert withh["history"]["dropped_out_of_scope_mass"] == pytest.approx(0.4)
    assert rows[topics[0]]["share_history_profile"] == pytest.approx(1.0)
    assert sum(r["share_history"] for r in rows.values()) == pytest.approx(1.0)
    for r in rows.values():
        assert r["share_history"] == pytest.approx(0.75 * r["share_history_profile"] + 0.25 * r["share_notes"])
        assert r["share_notes"] == pytest.approx({x["topic"]: x for x in plain["rows"]}[r["topic"]]["share_notes"])
    assert withh["emphasis_hash"] != plain["emphasis_hash"]
    assert "probab" not in withh["disclaimer"].replace("not a probability", "")
    with pytest.raises(ValueError):
        emphasis.compute_core(res, ng, history=dict(h, profile={"OUT.OF.SCOPE": 1.0}))
    with pytest.raises(ValueError):
        emphasis.compute_core(res, ng, history=dict(h, weight=1.2))

# --------------------------------------------------------------------------- planning and freezing
DESIGN = {"schema": "pye_practice_design", "version": 1, "is_exam_fact": False, "exams": 2, "total_points": 60,
          "tasks": {"min": 4, "max": 7}, "point_scaling": {"min": 0.75, "max": 1.5},
          "family_reuse_across_exams": False, "primary_view": "notes", "reference_tasks": 3,
          "required_groups": [["pumping_proof", "myhill_nerode_proof"], ["nfa_chain", "grammar_to_dfa", "dfa_design"]],
          "seeds": {"exam1": [1], "exam2": [2]}}
MT = {m: t for m, t in (
    ("nfa_nondeterminism", "R.N"), ("nfa_membership", "R.N"), ("subset_construction", "R.N"),
    ("dfa_to_regular_grammar", "R.G"), ("regular_grammar_to_nfa", "R.G"), ("grammar_derivation", "R.G"),
    ("chomsky_type", "R.G"), ("regex_construct", "R.R"), ("regex_simplify", "R.R"), ("dfa_construct", "R.D"),
    ("language_words", "F.L"), ("dfa_minimize_table", "R.M"), ("dfa_minimize_quotient", "R.M"),
    ("myhill_nerode_classes", "R.Y"), ("pumping_lemma_proof", "R.P"), ("myhill_nerode_proof", "R.Y"),
    ("truth_table_equivalence", "F.O"), ("relation_properties", "F.E"), ("equivalence_closure", "F.E"),
    ("set_operations", "F.S"), ("cartesian_product", "F.S"), ("power_set", "F.S"),
    ("language_concatenation", "F.L"), ("kleene_plus", "F.L"), ("landau_simplify", "F.A"), ("landau_order", "F.A"),
    ("rl_inequivalent_words", "R.Y"), ("rl_equivalent_words", "R.Y"))}


def test_planner_is_deterministic_disjoint_and_respects_design():
    topics = sorted(set(MT.values()))
    target = {t: 1 / len(topics) for t in topics}
    a = bp_mod.plan_exams(DESIGN, target, MT)
    b = bp_mod.plan_exams(DESIGN, dict(reversed(list(target.items()))), MT)
    assert a == b
    fams = [{f["family"] for f in e["families"]} for e in a["exams"]]
    assert not fams[0] & fams[1]
    for e, fs in zip(a["exams"], fams):
        assert sum(f["points"] for f in e["families"]) == 60
        assert 4 <= len(fs) <= 7
        assert all(fs & set(g) for g in DESIGN["required_groups"])
        assert sum(e["topic_shares"].values()) == pytest.approx(1.0)
    assert not bp_mod.validate_design(DESIGN)
    assert bp_mod.validate_design(dict(DESIGN, is_exam_fact=True))


def test_blueprint_freeze_is_immutable_and_refuses_dirty_code(tmp_path, monkeypatch):
    ctx = _course(tmp_path)
    topics = sorted(set(MT.values()))
    plan = {"plan_hash": "p" * 64, "primary_view": "notes", "scope_hash": "s" * 64, "emphasis_hash": "e" * 64,
            "design_sha256": "d" * 64,
            "plan": bp_mod.plan_exams(DESIGN, {t: 1 / len(topics) for t in topics}, MT)}
    monkeypatch.setattr(bp_mod, "git_state", lambda root: {"commit": "c" * 40, "src_dirty": False})
    kw = dict(design=DESIGN, corpus_sha256="k" * 64, g1_record_hash="g" * 64, lineage={}, code_root=tmp_path)
    p1, bp1 = bp_mod.freeze(ctx, plan, 0, **kw)
    p2, bp2 = bp_mod.freeze(ctx, plan, 0, **kw)
    assert p1 == p2 and bp1["blueprint_id"] == bp2["blueprint_id"] and bp1["seeds"] == [1]
    assert bp_mod.load_blueprint(ctx, bp1["blueprint_id"])["families"] == plan["plan"]["exams"][0]["families"]
    raw = Workspace.read_json(p1)
    raw["seeds"] = [99]
    p1.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.load_blueprint(ctx, bp1["blueprint_id"])
    monkeypatch.setattr(bp_mod, "git_state", lambda root: {"commit": "c" * 40, "src_dirty": True})
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.freeze(ctx, plan, 1, **kw)
    assert bp1["exam_number"] == 1
    monkeypatch.setattr(bp_mod, "git_state", lambda root: {"commit": "c" * 40, "src_dirty": False})
    numbered = dict(DESIGN, layout="compact", exam_numbers={"exam1": 3, "exam2": 4})
    _, bp3 = bp_mod.freeze(ctx, plan, 1, **dict(kw, design=numbered))
    assert bp3["exam_number"] == 4 and bp3["design"]["layout"] == "compact"


def test_design_layout_and_exam_numbers_are_validated():
    assert not bp_mod.validate_design(dict(DESIGN, layout="compact", exam_numbers={"exam1": 3, "exam2": 4}))
    assert bp_mod.validate_design(dict(DESIGN, layout="poster"))
    assert bp_mod.validate_design(dict(DESIGN, exam_numbers={"exam1": 3, "exam2": 3}))
    assert bp_mod.validate_design(dict(DESIGN, exam_numbers={"exam1": 3}))



def test_design_history_and_corpus_fields_are_validated():
    hp = {"file": "history_profile_v1.json", "sha256": "a" * 64, "weight": 0.75}
    assert not bp_mod.validate_design(dict(DESIGN, primary_view="history", history_profile=hp,
                                           corpus="corpus_v2.yaml"))
    assert bp_mod.validate_design(dict(DESIGN, primary_view="history"))
    assert bp_mod.validate_design(dict(DESIGN, history_profile=dict(hp, weight=1.5)))
    assert bp_mod.validate_design(dict(DESIGN, history_profile={"file": "x.json"}))
    assert bp_mod.validate_design(dict(DESIGN, corpus="../corpus_v1.yaml"))


def _write_yaml(path, data):
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def test_design_and_history_inputs_are_selected_by_checksum(tmp_path):
    from exampredict.course.store import sha256_file
    ctx = _course(tmp_path)
    d1, d2 = dict(DESIGN), dict(DESIGN, exams=1, seeds={"exam1": [7]}, corpus="corpus_v2.yaml")
    p1, p2 = ctx.sub("practice", "design", "design_v1.yaml"), ctx.sub("practice", "design", "design_v2.yaml")
    _write_yaml(p1, d1)
    _write_yaml(p2, d2)
    assert bp_mod.latest_design(ctx)[1] == p2
    assert bp_mod.design_by_sha(ctx, sha256_file(p1))[1] == p1          # an older design stays buildable
    assert bp_mod.design_by_file(ctx, "design_v2.yaml", sha256_file(p2))[0]["seeds"] == {"exam1": [7]}
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.design_by_file(ctx, "design_v2.yaml", "0" * 64)
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.design_by_file(ctx, "../design_v2.yaml", sha256_file(p2))
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.design_by_sha(ctx, "0" * 64)
    assert bp_mod.corpus_path(ctx, d1).name == "corpus_v1.yaml"
    assert bp_mod.corpus_path(ctx, d2).name == "corpus_v2.yaml"
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.corpus_path(ctx, {"corpus": "other.yaml"})
    assert bp_mod.history_input(ctx, d1) is None
    hp = ctx.sub("practice", "inputs", "history_profile_v1.json")
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps({"profile": {"T.A": 1.0}, "label": "synthetic", "basis": "test"}), encoding="utf-8")
    ok = {"file": hp.name, "sha256": sha256_file(hp), "weight": 0.5}
    got = bp_mod.history_input(ctx, {"history_profile": ok})
    assert got["profile"] == {"T.A": 1.0} and got["weight"] == 0.5 and got["label"] == "synthetic"
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.history_input(ctx, {"history_profile": dict(ok, sha256="0" * 64)})
    with pytest.raises(bp_mod.BlueprintError):
        bp_mod.history_input(ctx, {"history_profile": dict(ok, file="../x.json")})

def test_write_new_never_overwrites(tmp_path):
    p = tmp_path / "x.pdf"
    write_new(p, b"a")
    with pytest.raises(FileExistsError):
        write_new(p, b"b")
    assert p.read_bytes() == b"a"


# --------------------------------------------------------------------------- originality
def test_originality_is_invariant_under_renaming():
    corpus = {"schema": "pye_originality_corpus", "version": 1, "entries": [
        {"id": "r1", "refs": ["x"], "kind": "regex", "alphabet": ["0", "1"], "regex": "(0|1)*01"},
        {"id": "l1", "refs": ["x"], "kind": "linear", "family": "count", "alpha": 1, "beta": -3, "gamma": 0, "op": "="},
        {"id": "c1", "refs": ["x"], "kind": "concat", "L1": ["", "a", "ab"], "L2": ["b", "ba"]}]}
    fps = originality.corpus_fingerprints(corpus, [("0", "1"), ("a", "b")])
    renamed = originality.entry_fingerprints({"kind": "regex", "alphabet": ["a", "b"], "regex": "(a|b)*ba"}, [("a", "b")])
    assert renamed & set(fps)                          # same language after swapping and renaming symbols
    swapped = originality.entry_fingerprints({"kind": "linear", "family": "count", "alpha": -3, "beta": 1, "gamma": 0,
                                              "op": "="}, [])
    assert swapped & set(fps)
    assert ("concat", ("", "b", "ba"), ("a", "ab")) in fps
    other = originality.entry_fingerprints({"kind": "regex", "alphabet": ["a", "b"], "regex": "(a|b)*aa"}, [("a", "b")])
    assert not other & set(fps)


def test_instances_avoid_the_corpus_and_report_hits():
    fam = FAMILIES["nfa_chain"]
    ti = fam.build(rng_for(3, "t"), {}, NT, set())
    fps = originality.instance_fingerprints("nfa_chain", ti.semantic)
    hit = originality.check_instance("nfa_chain", ti.semantic, {next(iter(fps)): "corpus-entry"}, {})
    assert not hit["ok"] and hit["corpus_hits"] == ["corpus-entry"]
    again = fam.build(rng_for(3, "t"), {}, NT, set(fps))
    assert not originality.instance_fingerprints("nfa_chain", again.semantic) & fps


# --------------------------------------------------------------------------- families
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_family_determinism_roundtrip_and_independent_check(name):
    fam = FAMILIES[name]
    for seed in (0, 1):
        a = fam.build(rng_for(seed, name), {}, NT, set())
        b = fam.build(rng_for(seed, name), {}, NT, set())
        assert json.dumps(a.to_dict(), sort_keys=True, default=str) == json.dumps(b.to_dict(), sort_keys=True, default=str)
        rt = exam._roundtrip(a)
        v = fam.check(rt)
        assert v["ok"], [c["check"] for c in v["checks"] if not c.get("ok")]
        assert v["level"] == fam.level
        assert {p.method for p in rt.parts} <= set(fam.methods)
        assert all(sum(n for _, n in p.rubric) == p.points for p in rt.parts)


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_family_point_scaling(name):
    fam = FAMILIES[name]
    target = fam.default_points + 2
    ti = fam.build(rng_for(5, name), {"points": target}, NT, set())
    assert ti.points == target and fam.check(exam._roundtrip(ti))["ok"]


def test_families_work_with_another_course_notation():
    nt = Notation(state_prefix="q", alphabet_binary=("x", "y"), alphabet_letters=("c", "d"), true_false=("1", "0"),
                  new_final_name="F")
    for name in ("nfa_chain", "dfa_minimize", "grammar_to_dfa", "dfa_design", "regex_simplify", "logic_equivalence"):
        fam = FAMILIES[name]
        ti = fam.build(rng_for(2, name), {}, nt, set())
        assert fam.check(exam._roundtrip(ti))["ok"], name


def _mutated(name, seed, mutate):
    fam = FAMILIES[name]
    ti = exam._roundtrip(fam.build(rng_for(seed, name), {}, NT, set()))
    mutate(ti.semantic)
    return fam.check(ti)


def _flip_dfa_edge(d):
    q, a, t = d["delta"][0]
    others = [s for s in d["states"] if s != t]
    d["delta"][0] = [q, a, others[0]]


def test_mutations_are_detected():
    assert not _mutated("nfa_chain", 0, lambda s: _flip_dfa_edge(s["dfa"]))["ok"]
    assert not _mutated("nfa_chain", 0, lambda s: s.__setitem__("regex", s["regex"] + "0"))["ok"]
    assert not _mutated("dfa_minimize", 0, lambda s: _flip_dfa_edge(s["min_dfa"]))["ok"]
    assert not _mutated("grammar_to_dfa", 0, lambda s: _flip_dfa_edge(s["dfa"]))["ok"]
    assert not _mutated("dfa_design", 0, lambda s: s.__setitem__("regex", "(" + s["regex"] + ")*"))["ok"]
    assert not _mutated("regex_simplify", 0, lambda s: s["chain"].__setitem__(-1, s["chain"][-1] + "a"))["ok"]
    assert not _mutated("relation_closure", 0, lambda s: s["closure"].pop())["ok"]
    assert not _mutated("pumping_proof", 0, lambda s: s["witness"].__setitem__("t", s["witness"]["t"] + 1))["ok"] or \
        not _mutated("pumping_proof", 0, lambda s: s["language"].__setitem__("op", "="))["ok"]
    assert not _mutated("logic_equivalence", 0,
                        lambda s: s["pairs"][0].__setitem__("equivalent", not s["pairs"][0]["equivalent"]))["ok"]



def _same_state_word(sem, w):
    """Another word that the minimal DFA leads into the same state as ``w`` (an R_L-equivalent word)."""
    from exampredict.capabilities.fa import dfa_from_dict, words as all_words
    m = dfa_from_dict(sem["min_dfa"])
    return next(u for u in all_words(tuple(sem["alphabet"]), 6) if u != w and m.run(u) == m.run(w))


def test_language_chain_mutations_are_detected():
    ti = exam._roundtrip(FAMILIES["language_chain"].build(rng_for(0, "language_chain"), {}, NT, set()))
    s0 = ti.semantic
    assert FAMILIES["language_chain"].check(ti)["ok"]
    other = next(i for i, q in enumerate(s0["inequivalent_states"]) if q != s0["equivalent_state"])

    def failed(mutate):
        res = _mutated("language_chain", 0, mutate)
        return {c["check"] for c in res["checks"] if not c.get("ok")}

    assert failed(lambda s: s["equivalent"].__setitem__(0, s["inequivalent"][other]))
    assert failed(lambda s: s["inequivalent"].__setitem__(1, _same_state_word(s, s["inequivalent"][0])))
    assert failed(lambda s: s["inequivalent"].__setitem__(1, s["inequivalent"][0]))
    assert failed(lambda s: s["grammar"]["productions"].pop())
    assert failed(lambda s: s.__setitem__("regex", "(" + s["regex"] + ")*"))
    assert failed(lambda s: _flip_dfa_edge(s["min_dfa"]))
    assert failed(lambda s: s.__setitem__("epsilon_in_L", not s["epsilon_in_L"]))
    assert failed(lambda s: s.__setitem__("examples_in", s["examples_out"]))


def test_language_chain_avoids_known_languages():
    fam = FAMILIES["language_chain"]
    ti = fam.build(rng_for(1, "language_chain"), {}, NT, set())
    fps = originality.instance_fingerprints("language_chain", ti.semantic)
    assert fps
    again = fam.build(rng_for(1, "language_chain"), {}, NT, set(fps))
    assert not originality.instance_fingerprints("language_chain", again.semantic) & fps

def test_regex_simplify_result_is_minimal_by_exhaustive_search():
    ti = FAMILIES["regex_simplify"].build(rng_for(4, "rs"), {}, NT, set())
    from exampredict.capabilities import fam_regular as FR
    from exampredict.capabilities import regex as RX
    al = tuple(ti.semantic["alphabet"])
    res = RX.parse(ti.semantic["result"], al)
    assert FR._smallest_equivalent_size(res, al, RX.size(res) - 1) is None
    orig = RX.parse(ti.semantic["original"], al)
    assert V.equivalent(V.regex_acceptor(orig, al), V.regex_acceptor(res, al))[0]


def test_generation_error_when_everything_is_avoided():
    class Everything(set):
        def __contains__(self, x):
            return True

        def __and__(self, other):
            return set(other)
    with pytest.raises(GenerationError):
        FAMILIES["language_concat"].build(rng_for(1, "c"), {}, NT, Everything())


# --------------------------------------------------------------------------- gates
def test_automaton_layout_is_layered_left_to_right_and_round_trips():
    import re
    from exampredict.capabilities import render_fa
    states = ["p0", "p1", "p2", "p3"]
    edges = [("p0", "a", "p1"), ("p1", "b", "p2"), ("p2", "a", "p3"), ("p3", "b", "p0"), ("p3", "a", "p3"),
             ("p1", "a", "p0")]
    pic, _ = render_fa.tikz_automaton(states, edges, ["p0"], ["p3"])
    assert pic == render_fa.tikz_automaton(states, edges, ["p0"], ["p3"])[0]
    assert render_fa.check_render(pic, states, edges, ["p0"], ["p3"]) == []
    pos = {nid: (float(x), float(y)) for nid, x, y in re.findall(r"\((n\d+)\) at \(([-\d.]+),([-\d.]+)\)", pic)}
    assert len(set(pos.values())) == len(states)
    assert [pos[f"n{i}"][0] for i in range(4)] == sorted(pos[f"n{i}"][0] for i in range(4))   # chain runs left→right
    assert pos["n0"][0] == min(x for x, _ in pos.values()) and "initial where=left" in pic
    assert "bend left" in pic            # the back edge and the opposite pair are bent, never drawn through states



def test_crossing_edge_labels_leave_the_crossing_and_the_gate_catches_collisions():
    from exampredict.capabilities import render_fa as R
    states = ["z0", "z1", "z2", "z3", "z4"]
    edges = [("z0", "0", "z1"), ("z0", "1", "z4"), ("z1", "0", "z2"), ("z1", "1", "z3"), ("z4", "0", "z2"),
             ("z4", "1", "z3"), ("z2", "0", "z2"), ("z2", "1", "z2"), ("z3", "0", "z3"), ("z3", "1", "z3")]
    pic, drawn = R.tikz_automaton(states, edges, ["z0"], ["z2"])
    assert R.check_render(pic, states, drawn, ["z0"], ["z2"]) == []
    assert "pos=" in pic and R.edges_from_tikz(pic)["edges"] == {
        (f"n{states.index(q)}", a, f"n{states.index(t)}") for q, a, t in edges}
    collided = "\n".join(re.sub(r"node\[[^\]]*\]", "node[inner sep=1pt]", line) for line in pic.splitlines())
    probs = R.label_problems(collided)            # both labels back at the midpoints = at the crossing
    assert any("overlap" in x for x in probs) and any("lies on the edge" in x for x in probs)
    assert R.check_render(collided, states, drawn, ["z0"], ["z2"])


_HEAD = (r"\begin{tikzpicture}[>={Stealth[length=2mm]},shorten >=1pt,auto,thin,every state/.style={draw,"
         r"minimum size=7mm,inner sep=1pt},initial text=,initial distance=5mm]")


def _pic(nodes: list[str], edges: list[str]) -> str:
    return "\n".join([_HEAD, *nodes, *edges, r"\end{tikzpicture}"])


def test_render_gate_catches_edges_through_states_crossed_loops_and_labels_inside_a_lens():
    from exampredict.capabilities import render_fa as R
    row = [rf"\node[state{',initial,initial where=left' if i == 0 else ''}] (n{i}) at ({2.3 * i:.2f},0.00) {{$z_{{{i}}}$}};"
           for i in range(4)]
    straight_back = _pic(row, [r"\path[->] (n3) edge[] node[inner sep=1pt] {$0$} (n0);"])
    assert any("passes through the state n1" in x for x in R.label_problems(straight_back))
    loop_down = _pic(row, [r"\path[->] (n3) edge[bend left=18] node[inner sep=1pt] {$0$} (n0);",
                           r"\path[->] (n1) edge[out=294,in=246,loop] node[inner sep=1pt] {$1$} ();"])
    assert any("crosses the loop" in x for x in R.label_problems(loop_down))
    lens = _pic(row[:2], [r"\path[->] (n0) edge[bend left=18] node[swap,inner sep=1pt] {$1$} (n1);",
                          r"\path[->] (n1) edge[bend left=18] node[swap,inner sep=1pt] {$0$} (n0);"])
    assert any("overlap" in x or "ambiguous" in x for x in R.label_problems(lens))
    outside = lens.replace("swap,", "")           # labels on the outer sides of the lens are fine
    assert R.label_problems(outside) == []


def test_back_edges_are_bent_around_states_and_loops_avoid_edges():
    from exampredict.capabilities import render_fa as R
    states = ["z0", "z1", "z2", "z3", "z4"]
    edges = [("z0", "1", "z1"), ("z0", "0", "z2"), ("z1", "0", "z0"), ("z1", "1", "z4"), ("z2", "0", "z0"),
             ("z2", "1", "z0"), ("z3", "0", "z0"), ("z3", "1", "z0"), ("z4", "1", "z1"), ("z4", "0", "z3"),
             ("z2", "a", "z2")]
    pic, drawn = R.tikz_automaton(states, edges, ["z0"], ["z4"])
    assert R.check_render(pic, states, drawn, ["z0"], ["z4"]) == []
    assert "loop" in pic and "bend" in pic


def test_label_anchor_follows_tikz_auto():
    from exampredict.capabilities import render_fa as R
    w, h = R._box("1")
    right = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0))        # straight, to the right
    assert R._label_centre(right, 0.5, "1", False) == pytest.approx((1.5, h / 2))       # anchor south: above
    assert R._label_centre(right, 0.5, "1", True) == pytest.approx((1.5, -h / 2))       # swap: below
    down_right = ((0.0, 0.0), (1.0, -1.0), (2.0, -2.0), (3.0, -3.0))
    assert R._label_centre(down_right, 0.5, "1", False) == pytest.approx((1.5 + w / 2, -1.5 + h / 2))  # south west
    up = ((0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (0.0, 3.0))
    assert R._label_centre(up, 0.5, "1", False) == pytest.approx((-w / 2, 1.5))         # anchor east: left
    assert R._box("0,1")[0] > R._box("1")[0] and R._box("0,1")[1] > R._box("1")[1]


def test_automaton_families_rarely_fail_the_render_gate():
    """Deterministic seeds: a family whose figures are often illegible would make builds fail; the gate itself
    must never be the reason a figure is accepted."""
    fails = {}
    for name in ("nfa_chain", "dfa_minimize", "grammar_to_dfa", "dfa_design", "language_chain"):
        fam = FAMILIES[name]
        n = 0
        for s in range(8):
            ti = fam.build(rng_for(4242 + s, "render", name), {"points": fam.default_points}, NT, set())
            v = fam.check(ti)
            n += any(not c.get("ok") and c["check"].startswith("drawn") for c in v["checks"])
        fails[name] = n
    assert all(n <= 2 for n in fails.values()), fails


def test_tex_escape_neutralises_the_babel_quote_shorthand():
    from exampredict.course.practice.texdoc import esc
    assert '"' not in esc('Sicht "Stoff bis Blatt 3"') and r"\textquotedbl{}Stoff" in esc('"Stoff')

def test_compact_layout_packs_subtasks_without_answer_space():
    from exampredict.course.practice import documents
    ti = exam._roundtrip(FAMILIES["nfa_chain"].build(rng_for(0, "compact"), {}, NT, set()))
    booklet = documents.exam_tex("Synthetic", 1, [ti, ti], {"suggested_minutes": 60}, "synthetic target")
    compact = documents.exam_tex("Synthetic", 1, [ti, ti], {"suggested_minutes": 60, "layout": "compact"},
                                 "synthetic target")
    assert r"\vspace*{" in booklet and r"\vspace*{" not in compact
    assert compact.count(r"\clearpage") == 1                 # only after the cover
    assert "Aufgabe 1:} (" + " + ".join(str(p.points) for p in ti.parts) + f" = {ti.points} Punkte)" in compact
    assert "separatem Papier" in compact and gates.tex_leaks(compact, [ti, ti], documents.SOLUTION_MARKERS) == []


def test_tex_leak_gate_detects_solution_text():
    ti = exam._roundtrip(FAMILIES["nfa_chain"].build(rng_for(0, "leak"), {}, NT, set()))
    from exampredict.course.practice import documents
    src = documents.exam_tex("Synthetic", 1, [ti], {"suggested_minutes": 60}, "synthetic target")
    assert gates.tex_leaks(src, [ti], documents.SOLUTION_MARKERS) == []
    leaked = src.replace(r"\end{document}", ti.parts[2].solution + r"\end{document}")
    assert gates.tex_leaks(leaked, [ti], documents.SOLUTION_MARKERS)
    assert gates.tex_leaks(src + "Lösungsvorschlag", [ti], documents.SOLUTION_MARKERS)


def test_rubric_text_never_lists_a_criterion_twice():
    from exampredict.course.practice import documents
    assert documents._rubric_text([("x", 1), ("x", 1), ("y", 2)]) == r"x (2 $\times$ 1 Punkt); y (2 Punkte)"
    uneven = documents._rubric_text([("je Teil korrekt", 1), ("je Teil korrekt", 2)])
    assert uneven == "je Teil korrekt (insgesamt 3 Punkte)"


def test_report_blueprint_reference_is_not_a_workspace_id():
    from exampredict.course.practice import documents
    import inspect
    assert "blueprint_id" not in inspect.getsource(documents.report_tex)
    assert not gates.private_strings("Blueprint-Prüfsumme 0123456789ab")


def test_private_string_gate():
    assert gates.private_strings("see C:" "\\Users\\someone\\file")
    assert gates.private_strings("id " + "src" + "_0123456789ab")
    assert gates.private_strings("contact a.b@example.org")
    assert not gates.private_strings("Inoffizielle Probeklausur – Aufgabe 1")
    assert gates.private_strings("Kurs XY", extra=["kurs xy"])


def test_unsafe_tex_is_rejected():
    assert safety_problems(r"\begin{document}\input{x}\end{document}")
    assert safety_problems(r"\begin{document}\write18{x}\end{document}")
    assert not safety_problems(r"\begin{document}$x^2$\end{document}")


@pytest.mark.skipif(find_tectonic() is None, reason="tectonic not installed")
def test_exam_pdf_passes_gates_and_solutions_stay_separate():
    from exampredict.course.practice import documents
    tasks = [exam._roundtrip(FAMILIES[n].build(rng_for(1, n), {}, NT, set()))
             for n in ("logic_equivalence", "set_operations")]
    src = documents.exam_tex("Synthetic Course", 1, tasks, {"suggested_minutes": 30}, "synthetic target")
    try:
        pdf, info = compile_pdf(src, find_tectonic())
    except RenderError as e:                     # offline cache incomplete on this machine
        pytest.skip(str(e)[:80])
    g = gates.pdf_checks(pdf, required=[documents.UNOFFICIAL], forbidden=list(documents.SOLUTION_MARKERS),
                         max_pages=10)
    assert g["ok"], g["problems"]
    assert info["untrusted"] and info["only_cached"]



def _publish_fake(ctx, exam_id, seed, **extra):
    d = exam.exams_dir(ctx) / exam_id
    d.mkdir(parents=True)
    ti = FAMILIES["set_operations"].build(rng_for(seed, "set_operations"), {}, NT, set())
    (d / "instances.json").write_text(json.dumps({"tasks": [ti.to_dict()]}, default=str), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({"exam_id": exam_id, "exam_no": 5, "created_at": "t", **extra}),
                                     encoding="utf-8")


def test_supersede_needs_the_same_planned_exam_and_only_frees_the_withdrawn_exam(tmp_path):
    ctx = _course(tmp_path)
    _publish_fake(ctx, "pex_old", 1)
    _publish_fake(ctx, "pex_other", 2)
    assert {v.split("#")[0] for v in exam.earlier_fingerprints(ctx).values()} == {"pex_old", "pex_other"}
    assert {v.split("#")[0] for v in exam.earlier_fingerprints(ctx, exclude={"pex_old"}).values()} == {"pex_other"}
    assert exam.superseded(ctx) == {}
    _publish_fake(ctx, "pex_new", 1, supersedes={"exam_id": "pex_old", "reason": "figure labels"})
    assert exam.superseded(ctx) == {"pex_old": "pex_new"}
    old = {"exam_id": "pex_old", "exam_no": 5}
    old_bp = {"blueprint_id": "bpr_a", "plan_hash": "p", "exam_key": "exam1", "seeds": [1, 2]}
    new_bp = dict(old_bp, blueprint_id="bpr_b")
    assert exam.supersede_problems(old, old_bp, new_bp, 5, "figure labels", {}) == []
    assert exam.supersede_problems(old, old_bp, new_bp, 5, "  ", {})
    assert exam.supersede_problems(old, old_bp, old_bp, 5, "x", {})
    assert exam.supersede_problems(old, old_bp, dict(new_bp, plan_hash="q"), 5, "x", {})
    assert exam.supersede_problems(old, old_bp, dict(new_bp, seeds=[2, 1]), 5, "x", {})
    assert exam.supersede_problems(old, old_bp, new_bp, 6, "x", {})
    assert exam.supersede_problems(old, old_bp, new_bp, 5, "x", {"pex_old": "pex_new"})
    assert [m["exam_id"] for m in exam.supersede_chain(ctx, "pex_new")] == ["pex_old", "pex_new"]
    assert [m["exam_id"] for m in exam.supersede_chain(ctx, "pex_other")] == ["pex_other"]


def test_a_reissue_draws_with_the_first_exams_key_and_reports_the_comparison():
    from exampredict.course.practice import documents
    assert exam.rng_key({"blueprint_id": "bpr_a"}) == "bpr_a"
    assert exam.rng_key({"blueprint_id": "bpr_b", "rng_key": "bpr_a"}) == "bpr_a"
    fam = FAMILIES["set_operations"]
    bp = {"blueprint_id": "bpr_new", "families": [{"family": fam.name, "version": fam.version, "points": 6}]}
    sig = lambda ts: exam.task_signatures([t.to_dict() for t in ts])            # noqa: E731
    same_key = exam.instantiate(bp, 7, NT, {}, {}, "bpr_first")[0]
    assert sig(same_key) == sig(exam.instantiate(dict(bp, blueprint_id="bpr_first"), 7, NT, {}, {})[0])
    assert sig(same_key) != sig(exam.instantiate(bp, 7, NT, {}, {})[0])        # the blueprint id alone differs
    base = {"exam_id": "pex_b", "first_exam_id": "pex_a", "reason": "figure labels.", "first_seed": 11,
            "chain_length": 2}
    same = documents.supersede_sentence(dict(base, same_tasks_as_first=True, same_tasks_as_withdrawn=False), 11)
    assert "2 nacheinander zurückgezogene" in same and "identisch mit der ersten Fassung" in same
    assert "zuletzt zurückgezogenen Fassung: verschieden" in same and "labels.." not in same
    assert "pex_" not in same                     # the report gate forbids internal ids
    moved = documents.supersede_sentence(dict(base, same_tasks_as_first=False, same_tasks_as_withdrawn=False), 12)
    assert "verschieden von der ersten Fassung" in moved and "Startwert 11" in moved and "Startwert 12" in moved
    assert "identisch mit" not in moved
    direct = documents.supersede_sentence(dict(base, exam_id="pex_a", chain_length=1, same_tasks_as_first=True,
                                               same_tasks_as_withdrawn=True), 11)
    assert "eine zurückgezogene Fassung" in direct and "zuletzt zurückgezogenen" not in direct


def test_practice_writes_stay_inside_the_workspace(tmp_path):
    ctx = _course(tmp_path)
    run = _template(ctx)
    g1.write(ctx, _rec(ctx, run))
    written = [p for p in (tmp_path).rglob("*") if p.is_file()]
    assert all(str(p).startswith(str(tmp_path / "ws")) for p in written)
    with pytest.raises(StoreError):
        ctx.sub("..", "escape")
