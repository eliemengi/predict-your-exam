# Synthetic example documents and exam records.
"""Phase 6.1: conventions, archive, revisions, local engine, quality checks, protocol v2.

Synthetic fixtures only (no exam text)."""
import datetime as dt
import textwrap

import pytest
import yaml

from exampredict.annotation import load_annotation, load_taxonomy
from exampredict.annotation_store import ArchiveError, archive_bytes, resolve, sha256_bytes
from exampredict.autoannotate.conventions import ConventionError, load_conventions
from exampredict.autoannotate.engine import (AutoLabel, EngineItem, Neighbours, classify_rules, classify_types,
                                             load_rules, normalise, split_hint)
from exampredict.autoannotate.quality import item_state, jaccard, primary
from exampredict.autoannotate.revise import RevisionError, apply_revision, plan_revision
from exampredict.config import Settings
from exampredict.features.dataset import coarse_codes
from exampredict.review_workflow import Corpus, load_alternatives, parse_decisions

TAX = load_taxonomy()
CODES = coarse_codes(TAX)
K1, K2 = "MT-2024-01-10", "MT-2024-06-10"


def seg(key, date, sem):
    return {"exam_key": key, "doc_key": f"doc:{key}", "exam_date": date, "semester": sem, "kind": "midterm",
            "attempt": "unknown", "tasks": [{"number": 1, "subtasks": [
                {"label": lab, "points": pts, "is_bonus": False, "page_no": 2}
                for lab, pts in (("a", 4), ("b", 2), ("c", 4))]}]}


ANN = """\
exam_key: {key}
source_doc_key: "doc:{key}"
taxonomy: math1_hka@1
annotator: annot-bot
reviewer: null
status: proposed
ai_review: {{reviewer: "assistant (AI-assisted, not human)", date: 2026-12-06, method: m, pages: [2],
            human_verification: false}}
items:
  1a: {{topics: {{MOD.ARITH: 1}}, types: [TABLE], conf: 0.9, ai: agree}}
  1b: {{topics: {{FUNC.PROP: 1}}, vehicles: [PERM.NOTATION], types: [CLASSIFY], conf: 0.6, ai: uncertain}}
  1c: {{topics: {{POLY.DIV: 1}}, types: [COMPUTE], conf: 0.9, ai: agree}}
"""

ALTS = {
    "kind": "ai_proposed_alternatives", "human_verification": False, "proposed_by": "assistant", "date": "2026-12-07",
    "taxonomy": "math1_hka@1",
    "conventions": {"PERMUTATION_CHECK": {"question": "q", "options": {"func_prop": "a", "perm_primary": "b"},
                                          "current": "func_prop"}},
    "items": {f"{k}/1b": {"convention": "PERMUTATION_CHECK", "current": "func_prop",
                          "options": {"perm_primary": {"topics": {"PERM.NOTATION": 1}, "vehicles": ["FUNC.PROP"]}},
                          "uncertainty": "u"} for k in (K1, K2)},
}

CONV = """\
conventions_id: test_conventions
version: 1
taxonomy: math1_hka@1
status: engineering_default
conventions:
  PERMUTATION_CHECK:
    adopted: {adopted}
    options: [func_prop, perm_primary]
    rule: r
    rationale: mathematical reason
    items: ["{k1}/1b", "{k2}/1b"]
    exceptions:
      "{k2}/1b": {{option: func_prop, reason: "parallel to a sibling item"}}
"""

PASS = """\
kind: ai_review_pass
human_verification: false
by: assistant (AI-assisted, not human)
date: 2026-12-08
reviewed_items: all
conventions: test_conventions@1
method: test
items:
  "{k1}/1b": {{verdict: {verdict}, reason: "convention adopted", uncertainty: medium}}
"""


@pytest.fixture
def env(tmp_path):
    settings = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    ann_dir = settings.annotations_dir / "math1_hka"
    ann_dir.mkdir(parents=True)
    review = settings.annotations_dir / "review"
    review.mkdir()
    exams, anns, paths = {}, {}, {}
    for key, date, sem in ((K1, "2024-01-10", "WS2023/24"), (K2, "2024-06-10", "SS2024")):
        p = ann_dir / f"{key}.yaml"
        p.write_bytes(ANN.format(key=key).encode("utf-8"))
        exams[key] = seg(key, date, sem)
        anns[key], paths[key] = load_annotation(p, TAX), p
    (review / "alternatives.yaml").write_text(yaml.safe_dump(ALTS), "utf-8")
    conv_path = tmp_path / "conv.yaml"
    conv_path.write_text(CONV.format(adopted="perm_primary", k1=K1, k2=K2), "utf-8")
    return settings, Corpus(TAX, CODES, exams, anns, paths, review / "pages"), load_conventions(conv_path, TAX), tmp_path


def reload(settings, corpus):
    anns = {k: load_annotation(p, TAX) for k, p in corpus.paths.items()}
    return Corpus(TAX, CODES, corpus.exams, anns, corpus.paths, corpus.pages_dir)


def write_pass(tmp_path, verdict="revised"):
    p = tmp_path / "pass.yaml"
    p.write_text(PASS.format(k1=K1, verdict=verdict), "utf-8")
    return p


# --------------------------------------------------------------------------- conventions
def test_real_conventions_load_and_are_disjoint():
    conv = load_conventions(tax=TAX)
    assert conv.label == "math1_hka_annotation_conventions@1"
    assert {c.name for c in conv.conventions.values()} == {
        "PROOF_LABELLING", "PERMUTATION_CHECK", "GROUP_ORDER_COUNT", "RESIDUE_STRUCTURE_EQUATION",
        "RING_VS_VECTOR_SPACE"}
    assert conv.target("MT-2024-06-17", "2b") == ("RING_VS_VECTOR_SPACE", "space")      # exception
    assert conv.target("MT-2025-06-23", "1b") == ("RING_VS_VECTOR_SPACE", "split")      # adopted
    assert conv.target("MT-2024-12-16", "3a") == ("RESIDUE_STRUCTURE_EQUATION", "congruence")
    assert conv.target("MT-2023-12-11", "1a") is None


@pytest.mark.parametrize("mutate, needle", [
    (lambda r: r.update(status="verified"), "engineering_default"),
    (lambda r: r["conventions"]["PERMUTATION_CHECK"].update(adopted="nope"), "not in options"),
    (lambda r: r["conventions"]["PERMUTATION_CHECK"]["exceptions"][f"{K2}/1b"].pop("reason"), "reason"),
    (lambda r: r["conventions"]["PERMUTATION_CHECK"].pop("rationale"), "rationale"),
    (lambda r: r["conventions"].update(OTHER={"adopted": "x", "options": ["x"], "rule": "r", "rationale": "m",
                                              "items": [f"{K1}/1b"]}), "governed by both"),
    (lambda r: r["conventions"]["PERMUTATION_CHECK"]["items"].append("E1/1b"), "must look like"),
])
def test_conventions_validation(tmp_path, mutate, needle):
    raw = yaml.safe_load(CONV.format(adopted="perm_primary", k1=K1, k2=K2))
    mutate(raw)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), "utf-8")
    with pytest.raises(ConventionError, match=needle):
        load_conventions(p, TAX)


# --------------------------------------------------------------------------- archive
def test_archive_is_content_addressed_and_verified(env):
    settings, corpus, _, _ = env
    path = corpus.paths[K1]
    old = path.read_bytes()
    sha = archive_bytes(settings, old)
    assert archive_bytes(settings, old) == sha == sha256_bytes(old)                    # idempotent
    assert resolve(settings, path, sha) == path                                        # live file matches
    assert resolve(settings, path, None) == path
    path.write_bytes(old + b"# changed\n")
    archived = resolve(settings, path, sha)
    assert archived != path and archived.read_bytes() == old
    archived.write_bytes(old + b"x")                                                   # corrupt the archive
    with pytest.raises(ArchiveError, match="corrupted"):
        resolve(settings, path, sha)
    with pytest.raises(ArchiveError, match="neither current nor archived"):
        resolve(settings, path, "0" * 64)


# --------------------------------------------------------------------------- revisions
def test_revise_dry_run_then_write_with_provenance(env):
    settings, corpus, conv, tmp_path = env
    before = {k: p.read_bytes() for k, p in corpus.paths.items()}
    plan = plan_revision(settings, corpus, conv, write_pass(tmp_path))
    assert [f"{c.exam_key}/{c.ref}" for c in plan.changed] == [f"{K1}/1b"]
    r = apply_revision(settings, corpus, plan, write=False)
    assert not r["written"] and {k: p.read_bytes() for k, p in corpus.paths.items()} == before   # dry run

    r = apply_revision(settings, corpus, plan, write=True, now=dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc))
    assert r["written"]
    for k, sha in r["archived"].items():                                               # originals archived
        assert resolve(settings, corpus.paths[k], sha).read_bytes() == before[k]
    ann = load_annotation(corpus.paths[K1], TAX)
    assert not ann.errors
    it = ann.items["1b"]
    assert it.topics == {"PERM.NOTATION": 1.0} and it.vehicles == ["FUNC.PROP"] and it.types == ["CLASSIFY"]
    assert it.status == "proposed" and ann.reviewer is None                              # never verifies
    rev = ann.revisions[0]
    assert rev["human_verification"] is False and rev["method"] == "ai_assisted_review"
    e = it.revisions[0]
    assert e["prev"]["topics"] == {"FUNC.PROP": 1} and e["new"]["topics"] == {"PERM.NOTATION": 1}
    assert e["convention"] == "PERMUTATION_CHECK" and e["reason"] and e["coarse_effect"]
    # exception: K2/1b keeps func_prop and is only reviewed
    assert load_annotation(corpus.paths[K2], TAX).items["1b"].topics == {"FUNC.PROP": 1.0}
    alts = load_alternatives(settings.annotations_dir / "review" / "alternatives.yaml", TAX)
    a = alts.items[(K1, "1b")]
    assert a.current == "perm_primary" and "func_prop" in a.options and "perm_primary" not in a.options
    # idempotent: the same pass is never applied twice
    assert plan_revision(settings, reload(settings, corpus), conv, write_pass(tmp_path)).items == {}


def test_convention_change_requires_revised_verdict_with_reason(env):
    settings, corpus, conv, tmp_path = env
    with pytest.raises(RevisionError, match="must mark it revised"):
        plan_revision(settings, corpus, conv, write_pass(tmp_path, verdict="agree"))


def test_pass_must_not_claim_human_verification(env):
    settings, corpus, conv, tmp_path = env
    p = write_pass(tmp_path)
    p.write_text(p.read_text("utf-8").replace("human_verification: false", "human_verification: true"), "utf-8")
    with pytest.raises(RevisionError, match="human_verification"):
        plan_revision(settings, corpus, conv, p)


def test_silent_edit_after_revision_is_detected(env):
    settings, corpus, conv, tmp_path = env
    apply_revision(settings, corpus, plan_revision(settings, corpus, conv, write_pass(tmp_path)), write=True)
    p = corpus.paths[K1]
    p.write_text(p.read_text("utf-8").replace("1b: {topics: {PERM.NOTATION: 1}", "1b: {topics: {COMB: 1}"), "utf-8")
    assert any("silent edit" in e for e in load_annotation(p, TAX).errors)


def test_revision_keeps_crlf_line_endings(env):
    settings, corpus, conv, tmp_path = env
    for p in corpus.paths.values():
        p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    corpus = reload(settings, corpus)
    apply_revision(settings, corpus, plan_revision(settings, corpus, conv, write_pass(tmp_path)), write=True)
    data = corpus.paths[K1].read_bytes()
    assert data.count(b"\n") == data.count(b"\r\n")


def test_flags_survive_later_passes_and_block_bulk_accept(env):
    settings, corpus, conv, tmp_path = env
    apply_revision(settings, corpus, plan_revision(settings, corpus, conv, write_pass(tmp_path)), write=True)
    corpus = reload(settings, corpus)
    it2 = corpus.annotations[K2].items["1b"]                 # pass 1 uncertain, pass 2 agree
    assert it2.review_verdicts == ["uncertain", "agree"] and it2.ai_flagged and not it2.unresolved
    it1 = corpus.annotations[K1].items["1b"]
    assert it1.latest_verdict == "revised" and it1.ai_flagged
    body = textwrap.dedent(f"""\
        kind: human_review_decisions
        taxonomy: math1_hka@1
        reviewer: Kai Maier
        reviewed_on: 2026-12-08
        conventions: {{}}
        exams:
          {K1}: {{accept_unlisted: true, items: {{}}}}
          {K2}: {{accept_unlisted: true, items: {{}}}}
        """)
    d = tmp_path / "decisions.yaml"
    d.write_text(body, "utf-8")
    alts = load_alternatives(settings.annotations_dir / "review" / "alternatives.yaml", TAX)
    plan = parse_decisions(d, corpus, alts, today=dt.date(2026, 12, 8))
    assert plan.unresolved[K1] == ["1b"] and plan.unresolved[K2] == ["1b"]


# --------------------------------------------------------------------------- engine
def item(text, stem="", ref="1a", key=K1):
    return EngineItem(key, "midterm", ref, 2.0, 1, normalise(text), normalise(stem))


@pytest.fixture(scope="module")
def rules():
    return load_rules(tax=TAX)[0]


def test_normalise_joins_hyphenation_and_split_hint():
    assert normalise("Line- arkombinationen\nvon  X") == "linearkombinationen von x"
    main, hint = split_hint("(c) Lösen Sie. Hinweise (ohne Beweis): ggT")
    assert main == "(c) Lösen Sie." and hint.startswith("Hinweise")


def test_rules_classify_by_content(rules):
    topics, vehicles, method, _ = classify_rules(item("(a) Berechnen Sie den ggT von 84 und 36."), rules, TAX)
    assert topics == {"DIV.GCD": 1.0} and method == "rules"
    topics, *_ = classify_rules(item("(b) Bestimmen Sie die Zyklenzerlegung."), rules, TAX)
    assert topics == {"PERM.NOTATION": 1.0}
    topics, *_ = classify_rules(item("(c) Berechnen Sie die euklidische Norm von v."), rules, TAX)
    assert topics == {"LA.VEC": 1.0}                         # "euklidisch" alone is not Euclid's algorithm
    topics, vehicles, *_ = classify_rules(item("(d) Zeigen Sie per vollständiger Induktion, dass 3 | n^3 - n."),
                                          rules, TAX)
    assert "PROOF.METHOD" not in topics                     # adopted PROOF_LABELLING: vehicle only
    assert classify_rules(item("(e) Nichts Erkennbares hier."), rules, TAX)[0] == {}


def test_convention_adapter_fires_before_rules(rules):
    topics, vehicles, method, _ = classify_rules(
        item("(a) Ist f eine Permutation?", stem="f: {1,..,5} -> {1,..,5}"), rules, TAX)
    assert topics == {"FUNC.PROP": 1.0} and vehicles[0] == "PERM.NOTATION"
    assert method == "convention:PERMUTATION_CHECK"


def test_task_types(rules):
    assert classify_types(item("(a) Zeigen Sie, dass die Relation transitiv ist."), rules)[0] == "PROOF"
    assert "TABLE" in classify_types(item("(b) Geben Sie die Wertetabelle an."), rules)


def test_similarity_never_uses_the_same_exam():
    items = [item("(a) Berechnen Sie den ggT von 12 und 18.", key=K1),
             item("(a) Berechnen Sie den ggT von 12 und 18.", key=K2),
             item("(b) Berechnen Sie den ggT von 12 und 18.", ref="1b", key=K1)]
    labels = {(K1, "1b"): {"DIV.GCD": 1.0}, (K2, "1a"): {"COMB": 1.0}}
    nb = Neighbours(items, labels, {"ngram_min": 3, "ngram_max": 5, "k": 5, "min_cosine": 0.3})
    best, cos, nbrs = nb.query(items[0], TAX)
    assert best == "COMB" and all(not n["item"].startswith(K1) for n in nbrs)   # K1/1b is excluded


# --------------------------------------------------------------------------- quality
def test_quality_helpers_and_states(env):
    _, corpus, _, _ = env
    assert primary({"A": 0.5, "B": 0.5}) == "B" and primary({}) is None
    assert jaccard(set(), set()) == 1.0 and jaccard({"A"}, {"A", "B"}) == 0.5
    it = corpus.annotations[K1].items["1a"]                                       # MOD.ARITH, ai agree
    agree = AutoLabel(K1, "1a", "midterm", 4, {"MOD.INV": 1.0}, [], [], "rules", "single_signal", "MOD", None, 0.0)
    clash = AutoLabel(K1, "1a", "midterm", 4, {"COMB": 1.0}, [], [], "rules", "single_signal", "COMB", None, 0.0)
    assert item_state(it, agree, TAX)[0] == "ai_reviewed" and item_state(it, agree, TAX)[1]["rule_checked"]
    assert item_state(it, clash, TAX)[0] == "disputed"
    assert item_state(corpus.annotations[K1].items["1b"], None, TAX)[0] == "disputed"     # latest uncertain
    assert item_state(None, clash, TAX)[0] == "auto_classified"
    assert item_state(None, None, TAX)[0] == "unclassified"


# --------------------------------------------------------------------------- protocol v2
def test_protocol_v2_pins_conventions_and_v1_is_unchanged():
    from exampredict.config import CONFIG_DIR
    from exampredict.evaluation.final import DEFAULT_PROTOCOL, load_protocol, pinned_conventions

    v2, _ = load_protocol()
    assert DEFAULT_PROTOCOL.name == "final_backtest_v2.yaml" and v2["protocol_version"] == 2
    assert pinned_conventions(v2).label == "math1_hka_annotation_conventions@1"
    assert "residue_structure" in v2["annotation_scenarios"] and "residue_congruence" not in v2["annotation_scenarios"]
    v1, sha1 = load_protocol(CONFIG_DIR / "evaluation" / "final_backtest_v1.yaml")
    assert v1["protocol_version"] == 1 and pinned_conventions(v1) is None
    assert sha1 == "fda9366adfa447849b26729246e00b4733abc366e68adb6943368b8cc36727a5"   # immutable
    for key in ("candidates", "decision_rule", "configs", "evaluation"):
        assert v1[key] == v2[key]                                  # only the scenario set and the pin changed


def test_protocol_with_wrong_conventions_pin_is_rejected(tmp_path):
    from exampredict.evaluation.final import DEFAULT_PROTOCOL, load_protocol
    from exampredict.evaluation.runs import EvaluationRejected

    raw = yaml.safe_load(DEFAULT_PROTOCOL.read_text("utf-8"))
    raw["annotations"]["conventions"]["version"] = 2
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(raw), "utf-8")
    with pytest.raises(EvaluationRejected, match="pins"):
        load_protocol(p)


def test_decisions_state_never_writes(tmp_path):
    from exampredict.autoannotate.owner_report import decisions_state

    assert decisions_state(tmp_path) == "absent"
    (tmp_path / "decisions_template.yaml").write_text("reviewer: null\nexams: {}\n", "utf-8")
    (tmp_path / "decisions.yaml").write_text("reviewer: null\nexams: {}\n", "utf-8")
    assert decisions_state(tmp_path) == "unfilled_current"
    (tmp_path / "decisions_template.yaml").write_text("reviewer: null\nexams: {X: {}}\n", "utf-8")
    before = (tmp_path / "decisions.yaml").read_bytes()
    assert decisions_state(tmp_path) == "unfilled_stale"
    assert (tmp_path / "decisions.yaml").read_bytes() == before
    (tmp_path / "decisions.yaml").write_text("reviewer: Kai\n", "utf-8")
    assert decisions_state(tmp_path) == "filled"
