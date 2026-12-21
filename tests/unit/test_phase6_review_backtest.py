"""Phase 6: human-validation workflow and final-backtest logic (synthetic fixtures only)."""
import datetime as dt
import json
import math
import textwrap

import pandas as pd
import pytest
import yaml

from exampredict.annotation import load_annotation, load_taxonomy
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.config import Settings
from exampredict.evaluation.final import cold_start, decide, load_protocol, semester_paired
from exampredict.evaluation.framework import FoldResult
from exampredict.evaluation.runs import EvaluationRejected
from exampredict.features.dataset import coarse_codes
from exampredict.review_workflow import (HUMAN_BLOCK_MARKER, Corpus, ReviewError, apply_plan, coarse_labels,
                                         convention_impact, describe_delta, label_delta, load_alternatives,
                                         parse_decisions, with_overrides)

TAX = load_taxonomy()
CODES = coarse_codes(TAX)


def seg(key, date, sem, parts):
    return {"exam_key": key, "doc_key": f"doc:{key}", "exam_date": date, "semester": sem, "kind": "midterm",
            "attempt": "unknown", "tasks": [{"number": 1, "subtasks": [
                {"label": lab, "points": pts, "is_bonus": False, "page_no": 2} for lab, pts in parts]}]}


ANN = """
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
    "items": {"E1/1b": {"convention": "PERMUTATION_CHECK", "current": "func_prop",
                        "options": {"perm_primary": {"topics": {"PERM.NOTATION": 1}, "vehicles": ["FUNC.PROP"]}},
                        "uncertainty": "u"},
              "E2/1b": {"convention": "PERMUTATION_CHECK", "current": "func_prop",
                        "options": {"perm_primary": {"topics": {"PERM.NOTATION": 1}, "vehicles": ["FUNC.PROP"]}},
                        "uncertainty": "u"}},
}


@pytest.fixture
def env(tmp_path):
    settings = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    ann_dir = settings.annotations_dir / "math1_hka"
    ann_dir.mkdir(parents=True)
    review = settings.annotations_dir / "review"
    review.mkdir()
    exams, anns, paths = {}, {}, {}
    for key, date, sem in (("E1", "2024-01-10", "WS2023/24"), ("E2", "2024-06-10", "SS2024")):
        p = ann_dir / f"{key}.yaml"
        p.write_text(textwrap.dedent(ANN.format(key=key)), "utf-8")
        exams[key] = seg(key, date, sem, [("a", 4), ("b", 2), ("c", 4)])
        anns[key], paths[key] = load_annotation(p, TAX), p
    (review / "alternatives.yaml").write_text(yaml.safe_dump(ALTS), "utf-8")
    corpus = Corpus(TAX, CODES, exams, anns, paths, review / "pages")
    alts = load_alternatives(review / "alternatives.yaml", TAX)
    return settings, corpus, alts, review


def decisions(review, body):
    p = review / "decisions.yaml"
    p.write_text(textwrap.dedent(body), "utf-8")
    return p


FILLED = """
    kind: human_review_decisions
    taxonomy: math1_hka@1
    reviewer: Kai Maier
    reviewed_on: 2026-12-07
    conventions:
      PERMUTATION_CHECK: {conv}
    exams:
      E1:
        accept_unlisted: true
        items:
          "1b": {e1b}
      E2:
        accept_unlisted: {e2_bulk}
        items: {{}}
    """


# --------------------------------------------------------------------------- alternatives / impact
def test_alternatives_must_be_declared_non_verification(tmp_path):
    bad = dict(ALTS, human_verification=True)
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump(bad), "utf-8")
    with pytest.raises(ReviewError, match="human_verification"):
        load_alternatives(p, TAX)
    bad = json.loads(json.dumps(ALTS))
    bad["items"]["E1/1b"]["options"]["perm_primary"]["topics"] = {"NOPE": 1}
    p.write_text(yaml.safe_dump(bad), "utf-8")
    with pytest.raises(ReviewError, match="unknown topic NOPE"):
        load_alternatives(p, TAX)
    bad = json.loads(json.dumps(ALTS))
    bad["items"]["E1/1b"]["current"] = "perm_primary"                  # current must not be an alternative
    p.write_text(yaml.safe_dump(bad), "utf-8")
    with pytest.raises(ReviewError, match="distinct options"):
        load_alternatives(p, TAX)


def test_label_impact_on_prediction_units(env):
    _, corpus, alts, _ = env
    x, ann = corpus.exams["E1"], corpus.annotations["E1"]
    before = coarse_labels(x, ann, TAX, CODES)
    after = coarse_labels(x, with_overrides(ann, {"1b": alts.items[("E1", "1b")].options["perm_primary"]}), TAX, CODES)
    delta = {d["unit"]: d for d in label_delta(before, after)}
    assert delta["PERM"]["present"] == (0.0, 1.0) and delta["FUNC"]["present"] == (1.0, 0.0)
    assert math.isclose(delta["PERM"]["share"][1], 0.2)
    assert "PERM: occurrence 0->1" in describe_delta(label_delta(before, after))
    assert ann.items["1b"].topics == {"FUNC.PROP": 1.0}                 # original untouched
    impact = {(c["convention"], c["option"]): c for c in convention_impact(corpus, alts)}
    c = impact[("PERMUTATION_CHECK", "perm_primary")]
    assert "PERM=never" in c["constant_targets_lost"] and "PERM=always" in c["constant_targets_gained"]
    assert impact[("PERMUTATION_CHECK", "func_prop")]["changes"] == {}


# --------------------------------------------------------------------------- decisions
def test_unfilled_or_invalid_decisions_are_rejected(env):
    _, corpus, alts, review = env
    for body, needle in ((FILLED.format(conv="null", e1b="null", e2_bulk="false").replace("Kai Maier", "null"),
                          "non-empty name"),
                         (FILLED.format(conv="null", e1b="null", e2_bulk="false").replace("Kai Maier", "claude"),
                          "automated"),
                         (FILLED.format(conv="sideways", e1b="null", e2_bulk="false"), "unknown option"),
                         (FILLED.format(conv="null", e1b="alt:nope", e2_bulk="false"), "unknown alternative"),
                         (FILLED.format(conv="null", e1b="approve", e2_bulk="false"), "unknown decision"),
                         (FILLED.format(conv="null", e1b="null", e2_bulk="false").replace("2026-12-07", "2099-01-01"),
                          "future"),
                         (FILLED.format(conv="null", e1b="{decision: custom, topics: {MOD.ARITH: 0.5}, types: [TABLE]}",
                                        e2_bulk="false"), "weights sum")):
        with pytest.raises(ReviewError, match=needle):
            parse_decisions(decisions(review, body), corpus, alts, today=dt.date(2026, 12, 8))


def test_ai_flagged_items_are_never_bulk_accepted(env):
    _, corpus, alts, review = env
    plan = parse_decisions(decisions(review, FILLED.format(conv="null", e1b="null", e2_bulk="true")), corpus, alts,
                           today=dt.date(2026, 12, 8))
    e2 = {d.ref: d for d in plan.exams["E2"]}
    assert set(e2) == {"1a", "1c"} and all(d.source == "bulk" for d in e2.values())
    assert plan.unresolved["E2"] == ["1b"]                                 # uncertain: explicit decision needed
    assert plan.unresolved["E1"] == ["1b"]                                 # listed but null


def test_convention_resolution(env):
    _, corpus, alts, review = env
    alt = parse_decisions(decisions(review, FILLED.format(conv="perm_primary", e1b="convention", e2_bulk="false")),
                          corpus, alts, today=dt.date(2026, 12, 8))
    d = {x.ref: x for x in alt.exams["E1"]}["1b"]
    assert d.decision == "alternative" and d.labels["topics"] == {"PERM.NOTATION": 1.0}
    assert d.labels["types"] == ["CLASSIFY"]                               # proposal's task types kept
    cur = parse_decisions(decisions(review, FILLED.format(conv="func_prop", e1b="convention", e2_bulk="false")),
                          corpus, alts, today=dt.date(2026, 12, 8))
    assert {x.ref: x for x in cur.exams["E1"]}["1b"].decision == "accept"
    open_ = parse_decisions(decisions(review, FILLED.format(conv="null", e1b="convention", e2_bulk="false")),
                            corpus, alts, today=dt.date(2026, 12, 8))
    assert "1b" in open_.unresolved["E1"]


def test_apply_dry_run_write_backup_and_rewrite(env):
    settings, corpus, alts, review = env
    p = decisions(review, FILLED.format(conv="perm_primary", e1b="convention", e2_bulk="false"))
    plan = parse_decisions(p, corpus, alts, today=dt.date(2026, 12, 8))
    before = corpus.paths["E1"].read_bytes()
    dry = apply_plan(settings, corpus, plan, write=False)
    assert not dry["written"] and corpus.paths["E1"].read_bytes() == before
    assert dry["exams"]["E1"]["fully_verified_after"] and not dry["exams"]["E2"]["fully_verified_after"]
    now = dt.datetime(2026, 12, 8, 10, tzinfo=dt.timezone.utc)
    r = apply_plan(settings, corpus, plan, write=True, now=now)
    assert r["written"] and (settings.annotations_dir / "backups" / "20261208T100000Z" / "E1.yaml").read_bytes() == before
    assert corpus.paths["E2"].read_bytes().count(b"human_review") == 0     # nothing decided -> untouched
    ann = load_annotation(corpus.paths["E1"], TAX)
    assert not ann.errors and ann.human_verified and ann.reviewer == "Kai Maier"
    assert ann.items["1b"].topics == {"PERM.NOTATION": 1.0} and ann.items["1b"].proposed["topics"] == {"FUNC.PROP": 1.0}
    assert ann.human_review.decisions_sha256 == plan.decisions_sha256
    # a second apply replaces the block instead of appending a second one
    corpus.annotations["E1"] = load_annotation(corpus.paths["E1"], TAX)
    p2 = decisions(review, FILLED.format(conv="func_prop", e1b="convention", e2_bulk="false"))
    plan2 = parse_decisions(p2, corpus, alts, today=dt.date(2026, 12, 8))
    apply_plan(settings, corpus, plan2, write=True, now=now + dt.timedelta(minutes=1))
    text = corpus.paths["E1"].read_text("utf-8")
    assert text.count(HUMAN_BLOCK_MARKER) == 1 and text.count("\nhuman_review:") == 1
    assert load_annotation(corpus.paths["E1"], TAX).items["1b"].human_decision == "accept"


def test_apply_refuses_handwritten_block(env):
    settings, corpus, alts, review = env
    corpus.paths["E1"].write_text(corpus.paths["E1"].read_text("utf-8") + "human_review:\n  reviewer: x\n", "utf-8")
    plan = parse_decisions(decisions(review, FILLED.format(conv="func_prop", e1b="accept", e2_bulk="false")),
                           corpus, alts, today=dt.date(2026, 12, 8))
    with pytest.raises(ReviewError, match="hand-written"):
        apply_plan(settings, corpus, plan, write=True)


# --------------------------------------------------------------------------- final backtest logic
def fr(pid, scheme, key, sem, brier):
    return FoldResult(pid, scheme, key, sem, dt.date(2025, 1, 1), ("X",), {"brier": brier})


def test_semester_paired_counts_main_and_resit_once():
    res = [fr("B3", "rolling_origin", "M", "SS2025", 0.20), fr("B3", "rolling_origin", "R", "SS2025", 0.20),
           fr("C", "rolling_origin", "M", "SS2025", 0.10), fr("C", "rolling_origin", "R", "SS2025", 0.28),
           fr("B3", "rolling_origin", "W", "WS2024/25", 0.20), fr("C", "rolling_origin", "W", "WS2024/25", 0.25)]
    p = semester_paired(res, "B3", ["C"], "brier", ["rolling_origin"]).iloc[0]
    assert (p.semesters, p.wins, p.ties, p.losses) == (2, 1, 0, 1)        # SS2025 mean 0.19 < 0.20 win; WS loss


PROTO = {"decision_rule": {
    "decision_schemes": ["rolling_origin", "semester_grouped"],
    "occurrence": {"default": "B3", "challengers": ["B4", "ML2-tree"], "primary_metric": "brier",
                   "min_improvement": 0.01},
    "share": {"default": "B5-mean", "challengers": ["B5-rw"], "primary_metric": "share_tvd", "min_improvement": 0.01},
    "complexity_rank": {"B3": 1, "B4": 2, "ML2-tree": 5, "B5-mean": 1, "B5-rw": 2}}}


def summary(values):
    return pd.DataFrame([{"predictor": p, "scheme": s, "metric": m, "n": 5, "weighted_mean": v}
                         for (p, s, m), v in values.items()])


def full_summary(b4=0.15, tree=0.14, b3=0.18, loso_b4=0.15, scen_b4=0.15):
    v = {}
    for s in ("rolling_origin", "semester_grouped"):
        v |= {("B3", s, "brier"): b3, ("B4", s, "brier"): b4, ("ML2-tree", s, "brier"): tree,
              ("B5-mean", s, "share_tvd"): 0.4, ("B5-rw", s, "share_tvd"): 0.395}
    for var in ("rolling_origin|without_semester=S1", "rolling_origin|scenario=x"):
        v |= {("B3", var, "brier"): b3, ("B4", var, "brier"): loso_b4 if "without" in var else scen_b4,
              ("ML2-tree", var, "brier"): tree, ("B5-mean", var, "share_tvd"): 0.4, ("B5-rw", var, "share_tvd"): 0.39}
    return summary(v)


def paired(wins=3, losses=1):
    rows = []
    for s in ("rolling_origin", "semester_grouped"):
        for c, m, d in (("B4", "brier", "B3"), ("ML2-tree", "brier", "B3"), ("B5-rw", "share_tvd", "B5-mean")):
            rows.append({"scheme": s, "metric": m, "default": d, "challenger": c, "semesters": 4, "wins": wins,
                         "ties": 0, "losses": losses})
    return pd.DataFrame(rows)


BIND = {"mode_validated": True, "code_clean": True}


def test_decision_prefers_the_simplest_qualifying_challenger():
    d = decide(PROTO, full_summary(), paired(), ["S1"], ["x"], BIND)
    occ = d["targets"]["occurrence"]
    assert set(occ["qualifying"]) == {"B4", "ML2-tree"} and occ["selected"] == "B4" and d["binding"]
    share = d["targets"]["share"]                                          # 0.005 < min_improvement
    assert share["selected"] == "B5-mean" and not share["challengers"]["B5-rw"]["qualifies"]


@pytest.mark.parametrize("kw,crit", [
    ({"b4": 0.175}, "improvement_in_every_decision_scheme"),       # better, but by less than 0.01
    ({"loso_b4": 0.19}, "better_in_every_leave_one_semester_out"),
    ({"scen_b4": 0.19}, "better_in_every_annotation_scenario"),
])
def test_each_criterion_can_block_adoption(kw, crit):
    d = decide(PROTO, full_summary(**kw), paired(), ["S1"], ["x"], BIND)["targets"]["occurrence"]
    assert not d["challengers"]["B4"]["criteria"][crit] and "B4" not in d["qualifying"]
    assert d["selected"] == "ML2-tree"                              # the remaining qualifier is chosen


def test_semester_losses_and_missing_scenarios_block_adoption():
    d = decide(PROTO, full_summary(), paired(wins=1, losses=2), ["S1"], ["x"], BIND)["targets"]["occurrence"]
    assert d["selected"] == "B3"
    d = decide(PROTO, full_summary(), paired(), ["S1"], [], BIND)["targets"]["occurrence"]
    assert d["selected"] == "B3"                                           # no scenarios -> criterion cannot hold


def test_binding_requires_every_condition():
    d = decide(PROTO, full_summary(), paired(), ["S1"], ["x"], {"mode_validated": False, "code_clean": True})
    assert not d["binding"] and d["targets"]["occurrence"]["selected"] == "B4"


def test_cold_start_reports_unseen_units():
    units = ["A", "B"]
    t = LabelTable("topic", units, [
        ExamLabels("E1", dt.date(2024, 1, 1), "WS2023/24", "unknown", {"A": 1.0, "B": 0.0}, {"A": 1.0, "B": 0.0}),
        ExamLabels("E2", dt.date(2024, 6, 1), "SS2024", "unknown", {"A": 1.0, "B": 1.0}, {"A": 0.5, "B": 0.5})])
    r = FoldResult("B3", "rolling_origin", "E2", "SS2024", dt.date(2024, 6, 1), ("E1",), {"brier": 0.1},
                   {"A": {"p": 2 / 3, "y": 1.0}, "B": {"p": 1 / 3, "y": 1.0}})
    row = cold_start([r], t).iloc[0]
    assert row.n_unseen_units == 1 and row.first_appearances == "B" and math.isclose(row.mean_p_first_appearances, 1 / 3)


def test_real_protocol_is_consistent():
    from exampredict.config import CONFIG_DIR

    proto, sha = load_protocol(CONFIG_DIR / "evaluation" / "final_backtest_v1.yaml")
    assert len(sha) == 64 and proto["protocol_version"] == 1
    rule = proto["decision_rule"]
    assert rule["occurrence"]["default"] == "B3" and rule["share"]["default"] == "B5-mean"
    assert set(rule["binding_requires"]) >= {"mode_validated", "all_corpus_midterms_verified", "code_clean"}


def test_protocol_naming_a_non_candidate_is_rejected(tmp_path):
    from exampredict.evaluation.final import DEFAULT_PROTOCOL

    raw = yaml.safe_load(DEFAULT_PROTOCOL.read_text("utf-8"))
    raw["decision_rule"]["occurrence"]["challengers"].append("ML1-freq")
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(raw), "utf-8")
    with pytest.raises(EvaluationRejected, match="non-candidates"):
        load_protocol(p)


def test_validated_final_backtest_rejects_unverified(tmp_path):
    from exampredict.evaluation.final import run

    d = tmp_path / "data" / "datasets" / "exploratory_exam_topic" / "v1"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"dataset_id": "exploratory_exam_topic", "version": "v1",
                                                 "mode": "exploratory", "verification_status": "proposed",
                                                 "created_at": "2026"}), "utf-8")
    s = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    with pytest.raises(EvaluationRejected):
        run(s, "validated", register_db=False, runs_dir=tmp_path / "runs", models_dir=tmp_path / "models")
    assert not (tmp_path / "runs").exists() and not (tmp_path / "models").exists()


def test_dirty_code_run_never_stands_in_for_a_clean_run(tmp_path):
    from exampredict.evaluation.final import find_identical

    old = tmp_path / "20260101T000000Z-aaaaaaaa"
    old.mkdir()
    (old / "run.json").write_text(json.dumps({"kind": "final_backtest", "result_sha256": "r" * 64,
                                              "code": {"commit": "c1", "dirty": True}}), "utf-8")
    assert find_identical(tmp_path, "r" * 64, {"commit": "c1", "dirty": False}) is None
    assert find_identical(tmp_path, "r" * 64, {"commit": "c2", "dirty": True}) is None
    assert find_identical(tmp_path, "x" * 64, {"commit": "c1", "dirty": True}) is None
    hit = find_identical(tmp_path, "r" * 64, {"commit": "c1", "dirty": True})
    assert hit is not None and hit["created"] is False and hit["path"] == str(old)
