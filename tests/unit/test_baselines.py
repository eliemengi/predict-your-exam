# Synthetic example documents and exam records.
"""Baselines, metrics, evaluation framework, heuristic and expert gate (synthetic fixtures)."""
import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import pytest

from exampredict.baselines import expert
from exampredict.baselines.heuristic import heuristic_pred, heuristic_scores
from exampredict.baselines.models import (Context, Pred, b0_uniform, b1_persistence, b2_frequency, b3_beta_binomial,
                                          b4_recency, b5_share, b6_semester, normalise, registry)
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.evaluation import metrics as M
from exampredict.evaluation.framework import (evaluate, leakage_checks, make_folds, paired_comparison, run_fold,
                                              sensitivity, summarize)
from exampredict.evaluation.runs import EvaluationRejected, load_config, select_snapshot
from exampredict.evaluation.temporal import TemporalLeakageError

NAN = float("nan")
U = ("A", "B", "C")
CFG = load_config()


def ex(key, date, sem, present, share, attempt="unknown"):
    return ExamLabels(key, dt.date.fromisoformat(date), sem, attempt, dict(zip(U, present)), dict(zip(U, share)))


E1 = ex("E1", "2023-12-11", "WS2023/24", (1, 0, 1), (0.6, 0.0, 0.4))
E2 = ex("E2", "2024-06-01", "SS2024", (1, 1, 0), (0.5, 0.5, 0.0))
E3 = ex("E3", "2024-12-01", "WS2024/25", (0, 1, 1), (0.0, 0.3, 0.7))
E4 = ex("E4", "2025-05-01", "SS2025", (1, 1, 1), (0.2, 0.3, 0.5), "main")
E5 = ex("E5", "2025-06-23", "SS2025", (1, 0, 1), (0.5, 0.0, 0.5), "resit")
MISSING = ex("EM", "2024-03-01", "WS2023/24", (NAN, NAN, NAN), (NAN, NAN, NAN))
TABLE = LabelTable("topic", list(U), [E1, E2, E3, E4, E5])
CTX_WS = Context("T", "WS", U)
CTX_SS = Context("T", "SS", U)


# --------------------------------------------------------------------------- baselines
def test_b2_counts_and_missing_is_not_absent():
    out = b2_frequency([E1, MISSING, E2, E3], CTX_WS)
    assert out["A"].details["num"] == 2 and out["A"].details["den"] == 3   # missing exam skipped
    assert out["A"].p == pytest.approx(2 / 3) and math.isnan(out["A"].share)
    assert b2_frequency([], CTX_WS)["A"].details["cold_start"]


def test_b3_beta_binomial_and_interval():
    out = b3_beta_binomial([E1, E2, E3], CTX_WS)
    assert out["B"].p == pytest.approx((2 + 1) / (3 + 2))
    lo, hi = out["B"].details["interval"]
    assert 0 < lo < out["B"].p < hi < 1
    strong = b3_beta_binomial([E1, E2, E3], CTX_WS, prior_alpha=10, prior_beta=10)
    assert strong["B"].p == pytest.approx(12 / 23)
    never = b3_beta_binomial([E1, E1, E1], CTX_WS)["B"]                   # never observed -> not impossible
    assert never.p > 0


def test_b4_recency_weights():
    out = b4_recency([E1, E2, E3], CTX_WS, half_life_exams=1.0)
    w = [0.25, 0.5, 1.0]
    assert out["A"].p == pytest.approx((w[0] + w[1] + 1) / (sum(w) + 2))
    flat = b4_recency([E1, E2, E3], CTX_WS, half_life_exams=None)
    assert flat["A"].p == pytest.approx(b3_beta_binomial([E1, E2, E3], CTX_WS)["A"].p)


def test_b5_variants_normalised_and_distinct():
    train = [E1, E2, E3]
    for variant in ("mean", "median", "rw", "cond"):
        out = b5_share(train, CTX_WS, variant=variant)
        assert sum(p.share for p in out.values()) == pytest.approx(1.0)
        assert all(p.share >= 0 and math.isnan(p.p) for p in out.values())
    mean = b5_share(train, CTX_WS, variant="mean")
    assert mean["A"].share == pytest.approx((0.6 + 0.5 + 0.0) / 3 / ((1.1 + 0.8 + 1.1) / 3))
    cond = b5_share(train, CTX_WS, variant="cond")["A"].details
    assert cond["cond_mean"] == pytest.approx(0.55) and cond["p_present"] == pytest.approx(3 / 5)
    shares, fb = normalise({"A": 0.0, "B": 0.0})
    assert fb and shares == {"A": 0.5, "B": 0.5}
    with pytest.raises(ValueError):
        b5_share(train, CTX_WS, variant="bogus")


def test_b6_semester_fallback_and_shrinkage():
    ws_only = b6_semester([E1, E3], CTX_SS)                                 # no SS exam -> overall rate
    assert ws_only["A"].details["fallback_overall"] and ws_only["A"].p == pytest.approx(ws_only["A"].details["p_all"])
    out = b6_semester([E1, E2, E3], CTX_WS, semester_shrinkage=2.0)
    p_all = (2 + 1) / (3 + 2)
    assert out["A"].p == pytest.approx((1 + 2 * p_all) / (2 + 2))


def test_b0_b1_and_cold_start():
    b0 = b0_uniform([E1, E2], CTX_WS)
    assert all(p.p == pytest.approx(4 / 6) for p in b0.values())          # pooled base rate, not 1/U
    assert sum(p.share for p in b0.values()) == pytest.approx(1)          # shares are a distribution...
    assert sum(p.p for p in b0.values()) != pytest.approx(1)              # ...occurrence probabilities are not
    b1 = b1_persistence([E1, E2], CTX_WS)
    assert b1["B"].p == 1.0 and b1["C"].p == 0.0 and b1["A"].details["source"] == "E2"
    assert b1_persistence([], CTX_WS)["A"].details["cold_start"]


def test_registry_checks_share_normalisation():
    reg = registry(CFG["defaults"])
    assert {"B0", "B1", "B2", "B3", "B4", "B5-mean", "B5-median", "B5-rw", "B5-cond", "B6"} == set(reg)
    assert all(b.method_kind == "baseline" for b in reg.values())
    bad = dataclasses.replace(reg["B5-mean"], fn=lambda t, c, **k: {u: Pred(NAN, 0.5, 0.5) for u in c.units})
    with pytest.raises(AssertionError):
        bad.predict([E1], CTX_WS)


# --------------------------------------------------------------------------- metrics
def test_ranking_tie_break_is_deterministic():
    assert M.ranking({"C": 0.5, "A": 0.5, "B": 0.9}) == ["B", "A", "C"]


def test_metric_values():
    ranked = ["A", "B", "C", "D"]
    present = {"A", "C"}
    assert M.precision_recall_at_k(ranked, present, 2) == (0.5, 0.5, 0.5)
    p, r, f = M.precision_recall_at_k(ranked, set(), 2)
    assert p == 0 and math.isnan(r) and math.isnan(f)                       # zero denominator -> nan
    assert M.coverage_at_k(ranked, {"A": 0.4, "B": 0.0, "C": 0.6, "D": 0.0}, 2) == pytest.approx(0.4)
    assert M.average_precision(ranked, present) == pytest.approx((1 + 2 / 3) / 2)
    assert M.ndcg(["C", "A", "B"], {"A": 0.4, "B": 0.0, "C": 0.6}) == pytest.approx(1.0)
    assert M.brier({"A": 0.8, "B": NAN}, {"A": 1.0, "B": 0.0}) == pytest.approx(0.04)
    e = M.share_errors({"A": 0.5, "B": 0.5}, {"A": 1.0, "B": 0.0})
    assert e == {"mae": 0.5, "rmse": 0.5, "tvd": 0.5}


def test_fold_metrics_excludes_missing_labels_and_uses_R():
    m = M.fold_metrics({"A": .9, "B": .1, "C": .5}, {"A": .5, "B": .2, "C": .3}, {"A": .9, "B": .1, "C": .5},
                       {"A": 1.0, "B": 0.0, "C": NAN}, {"A": 1.0, "B": 0.0, "C": NAN}, [3])
    assert m["n_units"] == 2 and m["precision@R"] == 1.0 and m["recall@3"] == 1.0


def test_aggregate_semester_weighting():
    agg = M.aggregate([1.0, 0.0, 0.0, NAN], [1.0, 0.5, 0.5, 1.0])
    assert agg["n"] == 3 and agg["mean"] == pytest.approx(1 / 3) and agg["weighted_mean"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- framework
def test_fold_schemes():
    ro = {f.test_key: f.train_keys for f in make_folds(TABLE, "rolling_origin")}
    assert ro["E5"] == ("E1", "E2", "E3", "E4") and "E1" not in ro
    sg = {f.test_key: f.train_keys for f in make_folds(TABLE, "semester_grouped")}
    assert sg["E5"] == ("E1", "E2", "E3")                                    # SS2025 main excluded for its resit
    mo = {f.test_key: f.train_keys for f in make_folds(TABLE, "main_only")}
    assert "E5" not in mo and all("E5" not in t for t in mo.values())


def test_fold_runner_enforces_cutoff():
    from exampredict.evaluation.framework import EvalFold

    reg = registry(CFG["defaults"])
    with pytest.raises(TemporalLeakageError):
        run_fold(reg["B3"], TABLE, EvalFold("x", "E3", E3.exam_date, ("E1", "E4")), [3])


class Spy:
    """Records what the framework hands to a predictor."""
    id, version, probabilistic, targets, params, method_kind = "SPY", 1, True, ("occurrence",), {}, "baseline"

    def __init__(self):
        self.seen = []

    def predict(self, train, ctx):
        self.seen.append((ctx.exam_key, [e.exam_key for e in train]))
        return {u: Pred(0.5, NAN, 0.5) for u in ctx.units}


def test_framework_passes_only_earlier_exams():
    spy = Spy()
    evaluate([spy], TABLE, ["rolling_origin", "semester_grouped", "main_only"], [2])
    dates = {e.exam_key: e.exam_date for e in TABLE.exams}
    assert spy.seen and all(dates[k] < dates[test] for test, train in spy.seen for k in train)


def test_leakage_checks_pass_for_baselines():
    preds = list(registry(CFG["defaults"]).values())
    res = evaluate(preds, TABLE, ["rolling_origin"], [2])
    checks = {c["check"]: c["status"] for c in leakage_checks(preds, TABLE, res, [2])}
    assert checks["train_exams_strictly_before_cutoff"] == "pass"
    assert checks["held_out_and_future_labels_do_not_change_predictions"] == "pass"
    assert checks["taxonomy_informed_by_all_exams"] == "warning"


def test_perturbation_check_detects_a_label_dependent_fold_bug(monkeypatch):
    """If the framework leaked the held-out exam into training, perturbing it must change predictions."""
    from exampredict.evaluation import framework as F

    preds = [registry(CFG["defaults"])["B2"]]
    real = F.run_fold

    def buggy(pred, table, fold, k):          # simulated framework bug: test exam included in training
        train = [table.by_key(x) for x in fold.train_keys] + [table.by_key(fold.test_key)]
        out = pred.predict(train, F.Context(fold.test_key, "WS", tuple(table.units)))
        r = real(pred, table, fold, k)
        r.predictions = {u: {**r.predictions[u], "p": out[u].p, "score": out[u].score} for u in table.units}
        return r
    monkeypatch.setattr(F, "run_fold", buggy)
    res = F.evaluate(preds, TABLE, ["rolling_origin"], [2])
    checks = {c["check"]: c["status"] for c in F.leakage_checks(preds, TABLE, res, [2])}
    assert checks["held_out_and_future_labels_do_not_change_predictions"] == "fail"


def test_evaluation_is_deterministic_and_summarised():
    preds = list(registry(CFG["defaults"]).values())
    a = evaluate(preds, TABLE, ["rolling_origin", "semester_grouped"], [2])
    b = evaluate(preds, TABLE, ["rolling_origin", "semester_grouped"], [2])
    assert [(r.predictor_id, r.test_key, json.dumps(r.metrics, sort_keys=True)) for r in a] == \
           [(r.predictor_id, r.test_key, json.dumps(r.metrics, sort_keys=True)) for r in b]
    s = summarize(a)
    row = s[(s.predictor == "B3") & (s.scheme == "rolling_origin") & (s.metric == "brier")].iloc[0]
    assert row.folds == 4 and row.n == 4 and not math.isnan(row.weighted_mean)
    assert math.isnan(s[(s.predictor == "B5-mean") & (s.metric == "brier")].iloc[0]["mean"])   # no p -> no Brier
    pc = paired_comparison(a, "B3", "brier", higher_is_better=False)
    assert set(pc.columns) >= {"wins", "ties", "losses"} and "B3" not in set(pc.predictor)


def test_sensitivity_variants():
    preds = list(registry(CFG["defaults"]).values())
    res = sensitivity(preds, TABLE, CFG["sensitivity"] | {"exclude_units": [["A"]]}, [2])
    ids = {r.predictor_id for r in res}
    assert {"B4[hl=inf]", "B5-rw[hl=1]", "B3[a=0.5,b=0.5]"} <= ids
    schemes = {r.scheme for r in res}
    assert "rolling_origin|without=E3" in schemes and "rolling_origin|exclude=A" in schemes
    excl = [r for r in res if r.scheme.endswith("exclude=A") and r.predictor_id == "B5-mean"][0]
    assert set(excl.predictions) == {"B", "C"}


def test_validated_selection_rejects_exploratory(tmp_path):
    from exampredict.config import Settings

    d = tmp_path / "data" / "datasets" / "exploratory_exam_topic" / "v1"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"dataset_id": "exploratory_exam_topic", "version": "v1",
                                                 "mode": "exploratory", "verification_status": "proposed",
                                                 "created_at": "2026"}), "utf-8")
    s = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    with pytest.raises(EvaluationRejected):
        select_snapshot(s, "validated")
    with pytest.raises(EvaluationRejected):
        select_snapshot(s, "validated", dataset_id="exploratory_exam_topic")
    assert select_snapshot(s, "exploratory")["version"] == "v1"


# --------------------------------------------------------------------------- heuristic
def _target(status_la="conditional", cur=1.0):
    rows = {}
    for u, reg_n, st in (("A", 4, "covered"), ("B", 0, "covered"), ("LA", 2, status_la)):
        rows[u] = {"scope_status": st, "cur_available": cur, "cur_regular_n": reg_n, "cur_supplementary_n": 1,
                   "cur_weeks_n": 1, "cur_lecture_units_n": 1, "cur_struct_recurrence_n": 0,
                   "cur_exam_statements_n": 0}
    return rows


def test_heuristic_scores_scenarios_and_semantics():
    t = LabelTable("topic", ["A", "B", "LA"], [ExamLabels("E1", dt.date(2024, 1, 1), "WS2023/24", "main",
                                                          {"A": 1, "B": 0, "LA": 1}, {"A": .5, "B": 0, "LA": .5})],
                   _target())
    h = CFG["heuristic"]
    inc = heuristic_scores(t, h, "la_included")
    exc = heuristic_scores(t, h, "la_excluded")
    assert exc["LA"]["score"] == 0 and inc["LA"]["score"] > 0
    assert inc["A"]["score"] > inc["B"]["score"]
    assert all(math.isnan(p.p) and math.isnan(p.share) for p in heuristic_pred(inc).values())
    with pytest.raises(ValueError):
        heuristic_scores(t, h, "la_conditional")                           # scope must be resolved explicitly
    t.target = _target(cur=0.0)
    with pytest.raises(ValueError):
        heuristic_scores(t, h, "la_included")


# --------------------------------------------------------------------------- expert gate
def test_expert_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(expert, "predictions_dir", lambda: tmp_path)
    units, tid = ["A", "B"], "test_target"
    with pytest.raises(expert.ExpertGateError):
        expert.require_expert_assessment(tid, check_db=False)
    f = tmp_path / "a.yaml"
    f.write_text(expert.template(tid, units), "utf-8")
    with pytest.raises(expert.ExpertGateError):                             # unfilled template
        expert.record(f, units, tid, register_db=False)
    filled = (expert.template(tid, units).replace("recorded_by: null", "recorded_by: Erika Musterfrau")
              .replace("written_before_model_output: null", "written_before_model_output: true")
              .replace("  A: null", "  A: 0.8").replace("  B: null", "  B: 0.3"))
    f.write_text(filled, "utf-8")
    with pytest.raises(expert.ExpertGateError, match="prior_exposure"):     # exposure must be stated
        expert.record(f, units, tid, register_db=False)
    filled = filled.replace("prior_exposure: null", "prior_exposure: Phase 4 retrospective baseline summary")
    f.write_text(filled, "utf-8")
    r = expert.record(f, units, tid, register_db=False)
    assert expert.require_expert_assessment(tid, units, check_db=False) == r["path"]
    payload = json.loads(Path(r["path"]).read_bytes())
    assert payload["blind"] is False and "not blind" in payload["exposure_note"]
    f.write_text(filled.replace("Erika Musterfrau", "claude (AI-assisted)"), "utf-8")
    with pytest.raises(expert.ExpertGateError):
        expert.record(f, units, tid, register_db=False)


def test_render_html_escapes_and_renders_tables():
    from exampredict.evaluation.runs import render_html

    md = ("# Title <x>\n\n> **PROVISIONAL** note\n\n- item `a<b`\n\n| h1 | h2 |\n|---|---|\n| <script> | 0.5 |\n")
    out = render_html(md, "t")
    assert "<h1>Title &lt;x&gt;</h1>" in out
    assert "<blockquote><strong>PROVISIONAL</strong> note</blockquote>" in out
    assert "<code>a&lt;b</code>" in out
    assert "<td>&lt;script&gt;</td>" in out and "<script>" not in out
    assert "<th>h1</th>" in out and "---" not in out
    assert "http" not in out   # self-contained, no external resources
