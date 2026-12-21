# Synthetic example documents and exam records.
"""Phase 5 models: determinism, fold-local preprocessing, leakage, fallbacks, bounds, artifacts.

Synthetic fixtures only (software correctness); never mixed with the real examination data.
"""
import dataclasses
import datetime as dt
import json
import math

import numpy as np
import pytest

from exampredict.baselines.models import Context, b3_beta_binomial, b5_share, registry
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.evaluation.framework import evaluate, leakage_checks, make_folds, run_fold
from exampredict.evaluation.runs import EvaluationRejected, load_config
from exampredict.features.historical import Obs, historical_features
from exampredict.ml import artifacts
from exampredict.ml.features import ctx_features, hist_params, holdout_frame, training_frame
from exampredict.ml.models import MLPredictor, build
from exampredict.ml.runs import load_ml_config

NAN = float("nan")
U = ("A", "B", "C", "D")
CFG = load_ml_config()
HIST = hist_params()


def ex(key, date, sem, present, share, attempt="unknown"):
    return ExamLabels(key, dt.date.fromisoformat(date), sem, attempt, dict(zip(U, present)), dict(zip(U, share)))


EXAMS = [
    ex("E1", "2022-12-01", "WS2022/23", (1, 0, 1, 0), (0.6, 0.0, 0.4, 0.0)),
    ex("E2", "2023-06-01", "SS2023", (1, 1, 0, 0), (0.5, 0.5, 0.0, 0.0)),
    ex("E3", "2023-12-11", "WS2023/24", (1, 0, 1, 1), (0.4, 0.0, 0.3, 0.3)),
    ex("E4", "2024-06-01", "SS2024", (1, 1, 1, 0), (0.3, 0.3, 0.4, 0.0)),
    ex("E5", "2025-05-01", "SS2025", (1, 0, 1, 0), (0.5, 0.0, 0.5, 0.0), "main"),
    ex("E6", "2025-06-23", "SS2025", (0, 1, 1, 0), (0.0, 0.4, 0.6, 0.0), "resit"),
    ex("E7", "2025-12-01", "WS2025/26", (1, 0, 1, 1), (0.4, 0.0, 0.4, 0.2), "main"),
]
TABLE = LabelTable("topic", list(U), EXAMS)
MODELS = {m.id: m for m in build(CFG, HIST)}


def ctx_for(e, policy="all_prior"):
    return Context(e.exam_key, e.term, U, e.semester, e.attempt, e.exam_date, policy)


def fresh(mid):
    return dataclasses.replace(MODELS[mid], last_fit=None)


# --------------------------------------------------------------------------- fold-local features
def test_training_rows_use_only_earlier_exams_and_respect_semester_policy():
    tr = training_frame(EXAMS[:6], U, "all_prior", HIST)
    for _, r in tr.iterrows():
        e = next(x for x in EXAMS if x.exam_key == r.exam_key)
        hist = [k for k in r.history.split(";") if k]
        assert all(next(x for x in EXAMS if x.exam_key == k).exam_date < e.exam_date for k in hist)
    e6 = tr[(tr.exam_key == "E6") & (tr.unit == "A")].iloc[0]
    assert "E5" in e6.history.split(";")                       # all_prior: same-semester main is history
    tr2 = training_frame(EXAMS[:6], U, "prior_semesters", HIST)
    e6 = tr2[(tr2.exam_key == "E6") & (tr2.unit == "A")].iloc[0]
    assert "E5" not in e6.history.split(";")                   # semester-grouped: it is not
    te = holdout_frame(EXAMS[:5], ctx_for(EXAMS[5], "prior_semesters"), HIST)
    assert "E5" not in te.history.iloc[0].split(";")


def test_fold_local_features_equal_phase3_definition():
    tr = training_frame(EXAMS[:4], U, "all_prior", HIST)
    row = tr[(tr.exam_key == "E4") & (tr.unit == "D")].iloc[0]
    obs = [Obs(e.exam_key, e.exam_date, e.term, e.present["D"], e.share["D"], NAN) for e in EXAMS[:3]]
    ref, _ = historical_features(EXAMS[3].exam_date, "SS", obs, HIST)
    for k, v in ref.items():
        if k != "hist_vehicle_rate":
            assert (math.isnan(v) and math.isnan(row[k])) or row[k] == pytest.approx(v)
    assert ctx_features("SS2025", "resit") == {"ctx_is_ws": 0.0, "ctx_is_resit": 1.0}
    assert math.isnan(ctx_features("WS2023/24", "unknown")["ctx_is_resit"])


# --------------------------------------------------------------------------- fitting
@pytest.mark.parametrize("mid", ["ML1-core", "ML1-core+topic", "ML2-tree", "ML3-eb", "ML4-share"])
def test_deterministic_fit_and_artifact(mid, tmp_path):
    a, b = fresh(mid), fresh(mid)
    pa = a.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    pb = b.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    assert a.last_fit.diagnostics["status"] == "fitted"
    assert json.dumps(a.last_fit.diagnostics, sort_keys=True) == json.dumps(b.last_fit.diagnostics, sort_keys=True)
    assert all((math.isnan(pa[u].p) and math.isnan(pb[u].p)) or pa[u].p == pb[u].p for u in U)
    sa = artifacts.save(a.last_fit.model, "r", mid, "s", "t", tmp_path / "a")
    sb = artifacts.save(b.last_fit.model, "r", mid, "s", "t", tmp_path / "b")
    assert sa["sha256"] == sb["sha256"]


@pytest.mark.parametrize("mid", ["ML1-freq", "ML1-recency", "ML1-core", "ML1-core+topic", "ML2-tree", "ML3-eb"])
def test_probabilities_in_bounds(mid):
    m = fresh(mid)
    for i in range(1, len(EXAMS)):
        out = m.predict(EXAMS[:i], ctx_for(EXAMS[i]))
        assert all(0.0 <= p.p <= 1.0 and math.isnan(p.share) for p in out.values())


def test_share_blend_normalised_nonnegative_and_fallback():
    m = fresh("ML4-share")
    out = m.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    assert m.last_fit.diagnostics["status"] == "fitted"
    assert sum(p.share for p in out.values()) == pytest.approx(1.0)
    assert all(p.share >= 0 and math.isnan(p.p) for p in out.values())
    assert all(w >= 0 for w in m.last_fit.diagnostics["weights"].values())
    out = m.predict(EXAMS[:2], ctx_for(EXAMS[2]))                 # too little history -> B5-mean
    ref = b5_share(EXAMS[:2], ctx_for(EXAMS[2]), "mean")
    assert m.last_fit.diagnostics["status"] == "fallback" and m.last_fit.diagnostics["fallback_to"] == "B5-mean"
    assert all(out[u].share == ref[u].share for u in U)


def test_preprocessing_fitted_on_training_rows_only():
    m = fresh("ML1-core")
    m.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    d = m.last_fit.diagnostics
    tr = training_frame(EXAMS[:6], U, "all_prior", HIST)
    rows = tr[tr.n_hist >= 1]
    assert d["n_rows"] == len(rows)
    assert d["scaler_mean"]["hist_occ_rate_smoothed"] == pytest.approx(rows.hist_occ_rate_smoothed.mean())
    assert d["imputer_median"]["hist_recent_rate"] == pytest.approx(rows.hist_recent_rate.median())
    # changing the held-out exam's own context cannot change the fitted model
    other = Context("X", "SS", U, "SS2030", "resit", dt.date(2030, 6, 1), "all_prior")
    m2 = fresh("ML1-core")
    m2.predict(EXAMS[:6], other)
    assert m2.last_fit.diagnostics["coefficients"] == d["coefficients"]


def test_insufficient_history_falls_back_to_b3_and_is_recorded():
    m = fresh("ML1-core")
    out = m.predict(EXAMS[:2], ctx_for(EXAMS[2]))
    ref = b3_beta_binomial(EXAMS[:2], ctx_for(EXAMS[2]))
    d = m.last_fit.diagnostics
    assert d["status"] == "fallback" and d["fallback_to"] == "B3" and "usable history" in d["reason"]
    assert all(out[u].p == ref[u].p and out[u].details["fallback"] == "B3" for u in U)
    eb = fresh("ML3-eb")
    eb.predict(EXAMS[:1], ctx_for(EXAMS[1]))
    assert eb.last_fit.diagnostics["status"] == "fallback"


def test_single_class_training_falls_back():
    always = [dataclasses.replace(e, present=dict.fromkeys(U, 1.0)) for e in EXAMS]
    m = fresh("ML1-core")
    m.predict(always[:6], ctx_for(always[6]))
    assert m.last_fit.diagnostics["status"] == "fallback" and "single class" in m.last_fit.diagnostics["reason"]


def test_constant_unit_and_missing_features_are_handled():
    # unit A nearly constant, attempt unknown everywhere (ctx_is_resit all NaN), one unlabelled unit row
    exams = [dataclasses.replace(e, attempt="unknown") for e in EXAMS]
    exams[3] = dataclasses.replace(exams[3], present={**exams[3].present, "B": NAN},
                                   share=dict.fromkeys(U, NAN))
    for mid in ("ML1-core", "ML2-tree", "ML4-share"):
        m = fresh(mid)
        out = m.predict(exams[:6], ctx_for(exams[6]))
        assert m.last_fit.diagnostics["status"] == "fitted", mid
        assert all(not math.isnan(p.score) for p in out.values())
    m = fresh("ML1-core")
    m.predict(exams[:6], ctx_for(exams[6]))
    tr = training_frame(exams[:6], U, "all_prior", HIST)
    assert m.last_fit.diagnostics["n_rows"] == int(((tr.n_hist >= 1) & tr.y.notna()).sum())


def test_eb_estimates_hyperparameters_from_training_exams_only():
    m = fresh("ML3-eb")
    m.predict(EXAMS[:4], ctx_for(EXAMS[4]))
    d = m.last_fit.diagnostics
    assert d["train_exams_used"] == ["E1", "E2", "E3", "E4"]
    assert d["log_marginal_likelihood"] >= d["log_marginal_likelihood_beta11"] - 1e-9   # MLE >= Beta(1,1)
    lo, hi = CFG["models"]["ML3-eb"]["params"]["bounds"]
    assert lo <= d["alpha"] <= hi and lo <= d["beta"] <= hi


def test_tree_rules_and_leaf_counts_are_reported():
    m = fresh("ML2-tree")
    m.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    d = m.last_fit.diagnostics
    assert d["depth"] <= 2 and "class" in d["rules"]
    assert sum(v["n"] for v in d["leaves"].values()) == d["n_rows"]
    assert all(v["n"] >= CFG["models"]["ML2-tree"]["params"]["min_samples_leaf"] or d["depth"] == 0
               for v in d["leaves"].values())


# --------------------------------------------------------------------------- leakage via the framework
def test_ml_predictors_pass_future_and_same_semester_perturbation():
    preds = [fresh(m) for m in ("ML1-core", "ML2-tree", "ML3-eb", "ML4-share")]
    results = evaluate(preds, TABLE, ["rolling_origin", "semester_grouped"], [2], 1)
    checks = {c["check"]: c["status"] for c in leakage_checks(preds, TABLE, results, [2])}
    assert checks["held_out_and_future_labels_do_not_change_predictions"] == "pass"
    assert checks["same_semester_labels_do_not_change_semester_grouped_predictions"] == "pass"
    sg = [r for r in results if r.scheme == "semester_grouped" and r.test_key == "E6"]
    assert sg and all("E5" not in r.train_keys for r in sg)
    for r in sg:
        if r.fit and r.fit["status"] == "fitted" and "history_policy" in r.fit:
            assert r.fit["history_policy"] == "prior_semesters"


def test_semester_policy_changes_exactly_the_same_semester_rows():
    """Precomputed (all-prior) features would embed the SS2025 main exam in the resit row's history;
    the prior-semesters policy removes it there and changes nothing else."""
    a = training_frame(EXAMS[:6], U, "all_prior", HIST).set_index(["exam_key", "unit"])
    b = training_frame(EXAMS[:6], U, "prior_semesters", HIST).set_index(["exam_key", "unit"])
    diff = {k for k in a.index if a.loc[k, "history"] != b.loc[k, "history"]}
    assert diff == {("E6", u) for u in U}
    assert any(a.loc[("E6", u), "hist_n_prev"] != b.loc[("E6", u), "hist_n_prev"] for u in U)


def test_predictor_holds_no_corpus_reference():
    for m in MODELS.values():
        for f in dataclasses.fields(m):
            v = getattr(m, f.name)
            assert not isinstance(v, (LabelTable, ExamLabels, list)) or all(isinstance(x, str) for x in v)


def test_fallback_folds_are_kept_not_dropped():
    m = fresh("ML1-core")
    res = evaluate([m], TABLE, ["rolling_origin"], [2], 1)
    assert len(res) == len(make_folds(TABLE, "rolling_origin"))
    assert {r.fit["status"] for r in res} == {"fallback", "fitted"}


def test_with_params_creates_independent_variant():
    v = MODELS["ML1-core"].with_params("C=1", C=1.0)
    assert v.id == "ML1-core[C=1]" and v.params["C"] == 1.0 and MODELS["ML1-core"].params["C"] == 0.1


# --------------------------------------------------------------------------- artifacts
def test_artifact_guard_refuses_tampering_and_traversal(tmp_path):
    m = fresh("ML1-core")
    m.predict(EXAMS[:6], ctx_for(EXAMS[6]))
    a = artifacts.save(m.last_fit.model, "run1", "ML1-core", "rolling_origin", "E7", tmp_path)
    model = artifacts.load(a["path"], a["sha256"], tmp_path)
    x = training_frame(EXAMS[:6], U, "all_prior", HIST)
    assert np.allclose(model.predict_proba(x[MODELS["ML1-core"].features])[:, 1],
                       m.last_fit.model.predict_proba(x[MODELS["ML1-core"].features])[:, 1])
    with pytest.raises(FileExistsError):                                  # append-only
        artifacts.save(m.last_fit.model, "run1", "ML1-core", "rolling_origin", "E7", tmp_path)
    with pytest.raises(artifacts.ArtifactRefused):
        artifacts.load(a["path"], "0" * 64, tmp_path)
    with pytest.raises(artifacts.ArtifactRefused):
        artifacts.load("../outside.joblib", a["sha256"], tmp_path)
    p = tmp_path / a["path"]
    p.write_bytes(p.read_bytes() + b"x")                                  # tampered
    with pytest.raises(artifacts.ArtifactRefused):
        artifacts.load(a["path"], a["sha256"], tmp_path)
    j = artifacts.save({"alpha": 1.0}, "run1", "ML3-eb", "rolling_origin", "E7", tmp_path)
    assert j["path"].endswith(".json") and artifacts.load(j["path"], j["sha256"], tmp_path) == {"alpha": 1.0}


# --------------------------------------------------------------------------- modes
def test_validated_ml_run_rejects_unverified(tmp_path):
    from exampredict.config import Settings
    from exampredict.ml.runs import run

    d = tmp_path / "data" / "datasets" / "exploratory_exam_topic" / "v1"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"dataset_id": "exploratory_exam_topic", "version": "v1",
                                                 "mode": "exploratory", "verification_status": "proposed",
                                                 "created_at": "2026"}), "utf-8")
    s = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    with pytest.raises(EvaluationRejected):
        run(s, "validated", register_db=False, runs_dir=tmp_path / "runs", models_dir=tmp_path / "models")
    assert not (tmp_path / "runs").exists() and not (tmp_path / "models").exists()


def test_config_is_fixed_a_priori_and_kinds_are_labelled():
    assert CFG["models"]["ML1-core"]["params"]["C"] == 0.1
    assert CFG["models"]["ML2-tree"]["params"]["max_depth"] == 2
    kinds = {m.id: m.method_kind for m in MODELS.values()}
    assert kinds["ML3-eb"] == "statistical" and all(k == "ml" for i, k in kinds.items() if i != "ML3-eb")
    assert set(registry(load_config()["defaults"])) >= set(CFG["evaluation"]["baselines"])
    assert isinstance(MODELS["ML1-core"], MLPredictor)
