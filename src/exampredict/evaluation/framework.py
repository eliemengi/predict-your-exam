"""Exam-level chronological evaluation, reusable for baselines, heuristics and future ML models.

A predictor implements ``predict(train: list[ExamLabels], ctx: Context) -> dict[unit, Pred]``
plus the attributes ``id, version, method_kind, probabilistic, targets, params``.
The framework guarantees: training exams are strictly earlier than the held-out exam
(``assert_no_leakage``), splits are exam-level, and every fold records its source exams and cutoff.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from exampredict.baselines.models import Context, Pred
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.evaluation.metrics import aggregate, fold_metrics
from exampredict.evaluation.temporal import assert_no_leakage
from exampredict.features.dataset import semester_start

SCHEMES = ("rolling_origin", "semester_grouped", "main_only")
# How row histories are defined inside a fold (fold-local feature builders must follow this).
HISTORY_POLICY = {"rolling_origin": "all_prior", "semester_grouped": "prior_semesters", "main_only": "all_prior"}


class Predictor(Protocol):
    id: str
    version: int
    probabilistic: bool
    targets: tuple[str, ...]
    params: dict[str, Any]

    @property
    def method_kind(self) -> str: ...

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]: ...


@dataclass(frozen=True)
class EvalFold:
    scheme: str
    test_key: str
    cutoff: dt.date
    train_keys: tuple[str, ...]


def make_folds(table: LabelTable, scheme: str, min_train: int = 1) -> list[EvalFold]:
    exams = table.exams
    if len({e.exam_date for e in exams}) != len(exams):
        raise ValueError("two exams share a date; define an explicit ordering first")
    folds = []
    for i, e in enumerate(exams):
        prior = exams[:i]
        if scheme == "rolling_origin":
            train = prior
        elif scheme == "semester_grouped":   # same-semester exams (e.g. SS2025 main/resit) never train each other
            train = [p for p in prior if semester_start(p.semester) < semester_start(e.semester)]
        elif scheme == "main_only":          # known resits excluded from training and testing
            if e.attempt == "resit":
                continue
            train = [p for p in prior if p.attempt != "resit"]
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
        if len(train) >= min_train:
            folds.append(EvalFold(scheme, e.exam_key, e.exam_date, tuple(p.exam_key for p in train)))
    return folds


@dataclass
class FoldResult:
    predictor_id: str
    scheme: str
    test_key: str
    test_semester: str
    cutoff: dt.date
    train_keys: tuple[str, ...]
    metrics: dict[str, float]
    predictions: dict[str, dict[str, Any]] = field(default_factory=dict)
    fit: dict[str, Any] | None = None                              # model diagnostics (ML), JSON-able
    model: Any = field(default=None, repr=False, compare=False)    # fitted object (ML), not hashed


def run_fold(pred: Predictor, table: LabelTable, fold: EvalFold, k_values: list[int]) -> FoldResult:
    train = [table.by_key(k) for k in fold.train_keys]
    assert_no_leakage(train, fold.cutoff)
    test = table.by_key(fold.test_key)
    ctx = Context(test.exam_key, test.term, tuple(table.units), test.semester, test.attempt, test.exam_date,
                  HISTORY_POLICY[fold.scheme])
    out = pred.predict(train, ctx)
    last = getattr(pred, "last_fit", None)      # set by ML predictors during this predict() call
    units = [u for u in table.units if not math.isnan(test.present[u])]
    m = fold_metrics({u: out[u].p for u in units}, {u: out[u].share for u in units},
                     {u: out[u].score for u in units}, {u: test.present[u] for u in units},
                     {u: test.share[u] for u in units}, k_values)
    preds = {u: {"p": out[u].p, "share": out[u].share, "score": out[u].score, "y": test.present[u],
                 "s": test.share[u], "details": out[u].details} for u in table.units}
    return FoldResult(pred.id, fold.scheme, fold.test_key, test.semester, fold.cutoff, fold.train_keys, m, preds,
                      last.diagnostics if last else None, last.model if last else None)


def evaluate(predictors: list[Predictor], table: LabelTable, schemes: list[str], k_values: list[int],
             min_train: int = 1, scheme_label: str | None = None) -> list[FoldResult]:
    results = []
    for scheme in schemes:
        for fold in make_folds(table, scheme, min_train):
            for p in predictors:
                r = run_fold(p, table, fold, k_values)
                if scheme_label:
                    r.scheme = f"{scheme}|{scheme_label}"
                results.append(r)
    return results


def summarize(results: list[FoldResult]) -> pd.DataFrame:
    """Per predictor x scheme x metric: aggregate over folds. ``weighted_mean`` gives every semester
    the same total weight, so a main+resit pair from one semester counts once, not twice."""
    groups: dict[tuple[str, str], list[FoldResult]] = defaultdict(list)
    for r in results:
        groups[(r.predictor_id, r.scheme)].append(r)
    rows = []
    for (pid, scheme), rs in groups.items():
        per_sem = defaultdict(int)
        for r in rs:
            per_sem[r.test_semester] += 1
        weights = [1.0 / per_sem[r.test_semester] for r in rs]
        for metric in rs[0].metrics:
            agg = aggregate([r.metrics[metric] for r in rs], weights)
            rows.append({"predictor": pid, "scheme": scheme, "metric": metric, "folds": len(rs), **agg})
    return pd.DataFrame(rows)


def paired_comparison(results: list[FoldResult], reference: str, metric: str, higher_is_better: bool) -> pd.DataFrame:
    """Descriptive per-fold wins/ties/losses against a reference (no significance test: too few folds)."""
    ref = {(r.scheme, r.test_key): r.metrics[metric] for r in results if r.predictor_id == reference}
    rows = defaultdict(lambda: {"wins": 0, "ties": 0, "losses": 0, "n": 0})
    for r in results:
        if r.predictor_id == reference or (r.scheme, r.test_key) not in ref:
            continue
        a, b = r.metrics[metric], ref[(r.scheme, r.test_key)]
        if math.isnan(a) or math.isnan(b):
            continue
        d = (a - b) if higher_is_better else (b - a)
        key = (r.predictor_id, r.scheme)
        rows[key]["n"] += 1
        rows[key]["wins" if d > 1e-12 else "losses" if d < -1e-12 else "ties"] += 1
    return pd.DataFrame([{"predictor": k[0], "scheme": k[1], "metric": metric, "reference": reference, **v}
                         for k, v in sorted(rows.items())])


# --------------------------------------------------------------------------- sensitivity
def sensitivity(predictors: list, table: LabelTable, cfg: dict[str, Any], k_values: list[int],
                min_train: int = 1) -> list[FoldResult]:
    """Pre-declared sensitivity analyses (rolling origin only). Not used to choose parameters."""
    by_id = {p.id: p for p in predictors}
    out: list[FoldResult] = []
    variants = []
    for hl in cfg.get("half_life_exams", []):
        tag = "inf" if hl is None else f"{hl:g}"
        for bid in ("B4", "B5-rw"):
            if bid in by_id:
                variants.append(dataclasses.replace(by_id[bid], id=f"{bid}[hl={tag}]",
                                                    params={**by_id[bid].params, "half_life_exams": hl}))
    for a, b in cfg.get("prior", []):
        if "B3" in by_id:
            variants.append(dataclasses.replace(by_id["B3"], id=f"B3[a={a:g},b={b:g}]",
                                                params={**by_id["B3"].params, "prior_alpha": a, "prior_beta": b}))
    out += evaluate(variants, table, ["rolling_origin"], k_values, min_train, "param_grid")
    if cfg.get("leave_one_exam_out"):
        for e in table.exams:
            out += evaluate(predictors, table.without({e.exam_key}), ["rolling_origin"], k_values, min_train,
                            f"without={e.exam_key}")
    for drop in cfg.get("exclude_units", []):
        if set(drop) <= set(table.units):
            out += evaluate(predictors, table.restrict_units(set(drop)), ["rolling_origin"], k_values, min_train,
                            f"exclude={'+'.join(drop)}")
    return out


# --------------------------------------------------------------------------- leakage checks
def _perturbed(table: LabelTable, from_date: dt.date) -> LabelTable:
    exams = []
    for e in table.exams:
        if e.exam_date >= from_date:
            n = len(table.units)
            e = dataclasses.replace(e, present={u: 1.0 - v if not math.isnan(v) else v for u, v in e.present.items()},
                                    share={u: 1.0 / n for u in e.share})
        exams.append(e)
    return LabelTable(table.unit_kind, table.units, exams, table.target, table.snapshot)


def leakage_checks(predictors: list, table: LabelTable, results: list[FoldResult], k_values: list[int],
                   rows: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    checks = []
    dates = {e.exam_key: e.exam_date for e in table.exams}
    bad = [(r.predictor_id, r.test_key) for r in results if any(dates[k] >= r.cutoff for k in r.train_keys)]
    checks.append({"check": "train_exams_strictly_before_cutoff", "status": "pass" if not bad else "fail",
                   "detail": bad[:5] or f"{len(results)} fold results"})
    changed = []
    for fold in make_folds(table, "rolling_origin"):
        pert = _perturbed(table, fold.cutoff)
        for p in predictors:
            a = run_fold(p, table, fold, k_values).predictions
            b = run_fold(p, pert, fold, k_values).predictions
            if any(not _same(a[u][k], b[u][k]) for u in table.units for k in ("p", "share", "score")):
                changed.append((p.id, fold.test_key))
    checks.append({"check": "held_out_and_future_labels_do_not_change_predictions",
                   "status": "pass" if not changed else "fail", "detail": changed[:5] or "all folds"})
    # Same-semester leakage: in semester-grouped folds, perturbing every exam of the test semester
    # (e.g. the SS2025 main exam when the resit is held out) and everything later must not matter.
    changed = []
    for fold in make_folds(table, "semester_grouped"):
        test = table.by_key(fold.test_key)
        pert = _perturbed(table, semester_start(test.semester))
        for p in predictors:
            a = run_fold(p, table, fold, k_values).predictions
            b = run_fold(p, pert, fold, k_values).predictions
            if any(not _same(a[u][k], b[u][k]) for u in table.units for k in ("p", "share", "score")):
                changed.append((p.id, fold.test_key))
    checks.append({"check": "same_semester_labels_do_not_change_semester_grouped_predictions",
                   "status": "pass" if not changed else "fail", "detail": changed[:5] or "all folds"})
    if rows is not None:
        checks.append(_feature_cross_check(results, rows))
    checks.append({"check": "taxonomy_informed_by_all_exams", "status": "warning",
                   "detail": "taxonomy v1 and annotation conventions were designed after seeing all historical "
                             "exams; all historical results are retrospective and optimistic"})
    return checks


def _same(a: float, b: float, tol: float = 1e-12) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < tol


def _feature_cross_check(results: list[FoldResult], rows: pd.DataFrame) -> dict[str, Any]:
    """B2/B3 on rolling origin must equal the snapshot's independently computed history features."""
    idx = rows.set_index(["exam_id", "unit_id"])
    mism = []
    for r in results:
        if r.scheme != "rolling_origin" or r.predictor_id not in ("B2", "B3"):
            continue
        col = "hist_occ_rate" if r.predictor_id == "B2" else "hist_occ_rate_smoothed"
        if col not in idx.columns:
            continue
        for u, pr in r.predictions.items():
            if (r.test_key, u) in idx.index and not _same(pr["p"], float(idx.loc[(r.test_key, u), col]), 1e-9):
                # snapshot CSV stores 10 significant digits
                mism.append((r.predictor_id, r.test_key, u))
    return {"check": "baselines_match_snapshot_history_features", "status": "pass" if not mism else "fail",
            "detail": mism[:5] or "B2 = hist_occ_rate, B3 = hist_occ_rate_smoothed on every rolling-origin fold"}
