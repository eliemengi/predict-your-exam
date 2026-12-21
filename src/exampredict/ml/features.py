"""Fold-local feature construction for supervised models (Phase 5).

Every feature is recomputed INSIDE the fold from the training exams handed to the predictor,
with the same pure function the Phase 3 snapshot builder uses (``historical_features``):

- training row (exam e, unit u): history = training exams before e; under the
  ``prior_semesters`` policy (semester-grouped scheme) only training exams from semesters before
  e's semester;
- test row: history = the training exams (already restricted by the fold scheme).

Precomputed snapshot features are therefore never used for training or prediction. They serve
only as an independent cross-check (identical values where the definitions coincide).
Current-semester curriculum features (``cur_*``) are never used: they exist only for the target
row and cannot be assigned to historical exams.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import pandas as pd

from exampredict.baselines.models import Context
from exampredict.baselines.table import ExamLabels
from exampredict.features.config import FeatureConfig, load_feature_config
from exampredict.features.dataset import semester_start
from exampredict.features.historical import Obs, historical_features

NAN = float("nan")
POLICIES = ("all_prior", "prior_semesters")
# Features that can be rebuilt from exam labels alone (vehicle labels are not in the snapshot table).
DERIVED = ["cond_share"]


def hist_params(fcfg: FeatureConfig | None = None) -> dict[str, Any]:
    return dict((fcfg or load_feature_config()).historical)


def _history(exams: list[ExamLabels], date: dt.date | None, semester: str, policy: str) -> list[ExamLabels]:
    if policy not in POLICIES:
        raise ValueError(f"unknown history policy {policy!r}")
    out = [e for e in exams if date is None or e.exam_date < date]
    if policy == "prior_semesters" and semester:
        out = [e for e in out if semester_start(e.semester) < semester_start(semester)]
    return out


def ctx_features(semester: str, attempt: str) -> dict[str, float]:
    """Context known before the exam takes place (same definition as the snapshot builder)."""
    return {"ctx_is_ws": 1.0 if semester.startswith("WS") else 0.0,
            "ctx_is_resit": {"main": 0.0, "resit": 1.0}.get(attempt, NAN)}


def unit_features(history: list[ExamLabels], unit: str, cutoff: dt.date, term: str,
                  params: dict[str, Any]) -> dict[str, float]:
    obs = [Obs(e.exam_key, e.exam_date, e.term, e.present[unit], e.share[unit], NAN) for e in history]
    f, _ = historical_features(cutoff, term, obs, params)
    f.pop("hist_vehicle_rate", None)        # vehicle labels are not part of the label table
    cond = f["hist_share_mean_cond"]
    f["cond_share"] = f["hist_occ_rate_smoothed"] * (0.0 if math.isnan(cond) else cond)
    return f


def _labelled_n(history: list[ExamLabels], unit: str) -> int:
    return sum(1 for e in history if not math.isnan(e.present[unit]))


def training_frame(train: list[ExamLabels], units: tuple[str, ...] | list[str], policy: str,
                   params: dict[str, Any]) -> pd.DataFrame:
    """One row per (training exam, unit) with fold-local features, targets and provenance."""
    rows = []
    for e in train:
        hist = _history(train, e.exam_date, e.semester, policy)
        for u in units:
            f = unit_features(hist, u, e.exam_date, e.term, params)
            rows.append({"exam_key": e.exam_key, "unit": u, "y": e.present[u], "s": e.share[u],
                         "n_hist": _labelled_n(hist, u), "history": ";".join(h.exam_key for h in hist),
                         **f, **ctx_features(e.semester, e.attempt)})
    return pd.DataFrame(rows)


def holdout_frame(train: list[ExamLabels], ctx: Context, params: dict[str, Any]) -> pd.DataFrame:
    """Feature rows for the held-out exam: history = training exams (scheme-restricted)."""
    hist = _history(train, ctx.exam_date, ctx.semester, ctx.history_policy)
    cutoff = ctx.exam_date or (max(e.exam_date for e in train) + dt.timedelta(days=1) if train
                               else dt.date.max)
    rows = []
    for u in ctx.units:
        f = unit_features(hist, u, cutoff, ctx.term, params)
        rows.append({"exam_key": ctx.exam_key, "unit": u, "n_hist": _labelled_n(hist, u),
                     "history": ";".join(h.exam_key for h in hist), **f,
                     **ctx_features(ctx.semester, ctx.attempt)})
    return pd.DataFrame(rows)
