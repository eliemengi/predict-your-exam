"""Production model of the final examination: the method that the pre-declared backtest selected, fitted on all
labelled finals of the present course.

The body describes the past finals (mean shares, spread, occurrence rates, structure). It is no prediction of the coming
examination: that is a separate request behind a gate. Learned challengers are fitted as well and stored with their
parameters and their measured performance, so a later evaluation can promote them without new code."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import yaml

from exampredict.baselines.models import Context
from exampredict.config import PROJECT_ROOT
from exampredict.finalexam import diagnostics as D
from exampredict.finalexam import evidence as E
from exampredict.finalexam import labels as L
from exampredict.finalexam.backtest import BacktestError, load_protocol, predictors
from exampredict.finalexam.corpus import ROOT, load_corpus

SUPPORTED = ("B5-mean@current",)
CHALLENGERS = ("S-stack", "O-logit", "ML4-share@current")


def latest_backtest(root: Path | None = None) -> dict[str, Any]:
    """The run that belongs to the present labels, planning units and protocol."""
    root = root or ROOT
    _, psha = load_protocol()
    prop, units = L.load_proposals(), L.load_units()
    for p in sorted((root / "backtests").glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if (r["protocol"]["sha256"], r["labels"]["sha256"], r["units"]["sha256"]) == (psha, prop["sha256"], units.sha256):
            return r
    raise BacktestError("no backtest for the present labels and protocol; run `exampredict final backtest`")


def _performance(bt: dict[str, Any], method: str, metric: str) -> dict[str, Any]:
    """The legacy check holds the counterpart of a pooled method (``X@current`` -> ``X@all``)."""
    leg = bt["legacy_check"].get(method) or bt["legacy_check"].get(f"{method.split('@')[0]}@all") or {}
    return {**{part: bt[part].get(method, {}).get(metric) for part in ("development", "temporal_test")},
            "legacy_check": leg.get(metric)}


def fit(bt: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    share, occ = bt["selection"]["chosen"], bt["occurrence_selection"]["chosen"]
    if share not in SUPPORTED or occ != "B3@current":
        raise BacktestError(f"no production implementation for {share} / {occ}")
    proto, _ = load_protocol(bt["protocol"]["version"])
    units, prop, corpus = L.load_units(), L.load_proposals(), load_corpus(bt["corpus_id"], root)
    cur = proto["current_eras"]
    table, era_of = L.build_table(corpus, prop, units, cur + proto["legacy_eras"])
    now = [e for e in table.exams if era_of[e.exam_key] in cur]
    n, events = len(now), {e["event"]: e for e in corpus["events"]}
    occ_sets = D.occurrence_sets(prop, units, corpus)
    st = [D.structure_of(events[e.exam_key], occ_sets[e.exam_key]) for e in now]
    b3 = yaml.safe_load((PROJECT_ROOT / proto["baselines"]).read_text(encoding="utf-8"))["defaults"]
    challengers = {}
    for p in predictors(proto, era_of, cur, ["current"], E.sheet_tasks(corpus, proto["sheet_headings"])):
        if p.id in CHALLENGERS:
            p.predict(table.exams, Context("fit", "WS", tuple(table.units)))          # fitted parameters only
            metric = "share_tvd" if "share" in p.targets else "brier"
            challengers[p.id] = {"method_kind": p.method_kind, "metric": metric, "performance": _performance(bt, p.id, metric),
                                 "fit": p.last_fit.diagnostics if p.last_fit else None}
    return {"kind": "final_exam_model", "notice": "description of past finals; not a prediction of the coming examination",
            "method": share, "method_kind": bt["method_kinds"][share], "occurrence_method": occ,
            "evaluation": bt["run_id"], "protocol": bt["protocol"], "corpus_id": bt["corpus_id"], "labels": bt["labels"],
            "units": bt["units"], "status": bt["status"], "training_exams": [e.exam_key for e in now],
            "shares": {u: round(sum(e.share[u] for e in now) / n, 6) for u in table.units},
            "share_range": {u: [round(min(e.share[u] for e in now), 4), round(max(e.share[u] for e in now), 4)] for u in table.units},
            "shares_by_examiner_era": {g: {u: round(sum(e.share[u] for e in es) / len(es), 4) for u in table.units}
                                       for g in cur if (es := [e for e in now if era_of[e.exam_key] == g])},
            "occurrence": {u: round((b3["prior_alpha"] + sum(e.present[u] for e in now)) /
                                    (b3["prior_alpha"] + b3["prior_beta"] + n), 4) for u in table.units},
            "structure": {k: round(statistics.median(s[k] for s in st), 2) for k in D.STRUCTURE},
            "performance": {"share_tvd": _performance(bt, share, "share_tvd"), "brier": _performance(bt, occ, "brier"),
                            "log_loss": _performance(bt, occ, "log_loss")},
            "challengers": challengers}
