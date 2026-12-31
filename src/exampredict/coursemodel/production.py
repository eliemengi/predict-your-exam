"""Production model of a course: the methods that the pre-declared backtest selected, fitted on all labelled past papers.

The body describes past papers (point shares, occurrence, structure, dependencies between task families). It is no prediction of
the coming examination; that is a separate request behind a gate. Methods that were evaluated but not selected keep their
measured performance and, for learned models, their parameters, so a later evaluation can promote them without new code."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from exampredict.baselines.models import Context
from exampredict.coursemodel import backtest as B
from exampredict.coursemodel import corpus as C

PLANNING = "B5-mean@all"            # shares behind the plan of a practice paper; ``planning_shares: selected`` uses the selected method
LEARNED = ("ML1-core+topic@all", "ML4-share@all", "S-stack", "O-logit")
CHALLENGERS = {"unit": ("R-source@all", "B5-rw@all", *LEARNED), "method": ("R-source@all", *LEARNED)}


def performance(run: dict[str, Any], kind: str, method: str, metric: str) -> dict[str, Any]:
    t = run["tables"][kind]
    out: dict[str, Any] = {}
    for part in ("development", "temporal_test", "older_era"):
        row = t[part].get(method) or (t[part].get(f"{method.split('@')[0]}@all") if part == "older_era" else None)
        if row and metric in row:
            out[part] = row[metric]
    return out


def _fit(pred: Any, table: Any, field: str) -> dict[str, float]:
    p = pred.predict(table.exams, Context("fit", "WS", tuple(table.units)))
    out = {u: getattr(p[u], field) for u in table.units}
    if any(v is None for v in out.values()):
        raise B.BacktestError(f"{pred.id} gives no {field}")
    return {u: float(v) for u, v in out.items()}


def fit(store: Path, run: dict[str, Any] | None = None) -> dict[str, Any]:
    run = run or B.latest_run(store)
    c = C.load(store)
    if run["corpus"]["corpus_id"] != c.corpus_id:
        raise B.BacktestError("the evaluation belongs to another corpus")
    if bad := [x["check"] for t in run["tables"].values() for x in t["leakage_checks"] if x["status"] != "pass"]:
        raise B.BacktestError(f"failed leakage checks: {bad}")
    proto, _ = B.load_protocol(run["protocol"]["version"])
    metric = proto["primary_metric"]
    planning = B.settings(store).get("planning_shares", PLANNING)
    out: dict[str, Any] = {
        "kind": "course_model", "notice": "description of past papers; not a prediction of the coming examination", "status": run["status"],
        "evaluation": run["run_id"], "protocol": run["protocol"], "corpus_id": c.corpus_id, "training_papers": c.order,
        "effective_papers": {k: run["corpus"][k] for k in ("effective_papers", "effective_papers_current_era")}}
    for kind in proto["label_kinds"]:
        t, table = run["tables"][kind], C.label_table(c, kind)
        preds = {p.id: p for p in B.predictors(proto, c.era_of, c.current_era, c, kind)}
        share, occ = t["selection"]["chosen"], t["occurrence_selection"]["chosen"]
        s = _fit(preds[share], table, "share")
        tot = sum(s.values())
        source = share if planning == "selected" else planning
        if source not in preds:
            raise B.BacktestError(f"planning_shares: unknown method {source!r}")
        mean = _fit(preds[source], table, "share")
        ch = {}
        for pid in CHALLENGERS[kind]:
            if pid not in preds or pid in (share, occ):
                continue
            p = preds[pid]
            m = metric["share"] if "share" in p.targets else metric["occurrence"]
            p.predict(table.exams, Context("fit", "WS", tuple(table.units)))
            fitted = getattr(p, "last_fit", None)
            ch[pid] = {"method_kind": p.method_kind, "metric": m, "performance": performance(run, kind, pid, m),
                       "fit": fitted.diagnostics if fitted else None}
        body = {"method": share, "method_kind": t["method_kinds"][share], "occurrence_method": occ,
                "occurrence_method_kind": t["method_kinds"][occ], "shares": {u: round(v / tot, 6) for u, v in s.items()},
                "expected_shares": {u: round(v, 6) for u, v in mean.items()},
                "occurrence": {u: round(v, 4) for u, v in _fit(preds[occ], table, "p").items()},
                "performance": {metric["share"]: performance(run, kind, share, metric["share"]),
                                metric["occurrence"]: performance(run, kind, occ, metric["occurrence"])},
                "default_performance": {metric["share"]: performance(run, kind, proto["selection"]["default"], metric["share"]),
                                        metric["occurrence"]: performance(run, kind, proto["occurrence_selection"]["default"], metric["occurrence"])},
                "challengers": ch}
        if source != PLANNING:
            body["expected_shares_method"] = source
        out |= body if kind == "unit" else {"task_families": body}
    st = run["analyses"]["structure"]
    out["structure"] = {k: st[k] for k in ("method_kind", "median_current", "range_current", "total_points_current")}
    dep = run["analyses"]["dependencies"]
    out["dependencies"] = {k: dep[k] for k in ("method_kind", "folds", "log_loss", "folds_transition_better", "transitions")}
    return out
