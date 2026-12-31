"""Chronological backtest of the final-exam pipeline (protocol: config/evaluation/final_exam_backtest_v*.yaml).

Uses the existing framework (exam-level folds, training strictly before the held-out exam). Three separate parts:
development folds (choice of the method), one temporal test exam (reported only), and a check of the methods inside
the legacy era. The labels are unverified proposals, so every result is PROVISIONAL."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from exampredict.baselines.table import LabelTable
from exampredict.config import CONFIG_DIR, PROJECT_ROOT
from exampredict.evaluation.framework import FoldResult, evaluate, leakage_checks
from exampredict.finalexam import diagnostics as D
from exampredict.finalexam import evidence as E
from exampredict.finalexam import labels as L
from exampredict.finalexam.corpus import ROOT
from exampredict.finalexam.models import build_predictors
from exampredict.ml.features import hist_params

PROTOCOLS = {v: CONFIG_DIR / "evaluation" / f"final_exam_backtest_v{v}.yaml" for v in (1, 2)}
DEFAULT_PROTOCOL = 2
METRICS = ("share_tvd", "share_mae", "coverage@3", "coverage@5", "ndcg_share", "brier", "average_precision")


class BacktestError(RuntimeError):
    pass


def load_protocol(version: int = DEFAULT_PROTOCOL) -> tuple[dict[str, Any], str]:
    if version not in PROTOCOLS:
        raise BacktestError(f"unknown protocol version {version}; known: {sorted(PROTOCOLS)}")
    blob = PROTOCOLS[version].read_bytes()
    return yaml.safe_load(blob.decode("utf-8")), hashlib.sha256(blob).hexdigest()


def _yaml(rel: str) -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / rel).read_text(encoding="utf-8"))


def predictors(proto: dict[str, Any], era_of: dict[str, str], current: list[str], pools: list[str],
               tasks: list[E.SheetTask] | None = None, legacy_only: bool = False) -> list[Any]:
    out = build_predictors(_yaml(proto["baselines"]), _yaml(proto["ml"]), hist_params(), era_of, current, pools,
                           proto["era_prior"])
    if legacy_only:
        out = [p for p in out if not p.id.startswith("E-prior")]
    if proto.get("candidates"):
        out += E.build(proto["candidates"], era_of, current, tasks or [], legacy_only)
    return out


def _mean(res: list[FoldResult], metric: str) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in res:
        v = r.metrics.get(metric, math.nan)
        by.setdefault(r.predictor_id, [])
        if not math.isnan(v):
            by[r.predictor_id].append(v)
    return {k: sum(v) / len(v) for k, v in by.items() if v}


def add_log_loss(res: list[FoldResult], clip: float) -> None:
    """Log loss of the topic occurrences; probabilities are clipped so that one miss cannot be infinite."""
    for r in res:
        v = [(min(max(x["p"], clip), 1 - clip), x["y"]) for x in r.predictions.values() if not math.isnan(x["p"])]
        r.metrics["log_loss"] = -sum(math.log(p if y else 1 - p) for p, y in v) / len(v) if v else math.nan


def select_v2(rule: dict[str, Any], metric: str, dev: list[FoldResult], legacy: list[FoldResult]) -> dict[str, Any]:
    """Rule of protocol version 2 (margin, wins, legacy counterpart). The temporal test exam is not an argument."""
    per = {(r.predictor_id, r.test_key): r.metrics[metric] for r in dev}
    means, leg, default = _mean(dev, metric), _mean(legacy, metric), rule["default"]
    folds = sorted({r.test_key for r in dev})
    ref = leg[f"{default.split('@')[0]}@all"]
    rows = []
    for pid, mean in means.items():
        if pid == default:
            continue
        cp = rule["legacy_counterpart"].get(pid.split("@")[0])
        wins = sum(per[(pid, f)] < per[(default, f)] - 1e-12 for f in folds)
        cv = next((leg[k] for k in (f"{cp}@all", cp) if k in leg), None) if cp else None
        ok = wins >= rule["min_wins"] and cv <= ref + 1e-12 if cv is not None else wins == len(folds)
        rows.append({"method": pid, "mean": mean, "wins": wins, "folds": len(folds), "legacy": cv,
                     "eligible": mean <= means[default] - float(rule["margin"]) and ok})
    rows.sort(key=lambda r: (r["mean"], r["method"]))
    return {"metric": metric, "default": default, "default_mean": means[default], "legacy_default": ref,
            "chosen": next((r["method"] for r in rows if r["eligible"]), default), "candidates": rows}


def select(proto: dict[str, Any], dev: list[FoldResult], legacy: list[FoldResult]) -> dict[str, Any]:
    """Apply the pre-declared rule. The temporal test exam is not an argument, so it cannot influence the choice."""
    rule, metric = proto["selection"], proto["primary_metric"]["share"]
    per = {(r.predictor_id, r.test_key): r.metrics[metric] for r in dev}
    means, leg = _mean(dev, metric), _mean(legacy, metric)
    default = rule["default"]
    folds = sorted({r.test_key for r in dev})
    rows = []
    for pid in means:
        if pid == default:
            continue
        base = pid.split("@")[0]
        cp = rule["legacy_counterpart"].get(base)
        wins = sum(per[(pid, f)] < per[(default, f)] - 1e-12 for f in folds)
        ok_leg = cp is not None and leg[f"{cp}@all"] <= leg["B5-mean@all"] + 1e-12
        rows.append({"method": pid, "mean": means[pid], "wins": wins, "folds": len(folds), "legacy_ok": ok_leg,
                     "eligible": means[pid] < means[default] - 1e-12 and wins >= rule["min_wins"] and ok_leg})
    rows.sort(key=lambda r: (r["mean"], r["method"]))
    best = next((r["method"] for r in rows if r["eligible"]), default)
    return {"metric": metric, "default": default, "default_mean": means[default], "chosen": best, "candidates": rows}


def compute(table: LabelTable, era_of: dict[str, str], proto: dict[str, Any],
            tasks: list[E.SheetTask] | None = None) -> dict[str, Any]:
    cur, k = proto["current_eras"], proto["k_values"]
    preds = predictors(proto, era_of, cur, proto["pools"], tasks)
    want = set(proto["development_folds"]) | {proto["temporal_test"]}
    have = {e.exam_key for e in table.exams}
    if want - have:
        raise BacktestError(f"exams of the protocol have no labels: {sorted(want - have)}")
    res = [r for r in evaluate(preds, table, ["rolling_origin"], k) if r.test_key in want]
    dev = [r for r in res if r.test_key in proto["development_folds"]]
    test = [r for r in res if r.test_key == proto["temporal_test"]]
    lc = proto["legacy_check"]
    ltab = LabelTable(table.unit_kind, table.units, [e for e in table.exams if era_of[e.exam_key] == lc["era"]])
    lpreds = predictors(proto, era_of, [lc["era"]], ["all"], legacy_only=True)
    leg = evaluate(lpreds, ltab, ["rolling_origin"], k, min_train=int(lc["min_train"]))
    dates = {e.exam_key: e.exam_date for e in table.exams}
    late = [(r.predictor_id, r.test_key) for r in [*res, *leg] if any(dates[t] >= r.cutoff for t in r.train_keys)]
    checks = [{"check": "train_exams_strictly_before_cutoff_all_parts", "status": "fail" if late else "pass",
               "detail": late[:5] or f"{len(res) + len(leg)} fold results"}]
    # perturbation test on the current exams plus the latest legacy exams (all predictors, both pools)
    old = [e for e in table.exams if era_of[e.exam_key] not in cur][-4:]
    ctab = LabelTable(table.unit_kind, table.units, old + [e for e in table.exams if era_of[e.exam_key] in cur])
    checks += [c for c in leakage_checks(preds, ctab, [], k)
               if c["check"].endswith("predictions")]
    fitted: dict[str, dict[str, int]] = {}
    for part, rs in (("development", dev), ("temporal_test", test), ("legacy", leg)):
        for r in rs:
            if r.fit is not None:
                f = fitted.setdefault(r.predictor_id, {}).setdefault(f"{part}:{r.fit['status']}", 0)
                fitted[r.predictor_id][f"{part}:{r.fit['status']}"] = f + 1
    kinds = {p.id: p.method_kind for p in [*preds, *lpreds]}
    metrics = METRICS
    if proto["version"] >= 2:
        metrics = (*METRICS, "log_loss")
        add_log_loss([*res, *leg], float(proto["log_loss_clip"]))

    def table_of(rs: list[FoldResult]) -> dict[str, dict[str, float]]:
        ms = {m: _mean(rs, m) for m in metrics}
        return {pid: {m: round(ms[m][pid], 4) for m in metrics if pid in ms[m]}
                for pid in sorted({r.predictor_id for r in rs})}

    if proto["version"] >= 2:
        sel = {"selection": select_v2(proto["selection"], proto["primary_metric"]["share"], dev, leg),
               "occurrence_selection": select_v2(proto["occurrence_selection"], proto["primary_metric"]["occurrence"],
                                                 dev, leg)}
    else:
        sel = {"selection": select(proto, dev, leg)}

    return {"method_kinds": kinds, "development": table_of(dev), "temporal_test": table_of(test),
            "legacy_check": table_of(leg), "n_folds": {"development": len(proto["development_folds"]),
                                                       "temporal_test": 1, "legacy_check": len({r.test_key for r in leg})},
            "per_fold": {f"{r.predictor_id}|{r.test_key}": round(r.metrics["share_tvd"], 4) for r in res
                         if not math.isnan(r.metrics["share_tvd"])},
            **sel, "models_fitted": fitted, "leakage_checks": checks}


def analyses(corpus: dict[str, Any], prop: dict[str, Any], units: L.Units, table: LabelTable, era_of: dict[str, str],
             proto: dict[str, Any], tasks: list[E.SheetTask], result: dict[str, Any]) -> dict[str, Any]:
    from exampredict.annotation import load_taxonomy

    cur, k = proto["current_eras"], proto["k_values"]
    occ = D.occurrence_sets(prop, units, corpus)
    folds = proto["development_folds"]
    tax = load_taxonomy(L.TAXONOMY_PATH)
    dates = {e.exam_key: e.exam_date for e in table.exams}
    types = L.rule_types(L.engine_items(corpus, list(dates)), tax)
    # disputed labels: every alternative reading at once, simple methods only
    alt = {e: {r: a["topics"] for r, a in items.items()} for e, items in (prop.get("alternatives") or {}).items()}
    swapped = {**prop, "events": {e: {**t, **alt.get(e, {})} for e, t in prop["events"].items()}}
    atab, _ = L.build_table(corpus, swapped, units, cur + proto["legacy_eras"])
    simple = [p for p in predictors(proto, era_of, cur, proto["pools"], tasks) if p.method_kind != "ml"
              and "share" in p.targets]
    a = _mean([r for r in evaluate(simple, atab, ["rolling_origin"], k) if r.test_key in folds], "share_tvd")
    base = {m: v["share_tvd"] for m, v in result["development"].items() if m in a and "share_tvd" in v}
    last = max(dates.values())
    ex = E.exercise_shares(tasks, last)
    unmapped = sorted({t.title for t in tasks if t.unit is None})
    return {"era_relevance": D.era_relevance(table, era_of, occ, corpus, cur),
            "limits": D.limits_of_the_task(table, era_of, cur),
            "structure": D.structure_backtest(corpus, table, era_of, occ, folds, cur),
            "task_types": D.type_backtest(types, dates, era_of, folds, cur),
            "label_sensitivity": {"disputed_items": sum(len(v) for v in alt.values()),
                                  "tvd_change": {m: round(a[m] - base[m], 4) for m in sorted(base)},
                                  "best_simple_method": {"proposals": min(base, key=lambda m: (base[m], m)),
                                                         "alternatives": min(base, key=lambda m: (a[m], m))}},
            "exercise_evidence": {"shares_before_last_final": {u: round(v, 4) for u, v in sorted(ex.items())},
                                  "sheets": len({t.sheet for t in tasks}), "tasks": len(tasks),
                                  "unmapped_headings": len(unmapped)}}


def run(corpus: dict[str, Any], root: Path | None = None, version: int = DEFAULT_PROTOCOL,
        labels: Path | None = None) -> tuple[dict[str, Any], Path]:
    proto, psha = load_protocol(version)
    units, prop = L.load_units(), L.load_proposals(labels)
    if prop.get("corpus_id") and prop["corpus_id"] != corpus["corpus_id"]:
        raise BacktestError(f"{prop['file']} belongs to {prop['corpus_id']}, not to {corpus['corpus_id']}")
    table, era_of = L.build_table(corpus, prop, units, proto["current_eras"] + proto["legacy_eras"])
    tasks = E.sheet_tasks(corpus, proto["sheet_headings"]) if proto.get("sheet_headings") else []
    body = {"kind": "final_exam_backtest", "status": "PROVISIONAL (unverified AI-assisted labels)",
            "protocol": {"id": proto["protocol_id"], "version": proto["version"], "sha256": psha},
            "corpus_id": corpus["corpus_id"], "labels": {"file": prop["file"], "sha256": prop["sha256"],
                                                         "status": prop["status"]},
            "units": {"id": units.units_id, "version": units.version, "sha256": units.sha256},
            "exams": {e.exam_key: era_of[e.exam_key] for e in table.exams}, **compute(table, era_of, proto, tasks)}
    if proto["version"] >= 2:
        body["analyses"] = analyses(corpus, prop, units, table, era_of, proto, tasks, body)
    rid = "fbt-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    out = (root or ROOT) / "backtests" / rid / "result.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_id": rid, **body}, indent=1, ensure_ascii=False))
    return {"run_id": rid, **body}, out
