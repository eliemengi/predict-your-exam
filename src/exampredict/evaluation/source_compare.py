"""Annotation-source comparison under identical folds (Phase 6.2, exploratory).

For every predictor (baselines + ML models of ``ml_v1``) and every fold of the evaluation schemes:

* ``curated->curated``  trained on AI-curated labels, scored against AI-curated labels;
* ``engine->engine``    trained on engine labels, scored against engine labels;
* ``engine->curated``   trained on engine labels, scored against the FIXED AI-curated reference.

The curated reference is unverified AI-curated data: agreement with it is not accuracy. The third
setting isolates what replacing training labels by engine labels does when the yardstick stays the
same. Both snapshots must contain the same exams (matched folds); nothing here is binding.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from exampredict.baselines.models import registry
from exampredict.baselines.table import LabelTable, from_rows
from exampredict.config import Settings
from exampredict.evaluation.framework import make_folds, run_fold
from exampredict.evaluation.metrics import fold_metrics
from exampredict.evaluation.runs import RUNS_DIR, _canonical, load_config, require_intact
from exampredict.features.dataset import git_state
from exampredict.features.run import read_rows

SETTINGS_ = ("curated->curated", "engine->engine", "engine->curated")
METRICS = ("brier", "average_precision", "ndcg_share", "coverage@3", "share_tvd", "precision@3")
LOWER = {"brier", "share_tvd"}


class SourceComparisonError(RuntimeError):
    pass


def rescore(result, reference: LabelTable, k_values: list[int]) -> dict[str, float]:
    """Fold metrics of ``result``'s predictions against the reference table's labels."""
    test = reference.by_key(result.test_key)
    units = [u for u in reference.units if not math.isnan(test.present[u]) and u in result.predictions]
    p = result.predictions
    return fold_metrics({u: p[u]["p"] for u in units}, {u: p[u]["share"] for u in units},
                        {u: p[u]["score"] for u in units}, {u: test.present[u] for u in units},
                        {u: test.share[u] for u in units}, k_values)


def compare(curated_meta: dict[str, Any], engine_meta: dict[str, Any], with_ml: bool = True) -> dict[str, Any]:
    from exampredict.features.config import load_feature_config
    from exampredict.ml.features import hist_params
    from exampredict.ml.models import build
    from exampredict.ml.runs import load_ml_config

    tc = from_rows(read_rows(require_intact(curated_meta)), curated_meta)
    te = from_rows(read_rows(require_intact(engine_meta)), engine_meta)
    if [e.exam_key for e in tc.exams] != [e.exam_key for e in te.exams]:
        raise SourceComparisonError(f"snapshots contain different exams: {[e.exam_key for e in tc.exams]} vs "
                                    f"{[e.exam_key for e in te.exams]} (folds would not match)")
    if tc.units != te.units:
        raise SourceComparisonError("snapshots have different units")
    cfg = load_ml_config()
    bdefaults = load_config()["defaults"]
    reg = registry(bdefaults)
    predictors = [reg[b] for b in cfg["evaluation"]["baselines"]]
    if with_ml:
        predictors += build(cfg, hist_params(load_feature_config()))
    ev = cfg["evaluation"]
    k = list(ev["k_values"])
    rows = []
    for scheme in ev["schemes"]:
        folds_c = make_folds(tc, scheme, ev["min_train"])
        folds_e = {f.test_key: f for f in make_folds(te, scheme, ev["min_train"])}
        for fold in folds_c:
            fe = folds_e.get(fold.test_key)
            if fe is None or fe.train_keys != fold.train_keys:
                raise SourceComparisonError(f"fold mismatch for {scheme}/{fold.test_key}")
            for p in predictors:
                rc = run_fold(p, tc, fold, k)
                re_ = run_fold(p, te, fe, k)
                fit = (re_.fit or {}).get("status")
                for name, metrics in (("curated->curated", rc.metrics), ("engine->engine", re_.metrics),
                                      ("engine->curated", rescore(re_, tc, k))):
                    rows.append({"predictor": p.id, "scheme": scheme, "test_exam": fold.test_key,
                                 "test_semester": tc.by_key(fold.test_key).semester, "setting": name,
                                 "engine_fit_status": fit, **{m: metrics.get(m, math.nan) for m in METRICS}})
    df = pd.DataFrame(rows)
    return {"folds": df, "summary": summarize(df), "label_diff": label_differences(tc, te),
            "predictors": [p.id for p in predictors], "exams": [e.exam_key for e in tc.exams]}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Semester-weighted fold means (main + resit of one semester count once)."""
    out = []
    for (pid, scheme, setting), g in df.groupby(["predictor", "scheme", "setting"], sort=True):
        w = g.test_semester.map(1.0 / g.test_semester.value_counts())
        row = {"predictor": pid, "scheme": scheme, "setting": setting, "n_folds": len(g)}
        for m in METRICS:
            ok = g[m].notna()
            row[m] = float((g.loc[ok, m] * w[ok]).sum() / w[ok].sum()) if ok.any() else math.nan
        out.append(row)
    return pd.DataFrame(out)


def label_differences(tc: LabelTable, te: LabelTable) -> dict[str, Any]:
    per = {}
    for a, b in zip(tc.exams, te.exams):
        occ = sum(1 for u in tc.units if not math.isnan(a.present[u]) and not math.isnan(b.present[u])
                  and a.present[u] != b.present[u])
        l1 = sum(abs(a.share[u] - b.share[u]) for u in tc.units if not math.isnan(a.share[u])
                 and not math.isnan(b.share[u]))
        per[a.exam_key] = {"occurrence_disagreements": occ, "share_l1": round(l1, 6)}
    return per


def run(settings: Settings, curated_meta: dict[str, Any], engine_meta: dict[str, Any], with_ml: bool = True,
        runs_dir: Path | None = None) -> dict[str, Any]:
    c = compare(curated_meta, engine_meta, with_ml)
    params = {"curated": {k: curated_meta[k] for k in ("dataset_id", "version", "content_sha256")},
              "engine": {k: engine_meta[k] for k in ("dataset_id", "version", "content_sha256")},
              "engine_run": engine_meta.get("engine_run"), "with_ml": with_ml, "predictors": c["predictors"]}
    h = hashlib.sha256(_canonical(c["folds"]))
    h.update(json.dumps(params, sort_keys=True).encode())
    sha = h.hexdigest()
    runs_dir = runs_dir or RUNS_DIR
    for existing in sorted(runs_dir.glob("*/run.json")) if runs_dir.exists() else []:
        old = json.loads(existing.read_text(encoding="utf-8"))
        if old.get("kind") == "source_comparison" and old.get("result_sha256") == sha:
            return old | {"path": str(existing.parent), "created": False, "summary": c["summary"]}
    now = dt.datetime.now(dt.timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{sha[:8]}"
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    info = {"run_id": run_id, "kind": "source_comparison", "created_at": now.isoformat(), "mode": "exploratory",
            "status": "provisional", "result_sha256": sha, "params": params, "code": git_state(),
            "exams": c["exams"], "label_differences": c["label_diff"],
            "reference_note": "the curated reference is AI-curated and unverified; agreement is not accuracy"}
    (out / "fold_results.csv").write_bytes(_canonical(c["folds"]))
    (out / "summary.csv").write_bytes(_canonical(c["summary"]))
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(render(info, c["summary"]), encoding="utf-8")
    return info | {"path": str(out), "created": True, "summary": c["summary"]}


def render(info: dict[str, Any], summary: pd.DataFrame) -> str:
    L = [f"# Annotation-source comparison {info['run_id']} (EXPLORATORY / PROVISIONAL)", "",
         f"- curated snapshot: {info['params']['curated']['dataset_id']}@{info['params']['curated']['version']}",
         f"- engine snapshot: {info['params']['engine']['dataset_id']}@{info['params']['engine']['version']} "
         f"(engine run {info['params']['engine_run']})",
         "- " + info["reference_note"], "- no significance claims (<= 5 folds per scheme)", ""]
    for scheme, g in summary.groupby("scheme"):
        L += [f"## {scheme}", "", "| predictor | setting | folds | " + " | ".join(METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
        for _, r in g.sort_values(["predictor", "setting"]).iterrows():
            L.append(f"| {r.predictor} | {r.setting} | {r.n_folds} | "
                     + " | ".join("" if pd.isna(r[m]) else f"{r[m]:.4f}" for m in METRICS) + " |")
        L.append("")
    L += ["## Label differences per exam (curated vs engine)", ""]
    L += [f"- {k}: {v}" for k, v in info["label_differences"].items()]
    return "\n".join(L) + "\n"


def by_setting(summary: pd.DataFrame, scheme: str, metric: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for _, r in summary[summary.scheme == scheme].iterrows():
        out[r.predictor][r.setting] = r[metric]
    return dict(out)
