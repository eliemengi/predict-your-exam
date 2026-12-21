"""ML evaluation runs (Phase 5): ML models and matched baselines on exactly the same folds.

Run directory: experiments/runs/<UTC>-<sha8>/ (git-ignored), ``kind = ml``; fitted artifacts in
experiments/models/<run_id>/ (git-ignored, append-only, sha256 in run.json and in PostgreSQL).
Validated mode rejects every snapshot that is not built from human-verified annotations.
Only historical exams are predicted. The upcoming (target) exam is never predicted here.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from exampredict.baselines.models import Context, registry
from exampredict.baselines.table import LabelTable, from_rows
from exampredict.config import CONFIG_DIR, Settings
from exampredict.evaluation.framework import (HISTORY_POLICY, FoldResult, evaluate, leakage_checks, make_folds,
                                              paired_comparison, summarize)
from exampredict.evaluation.runs import (RUNS_DIR, _canonical, _jsonable, _results_frames, list_snapshots,
                                         load_config, require_intact, select_snapshot)
from exampredict.features.config import load_feature_config
from exampredict.features.dataset import git_state
from exampredict.features.run import read_rows
from exampredict.ml import artifacts
from exampredict.ml.features import hist_params, holdout_frame, training_frame
from exampredict.ml.models import MLPredictor, build

DEFAULT_ML_CONFIG = CONFIG_DIR / "ml" / "ml_v1.yaml"
OCC_METRICS = {"brier": False, "average_precision": True, "ndcg_share": True, "precision@3": True,
               "recall@3": True, "precision@5": True, "coverage@3": True}
SHARE_METRICS = {"share_tvd": False, "share_mae": False, "share_rmse": False, "coverage@3": True,
                 "ndcg_share": True}


def load_ml_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DEFAULT_ML_CONFIG).read_text(encoding="utf-8"))


def environment() -> dict[str, str]:
    import joblib
    import numpy
    import scipy
    import sklearn

    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
            "platform": platform.platform(terse=True)}


def _round(obj: Any) -> Any:
    """Canonical form for hashing: floats to 10 significant digits, NaN -> None."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else float(f"{obj:.10g}")
    if isinstance(obj, dict):
        return {str(k): _round(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- feature cross-check
def _prior_semester_rows(settings: Settings, meta: dict[str, Any]) -> pd.DataFrame | None:
    if meta["dataset_id"].endswith("_exam_topic"):
        did = f"{meta['dataset_id']}_prior_semesters"
        snaps = [s for s in list_snapshots(settings, did) if s.get("source_snapshot_id") == meta["source_snapshot_id"]]
        if snaps:
            return read_rows(max(snaps, key=lambda s: s["created_at"]))
    return None


def feature_cross_check(table: LabelTable, rows: pd.DataFrame, prior_rows: pd.DataFrame | None,
                        hist: dict[str, Any]) -> list[dict[str, Any]]:
    """Fold-local features must equal the independently built snapshot features: rolling origin
    vs the all-prior snapshot, semester-grouped vs the prior-semesters snapshot (every training
    and test row of every fold). Proves that features respect the fold's history definition."""
    out = []
    for scheme, ref in (("rolling_origin", rows), ("semester_grouped", prior_rows)):
        name = f"fold_local_features_match_snapshot_{scheme}"
        if ref is None:
            out.append({"check": name, "status": "not_applicable",
                        "detail": "no matching snapshot (prior-semester variant exists for topics only); "
                                  "the same-semester perturbation check still applies"})
            continue
        idx = ref.set_index(["exam_id", "unit_id"])
        cols = [c for c in idx.columns if c.startswith("hist_") and c != "hist_vehicle_rate"] + \
            ["ctx_is_ws", "ctx_is_resit"]
        bad, n = [], 0
        for fold in make_folds(table, scheme):
            train = [table.by_key(k) for k in fold.train_keys]
            test = table.by_key(fold.test_key)
            ctx = Context(test.exam_key, test.term, tuple(table.units), test.semester, test.attempt, test.exam_date,
                          HISTORY_POLICY[scheme])
            frames = [training_frame(train, table.units, HISTORY_POLICY[scheme], hist), holdout_frame(train, ctx, hist)]
            for _, r in pd.concat(frames).iterrows():
                n += 1
                snap = idx.loc[(r.exam_key, r.unit)]
                for c in cols:
                    a, b = float(r[c]), float(snap[c])
                    if not ((math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(1.0, abs(b))):
                        bad.append((fold.test_key, r.exam_key, r.unit, c))
        out.append({"check": name, "status": "pass" if not bad else "fail",
                    "detail": bad[:5] or f"{n} fold rows x {len(cols)} features identical"})
    return out


# --------------------------------------------------------------------------- sensitivity
def sensitivity(models: list[MLPredictor], baselines: list, table: LabelTable, cfg: dict[str, Any],
                k: list[int], min_train: int) -> list[FoldResult]:
    """Pre-declared, descriptive only (rolling origin): hyperparameter grids and leave-one-exam-out."""
    by_id = {m.id: m for m in models}
    variants = [by_id[mid].with_params(f"{key}={v:g}", **{key: v})
                for mid, grid in cfg["sensitivity"].get("grids", {}).items() if mid in by_id
                for key, values in grid.items() for v in values]
    out = evaluate(variants, table, ["rolling_origin"], k, min_train, "param_grid")
    if cfg["sensitivity"].get("leave_one_exam_out"):
        refs = [b for b in baselines if b.id in ("B3", "B4", "B5-mean", "B5-rw")]
        for e in table.exams:
            out += evaluate(models + refs, table.without({e.exam_key}), ["rolling_origin"], k, min_train,
                            f"without={e.exam_key}")
    return out


# --------------------------------------------------------------------------- compute
def compute(settings: Settings, meta: dict[str, Any], cfg: dict[str, Any], bdefaults: dict[str, Any],
            hist: dict[str, Any], with_sensitivity: bool = True) -> dict[str, Any]:
    rows = read_rows(meta)
    table = from_rows(rows, meta)
    reg = registry(bdefaults)
    baselines = [reg[b] for b in cfg["evaluation"]["baselines"]]
    models = build(cfg, hist)
    ev = cfg["evaluation"]
    k = list(ev["k_values"])
    results = evaluate(baselines + models, table, ev["schemes"], k, ev["min_train"])
    sens = sensitivity(models, baselines, table, cfg, k, ev["min_train"]) if with_sensitivity else []
    checks = leakage_checks(baselines + models, table, results, k, rows)
    checks[-1:-1] = feature_cross_check(table, rows, _prior_semester_rows(settings, meta), hist)
    folds_df, preds_df = _results_frames(results + sens)
    fits = [{"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key, "fit": r.fit}
            for r in results + sens if r.fit is not None]
    params = {"ml_config": cfg, "baseline_defaults": bdefaults, "hist": hist,
              "models": {m.id: m.describe() for m in models}, "baselines": {b.id: b.describe() for b in baselines},
              "snapshot": {"dataset_id": meta["dataset_id"], "version": meta["version"],
                           "content_sha256": meta["content_sha256"]}}
    h = hashlib.sha256(_canonical(folds_df))
    h.update(_canonical(preds_df))
    h.update(json.dumps(_round(fits), sort_keys=True, default=str).encode())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    constant = {u: v for u in table.units
                if len(v := {e.present[u] for e in table.exams if not math.isnan(e.present[u])}) == 1}
    return {"table": table, "results": results, "sensitivity": sens, "checks": checks, "folds_df": folds_df,
            "preds_df": preds_df, "summary": summarize(results + sens), "params": params, "fits": fits,
            "result_sha256": h.hexdigest(), "models": models, "baselines": baselines,
            "constant_units": {u: next(iter(v)) for u, v in constant.items()}}


def paired_tables(c: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """W/T/L of every model against every matched reference, on all folds and on fitted folds only."""
    status = {(r.predictor_id, r.scheme, r.test_key): (r.fit or {}).get("status") for r in c["results"]}
    frames = []
    for m in c["models"]:
        refs, metrics = ((cfg["evaluation"]["references"]["occurrence"], OCC_METRICS) if m.probabilistic
                         else (cfg["evaluation"]["references"]["share"], SHARE_METRICS))
        for subset in ("all_folds", "fitted_folds"):
            keep = [r for r in c["results"]
                    if subset == "all_folds" or status.get((m.id, r.scheme, r.test_key)) == "fitted"]
            for ref in refs:
                for metric, hib in metrics.items():
                    df = paired_comparison([r for r in keep if r.predictor_id in (m.id, ref)], ref, metric, hib)
                    if len(df):
                        frames.append(df.assign(subset=subset))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def matched_summary(c: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """Semester-weighted means of each model and its references on the folds where the model was
    actually fitted (fallback folds excluded for both sides, so the comparison is matched)."""
    by = {(r.predictor_id, r.scheme, r.test_key): r for r in c["results"]}
    rows = []
    for m in c["models"]:
        refs, metrics = ((cfg["evaluation"]["references"]["occurrence"], OCC_METRICS) if m.probabilistic
                         else (cfg["evaluation"]["references"]["share"], SHARE_METRICS))
        for scheme in cfg["evaluation"]["schemes"]:
            mine = [r for r in c["results"] if r.predictor_id == m.id and r.scheme == scheme]
            fitted = [r for r in mine if (r.fit or {}).get("status") == "fitted"]
            per_sem = defaultdict(int)
            for r in fitted:
                per_sem[r.test_semester] += 1
            for pid in [m.id, *refs]:
                rs = [by[(pid, scheme, r.test_key)] for r in fitted]
                row = {"model": m.id, "scheme": scheme, "predictor": pid, "n_folds": len(mine),
                       "n_fitted": len(fitted)}
                for metric in metrics:
                    vals = [(r.metrics[metric], 1.0 / per_sem[r.test_semester]) for r in rs
                            if not math.isnan(r.metrics[metric])]
                    row[metric] = sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else math.nan
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
def run(settings: Settings, mode: str, unit_kind: str = "topic", dataset_id: str | None = None,
        version: str | None = None, register_db: bool = True, with_sensitivity: bool = True,
        config_path: Path | None = None, runs_dir: Path | None = None, models_dir: Path | None = None
        ) -> dict[str, Any]:
    meta = require_intact(select_snapshot(settings, mode, unit_kind, dataset_id, version))  # validated: rejects unverified
    cfg = load_ml_config(config_path)
    bdefaults = load_config()["defaults"]
    fcfg = load_feature_config()
    c = compute(settings, meta, cfg, bdefaults, hist_params(fcfg), with_sensitivity)
    runs_dir = runs_dir or RUNS_DIR
    for existing in sorted(runs_dir.glob("*/run.json")) if runs_dir.exists() else []:
        old = json.loads(existing.read_text(encoding="utf-8"))
        if old.get("result_sha256") == c["result_sha256"]:
            return old | {"path": str(existing.parent), "created": False}
    now = dt.datetime.now(dt.timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{c['result_sha256'][:8]}"
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for r in c["results"]:
        if r.model is not None:
            a = artifacts.save(r.model, run_id, r.predictor_id, r.scheme, r.test_key, models_dir)
            manifest.append({"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key, **a})
    paired = paired_tables(c, cfg)
    matched = matched_summary(c, cfg)
    info = {
        "run_id": run_id, "kind": "ml", "created_at": now.isoformat(), "mode": mode,
        "status": "provisional" if mode == "exploratory" else "validated", "unit_kind": unit_kind,
        "label": "ML on task-type groups (B7 = matched baselines)" if unit_kind == "task_type_group" else "ML topics",
        "snapshot": {k: meta[k] for k in ("dataset_id", "version", "content_sha256", "verification_status",
                                          "taxonomy_version", "source_snapshot_id", "cutoff")},
        "feature_config": {"version": fcfg.version, "sha256": fcfg.sha256},
        "code": git_state(), "environment": environment(), "result_sha256": c["result_sha256"],
        "params": c["params"], "with_sensitivity": with_sensitivity,
        "n_folds": {s: int(c["folds_df"].query("scheme == @s").test_exam.nunique())
                    for s in c["folds_df"].scheme.unique()},
        "checks": c["checks"], "constant_units": c["constant_units"],
        "exams": [e.exam_key for e in c["table"].exams], "artifacts": manifest,
    }
    (out / "fold_results.csv").write_bytes(_canonical(c["folds_df"]))
    (out / "predictions.csv").write_bytes(_canonical(c["preds_df"]))
    (out / "summary.csv").write_bytes(_canonical(c["summary"]))
    (out / "paired.csv").write_bytes(_canonical(paired))
    (out / "matched.csv").write_bytes(_canonical(matched))
    (out / "fits.json").write_text(json.dumps(_jsonable(c["fits"]), indent=1, default=str), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(c["checks"], indent=1, default=str), encoding="utf-8")
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    from exampredict.ml.report import render_ml_report

    (out / "report.md").write_text(render_ml_report(info, c, paired, matched), encoding="utf-8")
    db = _register(info, c, meta, manifest) if register_db else None
    return info | {"path": str(out), "created": True, "db": db}


def _register(info: dict[str, Any], c: dict[str, Any], meta: dict[str, Any], manifest: list[dict],
              prefix: str | None = None, run_kind: str = "ml", include_sensitivity: bool = True,
              extra_details: dict[str, Any] | None = None) -> str:
    try:
        from sqlalchemy import select

        from exampredict.db import models as m
        from exampredict.db.session import session_scope

        arts = {(a["predictor"], a["scheme"], a["test_exam"]): a for a in manifest}
        descr = {p.id: p.describe() for p in c["models"]} | {b.id: b.describe() for b in c["baselines"]}
        kinds = {p.id: p.method_kind for p in c["models"]} | {b.id: "baseline" for b in c["baselines"]}
        prefix = prefix or ("ML-tasktype/" if info["unit_kind"] == "task_type_group" else "ML/")
        with session_scope() as s:
            snap_id = s.scalar(select(m.DatasetSnapshot.id).where(
                m.DatasetSnapshot.content_sha256 == meta["content_sha256"]))
            by_pred: dict[str, list[FoldResult]] = defaultdict(list)
            for r in c["results"] + (c["sensitivity"] if include_sensitivity else []):
                by_pred[r.predictor_id].append(r)
            for pid, rs in by_pred.items():
                root = pid.split("[")[0]
                d = descr.get(root, {})
                exp = m.Experiment(
                    name=prefix + pid, method=pid, method_kind=kinds.get(root, "ml"),
                    params=d.get("params", {}) | ({"variant": pid[pid.index("[") + 1:-1]} if "[" in pid else {}),
                    code_version=info["code"]["commit"], dataset_snapshot_id=snap_id, run_id=info["run_id"],
                    version=d.get("version"), mode=info["mode"], status=info["status"],
                    verification_status=meta["verification_status"], taxonomy_version=meta["taxonomy_version"],
                    annotation_version=meta["source_snapshot_id"], code_dirty=info["code"]["dirty"],
                    result_sha256=info["result_sha256"], model_family=d.get("family", "baseline"),
                    random_seed=d.get("seed"), feature_set=d.get("features"),
                    environment=info["environment"],
                    details={"unit_kind": info["unit_kind"], "fallback": d.get("fallback"),
                             "eligibility": d.get("eligibility"), "feature_config": info["feature_config"],
                             "run_kind": run_kind, **(extra_details or {})})
                s.add(exp)
                s.flush()
                for r in rs:
                    a = arts.get((r.predictor_id, r.scheme, r.test_key), {})
                    s.add(m.FoldResult(experiment_id=exp.id, scheme=r.scheme, test_exam_key=r.test_key,
                                       prediction_cutoff=r.cutoff, train_exam_keys=list(r.train_keys),
                                       n_train=len(r.train_keys), metrics=_jsonable(r.metrics),
                                       predictions=_jsonable(r.predictions), fit=_jsonable(r.fit),
                                       artifact_path=a.get("path"), artifact_sha256=a.get("sha256")))
        return f"{len(by_pred)} experiments registered (run_id={info['run_id']})"
    except Exception as e:  # report, never fail silently
        return f"not registered: {type(e).__name__}: {e}"


def reproduce(settings: Settings, info: dict[str, Any], models_dir: Path | None = None) -> dict[str, Any]:
    """Recompute from the referenced snapshot and stored parameters; compare result hashes and
    re-verify every stored artifact against its recorded sha256 (loading it through the guard)."""
    snap = info["snapshot"]
    meta = require_intact(select_snapshot(settings, info["mode"], info["unit_kind"], snap["dataset_id"],
                                          snap["version"]))
    p = info["params"]
    c = compute(settings, meta, p["ml_config"], p["baseline_defaults"], p["hist"], info.get("with_sensitivity", True))
    loaded, failed = 0, []
    for a in info.get("artifacts", []):
        try:
            artifacts.load(a["path"], a["sha256"], models_dir)
            loaded += 1
        except artifacts.ArtifactRefused as e:
            failed.append(str(e))
    return {"identical": c["result_sha256"] == info["result_sha256"] and not failed,
            "stored": info["result_sha256"], "rebuilt": c["result_sha256"],
            "artifacts_verified": loaded, "artifacts_failed": failed[:5],
            "snapshot": f"{snap['dataset_id']}@{snap['version']}"}
