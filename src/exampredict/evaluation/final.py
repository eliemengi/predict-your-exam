"""Final matched backtest (Phase 6) under a pre-registered protocol (config/evaluation/).

One run evaluates the protocol's candidate set (statistical baselines and the Phase 5 models with
their unchanged a-priori hyperparameters) on identical exam-level chronological folds and adds:
- semester-level paired comparisons (main + resit of one semester count once),
- leave-one-semester-out and leave-one-exam-out sensitivity,
- cold-start diagnostics (folds with little history; units never seen in training),
- sensitivity to uncertain annotations (AI-proposed alternative labels, applied per convention),
- the pre-registered decision rule, whose outcome is BINDING only if every binding condition holds
  (validated mode, all historical midterms verified, checks pass, clean code). Otherwise the outcome
  is labelled provisional / dry run.

Only historical exams are predicted. The upcoming target exam is never predicted here.
Runs are append-only (experiments/runs/<UTC>-<sha8>/, kind = final_backtest).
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
import yaml

from exampredict.baselines.models import registry
from exampredict.baselines.table import ExamLabels, LabelTable, from_rows
from exampredict.config import CONFIG_DIR, Settings
from exampredict.evaluation.framework import FoldResult, evaluate, leakage_checks, summarize
from exampredict.evaluation.runs import (LOWER_IS_BETTER, RUNS_DIR, EvaluationRejected, _canonical, _jsonable,
                                         _results_frames, load_config, require_intact, select_snapshot)
from exampredict.features.config import load_feature_config
from exampredict.features.dataset import git_state
from exampredict.features.run import read_rows
from exampredict.ml import artifacts
from exampredict.ml.features import hist_params
from exampredict.ml.models import build
from exampredict.ml.runs import _prior_semester_rows, _round, environment, feature_cross_check, load_ml_config

DEFAULT_PROTOCOL = CONFIG_DIR / "evaluation" / "final_backtest_v2.yaml"   # v1 stays runnable via --protocol
TIE = 1e-12


def load_protocol(path: Path | None = None) -> tuple[dict[str, Any], str]:
    path = path or DEFAULT_PROTOCOL
    blob = path.read_bytes()
    proto = yaml.safe_load(blob.decode("utf-8"))
    bl, ml = load_config(), load_ml_config()
    if proto["configs"]["baselines"]["config_version"] != bl["config_version"] or \
            proto["configs"]["ml"]["ml_config_version"] != ml["ml_config_version"]:
        raise EvaluationRejected("protocol pins different baseline/ML config versions than the files on disk")
    rule = proto["decision_rule"]
    for target in ("occurrence", "share"):
        r = rule[target]
        missing = {r["default"], *r["challengers"]} - set(proto["candidates"][target])
        if missing:
            raise EvaluationRejected(f"decision rule names non-candidates: {sorted(missing)}")
    pinned_conventions(proto)
    return proto, hashlib.sha256(blob).hexdigest()


def pinned_conventions(proto: dict[str, Any]):
    """The conventions version a protocol (v2+) pins; None for protocols without a pin (v1)."""
    pin = (proto.get("annotations") or {}).get("conventions")
    if not pin:
        return None
    from exampredict.annotation import load_taxonomy
    from exampredict.autoannotate.conventions import ConventionError, load_conventions

    try:
        conv = load_conventions(CONFIG_DIR / pin["file"], load_taxonomy())
    except (ConventionError, FileNotFoundError) as e:
        raise EvaluationRejected(f"protocol pins conventions {pin['file']} that cannot be loaded: {e}") from e
    if conv.conventions_id != pin["conventions_id"] or conv.version != int(pin["version"]):
        raise EvaluationRejected(f"protocol pins {pin['conventions_id']}@{pin['version']}, file on disk is {conv.label}")
    return conv


def conventions_check(settings: Settings, proto: dict[str, Any], annotation_pins: dict[str, str] | None,
                      alternatives_sha256: str | None) -> dict[str, Any] | None:
    """Base labels must follow the pinned conventions: for every governed item the alternatives file
    records the adopted option (or its exception) as `current`, and the annotation's labels equal
    none of the non-current options. Not part of the result hash."""
    conv = pinned_conventions(proto)
    if conv is None:
        return None
    from exampredict.annotation_store import resolve
    from exampredict.review_workflow import load_alternatives, load_corpus

    corpus = load_corpus(settings, pins=annotation_pins)
    alts = load_alternatives(resolve(settings, settings.annotations_dir / "review" / "alternatives.yaml",
                                     alternatives_sha256), corpus.tax)
    bad = []
    for c in conv.conventions.values():
        for key in c.items:
            if key[0] not in corpus.annotations:
                continue
            a = alts.items.get(key)
            want = c.exceptions.get(key, c.adopted)
            it = corpus.annotations[key[0]].items.get(key[1])
            if a is None or a.current != want or it is None:
                bad.append(f"{key[0]}/{key[1]}: recorded {getattr(a, 'current', None)}, expected {want}")
                continue
            for name, opt in a.options.items():
                if dict(opt.topics) == dict(it.topics) and list(opt.vehicles or []) == list(it.vehicles):
                    bad.append(f"{key[0]}/{key[1]}: labels equal the non-adopted option {name}")
    n = sum(len(c.items) for c in conv.conventions.values())
    return {"check": "annotations_follow_pinned_conventions", "status": "fail" if bad else "pass",
            "detail": (f"{conv.label}: " + ("; ".join(bad[:5]) if bad else f"{n} governed items conform"))}


def annotation_provenance(settings: Settings, meta: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Where the labels of this run come from (disclosed in run.json and the report; not hashed)."""
    from exampredict.review_workflow import load_corpus

    pins = {k: v["sha256"] for k, v in (meta.get("annotations") or {}).items() if v.get("sha256")}
    corpus = load_corpus(settings, pins=pins)
    exams = {}
    for key, ann in sorted(corpus.annotations.items()):
        if key not in pins:
            continue
        items = list(ann.items.values())
        exams[key] = {"sha256": pins[key], "items": len(items),
                      "human_verified": sum(i.status == "verified" for i in items),
                      "ai_reviewed": sum(bool(i.review_verdicts) for i in items),
                      "ai_flagged_any_pass": sum(i.ai_flagged for i in items),
                      "unresolved": sum(i.unresolved for i in items),
                      "revisions": [f"{r.get('id')}:{r.get('method')}" for r in ann.revisions]}
    conv = pinned_conventions(proto)
    tot = {k: sum(e[k] for e in exams.values()) for k in ("items", "human_verified", "ai_reviewed",
                                                           "ai_flagged_any_pass", "unresolved")}
    source = ("human-verified" if tot["items"] and tot["human_verified"] == tot["items"] else
              "AI-proposed / AI-reviewed (NOT human-verified)" if tot["human_verified"] == 0 else "mixed")
    return {"label_source": source, "conventions": conv.label if conv else None,
            "conventions_sha256": conv.sha256 if conv else None, "totals": tot, "exams": exams,
            "note": "automated or AI-assisted review is not human verification"}


def candidate_predictors(proto: dict[str, Any], bdefaults: dict[str, Any], mlcfg: dict[str, Any],
                         hist: dict[str, Any]) -> tuple[list, list]:
    ids = [*proto["candidates"]["occurrence"], *proto["candidates"]["share"]]
    reg = registry(bdefaults)
    models = {m.id: m for m in build(mlcfg, hist)}
    unknown = [i for i in ids if i not in reg and i not in models]
    if unknown:
        raise EvaluationRejected(f"unknown candidates {unknown}")
    return [reg[i] for i in ids if i in reg], [models[i] for i in ids if i in models]


# --------------------------------------------------------------------------- annotation scenarios
def scenario_tables(settings: Settings, table: LabelTable, proto: dict[str, Any], mode: str,
                    annotation_pins: dict[str, str] | None = None, alternatives_sha256: str | None = None
                    ) -> tuple[dict[str, LabelTable], dict[str, Any], str | None]:
    """Label tables under each annotation scenario, rebuilt from the annotation files. The base
    rebuild must equal the snapshot table exactly; otherwise no scenario is returned.

    ``annotation_pins`` (from the snapshot) and ``alternatives_sha256`` (from a stored run) select
    the exact file versions, loaded from the content-addressed archive if the live files changed."""
    from exampredict.annotation_store import resolve
    from exampredict.review_workflow import coarse_labels, load_alternatives, load_corpus, with_overrides

    corpus = load_corpus(settings, pins=annotation_pins)
    alts_path = settings.annotations_dir / "review" / "alternatives.yaml"
    alts = load_alternatives(resolve(settings, alts_path, alternatives_sha256), corpus.tax)

    def rebuild(overrides_by_exam: dict[str, dict]) -> LabelTable:
        exams = []
        for e in table.exams:
            ann = corpus.annotations[e.exam_key]
            ov = overrides_by_exam.get(e.exam_key)
            labs = coarse_labels(corpus.exams[e.exam_key], with_overrides(ann, ov) if ov else ann, corpus.tax,
                                 corpus.codes, mode)
            exams.append(ExamLabels(e.exam_key, e.exam_date, e.semester, e.attempt,
                                    {u: labs[u].present for u in table.units}, {u: labs[u].share for u in table.units}))
        return LabelTable(table.unit_kind, table.units, exams, {}, table.snapshot)

    missing = [e.exam_key for e in table.exams if e.exam_key not in corpus.annotations]
    if missing or alts.sha256 is None:
        return {}, {"check": "annotation_scenarios_available", "status": "fail",
                    "detail": f"missing annotations {missing}" if missing else "no alternatives file"}, alts.sha256
    base = rebuild({})
    diff = [(e.exam_key, u) for e, b in zip(table.exams, base.exams) for u in table.units
            if not _same(e.present[u], b.present[u]) or not _same(e.share[u], b.share[u], 1e-9)]
    if diff:
        return {}, {"check": "annotation_scenarios_available", "status": "fail",
                    "detail": f"annotations changed since the snapshot was built: {diff[:5]}"}, alts.sha256
    out = {}
    for name, conv_choice in proto["annotation_scenarios"].items():
        ov: dict[str, dict] = defaultdict(dict)
        for conv, option in conv_choice.items():
            if conv not in alts.conventions:
                raise EvaluationRejected(f"scenario {name}: convention {conv} not in the alternatives file")
            for a in alts.for_convention(conv):
                if option in a.options and a.exam_key in corpus.annotations:
                    ov[a.exam_key][a.ref] = a.options[option]
        out[name] = rebuild(ov)
    return out, {"check": "annotation_scenarios_available", "status": "pass",
                 "detail": f"base labels rebuilt from annotations equal the snapshot; {len(out)} scenarios"}, alts.sha256


def _same(a: float, b: float, tol: float = 1e-12) -> bool:
    return (math.isnan(a) and math.isnan(b)) or (not math.isnan(a) and not math.isnan(b) and abs(a - b) <= tol)


# --------------------------------------------------------------------------- analyses
def semester_paired(results: list[FoldResult], default: str, challengers: list[str], metric: str,
                    schemes: list[str]) -> pd.DataFrame:
    """Per scheme: average each predictor's per-fold metric within a semester, then count semesters
    in which the challenger beats / ties / loses against the default (descriptive only)."""
    lower = metric in LOWER_IS_BETTER
    rows = []
    for scheme in schemes:
        per = defaultdict(lambda: defaultdict(list))
        for r in results:
            if r.scheme == scheme and not math.isnan(r.metrics.get(metric, math.nan)):
                per[r.predictor_id][r.test_semester].append(r.metrics[metric])
        ref = {s: sum(v) / len(v) for s, v in per[default].items()}
        for c in challengers:
            w = t = lo = 0
            for sem, vals in per[c].items():
                if sem not in ref:
                    continue
                d = (ref[sem] - sum(vals) / len(vals)) if lower else (sum(vals) / len(vals) - ref[sem])
                w, t, lo = (w + 1, t, lo) if d > TIE else (w, t, lo + 1) if d < -TIE else (w, t + 1, lo)
            rows.append({"scheme": scheme, "metric": metric, "default": default, "challenger": c,
                         "semesters": w + t + lo, "wins": w, "ties": t, "losses": lo})
    return pd.DataFrame(rows)


def cold_start(results: list[FoldResult], table: LabelTable) -> pd.DataFrame:
    """Rolling origin: per fold and predictor, Brier on units never present in the training exams
    ('unseen'), the mean p assigned to unseen units that DO occur, and the fit/fallback status."""
    rows = []
    for r in results:
        if r.scheme != "rolling_origin":
            continue
        train = [table.by_key(k) for k in r.train_keys]
        unseen = [u for u in table.units
                  if not any(e.present[u] == 1.0 for e in train) and not math.isnan(r.predictions[u]["y"])]
        novel = [u for u in unseen if r.predictions[u]["y"] == 1.0]
        ps = {u: r.predictions[u]["p"] for u in unseen}
        brier_unseen = (sum((ps[u] - r.predictions[u]["y"]) ** 2 for u in unseen) / len(unseen)
                        if unseen and not any(math.isnan(v) for v in ps.values()) else math.nan)
        rows.append({"predictor": r.predictor_id, "test_exam": r.test_key, "n_train": len(r.train_keys),
                     "fit_status": (r.fit or {}).get("status", "n/a"), "n_unseen_units": len(unseen),
                     "n_first_appearances": len(novel),
                     "first_appearances": ";".join(novel),
                     "mean_p_first_appearances": (sum(ps[u] for u in novel) / len(novel)
                                                  if novel and not any(math.isnan(ps[u]) for u in novel)
                                                  else math.nan),
                     "brier_unseen_units": brier_unseen, "brier": r.metrics.get("brier", math.nan),
                     "share_tvd": r.metrics.get("share_tvd", math.nan)})
    return pd.DataFrame(rows)


def _wm(summary: pd.DataFrame, pid: str, scheme: str, metric: str) -> float:
    s = summary[(summary.predictor == pid) & (summary.scheme == scheme) & (summary.metric == metric)]
    return float(s.weighted_mean.iloc[0]) if len(s) and s.n.iloc[0] > 0 else math.nan


def _better(a: float, b: float, lower: bool, margin: float = 0.0) -> bool:
    if math.isnan(a) or math.isnan(b):
        return False
    return (b - a > margin + TIE) if lower else (a - b > margin + TIE)


def decide(proto: dict[str, Any], summary: pd.DataFrame, paired: pd.DataFrame, semesters: list[str],
           scenarios: list[str], binding: dict[str, bool]) -> dict[str, Any]:
    rule = proto["decision_rule"]
    schemes = rule["decision_schemes"]
    ranks = rule["complexity_rank"]
    out: dict[str, Any] = {"binding": all(binding.values()), "binding_conditions": binding, "targets": {}}
    for target in ("occurrence", "share"):
        r = rule[target]
        d, metric, thr = r["default"], r["primary_metric"], float(r["min_improvement"])
        lower = metric in LOWER_IS_BETTER
        crit_all = {}
        for c in r["challengers"]:
            crit = {
                "improvement_in_every_decision_scheme": all(
                    _better(_wm(summary, c, s, metric), _wm(summary, d, s, metric), lower, thr) for s in schemes),
                "more_semester_wins_than_losses": all(
                    bool(len(p := paired[(paired.scheme == s) & (paired.challenger == c) & (paired.metric == metric)]))
                    and int(p.wins.iloc[0]) > int(p.losses.iloc[0]) for s in schemes),
                "better_in_every_leave_one_semester_out": bool(semesters) and all(
                    _better(_wm(summary, c, f"rolling_origin|without_semester={sem}", metric),
                            _wm(summary, d, f"rolling_origin|without_semester={sem}", metric), lower)
                    for sem in semesters),
                "better_in_every_annotation_scenario": bool(scenarios) and all(
                    _better(_wm(summary, c, f"rolling_origin|scenario={sc}", metric),
                            _wm(summary, d, f"rolling_origin|scenario={sc}", metric), lower) for sc in scenarios),
            }
            crit_all[c] = {"criteria": crit, "qualifies": all(crit.values()),
                           "primary": {s: _wm(summary, c, s, metric) for s in schemes}}
        qualifying = [c for c, v in crit_all.items() if v["qualifies"]]
        chosen = min(qualifying, key=lambda c: (ranks.get(c, 99), crit_all[c]["primary"][schemes[0]]
                                                 * (1 if lower else -1))) if qualifying else d
        out["targets"][target] = {"default": d, "primary_metric": metric, "min_improvement": thr,
                                  "default_primary": {s: _wm(summary, d, s, metric) for s in schemes},
                                  "challengers": crit_all, "qualifying": qualifying, "selected": chosen,
                                  "outcome": (f"adopt {chosen}" if chosen != d else f"retain default {d}")}
    return out


# --------------------------------------------------------------------------- compute
def compute(settings: Settings, meta: dict[str, Any], proto: dict[str, Any], proto_sha: str,
            bdefaults: dict[str, Any], mlcfg: dict[str, Any], hist: dict[str, Any],
            alternatives_sha256: str | None = None) -> dict[str, Any]:
    rows = read_rows(meta)
    table = from_rows(rows, meta)
    baselines, models = candidate_predictors(proto, bdefaults, mlcfg, hist)
    preds = baselines + models
    ev = proto["evaluation"]
    k, mt = list(ev["k_values"]), int(ev["min_train"])
    results = evaluate(preds, table, list(ev["schemes"]), k, mt)
    sens: list[FoldResult] = []
    semesters = list(dict.fromkeys(e.semester for e in table.exams))
    if ev.get("leave_one_semester_out"):
        for sem in semesters:
            sens += evaluate(preds, table.without({e.exam_key for e in table.exams if e.semester == sem}),
                             ["rolling_origin"], k, mt, f"without_semester={sem}")
    if ev.get("leave_one_exam_out"):
        for e in table.exams:
            sens += evaluate(preds, table.without({e.exam_key}), ["rolling_origin"], k, mt, f"without={e.exam_key}")
    pins = {k_: v["sha256"] for k_, v in (meta.get("annotations") or {}).items() if v.get("sha256")}
    scen_tables, scen_check, alt_sha = scenario_tables(settings, table, proto, meta["mode"], pins,
                                                       alternatives_sha256)
    for name, t in scen_tables.items():
        sens += evaluate(preds, t, list(proto["annotation_scenario_schemes"]), k, mt, f"scenario={name}")
    checks = leakage_checks(preds, table, results, k, rows)
    checks[-1:-1] = feature_cross_check(table, rows, _prior_semester_rows(settings, meta), hist)
    checks.insert(0, {"check": "snapshot_integrity", "status": "pass", "detail": "content hash recomputed"})
    checks.append(scen_check)
    conv_check = conventions_check(settings, proto, pins, alt_sha)
    if conv_check is not None:
        checks.append(conv_check)
    summary = summarize(results + sens)
    rule = proto["decision_rule"]
    paired = pd.concat([semester_paired(results, rule[t]["default"], rule[t]["challengers"],
                                        rule[t]["primary_metric"], list(ev["schemes"]))
                        for t in ("occurrence", "share")], ignore_index=True)
    cold = cold_start(results, table) if ev.get("cold_start") else pd.DataFrame()
    folds_df, preds_df = _results_frames(results + sens)
    fits = [{"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key, "fit": r.fit}
            for r in results if r.fit is not None]
    params = {"protocol": proto, "protocol_sha256": proto_sha, "baseline_defaults": bdefaults, "ml_config": mlcfg,
              "hist": hist, "alternatives_sha256": alt_sha,
              "snapshot": {k_: meta[k_] for k_ in ("dataset_id", "version", "content_sha256")}}
    h = hashlib.sha256(_canonical(folds_df))
    h.update(_canonical(preds_df))
    h.update(json.dumps(_round(fits), sort_keys=True, default=str).encode())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    return {"table": table, "results": results, "sensitivity": sens, "checks": checks, "summary": summary,
            "paired": paired, "cold_start": cold, "folds_df": folds_df, "preds_df": preds_df, "fits": fits,
            "params": params, "result_sha256": h.hexdigest(), "models": models, "baselines": baselines,
            "semesters": semesters, "scenarios": list(scen_tables), "alternatives_sha256": alt_sha}


def corpus_midterms(settings: Settings) -> list[str]:
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    return sorted(x["exam_key"] for x in seg["exams"] if x["kind"] == "midterm")


def binding_conditions(settings: Settings, meta: dict[str, Any], c: dict[str, Any], code: dict[str, Any]
                       ) -> dict[str, bool]:
    keys = sorted(e.exam_key for e in c["table"].exams)
    return {"mode_validated": meta["mode"] == "validated" and meta["verification_status"] == "verified",
            "all_corpus_midterms_verified": meta["mode"] == "validated" and keys == corpus_midterms(settings),
            "integrity_and_leakage_checks_pass": not any(x["status"] == "fail" for x in c["checks"]),
            "annotation_scenarios_available": bool(c["scenarios"]),
            "code_clean": code.get("commit") is not None and not code.get("dirty")}


# --------------------------------------------------------------------------- run
def find_identical(runs_dir: Path, result_sha256: str, code: dict[str, Any]) -> dict[str, Any] | None:
    """An existing final-backtest run counts as identical only if results AND code state match:
    `code_clean` is a binding condition, so an earlier run from dirty code must never stand in for a
    later run from a clean commit (append-only: the new run is written alongside the old one)."""
    for existing in sorted(runs_dir.glob("*/run.json")) if runs_dir.exists() else []:
        old = json.loads(existing.read_text(encoding="utf-8"))
        old_code = old.get("code") or {}
        if (old.get("kind") == "final_backtest" and old.get("result_sha256") == result_sha256
                and old_code.get("commit") == code.get("commit")
                and bool(old_code.get("dirty")) == bool(code.get("dirty"))):
            return old | {"path": str(existing.parent), "created": False}
    return None


def run(settings: Settings, mode: str, register_db: bool = True, protocol_path: Path | None = None,
        runs_dir: Path | None = None, models_dir: Path | None = None, dataset_id: str | None = None,
        version: str | None = None) -> dict[str, Any]:
    proto, proto_sha = load_protocol(protocol_path)
    meta = require_intact(select_snapshot(settings, mode, proto["unit_kind"], dataset_id, version))
    bdefaults, mlcfg, fcfg = load_config()["defaults"], load_ml_config(), load_feature_config()
    c = compute(settings, meta, proto, proto_sha, bdefaults, mlcfg, hist_params(fcfg))
    code = git_state()
    binding = binding_conditions(settings, meta, c, code)
    decision = decide(proto, c["summary"], c["paired"], c["semesters"], c["scenarios"], binding)
    decision["status"] = "BINDING" if decision["binding"] else (
        "DRY RUN (exploratory labels) - not a decision" if mode == "exploratory" else "PROVISIONAL - not binding")
    runs_dir = runs_dir or RUNS_DIR
    existing = find_identical(runs_dir, c["result_sha256"], code)
    if existing is not None:
        return existing
    now = dt.datetime.now(dt.timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{c['result_sha256'][:8]}"
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for r in c["results"]:
        if r.model is not None:
            a = artifacts.save(r.model, run_id, r.predictor_id, r.scheme, r.test_key, models_dir)
            manifest.append({"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key, **a})
    info = {
        "run_id": run_id, "kind": "final_backtest", "created_at": now.isoformat(), "mode": mode,
        "status": "provisional" if mode == "exploratory" else ("validated" if decision["binding"]
                                                             else "validated_not_binding"),
        "unit_kind": proto["unit_kind"], "label": f"final backtest protocol v{proto['protocol_version']}",
        "protocol": {"id": proto["protocol_id"], "version": proto["protocol_version"], "sha256": proto_sha},
        "snapshot": {k_: meta[k_] for k_ in ("dataset_id", "version", "content_sha256", "verification_status",
                                             "taxonomy_version", "source_snapshot_id", "cutoff")},
        "alternatives_sha256": c["alternatives_sha256"],
        "feature_config": {"version": fcfg.version, "sha256": fcfg.sha256},
        "code": code, "environment": environment(), "result_sha256": c["result_sha256"], "params": c["params"],
        "n_folds": {s: int(c["folds_df"].query("scheme == @s").test_exam.nunique())
                    for s in c["folds_df"].scheme.unique()},
        "checks": c["checks"], "exams": [e.exam_key for e in c["table"].exams], "artifacts": manifest,
        "decision": decision,
        "annotation_provenance": annotation_provenance(settings, meta, proto),
    }
    (out / "fold_results.csv").write_bytes(_canonical(c["folds_df"]))
    (out / "predictions.csv").write_bytes(_canonical(c["preds_df"]))
    (out / "summary.csv").write_bytes(_canonical(c["summary"]))
    (out / "semester_paired.csv").write_bytes(_canonical(c["paired"]))
    (out / "cold_start.csv").write_bytes(_canonical(c["cold_start"]))
    (out / "fits.json").write_text(json.dumps(_jsonable(c["fits"]), indent=1, default=str), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(c["checks"], indent=1, default=str), encoding="utf-8")
    (out / "decision.json").write_text(json.dumps(_jsonable(decision), indent=1, default=str), encoding="utf-8")
    (out / "run.json").write_text(json.dumps(_jsonable(info), indent=1, default=str), encoding="utf-8")
    from exampredict.evaluation.final_report import render_final_report

    (out / "report.md").write_text(render_final_report(info, c, decision), encoding="utf-8")
    db = None
    if register_db:
        from exampredict.ml.runs import _register

        db = _register(info, c, meta, manifest, prefix="FINAL/", run_kind="final_backtest",
                       include_sensitivity=False,
                       extra_details={"protocol": info["protocol"], "decision_status": decision["status"]})
    return info | {"path": str(out), "created": True, "db": db}


def reproduce(settings: Settings, info: dict[str, Any], models_dir: Path | None = None) -> dict[str, Any]:
    """Recompute from the referenced snapshot with the STORED protocol and configs; compare hashes
    and re-verify every artifact through the sha256 guard."""
    p = info["params"]
    snap = info["snapshot"]
    meta = require_intact(select_snapshot(settings, info["mode"], p["protocol"]["unit_kind"], snap["dataset_id"],
                                          snap["version"]))
    c = compute(settings, meta, p["protocol"], p["protocol_sha256"], p["baseline_defaults"], p["ml_config"],
                p["hist"],
                info.get("alternatives_sha256"))
    failed = []
    for a in info.get("artifacts", []):
        try:
            artifacts.load(a["path"], a["sha256"], models_dir)
        except artifacts.ArtifactRefused as e:
            failed.append(str(e))
    return {"identical": c["result_sha256"] == info["result_sha256"] and not failed,
            "stored": info["result_sha256"], "rebuilt": c["result_sha256"],
            "artifacts_verified": len(info.get("artifacts", [])) - len(failed), "artifacts_failed": failed[:5],
            "snapshot": f"{snap['dataset_id']}@{snap['version']}"}
