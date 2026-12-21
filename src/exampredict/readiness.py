"""Prediction readiness gates for the upcoming (target) exam. Compute NO prediction.

Two separate policies (Phase 6.2, ADR 0007). ``assert_prediction_ready(workflow=...)`` is the single
entry point a future ``predict`` command must call first; ``exampredict readiness`` reports both.
Readiness is technical only: generating a target prediction additionally needs the owner's explicit
authorisation of Phase 7.

Workflow A (automated product mode, output always PROVISIONAL, never research-grade) — all required:
A1 corpus ingested (manifest + segments); A2 a chronological engine annotation run whose files match
their recorded hashes; A3 an intact exploratory engine snapshot built from that run and the current
target config whose leakage checks contain no failure; A4 the statistical defaults B3 and B5-mean were
evaluated on that snapshot with >= 3 rolling-origin folds; A5 exam date known, information cutoff <=
now < exam boundary (start time or, unknown, 00:00 Europe/Berlin of the exam day); A6 scope confirmed
or an explicit LA scenario chosen (stated as a working assumption); A7 committed code.
Not required for A: human verification, a manually authored expert assessment (reported as info; record
it BEFORE the first Workflow A output if an independent research comparison is wanted).

Workflow B (research grade) — conditions (all required):
1. every historical midterm is human-verified (no proposed / AI-only labels);
2. a validated dataset snapshot exists and passes the integrity check;
3. a BINDING final backtest (pre-registered protocol) exists on exactly that snapshot;
4. a verified expert assessment is frozen for exactly this target (anti-anchoring gate);
5. the target config states the exam date and an information cutoff, the cutoff is not after the
   exam date and has been reached, and the exam has not taken place yet;
6. the examination scope is confirmed by the owner (linear algebra is not guessed);
7. the code is committed (no uncommitted changes to tracked files).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from exampredict.config import Settings


class PredictionBlocked(RuntimeError):
    pass


def _cond(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"condition": name, "ok": bool(ok), "detail": detail}


def _date(value: Any) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        return None


def target_conditions(target: dict[str, Any], today: dt.date, cutoff: dt.date | None = None
                      ) -> list[dict[str, Any]]:
    # rolling versions (prospective.py) carry their own cutoff; the config value is the fallback
    exam_date, cutoff = _date(target.get("exam_date")), cutoff or _date(target.get("information_cutoff"))
    out = []
    if exam_date is None:
        out.append(_cond("target_dates", False, "exam_date is not set (unknown dates stay null; owner input needed)"))
    elif cutoff is None:
        out.append(_cond("target_dates", False, "information_cutoff is not set"))
    elif cutoff > exam_date:
        out.append(_cond("target_dates", False, f"information_cutoff {cutoff} lies after exam_date {exam_date}"))
    elif today < cutoff:
        out.append(_cond("target_dates", False, f"information_cutoff {cutoff} not reached yet (today {today})"))
    elif today >= exam_date:
        out.append(_cond("target_dates", False, f"exam_date {exam_date} has passed: a prediction now would not be "
                                                f"prospective"))
    else:
        out.append(_cond("target_dates", True, f"cutoff {cutoff} <= today {today} < exam {exam_date}"))
    scope = target.get("scope") or {}
    out.append(_cond("scope_confirmed", scope.get("confirmed") is True,
                     f"scope confirmed by the owner (source "
                     f"{(scope.get('confirmation') or {}).get('source', 'owner')})" if scope.get("confirmed") is True else
                     f"scope not confirmed (conditional topics: {scope.get('conditional_topics') or []})"))
    return out


def prediction_readiness(settings: Settings, check_db: bool = True, today: dt.date | None = None,
                         cutoff: dt.date | None = None) -> dict[str, Any]:
    """Workflow B (research grade)."""
    from exampredict.annotation import load_taxonomy
    from exampredict.baselines.expert import ExpertGateError, require_expert_assessment
    from exampredict.evaluation.runs import EvaluationRejected, list_runs, require_intact, select_snapshot
    from exampredict.features.config import load_target
    from exampredict.features.dataset import coarse_codes
    from exampredict.review_workflow import review_status

    today = today or dt.date.today()
    target = load_target()
    tid = target["target_id"]
    conds = []
    try:
        st = review_status(settings)
        open_ = [r["exam_id"] for r in st if r["status"] != "verified"]
        conds.append(_cond("annotations_human_verified", bool(st) and not open_,
                           "all midterms verified" if st and not open_ else f"not verified: {open_ or 'no corpus'}"))
    except FileNotFoundError as e:
        conds.append(_cond("annotations_human_verified", False, f"corpus not ingested ({e})"))
    snap = None
    try:
        snap = require_intact(select_snapshot(settings, "validated", "topic"))
        conds.append(_cond("validated_snapshot", True, f"{snap['dataset_id']}@{snap['version']}"))
    except (EvaluationRejected, FileNotFoundError) as e:
        conds.append(_cond("validated_snapshot", False, str(e)))
    binding = [r for r in list_runs(kind="final_backtest")
               if (r.get("decision") or {}).get("binding") and snap is not None
               and r["snapshot"]["content_sha256"] == snap["content_sha256"]]
    conds.append(_cond("binding_final_backtest", bool(binding),
                       f"run {binding[-1]['run_id']}" if binding else
                       "no binding final backtest on the validated snapshot (`exampredict backtest run`)"))
    try:
        path = require_expert_assessment(tid, coarse_codes(load_taxonomy()), check_db=check_db)
        conds.append(_cond("expert_assessment_frozen", True, path))
    except ExpertGateError as e:
        conds.append(_cond("expert_assessment_frozen", False, str(e)))
    conds += target_conditions(target, today, cutoff)
    conds.append(_code_condition())
    return {"target_id": tid, "workflow": "B", "status": "validated", "ready": all(c["ok"] for c in conds),
            "conditions": conds}


def _code_condition() -> dict[str, Any]:
    from exampredict.features.dataset import git_state

    code = git_state()
    return _cond("code_clean", code.get("commit") is not None and not code.get("dirty"),
                 f"commit {str(code.get('commit'))[:10]}{' (dirty)' if code.get('dirty') else ''}")


# --------------------------------------------------------------------------- Workflow A
ENGINE_DATASET = "exploratory_engine_exam_topic"
STATISTICAL_DEFAULTS = ("B3", "B5-mean")
MIN_FOLDS_A = 3
AUTHORISATION_NOTE = ("technical readiness only; a target prediction additionally requires the owner's explicit "
                      "authorisation of Phase 7 (Workflow A output is PROVISIONAL, never research-grade)")


def _evaluated_defaults(run: dict[str, Any]) -> set[str]:
    import pandas as pd

    path = Path(run["path"]) / "summary.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(df.loc[df.scheme == "rolling_origin", "predictor"].astype(str))


def timing_condition(target: dict[str, Any], now: dt.datetime, cutoff: dt.datetime | None) -> dict[str, Any]:
    from exampredict.prospective import VersionError, exam_boundary, timing_problems

    try:
        boundary, how = exam_boundary(target)
        probs = timing_problems(target, now, cutoff or now)
    except VersionError as e:
        return _cond("exam_timing", False, str(e))
    return _cond("exam_timing", not probs, "; ".join(probs) if probs else
                 f"cutoff {(cutoff or now).isoformat()} <= now < exam boundary {boundary.isoformat()} ({how})")


def scope_condition(target: dict[str, Any], scenario: str | None) -> dict[str, Any]:
    scope = target.get("scope") or {}
    options = sorted(target.get("scope_scenarios") or {})
    if scope.get("confirmed") is True:
        fixed = scope.get("confirmed_scenario")
        src = (scope.get("confirmation") or {}).get("source", "owner")
        if fixed is not None and fixed not in options:
            return _cond("scope_assumption", False, f"confirmed_scenario {fixed!r} is not a known scenario {options}")
        if scenario is not None and fixed is not None and scenario != fixed:
            return _cond("scope_assumption", False, f"scenario {scenario!r} contradicts the confirmed scope "
                                                    f"({fixed!r}, source {src})")
        return _cond("scope_assumption", True, f"scope confirmed by the owner (scenario {fixed!r}, source {src})")
    if scenario is None:
        return _cond("scope_assumption", False, f"scope unconfirmed: choose an explicit LA scenario ({options})")
    if scenario not in options:
        return _cond("scope_assumption", False, f"unknown scenario {scenario!r}; options: {options}")
    return _cond("scope_assumption", True, f"scope UNCONFIRMED; explicit working assumption {scenario!r} "
                                           f"(reported with every output)")


def product_readiness(settings: Settings, scenario: str | None = None, cutoff: dt.datetime | None = None,
                      now: dt.datetime | None = None, check_db: bool = True,
                      runs_dir: Path | None = None) -> dict[str, Any]:
    """Workflow A (automated, provisional). Computes no prediction and reads no target-row values."""
    from exampredict.annotation import load_taxonomy
    from exampredict.annotation_sources import EVAL_POOL_POLICIES, SourceError, resolve_engine_run
    from exampredict.baselines.expert import ExpertGateError, require_expert_assessment
    from exampredict.evaluation.runs import EvaluationRejected, list_runs, require_intact, select_snapshot
    from exampredict.features.config import load_target_versioned
    from exampredict.features.dataset import coarse_codes

    now = now or dt.datetime.now(dt.timezone.utc)
    target, target_sha = load_target_versioned()
    conds: list[dict[str, Any]] = []
    seg, man = settings.interim_dir / "segments.json", settings.manifest_path
    conds.append(_cond("inputs_ingested", seg.exists() and man.exists(),
                       "manifest and segments present" if seg.exists() and man.exists() else
                       "corpus not ingested (`exampredict ingest`)"))
    run = None
    try:
        run = resolve_engine_run(settings, pool_policy="prior")
        ok = run.get("pool_policy") in EVAL_POOL_POLICIES
        conds.append(_cond("engine_run_chronological", ok, f"{run['run_id']} (pool {run.get('pool_policy')}, "
                                                           f"file hashes verified)"))
    except (SourceError, FileNotFoundError) as e:
        conds.append(_cond("engine_run_chronological", False, str(e)))
    snap = None
    try:
        snap = require_intact(select_snapshot(settings, "exploratory", "topic", dataset_id=ENGINE_DATASET))
        fails = [c["check"] for c in snap.get("leakage_checks") or [] if c.get("status") == "fail"]
        probs = ([f"failed leakage checks {fails}"] if fails else []) \
            + ([f"built from engine run {snap.get('engine_run')}, current is {run['run_id']}"]
               if run and snap.get("engine_run") != run["run_id"] else []) \
            + (["built from an older target config"] if snap.get("target_config_sha256") != target_sha else [])
        conds.append(_cond("engine_snapshot", not probs,
                           "; ".join(probs) if probs else f"{snap['dataset_id']}@{snap['version']} intact"))
    except (EvaluationRejected, FileNotFoundError) as e:
        conds.append(_cond("engine_snapshot", False, str(e)))
    evaluated = [r for r in list_runs(runs_dir, kind="baselines")
                 if snap is not None and r["snapshot"]["content_sha256"] == snap["content_sha256"]
                 and (r.get("n_folds") or {}).get("rolling_origin", 0) >= MIN_FOLDS_A
                 and set(STATISTICAL_DEFAULTS) <= _evaluated_defaults(r)]
    conds.append(_cond("statistical_defaults_evaluated", bool(evaluated),
                       f"run {evaluated[-1]['run_id']} ({evaluated[-1]['n_folds']['rolling_origin']} rolling folds)"
                       if evaluated else f"no baseline run with {'/'.join(STATISTICAL_DEFAULTS)} on the engine "
                                         f"snapshot (>= {MIN_FOLDS_A} rolling-origin folds)"))
    conds.append(timing_condition(target, now, cutoff))
    conds.append(scope_condition(target, scenario))
    conds.append(_code_condition())
    info = []
    try:
        path = require_expert_assessment(target["target_id"], coarse_codes(load_taxonomy()), check_db=check_db)
        info.append(_cond("expert_assessment", True, f"recorded ({path}); usable for a research comparison"))
    except ExpertGateError:
        info.append(_cond("expert_assessment", False, "not recorded - not required for Workflow A; record it BEFORE "
                                                      "the first Workflow A output if an independent comparison "
                                                      "is wanted"))
    notes = sorted((settings.data_dir / "lecture_notes" / "evidence").glob("*.json"))
    info.append(_cond("lecture_note_evidence", bool(notes), f"{len(notes)} evidence file(s)" if notes else
                      "none computed (`exampredict notes evidence`)"))
    info.append(_cond("human_verification", False, "0 human-verified annotations required for Workflow A; output "
                                                   "stays PROVISIONAL"))
    return {"target_id": target["target_id"], "workflow": "A", "status": "provisional",
            "ready": all(c["ok"] for c in conds), "conditions": conds, "info": info, "note": AUTHORISATION_NOTE}


def readiness(settings: Settings, workflow: str = "B", **kw: Any) -> dict[str, Any]:
    if workflow == "A":
        return product_readiness(settings, **kw)
    if workflow == "B":
        return prediction_readiness(settings, **kw)
    raise ValueError("workflow must be 'A' or 'B'")


def assert_prediction_ready(settings: Settings, check_db: bool = True, workflow: str = "B",
                            **kw: Any) -> dict[str, Any]:
    r = readiness(settings, workflow, check_db=check_db, **kw)
    if not r["ready"]:
        raise PredictionBlocked(f"target prediction blocked (Workflow {workflow}): " + "; ".join(
            f"{c['condition']}: {c['detail']}" for c in r["conditions"] if not c["ok"]))
    return r
