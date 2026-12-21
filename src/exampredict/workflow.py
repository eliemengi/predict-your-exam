"""Automated end-to-end workflow (Phase 6.2, Workflow A plumbing). Computes NO target prediction.

``exampredict workflow run`` chains the existing components:

 1 inventory        content fingerprint of the source files (sha256) -> change detection
 2 ingest           safe ingestion + segmentation (only when the fingerprint changed, or forced)
 3 engine_run       automated annotation with a chronological (``prior``) reference pool
 4 quality          completeness / unknown point mass / disagreement with the curated labels
 5 curriculum       current-semester material availability (registered materials, scope statements)
 6 lecture_notes    structured lecture-note evidence (if an extraction exists; current semester only)
 7 datasets         exploratory curated + engine snapshots (content-addressed, append-only)
 8 baselines        statistical baselines on both snapshots (B0-B6; defaults B3 / B5-mean)
 9 ml               eligible classical ML on both snapshots (falls back to named baselines)
10 source_compare   curated vs engine labels on identical folds
11 model_selection  descriptive assessment (no model is promoted by this step)
12 readiness        Workflow A and Workflow B readiness (technical; no prediction)

Every step is idempotent: snapshots and runs are content-addressed, so re-running unchanged inputs
returns the existing artefacts. The state file ``data/workflow/state.json`` records the last result
of each step; an interrupted run resumes by simply running again. This runs locally;
the only AI-assisted input (the lecture-note extraction) is a versioned data file that is validated
and consumed autonomously.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from exampredict.config import Settings

STEPS = ("inventory", "ingest", "engine_run", "quality", "curriculum", "lecture_notes", "datasets", "baselines",
         "ml", "source_compare", "model_selection", "readiness")
SKIPPABLE = {"ml", "source_compare", "lecture_notes"}
# Backoff (seconds) for replacing state.json. On Windows another process (virus scanner, indexer) may hold the
# just-written file open for a moment; os.replace then raises PermissionError (sharing violation). Observed in a
# full test run. A persistent error is still raised after the last attempt.
REPLACE_BACKOFF = (0.05, 0.1, 0.2, 0.4, 0.8)


class WorkflowError(RuntimeError):
    pass


def state_path(settings: Settings) -> Path:
    return settings.data_dir / "workflow" / "state.json"


def load_state(settings: Settings) -> dict[str, Any]:
    p = state_path(settings)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"steps": {}, "history": []}


def _save_state(settings: Settings, state: dict[str, Any]) -> None:
    p = state_path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for delay in (*REPLACE_BACKOFF, None):
        try:
            tmp.replace(p)               # atomic: an interruption never leaves a half-written state
            return
        except PermissionError:          # transient sharing violation (Windows); bounded retry, then raise
            if delay is None:
                raise
            time.sleep(delay)


def _source_files(settings: Settings) -> dict[str, str]:
    """name -> sha256 of the top-level ingestion inputs (no recursive scan of other directories)."""
    from exampredict.ingest.inventory import sha256_file

    return {p.name: sha256_file(p) for p in sorted(settings.source_dir.iterdir(), key=lambda p: p.name)
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".pdf", ".zip")}


def _manifest_inputs(settings: Settings) -> dict[str, str] | None:
    """The same mapping as recorded by the last ingest (zip members map to their container)."""
    if not settings.manifest_path.exists():
        return None
    out: dict[str, str] = {}
    for e in json.loads(settings.manifest_path.read_text(encoding="utf-8")).get("entries", []):
        if e.get("source_container"):
            out[e["source_container"]] = e.get("container_sha256")
        else:
            out[e["source_path"]] = e["sha256"]
    return out


def input_fingerprint(settings: Settings) -> dict[str, Any]:
    """Content fingerprint of the ingestion inputs; ``matches_manifest``: identical to the inputs of
    the last ingest (so a first workflow run does not re-ingest unchanged sources)."""
    files = _source_files(settings)
    blob = json.dumps(files, sort_keys=True).encode("utf-8")
    return {"n_files": len(files), "sha256": hashlib.sha256(blob).hexdigest(),
            "matches_manifest": files == _manifest_inputs(settings)}


def _config_fingerprint() -> str:
    from exampredict.config import PROJECT_ROOT

    h = hashlib.sha256()
    for rel in ("config/targets", "config/features", "config/annotation", "config/taxonomy"):
        d = PROJECT_ROOT / rel
        for p in sorted(d.glob("*.yaml")) if d.exists() else []:
            h.update(p.name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


# --------------------------------------------------------------------------- steps
def _step_inventory(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    fp = input_fingerprint(settings)
    prev = (ctx["state"]["steps"].get("inventory") or {}).get("result") or {}
    seg = settings.interim_dir / "segments.json"
    same = fp["sha256"] == prev.get("sha256") if prev.get("sha256") else fp["matches_manifest"]
    ctx["inputs_changed"] = not same or not seg.exists()
    return fp | {"changed": ctx["inputs_changed"]}


def _step_ingest(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict import pipeline

    if not (ctx["inputs_changed"] or ctx["force_ingest"]):
        return {"skipped": "inputs unchanged (segments.json kept)"}
    r = pipeline.run(settings)
    return {"exams": len(r["exams"]), "exercises": len(r["exercises"]), "lecture_units": len(r["lecture_units"]),
            "flags": len(r["flags"])}


def _step_engine_run(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.annotation_sources import create_engine_run

    run = create_engine_run(settings, "prior")
    ctx["engine_run"] = run["run_id"]
    return {k: run[k] for k in ("run_id", "pool_policy", "n_items", "support", "created")}


def _step_quality(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.annotation import load_taxonomy
    from exampredict.annotation_sources import completeness_report, curated_disagreements, resolve_engine_run

    run = resolve_engine_run(settings, ctx.get("engine_run"))
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    tax = load_taxonomy()
    rep = completeness_report(seg, run, tax)
    try:
        dis = len(curated_disagreements(settings, run, tax))
    except FileNotFoundError:            # an unseen corpus without curated labels
        dis = None
    return {"totals": rep["totals"], "curated_disagreements": dis,
            "note": "engine labels are auto_classified; agreement with curated labels is in-sample, not accuracy"}


def _step_curriculum(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.materials import list_materials, materials_at, scope_statements

    mats = list_materials(settings)
    now = ctx["now"]
    return {"registered_materials": sum(m["entry"] == "document" for m in mats),
            "available_at_now": len(materials_at(settings, now)),
            "scope_statements": len(scope_statements(settings)),
            "instructor_information": sum(m["entry"] == "instructor_information" for m in mats),
            "note": "scope statements and instructor information never change the target config automatically"}


def _step_lecture_notes(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.annotation import load_taxonomy
    from exampredict.lecture_notes import compute_evidence, extraction_path

    if extraction_path(settings) is None:
        return {"skipped": "no lecture-note extraction"}
    r = compute_evidence(settings, load_taxonomy(), ctx["now"])
    return {"path": r.get("path"), "content_sha256": r["content_sha256"], "available": r["available_at_cutoff"],
            "summary": r["summary"]}


def _step_datasets(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.features.run import build_all

    out = {}
    for source in ("curated", "engine"):
        try:
            res = build_all(settings, "exploratory", ctx["scenario"], register_db=ctx["register_db"],
                            annotation_source=source, engine_run_id=ctx.get("engine_run") if source == "engine"
                            else None)
        except FileNotFoundError as e:
            if source == "curated":       # an unseen corpus has no curated labels: engine only
                out[source] = {"skipped": str(e)}
                continue
            raise
        out[source] = [{k: r[k] for k in ("dataset_id", "version", "created", "verification_status")}
                       | {"failed_checks": [c["check"] for c in r["checks"] if c["status"] == "fail"]}
                       for r in res]
    return out


def _evaluate(settings: Settings, ctx: dict[str, Any], kind: str) -> dict[str, Any]:
    from exampredict.evaluation import runs as brun
    from exampredict.evaluation.runs import EvaluationRejected
    from exampredict.ml import runs as mrun

    fn = brun.run if kind == "baselines" else mrun.run
    out = {}
    for ds in ("exploratory_exam_topic", "exploratory_engine_exam_topic"):
        try:
            r = fn(settings, "exploratory", "topic", ds, register_db=ctx["register_db"], with_sensitivity=False)
        except (EvaluationRejected, FileNotFoundError) as e:
            out[ds] = {"skipped": str(e)}
            continue
        out[ds] = {"run_id": r["run_id"], "created": r["created"], "n_folds": r["n_folds"],
                   "snapshot": f"{r['snapshot']['dataset_id']}@{r['snapshot']['version']}"}
    return out


def _step_baselines(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    return _evaluate(settings, ctx, "baselines")


def _step_ml(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    return _evaluate(settings, ctx, "ml")


def _step_source_compare(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.evaluation import source_compare
    from exampredict.evaluation.runs import require_intact, select_snapshot

    try:
        cur = require_intact(select_snapshot(settings, "exploratory", "topic", "exploratory_exam_topic"))
    except FileNotFoundError as e:
        return {"skipped": f"no curated snapshot ({e})"}
    eng = require_intact(select_snapshot(settings, "exploratory", "topic", "exploratory_engine_exam_topic"))
    r = source_compare.run(settings, cur, eng, with_ml=ctx["with_ml"])
    return {"run_id": r["run_id"], "created": r["created"], "path": r["path"]}


def model_selection(settings: Settings, runs_dir: Path | None = None) -> dict[str, Any]:
    """Descriptive: the defaults stay B3 / B5-mean unless a binding protocol decides otherwise."""
    from exampredict.evaluation.runs import list_runs

    binding = [r for r in list_runs(runs_dir, kind="final_backtest") if (r.get("decision") or {}).get("binding")]
    return {"default_probability": "B3", "default_share": "B5-mean",
            "binding_final_backtest": binding[-1]["run_id"] if binding else None,
            "basis": "pre-registered defaults (ADR 0004/0006); no binding backtest changes them" if not binding
            else "binding final backtest available: see its decision",
            "ml_status": "evaluated as experimental challenger only; no demonstrated advantage is claimed here"}


def _step_model_selection(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    return model_selection(settings)


def _step_readiness(settings: Settings, ctx: dict[str, Any]) -> dict[str, Any]:
    from exampredict.readiness import prediction_readiness, product_readiness

    a = product_readiness(settings, scenario=ctx["scenario_assumption"], now=ctx["now"],
                          check_db=ctx["register_db"])
    b = prediction_readiness(settings, check_db=ctx["register_db"])
    short = lambda r: {"ready": r["ready"], "blocked_by": [c["condition"] for c in r["conditions"] if not c["ok"]]}
    return {"A": short(a), "B": short(b), "note": a["note"]}


FUNCS: dict[str, Callable[[Settings, dict[str, Any]], dict[str, Any]]] = {
    "inventory": _step_inventory, "ingest": _step_ingest, "engine_run": _step_engine_run, "quality": _step_quality,
    "curriculum": _step_curriculum, "lecture_notes": _step_lecture_notes, "datasets": _step_datasets,
    "baselines": _step_baselines, "ml": _step_ml, "source_compare": _step_source_compare,
    "model_selection": _step_model_selection, "readiness": _step_readiness}


def default_scenario(target: dict[str, Any] | None = None) -> str:
    """Dataset scenario: the confirmed one once the owner confirmed the scope, else ``la_conditional``."""
    from exampredict.features.config import load_target

    scope = (target if target is not None else load_target()).get("scope") or {}
    if scope.get("confirmed") is True and scope.get("confirmed_scenario"):
        return str(scope["confirmed_scenario"])
    return "la_conditional"


def run(settings: Settings, scenario: str | None = None, scenario_assumption: str | None = None,
        force_ingest: bool = False, with_ml: bool = True, register_db: bool = True, only: list[str] | None = None,
        now: dt.datetime | None = None, progress: Callable[[str, dict[str, Any]], None] | None = None
        ) -> dict[str, Any]:
    """Run the steps in order; stop at the first failure (state keeps every completed step)."""
    unknown = set(only or []) - set(STEPS)
    if unknown:
        raise WorkflowError(f"unknown steps {sorted(unknown)}; steps: {STEPS}")
    scenario = scenario or default_scenario()
    now = now or dt.datetime.now(dt.timezone.utc)
    state = load_state(settings)
    ctx = {"state": state, "scenario": scenario, "scenario_assumption": scenario_assumption,
           "force_ingest": force_ingest, "with_ml": with_ml, "register_db": register_db, "now": now,
           "inputs_changed": False}
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    record = {"started_at": started, "config_sha256": _config_fingerprint(), "steps": {}}
    status = "complete"
    for name in STEPS:
        if only and name not in only and name != "inventory":
            continue
        if name == "ml" and not with_ml:
            continue
        t0 = dt.datetime.now(dt.timezone.utc)
        try:
            res = FUNCS[name](settings, ctx)
            entry = {"status": "ok", "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "seconds": round((dt.datetime.now(dt.timezone.utc) - t0).total_seconds(), 1), "result": res}
        except Exception as e:  # noqa: BLE001 - recorded, then the run stops (resume = run again)
            entry = {"status": "failed", "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
            status = f"failed at {name}"
        state["steps"][name] = entry
        record["steps"][name] = entry["status"]
        _save_state(settings, state)
        if progress:
            progress(name, entry)
        if entry["status"] == "failed":
            break
    record["status"] = status
    state["history"] = (state.get("history") or [])[-49:] + [record]
    _save_state(settings, state)
    return {"status": status, "steps": {k: state["steps"][k] for k in record["steps"]},
            "state_path": str(state_path(settings))}
