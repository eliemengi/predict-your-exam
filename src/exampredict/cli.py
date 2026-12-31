"""Command line interface: `exampredict <command>` (or `python -m exampredict.cli <command>`)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from exampredict.config import get_settings


def _cmd_ingest(args: argparse.Namespace) -> int:
    from exampredict import pipeline

    r = pipeline.run(get_settings(), force_extract=args.force)
    print(f"exams={len(r['exams'])} exercises={dict(Counter(x['series'] for x in r['exercises']))} "
          f"lecture_units={len(r['lecture_units'])} near_duplicates={len(r['near_duplicates'])}")
    print(f"flags={dict(Counter(f['kind'] for f in r['flags']))}")
    for k, a in r["annotations"].items():
        print(f"annotation {k}: valid={a['valid']} verified={a['n_verified']}/{a['n_items']} {a['errors'] or ''}")
    return 0


def _cmd_db_health(_: argparse.Namespace) -> int:
    from exampredict.db.session import health_check

    print(json.dumps(health_check(), indent=1))
    return 0


def _cmd_db_load(_: argparse.Namespace) -> int:
    from exampredict.db.load import load_all
    from exampredict.db.session import session_scope

    with session_scope() as s:
        print(json.dumps(load_all(s, get_settings()), indent=1))
    return 0


def _cmd_db_import(args: argparse.Namespace) -> int:
    from exampredict.backend.contracts import BackendError
    from exampredict.db.course_import import command

    try:
        rows = command(args.course, args.dry_run, args.workspace)
    except BackendError as e:
        print(f"error: {e}")
        return 2
    print("dry run, nothing stored" if args.dry_run else "stored", "- new rows:", rows or "none")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from exampredict.validation import run_checks, write_report

    settings = get_settings()
    checks = run_checks(settings, verify_hashes=not args.no_hash)
    for c in checks:
        print(f"[{c.status.upper():4}] {c.name}: {c.detail}")
    path = write_report(checks, settings)
    summary = Counter(c.status for c in checks)
    print(f"\n{dict(summary)} -> {path}")
    return 1 if summary.get("fail") else 0


def _cmd_review_sheets(_: argparse.Namespace) -> int:
    from exampredict.review import write_review_sheets

    for p in write_review_sheets(get_settings()):
        print(p)
    return 0


def _cmd_review_table(_: argparse.Namespace) -> int:
    from exampredict.review import write_review_table

    for p in write_review_table(get_settings()):
        print(p)
    return 0


def _cmd_review_workbook(_: argparse.Namespace) -> int:
    from exampredict.review_workflow import ReviewError, write_workbook

    try:
        r = write_workbook(get_settings())
    except ReviewError as e:
        print(f"ERROR: {e}")
        return 2
    print(f"workbook: {r['workbook_html']}\n          {r['workbook_md']}")
    print(f"decisions file: {r['decisions']} "
          f"({'created from template' if r['decisions_created'] else 'exists, not overwritten'})")
    print(f"items={r['items']} flagged={r['flagged']}; alternatives that change coarse-topic occurrence: "
          f"{', '.join(r['occurrence_relevant']) or 'none'}")
    print("AI verdicts/alternatives are review aids, not human verification. Nothing has been decided.")
    return 0


def _cmd_review_apply(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.review_workflow import ReviewError, apply_plan, load_alternatives, load_corpus, parse_decisions

    settings = get_settings()
    review_dir = settings.annotations_dir / "review"
    path = Path(args.decisions) if args.decisions else review_dir / "decisions.yaml"
    try:
        corpus = load_corpus(settings)
        plan = parse_decisions(path, corpus, load_alternatives(review_dir / "alternatives.yaml", corpus.tax))
        r = apply_plan(settings, corpus, plan, write=args.write)
    except (ReviewError, FileNotFoundError) as e:
        print(f"NOT APPLIED: {e}")
        return 2
    print(f"reviewer: {plan.reviewer}; conventions decided: {plan.conventions or 'none'}")
    for key, s in r["exams"].items():
        print(f"  {key}: {s['would_be_verified']}/{s['items']} verified after apply; decisions={s['decisions']}; "
              f"changed={s['changed_labels'] or '-'}; unresolved={len(s['unresolved'])}"
              + (" -> FULLY VERIFIED" if s["fully_verified_after"] else ""))
    if r["written"]:
        print(f"written; backups in {r['backup_dir']}. Next: exampredict ingest; exampredict validate; "
              f"exampredict db-load; exampredict features build")
    else:
        print("DRY RUN - nothing written. Re-run with --write to apply.")
    return 0


def _cmd_review_status(_: argparse.Namespace) -> int:
    from exampredict.review_workflow import review_status

    rows = review_status(get_settings())
    for r in rows:
        print(f"{r['exam_id']}: {r['verified']}/{r['items']} verified, AI-flagged open={r['flagged_open']}, "
              f"rejected={r['rejected']}, status={r['status']}, reviewer={r['reviewer'] or '-'}"
              + (f", ERRORS: {r['errors']}" if r["errors"] else ""))
    done = all(r["status"] == "verified" for r in rows)
    print("all midterms human-verified" if done else
          "BLOCKER: not all midterms are human-verified -> validated datasets/evaluation stay rejected")
    return 0 if done else 1


def _print_checks(checks: list[dict]) -> int:
    for c in checks:
        print(f"  [{c['status'].upper():7}] {c['check']}: {c['detail']}")
    return sum(c["status"] == "fail" for c in checks)


def _cmd_features_build(args: argparse.Namespace) -> int:
    import datetime as dt

    from exampredict.features.dataset import DatasetRejected
    from exampredict.features.run import build_all

    from exampredict.annotation_sources import SourceError

    cutoff = dt.date.fromisoformat(args.cutoff) if args.cutoff else None
    if args.mode == "exploratory":
        src = args.annotation_source or "curated"
        print(f"EXPLORATORY mode: uses {'ENGINE (auto_classified)' if src == 'engine' else 'PROPOSED'} "
              f"(unverified) annotations; all outputs are PROVISIONAL.")
    from exampredict.workflow import default_scenario

    try:
        results = build_all(get_settings(), args.mode, args.scenario or default_scenario(), cutoff,
                            register_db=not args.no_db,
                            annotation_source=args.annotation_source, engine_run_id=args.engine_run,
                            engine_pool=args.engine_pool)
    except (DatasetRejected, SourceError) as e:
        print(f"REJECTED: {e}")
        return 2
    fails = 0
    for r in results:
        print(f"{r['dataset_id']} {r['version']} rows={r['rows']} features={r['features']} "
              f"{'NEW' if r['created'] else 'identical snapshot exists'} -> {r['path']}")
        print(f"  verification={r['verification_status']} db: {r['db']}")
        fails += _print_checks(r["checks"])
    return 1 if fails else 0


def _snapshot(args: argparse.Namespace) -> dict:
    from exampredict.features.run import find_snapshot

    return find_snapshot(get_settings(), args.dataset_id, args.version)


def _cmd_features_validate(args: argparse.Namespace) -> int:
    from exampredict.features.run import validate_snapshot

    meta = _snapshot(args)
    print(f"{meta['dataset_id']} @ {meta['version']}")
    return 1 if _print_checks(validate_snapshot(meta)) else 0


def _cmd_features_inspect(args: argparse.Namespace) -> int:
    from exampredict.features.run import inspect

    print(inspect(_snapshot(args)))
    return 0


def _cmd_features_reproduce(args: argparse.Namespace) -> int:
    from exampredict.features.run import reproduce

    r = reproduce(get_settings(), _snapshot(args))
    print(json.dumps(r, indent=1))
    return 0 if r["identical"] else 1


def _cmd_features_list(_: argparse.Namespace) -> int:
    from exampredict.features.dataset import list_snapshots

    for m in list_snapshots(get_settings()):
        print(f"{m['dataset_id']:42} {m['version']:28} mode={m['mode']:11} rows={m['n_rows']:4} "
              f"verification={m['verification_status']}")
    return 0


def _cmd_review_priority(_: argparse.Namespace) -> int:
    from exampredict.review import write_priority_report

    print(write_priority_report(get_settings()))
    return 0


def _baseline_registry():
    from exampredict.baselines.models import registry
    from exampredict.evaluation.runs import load_config

    cfg = load_config()
    return registry(cfg["defaults"]), cfg


def _cmd_baselines_list(_: argparse.Namespace) -> int:
    reg, cfg = _baseline_registry()
    for b in reg.values():
        print(f"{b.id:10} v{b.version} {b.method_kind:9} targets={','.join(b.targets):18} "
              f"{'probabilistic' if b.probabilistic else 'score/share only':16} {b.name}")
    h = cfg["heuristic"]
    print(f"{h['id']:10} v{h['version']} heuristic targets=ranking            not a probability  "
          f"curriculum heuristic (target row only; gated by expert assessment)")
    print("B7         = B0-B6 applied to task-type groups (`baselines evaluate --units tasktype`)")
    return 0


def _cmd_baselines_show(args: argparse.Namespace) -> int:
    reg, cfg = _baseline_registry()
    obj = cfg["heuristic"] if args.baseline_id == cfg["heuristic"]["id"] else reg[args.baseline_id].describe()
    print(json.dumps(obj, indent=1))
    return 0


def _cmd_baselines_evaluate(args: argparse.Namespace) -> int:
    from exampredict.evaluation.runs import EvaluationRejected, run

    if args.mode == "exploratory":
        print("EXPLORATORY evaluation on PROPOSED annotations: all results are PROVISIONAL.")
    try:
        r = run(get_settings(), args.mode, "task_type_group" if args.units == "tasktype" else "topic",
                args.dataset_id, args.version, register_db=not args.no_db, with_sensitivity=not args.no_sensitivity)
    except EvaluationRejected as e:
        print(f"REJECTED: {e}")
        return 2
    print(f"run {r['run_id']} ({r['status']}) {'NEW' if r['created'] else 'identical run exists'} -> {r['path']}")
    print(f"  snapshot {r['snapshot']['dataset_id']}@{r['snapshot']['version']}; db: {r.get('db')}")
    return 1 if _print_checks(r["checks"]) else 0


def _cmd_baselines_runs(args: argparse.Namespace) -> int:
    from exampredict.evaluation.runs import list_runs

    for r in list_runs(kind=args.kind):
        print(f"{r['run_id']:28} {r.get('kind', 'baselines'):9} {r['status']:11} {r['unit_kind']:16} "
              f"{r['snapshot']['dataset_id']}@{r['snapshot']['version']}")
    return 0


def _cmd_baselines_compare(args: argparse.Namespace) -> int:
    import pandas as pd

    from exampredict.evaluation.runs import compare, find_run

    info = find_run(args.run_id, kind=args.kind)
    print(f"{info['run_id']} ({info['status'].upper()}) scheme={args.scheme}; semester-weighted means over folds")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(compare(info, args.scheme).round(3).to_string())
    return 0


def _cmd_baselines_export(args: argparse.Namespace) -> int:
    import shutil
    from pathlib import Path

    from exampredict.config import PROJECT_ROOT
    from exampredict.evaluation.runs import find_run, render_html

    info = find_run(args.run_id, kind=args.kind)
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / args.kind / f"{info['run_id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Path(info["path"]) / "report.md"
    shutil.copyfile(src, out)
    html_out = out.with_suffix(".html")
    html_out.write_text(render_html(src.read_text(encoding="utf-8"), f"{args.kind} evaluation {info['run_id']}"),
                        encoding="utf-8")
    print(out)
    print(html_out)
    return 0


def _cmd_baselines_reproduce(args: argparse.Namespace) -> int:
    from exampredict.evaluation.runs import find_run, reproduce

    info = find_run(args.run_id, kind=args.kind)
    if info.get("kind", "baselines") == "ml":
        from exampredict.ml.runs import reproduce as reproduce_ml
        r = reproduce_ml(get_settings(), info)
    else:
        r = reproduce(get_settings(), info)
    print(json.dumps(r, indent=1))
    return 0 if r["identical"] else 1


def _target_units() -> tuple[str, list[str]]:
    from exampredict.annotation import load_taxonomy
    from exampredict.features.config import load_target
    from exampredict.features.dataset import coarse_codes

    return load_target()["target_id"], coarse_codes(load_taxonomy())


def _cmd_expert_template(args: argparse.Namespace) -> int:
    from exampredict.baselines.expert import predictions_dir, template

    target_id, units = _target_units()            # target_id validated (path-safe) by load_target
    out = predictions_dir() / "expert" / f"{target_id}.yaml"
    if out.exists():
        print(f"exists, not overwritten: {out}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template(target_id, units), encoding="utf-8")
    print(out)
    return 0


def _cmd_expert_record(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.baselines.expert import ExpertGateError, record

    target_id, units = _target_units()
    try:
        r = record(Path(args.file), units, target_id, register_db=not args.no_db)
    except ExpertGateError as e:
        print(f"NOT RECORDED: {e}")
        return 2
    print(json.dumps(r, indent=1))
    return 0


def _cmd_expert_status(args: argparse.Namespace) -> int:
    from exampredict.baselines.expert import ExpertGateError, assessment_status, require_expert_assessment

    target_id, units = _target_units()
    try:
        for r in assessment_status(target_id, units, check_db=not args.no_db):
            print(f"  {'OK      ' if not r['problems'] else 'REJECTED'} {r['path']}"
                  + ("" if not r["problems"] else f": {'; '.join(r['problems'])}"))
        print(f"recorded (verified): {require_expert_assessment(target_id, units, check_db=not args.no_db)}")
        return 0
    except ExpertGateError as e:
        print(str(e))
        return 1


# --------------------------------------------------------------------------- Phase 5: ML
def _ml_models() -> list:
    from exampredict.ml.features import hist_params
    from exampredict.ml.models import build
    from exampredict.ml.runs import load_ml_config

    return build(load_ml_config(), hist_params())


def _cmd_ml_list(_: argparse.Namespace) -> int:
    for m in _ml_models():
        print(f"{m.id:16} v{m.version} {m.method_kind:11} {m.family:31} features={len(m.features) or '-':<2} "
              f"fallback={m.fallback}")
    print("Matched baselines B0-B6 run in the same evaluation on the same folds (B7 on task-type groups).")
    return 0


def _cmd_ml_show(args: argparse.Namespace) -> int:
    models = {m.id: m for m in _ml_models()}
    if args.model_id not in models:
        print(f"unknown model {args.model_id}; known: {', '.join(models)}")
        return 1
    print(json.dumps(models[args.model_id].describe(), indent=1))
    return 0


def _cmd_ml_evaluate(args: argparse.Namespace) -> int:
    from exampredict.evaluation.runs import EvaluationRejected
    from exampredict.ml.runs import run

    if args.mode == "exploratory":
        print("EXPLORATORY ML on PROPOSED annotations: all models, metrics and artifacts are PROVISIONAL.")
    try:
        r = run(get_settings(), args.mode, "task_type_group" if args.units == "tasktype" else "topic",
                args.dataset_id, args.version, register_db=not args.no_db, with_sensitivity=not args.no_sensitivity)
    except EvaluationRejected as e:
        print(f"REJECTED: {e}")
        return 2
    print(f"run {r['run_id']} ({r['status']}) {'NEW' if r['created'] else 'identical run exists'} -> {r['path']}")
    print(f"  snapshot {r['snapshot']['dataset_id']}@{r['snapshot']['version']}; artifacts: "
          f"{len(r.get('artifacts', []))}; db: {r.get('db')}")
    return 1 if _print_checks(r["checks"]) else 0


def _cmd_ml_artifact(args: argparse.Namespace) -> int:
    from exampredict.evaluation.runs import find_run
    from exampredict.ml import artifacts

    info = find_run(args.run_id, kind="ml")
    hits = [a for a in info.get("artifacts", []) if a["predictor"] == args.model_id
            and a["test_exam"] == args.test_exam and a["scheme"] == args.scheme]
    if not hits:
        print("no such artifact in the run manifest")
        return 1
    if not args.no_db:      # the run.json manifest is a local file; require the registry to agree
        try:
            reg = artifacts.registered_sha256(info["run_id"], args.model_id, args.scheme, args.test_exam)
        except Exception as e:  # noqa: BLE001
            print(f"REFUSED: registry not reachable ({type(e).__name__}); use --no-db to rely on run.json only")
            return 2
        if reg != hits[0]["sha256"]:
            print(f"REFUSED: run.json sha256 does not match the registry ({reg!r})")
            return 2
    try:
        obj = artifacts.load(hits[0]["path"], hits[0]["sha256"])
    except artifacts.ArtifactRefused as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"{hits[0]['path']} sha256={hits[0]['sha256'][:16]} verified; type={type(obj).__name__}")
    print(obj if isinstance(obj, dict) and "pipeline" not in obj else repr(obj)[:2000])
    return 0


def _add_ml_parser(sub) -> None:
    ml = sub.add_parser("ml", help="Phase 5 models (exploratory ML; validated mode rejects unverified data)")
    msub = ml.add_subparsers(dest="mcmd", required=True)
    msub.add_parser("list", help="list models").set_defaults(fn=_cmd_ml_list)
    sh = msub.add_parser("show", help="configuration of a model")
    sh.add_argument("model_id")
    sh.set_defaults(fn=_cmd_ml_show)
    ev = msub.add_parser("evaluate", help="train/evaluate per fold (default: validated; rejects unverified data)")
    ev.add_argument("--mode", choices=["validated", "exploratory"], default="validated")
    ev.add_argument("--units", choices=["topic", "tasktype"], default="topic")
    ev.add_argument("--dataset-id")
    ev.add_argument("--version")
    ev.add_argument("--no-db", action="store_true")
    ev.add_argument("--no-sensitivity", action="store_true")
    ev.set_defaults(fn=_cmd_ml_evaluate)
    msub.add_parser("runs", help="list ML runs").set_defaults(fn=_cmd_baselines_runs, kind="ml")
    for name, fn, hlp in (("compare", _cmd_baselines_compare, "semester-weighted summary of a run"),
                          ("export", _cmd_baselines_export, "write a run report to reports/ml (Markdown + HTML)"),
                          ("reproduce", _cmd_baselines_reproduce, "recompute a run, compare hashes, verify artifacts")):
        c = msub.add_parser(name, help=hlp)
        c.add_argument("run_id", nargs="?", help="run id or prefix (default: latest ML run)")
        if name == "compare":
            c.add_argument("--scheme", default="rolling_origin")
        if name == "export":
            c.add_argument("--out")
        c.set_defaults(fn=fn, kind="ml")
    ar = msub.add_parser("artifact", help="load a stored model artifact (sha256-verified) and print it")
    ar.add_argument("model_id")
    ar.add_argument("test_exam")
    ar.add_argument("--scheme", default="rolling_origin")
    ar.add_argument("--run-id")
    ar.add_argument("--no-db", action="store_true", help="skip the registry cross-check (run.json hash only)")
    ar.set_defaults(fn=_cmd_ml_artifact)


# --------------------------------------------------------------------------- Phase 6: final backtest
def _cmd_backtest_protocol(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.evaluation.final import DEFAULT_PROTOCOL, load_protocol, pinned_conventions

    path = Path(args.protocol) if args.protocol else DEFAULT_PROTOCOL
    proto, sha = load_protocol(path)
    r = proto["decision_rule"]
    conv = pinned_conventions(proto)
    print(f"{proto['protocol_id']} v{proto['protocol_version']} registered {proto['registered_on']} "
          f"sha256={sha[:16]} ({path.name}); conventions: {conv.label if conv else 'not pinned'}")
    for t in ("occurrence", "share"):
        print(f"  {t}: default {r[t]['default']}; challengers {', '.join(r[t]['challengers'])}; "
              f"primary {r[t]['primary_metric']} (min improvement {r[t]['min_improvement']})")
    print(f"  criteria: {', '.join(r['criteria'])}")
    print(f"  binding requires: {', '.join(r['binding_requires'])}")
    print(f"  annotation scenarios: {', '.join(proto['annotation_scenarios'])}")
    return 0


def _cmd_backtest_run(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.evaluation.final import run
    from exampredict.evaluation.runs import EvaluationRejected

    if args.mode == "exploratory":
        print("DRY RUN on PROPOSED annotations: every number and the decision are PROVISIONAL, not a decision.")
    try:
        r = run(get_settings(), args.mode, register_db=not args.no_db,
                protocol_path=Path(args.protocol) if args.protocol else None)
    except EvaluationRejected as e:
        print(f"REJECTED: {e}")
        return 2
    print(f"run {r['run_id']} ({r['status']}) {'NEW' if r['created'] else 'identical run exists'} -> {r['path']}")
    d = r["decision"]
    print(f"  decision status: {d['status']}")
    for t, v in d["targets"].items():
        print(f"  {t}: {v['outcome']} (qualifying: {', '.join(v['qualifying']) or 'none'})")
    print(f"  db: {r.get('db')}")
    return 1 if _print_checks(r["checks"]) else 0


def _cmd_backtest_reproduce(args: argparse.Namespace) -> int:
    from exampredict.evaluation.final import reproduce
    from exampredict.evaluation.runs import find_run

    r = reproduce(get_settings(), find_run(args.run_id, kind="final_backtest"))
    print(json.dumps(r, indent=1))
    return 0 if r["identical"] else 1


def _aware_ts(value: str | None, name: str):
    import datetime as dt

    if not value:
        return None
    ts = dt.datetime.fromisoformat(value)
    if ts.tzinfo is None:
        raise SystemExit(f"{name} must be timezone-aware, e.g. 2026-12-21T20:00+01:00")
    return ts


def _cmd_readiness(args: argparse.Namespace) -> int:
    from exampredict.readiness import prediction_readiness, product_readiness

    settings = get_settings()
    results = []
    if args.workflow in ("A", "both"):
        results.append(product_readiness(settings, scenario=args.scenario,
                                         cutoff=_aware_ts(args.cutoff, "--cutoff"), check_db=not args.no_db))
    if args.workflow in ("B", "both"):
        results.append(prediction_readiness(settings, check_db=not args.no_db))
    for r in results:
        label = {"A": "Workflow A (automated, PROVISIONAL)", "B": "Workflow B (research grade)"}[r["workflow"]]
        print(f"{label} - target {r['target_id']}: {'READY' if r['ready'] else 'BLOCKED'} "
              f"(no prediction is computed here)")
        for c in r["conditions"]:
            print(f"  [{'OK ' if c['ok'] else 'NO '}] {c['condition']}: {c['detail']}")
        for c in r.get("info", []):
            print(f"  [info] {c['condition']}: {c['detail']}")
        if r.get("note"):
            print(f"  note: {r['note']}")
    return 0 if all(r["ready"] for r in results) else 1


def _cmd_prospective_plan(_: argparse.Namespace) -> int:
    from exampredict.features.config import load_target
    from exampredict.prospective import list_versions, plan

    target = load_target()
    r = plan(target)
    print(f"target {r['target_id']}: exam {r['exam_date']} start {r['exam_start_time'] or 'unknown'}")
    print(f"  exam boundary {r['exam_boundary_local']} ({r['boundary_rule']})")
    print(f"  now {r['now_utc']}; a version could be frozen now: {r['freeze_possible_now']} "
          f"({r['hours_left']} h left)")
    print(f"  frozen versions: {len(list_versions(target['target_id']))} (append-only; none is created here)")
    print("  local timestamps document the process; they are not cryptographic proof of prospective creation")
    return 0


def _cmd_prospective_versions(_: argparse.Namespace) -> int:
    from exampredict.features.config import load_target
    from exampredict.prospective import list_versions, verify_versions

    tid = load_target()["target_id"]
    for v in list_versions(tid):
        print(f"{v['prediction_id']}  workflow={v['workflow']} status={v['status']} cutoff={v['information_cutoff']} "
              f"scenario={v['scope_scenario']}")
    probs = verify_versions(tid)
    print(f"integrity: {'OK' if not probs else probs}")
    return 1 if probs else 0


def _cmd_prospective_check(args: argparse.Namespace) -> int:
    import datetime as dt

    from exampredict.features.config import load_target
    from exampredict.prospective import VersionError, timing_problems

    now = dt.datetime.now(dt.timezone.utc)
    cutoff = _aware_ts(args.cutoff, "--cutoff") or now
    try:
        probs = timing_problems(load_target(), now, cutoff)
    except VersionError as e:
        probs = [str(e)]
    print("timing OK for a version created now" if not probs else "timing NOT OK: " + "; ".join(probs))
    return 1 if probs else 0


def _cmd_sources_compare(args: argparse.Namespace) -> int:
    from exampredict.evaluation import source_compare
    from exampredict.evaluation.runs import EvaluationRejected, require_intact, select_snapshot

    settings = get_settings()
    print("EXPLORATORY: curated (AI-curated, unverified) vs engine (auto_classified) labels on identical folds.")
    try:
        cur = require_intact(select_snapshot(settings, "exploratory", "topic", args.curated or "exploratory_exam_topic"))
        eng = require_intact(select_snapshot(settings, "exploratory", "topic",
                                             args.engine or "exploratory_engine_exam_topic"))
        r = source_compare.run(settings, cur, eng, with_ml=not args.no_ml)
    except (EvaluationRejected, FileNotFoundError, source_compare.SourceComparisonError) as e:
        print(f"REJECTED: {e}")
        return 2
    print(f"run {r['run_id']} {'NEW' if r['created'] else 'identical run exists'} -> {r['path']}")
    for metric in ("brier", "share_tvd"):
        tab = source_compare.by_setting(r["summary"], "rolling_origin", metric)
        for pred in ("B3", "B5-mean"):
            if pred in tab:
                vals = "  ".join(f"{k}={v:.4f}" for k, v in sorted(tab[pred].items()))
                print(f"  rolling_origin {metric:<9} {pred:<8} {vals}")
    print("  agreement with the curated reference is NOT accuracy (the reference is unverified)")
    return 0


def _cmd_workflow_run(args: argparse.Namespace) -> int:
    from exampredict import workflow

    def progress(name, entry):
        extra = entry.get("error") or json.dumps(entry.get("result"), default=str)[:160]
        print(f"  [{entry['status']:<6}] {name:<16} {entry.get('seconds', '')}s {extra}")

    print("Workflow A pipeline (automated, PROVISIONAL; computes no target prediction)")
    r = workflow.run(get_settings(), scenario=args.scenario, scenario_assumption=args.assume_scenario,
                     force_ingest=args.force_ingest, with_ml=not args.no_ml, register_db=not args.no_db,
                     only=args.step, progress=progress)
    print(f"status: {r['status']}; state -> {r['state_path']}")
    return 0 if r["status"] == "complete" else 1


def _cmd_workflow_status(_: argparse.Namespace) -> int:
    from exampredict import workflow

    st = workflow.load_state(get_settings())
    if not st["steps"]:
        print("no workflow run recorded")
        return 0
    for name in workflow.STEPS:
        e = st["steps"].get(name)
        if e:
            print(f"  {name:<16} {e['status']:<7} {e['finished_at'][:19]}  {e.get('error', '')}")
    last = (st.get("history") or [{}])[-1]
    print(f"last run: {last.get('started_at', '')[:19]} {last.get('status', '')}")
    return 0


def _write_prediction_report(target_id: str, group_id: str | None = None) -> tuple[dict, str]:
    from exampredict.predict import REPORTS_DIR, load_group
    from exampredict.predict_report import report_markdown

    grp = load_group(target_id, group_id)          # verifies every payload against the group manifest
    out = REPORTS_DIR / grp["group"]["comparison_group"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text(report_markdown(grp), encoding="utf-8")
    return grp, str(path)


def _print_prediction_summary(grp: dict) -> None:
    from exampredict.predict_report import SCENARIO_DE, TOPIC_DE, report_rows

    print("PROVISIONAL (Workflow A) - relevance ranks are ordering devices, not probabilities; "
          "blueprint shares are design choices")
    for s in grp["group"]["scenarios"]:
        print(f"\n  scenario {s} ({SCENARIO_DE.get(s, s)})")
        print(f"    {'topic':<28} {'P(B3)':>6} {'share':>6}  rank A/B/C   blueprint C")
        for r in report_rows(grp, s):
            print(f"    {TOPIC_DE.get(r['unit'], r['unit']):<28} {100 * r['p']:5.0f}% {100 * r['share']:5.1f}%  "
                  f"{r['rank_A']:>2}/{r['rank_B']:>2}/{r['rank_C']:>2}     {100 * r['alloc_C']:5.1f}%")


def _cmd_predict_run(args: argparse.Namespace) -> int:
    from exampredict import predict
    from exampredict.features.config import load_target
    from exampredict.readiness import PredictionBlocked, assert_prediction_ready

    settings = get_settings()
    if args.workflow == "B":
        try:
            assert_prediction_ready(settings, check_db=not args.no_db, workflow="B")
        except PredictionBlocked as e:
            print(f"BLOCKED: {e}")
            return 2
        print("Workflow B is ready, but research-grade prediction output is not implemented in Phase 7")
        return 2
    try:
        scenarios = tuple(args.scenario or predict.default_scenarios(load_target()))
    except predict.PredictError as e:
        print(f"BLOCKED: {e}")
        return 2
    print(f"Workflow A (automated, PROVISIONAL): scenarios {', '.join(scenarios)} x variants A/B/C")
    try:
        r = predict.run(settings, scenarios=scenarios, with_ml=not args.no_ml, register_db=not args.no_db)
    except (PredictionBlocked, predict.PredictError) as e:
        print(f"BLOCKED: {e}")
        return 2
    print(f"frozen comparison group {r['comparison_group']} -> {r['group_path']}")
    print(f"  file integrity: {'OK' if not r['integrity'] else r['integrity']}")
    print(f"  database: {r['db']}; file/DB agreement: {'OK' if not r['db_problems'] else r['db_problems']}")
    if r["integrity"]:
        return 1
    grp, path = _write_prediction_report(load_target()["target_id"], r["comparison_group"])
    _print_prediction_summary(grp)
    print(f"\n  report -> {path}")
    return 0 if not r["db_problems"] else 1


def _cmd_predict_show(args: argparse.Namespace) -> int:
    from exampredict.features.config import load_target
    from exampredict.predict import PredictError

    try:
        grp, path = _write_prediction_report(load_target()["target_id"], args.group)
    except PredictError as e:
        print(str(e))
        return 1
    print(f"comparison group {grp['group']['comparison_group']} (frozen {grp['group']['created_at']})")
    _print_prediction_summary(grp)
    print(f"\n  report -> {path}")
    return 0


def _cmd_predict_verify(args: argparse.Namespace) -> int:
    from exampredict.features.config import load_target
    from exampredict.predict import verify_db
    from exampredict.prospective import list_groups, verify_versions

    tid = load_target()["target_id"]
    probs = verify_versions(tid)
    print(f"files: {'OK' if not probs else probs}")
    if not args.no_db:
        for g in list_groups(tid):
            items = [({"prediction_id": m["prediction_id"], "payload_sha256": m["payload_sha256"]}, {})
                     for m in g["members"]]
            dp = verify_db(g["comparison_group"], items)
            probs += dp
            print(f"db {g['comparison_group']}: {'OK' if not dp else dp}")
    return 1 if probs else 0


def _add_predict_parser(sub) -> None:
    pr = sub.add_parser("predict", help="Phase 7: prospective target predictions (Workflow A, PROVISIONAL)")
    psub = pr.add_subparsers(dest="prcmd", required=True)
    r = psub.add_parser("run", help="gate, compute, FREEZE (append-only), verify, then report")
    r.add_argument("--workflow", choices=["A", "B"], default="A")
    r.add_argument("--scenario", action="append", choices=["la_covered_only", "la_excluded"],
                   help="repeatable (default: both)")
    r.add_argument("--no-ml", action="store_true", help="skip the ML comparison models")
    r.add_argument("--no-db", action="store_true", help="do not register in PostgreSQL")
    r.set_defaults(fn=_cmd_predict_run)
    s = psub.add_parser("show", help="report of a frozen comparison group (default: latest)")
    s.add_argument("group", nargs="?")
    s.set_defaults(fn=_cmd_predict_show)
    v = psub.add_parser("verify", help="file and DB integrity of all frozen versions")
    v.add_argument("--no-db", action="store_true")
    v.set_defaults(fn=_cmd_predict_verify)


def _cmd_generate_exam(args: argparse.Namespace) -> int:
    from exampredict.features.config import load_target
    from exampredict.generator.blueprint import GenerationError
    from exampredict.generator.build import build
    from exampredict.predict import PredictError
    from exampredict.readiness import PredictionBlocked, assert_prediction_ready

    try:            # the exam exposes a target prediction: Workflow A gate first
        assert_prediction_ready(get_settings(), check_db=not args.no_db, workflow="A", scenario=args.scenario)
    except PredictionBlocked as e:
        print(f"BLOCKED: {e}")
        return 2
    from exampredict.generator.latex import RenderError

    if args.generator in ("v3", "v3.1"):
        if args.engine == "fallback" or args.mode != "prediction_faithful" or args.answer_space:
            print("FAILED: generator v3 renders only with Tectonic and has no --mode / --answer-space (the answer "
                  "areas are part of the page roles)")
            return 1
        return _generate_exam_v3(args, load_target()["target_id"])
    if args.generator == "v2":
        if args.engine == "fallback":
            print("FAILED: generator v2 renders only with Tectonic (use --generator v1 for the fallback renderer)")
            return 1
        return _generate_exam_v2(args, load_target()["target_id"])
    if args.mode != "prediction_faithful" or args.answer_space:
        print("FAILED: --mode / --answer-space need --generator v2")
        return 1
    try:
        r = build(load_target()["target_id"], args.scenario, args.variant, args.seed, group_id=args.group,
                  label=args.label, engine=args.engine, with_previews=not args.no_previews)
    except (GenerationError, PredictError, RenderError) as e:
        print(f"FAILED (nothing published): {e}")
        return 1
    m = r["manifest"]
    print("UNOFFICIAL practice exam (Workflow A, PROVISIONAL prediction; scope not confirmed)")
    print(f"  exam {r['exam_id']} from {m['prediction']['prediction_id']} (seed {args.seed})")
    for t in m["tasks"]:
        print(f"    Aufgabe {t['number']}: {t['title']:<30} {t['points']:>3} P.  ({len(t['subtasks'])} Teilaufgaben)")
    v = m["validation"]
    print(f"  validation: {v['subtasks']} sub-tasks, all passed: {v['all_passed']}, levels {v['levels']}, "
          f"LLM used: {v['llm_used']}")
    print(f"  gaps: {', '.join(g['topic'] for g in m['blueprint']['coverage_gaps']) or 'none'}")
    print(f"  renderer: {m['renderer'].get('engine')} {m['renderer'].get('version', '')}; pages {m['checks']['pages']}")
    print(f"  -> {r['path']}")
    return 0


def _generate_exam_v3(args: argparse.Namespace, target_id: str) -> int:
    """Generator v3 (Phase 7.5); the Workflow A gate has already passed in ``_cmd_generate_exam``."""
    from exampredict.generator.latex import RenderError
    from exampredict.generator.v3.build import build
    from exampredict.generator.v3.model import GenerationError
    from exampredict.generator.v3.planner import CONFIG_V31
    from exampredict.predict import PredictError

    try:
        r = build(target_id, args.scenario, args.variant, args.seed, group_id=args.group, label=args.label,
                  with_previews=not args.no_previews, config_path=CONFIG_V31 if args.generator == "v3.1" else None)
    except (GenerationError, PredictError, RenderError) as e:
        print(f"FAILED (nothing published): {e}")
        return 1
    m = r["manifest"]
    g = m["generator"]
    scope = ("scope confirmed by the owner (owner-reported, not documentary)" if m["prediction"].get("scope_confirmed")
             else "scope not confirmed")
    print(f"UNOFFICIAL practice exam (generator v{g.get('release', '3')}, Demo; Workflow A, PROVISIONAL "
          f"prediction; {scope})")
    print(f"  exam {r['exam_id']} from {m['prediction']['prediction_id']} (seed {args.seed}"
          f"{', predeclared' if g['final_seed_predeclared'] else ''}; style {g['style']['id']}@{g['style']['version']})")
    for t in m["tasks"]:
        print(f"    Aufgabe {t['number']}: {t['title']:<26} ({t['breakdown']}={t['points']})  {t['role']}, "
              f"{t['grammar']}")
    v = m["validation"]
    print(f"  validation: {v['items']} graded items, all passed: {v['all_passed']}, levels {v['levels']}, "
          f"LLM used: {v['llm_used']}")
    print(f"  gates: " + ", ".join(f"{k} {'ok' if not x['problems'] else 'FAILED'}" for k, x in m["gates"].items()))
    if m.get("instructor_information"):
        print(f"  owner-reported formats: {m['gates']['instructor_formats']['detail']}")
    print(f"  topic deviation sum {m['plan']['plan']['abs_dev']} (TVD {m['plan']['plan']['tvd']}); layout "
          f"resolutions: {m['layout']['resolutions_used'] or 'none'}; pages {m['checks']['pages']}")
    print(f"  -> {r['path']}")
    return 0


def _generate_exam_v2(args: argparse.Namespace, target_id: str) -> int:
    """Generator v2 (Phase 7.2/7.3); the Workflow A gate has already passed in ``_cmd_generate_exam``."""
    from exampredict.generator.blueprint import GenerationError
    from exampredict.generator.latex import RenderError
    from exampredict.generator.v2.build import build
    from exampredict.predict import PredictError

    try:
        r = build(target_id, args.scenario, args.variant, args.seed, group_id=args.group, label=args.label,
                  mode=args.mode, answer_space=args.answer_space, with_previews=not args.no_previews)
    except (GenerationError, PredictError, RenderError) as e:
        print(f"FAILED (nothing published): {e}")
        return 1
    m = r["manifest"]
    print("UNOFFICIAL practice exam (generator v2; Workflow A, PROVISIONAL prediction; scope not confirmed)")
    print(f"  exam {r['exam_id']} from {m['prediction']['prediction_id']} (seed {args.seed}, mode {args.mode}, "
          f"style {m['generator']['style']['id']}@{m['generator']['style']['version']})")
    for t in m["tasks"]:
        parts = t["compound"]["parts"]
        print(f"    Aufgabe {t['number']}: {t['title'][:44]:<44} {t['points']:>3} P.  "
              f"({'+'.join(str(p['points']) for p in parts)}; {t['compound']['template']}, {t['role']})")
    v = m["validation"]
    print(f"  validation: {v['parts']} parts in {v['compounds']} connected tasks, all passed: {v['all_passed']}, "
          f"levels {v['levels']}, dependencies {v['dependencies']}, LLM used: {v['llm_used']}")
    pc = m["blueprint"]["proof_constraint"]
    print(f"  proof constraint: {'added ' + pc['added']['template'] if pc['added'] else 'met by the selection'}; "
          f"lecture-note integrity: {m['blueprint']['lecture_notes']['integrity']}")
    print(f"  renderer: {m['renderer'].get('engine')} {m['renderer'].get('version', '')}; pages {m['checks']['pages']}")
    print(f"  -> {r['path']}")
    return 0


def _cmd_generate_list(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.generator.build import list_exams, verify_exam

    exams = list_exams()
    if not exams:
        print("no practice exams")
    bad = 0
    for e in exams:
        probs = verify_exam(Path(e["path"]))
        bad += bool(probs)
        print(f"  {e['exam_id']:<48} v{e.get('generator', 1)} {e['prediction_id']}  {e['renderer']}  "
              f"{'OK' if not probs else probs}")
    return 1 if bad else 0


def _cmd_generate_warm_cache(args: argparse.Namespace) -> int:
    import tempfile
    from pathlib import Path

    from exampredict.generator import latex

    exe = latex.find_tectonic()
    if exe is None:
        print("tectonic not found (install it or set EXAMPREDICT_TECTONIC); the PyMuPDF fallback still works")
        return 1
    print("ONLINE step: fetching TeX resources for a SYNTHETIC warm-up document (no project content is sent)")
    from exampredict.generator.v2 import latex2

    with tempfile.TemporaryDirectory(prefix="ep-warm-") as d:
        for name, doc in (("v1", latex.warm_document()), ("v2", latex2.warm_document())):
            r = latex.render_tectonic(doc, Path(d) / f"warm_{name}.pdf", exe, 600, None, only_cached=False)
            r2 = latex.render_tectonic(doc, Path(d) / f"warm_{name}_offline.pdf", exe)
            print(f"  {name} {latex.tectonic_info(exe)['version']}: online {r['seconds']} s; offline re-render "
                  f"{r2['seconds']} s (only_cached={r2['only_cached']})")
    return 0


def _add_generate_parser(sub) -> None:
    g = sub.add_parser("generate", help="Phase 7.1: unofficial practice exams from a frozen prediction")
    gsub = g.add_subparsers(dest="gcmd", required=True)
    e = gsub.add_parser("exam", help="blueprint -> validated tasks -> MockExam/Solutions/PredictionReport PDFs")
    e.add_argument("--scenario", choices=["la_covered_only", "la_excluded"], required=True)
    e.add_argument("--variant", choices=["A", "B", "C"], default="C")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--group", help="frozen comparison group (default: latest)")
    e.add_argument("--label", help="lower-case prefix for the exam id, e.g. pe1")
    e.add_argument("--engine", choices=["auto", "tectonic", "fallback"], default="auto")
    e.add_argument("--generator", choices=["v1", "v2", "v3", "v3.1"], default="v3",
                   help="v3 (default since Phase 7.5): Demo four-page exam, topic-budget reconciliation, "
                        "method-level evidence; v3.1 (Phase 7.6): v3 + owner-reported instructor formats "
                        "(config/generator/generator_v3_1.yaml); v2/v1 kept for reproducibility of earlier exams")
    e.add_argument("--mode", choices=["prediction_faithful", "balanced", "supplemental"],
                   default="prediction_faithful", help="v2: supplements for topics without allocation (marked)")
    e.add_argument("--answer-space", action="store_true", help="v2: leave answer space (historical: none)")
    e.add_argument("--no-previews", action="store_true")
    e.add_argument("--no-db", action="store_true", help="skip registry checks in the readiness gate")
    e.set_defaults(fn=_cmd_generate_exam)
    gsub.add_parser("list", help="practice exams and their file integrity").set_defaults(fn=_cmd_generate_list)
    gsub.add_parser("warm-cache", help="one ONLINE compile of a synthetic document (Tectonic cache)") \
        .set_defaults(fn=_cmd_generate_warm_cache)


def _add_backtest_parser(sub) -> None:
    _add_predict_parser(sub)
    _add_generate_parser(sub)
    rd = sub.add_parser("readiness", help="check the preconditions for a target prediction (computes none)")
    rd.add_argument("--no-db", action="store_true", help="skip registry checks")
    rd.add_argument("--workflow", choices=["A", "B", "both"], default="both",
                    help="A = automated product mode (provisional), B = research grade (default: both)")
    rd.add_argument("--scenario", help="Workflow A: explicit LA scope scenario while the scope is unconfirmed")
    rd.add_argument("--cutoff", help="Workflow A: timezone-aware information cutoff (default: now)")
    rd.set_defaults(fn=_cmd_readiness)
    pp = sub.add_parser("prospective", help="Phase 6.2: rolling prediction versions (timing only; creates none)")
    psub = pp.add_subparsers(dest="pcmd", required=True)
    psub.add_parser("plan", help="exam boundary and remaining time").set_defaults(fn=_cmd_prospective_plan)
    psub.add_parser("versions", help="list frozen versions and verify their integrity") \
        .set_defaults(fn=_cmd_prospective_versions)
    pc = psub.add_parser("check", help="would a version created now with this cutoff be valid?")
    pc.add_argument("--cutoff", help="timezone-aware ISO timestamp (default: now)")
    pc.set_defaults(fn=_cmd_prospective_check)
    so = sub.add_parser("sources", help="Phase 6.2: compare annotation sources on identical folds (exploratory)")
    ssub = so.add_subparsers(dest="scmd", required=True)
    sc = ssub.add_parser("compare", help="curated vs engine labels: curated->curated, engine->engine, engine->curated")
    sc.add_argument("--curated", help="curated dataset id (default exploratory_exam_topic)")
    sc.add_argument("--engine", help="engine dataset id (default exploratory_engine_exam_topic)")
    sc.add_argument("--no-ml", action="store_true")
    sc.set_defaults(fn=_cmd_sources_compare)
    wf = sub.add_parser("workflow", help="Phase 6.2: automated end-to-end pipeline (no target prediction)")
    wsub = wf.add_subparsers(dest="wcmd", required=True)
    wr = wsub.add_parser("run", help="run all steps (idempotent; resumes after interruption)")
    wr.add_argument("--scenario", default=None, help="dataset scenario (default: the confirmed scenario if the "
                                                     "scope is confirmed, else la_conditional)")
    wr.add_argument("--assume-scenario", help="explicit LA working assumption for the Workflow A readiness check")
    wr.add_argument("--force-ingest", action="store_true", help="re-ingest even if the inputs look unchanged")
    wr.add_argument("--no-ml", action="store_true")
    wr.add_argument("--no-db", action="store_true", help="do not register in PostgreSQL")
    wr.add_argument("--step", action="append", help="run only these steps (repeatable)")
    wr.set_defaults(fn=_cmd_workflow_run)
    wsub.add_parser("status", help="last state of every step").set_defaults(fn=_cmd_workflow_status)
    bt = sub.add_parser("backtest", help="Phase 6 final matched backtest under the pre-registered protocol")
    bsub = bt.add_subparsers(dest="btcmd", required=True)
    pr = bsub.add_parser("protocol", help="show the pre-registered protocol and its sha256")
    pr.add_argument("--protocol", help="protocol file (default: the current version, final_backtest_v2.yaml)")
    pr.set_defaults(fn=_cmd_backtest_protocol)
    ev = bsub.add_parser("run", help="run the protocol (default: validated; rejects unverified data)")
    ev.add_argument("--mode", choices=["validated", "exploratory"], default="validated")
    ev.add_argument("--protocol", help="protocol file (default: final_backtest_v2.yaml; v1 stays runnable)")
    ev.add_argument("--no-db", action="store_true")
    ev.set_defaults(fn=_cmd_backtest_run)
    bsub.add_parser("runs", help="list final-backtest runs").set_defaults(fn=_cmd_baselines_runs,
                                                                          kind="final_backtest")
    ex = bsub.add_parser("export", help="write a run report to reports/final_backtest (Markdown + HTML)")
    ex.add_argument("run_id", nargs="?")
    ex.add_argument("--out")
    ex.set_defaults(fn=_cmd_baselines_export, kind="final_backtest")
    rp = bsub.add_parser("reproduce", help="recompute a run with its stored protocol; compare hashes")
    rp.add_argument("run_id", nargs="?")
    rp.set_defaults(fn=_cmd_backtest_reproduce)


# --------------------------------------------------------------------------- annotate (Phase 6.1)
def _cmd_annotate_conventions(_: argparse.Namespace) -> int:
    from exampredict.annotation import load_taxonomy
    from exampredict.autoannotate.conventions import load_conventions

    conv = load_conventions(tax=load_taxonomy())
    print(f"{conv.label} (taxonomy {conv.taxonomy}) sha256 {conv.sha256}")
    for c in conv.conventions.values():
        exc = ", ".join(f"{k}/{r}->{o}" for (k, r), o in c.exceptions.items())
        print(f"  {c.name}: adopted={c.adopted} options={list(c.options)} items={len(c.items)}"
              + (f" exceptions: {exc}" if exc else ""))
    print(f"  taxonomy gaps: {', '.join(g['item'] for g in conv.taxonomy_gaps)}")
    print("Conventions are engineering labelling policies, not human verification.")
    return 0


def _cmd_annotate_revise(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.autoannotate.conventions import ConventionError, load_conventions
    from exampredict.autoannotate.revise import RevisionError, apply_revision, plan_revision
    from exampredict.review_workflow import load_corpus

    settings = get_settings()
    try:
        corpus = load_corpus(settings)
        conv = load_conventions(tax=corpus.tax)
        plan = plan_revision(settings, corpus, conv, Path(args.pass_file))
        r = apply_revision(settings, corpus, plan, write=args.write)
    except (RevisionError, ConventionError, FileNotFoundError) as e:
        print(f"NOT APPLIED: {e}")
        return 2
    if not plan.items:
        print("nothing to do: this pass is already recorded in every annotation file")
        return 0
    for c in plan.changed:
        e = c.entry
        print(f"  {c.exam_key}/{c.ref}: {e.get('prev')} -> {e.get('new')} [{e.get('convention') or e.get('method')}] "
              f"effect: {e.get('coarse_effect')}")
    print(f"items reviewed: {sum(len(v) for v in plan.items.values())}; changed: {len(plan.changed)}")
    print("written (originals archived by sha256)." if r["written"] else "DRY RUN - nothing written. Use --write.")
    return 0


def _cmd_annotate_auto(_: argparse.Namespace) -> int:
    from exampredict.autoannotate.engine import write_auto
    from exampredict.autoannotate.quality import assess

    settings = get_settings()
    auto, meta, q, corpus, _ = assess(settings)
    paths = write_auto(settings, corpus.tax, auto, meta)
    print(f"{meta['rules']} ({meta['n_items']} sub-parts) -> {len(paths)} files in "
          f"{settings.annotations_dir / 'auto' / corpus.tax.taxonomy_id}")
    print(f"support: {dict(Counter(a.support for a in auto))}; curated files untouched; state auto_classified")
    return 0


def _cmd_annotate_quality(_: argparse.Namespace) -> int:
    from exampredict.autoannotate.quality import assess, render_markdown

    settings = get_settings()
    _, meta, q, _, _ = assess(settings)
    out = settings.annotations_dir / "review"
    (out / "quality_report.md").write_text(render_markdown(q, meta), encoding="utf-8")
    (out / "quality_report.json").write_text(json.dumps({"meta": meta, **q}, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    a = q["agreement"]
    print(f"coarse agreement (in-sample, NOT accuracy): {a['coarse_primary']['count']}/{a['coarse_primary']['of']}; "
          f"states: {q['states']}")
    print(f"-> {out / 'quality_report.md'}")
    return 0


def _cmd_annotate_owner_report(_: argparse.Namespace) -> int:
    from exampredict.autoannotate.owner_report import decisions_state, render
    from exampredict.autoannotate.quality import assess

    settings = get_settings()
    _, _, q, corpus, conv = assess(settings)
    review_dir = settings.annotations_dir / "review"
    path = review_dir / "owner_report_de.md"
    path.write_text(render(q, corpus, conv, decisions=decisions_state(review_dir)), encoding="utf-8")
    print(f"-> {path}")
    return 0


def _cmd_annotate_engine_run(args: argparse.Namespace) -> int:
    from exampredict.annotation import load_taxonomy
    from exampredict.annotation_sources import completeness_report, create_engine_run, curated_disagreements

    settings = get_settings()
    run = create_engine_run(settings, args.pool)
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    tax = load_taxonomy()
    rep = completeness_report(seg, run, tax)
    print(f"engine run {run['run_id']} ({'NEW' if run['created'] else 'identical run exists'}) -> {run['path']}")
    print(f"  pool={run['pool_policy']} rules={run['rules']} items={run['n_items']} support={run['support']}")
    print(f"  totals: {rep['totals']}")
    for k, v in rep["per_exam"].items():
        if v["n_unclassified"] or v["n_conflict"]:
            print(f"  {k}: unclassified={v['unclassified_refs']} (unknown share {v['unknown_point_share']}), "
                  f"conflict={v['conflict_refs']}")
    dis = curated_disagreements(settings, run, tax)
    print(f"  engine vs curated (midterms, coarse primary): {len(dis)} differences (neither side is verified)")
    print("  state: auto_classified; never a verification; curated files untouched")
    return 0


def _cmd_annotate_engine_runs(_: argparse.Namespace) -> int:
    from exampredict.annotation_sources import list_engine_runs

    for r in list_engine_runs(get_settings()):
        print(f"{r['run_id']}  {r['created_at'][:19]}  pool={r['pool_policy']}  items={r['n_items']}  "
              f"support={r['support']}")
    return 0


def _kv(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected KEY=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _cmd_materials_register(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.materials import MaterialError, register_document

    try:
        e = register_document(get_settings(), Path(args.path), args.kind, args.provenance, args.semester,
                              _kv(args.lecture_date), args.date_provenance, args.note)
    except MaterialError as exc:
        print(f"REJECTED: {exc}")
        return 2
    print(f"{e['material_id']} {e['kind']} sha256={e['sha256'][:16]} "
          f"{'NEW' if e['created'] else 'already registered (first observation kept)'}")
    print(f"  registered_at={e['registered_at']} stored={e['stored_path']}")
    return 0


def _cmd_materials_list(_: argparse.Namespace) -> int:
    from exampredict.materials import list_materials

    for m in list_materials(get_settings()):
        if m["entry"] == "document":
            print(f"{m['material_id']}  {m['kind']:<22} {m['registered_at'][:19]}  {m['filename']}  "
                  f"lecture_dates={m['lecture_dates']}")
        elif m["entry"] == "instructor_information":
            c = m["content"]
            print(f"{m['material_id']}  instructor_information {m['registered_at'][:19]}  {c['source']} "
                  f"target={m['target_id']} relayed_on={c['relayed_on']} stated_on={c['stated_on']} "
                  f"formats={[f['kind'] for f in c['formats']]} documentary={m['documentary_evidence']} "
                  f"supersedes={c.get('supersedes')}")
        else:
            print(f"{m['material_id']}  scope_statement        {m['registered_at'][:19]}  {m['source']} "
                  f"stated_on={m['stated_on']} topics={m['topics']} documentary={m['documentary_evidence']}")
    return 0


def _cmd_materials_statement(args: argparse.Namespace) -> int:
    from exampredict.materials import MaterialError, record_scope_statement

    try:
        e = record_scope_statement(get_settings(), args.source, args.stated_on, args.summary, _kv(args.topic),
                                   evidence_material_id=args.evidence_material)
    except MaterialError as exc:
        print(f"REJECTED: {exc}")
        return 2
    print(f"{e['material_id']} recorded ({e['source']}; documentary evidence: {e['documentary_evidence']} - "
          f"owner-relayed statements never are).")
    print("  The target scope is NOT changed automatically: edit config/targets/... (scope.confirmed) yourself.")
    return 0


def _cmd_materials_instructor_info(args: argparse.Namespace) -> int:
    from pathlib import Path

    import yaml

    from exampredict import instructor_info as ii
    from exampredict.materials import MaterialError

    try:
        spec = yaml.safe_load(Path(args.file).read_text(encoding="utf-8"))
        if args.check:
            probs = ii.validate_spec(spec)
            print("valid" if not probs else "INVALID: " + "; ".join(probs))
            return 0 if not probs else 2
        e = ii.record(get_settings(), spec)
    except (MaterialError, OSError, yaml.YAMLError) as exc:
        print(f"REJECTED: {exc}")
        return 2
    print(f"{e['material_id']} recorded (instructor information for {e['target_id']}; "
          f"documentary evidence: {e['documentary_evidence']}; never a verified transcript; "
          f"never used for historical rows/backtests).")
    print("  The target scope is NOT changed automatically: edit config/targets/... (scope.confirmed) yourself.")
    return 0


def _cmd_notes_scan(args: argparse.Namespace) -> int:
    from pathlib import Path

    from exampredict.lecture_notes import scan_pdf
    from exampredict.materials import check_source_file, list_materials

    if args.material:
        m = next((x for x in list_materials(get_settings()) if x["material_id"] == args.material), None)
        if m is None:
            print(f"unknown material {args.material}")
            return 2
        path = Path(m["stored_path"])
    else:
        path = check_source_file(Path(args.path))
    r = scan_pdf(path)
    print(f"pages={r['page_count']} text_layer_chars={r['text_layer_chars']} blank={r['blank_pages']}")
    print(f"proposed blocks ({len(r['proposed_blocks'])}): {r['proposed_blocks']}")
    print(f"capability: {r['capability']}")
    return 0


def _cmd_notes_evidence(args: argparse.Namespace) -> int:
    import datetime as dt

    from exampredict.annotation import load_taxonomy
    from exampredict.lecture_notes import NotesError, compute_evidence

    cutoff = dt.datetime.fromisoformat(args.cutoff) if args.cutoff else None
    try:
        r = compute_evidence(get_settings(), load_taxonomy(), cutoff, write=not args.no_write)
    except NotesError as exc:
        print(f"REJECTED: {exc}")
        return 2
    s = r["summary"]
    print(f"lecture-note evidence (AI-assisted extraction v{r['extraction_version']}, NOT human-verified; "
          f"current semester only) cutoff={r['cutoff']} available={r['available_at_cutoff']}")
    print(f"  pages={s['pages']} blank={s['blank_pages']} blocks={s['blocks']} items={s['evidence_items']} "
          f"kinds={s['by_kind']}")
    print(f"  duplicate relations={s['duplicate_relations']} {s['duplicate_relations_by_type']}; "
          f"independent groups={s['independent_groups']}; exam hints={s['exam_hints']}")
    print("  topic  obs blocks worked proofs counter structures indep copies latest_unit slides regEx suppEx")
    for c, v in r["topics"].items():
        print(f"  {c:<9} {v['note_observed']:>3} {v['note_blocks_n']:>6} {v['note_worked_examples_n']:>6} "
              f"{v['note_proofs_n']:>6} {v['note_counterexamples_n']:>7} {v['note_task_structures_n']:>10} "
              f"{v['note_independent_items_n']:>5} {v['note_copies_n']:>6} {str(v['note_latest_unit']):>11} "
              f"{str(v['note_agrees_slides']):>6} {str(v['note_agrees_regular_exercises']):>5} "
              f"{str(v['note_agrees_supplementary_exercises']):>6}")
    print(f"  -> {r.get('path', '(not written)')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="exampredict")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest", help="inventory, safe extraction, page text, segmentation, annotation checks")
    i.add_argument("--force", action="store_true", help="re-extract page text even if cached")
    i.set_defaults(fn=_cmd_ingest)
    sub.add_parser("db-health", help="check PostgreSQL connectivity").set_defaults(fn=_cmd_db_health)
    sub.add_parser("db-load", help="(re)load derived data into PostgreSQL").set_defaults(fn=_cmd_db_load)
    di = sub.add_parser("db-import", help="copy the records of a backend course into PostgreSQL (append-only)")
    di.add_argument("course")
    di.add_argument("--dry-run", action="store_true", help="import into an in-memory database and print the row counts")
    di.add_argument("--workspace", default="local")
    di.set_defaults(fn=_cmd_db_import)
    v = sub.add_parser("validate", help="validate corpus against expected metadata")
    v.add_argument("--no-hash", action="store_true", help="skip re-hashing source files")
    v.set_defaults(fn=_cmd_validate)
    sub.add_parser("review-sheets", help="write Markdown review sheets for proposed midterm annotations") \
        .set_defaults(fn=_cmd_review_sheets)
    sub.add_parser("review-table", help="prioritised annotation review table (CSV + Markdown)")         .set_defaults(fn=_cmd_review_table)

    f = sub.add_parser("features", help="feature datasets (no model training)")
    fsub = f.add_subparsers(dest="fcmd", required=True)
    for name, mode, hlp in (("build", None, "build datasets (default: validated, human-verified only)"),
                            ("explore", "exploratory", "build PROVISIONAL datasets from proposed annotations")):
        b = fsub.add_parser(name, help=hlp)
        if mode is None:
            b.add_argument("--mode", choices=["validated", "exploratory"], default="validated")
        else:
            b.set_defaults(mode=mode)
        b.add_argument("--scenario", default=None,
                       help="LA scope scenario: la_conditional | la_included | la_excluded | la_covered_only "
                            "(default: the confirmed scenario if the scope is confirmed, else la_conditional)")
        b.add_argument("--annotation-source", choices=["curated", "verified", "engine"],
                       help="label source (default: verified in validated mode, curated in exploratory mode); "
                            "never mixed, no fallback")
        b.add_argument("--engine-run", help="engine run id (default: latest run with --engine-pool)")
        b.add_argument("--engine-pool", choices=["prior", "none", "loeo"], default="prior",
                       help="reference-pool policy of the engine run to use (default: prior = chronological)")
        b.add_argument("--cutoff", help="information cutoff for the target row (YYYY-MM-DD)")
        b.add_argument("--no-db", action="store_true", help="do not register snapshots in PostgreSQL")
        b.set_defaults(fn=_cmd_features_build)
    for name, fn, hlp in (("validate", _cmd_features_validate, "integrity checks on a stored snapshot"),
                          ("inspect", _cmd_features_inspect, "summary of a stored snapshot"),
                          ("reproduce", _cmd_features_reproduce, "rebuild and compare content hash")):
        c = fsub.add_parser(name, help=hlp)
        c.add_argument("dataset_id")
        c.add_argument("--version")
        c.set_defaults(fn=fn)
    fsub.add_parser("list", help="list stored snapshots").set_defaults(fn=_cmd_features_list)

    sub.add_parser("review-priority", help="compact priority report (AI-uncertain/revised, high-point items)") \
        .set_defaults(fn=_cmd_review_priority)

    rv = sub.add_parser("review", help="Phase 6 human validation: workbook, decisions, apply, status")
    rsub = rv.add_subparsers(dest="rcmd", required=True)
    rsub.add_parser("workbook", help="write workbook.html/.md and the decisions template (never decides)") \
        .set_defaults(fn=_cmd_review_workbook)
    ap = rsub.add_parser("apply", help="validate the owner's decisions.yaml; dry run unless --write")
    ap.add_argument("--decisions", help="path to the decisions file (default: data/annotations/review/decisions.yaml)")
    ap.add_argument("--write", action="store_true", help="back up and write human_review blocks")
    ap.set_defaults(fn=_cmd_review_apply)
    rsub.add_parser("status", help="verification status per midterm (exit 1 while not all are verified)") \
        .set_defaults(fn=_cmd_review_status)

    an = sub.add_parser("annotate", help="Phase 6.1 automated annotation (local engine; never verifies)")
    asub = an.add_subparsers(dest="acmd", required=True)
    asub.add_parser("conventions", help="show the versioned annotation conventions") \
        .set_defaults(fn=_cmd_annotate_conventions)
    rvp = asub.add_parser("revise", help="apply an AI review pass under the conventions (dry run unless --write)")
    rvp.add_argument("--pass", dest="pass_file", required=True, help="AI review pass file (kind: ai_review_pass)")
    rvp.add_argument("--write", action="store_true", help="archive originals and append a revision block")
    rvp.set_defaults(fn=_cmd_annotate_revise)
    asub.add_parser("auto", help="run the local engine; write proposals to data/annotations/auto/ (never curated files)") \
        .set_defaults(fn=_cmd_annotate_auto)
    asub.add_parser("quality", help="agreement / consistency / coverage / sensitivity report (not accuracy)") \
        .set_defaults(fn=_cmd_annotate_quality)
    asub.add_parser("owner-report", help="German owner report: only genuinely open points") \
        .set_defaults(fn=_cmd_annotate_owner_report)
    er_ = asub.add_parser("engine-run", help="Phase 6.2: store engine labels as an immutable run (default pool: prior)")
    er_.add_argument("--pool", choices=["prior", "none", "loeo"], default="prior",
                     help="similarity reference pool: prior = only earlier exams (leakage-free), none = rules only, "
                          "loeo = all other exams (retrospective, Phase 6.1 behaviour)")
    er_.set_defaults(fn=_cmd_annotate_engine_run)
    asub.add_parser("engine-runs", help="list stored engine runs").set_defaults(fn=_cmd_annotate_engine_runs)

    ma = sub.add_parser("materials", help="Phase 6.2: current-semester material registry (append-only provenance)")
    msub = ma.add_subparsers(dest="mcmd", required=True)
    mr = msub.add_parser("register", help="register a document (copied content-addressed; original only read)")
    mr.add_argument("path")
    mr.add_argument("--kind", required=True, choices=["lecture_notes", "slides", "exercise_sheet",
                                                      "exercise_supplementary", "exercise_solution", "script",
                                                      "other_document"])
    mr.add_argument("--provenance", required=True, help="who produced it and how it was obtained")
    mr.add_argument("--semester", default="WS2026/27")
    mr.add_argument("--lecture-date", action="append", help="BLOCK=YYYY-MM-DD (repeatable)")
    mr.add_argument("--date-provenance", choices=["owner_confirmed", "document"])
    mr.add_argument("--note")
    mr.set_defaults(fn=_cmd_materials_register)
    msub.add_parser("list", help="list registered materials and scope statements").set_defaults(fn=_cmd_materials_list)
    ms = msub.add_parser("statement", help="record a scope statement (never changes the target config)")
    ms.add_argument("--source", required=True, choices=["owner_reported_lecturer_statement", "official_document",
                                                        "official_announcement"])
    ms.add_argument("--stated-on", required=True, help="YYYY-MM-DD")
    ms.add_argument("--summary", required=True)
    ms.add_argument("--topic", action="append", help="TOPIC=included|excluded|unknown (repeatable)")
    ms.add_argument("--evidence-material", help="material id of the document carrying the statement")
    ms.set_defaults(fn=_cmd_materials_statement)
    mi = msub.add_parser("instructor-info", help="record owner-reported instructor information (scope, formats; "
                                                 "append-only, never changes the target config)")
    mi.add_argument("--file", required=True, help="YAML spec (schema: exampredict.instructor_info)")
    mi.add_argument("--check", action="store_true", help="validate only, record nothing")
    mi.set_defaults(fn=_cmd_materials_instructor_info)

    no = sub.add_parser("notes", help="Phase 6.2: personal lecture notes (structure scan, evidence)")
    nsub = no.add_subparsers(dest="ncmd", required=True)
    ns = nsub.add_parser("scan", help="autonomous structure scan (blank pages, blocks; no handwriting recognition)")
    ns.add_argument("path", nargs="?")
    ns.add_argument("--material")
    ns.set_defaults(fn=_cmd_notes_scan)
    ne = nsub.add_parser("evidence", help="validate the extraction and compute per-topic evidence (current semester)")
    ne.add_argument("--cutoff", help="timezone-aware ISO timestamp (default: now)")
    ne.add_argument("--no-write", action="store_true")
    ne.set_defaults(fn=_cmd_notes_evidence)

    bl = sub.add_parser("baselines", help="statistical baselines and historical evaluation (no ML)")
    bsub = bl.add_subparsers(dest="bcmd", required=True)
    bsub.add_parser("list", help="list baselines").set_defaults(fn=_cmd_baselines_list)
    sh = bsub.add_parser("show", help="parameters of a baseline")
    sh.add_argument("baseline_id")
    sh.set_defaults(fn=_cmd_baselines_show)
    ev = bsub.add_parser("evaluate", help="historical evaluation (default: validated; rejects unverified data)")
    ev.add_argument("--mode", choices=["validated", "exploratory"], default="validated")
    ev.add_argument("--units", choices=["topic", "tasktype"], default="topic")
    ev.add_argument("--dataset-id")
    ev.add_argument("--version")
    ev.add_argument("--no-db", action="store_true")
    ev.add_argument("--no-sensitivity", action="store_true")
    ev.set_defaults(fn=_cmd_baselines_evaluate)
    bsub.add_parser("runs", help="list baseline evaluation runs").set_defaults(fn=_cmd_baselines_runs,
                                                                               kind="baselines")
    for name, fn, hlp in (("compare", _cmd_baselines_compare, "compare baselines of a run"),
                          ("export", _cmd_baselines_export, "write a run report to reports/ (Markdown + HTML)"),
                          ("reproduce", _cmd_baselines_reproduce, "recompute a run and compare its result hash")):
        c = bsub.add_parser(name, help=hlp)
        c.add_argument("run_id", nargs="?", help="run id or prefix (default: latest)")
        if name == "compare":
            c.add_argument("--scheme", default="rolling_origin")
        if name == "export":
            c.add_argument("--out")
        c.set_defaults(fn=fn, kind="baselines")

    _add_ml_parser(sub)
    _add_backtest_parser(sub)
    from exampredict.finalexam.cli import add_parser as _add_final_parser

    _add_final_parser(sub)
    from exampredict.backend.cli import add_parser as _add_backend_parser
    _add_backend_parser(sub)
    from exampredict.coursemodel.cli import add_parser as _add_course_exam_parser
    _add_course_exam_parser(sub)

    ex = sub.add_parser("expert", help="record an independent expert assessment (before any target prediction)")
    esub = ex.add_subparsers(dest="ecmd", required=True)
    esub.add_parser("template", help="write an assessment template to predictions/expert/") \
        .set_defaults(fn=_cmd_expert_template)
    er = esub.add_parser("record", help="validate, freeze and register a filled-in assessment")
    er.add_argument("file")
    er.add_argument("--no-db", action="store_true")
    er.set_defaults(fn=_cmd_expert_record)
    st = esub.add_parser("status", help="check whether a verified assessment is recorded for the target")
    st.add_argument("--no-db", action="store_true", help="skip the registry check (file integrity only)")
    st.set_defaults(fn=_cmd_expert_status)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
