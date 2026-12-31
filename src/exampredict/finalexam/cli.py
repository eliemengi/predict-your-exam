"""Command group ``exampredict final`` (final-examination pipeline)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from exampredict.config import CONFIG_DIR, PROJECT_ROOT
from exampredict.finalexam import corpus as C

REPORTS = PROJECT_ROOT / "reports" / "final_exam_analysis"
LISTS = ("units", "topics", "include_topics", "exclude_topics", "exclude_units", "preview_topics")


def _corpus(corpus_id: str | None) -> dict[str, Any]:
    """The given corpus, or the one the current label proposals were made for."""
    if corpus_id is None:
        from exampredict.finalexam.labels import load_proposals

        ids = sorted(p.parent.name for p in (C.ROOT / "corpus").glob("*/corpus.json"))
        if not ids:
            raise SystemExit("no corpus; run `exampredict final intake`")
        corpus_id = load_proposals().get("corpus_id") or (ids[0] if len(ids) == 1 else None)
        if corpus_id is None:
            raise SystemExit(f"{len(ids)} corpora found; choose one with --corpus: {ids}")
    return C.load_corpus(corpus_id)


def _sources(path: str | None) -> Path:
    if path:
        return Path(path)
    files = sorted(C.ROOT.glob("sources_v*.yaml"), key=lambda p: int(p.stem.rsplit("_v", 1)[1]))
    if not files:
        raise SystemExit("no sources file in data/final_exam/")
    return files[-1]


def cmd_intake(a: argparse.Namespace) -> int:
    from exampredict.generator.final.originality import Index

    texts: dict[str, str] = {}
    c = C.build_corpus(C.load_sources(_sources(a.sources)), C.generated_hashes(), texts, C.load_transcriptions())
    path, new = C.write_corpus(c)
    index = C.ROOT / "numbers" / f"{c['corpus_id']}.json"
    if not index.exists():
        Index.from_texts(texts).save(index)
    print(f"{c['corpus_id']} ({'new' if new else 'unchanged'}): {path}")
    print(json.dumps(c["summary"], ensure_ascii=False, indent=1))
    for d in c["documents"]:
        if d["status"] in ("excluded", "unreadable"):
            print(f"  {d['status']:<10} {d['name']}: {d['reason']}")
    return 0


def cmd_labels(a: argparse.Namespace) -> int:
    from exampredict.annotation import load_taxonomy
    from exampredict.finalexam import labels as L

    tax = load_taxonomy(L.TAXONOMY_PATH)
    units = L.load_units(tax=tax)
    rep = L.signal_report(_corpus(a.corpus), L.load_proposals(), units, tax)
    print("Agreement with unverified AI-assisted proposals (not an accuracy):")
    for sig in ("rules", "classifier"):
        for g, v in rep[sig].items():
            print(f"  {sig:<11}{g:<24}{v['agreement']:.3f}  n={v['items']}  unclassified={v['unclassified']}")
    cmp = L.classifier_comparison(_corpus(a.corpus), L.load_proposals(), units, ("current_a", "current_b"))
    print(f"classifier with exercise sheets ({cmp['items']} items of {cmp['exams']} exams): "
          + "; ".join(f"{k} agreement {cmp[k]['agreement']:.3f}, macro-F1 {cmp[k]['macro_f1']:.3f}"
                      for k in ("exams_only", "exams_and_sheets")))
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "label_review.md"
    out.write_text(L.review_markdown(rep, units, a.limit), encoding="utf-8")
    print(f"review list ({len(rep['review'])} items with a deviating signal): {out}")
    return 0


def cmd_backtest(a: argparse.Namespace) -> int:
    from exampredict.finalexam import backtest as B

    labels = C.ROOT / "labels" / f"proposals_v{a.labels}.yaml" if a.labels else None
    r, path = B.run(_corpus(a.corpus), version=a.protocol, labels=labels)
    print(f"{r['run_id']}  {r['status']}\n{path}")
    for part in ("development", "temporal_test", "legacy_check"):
        rows = sorted(((v["share_tvd"], k) for k, v in r[part].items() if "share_tvd" in v))
        print(f"{part} ({r['n_folds'][part]} exams), mean TVD of the point shares (lower is better):")
        for v, k in rows:
            print(f"  {k:<22}{r['method_kinds'][k]:<12}{v:.3f}")
    print(f"method chosen by the protocol: {r['selection']['chosen']}")
    if "occurrence_selection" in r:
        o = r["occurrence_selection"]
        print(f"topic occurrence (Brier, development): {o['default']} {o['default_mean']:.3f}; chosen {o['chosen']}")
        for x in o["candidates"][:6]:
            print(f"  {x['method']:<22}{r['method_kinds'][x['method']]:<12}{x['mean']:.3f}  wins {x['wins']}/{x['folds']}")
    bad = [c["check"] for c in r["leakage_checks"] if c["status"] != "pass"]
    print("leakage checks: " + ("all passed" if not bad else f"FAILED {bad}"))
    return 1 if bad else 0


def _request(a: argparse.Namespace) -> dict[str, Any]:
    d: dict[str, Any] = {"mode": a.mode}
    for k in LISTS:
        if getattr(a, k):
            d[k] = [x.strip() for x in getattr(a, k).split(",")]
    for k in ("as_of", "unit_from", "unit_to"):
        if getattr(a, k):
            d[k] = getattr(a, k)
    return d


def _scope_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=["covered", "taught", "units", "topics", "full"], default="covered")
    p.add_argument("--as-of", help="covered material up to this date (YYYY-MM-DD)")
    p.add_argument("--from", dest="unit_from", help="first teaching unit (mode units)")
    p.add_argument("--to", dest="unit_to", help="last teaching unit (mode units)")
    for name, hlp in (("units", "teaching units"), ("topics", "topics (mode topics)"), ("include-topics", "add topics"),
                      ("exclude-topics", "remove topics"), ("exclude-units", "remove units"),
                      ("preview-topics", "untaught topics as marked preparation tasks")):
        p.add_argument(f"--{name}", help=f"{hlp}, comma separated")


def _resolve(d: dict[str, Any]) -> Any:
    import yaml

    from exampredict.generator.final.planner import load_config
    from exampredict.studyscope import ScopeRequest, latest_version, load_catalogue, resolve

    target = yaml.safe_load((PROJECT_ROOT / load_config()[0]["target"]).read_text(encoding="utf-8"))
    return resolve(load_catalogue(latest_version(PROJECT_ROOT / target["scope"]["catalogue"])),
                   ScopeRequest.from_dict(d))


def cmd_scope(a: argparse.Namespace) -> int:
    from exampredict.generator.final.planner import usable_forms

    s = _resolve(_request(a))
    print(s.label_de)
    for x in s.limitations_de:
        print(f"  {x}")
    forms, preview = usable_forms(s)
    print("available task forms: " + ", ".join(f"{f.id}{' (preparation)' if f.id in preview else ''}" for f in forms))
    return 0


def cmd_build(a: argparse.Namespace) -> int:
    from exampredict.generator.final import build as B

    if a.label:
        m = B.build(a.label)
    else:
        if a.dev_seed is None or not a.out:
            raise SystemExit("give --label, or --dev-seed together with --out")
        m = B.build(dev_seed=a.dev_seed, dev_scope=_request(a), out_root=Path(a.out))
    print(f"{m['exam_id']}: {m['path']}")
    print(m["scope"]["label_de"])
    for x in m["limitations"]:
        print(f"  {x}")
    print("  " + ", ".join(f"{t['title']} {t['points']} P." for t in m["tasks"]))
    print("gates: " + ", ".join(f"{k} {v}" for k, v in m["gates"].items()))
    return 0


def cmd_list(a: argparse.Namespace) -> int:
    from exampredict.generator.final.build import list_exams

    rows = list_exams()
    for r in rows:
        print(f"{r['exam_id']}  {r['created_at']}  {'intact' if r['intact'] else 'CHANGED'}  {r['scope']}")
    if not rows:
        print("no practice exams of the final-exam generator yet")
    return 0 if all(r["intact"] for r in rows) else 1


def cmd_schedule(a: argparse.Namespace) -> int:
    print((CONFIG_DIR / "schedule" / "demo_ws2627_v2.yaml").read_text(encoding="utf-8"))
    return 0


def cmd_publish(a: argparse.Namespace) -> int:
    from exampredict.backend.catalogue import publish_unit
    from exampredict.studyscope import SCOPE_DIR

    def items(x: str | None) -> list[str]:
        return [y.strip() for y in x.split(",") if y.strip()] if x else []
    out = publish_unit(SCOPE_DIR / "math1_hka_ws2627_v1.yaml", {"id": a.id, "title": a.title, "topics": items(a.topics),
                                                                "published_on": a.date}, items(a.concepts))
    print(f"new catalogue version: {out}")
    return 0


def _guard(fn: Any) -> Any:
    """Expected domain errors as one line instead of a traceback."""
    def run(a: argparse.Namespace) -> int:
        from exampredict.backend.contracts import BackendError
        from exampredict.finalexam.backtest import BacktestError
        from exampredict.finalexam.labels import LabelError
        from exampredict.generator.final.core import GenerationError
        from exampredict.generator.latex import RenderError
        from exampredict.studyscope import ScopeError
        try:
            return int(fn(a))
        except (GenerationError, RenderError, ScopeError, LabelError, BacktestError, BackendError,
                C.CorpusError) as e:
            print(f"error: {e}")
            return 2
    return run


def add_parser(sub: Any) -> None:
    f = sub.add_parser("final", help="final-examination pipeline: corpus, labels, backtest, scope, practice exams")
    s = f.add_subparsers(dest="fcmd", required=True)
    i = s.add_parser("intake", help="read the declared private sources into an exam-event corpus")
    i.add_argument("--sources")
    i.set_defaults(fn=_guard(cmd_intake))
    lb = s.add_parser("labels", help="compare the independent topic signals and write the review list")
    lb.add_argument("--corpus")
    lb.add_argument("--limit", type=int, default=30)
    lb.set_defaults(fn=_guard(cmd_labels))
    b = s.add_parser("backtest", help="chronological backtest after the pre-declared protocol (provisional)")
    b.add_argument("--corpus")
    b.add_argument("--protocol", type=int, default=2, help="protocol version (1 reproduces the first run)")
    b.add_argument("--labels", type=int, help="version of the label proposals (default: latest)")
    b.set_defaults(fn=_guard(cmd_backtest))
    sc = s.add_parser("scope", help="show what a study scope allows")
    _scope_args(sc)
    sc.set_defaults(fn=_guard(cmd_scope))
    bu = s.add_parser("build", help="build a declared practice exam, or a draft with --dev-seed and --out")
    bu.add_argument("--label")
    bu.add_argument("--dev-seed", type=int)
    bu.add_argument("--out")
    _scope_args(bu)
    bu.set_defaults(fn=_guard(cmd_build))
    pu = s.add_parser("publish-unit", help="add a published teaching unit (writes a new catalogue version)")
    for n, r in (("id", True), ("title", True), ("topics", True), ("concepts", False), ("date", False)):
        pu.add_argument(f"--{n}", required=r)
    pu.set_defaults(fn=_guard(cmd_publish))
    s.add_parser("list", help="list practice exams and check their files").set_defaults(fn=_guard(cmd_list))
    s.add_parser("schedule", help="preliminary examination dates").set_defaults(fn=_guard(cmd_schedule))
