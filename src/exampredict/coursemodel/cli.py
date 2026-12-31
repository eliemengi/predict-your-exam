"""``exampredict course-exam``: self-test of the generation pipeline and declared builds for any course-model course."""
from __future__ import annotations

import argparse
import json
from typing import Any

from exampredict.backend.contracts import BackendError
from exampredict.backend.service import Backend
from exampredict.backend.store import ModelStore
from exampredict.capabilities.tasks import GenerationError
from exampredict.course.practice.texdoc import RenderError, find_tectonic
from exampredict.coursemodel import corpus as C
from exampredict.coursemodel import exam as E
from exampredict.coursemodel.adapter import CourseModelAdapter
from exampredict.coursemodel.planner import PlanError

MAX_SEEDS = 200


def _adapter(b: Backend, course_id: str) -> CourseModelAdapter:
    a = b.adapter(course_id, "generate")
    if not isinstance(a, CourseModelAdapter):
        raise BackendError(f"{course_id} has its own generation pipeline")
    return a


def _model(a: CourseModelAdapter) -> dict[str, Any]:
    """The newest stored model of the present corpus."""
    store, cid = ModelStore(a.store), C.load(a.store).corpus_id
    for m in reversed(store.list()):
        rec = store.load(m["model_id"])
        if rec["body"].get("corpus_id") == cid:
            return rec
    raise BackendError("no model of the present corpus; run `exampredict backend evaluate` and `train` first")


def _scope(b: Backend, a: CourseModelAdapter, course_id: str, sel: str | dict[str, Any]) -> Any:
    if isinstance(sel, str):
        rec = b.load_scope(course_id, sel)
        if rec["body"]["purpose"] != "generation":
            raise BackendError(f"{sel!r} is not a generation scope")
        sel = rec["body"]["request"]
    return a._resolve(sel)


def self_test(b: Backend, course_id: str, sel: str | dict[str, Any], seeds: int) -> dict[str, Any]:
    """Counts only: no task, no document and no file."""
    if not 1 <= seeds <= MAX_SEEDS:
        raise BackendError(f"1 to {MAX_SEEDS} seeds")
    a = _adapter(b, course_id)
    cfg, s = E.load_generation(a.store), _scope(b, a, course_id, sel)
    return {"scope": s.label_de, **E.self_test(s, _model(a)["body"], cfg, E.corpus_fingerprints(a.store, cfg), range(seeds))}


def build(b: Backend, course_id: str, label: str) -> dict[str, Any]:
    a = _adapter(b, course_id)
    d = E.declared(E.load_generation(a.store), label)
    exe = find_tectonic()
    if exe is None:
        raise BackendError("Tectonic is not installed")
    return E.build(a.store, label, _scope(b, a, course_id, d["scope"]), _model(a), exe)


def run(args: argparse.Namespace) -> int:
    b = Backend()
    try:
        if args.xcmd == "self-test":
            print(json.dumps(self_test(b, args.course, args.scope or json.loads(args.request), args.seeds), indent=1, ensure_ascii=False))
        else:
            m = build(b, args.course, args.label)
            print(json.dumps({k: m[k] for k in ("label", "notice", "seed", "failed_seeds", "model_id", "validation")}, indent=1, ensure_ascii=False))
    except (BackendError, E.ExamRefused, GenerationError, PlanError, RenderError, C.CorpusError, json.JSONDecodeError) as e:
        print(f"error: {e}")
        return 2
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("course-exam", help="practice papers of a course model: self-test (in memory), declared build")
    s = p.add_subparsers(dest="xcmd", required=True)
    q = s.add_parser("self-test", help="how reliably does the pipeline deliver a valid paper? prints counts, stores nothing")
    q.add_argument("course")
    q.add_argument("--scope", help="name of a saved generation scope")
    q.add_argument("--request", default='{"mode": "taught"}', help="JSON selection, used without --scope")
    q.add_argument("--seeds", type=int, default=12)
    q.set_defaults(fn=run)
    q = s.add_parser("build", help="build a paper that the owner declared in generation.yaml (write-once)")
    q.add_argument("course")
    q.add_argument("--label", required=True)
    q.set_defaults(fn=run)
