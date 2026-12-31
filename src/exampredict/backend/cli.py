"""Command group ``exampredict backend``: the service calls for the command line. Output is JSON or one line per item."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from exampredict.backend.contracts import PURPOSES, BackendError
from exampredict.backend.materials import MaterialError
from exampredict.backend.service import Backend


def _print(x: Any) -> None:
    print(json.dumps(x, ensure_ascii=False, indent=1, default=str))


def _request(a: argparse.Namespace) -> dict[str, Any]:
    d = json.loads(a.request or "{}")
    if not isinstance(d, dict):
        raise BackendError("the request must be a JSON object")
    return d


def cmd_courses(b: Backend, a: argparse.Namespace) -> None:
    _print(b.courses())


def cmd_show(b: Backend, a: argparse.Namespace) -> None:
    _print(b.knowledge(a.course))


def cmd_scan(b: Backend, a: argparse.Namespace) -> None:
    rep = b.scan(a.course, [Path(r) for r in a.root] if a.root else None)
    print("  ".join(f"{k}: {v}" for k, v in sorted(rep.by_status().items())) or "nothing found")
    for f in rep.found:
        if f.status in ("new", "rejected"):
            print(f"  {f.status:<9}{f.pages or '-':>5} p.  {f.sha256[:12] if f.sha256 else '-':<13}{f.name}  {f.reason or ''}")
    if a.out:
        docs = [{"sha256": f.sha256, "name": f.name, "pages": f.pages, "role": None, "locations": [f.location]} for f in rep.new()]
        with Path(a.out).open("x", encoding="utf-8") as fh:
            fh.write(yaml.safe_dump({"documents": docs}, allow_unicode=True, sort_keys=False))
        print(f"fill in the roles and register: exampredict backend register {a.course} --file {a.out}")


def cmd_register(b: Backend, a: argparse.Namespace) -> None:
    _print(b.register(a.course, yaml.safe_load(Path(a.file).read_text(encoding="utf-8"))["documents"]))


def cmd_scope(b: Backend, a: argparse.Namespace) -> None:
    if a.save:
        _print(b.save_scope(a.course, a.save, a.purpose, _request(a)))
    elif a.name:
        _print(b.load_scope(a.course, a.name))
    elif a.request:
        _print(b.resolve_scope(a.course, _request(a)))
    else:
        _print(b.scopes(a.course))


def cmd_evaluate(b: Backend, a: argparse.Namespace) -> None:
    r = b.evaluate(a.course)
    _print({k: r[k] for k in ("run_id", "status", "selection", "occurrence_selection") if k in r})


def cmd_train(b: Backend, a: argparse.Namespace) -> None:
    r = b.train(a.course)
    _print({k: r[k] for k in ("model_id", "new", "created_at")} | {k: r["body"].get(k) for k in ("method", "evaluation", "performance")})


def cmd_models(b: Backend, a: argparse.Namespace) -> None:
    _print(b.models(a.course))


def cmd_readiness(b: Backend, a: argparse.Namespace) -> None:
    for c in b.readiness(a.course):
        print(f"{'ok ' if c['ok'] else 'NO '} {c['condition']}: {c['detail']}")


def cmd_preflight(b: Backend, a: argparse.Namespace) -> None:
    _print(b.generation_preflight(a.course, a.name or _request(a)))


def add_parser(sub: Any) -> None:
    p = sub.add_parser("backend", help="course registry, materials, saved scopes, models (interfaces for a later GUI)")
    s = p.add_subparsers(dest="bcmd", required=True)

    def cmd(name: str, fn: Any, hlp: str, course: bool = True) -> argparse.ArgumentParser:
        def run(a: argparse.Namespace) -> int:
            try:
                fn(Backend(), a)
                return 0
            except (BackendError, MaterialError, json.JSONDecodeError, yaml.YAMLError, OSError) as e:
                print(f"error: {e}")
                return 2
        q = s.add_parser(name, help=hlp)
        if course:
            q.add_argument("course")
        q.set_defaults(fn=run)
        return q
    cmd("courses", cmd_courses, "registered courses and targets", course=False)
    cmd("show", cmd_show, "units, topics and concepts of a course")
    q = cmd("scan", cmd_scan, "find new documents (read only)")
    q.add_argument("--root", action="append")
    q.add_argument("--out", help="write the new documents as a registration file")
    q = cmd("register", cmd_register, "register documents as a new inventory version")
    q.add_argument("--file", required=True)
    q = cmd("scope", cmd_scope, "resolve, save, show or list scope selections")
    q.add_argument("--request", default=None, help='JSON, e.g. {"mode": "covered"}')
    q.add_argument("--save", metavar="NAME")
    q.add_argument("--purpose", choices=PURPOSES, default="generation")
    q.add_argument("--name")
    cmd("evaluate", cmd_evaluate, "chronological evaluation of all methods")
    cmd("train", cmd_train, "fit the selected method on all labelled exams")
    cmd("models", cmd_models, "model versions")
    cmd("readiness", cmd_readiness, "conditions for a prediction of the active target")
    q = cmd("preflight", cmd_preflight, "what could be generated for a selection (creates no exam)")
    q.add_argument("--request", default='{"mode": "covered"}')
    q.add_argument("--name")
