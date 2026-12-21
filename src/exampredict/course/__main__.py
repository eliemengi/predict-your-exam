"""Command line for the course engine: ``python -m exampredict.course ...``.

Kept separate from the Mathematics 1 CLI (``exampredict``) so that no existing command, default or
entry point changes. Every command takes the course id explicitly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exampredict.course import notes as notes_mod
from exampredict.course import pipeline, review
from exampredict.course.contracts import Fact
from exampredict.course.intake import load_sources
from exampredict.course.practice import cli as practice_cli
from exampredict.course.registry import Registry
from exampredict.course.store import Workspace


def _pages(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m exampredict.course")
    ap.add_argument("--home", type=Path, help="workspace root (default: PYE_HOME or <project>/data/pye)")
    sub = ap.add_subparsers(dest="group", required=True)

    pr = sub.add_parser("profile").add_subparsers(dest="cmd", required=True)
    p = pr.add_parser("create")
    p.add_argument("--name", required=True)
    pr.add_parser("list")

    co = sub.add_parser("course").add_subparsers(dest="cmd", required=True)
    p = co.add_parser("init")
    p.add_argument("--profile", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--designation", action="append", default=[])
    p = co.add_parser("list")
    p.add_argument("--profile")
    p = co.add_parser("show")
    p.add_argument("course")
    p = co.add_parser("rename")
    p.add_argument("course")
    p.add_argument("--name", required=True)
    p = co.add_parser("fact", help="record a course fact with provenance (owner use)")
    p.add_argument("course")
    p.add_argument("--key", required=True)
    p.add_argument("--value")
    p.add_argument("--provenance", required=True)
    p.add_argument("--source")
    p.add_argument("--note")

    it = sub.add_parser("intake").add_subparsers(dest="cmd", required=True)
    p = it.add_parser("declare")
    p.add_argument("course")
    p.add_argument("--file", type=Path, required=True)
    p = it.add_parser("run")
    p.add_argument("course")
    p.add_argument("--resume")
    p.add_argument("--stop-after", choices=pipeline.STEPS)
    p = it.add_parser("runs")
    p.add_argument("course")
    p = it.add_parser("sources")
    p.add_argument("course")

    p = sub.add_parser("confirm", help="owner confirmation of a source's kind")
    p.add_argument("course")
    p.add_argument("--source", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--exam-provenance")
    p.add_argument("--note", required=True)

    nt = sub.add_parser("notes").add_subparsers(dest="cmd", required=True)
    p = nt.add_parser("status")
    p.add_argument("course")
    p = nt.add_parser("render")
    p.add_argument("course")
    p.add_argument("--source", required=True)
    p.add_argument("--pages", required=True)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--max-dim", type=int, default=1100)
    p = nt.add_parser("init")
    p.add_argument("course")
    p.add_argument("--source", required=True)

    for name in ("regime", "taxonomy"):
        p = sub.add_parser(name)
        p.add_argument("course")
    rv = sub.add_parser("review").add_subparsers(dest="cmd", required=True)
    p = rv.add_parser("build")
    p.add_argument("course")
    practice_cli.add_parser(sub)
    p = sub.add_parser("unlock")
    p.add_argument("name", help="lock name, e.g. course-crs_... or registry")
    p.add_argument("--force", action="store_true")

    a = ap.parse_args(argv)
    ws = Workspace(a.home)
    reg = Registry(ws)

    if a.group == "profile":
        if a.cmd == "create":
            print(reg.create_profile(a.name))
        else:
            for pid, v in reg.profiles().items():
                print(f"{pid}  {v['display_name']}")
        return 0
    if a.group == "course":
        if a.cmd == "init":
            ctx = reg.create_course(a.profile, a.name, a.designation)
            print(ctx.course_id)
        elif a.cmd == "list":
            for cid, v in reg.courses(a.profile).items():
                print(f"{cid}  {v['display_name']}  (profile {v['profile_id']})")
        elif a.cmd == "show":
            print(json.dumps(reg.open(a.course).manifest(), indent=1, ensure_ascii=False))
        elif a.cmd == "rename":
            reg.rename_course(a.course, a.name)
        elif a.cmd == "fact":
            reg.set_fact(a.course, a.key, Fact(a.value, a.provenance, a.source, a.note))
        return 0
    if a.group == "unlock":
        if not a.force:
            print("refusing without --force (only remove a lock if no other process is running)")
            return 2
        print("removed" if ws.unlock(a.name) else "no such lock")
        return 0
    ctx = reg.open(a.course)
    if a.group == "intake":
        if a.cmd == "declare":
            print(json.dumps(pipeline.declare(ctx, a.file.read_bytes()), ensure_ascii=False))
        elif a.cmd == "run":
            run = pipeline.Runner(ctx).run(resume=a.resume, stop_after=a.stop_after)
            print(f"{run['run_id']} {run['state']} result={run.get('result_hash', '')[:16]}")
            for s, r in run["steps"].items():
                print(f"  {s:10s} {r['status']:9s} {r['output_hash'][:16]}{' (reused)' if r.get('reused') else ''}")
        elif a.cmd == "runs":
            for r in pipeline.list_runs(ctx):
                print(f"{r['run_id']} {r['state']:8s} {r['started_at']} {(r.get('result_hash') or '')[:16]}")
        elif a.cmd == "sources":
            run = pipeline.latest_run(ctx)
            cls = pipeline.step_data(ctx, run, "classify") if run else {}
            for sid, s in sorted(load_sources(ctx).items(), key=lambda kv: kv[1]["rel_path"]):
                c = cls.get(sid, {})
                flags = ",".join(f["flag"] for f in c.get("flags", []))
                print(f"{sid} {s['status']:8s} {c.get('effective_kind', '?'):18s} {c.get('review_status', ''):16s} "
                      f"{s['rel_path']}  {flags}")
        return 0
    if a.group == "confirm":
        pipeline.confirm_source(ctx, a.source, a.kind, a.exam_provenance, a.note)
        return 0
    if a.group == "notes":
        if a.cmd == "status":
            run = pipeline.latest_run(ctx)
            if not run:
                print("no complete run")
                return 1
            nd = pipeline.step_data(ctx, run, "notes")
            print(f"as of run {run['run_id']} (re-run 'intake run' to include later reading checkpoints)")
            for sid, d in nd["documents"].items():
                cov = d["coverage"]
                print(f"{sid} {cov['done']:>3}/{cov['pages']:<3} items={cov['items']:<4} "
                      f"{'complete' if cov['complete'] else 'open':8s} errors={len(d['errors'])} {d['file_name']}")
            print(json.dumps(nd["totals"]))
        elif a.cmd in ("render", "init"):
            decl, _ = pipeline.load_declaration(ctx)
            s = load_sources(ctx)[a.source]
            path = pipeline.source_path(decl, s)
            if a.cmd == "render":
                outs = notes_mod.render_pages(path, _pages(a.pages), ctx.sub("notes", "work", a.source),
                                              max_dim=a.max_dim, split=a.split)
                for o in outs:
                    print(o)
            else:
                if notes_mod.load(ctx, a.source) is not None:
                    print("extraction exists; not overwritten")
                    return 1
                from exampredict.course import taxonomy as tx

                tax, _ = tx.latest_proposal(ctx)
                ex = pipeline.cached_extraction(ctx, s["sha256"])
                raw = notes_mod.new_extraction(s, ex["page_count"], tx.ref(tax) if tax else None)
                notes_mod.save_checkpoint(ctx, raw, "init")
                print(notes_mod.extraction_file(ctx, a.source))
        return 0
    if a.group in ("regime", "taxonomy"):
        run = pipeline.latest_run(ctx)
        print(json.dumps(pipeline.step_data(ctx, run, a.group), indent=1, ensure_ascii=False) if run
              else "no complete run")
        return 0
    if a.group == "review":
        print(review.build(ctx))
        return 0
    if a.group == "practice":
        return practice_cli.run(a, ctx)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
