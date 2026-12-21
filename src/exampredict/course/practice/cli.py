"""``python -m exampredict.course practice ...``: G1 record, scope, emphasis, plan, freeze, build, list, verify.

Output is spoiler-free: ids, hashes, counts, levels and topic-level numbers only; never task statements,
instance data or solutions. Solutions are never opened automatically."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from exampredict.capabilities.families import FAMILIES
from exampredict.config import PROJECT_ROOT
from exampredict.course.practice import blueprint as bp_mod
from exampredict.course.practice import emphasis, exam, g1, originality, scope
from exampredict.course.practice.texdoc import find_tectonic
from exampredict.course.registry import CourseContext
from exampredict.course.store import Workspace, sha256_file


def add_parser(sub: Any) -> None:
    pr = sub.add_parser("practice", help="PYE P2 practice exams").add_subparsers(dest="cmd", required=True)
    p = pr.add_parser("g1-record", help="append an immutable G1 record from an owner-instruction transcript")
    p.add_argument("course")
    p.add_argument("--file", type=Path, required=True)
    for name in ("scope", "emphasis", "plan", "list"):
        p = pr.add_parser(name)
        p.add_argument("course")
    p = pr.add_parser("freeze")
    p.add_argument("course")
    p.add_argument("--plan", required=True, help="plan hash prefix")
    p.add_argument("--exam", type=int, required=True, help="1-based exam number of the plan")
    p = pr.add_parser("build")
    p.add_argument("course")
    p.add_argument("--blueprint", required=True)
    p.add_argument("--supersedes", help="pex_ id of a published exam withdrawn because of a defect (same planned exam)")
    p.add_argument("--reason", help="why the superseded exam is withdrawn (required with --supersedes)")
    p = pr.add_parser("verify")
    p.add_argument("course")
    p.add_argument("--exam", required=True, help="pex_ id")


def _g1(ctx: CourseContext) -> dict[str, Any]:
    run = ctx.manifest().get("latest_complete_run")
    rec = g1.latest(ctx, run) if run else None
    if rec is None:
        raise SystemExit("no G1 record for the latest run (practice g1-record first)")
    return rec


def _resolved(ctx: CourseContext) -> dict[str, Any]:
    rec = _g1(ctx)
    res = scope.resolve(ctx, g1_record_hash=rec["record_hash"])
    scope.write_resolved(ctx, res)
    return res


def run(a: argparse.Namespace, ctx: CourseContext) -> int:
    if a.cmd == "g1-record":
        inp = Workspace.read_yaml(a.file)
        rec = g1.build(ctx, inp["run_id"], inp["decisions"], vocabulary=inp["vocabulary"], source=inp["source"],
                       recorded_by=inp["recorded_by"], derived=inp.get("derived"), notes=inp.get("notes"))
        p = g1.write(ctx, rec)
        print(f"G1 record {p.name} (template unchanged: {g1.template_unmodified(ctx, Workspace.read_json(p))})")
        return 0
    if a.cmd == "scope":
        res = _resolved(ctx)
        counts: dict[str, int] = {}
        for u in res["units"]:
            counts[u["status"]] = counts.get(u["status"], 0) + 1
        print(f"scope {res['scope_hash'][:12]}  target={res['practice_target']['id']} (official: false)  units={counts}")
        print(f"in scope: {', '.join(res['topics_in_scope'])}")
        print(f"excluded: {', '.join(e['topic'] for e in res['excluded_topics'])}")
        return 0
    if a.cmd == "emphasis":
        res = _resolved(ctx)
        design, _ = bp_mod.latest_design(ctx)
        em = emphasis.compute(ctx, res, history=bp_mod.history_input(ctx, design))
        print(f"emphasis {em['emphasis_hash'][:12]} (descriptive relative emphasis; not probabilities)")
        for r in em["rows"]:
            hist = f"  history={100 * r['share_history']:5.1f}%" if "share_history" in r else ""
            print(f"  {r['topic']:16s} units={r['units']:5.2f} notes={r['note_groups']:3d} {r['notes_status']:20s} "
                  f"baseline={100 * r['share_baseline']:5.1f}%  notes={100 * r['share_notes']:5.1f}%{hist}")
        print(f"  ablation TVD {em['ablation']['tvd_baseline_vs_notes']:.3f}")
        if "history" in em:
            print(f"  history weight {em['history']['weight']:g}; TVD history vs notes "
                  f"{em['history']['tvd_history_vs_notes']:.3f}; out-of-scope mass dropped "
                  f"{em['history']['dropped_out_of_scope_mass']:.3f}")
        return 0
    if a.cmd == "plan":
        res = _resolved(ctx)
        design, _ = bp_mod.latest_design(ctx)
        em = emphasis.compute(ctx, res, history=bp_mod.history_input(ctx, design))
        plan = bp_mod.make_plan(ctx, res, em)
        p = exam.write_plan(ctx, plan)
        print(f"plan {plan['plan_hash'][:12]} -> {p.name}; candidates {plan['plan']['candidates']}; "
              f"combined TVD {plan['plan']['tvd_combined']:.3f}")
        for i, e in enumerate(plan["plan"]["exams"]):
            print(f"  exam {i + 1}: {len(e['families'])} tasks, {sum(f['points'] for f in e['families'])} points, "
                  f"TVD {e['tvd']:.3f}")
        print(f"  ablation ({plan['ablation_plan']['view']} view) same family sets: "
              f"{plan['ablation_plan']['same_family_sets']}")
        return 0
    if a.cmd == "freeze":
        d = ctx.sub("practice", "plans")
        cands = sorted(d.glob(f"plan_{a.plan}*.json")) if d.exists() else []
        if len(cands) != 1:
            raise SystemExit("plan not found or ambiguous")
        plan = Workspace.read_json(cands[0])
        design, _ = bp_mod.design_by_file(ctx, plan["design_file"], plan["design_sha256"])
        rec = _g1(ctx)
        res = scope.load_resolved(ctx, plan["scope_hash"])
        corpus = bp_mod.corpus_path(ctx, design)
        originality.corpus_fingerprints(Workspace.read_yaml(corpus), [tuple(x) for x in design["alphabets"]])
        p, bp = bp_mod.freeze(ctx, plan, a.exam - 1, design=design, corpus_sha256=sha256_file(corpus),
                              g1_record_hash=rec["record_hash"], lineage=res["lineage"], code_root=PROJECT_ROOT)
        print(f"blueprint {bp['blueprint_id']} frozen at {bp['frozen_at']} (commit {bp['code']['commit'][:12]}); "
              f"seeds declared: {len(bp['seeds'])}")
        return 0
    if a.cmd == "build":
        exe = find_tectonic()
        if exe is None:
            raise SystemExit("tectonic not found")
        out = exam.build(ctx, a.blueprint, exe=exe, code_root=PROJECT_ROOT, supersedes=a.supersedes, reason=a.reason)
        m = out["manifest"]
        print(f"exam {m['exam_id']}: {m['tasks']} tasks, {m['parts']} parts, {m['points']} points, "
              f"pages exam/solutions/report = {m['pages']['exam']}/{m['pages']['solutions']}/{m['pages']['report']}; "
              f"levels {m['levels']}; failed seeds {len(m['failed_seeds'])}")
        print(f"  MockExam:       {out['dir'] / 'MockExam.pdf'}")
        print(f"  EvidenceReport: {out['dir'] / 'EvidenceReport.pdf'}")
        print(f"  Solutions (separate; not opened): {out['dir'] / 'Solutions.pdf'}")
        return 0
    if a.cmd == "list":
        withdrawn = exam.superseded(ctx)
        for m in exam.published(ctx):
            pages = m.get("pages", {}).get("exam")
            note = (f"  WITHDRAWN (superseded by {withdrawn[m['exam_id']]})" if m["exam_id"] in withdrawn else
                    f"  (supersedes {m['supersedes']['exam_id']})" if m.get("supersedes") else "")
            print(f"{m['exam_id']}  Übungsklausur {m.get('exam_no')}  {m['points']} P  {m['tasks']} tasks  "
                  f"{pages} pages  {m['created_at']}  blueprint {m['blueprint_id']}{note}")
        return 0
    if a.cmd == "verify":
        return verify(ctx, a.exam)
    return 1


def verify(ctx: CourseContext, exam_id: str) -> int:
    d = exam.exams_dir(ctx) / exam_id
    man = Workspace.read_json(d / "manifest.json")
    probs = [f"{n}: hash differs" for n, h in man["files"].items() if sha256_file(d / n) != h]
    inst = Workspace.read_json(d / "instances.json")
    for i, t in enumerate(inst["tasks"]):
        ti = exam.instance_from_dict(t)
        v = FAMILIES[ti.family].check(ti)
        if not v["ok"]:
            probs.append(f"task {i + 1}: validator fails")
    bp = bp_mod.load_blueprint(ctx, man["blueprint_id"])
    head = bp_mod.git_state(PROJECT_ROOT)["commit"]
    if head != bp["code"]["commit"]:
        print(json.dumps({"exam_id": exam_id, "ok": not probs, "problems": probs,
                          "determinism": f"not re-checked: generator code changed since the build (run verify at "
                                         f"commit {bp['code']['commit'][:12]})"}, ensure_ascii=False))
        return 0 if not probs else 1
    design, _ = bp_mod.design_by_sha(ctx, bp["design_sha256"])
    corpus = Workspace.read_yaml(bp_mod.corpus_path(ctx, design))
    cfps = originality.corpus_fingerprints(corpus, [tuple(x) for x in design["alphabets"]])
    skip = {m["exam_id"] for m in exam.supersede_chain(ctx, exam_id)}
    earlier = exam.earlier_fingerprints(ctx, exclude=skip)
    earlier = {k: v for k, v in earlier.items() if _created_before(ctx, v.split("#")[0], man)}
    tasks, _, _ = exam.instantiate(bp, man["seed"], exam.notation_from(design), cfps, earlier, exam.rng_key(man))
    from exampredict.course.store import semantic_hash
    if semantic_hash({"tasks": [t.to_dict() for t in tasks]}) != man["instances_hash"]:
        probs.append("re-instantiation from blueprint and seed is not identical")
    print(json.dumps({"exam_id": exam_id, "ok": not probs, "problems": probs}, ensure_ascii=False))
    return 0 if not probs else 1


def _created_before(ctx: CourseContext, other_id: str, man: dict[str, Any]) -> bool:
    p = exam.exams_dir(ctx) / other_id / "manifest.json"
    return p.exists() and Workspace.read_json(p)["created_at"] < man["created_at"]
