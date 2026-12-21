"""Build, check and publish one practice exam from a frozen blueprint.

Order: verify the blueprint, the resolved scope (source texts unchanged) and the emphasis (recomputed, same
hash); then, for each declared seed in order, instantiate every family, validate each instance with its
independent checker on a serialised round trip (the checker sees stored objects only), check originality
against the course corpus and earlier exams, typeset exam and solutions, and run the TeX leak and PDF gates.
The first seed that passes everything is used; failed seeds are recorded. Outputs go to a new directory
``practice/exams/<pex_id>/`` with exclusive creates (never overwritten). Solutions stay a separate file.

Reissue: a published exam is never changed. If a defect is found after publication (e.g. a figure), a new build
of the *same planned exam* (same plan, exam key, declared seeds and display number; new blueprint at the fixed
code) may name the withdrawn exam in ``supersedes`` with a reason. The replacement draws its tasks with the random
key of the first exam of the supersede chain (``rng_key``; the blueprint id for an exam that replaces nothing), and
the exams of the chain are not counted as "earlier exams" for it. Its tasks therefore equal the first exam's tasks
when that exam's seed still passes every gate at the fixed code; otherwise the next declared seed is used. The
manifest records the outcome of comparing the task objects with the first and the withdrawn exam, and the report
states it; nothing is assumed. The record is append-only (the replacing manifest names the withdrawn exam).
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from exampredict.capabilities.families import FAMILIES
from exampredict.capabilities.tasks import ADMISSIBLE, GenerationError, Notation, Part, TaskInstance, rng_for
from exampredict.course.practice import blueprint as bp_mod
from exampredict.course.practice import documents, emphasis, g1, gates, originality, scope
from exampredict.course.practice.texdoc import RenderError, compile_pdf, tectonic_version, write_new
from exampredict.course.registry import CourseContext
from exampredict.course.store import StoreError, Workspace, semantic_hash, sha256_file, utcnow

MANIFEST_SCHEMA = ("pye_practice_exam", 1)
MAX_PAGES = {"exam": 24, "solutions": 40, "report": 12}


class ExamError(StoreError):
    pass


def notation_from(design: dict[str, Any]) -> Notation:
    raw = design.get("notation") or {}
    names = {f.name for f in fields(Notation)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items() if k in names}
    return Notation(**kw)


def instance_from_dict(d: dict[str, Any]) -> TaskInstance:
    parts = [Part(p["label"], p["points"], p["prompt"], p["solution"], [tuple(r) for r in p["rubric"]],
                  p["space_cm"], p["method"], p.get("validation") or {}, list(p.get("depends_on") or []))
             for p in d["parts"]]
    return TaskInstance(d["family"], d["family_version"], d["title"], d["intro"], parts, d["semantic"],
                        d.get("solution_intro", ""), d.get("fingerprints") or {}, d.get("figure", ""),
                        d.get("params") or {})


def _roundtrip(ti: TaskInstance) -> TaskInstance:
    return instance_from_dict(json.loads(json.dumps(ti.to_dict(), ensure_ascii=False, default=str)))


def exams_dir(ctx: CourseContext) -> Path:
    return ctx.sub("practice", "exams")


def published(ctx: CourseContext) -> list[dict[str, Any]]:
    d = exams_dir(ctx)
    out = []
    if d.exists():
        for p in sorted(d.iterdir()):
            m = p / "manifest.json"
            if m.is_file():
                out.append(Workspace.read_json(m))
    return out


def superseded(ctx: CourseContext) -> dict[str, str]:
    """{withdrawn exam_id: replacing exam_id}, read from the replacing manifests."""
    return {m["supersedes"]["exam_id"]: m["exam_id"] for m in published(ctx) if m.get("supersedes")}


def supersede_problems(old: dict[str, Any], old_bp: dict[str, Any], bp: dict[str, Any], exam_no: int, reason: str | None,
                       already: dict[str, str]) -> list[str]:
    """A replacement must realise the same planned exam with the same declared seeds and display number."""
    errs = []
    if not (reason or "").strip():
        errs.append("a reason is required to supersede an exam")
    if old["exam_id"] in already:
        errs.append(f"{old['exam_id']} is already superseded by {already[old['exam_id']]}")
    if old_bp["blueprint_id"] == bp["blueprint_id"]:
        errs.append("same blueprint: a replacement needs a new freeze at the fixed code")
    if old_bp["plan_hash"] != bp["plan_hash"] or old_bp["exam_key"] != bp["exam_key"]:
        errs.append("the replacement must realise the same planned exam (plan and exam key)")
    if list(old_bp["seeds"]) != list(bp["seeds"]):
        errs.append("the replacement must use the same declared seeds")
    if old.get("exam_no") != exam_no:
        errs.append("the replacement must keep the display number")
    return errs


def supersede_chain(ctx: CourseContext, exam_id: str) -> list[dict[str, Any]]:
    """Manifests of the supersede chain that ends at ``exam_id``, oldest first."""
    out: list[dict[str, Any]] = []
    cur: str | None = exam_id
    while cur and cur not in {m["exam_id"] for m in out}:
        p = exams_dir(ctx) / cur / "manifest.json"
        if not p.is_file():
            raise ExamError(f"exam not found: {cur}")
        out.append(Workspace.read_json(p))
        cur = (out[-1].get("supersedes") or {}).get("exam_id")
    return out[::-1]


def rng_key(man: dict[str, Any]) -> str:
    """Random key an exam's tasks were drawn with (exams built before keys were recorded: the blueprint id)."""
    return man.get("rng_key") or man["blueprint_id"]


def task_signatures(tasks: list[dict[str, Any]]) -> list[str]:
    """Order-sensitive signatures of the task objects (family and semantic object), for comparing two exams."""
    return [semantic_hash({"family": t["family"], "semantic": t["semantic"]}) for t in tasks]


def earlier_fingerprints(ctx: CourseContext, exclude: set[str] | frozenset[str] = frozenset()) -> dict[Any, str]:
    out: dict[Any, str] = {}
    for man in published(ctx):
        if man["exam_id"] in exclude:
            continue
        inst = Workspace.read_json(exams_dir(ctx) / man["exam_id"] / "instances.json")
        for i, d in enumerate(inst["tasks"]):
            for fp in originality.instance_fingerprints(d["family"], d["semantic"]):
                out.setdefault(fp, f"{man['exam_id']}#{i + 1}")
    return out


def instantiate(bp: dict[str, Any], seed: int, nt: Notation, corpus_fps: dict[Any, str],
                earlier: dict[Any, str], key: str | None = None
                ) -> tuple[list[TaskInstance], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build and validate every task for one seed (random key ``key``, default the blueprint id). Raises
    GenerationError on the first failing gate."""
    tasks, validations, orig = [], [], []
    seen = dict(earlier)
    avoid_base = set(corpus_fps)
    for i, f in enumerate(bp["families"]):
        fam = FAMILIES[f["family"]]
        if fam.version != f["version"]:
            raise GenerationError(f"family {fam.name} version changed since the freeze")
        rng = rng_for(seed, key or bp["blueprint_id"], fam.name, str(i))
        ti = fam.build(rng, {"points": f["points"]}, nt, avoid_base | set(seen))
        if ti.points != f["points"]:
            raise GenerationError(f"{fam.name}: points {ti.points} != {f['points']}")
        rt = _roundtrip(ti)
        v = fam.check(rt)
        if not v["ok"] or v["level"] not in ADMISSIBLE or v["level"] != fam.level:
            bad = [c["check"] for c in v["checks"] if not c.get("ok")]
            raise GenerationError(f"{fam.name}: validation failed {bad[:3]}")
        o = originality.check_instance(fam.name, rt.semantic, corpus_fps, seen)
        if not o["ok"]:
            raise GenerationError(f"{fam.name}: originality hit {o['corpus_hits'] + o['earlier_hits']}")
        for fp in originality.instance_fingerprints(fam.name, rt.semantic):
            seen.setdefault(fp, f"this-exam#{i + 1}")
        tasks.append(rt)
        validations.append(v)
        orig.append(o)
    return tasks, validations, orig


def _report_info(ctx: CourseContext, *, bp: dict[str, Any], plan: dict[str, Any], resolved: dict[str, Any],
                 emph: dict[str, Any], g1rec: dict[str, Any], tasks: list[TaskInstance], validations: list[dict],
                 orig: list[dict], corpus: dict[str, Any], corpus_fps: dict, seed: int, failed: list[dict],
                 pages_exam: int, tectonic: str, supersedes: dict[str, Any] | None = None) -> dict[str, Any]:
    levels: dict[str, int] = {}
    for v in validations:
        levels[v["level"]] = levels.get(v["level"], 0) + 1
    exam_index = int(bp["exam_key"].replace("exam", "")) - 1
    return {
        "target_label": resolved["practice_target"].get("label") or resolved["practice_target"]["id"],
        "cutoff": resolved["practice_target"]["value"],
        "g1": {k: {"value": v["value"], "basis": v["basis"]} for k, v in g1rec["decisions"].items()},
        "names": resolved["topic_names"], "in_scope": resolved["topics_in_scope"],
        "excluded": resolved["excluded_topics"], "reattributions": resolved["reattributions"],
        "chapter_decisions": resolved["chapter_decisions"], "gaps": resolved["gaps"],
        "has_format_reference": bool(resolved.get("format_reference")),
        "settings": emph["settings"], "rows": emph["rows"], "ablation": emph["ablation"], "notes": emph["notes"],
        "ablation_same": plan["ablation_plan"]["same_family_sets"][exam_index],
        "blueprint_ref": bp["blueprint_id"].split("_", 1)[-1], "candidates": plan["plan"]["candidates"],
        "exam_topic_shares": bp["topic_shares"], "exam_tvd": bp["tvd"], "combined_tvd": plan["plan"]["tvd_combined"],
        "uncovered": plan["plan"]["uncovered_topics"],
        "n_tasks": len(tasks), "n_parts": sum(len(t.parts) for t in tasks), "points": sum(t.points for t in tasks),
        "all_valid": all(v["ok"] for v in validations),
        "checks_ok": sum(1 for v in validations for c in v["checks"] if c.get("ok")),
        "checks_total": sum(len(v["checks"]) for v in validations), "levels": levels,
        "corpus_entries": len(corpus["entries"]), "corpus_fps": len(corpus_fps),
        "corpus_sources_de": corpus.get("sources_de"), "n_exams": len(plan["plan"]["exams"]),
        "corpus_hits": sum(len(o["corpus_hits"]) for o in orig), "earlier_hits": sum(len(o["earlier_hits"]) for o in orig),
        "pages_exam": pages_exam, "seeds": bp["seeds"], "seed_used": seed, "failed_seeds": len(failed),
        "commit": bp["code"]["commit"], "tectonic": tectonic, "scope_hash": bp["scope_hash"],
        "emphasis_hash": bp["emphasis_hash"], "g1_hash": bp["g1_record_hash"], "corpus_sha": bp["corpus_sha256"],
        "limitations": _limitations(resolved, emph),
        **({"history": emph["history"]} if "history" in emph else {}),
        **({"supersedes": supersedes} if supersedes else {}),
    }


def _limitations(resolved: dict[str, Any], emph: dict[str, Any] | None = None) -> list[str]:
    label = resolved["practice_target"].get("label") or resolved["practice_target"]["id"]
    if emph and "history" in emph:
        first = ("Historische Probeklausuren gehen nur als beschreibendes Profil (gefiltert auf das Übungsziel) in die "
                 "Gewichte ein; ihre Echtheit als frühere Prüfungen ist nicht bestätigt, und das Produktionsregime "
                 "des Kurses ist unverändert.")
    else:
        first = ("Zero-history: es gibt keine authentischen Klausuren; die Gewichte beschreiben nur das Übungsmaterial "
                 "des Übungsziels.")
    out = [first, f"Das Übungsziel ({label}) ist eine Übungsannahme, keine offizielle Abgrenzung."]
    if resolved.get("gaps"):
        out.append("Nicht generiert (kein unabhängiger Prüfer): " +
                   "; ".join(g.get("reason_de") or g["reason"] for g in resolved["gaps"]) + ".")
    out += ["Beweistexte sind Vorlagen; geprüft sind die Instanzbedingungen, nicht der Text.",
            "Notizen-Lesungen sind KI-gestützt und nicht vom Menschen verifiziert; sie verstärken nur begrenzt."]
    if resolved.get("format_reference"):
        out.append("Die Formatreferenz ist Übungsmaterial; ihre Aufgaben und Lösungen werden nicht verwendet.")
    return out


def build(ctx: CourseContext, blueprint_id: str, *, exe: Path, code_root: Path, dry_run: bool = False,
          source_date_epoch: int | None = None, supersedes: str | None = None,
          reason: str | None = None) -> dict[str, Any]:
    bp = bp_mod.load_blueprint(ctx, blueprint_id)
    git = bp_mod.git_state(code_root)
    if git["commit"] != bp["code"]["commit"] or git["src_dirty"]:
        raise ExamError("generator code differs from the frozen blueprint's commit (or the src tree is dirty)")
    plan = Workspace.read_json(ctx.sub("practice", "plans", f"plan_{bp['plan_hash'][:12]}.json"))
    if plan["plan_hash"] != bp["plan_hash"]:
        raise ExamError("plan does not match the blueprint")
    resolved = scope.load_resolved(ctx, bp["scope_hash"])
    drift = scope.verify_sources(ctx, resolved)
    if drift:
        raise ExamError(f"source drift since the scope was resolved: {drift[:3]}")
    try:
        design, _ = bp_mod.design_by_sha(ctx, bp["design_sha256"])
    except bp_mod.BlueprintError as e:
        raise ExamError(str(e)) from e
    emph = emphasis.compute(ctx, resolved, history=bp_mod.history_input(ctx, design))
    if emph["emphasis_hash"] != bp["emphasis_hash"]:
        raise ExamError("emphasis is not reproducible (hash differs from the blueprint)")
    run_id = resolved["lineage"]["run_id"]
    g1rec = next((r for r in g1.load_all(ctx, run_id) if r["record_hash"] == bp["g1_record_hash"]), None)
    if g1rec is None or not g1.template_unmodified(ctx, g1rec):
        raise ExamError("G1 record missing or template modified")
    corpus_path = bp_mod.corpus_path(ctx, design)
    if sha256_file(corpus_path) != bp["corpus_sha256"]:
        raise ExamError("originality corpus changed since the freeze")
    corpus = Workspace.read_yaml(corpus_path)
    corpus_fps = originality.corpus_fingerprints(corpus, [tuple(a) for a in design["alphabets"]])
    nt = notation_from(design)
    course_title = ctx.manifest().get("display_name") or ctx.course_id
    exam_no = int(bp.get("exam_number") or bp["exam_key"].replace("exam", ""))
    sup = None
    key = bp["blueprint_id"]
    line: list[dict[str, Any]] = []
    if supersedes:
        old_man = exams_dir(ctx) / supersedes / "manifest.json"
        if not old_man.is_file():
            raise ExamError(f"exam to supersede not found: {supersedes}")
        old = Workspace.read_json(old_man)
        errs = supersede_problems(old, bp_mod.load_blueprint(ctx, old["blueprint_id"]), bp, exam_no, reason,
                                  superseded(ctx))
        if errs:
            raise ExamError("; ".join(errs))
        line = supersede_chain(ctx, supersedes)
        key = rng_key(line[0])
        sup = {"exam_id": supersedes, "reason": (reason or "").strip(), "first_exam_id": line[0]["exam_id"],
               "chain_length": len(line)}
    chain_ids = {m["exam_id"] for m in line}
    earlier = earlier_fingerprints(ctx, exclude=chain_ids)
    taken = {m.get("exam_no"): m["exam_id"] for m in published(ctx)
             if m.get("blueprint_id") != bp["blueprint_id"] and m["exam_id"] not in chain_ids}
    if exam_no in taken:
        raise ExamError(f"display number {exam_no} is already used by {taken[exam_no]} (set exam_numbers in the design)")
    target_label = resolved["practice_target"].get("label") or resolved["practice_target"]["id"]
    private_terms = [ctx.course_id, *(u["source_id"] for u in resolved["units"])]
    failed: list[dict[str, Any]] = []
    for seed in bp["seeds"]:
        try:
            tasks, validations, orig = instantiate(bp, seed, nt, corpus_fps, earlier, key)
            exam_src = documents.exam_tex(course_title, exam_no, tasks, design, target_label)
            leaks = gates.tex_leaks(exam_src, tasks, documents.SOLUTION_MARKERS)
            if leaks:
                raise GenerationError(f"leak gate: {leaks[:3]}")
            sol_src = documents.solutions_tex(course_title, exam_no, tasks, validations)
            exam_pdf, exam_info = compile_pdf(exam_src, exe, source_date_epoch=source_date_epoch)
            g_exam = gates.pdf_checks(exam_pdf, required=[documents.UNOFFICIAL], forbidden=list(documents.SOLUTION_MARKERS),
                                      max_pages=MAX_PAGES["exam"], private_terms=private_terms)
            if not g_exam["ok"]:
                raise GenerationError(f"exam PDF gate: {g_exam['problems'][:3]}")
            sol_pdf, sol_info = compile_pdf(sol_src, exe, source_date_epoch=source_date_epoch)
            g_sol = gates.pdf_checks(sol_pdf, required=[documents.UNOFFICIAL, "Lösungsvorschlag"], forbidden=[],
                                     max_pages=MAX_PAGES["solutions"], private_terms=private_terms)
            if not g_sol["ok"]:
                raise GenerationError(f"solutions PDF gate: {g_sol['problems'][:3]}")
        except (GenerationError, RenderError) as e:
            failed.append({"seed": seed, "reason": str(e)[:400]})
            continue
        break
    else:
        raise ExamError(f"no declared seed passed all gates: {failed}")
    if sup:                                  # compare, never assume: same task objects as the earlier versions?
        sigs = task_signatures([t.to_dict() for t in tasks])
        for tag, m in (("first", line[0]), ("withdrawn", line[-1])):
            old_tasks = Workspace.read_json(exams_dir(ctx) / m["exam_id"] / "instances.json")["tasks"]
            sup[f"same_tasks_as_{tag}"] = task_signatures(old_tasks) == sigs
            sup[f"{tag}_seed"] = m.get("seed")
    tv = tectonic_version(exe)
    info = _report_info(ctx, bp=bp, plan=plan, resolved=resolved, emph=emph, g1rec=g1rec, tasks=tasks,
                        validations=validations, orig=orig, corpus=corpus, corpus_fps=corpus_fps, seed=seed,
                        failed=failed, pages_exam=g_exam["pages"], tectonic=tv, supersedes=sup)
    rep_src = documents.report_tex(course_title, exam_no, info)
    rep_pdf, rep_info = compile_pdf(rep_src, exe, source_date_epoch=source_date_epoch)
    spoilers = [s for t in tasks for p in t.parts for s in _answer_tokens(p.solution)]
    g_rep = gates.pdf_checks(rep_pdf, required=[documents.UNOFFICIAL], forbidden=["Lösung."], max_pages=MAX_PAGES["report"],
                             private_terms=private_terms)
    if not g_rep["ok"]:
        raise ExamError(f"report PDF gate: {g_rep['problems'][:3]}")
    if any(tok in rep_src for tok in spoilers):
        raise ExamError("report contains solution material")
    instances = {"tasks": [t.to_dict() for t in tasks]}
    core = {"blueprint_id": bp["blueprint_id"], "seed": seed, "rng_key": key,
            "instances_hash": semantic_hash(instances), "exam_tex_sha256": exam_info["tex_sha256"],
            "solutions_tex_sha256": sol_info["tex_sha256"]}
    exam_id = f"pex_{semantic_hash(core)[:12]}"
    manifest = {"schema": MANIFEST_SCHEMA[0], "version": MANIFEST_SCHEMA[1], "exam_id": exam_id, "course_id": ctx.course_id,
                "exam_key": bp["exam_key"], "exam_no": exam_no, "created_at": utcnow(), **core,
                "failed_seeds": failed, "points": sum(t.points for t in tasks), "tasks": len(tasks),
                "parts": sum(len(t.parts) for t in tasks), "levels": info["levels"],
                "families": [{"family": t.family, "version": t.family_version, "points": t.points} for t in tasks],
                "files": {}, "pages": {"exam": g_exam["pages"], "solutions": g_sol["pages"], "report": g_rep["pages"]},
                "tectonic": {"version": tv, "flags": ["--untrusted", "--only-cached"]},
                "code": bp["code"], "label": documents.UNOFFICIAL, **({"supersedes": sup} if sup else {}),
                "statement": "unofficial practice exam; practice design, not a forecast"}
    validation = {"exam_id": exam_id, "validations": validations, "originality": orig,
                  "gates": {"exam": g_exam, "solutions": g_sol, "report": g_rep, "tex_leaks": []},
                  "compile": {"exam": exam_info, "solutions": sol_info, "report": rep_info}}
    files = {"MockExam.pdf": exam_pdf, "Solutions.pdf": sol_pdf, "EvidenceReport.pdf": rep_pdf,
             "exam.tex": exam_src.encode("utf-8"), "solutions.tex": sol_src.encode("utf-8"),
             "report.tex": rep_src.encode("utf-8"),
             "instances.json": json.dumps(instances, ensure_ascii=False, indent=1, default=str).encode("utf-8")}
    manifest["files"] = {k: _sha(v) for k, v in files.items()}
    if dry_run:
        return {"manifest": manifest, "validation": validation, "files": files, "dir": None}
    out = exams_dir(ctx) / exam_id
    with ctx.ws.lock(f"exam-{ctx.course_id}", "publish practice exam"):
        if out.exists():
            raise ExamError(f"exam directory {exam_id} exists; never overwritten")
        out.mkdir(parents=True)
        for name, data in files.items():
            write_new(out / name, data)
        write_new(out / "validation.json", json.dumps(validation, ensure_ascii=False, indent=1, default=str).encode("utf-8"))
        write_new(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1, default=str).encode("utf-8"))
    return {"manifest": manifest, "validation": validation, "dir": out}


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def _answer_tokens(solution: str) -> list[str]:
    """Distinctive fragments of a solution (display-math blocks) used to keep the report spoiler-free."""
    import re
    return [m for m in re.findall(r"\\\[(.{12,}?)\\\]", solution, flags=re.S)]


def write_plan(ctx: CourseContext, plan: dict[str, Any]) -> Path:
    p = ctx.sub("practice", "plans", f"plan_{plan['plan_hash'][:12]}.json")
    if p.exists():
        old = Workspace.read_json(p)
        if old["plan_hash"] == plan["plan_hash"]:
            return p
    ctx.ws.write_immutable_json(p, plan)
    return p
