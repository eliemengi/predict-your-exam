"""Practice examinations of a course model: in-memory trials for tests and declared, write-once builds.

``trial`` creates task objects in memory and writes nothing. ``build`` needs a label that the owner declared in the private
``generation.yaml`` of the course (with scope and seeds) and a committed, clean source tree; without both it refuses. Every
task passes its independent checker on a serialised copy, the originality test and the TeX and PDF gates."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from exampredict.capabilities import libraries
from exampredict.capabilities.tasks import GenerationError, Notation, TaskInstance, rng_for
from exampredict.config import PROJECT_ROOT
from exampredict.course.practice import blueprint, documents, gates
from exampredict.course.practice.exam import _roundtrip, notation_from
from exampredict.course.practice.texdoc import RenderError, compile_pdf
from exampredict.coursemodel import planner as P
from exampredict.studyscope import ResolvedScope

MAX_PAGES = {"exam": 24, "solutions": 40}
_LABEL = re.compile(r"[a-z][a-z0-9_-]{1,24}")


class ExamRefused(RuntimeError):
    pass


def load_generation(store: Path) -> dict[str, Any]:
    p = store / "generation.yaml"
    if not p.is_file():
        raise ExamRefused("the course store has no generation.yaml")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k in ("course_title", "unit_of_method", "structure", "alphabets"):
        if k not in cfg:
            raise ExamRefused(f"generation.yaml: {k} is missing")
    return cfg


def library(cfg: dict[str, Any]) -> Any:
    """Registry of task families that the course names (default: the first one)."""
    try:
        return libraries.load(cfg.get("families"))
    except ValueError as e:
        raise ExamRefused(f"generation.yaml: {e}") from e


def corpus_fingerprints(store: Path, cfg: dict[str, Any]) -> dict[Any, str]:
    """Known tasks (private structured objects) -> entry id. Files lie in the course store or in the project."""
    out: dict[Any, str] = {}
    lib = library(cfg)
    for rel in cfg.get("originality") or []:
        p = next((q for q in ((store / rel).resolve(), (PROJECT_ROOT / rel).resolve())
                  if q.is_file() and (q.is_relative_to(store.resolve()) or q.is_relative_to(PROJECT_ROOT))), None)
        if p is None:
            raise ExamRefused(f"originality corpus not found: {rel}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        for f, i in lib.corpus_entries(raw, [tuple(a) for a in cfg["alphabets"]]).items():
            out.setdefault(f, i)
    return out


def instantiate(plan: P.Plan, seed: int, nt: Notation, known: dict[Any, str], key: str,
                X: Any = libraries.load()) -> tuple[list[TaskInstance], list[dict[str, Any]]]:
    tasks, records, seen = [], [], dict(known)
    for i, (name, pts) in enumerate(plan.families):
        fam = X.ALL[name]
        ti = _roundtrip(fam.build(rng_for(seed, key, name, str(i)), {"points": pts}, nt, set(seen)))
        rec = fam.check(ti)
        if ti.points != pts or not rec["ok"] or rec["level"] not in X.ADMISSIBLE or rec["level"] != fam.level:
            raise GenerationError(f"{name}: validation failed {[c['check'] for c in rec['checks'] if not c.get('ok')][:3]}")
        fps = X.fingerprints(name, ti.semantic)
        if hits := sorted({seen[f] for f in fps if f in seen}):
            raise GenerationError(f"{name}: known task {hits[:3]}")
        seen |= {f: f"this paper, task {i + 1}" for f in fps}
        if name in plan.preparation:
            ti.intro = r"\emph{(Vorbereitungsaufgabe: Dieser Stoff wurde in der Vorlesung noch nicht behandelt.)} " + ti.intro
        tasks.append(ti)
        records.append(rec)
    return tasks, records


def trial(scope: ResolvedScope, model: dict[str, Any], cfg: dict[str, Any], known: dict[Any, str], seed: int, key: str = "trial",
          avoid: frozenset[frozenset[str]] = frozenset()) -> tuple[P.Plan, list[TaskInstance], list[dict[str, Any]]]:
    """Task objects in memory; nothing is written. The next attempt re-plans, a failed task is never replaced silently."""
    errors, allowed = [], {*scope.topics, *scope.preview_topics}
    X = library(cfg)
    reg, prep = P.usable(scope, cfg["unit_of_method"], X)
    allowed &= {cfg["unit_of_method"][m] for f in reg + prep for m in X.ALL[f].methods}
    formats = {"of_method": cfg["format_of_method"], "shares": model["task_families"]["expected_shares"],
               "occurrence": model["task_families"]["occurrence"]} if cfg.get("format_of_method") else None
    for attempt in range(6):
        rng = rng_for(seed, key, "plan", str(attempt))
        shares = P.draw(model["expected_shares"], model["occurrence"], allowed, rng)
        only = P.admit(reg + prep, cfg["unit_of_method"], shares, model["occurrence"], formats, rng, X) if formats else None
        pl = P.plan(scope, shares, cfg["unit_of_method"], cfg["structure"], rng, avoid=avoid, formats=formats, only=only, lib=X)
        try:
            tasks, records = instantiate(pl, seed, notation_from(cfg), known, f"{key}/{attempt}", X)
            sources(cfg, scope, tasks, records, 1)               # leak gate: one task may state what another one asks for
            return pl, tasks, records
        except GenerationError as e:
            errors.append(str(e))
    raise GenerationError(f"no valid paper for seed {seed}: {errors}")


def sources(cfg: dict[str, Any], scope: ResolvedScope, tasks: list[TaskInstance], records: list[dict[str, Any]], number: int
            ) -> tuple[str, str]:
    design = {"layout": "compact", "suggested_minutes": cfg["structure"].get("minutes")}
    exam = documents.exam_tex(cfg["course_title"], number, tasks, design, scope.label_de)
    if leaks := gates.tex_leaks(exam, tasks, documents.SOLUTION_MARKERS):
        raise GenerationError(f"leak gate: {leaks[:3]}")
    return exam, documents.solutions_tex(cfg["course_title"], number, tasks, records)


def render(exam: str, solutions: str, exe: Path, private: tuple[str, ...] = ()) -> tuple[bytes, bytes]:
    out = []
    for kind, src, need, bad in (("exam", exam, [documents.UNOFFICIAL], list(documents.SOLUTION_MARKERS)),
                                 ("solutions", solutions, [documents.UNOFFICIAL, "Lösungsvorschlag"], [])):
        pdf, _ = compile_pdf(src, exe, source_date_epoch=0)
        g = gates.pdf_checks(pdf, required=need, forbidden=bad, max_pages=MAX_PAGES[kind], private_terms=list(private))
        if not g["ok"]:
            raise GenerationError(f"{kind} PDF gate: {g['problems'][:3]}")
        out.append(pdf)
    return out[0], out[1]


def declared(cfg: dict[str, Any], label: str) -> dict[str, Any]:
    d = (cfg.get("exams") or {}).get(label)
    if not _LABEL.fullmatch(label) or not d or d.get("declared_by") != "owner" or not d.get("declared_on") or not d.get("seeds"):
        raise ExamRefused(f"no examination {label!r} was declared by the owner in generation.yaml (scope, seeds, declared_by, declared_on)")
    return d


def build(store: Path, label: str, scope: ResolvedScope, model: dict[str, Any], exe: Path, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    cfg = load_generation(store)
    d = declared(cfg, label)
    out = store / "exams" / label
    if out.exists():
        raise ExamRefused(f"{label} exists already; examinations are never overwritten")
    git = blueprint.git_state(root)
    if git["src_dirty"]:
        raise ExamRefused("the source tree has uncommitted changes")
    X, known, sets = library(cfg), corpus_fingerprints(store, cfg), set()
    for p in sorted((store / "exams").glob("*/instances.json")):
        old = json.loads(p.read_text(encoding="utf-8"))["tasks"]
        sets.add(frozenset(t["family"] for t in old))
        for t in old:
            known |= {f: p.parent.name for f in X.fingerprints(t["family"], t["semantic"])}
    failed = []
    for seed in d["seeds"]:
        try:
            pl, tasks, recs = trial(scope, model["body"], cfg, known, int(seed), label, frozenset(sets))
            exam, sol = sources(cfg, scope, tasks, recs, int(d.get("number", len(sets) + 1)))
            pdf, spdf = render(exam, sol, exe, (store.name,))
            break
        except (GenerationError, RenderError, P.PlanError) as e:
            failed.append({"seed": seed, "reason": str(e)[:300]})
    else:
        raise GenerationError(f"no declared seed passed every gate: {failed}")
    man = {"label": label, "kind": "practice_exam", "notice": "Inoffizielle Probeklausur; no forecast", "seed": seed, "failed_seeds": failed,
           "commit": git["commit"], "model_id": model["model_id"], "scope": scope.to_dict(), "plan": pl.to_dict(),
           "validation": [{"family": t.family, "level": r["level"], "checks": len(r["checks"])} for t, r in zip(tasks, recs)]}
    out.mkdir(parents=True)
    for name, blob in (("exam.pdf", pdf), ("solutions.pdf", spdf), ("exam.tex", exam.encode()), ("solutions.tex", sol.encode()),
                       ("instances.json", json.dumps({"tasks": [t.to_dict() for t in tasks]}, ensure_ascii=False).encode()),
                       ("manifest.json", json.dumps(man, indent=1, ensure_ascii=False).encode())):
        with (out / name).open("xb") as fh:
            fh.write(blob)
    return man


def self_test(scope: ResolvedScope, model: dict[str, Any], cfg: dict[str, Any], known: dict[Any, str], seeds: range) -> dict[str, Any]:
    """How reliably does the pipeline deliver a valid paper for this scope? In memory; reports counts, no task content."""
    ok, bad, fams, tv, n = 0, [], {}, [], 0
    for s in seeds:
        n += 1
        try:
            pl, _, _ = trial(scope, model, cfg, known, s, "self-test")
        except (GenerationError, P.PlanError) as e:
            bad.append({"seed": s, "reason": str(e)[:200]})
            continue
        ok += 1
        tv.append(pl.tvd)
        for f, _ in pl.families:
            fams[f] = fams.get(f, 0) + 1
    return {"seeds": n, "valid": ok, "failed": bad, "families": dict(sorted(fams.items(), key=lambda x: -x[1])),
            "tvd": {"mean": round(sum(tv) / len(tv), 4), "max": round(max(tv), 4)} if tv else None}


__all__ = ["ExamRefused", "build", "corpus_fingerprints", "declared", "library", "load_generation", "render", "self_test", "sources", "trial"]
