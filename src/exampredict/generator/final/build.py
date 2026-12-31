"""Assembly, gates and publication of a final-exam practice paper.

A *final* build uses only a label, seed and scope declared in the configuration and needs committed, unchanged code
and configuration. A *development* build takes any other seed, writes to a directory given by the caller and marks the
paper as a draft. Published papers are immutable; a failed build publishes nothing."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import PROJECT_ROOT
from exampredict.finalexam import labels as L
from exampredict.finalexam.corpus import ROOT as DATA_ROOT
from exampredict.finalexam.corpus import load_corpus
from exampredict.generator import latex
from exampredict.generator.build import _fonts_embedded, _page_count, _page_size_mm
from exampredict.generator.final import planner, render
from exampredict.generator.final.checks import validate
from exampredict.generator.final.core import FinalTask, GenerationError, make
from exampredict.generator.final.originality import Index
from exampredict.generator.model import rng_for, sub_seed
from exampredict.studyscope import ResolvedScope, ScopeRequest, latest_version, load_catalogue, resolve

OUT_ROOT = PROJECT_ROOT / "reports" / "final_exams"
CODE_PATHS = ("src", "config", "pyproject.toml")
LEAK_MARKERS = ("Lösungen zur", "Punktevergabe", "Richtig ist", "Zur Zusammenstellung", "P.: ")


def uncommitted() -> list[str]:
    """Changed or untracked files below the code and configuration paths."""
    res = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise GenerationError("git status failed; the origin of the code cannot be recorded")
    return [ln[3:] for ln in res.stdout.splitlines()]


def _head() -> str | None:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30,
                         check=False)
    return res.stdout.strip() or None


def historical_profile(cfg: dict[str, Any], data_root: Path | None = None) -> dict[str, Any]:
    """Mean point share per planning unit of the finals of the present course, with the evidence it rests on."""
    root = data_root or DATA_ROOT
    p = cfg["profile"]
    f = root / "backtests" / p["backtest_run"] / "result.json"
    if not f.is_file():
        raise GenerationError(f"backtest {p['backtest_run']} is missing; run `exampredict final backtest`")
    bt = json.loads(f.read_text(encoding="utf-8"))
    if bt["selection"]["chosen"] != p["method"] or p["method"] != "B5-mean@current":
        raise GenerationError("the configured method is not the one chosen by the backtest")
    proto = yaml.safe_load((PROJECT_ROOT / f"config/evaluation/final_exam_backtest_v{int(bt['protocol']['version'])}.yaml")
                           .read_text(encoding="utf-8"))
    units, prop = L.load_units(), L.load_proposals(root / "labels" / bt["labels"]["file"])
    if prop["sha256"] != bt["labels"]["sha256"] or units.sha256 != bt["units"]["sha256"]:
        raise GenerationError("labels or planning units changed since the backtest")
    table, _ = L.build_table(load_corpus(bt["corpus_id"], root), prop, units, proto["current_eras"])
    n = len(table.exams)
    return {"shares": {u: sum(e.share[u] for e in table.exams) / n for u in units.names}, "names": units.names,
            "n_finals": n, "exams": [e.exam_key for e in table.exams], "backtest": bt["run_id"],
            "corpus_id": bt["corpus_id"], "label_status": prop["status"]}


def assemble(cfg: dict[str, Any], scope: ResolvedScope, profile: dict[str, float], seed: int, index: Index
             ) -> tuple[list[FinalTask], planner.Plan, list[dict[str, Any]]]:
    pl = planner.plan(scope, profile, cfg, rng_for(seed, "plan"))
    tasks, log = [], []
    for i, form in enumerate(pl.forms, 1):
        for draw in range(int(cfg["planner"]["max_draws"])):
            t = make(form, rng_for(seed, form.id, draw))
            problems = validate(t)
            if problems:                                  # a defect of the generator, never a reason to draw again
                raise GenerationError(f"validation failed: {problems}")
            hits = [h for o in t.objects for h in index.hits(o)]
            if not hits:
                break
        else:
            raise GenerationError(f"{form.id}: every draw reuses known numbers")
        t.number = i
        tasks.append(t)
        log.append({"form": form.id, "draws": draw + 1, "seed": sub_seed(seed, form.id, draw)})
    return tasks, pl, log


def _text(pdf: Path) -> str:
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        return unicodedata.normalize("NFKC", "\n".join(p.get_text() for p in doc))   # resolves ligatures
    finally:
        doc.close()


def gates(cfg: dict[str, Any], scope: ResolvedScope, tasks: list[FinalTask], pl: planner.Plan, exam_pdf: Path,
          sol_pdf: Path) -> dict[str, list[str]]:
    """Gate -> problems. Every gate runs on the finished objects or on the PDF, not on the plan."""
    fmt = cfg["format"]
    out: dict[str, list[str]] = {k: [] for k in ("mathematics", "points", "scope", "layout", "leaks")}
    out["mathematics"] = [p for t in tasks for p in validate(t)]
    if sum(t.points for t in tasks) != pl.points or (pl.points != fmt["total_points"]
                                                     and scope.kind != "practice_selection"):
        out["points"].append("total differs from the format")
    for t, f in zip(tasks, pl.forms):
        if t.unit_points() != f.units:
            out["points"].append(f"task {t.number}: points per topic differ")
        ok = scope.allows_task(f.requires, f.units) or (scope.allows_preview(f.requires) and f.id in pl.preview)
        if not ok:
            out["scope"].append(f"task {t.number} uses concepts outside the scope")
    ex, sol = _text(exam_pdf), _text(sol_pdf)
    for pdf in (exam_pdf, sol_pdf):
        if not _fonts_embedded(pdf):
            out["layout"].append(f"{pdf.name}: font not embedded")
        if _page_size_mm(pdf) != [210, 297]:
            out["layout"].append(f"{pdf.name}: not A4")
    if _page_count(exam_pdf) > fmt["max_exam_pages"]:
        out["layout"].append(f"exam has {_page_count(exam_pdf)} pages")
    for t in tasks:
        for name, txt in (("exam", ex), ("solutions", sol)):
            if f"Aufgabe {t.number}: " not in txt:
                out["layout"].append(f"{name}: heading of task {t.number} missing")
    if re.sub(r"\s+", " ", scope.label_de) not in re.sub(r"\s+", " ", ex) or render.DISCLAIMER not in ex:
        out["scope"].append("scope label or disclaimer missing on the exam")
    out["leaks"] = [m for m in LEAK_MARKERS if m in ex]
    return out


def build(label: str | None = None, *, dev_seed: int | None = None, dev_scope: dict[str, Any] | None = None,
          out_root: Path | None = None, data_root: Path | None = None, config_path: Path | None = None) -> dict[str, Any]:
    cfg, cfg_sha = planner.load_config(config_path)
    dev = dev_seed is not None
    declared = {e["label"]: e for e in cfg["final_exams"]}
    if dev:
        if label is not None:
            raise GenerationError("a development build has no label")
        if out_root is None:
            raise GenerationError("a development build needs an explicit output directory")
        if dev_seed in {int(e["seed"]) for e in declared.values()}:
            raise GenerationError("this seed is reserved for a declared final exam")
        seed, request, exam_id = dev_seed, dev_scope or cfg["default_scope"], f"dev_s{dev_seed}"
    else:
        if label not in declared:
            raise GenerationError(f"{label!r} is not declared in the configuration; declared: {sorted(declared)}")
        dirty = uncommitted()
        if dirty:
            raise GenerationError(f"{len(dirty)} uncommitted file(s) under {', '.join(CODE_PATHS)}; commit first "
                                  f"(e.g. {dirty[0]})")
        seed, request = int(declared[label]["seed"]), declared[label]["scope"]
        exam_id = f"{label}_s{seed}"
    root = out_root or OUT_ROOT
    out = root / exam_id
    if out.exists():
        raise GenerationError(f"{exam_id} already exists and is never overwritten")
    target = yaml.safe_load((PROJECT_ROOT / cfg["target"]).read_text(encoding="utf-8"))
    scope = resolve(load_catalogue(latest_version(PROJECT_ROOT / target["scope"]["catalogue"])),
                    ScopeRequest.from_dict(request))
    hist = historical_profile(cfg, data_root)
    ipath = (data_root or DATA_ROOT) / "numbers" / f"{hist['corpus_id']}.json"
    if not ipath.is_file():
        raise GenerationError("originality index missing; run `exampredict final intake`")
    index = Index.load(ipath)
    for m in sorted(root.glob("*/manifest.json")):
        for t in json.loads(m.read_text(encoding="utf-8"))["tasks"]:
            index.add_exam(m.parent.name, t["objects"])
    tasks, pl, log = assemble(cfg, scope, hist["shares"], seed, index)
    limits = list(scope.limitations_de)
    if pl.uncovered:
        limits.append("Ohne Aufgabentyp im Generator: " + ", ".join(hist["names"][u] for u in pl.uncovered) + ".")
    minutes = cfg["format"]["minutes"]
    if pl.points != cfg["format"]["total_points"]:
        minutes = round(minutes * pl.points / cfg["format"]["total_points"])
        limits.insert(0, f"Kurzübung: Für den gewählten Stoff gibt es Aufgaben im Umfang von {pl.points} statt "
                         f"{cfg['format']['total_points']} Punkten; es wird nicht aufgefüllt.")
    meta = {"label": exam_id + (" (Entwurf)" if dev else ""), "semester": target["semester"], "scope_label": scope.label_de,
            "minutes": minutes, "points": pl.points, "aids": cfg["format"]["aids"],
            "limitations": limits, "unit_names": hist["names"], "profile": hist["shares"], "target": pl.target,
            "achieved": pl.achieved, "n_finals": hist["n_finals"]}
    exe = latex.find_tectonic()
    if exe is None:
        raise GenerationError("Tectonic not found (set EXAMPREDICT_TECTONIC)")
    created = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    stage = root / ".staging" / f"{exam_id}__{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    try:
        docs = {"Exam": render.exam(tasks, meta, pl.preview), "Solutions": render.solutions(tasks, meta, pl.preview)}
        info = {}
        for name, tex in docs.items():
            (stage / f"{name}.tex").write_text(tex, encoding="utf-8", newline="\n")
            info[name] = latex.render_tectonic(tex, stage / f"{name}.pdf", exe, int(cfg["render"]["timeout_seconds"]),
                                               int(created.timestamp()))
        res = gates(cfg, scope, tasks, pl, stage / "Exam.pdf", stage / "Solutions.pdf")
        if any(res.values()):
            raise GenerationError(f"gates failed: { {k: v for k, v in res.items() if v} }")
        files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(stage.iterdir())}
        manifest = {"exam_id": exam_id, "kind": "final_exam_practice", "development": dev, "created_at": created.isoformat(),
                    "notice": f"{render.DISCLAIMER}; not a forecast", "generator": {
                        "id": cfg["generator_id"], "version": cfg["version"], "config_sha256": cfg_sha, "seed": seed,
                        "commit": _head(), "uncommitted_files": len(uncommitted())},
                    "scope": {**scope.to_dict(), "sha256": scope.sha256}, "profile": hist, "plan": pl.to_dict(),
                    "draws": log, "tasks": [t.to_dict() for t in tasks], "gates": {k: "pass" for k in res},
                    "limitations": limits, "render": info, "files": files}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        parent = root / ".staging"
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    return {**manifest, "path": str(out)}


def list_exams(root: Path | None = None) -> list[dict[str, Any]]:
    out = []
    for m in sorted((root or OUT_ROOT).glob("*/manifest.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        bad = [n for n, h in d["files"].items() if not (m.parent / n).is_file()
               or hashlib.sha256((m.parent / n).read_bytes()).hexdigest() != h]
        out.append({"exam_id": d["exam_id"], "created_at": d["created_at"], "scope": d["scope"]["label_de"], "intact": not bad})
    return out
