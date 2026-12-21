"""Build one practice exam from a frozen, hash-verified prediction (Phase 7.1).

Output (git-ignored): ``reports/practice_exams/<exam_id>/`` with MockExam.pdf, Solutions.pdf,
PredictionReport.pdf, the LaTeX sources, manifest.json and page previews. An exam directory is
never overwritten: everything is built in ``.staging/`` and moved into place only after every
check passed; a failed build is moved to ``.failed/`` for inspection. The same prediction + config
+ seed reproduces the same tasks and LaTeX sources.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from exampredict.config import PROJECT_ROOT
from exampredict.generator import latex
from exampredict.generator.blueprint import GenerationError, build_tasks, exam_problems, load_config

PRACTICE_DIR = PROJECT_ROOT / "reports" / "practice_exams"
_EXAM_ID = re.compile(r"^[a-z0-9_]{3,120}$")
SCENARIO_LABEL = {"la_covered_only": "Annahme: LA nur Vektorraum-Einführung",
                  "la_excluded": "Annahme: ohne Lineare Algebra"}
DOCS = ("MockExam", "Solutions", "PredictionReport")


def exam_id_for(group_id: str, scenario: str, variant: str, seed: int, label: str | None = None) -> str:
    num = group_id.split("__")[1]
    return f"{label + '_' if label else ''}{num}_{scenario}_{variant.lower()}_s{seed}"


def safe_out_dir(root: Path, exam_id: str) -> Path:
    if not _EXAM_ID.match(exam_id):
        raise GenerationError(f"invalid exam id {exam_id!r}")
    root = root.resolve()
    out = (root / exam_id).resolve()
    if out.parent != root:
        raise GenerationError("output path escapes the practice-exam directory")
    return out


def previews(pdf: Path, out_dir: Path, dpi: int = 70) -> list[str]:
    import pymupdf

    out_dir.mkdir(exist_ok=True)
    names = []
    doc = pymupdf.open(pdf)
    try:
        for i, page in enumerate(doc):
            name = f"{pdf.stem}_p{i + 1}.png"
            page.get_pixmap(dpi=dpi).save(str(out_dir / name))
            names.append(name)
    finally:
        doc.close()
    return names


def _page_count(pdf: Path) -> int:
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        return doc.page_count
    finally:
        doc.close()


def _fonts_embedded(pdf: Path) -> bool:
    """True if every font used in the PDF is embedded (PyMuPDF reports a non-empty file extension)."""
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        fonts = {f[:4] for page in doc for f in page.get_fonts(full=True)}
        return bool(fonts) and all(ext not in ("n/a", "") for _, ext, _, _ in fonts)
    finally:
        doc.close()


def _page_size_mm(pdf: Path) -> list[float]:
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        sizes = {(round(p.rect.width * 25.4 / 72), round(p.rect.height * 25.4 / 72)) for p in doc}
    finally:
        doc.close()
    if len(sizes) != 1:
        raise GenerationError(f"mixed page sizes {sizes}")
    return list(sizes.pop())


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def list_exams(root: Path | None = None) -> list[dict[str, Any]]:
    root = root or PRACTICE_DIR
    out = []
    for d in sorted(root.glob("*/manifest.json")) if root.is_dir() else []:
        m = json.loads(d.read_text(encoding="utf-8"))
        out.append({"exam_id": m["exam_id"], "path": str(d.parent), "prediction_id": m["prediction"]["prediction_id"],
                    "seed": m["generator"]["seed"], "generator": m["generator"]["version"], "points": sum(t["points"] for t in m["tasks"]),
                    "renderer": (m.get("renderer") or {}).get("engine"), "created_at": m["created_at"]})
    return out


def verify_exam(path: Path) -> list[str]:
    """Recompute file hashes recorded in an exam manifest; returns problems (empty = intact)."""
    m = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    probs = []
    for name, sha in m["files"].items():
        f = path / name
        if not f.is_file():
            probs.append(f"missing {name}")
        elif _sha_file(f) != sha:
            probs.append(f"hash mismatch {name}")
    return probs


def _render(name: str, tex: str, tasks: list[Any], cfg: dict[str, Any], meta: dict[str, str], group: dict[str, Any],
            pdf: Path, exe: Path | None, epoch: int) -> dict[str, Any]:
    if exe is not None:
        return latex.render_tectonic(tex, pdf, exe, int(cfg["render"]["timeout_seconds"]), epoch)
    if name == "PredictionReport":
        from exampredict.predict_report import report_markdown

        blocks = latex.markdown_blocks(report_markdown(group))
    else:
        blocks = latex.exam_blocks(tasks, cfg, solutions_mode=(name == "Solutions"), meta=meta)
    return latex.render_fallback(blocks, pdf, name)


def build(target_id: str, scenario: str, variant: str, seed: int, group_id: str | None = None,
          label: str | None = None, out_root: Path | None = None, engine: str = "auto",
          groups_root: Path | None = None, versions_root: Path | None = None,
          with_previews: bool = True) -> dict[str, Any]:
    from exampredict.predict import load_group, member

    if engine not in ("auto", "tectonic", "fallback"):
        raise GenerationError(f"unknown engine {engine!r}")
    grp = load_group(target_id, group_id, versions_root, groups_root)      # hash-verified
    m = member(grp, scenario, variant)
    payload, record = m["payload"], m["record"]
    if record["status"] != "provisional" or record["workflow"] != "A":
        raise GenerationError("unexpected prediction status")
    cfg, cfg_sha = load_config()
    tasks, plan = build_tasks(payload, cfg, seed)
    if not all(s.validation.get("ok") for t in tasks for s in t.subtasks):
        raise GenerationError("a sub-task failed independent validation")     # build_tasks never returns one
    gid = grp["group"]["comparison_group"]
    exam_id = exam_id_for(gid, scenario, variant, seed, label)
    root = (out_root or PRACTICE_DIR)
    out = safe_out_dir(root, exam_id)
    if out.exists():
        raise GenerationError(f"practice exam {exam_id} already exists (never overwritten); use another seed or "
                              "--label")
    exe = latex.find_tectonic() if engine in ("auto", "tectonic") else None
    if engine == "tectonic" and exe is None:
        raise GenerationError("tectonic not found")
    renderer = latex.tectonic_info(exe) if exe is not None else {"engine": "pymupdf_fallback"}
    stage = out.parent / ".staging" / f"{exam_id}__{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    try:
        meta = {"scenario_label": SCENARIO_LABEL.get(scenario, scenario), "prediction_id": record["prediction_id"],
                "seed": str(seed)}
        docs = {"MockExam": latex.mock_exam(tasks, cfg, meta), "Solutions": latex.solutions(tasks, cfg, meta),
                "PredictionReport": latex.prediction_report(grp, scenario, variant, plan, tasks, cfg)}
        mismatch = [f"{t.number}/{s.kind}" for t in tasks for s in t.subtasks
                    if s.text not in docs["MockExam"] or s.text not in docs["Solutions"]
                    or s.answer not in docs["Solutions"] or s.answer in docs["MockExam"]]
        if mismatch:
            raise GenerationError(f"question/solution agreement failed for {mismatch}")
        src_dir = stage / "sources"
        src_dir.mkdir()
        for name, tex in docs.items():
            (src_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        epoch = int(dt.datetime.fromisoformat(record["created_at"]).timestamp())
        rendered = {name: _render(name, tex, tasks, cfg, meta, grp, stage / f"{name}.pdf", exe, epoch)
                    for name, tex in docs.items()}
        leaks = latex.solution_leaks(stage / "MockExam.pdf")
        if leaks:
            raise GenerationError(f"MockExam.pdf contains solution markers: {leaks}")
        pages = {name: _page_count(stage / f"{name}.pdf") for name in DOCS}
        if min(pages.values()) < 1:
            raise GenerationError("empty PDF")
        prev = {name: previews(stage / f"{name}.pdf", stage / "preview") for name in DOCS} if with_previews else {}
        manifest = {
            "kind": "practice_exam", "exam_id": exam_id, "status": "unofficial_practice_material",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "prediction": {"comparison_group": gid, "prediction_id": record["prediction_id"],
                           "payload_sha256": record["payload_sha256"], "scenario": scenario, "variant": variant,
                           "workflow": "A", "status": record["status"],
                           "information_cutoff": record["information_cutoff"]},
            "generator": {"version": cfg["generator_version"], "config_sha256": cfg_sha, "seed": seed},
            "blueprint": plan,
            "tasks": [t.to_dict() for t in tasks],
            "validation": {"subtasks": sum(len(t.subtasks) for t in tasks),
                           "all_passed": all(s.validation.get("ok") for t in tasks for s in t.subtasks),
                           "levels": sorted({s.validation["level"] for t in tasks for s in t.subtasks}),
                           "retries": sum(s.attempts - 1 for t in tasks for s in t.subtasks),
                           "llm_used": False},
            "checks": {"exam_level": exam_problems(tasks, cfg, scenario, plan["points"]),
                       "question_solution_agreement": True, "mock_exam_solution_markers": leaks, "pages": pages,
                       "latex_safety": {n: latex.safety_problems(t) for n, t in docs.items()},
                       "fonts_embedded": {n: _fonts_embedded(stage / f"{n}.pdf") for n in DOCS},
                       "page_size_mm": {n: _page_size_mm(stage / f"{n}.pdf") for n in DOCS}},
            "renderer": renderer, "rendered": rendered, "source_date_epoch": epoch,
            "files": {p.name: _sha_file(p) for p in sorted(stage.glob("*.pdf"))}
            | {f"sources/{p.name}": _sha_file(p) for p in sorted(src_dir.glob("*.tex"))},
            "previews": prev,
            "notes": ["Probeklausur ist inoffiziell; Punkte/Dauer sind Gestaltungsvorgaben",
                      "Aufgaben wurden deterministisch erzeugt und unabhängig geprüft; kein Sprachmodell beteiligt"],
        }
        with (stage / "manifest.json").open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
        if verify_exam(stage):
            raise GenerationError("manifest verification failed")
        if out.exists():
            raise GenerationError(f"practice exam {exam_id} appeared concurrently")
        stage.rename(out)
    except BaseException:
        failed = out.parent / ".failed" / f"{exam_id}__{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
        failed.parent.mkdir(parents=True, exist_ok=True)
        if stage.exists():
            shutil.move(str(stage), str(failed))
        raise
    finally:
        try:
            (out.parent / ".staging").rmdir()            # only if empty
        except OSError:
            pass
    return {"exam_id": exam_id, "path": str(out), "manifest": manifest}
