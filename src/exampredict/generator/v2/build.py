"""Build one practice exam with generator v2 (Phase 7.2/7.3) from a frozen, hash-verified prediction.

Same guarantees as the v1 build (``exampredict.generator.build``): git-ignored output under
``reports/practice_exams/<exam_id>/``, never overwritten, staged and moved into place only after every check
passed, failed builds kept in ``.failed/``; deterministic tasks and LaTeX sources for prediction + config +
style + seed. Differences: connected multi-part tasks (``v2.core``), the historical exam style
(``v2.latex2``), lecture-note traceability and per-part verification levels in the manifest. v2 renders only
with Tectonic (offline, ``--untrusted --only-cached``); there is no fallback renderer for v2.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from exampredict.config import PROJECT_ROOT
from exampredict.generator import latex
from exampredict.generator.blueprint import GenerationError
from exampredict.generator.build import (DOCS, PRACTICE_DIR, _fonts_embedded, _page_count, _page_size_mm, _sha_file,
                                         exam_id_for, previews, safe_out_dir, verify_exam)
from exampredict.generator.v2 import latex2, style
from exampredict.generator.v2.blueprint import build_tasks, exam_problems, load_config
from exampredict.generator.v2.core import LEVELS

# v1 markers plus the v2 solution vocabulary; none of them may appear in MockExam.pdf
SOLUTION_MARKERS_V2 = latex.SOLUTION_MARKERS + ("Lösung:", "Lösungsvorschlag", "Bewertungsvorschlag",
                                                "Bewertungsorientierung", "Prüfstufe", "Folgefehler")
MODES = ("prediction_faithful", "balanced", "supplemental")
ANSWER_MIN_LEN = 25      # longer answers must not occur verbatim in the exam sheet


def solution_leaks(pdf: Path) -> list[str]:
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        text = "\n".join(p.get_text() for p in doc)
    finally:
        doc.close()
    return [m for m in SOLUTION_MARKERS_V2 if m in text]


def agreement_problems(tasks: list[Any], mock: str, sol: str) -> list[str]:
    """Every part text appears in both documents, every answer in the solutions, no long answer in the exam."""
    out = []
    for t in tasks:
        for p in t.parts:
            if p.text not in mock or p.text not in sol:
                out.append(f"{t.number}{p.label} text")
            if p.answer not in sol:
                out.append(f"{t.number}{p.label} answer missing in solutions")
            if len(p.answer) > ANSWER_MIN_LEN and p.answer in mock:
                out.append(f"{t.number}{p.label} answer appears in the exam")
    return out


def render_docs(tasks: list[Any], plan: dict[str, Any], grp: dict[str, Any], record: dict[str, Any],
                payload: dict[str, Any], rankings: dict[str, Any], cfg: dict[str, Any], meta: dict[str, str],
                answer_space: bool = False) -> dict[str, str]:
    return {"MockExam": latex2.mock_exam(tasks, cfg, meta, answer_space),
            "Solutions": latex2.solutions(tasks, cfg, meta),
            "PredictionReport": latex2.prediction_report(grp, record, payload, rankings, plan, tasks, cfg, meta)}


def build(target_id: str, scenario: str, variant: str, seed: int, group_id: str | None = None,
          label: str | None = None, out_root: Path | None = None, mode: str = "prediction_faithful",
          answer_space: bool = False, groups_root: Path | None = None, versions_root: Path | None = None,
          data_dir: Path | None = None, with_previews: bool = True, config_path: Path | None = None,
          tectonic: Path | None = None) -> dict[str, Any]:
    from exampredict.predict import load_group, member

    if mode not in MODES:
        raise GenerationError(f"unknown mode {mode!r}")
    grp = load_group(target_id, group_id, versions_root, groups_root)      # hash-verified
    m = member(grp, scenario, variant)
    payload, record = m["payload"], m["record"]
    if record["status"] != "provisional" or record["workflow"] != "A":
        raise GenerationError("unexpected prediction status")
    rankings = {v: member(grp, scenario, v)["payload"]["variant_output"]["ranking"] for v in ("A", "B", "C")}
    cfg, cfg_sha = load_config(config_path)
    profile, style_sha = style.load(cfg["style"]["id"], int(cfg["style"]["version"]))
    data_dir = data_dir if data_dir is not None else PROJECT_ROOT / "data"
    tasks, plan = build_tasks(payload, cfg, seed, mode, profile, data_dir if data_dir.is_dir() else None)
    gid = grp["group"]["comparison_group"]
    exam_id = exam_id_for(gid, scenario, variant, seed, label)
    root = out_root or PRACTICE_DIR
    out = safe_out_dir(root, exam_id)
    if out.exists():
        raise GenerationError(f"practice exam {exam_id} already exists (never overwritten); use another seed or "
                              "--label")
    exe = tectonic or latex.find_tectonic()
    if exe is None:
        raise GenerationError("generator v2 needs Tectonic (no fallback renderer); see docs/practice_exams.md")
    renderer = latex.tectonic_info(exe)
    meta = {"scenario_label": latex2.SCENARIO_LABEL.get(scenario, scenario), "prediction_id": record["prediction_id"],
            "seed": str(seed), "cutoff": record["information_cutoff"], "mode": mode,
            "style": f"{cfg['style']['id']}@{cfg['style']['version']}", "style_sha": style_sha, "config_sha": cfg_sha}
    root.mkdir(parents=True, exist_ok=True)
    stage = out.parent / ".staging" / f"{exam_id}__{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    try:
        docs = render_docs(tasks, plan, grp, record, payload, rankings, cfg, meta, answer_space)
        mismatch = agreement_problems(tasks, docs["MockExam"], docs["Solutions"])
        if mismatch:
            raise GenerationError(f"question/solution agreement failed for {mismatch}")
        src_dir = stage / "sources"
        src_dir.mkdir()
        for name, tex in docs.items():
            (src_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        epoch = int(dt.datetime.fromisoformat(record["created_at"]).timestamp())
        rendered = {name: latex.render_tectonic(tex, stage / f"{name}.pdf", exe, int(cfg["render"]["timeout_seconds"]),
                                                epoch) for name, tex in docs.items()}
        leaks = solution_leaks(stage / "MockExam.pdf")
        if leaks:
            raise GenerationError(f"MockExam.pdf contains solution markers: {leaks}")
        pages = {name: _page_count(stage / f"{name}.pdf") for name in DOCS}
        if min(pages.values()) < 1:
            raise GenerationError("empty PDF")
        fonts = {n: _fonts_embedded(stage / f"{n}.pdf") for n in DOCS}
        if not all(fonts.values()):
            raise GenerationError(f"fonts not embedded: {fonts}")
        prev = {name: previews(stage / f"{name}.pdf", stage / "preview") for name in DOCS} if with_previews else {}
        parts = [p for t in tasks for p in t.parts]
        manifest = {
            "kind": "practice_exam", "exam_id": exam_id, "status": "unofficial_practice_material",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "prediction": {"comparison_group": gid, "prediction_id": record["prediction_id"],
                           "payload_sha256": record["payload_sha256"], "scenario": scenario, "variant": variant,
                           "workflow": "A", "status": record["status"],
                           "information_cutoff": record["information_cutoff"]},
            "generator": {"version": cfg["generator_version"], "config_sha256": cfg_sha, "seed": seed, "mode": mode,
                          "answer_space": answer_space,
                          "style": {"id": cfg["style"]["id"], "version": cfg["style"]["version"],
                                    "sha256": style_sha},
                          "selection_heuristic_version": cfg["selection"]["heuristic_version"]},
            "blueprint": plan,
            "tasks": [t.to_dict() for t in tasks],
            "validation": {"parts": len(parts), "compounds": len(tasks),
                           "all_passed": all(t.compound.validation.get("ok") for t in tasks),
                           "levels": {lv: sum(1 for p in parts if p.verification == lv) for lv in LEVELS},
                           "attempts": sum(t.compound.attempts for t in tasks),
                           "dependencies": sum(len(p.depends_on) for p in parts),
                           "llm_used": False, "human_verification": False},
            "checks": {"exam_level": exam_problems(tasks, cfg, scenario, plan, payload),
                       "question_solution_agreement": True, "mock_exam_solution_markers": leaks, "pages": pages,
                       "latex_safety": {n: latex.safety_problems(t) for n, t in docs.items()},
                       "fonts_embedded": fonts,
                       "page_size_mm": {n: _page_size_mm(stage / f"{n}.pdf") for n in DOCS}},
            "renderer": renderer, "rendered": rendered, "source_date_epoch": epoch,
            "files": {p.name: _sha_file(p) for p in sorted(stage.glob("*.pdf"))}
            | {f"sources/{p.name}": _sha_file(p) for p in sorted(src_dir.glob("*.tex"))},
            "previews": prev,
            "notes": ["Probeklausur ist inoffiziell; Punkte/Dauer sind Gestaltungsvorgaben",
                      "Aufgaben wurden deterministisch erzeugt und unabhängig geprüft; kein Sprachmodell beteiligt",
                      "Begründungs-/Beweistexte folgen Mustern und sind nicht formal verifiziert",
                      "Aufschrieb-Bezug nur über deduplizierte Evidenzgruppen der eingefrorenen Prognose"],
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
            (out.parent / ".staging").rmdir()
        except OSError:
            pass
    return {"exam_id": exam_id, "path": str(out), "manifest": manifest}
