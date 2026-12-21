"""Build one practice exam with generator v3 (Phase 7.5) from a frozen, hash-verified prediction.

Guarantees (inherited from v1/v2, see ``exampredict.generator.build``): git-ignored output under
``reports/practice_exams/<exam_id>/``, never overwritten, everything staged and moved into place only after every
gate passed, failed builds kept in ``.failed/``; Tectonic offline only (``--untrusted --only-cached``), LaTeX
safety scan, missing-glyph and overfull-box rejection, embedded fonts, manifest with file hashes.

v3 sequence: plan + assemble (``planner``) -> pre-render gates (``gates``: math, marking, scope, budget, workload,
notation, grammar, originality) -> MockExam render + layout gates (``layout``) with the profile's overflow policy
(permitted typographic resolutions only, in order, each re-checked; otherwise the build fails) -> Solutions with
the same resolutions -> question/solution agreement and leak checks -> profile-consumption check (every
operational style field was read) -> PredictionReport with all gate results -> manifest -> atomic publish."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from exampredict.generator import latex
from exampredict.generator.build import (DOCS, PRACTICE_DIR, _fonts_embedded, _page_count, _page_size_mm, _sha_file,
                                         exam_id_for, previews, safe_out_dir, verify_exam)
from exampredict.generator.v3 import gates, layout, planner, render
from exampredict.generator.v3 import profile as profile_mod
from exampredict.generator.v3.model import LEVELS, GenerationError, MainTask

SOLUTION_MARKERS_V3 = latex.SOLUTION_MARKERS + ("Lösung:", "Lösungsvorschlag", "Bewertungsvorschlag", "Prüfstufe",
                                                "Folgefehler", "Korrigierter Beweis", "fehlerhaft:")
ANSWER_MIN_LEN = 25         # longer answers must not occur verbatim in the exam sheet


def pdf_text(pdf: Path) -> str:
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        return layout.clean("\n".join(p.get_text() for p in doc))
    finally:
        doc.close()


def agreement_problems(tasks: list[MainTask], mock: str, sol: str, res: tuple[str, ...]) -> list[str]:
    """Same task texts in exam and solutions, every answer in the solutions, no answer, true/false justification
    or proof-defect reason in the exam source."""
    out = []
    for t in tasks:
        if t.intro and render.transform(t.intro, res) not in mock:
            out.append(f"task {t.number}: intro missing in the exam")
        for i in t.items:
            txt = render.transform(i.text, res) if t.role == "compact_tasks" else i.text
            if txt not in mock or txt not in sol:
                out.append(f"{t.number}{i.label}: text differs between exam and solutions")
            if t.role != "true_false" and i.answer not in sol:
                out.append(f"{t.number}{i.label}: answer missing in the solutions")
            if len(i.answer) > ANSWER_MIN_LEN and i.answer in mock:
                out.append(f"{t.number}{i.label}: answer appears in the exam")
        if t.role == "true_false":
            for i in t.items:
                just = i.answer.partition(":")[2].strip()
                if just not in sol:
                    out.append(f"{t.number}{i.label}: justification missing in the solutions")
                if just in mock:
                    out.append(f"{t.number}{i.label}: justification appears in the exam")
        if t.role == "proof_critique":
            for s in t.data["proof"]["steps"]:
                if s["reason"] and s["reason"] in mock:
                    out.append(f"{t.number}: defect reason of step {s['id']} appears in the exam")
                if s["text"] not in mock or s["text"] not in sol:
                    out.append(f"{t.number}: proof step {s['id']} differs between exam and solutions")
    return out


def solution_leaks(pdf: Path) -> list[str]:
    text = pdf_text(pdf)
    return [m for m in SOLUTION_MARKERS_V3 if m in text]


def render_exam(tasks: list[MainTask], page_plan: list[dict[str, Any]], cfg: dict[str, Any], P: Any, stage: Path,
                exe: Path, epoch: int) -> tuple[str, tuple[str, ...], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """MockExam with the overflow policy of the style profile: first without resolution, then cumulatively with
    each permitted resolution in its declared order (page 2 only, typographic only), each attempt fully re-checked
    by the layout gates. Any non-capacity failure, or a capacity failure after the last permitted resolution, fails
    the build (nothing is moved, shrunk, dropped or re-pointed)."""
    if P.get("overflow_policy.action") != "fail":
        raise GenerationError("unsupported overflow policy")
    permitted = list(P.get("overflow_policy.permitted_resolutions"))
    heads = {t.number: render.heading_text(t, P) for t in tasks}
    attempts: list[dict[str, Any]] = []
    tries = [tuple(permitted[:k]) for k in range(len(permitted) + 1)]
    adir = stage / "layout_attempts"
    adir.mkdir()
    for k, res in enumerate(tries):
        tex = render.mock_exam(tasks, page_plan, cfg, P, res)
        pdf = adir / f"MockExam_{k}.pdf"
        info = latex.render_tectonic(tex, pdf, exe, int(cfg["render"]["timeout_seconds"]), epoch)
        lg = layout.gates(pdf, tasks, page_plan, P, heads)
        probs = [p for g in lg.values() for p in g["problems"]]
        attempts.append({"resolutions": list(res), "pages": _page_count(pdf), "problems": probs,
                         "free_bottom_mm": lg["geometry"]["free_bottom_mm"]})
        if not probs:
            (stage / "MockExam.pdf").write_bytes(pdf.read_bytes())
            return tex, res, info, attempts, lg
        if not layout.overflow(lg):
            break
    raise GenerationError(f"layout gate failed after {len(attempts)} attempt(s) "
                          f"(policy: {permitted}); last problems: {attempts[-1]['problems'][:6]}")


def build(target_id: str, scenario: str, variant: str, seed: int, group_id: str | None = None,
          label: str | None = None, out_root: Path | None = None, groups_root: Path | None = None,
          versions_root: Path | None = None, with_previews: bool = True, config_path: Path | None = None,
          tectonic: Path | None = None) -> dict[str, Any]:
    from exampredict.predict import load_group, member

    grp = load_group(target_id, group_id, versions_root, groups_root)      # hash-verified
    m = member(grp, scenario, variant)
    payload, record = m["payload"], m["record"]
    if record["status"] != "provisional" or record["workflow"] != "A":
        raise GenerationError("unexpected prediction status")
    rankings = {v: member(grp, scenario, v)["payload"]["variant_output"]["ranking"] for v in ("A", "B", "C")}
    from exampredict.features.dataset import git_state

    code_state = git_state()                                    # recorded at the start of the build
    cfg, cfg_sha = planner.load_config(config_path)
    cfg_path, root_dir = (config_path or planner.CONFIG).resolve(), planner.PROJECT_ROOT.resolve()
    cfg_file = cfg_path.relative_to(root_dir).as_posix() if cfg_path.is_relative_to(root_dir) else cfg_path.name
    P = profile_mod.load(cfg["style"]["id"], int(cfg["style"]["version"]))
    tasks, prec = planner.assemble(payload, cfg, scenario, seed, P)
    reg, _ = planner.load_yaml(cfg["registries"]["grammars"])
    pre = gates.run_all(tasks, prec, cfg, scenario, reg["grammars"], payload=payload)
    failed = {k: v["problems"] for k, v in pre.items() if v["problems"]}
    if failed:
        raise GenerationError(f"pre-render gates failed: {failed}")
    page_plan = prec["page_plan"]
    final_seed = any(fe["label"] == label and fe["scenario"] == scenario and int(fe["seed"]) == seed
                     and fe["variant"] == variant for fe in cfg.get("final_exams") or [])
    gid = grp["group"]["comparison_group"]
    exam_id = exam_id_for(gid, scenario, variant, seed, label)
    root = out_root or PRACTICE_DIR
    out = safe_out_dir(root, exam_id)
    if out.exists():
        raise GenerationError(f"practice exam {exam_id} already exists (never overwritten); use another seed or "
                              "--label")
    exe = tectonic or latex.find_tectonic()
    if exe is None:
        raise GenerationError("generator v3 needs Tectonic (no fallback renderer); see docs/practice_exams.md")
    renderer = latex.tectonic_info(exe)
    epoch = int(dt.datetime.fromisoformat(record["created_at"]).timestamp())
    root.mkdir(parents=True, exist_ok=True)
    stage = out.parent / ".staging" / f"{exam_id}__{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    try:
        mock_tex, res, mock_info, attempts, lg = render_exam(tasks, page_plan, cfg, P, stage, exe, epoch)
        shutil.rmtree(stage / "layout_attempts")
        sol_tex = render.solutions(tasks, page_plan, cfg, P, scenario, res, scope=payload.get("scope"))
        mismatch = agreement_problems(tasks, mock_tex, sol_tex, res)
        if mismatch:
            raise GenerationError(f"question/solution agreement failed: {mismatch}")
        leaks = solution_leaks(stage / "MockExam.pdf")
        if leaks:
            raise GenerationError(f"MockExam.pdf contains solution markers: {leaks}")
        unconsumed = P.unconsumed()
        if unconsumed:
            raise GenerationError(f"operational style-profile fields not consumed: {unconsumed}")
        all_gates = dict(pre) | lg | {
            "agreement": {"title": "Aufgabe/Lösung übereinstimmend; keine Lösung im Klausur-PDF", "problems": []},
            "profile": {"title": "Alle operativen Stilprofil-Felder verwendet", "problems": []}}
        rep_tex = render.prediction_report({
            "group": grp, "record": record, "payload": payload, "rankings": rankings, "cfg": cfg,
            "cfg_sha": cfg_sha, "profile": P, "scenario": scenario, "variant": variant, "seed": seed,
            "label": label, "final_seed": final_seed, "tasks": tasks, "page_plan": page_plan, "plan_record": prec,
            "registries": reg, "gates": all_gates, "resolutions": list(res), "cfg_file": cfg_file})
        src_dir = stage / "sources"
        src_dir.mkdir()
        docs = {"MockExam": mock_tex, "Solutions": sol_tex, "PredictionReport": rep_tex}
        for name, tex in docs.items():
            (src_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        rendered = {"MockExam": mock_info}
        for name in ("Solutions", "PredictionReport"):
            rendered[name] = latex.render_tectonic(docs[name], stage / f"{name}.pdf", exe,
                                                   int(cfg["render"]["timeout_seconds"]), epoch)
        pages = {name: _page_count(stage / f"{name}.pdf") for name in DOCS}
        fonts = {n: _fonts_embedded(stage / f"{n}.pdf") for n in DOCS}
        if not all(fonts.values()):
            raise GenerationError(f"fonts not embedded: {fonts}")
        prev = {name: previews(stage / f"{name}.pdf", stage / "preview", dpi=110) for name in DOCS} \
            if with_previews else {}
        items = [i for t in tasks for i in t.items]
        manifest = {
            "kind": "practice_exam", "exam_id": exam_id, "status": "unofficial_practice_material",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "prediction": {"comparison_group": gid, "prediction_id": record["prediction_id"],
                           "payload_sha256": record["payload_sha256"], "scenario": scenario, "variant": variant,
                           "workflow": "A", "status": record["status"],
                           "information_cutoff": record["information_cutoff"],
                           "scope_confirmed": bool(record.get("scope_confirmed"))},
            "generator": {"version": cfg["generator_version"], "release": cfg.get("generator_release", "3"),
                          "config_file": cfg_file, "config_sha256": cfg_sha, "seed": seed,
                          "code": code_state,                  # commit + dirty flag: needed to rebuild the PDFs
                          "final_seed_predeclared": final_seed, "label": label,
                          "style": {"id": P.style_id, "version": P.version, "sha256": P.sha256},
                          "registries": prec["registries"],
                          "evidence_heuristic_version": cfg["evidence"]["heuristic_version"]},
            "page_plan": page_plan,
            "plan": {k: v for k, v in prec.items() if k not in ("decisions", "evidence")},
            "decisions": prec["decisions"], "method_evidence": prec["evidence"],
            "tasks": [t.to_dict() for t in tasks],
            "validation": {"items": len(items), "main_tasks": len(tasks),
                           "all_passed": all(t.validation.get("ok") for t in tasks),
                           "levels": {lv: sum(1 for i in items if i.verification == lv) for lv in LEVELS},
                           "attempts": {t.number: t.attempts for t in tasks},
                           "llm_used": False, "human_verification": False},
            "gates": {k: {"title": v["title"], "problems": v["problems"], "detail": v.get("detail")}
                      for k, v in all_gates.items()},
            "layout": {"resolutions_used": list(res), "attempts": attempts},
            "checks": {"question_solution_agreement": True, "mock_exam_solution_markers": leaks, "pages": pages,
                       "latex_safety": {n: latex.safety_problems(t) for n, t in docs.items()},
                       "fonts_embedded": fonts, "profile_unconsumed": unconsumed,
                       "page_size_mm": {n: _page_size_mm(stage / f"{n}.pdf") for n in DOCS}},
            "renderer": renderer, "rendered": rendered, "source_date_epoch": epoch,
            "files": {p.name: _sha_file(p) for p in sorted(stage.glob("*.pdf"))}
            | {f"sources/{p.name}": _sha_file(p) for p in sorted(src_dir.glob("*.tex"))},
            "previews": prev,
            "instructor_information": ((payload.get("instructor_information") or {}).get("records") and {
                "records": [r["record_id"] for r in payload["instructor_information"]["records"]],
                "status": payload["instructor_information"]["status"],
                "gate": all_gates.get("instructor_formats", {}).get("formats")}) or None,
            "notes": ["Inoffizielle Probeklausur; 90 Minuten / 100 Punkte sind Übungseinstellungen",
                      "Demo-Seitenarchitektur ist eine synthetische Formatvorgabe, keine Vorhersage",
                      "Aufgaben deterministisch erzeugt und unabhängig geprüft; kein Sprachmodell beteiligt",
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
        failed_dir = out.parent / ".failed" / f"{exam_id}__{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
        failed_dir.parent.mkdir(parents=True, exist_ok=True)
        if stage.exists():
            shutil.move(str(stage), str(failed_dir))
        raise
    finally:
        try:
            (out.parent / ".staging").rmdir()
        except OSError:
            pass
    return {"exam_id": exam_id, "path": str(out), "manifest": manifest}
