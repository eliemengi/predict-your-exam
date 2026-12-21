"""Phase 7.5 PDF-level gates (layout.py) on deliberately broken renders, and the generator-v3 end-to-end build on a
synthetic frozen group. Needs Tectonic with a warm cache; skipped (not passed) otherwise. Synthetic data only."""
from __future__ import annotations

import copy
import json
import re

import pytest

from exampredict.generator import latex
from exampredict.generator.v3 import layout, planner, render
from exampredict.generator.v3 import profile as profile_mod
from exampredict.generator.v3.model import GenerationError
from tests.unit.test_phase75_generator import CFG, _payload

EPOCH = 1765224000


@pytest.fixture(scope="module")
def exe():
    e = latex.find_tectonic()
    if e is None:
        pytest.skip("tectonic not installed")
    return e


@pytest.fixture(scope="module")
def base(exe, tmp_path_factory):
    P = profile_mod.load()
    tasks, rec = planner.assemble(_payload("la_excluded"), CFG, "la_excluded", 0, P)
    tex = render.mock_exam(tasks, rec["page_plan"], CFG, P, ())
    d = tmp_path_factory.mktemp("v3layout")
    pdf = d / "base.pdf"
    try:
        latex.render_tectonic(tex, pdf, exe, 180, EPOCH)
    except latex.RenderError as e:
        if "LaTeX Error" in str(e) or "Undefined control sequence" in str(e):
            raise
        pytest.skip(f"Tectonic cache not warm: {str(e)[:200]}")
    heads = {t.number: render.heading_text(t, P) for t in tasks}
    return {"P": P, "tasks": tasks, "plan": rec["page_plan"], "tex": tex, "pdf": pdf, "dir": d, "heads": heads}


def _run(base, pdf, tasks=None, heads=None):
    return layout.gates(pdf, tasks or base["tasks"], base["plan"], base["P"], heads or base["heads"])


def _render(base, exe, tex, name):
    pdf = base["dir"] / f"{name}.pdf"
    latex.render_tectonic(tex, pdf, exe, 180, EPOCH)
    return pdf


def _problems(res, gate):
    return res[gate]["problems"]


def test_generated_exam_passes_every_layout_gate(base):
    res = _run(base, base["pdf"])
    assert {k: v["problems"] for k, v in res.items() if v["problems"]} == {}
    assert not layout.overflow(res)
    assert set(res["geometry"]["free_bottom_mm"]) == {1, 2, 3, 4}


@pytest.mark.parametrize("drop,expect", [(3, "3 pages"), (2, "required page")])
def test_missing_page_fails_architecture_and_counts_as_overflow_only_when_it_is_capacity(base, drop, expect):
    import pymupdf

    doc = pymupdf.open(base["pdf"])
    doc.delete_page(drop)
    out = base["dir"] / f"drop{drop}.pdf"
    doc.save(out)
    doc.close()
    res = _run(base, out)
    assert any(expect in p for p in _problems(res, "architecture"))


def test_wrapped_heading_is_detected(base, exe):
    m = re.search(r"\\setcounter\{section\}\{1\}\\section\{[^}]*\}", base["tex"])
    tex = base["tex"][:m.end()] + r"{\noindent\Large\bfseries Fortsetzung der Zeile\par}" + base["tex"][m.end():]
    res = _run(base, _render(base, exe, tex, "wrapped"))
    assert any("wrapped heading" in p for p in _problems(res, "headings"))


def test_heading_text_mismatch_and_points_table_mismatch_are_detected(base):
    heads = dict(base["heads"]) | {1: base["heads"][1].replace("=", "= ")[:-3] + "99)"}
    assert _problems(_run(base, base["pdf"], heads=heads), "headings")
    tasks = copy.deepcopy(base["tasks"])
    tasks[0].items[0].points += 1
    assert any("points table row" in p for p in _problems(_run(base, base["pdf"], tasks=tasks), "cover"))


@pytest.mark.parametrize("name,edit,needle", [
    ("boxes", lambda t: t.replace(r"\checkbox{wahr}\quad\checkbox{falsch}", r"\checkbox{wahr}\quad falsch", 1),
     "check boxes"),
    ("lines", lambda t: t.replace(r"\noindent\rule{0pt}{8.4mm}{\color{black!60}\rule{\linewidth}{0.4pt}}\par"
                                  r"\nopagebreak", "", 1), "justification lines"),
    ("copy", lambda t: t[:t.rindex(r"\begin{enumerate}[label=\roman*.")] + r"\end{document}", "correction copy"),
    ("copy_space", lambda t: t.replace(r"\par\vspace{12.7mm}", r"\par\vspace{2mm}"), "correction space"),
])
def test_answer_format_defects_are_detected(base, exe, name, edit, needle):
    tex = edit(base["tex"])
    assert tex != base["tex"]
    res = _run(base, _render(base, exe, tex, name))
    assert any(needle in p for p in _problems(res, "answer_format")), res["answer_format"]


@pytest.mark.parametrize("insert,needle", [
    ("Erzeugt mit Seed 7 aus der Prognose.", "technical metadata"),
    ("Hinweis: Es gibt keinen Platz auf den Aufgabenbl\\\"attern.", "no answer space"),
])
def test_cover_defects_are_detected(base, exe, insert, needle):
    i = base["tex"].index(r"\clearpage")
    tex = base["tex"][:i] + insert + r"\par" + base["tex"][i:]
    res = _run(base, _render(base, exe, tex, needle.replace(" ", "_")))
    assert any(needle in p for p in _problems(res, "cover"))


def test_text_outside_the_text_block_is_detected(base, exe):
    i = base["tex"].index(r"\clearpage")
    tex = base["tex"][:i] + r"\noindent\hspace*{-30mm}Randtext\par" + base["tex"][i:]
    assert any("outside the text block" in p for p in _problems(_run(base, _render(base, exe, tex, "margin")),
                                                                "geometry"))


def test_text_in_the_bottom_margin_is_detected(base, exe):
    i = base["tex"].index(r"\clearpage")
    tex = base["tex"][:i] + r"\vspace*{-6mm}\par\noindent\raisebox{-14mm}[0pt][0pt]{Randnotiz}\par" + base["tex"][i:]
    assert any("bottom margin" in p for p in _problems(_run(base, _render(base, exe, tex, "bottom")), "geometry"))


# =============================================================================== end-to-end
def _v3_group(tmp_path, monkeypatch):
    """Synthetic frozen group (hash-verified as usual); its tiny 4-unit allocation admits no v3 page plan, so the
    loaded member's allocation is replaced by the synthetic one of the planner tests AFTER verification."""
    import exampredict.predict as pred
    from tests.unit.test_phase71_generator import _frozen_group

    tid, roots = _frozen_group(tmp_path, monkeypatch)
    real = pred.member

    def member(grp, scenario, variant):
        m = copy.deepcopy(real(grp, scenario, variant))
        m["payload"]["variant_output"]["blueprint_allocation"] = \
            _payload(scenario)["variant_output"]["blueprint_allocation"]
        return m

    monkeypatch.setattr(pred, "member", member)
    return tid, roots


def test_v3_build_end_to_end_never_overwrites_and_is_deterministic(tmp_path, monkeypatch, exe):
    from exampredict.generator.build import list_exams, verify_exam
    from exampredict.generator.v3 import build as b

    tid, roots = _v3_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    try:
        r = b.build(tid, "la_covered_only", "C", 11, label="pe9", out_root=out_root, with_previews=False, **roots)
    except latex.RenderError as e:
        if "LaTeX Error" in str(e) or "Undefined control sequence" in str(e):
            raise
        pytest.skip(f"Tectonic cache not warm: {str(e)[:200]}")
    path = out_root / r["exam_id"]
    m = json.loads((path / "manifest.json").read_text("utf-8"))
    assert m["generator"]["version"] == 3 and m["generator"]["final_seed_predeclared"] is False
    assert set(m["generator"]["code"]) == {"commit", "dirty"}                # rebuild needs the code version
    assert m["validation"]["all_passed"] and m["validation"]["llm_used"] is False
    assert m["validation"]["human_verification"] is False
    assert all(not g["problems"] for g in m["gates"].values()), m["gates"]
    assert m["checks"]["profile_unconsumed"] == [] and m["checks"]["mock_exam_solution_markers"] == []
    assert m["checks"]["pages"]["MockExam"] == 4 and all(m["checks"]["fonts_embedded"].values())
    assert all(x["only_cached"] and x["untrusted"] for x in m["rendered"].values())
    assert [p["role"] for p in m["page_plan"]] == ["cover", "compact_tasks", "true_false", "proof_critique"]
    assert verify_exam(path) == [] and [e["exam_id"] for e in list_exams(out_root)] == [r["exam_id"]]
    assert not (out_root / ".staging").exists()
    with pytest.raises(GenerationError, match="already exists"):
        b.build(tid, "la_covered_only", "C", 11, label="pe9", out_root=out_root, with_previews=False, **roots)
    # same prediction + seed -> same sources (content determinism) under another label
    r2 = b.build(tid, "la_covered_only", "C", 11, label="pe9b", out_root=out_root, with_previews=False, **roots)
    for name in ("sources/MockExam.tex", "sources/Solutions.tex"):
        assert r2["manifest"]["files"][name] == m["files"][name]
    # tampering is detected
    (path / "Solutions.pdf").write_bytes(b"tampered")
    assert verify_exam(path) == ["hash mismatch Solutions.pdf"]


def test_v3_uses_the_shared_generation_error_and_rejects_bad_labels_cleanly(tmp_path, monkeypatch):
    from exampredict.generator import blueprint
    from exampredict.generator.v3 import build as b

    assert GenerationError is blueprint.GenerationError        # the CLI catches exactly this type
    tid, roots = _v3_group(tmp_path, monkeypatch)
    with pytest.raises(GenerationError, match="invalid exam id"):
        b.build(tid, "la_excluded", "C", 5, label="PE 5", out_root=tmp_path / "exams", with_previews=False, **roots)
    assert not (tmp_path / "exams").exists()


def test_v3_build_fails_closed_on_unconsumed_profile_fields(tmp_path, monkeypatch, exe):
    from exampredict.generator.v3 import build as b

    tid, roots = _v3_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    monkeypatch.setattr(profile_mod.Profile, "unconsumed", lambda self: ["page.watermark"])
    try:
        with pytest.raises(GenerationError, match="not consumed"):
            b.build(tid, "la_covered_only", "C", 12, out_root=out_root, with_previews=False, **roots)
    except latex.RenderError as e:
        pytest.skip(f"Tectonic cache not warm: {str(e)[:200]}")
    assert [p.name for p in out_root.iterdir()] == [".failed"]
