"""LaTeX documents (MockExam, Solutions, PredictionReport) and safe PDF rendering.

Rendering security:
* every string that does not come from the generator's own LaTeX templates is escaped (``esc``);
* the assembled body is scanned for dangerous primitives (file I/O, shell, catcodes, macro
  definitions) and rejected if any appears (``safety_problems``);
* Tectonic runs as a subprocess without a shell, with ``--untrusted`` (disables shell escape and
  other insecure features) and ``--only-cached`` (no network access; packages must be cached),
  in a fresh temporary directory, with a timeout and a fixed input file name;
* nothing is sent to an external service. Fallback: PyMuPDF (simplified maths, marked as such).
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from exampredict.generator.model import LEVELS, Task

_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
        "_": r"\_\allowbreak{}", "%": r"\%", "~": r"\textasciitilde{}", "<": r"\textless{}", ">": r"\textgreater{}",
        "/": r"/\allowbreak{}", "@": r"@\allowbreak{}"}      # long identifiers may break after _ / @
FORBIDDEN = re.compile(r"\\(input|include|write|openout|openin|immediate|read|catcode|def|edef|gdef|xdef|let|"
                       r"csname|special|directlua|usepackage|RequirePackage|documentclass|newcommand|"
                       r"renewcommand|includegraphics|url|href|jobname|endinput|scantokens)(?![A-Za-z])")
PREAMBLE = r"""\documentclass[a4paper,11pt]{article}
\usepackage{fontspec}
\usepackage[ngerman]{babel}
\usepackage{amsmath,amssymb}
\usepackage[a4paper,left=2.2cm,right=2.2cm,top=2.2cm,bottom=2.4cm]{geometry}
\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.3pt}
\lhead{\small «HEAD»}
\rhead{\small «RHEAD»}
\cfoot{\small Seite \thepage\ von \pageref{LastPage}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{5pt}
\setlength{\emergencystretch}{3em}
"""


MAX_OVERFULL_PT = 6.0          # visible overflow beyond the text block rejects the render


class RenderError(RuntimeError):
    pass


def esc(s: Any) -> str:
    return "".join(_ESC.get(ch, ch) for ch in str(s))


def esc_id(s: Any) -> str:
    """Escape a long identifier (line breaks allowed after '_', '/', '@'; see ``esc``)."""
    return esc(s)


def _fill(template: str, **kw: str) -> str:
    for k, v in kw.items():
        template = template.replace(f"«{k}»", v)
    return template


def safety_problems(tex: str) -> list[str]:
    body = tex.split(r"\begin{document}", 1)[-1]
    return [f"forbidden control sequence \\{m.group(1)}" for m in FORBIDDEN.finditer(body)]


def _space(points: int, cfg: dict[str, Any]) -> float:
    lay = cfg["layout"]
    return round(min(lay["answer_space_max_cm"], max(lay["answer_space_min_cm"],
                                                     points * lay["answer_space_cm_per_point"])), 1)


# --------------------------------------------------------------------------- documents
def mock_exam(tasks: list[Task], cfg: dict[str, Any], meta: dict[str, str]) -> str:
    ex = cfg["exam"]
    head = PREAMBLE.replace("«HEAD»", esc(ex["title"])).replace("«RHEAD»", esc(ex["module"]))
    nums = " & ".join(str(t.number) for t in tasks)
    pts = " & ".join(str(t.points) for t in tasks)
    blanks = " & ".join("" for _ in tasks)
    out = [head, r"\begin{document}",
           r"{\Large\bfseries " + esc(ex["title"]) + r"}\par\smallskip",
           esc(f"{ex['module']} · Bearbeitungszeit {ex['duration_minutes']} Minuten · "
               f"{sum(t.points for t in tasks)} Punkte · {meta['scenario_label']}") + r"\par",
           r"{\footnotesize " + esc(
               "Inoffizielles Übungsmaterial, automatisch erzeugt aus einer vorläufigen Prognose (Workflow A). "
               "Nicht von der Hochschule oder den Lehrenden erstellt; keine Aussage über Inhalt, Umfang oder "
               "Hilfsmittel der echten Klausur. " + ex["basis"] + ".") + r"\par}",
           r"\medskip\begin{center}\begin{tabular}{l" + "c" * len(tasks) + r"c}\toprule Aufgabe & " + nums
           + r" & $\Sigma$ \\ \midrule Punkte & " + pts + f" & {sum(t.points for t in tasks)}"
           + r" \\ Erreicht & " + blanks + r" & \\ \bottomrule\end{tabular}\end{center}"]
    for i, t in enumerate(tasks):
        if i:
            out.append(r"\clearpage")
        out.append(r"\section*{Aufgabe " + str(t.number) + ": " + esc(t.title) + r" \hfill {\normalsize ("
                   + str(t.points) + r" Punkte)}}")
        out.append(r"\begin{enumerate}[label=(\alph*),leftmargin=*,itemsep=6pt]")
        for s in t.subtasks:
            out.append(r"\item \textbf{[" + str(s.points) + r" P.]} " + s.text + r"\par\vspace{"
                       + str(_space(s.points, cfg)) + "cm}")
        out.append(r"\end{enumerate}")
    out.append(r"\end{document}")
    return "\n".join(out)


def solutions(tasks: list[Task], cfg: dict[str, Any], meta: dict[str, str]) -> str:
    ex = cfg["exam"]
    head = PREAMBLE.replace("«HEAD»", esc(ex["title"] + " – Lösungen")).replace("«RHEAD»", esc(ex["module"]))
    out = [head, r"\begin{document}",
           r"{\Large\bfseries " + esc(ex["title"]) + r" – Lösungen}\par\smallskip",
           r"{\footnotesize " + esc(
               "Jede Teilaufgabe wurde vor der Aufnahme unabhängig maschinell geprüft (Prüfstufe jeweils "
               "angegeben). Geprüft werden die Ergebnisse (Zahlen, Mengen, Tabellen, Ja/Nein-Entscheidungen, "
               "Gegenbeispiele); die Begründungstexte stammen aus festen Vorlagen und wurden nicht von einem "
               "Menschen fachlich begutachtet. Musterlösungen zeigen einen möglichen Weg; andere korrekte Wege "
               "sind möglich. "
               "Prognose ") + esc_id(meta["prediction_id"]) + esc(f", Seed {meta['seed']}.") + r"\par}"]
    for t in tasks:
        out.append(r"\section*{Aufgabe " + str(t.number) + ": " + esc(t.title) + r" \hfill {\normalsize ("
                   + str(t.points) + r" Punkte)}}")
        out.append(r"\begin{enumerate}[label=(\alph*),leftmargin=*,itemsep=8pt]")
        for s in t.subtasks:
            v = s.validation
            out.append(r"\item \textbf{[" + str(s.points) + r" P.]} {\small " + s.text + r"}\par")
            out.append(r"\textbf{Ergebnis:} " + s.answer + r"\par")
            out.append(r"\textbf{Lösungsweg:}\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]")
            out += [r"\item " + st for st in s.steps]
            out.append(r"\end{itemize}")
            out.append(r"{\footnotesize\textit{Prüfung: " + esc(LEVELS.get(v.get("level"), v.get("level"))) + " ("
                       + esc("; ".join(v.get("checks", []))) + r"); bestanden"
                       + (esc(f" im {s.attempts}. Versuch") if s.attempts > 1 else "") + r".}}\par")
        out.append(r"\end{enumerate}")
    out.append(r"\end{document}")
    return "\n".join(out)


def _bar(x: Any, width_cm: float = 2.5) -> str:
    """Restrained inline bar for a share in [0, 1] (grey rule)."""
    v = max(0.0, min(1.0, float(x or 0.0)))
    return (r"\textcolor{black!45}{\rule{" + f"{v * width_cm:.2f}" + r"cm}{1.4ex}}") if v > 0 else ""


def _model_section(pay: dict[str, Any]) -> list[str]:
    from exampredict.predict_report import TOPIC_DE

    hist, ml = pay["historical"], pay.get("ml_comparison") or {}
    models = {k: v for k, v in (ml.get("models") or {}).items() if v.get("status") == "fitted"}
    occ = {k: v for k, v in models.items() if v.get("target") == "occurrence"}
    sel = pay["selected"]
    out = [r"\subsection*{Modelle und Modellwahl}",
           r"{\small " + esc(
               f"Operativ (vor der ersten Zielprognose in Fusion F1 festgelegt): Vorkommen {sel['occurrence_probability']}"
               f" (Beta-Binomial), Punkteanteil {sel['point_share']}; Rangfolge {sel['ranking']}. B4 und "
               f"{len(models)} ML-/statistische Modelle (ml_v1, auf allen {hist['n_exams']} früheren Midterms "
               "angepasst) werden nur verglichen, nie ausgewählt: Mit so wenigen Klausuren und nicht menschlich "
               "verifizierten Labels erlauben die chronologischen Backtests keine belastbare Modellauswahl.")
           + r"}\par",
           r"{\small\begin{tabular}{lrrrr}\toprule Thema & B3 & B4 & ML-Vorkommen (min--max) & ML4-Anteil \\"
           r"\midrule"]
    for u in sorted(pay["scenario"]["units"], key=lambda u: -(hist["occurrence_B3"][u]["p"] or 0)):
        vals = [m["values"].get(u) for m in occ.values() if m["values"].get(u) is not None]
        share = (models.get("ML4-share") or {}).get("values", {}).get(u)
        out.append(esc(TOPIC_DE.get(u, u)) + f" & {_pct(hist['occurrence_B3'][u]['p'])} & "
                   f"{_pct(hist['occurrence_B4'].get(u))} & "
                   + (f"{_pct(min(vals))}--{_pct(max(vals))}" if vals else "--")
                   + f" & {_pct(share, 1)}" + r" \\")
    out.append(r"\bottomrule\end{tabular}}")
    sens = pay.get("sensitivity") or {}
    if sens.get("applicable"):
        parts = []
        for key, label in (("weight_history", "Gewicht Historie"), ("note_scale", "Mitschrift-Skala"),
                           ("alpha", "Alpha")):
            rows = sens.get(key) or []
            if rows:
                parts.append(f"{label} {', '.join(str(r['value']) for r in rows)}: Top-{sens['top_k']}-Überlappung "
                             f"mind. {min(r['top_k_overlap'] for r in rows):.0%}, max. Rangverschiebung "
                             f"{max(r['max_rank_shift'] for r in rows)}")
        out.append(r"\par{\small " + esc("Sensitivität (nur beschreibend, nie zur Wahl eines Werts benutzt): "
                                         + "; ".join(parts) + ".") + r"}")
    return out


def _pages(p: Any) -> str:
    return ", ".join(str(x) for x in p) if isinstance(p, (list, tuple)) else str(p)


def _pct(x: Any, d: int = 0) -> str:
    return "--" if x is None else f"{100 * float(x):.{d}f}\\,\\%"


def prediction_report(group: dict[str, Any], scenario: str, variant: str, plan: dict[str, Any],
                      tasks: list[Task], cfg: dict[str, Any]) -> str:
    from exampredict.predict import member
    from exampredict.predict_report import SCENARIO_DE, TOPIC_DE, report_rows

    g = group["group"]
    pay = member(group, scenario, variant)["payload"]
    rec = member(group, scenario, variant)["record"]
    head = PREAMBLE.replace("«HEAD»", esc("Predict Your Exam – Prognosebericht (vorläufig)")).replace(
        "«RHEAD»", esc(cfg["exam"]["module"]))
    out = [head, r"\begin{document}",
           r"{\Large\bfseries Predict Your Exam -- Prognosebericht}\par\smallskip",
           esc(f"Status: VORLÄUFIG (Workflow A, automatisiert) · Szenario: {SCENARIO_DE.get(scenario, scenario)} · "
               f"Variante {variant}") + r"\par",
           r"{\footnotesize " + esc(
               f"Vergleichsgruppe {g['comparison_group']}; eingefroren {g['created_at'][:19]} UTC; Informationsstand "
               f"{g['information_cutoff'][:16]} UTC; Klausur {rec['exam_date']} (Startzeit unbekannt). Keine menschlich "
               "verifizierten Labels; Prüfungsumfang nicht bestätigt; nie Forschungsqualität.") + r"\par}",
           r"\subsection*{Lesehilfe}",
           r"\begin{itemize}[itemsep=1pt]",
           r"\item " + esc("P(B3): modellbasierte Schätzung, dass ein Thema vorkommt (6 frühere Midterms; nicht "
                           "kalibriert, Intervall eher zu schmal); summiert nicht zu 100 %."),
           r"\item " + esc("Anteil B5: mittlerer historischer Punkteanteil. Rang A/B/C: nur Historie / + Curriculum / "
                           "+ Mitschrift (Ordnungsgrößen, keine Wahrscheinlichkeiten)."),
           r"\item " + esc("Blueprint: Punkteverteilung dieser Probeklausur -- eine Gestaltungsentscheidung, keine "
                           "statistische Schätzung."),
           r"\end{itemize}",
           r"\subsection*{Themen}",
           r"{\small\begin{tabular}{lrrrrrrrl}\toprule Thema & P(B3) & 90\,\%-Int. & Anteil B5 & A & B & C & "
           r"\multicolumn{2}{l}{Blueprint " + variant + r"} \\ \midrule"]
    rows = report_rows(group, scenario)
    top = max([r["alloc_" + variant] or 0.0 for r in rows] + [1e-9])
    for r in rows:
        iv = r["interval"] or [None, None]
        out.append(esc(TOPIC_DE.get(r["unit"], r["unit"])) + f" & {_pct(r['p'])} & {_pct(iv[0])}--{_pct(iv[1])} & "
                   f"{_pct(r['share'], 1)} & {r['rank_A']} & {r['rank_B']} & {r['rank_C']} & "
                   f"{_pct(r['alloc_' + variant], 1)} & " + _bar((r["alloc_" + variant] or 0.0) / top, 2.0) + r" \\")
    out.append(r"\bottomrule\end{tabular}}")
    out += _model_section(pay)
    diff = g["differences"][scenario]
    out.append(r"\subsection*{Wirkung der zusätzlichen Evidenz}\begin{itemize}[itemsep=1pt]")
    for key, label in (("A->B", "Curriculum (A nach B)"), ("B->C", "Mitschrift (B nach C)")):
        d = diff[key]
        shifts = ", ".join(f"{TOPIC_DE.get(u, u)} {-v:+d}" for u, v in sorted(d["rank_shifts"].items())) or "keine"
        out.append(r"\item " + esc(f"{label}: Top-5 {'verändert' if d['top_k_changed'] else 'unverändert'}; "
                                   f"Rangänderungen (+ = steigt): {shifts}; L1-Abstand Blueprint "
                                   f"{d['allocation_l1']:.3f}."))
    out.append(r"\end{itemize}")
    if variant == "C":
        notes = pay["lecture_notes"]
        out.append(r"\subsection*{Mitschrift-Evidenz (dedupliziert)}")
        out.append(r"{\small " + esc("Gezählt werden unabhängige Evidenzgruppen; Folienfotos, wiederholte Übungen "
                                     "und Zusammenfassungen sind Kopien. Seiten beziehen sich auf die private "
                                     "Mitschrift.") + r"}\par")
        out.append(r"{\small\begin{tabular}{lrrrrr}\toprule Thema & Gruppen & Beispiele & Beweise & Kopien & "
                   r"Beitrag \\ \midrule")
        for u in pay["scenario"]["units"]:
            t = notes["topics"].get(u) or {}
            if not t.get("note_observed"):
                continue
            contrib = sum(v for c, v in pay["variant_output"]["context"][u]["contribution"].items()
                          if c.startswith("note_"))
            out.append(esc(TOPIC_DE.get(u, u)) + f" & {t['note_independent_items_n']} & {t['note_worked_examples_n']}"
                       f" & {t['note_proofs_n']} & {t['note_copies_n']} & {contrib:.3f}" + r" \\")
        out.append(r"\bottomrule\end{tabular}}")
        for h in notes.get("exam_hints") or []:
            out.append(r"\par{\small " + esc(f"Prüfungshinweis in der Mitschrift ({h['evidence']}, Seite "
                                             f"{_pages(h['pages'])}): nur berichtet, Gewicht 0 -- Sprecher nicht notiert, "
                                             "keine offizielle Ankündigung.") + r"}")
    out.append(r"\subsection*{Diese Probeklausur}")
    out.append(r"{\small\begin{tabular}{llr}\toprule Aufgabe & Teilaufgaben (Feinthema) & Punkte \\ \midrule")
    from exampredict.generator.families import KIND_DE

    for t in tasks:
        subs = ", ".join(f"{KIND_DE.get(s.kind, s.kind)} ({s.fine_topic}, {s.points} P.)" for s in t.subtasks)
        out.append(esc(f"{t.number}. {t.title}") + " & " + r"\parbox[t]{9cm}{\raggedright " + esc(subs) + "}"
                   + f" & {t.points}" + r" \\")
    out.append(r"\bottomrule\end{tabular}}")
    if plan["coverage_gaps"]:
        out.append(r"\par\textbf{Nicht abgedeckt (Lücken):}\begin{itemize}[itemsep=1pt]")
        for gap in plan["coverage_gaps"]:
            out.append(r"\item " + esc(f"{TOPIC_DE.get(gap['topic'], gap['topic'])}: Blueprint "
                                       f"{100 * gap['allocation']:.1f} %, P(B3) "
                                       f"{100 * (gap['p_b3'] or 0):.0f} % -- {gap['reason']}"))
        out.append(r"\end{itemize}")
    out.append(r"\textbf{Gestaltungsentscheidungen:}\begin{itemize}[itemsep=1pt]")
    out += [r"\item " + esc(d) for d in plan["design_decisions"]]
    out.append(r"\end{itemize}")
    out.append(r"\subsection*{Annahmen}{\small " + esc("Wortlaut aus der eingefrorenen Prognose (englisch, "
                                                       "unverändert übernommen).") + r"}\begin{itemize}[itemsep=1pt]")
    out += [r"\item " + esc(a) for a in pay["assumptions"]]
    out.append(r"\end{itemize}")
    out.append(r"{\footnotesize " + esc(
        f"Provenienz: Datensatz {rec['dataset']['dataset_id']}@{rec['dataset']['version']}; Engine-Lauf "
        f"{rec['engine_run']['run_id']}; Fusion {rec['fusion']['fusion_id']} (sha256 {rec['fusion']['sha256'][:12]}); "
        f"Payload sha256 {rec['payload_sha256'][:16]}; Code {str(rec['code']['commit'])[:10]}. Lokale Zeitstempel und "
        "Hashes dokumentieren den Ablauf, sie sind kein kryptografischer Beweis.") + r"}")
    out.append(r"\end{document}")
    return "\n".join(out)


# --------------------------------------------------------------------------- rendering
def find_tectonic() -> Path | None:
    cands = [os.environ.get("EXAMPREDICT_TECTONIC"),
             str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "tectonic" / "tectonic.exe")
             if os.environ.get("LOCALAPPDATA") else None, shutil.which("tectonic")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tectonic_info(exe: Path) -> dict[str, Any]:
    out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30, check=False,
                         stdin=subprocess.DEVNULL)
    return {"engine": "tectonic", "version": out.stdout.strip(), "path": str(exe),
            "sha256": _sha(exe.read_bytes())}


def warm_document() -> str:
    """Synthetic document exercising every construct and font size the templates use (one sub-task of
    every generator, fixed seed; no private content). Compiled once ONLINE by ``warm_cache`` so that
    all later renders can run with ``--only-cached``."""
    from exampredict.generator.families import GENERATORS
    from exampredict.generator.model import Task, rng_for

    subs = []
    for kind, gen in GENERATORS.items():
        s = gen(rng_for(0, "warm", kind))
        s.points = s.base_points
        s.validation = {"level": "exact", "checks": ["warm-up"], "ok": True}
        subs.append(s)
    tasks = [Task(i // 6 + 1, "W", "Warm-up – Übung · Größen", ["X"], "", subs[i:i + 6], 1.0)
             for i in range(0, len(subs), 6)]
    cfg = {"exam": {"title": "Warm-up – Probeklausur", "module": "Mathematik 1", "duration_minutes": 90,
                    "total_points": 100, "basis": "Test"},
           "layout": {"answer_space_cm_per_point": 0.1, "answer_space_min_cm": 0.1, "answer_space_max_cm": 0.2}}
    sol = solutions(tasks, cfg, {"prediction_id": "warm", "seed": "0", "scenario_label": "Test"})
    sizes = (r"{\tiny a $x^2$}{\scriptsize a $x^2$}{\footnotesize a $x^2_{1}$}{\small a $x^2$}{\normalsize a $x^2$}"
             r"{\large a $x^2$}{\Large\bfseries a $x^2$}{\LARGE a}\textit{kursiv} \textbf{fett} – · ä ö ü ß Ä Ö Ü"
             r"\subsection*{Test}\begin{tabular}{lrrl}\toprule a & 1\,\% & \parbox[t]{3cm}{\raggedright b} & "
             r"\multicolumn{1}{l}{c} \\ \midrule x & y & z & " + _bar(0.5) + r" \\ \bottomrule\end{tabular}")
    return sol.replace(r"\end{document}", sizes + "\n" + r"\end{document}")


def render_tectonic(tex: str, out_pdf: Path, exe: Path, timeout: int = 180,
                    source_date_epoch: int | None = None, only_cached: bool = True) -> dict[str, Any]:
    probs = safety_problems(tex)
    if probs:
        raise RenderError("unsafe LaTeX rejected: " + "; ".join(sorted(set(probs))))
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LOCALAPPDATA",
                                                                  "APPDATA", "USERPROFILE", "HOME", "XDG_CACHE_HOME")}
    env["TECTONIC_UNTRUSTED_MODE"] = "1"
    if source_date_epoch is not None:
        env["SOURCE_DATE_EPOCH"] = str(int(source_date_epoch))
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ep-tex-") as d:
        src = Path(d) / "main.tex"
        src.write_text(tex, encoding="utf-8")
        cmd = [str(exe), "--untrusted", *(["--only-cached"] if only_cached else []), "--chatter", "minimal",
               "--keep-logs", "--outdir", d, str(src)]
        try:
            res = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout, check=False,
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            raise RenderError(f"tectonic timed out after {timeout}s") from e
        pdf = Path(d) / "main.pdf"
        if res.returncode != 0 or not pdf.is_file():
            tail = (res.stderr or res.stdout or "")[-1500:]
            raise RenderError(f"tectonic failed (exit {res.returncode}): {tail}")
        log = Path(d) / "main.log"
        log_ok = log.is_file()
        text = log.read_text("utf-8", errors="replace") if log_ok else ""
        missing = sorted(set(re.findall(r"Missing character: There is no (.+?) in font", text)))
        if missing:
            raise RenderError(f"missing glyphs {missing}; output rejected")
        overfull = [float(x) for x in re.findall(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide", text)]
        if overfull and max(overfull) > MAX_OVERFULL_PT:
            raise RenderError(f"content overflow: overfull box {max(overfull):.1f}pt wider than the text block")
        data = pdf.read_bytes()
    with out_pdf.open("xb") as fh:              # never overwrite
        fh.write(data)
    return {"engine": "tectonic", "seconds": round(time.monotonic() - t0, 2), "tex_sha256": _sha(tex.encode()),
            "pdf_sha256": _sha(data), "untrusted": True, "only_cached": only_cached, "log_checked": log_ok,
            "missing_glyphs": [], "overfull_hboxes_pt": overfull}


def warm_cache(exe: Path, out_pdf: Path, timeout: int = 600) -> dict[str, Any]:
    """The ONLY online step: fetch the TeX resources for the synthetic warm-up document from
    Tectonic's default bundle (no project content is sent; --untrusted stays on)."""
    return render_tectonic(warm_document(), out_pdf, exe, timeout, None, only_cached=False)


# --------------------------------------------------------------------------- fallback (PyMuPDF)
_SYM = {"equiv": "≡", "cdot": "·", "cdots": "⋯", "circ": "∘", "in": "∈", "notin": "∉", "subseteq": "⊆",
        "cap": "∩", "cup": "∪", "setminus": "∖", "times": "×", "to": "→", "mapsto": "↦", "neq": "≠", "le": "≤",
        "ge": "≥", "forall": "∀", "exists": "∃", "neg": "¬", "iff": "⇔", "infty": "∞", "emptyset": "∅",
        "nmid": "∤", "mid": "|", "pm": "±", "sigma": "σ", "tau": "τ", "lambda": "λ", "Sigma": "Σ", "dots": "…",
        "ldots": "…", "colon": ":", "ast": "∗", "prod": "∏", "deg": "deg", "ell": "ℓ", "bmod": "mod", "hline": "",
        "quad": "  ", "allowbreak": ""}
_BB = {"Z": "ℤ", "R": "ℝ", "N": "ℕ", "Q": "ℚ", "C": "ℂ"}
_LB, _RB = "\x00LB\x00", "\x00RB\x00"
_ARG = r"\{([^{}]*)\}"


def _script(mark: str, body: str) -> str:
    return mark + (body if len(body) == 1 else f"({body})")


def latex_to_text(s: str) -> str:
    """Strict LaTeX -> Unicode conversion for the fallback renderer. Every construct the generators
    use is converted explicitly; anything unknown raises ``RenderError`` (the output is rejected rather
    than shown with a silently dropped command). Set braces stay; grouping braces go."""
    s = s.replace(r"\{", _LB).replace(r"\}", _RB).replace(r"\not\equiv", "≢").replace(r"\not\subseteq", "⊄")
    s = re.sub(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}",
               lambda m: "[" + " / ".join(" ".join(c.strip() for c in r.split("&")) for r in m.group(1).split(r"\\"))
               + "]", s, flags=re.S)
    s = re.sub(r"\\begin\{center\}\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}\\end\{center\}",
               lambda m: "\n" + "\n".join(" | ".join(c.strip() for c in r.replace(r"\hline", "").split("&"))
                                          for r in m.group(1).split(r"\\") if r.replace(r"\hline", "").strip())
               + "\n", s, flags=re.S)
    env = re.search(r"\\(?:begin|end)\{([^}]*)\}", s)
    if env:
        _fail("environment " + env.group(1))
    s = re.sub(r"\\hat\{?=\}?", "≙", s)
    s = re.sub(r"\\mathbb" + _ARG, lambda m: _BB.get(m.group(1)) or _fail(r"\mathbb{" + m.group(1) + "}"), s)
    s = re.sub(r"\\mathcal\{P\}", "𝒫", s)
    s = re.sub(r"\\(?:operatorname|mathrm|textbf|textit)" + _ARG, r"\1", s)
    s = re.sub(r"\\overline" + _ARG, r"[\1]", s)
    s = re.sub(r"\\tfrac" + _ARG + _ARG, lambda m: _script("", m.group(1)) + "/" + _script("", m.group(2)), s)
    s = re.sub(r"\\pmod" + _ARG, r" (mod \1)", s)
    s = re.sub(r"\\sqrt" + _ARG, r"√(\1)", s)
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
    s = re.sub(r"\\([a-zA-Z]+)", lambda m: _SYM[m.group(1)] if m.group(1) in _SYM else _fail("\\" + m.group(1)), s)
    if "\\" in s:
        raise RenderError(f"fallback cannot render {s[s.index(chr(92)):][:12]!r}")
    for _ in range(3):                                   # innermost groups first
        s = re.sub(r"\^" + _ARG, lambda m: _script("^", m.group(1)), s)
        s = re.sub(r"_" + _ARG, lambda m: _script("_", m.group(1)), s)
    s = s.replace("{", "").replace("}", "").replace("$", "")
    return re.sub(r"[ \t]{2,}", " ", s.replace(_LB, "{").replace(_RB, "}"))


def _fail(what: str) -> str:
    raise RenderError(f"fallback cannot render {what}")


def missing_glyphs(doc: Any) -> list[str]:
    """Characters drawn with the .notdef glyph (glyph id 0) anywhere in an open PyMuPDF document."""
    miss = set()
    for page in doc:
        for span in page.get_texttrace():
            miss |= {chr(c[0]) for c in span["chars"] if c[1] == 0 and c[0] not in (9, 10, 13, 32)}
    return sorted(miss)


def render_fallback(blocks: list[tuple[str, str]], out_pdf: Path, title: str) -> dict[str, Any]:
    """blocks: (kind, text) with kind in {h1, h2, plain, p, small, space}; only 'p' and 'small' are
    LaTeX (strictly converted, unknown constructs reject the output), 'space' is blank answer space.
    Simplified rendering with page numbers 'Seite i von n'; output with missing glyphs is rejected.
    Writes the PDF exclusively (never overwrites)."""
    import html

    import pymupdf

    t0 = time.monotonic()
    parts = []
    for k, v in blocks:
        if k == "space":
            parts.append("<p>" + "<br/>" * max(1, int(v)) + "</p>")
            continue
        txt = html.escape(latex_to_text(v) if k in ("p", "small") else v).replace("\n", "<br/>")
        tag = {"h1": "h1", "h2": "h2"}.get(k, "p")
        style = ' style="font-size:8pt"' if k == "small" else ""
        parts.append(f"<{tag}{style}>{txt}</{tag}>")
    body = f"<html><body>{''.join(parts)}</body></html>"
    mediabox = pymupdf.paper_rect("a4")
    where, foot = mediabox + (60, 60, -60, -70), pymupdf.Rect(60, mediabox.height - 50, mediabox.width - 60,
                                                                mediabox.height - 25)

    def write(total: int | None) -> tuple[bytes, int]:
        story, buf, i, more = pymupdf.Story(html=body), io.BytesIO(), 0, True
        writer = pymupdf.DocumentWriter(buf)
        while more:
            i += 1
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            if total:                        # page numbers through the Story as well: embedded fonts
                f = pymupdf.Story(html=f'<p style="text-align:center;font-size:9pt">Seite {i} von {total}</p>')
                f.place(foot)
                f.draw(dev)
            writer.end_page()
        writer.close()
        return buf.getvalue(), i

    _, n = write(None)
    data, n2 = write(n)
    if n2 != n:
        raise RenderError("fallback pagination is not stable")
    doc = pymupdf.open("pdf", data)
    try:
        miss = missing_glyphs(doc)
    finally:
        doc.close()
    if miss:
        raise RenderError(f"fallback font lacks glyphs {''.join(miss)!r}; output rejected")
    with out_pdf.open("xb") as fh:
        fh.write(data)
    return {"engine": "pymupdf_fallback", "seconds": round(time.monotonic() - t0, 2), "pdf_sha256": _sha(data),
            "note": "fallback rendering: simplified mathematics, no LaTeX typesetting", "title": title}


def exam_blocks(tasks: list[Task], cfg: dict[str, Any], solutions_mode: bool = False,
                meta: dict[str, str] | None = None) -> list[tuple[str, str]]:
    ex = cfg["exam"]
    out = [("h1", ex["title"] + (" – Lösungen" if solutions_mode else "")),
           ("plain", f"{ex['module']} · Bearbeitungszeit {ex['duration_minutes']} Minuten · "
                     f"{sum(t.points for t in tasks)} Punkte"
                     + (f" · {meta['scenario_label']}" if meta and meta.get("scenario_label") else "")),
           ("small", "Inoffizielles Übungsmaterial (Fallback-Darstellung, Mathematik vereinfacht). Nicht von der "
                     "Hochschule oder den Lehrenden erstellt.")]
    for t in tasks:
        out.append(("h2", f"Aufgabe {t.number}: {t.title} ({t.points} Punkte)"))
        for i, s in enumerate(t.subtasks):
            out.append(("p", f"({chr(97 + i)}) [{s.points} P.] {s.text}"))
            if solutions_mode:
                out.append(("p", "Ergebnis: " + s.answer))
                out += [("small", st) for st in s.steps]
                out.append(("small", "Prüfung: " + LEVELS.get(s.validation.get("level"), "?") + "; bestanden."))
            else:
                out.append(("space", str(max(2, min(10, s.points)))))
    return out


def markdown_blocks(md: str) -> list[tuple[str, str]]:
    """Plain-text blocks from the German Markdown prediction report (fallback renderer)."""
    out: list[tuple[str, str]] = []
    for line in md.splitlines():
        if not line.strip():
            continue
        if line.startswith("# "):
            out.append(("h1", line[2:].strip()))
        elif line.startswith("#"):
            out.append(("h2", line.lstrip("#").strip()))
        elif set(line.strip()) <= set("|-: "):
            continue
        else:
            out.append(("plain", line.replace("**", "").replace("`", "")))
    return out


SOLUTION_MARKERS = ("Ergebnis:", "Lösungsweg", "Prüfung:", "Musterlösung")


def solution_leaks(pdf: Path) -> list[str]:
    """Markers of solution content found in a rendered exam PDF (must be empty for MockExam.pdf)."""
    import pymupdf

    doc = pymupdf.open(pdf)
    try:
        text = "\n".join(p.get_text() for p in doc)
    finally:
        doc.close()
    return [m for m in SOLUTION_MARKERS if m in text]
