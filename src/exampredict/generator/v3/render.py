"""Profile-driven LaTeX rendering of generator v3 (Phase 7.5 §7-11, §22-25).

The renderer consumes the structured examination (six ``MainTask`` objects with explicit page roles, see
``planner.page_roles``) and the operational style profile (``profile.Profile``; every read is recorded so a build
can prove that no operational field was ignored). It never writes one-off documents: the same functions produce
every exam, its solutions and its report.

Page architecture (Demo, synthetic practice format): page 1 cover, page 2 the four compact tasks,
page 3 the true/false task with check boxes and ruled justification lines, page 4 the proof critique with a
copy of the proof steps and correction space. Every page role starts on a new page, so any overflow shows up as
an extra page and fails the layout gate (``layout.py``); the only permitted resolutions are the ones named in
the profile (``overflow_policy.permitted_resolutions``), applied by ``build.py``.

All mathematics is LaTeX built in code from drawn numbers; identifiers from data files are escaped with
``latex.esc``. Monochrome, Latin Modern (Tectonic's fontspec default), no colour panels, no logos."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from exampredict.generator.latex import esc, esc_id
from exampredict.generator.v3.model import GenerationError, MainTask
from exampredict.generator.v3.profile import Profile

SCENARIO_LABEL = {"la_covered_only": "Annahme: Lineare Algebra nur einführend (Vektorräume und Unterräume)",
                  "la_excluded": "Annahme: ohne Lineare Algebra"}
CONFIRMED_LABEL = "Umfang: Vorlesungseinheiten {lo}–{hi}, ohne Lineare Algebra (vom Eigentümer weitergegeben)"
FORMAT_ORDER = ("true_false", "error_finding", "parameter_question", "proof_with_given_steps")


def scenario_label(scenario: str, scope: dict[str, Any] | None = None) -> str:
    """Scope line: the working assumption, or - once the owner confirmed the scope for this scenario - the confirmed
    lecture units (owner-reported; never presented as an official document)."""
    sc = scope or {}
    if sc.get("confirmed") and sc.get("confirmed_scenario") == scenario == "la_excluded":
        inc = (sc.get("lecture_units") or {}).get("included") or []
        if inc:
            return CONFIRMED_LABEL.format(lo=min(inc), hi=max(inc))
    return SCENARIO_LABEL.get(scenario, scenario)
LEVEL_DE = {"computed": "Ergebnis unabhängig nachgerechnet (separater Prüfpfad, ohne Sprachmodell)",
            "structural": "Form und Voraussetzungen maschinell geprüft",
            "template": ("Argumentationstext folgt einem Muster; Voraussetzungen und Rechenschritte sind geprüft, der "
                         "Text selbst ist nicht formal verifiziert")}
MEDIUM = {"separate_sheets": "auf separaten Blättern",
          "embedded": "direkt auf dem Aufgabenblatt",
          "embedded_or_separate": "in der abgedruckten Kopie oder auf separaten Blättern"}
TITLE_RE = re.compile(r"^[A-Za-zÄÖÜäöüß /-]{1,40}$")
SPACING = {"normal": ("-3.5ex \\@plus -1ex \\@minus -.2ex", "2.3ex \\@plus .2ex"),
           "compact_section_spacing": ("-2.6ex \\@plus -.6ex \\@minus -.2ex", "1.6ex \\@plus .2ex")}
SHORT_DISPLAY = re.compile(r"\\\[\s*((?:(?!\\\]|\\begin|\\qquad).){1,60}?)\s*\\\]")


# ============================================================================================== preamble
def preamble(P: Profile, foot: str, resolutions: tuple[str, ...] = ()) -> str:
    if P.get("page.paper") != "a4" or P.get("page.font") != "latin_modern":
        raise GenerationError("unsupported page settings")
    m = {k: P.get(f"page.margins_mm.{k}") for k in ("left", "right", "top", "bottom")}
    before, after = SPACING["compact_section_spacing" if "compact_section_spacing" in resolutions else "normal"]
    size = P.get("heading.size")
    numbered = bool(P.get("heading.numbered"))
    center_num = P.get("footer.page_number") == "center"
    mark = esc(P.get("footer.unofficial_mark"))
    return "\n".join([
        rf"\documentclass[a4paper,{int(P.get('page.font_size_pt'))}pt]{{article}}",
        r"\usepackage{fontspec}",                       # Latin Modern = fontspec default (CMR10 equivalent)
        r"\usepackage[ngerman]{babel}",
        r"\usepackage{amsmath,amssymb}",
        rf"\usepackage[a4paper,left={m['left']}mm,right={m['right']}mm,top={m['top']}mm,bottom={m['bottom']}mm,"
        rf"footskip={P.get('page.footskip_mm')}mm,headheight=12pt,headsep=3mm]{{geometry}}",
        r"\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor}",
        r"\pagestyle{fancy}", r"\fancyhf{}", r"\renewcommand{\headrulewidth}{0pt}",
        (r"\cfoot{\thepage}" if center_num else r"\rfoot{\thepage}"),
        r"\lfoot{{\scriptsize " + mark + (" · " + esc(foot) if foot else "") + "}}",
        r"\setlength{\parindent}{0pt}", r"\setlength{\parskip}{3pt}", r"\setlength{\emergencystretch}{3em}",
        r"\setlength{\arraycolsep}{4pt}",
        r"\setcounter{secnumdepth}{" + ("1" if numbered else "0") + "}",
        r"\makeatletter",
        r"\renewcommand\section{\@startsection{section}{1}{\z@}{" + before + "}{" + after + "}"
        + "{\\normalfont\\" + size + r"\bfseries\raggedright}}",
        r"\makeatother",
        r"\setlist[enumerate,1]{label=" + P.get("subtask.label") + ",itemsep=" + str(P.get("subtask.itemsep_pt"))
        + r"pt,topsep=3pt,parsep=2pt}",
        r"\setlist[itemize,1]{itemsep=2pt,topsep=3pt}",
        r"\newcommand{\checkbox}[1]{$\square$\,#1}",
        r"\newcommand{\note}[1]{{\footnotesize #1\par}}",
        ""])


def heading_text(t: MainTask, P: Profile) -> str:
    if not TITLE_RE.match(t.title):
        raise GenerationError(f"heading topic {t.title!r} contains unsupported characters")
    sep = P.get("heading.breakdown_separator")
    return P.get("heading.template").format(topic=t.title, breakdown=sep.join(str(i.points) for i in t.items),
                                            total=t.points)


def heading(t: MainTask, P: Profile) -> str:
    return rf"\setcounter{{section}}{{{t.number - 1}}}\section{{{heading_text(t, P)}}}"


def transform(s: str, resolutions: tuple[str, ...]) -> str:
    """Typographic resolution 'inline_short_displays' (profile overflow policy): short centred displays become
    inline formulas. Content is unchanged; exam and solutions use the same transformed text."""
    if "inline_short_displays" in resolutions:
        return SHORT_DISPLAY.sub(lambda m: " $" + m.group(1).rstrip(".,; ") + "$" + _trail(m.group(1)) + " ", s)
    return s


def _trail(s: str) -> str:
    s = s.rstrip()
    return s[-1] if s and s[-1] in ".,;" else ""


# ============================================================================================== page plan
def pages_of(tasks: list[MainTask], page_plan: list[dict[str, Any]]) -> dict[str, list[MainTask]]:
    by_num = {t.number: t for t in tasks}
    return {p["role"]: [by_num[n] for n in p["tasks"]] for p in page_plan}


def task_numbers(page_plan: list[dict[str, Any]], role: str) -> list[int]:
    return next(p["tasks"] for p in page_plan if p["role"] == role)


def _range(nums: list[int]) -> str:
    return f"{nums[0]}" if len(nums) == 1 else f"{nums[0]}--{nums[-1]}"


# ============================================================================================== cover
def cover(tasks: list[MainTask], page_plan: list[dict[str, Any]], cfg: dict[str, Any], P: Profile) -> list[str]:
    ex = cfg["exam"]
    total = sum(t.points for t in tasks)
    media = {r: P.get(f"answer_medium.{r}") for r in ("compact_tasks", "true_false", "proof_critique")}
    if set(media.values()) - set(MEDIUM):
        raise GenerationError(f"unknown answer medium in the style profile: {media}")
    tf_n, pr_n = task_numbers(page_plan, "true_false")[0], task_numbers(page_plan, "proof_critique")[0]
    cn = _range(task_numbers(page_plan, "compact_tasks"))
    rows = P.get("cover.points_table_rows")
    if len(rows) != 3:
        raise GenerationError("points table needs exactly three rows (header, points, achieved)")
    row_h = float(P.get("cover.identity_row_height_mm"))
    fields = P.get("cover.identity_fields")
    nums = " & ".join(str(t.number) for t in tasks)
    pts = " & ".join(str(t.points) for t in tasks)
    blank = " & ".join("" for _ in tasks)
    col = r">{\centering\arraybackslash}p{10.5mm}"
    out = [r"\thispagestyle{fancy}", r"\vspace*{8mm}", r"\begin{center}",
           r"{\LARGE " + esc(P.get("cover.title")) + r"\par}\vspace{1mm}",
           r"{\small " + esc(ex["semester"]) + r"\par}\vspace{6mm}",
           r"{\large " + esc(ex["module"]) + r"\par}\vspace{2mm}",
           r"{\large Übung zum Midterm\par}",
           r"\end{center}", r"\vspace{7mm}",
           r"{\centering\Large\bfseries Hinweise\par}\vspace{2mm}",
           r"\begin{itemize}",
           r"\item " + esc(f"Bearbeitungszeit: {ex['duration_minutes']} Minuten; erreichbar sind {total} Punkte "
                           "(Übungseinstellungen, keine Angaben zur echten Klausur)."),
           r"\item " + esc(f"Hilfsmittel: {ex['aids']}."),
           r"\item " + esc(f"Aufgaben {cn}: Bearbeitung {MEDIUM[media['compact_tasks']]}; geben Sie Rechenwege und "
                           "Begründungen an."),
           r"\item " + esc(f"Aufgabe {tf_n}: Ankreuzen und Begründung {MEDIUM[media['true_false']]} "
                           "(Kästchen und Linien unter jeder Aussage)."),
           r"\item " + esc(f"Aufgabe {pr_n}: Beurteilung und Berichtigung des Beweises "
                           f"{MEDIUM[media['proof_critique']]}."),
           r"\item Beschriften Sie jedes separate Blatt mit Ihrem Namen.",
           r"\item " + esc("Diese Probeklausur ist inoffiziell und automatisch erzeugt. Sie stammt nicht von der "
                           "Hochschule oder den Lehrenden; Aufgaben, Umfang und Schwierigkeit der echten Klausur "
                           "können abweichen."),
           r"\end{itemize}", r"\vfill", r"\begin{center}",
           r"\begin{tabular}{|m{27mm}|m{98mm}|}\hline"]
    for f in fields:
        out.append(esc(f) + rf" & \rule{{0pt}}{{{row_h}mm}} \\ \hline")
    out += [r"\end{tabular}", r"\end{center}", r"\vspace{16mm}", r"\begin{center}",
            r"\begin{tabular}{|>{\bfseries}m{17mm}||" + "|".join([col] * len(tasks)) + "||" + col + r"|}\hline",
            esc(rows[0]) + " & " + nums + r" & $\Sigma$ \\ \hline",
            esc(rows[1]) + " & " + pts + f" & {total}" + r" \\ \hline",
            esc(rows[2]) + " & " + blank + r" & \rule{0pt}{9mm} \\ \hline",
            r"\end{tabular}", r"\end{center}", r"\vfill", r"\clearpage"]
    return out


# ============================================================================================== exam pages
def compact_page(tasks: list[MainTask], P: Profile, res: tuple[str, ...]) -> list[str]:
    out = []
    for t in tasks:
        out.append(heading(t, P))
        if t.intro:
            out.append(transform(t.intro, res) + r"\par")
        out.append(r"\begin{enumerate}")
        out += [r"\item " + transform(i.text, res) for i in t.items]
        out.append(r"\end{enumerate}")
    out.append(r"\clearpage")
    return out


def answer_lines(n: int, pitch_mm: float) -> str:
    """n ruled justification lines with the reference pitch (grayscale-visible 0.4 pt rules)."""
    line = (r"\noindent\rule{0pt}{" + f"{pitch_mm:.1f}" + r"mm}{\color{black!60}\rule{\linewidth}{0.4pt}}\par"
            r"\nopagebreak")
    return r"{\setlength{\parskip}{0pt}\setlength{\lineskip}{0pt}" + line * n + "}"


def true_false_page(t: MainTask, P: Profile, res: tuple[str, ...]) -> list[str]:
    n = int(P.get("true_false.statements"))
    if len(t.items) != n:
        raise GenerationError(f"true/false task has {len(t.items)} statements, profile requires {n}")
    yes, no = P.get("true_false.checkbox_labels")
    lines = int(P.get("true_false.lines_per_statement"))
    pitch = float(P.get("true_false.line_spacing_mm"))
    gap = float(P.get("true_false.gap_after_statement_mm"))
    # statement line, check-box line directly below (one baselineskip), ruled lines at the reference pitch; the
    # profile gap is the clear space between the last ruled line and the top of the next statement
    out = [heading(t, P), transform(t.intro, res) + r"\par",
           r"\begin{enumerate}[itemsep=0pt,parsep=0pt,topsep=4pt]"]
    for it in t.items:
        out.append(r"\item " + it.text + r"\par\nopagebreak")
        out.append(r"\checkbox{" + esc(yes) + r"}\quad\checkbox{" + esc(no) + r"}\par\nopagebreak")
        out.append(answer_lines(lines, pitch) + rf"\vspace{{\dimexpr {gap}mm-0.3\baselineskip\relax}}")
    out += [r"\end{enumerate}", r"\clearpage"]
    return out


ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]


def proof_steps(steps: list[dict[str, Any]], gap_mm: float | None = None) -> list[str]:
    out = [r"\begin{enumerate}[label=\roman*.,align=right,leftmargin=3.2em,itemsep=" + ("0pt" if gap_mm else "2pt")
           + "]"]
    for s in steps:
        out.append(r"\item " + s["text"] + (rf"\par\vspace{{{gap_mm}mm}}" if gap_mm else ""))
    out.append(r"\end{enumerate}")
    return out


def proof_page(t: MainTask, P: Profile, res: tuple[str, ...]) -> list[str]:
    if P.get("proof_critique.step_numbering") != "roman":
        raise GenerationError("only roman step numbering is supported")
    pd = t.data["proof"]
    out = [heading(t, P), transform(t.intro, res) + r"\par",
           r"{\setlength{\leftskip}{1.5em}\textbf{Behauptung:} " + pd["claim"] + r"\par",
           r"\textbf{Beweisvorschlag:}\par}"]
    out += proof_steps(pd["steps"])
    out.append(r"\begin{enumerate}")
    out += [r"\item " + i.text for i in t.items]
    out.append(r"\end{enumerate}")
    if not P.get("proof_critique.copy_of_steps"):
        raise GenerationError("the proof page requires the copy of the steps (profile copy_of_steps)")
    out += proof_steps(pd["steps"], float(P.get("proof_critique.copy_gap_mm")))
    return out


def mock_exam(tasks: list[MainTask], page_plan: list[dict[str, Any]], cfg: dict[str, Any], P: Profile,
              res: tuple[str, ...] = ()) -> str:
    pg = pages_of(tasks, page_plan)
    out = [preamble(P, "", res), r"\begin{document}"] + cover(tasks, page_plan, cfg, P)
    out += compact_page(pg["compact_tasks"], P, res)
    out += true_false_page(pg["true_false"][0], P, res)
    out += proof_page(pg["proof_critique"][0], P, res)
    out.append(r"\end{document}")
    return "\n".join(out)


# ============================================================================================== solutions
def _pts(x: float) -> str:
    return (f"{x:g}").replace(".", ",")


def _marking(it: Any) -> str:
    crit = "; ".join(f"{c} ({_pts(p)} P.)" for c, p in it.marking)
    return r"\note{\textit{Bewertungsvorschlag (Übung):} " + crit + "}"


def _level(it: Any) -> str:
    return r"\note{\textit{Prüfstufe:} " + LEVEL_DE[it.verification] + ".}"


def solutions(tasks: list[MainTask], page_plan: list[dict[str, Any]], cfg: dict[str, Any], P: Profile,
              scenario: str, res: tuple[str, ...] = (), scope: dict[str, Any] | None = None) -> str:
    ex = cfg["exam"]
    out = [preamble(P, "Lösungsvorschlag", res), r"\begin{document}",
           r"\begin{center}{\LARGE Lösungsvorschlag\par}\vspace{1mm}{\large " + esc(P.get("cover.title")) + " · "
           + esc(ex["module"]) + " · " + esc(ex["semester"]) + r"\par}\vspace{1mm}{\small "
           + esc(scenario_label(scenario, scope)) + r"\par}\end{center}",
           r"\note{" + esc(
               "Inoffiziell und automatisch erzeugt. Die Bewertungsvorschläge sind eine generierte Übungs-"
               "Bewertungshilfe (kein offizielles Bewertungsschema); sie ergeben zusammen genau "
               f"{sum(t.points for t in tasks)} Punkte. Prüfstufen: „nachgerechnet“ = Ergebnis auf einem separaten "
               "Prüfpfad unabhängig neu berechnet bzw. Wahrheitswert durch vollständige Fallprüfung bestimmt; "
               "„Muster“ = Argumentationstext nach geprüftem Muster, nicht formal verifiziert. Kein Sprachmodell "
               "beteiligt; keine menschliche Prüfung.") + "}"]
    pg = pages_of(tasks, page_plan)
    for t in pg["compact_tasks"]:
        out.append(heading(t, P))
        if t.intro:
            out.append(transform(t.intro, res) + r"\par")
        if t.sol_intro:
            out.append(t.sol_intro + r"\par")
        out.append(r"\begin{enumerate}")
        for it in t.items:
            out.append(r"\item " + transform(it.text, res) + r" \hfill {\small(" + str(it.points) + r" P.)}\par")
            out.append(r"\textbf{Lösung:} " + it.answer + r"\par")
            if it.depends_on:
                labs = ", ".join(f"({d})" for d in it.depends_on)
                out.append(r"\note{\textit{Folgefehler:} baut auf " + labs + r" auf; bei falschem Zwischenergebnis "
                           r"wird die korrekte Weiterrechnung bewertet.}")
            out += [_marking(it), _level(it)]
        out.append(r"\end{enumerate}")
    t = pg["true_false"][0]
    out += [heading(t, P), r"\begin{enumerate}"]
    for it in t.items:
        head, _, rest = it.answer.partition(":")
        out.append(r"\item " + it.text + r" \hfill {\small(" + str(it.points) + r" P.)}\par")
        out.append(r"\textbf{Lösung:} \textbf{" + esc(head.strip().lower()) + "}. " + rest.strip() + r"\par")
        out += [_marking(it), _level(it)]
    out.append(r"\end{enumerate}")
    t = pg["proof_critique"][0]
    pd = t.data["proof"]
    out += [heading(t, P), r"\textbf{Behauptung:} " + pd["claim"] + r"\par", r"\textbf{Beweisvorschlag} (mit Beurteilung):"]
    out.append(r"\begin{enumerate}[label=\roman*.,align=right,leftmargin=3.2em]")
    for s in pd["steps"]:
        verdict = r"\textit{korrekt}" if s["valid"] else r"\textit{fehlerhaft:} " + s["reason"]
        out.append(r"\item " + s["text"] + r"\newline $\to$ " + verdict)
    out.append(r"\end{enumerate}")
    out.append(r"\note{" + esc("Maßstab für (a): Ein Schritt ist einzeln betrachtet korrekt, wenn seine Aussage aus "
                               "den Voraussetzungen der Behauptung und den von ihm benutzten früheren Schritten folgt, "
                               "diese als gegeben angenommen (auch wenn ein früherer Schritt selbst fehlerhaft ist).")
               + "}")
    out.append(r"\begin{enumerate}")
    for it in t.items:
        out.append(r"\item " + it.text + r" \hfill {\small(" + str(it.points) + r" P.)}\par")
        out.append(r"\textbf{Lösung:} " + it.answer + r"\par")
        out += [_marking(it), _level(it)]
    out += [r"\end{enumerate}", r"\end{document}"]
    return "\n".join(out)


# ============================================================================================== report
def _pct(x: Any, d: int = 1) -> str:
    return "--" if x is None else f"{100 * float(x):.{d}f}\\,\\%".replace(".", ",")


def _num(x: Any, d: int = 2) -> str:
    return "--" if x is None else f"{float(x):.{d}f}".replace(".", ",")


def _rank_of(ranking: list[dict[str, Any]], unit: str) -> str:
    r = next((x for x in ranking if x["unit"] == unit), None)
    return "--" if r is None else f"{r['rank']}{'*' if r.get('tied') else ''}"


def _hist_support(reg: dict[str, Any], key: str) -> str:
    items = reg[key].get("historical") or []
    same = sorted({h["item"].split("/")[0] for h in items if h["relation"] == "same_grammar"})
    rel = sorted({h["item"].split("/")[0] for h in items if h["relation"] != "same_grammar"})
    return (f"gleiches Format in {len(same)} von 6 synthetischen Beispielen ({', '.join(same) or 'keinem'}); verwandte Formate in "
            f"{len(rel)} weiteren ({', '.join(rel) or 'keinem'})")


def chunked(colspec: str, header: str, rows: list[str], n: int = 8) -> list[str]:
    """Long report tables as consecutive blocks of n rows (a tabular cannot break across pages)."""
    out = []
    for k in range(0, len(rows), n):
        out += [r"{\footnotesize\setlength{\tabcolsep}{3pt}\begin{tabular}{" + colspec + r"}\toprule",
                header + r" \midrule"] + rows[k:k + n] + [r"\bottomrule\end{tabular}}\par"]
    return out


def _decision_row(d: dict[str, Any]) -> str:
    opts = sorted(d["options"].items(), key=lambda kv: -kv[1].get("p_full", 0))
    cells = "; ".join(f"{esc_id(k)}: {_num(o.get('p_full'))} / {_num(o.get('p_no_notes'))} / "
                      f"{_num(o.get('p_no_exercises'))}" for k, o in opts[:4]) + ("; \\dots" if len(opts) > 4 else "")
    changed = []
    if d["selected_without_notes"] != d["selected"]:
        changed.append("ohne Aufschrieb: " + esc_id(d["selected_without_notes"]))
    if d["selected_without_exercises"] != d["selected"]:
        changed.append("ohne Übungen: " + esc_id(d["selected_without_exercises"]))
    return (r"{\ttfamily\footnotesize " + esc_id(d["decision"]) + "} & " + (r"gleichverteilt" if d["uniform"] else cells)
            + " & " + esc_id(d["selected"]) + " & " + (", ".join(changed) or "unverändert") + r" \\")


ASPECT_DE = {"placement": "Platzierung", "combination": "Kombination", "frequency": "Häufigkeit",
             "difficulty": "Schwierigkeit", "points": "Punkte"}


def instructor_section(ctx: dict[str, Any]) -> list[str]:
    """Section 2a (v3.1): owner-reported scope and formats kept apart from historical evidence, current course
    evidence and the statistical prediction; how each format is realised in this exam and what stays unknown."""
    from exampredict.generator.v3.planner import load_yaml

    pay, cfg, tasks = ctx["payload"], ctx["cfg"], ctx["tasks"]
    freg, _ = load_yaml(cfg["registries"]["instructor_formats"])
    recs = (pay.get("instructor_information") or {}).get("records") or []
    gate = (ctx["gates"].get("instructor_formats") or {}).get("formats") or {}
    scope = pay.get("scope") or {}
    out = [r"\section*{2a. Hinweise zur Klausur (vom Eigentümer weitergegeben) und ihre Umsetzung}"]
    for r in recs:
        out.append(esc(f"Quelle: Eintrag {r['record_id']} ({r['source']}; weitergegeben am {r['relayed_on']}, Datum "
                       f"der Aussage {r['stated_on'] or 'unbekannt'}). Status: vom Eigentümer weitergegeben – kein "
                       "Dokumentnachweis, kein verifiziertes Protokoll. Die Angaben verändern keine Zahl der Prognose "
                       "(B3/B5/F1) und werden nie für historische Klausuren oder Backtests verwendet.") + r"\par")
    if scope.get("confirmed"):
        lu = scope.get("lecture_units") or {}
        inc = lu.get("included") or [0]
        out.append(esc(f"Bestätigter Umfang: Vorlesungseinheiten {min(inc)}–{max(inc)}; Einheit(en) "
                       f"{', '.join(map(str, lu.get('excluded') or []))} (Vektorräume/Lineare Algebra) ausgeschlossen. "
                       "Deren Folien und Mitschrift-Abschnitte bleiben für die Abschlussklausur unverändert erhalten; "
                       "Material der Einheiten 1–18 in denselben Dokumenten bleibt relevant.") + r"\par")
    reported = {f["kind"]: f for r in recs for f in r["formats"]}
    out.append(r"\begin{itemize}")
    for kind in FORMAT_ORDER:
        if kind not in reported:
            continue
        f, spec, g = reported[kind], freg["formats"][kind], gate.get(kind) or {}
        unk = ", ".join(ASPECT_DE.get(a, a) for a in f.get("unknown") or [])
        det = "; ".join(f.get("details_de") or f.get("details") or [])
        hist = spec["historical"]
        h_items = "; ".join(f"{x['item']}: {x['note']}" for x in hist.get("items") or []) or "keine"
        h_rel = "; ".join(f"{x['item']}: {x['note']}" for x in hist.get("related") or [])
        cur = "; ".join(spec.get("current") or []) or "keine"
        out.append(r"\item \textbf{" + esc(f"„{f['original_term_de']}“") + "} " + esc(
            "(Vorkommen laut Eigentümer bestätigt" + (f"; {det}" if det else "")
            + (f"; Verständnis des Eigentümers: {f['owner_understanding']}" if f.get("owner_understanding") else "")
            + (f"; unbekannt: {unk}" if unk else "") + ").") + r"\newline")
        out.append(r"{\small " + esc(f"Historisch: {hist['frequency']}. {h_items}."
                                    + (f" Verwandt: {h_rel}." if h_rel else "")) + r"}\newline")
        out.append(r"{\small " + esc(f"Aktueller Kurs: {cur}.") + r"}\newline")
        out.append(r"{\small " + esc(f"Umsetzung hier: Aufgabe(n) {', '.join(g.get('items') or []) or '–'} "
                                    f"({g.get('points', 0)} Punkte). {spec['interpretation']}.") + "}")
    out.append(r"\end{itemize}")
    summ = gate.get("_summary") or {}
    fixed = sum(t.points for t in tasks if t.role in ("true_false", "proof_critique"))
    out.append(esc(f"Gewicht: Die formatbedingten Teile auf Seite 2 umfassen {summ.get('page2_format_points', 0)} "
                   f"Punkte (Obergrenze {summ.get('cap')}); sie ersetzen dort die optionalen Teile von v3 "
                   "(Nullstellen bzw. mehrere Lösungen) innerhalb derselben Aufgaben. Wahr/Falsch- und Beweisseite "
                   f"({fixed} Punkte) gehören unverändert zur Demo-Architektur. Themenbudget, Toleranz und "
                   "Prognose bleiben unverändert (Abschnitt 3); kein Format erhält zusätzliches Themengewicht.")
               + r"\par")
    return out


def prediction_report(ctx: dict[str, Any]) -> str:
    """ctx: group, record, payload, rankings, cfg, cfg_sha, profile, scenario, seed, label, final_seed, tasks,
    page_plan, plan_record, registries (grammar registry dict), gates (dict of gate results), resolutions."""
    g, rec, pay = ctx["group"]["group"], ctx["record"], ctx["payload"]
    cfg, P, tasks, pr = ctx["cfg"], ctx["profile"], ctx["tasks"], ctx["plan_record"]
    reg = ctx["registries"]
    plan = pr["plan"]
    hist = pay["historical"]
    tgt = pr["targets"]
    tol = cfg["budget"]["tolerance"]
    from exampredict.generator.v3.planner import tolerance

    realized: dict[str, int] = {}
    for t in tasks:
        for k, v in t.topic_points().items():
            realized[k] = realized.get(k, 0) + v
    topics = sorted(set(tgt) | set(realized) | set(hist["share_B5_mean"]), key=lambda u: (-tgt.get(u, 0), u))
    gates = ctx["gates"]
    scope = pay.get("scope") or {}
    label = scenario_label(ctx["scenario"], scope)
    release = str(cfg.get("generator_release", "3"))
    formats_on = bool((cfg.get("registries") or {}).get("instructor_formats"))
    legacy = release == "3"            # v3 report format
    seed_note = (" (vorab in generator\\_v3.yaml festgelegt und committet)" if legacy else
                 " (vorab in " + esc(Path(ctx.get("cfg_file") or "").name) + " festgelegt und committet)")
    out = [preamble(P, "Prognosebericht"), r"\begin{document}",
           r"\begin{center}{\LARGE Prognosebericht zur Probeklausur\par}\vspace{1mm}{\small "
           + esc(label) + " · Variante " + esc(ctx["variant"])
           + r" · Generator v" + esc(release) + r"\par}"
           r"\end{center}",
           r"\section*{1. Grundlage, Integrität und Einstellungen}",
           r"{\small\begin{tabular}{@{}p{4.0cm}p{10.5cm}@{}}",
           r"Prognose & {\ttfamily\footnotesize " + esc_id(rec["prediction_id"]) + r"} \\",
           r"Gruppe / Status & {\ttfamily\footnotesize " + esc_id(g["comparison_group"]) + r"} · Workflow A · "
           + esc(rec["status"]) + r" (vorläufig, nicht research-grade) \\",
           r"Integrität & Payload-SHA-256 {\ttfamily\footnotesize " + esc_id(rec["payload_sha256"][:32]) + r"\dots} beim "
           r"Laden gegen die eingefrorene Gruppe geprüft; Prognose unverändert \\",
           r"Stichtag / eingefroren & " + esc(g["information_cutoff"]) + " / " + esc(g["created_at"]) + r" \\",
           r"Szenario / Variante & " + esc(ctx["scenario"]) + " / " + esc(ctx["variant"])
           + (" (Historie + Lehrplan + Aufschrieb)" if ctx["variant"] == "C" else "") + r" \\",
           r"Generator & v" + esc(release) + r", Konfiguration {\ttfamily\footnotesize "
           + (esc(ctx.get("cfg_file") or "") + " " if not legacy else "") + esc(ctx["cfg_sha"][:16]) + r"\dots}, "
           r"Registries: Grammatiken {\ttfamily\footnotesize " + esc(pr["registries"]["grammars"][:10]) + r"}, Methoden "
           r"{\ttfamily\footnotesize " + esc(pr["registries"]["methods"][:10]) + r"} \\",
           r"Stilprofil & " + esc(f"{P.style_id}@{P.version}") + r" (Demo), SHA {\ttfamily\footnotesize "
           + esc(P.sha256[:16]) + r"\dots} \\",
           r"Seed & " + esc(str(ctx["seed"])) + (seed_note if ctx["final_seed"] else " (Test-/Entwicklungsseed)")
           + r" \\",
           r"Übungseinstellungen & " + esc(f"{cfg['exam']['duration_minutes']} Minuten, "
                                          f"{cfg['exam']['total_points']} Punkte (synthetische Vorgaben, "
                                          "keine bestätigten Parameter der echten Klausur)") + r" \\",
           r"\end{tabular}}",
           r"\section*{2. Themenprognose und Aufgabenerzeugung}",
           esc("Die statistische Prognose (B3 Auftreten, B5 Punkteanteil, Fusion F1 zu Relevanz-Index und "
               "Blueprint-Allokation) arbeitet auf Themenebene. Sie sagt keine einzelnen Aufgaben vorher. Die "
               "Aufgaben dieser Probeklausur entstehen durch eine eingeschränkte Erzeugung: Themenbudgets aus der "
               "eingefrorenen Allokation, Aufgabengrammatiken mit synthetischen Belegen, eine transparente Evidenz-Heuristik "
               "auf Methodenebene (method_kind: heuristic, kein trainiertes Modell) und seeded Zufall. Keine "
               "Aufgabe ist von einem Machine-Learning-Modell einzeln vorhergesagt.") + r"\par",
           esc("Die vierseitige Demo-Architektur (Deckblatt; Seite 2 vier Rechenaufgaben; Seite 3 Wahr/Falsch; "
               "Seite 4 Beweiskritik) ist ein synthetisches Übungsformat, keine Vorhersage des "
               "Formats der echten Klausur. " + (
                   "Im synthetischen Formatbeispiel kommen Wahr/Falsch-Fragen, Fehlersuche, "
                   "Parameteraufgaben und ein \u201egeführter Beweis\u201c mit vorgegebenen Schritten vor; "
                   "Platzierung, Kombination, Häufigkeit, Schwierigkeit und Punkte sind unbekannt (Abschnitt 2a)."
                   if formats_on else
                   "Wahr/Falsch- und Beweisseite sind daher kein sicherer künftiger Klausurinhalt.")) + r"\par",
           r"\begin{itemize}",
           r"\item Wahr/Falsch: " + esc(_hist_support(reg, "true_false")) + ". " + esc(
               "Ohne die Formatvorgabe wäre dieses Format nicht zwingend enthalten; die Themen der Aussagen sind "
               "Teil der Budgetrechnung."),
           r"\item Beweiskritik: " + esc(_hist_support(reg, "proof_critique")) + ". " + esc(
               "Im synthetischen Beispiel ist Fehlersuche vorgegeben, die Behauptung wird nach Thema und Evidenz gewählt."),
           r"\end{itemize}"]
    if formats_on:
        out += instructor_section(ctx)
    out += [
           r"\section*{3. Themenbudget (alle bewerteten Teile, Toleranz vorab festgelegt)}",
           r"{\small\setlength{\tabcolsep}{3.5pt}\begin{tabular}{@{}lrrccrrrrl@{}}\toprule",
           r"Thema & B3 & B5 & Rang A/B/C & Allok. & Ziel & Ist & Abw. & Tol. & Status \\ \midrule"]
    for u in topics:
        occ = (hist["occurrence_B3"].get(u) or {}).get("p")
        sh = hist["share_B5_mean"].get(u)
        tv, rv = tgt.get(u, 0.0), realized.get(u, 0)
        dv = rv - tv
        tl = tolerance(tv, tol)
        ok = abs(dv) <= tl + 1e-9 and (tv > 0 or rv == 0)
        alloc = pay["variant_output"]["blueprint_allocation"].get(u)
        out.append(f"{esc(u)} & {_pct(occ, 0)} & {_pct(sh)} & {_rank_of(ctx['rankings']['A'], u)}/"
                   f"{_rank_of(ctx['rankings']['B'], u)}/{_rank_of(ctx['rankings']['C'], u)} & {_pct(alloc)} & "
                   f"{_num(tv, 1)} & {rv} & {'+' if dv > 0 else ''}{_num(dv, 1)} & {tl if tv else 0} & "
                   + ("ok" if ok else r"\textbf{verletzt}") + r" \\")
    out += [r"\bottomrule\end{tabular}}",
            r"\par\note{" + esc(
                f"B3: modellbasierte Auftretensschätzung (nicht kalibriert); B5: historischer mittlerer Punkteanteil; "
                f"Ränge des Relevanz-Index der Varianten A/B/C (* = gleichauf); Allok.: eingefrorene Blueprint-"
                f"Allokation (keine Wahrscheinlichkeit). Ziel = Allokation x {cfg['exam']['total_points']} Punkte. "
                f"Ist = Punkte aller bewerteten Teile mit diesem Primärthema (Seite 2, Wahr/Falsch-Aussagen, "
                f"Beweiskritik; keine Doppelzählung). Toleranz je Thema max({tol['per_topic_abs_min']}, "
                f"ceil({tol['per_topic_rel']} x Ziel)); Summe |Abw.| = {plan['abs_dev']}, TVD = {plan['tvd']} "
                f"Punkte (Grenze {tol['aggregate_tvd_points']}).") + "}",
            esc(f"Aktueller Umfang: {label.removeprefix('Umfang: ')}. Planer: "
                f"{pr['enumerated_plans']} Pläne aufgezählt, {pr['feasible_plans']} innerhalb der Toleranz, "
                f"{len(pr['eligible_plans'])} nahe am besten Plan (Summe |Abw.| <= {pr['best_abs_dev']} + "
                f"{cfg['budget']['planner']['near_optimal_slack_points']}); daraus seeded gezogen mit Gewicht "
                "Klassen-Prior x Evidenzindex.") + r"\par",
            r"{\small\begin{tabular}{@{}lp{6.0cm}rrrr@{}}\toprule",
            r"Plan & Seite-2-Klassen / Beweisthema & Summe |Abw.| & p & p o.\,A. & p o.\,Ü. \\ "
            r"\midrule"]
    plan_dec = next(d for d in pr["decisions"] if d["decision"] == "plan")
    for k, o in sorted(plan_dec["options"].items()):
        mark = r" $\leftarrow$" if k == plan_dec["selected"] else ""
        out.append(f"{k}{mark} & {esc(', '.join(o['classes']))} / {esc(o['proof_topic'])} & {_num(o['abs_dev'])} & "
                   f"{_num(o['p_full'])} & {_num(o['p_no_notes'])} & {_num(o['p_no_exercises'])}" + r" \\")
    out += [r"\bottomrule\end{tabular}}",
            r"\section*{4. Aufgaben, Grammatiken und Evidenz}"]
    ev = pr["evidence"]
    for t in tasks:
        out.append(r"\subsection*{Aufgabe " + str(t.number) + ": " + esc(t.title) + f" ({t.points} Punkte)" + "}")
        greg = reg["grammars"].get(t.grammar) or reg.get(t.grammar) or {}
        hist_items = "; ".join(f"{h['item']} ({h['relation']})" for h in greg.get("historical") or []) or "keine"
        out.append(r"{\small\begin{tabular}{@{}p{3.0cm}p{11.4cm}@{}}")
        out.append(r"Rolle / Grammatik & " + esc(t.role) + r" / {\ttfamily " + esc_id(t.grammar) + r"} \\")
        out.append(r"Historische Belege & " + esc(hist_items) + r" \\")
        for it in t.items:
            ms = ", ".join(it.methods)
            out.append(f"({it.label}) {it.points} P. {esc(it.topic)} & " + r"{\footnotesize\ttfamily " + esc_id(ms)
                       + "} · " + esc(it.verification) + r" \\")
        out.append(r"\end{tabular}}")
    out += [r"\section*{5. Methodenevidenz (Quellenrollen)}",
            r"\note{" + esc(
                "Index je Methode = gewichtete, gesättigte Komponenten (Vorlesung 0,25 / Übungen 0,5 / Lösungen 0,25 / "
                "Aufschrieb 0,5). Aufschrieb: deduplizierte Evidenzgruppen der eingefrorenen Prognose, gewichtet nach "
                "Art und Unsicherheit; Kopien zählen nicht, Prüfungshinweise ohne notierten Sprecher (E168) haben "
                "Gewicht 0. Übungs-IDs zählen nur, wenn sie in der eingefrorenen Prognose vorkommen.") + "}",
            ]
    rows = []
    for m, e in sorted(ev.items()):
        lec = ", ".join(x.replace("demo-slides.pdf p. ", "F.") for x in e["lecture_pages"]) or "--"
        exs = ", ".join(x.replace("root:", "").replace("demo-Übungen.pdf#week", "Ü").replace(
            "demo-Zusatzübungen.pdf#week", "Z") for x in e["exercises"]) or "--"
        sol = ", ".join(f"S.{p}" for p in e["solution_pages"]) or "--"
        grp = esc(", ".join(f"{x['group']}" for x in e["note_groups"][:4])) + (
            r" \dots" if len(e["note_groups"]) > 4 else "")
        rows.append(r"{\ttfamily " + esc_id(m) + "} & " + esc(lec) + " & " + esc(exs) + " & " + esc(sol) + " & "
                    + (grp if e["note_groups"] else "--") + " & "
                    + f"{_num(e['index'])} ({_num(e['index_without_notes'])}/{_num(e['index_without_exercises'])})"
                    + r" \\")
    out += chunked(r"@{}p{3.0cm}p{2.0cm}p{3.4cm}p{1.1cm}p{2.4cm}p{1.8cm}@{}",
                   r"Methode & Vorlesung & Übungen & Lösung & Aufschrieb-Gruppen & Index (o.\,A./o.\,Ü.) \\", rows)
    out += [r"\note{" + esc("Synthetische Referenzen: F. = Folien demo-slides.pdf; Ü = Übungsblatt demo-Übungen (Woche.Aufgabe), Z = "
                                "demo-Zusatzübungen; S. = Seite der Übungslösungen; Gruppen-IDs wie in der eingefrorenen "
                                "Prognose (Seitenangaben dort). o. A. = ohne Aufschrieb, o. Ü. = ohne Übungen.") + "}",
            r"\section*{6. Auswahlentscheidungen und kontrafaktische Vergleiche}",
            r"\note{" + esc("Je Entscheidung eine gleichverteilte Zufallszahl u; dieselbe Zahl wird mit den Gewichten "
                            "ohne Aufschrieb bzw. ohne Übungen erneut ausgewertet (lokales Kontrafaktum, spätere "
                            "Entscheidungen werden nicht neu simuliert). Angegeben: p mit / ohne Aufschrieb / ohne "
                            "Übungen.") + "}"]
    out += chunked(r"@{}p{3.4cm}p{6.2cm}p{2.0cm}p{2.4cm}@{}",
                   r"Entscheidung & Optionen ($p$ / o.\,A. / o.\,Ü.) & gewählt & Kontrafaktum \\",
                   [_decision_row(d) for d in pr["decisions"]])
    dec = [d for d in pr["decisions"] if not d["uniform"]]
    n_notes = sum(d["selected_without_notes"] != d["selected"] for d in dec)
    n_ex = sum(d["selected_without_exercises"] != d["selected"] for d in dec)
    out += [r"\par " + esc(f"Evidenzgewichtete Entscheidungen: {len(dec)}. Ohne Aufschrieb wäre in {n_notes}, ohne "
                          f"Übungen in {n_ex} davon eine andere Option gewählt worden; größte "
                          f"Wahrscheinlichkeitsänderung durch den Aufschrieb "
                          f"{_num(max([d['max_abs_delta_notes'] for d in dec] or [0]))}, durch die Übungen "
                          f"{_num(max([d['max_abs_delta_exercises'] for d in dec] or [0]))}.") + r"\par",
            r"\section*{7. Validierung}", r"\begin{itemize}"]
    for name, res_ in gates.items():
        ok = not res_["problems"]
        out.append(r"\item " + esc(res_["title"]) + ": " + ("bestanden" if ok else r"\textbf{nicht bestanden}")
                   + (" -- " + esc("; ".join(res_["problems"][:3])) if not ok else "")
                   + (" (" + esc(res_["detail"]) + ")" if res_.get("detail") else ""))
    out += [r"\item " + esc("Verwendete Layout-Auflösungen: " + (", ".join(ctx["resolutions"]) or "keine")
                            + " (nur die im Stilprofil vorab erlaubten)."),
            r"\end{itemize}",
            r"\section*{8. Grenzen}", r"\begin{itemize}",
            r"\item " + esc("Die Prognose ist vorläufig (Workflow A) und auf Themenebene; Punkte je Thema sind eine "
                            "Gestaltungsvorgabe aus der Allokation, keine Wahrscheinlichkeit."),
            r"\item " + esc("Die Evidenzgewichte sind eine dokumentierte Heuristik (keine geschätzten Parameter); sie "
                            "verschieben Auswahlwahrscheinlichkeiten, garantieren aber keine Ähnlichkeit zur echten "
                            "Klausur."),
            r"\item " + esc("Begründungs- und Beweistexte folgen Mustern; ihre Bausteine sind durch endliche "
                            "Fallprüfung kontrolliert, der Text ist nicht formal verifiziert. Schwierigkeit und "
                            "Bearbeitungszeit sind nicht an Studierenden gemessen."),
            r"\item " + esc("Der Aufschrieb ist studentisch und keine Bestätigung des Prüfungsumfangs; verwendet "
                            "wurden nur Seiten- und Methodenangaben der deduplizierten Evidenzgruppen, kein Inhalt."),
            r"\item " + esc(
                "Der Umfang (Vorlesungseinheiten 1–18, ohne Lineare Algebra) ist vom Eigentümer als Aussage der "
                "Lehrenden weitergegeben, kein Dokumentnachweis; Einheit 19 bleibt für die Abschlussklausur erhalten."
                if scope.get("confirmed") else
                "Der Umfang der Linearen Algebra ist unbestätigt; beide Szenarien sind Annahmen."),
            *([r"\item " + esc(
                "Die Formathinweise sind vom Eigentümer weitergegeben (kein verifiziertes Protokoll). Ihre "
                "Umsetzung hier ist eine Übungsinterpretation aus historischen und aktuellen Belegen; die echte "
                "Klausur kann sie anders umsetzen.")] if formats_on else []),
            r"\end{itemize}", r"\end{document}"]
    return "\n".join(out)
