"""LaTeX documents of a final-exam practice paper: the compact exam and the separate solutions."""
from __future__ import annotations

from typing import Any

from exampredict.generator.final.core import FinalTask
from exampredict.generator.latex import esc

DISCLAIMER = "Inoffizielle Übungsklausur"


def preamble(foot: str) -> str:
    return "\n".join([
        r"\documentclass[a4paper,11pt]{article}", r"\usepackage{fontspec}", r"\usepackage[ngerman]{babel}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[a4paper,left=22mm,right=20mm,top=18mm,bottom=20mm,footskip=10mm]{geometry}",
        r"\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor}",
        r"\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}",
        rf"\lfoot{{\footnotesize {foot}}}\rfoot{{\footnotesize Seite \thepage{{}} von \pageref{{LastPage}}}}",
        r"\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\setlength{\emergencystretch}{3em}",
        r"\setlist[enumerate,1]{label=(\alph*),leftmargin=8mm,labelsep=2.5mm,itemsep=3.5pt,topsep=2pt,"
        r"beginpenalty=10000,midpenalty=-50}",
        r"\interlinepenalty=10000\predisplaypenalty=10000\postdisplaypenalty=5000\widowpenalty=10000\clubpenalty=10000",
        r"\AtBeginDocument{\abovedisplayskip=5pt plus 2pt\belowdisplayskip=5pt plus 2pt"
        r"\abovedisplayshortskip=2pt\belowdisplayshortskip=4pt}",
        r"\begin{document}", ""])


def heading(t: FinalTask, preview: bool = False) -> str:
    pts = "+".join(str(p.points) for p in t.parts)
    exp = f"{pts} = {t.points} Punkte" if len(t.parts) > 1 else f"{t.points} Punkte"
    mark = r" \textit{(Vorbereitung: noch nicht behandelter Stoff)}" if preview else ""
    return rf"\par\medskip\textbf{{Aufgabe {t.number}: {esc(t.title)}}} ({exp}){mark}\par\nopagebreak "


def _parts(texts: list[str]) -> str:
    if len(texts) == 1:
        return texts[0]
    return r"\begin{enumerate} " + " ".join(rf"\item {x}" for x in texts) + r" \end{enumerate}"


def _points_table(tasks: list[FinalTask]) -> str:
    n = len(tasks)
    return (r"\begin{center}\setlength{\extrarowheight}{2pt}\begin{tabular}{|l|" + "c|" * (n + 1) + r"}\hline "
            + "Aufgabe & " + " & ".join(str(t.number) for t in tasks) + r" & Summe \\ \hline "
            + "Punkte & " + " & ".join(str(t.points) for t in tasks) + f" & {sum(t.points for t in tasks)}" + r" \\ \hline "
            + "Erreicht & " + " & ".join([r"\hspace*{8mm}"] * (n + 1)) + r" \\ \hline\end{tabular}\end{center}")


def exam(tasks: list[FinalTask], meta: dict[str, Any], preview: frozenset[str] = frozenset()) -> str:
    out = [preamble(f"{DISCLAIMER} {esc(meta['label'])} -- keine Prüfungsaufgaben der Hochschule"),
           rf"\begin{{center}}{{\Large\bfseries {DISCLAIMER} Mathematik 1}}\\[2pt]",
           rf"{{\normalsize Format der Abschlussklausur {esc(meta['semester'])}}}\\[1pt]",
           rf"{{\small {esc(meta['scope_label'])}}}\end{{center}}",
           rf"\textbf{{Bearbeitungszeit:}} {meta['minutes']} Minuten \hfill \textbf{{Punkte:}} {meta['points']}\par",
           rf"\textbf{{Hilfsmittel:}} {esc(meta['aids'])}\par",
           r"Bearbeiten Sie die Aufgaben auf eigenem Papier. Alle Ergebnisse müssen durch einen nachvollziehbaren Rechenweg "
           r"oder eine Begründung gestützt sein."]
    if meta["limitations"]:
        out.append(r"\par{\small\textbf{Umfang:} " + " ".join(esc(x) for x in meta["limitations"]) + r"\par}")
    out.append(_points_table(tasks))
    for t in tasks:
        out.append(heading(t, f"{t.family}/{t.form}" in preview))
        if t.intro:
            out.append(t.intro + r"\par\nopagebreak ")
        if any(p.text for p in t.parts):
            out.append(_parts([p.text for p in t.parts]))
    return "\n".join([*out, r"\end{document}", ""])


def _solution(p: Any) -> str:
    marks = "; ".join(f"{m}~P.: {txt}" for m, txt in p.marks)
    note = (r" \textit{(Begründungstext, nicht maschinell geprüft)}" if p.level == "template" else "")
    body = p.solution[0]
    for x in p.solution[1:]:                              # a display stays in the paragraph that introduces it
        body += (" " if x.startswith(r"\[") else r"\par ") + x
    return body + rf"\par{{\small\color{{black!65}} [{marks}]{note}\par}}"


def solutions(tasks: list[FinalTask], meta: dict[str, Any], preview: frozenset[str] = frozenset()) -> str:
    out = [preamble(f"Lösungen zur inoffiziellen Übungsklausur {esc(meta['label'])}").replace(
               r"\interlinepenalty=10000", r"\interlinepenalty=0"),
           rf"\begin{{center}}{{\Large\bfseries Lösungen zur inoffiziellen Übungsklausur Mathematik 1}}\\[2pt]",
           rf"{{\small {esc(meta['scope_label'])} -- {esc(meta['label'])}}}\end{{center}}",
           "In eckigen Klammern steht ein Vorschlag für die Punktevergabe. Andere richtige Lösungswege zählen ebenso."]
    for t in tasks:
        out += [heading(t, f"{t.family}/{t.form}" in preview), _parts([_solution(p) for p in t.parts])]
    rows = [rf"{esc(meta['unit_names'][u])} & {round(100 * meta['profile'][u])} & {round(100 * meta['target'][u])} & "
            rf"{round(100 * meta['achieved'][u])} \\" for u in meta["unit_names"]]
    out += [r"\par\bigskip\textbf{Zur Zusammenstellung}\par\nopagebreak "
            "Die Klausur ist eine Übung und keine Vorhersage der Prüfungsaufgaben. Die Themengewichte folgen dem mittleren "
            f"Punkteanteil der {meta['n_finals']} ausgewerteten Abschlussklausuren. Die Themenzuordnung dieser Klausuren ist "
            "maschinell vorgeschlagen und nicht von Menschen bestätigt. Punkte nicht verfügbarer Themen gehen an andere Themen "
            "desselben Blocks (Grundlagen oder Lineare Algebra).",
            r"\begin{center}\small\begin{tabular}{lrrr}\toprule Thema & historisch & Ziel & diese Klausur \\ \midrule "
            + " ".join(rows) + r"\bottomrule\end{tabular}\end{center}"]
    if meta["limitations"]:
        out.append(r"\textbf{Einschränkungen:} " + " ".join(esc(x) for x in meta["limitations"]))
    out.append("Alle Rechenergebnisse wurden mit einem zweiten, unabhängigen Verfahren nachgerechnet. Begründungstexte sind "
               "Vorlagen; sie sind oben gekennzeichnet.")
    return "\n".join([*out, r"\end{document}", ""])
