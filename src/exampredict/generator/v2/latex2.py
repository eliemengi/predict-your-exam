"""LaTeX documents of generator v2 in the layout of the historical midterms (style profile math1_hka_midterm@1):
A4, 10 pt, 30 mm side margins, bold \\Large task headings 'Aufgabe N: Thema (a+b = T Punkte)', labels (a).,
tasks flowing continuously, no answer space (optional), cover page with 'Hinweise' and a points table with
double rules, plain centred page numbers. Always identified as 'Predict Your Exam · Inoffizielle Probeklausur';
no logos, signatures, administrative identifiers or name fields.

All mathematical content comes from the generators (numbers / LaTeX built in code, never document text);
identifiers are escaped with ``latex.esc``. Rendering, safety scan and checks are those of ``latex.py``."""
from __future__ import annotations

import datetime as dt
from typing import Any

from exampredict.generator.latex import esc, esc_id
from exampredict.generator.v2.core import LEVELS, PROOF_TYPES

# geometry calibrated against the historical PDFs (heading cap top 19.8 mm, page-number baseline 288.3 mm;
# see tests/unit/test_phase72_render.py and docs/practice_exams.md)
GEOMETRY = {"left": 30, "right": 30, "top": 19.7, "bottom": 22.0, "footskip": 13.3}

PREAMBLE = r"""\documentclass[a4paper,10pt]{article}
\usepackage{fontspec}
\usepackage[ngerman]{babel}
\usepackage{amsmath,amssymb}
\usepackage[a4paper,left=«L»mm,right=«R»mm,top=«T»mm,bottom=«B»mm,footskip=«F»mm,headheight=12pt,headsep=3mm]{geometry}
\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\cfoot{\thepage}
\lfoot{\textcolor{gray}{\fontsize{6.5}{8}\selectfont Predict Your Exam · Inoffizielle Probeklausur}}
\rfoot{\textcolor{gray}{\fontsize{6.5}{8}\selectfont «FOOT»}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{3em}
\setlength{\arraycolsep}{4pt}
\setlist[enumerate,1]{label=(\alph*).,itemsep=5pt,topsep=3pt}
\setlist[itemize,1]{itemsep=1pt,topsep=2pt}
\makeatletter
\newcommand{\needspace}[1]{\begingroup\setlength{\dimen@}{#1}\vskip\z@\@plus\dimen@\penalty -100\vskip\z@\@plus
 -\dimen@\vskip\dimen@\penalty 9999\vskip -\dimen@\vskip\z@skip\endgroup}
\makeatother
\newcommand{\aufgabe}[1]{\par\needspace{7\baselineskip}\vspace{13pt plus 3pt minus 3pt}{\Large\bfseries\raggedright #1\par}%
\nopagebreak\vspace{4pt}}
\newcommand{\note}[1]{{\footnotesize\color{black!70}#1\par}}
\newenvironment{stretched}{\renewcommand{\arraystretch}{1.6}}{}
"""

DIFFICULTY_DE = {"easy": "leicht", "medium": "mittel", "advanced": "anspruchsvoll"}
SCENARIO_LABEL = {"la_covered_only": "Szenario: LA nur bis zur Einführung (Stand 4.12.)",
                  "la_excluded": "Szenario: ohne Lineare Algebra"}


def preamble(foot: str = "") -> str:
    g = GEOMETRY
    out = PREAMBLE
    for k, v in {"L": g["left"], "R": g["right"], "T": g["top"], "B": g["bottom"], "F": g["footskip"]}.items():
        out = out.replace(f"«{k}»", str(v))
    return out.replace("«FOOT»", foot)


def heading(t: Any, suffix: str = "") -> str:
    pts = [p.points for p in t.parts]
    br = ("+".join(str(x) for x in pts) + f" = {t.points}") if len(pts) > 1 else str(t.points)
    return rf"Aufgabe {t.number}: {t.title} \mbox{{({br} Punkte)}}{suffix}"


def _date_de(iso: str) -> str:
    d = dt.datetime.fromisoformat(iso).date()
    months = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
              "November", "Dezember"]
    return f"{d.day}. {months[d.month - 1]} {d.year}"


def cover(tasks: list[Any], cfg: dict[str, Any], meta: dict[str, str]) -> list[str]:
    ex = cfg["exam"]
    total = sum(t.points for t in tasks)
    n = len(tasks)
    head = " & ".join(str(t.number) for t in tasks)
    pts = " & ".join(str(t.points) for t in tasks)
    blank = " & ".join("" for _ in tasks)
    out = [r"\thispagestyle{fancy}", r"\begin{center}",
           r"{\LARGE " + esc(ex["title"]) + r"}\par\vspace{3mm}",
           r"{\large " + esc(ex["module"]) + r" -- Übung zum Midterm}\par\vspace{1.5mm}",
           esc(f"Wintersemester 2026/27 · Grundlage: eingefrorene Prognose vom {_date_de(meta['cutoff'])}") + r"\par",
           r"{\small " + esc(meta["scenario_label"]) + r"}\par",
           r"\end{center}", r"\vspace{4mm}", r"\begin{center}\textbf{Hinweise}\end{center}", r"\begin{itemize}",
           r"\item " + esc(f"Vorgeschlagene Bearbeitungszeit: {ex['duration_minutes']} Minuten; insgesamt {total} "
                           "Punkte."),
           r"\item Bearbeiten Sie die Aufgaben auf separatem Papier (auf "
           r"diesen Blättern ist kein Platz für Antworten).",
           r"\item Geben Sie Rechenwege und Begründungen vollständig an. Bezüge wie „Verwenden Sie (a)“ dürfen "
           r"mit Ihren eigenen Teilergebnissen bearbeitet werden.",
           r"\item Hilfsmittel: im Beispiel nicht festgelegt. Maßgeblich sind ausschließlich die "
           r"offiziellen Regeln der echten Klausur.",
           r"\item " + esc("Diese Probeklausur ist inoffiziell und automatisch erzeugt (Predict Your Exam, Workflow A, "
                           "vorläufig). Sie stammt nicht von der Hochschule oder den Lehrenden und sagt nichts über "
                           "Inhalt, Umfang oder Schwierigkeit der echten Klausur aus."),
           r"\end{itemize}", r"\vspace{8mm}", r"\begin{center}",
           r"\begin{stretched}\begin{tabular}{|l||" + "c|" * n + r"|c|}\hline",
           r"Aufgabe & " + head + r" & $\Sigma$ \\ \hline\hline",
           r"Punkte & " + pts + f" & {total}" + r" \\ \hline",
           r"Erreicht & " + blank + r" & \\ \hline",
           r"\end{tabular}\end{stretched}", r"\end{center}", r"\vfill",
           r"{\footnotesize\color{black!70} " + esc(
               f"Prognose {meta['prediction_id']} · Generator v2, Stil {meta['style']} · Modus {meta['mode']} · "
               f"Seed {meta['seed']}. Punkte und Dauer sind Gestaltungsvorgaben, keine offiziellen Angaben.")
           + r"\par}", r"\clearpage"]
    return out


def mock_exam(tasks: list[Any], cfg: dict[str, Any], meta: dict[str, str], answer_space: bool = False) -> str:
    out = [preamble(), r"\begin{document}"] + cover(tasks, cfg, meta)
    for t in tasks:
        out.append(r"\aufgabe{" + heading(t) + "}")
        if t.supplemental:
            out.append(r"\note{Ergänzungsaufgabe (Thema ohne Anteil in der Prognose; nur zur Abdeckung des Stoffs).}")
        if t.compound.intro:
            out.append(t.compound.intro + r"\par")
        out.append(r"\begin{enumerate}")
        for p in t.parts:
            out.append(r"\item " + p.text)
            if answer_space:
                out.append(rf"\par\vspace{{{min(9.0, max(2.5, 0.9 * p.points)):.1f}cm}}")
        out.append(r"\end{enumerate}")
    out.append(r"\end{document}")
    return "\n".join(out)


def half_points(shares: list[float], points: int) -> list[int]:
    """Criterion points in half-point units (largest remainder) adding up exactly to ``2 * points``."""
    tot = sum(shares) or 1.0
    raw = [s / tot * points * 2 for s in shares]
    base = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - base[i]))[: points * 2 - sum(base)]:
        base[i] += 1
    return base


def _pts(b: int) -> str:
    return f"{b // 2},5" if b % 2 else str(b // 2)


def _marking(p: Any) -> str:
    if p.task_type in PROOF_TYPES:
        crit = "; ".join(c for c, _ in p.marking)
        return (r"\note{\textit{Bewertungsorientierung (Übung, nicht offiziell; keine exakte Punktvergabe für "
                r"Formulierungen):} " + crit + "}")
    base = half_points([float(s) for _, s in p.marking], p.points)
    items = "; ".join(f"{c} ({_pts(b)} P.)" for (c, _), b in zip(p.marking, base))
    return r"\note{\textit{Bewertungsvorschlag (Übung, nicht offiziell):} " + items + "}"


def _level(p: Any) -> str:
    txt = r"\textit{Prüfstufe:} " + LEVELS[p.verification]
    if p.verification == "template" or p.task_type in PROOF_TYPES:
        txt += (r". Der Begründungs-/Beweistext folgt einem etablierten Muster und ist \emph{nicht} formal "
                r"verifiziert; weder eine KI- noch eine menschliche Prüfung des Textes hat stattgefunden.")
    return r"\note{" + txt + "}"


def solutions(tasks: list[Any], cfg: dict[str, Any], meta: dict[str, str]) -> str:
    out = [preamble("Lösungsvorschlag"), r"\begin{document}",
           r"\begin{center}{\LARGE Lösungsvorschlag}\par\vspace{2mm}{\large " + esc(cfg["exam"]["title"]) + r" -- "
           + esc(cfg["exam"]["module"]) + r"}\par\vspace{1mm}{\small " + esc(meta["scenario_label"]) + r"}\end{center}",
           r"\note{" + esc("Inoffiziell und automatisch erzeugt. Jedes Ergebnis wurde unabhängig maschinell geprüft "
                           "(Prüfstufen: erschöpfend = alle Fälle eines endlichen Bereichs; exakt = unabhängige exakte "
                           "Arithmetik; symbolisch = SymPy; Template = etabliertes Argumentationsmuster mit maschinell "
                           "geprüften Voraussetzungen und Rechenschritten). KI-Durchsicht der Texte: nicht Teil der "
                           "Erzeugung. Menschliche Prüfung: keine. Bewertungsvorschläge sind Übungshilfen, kein "
                           "offizielles Bewertungsschema.") + "}"]
    for t in tasks:
        out.append(r"\aufgabe{" + heading(t) + "}")
        if t.compound.intro:
            out.append(r"{\color{black!75}" + t.compound.intro + r"\par}")
        out.append(r"\begin{enumerate}")
        for p in t.parts:
            out.append(r"\item {\color{black!75}" + p.text + r"} \hfill {\small(" + str(p.points) + r" P.)}\par")
            out.append(r"\textbf{Lösung:} " + p.steps[0] + r"\par")
            out.extend(s + r"\par" for s in p.steps[1:])
            if len(p.answer) > 160 and any(p.answer in s for s in p.steps):
                out.append(r"\textbf{Ergebnis:} wie oben angegeben.\par")    # long result already shown verbatim
            else:
                out.append(r"\textbf{Ergebnis:} " + p.answer + r"\par")
            out.append(_marking(p))
            if p.depends_on:
                labs = ", ".join(q.label for q in t.parts if q.key in p.depends_on)
                out.append(r"\note{\textit{Folgefehler:} Baut auf " + labs + r" auf; bei falschem Zwischenergebnis "
                           r"wird die korrekte Weiterrechnung bewertet.}")
            out.append(_level(p))
        out.append(r"\end{enumerate}")
    out.append(r"\end{document}")
    return "\n".join(out)


def warm_document() -> str:
    """Synthetic v2 document (every template once, fixed seed 0, cover, solutions and report constructs; no
    private content) for the ONLINE cache warm-up (``exampredict generate warm-cache``)."""
    from exampredict.generator.v2 import registry
    from exampredict.generator.v2.blueprint import TaskV2, _finalise, _fit_points
    from exampredict.generator.v2.core import generate

    tasks = []
    for i, (tid, spec) in enumerate(sorted(registry.TEMPLATES.items()), start=1):
        lo, hi = spec.points
        c = generate(tid, 0, "la_covered_only", i, 0, (lo + hi) // 2)
        _fit_points(c, (lo + hi) // 2, 1)
        _finalise(c)
        tasks.append(TaskV2(i, spec.family, spec.title_de, c, 0.0, "primary", spec.supplemental))
    cfg = {"exam": {"title": "Warm-up", "module": "Mathematik 1", "duration_minutes": 90}}
    meta = {"scenario_label": "Test", "prediction_id": "warm", "seed": "0", "cutoff": "2026-01-01T00:00:00+00:00",
            "style": "warm", "mode": "warm"}
    sol = solutions(tasks, cfg, meta)
    extra = "\n".join(cover(tasks[:6], cfg, meta)) + "\n" + (
        r"\section*{Test}\subsection*{Test}{\small\begin{tabular}{@{}lrrcccrl@{}}\toprule a & 1\,\% & 2 & 3* & -- & "
        r"$\leftarrow$ & 4 & \parbox[t]{3cm}{\raggedright\footnotesize b} \\ \midrule x & y & z & & & & & \\ "
        r"\bottomrule\end{tabular}}\par\begin{tabular}{@{}p{4cm}p{9cm}@{}}{\footnotesize\ttfamily abc\_0} & "
        r"\emph{e} \dots \\ \end{tabular}\par"
        + "".join(rf"{{\{s} a \textbf{{b}} \textit{{c}} \emph{{d}} \texttt{{e\_0}} \textbf{{\textit{{f}}}} "
                  rf"$x^2_1 \mathbb{{Z}} \leftarrow \sum_{{i}} \checkmark$ –·äöüß„x“}}\par"
                  for s in ("tiny", "scriptsize", "footnotesize", "small", "normalsize", "large", "Large", "LARGE"))
        + r"{\Large\bfseries a $x^2_1$}{\large\bfseries a}{\small\bfseries a}{\footnotesize\bfseries a}"
          r"{\color{black!75}grau}{\color{gray}grau}")
    return sol.replace(r"\end{document}", extra + "\n" + r"\end{document}")


# --------------------------------------------------------------------------- PredictionReport
def _pct(x: Any, d: int = 1) -> str:
    return "--" if x is None else f"{100 * float(x):.{d}f}\\,\\%".replace(".", ",")


def _rank_of(ranking: list[dict[str, Any]], unit: str) -> str:
    r = next((x for x in ranking if x["unit"] == unit), None)
    return "--" if r is None else f"{r['rank']}{'*' if r.get('tied') else ''}"


def hints_text(plan: dict[str, Any]) -> str:
    hints = (plan.get("lecture_notes") or {}).get("exam_hints_weight_0") or []
    if not hints:
        return "Keine Prüfungshinweise im Aufschrieb."
    ids = ", ".join(str(h.get("evidence")) for h in hints)
    return (f"Prüfungshinweise im Aufschrieb ({ids}; Sprecher nicht notiert) haben Gewicht 0 und beeinflussen die "
            "Auswahl nicht.")


def integrity_text(plan: dict[str, Any]) -> str:
    integ = (plan.get("lecture_notes") or {}).get("integrity")
    if not integ:
        return "Lokale Aufschrieb-Dateien nicht geprüft (nicht vorhanden)."
    ok = {True: "stimmt überein", False: "ABWEICHUNG", None: "nicht prüfbar"}
    return (f"Integrität gegen lokale Dateien: Extraktion {ok[integ.get('extraction_match')]}, Evidenz "
            f"{ok[integ.get('evidence_match')]}.")


def topic_points(tasks: list[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in tasks:
        for p in t.parts:
            u = p.fine_topic.split(".")[0]
            out[u] = out.get(u, 0) + p.points
    return out


def prediction_report(group: dict[str, Any], record: dict[str, Any], payload: dict[str, Any], rankings: dict[str, Any],
                      plan: dict[str, Any], tasks: list[Any], cfg: dict[str, Any], meta: dict[str, str]) -> str:
    g = group["group"]
    hist = payload["historical"]
    alloc = payload["variant_output"]["blueprint_allocation"]
    gen = topic_points(tasks)
    units = sorted(set(alloc) | set(gen), key=lambda u: (-(alloc.get(u) or 0.0), u))
    cov = {d["topic"]: d["reason"] for d in plan["zero_allocation_topics"] + plan["coverage_gaps"]}
    out = [preamble("Prognosebericht"), r"\begin{document}",
           r"\begin{center}{\LARGE Prognosebericht zur Probeklausur}\par\vspace{1mm}{\small "
           + esc(meta["scenario_label"]) + r" · Variante C · Modus " + esc(plan["mode"]) + r"}\end{center}",
           r"\section*{1. Grundlage (unverändert eingefroren)}",
           r"\begin{tabular}{@{}p{4.2cm}p{10.4cm}@{}}",
           r"Prognose & " + esc_id(record["prediction_id"]) + r" \\",
           r"Gruppe / Status & " + esc_id(g["comparison_group"]) + r" · Workflow A · " + esc(record["status"])
           + r" (vorläufig, nicht research-grade) \\",
           r"Payload-SHA-256 & {\footnotesize\ttfamily " + esc_id(record["payload_sha256"]) + r"} \\",
           r"Stichtag / eingefroren & " + esc(g["information_cutoff"]) + " / " + esc(g["created_at"]) + r" \\",
           r"Methoden & B3 (Beta-Binomial, Auftreten), B5-mean (Punkteanteil), Fusion F1 (SHA "
           + esc(g["fusion"]["sha256"][:12]) + r"…) \\",
           r"Generator & v" + str(cfg["generator_version"]) + r", Konfiguration {\footnotesize\ttfamily "
           + esc(meta["config_sha"][:16]) + r"…}, Auswahlheuristik v" + str(plan["selection_heuristic_version"])
           + r" \\",
           r"Stilprofil & " + esc(meta["style"]) + r", SHA {\footnotesize\ttfamily " + esc(meta["style_sha"][:16])
           + r"…} \\",
           r"Seed / Modus & " + esc(meta["seed"]) + " (vorab festgelegt) / " + esc(plan["mode"]) + r" \\",
           r"\end{tabular}",
           r"\par\note{Die Prognose wurde für diese Probeklausur nicht verändert. B3 (Auftretenswahrscheinlichkeit) ist "
           r"in den Varianten A, B und C identisch, weil Lehrplan- und Aufschrieb-Information nur den Relevanz-Index "
           r"und die Blueprint-Allokation beeinflussen, nicht das historische Modell. Relevanz-Index und "
           r"Allokation sind keine Wahrscheinlichkeiten.}",
           r"\section*{2. Sechs getrennte Ebenen je Thema}",
           r"{\small\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrcccrl@{}}\toprule",
           r"Thema & B3 & B5 & Rang A & Rang B & Rang C & Punkte (Allok.) & Abdeckung \\",
           r" & (1) & (2) & (3) & (4) & (5) & (6) & \\ \midrule"]
    floor = float(cfg["coverage"]["min_topic_share"])
    for u in units:
        occ = (hist["occurrence_B3"].get(u) or {}).get("p")
        sh = hist["share_B5_mean"].get(u)
        if gen.get(u):
            status = "erzeugt" + (" (Ergänzung)" if not alloc.get(u) else "")
        elif u in cov:
            status = esc(cov[u])
        else:
            status = esc(f"kein eigener Teil: Allokation unter {round(100 * floor)} % (Mindestanteil für einen "
                         "Pflichtteil)")
        out.append(f"{u} & {_pct(occ, 0)} & {_pct(sh)} & {_rank_of(rankings['A'], u)} & {_rank_of(rankings['B'], u)} & "
                   f"{_rank_of(rankings['C'], u)} & {gen.get(u, 0)} ({_pct(alloc.get(u), 0)}) & "
                   r"\parbox[t]{3.7cm}{\raggedright\footnotesize " + status + r"} \\")
    out += [r"\bottomrule\end{tabular}}",
            r"\par\note{(1) modellbasierte Schätzung, nicht kalibriert; (2) historischer mittlerer Punkteanteil; "
            r"(3)--(5) Ränge des Relevanz-Index der Varianten A (nur Historie), B (+ aktueller Lehrplan), C (+ "
            r"persönlicher Aufschrieb), * = gleichauf; (6) in dieser Probeklausur erzeugte Punkte je Thema (nach "
            r"Feinthema der Teilaufgaben) und in Klammern die eingefrorene Allokation (Gestaltungsvorgabe). Die "
            r"Aufschrieb-Evidenz zählt deduplizierte Evidenzgruppen (Kopien zusammengefasst); die Gruppen sind "
            r"\emph{nicht} als statistisch unabhängige Beobachtungen zu verstehen.}",
            r"\section*{3. Aufgaben, Zusammenhänge und Auswahlgründe}"]
    for t in tasks:
        c = t.compound
        sel = plan["selection"].get(t.family, {})
        reasons = (sel.get("reasons") or {}).get(c.template) or (plan["proof_constraint"].get("added") or {}).get(
            "reasons") or []
        rmap = {r["kind"]: r for r in reasons}
        deps = "; ".join(f"{p.label}$\\leftarrow${','.join(q.label for q in t.parts if q.key in p.depends_on)}"
                         for p in t.parts if p.depends_on) or "keine"
        role = {"primary": "Hauptvorlage der Familie", "second": "zweite Vorlage (Punktbudget)",
                "topic_coverage": "Themenabdeckung (Thema der Familie mit $\\ge$ 4\\,\\% Allokation)",
                "proof_constraint": "Studienabdeckung: mindestens ein Beweis-/Beweiskritik-Teil",
                "supplement": "Ergänzung ohne Allokation (nicht Teil der Prognose)"}[t.role]
        out.append(r"\subsection*{Aufgabe " + str(t.number) + ": " + t.title + f" ({t.points} Punkte)" + "}")
        out.append(r"{\small\begin{tabular}{@{}p{3.6cm}p{11cm}@{}}")
        out.append(r"Vorlage / Muster & {\ttfamily " + esc_id(c.template) + "} / " + (c.pattern or "--")
                   + r" (verbundene Teilaufgaben: " + deps + r") \\")
        out.append(r"Rolle & " + role + r" \\")
        if "historical_frequency" in rmap:
            ft = ", ".join(f"{esc(k)} ({_pct(v['share_within_unit'], 0)} der Einheit, {v['n_exams']} Kl.)"
                           for k, v in rmap["historical_frequency"]["fine_topics"].items())
            out.append(r"Historie & " + ft + r"; Muster in " + str(rmap["historical_structure"]["exams_with_pattern"])
                       + r" von 6 Midterms \\")
        if "lecture_notes" in rmap:
            ln = rmap["lecture_notes"]
            grp = ", ".join(f"{x['group']} (S. {'/'.join(str(p) for p in x['pages'])}: {', '.join(x['ops'])})"
                            for x in ln["groups"][:8])
            out.append(r"Aufschrieb & Methodenabdeckung " + _pct(ln["method_coverage"], 0) + "; Gruppen: "
                       + (esc(grp) or "keine") + (r" \dots" if len(ln["groups"]) > 8 else "") + r" \\")
        if "exercises" in rmap:
            out.append(r"Übungen & " + str(rmap["exercises"]["n"]) + r" aktuelle Übungsaufgaben zu den Themen \\")
        lv = ", ".join(sorted({p.verification for p in t.parts}))
        typ = ", ".join(sorted({p.task_type for p in t.parts}))
        out.append(r"Prüfung / Typen & " + esc(lv) + " / " + esc(typ) + r" \\")
        wl = t.workload
        out.append(r"Arbeitsaufwand & Referenz " + str(wl["reference_minutes"]).replace(".", ",") + r" min (0,9 min/Punkt, "
                   r"keine gemessene Zeit); Schwierigkeit (Regel der Vorlage): "
                   + esc(DIFFICULTY_DE.get(wl["difficulty_rule"], wl["difficulty_rule"]))
                   + ("; Hinweise: " + esc("; ".join(wl["flags"])) if wl["flags"] else "") + r" \\")
        out.append(r"\end{tabular}}")
    pc = plan["proof_constraint"]
    zero = ", ".join(d["topic"] for d in plan["zero_allocation_topics"]) or "keine"
    out += [r"\section*{4. Bewusste Ergänzungen, Lücken und Grenzen}", r"\begin{itemize}",
            r"\item Beweis-Abdeckung: historisch enthalten 3 von 6 Midterms eine Beweisaufgabe (Beweis ist ein "
            r"Aufgabentyp, kein eigenes Thema). " + ("Bereits durch die gewählten Vorlagen erfüllt."
                                                     if not pc["added"] else "Ergänzt: Vorlage {\\ttfamily "
                                                     + esc_id(pc["added"]["template"]) + "} innerhalb der Familie "
                                                     + esc(pc["added"]["family"]) + "."),
            r"\item Themen ohne Allokation: " + esc(zero) + ". "
            + ("Im Modus prediction\\_faithful werden sie nicht erzeugt." if plan["mode"] == "prediction_faithful"
               else "Ergänzungsaufgaben sind als solche markiert und nicht Teil der Prognose."),
            r"\item " + esc(hints_text(plan)) + " Der Aufschrieb ist studentisch und keine Bestätigung des "
            r"Prüfungsumfangs; verwendet wurden nur die deduplizierten Evidenzgruppen der eingefrorenen Prognose "
            r"(Seiten und Methoden), kein Inhalt des Aufschriebs. " + esc(integrity_text(plan)),
            r"\item Schwierigkeit und Arbeitsaufwand sind transparente Proxys (Punkte, Zahlengröße, Zahl der Schritte), "
            r"nicht an Studierenden gemessen und nicht kalibriert.",
            r"\item Begründungs- und Beweistexte folgen Mustern; sie sind nicht formal verifiziert. Ergebnisse wurden "
            r"unabhängig maschinell geprüft (ohne Sprachmodell).",
            r"\item Der Lineare-Algebra-Umfang ist unbestätigt; die beiden Szenarien sind Annahmen.",
            r"\end{itemize}", r"\end{document}"]
    return "\n".join(out)
