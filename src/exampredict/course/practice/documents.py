"""LaTeX documents of a practice exam: the exam (student-facing, no solutions), the solutions (separate file)
and a spoiler-free evidence report. Text from course data is escaped; generated task LaTeX comes from the
capability families (structured, checked objects). German output; the course title is taken from the course
manifest at run time."""
from __future__ import annotations

from typing import Any

from exampredict.capabilities.tasks import TaskInstance
from exampredict.course.practice.texdoc import PREAMBLE, esc, fill

UNOFFICIAL = "Inoffizielle Probeklausur"
LEVEL_DE = {"exact": "exakt geprüft (unabhängiger Prüfalgorithmus)",
            "bounded": "unabhängig geprüft; Sprachgleichheit nur für alle Wörter bis zu einer festen Länge (allgemein "
                       "unentscheidbar)",
            "template_certified": "Beweisvorlage (Stufe template): die Instanzbedingungen sind zertifiziert, "
                                  "der Beweistext selbst ist eine Vorlage und gilt nicht als verifiziert"}
SOLUTION_MARKERS = ("Lösungsvorschlag", "Bewertungshinweis", "Bewertung:", "Validierung:")


def _doc(head: str, rhead: str, body: str) -> str:
    return fill(PREAMBLE, HEAD=head, RHEAD=rhead) + "\\begin{document}\n" + body + "\n\\end{document}\n"


def _pts(p: int) -> str:
    return f"{p} Punkt" if p == 1 else f"{p} Punkte"


def exam_tex(course_title: str, exam_no: int, tasks: list[TaskInstance], design: dict[str, Any],
             target_label: str) -> str:
    total = sum(t.points for t in tasks)
    head = f"{UNOFFICIAL} – {esc(course_title)}"
    cols = "|".join(["c"] * (len(tasks) + 1))
    table = (r"\begin{center}\setlength{\extrarowheight}{5pt}\begin{tabular}{|l|" + cols + r"|}\hline" + "\n" +
             "Aufgabe & " + " & ".join(str(i + 1) for i in range(len(tasks))) + r" & $\Sigma$ \\\hline" + "\n" +
             "Punkte & " + " & ".join(str(t.points) for t in tasks) + f" & {total}" + r" \\\hline" + "\n" +
             r"Erreicht & " + " & ".join(r"\phantom{00}" for _ in tasks) + r" & \phantom{000} \\\hline" +
             r"\end{tabular}\end{center}")
    minutes = design.get("suggested_minutes")
    compact = design.get("layout") == "compact"
    where = (r"\item Bearbeiten Sie die Aufgaben auf separatem Papier. Begründen Sie Ihre Antworten, sofern nicht "
             r"anders angegeben." if compact else
             r"\item Schreiben Sie Ihre Lösungen in die freien Flächen unter den Teilaufgaben; nutzen Sie bei "
             r"Bedarf zusätzliches Papier. Begründen Sie Ihre Antworten, sofern nicht anders angegeben.")
    cover = (r"\thispagestyle{fancy}\begin{center}{\LARGE\bfseries " + UNOFFICIAL + r"}\\[6pt]" +
             r"{\Large " + esc(course_title) + r"}\\[4pt]" + rf"{{\large Übungsklausur {exam_no}}}\end{{center}}" +
             r"\vspace{8mm}\noindent\begin{tabularx}{\textwidth}{@{}lX@{}}Name: & \hrulefill\\[6pt]"
             r"\end{tabularx}\vspace{6mm}" + "\n" +
             r"\textbf{Hinweise}\begin{itemize}" +
             r"\item Dies ist eine \textbf{inoffizielle}, automatisch erzeugte Übungsklausur. Sie ist keine "
             r"offizielle Klausur und keine Vorhersage von Prüfungsaufgaben." +
             rf"\item Stoffumfang (Übungsannahme, keine offizielle Abgrenzung): {esc(target_label)}." +
             (rf"\item Bearbeitungszeit: Richtwert {int(minutes)} Minuten (Designannahme; die Dauer der echten "
              r"Klausur ist nicht bekannt)." if minutes else "") +
             rf"\item Gesamtpunktzahl: {total} (Designannahme)." +
             r"\item Hilfsmittel: für die echte Klausur nicht bekannt; zum Üben ohne Hilfsmittel bearbeiten." +
             where + r"\end{itemize}" + table + r"\clearpage" + "\n")
    body = [cover]
    for i, t in enumerate(tasks):
        body.append(_compact_task(i + 1, t) if compact else _task_block(i + 1, t, student=True))
    return _doc(head, f"Übungsklausur {exam_no}", "\n".join(body))


def _points_head(t: TaskInstance) -> str:
    if len(t.parts) == 1:
        return f"({_pts(t.points)})"
    return "(" + " + ".join(str(p.points) for p in t.parts) + f" = {_pts(t.points)})"


def _compact_task(no: int, t: TaskInstance) -> str:
    """Exercise-sheet style: run-in heading with the points sum, statement, figure and the subtasks directly
    beneath one another; no answer space, no page break per task (answers go on separate paper)."""
    out = [r"\needspace{" + ("16" if t.figure else "7") + r"\baselineskip}" +
           rf"\textbf{{Aufgabe {no}:}} {_points_head(t)}\quad " + t.intro]
    if t.figure:
        out.append(t.figure)
    if len(t.parts) == 1:
        out.append(r"\par " + t.parts[0].prompt)
    else:
        out.append(r"\begin{enumerate}[label=\alph*),leftmargin=*,itemsep=1pt,topsep=3pt]")
        out += [r"\item " + p.prompt for p in t.parts]
        out.append(r"\end{enumerate}")
    out.append(r"\par\bigskip")
    return "\n".join(out)


def _heading(no: int, t: TaskInstance) -> str:
    return (r"\needspace{12\baselineskip}" + rf"\section*{{Aufgabe {no}\quad{{\normalfont\normalsize({_pts(t.points)})}}}}" +
            rf"\vspace{{-4pt}}{{\large\bfseries {t.title}}}\par\smallskip")


def _task_block(no: int, t: TaskInstance, student: bool) -> str:
    out = [_heading(no, t), t.intro]
    if t.figure:
        out.append(t.figure)
    if student:
        if len(t.parts) == 1:
            p = t.parts[0]
            out.append(rf"\par\medskip {p.prompt}\par\vspace*{{{p.space_cm:.1f}cm}}")
        else:
            out.append(r"\begin{enumerate}[label=\alph*),leftmargin=*,itemsep=4pt]")
            for p in t.parts:
                keep = min(p.space_cm + 2.5, 14.0)
                out.append(rf"\needspace{{{keep:.1f}cm}}\item {p.prompt} \hfill\mbox{{\textit{{({_pts(p.points)})}}}}" +
                           rf"\par\vspace*{{{p.space_cm:.1f}cm}}")
            out.append(r"\end{enumerate}")
        out.append(r"\clearpage")
    return "\n".join(out)


def _rubric_text(rubric: list[tuple[str, int]]) -> str:
    """Consecutive items with the same criterion are shown once: as ``k × n`` when their points are equal,
    otherwise with their total (a criterion is never listed twice with different points)."""
    merged: list[tuple[str, list[int]]] = []
    for c, n in rubric:
        if merged and merged[-1][0] == c:
            merged[-1][1].append(n)
        else:
            merged.append((c, [n]))
    out = []
    for c, ns in merged:
        if len(ns) == 1:
            out.append(f"{c} ({_pts(ns[0])})")
        elif len(set(ns)) == 1:
            out.append(f"{c} ({len(ns)} $\\times$ {_pts(ns[0])})")
        else:
            out.append(f"{c} (insgesamt {_pts(sum(ns))})")
    return "; ".join(out)


def solutions_tex(course_title: str, exam_no: int, tasks: list[TaskInstance], validations: list[dict[str, Any]]) -> str:
    head = f"{UNOFFICIAL} – {esc(course_title)}"
    body = [r"\begin{center}{\Large\bfseries Lösungsvorschlag zur Übungsklausur " + str(exam_no) + r"}\\[4pt]" +
            esc(course_title) + r"\end{center}" +
            r"\begin{itemize}\item Inoffizieller Lösungsvorschlag; andere korrekte Lösungswege sind zulässig. "
            r"Die Bewertungshinweise sind Vorschläge.\item Jede Teilaufgabe wurde mit einem unabhängigen "
            r"Prüfalgorithmus (ohne KI-Modell) kontrolliert. Beweistexte sind Vorlagen (Stufe \emph{template}) und "
            r"gelten nicht als verifiziert.\end{itemize}"]
    for i, (t, v) in enumerate(zip(tasks, validations)):
        body.append(_heading(i + 1, t))
        body.append(r"{\small\textit{Aufgabenstellung (Wiederholung):}} " + t.intro)
        if t.figure:
            body.append(t.figure)
        if t.solution_intro:
            body.append(t.solution_intro)
        for p in t.parts:
            body.append(rf"\par\medskip\needspace{{4\baselineskip}}\textbf{{{p.label})}} ({_pts(p.points)})\quad" +
                        r"{\small\textit{Aufgabe:}} " + p.prompt + r"\par\smallskip")
            body.append(r"\textbf{Lösung.} " + p.solution)
            rub = _rubric_text(p.rubric)
            body.append(r"\par\smallskip{\small\textbf{Bewertung:} " + rub + "}")
        n_ok = sum(1 for c in v["checks"] if c.get("ok"))
        body.append(r"\par\medskip{\small\textbf{Validierung:} " + LEVEL_DE.get(v["level"], esc(v["level"])) +
                    f"; {n_ok} von {len(v['checks'])} Prüfungen bestanden." + "}")
    return _doc(head, f"Lösungsvorschlag {exam_no}", "\n".join(body))


def _pct(x: float) -> str:
    return f"{100 * x:.1f}\\,\\%"


def supersede_sentence(sup: dict[str, Any], seed_used: int) -> str:
    """German statement about a reissue (no internal ids: the report gate forbids them); the task comparison is a
    recorded result, never assumed."""
    n = int(sup.get("chain_length") or 1)
    out = ("Diese Fassung ersetzt " + ("eine zurückgezogene Fassung" if n == 1 else f"{n} nacheinander zurückgezogene "
                                       "Fassungen")
           + " derselben geplanten Klausur (gleicher Plan, gleiche vorab festgelegte Startwerte, Zufallsziehung der "
           f"ersten Fassung). Grund: {sup['reason'].rstrip('.')}. Abgleich der Aufgabenobjekte: ")
    if sup["same_tasks_as_first"]:
        out += "identisch mit der ersten Fassung"
    elif sup.get("first_seed") is not None and sup["first_seed"] != seed_used:
        out += (f"verschieden von der ersten Fassung, weil deren Startwert {sup['first_seed']} die Prüfungen dieser "
                f"Fassung nicht bestand; verwendet wurde der nächste vorab festgelegte Startwert {seed_used}")
    else:
        out += "verschieden von der ersten Fassung trotz gleichem Startwert (Ursache nicht automatisch bestimmt)"
    if n > 1:
        out += ("; gegenüber der zuletzt zurückgezogenen Fassung: "
                + ("identisch" if sup["same_tasks_as_withdrawn"] else "verschieden"))
    return out + "."


def report_tex(course_title: str, exam_no: int, ctx_info: dict[str, Any]) -> str:
    """Spoiler-free: topics, shares, decisions and hashes only; no task statements, instances or answers."""
    r = ctx_info
    head = f"{UNOFFICIAL} – {esc(course_title)}"
    s = [r"\begin{center}{\Large\bfseries Evidenz- und Designbericht zur Übungsklausur " + str(exam_no) +
         r"}\\[4pt]" + esc(course_title) + r"\end{center}",
         r"\textit{Dieser Bericht enthält keine Aufgabenstellungen und keine Lösungen. Er nennt nur Themen, "
         r"Gewichte, Entscheidungen und Prüfsummen.}",
         r"\section*{1. Einordnung}",
         r"\begin{itemize}",
         (r"\item Evidenz für dieses Übungsziel: " + esc(r["history"].get("label") or "historische Probeklausuren") +
          r" als direkte Format- und Themenevidenz, gefiltert auf das Übungsziel, gemischt mit der "
          r"Betonung des Übungsmaterials. Ihre Echtheit als frühere Prüfungen ist nicht bestätigt; das "
          r"Produktionsregime des Kurses ist unverändert. Es gibt kein Training eines Modells; alle Gewichte sind "
          r"beschreibend, keine Wahrscheinlichkeiten." if r.get("history") else
          r"\item Evidenzregime: \emph{zero history} (keine authentischen Klausuren; $n_{\mathrm{eff}} = 0$). Es gibt "
          r"kein Training, keine Kalibrierung und keinen Backtest. Alle Gewichte sind beschreibende relative "
          r"Betonungen des Übungsmaterials, keine Wahrscheinlichkeiten."),
         rf"\item Übungsziel: {esc(r['target_label'])} (Übungsannahme des Owners, keine offizielle Abgrenzung).",
         r"\item Die Probeklausur ist ein Übungsdesign, keine Prognose von Prüfungsaufgaben.",
         (r"\item Die Formatreferenz (Übungsmaterial, kein Prüfungsereignis) dient nur als Format-, Methoden- und "
          r"Schwierigkeitsreferenz; ihre Aufgaben werden nicht wiederverwendet." if r.get("has_format_reference") else ""),
         r"\end{itemize}",
         r"\section*{2. G1-Entscheidungen}",
         r"Quelle: Anweisung des Owners (P2-Freigabe); als unveränderlicher Datensatz neben der unveränderten "
         r"G1-Vorlage gespeichert. \emph{owner} = vom Owner angegeben, \emph{delegiert} = an die Technik delegiert.",
         r"\begin{center}\small\begin{tabularx}{\textwidth}{@{}lXl@{}}\toprule Punkt & Entscheidung & Basis\\\midrule"]
    for k, v in r["g1"].items():
        s.append(f"{esc(k.split('_')[0])} & {esc(v['value'])} & {'owner' if v['basis'] == 'owner_supplied' else 'delegiert'}"
                 + r"\\")
    s.append(r"\bottomrule\end{tabularx}\end{center}")
    s.append(r"\section*{3. Umfang des Übungsziels}")
    s.append(r"\textbf{Einbezogene Themen:} " + ", ".join(esc(f"{r['names'].get(t, t)}") for t in r["in_scope"]) + ".")
    s.append(r"\par\textbf{Ausgeschlossen (mit Begründung):}\begin{itemize}")
    for e in r["excluded"]:
        s.append(rf"\item {esc(r['names'].get(e['topic'], e['topic']))}: {esc(e['reason'])}")
    s.append(r"\end{itemize}")
    for c in r["chapter_decisions"]:
        s.append(r"\par\textbf{Kapitel " + esc(c.get("chapter")) + r":} " + esc(c.get("result") or c.get("decision")) +
                 "." + (" " + esc(c["note"]) if c.get("note") else ""))
    s.append(r"\par\textbf{Umordnungen (mit Herkunft):}\begin{itemize}")
    for a in r["reattributions"]:
        s.append(rf"\item Übungsaufgabe {esc(a['ref'].replace('sheet:', 'Blatt '))}: "
                 rf"{esc(', '.join(a['from']))} $\to$ {esc(', '.join(a['to']))}. {esc(a['rationale'])}")
    s.append(r"\end{itemize}")
    s.append(r"\textbf{Lücken (nicht generiert, da kein unabhängiger Prüfer):}\begin{itemize}")
    for g in r["gaps"]:
        s.append(rf"\item {esc(r['names'].get(g['topic'], g['topic']))}: {esc(g['reason'])}" if g.get("topic")
                 else rf"\item {esc(g['reason'])}")
    s.append(r"\end{itemize}")
    hist = r.get("history")
    s.append(r"\section*{4. Relative Betonung (" + ("drei Sichten" if hist else "beide Sichten") + ")}")
    s.append(r"Einheit = eine Übungsaufgabe bis Blatt " + str(r["cutoff"]) + r", gleichmäßig auf ihre Themen verteilt; "
             r"Sättigung $b = u/(u+\kappa)$ mit $\kappa = " + f"{r['settings']['kappa']:g}" + r"$; Formatreferenz-Faktor "
             r"$1 + " + f"{r['settings']['mock_boost']:g}" + r"$; Notizen-Faktor $1 + \beta\min(1, g/G)$ mit $\beta = "
             + f"{r['settings']['beta']:g}" + r"$, $G = " + f"{r['settings']['G']}" + r"$ (nur unabhängige, beobachtete "
             r"Notizgruppen mit geringer/mittlerer Unsicherheit; fehlende Notizen sind \emph{fehlend}, nie negativ).")
    if hist:
        s.append(r" Historische Sicht: $h_t$ = beschreibendes Profil der historischen Probeklausuren, auf die Themen "
                 r"des Übungsziels beschränkt (entfernter Anteil " + _pct(hist["dropped_out_of_scope_mass"]) +
                 r"); Zielprofil $= \lambda h_t + (1-\lambda)\cdot$(Sicht mit Notizen) mit vorab festgelegtem "
                 r"$\lambda = " + f"{hist['weight']:g}" + r"$." +
                 (r" Grundlage von $h_t$: " + esc(hist["basis"]) if hist.get("basis") else ""))
    s.append(r"\begin{center}\footnotesize\begin{tabularx}{\textwidth}{@{}Xrrlrrr" + ("rr" if hist else "rr") + r"@{}}\toprule "
             r"Thema & $u$ & $g$ & Notizen & ohne N. & mit N. & " +
             (r"hist. & Ziel\\\midrule" if hist else r"Rang o. & Rang m.\\\midrule"))
    status_de = {"reinforced": "verstärkt", "covered_no_items": "abgedeckt, ohne Eintrag",
                 "not_covered_missing": "nicht abgedeckt (fehlend)"}
    for row in r["rows"]:
        tail = (f"{_pct(row['share_history_profile'])} & {_pct(row['share_history'])}" if hist else
                f"{row['rank_baseline']} & {row['rank_notes']}")
        s.append(f"{esc(row['name'] or row['topic'])} & {row['units']:.2f} & {row['note_groups']} & "
                 f"{status_de[row['notes_status']]} & {_pct(row['share_baseline'])} & {_pct(row['share_notes'])} & "
                 + tail + r"\\")
    s.append(r"\bottomrule\end{tabularx}\end{center}")
    ab = r["ablation"]
    s.append(rf"\textbf{{Ablation:}} Totalvariationsabstand der beiden Sichten {ab['tvd_baseline_vs_notes']:.3f}; "
             + (rf"Zielprofil gegen Sicht mit Notizen {hist['tvd_history_vs_notes']:.3f}; " if hist else "") +
             rf"größter Notizen-Faktor {ab['max_note_factor']:.3f}. Der Plan nach der "
             + ("Sicht mit Notizen (ohne historische Papiere)" if hist else "Sicht ohne Notizen") + " hätte "
             + ("dieselben" if r["ablation_same"] else "andere") +
             r" Aufgabenfamilien gewählt (siehe Abschnitt 5). Notizen: " +
             f"{r['notes']['documents']} Dokumente; ausgeschlossen: {r['notes']['excluded_items'].get('not_independent', 0)} "
             f"nicht unabhängige, {r['notes']['excluded_items'].get('uncertain', 0)} unsichere Einträge.")
    s.append(r"\section*{5. Blueprint (eingefroren vor der Erzeugung)}")
    s.append(rf"Blueprint-Prüfsumme \texttt{{{esc(r['blueprint_ref'])}}}; Planung über alle zulässigen Familienmengen "
             rf"({r['candidates']} Kandidaten)" +
             (r", gemeinsam für beide Übungsklausuren (disjunkte Aufgabenfamilien, gleichwertige Abweichung)"
              if r.get("n_exams", 2) == 2 else r" für eine einzelne Übungsklausur") +
             r". Themenanteile dieser Klausur nach Punkten:")
    s.append(r"\begin{center}\footnotesize\begin{tabular}{@{}lr@{}}\toprule Thema & Anteil\\\midrule")
    for t, v in sorted(r["exam_topic_shares"].items(), key=lambda kv: -kv[1]):
        s.append(f"{esc(r['names'].get(t, t))} & {_pct(v)}" + r"\\")
    s.append(r"\bottomrule\end{tabular}\end{center}")
    s.append(rf"Abweichung (TVD) dieser Klausur vom Zielprofil: {r['exam_tvd']:.3f}" +
             (rf"; beide Klausuren zusammen: {r['combined_tvd']:.3f}" if r.get("n_exams", 2) == 2 else "") +
             r". Im Plan nicht enthalten: " +
             (", ".join(esc(r["names"].get(t, t)) for t in r["uncovered"]) or "keine") + ".")
    s.append(r"\section*{6. Validierung und Originalität}")
    s.append(r"\begin{itemize}")
    s.append(rf"\item Aufgaben: {r['n_tasks']}, Teilaufgaben: {r['n_parts']}, Punkte: {r['points']}. "
             rf"Alle Teilaufgaben bestehen ihre unabhängigen Prüfer: {'ja' if r['all_valid'] else 'nein'} "
             rf"({r['checks_ok']} von {r['checks_total']} Einzelprüfungen).")
    s.append(rf"\item Stufen: {esc(', '.join(f'{k}: {v}' for k, v in sorted(r['levels'].items())))}. "
             r"Beweistexte (Stufe template) gelten nicht als verifiziert.")
    s.append(rf"\item Originalität: {r['corpus_entries']} Korpusobjekte (Quellen: "
             + esc(r.get("corpus_sources_de") or "Übungsblätter und Formatreferenz") +
             rf"; {r['corpus_fps']} Fingerabdrücke, invariant unter Umbenennung); Treffer: "
             rf"{r['corpus_hits']}. Überschneidung mit früher erzeugten Übungsklausuren: {r['earlier_hits']}.")
    s.append(rf"\item Layout: A4, {r['pages_exam']} Seiten (Klausur); Prüfungen auf Seitengröße, eingebettete "
             r"Schriften, leere Seiten, Ränder, Lösungsmarker und private Angaben bestanden.")
    s.append(r"\end{itemize}")
    s.append(r"\section*{7. Reproduzierbarkeit}")
    s.append(r"\begin{itemize}")
    s.append(rf"\item Startwerte vorab festgelegt: {esc(', '.join(str(x) for x in r['seeds']))}; verwendet: "
             rf"{r['seed_used']} (Regel: erster Startwert, der alle Prüfungen besteht; Fehlversuche: {r['failed_seeds']}).")
    tv = str(r["tectonic"])
    s.append(rf"\item Code-Stand \texttt{{{esc(r['commit'][:12])}}}; "
             + esc(tv if tv.lower().startswith("tectonic") else f"Tectonic {tv}") + r" mit "
             r"\texttt{--untrusted --only-cached}.")
    if r.get("supersedes"):
        s.append(r"\item " + esc(supersede_sentence(r["supersedes"], r["seed_used"])))
    s.append(rf"\item Prüfsummen (gekürzt): Umfang {esc(r['scope_hash'][:12])}, Betonung {esc(r['emphasis_hash'][:12])}, "
             rf"G1 {esc(r['g1_hash'][:12])}, Korpus {esc(r['corpus_sha'][:12])}.")
    s.append(r"\end{itemize}")
    s.append(r"\section*{8. Grenzen}")
    s.append(r"\begin{itemize}")
    for lim in r["limitations"]:
        s.append(r"\item " + esc(lim))
    s.append(r"\end{itemize}")
    return _doc(head, f"Bericht zu Übungsklausur {exam_no}", "\n".join(s))
