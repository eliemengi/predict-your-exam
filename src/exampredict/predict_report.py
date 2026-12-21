"""Owner-facing prediction report (German), rendered ONLY from a frozen, hash-verified comparison group.

The same structured rows (``report_rows``) feed the Markdown report and the LaTeX PredictionReport.pdf.
"""
from __future__ import annotations

from typing import Any

TOPIC_DE = {"LOGIC": "Logik", "SETS": "Mengen", "REL": "Relationen", "TRANSFORM": "Umformungen/Beträge",
            "PROOF": "Beweismethoden", "COMB": "Summen/Binomialkoeff.", "DIV": "Teilbarkeit/ggT",
            "MOD": "Restklassen/Kongruenzen", "FUNC": "Abbildungen", "PERM": "Permutationen",
            "ALG": "Algebraische Strukturen", "POLY": "Polynome", "LA": "Lineare Algebra (Vektorräume)"}
SCENARIO_DE = {"la_covered_only": "LA nur im behandelten Umfang (Vektorraum-Einführung)",
               "la_excluded": "LA ausgeschlossen"}
VARIANT_DE = {"A": "nur Historie", "B": "+ aktuelles Curriculum", "C": "+ Curriculum + Mitschrift"}


def _pct(x: Any, d: int = 0) -> str:
    return "–" if x is None else f"{100 * float(x):.{d}f} %"


def _f(x: Any, d: int = 3) -> str:
    return "–" if x is None else f"{float(x):.{d}f}"


def report_rows(group: dict[str, Any], scenario: str) -> list[dict[str, Any]]:
    from exampredict.predict import member

    pa, pb, pc = (member(group, scenario, v)["payload"] for v in ("A", "B", "C"))
    rank = {v: {x["unit"]: x["rank"] for x in p["variant_output"]["ranking"]} for v, p in zip("ABC", (pa, pb, pc))}
    rows = []
    for u in pa["scenario"]["units"]:
        occ = pa["historical"]["occurrence_B3"][u]
        rows.append({"unit": u, "name": TOPIC_DE.get(u, u), "p": occ["p"], "interval": occ["interval_90"],
                     "k": occ["k"], "n": occ["n"], "share": pa["historical"]["share_B5_mean"][u],
                     "rank_A": rank["A"][u], "rank_B": rank["B"][u], "rank_C": rank["C"][u],
                     "rel_B": pb["variant_output"]["relevance"][u], "rel_C": pc["variant_output"]["relevance"][u],
                     "alloc_A": pa["variant_output"]["blueprint_allocation"][u],
                     "alloc_B": pb["variant_output"]["blueprint_allocation"][u],
                     "alloc_C": pc["variant_output"]["blueprint_allocation"][u]})
    return sorted(rows, key=lambda r: r["rank_C"])


def _sens_line(s: dict[str, Any]) -> str:
    if not s.get("applicable"):
        return "nicht anwendbar"
    parts = []
    for key, label in (("weight_history", "Gewicht Historie"), ("note_scale", "Mitschrift-Skalierung"),
                       ("alpha", "Blueprint-alpha")):
        if key in s:
            ov = min(x["top_k_overlap"] for x in s[key])
            sh = max(x["max_rank_shift"] for x in s[key])
            l1 = max(x["allocation_l1"] for x in s[key])
            parts.append(f"{label}: Top-{s['top_k']}-Überlappung ≥ {_pct(ov)}, max. Rangverschiebung {sh}, "
                         f"max. L1-Abstand Blueprint {_f(l1, 2)}")
    return "; ".join(parts)


FORMAT_DE = {"true_false": "Wahr/Falsch-Fragen", "error_finding": "Fehlersuche",
             "parameter_question": "Parameteraufgaben", "proof_with_given_steps": "„geführter Beweis“"}
ASPECT_DE = {"placement": "Platzierung", "combination": "Kombination", "frequency": "Häufigkeit",
             "difficulty": "Schwierigkeit", "points": "Punkte"}


def instructor_section(payload: dict[str, Any]) -> list[str]:
    """Scope confirmation and owner-reported format information (empty for payloads without it)."""
    sc, ii = payload.get("scope") or {}, payload.get("instructor_information") or {}
    if not sc and not ii:
        return []
    L = ["## Bestätigter Umfang und Hinweise zur Klausur (vom Eigentümer weitergegeben)", ""]
    if sc.get("confirmed"):
        conf = sc.get("confirmation") or {}
        lu = sc.get("lecture_units") or {}
        inc = lu.get("included") or []
        L.append(f"- **Umfang (bestätigt):** Vorlesungseinheiten {min(inc) if inc else '?'}–"
                 f"{max(inc) if inc else '?'} relevant; ausgeschlossen: Einheiten {lu.get('excluded') or []}, "
                 f"Themen {sc.get('excluded_topics') or []}. Quelle: {conf.get('source')} (weitergegeben "
                 f"{conf.get('relayed_on')}, Datum der Aussage {conf.get('stated_on') or 'unbekannt'}); "
                 f"Eintrag `{conf.get('record')}`. Material der Einheit 19 bleibt für die spätere "
                 f"Abschlussklausur unverändert erhalten.")
    for r in ii.get("records") or []:
        for f in r["formats"]:
            unk = ", ".join(ASPECT_DE.get(a, a) for a in f.get("unknown") or [])
            det = "; ".join(f.get("details_de") or f.get("details") or [])
            L.append(f"- **{FORMAT_DE.get(f['kind'], f['kind'])}** (Originalbegriff „{f['original_term_de']}“): "
                     f"Vorkommen laut Eigentümer bestätigt" + (f"; {det}" if det else "")
                     + (f"; unbekannt: {unk}" if unk else "") + ".")
        if r.get("format_combination"):
            L.append(f"- Kombination der Formate: {r['format_combination']}")
    if ii:
        L += ["", "Diese Angaben sind **vom Eigentümer weitergegeben** – kein Dokumentnachweis und kein "
              "verifiziertes Protokoll. Sie verändern **keine** Zahl dieses Berichts (B3/B5/F1); sie dienen nur "
              "der Formatgestaltung der Übungsklausur und werden nie für historische Klausuren oder Backtests "
              "verwendet.", ""]
    return L


def report_markdown(group: dict[str, Any]) -> str:
    from exampredict.predict import member

    g = group["group"]
    first = next(iter(group["members"].values()))
    rec = first["record"]
    pay = first["payload"]
    confirmed = bool(rec.get("scope_confirmed"))
    scope_txt = ("Prüfungsumfang vom Eigentümer bestätigt (Weitergabe einer Aussage der Professorin/des "
                 "Professors; kein Dokumentnachweis, kein verifiziertes Protokoll)." if confirmed else
                 "Prüfungsumfang NICHT bestätigt.")
    L = [f"# Predict Your Exam – Prognosebericht (PROVISORISCH)", "",
         f"**Zielprüfung:** {rec['target_id']} · Termin {rec['exam_date']} · Startzeit unbekannt  ",
         f"**Vergleichsgruppe:** `{g['comparison_group']}`  ",
         f"**Erstellt (UTC):** {g['created_at']} · **Informationsstand (Cutoff):** {g['information_cutoff']}  ",
         f"**Workflow A** (automatisiert): vorläufig, nie Forschungsqualität; keine menschlich verifizierten "
         f"Labels; {scope_txt}", ""]
    L += instructor_section(pay)
    L += [
         "## Lesehilfe", "",
         "- **P(B3)**: modellbasierte Schätzung, dass ein Thema vorkommt (Beta-Binomial über 6 frühere "
         "Midterms; nicht kalibriert, Intervalle eher zu schmal). Summiert nicht zu 100 %.",
         "- **Anteil (B5)**: mittlerer historischer Punkteanteil (summiert zu 100 %).",
         "- **Rang A/B/C**: Reihenfolge nach Variante – A nur Historie, B + aktuelles Curriculum, "
         "C + Mitschrift. Relevanzwerte B/C sind **Ordnungsgrößen, keine Wahrscheinlichkeiten**.",
         "- **Blueprint**: Punkteverteilung für Übungsklausuren – eine **Gestaltungsentscheidung**, keine "
         "statistische Schätzung.", ""]
    for s in g["scenarios"]:
        pc = member(group, s, "C")["payload"]
        L += [f"## Szenario: {SCENARIO_DE.get(s, s)} (`{s}`)", ""]
        if pc["scenario"].get("restriction"):
            r = pc["scenario"]["restriction"].get("LA", {})
            L += [f"LA-Einschränkung (Arbeitsannahme, keine Bestätigung): erlaubt {r.get('allowed_fine_topics')}; "
                  f"nicht behandelt: {r.get('not_covered')}", ""]
        if pc["scenario"]["dropped"]:
            L += ["LA entfernt; historische Punkteanteile über die übrigen Themen renormiert.", ""]
        L += ["| Thema | P(B3) [90 %-Int.] | k/n | Anteil B5 | Rang A | Rang B | Rang C | Blueprint A | B | C |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in report_rows(group, s):
            iv = r["interval"] or [None, None]
            L.append(f"| {r['name']} (`{r['unit']}`) | {_pct(r['p'])} [{_pct(iv[0])}–{_pct(iv[1])}] | "
                     f"{r['k']:.0f}/{r['n']:.0f} | {_pct(r['share'], 1)} | {r['rank_A']} | {r['rank_B']} | {r['rank_C']} | "
                     f"{_pct(r['alloc_A'], 1)} | {_pct(r['alloc_B'], 1)} | {_pct(r['alloc_C'], 1)} |")
        diff = g["differences"][s]
        L += ["", "### Was ändert die zusätzliche Evidenz?", ""]
        for key, label in (("A->B", "Curriculum (A → B)"), ("B->C", "Mitschrift (B → C)")):
            d = diff[key]
            shifts = ", ".join(f"{u} {-v:+d}" for u, v in sorted(d["rank_shifts"].items())) or "keine"
            L.append(f"- **{label}:** Top-5 {'verändert' if d['top_k_changed'] else 'unverändert'} "
                     f"(Überlappung {_pct(d['top_k_overlap'])}); Rangänderungen (positiv = steigt): {shifts}; "
                     f"L1-Abstand Blueprint {_f(d['allocation_l1'], 3)}.")
        L += ["", "### Mitschrift-Evidenz (Variante C)", "",
              "Gezählt werden nur **unabhängige Evidenzgruppen** (Folienfotos, Übungs-Wiederholungen und "
              "Zusammenfassungen sind Kopien und zählen nicht).", "",
              "| Thema | unabh. Gruppen | Beispiele | Beweise | Gegenbsp. | Kopien | Seiten (Mitschrift) | Beitrag zum Kontextindex |",
              "|---|---|---|---|---|---|---|---|"]
        notes = pc["lecture_notes"]
        for u in pc["scenario"]["units"]:
            t = notes["topics"].get(u) or {}
            if not t or not t.get("note_observed"):
                continue
            tr = notes["trace"].get(u) or {}
            pages = sorted({p for gr in tr.get("independent_groups", []) for p in gr["pages"]})
            contrib = sum(v for c, v in pc["variant_output"]["context"][u]["contribution"].items()
                          if c.startswith("note_"))
            pg = ", ".join(map(str, pages[:12])) + (" …" if len(pages) > 12 else "")
            L.append(f"| {TOPIC_DE.get(u, u)} | {t['note_independent_items_n']} | {t['note_worked_examples_n']} | "
                     f"{t['note_proofs_n']} | {t['note_counterexamples_n']} | {t['note_copies_n']} | {pg} | "
                     f"{_f(contrib, 3)} |")
        hints = notes.get("exam_hints") or []
        for h in hints:
            L += ["", f"**Prüfungshinweis in der Mitschrift** ({h['evidence']}, Seite {h['pages']}, Thema "
                      f"{h['topic']}): {h['treatment']}. Er beeinflusst keine Zahl in diesem Bericht."]
        ml = pc["ml_comparison"]
        if ml.get("models"):
            L += ["", "### Vergleich: ML-/statistische Modelle (nur Vergleich, nicht ausgewählt)", "",
                  "| Modell | Status | " + " | ".join(pc["scenario"]["units"]) + " |",
                  "|---|---|" + "---|" * len(pc["scenario"]["units"])]
            for mid, m in sorted(ml["models"].items()):
                vals = " | ".join(_pct(m["values"][u]) for u in pc["scenario"]["units"])
                L.append(f"| {mid} ({m['target']}) | {m['status']} | {vals} |")
            b4 = pc["historical"]["occurrence_B4"]
            L.append("| B4 (occurrence) | baseline | " + " | ".join(_pct(b4[u]) for u in pc["scenario"]["units"]) + " |")
        L += ["", "### Feinthemen (historisch, Engine-Labels)", ""]
        for r in report_rows(group, s)[:8]:
            fine = pc["fine_topics"][r["unit"]]["historical"]["fine_topics"]
            top = sorted(fine, key=lambda x: -(x["share_within_unit"] or 0))[:4]
            ops = (pc["fine_topics"][r["unit"]].get("notes") or {}).get("ops_independent", [])
            L.append(f"- **{r['name']}**: " + ("; ".join(f"{x['code']} ({_pct(x['share_within_unit'])} des Themas, "
                                                       f"{x['n_exams']} Klausuren)" for x in top) or "keine")
                     + (f" · Mitschrift-Aufgabentypen: {', '.join(ops[:8])}" if ops else ""))
        L += ["", "### Sensitivität (deskriptiv)", ""]
        for v in "BC":
            L.append(f"- Variante {v}: {_sens_line(member(group, s, v)['payload']['sensitivity'])}")
        L.append("")
    L += ["## Annahmen", ""] + [f"- {a}" for a in first["payload"]["assumptions"]]
    L += ["", "## Unsicherheit", ""] + [f"- {a}" for a in first["payload"]["uncertainty"]]
    L += ["", "## Provenienz", "",
          f"- Datensatz `{rec['dataset']['dataset_id']}@{rec['dataset']['version']}` "
          f"(sha256 {rec['dataset']['content_sha256'][:16]}…), Engine-Lauf `{rec['engine_run']['run_id']}`",
          f"- Fusion {rec['fusion']['fusion_id']} v{rec['fusion']['version']} (sha256 {rec['fusion']['sha256'][:16]}…), "
          f"Code {str(rec['code']['commit'])[:10]}",
          f"- Mitschrift-Extraktion sha256 {rec['lecture_note_extraction']['sha256'][:16]}… "
          f"(KI-gestützt, nicht menschlich verifiziert); Evidenz {str(rec['lecture_note_extraction']['evidence_sha256'])[:16]}…",
          f"- Versionen: " + ", ".join(f"`{m['prediction_id'].split('__', 3)[-1]}` {m['payload_sha256'][:12]}"
                                       for m in g["members"]),
          "- Lokale Zeitstempel und Hashes dokumentieren den Ablauf; sie sind kein kryptografischer Beweis.", ""]
    return "\n".join(L)
