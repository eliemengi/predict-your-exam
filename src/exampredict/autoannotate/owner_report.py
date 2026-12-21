"""Compact owner report in German (Phase 6.1): only what genuinely needs the owner.

Everything the software can determine is determined here and listed as information; the owner is
asked only for non-derivable facts (exam date, information cutoff, scope) and for decisions that
are theirs (validation level, expert assessment). The report never fills anything in.
"""
from __future__ import annotations

from typing import Any

import yaml

from exampredict.config import CONFIG_DIR

from .conventions import Conventions

_TARGET_FIELDS = {
    "exam_date": ("Prüfungstermin der Zwischenprüfung",
                  "Legt fest, welche Materialien vor der Prüfung verfügbar sind, und ist Pflicht für jede Zielprognose.",
                  "Synthetische Wintertermine sind keine bestätigten Prüfungstermine.",
                  "Termine stehen in keinem Dokument des Korpus; ein geschätzter Termin wäre erfundene Metadaten.",
                  "Eintragen, sobald offiziell bekannt; bis dahin keine Zielprognose."),
    "information_cutoff": ("Informationsstichtag (≤ Prüfungstermin)",
                           "Ohne Stichtag ist nicht prüfbar, dass nur vorher verfügbare Information verwendet wird.",
                           "Nicht ableitbar: hängt davon ab, wann Sie die Prognose einfrieren wollen.",
                           "Der Stichtag ist eine Entscheidung, keine Tatsache aus den Dokumenten.",
                           "Zusammen mit dem Prüfungstermin festlegen (Stichtag ≤ Termin)."),
}


def _target(path=None) -> dict[str, Any]:
    path = path or CONFIG_DIR / "targets" / "hka_math1_ws2627_midterm.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def decisions_state(review_dir) -> str:
    """'absent' | 'filled' | 'unfilled_current' | 'unfilled_stale' (never modifies anything)."""
    d, tpl = review_dir / "decisions.yaml", review_dir / "decisions_template.yaml"
    if not d.exists():
        return "absent"
    raw = yaml.safe_load(d.read_text(encoding="utf-8")) or {}
    if raw.get("reviewer"):
        return "filled"
    same = tpl.exists() and d.read_bytes().replace(b"\r\n", b"\n") == tpl.read_bytes().replace(b"\r\n", b"\n")
    return "unfilled_current" if same else "unfilled_stale"


def render(q: dict[str, Any], corpus, conv: Conventions, target: dict[str, Any] | None = None,
           decisions: str = "absent") -> str:
    target = target or _target()
    tax = corpus.tax
    st = q["states"]
    n_items = sum(v for k, v in st.items() if "(finals)" not in k)
    verified = st.get("human_verified", 0)
    disputed = q["agreement"]["disagreements"]
    items = {f"{k}/{it.ref}": it for k, ann in corpus.annotations.items() for it in ann.items.values()}
    swaps, real = [], []
    for d in disputed:
        it = items[d["item"]]
        vc = {tax.coarse(v) for v in it.vehicles}
        (swaps if d["engine"] and tax.coarse(d["engine"]) in vc else real).append(d)
    missing = [f for f in _TARGET_FIELDS if target.get(f) in (None, "")]
    scope_open = not (target.get("scope") or {}).get("confirmed", False)
    owner_inputs = len(missing) + int(scope_open)

    L = ["# Annotation – Bericht für den Projektverantwortlichen (Phase 6.1)", "",
         "Automatisch erzeugt (`exampredict annotate owner-report`). Er enthält nur Punkte, die die Software "
         "nicht selbst klären kann, und am Ende zur Information, was sie selbst geklärt hat. "
         "Er füllt nichts für Sie aus und setzt keine Verifikation.", "",
         "## Zählung (ehrlich, nicht auf null gedrückt)", "",
         f"- Teilaufgaben der Zwischenprüfungen: **{n_items}**; davon menschlich verifiziert: **{verified}**",
         f"- KI-gestützt geprüft (mind. ein Durchlauf): {q['flags'].get('ai_reviewed', 0)}; "
         f"in irgendeinem Durchlauf markiert: {q['flags'].get('ai_flagged_any_pass', 0)}",
         f"- inhaltlich ungeklärt (letztes KI-Urteil „unsicher“): {q['flags'].get('unresolved', 0)}",
         f"- Engine und kuratierte Einordnung widersprechen sich: {len(disputed)} "
         f"(davon Vehikel/Haupt-Vertauschung: {len(swaps)})",
         f"- offene Angaben, die nur Sie machen können: **{owner_inputs}**", "",
         "Wichtig: Übereinstimmung zwischen KI-Durchläufen und lokaler Engine ist **keine** menschliche "
         "Verifikation und **keine** gemessene Genauigkeit. Solange 0 Teilaufgaben verifiziert sind, bleiben "
         "alle Backtest-Ergebnisse vorläufig (Modus `exploratory`).", "",
         "## A. Angaben, die nur Sie machen können", ""]
    k = 0
    for f in missing:
        title, why, found, not_auto, rec = _TARGET_FIELDS[f]
        k += 1
        L += [f"### A{k}. {title}", "",
              f"- **Was:** `{f}` in `config/targets/{target['target_id']}.yaml` ist leer.",
              f"- **Warum wichtig:** {why}",
              f"- **Software-Befund:** {found}",
              f"- **Warum nicht automatisch:** {not_auto}",
              f"- **Empfehlung:** {rec}", ""]
    if scope_open:
        k += 1
        sc = target.get("scope") or {}
        L += [f"### A{k}. Prüfungsumfang (insbesondere Lineare Algebra)", "",
              "- **Was:** `scope.confirmed: false`; LA ist nur bedingt (`conditional_topics: "
              f"{sc.get('conditional_topics')}`), ausgeschlossene Kapitel: {sc.get('excluded_topics') or 'keine angegeben'}.",
              "- **Warum wichtig:** Die Themenauswahl bestimmt die Punkteverteilung; "
              "ein falscher Umfang verschiebt jede Themenverteilung.",
              "- **Synthetisches Profil:** Die Themenliste deckt "
              f"{', '.join(sc.get('covered_topics') or [])} ab. Der Umfang der linearen Algebra bleibt zu klären.",
              "- **Warum nicht automatisch:** Ob LA prüfungsrelevant ist, entscheidet die Lehrperson; "
              "die Materiallage ist mehrdeutig.",
              "- **Empfehlung:** Umfang bei der Lehrperson erfragen und als `scope.confirmed: true` mit "
              "`excluded_topics` eintragen; bis dahin die Szenarien `la_covered_only` (primär) und `la_excluded` (Alternative) getrennt betrachten.", ""]
    L += ["## B. Ihre Entscheidung: Validierungsstufe", "",
          "- **Was:** Soll eine forschungsgrade Prüfung (Workflow B) stattfinden, und wer prüft?",
          "- **Warum wichtig:** Nur menschlich verifizierte Annotationen machen den Final-Backtest bindend. "
          "Workflow A (automatisch, vorläufig) bleibt ohne Sie nutzbar, ist aber nie bindend.",
          f"- **Software-Befund:** {q['flags'].get('ai_flagged_any_pass', 0)} markierte und {len(disputed)} "
          "strittige Teilaufgaben sowie alle Teilaufgaben mit hoher Punktzahl sind in `review workbook` priorisiert.",
          "- **Warum nicht automatisch:** Eine Verifikation durch KI wäre keine unabhängige Prüfung "
          "(korrelierte Fehler); sie darf nicht als menschlich ausgegeben werden.",
          "- **Empfehlung:** Wenn bindende Ergebnisse gewünscht sind: `decisions.yaml` selbst ausfüllen "
          "(Priorität: markierte, strittige, punktstarke Teilaufgaben; Rest per `accept_unlisted`) und "
          "`review apply` erst als Probelauf ausführen. Sonst bei Workflow A bleiben und Ergebnisse als vorläufig lesen."]
    if decisions == "unfilled_stale":
        L += ["- **Hinweis:** Ihre `decisions.yaml` ist noch nicht ausgefüllt, stammt aber aus der älteren Vorlage "
              "(vor den Revisionen der Phase 6.1). Ersetzen Sie sie vor dem Ausfüllen durch die aktuelle "
              "`decisions_template.yaml` (die Software überschreibt Ihre Datei nie selbst)."]
    elif decisions == "filled":
        L += ["- **Hinweis:** `decisions.yaml` enthält bereits einen Prüfer; prüfen Sie mit `review apply` (Probelauf), "
              "ob sie zum aktuellen Stand passt."]
    L += ["",
          "## C. Expertenbewertung (Gate vor jeder Zielprognose)", "",
          "- **Was:** `exampredict expert status` meldet, ob Ihre Einschätzung aufgezeichnet ist.",
          "- **Warum wichtig:** Schutz gegen Ankereffekte; ohne sie wird keine Zielprognose erzeugt.",
          "- **Warum nicht automatisch:** Die Einschätzung ist Ihre; ein Agent darf sie nicht ausfüllen.",
          "- **Empfehlung:** Gate beibehalten; Einschätzung erst ausfüllen, wenn Sie eine Zielprognose wollen "
          "(sie ist nicht blind: `prior_exposure` angeben).", "",
          "## D. Von der Software geklärt (nur zur Information, keine Aktion nötig)", "",
          f"- Konventionen `{conv.label}` (sha256 `{conv.sha256[:12]}`): "
          + "; ".join(f"{c.name} = {c.adopted}" + (f" (Ausnahmen: {len(c.exceptions)})" if c.exceptions else "")
                      for c in conv.conventions.values()) + ".",
          f"- Konventionskonformität: {q['consistency']['convention_conformance']['ok']}/"
          f"{q['consistency']['convention_conformance']['of']}.",
          f"- Taxonomielücken (Kandidaten für Taxonomie v2, keine Umetikettierung): "
          f"{', '.join(g['item'] for g in conv.taxonomy_gaps)}."]
    for d in swaps:
        L.append(f"- {d['item']} ({d['points']} P.): Engine wählt {d['engine']} (das Material/Vehikel), "
                 f"kuratiert ist {d['curated']} (die geprüfte Operation). Vehikelprinzip (ADR 0002) bestätigt "
                 "die kuratierte Einordnung; bei Workflow B bitte kurz bestätigen.")
    for d in real:
        L.append(f"- {d['item']} ({d['points']} P.): Engine {d['engine']} vs. kuratiert {d['curated']}; "
                 "keine Vehikel-Erklärung – Priorität für Workflow B.")
    L += ["", f"Inhaltliche Fragen an Sie aus der Annotation: **{len(real)}** (Teilaufgaben ohne Vehikel-Erklärung)."]
    return "\n".join(L) + "\n"


def owner_inputs_open(target: dict[str, Any] | None = None) -> list[str]:
    target = target or _target()
    out = [f for f in _TARGET_FIELDS if target.get(f) in (None, "")]
    if not (target.get("scope") or {}).get("confirmed", False):
        out.append("scope")
    return out

