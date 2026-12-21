"""Exam-level quality gates of generator v3 that run BEFORE rendering (Phase 7.5 §26, gates B, C, G, H, J, K).

Each gate returns a list of problems (empty = passed). The layout/visual gates that need the rendered PDF live in
``layout.py``; question/solution agreement and leakage are checked in ``build.py``. What a gate cannot establish
(natural examination language, pedagogical quality) is left to the documented human/visual gates; a keyword test
is never presented as proof of good language."""
from __future__ import annotations

import re
from typing import Any

from exampredict.generator.v3 import notation
from exampredict.generator.v3.model import MainTask
from exampredict.generator.v3.originality import Originality
from exampredict.generator.v3.planner import CLASS_OF, tolerance

SUBSPACE_METHODS = {"la.subspace_counterexample", "la.subspace_proof"}


def all_texts(t: MainTask) -> list[str]:
    out = [t.intro, t.sol_intro] + [s for i in t.items for s in (i.text, i.answer)]
    if t.role == "proof_critique":
        pd = t.data["proof"]
        out += [pd["claim"]] + [s["text"] for s in pd["steps"]] + [s["reason"] or "" for s in pd["steps"]]
    return out


def _term_re(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-zÄÖÜäöüß])" + re.escape(term) + r"(?![a-zäöüß])")


def scope_problems(tasks: list[MainTask], cfg: dict[str, Any], scenario: str) -> list[str]:
    """Gate B: excluded LA concepts never appear (exam, solutions, statements, proofs); la_excluded has no LA at
    all; subspace decisions stay below the declared limits (V2 rejection: 16 points of repeated decisions)."""
    la = cfg["linear_algebra"]
    out = []
    for t in tasks:
        for s in all_texts(t):
            for term in la["forbidden_terms"]:
                if _term_re(term).search(s):
                    out.append(f"task {t.number}: excluded concept term {term!r}")
        if scenario != "la_covered_only":
            if t.grammar == "vector_space_intro" or any(i.topic == "LA" for i in t.items):
                out.append(f"task {t.number}: linear algebra in scenario {scenario}")
            if any(r"\vec" in s or "Vektorraum" in s or "Unterraum" in s for s in all_texts(t)):
                out.append(f"task {t.number}: vector-space content in scenario {scenario}")
    dec = [(t.number, i) for t in tasks for i in t.items if set(i.methods) & SUBSPACE_METHODS]
    if len(dec) > int(la["subspace_decisions_max"]):
        out.append(f"{len(dec)} subspace decisions > {la['subspace_decisions_max']}")
    pts = sum(i.points for _, i in dec)
    if pts > int(la["subspace_decision_points_max"]):
        out.append(f"{pts} points of subspace decisions > {la['subspace_decision_points_max']}")
    return sorted(set(out))


def workload_problems(tasks: list[MainTask], cfg: dict[str, Any]) -> list[str]:
    """Gate K (automatable part): part counts, point granularity, no repeated grammar class or statement family,
    no (non-``assess.*``) method assessed in more than two main tasks."""
    w = cfg["workload"]
    out = []
    items = [i for t in tasks for i in t.items]
    if len(items) > int(w["max_graded_items"]):
        out.append(f"{len(items)} graded items > {w['max_graded_items']}")
    for t in tasks:
        if t.role == "compact_tasks" and len(t.items) > int(w["max_parts_per_task"]):
            out.append(f"task {t.number}: {len(t.items)} parts > {w['max_parts_per_task']}")
        out += [f"task {t.number}{i.label}: {i.points} points < {w['min_points_per_part']}" for i in t.items
                if i.points < int(w["min_points_per_part"])]
    classes = [CLASS_OF[t.grammar] for t in tasks if t.role == "compact_tasks"]
    if len(classes) != len(set(classes)):
        out.append(f"repeated page-2 grammar class {classes}")
    tf = [t for t in tasks if t.role == "true_false"]
    fams = [i.data["family"] for t in tf for i in t.items]
    if len(fams) != len(set(fams)):
        out.append("repeated true/false statement family")
    count: dict[str, int] = {}
    for t in tasks:
        for m in {m for i in t.items for m in i.methods if not m.startswith("assess.")}:
            count[m] = count.get(m, 0) + 1
    out += [f"method {m} assessed in {n} main tasks" for m, n in sorted(count.items()) if n > 2]
    return out


def budget_problems(tasks: list[MainTask], record: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Gate J: exact total, realized topic points equal the plan, every topic within the declared tolerance,
    aggregate TVD, no points for a topic without allocation."""
    out = []
    total = sum(t.points for t in tasks)
    if total != int(cfg["exam"]["total_points"]):
        out.append(f"total {total} != {cfg['exam']['total_points']}")
    realized: dict[str, int] = {}
    for t in tasks:
        if t.points != sum(i.points for i in t.items):
            out.append(f"task {t.number}: points do not add up")
        for k, v in t.topic_points().items():
            realized[k] = realized.get(k, 0) + v
    if realized != {k: v for k, v in record["plan"]["realized"].items() if v}:
        out.append(f"realized topic points {realized} differ from the plan {record['plan']['realized']}")
    tgt = record["targets"]
    pol = cfg["budget"]["tolerance"]
    absd = 0.0
    for u in sorted(set(tgt) | set(realized)):
        d = realized.get(u, 0) - tgt.get(u, 0.0)
        absd += abs(d)
        if not tgt.get(u) and realized.get(u):
            out.append(f"{u}: {realized[u]} points without allocation")
        elif abs(d) > tolerance(tgt.get(u, 0.0), pol) + 1e-9:
            out.append(f"{u}: deviation {d:+.2f} outside tolerance {tolerance(tgt.get(u, 0.0), pol)}")
    if 0.5 * absd > float(pol["aggregate_tvd_points"]) + 1e-9:
        out.append(f"TVD {0.5 * absd:.2f} > {pol['aggregate_tvd_points']}")
    return out


def marking_problems(tasks: list[MainTask]) -> list[str]:
    """Gate C (marking totals): the practice marking guide of every item adds up to the item's points. Marking texts
    are inserted into LaTeX verbatim, so a '~' (a TeX tie that silently swallows the character) is rejected."""
    out = []
    for t in tasks:
        for i in t.items:
            s = sum(p for _, p in i.marking)
            if abs(s - i.points) > 1e-9 or not i.marking or any(p < 0 for _, p in i.marking):
                out.append(f"task {t.number}{i.label}: marking guide sums to {s}, item has {i.points}")
            for c, _ in i.marking:
                if "~" in c:
                    out.append(f"task {t.number}{i.label}: marking text contains a raw '~' ({c!r})")
    return out


def math_problems(tasks: list[MainTask]) -> list[str]:
    """Gate C: independent validators (``checks.validate_task``) on every task."""
    return [f"task {t.number}: {p}" for t in tasks for p in (t.validation or {}).get("problems", ["not validated"])]


def notation_problems(tasks: list[MainTask]) -> list[str]:
    """Gate G: every rule of the notation registry (each registry id has exactly one implementation)."""
    return [f"{rid}: {p}" for rid, ps in notation.lint(tasks).items() for p in ps]


def originality_problems(tasks: list[MainTask], orig: Originality | None = None) -> list[str]:
    """Gate H (originality part): no fingerprint of a historical instance in the final tasks."""
    orig = orig or Originality()
    fps = [h for t in tasks for h in (t.data.get("fingerprints") or [])]
    return orig.problems(fps)


def grammar_problems(tasks: list[MainTask], grammars: dict[str, Any]) -> list[str]:
    """Gate H (structural part): every page-2 task uses a registered grammar of its role, its parts follow the
    registered order, and dependencies only point backwards."""
    out = []
    for t in tasks:
        if t.role != "compact_tasks":
            continue
        g = grammars.get(t.grammar)
        if g is None or g.get("role") != "compact_tasks":
            out.append(f"task {t.number}: unregistered grammar {t.grammar}")
            continue
        ids = [p["id"] for p in g["parts"]]
        used = [i.data.get("part") for i in t.items]
        if any(u not in ids for u in used) or used != sorted(used, key=ids.index):
            out.append(f"task {t.number}: parts {used} not in registered order {ids}")
        labels = [i.label for i in t.items]
        for i in t.items:
            if any(d not in labels or labels.index(d) >= labels.index(i.label) for d in i.depends_on):
                out.append(f"task {t.number}{i.label}: dependency {i.depends_on} does not point backwards")
    return out


def instructor_format_problems(tasks: list[MainTask], cfg: dict[str, Any],
                               payload: dict[str, Any] | None) -> tuple[list[str], dict[str, Any]]:
    """Gate F (v3.1): owner-reported formats. The frozen payload must carry the owner-reported record (when the
    registry requires it); every reported format must have a registered practice realisation that occurs in the exam
    with the original German term unchanged; the caps bound the format-driven page-2 points (the hints supplement the
    ordinary content and never dominate it). The topic budget is checked independently by gate J."""
    from exampredict.generator.v3.planner import load_yaml

    reg, _ = load_yaml(cfg["registries"]["instructor_formats"])
    recs = ((payload or {}).get("instructor_information") or {}).get("records") or []
    if reg.get("requires_instructor_information") and not recs:
        return ["the frozen prediction carries no owner-reported instructor information"], {}
    out: list[str] = []
    reported = {f["kind"]: f for r in recs for f in r["formats"]}
    out += [f"{k}: reported format without a registered realisation" for k in sorted(set(reported) - set(reg["formats"]))]
    items = [(t, i) for t in tasks for i in t.items]
    detail: dict[str, Any] = {}
    format_points = 0
    for kind in sorted(set(reported) & set(reg["formats"])):
        spec, rz = reg["formats"][kind], reg["formats"][kind]["realization"]
        if reported[kind].get("original_term_de") != spec["original_term_de"]:
            out.append(f"{kind}: original term {reported[kind].get('original_term_de')!r} differs from the registry")
        hits = [(t, i) for t, i in items if (rz.get("role") and t.role == rz["role"])
                or set(i.methods) & set(rz.get("methods_any") or [])]
        if not hits:
            out.append(f"{kind}: not realised in the exam")
        if rz.get("printed_steps_min"):
            for t in {t.number: t for t, _ in hits if t.role == "proof_critique"}.values():
                if len(t.data["proof"]["steps"]) < int(rz["printed_steps_min"]):
                    out.append(f"{kind}: task {t.number} prints fewer than {rz['printed_steps_min']} steps")
        compact = [(t, i) for t, i in hits if t.role == "compact_tasks"]
        caps = spec.get("caps") or {}
        n_max = caps.get("compact_items_max", caps.get("items_max"))
        p_max = caps.get("compact_points_max", caps.get("points_max"))
        if n_max is not None and len(compact) > int(n_max):
            out.append(f"{kind}: {len(compact)} page-2 items > cap {n_max}")
        if p_max is not None and sum(i.points for _, i in compact) > int(p_max):
            out.append(f"{kind}: {sum(i.points for _, i in compact)} page-2 points > cap {p_max}")
        format_points += sum(i.points for _, i in compact)
        detail[kind] = {"original_term_de": spec["original_term_de"],
                        "items": list(dict.fromkeys(f"{t.number}{i.label}" if t.role == "compact_tasks"
                                                    else f"{t.number}" for t, i in hits)),
                        "points": sum(i.points for _, i in hits), "page2_points": sum(i.points for _, i in compact),
                        "interpretation": spec["interpretation"]}
    cap = (reg.get("format_caps") or {}).get("compact_format_points_max")
    if cap is not None and format_points > int(cap):
        out.append(f"format-driven page-2 points {format_points} > cap {cap}")
    detail["_summary"] = {"page2_format_points": format_points, "cap": cap,
                          "records": [r["record_id"] for r in recs]}
    return out, detail


def run_all(tasks: list[MainTask], record: dict[str, Any], cfg: dict[str, Any], scenario: str,
            grammars: dict[str, Any], payload: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    extra: dict[str, dict[str, Any]] = {}
    if (cfg.get("registries") or {}).get("instructor_formats"):
        probs, detail = instructor_format_problems(tasks, cfg, payload)
        summary = "; ".join(f"{v['original_term_de']}: {', '.join(v['items']) or '-'}"
                            for k, v in detail.items() if not k.startswith("_"))
        extra["instructor_formats"] = {"title": "Vom Eigentümer gemeldete Formate umgesetzt, Obergrenzen eingehalten",
                                       "problems": probs, "detail": summary or None, "formats": detail}
    return {
        "math": {"title": "Mathematische Korrektheit (unabhängige Validatoren)", "problems": math_problems(tasks)},
        "marking": {"title": "Bewertungsvorschlag summiert sich je Teil zu den Punkten", "problems":
                    marking_problems(tasks)},
        "scope": {"title": "Umfang/Szenario (ausgeschlossene LA-Begriffe, Unterraum-Grenzen)", "problems":
                  scope_problems(tasks, cfg, scenario)},
        "budget": {"title": "Punktebudget je Thema innerhalb der Toleranz, Summe 100", "problems":
                   budget_problems(tasks, record, cfg)},
        "workload": {"title": "Arbeitsaufwand/Wiederholung (Teilzahl, Punktgranularität, Methodenwiederholung)",
                     "problems": workload_problems(tasks, cfg)},
        "notation": {"title": "Kursnotation (Notationsregister, 17 Regeln)", "problems": notation_problems(tasks)},
        "grammar": {"title": "Aufgabengrammatik (registrierte Teile, Reihenfolge, Abhängigkeiten)", "problems":
                    grammar_problems(tasks, grammars)},
        "originality": {"title": "Originalität (keine historischen Parameter-Fingerabdrücke)", "problems":
                        originality_problems(tasks)},
    } | extra
