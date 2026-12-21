"""Annotation quality checks (Phase 6.1).

Every number here is one of three kinds, and the report keeps them apart:

* **internal consistency**: do the curated labels follow the versioned conventions, and are
  near-identical tasks of different exams labelled alike?
* **automated agreement**: how often the local engine (rules + similarity) agrees with the curated
  labels. The engine rules were written while looking at the curated midterm labels (in-sample), so
  this is NOT accuracy, and it is never reported as precision/recall/F1.
* **plausibility/coverage**: unclassified rate, taxonomy coverage, support categories (also on the
  unlabelled finals).

Measured accuracy needs a human-verified reference (Workflow B); until then there is none.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from exampredict.annotation import AnnotationItem, Taxonomy, subtask_ref

from .conventions import Conventions
from .engine import AutoLabel, Neighbours

# derived per-item annotation state (precedence order, strongest first)
STATES = ("human_verified", "rejected", "disputed", "ai_reviewed", "rule_checked", "auto_classified",
          "proposed", "unclassified")
NOT_ACCURACY = ("agreement between automated signals and curated (AI-proposed, not human-verified) labels; "
                "the engine rules were written in-sample: this is NOT accuracy")


def primary(topics: dict[str, float]) -> str | None:
    return max(topics, key=lambda k: (topics[k], k)) if topics else None


def coarse_set(topics: dict[str, float], vehicles: list[str], tax: Taxonomy) -> set[str]:
    return {tax.coarse(c) for c in [*topics, *vehicles]}


def jaccard(a: set[str], b: set[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def item_state(item: AnnotationItem | None, auto: AutoLabel | None, tax: Taxonomy) -> tuple[str, dict[str, bool]]:
    """Derived state + flags. Flags are independent facts; the state is the strongest one.

    * human_verified: status verified (only a human can set it).
    * rejected: status rejected / needs_review.
    * disputed: the latest AI verdict is `uncertain`, or the local engine names a different primary
      coarse unit than the curated label (two automated signals disagree).
    * ai_reviewed: at least one AI-assisted review verdict, no dispute.
    * rule_checked: curated label and engine agree at coarse level (and no AI verdict).
    * auto_classified: engine label only (no curated label, e.g. finals).
    """
    rule_ok = engine_conflict = False
    if item is not None and auto is not None and auto.topics and item.topics:
        rule_ok = tax.coarse(primary(auto.topics)) == tax.coarse(primary(item.topics))
        engine_conflict = not rule_ok
    flags = {"ai_reviewed": bool(item and item.review_verdicts), "ai_flagged_any_pass": bool(item and item.ai_flagged),
             "rule_checked": rule_ok, "engine_conflict": engine_conflict,
             "unresolved": bool(item and item.unresolved)}
    if item is None:
        return ("auto_classified" if auto and auto.topics else "unclassified"), flags
    if item.status == "verified":
        return "human_verified", flags
    if item.status in {"rejected", "needs_review"}:
        return "rejected", flags
    if item.unresolved or engine_conflict:
        return "disputed", flags
    if flags["ai_reviewed"]:
        return "ai_reviewed", flags
    return ("rule_checked" if rule_ok else "proposed"), flags


def curated_items(corpus) -> dict[tuple[str, str], tuple[AnnotationItem, float | None]]:
    out = {}
    for key, ann in corpus.annotations.items():
        pts = {subtask_ref(t["number"], s["label"]): s.get("points") for t in corpus.exams[key]["tasks"]
               for s in t["subtasks"]}
        for it in ann.items.values():
            out[(key, it.ref)] = (it, pts.get(it.ref))
    return out


def evaluate(corpus, auto: list[AutoLabel], nb: Neighbours | None, conv: Conventions,
             alternatives: dict[str, Any] | None = None, pair_cosine: float = 0.6) -> dict[str, Any]:
    tax = corpus.tax
    cur = curated_items(corpus)
    by_key = {(a.exam_key, a.ref): a for a in auto}
    cmp_rows: list[dict[str, Any]] = []
    for key, (it, pts) in sorted(cur.items()):
        a = by_key.get(key)
        if a is None:
            cmp_rows.append({"item": f"{key[0]}/{key[1]}", "missing_in_engine": True})
            continue
        cp, ap = primary(it.topics), primary(a.topics)
        cmp_rows.append({
            "item": f"{key[0]}/{key[1]}", "points": pts, "curated": cp, "engine": ap, "method": a.method,
            "support": a.support,
            "coarse_agree": ap is not None and tax.coarse(cp) == tax.coarse(ap),
            "fine_agree": ap == cp,
            "knn_agree": a.knn_coarse is not None and a.knn_coarse == tax.coarse(cp),
            "coarse_set_jaccard": jaccard(coarse_set(it.topics, it.vehicles, tax), coarse_set(a.topics, a.vehicles, tax)),
            "type_jaccard": jaccard(set(it.types), set(a.types)),
        })
    rows = [r for r in cmp_rows if not r.get("missing_in_engine")]
    n = len(rows)
    pts_total = sum(r["points"] or 0 for r in rows)

    def rate(pred) -> dict[str, Any]:
        k = sum(1 for r in rows if pred(r))
        return {"count": k, "of": n, "rate": round(k / n, 3) if n else None}

    by_support: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_support[r["support"]].append(r["coarse_agree"])
    agreement = {
        "kind": "automated agreement (in-sample)", "caveat": NOT_ACCURACY,
        "coarse_primary": rate(lambda r: r["coarse_agree"]),
        "fine_primary": rate(lambda r: r["fine_agree"]),
        "similarity_only_coarse (leave-one-exam-out)": rate(lambda r: r["knn_agree"]),
        "point_weighted_coarse": round(sum(r["points"] or 0 for r in rows if r["coarse_agree"]) / pts_total, 3)
        if pts_total else None,
        "mean_coarse_set_jaccard (primary + vehicles)": round(sum(r["coarse_set_jaccard"] for r in rows) / n, 3) if n else None,
        "mean_task_type_jaccard": round(sum(r["type_jaccard"] for r in rows) / n, 3) if n else None,
        "coarse_agreement_by_support": {s: {"agree": sum(v), "of": len(v)} for s, v in sorted(by_support.items())},
        "disagreements": [r for r in rows if not r["coarse_agree"]],
    }

    # ---------------------------------------------------------------- internal consistency
    conformance = []
    alt_items = (alternatives or {}).get("items") or {}
    for c in conv.conventions.values():
        for ek, ref in c.items:
            want = c.exceptions.get((ek, ref), c.adopted)
            have = (alt_items.get(f"{ek}/{ref}") or {}).get("current")
            conformance.append({"item": f"{ek}/{ref}", "convention": c.name, "expected": want, "recorded": have,
                                "ok": have == want})
    pairs = []
    if nb is not None:
        labelled = [(k, nb.index[k]) for k in sorted(cur) if k in nb.index]
        for x in range(len(labelled)):
            for y in range(x + 1, len(labelled)):
                (k1, n1), (k2, n2) = labelled[x], labelled[y]
                if k1[0] == k2[0]:
                    continue
                cos = float((nb.X[n1] @ nb.X[n2].T).toarray()[0, 0])
                if cos < pair_cosine:
                    continue
                c1, c2 = tax.coarse(primary(cur[k1][0].topics)), tax.coarse(primary(cur[k2][0].topics))
                pairs.append({"a": f"{k1[0]}/{k1[1]}", "b": f"{k2[0]}/{k2[1]}", "cosine": round(cos, 3),
                              "a_coarse": c1, "b_coarse": c2, "same_coarse": c1 == c2})
    consistency = {
        "kind": "internal consistency",
        "convention_conformance": {"ok": sum(c["ok"] for c in conformance), "of": len(conformance),
                                   "violations": [c for c in conformance if not c["ok"]]},
        "similar_cross_exam_pairs": {"threshold_cosine": pair_cosine, "n": len(pairs),
                                     "same_coarse": sum(p["same_coarse"] for p in pairs),
                                     "different_coarse": [p for p in pairs if not p["same_coarse"]]},
    }

    # ---------------------------------------------------------------- coverage / plausibility
    leaves = [c for c in tax.topics if not any(t.get("parent") == c for t in tax.topics.values())]
    used_cur = {c for it, _ in cur.values() for c in it.topics}
    used_auto = {c for a in auto for c in a.topics}
    finals = [a for a in auto if a.kind != "midterm"]
    coverage = {
        "kind": "plausibility / coverage",
        "taxonomy_fine_topics": len(leaves),
        "fine_topics_used_as_primary_curated": len(used_cur),
        "fine_topics_used_as_primary_engine": len(used_auto),
        "never_used_curated": sorted(set(leaves) - used_cur),
        "engine_support_midterms": dict(Counter(a.support for a in auto if a.kind == "midterm")),
        "engine_support_finals": dict(Counter(a.support for a in finals)),
        "engine_methods": dict(Counter(a.method.split(":")[0] for a in auto)),
        "unclassified_rate_all": round(sum(1 for a in auto if not a.topics) / len(auto), 3) if auto else None,
        "unclassified_finals": [f"{a.exam_key}/{a.ref}" for a in finals if not a.topics],
        "taxonomy_gaps_recorded": [g["item"] for g in conv.taxonomy_gaps],
    }

    # ---------------------------------------------------------------- sensitivity
    sens = []
    for key in sorted(corpus.annotations):
        tot = defaultdict(float)
        for source in ("curated", "engine"):
            for (ek, ref), (it, pts) in cur.items():
                if ek != key:
                    continue
                topics = it.topics if source == "curated" else (by_key.get((ek, ref)) or AutoLabel(
                    ek, ref, "midterm", pts, {}, [], [], "", "", None, None, 0.0)).topics
                for c, w in topics.items():
                    tot[(source, tax.coarse(c))] += (pts or 0) * w
        s_cur = sum(v for (s, _), v in tot.items() if s == "curated") or 1.0
        s_eng = sum(v for (s, _), v in tot.items() if s == "engine") or 1.0
        units = {u for _, u in tot}
        l1 = sum(abs(tot[("curated", u)] / s_cur - tot[("engine", u)] / s_eng) for u in units)
        sens.append({"exam": key, "l1_coarse_point_share": round(l1, 3)})
    sensitivity = {"kind": "sensitivity of coarse point shares to the label source (curated vs engine)",
                   "per_exam": sens,
                   "max_l1": max((s["l1_coarse_point_share"] for s in sens), default=None)}

    states, flags = Counter(), Counter()
    per_item = {}
    for key, (it, _) in cur.items():
        st, fl = item_state(it, by_key.get(key), tax)
        states[st] += 1
        flags.update(k for k, v in fl.items() if v)
        per_item[f"{key[0]}/{key[1]}"] = st
    for a in finals:
        states[item_state(None, a, tax)[0] + " (finals)"] += 1
    return {"agreement": agreement, "consistency": consistency, "coverage": coverage, "sensitivity": sensitivity,
            "states": dict(states), "flags": dict(flags), "item_states": per_item,
            "measured_accuracy": None,
            "measured_accuracy_note": "no human-verified reference exists; accuracy is not measured"}


def render_markdown(q: dict[str, Any], meta: dict[str, Any]) -> str:
    a, c, cv, s = q["agreement"], q["consistency"], q["coverage"], q["sensitivity"]
    L = ["# Annotation quality report (Phase 6.1)", "",
         f"Engine: `{meta.get('rules')}` (rules sha256 `{str(meta.get('rules_sha256'))[:12]}`), "
         f"conventions: `{meta.get('conventions')}`.", "",
         "> Three kinds of evidence, kept apart. **None of this is measured accuracy**: no human-verified",
         "> reference exists. Agreement is between automated signals and AI-proposed labels; the engine rules",
         "> were written in-sample, and AI passes share errors. No precision/recall/F1 is reported.", "",
         "## Derived annotation states (midterm sub-parts)", "",
         "| state | items |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in sorted(q["states"].items(), key=lambda kv: kv[0])]
    L += ["", "Flags (independent): " + ", ".join(f"{k}={v}" for k, v in sorted(q["flags"].items())), "",
          "## 1. Automated agreement (in-sample, not accuracy)", ""]
    for k in ("coarse_primary", "fine_primary", "similarity_only_coarse (leave-one-exam-out)"):
        v = a[k]
        L.append(f"- {k}: {v['count']}/{v['of']} ({v['rate']})")
    L += [f"- point-weighted coarse agreement: {a['point_weighted_coarse']}",
          f"- mean coarse-set Jaccard (primary + vehicles): {a['mean_coarse_set_jaccard (primary + vehicles)']}",
          f"- mean task-type Jaccard: {a['mean_task_type_jaccard']}",
          "- coarse agreement by engine support: " + ", ".join(
              f"{k} {v['agree']}/{v['of']}" for k, v in a["coarse_agreement_by_support"].items()), "",
          "| item | pts | curated | engine | method | support |", "|---|---:|---|---|---|---|"]
    L += [f"| {r['item']} | {r['points']} | {r['curated']} | {r['engine']} | {r['method']} | {r['support']} |"
          for r in a["disagreements"]]
    cc = c["convention_conformance"]
    pp = c["similar_cross_exam_pairs"]
    L += ["", "## 2. Internal consistency", "",
          f"- convention conformance: {cc['ok']}/{cc['of']}",
          f"- cross-exam pairs with cosine >= {pp['threshold_cosine']}: {pp['n']}, same coarse unit {pp['same_coarse']}"]
    L += [f"  - differs: {p['a']} ({p['a_coarse']}) vs {p['b']} ({p['b_coarse']}), cosine {p['cosine']}"
          for p in pp["different_coarse"]]
    L += ["", "## 3. Plausibility / coverage", "",
          f"- fine topics used as primary: curated {cv['fine_topics_used_as_primary_curated']}, engine "
          f"{cv['fine_topics_used_as_primary_engine']} of {cv['taxonomy_fine_topics']}",
          f"- never used (curated): {', '.join(cv['never_used_curated']) or '-'}",
          f"- engine support, midterms: {cv['engine_support_midterms']}",
          f"- engine support, finals (no curated labels): {cv['engine_support_finals']}",
          f"- engine methods: {cv['engine_methods']}",
          f"- unclassified rate (all exams): {cv['unclassified_rate_all']}; finals: "
          f"{', '.join(cv['unclassified_finals']) or '-'}",
          f"- recorded taxonomy gaps: {', '.join(cv['taxonomy_gaps_recorded'])}",
          "", "## 4. Sensitivity", "",
          "L1 distance between per-exam coarse point shares from curated vs engine labels "
          f"(0 = identical, 2 = disjoint); max {s['max_l1']}:", ""]
    L += [f"- {x['exam']}: {x['l1_coarse_point_share']}" for x in s["per_exam"]]
    L += ["", "## Measured accuracy", "", "Not available: " + q["measured_accuracy_note"] + "."]
    return "\n".join(L) + "\n"


def assess(settings, rules_path=None, conventions_path=None, kinds: tuple[str, ...] = ("midterm", "final")):
    """Run the local engine against the curated corpus and compute every quality check.

    Returns ``(auto_labels, meta, quality, corpus, conventions)``. Reads only; writes nothing."""
    import yaml

    from exampredict.review_workflow import load_corpus

    from .conventions import load_conventions
    from .engine import engine_items, load_rules, run_engine

    corpus = load_corpus(settings)
    tax = corpus.tax
    conv = load_conventions(conventions_path, tax)
    labelled = {(k, it.ref): it.topics for k, ann in corpus.annotations.items() for it in ann.items.values()}
    auto, meta = run_engine(settings, tax, labelled, rules_path, kinds)
    raw, _ = load_rules(rules_path, tax)
    nb = Neighbours(engine_items(settings, kinds), labelled, raw["similarity"])
    alts_path = settings.annotations_dir / "review" / "alternatives.yaml"
    alts = yaml.safe_load(alts_path.read_text(encoding="utf-8")) if alts_path.exists() else None
    meta["conventions"], meta["conventions_sha256"] = conv.label, conv.sha256
    return auto, meta, evaluate(corpus, auto, nb, conv, alts), corpus, conv
