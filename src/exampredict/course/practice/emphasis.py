"""Relative-emphasis views over a resolved practice scope (zero-history regime; descriptive, never probabilities).

Unit = one eligible exercise task, split equally across its topics. Per topic t:
  u_t  = sum of unit shares
  b_t  = u_t / (u_t + kappa)                          (saturating: many tasks never dominate without bound)
  m_t  = 1 + mock_boost if t occurs in an in-scope task of a format reference (practice material), else 1
  n_t  = 1 + beta * min(1, g_t / G)                   (notes view only; g_t = independent note groups)
Baseline view w_t = b_t * m_t; notes view w_t = b_t * m_t * n_t; shares are w_t / sum w.
Notes can only reinforce (n_t >= 1): a topic without note items keeps n_t = 1 and is reported as missing,
never as negative evidence. Note items count only if independent (``notes.is_independent``), observed
(not an uncertain transcription) and not of high uncertainty; copies are merged by ``notes.evidence_groups``.
Coverage-aware: a topic whose script sections the notes never cite is "not covered by notes" (missing).

Optional history view (only when the design names a frozen history profile): h_t is a descriptive profile of
historical practice papers restricted to the in-scope topics (renormalised; the dropped mass is reported),
and history view = lam * h_t + (1 - lam) * notes view, with lam fixed in the design before planning. Without a
history profile the output (and its hash) is exactly the two-view output above.
"""
from __future__ import annotations

from typing import Any

from exampredict.course import notes as notes_mod
from exampredict.course import pipeline as pipeline_mod
from exampredict.course.registry import CourseContext
from exampredict.course.store import semantic_hash

DEFAULTS = {"kappa": 1.0, "beta": 0.25, "G": 10, "mock_boost": 0.15,
            "note_uncertainty_allowed": ["low", "medium"], "note_transcription_allowed": ["observed"]}
VIEW_WORDS = ("relative emphasis", "evidence-supported relevance")


def note_sources(ctx: CourseContext) -> list[str]:
    run = pipeline_mod.latest_run(ctx)
    classify = pipeline_mod.step_data(ctx, run, "classify")
    return sorted(s for s, c in classify.items() if c["effective_kind"] == "lecture_notes")


def note_groups(ctx: CourseContext, topics: set[str], settings: dict[str, Any]) -> dict[str, Any]:
    extractions = {}
    for sid in note_sources(ctx):
        raw = notes_mod.load(ctx, sid)
        if raw is not None:
            extractions[sid] = raw
    groups = notes_mod.evidence_groups(extractions)
    per_topic: dict[str, set[str]] = {}
    excluded = {"not_independent": 0, "uncertain": 0, "topic_out_of_scope": 0}
    cited_sections: set[str] = set()
    for sid, raw in extractions.items():
        for it in raw.get("items") or []:
            for r in it.get("script_refs") or []:
                cited_sections.add(str(r))
            if not notes_mod.is_independent(it):
                excluded["not_independent"] += 1
                continue
            if it.get("uncertainty") not in settings["note_uncertainty_allowed"] or \
                    it.get("transcription") not in settings["note_transcription_allowed"]:
                excluded["uncertain"] += 1
                continue
            t = it.get("topic")
            if t not in topics:
                excluded["topic_out_of_scope"] += 1
                continue
            per_topic.setdefault(t, set()).add(groups.get(f"{sid}:{it['id']}", f"{sid}:{it['id']}"))
    return {"groups": {t: len(g) for t, g in per_topic.items()}, "excluded_items": excluded,
            "documents": len(extractions), "cited_sections": sorted(cited_sections)}


def _covered(script_refs: list[str], cited: set[str]) -> bool:
    for s in script_refs:
        s = str(s)
        if any(c == s or c.startswith(s + ".") or s.startswith(c + ".") for c in cited):
            return True
    return False


def compute(ctx: CourseContext, resolved: dict[str, Any], settings: dict[str, Any] | None = None,
            history: dict[str, Any] | None = None) -> dict[str, Any]:
    st = {**DEFAULTS, **(settings or {})}
    return compute_core(resolved, note_groups(ctx, set(resolved["topics_in_scope"]), st), st, history=history)


def compute_core(resolved: dict[str, Any], ng: dict[str, Any], settings: dict[str, Any] | None = None,
                 history: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pure computation from a resolved scope and the counted note groups (testable without a workspace).

    ``history``: {"profile": {topic: share}, "weight": lam, "file": ..., "sha256": ..., "label": ...}."""
    st = {**DEFAULTS, **(settings or {})}
    topics = list(resolved["topics_in_scope"])
    u: dict[str, float] = {t: 0.0 for t in topics}
    n_units: dict[str, list[str]] = {t: [] for t in topics}
    for unit in resolved["units"]:
        if unit["status"] != "eligible":
            continue
        share = 1.0 / len(unit["topics"])
        for t in unit["topics"]:
            u[t] += share
            n_units[t].append(unit["ref"])
    mock_topics: set[str] = set()
    for unit in resolved["units"]:
        if unit["status"] == "format_reference" and unit.get("format_in_scope"):
            mock_topics |= {t for t in unit["topics"] if t in u}
    cited = set(ng.get("cited_sections") or [])
    rows = []
    for t in topics:
        b = u[t] / (u[t] + st["kappa"])
        m = 1 + st["mock_boost"] if t in mock_topics else 1.0
        g = ng["groups"].get(t, 0)
        n = 1 + st["beta"] * min(1.0, g / st["G"])
        cov = _covered(resolved["topic_script_refs"].get(t) or [], cited)
        rows.append({"topic": t, "name": resolved["topic_names"].get(t), "units": round(u[t], 4),
                     "unit_refs": n_units[t], "b": b, "mock_factor": m, "note_groups": g, "note_factor": n,
                     "notes_status": "reinforced" if g else ("covered_no_items" if cov else "not_covered_missing"),
                     "w_baseline": b * m, "w_notes": b * m * n})
    for key in ("baseline", "notes"):
        s = sum(r[f"w_{key}"] for r in rows) or 1.0
        for r in rows:
            r[f"share_{key}"] = r[f"w_{key}"] / s
    rank_b = {r["topic"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: (-r["share_baseline"], r["topic"])))}
    rank_n = {r["topic"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: (-r["share_notes"], r["topic"])))}
    for r in rows:
        r["rank_baseline"], r["rank_notes"] = rank_b[r["topic"]], rank_n[r["topic"]]
    tvd = 0.5 * sum(abs(r["share_baseline"] - r["share_notes"]) for r in rows)
    out = {"schema": "pye_practice_emphasis", "version": 1, "scope_hash": resolved["scope_hash"], "settings": st,
           "terms": list(VIEW_WORDS), "rows": sorted(rows, key=lambda r: r["rank_notes"]),
           "ablation": {"tvd_baseline_vs_notes": tvd,
                        "rank_changes": {r["topic"]: r["rank_baseline"] - r["rank_notes"] for r in rows
                                         if r["rank_baseline"] != r["rank_notes"]},
                        "max_note_factor": max((r["note_factor"] for r in rows), default=1.0)},
           "notes": {k: v for k, v in ng.items() if k != "cited_sections"},
           "mock_topics": sorted(mock_topics),
           "disclaimer": "descriptive relative emphasis of the scoped exercise material; not a probability and "
                         "not a forecast of exam content"}
    if history is not None:
        _add_history(out, rows, topics, history)
    out["emphasis_hash"] = semantic_hash(out)
    return out


def _add_history(out: dict[str, Any], rows: list[dict[str, Any]], topics: list[str], history: dict[str, Any]) -> None:
    lam = float(history["weight"])
    if not 0.0 <= lam <= 1.0:
        raise ValueError("history weight must lie in [0, 1]")
    prof = {t: float(v) for t, v in history["profile"].items()}
    total = sum(prof.values()) or 1.0
    kept = {t: prof.get(t, 0.0) / total for t in topics}
    k = sum(kept.values())
    if k <= 0:
        raise ValueError("history profile has no mass on the in-scope topics")
    for r in rows:
        r["share_history_profile"] = kept[r["topic"]] / k
        r["share_history"] = lam * r["share_history_profile"] + (1 - lam) * r["share_notes"]
    rank_h = {r["topic"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: (-r["share_history"], r["topic"])))}
    for r in rows:
        r["rank_history"] = rank_h[r["topic"]]
    out["history"] = {"weight": lam, "file": history.get("file"), "sha256": history.get("sha256"),
                      "label": history.get("label"), "basis": history.get("basis"),
                      "dropped_out_of_scope_mass": 1.0 - k,
                      "tvd_history_vs_notes": 0.5 * sum(abs(r["share_history"] - r["share_notes"]) for r in rows),
                      "tvd_profile_vs_notes": 0.5 * sum(abs(r["share_history_profile"] - r["share_notes"]) for r in rows)}
    out["disclaimer"] = ("descriptive relative emphasis of the scoped exercise material and of historical practice "
                         "papers; not a probability and not a forecast of exam content")
