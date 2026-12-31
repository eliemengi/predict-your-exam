"""Descriptive analyses next to the backtest: relevance of older finals, limits of the point-share task, examination
structure, task types and sensitivity to disputed labels. Nothing here chooses a method."""
from __future__ import annotations

import statistics
from itertools import combinations
from typing import Any

from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.finalexam.labels import LabelError, Units


def tvd(a: ExamLabels, b: ExamLabels) -> float:
    return 0.5 * sum(abs(a.share[u] - b.share[u]) for u in a.share)


def _avg(x: list[float]) -> float | None:
    return round(sum(x) / len(x), 4) if x else None


def occurrence_sets(proposals: dict[str, Any], units: Units, corpus: dict[str, Any]) -> dict[str, set[str]]:
    """Units per final: from the point labels, and for papers without points from the task-level evidence labels."""
    out: dict[str, set[str]] = {}
    kinds = {e["event"]: e for e in corpus["events"] if e["kind"] == "final"}
    for k, items in proposals["events"].items():
        if k in kinds:
            bonus = {i["ref"] for i in kinds[k]["items"] if i["bonus"]}
            out[k] = {u for r, t in items.items() if r not in bonus for u in units.shares(t)}
    for k, items in (proposals.get("evidence_events") or {}).items():
        if k not in kinds:
            continue
        if {i["ref"] for i in kinds[k]["items"]} != set(items):
            raise LabelError(f"{k}: evidence labels and tasks differ")
        out[k] = {units.unit(c) for t in items.values() for c in t if c != "OUTSIDE"}
    return out


def era_relevance(table: LabelTable, era_of: dict[str, str], occ: dict[str, set[str]], corpus: dict[str, Any],
                  current: list[str]) -> dict[str, Any]:
    """How close older finals are to the finals of the present course. Repeated papers count once."""
    ev = {e["event"]: e for e in corpus["events"]}
    keys = [k for k in occ if not ev[k].get("same_content_as")]
    cur = [k for k in keys if ev[k]["era"] in current]
    share = {e.exam_key: e for e in table.exams}

    def jac(a: str, b: str) -> float:
        return len(occ[a] & occ[b]) / len(occ[a] | occ[b])

    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(ev[k]["era"], []).append(k)
    out: dict[str, Any] = {}
    for g, ks in groups.items():
        pts = [k for k in ks if k in share]
        out[g] = {"finals": len(ks), "with_points": len(pts),
                  "topic_overlap_with_current": _avg([jac(a, b) for a in ks for b in cur if a != b]),
                  "tvd_to_current": _avg([tvd(share[a], share[b]) for a in pts for b in cur if a != b]),
                  "tvd_within": _avg([tvd(share[a], share[b]) for a, b in combinations(pts, 2)]),
                  "occurrence_rate": {u: round(sum(u in occ[k] for k in ks) / len(ks), 3) for u in table.units}}
    legacy = [e for e in table.exams if era_of[e.exam_key] not in current]
    third = max(1, len(legacy) // 3)
    out["legacy_by_age"] = [{"from": p[0].semester, "to": p[-1].semester, "finals": len(p), "tvd_to_current": _avg(
        [tvd(a, share[b]) for a in p for b in cur])} for p in (legacy[:third], legacy[third:2 * third], legacy[2 * third:]) if p]
    return out


def limits_of_the_task(table: LabelTable, era_of: dict[str, str], current: list[str]) -> dict[str, Any]:
    """The best constant profile in hindsight bounds every method that predicts from topic history alone."""
    cur = [e for e in table.exams if era_of[e.exam_key] in current]
    old = [e for e in table.exams if era_of[e.exam_key] not in current]

    def loo(es: list[ExamLabels]) -> float | None:
        v = []
        for e in es:
            rest = [x for x in es if x is not e]
            v.append(0.5 * sum(abs(e.share[u] - sum(x.share[u] for x in rest) / len(rest)) for u in table.units))
        return _avg(v)

    def hindsight(es: list[ExamLabels]) -> float | None:
        med = {u: statistics.median(e.share[u] for e in es) for u in table.units}
        s = sum(med.values())
        return _avg([0.5 * sum(abs(e.share[u] - med[u] / s) for u in table.units) for e in es])

    gap = 0.5 * sum(abs(sum(e.share[u] for e in cur) / len(cur) - sum(e.share[u] for e in old) / len(old))
                    for u in table.units) if cur and old else None
    return {"independent_exams": {"current": len(cur), "legacy": len(old)},
            "leave_one_out_mean_tvd": {"current": loo(cur), "legacy": loo(old)},
            "best_constant_in_hindsight_tvd": {"current": hindsight(cur), "legacy": hindsight(old)},
            "tvd_between_era_means": round(gap, 4) if gap is not None else None}


STRUCTURE = ("tasks", "items", "largest_task", "smallest_task", "units")


def structure_of(event: dict[str, Any], occ: set[str]) -> dict[str, float]:
    by: dict[int, float] = {}
    for i in event["items"]:
        if not i["bonus"]:
            by[i["task"]] = by.get(i["task"], 0.0) + i["points"]
    tot = sum(by.values())
    return {"tasks": len(by), "items": sum(not i["bonus"] for i in event["items"]),
            "largest_task": 100 * max(by.values()) / tot, "smallest_task": 100 * min(by.values()) / tot,
            "units": len(occ)}


def structure_backtest(corpus: dict[str, Any], table: LabelTable, era_of: dict[str, str], occ: dict[str, set[str]],
                       folds: list[str], current: list[str]) -> dict[str, Any]:
    """Structure of the next final from the earlier ones (point values in percent of the exam)."""
    ev = {e["event"]: e for e in corpus["events"]}
    rows = [(e.exam_key, structure_of(ev[e.exam_key], occ[e.exam_key])) for e in table.exams]
    methods = {"last": lambda c, a: c[-1], "mean_current": lambda c, a: sum(c) / len(c),
               "median_current": lambda c, a: statistics.median(c), "mean_all": lambda c, a: sum(a) / len(a)}
    err: dict[str, dict[str, list[float]]] = {m: {s: [] for s in STRUCTURE} for m in methods}
    for i, (k, y) in enumerate(rows):
        cur = [r for q, r in rows[:i] if era_of[q] in current]
        if k not in folds or not cur:
            continue
        for m, fn in methods.items():
            for s in STRUCTURE:
                err[m][s].append(abs(fn([r[s] for r in cur], [r[s] for _, r in rows[:i]]) - y[s]))
    return {"mae": {m: {s: _avg(v) for s, v in d.items()} for m, d in err.items()},
            "method_kind": "baseline",
            "observed_current": {k: {s: round(v, 1) for s, v in r.items()} for k, r in rows if era_of[k] in current}}


def type_backtest(types: dict[str, set[str]], dates: dict[str, Any], era_of: dict[str, str], folds: list[str],
                  current: list[str]) -> dict[str, Any]:
    """Occurrence of task types. The reference is the output of the rule engine, not a verified annotation."""
    names = sorted({t for s in types.values() for t in s})
    keys = sorted(types, key=lambda k: dates[k])
    err: dict[str, list[float]] = {"rate_current": [], "rate_all": [], "last": []}
    for i, k in enumerate(keys):
        cur = [q for q in keys[:i] if era_of[q] in current]
        if k not in folds or not cur:
            continue
        for t in names:
            y = float(t in types[k])
            p = {"rate_current": (0.5 + sum(t in types[q] for q in cur)) / (1 + len(cur)),
                 "rate_all": (0.5 + sum(t in types[q] for q in keys[:i])) / (1 + i), "last": float(t in types[cur[-1]])}
            for m, v in p.items():
                err[m].append((v - y) ** 2)
    now = [k for k in keys if era_of[k] in current]
    return {"reference": "rule engine output (unverified)", "brier": {m: _avg(v) for m, v in err.items()},
            "rate_current": {t: round(sum(t in types[k] for k in now) / len(now), 3) for t in names} if now else {}}
