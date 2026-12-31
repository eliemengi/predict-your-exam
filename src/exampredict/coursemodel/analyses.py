"""Analyses next to the backtest: structure, dependencies between task families, reuse of tasks, calibration and the
limits of the available data. Nothing here chooses a method."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any

from exampredict.coursemodel.corpus import Corpus, label_table
from exampredict.course import history as H
from exampredict.evaluation.framework import FoldResult
from exampredict.finalexam import diagnostics as D


def _events(c: Corpus) -> dict[str, Any]:
    ev = []
    for k in c.order:
        items = [{"task": int(r["task"]), "points": r["points"], "bonus": False} for r in c.rows if r["paper"] == k]
        ev.append({"event": k, "items": items})
    return {"events": ev}


def structure(c: Corpus, folds: list[str]) -> dict[str, Any]:
    """Number of tasks and subtasks, size of the largest and smallest task, number of units; error per simple method."""
    table = label_table(c)
    occ = {e.exam_key: {u for u, v in e.present.items() if v} for e in table.exams}
    out = D.structure_backtest(_events(c), table, c.era_of, occ, folds, [c.current_era])
    obs = out.pop("observed_current")
    out["median_current"] = {s: statistics.median(r[s] for r in obs.values()) for s in D.STRUCTURE}
    out["range_current"] = {s: [min(r[s] for r in obs.values()), max(r[s] for r in obs.values())] for s in D.STRUCTURE}
    out["total_points_current"] = {str(p): n for p, n in sorted(Counter(c.papers[k]["total_points"] for k in obs).items())}
    return out


def _chains(c: Corpus, papers: list[str]) -> list[list[str]]:
    by: dict[tuple[str, str], list[str]] = {}
    for r in c.rows:
        if r["paper"] in papers:
            by.setdefault((r["paper"], r["task"]), []).append(r["method"])
    return list(by.values())


def dependencies(c: Corpus, folds: list[str], alpha: float = 1.0) -> dict[str, Any]:
    """Which task family follows which inside a task. Test: does the transition table (learned from earlier papers,
    shrunk towards the overall frequency) describe the next paper better than the frequencies alone?"""
    methods = sorted({r["method"] for r in c.rows})

    def fit(chains: list[list[str]]) -> tuple[Counter[str], Counter[tuple[str, str]], Counter[str]]:
        uni = Counter(m for ch in chains for m in ch[1:])
        bi = Counter((a, b) for ch in chains for a, b in zip(ch, ch[1:]))
        return uni, bi, Counter(a for ch in chains for a in ch[:-1])

    def p_uni(uni: Counter[str], m: str) -> float:
        return (uni[m] + alpha) / (sum(uni.values()) + alpha * len(methods))

    ll: dict[str, list[float]] = {"frequency": [], "transition": []}
    for k in folds:
        uni, bi, src = fit(_chains(c, c.order[:c.order.index(k)]))
        steps = [(a, b) for ch in _chains(c, [k]) for a, b in zip(ch, ch[1:])]
        if steps:
            n0 = 2.0                                           # weight of the overall frequency
            ll["frequency"].append(-sum(math.log(p_uni(uni, b)) for _, b in steps) / len(steps))
            ll["transition"].append(-sum(math.log((bi[(a, b)] + n0 * p_uni(uni, b)) / (src[a] + n0)) for a, b in steps) / len(steps))
    uni, bi, src = fit(_chains(c, c.order))
    top = [{"from": a, "to": b, "count": n, "share_of_from": round(n / src[a], 3)} for (a, b), n in bi.most_common(25) if n >= 4]
    table = label_table(c)
    n, pairs = len(table.exams), []
    for i, u in enumerate(table.units):
        for v in table.units[i + 1:]:
            pu, pv = (sum(e.present[x] for e in table.exams) / n for x in (u, v))
            joint = sum(e.present[u] * e.present[v] for e in table.exams) / n
            den = math.sqrt(pu * (1 - pu) * pv * (1 - pv))
            if den > 0:
                pairs.append({"units": [u, v], "phi": round((joint - pu * pv) / den, 3), "together": round(joint * n)})
    pairs.sort(key=lambda x: -abs(x["phi"]))
    return {"method_kind": "statistical", "folds": len(ll["frequency"]),
            "log_loss": {m: round(sum(v) / len(v), 4) if v else None for m, v in ll.items()},
            "folds_transition_better": sum(b < a for a, b in zip(ll["frequency"], ll["transition"])),
            "transitions": top, "unit_pairs": pairs[:10], "note": f"phi over {n} papers; descriptive"}


def reuse(c: Corpus) -> dict[str, Any]:
    """How much of a paper repeats earlier ones, and at which distance. The nearest earlier source counts."""
    pos = {k: i for i, k in enumerate(c.order)}
    src: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for d in c.duplicates:
        (pa, ta), (pb, tb) = d["a"], d["b"]
        if pos[pa] > pos[pb]:
            (pa, ta), (pb, tb) = (pb, tb), (pa, ta)
        src.setdefault((pb, tb), []).append((pos[pa], d["kind"]))
    per, years = {}, []
    for k in c.order:
        tot = c.papers[k]["total_points"]
        tp = c.papers[k]["task_points"]
        same = sum(p for t, p in tp.items() if any(kind == "identical" for _, kind in src.get((k, t), [])))
        any_ = sum(p for t, p in tp.items() if (k, t) in src)
        lags = []
        for t in tp:
            if (k, t) in src:
                j = max(i for i, _ in src[(k, t)])
                lags.append(round((c.date(k) - c.date(c.order[j])).days / 365.25, 1))
        years += lags
        per[k] = {"identical": round(same / tot, 3), "identical_or_near": round(any_ / tot, 3), "years_to_nearest_source": sorted(lags)}
    cur = [k for k in c.order if c.era_of[k] == c.current_era]
    return {"per_paper": per, "current_era_mean": {x: round(sum(per[k][x] for k in cur) / len(cur), 3) for x in ("identical", "identical_or_near")},
            "median_years_to_nearest_source": statistics.median(years) if years else None,
            "note": "description of the past; no statement about the coming examination"}


def calibration(dev: list[FoldResult], method: str) -> dict[str, Any]:
    """Predicted against observed frequency of the selected occurrence method. Few folds: descriptive."""
    bins: dict[int, list[tuple[float, float]]] = {}
    for r in dev:
        if r.predictor_id == method:
            for x in r.predictions.values():
                bins.setdefault(min(int(x["p"] * 5), 4), []).append((x["p"], x["y"]))
    return {"method": method, "bins": [{"range": [b / 5, (b + 1) / 5], "n": len(v), "predicted": round(sum(p for p, _ in v) / len(v), 3),
                                        "observed": round(sum(y for _, y in v) / len(v), 3)} for b, v in sorted(bins.items())],
            "note": "pooled over papers that are not independent of each other; no proof of calibration"}


def limits(c: Corpus) -> dict[str, Any]:
    out = D.limits_of_the_task(label_table(c), c.era_of, [c.current_era])
    n = H.novelty(c.order, {k: p["task_points"] for k, p in c.papers.items()}, c.duplicates)
    out["effective_papers"] = {"all": round(n["n_eff_novelty"], 2),
                               "current": round(sum(n["per_paper"][k]["novelty"] for k in c.order if c.era_of[k] == c.current_era), 2)}
    return out
