"""Descriptive statistics over segmented historical papers (PYE; generic, no course data).

Input is a subtask segmentation (one row per graded subtask: paper, task, sub, points, primary topic,
secondary tags, method, scope status) plus a paper registry (chronological order, printed task points and
totals). Everything here is descriptive or a transparent baseline:

* Point shares are normalised per paper before pooling (papers with different totals weigh the same).
* The primary topic carries the whole point mass of a subtask (no double counting); secondary tags are
  reported separately and never add point mass.
* A scope filter keeps subtasks by status (e.g. ``in``) at subtask level; the retained point mass is
  reported, and a paper without retained points is *missing* for that view, never a zero observation.
* Occurrence frequency (a topic has point mass in a paper), smoothed occurrence (Jeffreys prior) and the mean
  normalised point share are distinct quantities; none of them is an exam probability.
* Rolling-origin backtests use only strictly earlier papers per fold. Predictors are fixed functions declared
  before the run; results are descriptive (no significance claims from few folds).
* Dependence: tasks reused (identical or near-identical) from an earlier paper are not new evidence; the
  novelty fraction of a paper is the share of its points in tasks without an earlier duplicate.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable

SCOPE_VALUES = ("in", "out", "unc")
DUP_KINDS = ("identical", "near", "related")
Row = dict[str, Any]
Profile = dict[str, float]


class HistoryError(ValueError):
    pass


# --------------------------------------------------------------------------- parsing and validation
def parse_segmentation(text: str) -> list[Row]:
    """TSV rows ``paper task sub points primary secondary method scope [note]``; ``#`` starts a comment."""
    rows = []
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            raise HistoryError(f"line {ln}: expected at least 8 tab-separated fields")
        try:
            pts = int(f[3])
        except ValueError as e:
            raise HistoryError(f"line {ln}: points must be an integer") from e
        rows.append({"paper": f[0], "task": f[1], "sub": f[2], "points": pts, "primary": f[4],
                     "secondary": [s for s in f[5].split(",") if s], "method": f[6], "scope": f[7],
                     "note": f[8] if len(f) > 8 else ""})
    return rows


def validate(rows: list[Row], papers: dict[str, dict[str, Any]]) -> list[str]:
    """Subtask points must reproduce the printed task points and totals; scope values must be known."""
    errs = []
    per_task: dict[tuple[str, str], int] = {}
    seen = set()
    for r in rows:
        if r["paper"] not in papers:
            errs.append(f"{r['paper']}: unknown paper")
            continue
        if r["scope"] not in SCOPE_VALUES:
            errs.append(f"{r['paper']} {r['task']}{r['sub']}: unknown scope {r['scope']}")
        if r["points"] <= 0:
            errs.append(f"{r['paper']} {r['task']}{r['sub']}: points must be positive")
        key = (r["paper"], r["task"], r["sub"])
        if key in seen:
            errs.append(f"{r['paper']} {r['task']}{r['sub']}: duplicate subtask")
        seen.add(key)
        per_task[(r["paper"], r["task"])] = per_task.get((r["paper"], r["task"]), 0) + r["points"]
    for p, meta in papers.items():
        printed = {str(k): int(v) for k, v in (meta.get("task_points") or {}).items()}
        got = {t: v for (pp, t), v in per_task.items() if pp == p}
        if not got:
            errs.append(f"{p}: no segmented subtasks")
            continue
        for t in sorted(set(printed) | set(got)):
            if printed.get(t) != got.get(t):
                errs.append(f"{p} task {t}: segmented {got.get(t)} != printed {printed.get(t)}")
        if meta.get("total_points") is not None and sum(got.values()) != int(meta["total_points"]):
            errs.append(f"{p}: segmented total {sum(got.values())} != printed {meta['total_points']}")
    return errs


# --------------------------------------------------------------------------- per-paper vectors
def paper_vectors(rows: list[Row], papers: Iterable[str], *, keep: Iterable[str] = SCOPE_VALUES,
                  topic_of: Callable[[Row], dict[str, float]] | None = None) -> dict[str, dict[str, Any]]:
    """Normalised primary point shares per paper over the kept subtasks.

    ``topic_of`` maps a row to {topic: weight} with weights summing to 1 (default: its primary topic)."""
    keep = set(keep)
    out: dict[str, dict[str, Any]] = {}
    for p in papers:
        pr = [r for r in rows if r["paper"] == p]
        total = sum(r["points"] for r in pr)
        kept = [r for r in pr if r["scope"] in keep]
        mass: dict[str, float] = {}
        for r in kept:
            alloc = topic_of(r) if topic_of else {r["primary"]: 1.0}
            if abs(sum(alloc.values()) - 1.0) > 1e-9:
                raise HistoryError(f"topic allocation of {p} {r['task']}{r['sub']} does not sum to 1")
            for t, w in alloc.items():
                mass[t] = mass.get(t, 0.0) + w * r["points"]
        kp = sum(r["points"] for r in kept)
        out[p] = {"points_total": total, "points_kept": kp, "kept_fraction": kp / total if total else 0.0,
                  "missing": kp == 0,
                  "shares": {t: v / kp for t, v in sorted(mass.items())} if kp else {}}
    return out


def secondary_presence(rows: list[Row], papers: Iterable[str], keep: Iterable[str] = SCOPE_VALUES) -> dict[str, int]:
    """Number of papers in which a topic occurs as primary or secondary tag (tags never carry points)."""
    keep = set(keep)
    out: dict[str, int] = {}
    for p in papers:
        ts = set()
        for r in rows:
            if r["paper"] == p and r["scope"] in keep:
                ts.add(r["primary"])
                ts.update(r["secondary"])
        for t in ts:
            out[t] = out.get(t, 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- summaries
def recency_weights(order: list[str], half_life: float | None) -> dict[str, float]:
    """Exponential weights by position (last paper = 1); ``None`` gives equal weights."""
    n = len(order)
    if half_life is None:
        return {p: 1.0 for p in order}
    return {p: 0.5 ** ((n - 1 - i) / half_life) for i, p in enumerate(order)}


def weighted_mean_profile(vectors: dict[str, dict[str, Any]], order: list[str],
                          weights: dict[str, float] | None = None) -> Profile:
    used = [p for p in order if not vectors[p]["missing"]]
    if not used:
        return {}
    w = weights or {p: 1.0 for p in used}
    s = sum(w[p] for p in used)
    out: Profile = {}
    for p in used:
        for t, v in vectors[p]["shares"].items():
            out[t] = out.get(t, 0.0) + w[p] * v / s
    return dict(sorted(out.items()))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def occurrence_table(vectors: dict[str, dict[str, Any]], order: list[str], *,
                     half_life: float | None = None) -> list[dict[str, Any]]:
    """Per topic over the non-missing papers: occurrence count/frequency, Jeffreys-smoothed occurrence,
    Wilson interval, mean / sd / min / max of the normalised share (zero where absent among observed
    papers), and the recency-weighted mean share."""
    used = [p for p in order if not vectors[p]["missing"]]
    n = len(used)
    topics = sorted({t for p in used for t in vectors[p]["shares"]})
    rw = recency_weights(used, half_life) if half_life else None
    rec = weighted_mean_profile(vectors, used, rw) if rw else None
    rows = []
    for t in topics:
        xs = [vectors[p]["shares"].get(t, 0.0) for p in used]
        k = sum(1 for x in xs if x > 0)
        mean = sum(xs) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
        lo, hi = wilson(k, n)
        rows.append({"topic": t, "n_papers": n, "present": k, "freq": k / n, "freq_jeffreys": (k + 0.5) / (n + 1),
                     "wilson95": [lo, hi], "mean_share": mean, "sd_share": sd, "min_share": min(xs),
                     "max_share": max(xs), "mean_share_when_present": (sum(xs) / k if k else 0.0),
                     **({"recency_mean_share": rec.get(t, 0.0)} if rec is not None else {})})
    return sorted(rows, key=lambda r: (-r["mean_share"], r["topic"]))


def tvd(a: Profile, b: Profile) -> float:
    keys = set(a) | set(b)
    sa, sb = sum(a.values()) or 1.0, sum(b.values()) or 1.0
    return 0.5 * sum(abs(a.get(k, 0.0) / sa - b.get(k, 0.0) / sb) for k in keys)


def mixture(a: Profile, b: Profile, lam: float) -> Profile:
    """lam * a + (1 - lam) * b over the union of topics (both inputs renormalised)."""
    if not 0.0 <= lam <= 1.0:
        raise HistoryError("mixture weight must lie in [0, 1]")
    sa, sb = sum(a.values()) or 1.0, sum(b.values()) or 1.0
    keys = sorted(set(a) | set(b))
    return {k: lam * a.get(k, 0.0) / sa + (1 - lam) * b.get(k, 0.0) / sb for k in keys}


def restrict(profile: Profile, topics: Iterable[str]) -> tuple[Profile, float]:
    """Keep only the given topics and renormalise; returns (profile, dropped mass before renormalising)."""
    topics = set(topics)
    s = sum(profile.values()) or 1.0
    kept = {t: v / s for t, v in profile.items() if t in topics}
    k = sum(kept.values())
    return ({t: v / k for t, v in sorted(kept.items())} if k else {}), 1.0 - k


# --------------------------------------------------------------------------- baselines and backtest
Predictor = Callable[[dict[str, dict[str, Any]], list[str], list[str]], Profile]


def make_predictors(vocabulary: list[str]) -> dict[str, Predictor]:
    """Fixed baseline predictors (declared before any run). Each maps (vectors, train order, vocabulary) to a
    profile using only the training papers."""
    def uniform_vocab(v, tr, voc):
        return {t: 1.0 / len(voc) for t in voc}

    def uniform_seen(v, tr, voc):
        seen = sorted({t for p in tr for t in v[p]["shares"]})
        return {t: 1.0 / len(seen) for t in seen} if seen else uniform_vocab(v, tr, voc)

    def prior_mean(v, tr, voc):
        return weighted_mean_profile(v, tr)

    def last(v, tr, voc):
        return dict(v[tr[-1]]["shares"])

    def last5_mean(v, tr, voc):
        return weighted_mean_profile(v, tr[-5:])

    def recency_hl4(v, tr, voc):
        return weighted_mean_profile(v, tr, recency_weights(tr, 4.0))

    return {"uniform_vocab": uniform_vocab, "uniform_seen": uniform_seen, "prior_mean": prior_mean,
            "last": last, "last5_mean": last5_mean, "recency_hl4": recency_hl4}


def rolling_backtest(vectors: dict[str, dict[str, Any]], order: list[str], vocabulary: list[str], *,
                     min_train: int = 5, predictors: dict[str, Predictor] | None = None) -> dict[str, Any]:
    """Rolling-origin evaluation: fold t predicts paper t from papers strictly before t.

    Metrics per fold: TVD of the share profile; Brier score of topic occurrence over the fixed vocabulary.
    Occurrence is predicted by a Jeffreys-smoothed (weighted) training frequency over the same training
    papers and weights the share predictor uses (all, last five, recency weights); ``last`` predicts
    ``share > 0`` of the last paper and the uniform predictors predict 0.5."""
    preds = predictors or make_predictors(vocabulary)
    used = [p for p in order if not vectors[p]["missing"]]
    folds = []

    def wfreq(tr: list[str], w: dict[str, float]) -> dict[str, float]:
        s = sum(w[p] for p in tr)
        return {t: (sum(w[p] for p in tr if vectors[p]["shares"].get(t, 0) > 0) + 0.5) / (s + 1) for t in vocabulary}

    for i in range(min_train, len(used)):
        tr, te = used[:i], used[i]
        actual = vectors[te]["shares"]
        row: dict[str, Any] = {"target": te, "n_train": len(tr), "tvd": {}, "brier": {}}
        occ_by = {"prior_mean": wfreq(tr, {p: 1.0 for p in tr}),
                  "last5_mean": wfreq(tr[-5:], {p: 1.0 for p in tr[-5:]}),
                  "recency_hl4": wfreq(tr, recency_weights(tr, 4.0))}
        for name, f in preds.items():
            prof = f(vectors, tr, vocabulary)
            row["tvd"][name] = tvd(prof, actual)
            if name == "last":
                occ = {t: 1.0 if prof.get(t, 0) > 0 else 0.0 for t in vocabulary}
            elif name in occ_by:
                occ = occ_by[name]
            else:
                occ = {t: 0.5 for t in vocabulary}
            row["brier"][name] = sum((occ[t] - (1.0 if actual.get(t, 0) > 0 else 0.0)) ** 2
                                     for t in vocabulary) / len(vocabulary)
        folds.append(row)
    summary = {}
    for name in preds:
        xs = [f["tvd"][name] for f in folds]
        bs = [f["brier"][name] for f in folds]
        summary[name] = {"folds": len(xs), "mean_tvd": sum(xs) / len(xs) if xs else None,
                         "sd_tvd": (math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1))
                                    if len(xs) > 1 else None),
                         "mean_brier": sum(bs) / len(bs) if bs else None}
    if folds:
        best_counts = {name: 0 for name in preds}
        for f in folds:
            m = min(f["tvd"].values())
            for name, v in f["tvd"].items():
                if v == m:
                    best_counts[name] += 1
        for name in preds:
            summary[name]["folds_best_tvd"] = best_counts[name]
    return {"min_train": min_train, "n_folds": len(folds), "folds": folds, "summary": summary,
            "note": "descriptive rolling-origin comparison of fixed baselines; no significance claims"}


# --------------------------------------------------------------------------- dependence
def novelty(order: list[str], task_points: dict[str, dict[str, int]], duplicates: list[dict[str, Any]],
            kinds: Iterable[str] = ("identical", "near")) -> dict[str, Any]:
    """Share of each paper's points in tasks without an identical/near duplicate in an *earlier* paper.

    ``duplicates``: {"a": [paper, task], "b": [paper, task], "kind": identical|near|related}. The sum of the
    novelty fractions is a transparent effective-count proxy (not an estimate of statistical independence)."""
    kinds = set(kinds)
    pos = {p: i for i, p in enumerate(order)}
    reused: dict[str, set[str]] = {p: set() for p in order}
    for d in duplicates:
        if d["kind"] not in DUP_KINDS:
            raise HistoryError(f"unknown duplicate kind {d['kind']}")
        if d["kind"] not in kinds:
            continue
        (pa, ta), (pb, tb) = d["a"], d["b"]
        if pa not in pos or pb not in pos:
            raise HistoryError("duplicate refers to an unknown paper")
        if pos[pa] == pos[pb]:
            continue
        later, task = ((pb, tb) if pos[pb] > pos[pa] else (pa, ta))
        reused[later].add(str(task))
    per = {}
    for p in order:
        tp = {str(k): v for k, v in task_points[p].items()}
        tot = sum(tp.values())
        new = sum(v for t, v in tp.items() if t not in reused[p])
        per[p] = {"reused_tasks": sorted(reused[p]), "novelty": new / tot if tot else 0.0}
    return {"per_paper": per, "n_papers": len(order), "n_eff_novelty": sum(v["novelty"] for v in per.values()),
            "kinds_counted": sorted(kinds)}
