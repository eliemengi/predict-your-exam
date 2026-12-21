"""Exam-level evaluation metrics (formulas in docs/evaluation.md).

Conventions:
- Units whose held-out label is missing are excluded before any metric is computed.
- Ranking: by ``score`` descending, ties broken by unit code ascending (deterministic).
- Zero denominators (e.g. recall when nothing is present) give ``nan``; aggregation skips nan
  and reports how many folds contributed.
- Brier is computed only for baselines whose ``p`` is a probability estimate (``probabilistic``)
  or explicitly degenerate 0/1 forecasts (reported, but flagged).
"""
from __future__ import annotations

import math
from collections.abc import Mapping

NAN = float("nan")


def ranking(scores: Mapping[str, float]) -> list[str]:
    return sorted(scores, key=lambda u: (-scores[u], u))


def precision_recall_at_k(ranked: list[str], present: set[str], k: int) -> tuple[float, float, float]:
    if k <= 0:
        return NAN, NAN, NAN
    top = set(ranked[:k])
    hit = len(top & present)
    prec = hit / min(k, len(ranked)) if ranked else NAN
    rec = hit / len(present) if present else NAN
    if math.isnan(prec) or math.isnan(rec):
        f1 = NAN
    elif prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def coverage_at_k(ranked: list[str], actual_share: Mapping[str, float], k: int) -> float:
    """Point-weighted coverage@K: fraction of the exam's regular points in the top-K units."""
    vals = [actual_share[u] for u in ranked[:k]]
    return float(sum(vals)) if vals and not any(math.isnan(v) for v in vals) else NAN


def average_precision(ranked: list[str], present: set[str]) -> float:
    if not present:
        return NAN
    hits, total = 0, 0.0
    for i, u in enumerate(ranked, 1):
        if u in present:
            hits += 1
            total += hits / i
    return total / len(present)


def ndcg(ranked: list[str], gain: Mapping[str, float]) -> float:
    """NDCG over the full ranking with graded relevance = actual point share."""
    dcg = sum(gain[u] / math.log2(i + 1) for i, u in enumerate(ranked, 1))
    ideal = sorted(gain.values(), reverse=True)
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else NAN


def brier(p: Mapping[str, float], y: Mapping[str, float]) -> float:
    units = [u for u in y if not math.isnan(p[u])]
    return sum((p[u] - y[u]) ** 2 for u in units) / len(units) if units else NAN


def share_errors(pred: Mapping[str, float], actual: Mapping[str, float]) -> dict[str, float]:
    units = list(actual)
    if any(math.isnan(pred[u]) for u in units):
        return {"mae": NAN, "rmse": NAN, "tvd": NAN}
    d = [pred[u] - actual[u] for u in units]
    return {"mae": sum(abs(x) for x in d) / len(d), "rmse": math.sqrt(sum(x * x for x in d) / len(d)),
            "tvd": 0.5 * sum(abs(x) for x in d)}


def fold_metrics(p: Mapping[str, float], share: Mapping[str, float], score: Mapping[str, float],
                 y: Mapping[str, float], s: Mapping[str, float], k_values: list[int]) -> dict[str, float]:
    """All metrics for one held-out exam. ``y``/``s`` = actual occurrence / share (labelled units only)."""
    units = [u for u in y if not math.isnan(y[u])]
    y = {u: y[u] for u in units}
    s_known = all(not math.isnan(s[u]) for u in units)
    present = {u for u in units if y[u] == 1.0}
    ranked = ranking({u: score[u] for u in units})
    out: dict[str, float] = {"n_units": float(len(units)), "n_present": float(len(present))}
    r = len(present)
    for k in list(k_values) + ["R"]:
        kk = r if k == "R" else int(k)
        prec, rec, f1 = precision_recall_at_k(ranked, present, kk)
        out[f"precision@{k}"], out[f"recall@{k}"], out[f"f1@{k}"] = prec, rec, f1
        out[f"coverage@{k}"] = coverage_at_k(ranked, s, kk) if s_known else NAN
    out["average_precision"] = average_precision(ranked, present)
    out["ndcg_share"] = ndcg(ranked, {u: s[u] for u in units}) if s_known else NAN
    out["brier"] = brier({u: p[u] for u in units}, y)
    errs = share_errors({u: share[u] for u in units}, {u: s[u] for u in units}) if s_known else \
        {"mae": NAN, "rmse": NAN, "tvd": NAN}
    out |= {f"share_{k}": v for k, v in errs.items()}
    return out


def aggregate(values: list[float], weights: list[float] | None = None) -> dict[str, float]:
    """Mean/median/min/max/std over folds (nan skipped) plus an optionally weighted mean."""
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values)) if not math.isnan(v)]
    if not pairs:
        return {"n": 0, "mean": NAN, "weighted_mean": NAN, "median": NAN, "min": NAN, "max": NAN, "std": NAN}
    vs = sorted(v for v, _ in pairs)
    n = len(vs)
    mean = sum(vs) / n
    med = vs[n // 2] if n % 2 else (vs[n // 2 - 1] + vs[n // 2]) / 2
    std = math.sqrt(sum((v - mean) ** 2 for v in vs) / (n - 1)) if n >= 2 else NAN
    wsum = sum(w for _, w in pairs)
    return {"n": n, "mean": mean, "weighted_mean": sum(v * w for v, w in pairs) / wsum, "median": med,
            "min": vs[0], "max": vs[-1], "std": std}
