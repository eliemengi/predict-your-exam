"""Historical features computed strictly from exams before a row's cutoff.

Pure functions on plain observations, so leakage properties are easy to test. Missing labels
(incomplete annotation) are skipped, never treated as "topic absent".
Unconditional point-share statistics include zeros for exams without the topic;
``share_mean_cond`` averages only over exams in which the topic occurred.
"""
from __future__ import annotations

import datetime as dt
import math
import statistics
from dataclasses import dataclass
from typing import Any

from exampredict.evaluation.temporal import TemporalLeakageError

NAN = float("nan")


@dataclass(frozen=True)
class Obs:
    exam_key: str
    exam_date: dt.date
    term: str          # WS | SS
    present: float     # 1 / 0 / nan
    share: float       # nan if unknown
    vehicle: float     # 1 / 0 / nan


def _ok(x: float) -> bool:
    return not (x is None or math.isnan(x))


def _streak(values: list[float], target: float) -> int:
    n = 0
    for v in reversed(values):
        if v != target:
            break
        n += 1
    return n


def _rw(values: list[float], half_life: float) -> float:
    if not values:
        return NAN
    ages = range(len(values) - 1, -1, -1)
    w = [0.5 ** (a / half_life) for a in ages]
    return sum(wi * v for wi, v in zip(w, values)) / sum(w)


def historical_features(cutoff: dt.date, target_term: str, history: list[Obs],
                        params: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Feature dict (prefixed ``hist_``) and the exam keys actually used (provenance)."""
    late = [o.exam_key for o in history if o.exam_date >= cutoff]
    if late:
        raise TemporalLeakageError(f"history contains exams on/after cutoff {cutoff}: {late}")
    obs = sorted((o for o in history if _ok(o.present)), key=lambda o: o.exam_date)
    a, b = float(params["smoothing_alpha"]), float(params["smoothing_beta"])
    k, hl = int(params["recent_k"]), float(params["half_life_exams"])
    pres = [o.present for o in obs]
    n, cnt = len(obs), sum(pres)
    f: dict[str, float] = {"n_prev": float(n), "prev_count": float(cnt)}
    f["occ_rate"] = cnt / n if n else NAN
    f["occ_rate_smoothed"] = (cnt + a) / (n + a + b)
    f["recent_rate"] = sum(pres[-k:]) / len(pres[-k:]) if n else NAN
    f["recent_minus_long"] = f["recent_rate"] - f["occ_rate"] if n else NAN
    same = [o.present for o in obs if o.term == target_term]
    f["same_term_n"] = float(len(same))
    f["same_term_rate"] = sum(same) / len(same) if same else NAN
    f["presence_streak"] = float(_streak(pres, 1.0)) if n else NAN
    f["absence_streak"] = float(_streak(pres, 0.0)) if n else NAN
    last = max((i for i, p in enumerate(pres) if p == 1.0), default=None)
    f["exams_since_last"] = float(n - 1 - last) if last is not None else NAN
    f["days_since_last"] = float((cutoff - obs[last].exam_date).days) if last is not None else NAN
    f["rw_rate"] = _rw(pres, hl)
    shares = [o.share for o in obs if _ok(o.share)]
    cond = [o.share for o in obs if _ok(o.share) and o.present == 1.0]
    f["share_mean"] = statistics.fmean(shares) if shares else NAN
    f["share_median"] = statistics.median(shares) if shares else NAN
    f["share_min"] = min(shares) if shares else NAN
    f["share_max"] = max(shares) if shares else NAN
    f["share_std"] = statistics.stdev(shares) if len(shares) >= 2 else NAN
    f["share_last"] = shares[-1] if shares else NAN
    f["share_rw"] = _rw(shares, hl)
    f["share_mean_cond"] = statistics.fmean(cond) if cond else NAN
    veh = [o.vehicle for o in obs if _ok(o.vehicle)]
    f["vehicle_rate"] = sum(veh) / len(veh) if veh else NAN
    return {f"hist_{key}": float(v) for key, v in f.items()}, [o.exam_key for o in obs]
