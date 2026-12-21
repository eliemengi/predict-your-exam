"""Interpretable statistical baselines B0–B6 (method_kind = baseline).

Every baseline maps (training exams, test context) -> one ``Pred`` per unit with three
separate outputs, so occurrence probabilities and point shares are never confused:
- ``p``:     occurrence probability in [0, 1] (non-exclusive; does NOT sum to 1), or nan
             if the baseline does not model occurrence;
- ``share``: predicted point share (mutually exclusive; non-negative and summing to 1 over
             units), or nan if the baseline does not model point shares;
- ``score``: the value used for ranking (ties broken alphabetically by unit code).
``details`` records numerators, denominators and the source exams used.
Training exams are always strictly earlier than the test exam (enforced by the framework).
"""
from __future__ import annotations

import datetime as dt
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from scipy.stats import beta as beta_dist

from exampredict.baselines.table import ExamLabels

NAN = float("nan")


@dataclass(frozen=True)
class Pred:
    p: float
    share: float
    score: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Context:
    """What is known about the exam being predicted before it takes place.

    ``history_policy`` tells fold-local feature builders (Phase 5 ML) how the history of every
    row is defined in this fold: ``all_prior`` (all earlier training exams) or ``prior_semesters``
    (only training exams from earlier semesters; used by the semester-grouped scheme)."""
    exam_key: str
    term: str            # WS | SS
    units: tuple[str, ...]
    semester: str = ""
    attempt: str = "unknown"
    exam_date: dt.date | None = None
    history_policy: str = "all_prior"


def _ok(x: float) -> bool:
    return not (x is None or math.isnan(x))


def _obs(train: list[ExamLabels], unit: str) -> list[ExamLabels]:
    return [e for e in train if _ok(e.present[unit])]


def _weights(n: int, half_life: float | None) -> list[float]:
    """Exponential recency weights, oldest first; age 0 = most recent; None = no decay."""
    if half_life is None:
        return [1.0] * n
    return [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]


def normalise(values: dict[str, float]) -> tuple[dict[str, float], bool]:
    """Clip to >= 0 and normalise to sum 1; uniform fallback if everything is 0. Returns (shares, fallback)."""
    v = {u: max(0.0, x) if _ok(x) else 0.0 for u, x in values.items()}
    tot = sum(v.values())
    if tot <= 0:
        return {u: 1.0 / len(v) for u in v}, True
    return {u: x / tot for u, x in v.items()}, False


@dataclass
class Baseline:
    id: str
    version: int
    name: str
    targets: tuple[str, ...]          # subset of ("occurrence", "share")
    probabilistic: bool               # True if p is a genuine probability estimate
    description: str
    params: dict[str, Any]
    fn: Callable[..., dict[str, Pred]]

    @property
    def method_kind(self) -> str:
        return "baseline"

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        out = self.fn(train, ctx, **self.params)
        assert set(out) == set(ctx.units)
        if "share" in self.targets:
            s = sum(x.share for x in out.values())
            assert abs(s - 1) < 1e-9 and all(x.share >= 0 for x in out.values()), "share not normalised"
        return out

    def with_params(self, **kw: Any) -> Baseline:
        return Baseline(self.id, self.version, self.name, self.targets, self.probabilistic, self.description,
                        {**self.params, **kw}, self.fn)

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "version": self.version, "name": self.name, "method_kind": self.method_kind,
                "targets": list(self.targets), "probabilistic": self.probabilistic,
                "description": self.description, "params": self.params}


# --------------------------------------------------------------------------- B0
def b0_uniform(train, ctx, cold_start_probability=0.5):
    """Constant occurrence probability = pooled base rate over all units and training exams;
    uniform point share 1/U. Carries no unit-specific information (ranking = all ties)."""
    vals = [e.present[u] for e in train for u in ctx.units if _ok(e.present[u])]
    p = sum(vals) / len(vals) if vals else cold_start_probability
    n = len(ctx.units)
    return {u: Pred(p, 1.0 / n, 0.0, {"num": sum(vals), "den": len(vals), "cold_start": not vals})
            for u in ctx.units}


# --------------------------------------------------------------------------- B1
def b1_persistence(train, ctx, cold_start_probability=0.5):
    """Most recent labelled training exam repeats. Cold start (no exam): falls back to B0."""
    last = train[-1] if train else None
    if last is None:
        return {u: Pred(cold_start_probability, 1.0 / len(ctx.units), 0.0, {"cold_start": True})
                for u in ctx.units}
    shares, fb = normalise({u: last.share[u] for u in ctx.units})
    return {u: Pred(last.present[u], shares[u], shares[u] + 1e-6 * last.present[u],
                    {"source": last.exam_key, "share_fallback_uniform": fb}) for u in ctx.units}


# --------------------------------------------------------------------------- B2
def b2_frequency(train, ctx, cold_start_probability=0.5):
    """Maximum-likelihood occurrence rate k/n (n = labelled training exams). Never-seen units get 0,
    which is an *estimate*, not a claim of impossibility. Cold start: constant fallback."""
    out = {}
    for u in ctx.units:
        obs = _obs(train, u)
        k, n = sum(e.present[u] for e in obs), len(obs)
        p = k / n if n else cold_start_probability
        out[u] = Pred(p, NAN, p, {"num": k, "den": n, "cold_start": n == 0})
    return out


# --------------------------------------------------------------------------- B3
def b3_beta_binomial(train, ctx, prior_alpha=1.0, prior_beta=1.0, interval=0.9):
    """Beta-Binomial posterior predictive P(present) = (k + a) / (n + a + b), with an equal-tailed
    posterior interval for the underlying rate. Assumes exchangeable, independent exams — violated
    by main/resit pairs and curriculum changes, so intervals are too narrow, not conservative."""
    out = {}
    lo_q, hi_q = (1 - interval) / 2, 1 - (1 - interval) / 2
    for u in ctx.units:
        obs = _obs(train, u)
        k, n = sum(e.present[u] for e in obs), len(obs)
        a, b = prior_alpha + k, prior_beta + n - k
        p = a / (a + b)
        out[u] = Pred(p, NAN, p, {"num": k, "den": n, "alpha_post": a, "beta_post": b,
                                  "interval": [float(beta_dist.ppf(lo_q, a, b)), float(beta_dist.ppf(hi_q, a, b))],
                                  "interval_level": interval})
    return out


# --------------------------------------------------------------------------- B4
def b4_recency(train, ctx, half_life_exams=2.0, prior_alpha=1.0, prior_beta=1.0):
    """Recency-weighted, Beta-smoothed rate (sum w*x + a) / (sum w + a + b); w = 0.5^(age/half_life).
    The half-life is fixed a priori; other values only in the sensitivity analysis."""
    out = {}
    for u in ctx.units:
        obs = _obs(train, u)
        w = _weights(len(obs), half_life_exams)
        num = sum(wi * e.present[u] for wi, e in zip(w, obs))
        den = sum(w)
        p = (num + prior_alpha) / (den + prior_alpha + prior_beta)
        out[u] = Pred(p, NAN, p, {"weighted_num": round(num, 6), "weighted_den": round(den, 6), "n": len(obs)})
    return out


# --------------------------------------------------------------------------- B5
def _share_obs(train, u):
    return [e for e in train if _ok(e.share[u])]


def b5_share(train, ctx, variant="mean", half_life_exams=2.0, prior_alpha=1.0, prior_beta=1.0):
    """Historical point-share baselines (all normalised over units, bonus already excluded in labels):
    - mean:   unconditional mean share  E[S]          (zeros for exams without the unit included)
    - median: median share
    - rw:     recency-weighted unconditional mean
    - cond:   P(present) * E[S | present], with P from B3 and E[S|present] the mean over exams in which
              the unit occurred (0 if it never occurred)."""
    raw: dict[str, float] = {}
    det: dict[str, dict] = {}
    for u in ctx.units:
        obs = _share_obs(train, u)
        vals = [e.share[u] for e in obs]
        if not vals:
            raw[u], det[u] = 0.0, {"n": 0}
            continue
        if variant == "mean":
            raw[u] = statistics.fmean(vals)
        elif variant == "median":
            raw[u] = statistics.median(vals)
        elif variant == "rw":
            w = _weights(len(vals), half_life_exams)
            raw[u] = sum(wi * v for wi, v in zip(w, vals)) / sum(w)
        elif variant == "cond":
            cond = [e.share[u] for e in obs if e.present[u] == 1.0]
            k, n = len(cond), len(obs)
            p = (k + prior_alpha) / (n + prior_alpha + prior_beta)
            raw[u] = p * (statistics.fmean(cond) if cond else 0.0)
            det[u] = {"p_present": p, "cond_mean": statistics.fmean(cond) if cond else None, "k": k}
        else:
            raise ValueError(f"unknown B5 variant {variant!r}")
        det.setdefault(u, {})["n"] = len(vals)
        det[u]["raw"] = raw[u]
    shares, fallback = normalise(raw)
    return {u: Pred(NAN, shares[u], shares[u], det[u] | {"uniform_fallback": fallback}) for u in ctx.units}


# --------------------------------------------------------------------------- B6
def b6_semester(train, ctx, semester_shrinkage=2.0, prior_alpha=1.0, prior_beta=1.0):
    """Semester-aware rate: same-term rate shrunk towards the overall Beta-smoothed rate,
    p = (k_term + m * p_all) / (n_term + m). With n_term = 0 it equals p_all (fallback).
    Exploratory only: very few same-term exams (2 WS midterms in the corpus)."""
    out = {}
    for u in ctx.units:
        obs = _obs(train, u)
        k, n = sum(e.present[u] for e in obs), len(obs)
        p_all = (k + prior_alpha) / (n + prior_alpha + prior_beta)
        same = [e for e in obs if e.term == ctx.term]
        kt, nt = sum(e.present[u] for e in same), len(same)
        p = (kt + semester_shrinkage * p_all) / (nt + semester_shrinkage)
        out[u] = Pred(p, NAN, p, {"num_term": kt, "den_term": nt, "num": k, "den": n, "p_all": p_all,
                                  "fallback_overall": nt == 0})
    return out


def registry(defaults: dict[str, Any]) -> dict[str, Baseline]:
    a, b, hl = defaults["prior_alpha"], defaults["prior_beta"], defaults["half_life_exams"]
    cs = defaults["cold_start_probability"]
    items = [
        Baseline("B0", 1, "uniform / constant", ("occurrence", "share"), True,
                 "constant pooled base rate for occurrence; uniform 1/U point share; no ranking information",
                 {"cold_start_probability": cs}, b0_uniform),
        Baseline("B1", 1, "persistence (last exam)", ("occurrence", "share"), False,
                 "repeats the most recent labelled exam; p is 0/1 (degenerate, not a calibrated probability)",
                 {"cold_start_probability": cs}, b1_persistence),
        Baseline("B2", 1, "historical frequency k/n", ("occurrence",), True,
                 "maximum-likelihood occurrence rate", {"cold_start_probability": cs}, b2_frequency),
        Baseline("B3", 1, "Beta-Binomial posterior predictive", ("occurrence",), True,
                 "(k+a)/(n+a+b) with posterior interval", {"prior_alpha": a, "prior_beta": b,
                                                           "interval": defaults["interval"]}, b3_beta_binomial),
        Baseline("B4", 1, "recency-weighted frequency", ("occurrence",), True,
                 "exponentially weighted, Beta-smoothed rate", {"half_life_exams": hl, "prior_alpha": a,
                                                                "prior_beta": b}, b4_recency),
        Baseline("B5-mean", 1, "mean point share", ("share",), False, "unconditional mean share, normalised",
                 {"variant": "mean"}, b5_share),
        Baseline("B5-median", 1, "median point share", ("share",), False, "median share, normalised",
                 {"variant": "median"}, b5_share),
        Baseline("B5-rw", 1, "recency-weighted point share", ("share",), False,
                 "recency-weighted unconditional mean share, normalised",
                 {"variant": "rw", "half_life_exams": hl}, b5_share),
        Baseline("B5-cond", 1, "P(present) x conditional share", ("share",), False,
                 "B3 occurrence probability times mean share given occurrence, normalised",
                 {"variant": "cond", "prior_alpha": a, "prior_beta": b}, b5_share),
        Baseline("B6", 1, "semester-aware frequency", ("occurrence",), True,
                 "same-term rate shrunk to the overall rate (exploratory)",
                 {"semester_shrinkage": defaults["semester_shrinkage"], "prior_alpha": a, "prior_beta": b},
                 b6_semester),
    ]
    return {x.id: x for x in items}
