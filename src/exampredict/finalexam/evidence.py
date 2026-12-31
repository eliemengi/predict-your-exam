"""Statistical and learned combinations of the evidence sources of the final examination.

Sources: the finals of the present course, the legacy finals, and dated exercise sheets. Every predictor is a pure
function of ``(train, ctx)``; exercise evidence carries its own dates and only sheets dated before the examination are
used. All constants come from the protocol file."""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from exampredict.baselines.models import NAN, Context, Pred, b0_uniform, normalise
from exampredict.baselines.table import ExamLabels
from exampredict.config import PROJECT_ROOT
from exampredict.ml.models import FitRecord


@dataclass(frozen=True)
class SheetTask:
    dated: dt.date
    sheet: str
    title: str
    unit: str | None


def sheet_tasks(corpus: dict[str, Any], mapping: Path | str) -> list[SheetTask]:
    """Tasks of the dated exercise sheets with the planning unit of their heading (``None`` = unmapped)."""
    raw = yaml.safe_load((PROJECT_ROOT / mapping).read_text(encoding="utf-8"))
    pats = [(re.compile(p["pattern"], re.IGNORECASE), p["unit"]) for p in raw["patterns"]]
    out = []
    for d in corpus["documents"]:
        if d["status"] != "used" or not d.get("dated"):
            continue
        for t in d.get("tasks") or []:
            unit = next((u for p, u in pats if p.search(t["title"])), None)
            out.append(SheetTask(dt.date.fromisoformat(d["dated"]), d["name"], t["title"], unit))
    return out


def exercise_shares(tasks: list[SheetTask], before: dt.date | None) -> dict[str, float]:
    """Task share per unit over the sheets dated before the examination. Units without any sheet are absent from the
    result: missing evidence, not a share of zero."""
    if before is None:
        return {}
    n: dict[str, int] = {}
    for t in tasks:
        if t.unit is not None and t.dated < before:
            n[t.unit] = n.get(t.unit, 0) + 1
    tot = sum(n.values())
    return {u: c / tot for u, c in n.items()} if tot else {}


def _mean(exams: list[ExamLabels], units: tuple[str, ...], w: list[float] | None = None) -> dict[str, float]:
    w = w or [1.0] * len(exams)
    return {u: sum(wi * e.share[u] for wi, e in zip(w, exams)) / sum(w) for u in units}


def _tvd(a: dict[str, float], b: dict[str, float]) -> float:
    return 0.5 * sum(abs(a[u] - b[u]) for u in a)


def _shares(raw: dict[str, float], ctx: Context, detail: dict[str, Any]) -> dict[str, Pred]:
    s, _ = normalise(raw)
    return {u: Pred(NAN, s[u], s[u], detail) for u in ctx.units}


@dataclass
class _Base:
    id: str
    era_of: dict[str, str]
    current: tuple[str, ...]
    params: dict[str, Any]
    version: int = 1
    method_kind: str = "statistical"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)
    last_fit: Any = field(default=None, repr=False, compare=False)

    def split(self, train: list[ExamLabels]) -> tuple[list[ExamLabels], list[ExamLabels]]:
        cur = [e for e in train if self.era_of[e.exam_key] in self.current]
        return cur, [e for e in train if self.era_of[e.exam_key] not in self.current]


@dataclass
class EmpiricalPrior(_Base):
    """Shrinkage of the current mean towards the legacy mean; the weight is chosen by forward chaining inside the
    training exams."""

    def _combine(self, cur: list[ExamLabels], leg: dict[str, float], n0: float) -> dict[str, float]:
        n = len(cur)
        m = _mean(cur, tuple(leg)) if cur else leg
        return {u: (n * m[u] + n0 * leg[u]) / (n + n0) if n + n0 else leg[u] for u in leg}

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        cur, old = self.split(train)
        leg = _mean(old, ctx.units) if old else {u: 1 / len(ctx.units) for u in ctx.units}
        n0 = float(self.params["default"])
        if len(cur) >= int(self.params["min_current"]):
            def loss(g: float) -> float:
                return sum(sum((self._combine(cur[:i], leg, g)[u] - cur[i].share[u]) ** 2 for u in ctx.units)
                           for i in range(1, len(cur)))
            n0 = min((float(g) for g in self.params["grid"]), key=lambda g: (loss(g), g))
        return _shares(self._combine(cur, leg, n0), ctx, {"prior_exams": n0, "n_current": len(cur)})


@dataclass
class SimilarityWeighted(_Base):
    """Current exams with weight 1; a legacy exam counts the more, the closer it is to the current mean."""

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        cur, old = self.split(train)
        if not cur:
            return _shares(_mean(old, ctx.units), ctx, {}) if old else b0_uniform(train, ctx)
        m = _mean(cur, ctx.units)
        w = [math.exp(-float(self.params["rate"]) * _tvd(m, e.share)) for e in old]
        f = min(1.0, float(self.params["cap"]) / sum(w)) if w and sum(w) > 0 else 0.0
        return _shares(_mean(old + cur, ctx.units, [x * f for x in w] + [1.0] * len(cur)), ctx,
                       {"legacy_weight": f * sum(w)})


@dataclass
class ExerciseBlend(_Base):
    """Current mean plus the distribution of the exercise tasks (curriculum evidence)."""
    tasks: list[SheetTask] = field(default_factory=list, repr=False)

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        cur, _ = self.split(train)
        if not cur:
            return b0_uniform(train, ctx)
        m, n, n0 = _mean(cur, ctx.units), len(cur), float(self.params["weight_exams"])
        ex = {u: v for u, v in exercise_shares(self.tasks, ctx.exam_date).items() if u in ctx.units}
        mass, tot = sum(m[u] for u in ex), sum(ex.values())
        raw = {u: (n * m[u] + n0 * mass * ex[u] / tot) / (n + n0) if u in ex and tot else m[u] for u in ctx.units}
        return _shares(raw, ctx, {"units_with_sheets": sorted(ex)})


SHARE_FEATURES = ("mean", "recent", "last", "uniform")


def share_features(hist: list[ExamLabels], units: tuple[str, ...], half_life: float) -> np.ndarray:
    n = len(hist)
    w = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]
    cols = [_mean(hist, units), _mean(hist, units, w), hist[-1].share, {u: 1 / len(units) for u in units}]
    return np.array([[c[u] for c in cols] for u in units])


@dataclass
class ShareStack(_Base):
    """ML: non-negative weights of four simple estimates, learned from every earlier exam that has a history in its own
    era. The learned weights transfer between eras; the point shares themselves do not."""
    method_kind: str = "ml"

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        from scipy.optimize import nnls

        cur, old = self.split(train)
        hl, k = float(self.params["half_life_exams"]), len(SHARE_FEATURES)
        xs, ys, groups = [], [], 0
        for era in (old, cur):
            for i in range(int(self.params["min_history"]), len(era)):
                xs.append(share_features(era[:i], ctx.units, hl))
                ys.append(np.array([era[i].share[u] for u in ctx.units]))
                groups += 1
        lam = math.sqrt(float(self.params["ridge"]))
        big = 1e3                                               # makes the weights sum to one
        a = np.vstack([*xs, lam * np.eye(k), big * np.ones((1, k))])
        b = np.concatenate([*ys, lam * np.full(k, 1 / k), [big]])
        w, _ = nnls(a, b)
        weights = {f: round(float(v), 6) for f, v in zip(SHARE_FEATURES, w)}
        self.last_fit = FitRecord({"status": "fitted" if groups else "fallback", "training_exams": groups,
                                   "weights": weights})
        base = cur or old
        if not base:
            return b0_uniform(train, ctx)
        s = share_features(base, ctx.units, hl) @ w
        return _shares({u: float(v) for u, v in zip(ctx.units, s)}, ctx, weights)


def _rate(hist: list[ExamLabels], u: str, w: list[float] | None = None) -> float:
    w = w or [1.0] * len(hist)
    return (0.5 + sum(wi * e.present[u] for wi, e in zip(w, hist))) / (1.0 + sum(w))


def _probs(p: dict[str, float], ctx: Context, detail: dict[str, Any]) -> dict[str, Pred]:
    return {u: Pred(p[u], NAN, p[u], detail) for u in ctx.units}


@dataclass
class OccurrencePrior(_Base):
    """Topic occurrence with the legacy rate as a prior of fixed weight (partial pooling over the examiner change)."""
    probabilistic: bool = True
    targets: tuple[str, ...] = ("occurrence",)

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        cur, old = self.split(train)
        m = float(self.params["prior_exams"])
        p = {u: (sum(e.present[u] for e in cur) + m * _rate(old, u)) / (len(cur) + m) for u in ctx.units}
        return _probs(p, ctx, {"n_current": len(cur), "n_legacy": len(old)})


@dataclass
class OccurrenceLogit(_Base):
    """ML: logistic regression on era-local history features (rate, recent rate, last exam), trained on all eras."""
    method_kind: str = "ml"
    probabilistic: bool = True
    targets: tuple[str, ...] = ("occurrence",)

    def _x(self, hist: list[ExamLabels], units: tuple[str, ...]) -> np.ndarray:
        hl, n = float(self.params["half_life_exams"]), len(hist)
        w = [0.5 ** ((n - 1 - i) / hl) for i in range(n)]
        return np.array([[_rate(hist, u), _rate(hist, u, w), hist[-1].present[u]] for u in units])

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        from sklearn.linear_model import LogisticRegression

        cur, old = self.split(train)
        xs, ys = [], []
        for era in (old, cur):
            for i in range(int(self.params["min_history"]), len(era)):
                xs.append(self._x(era[:i], ctx.units))
                ys += [int(era[i].present[u]) for u in ctx.units]
        base = cur or old
        if not base:
            self.last_fit = FitRecord({"status": "fallback", "training_exams": 0})
            return b0_uniform(train, ctx)
        if len(set(ys)) < 2:
            self.last_fit = FitRecord({"status": "fallback", "training_exams": len(xs)})
            return _probs({u: _rate(base, u) for u in ctx.units}, ctx, {})
        model = LogisticRegression(C=float(self.params["C"]), max_iter=1000).fit(np.vstack(xs), ys)
        self.last_fit = FitRecord({"status": "fitted", "training_exams": len(xs),
                                   "coef": [round(float(c), 6) for c in (*model.intercept_, *model.coef_[0])]})
        p = model.predict_proba(self._x(base, ctx.units))[:, 1]
        return _probs({u: float(v) for u, v in zip(ctx.units, p)}, ctx, {})


def build(cfg: dict[str, Any], era_of: dict[str, str], current: list[str], tasks: list[SheetTask], legacy_only: bool = False
          ) -> list[Any]:
    """``legacy_only``: the methods that can be tested inside a single era."""
    cur = tuple(current)
    learned = [ShareStack("S-stack", era_of, cur, cfg["stack"]), OccurrenceLogit("O-logit", era_of, cur, cfg["occurrence_logit"])]
    if legacy_only:
        return learned
    return [EmpiricalPrior("E-eb", era_of, cur, cfg["eb_prior"]),
            SimilarityWeighted("E-similar", era_of, cur, cfg["similarity"]),
            ExerciseBlend("E-exercise", era_of, cur, cfg["exercise"], tasks=tasks),
            OccurrencePrior("O-prior", era_of, cur, cfg["occurrence_prior"]), *learned]
