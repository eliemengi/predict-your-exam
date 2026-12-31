"""Predictors that the shared model set does not contain. Pure functions of ``(train, ctx)``."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from exampredict.baselines.models import NAN, Context, Pred, b0_uniform, normalise
from exampredict.baselines.table import ExamLabels
from exampredict.finalexam.evidence import SheetTask, exercise_shares


def _tvd(a: dict[str, float], b: dict[str, float]) -> float:
    return 0.5 * sum(abs(a[u] - b[u]) for u in a)


@dataclass
class LagKernel:
    """Statistical model of cyclic reuse: an earlier paper counts the more, the more similar papers at the same distance
    were so far. The similarity per distance is estimated from the training papers only and shrunk to the average."""
    params: dict[str, Any]
    id: str = "R-lag"
    version: int = 1
    method_kind: str = "statistical"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)

    def weights(self, train: list[ExamLabels]) -> list[float]:
        n, rate, prior = len(train), float(self.params["rate"]), float(self.params["prior_pairs"])
        sims = [[math.exp(-rate * _tvd(train[i].share, train[i - k].share)) for i in range(k, n)] for k in range(1, n + 1)]
        flat = [s for v in sims for s in v]
        mean = sum(flat) / len(flat) if flat else 1.0
        return [(sum(v) + prior * mean) / (len(v) + prior) for v in sims]      # index 0 = distance 1

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        if not train:
            return b0_uniform(train, ctx)
        w, n = self.weights(train), len(train)
        raw = {u: sum(w[n - 1 - i] * e.share[u] for i, e in enumerate(train)) for u in ctx.units}
        s, _ = normalise(raw)
        return {u: Pred(NAN, s[u], s[u], {}) for u in ctx.units}


@dataclass
class TeachingOnly:
    """Point shares equal to the distribution of dated teaching material; no past paper is used (ablation)."""
    id: str
    tasks: list[SheetTask] = field(repr=False)
    params: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    method_kind: str = "baseline"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        ex = exercise_shares(self.tasks, ctx.exam_date)
        if not ex:
            return b0_uniform(train, ctx)
        return {u: Pred(NAN, ex.get(u, 0.0), ex.get(u, 0.0), {}) for u in ctx.units}


@dataclass
class WithOther:
    """Mean point shares over the training papers and dated papers of another lecturer (ablation). Only papers dated before
    the held-out paper count."""
    other: list[ExamLabels] = field(repr=False)
    weight: float = 1.0
    id: str = "other_lecturer"
    version: int = 1
    method_kind: str = "baseline"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)

    @property
    def params(self) -> dict[str, Any]:
        return {"weight": self.weight}

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        rows = [(1.0, e) for e in train] + [(self.weight, e) for e in self.other if ctx.exam_date and e.exam_date < ctx.exam_date]
        tot = sum(w for w, _ in rows)
        if not tot:
            return b0_uniform(train, ctx)
        return {u: Pred(NAN, s, s, {}) for u in ctx.units for s in (sum(w * e.share[u] for w, e in rows) / tot,)}


@dataclass
class Filtered:
    """Any predictor on a subset of the training papers or on other labels of the same papers (ablation)."""
    base: Any
    id: str
    keep: Any                                    # exam key -> ExamLabels or None
    version: int = 1

    @property
    def method_kind(self) -> str:
        return self.base.method_kind

    @property
    def probabilistic(self) -> bool:
        return self.base.probabilistic

    @property
    def targets(self) -> tuple[str, ...]:
        return self.base.targets

    @property
    def params(self) -> dict[str, Any]:
        return self.base.params

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        sub = [x for e in train if (x := self.keep(e)) is not None]
        return self.base.predict(sub, ctx) if sub else b0_uniform(sub, ctx)


@dataclass
class ReuseSource:
    """Statistical model of repeated tasks. Recent training papers show how far back their sources lie; the coming paper
    is assumed to draw from the same distance. Each earlier task counts with the estimated density at its distance, a task
    that was already repeated counts less, and the rest of the mass follows the mean of all training papers.

    ``pairs`` holds repeated tasks of the whole corpus as (later paper, task, earlier paper, task, kind). Only pairs whose two
    papers are both in the training set are used, so a repetition inside the held-out paper stays unknown."""
    params: dict[str, Any]
    pairs: list[tuple[str, str, str, str, str]] = field(repr=False)
    tasks: dict[str, dict[str, dict[str, float]]] = field(repr=False)     # paper -> task -> label -> points
    id: str = "R-source"
    version: int = 1
    method_kind: str = "statistical"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)

    def sources(self, order: list[str]) -> tuple[dict[tuple[str, str], list[tuple[int, str]]], dict[str, int]]:
        """(later paper, task) -> its best earlier sources: identical ones if there are any, otherwise near ones."""
        pos = {k: i for i, k in enumerate(order)}
        found: dict[tuple[str, str], dict[str, list[tuple[int, str]]]] = {}
        for later, t, earlier, et, kind in self.pairs:
            if later in pos and earlier in pos:
                found.setdefault((later, t), {}).setdefault(kind, []).append((pos[earlier], et))
        return {k: v.get("identical") or v.get("near") or [] for k, v in found.items()}, pos

    def density(self, order: list[str]) -> tuple[list[float], float]:
        """Weight per earlier paper and the expected repeated share of the next paper."""
        n, bw = len(order), float(self.params["bandwidth"])
        src, pos = self.sources(order)
        recent, lags, rep, tot = order[-int(self.params["window"]):], [], 0.0, 0.0
        for k in recent:
            w = 0.5 ** ((n - 1 - pos[k]) / float(self.params["half_life_exams"]))
            size = sum(sum(v.values()) for v in self.tasks[k].values())
            for t, labels in self.tasks[k].items():
                pts = sum(labels.values()) / size
                tot += w * pts
                if best := src.get((k, t)):
                    rep += w * pts
                    lags += [(pos[k] - i, w * pts / len(best)) for i, _ in best]
        m = float(self.params["prior_exams"])
        dens = [sum(w * math.exp(-0.5 * ((n - i - lag) / bw) ** 2) for lag, w in lags) for i in range(n)]
        return dens, rep / (tot + m) if tot else 0.0

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        if not train:
            return b0_uniform(train, ctx)
        order = [e.exam_key for e in train]
        mean = {u: sum(e.share[u] for e in train) / len(train) for u in ctx.units}
        dens, rho = self.density(order)
        used = {(order[i], t) for best in self.sources(order)[0].values() for i, t in best}
        raw = dict.fromkeys(ctx.units, 0.0)
        for i in range(len(train)):
            size = sum(sum(v.values()) for v in self.tasks[order[i]].values())
            for t, labels in self.tasks[order[i]].items():
                f = dens[i] * (float(self.params["repeat_again"]) if (order[i], t) in used else 1.0) / size
                for u, pts in labels.items():
                    raw[u] += f * pts
        if sum(raw.values()) <= 0:
            return {u: Pred(NAN, mean[u], mean[u], {}) for u in ctx.units}
        s, _ = normalise(raw)
        return {u: Pred(NAN, v, v, {}) for u in ctx.units for v in (rho * s[u] + (1 - rho) * mean[u],)}
