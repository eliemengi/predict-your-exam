"""Predictors of the final-exam pipeline: the existing baselines and ML models on two training pools plus a
statistical model of the examiner change.

``Pooled`` restricts any predictor to the exams of the present course (``@current``) or lets it use every final
(``@all``). ``EraPrior`` treats the legacy exams as down-weighted prior information. All of them are pure functions of
``(train, ctx)``; the era of an exam is known metadata, not a label."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from exampredict.baselines.models import NAN, Context, Pred, b0_uniform, normalise, registry
from exampredict.baselines.table import ExamLabels
from exampredict.ml import models as ml

ML_KINDS = ("ml", "statistical")


@dataclass
class Pooled:
    base: Any
    pool: str                                 # current | all
    era_of: dict[str, str]
    current: tuple[str, ...]
    version: int = 1
    last_fit: Any = field(default=None, repr=False, compare=False)

    @property
    def id(self) -> str:
        return f"{self.base.id}@{self.pool}"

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
        return {**self.base.params, "pool": self.pool}

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        if self.pool == "current":
            train = [e for e in train if self.era_of[e.exam_key] in self.current]
        if not train:
            self.last_fit = None
            return b0_uniform(train, ctx)
        out = self.base.predict(train, ctx)
        self.last_fit = getattr(self.base, "last_fit", None)
        return out


@dataclass
class EraPrior:
    """share_u = (n0 * m_legacy(u) + sum_i w_i s_i(u)) / (n0 + sum_i w_i), w_i = 1 or a recency weight.

    n0 (``prior_exams``) states how many current exams the legacy evidence is worth. Without legacy exams the prior is
    uniform; without current exams the estimate is the legacy mean."""
    id: str
    era_of: dict[str, str]
    current: tuple[str, ...]
    prior_exams: float
    half_life_exams: float | None = None
    version: int = 1
    method_kind: str = "statistical"
    probabilistic: bool = False
    targets: tuple[str, ...] = ("share",)

    @property
    def params(self) -> dict[str, Any]:
        return {"prior_exams": self.prior_exams, "half_life_exams": self.half_life_exams}

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        cur = [e for e in train if self.era_of[e.exam_key] in self.current]
        old = [e for e in train if self.era_of[e.exam_key] not in self.current]
        n = len(cur)
        w = [1.0 if self.half_life_exams is None else 0.5 ** ((n - 1 - i) / self.half_life_exams) for i in range(n)]
        raw, det = {}, {}
        for u in ctx.units:
            m = sum(e.share[u] for e in old) / len(old) if old else 1.0 / len(ctx.units)
            raw[u] = (self.prior_exams * m + sum(wi * e.share[u] for wi, e in zip(w, cur))) / \
                (self.prior_exams + sum(w))
            det[u] = {"legacy_mean": m, "n_current": n, "n_legacy": len(old)}
        shares, _ = normalise(raw)
        return {u: Pred(NAN, shares[u], shares[u], det[u]) for u in ctx.units}


def build_predictors(bcfg: dict[str, Any], mlcfg: dict[str, Any], hist: dict[str, Any], era_of: dict[str, str],
                     current: list[str], pools: list[str], era_prior: dict[str, Any]) -> list[Any]:
    cur = tuple(current)
    out: list[Any] = [Pooled(b, p, era_of, cur) for p in pools for b in registry(bcfg["defaults"]).values()]
    out += [Pooled(m, p, era_of, cur) for p in pools for m in ml.build(mlcfg, hist)]
    n0, hl = float(era_prior["prior_exams"]), float(era_prior["half_life_exams"])
    return [*out, EraPrior("E-prior", era_of, cur, n0), EraPrior("E-prior-rw", era_of, cur, n0, hl)]
