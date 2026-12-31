"""Plan of a practice examination: which task families, with how many points, for a study scope.

The target is a description of past papers (point share per unit of the evaluated method), never a forecast. The number of
tasks and subtasks stays inside the range that the current format shows. A family is usable when every concept it needs lies
in the scope; units without a usable family are reported, never padded. The search looks at every combination, so the result
is reproducible and the seed only chooses among plans of practically equal quality."""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from exampredict.capabilities import extended as X
from exampredict.studyscope import ResolvedScope

SCALE = (0.65, 1.6)                 # range of the points of a family relative to its default
FORMAT_WEIGHT = 0.25                # weight of the task-format distance next to the topic distance (set a priori, a heuristic)


class PlanError(RuntimeError):
    pass


@dataclass(frozen=True)
class Plan:
    families: tuple[tuple[str, int], ...]
    points: int
    unit_points: dict[str, float]
    target: dict[str, float]                      # shares over the coverable units
    tvd: float
    missing_points: int                           # requested minus planned points (a narrow scope is never padded)
    parts: int
    uncovered: dict[str, float]                   # share of the units in scope without a usable family
    out_of_scope: dict[str, float]
    preparation: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {"families": [{"family": f, "points": p, "preparation": f in self.preparation} for f, p in self.families],
                "points": self.points, "unit_points": self.unit_points, "target_shares": self.target, "tvd": round(self.tvd, 4),
                "missing_points": self.missing_points, "parts": self.parts, "units_without_task_family": self.uncovered,
                "units_out_of_scope": self.out_of_scope}


def unit_vector(family: str, unit_of_method: dict[str, str], units: list[str], lib: Any = X) -> np.ndarray:
    fam = lib.ALL[family]
    v = np.zeros(len(units))
    for m, p in fam.method_points:
        v[units.index(unit_of_method[m])] += p
    return v / fam.default_points


def mapping_problems(unit_of_method: dict[str, str], units: list[str], lib: Any = X) -> list[str]:
    need = {m for f in lib.ALL.values() for m in f.methods}
    return [f"method {m} has no unit" for m in sorted(need - set(unit_of_method))] + \
        [f"method {m}: unknown unit {u}" for m, u in sorted(unit_of_method.items()) if u not in units]


def usable(scope: ResolvedScope, unit_of_method: dict[str, str], lib: Any = X) -> tuple[list[str], list[str]]:
    """(regular families, families that only serve as marked preparation)"""
    reg, prep = [], []
    for name, fam in lib.ALL.items():
        need = lib.CONCEPTS[name]
        pts: dict[str, int] = {}
        for m, p in fam.method_points:
            pts[unit_of_method[m]] = pts.get(unit_of_method[m], 0) + p
        if scope.allows_task(need, pts):
            reg.append(name)
        elif scope.allows_preview(need):
            prep.append(name)
    return sorted(reg), sorted(prep)


def _round(raw: np.ndarray, total: int) -> np.ndarray:
    base = np.floor(raw).astype(int)
    order = np.argsort(-(raw - base), kind="stable")
    base[order[: total - int(base.sum())]] += 1
    return base


def draw(expected: dict[str, float], occurrence: dict[str, float], allowed: set[str], rng: random.Random) -> dict[str, float]:
    """Point shares of one paper in the manner of the past papers: every unit occurs with its smoothed relative frequency and
    then weighs its mean share given that it occurs. Over many papers this reproduces the expected shares; a fixed target
    would practise the same few units every time. Units outside the scope never enter."""
    pool = {u: expected[u] / max(occurrence[u], 0.02) for u in expected if u in allowed and expected[u] > 0}
    for _ in range(50):
        pick = {u: w for u, w in pool.items() if rng.random() < occurrence[u]}
        if len(pick) >= min(3, len(pool)):
            break
    else:
        pick = pool
    tot = sum(pick.values())
    return {u: pick.get(u, 0.0) / tot if tot else 0.0 for u in expected}


def admit(names: list[str], unit_of_method: dict[str, str], shares: dict[str, float], occurrence: dict[str, float], formats: dict[str, Any],
          rng: random.Random, lib: Any = X) -> set[str]:
    """Families of one paper: a family enters with the relative frequency of its most common format among the papers with the
    same unit (times 1.5, at most 1), a format without a counterpart with 0.15. A drawn unit never loses all its families."""
    of, occ = formats["of_method"], formats["occurrence"]
    out, lost = set(), {}
    for n in names:
        ms = lib.ALL[n].methods
        p = max(1.5 * occ[of[m]] / max(occurrence[unit_of_method[m]], 0.05) if of.get(m) in occ else 0.15 for m in ms)
        if rng.random() < p:
            out.add(n)
        else:
            lost[n] = {unit_of_method[m] for m in ms}
    have = {unit_of_method[m] for n in out for m in lib.ALL[n].methods}
    return out | {n for n, us in lost.items() if any(shares.get(u, 0) > 0 and u not in have for u in us)}


def plan(scope: ResolvedScope, shares: dict[str, float], unit_of_method: dict[str, str], structure: dict[str, Any], rng: random.Random,
         tolerance: float = 0.02, avoid: frozenset[frozenset[str]] = frozenset(), formats: dict[str, Any] | None = None,
         only: set[str] | None = None, lib: Any = X) -> Plan:
    """``structure``: points, tasks [lo, hi], parts [lo, hi], largest_share. ``formats``: ``of_method`` (generator method ->
    label of the past papers) and ``shares`` (expected share per label), so that a rare format does not fill every paper.
    ``lib``: registry of the task families. ``structure.max_combinations`` bounds the search of a large registry by a random sample."""
    units = list(shares)
    if errs := mapping_problems(unit_of_method, units, lib):
        raise PlanError("; ".join(errs[:5]))
    reg, prep = usable(scope, unit_of_method, lib)
    names = reg + prep
    if not names:
        raise PlanError("no task family fits the selected scope")
    vec = {n: unit_vector(n, unit_of_method, units, lib) for n in names}
    cov = np.array(list(vec.values())).sum(axis=0) > 0
    wanted = {*scope.topics, *scope.preview_topics}
    raw = np.array([shares[u] if u in wanted else 0.0 for u in units])
    if raw[cov].sum() <= 0:                                   # the past papers never touched the selected units
        raw = np.array([1.0 if u in wanted else 0.0 for u in units])
    t = np.where(cov, raw, 0.0)
    if t.sum() <= 0:
        raise PlanError("no unit of the scope has a task family")
    t = t / t.sum()
    total, (lo, hi) = int(structure["points"]), structure["tasks"]
    near = [n for n in names if vec[n][t > 0].sum() >= 0.5 and (only is None or n in only)]   # half of the points on target
    names = near or names
    U = np.array([vec[n] for n in names])
    F, f_t = _format_matrix(names, formats, U, t, units, unit_of_method, lib)
    dflt = np.array([lib.ALL[n].default_points for n in names], float)
    parts = np.array([3 if n in lib.VARIABLE_PARTS else len(lib.ALL[n].method_points) for n in names])
    methods = [set(lib.ALL[n].methods) for n in names]
    found: list[tuple[float, tuple[int, ...], int]] = []
    for relax in (False, True):          # a narrow scope: fewer tasks, and fewer points rather than inflated tasks
        for k in range(1 if relax else int(lo), min(int(hi), len(names)) + 1):
            combos = _combinations(len(names), k, structure.get("max_combinations"), rng)
            sums = dflt[combos].sum(axis=1)
            s = total / sums
            ok = (s >= SCALE[0]) & (True if relax else s <= SCALE[1])
            if not relax:
                ok &= dflt[combos].max(axis=1) * s <= structure["largest_share"] * total + 1e-9
            combos, sums, s = combos[ok], sums[ok], np.minimum(s[ok], SCALE[1])
            if not len(combos):
                continue
            pts = dflt[combos] * s[:, None]
            got = pts.sum(axis=1)[:, None]
            tv = 0.5 * np.abs(np.einsum("ij,ijk->ik", pts, U[combos]) / got - t).sum(axis=1)
            if F is not None:
                tv = tv + FORMAT_WEIGHT * 0.5 * np.abs(np.einsum("ij,ijk->ik", pts, F[combos]) / got - f_t).sum(axis=1)
            n_parts = parts[combos].sum(axis=1)
            tv = tv + 0.01 * (np.maximum(structure["parts"][0] - n_parts, 0) + np.maximum(n_parts - structure["parts"][1], 0)) + (1 - got[:, 0] / total)
            for i in np.argsort(tv, kind="stable")[:300]:
                c = tuple(int(x) for x in combos[i])
                twice = sum(len(methods[x] & methods[y]) for x, y in itertools.combinations(c, 2))
                found.append((float(tv[i]) + 0.015 * twice, c, int(round(float(got[i, 0])))))
        if found:
            break
    if not found:
        raise PlanError("no combination of task families fits the points")
    found.sort()
    fresh = [x for x in found if frozenset(names[i] for i in x[1]) not in avoid] or found
    _, c, points = rng.choice([x for x in fresh if x[0] <= fresh[0][0] + tolerance])
    ci = list(c)
    pts = _round(dflt[ci] * points / dflt[ci].sum(), points)
    up = (pts[:, None] * U[ci]).sum(axis=0)
    return Plan(tuple(_order([(names[i], int(p)) for i, p in zip(c, pts)], units, unit_of_method, lib)), points,
                {u: round(float(x), 2) for u, x in zip(units, up) if x > 0}, {u: round(float(x), 4) for u, x in zip(units, t) if x > 0},
                float(0.5 * np.abs(up / points - t).sum()), total - points, int(sum(parts[i] for i in c)),
                {u: round(float(x), 4) for u, x, z in zip(units, raw / raw.sum(), cov) if x > 0 and not z},
                {u: round(shares[u], 4) for u in units if u not in wanted and shares[u] > 0}, tuple(names[i] for i in c if names[i] in prep))


def _combinations(n: int, k: int, limit: int | None, rng: random.Random) -> np.ndarray:
    if limit is None or math.comb(n, k) <= limit:
        return np.array(list(itertools.combinations(range(n), k)))
    return np.array(sorted({tuple(sorted(rng.sample(range(n), k))) for _ in range(limit)}))


def _format_matrix(names: list[str], formats: dict[str, Any] | None, U: np.ndarray, t: np.ndarray, units: list[str],
                   unit_of_method: dict[str, str], lib: Any = X) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Points per past-paper format for every family, and the target: expected format shares inside the drawn units."""
    if not formats:
        return None, None
    of, sh = formats["of_method"], formats["shares"]
    labels = sorted({*sh, "-"})
    F = np.zeros((len(names), len(labels)))
    unit_of_label: dict[str, str] = {}
    for i, n in enumerate(names):
        for m, p in lib.ALL[n].method_points:
            lab = of.get(m) or "-"
            F[i, labels.index(lab)] += p / lib.ALL[n].default_points
            unit_of_label.setdefault(lab, unit_of_method[m])
    share = dict(zip(units, t))
    per_unit: dict[str, float] = {}
    for lab, u in unit_of_label.items():
        per_unit[u] = per_unit.get(u, 0.0) + sh.get(lab, 0.0)
    g = np.array([share[unit_of_label[x]] * sh.get(x, 0.0) / per_unit[unit_of_label[x]] if x in unit_of_label and per_unit[unit_of_label[x]] > 0 else 0.0
                  for x in labels])
    return F, g / g.sum() if g.sum() > 0 else F.mean(axis=0)


def _order(fams: list[tuple[str, int]], units: list[str], unit_of_method: dict[str, str], lib: Any = X) -> list[tuple[str, int]]:
    """Order of the curriculum: by the first unit a family touches."""
    return sorted(fams, key=lambda x: (min(units.index(unit_of_method[m]) for m in lib.ALL[x[0]].methods), x[0]))


def supported(units: list[str], unit_of_method: dict[str, str], lib: Any = X) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {u: [] for u in units}
    for n, f in lib.ALL.items():
        for u in {unit_of_method[m] for m in f.methods}:
            out[u].append(n)
    return {u: sorted(v) for u, v in out.items()}
