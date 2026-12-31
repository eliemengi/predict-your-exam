"""Distribution of the exam points over the task forms that the study scope allows."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR
from exampredict.generator.final import extended, foundations, linear  # noqa: F401  (registration of the families)
from exampredict.generator.final.core import FORMS, Form, GenerationError
from exampredict.studyscope import ResolvedScope

CONFIG = CONFIG_DIR / "generator" / "final" / "final_v2.yaml"
ORDER = ("permutation", "residue", "structure", "unit_group", "poly_z2", "poly_real", "vectors", "linear_map", "matrices",
         "lgs_parameter", "lgs_solve", "determinants", "eigen3", "eigen2", "diagonal_critique", "single_choice",
         "power_permutation", "congruence", "finite_function", "real_function", "relation_classes", "field_extension",
         "subspaces", "plane", "span", "basis", "affine_map", "matrix_product")
# at most one family of each group per exam (they test the same skills)
EXCLUSIVE = ({"structure", "unit_group", "field_extension"}, {"poly_z2", "poly_real"}, {"eigen2", "eigen3"},
             {"permutation", "power_permutation"}, {"residue", "congruence"}, {"finite_function", "real_function"},
             {"vectors", "plane"}, {"span", "basis"}, {"matrices", "matrix_product"})


def load_config(path: Path | None = None) -> tuple[dict[str, Any], str]:
    blob = (path or CONFIG).read_bytes()
    return yaml.safe_load(blob.decode("utf-8")), hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()


@dataclass(frozen=True)
class Plan:
    forms: tuple[Form, ...]
    preview: frozenset[str]                  # form ids that use untaught (preview) concepts
    target: dict[str, float]                 # share per planning unit after the scope was applied
    achieved: dict[str, float]
    tvd: float
    best_tvd: float
    n_plans: int
    minutes: int
    points: int                              # the format total, or less for a short exercise on selected topics
    uncovered: tuple[str, ...]               # units in scope for which no task form exists

    def to_dict(self) -> dict[str, Any]:
        return {"forms": [f.id for f in self.forms], "preview": sorted(self.preview),
                "target_shares": {k: round(v, 4) for k, v in self.target.items()},
                "achieved_shares": {k: round(v, 4) for k, v in self.achieved.items()}, "tvd": round(self.tvd, 4),
                "best_tvd": round(self.best_tvd, 4), "plans_within_tolerance": self.n_plans, "planned_minutes": self.minutes,
                "points": self.points,
                "uncovered_units": list(self.uncovered)}


def usable_forms(scope: ResolvedScope) -> tuple[list[Form], frozenset[str]]:
    regular = [f for f in FORMS.values() if scope.allows_task(f.requires, f.units)]
    extra = [f for f in FORMS.values() if scope.allows_preview(f.requires)]
    return regular + extra, frozenset(f.id for f in extra)


def scoped_profile(profile: dict[str, float], units: set[str], cfg: dict[str, Any]) -> dict[str, float]:
    """Remove topics without a usable form and redistribute their points inside the block."""
    out = dict.fromkeys(profile, 0.0)
    lost = 0.0
    for members in cfg["profile"]["blocks"].values():
        total = sum(profile[u] for u in members)
        inside = [u for u in members if u in units]
        base = sum(profile[u] for u in inside)
        if not inside:
            lost += total
            continue
        for u in inside:
            out[u] = profile[u] / base * total if base > 0 else total / len(inside)
    if lost >= 1 - 1e-12:
        raise GenerationError("the study scope leaves no topic for which a task can be generated")
    return {u: v / (1 - lost) for u, v in out.items()}


def plan(scope: ResolvedScope, profile: dict[str, float], cfg: dict[str, Any], rng: random.Random) -> Plan:
    forms, preview = usable_forms(scope)
    if not forms:
        raise GenerationError("the study scope allows no task form")
    units = {u for f in forms for u in f.units}
    target = scoped_profile(profile, units, cfg)
    total, lim, pl = int(cfg["format"]["total_points"]), cfg["format"]["tasks"], cfg["planner"]
    fams = sorted({f.family for f in forms}, key=ORDER.index)
    by = {fam: sorted((f for f in forms if f.family == fam), key=lambda f: f.name) for fam in fams}
    # a narrow selection cannot respect the usual cap: with k units each may take at least 1/k of the points
    cap = max(float(pl["max_unit_share"]), 1.0 / len(units) + 0.1) * total
    found: list[tuple[float, tuple[Form, ...]]] = []
    # Only a manual selection of topics may give a shorter exercise: then all plans are collected and the largest
    # reachable number of points is used.
    short = False
    # Exact pruning: for a full exam the TVD equals the sum of the excesses over the target shares, which only grows.
    # Plans worse than the best one plus the tolerance are never used.
    limit = float("inf")
    top = [sorted((max(f.points for f in by[x]) for x in fams[i:]), reverse=True) for i in range(len(fams) + 1)]

    def walk(i: int, chosen: tuple[Form, ...], pts: int, mins: int, got: dict[str, int]) -> None:
        nonlocal limit
        if chosen and (pts == total and len(chosen) >= int(lim["min"]) or short):
            dev = 0.5 * sum(abs(got.get(u, 0) / pts - target[u]) for u in target)
            found.append((dev, chosen))
            limit = min(limit, dev + float(pl["tolerance"]) + 1e-9)
        if pts == total:
            return
        if not short and (pts + sum(top[i][:int(lim["max"]) - len(chosen)]) < total
                          or sum(max(0.0, p / total - target[u]) for u, p in got.items()) > limit):
            return
        if i == len(fams) or len(chosen) == int(lim["max"]):
            return
        fam = fams[i]
        walk(i + 1, chosen, pts, mins, got)
        if any(fam in g and any(c.family in g for c in chosen) for g in EXCLUSIVE):
            return
        for f in by[fam]:
            if pts + f.points > total or mins + f.minutes > int(pl["max_planned_minutes"]):
                continue
            g = dict(got)
            for u, p in f.units.items():
                g[u] = g.get(u, 0) + p
            if short or all(v <= cap for v in g.values()):
                walk(i + 1, (*chosen, f), pts + f.points, mins + f.minutes, g)

    walk(0, (), 0, 0, {})
    if not found and scope.kind == "practice_selection":
        short = True
        walk(0, (), 0, 0, {})
        total = max(sum(f.points for f in c) for _, c in found)
        found = [x for x in found if sum(f.points for f in x[1]) == total]
    if not found:
        raise GenerationError(f"no combination of the available tasks gives {total} points within the limits; widen the "
                              "study scope (the exam is never padded)")
    found.sort(key=lambda x: (x[0], [f.id for f in x[1]]))
    best = found[0][0]
    near = [x for x in found if x[0] <= best + float(pl["tolerance"]) + 1e-12]
    tvd, chosen = near[rng.randrange(len(near))]
    got: dict[str, float] = dict.fromkeys(target, 0.0)
    for f in chosen:
        for u, p in f.units.items():
            got[u] += p / total
    covered = {u for f in FORMS.values() for u in f.units}
    return Plan(chosen, frozenset(f.id for f in chosen) & preview, target, got, tvd, best, len(near),
                sum(f.minutes for f in chosen), total,
                tuple(u for u in profile if u in {*scope.topics, *scope.preview_topics} and
                      (u not in covered or u not in units)))
