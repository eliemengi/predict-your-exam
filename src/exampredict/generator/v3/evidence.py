"""Method-level material evidence of generator v3 (Phase 7.5 §14; policy in generator_v3.yaml: evidence.*).

Engineering heuristic (method_kind: heuristic), no learned parameters. For a method m:

    index(m) = sum_k w_k * c_k(m) / sum_k w_k       k in {lecture, exercise, solution, notes}

    c_lecture  = min(1, distinct slide/script pages / sat)
    c_exercise = min(1, exercises present in the frozen payload / sat)     (ids absent from the payload count 0)
    c_solution = min(1, solution pages / sat)
    c_notes    = min(1, sum over deduplicated note groups of the method's topic unit whose ops intersect the
                 method's note_ops of kind_weight x uncertainty_weight / sat)   (copies and exam hints never count)

A candidate (grammar, part-method option, statement, proof claim) is scored by the methods it actually requires:
index(c) = mean of index(m); selection weight = prior(c) x (floor + (1 - floor) x index(c)). Counterfactuals
drop a component (its weight leaves the denominator); everything else is held fixed."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml

from exampredict.config import PROJECT_ROOT

METHODS = PROJECT_ROOT / "config" / "generator" / "v3" / "method_evidence_v1.yaml"
COMPONENTS = ("lecture", "exercise", "solution", "notes")


def load_methods(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or METHODS).read_text(encoding="utf-8"))


def payload_exercises(payload: dict[str, Any]) -> set[str]:
    out = set()
    for unit in (payload.get("fine_topics") or {}).values():
        for ex in unit.get("current_exercises") or []:
            out.add(ex["exercise"])
    return out


def hint_evidence(payload: dict[str, Any]) -> set[str]:
    return {h["evidence"] for h in (payload.get("lecture_notes") or {}).get("exam_hints") or []}


class Evidence:
    def __init__(self, payload: dict[str, Any], policy: dict[str, Any], registry: dict[str, Any] | None = None,
                 drop: Iterable[str] = ()):
        self.policy = policy
        self.methods: dict[str, Any] = (registry or load_methods())["methods"]
        self.drop = frozenset(drop)
        unknown = self.drop - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown evidence components {sorted(unknown)}")
        self.exercises = payload_exercises(payload)
        self.hints = hint_evidence(payload)
        self.trace = (payload.get("lecture_notes") or {}).get("trace") or {}
        self._cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------------------------------- per method
    def _groups(self, m: str) -> list[dict[str, Any]]:
        spec = self.methods[m]
        unit = "PROOF" if spec["topic"] == "ASSESS" else spec["topic"]
        ops = set(spec.get("note_ops") or [])
        kw, uw = self.policy["note_kind_weights"], self.policy["note_uncertainty_weights"]
        out = []
        for g in (self.trace.get(unit) or {}).get("independent_groups") or []:
            if not ops & set(g.get("ops") or []):
                continue
            if set(g.get("evidence") or []) & self.hints:
                continue
            w = max(kw.get(k, 0.0) for k in g.get("kinds") or ["remark"])
            w *= min(uw.get(u, 0.25) for u in g.get("uncertainty") or ["high"])
            out.append({"group": g["group"], "pages": g.get("pages"), "kinds": g.get("kinds"),
                        "ops": sorted(ops & set(g["ops"])), "uncertainty": g.get("uncertainty"),
                        "weight": round(w, 4)})
        return out

    def components(self, m: str) -> dict[str, Any]:
        if m in self._cache:
            return self._cache[m]
        if m not in self.methods:
            raise KeyError(f"method {m!r} not in the method-evidence registry")
        spec, sat = self.methods[m], self.policy["saturation"]
        pages = sorted({(e["doc"], p) for e in spec.get("lecture") or [] for p in e["pages"]})
        ex_all = list(spec.get("exercises") or [])
        ex_ok = [e for e in ex_all if e in self.exercises]
        sols = spec.get("solutions") or []
        groups = self._groups(m)
        raw = {"lecture": min(1.0, len(pages) / sat["lecture_pages"]),
               "exercise": min(1.0, len(ex_ok) / sat["exercises"]),
               "solution": min(1.0, len(sols) / sat["solutions"]),
               "notes": min(1.0, sum(g["weight"] for g in groups) / sat["note_weight"])}
        out = {"method": m, "topic": spec["topic"], "components": {k: round(v, 4) for k, v in raw.items()},
               "lecture_pages": [f"{d} p. {p}" for d, p in pages], "exercises": ex_ok,
               "exercises_not_in_payload": [e for e in ex_all if e not in self.exercises],
               "solution_pages": [s["page"] for s in sols], "note_groups": groups}
        self._cache[m] = out
        return out

    def index(self, m: str) -> float:
        w = {k: v for k, v in self.policy["components"].items() if k not in self.drop}
        c = self.components(m)["components"]
        return sum(w[k] * c[k] for k in w) / sum(w.values())

    # ------------------------------------------------------------------------------------------- candidates
    def candidate_index(self, methods: list[str]) -> float:
        return sum(self.index(m) for m in methods) / len(methods)

    def weight(self, methods: list[str], prior: float = 1.0) -> float:
        floor = float(self.policy["floor"])
        return prior * (floor + (1.0 - floor) * self.candidate_index(methods))

    def probabilities(self, options: dict[str, tuple[list[str], float]]) -> dict[str, float]:
        w = {k: self.weight(ms, prior) for k, (ms, prior) in options.items()}
        tot = sum(w.values())
        return {k: v / tot for k, v in w.items()}


def historical_prior(grammar: dict[str, Any], policy: dict[str, Any]) -> float:
    return class_prior([grammar], policy)


def class_prior(grammars: list[dict[str, Any]], policy: dict[str, Any]) -> float:
    """1 + sum of recency x relation over the DISTINCT historical items of the given grammars (a class of
    alternative grammars is supported by the union of their items; an item counts once, strongest relation)."""
    rec, rel = policy["historical"]["recency"], policy["historical"]["relation"]
    best: dict[str, float] = {}
    for g in grammars:
        for h in g.get("historical") or []:
            v = rec.get(h["item"].split("/")[0], 0.0) * rel.get(h["relation"], 0.0)
            best[h["item"]] = max(best.get(h["item"], 0.0), v)
    return 1.0 + sum(best.values())


def counterfactual(payload: dict[str, Any], policy: dict[str, Any], options: dict[str, tuple[list[str], float]],
                   drop: str, registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Selection probabilities with and without one evidence component (all else fixed)."""
    full = Evidence(payload, policy, registry)
    cf = Evidence(payload, policy, registry, drop=[drop])
    p1, p0 = full.probabilities(options), cf.probabilities(options)
    rank = lambda p: sorted(p, key=lambda k: (-p[k], k))  # noqa: E731
    return {"dropped": drop,
            "options": {k: {"methods": ms, "prior": round(pr, 4), "index_with": round(full.candidate_index(ms), 4),
                            "index_without": round(cf.candidate_index(ms), 4), "p_with": round(p1[k], 4),
                            "p_without": round(p0[k], 4), "delta": round(p1[k] - p0[k], 4)}
                        for k, (ms, pr) in options.items()},
            "ranking_with": rank(p1), "ranking_without": rank(p0),
            "ranking_changed": rank(p1) != rank(p0),
            "max_abs_delta": round(max(abs(p1[k] - p0[k]) for k in options), 4)}
