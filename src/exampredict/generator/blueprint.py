"""Blueprint: frozen prediction payload -> tasks with points -> validated sub-tasks.

Design decisions (recorded in every manifest; none is a statistical estimate):
* the family share is the sum of the variant's blueprint allocation over the family's topics;
* families below ``min_task_share`` and topics without a generator are NOT generated and are
  disclosed as coverage gaps (with their allocation and B3 occurrence estimate);
* points: every task gets at least ``min_task_points``; the rest is split proportionally to the
  shares (largest remainder); sub-task points proportionally to their base points;
* sub-task types are drawn without replacement, weighted by the historical fine-topic shares of the
  family's topics (engine labels; floor weight for types without history), until their base points
  reach ``fill_ratio`` of the task points.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR
from exampredict.generator.families import BASE_POINTS, FAMILY_KINDS, FINE_OF, GENERATORS
from exampredict.generator.model import Subtask, Task, rng_for, sub_seed
from exampredict.generator.validators import validate

GENERATOR_CONFIG = CONFIG_DIR / "generator" / "generator_v1.yaml"
FAMILY_ORDER = ["G", "A", "B", "C", "D", "E", "F"]


class GenerationError(RuntimeError):
    pass


def load_config(path: Path | None = None) -> tuple[dict[str, Any], str]:
    blob = (path or GENERATOR_CONFIG).read_bytes()
    return yaml.safe_load(blob.decode("utf-8")), hashlib.sha256(blob).hexdigest()


def allocate(shares: dict[str, float], total: int, minimum: int) -> dict[str, int]:
    """Integer points >= minimum, otherwise proportional to the shares (largest remainder, ties by key)."""
    if not shares:
        return {}
    if minimum * len(shares) > total:
        raise GenerationError(f"{len(shares)} parts x {minimum} points exceed {total}")
    fixed: dict[str, int] = {}
    free = dict(shares)
    while True:
        rest = total - sum(fixed.values())
        tot = sum(free.values())
        ideal = {k: rest * v / tot if tot > 0 else rest / len(free) for k, v in free.items()}
        low = [k for k, v in ideal.items() if v < minimum]
        if not low:
            break
        for k in low:
            fixed[k] = minimum
            free.pop(k)
    out = {k: int(math.floor(v)) for k, v in ideal.items()}
    for k in sorted(ideal, key=lambda k: (-(ideal[k] - out[k]), k))[: rest - sum(out.values())]:
        out[k] += 1
    return {**fixed, **out}


def plan(payload: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Families, points and coverage gaps for one frozen prediction (deterministic, no randomness)."""
    bp, exam = cfg["blueprint"], cfg["exam"]
    scenario = payload["scenario"]["id"]
    alloc = payload["variant_output"]["blueprint_allocation"]
    p_b3 = {u: v["p"] for u, v in payload["historical"]["occurrence_B3"].items()}
    fams, dropped = {}, []
    for fid in FAMILY_ORDER:
        f = bp["families"][fid]
        if f.get("scenarios") and scenario not in f["scenarios"]:
            continue
        share = sum(alloc.get(u, 0.0) for u in f["topics"] if u in alloc)
        if share >= bp["min_task_share"]:
            fams[fid] = share
        elif share > 0:
            dropped.append(fid)
    covered = {u for fid in fams for u in bp["families"][fid]["topics"]}
    gaps = []
    for u, a in sorted(alloc.items(), key=lambda kv: -kv[1]):
        if u in covered:
            continue
        reason = (bp["not_generated"].get(u) or
                  next((f"Aufgabenfamilie {fid} unter dem Mindestanteil {bp['min_task_share']:.1%}" for fid in dropped
                        if u in bp["families"][fid]["topics"]), "keine Aufgabenfamilie im Generator v1"))
        gaps.append({"topic": u, "allocation": a, "p_b3": p_b3.get(u), "reason": reason})
    points = allocate(fams, int(exam["total_points"]), int(bp["min_task_points"]))
    return {"scenario": scenario, "variant": payload["variant"]["id"], "family_shares": fams, "points": points,
            "coverage_gaps": gaps, "total_points": sum(points.values()),
            "design_decisions": [
                f"{exam['duration_minutes']} min / {exam['total_points']} Punkte: {exam['basis']}",
                f"Aufgabenanteile = Blueprint-Allokation der Variante {payload['variant']['id']} "
                f"(Gestaltungsentscheidung, keine Schätzung)",
                f"Familien unter {bp['min_task_share']:.1%} Anteil werden nicht erzeugt (als Lücke ausgewiesen)",
                f"jede Aufgabe mindestens {bp['min_task_points']} Punkte; Rest proportional (größter Rest)",
                "Teilaufgaben-Typen gewichtet nach historischen Feinthemen-Anteilen (Engine-Labels)"]}


def fine_weights(payload: dict[str, Any], fid: str, cfg: dict[str, Any]) -> dict[str, float]:
    alloc = payload["variant_output"]["blueprint_allocation"]
    floor = float(cfg["blueprint"]["fine_weight_floor"])
    w: dict[str, float] = {}
    for kind in FAMILY_KINDS[fid]:
        fine = FINE_OF[kind]
        coarse = fine.split(".")[0]
        hist = payload["fine_topics"].get(coarse, {}).get("historical", {}).get("fine_topics", [])
        within = next((x["share_within_unit"] or 0.0 for x in hist if x["code"] == fine), 0.0)
        n_same = sum(1 for k in FAMILY_KINDS[fid] if FINE_OF[k] == fine)      # split a fine share among its types
        w[kind] = max(floor, alloc.get(coarse, 0.0) * within / n_same)
    return w


def choose_kinds(weights: dict[str, float], points: int, cfg: dict[str, Any], rng) -> list[str]:
    target = cfg["blueprint"]["fill_ratio"] * points
    pool, chosen, base = dict(weights), [], 0
    while pool and (not chosen or base < target):
        kinds = sorted(pool)
        tot = sum(pool[k] for k in kinds)
        r, acc = rng.random() * tot, 0.0
        pick = kinds[-1]
        for k in kinds:
            acc += pool[k]
            if r <= acc:
                pick = k
                break
        if chosen and base + BASE_POINTS[pick] > points * 1.25 and len(pool) > 1:
            pool.pop(pick)              # would overfill the task badly: try a smaller type
            continue
        chosen.append(pick)
        base += BASE_POINTS[pick]
        pool.pop(pick)
    order = list(weights)
    return sorted(chosen, key=order.index)


def concept_problems(st: Subtask, scenario: str, cfg: dict[str, Any]) -> list[str]:
    la = cfg["la_concepts"]
    if st.fine_topic.startswith("LA."):
        if scenario != "la_covered_only":
            return [f"{st.kind}: linear algebra is excluded in scenario {scenario}"]
        bad = set(st.concepts) - set(la["allowed"])
        forbidden = set(st.concepts) & set(la["forbidden"])
        return ([f"{st.kind}: concepts outside the whitelist {sorted(bad)}"] if bad else []) + \
               ([f"{st.kind}: forbidden concepts {sorted(forbidden)}"] if forbidden else [])
    return []


def generate_subtask(kind: str, master_seed: int, task_no: int, scenario: str, cfg: dict[str, Any]) -> Subtask:
    errors = []
    for attempt in range(int(cfg["blueprint"]["max_attempts"])):
        seed = sub_seed(master_seed, scenario, task_no, kind, attempt)     # scenario-specific parameters
        st = GENERATORS[kind](rng_for(seed))
        probs = concept_problems(st, scenario, cfg)
        try:
            res = validate(kind, st.params, st.solution)
        except Exception as e:  # a crashing validator rejects the sub-task
            res = {"level": None, "checks": [], "problems": [f"validator error {type(e).__name__}: {e}"], "ok": False}
        if res["ok"] and not probs:
            st.validation, st.seed, st.attempts = res, seed, attempt + 1
            return st
        errors.append(res["problems"] + probs)
    raise GenerationError(f"{kind}: no valid sub-task after {cfg['blueprint']['max_attempts']} attempts: {errors[-1]}")


def build_tasks(payload: dict[str, Any], cfg: dict[str, Any], seed: int) -> tuple[list[Task], dict[str, Any]]:
    pl = plan(payload, cfg)
    tasks = []
    for no, fid in enumerate([f for f in FAMILY_ORDER if f in pl["points"]], start=1):
        pts = pl["points"][fid]
        weights = fine_weights(payload, fid, cfg)
        kinds = choose_kinds(weights, pts, cfg, rng_for(seed, "kinds", pl["scenario"], fid))
        subs = [generate_subtask(k, seed, no, pl["scenario"], cfg) for k in kinds]
        sp = allocate({str(i): float(s.base_points) for i, s in enumerate(subs)}, pts,
                      min(int(cfg["blueprint"]["min_subtask_points"]), pts // max(1, len(subs))))
        for i, s in enumerate(subs):
            s.points = sp[str(i)]
        fam = cfg["blueprint"]["families"][fid]
        tasks.append(Task(no, fid, fam["title"], list(fam["topics"]), "", subs, pl["family_shares"][fid]))
        pl.setdefault("fine_weights", {})[fid] = weights
    probs = exam_problems(tasks, cfg, pl["scenario"], pl["points"])
    if probs:
        raise GenerationError("exam-level validation failed: " + "; ".join(probs))
    return tasks, pl


def exam_problems(tasks: list[Task], cfg: dict[str, Any], scenario: str, planned: dict[str, int]) -> list[str]:
    """Exam-level checks: numbering, point allocation, validation status, scope, duplicates."""
    probs = []
    if [t.number for t in tasks] != list(range(1, len(tasks) + 1)):
        probs.append("task numbering is not 1..n")
    if sum(t.points for t in tasks) != int(cfg["exam"]["total_points"]):
        probs.append("task points do not add up to the total")
    for t in tasks:
        if t.points != planned.get(t.family):
            probs.append(f"task {t.number}: points differ from the blueprint")
        if t.points < int(cfg["blueprint"]["min_task_points"]) or not t.subtasks:
            probs.append(f"task {t.number}: below the minimum points or empty")
        for s in t.subtasks:
            if s.points < 1 or not (s.validation or {}).get("ok") or not s.answer or not s.steps:
                probs.append(f"task {t.number} {s.kind}: points/validation/answer/steps incomplete")
            probs += concept_problems(s, scenario, cfg)
    subs = [s for t in tasks for s in t.subtasks]
    if len({s.text for s in subs}) != len(subs):
        probs.append("duplicate sub-task text")
    if len({(s.kind, repr(s.params)) for s in subs}) != len(subs):
        probs.append("duplicate sub-task parameters")
    return probs
