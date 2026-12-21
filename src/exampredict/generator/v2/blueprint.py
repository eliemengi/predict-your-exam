"""Blueprint v2: frozen prediction payload -> tasks made of connected, validated compounds.

Decisions (all recorded in the manifest; none is a statistical estimate):
* family points = the variant's frozen blueprint allocation summed over the family's topics, at least
  ``min_task_points`` each, largest remainder (same rule as v1; the payload is never modified);
* template choice per family = weighted draw (seeded) with a versioned heuristic: historical fine-topic share x
  connected-pattern frequency x lecture-note method coverage x current exercises; the template must cover the
  family's dominant historical fine topic (coverage constraint, e.g. POLY.DIV);
* exam-level study-coverage constraint: at least ``min_proof_parts`` parts of type PROOF / PROOF_CRITIQUE;
* modes: prediction_faithful (default) uses only allocated topics; balanced / supplemental reserve a share of the
  points for zero-allocation topics, marked as supplements and never presented as the prediction;
* every template that is chosen, and the reasons, evidence groups (ids, pages) and constraints behind it,
  are recorded; the payload's lecture-note trace is the only note source (no note content is read)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR
from exampredict.generator.blueprint import GenerationError, allocate
from exampredict.generator.model import rng_for
from exampredict.generator.v2 import notes, registry
from exampredict.generator.v2.core import PROOF_TYPES, REF, Compound, TemplateError, TemplateSpec, generate

GENERATOR_CONFIG_V2 = CONFIG_DIR / "generator" / "generator_v2.yaml"
LABELS = "abcdefghijklmnopqrstuvwxyz"


@dataclass
class TaskV2:
    number: int
    family: str
    title: str
    compound: Compound
    share: float
    role: str = "primary"                 # primary | second | proof_constraint | supplement
    supplemental: bool = False
    workload: dict[str, Any] = field(default_factory=dict)

    @property
    def points(self) -> int:
        return self.compound.points

    @property
    def parts(self):
        return self.compound.parts

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "family": self.family, "title": self.title, "points": self.points,
                "share": self.share, "role": self.role, "supplemental": self.supplemental,
                "workload": self.workload, "compound": self.compound.to_dict()}


def load_config(path: Path | None = None) -> tuple[dict[str, Any], str]:
    blob = (path or GENERATOR_CONFIG_V2).read_bytes()
    return yaml.safe_load(blob.decode("utf-8")), hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- plan
def plan(payload: dict[str, Any], cfg: dict[str, Any], mode: str = "prediction_faithful") -> dict[str, Any]:
    if mode not in cfg["modes"]:
        raise GenerationError(f"unknown mode {mode!r}")
    bp, exam = cfg["blueprint"], cfg["exam"]
    scenario = payload["scenario"]["id"]
    alloc = payload["variant_output"]["blueprint_allocation"]
    lam = float(cfg["modes"][mode]["supplemental_share"])
    total = int(exam["total_points"])
    main_total = total - int(round(total * lam))
    fams = {}
    for fid, f in bp["families"].items():
        if f.get("scenarios") and scenario not in f["scenarios"]:
            continue
        share = sum(alloc.get(u, 0.0) for u in f["topics"])
        if share > 0:
            fams[fid] = share
    covered = {u for fid in fams for u in bp["families"][fid]["topics"]}
    gaps = [{"topic": u, "allocation": a, "reason": "keine Aufgabenfamilie in Generator v2"}
            for u, a in sorted(alloc.items(), key=lambda kv: -kv[1]) if a > 0 and u not in covered]
    zero = [{"topic": u, "allocation": 0.0, "reason": bp["not_generated"].get(u, "Allokation 0")}
            for u, a in sorted(alloc.items()) if a == 0]
    points = allocate(fams, main_total, int(bp["min_task_points"]))
    return {"scenario": scenario, "variant": payload["variant"]["id"], "mode": mode, "family_shares": fams,
            "points": points, "supplement_points": total - main_total, "coverage_gaps": gaps,
            "zero_allocation_topics": zero, "total_points": total,
            "design_decisions": [
                f"{exam['duration_minutes']} min / {total} Punkte: {exam['basis']}",
                f"Aufgabenpunkte = eingefrorene Blueprint-Allokation der Variante {payload['variant']['id']} "
                f"(Gestaltungsentscheidung, keine Schätzung); Prognose unverändert",
                f"jede Aufgabe mindestens {bp['min_task_points']} Punkte; Rest proportional (größter Rest)",
                f"Modus {mode}: {cfg['modes'][mode]['description']}",
                "Vorlagenwahl: versionierte Heuristik (historischer Feinthemen-Anteil x Muster-Häufigkeit x "
                "Aufschrieb-Methodenabdeckung x aktuelle Übungen), keine gelernten Gewichte"]}


# --------------------------------------------------------------------------- template weights
def _fine(payload: dict[str, Any], code: str) -> tuple[float, int]:
    hist = (payload.get("fine_topics", {}).get(code.split(".")[0], {}).get("historical", {}) or {}).get(
        "fine_topics", []) or []
    x = next((h for h in hist if h.get("code") == code), None)
    return (float(x.get("share_within_unit") or 0.0), int(x.get("n_exams") or 0)) if x else (0.0, 0)


def dominant_fine(payload: dict[str, Any], topics: list[str], cfg: dict[str, Any]) -> str | None:
    rule = cfg["coverage"]["dominant_fine_topic"]
    alloc = payload["variant_output"]["blueprint_allocation"]
    best, val = None, 0.0
    for u in topics:
        for h in (payload.get("fine_topics", {}).get(u, {}).get("historical", {}) or {}).get("fine_topics", []) or []:
            sw, ne = float(h.get("share_within_unit") or 0.0), int(h.get("n_exams") or 0)
            v = alloc.get(u, 0.0) * sw
            if sw >= rule["min_share_within_unit"] and ne >= rule["min_exams"] and v > val:
                best, val = h["code"], v
    return best


def template_weight(payload: dict[str, Any], spec: TemplateSpec, cfg: dict[str, Any],
                    profile: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    sel = cfg["selection"]
    alloc = payload["variant_output"]["blueprint_allocation"]
    fine = {c: _fine(payload, c) for c in spec.fine_topics}
    hist = sum(alloc.get(c.split(".")[0], 0.0) * sw for c, (sw, _) in fine.items())
    pat_n = len((profile.get("connected_patterns", {}).get(spec.pattern) or {}).get("exams", [])) if spec.pattern else 0
    f_pat = 1 + sel["pattern_bonus"] * pat_n / 6
    cov, hit = notes.method_coverage(payload, spec.topics, spec.methods)
    f_note = 1 + sel["note_bonus"] * cov
    ex = [e for u in spec.topics for e in (payload.get("fine_topics", {}).get(u, {}).get("current_exercises") or [])]
    f_ex = 1 + sel["exercise_bonus"] * (1 if ex else 0)
    w = max(float(sel["floor"]), hist) * f_pat * f_note * f_ex
    groups = notes.groups_for(payload, spec.topics, spec.methods)
    reasons = [
        {"kind": "historical_frequency", "value": round(hist, 6),
         "fine_topics": {c: {"share_within_unit": sw, "n_exams": ne} for c, (sw, ne) in fine.items()}},
        {"kind": "historical_structure", "pattern": spec.pattern, "exams_with_pattern": pat_n, "factor": round(f_pat, 4)},
        {"kind": "lecture_notes", "method_coverage": round(cov, 4), "methods_in_notes": hit, "factor": round(f_note, 4),
         "groups": groups, "copies_not_counted": notes.copies_ignored(payload, spec.topics)},
        {"kind": "exercises", "n": len(ex), "titles": [e.get("title") for e in ex[:4]], "factor": f_ex},
        {"kind": "combination", "weight": round(w, 6)},
    ]
    return w, reasons


def _pick(weights: dict[str, float], rng) -> str:
    keys = sorted(weights)
    tot = sum(weights[k] for k in keys)
    r, acc = rng.random() * tot, 0.0
    for k in keys:
        acc += weights[k]
        if r <= acc:
            return k
    return keys[-1]


# --------------------------------------------------------------------------- scope checks
def scope_problems(c: Compound, scenario: str, cfg: dict[str, Any]) -> list[str]:
    la = cfg["la_concepts"]
    la_words = set(la["allowed"]) | set(la["forbidden"])
    probs = []
    for p in c.parts:
        is_la = p.fine_topic.startswith("LA.") or bool(set(p.concepts) & la_words)
        if scenario != "la_covered_only" and is_la:
            probs.append(f"{c.template}/{p.key}: linear algebra in scenario {scenario}")
        if p.fine_topic.startswith("LA."):
            bad = set(p.concepts) - set(la["allowed"])
            if bad or set(p.concepts) & set(la["forbidden"]):
                probs.append(f"{c.template}/{p.key}: LA concepts outside the whitelist {sorted(bad)}")
    return probs


# --------------------------------------------------------------------------- build
def _gen(tid: str, seed: int, scenario: str, no: int, slot: int, budget: int, cfg: dict[str, Any]) -> Compound:
    try:
        return generate(tid, seed, scenario, no, slot, budget, int(cfg["blueprint"]["max_attempts"]),
                        extra_check=lambda c: scope_problems(c, scenario, cfg))
    except TemplateError as e:
        raise GenerationError(str(e)) from e


def _fit_points(c: Compound, points: int, min_part: int) -> None:
    alloc = allocate({p.key: float(p.weight) for p in c.parts}, points, min(min_part, points // len(c.parts)))
    for p in c.parts:
        p.points = alloc[p.key]


def _finalise(c: Compound) -> None:
    """Labels (a), (b), ... and resolution of @@ref:key@@ references in question, answer and solution."""
    labels = {p.key: f"({LABELS[i]})" for i, p in enumerate(c.parts)}
    for p in c.parts:
        p.label = labels[p.key]
    sub = (lambda s: REF.sub(lambda m: labels[m.group(1)], s))
    for p in c.parts:
        p.text, p.answer, p.steps = sub(p.text), sub(p.answer), [sub(s) for s in p.steps]
    c.intro = sub(c.intro)


def build_tasks(payload: dict[str, Any], cfg: dict[str, Any], seed: int, mode: str = "prediction_faithful",
                profile: dict[str, Any] | None = None, data_dir: Path | None = None) -> tuple[list[TaskV2], dict]:
    from exampredict.generator.v2 import style

    profile = profile or style.load(cfg["style"]["id"], int(cfg["style"]["version"]))[0]
    pl = plan(payload, cfg, mode)
    scenario = pl["scenario"]
    bp = cfg["blueprint"]
    specs = registry.TEMPLATES
    selections: dict[str, Any] = {}
    tasks: list[TaskV2] = []
    no = 0
    for fid, pts in pl["points"].items():
        fam = bp["families"][fid]
        cands = {t: s for t, s in specs.items() if s.family == fid and not s.supplemental}
        dom = dominant_fine(payload, fam["topics"], cfg)
        eligible = {t: s for t, s in cands.items() if dom is None or dom in s.fine_topics} or cands
        scored = {t: template_weight(payload, s, cfg, profile) for t, s in cands.items()}
        weights = {t: scored[t][0] for t in eligible}
        tid = _pick(weights, rng_for(seed, "v2-select", scenario, fid))
        alloc = payload["variant_output"]["blueprint_allocation"]
        need = [u for u in fam["topics"] if alloc.get(u, 0.0) >= float(cfg["coverage"]["min_topic_share"])]
        missing = [u for u in need if u not in specs[tid].topics]
        cover = {t: scored[t][0] for t, s in cands.items() if t != tid and set(missing) <= set(s.topics)}
        narrow = {t: w for t, w in cover.items() if set(specs[t].topics) <= set(missing)}
        cover = narrow or cover                     # prefer templates that add only the missing topics
        if missing and cover:
            # topic-coverage constraint: a second connected task for the uncovered topic(s)
            t2 = _pick(cover, rng_for(seed, "v2-topic", scenario, fid))
            lo, hi = specs[t2].points
            b2 = max(lo, min(hi, round(pts * sum(alloc[u] for u in missing) / pl["family_shares"][fid])))
            no += 1
            first = _gen(tid, seed, scenario, no, 0, pts - b2, cfg)
            no += 1
            group = [(tid, first, "primary", pts - b2), (t2, _gen(t2, seed, scenario, no, 1, b2, cfg),
                                                         "topic_coverage", b2)]
        else:
            no += 1
            first = _gen(tid, seed, scenario, no, 0, pts, cfg)
            group = [(tid, first, "primary", pts)]
            w1 = sum(p.weight for p in first.parts)
            others = {t: scored[t][0] for t in cands if t != tid}
            if pts / w1 > float(bp["max_points_per_weight"]) and others:
                t2 = _pick(others, rng_for(seed, "v2-second", scenario, fid))
                b2 = max(int(bp["min_task_points"]), pts - int(w1))
                no += 1
                group = [(tid, first, "primary", pts - b2), (t2, _gen(t2, seed, scenario, no, 1, b2, cfg), "second", b2)]
        selections[fid] = {"dominant_fine_topic": dom, "eligible": sorted(eligible), "topics_required": need,
                           "topics_missing_in_primary": missing,
                           "candidates": {t: round(scored[t][0], 6) for t in sorted(cands)},
                           "chosen": [g[0] for g in group], "roles": {g[0]: g[2] for g in group},
                           "reasons": {g[0]: scored[g[0]][1] for g in group}}
        for t, c, role, bud in group:
            tasks.append(TaskV2(0, fid, specs[t].title_de, c, pl["family_shares"][fid], role,
                                workload={"budget": bud}))
    # exam-level study-coverage constraint: proof / proof-critique parts
    need = int(cfg["coverage"]["min_proof_parts"])
    n_proof = sum(1 for t in tasks for p in t.parts if p.task_type in PROOF_TYPES)
    constraint = {"min_proof_parts": need, "present_before": n_proof, "added": None}
    if n_proof < need:
        hosts = [t for t in tasks if any(s.proof_oriented and s.family == t.family and not s.supplemental
                                         for s in specs.values())]
        if not hosts:
            raise GenerationError("no family offers a proof-oriented template for the proof constraint")
        host = max(hosts, key=lambda t: (t.workload["budget"], -tasks.index(t)))
        pcands = {t: s for t, s in specs.items() if s.proof_oriented and s.family == host.family and not s.supplemental}
        pw = {t: template_weight(payload, s, cfg, profile)[0] for t, s in pcands.items()}
        ptid = _pick(pw, rng_for(seed, "v2-proof", scenario, host.family))
        lo, hi = specs[ptid].points
        pbud = max(lo, min(hi, round(host.workload["budget"] * float(cfg["coverage"]["proof_budget_share"]))))
        idx = tasks.index(host)
        hb = host.workload["budget"] - pbud
        host_c = _gen(host.compound.template, seed, scenario, idx + 1, 0, hb, cfg)
        tasks[idx] = TaskV2(0, host.family, host.title, host_c, host.share, host.role, workload={"budget": hb})
        pc = _gen(ptid, seed, scenario, idx + 1, 2, pbud, cfg)
        tasks.insert(idx + 1, TaskV2(0, host.family, specs[ptid].title_de, pc, host.share, "proof_constraint",
                                     workload={"budget": pbud}))
        constraint["added"] = {"template": ptid, "family": host.family, "budget": pbud, "candidates": pw,
                               "reasons": template_weight(payload, specs[ptid], cfg, profile)[1]}
    # supplements (balanced / supplemental modes only)
    if pl["supplement_points"] > 0:
        scands = {t: s for t, s in specs.items() if s.supplemental}
        sw = {t: template_weight(payload, s, cfg, profile)[0] for t, s in scands.items()}
        n_sup = 1 if pl["supplement_points"] <= 12 else 2
        chosen, rng = [], rng_for(seed, "v2-supplement", scenario, mode)
        for _ in range(n_sup):
            t = _pick({k: v for k, v in sw.items() if k not in chosen}, rng)
            chosen.append(t)
        sp = allocate({t: 1.0 for t in chosen}, pl["supplement_points"], int(bp["min_task_points"]))
        for i, t in enumerate(chosen):
            c = _gen(t, seed, scenario, 90 + i, 3, sp[t], cfg)
            tasks.append(TaskV2(0, "X", specs[t].title_de + " (Ergänzung)", c, 0.0, "supplement", True,
                                {"budget": sp[t]}))
        selections["X"] = {"chosen": chosen, "candidates": sw,
                           "note": "Ergänzungsthemen ohne Allokation; nicht Teil der Prognose"}
    # points, labels, references, workload
    mpp = float(cfg["workload"]["minutes_per_point"])
    for i, t in enumerate(tasks, start=1):
        t.number = i
        _fit_points(t.compound, t.workload["budget"], int(bp["min_part_points"]))
        _finalise(t.compound)
        t.compound.selection = {"role": t.role, "family": t.family}
        t.workload.update({"reference_minutes": round(t.points * mpp, 1), "parts": len(t.parts),
                           "difficulty_rule": t.compound.difficulty, "proxies": t.compound.proxies,
                           "max_part_points": max(p.points for p in t.parts),
                           "flags": [f for f, ok in [("Teilaufgabe > 15 Punkte (historisches Maximum)",
                                                      max(p.points for p in t.parts) <= 15),
                                                     ("Aufgabe > 37 Punkte (historisches Maximum)", t.points <= 37),
                                                     ("mehr als 10 Teilaufgaben", len(t.parts) <= 10)] if not ok]})
    pl.update({"selection": selections, "proof_constraint": constraint, "style": cfg["style"],
               "selection_heuristic_version": cfg["selection"]["heuristic_version"],
               "lecture_notes": {"integrity": notes.integrity(payload, data_dir) if data_dir else None,
                                 "exam_hints_weight_0": notes.exam_hints(payload),
                                 "source": "payload lecture_notes.trace (deduplicated evidence groups); no note "
                                           "content read or copied"}})
    probs = exam_problems(tasks, cfg, scenario, pl, payload)
    if probs:
        raise GenerationError("exam-level validation failed: " + "; ".join(probs))
    return tasks, pl


def exam_problems(tasks: list[TaskV2], cfg: dict[str, Any], scenario: str, pl: dict[str, Any],
                  payload: dict[str, Any]) -> list[str]:
    probs = []
    bp = cfg["blueprint"]
    if [t.number for t in tasks] != list(range(1, len(tasks) + 1)):
        probs.append("task numbering is not 1..n")
    if sum(t.points for t in tasks) != int(cfg["exam"]["total_points"]):
        probs.append("task points do not add up to the total")
    fam_pts: dict[str, int] = {}
    for t in tasks:
        fam_pts[t.family] = fam_pts.get(t.family, 0) + t.points
        if t.points < int(bp["min_task_points"]) or not t.parts:
            probs.append(f"task {t.number}: below the minimum points or empty")
        if not t.compound.validation.get("ok"):
            probs.append(f"task {t.number}: compound not validated")
        for p in t.parts:
            if p.points < 1 or not (p.answer and p.steps and p.label):
                probs.append(f"task {t.number} {p.key}: points/answer/steps/label incomplete")
            if REF.search(p.text + p.answer + " ".join(p.steps)):
                probs.append(f"task {t.number} {p.key}: unresolved reference")
        probs += scope_problems(t.compound, scenario, cfg)
        if t.supplemental and pl["mode"] == "prediction_faithful":
            probs.append(f"task {t.number}: supplement in prediction_faithful mode")
    for fid, pts in pl["points"].items():
        if fam_pts.get(fid) != pts:
            probs.append(f"family {fid}: points {fam_pts.get(fid)} differ from the plan {pts}")
    for fid, sel in pl["selection"].items():
        dom = sel.get("dominant_fine_topic")
        if dom and not any(dom in registry.TEMPLATES[t].fine_topics for t in sel["chosen"]):
            probs.append(f"family {fid}: dominant fine topic {dom} not covered")
    for fid, sel in pl["selection"].items():
        got = {u for t in sel["chosen"] for u in registry.TEMPLATES[t].topics}
        if set(sel.get("topics_required", [])) - got:
            probs.append(f"family {fid}: required topics {sorted(set(sel['topics_required']) - got)} not covered")
    if sum(1 for t in tasks for p in t.parts if p.task_type in PROOF_TYPES) < int(cfg["coverage"]["min_proof_parts"]):
        probs.append("proof constraint not met")
    texts = [p.text for t in tasks for p in t.parts if "@@" not in p.text]
    intros = [t.compound.intro for t in tasks]
    if len(set(intros)) != len(intros):
        probs.append("duplicate task settings")
    if len([x for x in texts if texts.count(x) > 1 and len(x) > 60]) > 0:
        probs.append("duplicate sub-task text")
    if pl["scenario"] != payload["scenario"]["id"]:
        probs.append("scenario mismatch")
    return probs
