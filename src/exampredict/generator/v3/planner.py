"""Exam planner of generator v3 (Phase 7.5 §16): page roles, topic-level budget reconciliation over ALL graded
items (page-2 parts, true/false statements, proof critique), evidence-weighted choices with counterfactual
records, and assembly of the six main tasks.

Budget: targets = frozen blueprint_allocation x total points. A plan fixes the page-2 grammar classes, their
optional parts and part points, the topics of the six statements and the proof-claim topic. Search: exhaustive
over class sets x optional parts x proof topic; per combination a greedy convex fill (page-2 points and statement
topics alternately, 4 rounds). Feasible = every topic within max(3, ceil(0.2 target)) and TVD <= 8. Eligible =
feasible plans with sum|dev| <= best + slack; one is drawn (seeded) with probability ~ product of class evidence
weights. Infeasible scenario -> GenerationError (the frozen prediction is never altered)."""
from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import PROJECT_ROOT
from exampredict.generator.v3 import checks, compact, proofs, statements
from exampredict.generator.v3.evidence import Evidence, class_prior, historical_prior
from exampredict.generator.v3.model import GenerationError, Item, MainTask, rng_for
from exampredict.generator.v3.originality import Originality
from exampredict.generator.v3.profile import Profile

CONFIG = PROJECT_ROOT / "config" / "generator" / "generator_v3.yaml"
CONFIG_V31 = PROJECT_ROOT / "config" / "generator" / "generator_v3_1.yaml"   # Phase 7.6 (instructor formats)
SLOT_ORDER = ["poly", "function", "structure", "euclid", "la"]
CLASS_OF = {"poly_division_zp": "poly", "function_finite_map": "function", "function_mod_formula": "function",
            "structure_operation": "structure", "euclid_congruence": "euclid", "vector_space_intro": "la"}
TF_INSTRUCTION = (r"Kennzeichnen Sie jede Aussage als wahr oder falsch. Erläutern Sie Ihre Wahl in ein bis "
                  r"zwei Sätzen. Eine passende Definition, ein Satz oder ein Gegenbeispiel kann als Begründung dienen.")
PROOF_INSTRUCTION = (r"Gegeben sind die folgende Behauptung und ein Beweisvorschlag, der aus den Schritten "
                     r"\mbox{i.\ bis {last}.} in der angegebenen Reihenfolge besteht.")
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
PROOF_A = r"Welche der Schritte sind für sich genommen korrekt? Die Angabe der Schrittnummern genügt."
PROOF_B = (r"Berichtigen Sie den Beweis. Sie können dazu die Kopie der Schritte unten abändern oder einen "
           r"vollständigen Beweis auf einem separaten Blatt aufschreiben.")


def load_config(path: Path | None = None) -> tuple[dict[str, Any], str]:
    data = (path or CONFIG).read_bytes()
    cfg = yaml.safe_load(data.decode("utf-8"))
    if cfg.get("generator_version") != 3:
        raise GenerationError("generator_v3.yaml: generator_version must be 3")
    return cfg, hashlib.sha256(data).hexdigest()


def load_yaml(rel: str) -> tuple[dict[str, Any], str]:
    data = (PROJECT_ROOT / rel).read_bytes()
    return yaml.safe_load(data.decode("utf-8")), hashlib.sha256(data).hexdigest()


def targets(payload: dict[str, Any], total: int) -> dict[str, float]:
    alloc = payload["variant_output"]["blueprint_allocation"]
    return {t: round(s * total, 4) for t, s in sorted(alloc.items()) if s > 0}


def tolerance(target: float, pol: dict[str, Any]) -> int:
    return max(int(pol["per_topic_abs_min"]), math.ceil(pol["per_topic_rel"] * target - 1e-9))


# =============================================================================================== chooser
class Chooser:
    """Evidence-weighted seeded choice. One uniform number per decision; the same number is replayed with the
    counterfactual weights (notes removed / exercises removed) to separate probability changes from realized
    changes (local counterfactual: later decisions are not re-simulated)."""

    def __init__(self, payload: dict[str, Any], policy: dict[str, Any], registry: dict[str, Any]):
        self.ev = {"full": Evidence(payload, policy, registry),
                   "no_notes": Evidence(payload, policy, registry, drop=["notes"]),
                   "no_exercises": Evidence(payload, policy, registry, drop=["exercise"])}
        self.log: list[dict[str, Any]] = []

    @staticmethod
    def _pick(p: dict[str, float], u: float) -> str:
        acc = 0.0
        keys = sorted(p)
        for k in keys:
            acc += p[k]
            if u < acc:
                return k
        return keys[-1]

    def choose(self, key: str, options: dict[str, tuple[list[str], float]], rng: Any,
               uniform: bool = False) -> str:
        weights = {name: ({k: 1.0 for k in options} if uniform else
                          {k: ev.weight(ms, prior) for k, (ms, prior) in options.items()})
                   for name, ev in self.ev.items()}
        meta = {k: {"methods": ms, "prior": round(prior, 4)} | (
            {} if uniform else {f"index_{n}": round(ev.candidate_index(ms), 4) for n, ev in self.ev.items()})
            for k, (ms, prior) in options.items()}
        return self.choose_weighted(key, weights, rng, meta, uniform)

    def choose_weighted(self, key: str, weights: dict[str, dict[str, float]], rng: Any,
                        meta: dict[str, dict[str, Any]] | None = None, uniform: bool = False) -> str:
        u = rng.random()
        rec: dict[str, Any] = {"decision": key, "uniform": uniform, "u": round(u, 6), "options": {}}
        picks = {}
        for name in self.ev:
            w = weights[name]
            tot = sum(w.values())
            p = {k: v / tot for k, v in w.items()}
            picks[name] = self._pick(p, u)
            for k in w:
                o = rec["options"].setdefault(k, dict((meta or {}).get(k, {})))
                o[f"p_{name}"] = round(p[k], 4)
        rec["selected"] = picks["full"]
        rec["selected_without_notes"] = picks["no_notes"]
        rec["selected_without_exercises"] = picks["no_exercises"]
        rec["max_abs_delta_notes"] = round(max(abs(o["p_full"] - o["p_no_notes"]) for o in rec["options"].values()), 4)
        rec["max_abs_delta_exercises"] = round(max(abs(o["p_full"] - o["p_no_exercises"])
                                                   for o in rec["options"].values()), 4)
        self.log.append(rec)
        return picks["full"]


class Ctx:
    """Context handed to the grammar builders."""

    def __init__(self, chooser: Chooser, originality: Originality, max_redraws: int, prefix: str):
        self.chooser, self.orig, self.max_redraws, self.prefix = chooser, originality, max_redraws, prefix
        self.attempts = 1

    def choose_method(self, key: str, methods: list[str], rng: Any) -> str:
        return self.chooser.choose(f"{self.prefix}.{key}", {m: ([m], 1.0) for m in methods}, rng)

    def choose_option(self, key: str, options: dict[str, list[str]], rng: Any, uniform: bool = False) -> str:
        return self.chooser.choose(f"{self.prefix}.{key}", {k: (v, 1.0) for k, v in options.items()}, rng, uniform)

    def reused(self, kind: str, *values: Any) -> bool:
        return self.orig.reused(kind, *values)


# =============================================================================================== plans
@dataclass
class PartSpec:
    cls: str
    index: int
    topic: str
    lo: int
    default: int
    hi: int
    optional: bool


@dataclass
class Plan:
    classes: list[str]
    optional_on: dict[str, bool]
    proof_topic: str
    part_points: dict[str, list[int | None]]           # class -> points per part index (None = part not used)
    tf_topics: list[str]
    realized: dict[str, int]
    deviation: dict[str, float]
    abs_dev: float
    tvd: float
    feasible: bool
    violations: list[str] = field(default_factory=list)
    weight: float = 0.0

    def key(self) -> tuple:
        return (round(self.abs_dev, 6), self.classes, sorted(self.optional_on.items()), self.proof_topic)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def class_specs(grammars: dict[str, Any]) -> dict[str, list[PartSpec]]:
    out: dict[str, list[PartSpec]] = {}
    for gid, g in grammars.items():
        cls = CLASS_OF[gid]
        specs = [PartSpec(cls, i, p["topic"], *p["points"], bool(p.get("optional"))) for i, p in enumerate(g["parts"])]
        if cls in out:
            prev = [(s.topic, s.lo, s.default, s.hi, s.optional) for s in out[cls]]
            if prev != [(s.topic, s.lo, s.default, s.hi, s.optional) for s in specs]:
                raise GenerationError(f"grammars of class {cls!r} have different part profiles")
        out[cls] = specs
    return out


def _fit(specs: list[PartSpec], fixed: dict[str, float], tgt: dict[str, float], p2_total: int,
         tf_n: int, tf_pts: int, tf_topics_ok: list[str], tf_max: int) -> tuple[list[int], list[str]] | None:
    lo = sum(s.lo for s in specs)
    if not lo <= p2_total <= sum(s.hi for s in specs):
        return None
    pts = [s.lo for s in specs]
    tf: list[str] = []
    for _ in range(4):
        cur = dict(fixed)
        for s, v in zip(specs, pts):
            cur[s.topic] = cur.get(s.topic, 0) + v
        tf = []
        for _ in range(tf_n):
            cands = [t for t in tf_topics_ok if tf.count(t) < tf_max]
            best = max(cands, key=lambda t: (tgt.get(t, 0) - cur.get(t, 0), -tf_topics_ok.index(t)))
            tf.append(best)
            cur[best] = cur.get(best, 0) + tf_pts
        base = dict(fixed)
        for t in tf:
            base[t] = base.get(t, 0) + tf_pts
        new = [s.lo for s in specs]
        for s, v in zip(specs, new):
            base[s.topic] = base.get(s.topic, 0) + v
        for _ in range(p2_total - lo):
            idx = [i for i, s in enumerate(specs) if new[i] < s.hi]
            i = max(idx, key=lambda i: (tgt.get(specs[i].topic, 0) - base.get(specs[i].topic, 0),
                                        specs[i].default - new[i], -i))
            new[i] += 1
            base[specs[i].topic] += 1
        if new == pts:
            break
        pts = new
    return pts, tf


def enumerate_plans(tgt: dict[str, float], scenario: str, cfg: dict[str, Any], grammars: dict[str, Any],
                    claims: list[dict[str, Any]], profile: Profile, tf_families: list[dict[str, Any]]) -> list[Plan]:
    total = int(cfg["exam"]["total_points"])
    tf_n = int(profile.get("true_false.statements"))
    tf_pts = int(profile.get("true_false.points_per_statement"))
    proof_pts = int(profile.get("proof_critique.points.evaluate")) + int(profile.get("proof_critique.points.correct"))
    p2_total = total - tf_n * tf_pts - proof_pts
    pol = cfg["budget"]["tolerance"]
    specs_by = class_specs({g: v for g, v in grammars.items() if scenario in v["scenarios"]})
    avail = [c for c in SLOT_ORDER if c in specs_by and all(tgt.get(s.topic, 0) > 0 for s in specs_by[c] if not s.optional)]
    n_p2 = next(p["tasks"] for p in profile.get("pages") if p["role"] == "compact_tasks")
    tf_ok = [t for t in sorted(tgt) if t in {s["topic"] for s in tf_families}
             and (t != "LA" or scenario == "la_covered_only")]
    proof_topics = sorted({c["topic"] for c in claims if tgt.get(c["topic"], 0) > 0})
    plans = []
    for classes in itertools.combinations(avail, n_p2):
        opts = [(c, s.index) for c in classes for s in specs_by[c] if s.optional and tgt.get(s.topic, 0) > 0]
        for mask in itertools.product([False, True], repeat=len(opts)):
            on = {f"{c}.{i}": m for (c, i), m in zip(opts, mask)}
            specs = [s for c in classes for s in specs_by[c] if not s.optional or on.get(f"{c}.{s.index}")]
            for pt in proof_topics:
                fixed = {pt: float(proof_pts)}
                res = _fit(specs, fixed, tgt, p2_total, tf_n, tf_pts, tf_ok, int(cfg["budget"]["planner"]["tf_max_per_topic"]))
                if res is None:
                    continue
                pts, tf = res
                realized: dict[str, int] = {pt: proof_pts}
                for t in tf:
                    realized[t] = realized.get(t, 0) + tf_pts
                part_points: dict[str, list[int | None]] = {c: [None] * len(specs_by[c]) for c in classes}
                for s, v in zip(specs, pts):
                    realized[s.topic] = realized.get(s.topic, 0) + v
                    part_points[s.cls][s.index] = v
                topics = sorted(set(tgt) | set(realized))
                dev = {t: round(realized.get(t, 0) - tgt.get(t, 0.0), 4) for t in topics}
                absd = sum(abs(v) for v in dev.values())
                viol = [f"{t}: |{dev[t]:+.2f}| > {tolerance(tgt.get(t, 0), pol)}" for t in topics
                        if abs(dev[t]) > tolerance(tgt.get(t, 0), pol) + 1e-9]
                viol += [f"{t}: points for a topic without allocation" for t in topics
                         if tgt.get(t, 0) == 0 and realized.get(t, 0)]
                if len(set(tf)) < int(cfg["budget"]["planner"]["tf_min_distinct_topics"]):
                    viol.append("too few distinct statement topics")
                if 0.5 * absd > float(pol["aggregate_tvd_points"]) + 1e-9:
                    viol.append(f"TVD {0.5 * absd:.2f} > {pol['aggregate_tvd_points']}")
                plans.append(Plan(list(classes), on, pt, part_points, tf, realized, dev, round(absd, 4),
                                  round(0.5 * absd, 4), not viol, viol))
    return sorted(plans, key=Plan.key)


# =============================================================================================== assembly
def _grammar_options(cls: str, plan: Plan, grammars: dict[str, Any], scenario: str,
                     policy: dict[str, Any]) -> dict[str, tuple[list[str], float]]:
    out = {}
    for gid, g in grammars.items():
        if CLASS_OF[gid] != cls or scenario not in g["scenarios"]:
            continue
        ms = [m for i, p in enumerate(g["parts"]) if plan.part_points[cls][i] is not None for m in p["methods"]]
        out[gid] = (ms, historical_prior(g, policy))
    return out


def assemble(payload: dict[str, Any], cfg: dict[str, Any], scenario: str, seed: int,
             profile: Profile) -> tuple[list[MainTask], dict[str, Any]]:
    reg, reg_sha = load_yaml(cfg["registries"]["grammars"])
    methods_reg, methods_sha = load_yaml(cfg["registries"]["methods"])
    grammars = reg["grammars"]
    if payload["scenario"]["id"] != scenario:
        raise GenerationError("payload scenario mismatch")
    total = int(cfg["exam"]["total_points"])
    tgt = targets(payload, total)
    if scenario == "la_excluded" and tgt.get("LA"):
        raise GenerationError("LA allocation in la_excluded")
    policy = cfg["evidence"]
    chooser = Chooser(payload, policy, methods_reg)
    orig = Originality(PROJECT_ROOT / cfg["registries"]["originality"])
    claims = list(reg["proof_critique"]["claims"])
    plans = enumerate_plans(tgt, scenario, cfg, grammars, claims, profile, reg["true_false"]["statements"])
    feasible = [p for p in plans if p.feasible]
    if not feasible:
        best = plans[0] if plans else None
        raise GenerationError("no plan satisfies the declared topic tolerance"
                              + (f"; best plan violations: {best.violations}" if best else ""))
    slack = float(cfg["budget"]["planner"]["near_optimal_slack_points"])
    eligible = [p for p in feasible if p.abs_dev <= feasible[0].abs_dev + slack + 1e-9]
    weights: dict[str, dict[str, float]] = {name: {} for name in chooser.ev}
    meta: dict[str, dict[str, Any]] = {}
    for i, p in enumerate(eligible):
        k = f"plan{i:02d}"
        meta[k] = {"classes": p.classes, "abs_dev": p.abs_dev, "proof_topic": p.proof_topic}
        for name, ev in chooser.ev.items():
            w = 1.0
            for c in p.classes:          # class weight = class prior x (floor + (1-floor) x mean grammar index)
                go = _grammar_options(c, p, grammars, scenario, policy)
                idx = sum(ev.candidate_index(ms) for ms, _ in go.values()) / len(go)
                cp = class_prior([grammars[g] for g in go], policy)
                w *= cp * (float(policy["floor"]) + (1.0 - float(policy["floor"])) * idx)
            weights[name][k] = w
    plan_key = chooser.choose_weighted("plan", weights, rng_for(seed, "v3", scenario, "plan"), meta)
    plan = eligible[int(plan_key[4:])]
    for i, p in enumerate(eligible):
        p.weight = round(weights["full"][f"plan{i:02d}"], 6)
    max_redraws = int(cfg["originality"]["max_redraws"])
    tasks: list[MainTask] = []
    used_methods: set[str] = set()
    for c in plan.classes:
        go = _grammar_options(c, plan, grammars, scenario, policy)
        gid = chooser.choose(f"grammar.{c}", go, rng_for(seed, "v3", scenario, "grammar", c)) if len(go) > 1 \
            else next(iter(go))
        g = grammars[gid]
        part_plan = {p["id"]: plan.part_points[c][i] for i, p in enumerate(g["parts"])
                     if plan.part_points[c][i] is not None}
        ctx = Ctx(chooser, orig, max_redraws, gid)
        t = compact.BUILDERS[gid](rng_for(seed, "v3", scenario, "task", gid), part_plan, ctx)
        t.attempts = ctx.attempts
        for it in t.items:
            used_methods.update(it.methods)
        tasks.append(t)
    # ------------------------------------------------------------------------------- true/false page
    fam_by_topic: dict[str, list[dict[str, Any]]] = {}
    for s in reg["true_false"]["statements"]:
        if s["topic"] == "LA" and scenario != "la_covered_only":
            continue
        fam_by_topic.setdefault(s["topic"], []).append(s)
    conflicts = [set(c) for c in reg["true_false"].get("conflicts") or []]
    chosen: list[dict[str, Any]] = []
    rng_tf = rng_for(seed, "v3", scenario, "true_false")
    for slot, topic in enumerate(sorted(plan.tf_topics)):
        def ok(s: dict[str, Any]) -> bool:
            taken = {c["id"] for c in chosen}
            if s["id"] in taken or any(set(s["methods"]) & set(c["methods"]) for c in chosen):
                return False
            return not any(s["id"] in cf and cf & taken for cf in conflicts)
        cands = [s for s in fam_by_topic.get(topic, []) if ok(s)]
        fresh = [s for s in cands if not set(s["methods"]) & used_methods]
        cands = fresh or cands
        if not cands:
            raise GenerationError(f"no admissible statement family for topic {topic}")
        pick = chooser.choose(f"statement.{slot}.{topic}", {s["id"]: (s["methods"], 1.0) for s in cands}, rng_tf)
        chosen.append(next(s for s in cands if s["id"] == pick))
    order = list(range(len(chosen)))
    rng_tf.shuffle(order)
    chosen = [chosen[i] for i in order]
    tfp = cfg["true_false"]
    vectors = [v for v in itertools.product([True, False], repeat=len(chosen))
               if tfp["min_true"] <= sum(v) <= tfp["max_true"]
               and not (tfp["forbid_strict_alternation"] and all(v[i] != v[i + 1] for i in range(len(v) - 1)))]
    truth = vectors[rng_tf.randrange(len(vectors))]
    tf_pts = int(profile.get("true_false.points_per_statement"))
    items = []
    for lab, s, tv in zip("abcdefgh", chosen, truth):
        st = statements.FAMILIES[s["id"]](rng_for(seed, "v3", scenario, "statement", s["id"]), tv)
        items.append(Item(label=lab, text=st["text"], answer=st["justification"], points=tf_pts, topic=s["topic"],
                          methods=list(s["methods"]), marking=[("korrekt angekreuzt", 1),
                                                               ("tragfähige Begründung bzw. Gegenbeispiel", tf_pts - 1)],
                          verification="computed", checks=[f"truth value by {s['check']}"],
                          data={"family": s["id"], "params": st["data"], "truth": tv}))
    tasks.append(MainTask(number=0, role="true_false", grammar="true_false", title=reg["true_false"]["title"],
                          intro=TF_INSTRUCTION, items=items, data={"truth_vector": list(truth)}))
    # ------------------------------------------------------------------------------- proof page
    cands = [c for c in claims if c["topic"] == plan.proof_topic]
    cid = chooser.choose("proof.claim", {c["id"]: (c["methods"], 1.0) for c in cands},
                         rng_for(seed, "v3", scenario, "proof")) if len(cands) > 1 else cands[0]["id"]
    claim = next(c for c in claims if c["id"] == cid)
    pdata = proofs.build(cid, rng_for(seed, "v3", scenario, "proof", cid))
    n_steps = len(pdata["steps"])
    if not int(profile.get("proof_critique.steps_min")) <= n_steps <= int(profile.get("proof_critique.steps_max")):
        raise GenerationError("proof step count outside the profile range")
    nd = sum(not s["valid"] for s in pdata["steps"])
    if not cfg["proof"]["defects_min"] <= nd <= cfg["proof"]["defects_max"]:
        raise GenerationError(f"proof script has {nd} defects (policy {cfg['proof']['defects_min']}-"
                              f"{cfg['proof']['defects_max']})")
    ev_p, cor_p = int(profile.get("proof_critique.points.evaluate")), int(profile.get("proof_critique.points.correct"))
    ok_steps = [s for s in pdata["steps"] if s["valid"]]
    bad_steps = [s for s in pdata["steps"] if not s["valid"]]
    pos = {s["id"]: ROMAN[i] for i, s in enumerate(pdata["steps"])}
    spec = proofs.CLAIMS[cid](pdata["params"])
    ans_a = (r"Einzeln betrachtet korrekt: " + ", ".join(pos[s["id"]] + "." for s in ok_steps)
             + r" Fehlerhaft: " + ", ".join(pos[s["id"]] + "." for s in bad_steps)
             + r"\begin{itemize}" + "".join(rf"\item[{pos[s['id']]}.] {s['reason']}" for s in bad_steps)
             + r"\end{itemize}")
    ans_b = (r"Korrigierter Beweis: \begin{enumerate}[label=\roman*.,align=right,leftmargin=3.2em]"
             + "".join(rf"\item {spec['steps'][sid][0]}" for sid in spec["correct"]) + r"\end{enumerate}")
    overall = 2 if len(bad_steps) > 1 else 3          # practice marking guide: repairs + coherent whole proof
    per = (cor_p - overall) // len(bad_steps)
    mark_b = [(f"Schritt {pos[s['id']]}. korrekt berichtigt", per) for s in bad_steps]
    mark_b.append(("Folgeschritte angepasst, schlüssiger Gesamtbeweis", cor_p - per * len(bad_steps)))
    items = [Item(label="a", text=PROOF_A, answer=ans_a, points=ev_p, topic=claim["topic"],
                  methods=list(claim["methods"]) + ["assess.proof_critique"],
                  marking=[(f"alle {n_steps} Schritte richtig beurteilt; je falsch beurteiltem Schritt 1 Punkt Abzug "
                            "(mindestens 0)", ev_p)],
                  verification="computed", checks=["step labels by finite-domain counterexample search"]),
             Item(label="b", text=PROOF_B, answer=ans_b, points=cor_p, topic=claim["topic"],
                  methods=list(claim["methods"]) + ["assess.proof_critique"], marking=mark_b,
                  verification="template", checks=["corrected steps valid by finite-domain search; text is template"])]
    tasks.append(MainTask(number=0, role="proof_critique", grammar="proof_critique", title=reg["proof_critique"]["title"],
                          intro=PROOF_INSTRUCTION.replace("{last}", ROMAN[n_steps - 1]), items=items,
                          data={"proof": pdata, "claim_topic": claim["topic"], "claim_methods": claim["methods"]}))
    for i, t in enumerate(tasks, 1):
        t.number = i
    max_chars = int(profile.get("heading.max_topic_chars"))
    long = [t.title for t in tasks if len(t.title) > max_chars]
    if long:
        raise GenerationError(f"heading topics longer than {max_chars} characters: {long}")
    for t in tasks:
        t.validation = {"problems": checks.validate_task(t)}
        t.validation["ok"] = not t.validation["problems"]
    record = {"targets": tgt, "plan": plan.to_dict(), "page_plan": page_roles(tasks, profile),
              "eligible_plans": [p.to_dict() for p in eligible], "feasible_plans": len(feasible),
              "enumerated_plans": len(plans), "best_abs_dev": feasible[0].abs_dev,
              "decisions": chooser.log, "originality_hits": orig.hits,
              "registries": {"grammars": reg_sha, "methods": methods_sha, "originality_version": orig.version},
              "evidence": {m: chooser.ev["full"].components(m) | {"index": round(chooser.ev["full"].index(m), 4),
                                                                   "index_without_notes":
                                                                       round(chooser.ev["no_notes"].index(m), 4),
                                                                   "index_without_exercises":
                                                                       round(chooser.ev["no_exercises"].index(m), 4)}
                           for m in sorted({m for t in tasks for it in t.items for m in it.methods})}}
    return tasks, record


def page_roles(tasks: list[MainTask], profile: Profile) -> list[dict[str, Any]]:
    """Explicit page plan from the style profile: tasks are assigned to the profile's page roles in print order;
    a task whose role differs from its page role, or a wrong number of main tasks, is an error."""
    n = int(profile.get("main_tasks"))
    if len(tasks) != n:
        raise GenerationError(f"{len(tasks)} main tasks, the style profile requires {n}")
    out, k = [], 0
    for i, p in enumerate(profile.get("pages"), 1):
        ts = tasks[k:k + int(p["tasks"])]
        k += int(p["tasks"])
        if len(ts) != int(p["tasks"]) or any(t.role != p["role"] for t in ts):
            raise GenerationError(f"page {i} ({p['role']}) does not receive {p['tasks']} task(s) of that role")
        out.append({"page": i, "role": p["role"], "tasks": [t.number for t in ts]})
    return out
