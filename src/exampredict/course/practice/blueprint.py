"""Practice-exam blueprints: plan a set of mutually disjoint exams over the scoped practice target and freeze
each blueprint (immutable, content-addressed) before any instance is generated.

A blueprint is a practice design, never a forecast. Planning is deterministic: every family set that meets
the design settings (task count, point scaling, required family groups) is scored by the total-variation
distance (TVD) between its topic-point distribution and the relative-emphasis shares of the primary view;
the exams of a set are chosen jointly (minimise the worst exam's TVD, then the TVD of all exams together),
so no exam is left with the remainder. The other view is planned the same way and reported (ablation).
Seeds are declared in the design settings and copied into the frozen blueprint; the seed rule is fixed in
advance (the first declared seed whose instance passes every gate), so seeds are never chosen by output.
"""
from __future__ import annotations

import itertools
import re
import subprocess
from pathlib import Path
from typing import Any

from exampredict.capabilities.families import FAMILIES
from exampredict.course.registry import CourseContext
from exampredict.course.store import StoreError, Workspace, semantic_hash, sha256_file, utcnow

DESIGN_SCHEMA = ("pye_practice_design", 1)
BLUEPRINT_SCHEMA = ("pye_practice_blueprint", 1)
PLAN_SCHEMA = ("pye_practice_plan", 1)
SEED_RULE = "first declared seed whose instance passes all validators, originality and layout gates; failures recorded"
_DESIGN = re.compile(r"^design_v(\d+)\.yaml$")


class BlueprintError(StoreError):
    pass


def latest_design(ctx: CourseContext) -> tuple[dict[str, Any], Path]:
    d = ctx.sub("practice", "design")
    files = sorted(((int(m.group(1)), p) for p in (d.glob("design_v*.yaml") if d.exists() else [])
                    if (m := _DESIGN.match(p.name))), key=lambda x: x[0])
    if not files:
        raise BlueprintError("no design settings (practice/design/design_v<k>.yaml)")
    raw = Workspace.read_yaml(files[-1][1])
    errs = validate_design(raw)
    if errs:
        raise BlueprintError("; ".join(errs))
    return raw, files[-1][1]


def design_by_file(ctx: CourseContext, name: str, sha256: str) -> tuple[dict[str, Any], Path]:
    """The design a plan was made with (by file name), verified against the recorded checksum."""
    if not _DESIGN.match(name or ""):
        raise BlueprintError("invalid design file name")
    p = ctx.sub("practice", "design", name)
    if not p.is_file() or sha256_file(p) != sha256:
        raise BlueprintError("design settings changed since the plan was made")
    raw = Workspace.read_yaml(p)
    errs = validate_design(raw)
    if errs:
        raise BlueprintError("; ".join(errs))
    return raw, p


def design_by_sha(ctx: CourseContext, sha256: str) -> tuple[dict[str, Any], Path]:
    """The design file whose checksum a blueprint recorded (any version, not only the latest)."""
    d = ctx.sub("practice", "design")
    for p in sorted(d.glob("design_v*.yaml")) if d.exists() else []:
        if _DESIGN.match(p.name) and sha256_file(p) == sha256:
            return design_by_file(ctx, p.name, sha256)
    raise BlueprintError("design settings changed since the freeze")


_CORPUS = re.compile(r"^corpus_v(\d+)\.yaml$")


def corpus_path(ctx: CourseContext, design: dict[str, Any]) -> Path:
    """Originality corpus named by the design (default ``corpus_v1.yaml``)."""
    name = design.get("corpus", "corpus_v1.yaml")
    if not _CORPUS.match(name):
        raise BlueprintError("invalid corpus file name")
    return ctx.sub("practice", "originality", name)


def history_input(ctx: CourseContext, design: dict[str, Any]) -> dict[str, Any] | None:
    """The frozen history profile a design names (checksum-verified), or None."""
    h = design.get("history_profile")
    if not h:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", h.get("file") or ""):
        raise BlueprintError("invalid history profile file name")
    p = ctx.sub("practice", "inputs", h["file"])
    if not p.is_file() or sha256_file(p) != h.get("sha256"):
        raise BlueprintError("history profile missing or changed (checksum differs)")
    raw = Workspace.read_json(p)
    return {"profile": raw["profile"], "weight": h["weight"], "file": h["file"], "sha256": h["sha256"],
            "label": raw.get("label"), "basis": raw.get("basis")}


def validate_design(d: dict[str, Any]) -> list[str]:
    errs = []
    if (d.get("schema"), d.get("version")) != DESIGN_SCHEMA:
        return [f"expected {DESIGN_SCHEMA[0]} v{DESIGN_SCHEMA[1]}"]
    if not isinstance(d.get("total_points"), int) or d["total_points"] <= 0:
        errs.append("total_points must be a positive integer")
    if d.get("is_exam_fact") is not False:
        errs.append("is_exam_fact must be false (design settings are never exam facts)")
    for g in d.get("required_groups") or []:
        if not set(g) <= set(FAMILIES):
            errs.append(f"unknown family in required group {g}")
    for f in d.get("families") or []:
        if f not in FAMILIES:
            errs.append(f"unknown family {f}")
    seeds = d.get("seeds") or {}
    if len(seeds) != d.get("exams"):
        errs.append("one declared seed list per exam is required")
    for k, v in seeds.items():
        if not v or not all(isinstance(s, int) for s in v):
            errs.append(f"seeds for {k} must be a non-empty list of integers")
    if d.get("primary_view") not in ("notes", "baseline", "history"):
        errs.append("primary_view must be notes, baseline or history")
    h = d.get("history_profile")
    if h is not None:
        if not isinstance(h, dict) or not h.get("file") or not h.get("sha256") or \
                not isinstance(h.get("weight"), (int, float)) or not 0 <= h["weight"] <= 1:
            errs.append("history_profile needs file, sha256 and a weight in [0, 1]")
    if d.get("primary_view") == "history" and h is None:
        errs.append("primary_view history needs a history_profile")
    if "corpus" in d and not _CORPUS.match(str(d["corpus"])):
        errs.append("corpus must name practice/originality/corpus_v<k>.yaml")
    if d.get("layout", "booklet") not in ("booklet", "compact"):
        errs.append("layout must be booklet or compact")
    nums = d.get("exam_numbers")
    if nums is not None and (set(nums) != set(seeds) or not all(isinstance(v, int) and v > 0 for v in nums.values())
                             or len(set(nums.values())) != len(nums)):
        errs.append("exam_numbers must give a distinct positive display number for every exam key")
    return errs


def method_points(family: str) -> dict[str, int]:
    return dict(FAMILIES[family].method_points)


def topic_points(plan: dict[str, int], method_topics: dict[str, str]) -> dict[str, float]:
    tp: dict[str, float] = {}
    for fam, pts in plan.items():
        mp = method_points(fam)
        tot = sum(mp.values())
        for m, v in mp.items():
            t = method_topics[m]
            tp[t] = tp.get(t, 0.0) + pts * v / tot
    return tp


def tvd(tp: dict[str, float], target: dict[str, float]) -> float:
    s = sum(tp.values()) or 1.0
    keys = set(target) | set(tp)
    return 0.5 * sum(abs(tp.get(t, 0.0) / s - target.get(t, 0.0)) for t in keys)


def _integer_points(fams: tuple[str, ...], total: int) -> dict[str, int]:
    d = {f: FAMILIES[f].default_points for f in fams}
    s = sum(d.values())
    raw = {f: v * total / s for f, v in d.items()}
    out = {f: int(v) for f, v in raw.items()}
    for f in sorted(raw, key=lambda f: (-(raw[f] - int(raw[f])), f))[: total - sum(out.values())]:
        out[f] += 1
    return out


def candidate_plans(design: dict[str, Any], exclude: set[str] = frozenset()) -> list[dict[str, int]]:
    fams = sorted(f for f in (design.get("families") or FAMILIES) if f not in exclude)
    lo, hi = design["tasks"]["min"], design["tasks"]["max"]
    smin, smax = design["point_scaling"]["min"], design["point_scaling"]["max"]
    total = design["total_points"]
    out = []
    for k in range(lo, hi + 1):
        for sub in itertools.combinations(fams, k):
            if not all(set(sub) & set(g) for g in design.get("required_groups") or []):
                continue
            s = sum(FAMILIES[f].default_points for f in sub)
            if not smin <= total / s <= smax:
                continue
            out.append(_integer_points(sub, total))
    return out


def plan_exams(design: dict[str, Any], target: dict[str, float], method_topics: dict[str, str]) -> dict[str, Any]:
    plans = candidate_plans(design)
    if not plans:
        raise BlueprintError("no family set satisfies the design settings")
    scored = [(p, topic_points(p, method_topics)) for p in plans]
    n = design["exams"]
    best = None
    if n == 1:
        for p, tp in scored:
            key = (round(tvd(tp, target), 9), len(p), tuple(sorted(p)))
            if best is None or key < best[0]:
                best = (key, [p])
    elif n == 2:
        own = [round(tvd(tp, target), 9) for _, tp in scored]
        for i, j in itertools.combinations(range(len(scored)), 2):
            a, ta = scored[i]
            b, tb = scored[j]
            if not design.get("family_reuse_across_exams", False) and set(a) & set(b):
                continue
            comb = {t: ta.get(t, 0.0) + tb.get(t, 0.0) for t in set(ta) | set(tb)}
            key = (max(own[i], own[j]), round(tvd(comb, target), 9), tuple(sorted(a)), tuple(sorted(b)))
            if best is None or key < best[0]:
                best = (key, [a, b])
    else:
        raise BlueprintError("planning supports one or two exams")
    assert best is not None
    ref = design.get("reference_tasks")
    exams = sorted(best[1], key=lambda p: (abs(len(p) - ref) if ref else 0, tvd(topic_points(p, method_topics), target),
                                           tuple(sorted(p))))
    out = []
    for p in exams:
        tp = topic_points(p, method_topics)
        s = sum(tp.values())
        out.append({"families": [{"family": f, "points": p[f], "version": FAMILIES[f].version,
                                  "level": FAMILIES[f].level} for f in sorted(p, key=lambda f: (-p[f], f))],
                    "tvd": tvd(tp, target), "topic_shares": {t: v / s for t, v in sorted(tp.items())}})
    union: dict[str, float] = {}
    for e in out:
        for f in e["families"]:
            for t, v in topic_points({f["family"]: f["points"]}, method_topics).items():
                union[t] = union.get(t, 0.0) + v
    return {"exams": out, "tvd_combined": tvd(union, target), "candidates": len(plans),
            "uncovered_topics": sorted(t for t in target if t not in union)}


def make_plan(ctx: CourseContext, resolved: dict[str, Any], emphasis: dict[str, Any]) -> dict[str, Any]:
    design, design_path = latest_design(ctx)
    mt = resolved["method_topics"]
    missing = {m for f in (design.get("families") or FAMILIES) for m in method_points(f)} - set(mt)
    if missing:
        raise BlueprintError(f"methods without a topic mapping: {sorted(missing)}")
    views = {}
    names = ("notes", "baseline") + (("history",) if "history" in emphasis else ())
    if design["primary_view"] not in names:
        raise BlueprintError(f"emphasis has no {design['primary_view']} view")
    for view in names:
        target = {r["topic"]: r[f"share_{view}"] for r in emphasis["rows"]}
        views[view] = plan_exams(design, target, mt)
    primary = design["primary_view"]
    other = "baseline" if primary == "notes" else "notes"
    same = [sorted(f["family"] for f in a["families"]) == sorted(f["family"] for f in b["families"])
            for a, b in zip(views[primary]["exams"], views[other]["exams"])]
    plan = {"schema": PLAN_SCHEMA[0], "version": PLAN_SCHEMA[1], "course_id": ctx.course_id, "created_at": utcnow(),
            "primary_view": primary, "plan": views[primary], "ablation_plan": {"view": other, **views[other],
                                                                                 "same_family_sets": same},
            "design_file": design_path.name, "design_sha256": sha256_file(design_path),
            "scope_hash": resolved["scope_hash"], "emphasis_hash": emphasis["emphasis_hash"],
            "note": "practice design over the owner-selected practice target; not a forecast of exam content"}
    plan["plan_hash"] = semantic_hash({k: v for k, v in plan.items() if k != "created_at"})
    return plan


def git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30, check=False,
                           stdin=subprocess.DEVNULL)
        return r.stdout.strip() if r.returncode == 0 else ""
    head = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain", "--untracked-files=no", "--", "src")
    return {"commit": head or None, "src_dirty": bool(dirty)}


def freeze(ctx: CourseContext, plan: dict[str, Any], exam_index: int, *, design: dict[str, Any],
           corpus_sha256: str, g1_record_hash: str, lineage: dict[str, Any], code_root: Path) -> tuple[Path, dict]:
    """Write the blueprint of one exam once (exclusive, content-addressed). Refuses a dirty source tree."""
    git = git_state(code_root)
    if not git["commit"] or git["src_dirty"]:
        raise BlueprintError("freeze needs committed generator code (clean src tree)")
    exam = plan["plan"]["exams"][exam_index]
    key = f"exam{exam_index + 1}"
    bp = {"schema": BLUEPRINT_SCHEMA[0], "version": BLUEPRINT_SCHEMA[1], "course_id": ctx.course_id,
          "exam_key": key, "frozen_at": utcnow(), "plan_hash": plan["plan_hash"], "primary_view": plan["primary_view"],
          "families": exam["families"], "total_points": sum(f["points"] for f in exam["families"]),
          "tvd": exam["tvd"], "topic_shares": exam["topic_shares"],
          "seeds": list(design["seeds"][key]), "seed_rule": SEED_RULE,
          "exam_number": int((design.get("exam_numbers") or {}).get(key, exam_index + 1)),
          "design": {k: design[k] for k in ("total_points", "suggested_minutes", "label", "notation", "alphabets",
                                            "answer_space", "layout") if k in design},
          "scope_hash": plan["scope_hash"], "emphasis_hash": plan["emphasis_hash"], "design_sha256": plan["design_sha256"],
          "corpus_sha256": corpus_sha256, "g1_record_hash": g1_record_hash, "lineage": lineage, "code": git,
          "statement": "practice design (not a forecast); unofficial practice exam"}
    h = semantic_hash({k: v for k, v in bp.items() if k != "frozen_at"})
    bp["blueprint_id"] = f"bpr_{h[:12]}"
    bp["blueprint_hash"] = h
    p = ctx.sub("practice", "blueprints", f"{bp['blueprint_id']}.json")
    with ctx.ws.lock(f"blueprint-{ctx.course_id}", "freeze blueprint"):
        existing = sorted(ctx.sub("practice", "blueprints").glob("bpr_*.json")) \
            if ctx.sub("practice", "blueprints").exists() else []
        for e in existing:
            old = Workspace.read_json(e)
            if old.get("blueprint_hash") == h:
                return e, old
        ctx.ws.write_immutable_json(p, bp)
    return p, bp


def load_blueprint(ctx: CourseContext, blueprint_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"bpr_[0-9a-f]{12}", blueprint_id):
        raise BlueprintError("invalid blueprint id")
    p = ctx.sub("practice", "blueprints", f"{blueprint_id}.json")
    if not p.exists():
        raise BlueprintError("blueprint not found")
    bp = Workspace.read_json(p)
    body = {k: v for k, v in bp.items() if k not in ("frozen_at", "blueprint_id", "blueprint_hash")}
    if semantic_hash(body) != bp["blueprint_hash"] or bp["blueprint_id"] != f"bpr_{bp['blueprint_hash'][:12]}":
        raise BlueprintError("blueprint does not match its hash")
    return bp
