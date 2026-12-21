"""Phase 7: prospective target predictions (Workflow A, PROVISIONAL) - ``exampredict predict``.

Pipeline (every step reuses an existing component):
readiness gate (``assert_prediction_ready(workflow="A")`` per scenario) -> verified engine run and intact
engine snapshot -> curriculum availability check -> lecture-note evidence at the cutoff (validated
extraction, deduplicated evidence groups, page trace) -> per scenario: B3 / B5-mean (operational),
B4 + ml_v1 models (comparison), evidence fusion F1 (``config/prediction/fusion_v1.yaml``) for the
controlled variants A (history) / B (+ curriculum) / C (+ lecture notes) -> descriptive sensitivity ->
fine-topic context -> the whole comparison group is frozen atomically (``prospective.freeze_group``)
-> optional PostgreSQL registration and file/DB agreement check -> report rendered from the frozen files.

Semantics (never mixed up):
* ``p`` (B3) is a model-based occurrence probability estimate (exchangeability assumed, not calibrated);
* point shares (B5-mean) are historical mean shares, normalised;
* relevance scores of variants B/C are ORDERING DEVICES, not probabilities;
* blueprint allocations are DESIGN CHOICES for practice exams, not statistical estimates.
Nothing is returned for display before the group is frozen and verified.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from exampredict import instructor_info
from exampredict.config import CONFIG_DIR, PROJECT_ROOT, Settings

FUSION_CONFIG = CONFIG_DIR / "prediction" / "fusion_v1.yaml"
SCENARIOS = ("la_covered_only", "la_excluded")


def scope_confirmed(target: dict[str, Any]) -> bool:
    return (target.get("scope") or {}).get("confirmed") is True


def default_scenarios(target: dict[str, Any]) -> tuple[str, ...]:
    """Once the scope is confirmed only its scenario is computed; before that, both working scenarios."""
    fixed = (target.get("scope") or {}).get("confirmed_scenario")
    if scope_confirmed(target) and fixed:
        if fixed not in SCENARIOS:
            raise PredictError(f"confirmed scenario {fixed!r} is not one of {SCENARIOS}")
        return (fixed,)
    return SCENARIOS


def scope_block(target: dict[str, Any]) -> dict[str, Any]:
    """Scope facts carried by every payload (confirmed scope and its provenance; never invented)."""
    scope = target.get("scope") or {}
    return {"confirmed": scope_confirmed(target), "confirmed_scenario": scope.get("confirmed_scenario"),
            "confirmation": scope.get("confirmation"), "excluded_topics": scope.get("excluded_topics") or [],
            "conditional_topics": scope.get("conditional_topics") or [],
            "lecture_units": scope.get("lecture_units")}
VARIANTS = ("A", "B", "C")
REPORTS_DIR = PROJECT_ROOT / "reports" / "predictions"
DIGITS = 6
EXPECTED_VARIANTS = {"A": {"curriculum": False, "lecture_notes": False},
                     "B": {"curriculum": True, "lecture_notes": False},
                     "C": {"curriculum": True, "lecture_notes": True}}
VARIANT_TEXT = {"A": "historical evidence only (engine-labelled past midterms)",
                "B": "historical evidence + current curriculum (exercise sheets, slides, script statements, "
                     "structural recurrence)",
                "C": "historical evidence + current curriculum + personal lecture notes (deduplicated evidence "
                     "groups)"}


class PredictError(RuntimeError):
    pass


# --------------------------------------------------------------------------- configuration
def validate_fusion(cfg: dict[str, Any]) -> list[str]:
    errs = []
    if cfg.get("operational") != {"occurrence": "B3", "share": "B5-mean"}:
        errs.append("operational methods must be B3 (occurrence) and B5-mean (share)")
    if cfg.get("variants") != EXPECTED_VARIANTS:
        errs.append(f"variants must be exactly {EXPECTED_VARIANTS}")
    rel = cfg.get("relevance") or {}
    wh, wc = rel.get("weight_history"), rel.get("weight_context")
    if not (isinstance(wh, (int, float)) and isinstance(wc, (int, float)) and 0 <= wh <= 1
            and abs(wh + wc - 1) < 1e-9):
        errs.append("weight_history + weight_context must be 1 (both in [0, 1])")
    for key in ("curriculum_components", "note_components"):
        comps = rel.get(key) or {}
        if not comps or any(not isinstance(w, (int, float)) or w < 0 for w in comps.values()):
            errs.append(f"{key} must be non-empty with non-negative weights")
    if sum((rel.get("curriculum_components") or {}).values()) <= 0:
        errs.append("curriculum components need a positive total weight")
    if (rel.get("note_components") or {}).get("note_exam_hints_n", 0) != 0:
        errs.append("note_exam_hints_n must have weight 0 (speaker of handwritten remarks not recorded)")
    alpha = (cfg.get("blueprint_allocation") or {}).get("alpha")
    if not isinstance(alpha, (int, float)) or not 0 < alpha <= 1:
        errs.append("blueprint_allocation.alpha must lie in (0, 1]")
    if set(cfg.get("scenarios") or {}) != set(SCENARIOS):
        errs.append(f"scenarios must be {SCENARIOS}")
    return errs


def load_fusion(path: Path | None = None) -> tuple[dict[str, Any], str]:
    blob = (path or FUSION_CONFIG).read_bytes()
    cfg = yaml.safe_load(blob.decode("utf-8"))
    errs = validate_fusion(cfg)
    if errs:
        raise PredictError("fusion config invalid: " + "; ".join(errs))
    return cfg, hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- pure fusion functions
def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(v) else v


def context_index(rows: dict[str, dict[str, Any]], components: dict[str, float]) -> dict[str, dict[str, Any]]:
    """context_index(u) = sum_c w_c * x_c(u) / max_u' x_c(u') / sum_c w_c   (each term in [0, 1]).
    Missing values count as 0 (no evidence); a component that is 0 for every unit contributes 0."""
    units = sorted(rows)
    wsum = sum(components.values())
    maxima = {c: max((_num(rows[u].get(c)) for u in units), default=0.0) for c in components}
    out = {}
    for u in units:
        scaled = {c: (_num(rows[u].get(c)) / maxima[c] if maxima[c] > 0 else 0.0) for c in components}
        contrib = {c: (components[c] * scaled[c] / wsum if wsum > 0 else 0.0) for c in components}
        out[u] = {"index": sum(contrib.values()), "raw": {c: rows[u].get(c) for c in components},
                  "scaled": scaled, "contribution": contrib}
    return out


def ranking(scores: dict[str, float]) -> list[dict[str, Any]]:
    """Descending score; ties broken alphabetically (ties are flagged, not hidden)."""
    order = sorted(scores, key=lambda u: (-scores[u], u))
    return [{"rank": i + 1, "unit": u, "score": scores[u],
             "tied": sum(1 for v in scores.values() if abs(v - scores[u]) < 1e-12) > 1}
            for i, u in enumerate(order)]


def normalise_alloc(raw: dict[str, float]) -> dict[str, float]:
    tot = sum(max(0.0, v) for v in raw.values())
    if tot <= 0:
        raise PredictError("blueprint allocation has no positive mass")
    return {u: max(0.0, v) / tot for u, v in raw.items()}


def variant_scores(variant: str, p_b3: dict[str, float], shares: dict[str, float],
                   cur_rows: dict[str, dict[str, Any]], note_rows: dict[str, dict[str, Any]], fusion: dict[str, Any],
                   weight_history: float | None = None, note_scale: float = 1.0,
                   alpha: float | None = None) -> dict[str, Any]:
    """Relevance, ranking and blueprint allocation of one variant (pure; F1 formulas)."""
    if variant not in VARIANTS:
        raise PredictError(f"unknown variant {variant!r}")
    units = sorted(p_b3)
    rel_cfg = fusion["relevance"]
    wh = rel_cfg["weight_history"] if weight_history is None else weight_history
    alpha = fusion["blueprint_allocation"]["alpha"] if alpha is None else alpha
    if variant == "A":
        rel = {u: p_b3[u] for u in units}
        return {"relevance": rel, "context": None, "ranking": ranking(rel), "allocation": dict(shares),
                "weights": {"weight_history": 1.0, "weight_context": 0.0}}
    comps = {c: float(w) for c, w in rel_cfg["curriculum_components"].items()}
    rows = {u: dict(cur_rows[u]) for u in units}
    if variant == "C":
        comps |= {c: float(w) * note_scale for c, w in rel_cfg["note_components"].items()}
        for u in units:
            rows[u] |= {k: v for k, v in (note_rows.get(u) or {}).items() if k in rel_cfg["note_components"]}
    ctx = context_index(rows, comps)
    rel = {u: wh * p_b3[u] + (1 - wh) * ctx[u]["index"] for u in units}
    alloc = normalise_alloc({u: shares[u] * (alpha + (1 - alpha) * ctx[u]["index"]) for u in units})
    return {"relevance": rel, "context": ctx, "ranking": ranking(rel), "allocation": alloc,
            "weights": {"weight_history": wh, "weight_context": 1 - wh, "components": comps, "alpha": alpha}}


def _rank_of(r: list[dict[str, Any]]) -> dict[str, int]:
    return {x["unit"]: x["rank"] for x in r}


def compare_outputs(base: dict[str, Any], other: dict[str, Any], top_k: int) -> dict[str, Any]:
    rb, ro = _rank_of(base["ranking"]), _rank_of(other["ranking"])
    tb = [x["unit"] for x in base["ranking"][:top_k]]
    to = [x["unit"] for x in other["ranking"][:top_k]]
    return {"top_k": to, "top_k_overlap": len(set(tb) & set(to)) / top_k if top_k else None,
            "max_rank_shift": max(abs(rb[u] - ro[u]) for u in rb),
            "rank_shifts": {u: ro[u] - rb[u] for u in rb if ro[u] != rb[u]},
            "allocation_l1": sum(abs(base["allocation"][u] - other["allocation"][u]) for u in rb)}


def sensitivity(variant: str, base: dict[str, Any], p_b3, shares, cur_rows, note_rows, fusion) -> dict[str, Any]:
    """Descriptive only: how the ranking / allocation move under the pre-declared grids."""
    if variant == "A":
        return {"applicable": False, "reason": "variant A has no fusion weights (B3 ranking, B5-mean shares)"}
    grid, k = fusion["sensitivity"], int(fusion["sensitivity"]["top_k"])
    out: dict[str, Any] = {"applicable": True, "top_k": k, "note": "descriptive; never used to choose a value"}
    out["weight_history"] = [{"value": w, **compare_outputs(base, variant_scores(
        variant, p_b3, shares, cur_rows, note_rows, fusion, weight_history=w), k)} for w in grid["weight_history"]]
    out["alpha"] = [{"value": a, **compare_outputs(base, variant_scores(
        variant, p_b3, shares, cur_rows, note_rows, fusion, alpha=a), k)} for a in grid["alpha"]]
    if variant == "C":
        out["note_scale"] = [{"value": s, **compare_outputs(base, variant_scores(
            variant, p_b3, shares, cur_rows, note_rows, fusion, note_scale=s), k)} for s in grid["note_scale"]]
    return out


def variant_differences(outs: dict[str, dict[str, Any]], top_k: int,
                        note_trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """A -> B (effect of the curriculum) and B -> C (effect of the lecture notes), per unit."""
    res = {}
    for a, b in (("A", "B"), ("B", "C")):
        if a not in outs or b not in outs:
            continue
        cmp_ = compare_outputs(outs[a], outs[b], top_k)
        per = {}
        for u in sorted(outs[a]["relevance"]):
            d = {"rank": [_rank_of(outs[a]["ranking"])[u], _rank_of(outs[b]["ranking"])[u]],
                 "allocation": [outs[a]["allocation"][u], outs[b]["allocation"][u]]}
            if b == "C":
                cb, cc = outs["B"]["context"][u], outs["C"]["context"][u]
                d["context_index"] = [cb["index"], cc["index"]]
                d["note_contribution"] = {c: v for c, v in cc["contribution"].items() if c.startswith("note_")}
                tr = (note_trace or {}).get(u) or {}
                d["note_evidence_groups"] = [g["group"] for g in tr.get("independent_groups", [])]
                d["note_pages"] = sorted({p for g in tr.get("independent_groups", []) for p in g["pages"]})
            per[u] = d
        res[f"{a}->{b}"] = {**cmp_, "top_k_changed": cmp_["top_k_overlap"] != 1.0, "units": per}
    return res


# --------------------------------------------------------------------------- historical context
def share_spread(exams, units: list[str]) -> dict[str, dict[str, Any]]:
    out = {}
    for u in units:
        vals = [e.share[u] for e in exams if not math.isnan(e.share[u])]
        out[u] = {"n": len(vals), "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                  "sd": statistics.pstdev(vals) if len(vals) > 1 else None,
                  "exams_present": sum(1 for e in exams if e.present[u] == 1.0)}
    return out


def fine_history(engine_exams, keys: set[str], taxonomy, units: list[str]) -> dict[str, dict[str, Any]]:
    """Per coarse unit: fine topics and task types in the historical (engine-labelled) midterms."""
    pts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))   # exam -> fine -> points
    tot: dict[str, float] = {}
    types: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))  # coarse -> type -> points
    for e in engine_exams:
        if e.exam_key not in keys:
            continue
        reg = [i for i in e.items if not i.is_bonus]
        tot[e.exam_key] = sum(i.points or 0.0 for i in reg)
        for i in reg:
            for code, w in i.topics.items():
                pts[e.exam_key][code] += (i.points or 0.0) * w
                for t in i.types or ("UNTYPED",):
                    types[taxonomy.coarse(code)][t] += (i.points or 0.0) * w / max(1, len(i.types or ("x",)))
    out = {}
    for u in units:
        codes = sorted({c for ex in pts.values() for c in ex if taxonomy.coarse(c) == u})
        unit_pts = sum(v for ex in pts.values() for c, v in ex.items() if taxonomy.coarse(c) == u)
        fine = []
        for c in codes:
            per_exam = [pts[k][c] / tot[k] for k in pts if tot.get(k)]
            fine.append({"code": c, "name": taxonomy.topics[c].get("name"),
                         "n_exams": sum(1 for k in pts if pts[k][c] > 0),
                         "mean_share_of_exam": statistics.fmean(per_exam) if per_exam else 0.0,
                         "share_within_unit": (sum(pts[k][c] for k in pts) / unit_pts) if unit_pts else None})
        tp = types.get(u) or {}
        ttot = sum(tp.values())
        out[u] = {"fine_topics": fine, "n_exams": len(pts),
                  "task_types": {t: v / ttot for t, v in sorted(tp.items())} if ttot else {}}
    return out


# --------------------------------------------------------------------------- helpers
def _r(obj: Any) -> Any:
    """JSON-safe, rounded (NaN -> None; JSONB rejects NaN)."""
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else round(obj, DIGITS)
    if isinstance(obj, dict):
        return {str(k): _r(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        seq = sorted(obj) if isinstance(obj, set) else obj
        return [_r(v) for v in seq]
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    if hasattr(obj, "item"):            # numpy scalar
        return _r(obj.item())
    return obj


def _sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def curriculum_by_unit(settings: Settings, target: dict[str, Any], cutoff: dt.datetime) -> dict[str, Any]:
    """Current-semester exercises per coarse topic and an availability check against the cutoff."""
    from exampredict.features.config import load_feature_config
    from exampredict.features.curriculum import exercise_topics
    from exampredict.features.structure import DescriptorSet

    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    fcfg = load_feature_config()
    ets = exercise_topics(seg["exercises"], fcfg.raw, DescriptorSet(fcfg.raw["descriptors"]))
    sem = target["current_material"]["semester"]
    cur = [x for x in ets if x.semester == sem]
    late = [x.ex_id for x in cur if x.available_on and x.available_on > cutoff.date()]
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in cur:
        for t in x.topics:
            by_unit[t].append({"exercise": x.ex_id, "series": x.series, "unit_no": x.unit_no, "title": x.title,
                               "mapping": x.method, "available_on": x.available_on})
    stands = [x.available_on for x in cur if x.available_on]
    return {"n_exercises": len(cur), "latest_stand": max(stands) if stands else None, "after_cutoff": late,
            "by_unit": dict(by_unit), "unmapped": [x.ex_id for x in cur if not x.topics]}


# --------------------------------------------------------------------------- orchestration
def gather(settings: Settings, cutoff: dt.datetime, now: dt.datetime, scenarios: tuple[str, ...],
           check_db: bool = True) -> dict[str, Any]:
    """Readiness and provenance checks shared by all versions (computes no target output)."""
    from exampredict.annotation import load_taxonomy
    from exampredict.annotation_sources import resolve_engine_run
    from exampredict.evaluation.runs import require_intact, select_snapshot
    from exampredict.features.config import load_target_versioned
    from exampredict.lecture_notes import compute_evidence, extraction_path, load_extraction
    from exampredict.materials import find_by_sha, registry_path
    from exampredict.readiness import ENGINE_DATASET, assert_prediction_ready

    ready = {s: assert_prediction_ready(settings, check_db=check_db, workflow="A", scenario=s, cutoff=cutoff, now=now)
             for s in scenarios}
    target, target_sha = load_target_versioned()
    run = resolve_engine_run(settings, pool_policy="prior")
    snap = require_intact(select_snapshot(settings, "exploratory", "topic", dataset_id=ENGINE_DATASET))
    probs = []
    if snap.get("engine_run") != run["run_id"]:
        probs.append(f"snapshot built from engine run {snap.get('engine_run')}, current is {run['run_id']}")
    if snap.get("target_config_sha256") != target_sha:
        probs.append("snapshot built from an older target config")
    if dt.datetime.fromisoformat(snap["created_at"]) > cutoff:
        probs.append(f"snapshot created {snap['created_at']} after the cutoff {cutoff.isoformat()}")
    if snap.get("annotation_source") != "engine":
        probs.append("snapshot is not engine-labelled")
    cur = curriculum_by_unit(settings, target, cutoff)
    if cur["after_cutoff"]:
        probs.append(f"current exercises dated after the cutoff: {cur['after_cutoff']}")
    taxonomy = load_taxonomy()
    ev = compute_evidence(settings, taxonomy, cutoff=cutoff, write=True)
    if not ev["available_at_cutoff"]:
        probs.append("lecture notes were not registered before the cutoff")
    ext_path = extraction_path(settings)
    raw, ext_sha = load_extraction(ext_path)
    if ext_sha != ev["extraction_sha256"]:
        probs.append("extraction changed while computing the evidence")
    mat = find_by_sha(settings, raw["document"]["sha256"])
    instr = instructor_info.current(settings, target["target_id"], cutoff)
    for r in instr:
        probs += instructor_info.check_integrity(r)
    scope = target.get("scope") or {}
    rec_id = (scope.get("confirmation") or {}).get("record")
    if scope.get("confirmed") is True and rec_id and rec_id not in {r["material_id"] for r in instr}:
        probs.append(f"the scope confirmation record {rec_id} is not registered (or superseded) at the cutoff")
    if probs:
        raise PredictError("; ".join(probs))
    return {"readiness": ready, "target": target, "target_sha": target_sha, "engine_run": run, "snapshot": snap,
            "curriculum": cur, "taxonomy": taxonomy, "evidence": ev, "extraction": raw, "extraction_sha": ext_sha,
            "extraction_file": ext_path.name, "notes_material": mat, "instructor_information": instr,
            "registry_sha": _file_sha(registry_path(settings))}


def scenario_outputs(g: dict[str, Any], scenario: str, fusion: dict[str, Any], settings: Settings,
                     with_ml: bool = True) -> dict[str, Any]:
    """All numbers for one scenario (held in memory until the group is frozen)."""
    from exampredict.annotation_sources import load_engine_exams
    from exampredict.baselines.table import from_rows
    from exampredict.features.run import read_rows

    table = from_rows(read_rows(g["snapshot"]), g["snapshot"])
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    eng = load_engine_exams(seg, g["engine_run"], g["taxonomy"])
    return assemble_scenario(table, scenario, g["target"], fusion, g["evidence"], g["extraction"], g["taxonomy"],
                             eng, with_ml)


def assemble_scenario(table, scenario: str, target: dict[str, Any], fusion: dict[str, Any],
                      evidence: dict[str, Any], extraction: dict[str, Any], taxonomy, engine_exams,
                      with_ml: bool = True) -> dict[str, Any]:
    """Pure assembly of one scenario from a label table (history + target rows) and the evidence."""
    from exampredict.baselines.models import Context, registry
    from exampredict.evaluation.runs import load_config
    from exampredict.lecture_notes import topic_trace

    if scenario not in SCENARIOS:
        raise PredictError(f"scenario must be one of {SCENARIOS}")
    if scenario == "la_excluded":
        table = table.restrict_units({"LA"})
    units = sorted(table.units)
    for u in units:
        row = table.target.get(u)
        if row is None or _num(row.get("cur_available")) != 1.0:
            raise PredictError(f"target row for {u} missing or without curriculum features")
        status = str(row.get("scope_status"))
        if status not in ("covered", "conditional") or (status == "conditional" and u != "LA"):
            raise PredictError(f"unresolved scope status {status!r} for {u}")
    ctx = Context(target["target_id"], target["semester"][:2], tuple(units), semester=target["semester"],
                  attempt=target["attempt"], exam_date=dt.date.fromisoformat(str(target["exam_date"])),
                  history_policy="all_prior")
    bcfg = load_config()
    reg = registry(bcfg["defaults"])
    b3, b5, b4 = (reg[k].predict(table.exams, ctx) for k in ("B3", "B5-mean", "B4"))
    p_b3 = {u: b3[u].p for u in units}
    shares = {u: b5[u].share for u in units}
    comps = list(fusion["relevance"]["curriculum_components"])
    cur_rows = {u: {c: table.target[u].get(c) for c in comps} for u in units}
    note_cols = list(fusion["relevance"]["note_components"])
    ev_topics = evidence["topics"]
    note_rows = {u: {c: (ev_topics.get(u) or {}).get(c, 0) for c in note_cols} for u in units}
    trace = topic_trace(extraction, taxonomy, evidence["slide_matches"])
    trace = {u: v for u, v in trace.items() if u in units}
    outs = {v: variant_scores(v, p_b3, shares, cur_rows, note_rows, fusion) for v in VARIANTS}
    sens = {v: sensitivity(v, outs[v], p_b3, shares, cur_rows, note_rows, fusion) for v in VARIANTS}
    fine = fine_history(engine_exams, {e.exam_key for e in table.exams}, taxonomy, units)
    ml = ml_comparison(table, ctx) if with_ml else {"skipped": True}
    restr = (target.get("scenario_restrictions") or {}).get(scenario)
    return {"scenario": scenario, "units": units, "ctx": ctx, "table_exams": [e.exam_key for e in table.exams],
            "b3": b3, "b5": b5, "b4": b4, "p_b3": p_b3, "shares": shares, "cur_rows": cur_rows,
            "note_rows": note_rows, "trace": trace, "outs": outs, "sens": sens, "fine": fine, "ml": ml,
            "spread": share_spread(table.exams, units), "restriction": restr,
            "differences": variant_differences(outs, int(fusion["sensitivity"]["top_k"]), trace),
            "baseline_params": {k: reg[k].describe() for k in ("B3", "B4", "B5-mean")}}


def ml_comparison(table, ctx) -> dict[str, Any]:
    """All ml_v1 models fitted on all historical exams (comparison only, never selected here)."""
    from exampredict.ml.features import hist_params
    from exampredict.ml.models import build
    from exampredict.ml.runs import DEFAULT_ML_CONFIG, load_ml_config

    cfg = load_ml_config()
    out: dict[str, Any] = {"ml_config_version": cfg["ml_config_version"],
                           "ml_config_sha256": _file_sha(DEFAULT_ML_CONFIG), "models": {}, "_fits": {}}
    for m in build(cfg, hist_params()):
        preds = m.predict(table.exams, ctx)
        fit = m.last_fit
        diag = dict(fit.diagnostics) if fit else {}
        key = "p" if m.probabilistic else "share"
        out["models"][m.id] = {"method_kind": m.method_kind, "family": m.family, "target": m.targets[0],
                               "status": diag.get("status"), "reason": diag.get("reason"),
                               "values": {u: getattr(preds[u], key) for u in ctx.units},
                               "diagnostics": {k: v for k, v in diag.items() if k not in ("rules",)},
                               "describe": m.describe()}
        out["_fits"][m.id] = fit
    return out


def _save_artifacts(ml: dict[str, Any], group_id: str, scenario: str, target_id: str,
                    models_dir: Path | None = None) -> dict[str, Any]:
    from exampredict.ml import artifacts

    arts = {}
    for mid, fit in (ml.get("_fits") or {}).items():
        if fit is not None and fit.model is not None and (fit.diagnostics or {}).get("status") == "fitted":
            arts[mid] = artifacts.save(fit.model, group_id, mid, f"prospective_{scenario}", target_id, models_dir)
    return arts


ASSUMPTIONS = [
    "Workflow A: automated and PROVISIONAL; never research-grade; no human-verified labels exist",
    "historical labels are engine auto_classified (chronological reference pool), not human-verified",
    "the examination scope is NOT confirmed; the LA scenario is an explicit working assumption",
    "the exam start time is unknown; the conservative exam-day boundary (00:00 Europe/Berlin) applies",
    "B3 assumes exchangeable, independent exams (violated by main/resit pairs and curriculum changes): "
    "probabilities are model-based estimates, not calibrated, intervals too narrow",
    "fusion weights (F1) are engineering assumptions fixed before any target output; they are not learned "
    "and cannot be backtested (no historical curriculum or lecture-note data)",
    "lecture notes come from one student; copies of slides/exercises are not counted as independent evidence; "
    "handwritten exam remarks without a recorded speaker are reported with weight 0",
    "the information state is the workspace at the cutoff; no later lectures or materials are used",
]
SCOPE_UNCONFIRMED = "the examination scope is NOT confirmed; the LA scenario is an explicit working assumption"


def assumptions(target: dict[str, Any]) -> list[str]:
    """ASSUMPTIONS with the scope sentence matching the target config (confirmed or not)."""
    if not scope_confirmed(target):
        return list(ASSUMPTIONS)
    conf = (target.get("scope") or {}).get("confirmation") or {}
    units = ((target.get("scope") or {}).get("lecture_units") or {})
    inc = units.get("included") or []
    sentence = (f"the examination scope is confirmed by the owner (source {conf.get('source', 'unknown')}, "
                f"relayed {conf.get('relayed_on')}, statement date {conf.get('stated_on') or 'unknown'}; "
                f"documentary evidence: {bool(conf.get('documentary_evidence'))}): "
                f"lecture units {min(inc) if inc else '?'}-{max(inc) if inc else '?'} relevant, units "
                f"{units.get('excluded') or []} and topics "
                f"{(target.get('scope') or {}).get('excluded_topics') or []} excluded")
    return [sentence if a == SCOPE_UNCONFIRMED else a for a in ASSUMPTIONS]


def build_payload(g: dict[str, Any], so: dict[str, Any], variant: str, ids: dict[str, str],
                  fusion: dict[str, Any], ml_artifacts: dict[str, Any]) -> dict[str, Any]:
    units, out = so["units"], so["outs"][variant]
    hist = {"exams": so["table_exams"], "n_exams": len(so["table_exams"]),
            "occurrence_B3": {u: {"p": so["b3"][u].p, "k": so["b3"][u].details.get("num"),
                                  "n": so["b3"][u].details.get("den"),
                                  "interval_90": so["b3"][u].details.get("interval")} for u in units},
            "share_B5_mean": so["shares"], "share_spread": so["spread"],
            "occurrence_B4": {u: so["b4"][u].p for u in units},
            "baselines": so["baseline_params"]}
    ml = {k: v for k, v in so["ml"].items() if k != "_fits"}
    if "models" in ml:
        ml = {**ml, "models": {mid: {**m, "artifact": ml_artifacts.get(mid)} for mid, m in ml["models"].items()}}
    fine = {}
    for u in units:
        f = {"historical": so["fine"][u]}
        if variant in ("B", "C"):
            f["current_exercises"] = g["curriculum"]["by_unit"].get(u, [])
        if variant == "C":
            tr = so["trace"].get(u) or {}
            f["notes"] = {"fine_topics": (g["evidence"]["topics"].get(u) or {}).get("fine_topics", []),
                          "ops_independent": tr.get("ops_independent", [])}
        fine[u] = f
    payload = {
        "kind": "target_prediction", "prediction_id": ids["prediction_id"], "comparison_group": ids["group_id"],
        "target_id": g["target"]["target_id"], "workflow": "A", "status": "provisional", "research_grade": False,
        "information_cutoff": ids["cutoff"], "exam_date": str(g["target"]["exam_date"]),
        "scenario": {"id": so["scenario"], "units": units, "dropped": ["LA"] if so["scenario"] == "la_excluded" else [],
                     "handling": fusion["scenarios"][so["scenario"]], "restriction": so["restriction"],
                     "scope_confirmed": scope_confirmed(g["target"])},
        "scope": scope_block(g["target"]),
        "instructor_information": instructor_info.payload_block(g.get("instructor_information") or []),
        "variant": {"id": variant, "evidence": EXPECTED_VARIANTS[variant], "description": VARIANT_TEXT[variant]},
        "semantics": {"occurrence_B3.p": "model-based occurrence probability estimate (not calibrated)",
                      "share_B5_mean": "historical mean point share (normalised over the scenario's topics)",
                      "relevance": "ordering device, NOT a probability",
                      "blueprint_allocation": "design choice for practice exams, NOT a statistical estimate"},
        "historical": hist,
        "ml_comparison": ml,
        "variant_output": {"relevance": out["relevance"], "ranking": out["ranking"],
                           "blueprint_allocation": out["allocation"], "weights": out["weights"],
                           "context": out["context"],
                           "curriculum_features": so["cur_rows"] if variant in ("B", "C") else None},
        "selected": {"occurrence_probability": "B3", "point_share": "B5-mean",
                     "ranking": "B3 p" if variant == "A" else f"F1 relevance (variant {variant})",
                     "blueprint_allocation": "B5-mean shares" if variant == "A" else
                     f"F1 allocation (variant {variant}, alpha={fusion['blueprint_allocation']['alpha']})"},
        "fine_topics": fine,
        "sensitivity": so["sens"][variant],
        "assumptions": assumptions(g["target"]),
        "uncertainty": ["only 6 historical midterms: every estimate is very uncertain",
                        "B3 90% posterior intervals are listed per topic (too narrow, see assumptions)",
                        "historical point shares vary strongly between exams (see share_spread)",
                        "engine labels may misclassify sub-parts (unknown accuracy, no human verification)"],
    }
    if variant == "C":
        ev = g["evidence"]
        payload["lecture_notes"] = {
            "evidence_sha256": ev["content_sha256"], "evidence_version": ev["evidence_version"],
            "extraction_sha256": g["extraction_sha"], "extraction_version": ev.get("extraction_version"),
            "human_verification": False, "features": so["note_rows"],
            "topics": {u: ev["topics"].get(u) for u in units}, "trace": so["trace"],
            "summary": ev["summary"], "exam_hints": [h for t in so["trace"].values() for h in t["exam_hints"]],
            "caveats": ev["caveats"]}
    return _r(payload)


def build_record(g: dict[str, Any], so: dict[str, Any], variant: str, ids: dict[str, str], fusion_sha: str,
                 fusion: dict[str, Any], payload_sha: str, created_at: dt.datetime,
                 ml_artifacts: dict[str, Any]) -> dict[str, Any]:
    from exampredict.features.dataset import git_state
    from exampredict.prospective import exam_boundary

    snap, run, target, ev = g["snapshot"], g["engine_run"], g["target"], g["evidence"]
    boundary, how = exam_boundary(target)
    mat = g["notes_material"] or {}
    return _r({
        "prediction_id": ids["prediction_id"], "comparison_group": ids["group_id"], "variant": variant,
        "target_id": target["target_id"], "workflow": "A", "status": "provisional", "research_grade": False,
        "created_at": created_at.isoformat(), "information_cutoff": ids["cutoff"],
        "exam_date": str(target["exam_date"]), "exam_start_time": target.get("exam_start_time"),
        "exam_boundary": {"utc": boundary.isoformat(), "rule": how},
        "scope_scenario": so["scenario"], "scope_confirmed": scope_confirmed(target), "annotation_source": "engine",
        "dataset": {k: snap.get(k) for k in ("dataset_id", "version", "content_sha256", "created_at", "cutoff",
                                             "cutoff_source", "mode", "verification_status", "source_snapshot_id")},
        "engine_run": {k: run.get(k) for k in ("run_id", "pool_policy", "created_at", "rules", "rules_sha256",
                                               "conventions", "conventions_sha256")},
        "source_documents": snap.get("source_documents"),
        "materials": ([{k: mat.get(k) for k in ("material_id", "kind", "sha256", "registered_at")}]
                      if variant == "C" and mat else [])
                     + [{"material_id": r["material_id"], "kind": "instructor_information",
                         "sha256": r["content_sha256"], "registered_at": r["registered_at"]}
                        for r in g.get("instructor_information") or []],
        "material_registry_sha256": g["registry_sha"],
        "lecture_note_extraction": {"used": variant == "C", "file": g["extraction_file"],
                                    "sha256": g["extraction_sha"],
                                    "extraction_version": ev.get("extraction_version"),
                                    "schema_version": g["extraction"].get("schema_version"),
                                    "method": ev.get("extraction_method"), "human_verification": False,
                                    "source_sha256": ev.get("source_sha256"),
                                    "evidence_sha256": ev.get("content_sha256"),
                                    "evidence_version": ev.get("evidence_version")},
        "taxonomy_version": snap.get("taxonomy_version"),
        "annotation_rules": {"rules": run.get("rules"), "rules_sha256": run.get("rules_sha256")},
        "target_config_sha256": g["target_sha"],
        "fusion": {"fusion_id": fusion["fusion_id"], "version": fusion["fusion_config_version"],
                   "sha256": fusion_sha, "file": "config/prediction/fusion_v1.yaml"},
        "model": {"occurrence": "B3", "share": "B5-mean", "comparison": ["B4", *sorted(so["ml"].get("models", {}))],
                  "baselines_config_sha256": _file_sha(CONFIG_DIR / "baselines" / "baselines_v1.yaml"),
                  "ml_config_sha256": so["ml"].get("ml_config_sha256"), "ml_artifacts": ml_artifacts},
        "readiness": {s: [c["condition"] for c in r["conditions"] if c["ok"]] for s, r in g["readiness"].items()},
        "code": git_state(),
        "payload_sha256": payload_sha,
        "timestamp_note": "local timestamps and hashes document the process; they are not cryptographic proof",
    })


def assemble_group(g: dict[str, Any], per: dict[str, dict[str, Any]], fusion: dict[str, Any], fusion_sha: str,
                   group_id: str, cutoff: dt.datetime, created_at: dt.datetime,
                   arts: dict[str, dict[str, Any]]) -> tuple[list[tuple[dict, dict]], dict[str, Any]]:
    from exampredict import prospective as pv

    items = []
    for s in per:
        for v in VARIANTS:
            ids = {"prediction_id": f"{group_id}__{s}__{v}", "group_id": group_id, "cutoff": cutoff.isoformat()}
            payload = build_payload(g, per[s], v, ids, fusion, arts.get(s, {}))
            sha = _sha(pv.canonical(payload))
            items.append((build_record(g, per[s], v, ids, fusion_sha, fusion, sha, created_at, arts.get(s, {})),
                          payload))
    group = _r({"kind": "prediction_comparison_group", "comparison_group": group_id,
                "target_id": g["target"]["target_id"], "workflow": "A", "status": "provisional",
                "research_grade": False, "created_at": created_at.isoformat(),
                "information_cutoff": cutoff.isoformat(), "scenarios": list(per), "variants": list(VARIANTS),
                "fusion": {"fusion_id": fusion["fusion_id"], "sha256": fusion_sha},
                "dataset": {"version": g["snapshot"]["version"], "content_sha256": g["snapshot"]["content_sha256"]},
                "code": items[0][0]["code"],
                "differences": {s: per[s]["differences"] for s in per},
                "controlled_comparison": "variants differ only in the added evidence (A history, B +curriculum, "
                                         "C +lecture notes); identical data, cutoff, code and fusion config"})
    return items, group


def run(settings: Settings, scenarios: tuple[str, ...] | None = None, with_ml: bool = True,
        register_db: bool = True, now: dt.datetime | None = None, fusion_path: Path | None = None,
        root: Path | None = None, groups_root: Path | None = None, failed_root: Path | None = None,
        models_dir: Path | None = None) -> dict[str, Any]:
    """Compute, freeze and verify one comparison group (scenarios x variants A/B/C).
    Returns only the group path and verification results; the content is read back from disk."""
    from exampredict import prospective as pv
    from exampredict.features.config import load_target

    scenarios = tuple(scenarios or default_scenarios(load_target()))
    for s in scenarios:
        if s not in SCENARIOS:
            raise PredictError(f"scenario must be one of {SCENARIOS}")
    fusion, fusion_sha = load_fusion(fusion_path)
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now.replace(second=0, microsecond=0)
    g = gather(settings, cutoff, now, scenarios, check_db=register_db)
    tid = g["target"]["target_id"]
    group_id = pv.next_prediction_id(tid, cutoff, root, failed_root or pv.FAILED_DIR)
    per = {s: scenario_outputs(g, s, fusion, settings, with_ml) for s in scenarios}
    arts = {s: _save_artifacts(per[s]["ml"], group_id, s, tid, models_dir) for s in scenarios}
    created_at = dt.datetime.now(dt.timezone.utc)
    items, group = assemble_group(g, per, fusion, fusion_sha, group_id, cutoff, created_at, arts)
    gpath = pv.freeze_group(items, group, g["target"], root, groups_root, failed_root)
    probs = pv.verify_versions(tid, root, groups_root)
    db = register(group, items, g["snapshot"]) if register_db else "skipped (--no-db)"
    db_probs = verify_db(group_id, items) if register_db and not db.startswith("not registered") else []
    return {"comparison_group": group_id, "group_path": str(gpath), "versions": [r["prediction_id"] for r, _ in items],
            "integrity": probs, "db": db, "db_problems": db_probs, "evidence_path": g["evidence"].get("path")}


# --------------------------------------------------------------------------- registry
def register(group: dict[str, Any], items: list[tuple[dict, dict]], snap: dict[str, Any]) -> str:
    try:
        from sqlalchemy import select

        from exampredict.db import models as m
        from exampredict.db.session import session_scope

        with session_scope() as s:
            snap_id = s.scalar(select(m.DatasetSnapshot.id).where(
                m.DatasetSnapshot.content_sha256 == snap["content_sha256"]))
            for rec, payload in items:
                exp = m.Experiment(
                    name=f"PRED/{rec['scope_scenario']}/{rec['variant']}",
                    method=f"F1-{rec['variant']}/{rec['scope_scenario']}",
                    method_kind="baseline" if rec["variant"] == "A" else "heuristic",
                    params={"fusion": rec["fusion"], "variant": rec["variant"]},
                    code_version=rec["code"]["commit"], dataset_snapshot_id=snap_id,
                    run_id=group["comparison_group"], version=rec["fusion"]["version"], mode="exploratory",
                    status="provisional", verification_status=snap.get("verification_status"),
                    taxonomy_version=snap.get("taxonomy_version"), annotation_version=snap.get("source_snapshot_id"),
                    code_dirty=rec["code"]["dirty"], result_sha256=rec["payload_sha256"],
                    model_family="evidence_fusion_F1",
                    details={"kind": "target_prediction", "prediction_id": rec["prediction_id"], "workflow": "A",
                             "comparison_group": group["comparison_group"]})
                s.add(exp)
                s.flush()
                s.add(m.Prediction(experiment_id=exp.id, target_id=rec["target_id"],
                                   information_cutoff=dt.datetime.fromisoformat(rec["information_cutoff"]).date(),
                                   frozen_at=dt.datetime.fromisoformat(rec["created_at"]), payload=payload,
                                   payload_sha256=rec["payload_sha256"], is_backtest=False))
        return f"{len(items)} predictions registered (run_id={group['comparison_group']})"
    except Exception as e:  # report, never fail silently
        return f"not registered: {type(e).__name__}: {e}"


def verify_db(group_id: str, items: list[tuple[dict, dict]] | None = None) -> list[str]:
    """File/DB agreement: every frozen version has exactly one DB row with the same hash, and the
    stored JSON payload re-hashes to it."""
    from sqlalchemy import select

    from exampredict import prospective as pv
    from exampredict.db import models as m
    from exampredict.db.session import session_scope

    probs = []
    with session_scope() as s:
        rows = s.execute(select(m.Experiment.details, m.Prediction.payload, m.Prediction.payload_sha256)
                         .join(m.Prediction, m.Prediction.experiment_id == m.Experiment.id)
                         .where(m.Experiment.run_id == group_id)).all()
    db = {d["prediction_id"]: (payload, sha) for d, payload, sha in rows}
    expected = {r["prediction_id"]: r["payload_sha256"] for r, _ in items} if items is not None else None
    if expected is not None and set(db) != set(expected):
        probs.append(f"DB rows {sorted(db)} differ from the frozen versions {sorted(expected)}")
    for pid, (payload, sha) in db.items():
        if expected is not None and expected.get(pid) != sha:
            probs.append(f"{pid}: DB hash differs from the file record")
        if _sha(pv.canonical(payload)) != sha:
            probs.append(f"{pid}: DB payload does not re-hash to its recorded sha256")
    return probs


# --------------------------------------------------------------------------- reading frozen output
def load_group(target_id: str, group_id: str | None = None, root: Path | None = None,
               groups_root: Path | None = None) -> dict[str, Any]:
    """A frozen group with its member payloads, each verified against its recorded hash."""
    from exampredict import prospective as pv

    groups = pv.list_groups(target_id, groups_root)
    if group_id:
        groups = [x for x in groups if x["comparison_group"].startswith(group_id)]
    if not groups:
        raise PredictError("no frozen comparison group (run `exampredict predict run`)")
    grp = groups[-1]
    members = {}
    for mem in grp["members"]:
        d = pv.target_dir(target_id, root) / mem["prediction_id"]
        blob = (d / "payload.json").read_bytes()
        if _sha(blob) != mem["payload_sha256"]:
            raise PredictError(f"{mem['prediction_id']}: payload does not match the group manifest")
        members[mem["prediction_id"]] = {"record": json.loads((d / "manifest.json").read_text(encoding="utf-8")),
                                         "payload": json.loads(blob)}
    return {"group": grp, "members": members}


def member(group: dict[str, Any], scenario: str, variant: str) -> dict[str, Any]:
    gid = group["group"]["comparison_group"]
    return group["members"][f"{gid}__{scenario}__{variant}"]
