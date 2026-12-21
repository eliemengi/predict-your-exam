"""Scoped practice target (PYE P2).

A course's practice target narrows the course scope for one preparation purpose (for example "material up to
exercise sheet N"). It is an owner-selected assumption, never an official scope, and it lives in a private
scope ledger (``practice/scope/scope_v<k>.yaml``, course data). This module resolves the ledger against the
latest complete run: it recomputes every task ref from the segmented sources, applies the cutoff by the
sheet number (never by hand), applies recorded re-attributions only when they match the task-topic proposal
they amend (lineage), drops excluded topics with their reasons and hashes every task text so a later source
change is detectable. The resolved scope is written once (immutable) and identified by its hash.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from exampredict.course import pipeline as pipeline_mod
from exampredict.course import taxonomy as taxonomy_mod
from exampredict.course.registry import CourseContext
from exampredict.course.store import StoreError, Workspace, semantic_hash, sha256_file

LEDGER_SCHEMA = ("pye_practice_scope", 1)
RESOLVED_SCHEMA = ("pye_practice_scope_resolved", 1)
CUTOFF_KINDS = ("exercise_sheet_max",)
_LEDGER = re.compile(r"^scope_v(\d+)\.yaml$")
UNIT_STATUS = ("eligible", "after_cutoff", "excluded_topic_only", "format_reference", "unmapped")


class ScopeError(StoreError):
    pass


def ledger_dir(ctx: CourseContext) -> Path:
    return ctx.sub("practice", "scope")


def latest_ledger(ctx: CourseContext) -> tuple[dict[str, Any], Path]:
    d = ledger_dir(ctx)
    files = sorted(((int(m.group(1)), p) for p in (d.glob("scope_v*.yaml") if d.exists() else [])
                    if (m := _LEDGER.match(p.name))), key=lambda x: x[0])
    if not files:
        raise ScopeError("no scope ledger (practice/scope/scope_v<k>.yaml)")
    p = files[-1][1]
    return Workspace.read_yaml(p), p


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def task_units(ctx: CourseContext) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """All task refs of the latest complete run with kind, container number and text hash."""
    run = pipeline_mod.latest_run(ctx)
    if run is None:
        raise ScopeError("no complete run")
    classify = pipeline_mod.step_data(ctx, run, "classify")
    segment = pipeline_mod.step_data(ctx, run, "segment")
    units: dict[str, dict[str, Any]] = {}
    for sid, seg in segment.items():
        kind = classify[sid]["effective_kind"]
        if kind in ("exercise_solution", "exam_solution"):
            continue
        num = seg["container_number"]["value"]
        for t in seg["tasks"]:
            if kind == "exercise_sheet" and num is not None:
                ref = f"sheet:{num}.{t['number']}"
            else:
                ref = f"{sid}.t{t['number']}"
            units[ref] = {"ref": ref, "source_id": sid, "kind": kind, "container": num, "task": str(t["number"]),
                          "text_sha256": _text_sha(t.get("text") or ""), "points": t.get("points")}
    return units, {"run_id": run["run_id"], "segment_hash": run["steps"]["segment"]["output_hash"],
                   "classify_hash": run["steps"]["classify"]["output_hash"]}


def validate_ledger(led: dict[str, Any], topics: set[str], refs: set[str]) -> list[str]:
    errs: list[str] = []
    if (led.get("schema"), led.get("version")) != LEDGER_SCHEMA:
        return [f"expected {LEDGER_SCHEMA[0]} v{LEDGER_SCHEMA[1]}"]
    tgt = led.get("practice_target") or {}
    if tgt.get("kind") not in CUTOFF_KINDS or not isinstance(tgt.get("value"), int):
        errs.append("practice_target needs kind in CUTOFF_KINDS and an integer value")
    if tgt.get("official") is not False:
        errs.append("practice_target.official must be false (a preparation assumption, not an official scope)")
    if not tgt.get("provenance"):
        errs.append("practice_target.provenance missing")
    for r in led.get("reattributions") or []:
        if r.get("ref") not in refs:
            errs.append(f"reattribution of unknown ref {r.get('ref')}")
        if not set(r.get("to") or []) <= topics or not r.get("to"):
            errs.append(f"reattribution {r.get('ref')}: unknown target topics")
        if not r.get("rationale") or not r.get("citations"):
            errs.append(f"reattribution {r.get('ref')}: needs rationale and citations")
    for e in led.get("excluded_topics") or []:
        if e.get("topic") not in topics:
            errs.append(f"excluded topic {e.get('topic')} unknown")
        if not e.get("reason") or not e.get("citations"):
            errs.append(f"excluded topic {e.get('topic')}: needs reason and citations")
    for m, t in (led.get("method_topics") or {}).items():
        if t not in topics:
            errs.append(f"method {m} maps to unknown topic {t}")
    fr = led.get("format_reference") or {}
    for r in (fr.get("in_scope_tasks") or []) + list((fr.get("excluded_tasks") or {}).keys()):
        if r not in refs:
            errs.append(f"format reference task {r} unknown")
    return errs


def resolve(ctx: CourseContext, g1_record_hash: str | None = None) -> dict[str, Any]:
    led, led_path = latest_ledger(ctx)
    tax, tax_sha = taxonomy_mod.latest_proposal(ctx)
    tt, tt_sha = taxonomy_mod.latest_task_topics(ctx)
    if tax is None or tt is None:
        raise ScopeError("taxonomy proposal and task-topic proposal are required")
    units, run_info = task_units(ctx)
    lineage = {**run_info, "ledger_file": led_path.name, "ledger_sha256": sha256_file(led_path),
               "taxonomy_version": tax.get("version"), "taxonomy_sha256": tax_sha,
               "task_topics_version": tt.get("version"), "task_topics_sha256": tt_sha,
               "g1_record_hash": g1_record_hash}
    return resolve_core(ctx.course_id, led, tax, tt, units, lineage)


def resolve_core(course_id: str, led: dict[str, Any], tax: dict[str, Any], tt: dict[str, Any],
                 units: dict[str, dict[str, Any]], lineage: dict[str, Any]) -> dict[str, Any]:
    """Pure resolution (testable without a workspace)."""
    topics = {t["code"] for t in tax["topics"]}
    errs = validate_ledger(led, topics, set(units))
    if errs:
        raise ScopeError("; ".join(errs))
    proposed = {it["ref"]: list(it["topics"]) for it in tt["items"]}
    reattr = {r["ref"]: r for r in led.get("reattributions") or []}
    for ref, r in reattr.items():
        if sorted(proposed.get(ref, [])) != sorted(r["from"]):
            raise ScopeError(f"reattribution {ref}: 'from' does not match the task-topic proposal (lineage broken)")
    excluded = {e["topic"]: e for e in led.get("excluded_topics") or []}
    cutoff = led["practice_target"]["value"]
    fr = led.get("format_reference") or {}
    fr_in, fr_out = set(fr.get("in_scope_tasks") or []), dict(fr.get("excluded_tasks") or {})
    out_units = []
    for ref in sorted(units, key=_ref_key):
        u = dict(units[ref])
        tps = list(reattr[ref]["to"]) if ref in reattr else list(proposed.get(ref, []))
        u["topics_proposed"] = proposed.get(ref, [])
        u["reattributed"] = ref in reattr
        kept = [t for t in tps if t not in excluded]
        u["topics"] = kept
        u["topics_excluded"] = [t for t in tps if t in excluded]
        if u["kind"] == "exercise_sheet":
            if u["container"] is None or not tps:
                u["status"] = "unmapped"
            elif int(u["container"]) > cutoff:
                u["status"] = "after_cutoff"
            elif not kept:
                u["status"] = "excluded_topic_only"
            else:
                u["status"] = "eligible"
        elif u["kind"] == "practice_exam":
            u["status"] = "format_reference"
            u["format_in_scope"] = ref in fr_in
            u["format_excluded_reason"] = fr_out.get(ref)
        else:
            u["status"] = "unmapped"
        out_units.append(u)
    in_scope = sorted({t for u in out_units if u["status"] == "eligible" for t in u["topics"]})
    after = sorted({t for u in out_units if u["status"] == "after_cutoff" for t in u["topics"]} - set(in_scope))
    resolved = {
        "schema": RESOLVED_SCHEMA[0], "version": RESOLVED_SCHEMA[1], "course_id": course_id,
        "practice_target": led["practice_target"], "course_scope": led.get("course_scope"), "lineage": lineage,
        "units": out_units, "topics_in_scope": in_scope, "topics_only_after_cutoff": after,
        "excluded_topics": list(excluded.values()), "reattributions": list(reattr.values()),
        "chapter_decisions": led.get("chapter_decisions") or [], "gaps": led.get("gaps") or [],
        "method_topics": led.get("method_topics") or {}, "format_reference": fr,
        "topic_names": {t["code"]: t.get("name") for t in tax["topics"]},
        "topic_script_refs": {t["code"]: t.get("script_refs") or [] for t in tax["topics"]},
    }
    resolved["scope_hash"] = semantic_hash(resolved)
    return resolved


def write_resolved(ctx: CourseContext, resolved: dict[str, Any]) -> Path:
    p = ctx.sub("practice", "scope", "resolved", f"scope_{resolved['scope_hash'][:12]}.json")
    ctx.ws.write_immutable_json(p, resolved)
    return p


def load_resolved(ctx: CourseContext, scope_hash: str) -> dict[str, Any]:
    p = ctx.sub("practice", "scope", "resolved", f"scope_{scope_hash[:12]}.json")
    if not p.exists():
        raise ScopeError("resolved scope not found")
    r = Workspace.read_json(p)
    body = {k: v for k, v in r.items() if k != "scope_hash"}
    if semantic_hash(body) != r["scope_hash"]:
        raise ScopeError("resolved scope does not match its hash")
    return r


def verify_sources(ctx: CourseContext, resolved: dict[str, Any]) -> list[str]:
    """Recompute the task texts of the current run and report every eligible unit whose text changed."""
    units, _ = task_units(ctx)
    probs = []
    for u in resolved["units"]:
        cur = units.get(u["ref"])
        if cur is None:
            probs.append(f"{u['ref']}: task no longer present")
        elif cur["text_sha256"] != u["text_sha256"]:
            probs.append(f"{u['ref']}: task text changed")
    return probs


def _ref_key(ref: str) -> tuple:
    m = re.match(r"^sheet:(\d+)\.(\d+)$", ref)
    return (0, int(m.group(1)), int(m.group(2)), "") if m else (1, 0, 0, ref)
