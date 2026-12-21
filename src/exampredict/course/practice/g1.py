"""Append-only G1 decision records (schema pye_g1_decisions v2).

The G1 template written by ``review build`` stays untouched: a record is a separate, immutable file under
``review/g1/<run>/records/`` that cites the template by hash. A record separates facts the owner supplied
from engineering choices the owner delegated, names its source (an owner instruction) and keeps the actual
time of recording. ``decided_by`` is a role, never a forged name or signature.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from exampredict.course.registry import CourseContext
from exampredict.course.store import StoreError, Workspace, semantic_hash, sha256_file, utcnow

SCHEMA_NAME, SCHEMA_VERSION = "pye_g1_decisions", 2
TEMPLATE_FILE = "G1_decisions_template.yaml"
BASIS = ("owner_supplied", "delegated_engineering")
DECIDED_BY = ("owner", "owner_via_instruction")
SOURCE_KINDS = ("owner_instruction", "owner_edited_template")

_NAME_LIKE = re.compile(r"^[A-Z][a-z]+ [A-Z][a-z]+$")


class G1Error(StoreError):
    pass


def records_dir(ctx: CourseContext, run_id: str) -> Path:
    return ctx.sub("review", "g1", run_id, "records")


def validate(rec: dict[str, Any]) -> list[str]:
    """Structure only; the decision keys come from the course's G1 template and the allowed values from the
    record's ``vocabulary`` (course data: the template's options plus any values the owner's instruction adds)."""
    errs: list[str] = []
    if rec.get("schema") != SCHEMA_NAME or rec.get("version") != SCHEMA_VERSION:
        return [f"expected {SCHEMA_NAME} v{SCHEMA_VERSION}"]
    for k in ("run_id", "recorded_at", "recorded_by", "decided_by", "source", "template", "decisions", "vocabulary"):
        if rec.get(k) in (None, "", {}):
            errs.append(f"missing {k}")
    if rec.get("decided_by") not in DECIDED_BY:
        errs.append(f"decided_by must be one of {DECIDED_BY} (a role, never a name or signature)")
    if rec.get("signature") is not None:
        errs.append("signature must stay null: an agent never signs for the owner")
    src = rec.get("source") or {}
    if src.get("kind") not in SOURCE_KINDS:
        errs.append("source.kind invalid")
    tpl = rec.get("template") or {}
    if not tpl.get("sha256") or tpl.get("modified") is not False:
        errs.append("template must be cited by hash and must be unmodified")
    dec = rec.get("decisions") or {}
    voc = rec.get("vocabulary") or {}
    keys = set(tpl.get("decision_keys") or [])
    if keys and set(dec) != keys:
        errs.append(f"decisions must cover exactly the template keys (missing {sorted(keys - set(dec))}, "
                    f"unknown {sorted(set(dec) - keys)})")
    if keys and set(voc) != keys:
        errs.append("vocabulary must cover exactly the template keys")
    for key, d in dec.items():
        if not isinstance(d, dict) or "value" not in d:
            errs.append(f"{key}: needs value")
            continue
        allowed = voc.get(key)
        if allowed is not None and d["value"] not in allowed:
            errs.append(f"{key}: value {d['value']!r} not in the vocabulary")
        if allowed is None and not isinstance(d["value"], str):
            errs.append(f"{key}: free-text value expected")
        if d.get("basis") not in BASIS:
            errs.append(f"{key}: basis must be one of {BASIS}")
        for k2, sub in (d.get("delegated") or {}).items():
            if not isinstance(sub, dict) or sub.get("basis") != "delegated_engineering":
                errs.append(f"{key}.delegated.{k2}: must be marked delegated_engineering")
    for k in ("decided_by", "recorded_by"):
        if isinstance(rec.get(k), str) and _NAME_LIKE.match(rec[k]):
            errs.append(f"{k} looks like a personal name")
    return errs


def build(ctx: CourseContext, run_id: str, decisions: dict[str, Any], *, vocabulary: dict[str, Any],
          source: dict[str, Any], recorded_by: str, derived: dict[str, Any] | None = None,
          notes: str | None = None) -> dict[str, Any]:
    tpl = ctx.sub("review", "g1", run_id, TEMPLATE_FILE)
    if not tpl.exists():
        raise G1Error("no G1 template for this run (run `review build` first)")
    raw = Workspace.read_yaml(tpl)
    unfilled = raw.get("decided_by") is None and all(v is None for v in (raw.get("decisions") or {}).values())
    rec = {"schema": SCHEMA_NAME, "version": SCHEMA_VERSION, "course_id": ctx.course_id, "run_id": run_id,
           "recorded_at": utcnow(), "recorded_by": recorded_by, "decided_by": "owner_via_instruction",
           "signature": None, "source": source,
           "template": {"file": TEMPLATE_FILE, "sha256": sha256_file(tpl), "schema_version": raw.get("version"),
                        "modified": False, "left_blank": unfilled,
                        "decision_keys": sorted((raw.get("decisions") or {}).keys())},
           "vocabulary": vocabulary, "decisions": decisions, "derived": derived or {}, "notes": notes}
    errs = validate(rec)
    if errs:
        raise G1Error("; ".join(errs))
    return rec


def write(ctx: CourseContext, rec: dict[str, Any]) -> Path:
    errs = validate(rec)
    if errs:
        raise G1Error("; ".join(errs))
    h = semantic_hash(rec)
    p = records_dir(ctx, rec["run_id"]) / f"g1_record_{h[:12]}.json"
    with ctx.ws.lock(f"g1-{ctx.course_id}", "g1 record"):
        ctx.ws.write_immutable_json(p, {**rec, "record_hash": h})
    return p


def load_all(ctx: CourseContext, run_id: str) -> list[dict[str, Any]]:
    d = records_dir(ctx, run_id)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("g1_record_*.json")):
        rec = Workspace.read_json(p)
        body = {k: v for k, v in rec.items() if k != "record_hash"}
        if semantic_hash(body) != rec.get("record_hash") or not p.name.startswith(f"g1_record_{rec['record_hash'][:12]}"):
            raise G1Error(f"record {p.name} does not match its hash")
        errs = validate(body)
        if errs:
            raise G1Error(f"record {p.name} invalid: {errs}")
        out.append(rec)
    return sorted(out, key=lambda r: r["recorded_at"])


def latest(ctx: CourseContext, run_id: str) -> dict[str, Any] | None:
    recs = load_all(ctx, run_id)
    return recs[-1] if recs else None


def template_unmodified(ctx: CourseContext, rec: dict[str, Any]) -> bool:
    tpl = ctx.sub("review", "g1", rec["run_id"], TEMPLATE_FILE)
    return tpl.exists() and sha256_file(tpl) == rec["template"]["sha256"]
