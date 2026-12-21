"""Private course taxonomy proposals with version lineage, plus task-to-topic proposals.

A proposal is derived from the course's own materials (not a guessed syllabus), stays ``proposed``
until the owner confirms it, and is exported in the annotation-compatible shape so that
``exampredict.annotation.load_taxonomy(path)`` can load it. Topic codes, names and match terms are
course data and live only in the private workspace.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from exampredict.course.contracts import SCHEMA
from exampredict.course.registry import CourseContext
from exampredict.course.store import Workspace, sha256_file

_FILE = re.compile(r"^proposal_v(\d+)\.yaml$")
_TT_FILE = re.compile(r"^task_topics_v(\d+)\.yaml$")
SCOPE = ("in_scope_candidate", "uncertain", "out_of_scope_candidate")
VALIDATION = ("exact", "structural", "bounded", "template", "human")


def _latest(d: Path, rx: re.Pattern[str]) -> Path | None:
    if not d.exists():
        return None
    best = None
    for p in d.iterdir():
        m = rx.match(p.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best[1] if best else None


def latest_proposal(ctx: CourseContext) -> tuple[dict[str, Any] | None, str | None]:
    p = _latest(ctx.sub("taxonomy"), _FILE)
    return (Workspace.read_yaml(p), sha256_file(p)) if p else (None, None)


def latest_task_topics(ctx: CourseContext) -> tuple[dict[str, Any] | None, str | None]:
    p = _latest(ctx.sub("taxonomy"), _TT_FILE)
    return (Workspace.read_yaml(p), sha256_file(p)) if p else (None, None)


def ref(raw: dict[str, Any]) -> str:
    return f"{raw['taxonomy_id']}@{raw['taxonomy_version']}"


def validate(raw: dict[str, Any], script_sections: set[str] | None = None,
             capability_ids: set[str] | None = None) -> list[str]:
    errs: list[str] = []
    name, ver = SCHEMA["taxonomy"]
    if raw.get("schema") != name or raw.get("version") != ver:
        return [f"expected {name} v{ver}"]
    if raw.get("status") not in ("proposed", "owner_confirmed"):
        errs.append("status must be proposed (or owner_confirmed after the owner's decision)")
    if raw.get("status") == "owner_confirmed" and not raw.get("confirmed_by_owner_at"):
        errs.append("owner_confirmed needs confirmed_by_owner_at")
    v = raw.get("taxonomy_version")
    if not isinstance(v, int) or v < 1:
        errs.append("taxonomy_version must be a positive integer")
    elif v > 1 and not raw.get("parent_version"):
        errs.append("a later version must name its parent_version (lineage)")
    if v and v > 1 and not raw.get("changes"):
        errs.append("a later version must list its changes")
    tts = {t["code"]: t for t in raw.get("task_types") or []}
    for t in tts.values():
        for c in t.get("capabilities") or []:
            if capability_ids is not None and c not in capability_ids:
                errs.append(f"task type {t['code']}: unknown capability {c!r}")
        if t.get("validation") is not None and t["validation"] not in VALIDATION:
            errs.append(f"task type {t['code']}: validation must be one of {VALIDATION}")
    topics = raw.get("topics") or []
    codes = [t.get("code") for t in topics]
    if len(set(codes)) != len(codes):
        errs.append("duplicate topic codes")
    known = set(codes)
    for t in topics:
        c = t.get("code")
        if t.get("parent") and t["parent"] not in known:
            errs.append(f"{c}: unknown parent {t['parent']}")
        for p in t.get("prerequisites") or []:
            if p not in known:
                errs.append(f"{c}: unknown prerequisite {p}")
        for tt in t.get("task_types") or []:
            if tt not in tts:
                errs.append(f"{c}: unknown task type {tt}")
        for s in t.get("script_refs") or []:
            if script_sections is not None and str(s) not in script_sections:
                errs.append(f"{c}: script section {s} does not exist")
        if t.get("scope_proposal", "uncertain") not in SCOPE:
            errs.append(f"{c}: scope_proposal must be one of {SCOPE}")
    parent = {t["code"]: t.get("parent") for t in topics}
    for c in parent:
        seen, cur = set(), c
        while cur:
            if cur in seen:
                errs.append(f"{c}: parent cycle")
                break
            seen.add(cur)
            cur = parent.get(cur)
    return errs


def validate_task_topics(tt: dict[str, Any], taxonomy: dict[str, Any], refs: set[str]) -> list[str]:
    errs: list[str] = []
    name, ver = SCHEMA["task_topics"]
    if tt.get("schema") != name or tt.get("version") != ver:
        return [f"expected {name} v{ver}"]
    if tt.get("taxonomy") != ref(taxonomy):
        errs.append(f"task topics refer to {tt.get('taxonomy')!r}, latest taxonomy is {ref(taxonomy)!r}")
    if tt.get("human_verification") is not False:
        errs.append("human_verification must be false")
    topics = {t["code"] for t in taxonomy.get("topics") or []}
    types = {t["code"] for t in taxonomy.get("task_types") or []}
    seen = set()
    for it in tt.get("items") or []:
        r = it.get("ref")
        if r in seen:
            errs.append(f"duplicate ref {r}")
        seen.add(r)
        if r not in refs:
            errs.append(f"unknown task ref {r}")
        for c in it.get("topics") or []:
            if c not in topics:
                errs.append(f"{r}: unknown topic {c}")
        for c in it.get("task_types") or []:
            if c not in types:
                errs.append(f"{r}: unknown task type {c}")
        if not it.get("topics"):
            errs.append(f"{r}: no topic (use an explicit 'unmapped' gap entry instead)")
    return errs


def export_annotation_shape(raw: dict[str, Any]) -> dict[str, Any]:
    """The shape ``exampredict.annotation.load_taxonomy`` reads (topics with code/name/parent, task types)."""
    return {"taxonomy_id": raw["taxonomy_id"], "version": raw["taxonomy_version"],
            "status": raw.get("status"),
            "topics": [{"code": t["code"], "name": t["name"], "parent": t.get("parent")} for t in raw["topics"]],
            "task_types": [{"code": t["code"], "name": t["name"]} for t in raw.get("task_types") or []]}


def term_match(raw: dict[str, Any], text: str) -> list[str]:
    """Fallback task->topic proposal by the proposal's own match terms (course data, case-insensitive)."""
    low = text.lower()
    out = []
    for t in raw.get("topics") or []:
        if any(term.lower() in low for term in t.get("match_terms") or []):
            out.append(t["code"])
    return out
