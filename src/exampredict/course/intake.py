"""Safe inventory of declared input folders: identity, provenance, revisions, missing/changed sources.

Originals are read only. Nothing is copied: a source is a reference (root label + exact relative
path) plus its sha256. Unicode names are preserved exactly; matching uses NFC only as a key.
Links, junctions and other reparse points are never followed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from exampredict.course import ids
from exampredict.course.contracts import SCHEMA, IntakeDeclaration, check_schema
from exampredict.course.registry import CourseContext
from exampredict.course.store import Workspace, is_link_like, nfc, sha256_file, utcnow

SUPPORTED_SUFFIXES = (".pdf",)


def enumerate_root(root: Path) -> tuple[list[tuple[str, Path]], list[dict[str, Any]]]:
    """Regular files below ``root`` as (relative posix path, absolute path); skipped entries with reasons."""
    root = root.resolve()
    found: list[tuple[str, Path]] = []
    skipped: list[dict[str, Any]] = []
    if is_link_like(root):
        raise ValueError("input root is a link or reparse point")
    stack = [root]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            entries = sorted(it, key=lambda e: e.name)
        for e in entries:
            p = Path(e.path)
            rel = p.relative_to(root).as_posix()
            if is_link_like(p):
                skipped.append({"rel_path": rel, "reason": "link_or_reparse_point"})
            elif e.is_dir(follow_symlinks=False):
                stack.append(p)
            elif e.is_file(follow_symlinks=False):
                found.append((rel, p))
            else:
                skipped.append({"rel_path": rel, "reason": "not_a_regular_file"})
    return sorted(found), skipped


def load_sources(ctx: CourseContext) -> dict[str, dict[str, Any]]:
    d = ctx.sub("sources")
    out = {}
    if d.exists():
        for p in sorted(d.glob("src_*.json")):
            s = Workspace.read_json(p)
            check_schema(s, "source")
            out[s["source_id"]] = s
    return out


def save_source(ctx: CourseContext, s: dict[str, Any]) -> None:
    check_schema(s, "source")
    ctx.ws.write_json(ctx.sub("sources", f"{s['source_id']}.json"), s)


def source_path(decl: IntakeDeclaration, s: dict[str, Any]) -> Path:
    return decl.root_paths()[s["root_label"]] / s["rel_path"]


def inventory(ctx: CourseContext, decl: IntakeDeclaration, run_id: str) -> dict[str, Any]:
    """Update source records from the declared roots. Returns a summary (no timestamps in the semantic part)."""
    ctx.ws.guard_inputs(list(decl.root_paths().values()))
    existing = load_sources(ctx)
    by_loc = {(s["root_label"], nfc(s["rel_path"])): sid for sid, s in existing.items()}
    seen: set[str] = set()
    events: list[dict[str, Any]] = []
    skipped_all: list[dict[str, Any]] = []
    scanned: list[tuple[str, str, Path, str, int]] = []
    for label, root in decl.root_paths().items():
        if not root.exists():
            skipped_all.append({"root": label, "reason": "root_missing"})
            continue
        files, skipped = enumerate_root(root)
        skipped_all += [{"root": label, **s} for s in skipped]
        for rel, p in files:
            scanned.append((label, rel, p, sha256_file(p), p.stat().st_size))
    found_locs = {(label, nfc(rel)) for label, rel, *_ in scanned}
    # sources whose location vanished are rename candidates (matched by identical bytes)
    vanished = {sid: s for sid, s in existing.items() if (s["root_label"], nfc(s["rel_path"])) not in found_locs}
    vanished_by_sha: dict[str, list[str]] = {}
    for sid, s in vanished.items():
        vanished_by_sha.setdefault(s["sha256"], []).append(sid)
    now = utcnow()
    name, ver = SCHEMA["source"]
    for label, rel, p, sha, size in scanned:
        kind, pattern = decl.declared_kind(label, rel)
        stmts = [{k: v for k, v in st.items() if k != "match"} | {"matched_by": st["match"]}
                 for st in decl.statements_for(label, rel)]
        sid = by_loc.get((label, nfc(rel)))
        if sid is None and vanished_by_sha.get(sha):
            sid = vanished_by_sha[sha].pop(0)
            s = existing[sid]
            s["rename_history"].append({"from": s["rel_path"], "to": rel, "run_id": run_id, "at": now})
            s["rel_path"], s["root_label"] = rel, label
            events.append({"event": "renamed", "source_id": sid})
        if sid is None:
            sid = ids.new_id("source")
            rev = ids.new_id("revision")
            s = {"schema": name, "version": ver, "source_id": sid, "root_label": label, "rel_path": rel,
                 "file_name": rel.rsplit("/", 1)[-1], "size": size, "sha256": sha, "status": "present",
                 "current_revision": rev,
                 "revisions": [{"revision_id": rev, "sha256": sha, "size": size, "first_seen_run": run_id,
                                "first_seen_at": now}],
                 "rename_history": [], "first_seen_run": run_id}
            events.append({"event": "new", "source_id": sid})
        else:
            s = existing[sid]
            if s["sha256"] != sha:
                rev = ids.new_id("revision")
                s["revisions"].append({"revision_id": rev, "sha256": sha, "size": size, "first_seen_run": run_id,
                                       "first_seen_at": now})
                s.update(sha256=sha, size=size, current_revision=rev)
                events.append({"event": "content_changed", "source_id": sid})
            elif s["status"] != "present":
                events.append({"event": "reappeared", "source_id": sid})
            s["status"] = "present"
        s["file_name"] = rel.rsplit("/", 1)[-1]
        s["supported"] = p.suffix.lower() in SUPPORTED_SUFFIXES
        s["declared_kind"] = kind
        s["declared_by"] = pattern
        s["statements"] = stmts
        save_source(ctx, s)
        seen.add(sid)
    for sid, s in existing.items():
        if sid not in seen and s["status"] != "missing":
            s["status"] = "missing"
            events.append({"event": "missing", "source_id": sid})
            save_source(ctx, s)
    sources = load_sources(ctx)
    present = {sid: s for sid, s in sources.items() if s["status"] == "present"}
    same_bytes: dict[str, list[str]] = {}
    for sid, s in present.items():
        same_bytes.setdefault(s["sha256"], []).append(sid)
    return {"sources": sorted(present), "missing": sorted(sid for sid, s in sources.items() if s["status"] == "missing"),
            "identical_content_groups": sorted(sorted(v) for v in same_bytes.values() if len(v) > 1),
            "skipped": skipped_all, "events": sorted(events, key=lambda e: (e["event"], e["source_id"])),
            "total_bytes": sum(s["size"] for s in present.values())}
