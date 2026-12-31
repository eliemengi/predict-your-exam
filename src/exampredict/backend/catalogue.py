"""Publishing a teaching unit: writes the next catalogue version; earlier versions stay as they are."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import yaml

from exampredict.backend.contracts import BackendError
from exampredict.studyscope import latest_version, load_catalogue


def _row(d: dict[str, Any]) -> str:
    """One entry per line, as in the hand-written catalogues."""
    def val(v: Any) -> str:
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if v is None or isinstance(v, bool):
            return {None: "null", True: "true", False: "false"}[v]
        if isinstance(v, dt.date):
            return v.isoformat()
        return json.dumps(v, ensure_ascii=False) if isinstance(v, str) else str(v)
    return "  - {" + ", ".join(f"{k}: {val(v)}" for k, v in d.items()) + "}"


def publish_unit(path: Path, unit: dict[str, Any], concepts: list[str], new_concepts: list[dict[str, Any]] | None = None
                 ) -> Path:
    """``unit``: id, title, topics, optional published_on and taught. ``concepts``: catalogue concepts without a unit
    that this unit introduces. An already published unit is refused, so nothing is silently redefined."""
    path = latest_version(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    uid = str(unit.get("id") or "")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,16}", uid) or not unit.get("title"):
        raise BackendError("a unit needs an id and a title")
    if any(str(u["id"]) == uid for u in raw["units"]):
        raise BackendError(f"unit {uid} is already in {path.name}")
    by = {c["id"]: c for c in raw["concepts"]}
    for c in concepts:
        if c not in by:
            raise BackendError(f"unknown concept {c!r}")
        if by[c]["unit"] is not None:
            raise BackendError(f"concept {c} already belongs to unit {by[c]['unit']}")
        by[c]["unit"] = uid
    for n in new_concepts or []:
        if n["id"] in by:
            raise BackendError(f"concept {n['id']} exists already")
        raw["concepts"].append({"id": n["id"], "name": n["name"], "topic": n["topic"], "unit": uid})
    raw["units"].append({"id": uid, "title": unit["title"], "topics": list(unit.get("topics") or []),
                         **{k: unit[k] for k in ("published_on", "taught") if unit.get(k)}})
    old = raw["version"]
    raw["version"] = old + 1
    head = f"# Version {old + 1}: unit {uid} added to {path.name}. Concepts and conventions: see the first version."
    lines = [head, *(f"{k}: {json.dumps(raw[k], ensure_ascii=False)}" for k in ("catalogue_id", "version", "module", "semester"))]
    for k in ("notes",):
        if raw.get(k):
            lines += [f"{k}:", *(f"  - {json.dumps(x, ensure_ascii=False)}" for x in raw[k])]
    for k in ("topics", "units", "concepts"):
        lines += [f"{k}:", *(_row(x) for x in raw[k])]
    out = path.with_name(re.sub(r"_v\d+$", f"_v{old + 1}", path.stem) + ".yaml")
    with out.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    try:
        load_catalogue(out)                                 # must be a valid catalogue
    except Exception:
        out.unlink()
        raise
    return out
