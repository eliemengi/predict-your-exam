"""Rolling prospective prediction versions (Phase 6.2 infrastructure; creates NO prediction).

A future, authorised ``predict`` command (Phase 7) produces a payload; this module validates the
timing and provenance of such a version and freezes it append-only under
``predictions/frozen/versions/<target_id>/<prediction_id>/`` (git-ignored). Earlier versions are
never overwritten; every version records its own information cutoff.

Timing rules (all timestamps timezone-aware, stored in UTC):
* ``information_cutoff <= created_at``;
* ``created_at`` and the cutoff lie strictly before the *exam boundary*: the exam start if the
  start time is known, otherwise 00:00 local time (Europe/Berlin) of the exam day (conservative
  exam-day restriction);
* every registered material used must have been observed (``registered_at``) at or before the cutoff.

Local timestamps and hashes document the process; they are NOT independent cryptographic proof that
a version existed before the exam (no external timestamping is used).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from exampredict.config import PROJECT_ROOT

EXAM_TZ = ZoneInfo("Europe/Berlin")
FROZEN_DIR = PROJECT_ROOT / "predictions" / "frozen"
VERSIONS_DIR = FROZEN_DIR / "versions"
WORKFLOWS = {"A": "provisional", "B": "validated"}
REQUIRED = ("prediction_id", "target_id", "workflow", "status", "created_at", "information_cutoff", "exam_date",
            "exam_start_time", "exam_boundary", "scope_scenario", "annotation_source", "dataset", "source_documents",
            "materials", "lecture_note_extraction", "taxonomy_version", "annotation_rules", "model", "code",
            "payload_sha256")
# Phase 7: versions that belong to a controlled comparison group (scenario x evidence variant)
GROUP_REQUIRED = ("variant", "comparison_group", "fusion", "material_registry_sha256", "target_config_sha256",
                  "engine_run")
VARIANTS = ("A", "B", "C")
# <target>__vNN__<cutoff>  or, inside a comparison group, <target>__vNN__<cutoff>__<scenario>__<variant>
_ID = re.compile(r"^[a-z0-9_]+__v\d{2}__\d{8}T\d{4}Z(__[a-z0-9_]+__[A-C])?$")
_GROUP_ID = re.compile(r"^[a-z0-9_]+__v\d{2}__\d{8}T\d{4}Z$")


class VersionError(ValueError):
    pass


def _aware(ts: dt.datetime, name: str) -> dt.datetime:
    if not isinstance(ts, dt.datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise VersionError(f"{name} must be a timezone-aware datetime")
    return ts.astimezone(dt.timezone.utc)


def exam_boundary(target: dict[str, Any]) -> tuple[dt.datetime, str]:
    """(UTC instant before which a version must be frozen, how it was derived)."""
    if not target.get("exam_date"):
        raise VersionError("exam_date is not set in the target config")
    day = dt.date.fromisoformat(str(target["exam_date"]))
    start = target.get("exam_start_time")
    if start:
        hh, mm = map(int, str(start).split(":"))
        local = dt.datetime.combine(day, dt.time(hh, mm), EXAM_TZ)
        return local.astimezone(dt.timezone.utc), "exam_start_time"
    local = dt.datetime.combine(day, dt.time(0, 0), EXAM_TZ)
    return local.astimezone(dt.timezone.utc), "exam_day_00:00_local (start time unknown, conservative)"


def timing_problems(target: dict[str, Any], created_at: dt.datetime, cutoff: dt.datetime) -> list[str]:
    created, cut = _aware(created_at, "created_at"), _aware(cutoff, "information_cutoff")
    boundary, how = exam_boundary(target)
    out = []
    if cut > created:
        out.append(f"information cutoff {cut.isoformat()} lies after the creation time {created.isoformat()}")
    if created >= boundary:
        out.append(f"created at {created.isoformat()}, not before the exam boundary {boundary.isoformat()} ({how})")
    if cut >= boundary:
        out.append(f"information cutoff {cut.isoformat()} is not before the exam boundary {boundary.isoformat()}")
    return out


def material_problems(materials: list[dict[str, Any]], cutoff: dt.datetime) -> list[str]:
    cut = _aware(cutoff, "information_cutoff")
    return [f"material {m.get('material_id')} registered {m.get('registered_at')} after the cutoff"
            for m in materials if dt.datetime.fromisoformat(m["registered_at"]) > cut]


def target_dir(target_id: str, root: Path | None = None) -> Path:
    from exampredict.features.config import validate_target_id

    return (root or VERSIONS_DIR) / validate_target_id(target_id)


def list_versions(target_id: str, root: Path | None = None) -> list[dict[str, Any]]:
    d = target_dir(target_id, root)
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*/manifest.json")),
                  key=lambda r: r["created_at"]) if d.exists() else []


def _version_numbers(target_id: str, root: Path | None = None, failed_root: Path | None = None) -> set[int]:
    """Version numbers already used by frozen versions and by failed attempts (never reused)."""
    nums = set()
    dirs = [target_dir(target_id, root)]
    if failed_root is not None:
        dirs.append(failed_root / target_id)
    for d in dirs:
        for p in d.glob("*") if d.exists() else []:
            m = re.match(rf"^{re.escape(target_id)}__v(\d{{2}})__", p.name)
            if m:
                nums.add(int(m.group(1)))
    return nums


def next_prediction_id(target_id: str, cutoff: dt.datetime, root: Path | None = None,
                       failed_root: Path | None = None) -> str:
    """Next version id: one number per version or comparison group (members share it)."""
    n = max(_version_numbers(target_id, root, failed_root), default=0) + 1
    return f"{target_id}__v{n:02d}__{_aware(cutoff, 'cutoff'):%Y%m%dT%H%MZ}"


def validate_record(record: dict[str, Any], target: dict[str, Any]) -> list[str]:
    probs = [f"missing field {k}" for k in REQUIRED if k not in record]
    if probs:
        return probs
    if not _ID.match(record["prediction_id"]):
        probs.append(f"invalid prediction_id {record['prediction_id']!r}")
    if record["target_id"] != target["target_id"]:
        probs.append("target_id differs from the target config")
    wf = record["workflow"]
    if wf not in WORKFLOWS:
        probs.append(f"workflow must be one of {sorted(WORKFLOWS)}")
    elif record["status"] != WORKFLOWS[wf]:
        probs.append(f"workflow {wf} requires status {WORKFLOWS[wf]!r} (Workflow A output is never research-grade)")
    if wf == "A" and record.get("research_grade"):
        probs.append("Workflow A records can never be research-grade")
    try:
        created = dt.datetime.fromisoformat(record["created_at"])
        cutoff = dt.datetime.fromisoformat(record["information_cutoff"])
        probs += timing_problems(target, created, cutoff)
        probs += material_problems(record["materials"], cutoff)
    except (ValueError, VersionError) as e:
        probs.append(str(e))
    if (record.get("code") or {}).get("dirty") or not (record.get("code") or {}).get("commit"):
        probs.append("code must be committed (clean working tree)")
    if str(record.get("exam_date")) != str(target.get("exam_date")):
        probs.append("exam_date differs from the target config")
    if "variant" in record or "comparison_group" in record:
        probs += [f"missing field {k}" for k in GROUP_REQUIRED if k not in record]
        if record.get("variant") not in VARIANTS:
            probs.append(f"variant must be one of {VARIANTS}")
        group = str(record.get("comparison_group"))
        if not _GROUP_ID.match(group) or record["prediction_id"] != \
                f"{group}__{record['scope_scenario']}__{record.get('variant')}":
            probs.append("prediction_id must be <comparison_group>__<scenario>__<variant>")
    return probs


def freeze(record: dict[str, Any], payload: dict[str, Any], target: dict[str, Any],
           root: Path | None = None) -> Path:
    """Validate and write a version (exclusive create; an existing version is never touched)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    if record.get("payload_sha256") != hashlib.sha256(blob).hexdigest():
        raise VersionError("payload_sha256 does not match the payload")
    probs = validate_record(record, target)
    if probs:
        raise VersionError("; ".join(probs))
    out = target_dir(record["target_id"], root) / record["prediction_id"]
    out.mkdir(parents=True, exist_ok=False)          # FileExistsError: never overwrite a version
    with (out / "payload.json").open("xb") as fh:
        fh.write(blob)
    with (out / "manifest.json").open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(record, indent=1, ensure_ascii=False, default=str))
    return out


def verify_versions(target_id: str, root: Path | None = None, groups_root: Path | None = None) -> list[str]:
    """Every frozen payload must still match its recorded hash; every comparison group must be complete
    (its manifest lists exactly the member versions, with matching hashes)."""
    probs = []
    members: dict[str, set[str]] = {}
    for p in sorted(target_dir(target_id, root).glob("*/manifest.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        pay = p.parent / "payload.json"
        if not pay.exists() or hashlib.sha256(pay.read_bytes()).hexdigest() != rec.get("payload_sha256"):
            probs.append(f"{rec.get('prediction_id')}: payload missing or modified")
        if rec.get("comparison_group"):
            members.setdefault(rec["comparison_group"], set()).add(rec["prediction_id"])
    for gid, ids in sorted(members.items()):
        g = group_path(target_id, gid, groups_root)
        if not g.exists():
            probs.append(f"group {gid}: manifest missing (incomplete freeze)")
            continue
        grp = json.loads(g.read_text(encoding="utf-8"))
        listed = {m["prediction_id"]: m["payload_sha256"] for m in grp["members"]}
        if set(listed) != ids:
            probs.append(f"group {gid}: members differ from the frozen versions")
        for pid in ids & set(listed):
            rec = json.loads((target_dir(target_id, root) / pid / "manifest.json").read_text(encoding="utf-8"))
            if rec["payload_sha256"] != listed[pid]:
                probs.append(f"group {gid}: hash of {pid} differs from the group manifest")
    return probs


# --------------------------------------------------------------------------- comparison groups (Phase 7)
GROUPS_DIR = FROZEN_DIR / "groups"
FAILED_DIR = PROJECT_ROOT / "predictions" / "failed"


def group_path(target_id: str, group_id: str, groups_root: Path | None = None) -> Path:
    from exampredict.features.config import validate_target_id

    if not _GROUP_ID.match(group_id):
        raise VersionError(f"invalid comparison group id {group_id!r}")
    return (groups_root or GROUPS_DIR) / validate_target_id(target_id) / f"{group_id}.json"


def list_groups(target_id: str, groups_root: Path | None = None) -> list[dict[str, Any]]:
    from exampredict.features.config import validate_target_id

    d = (groups_root or GROUPS_DIR) / validate_target_id(target_id)
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")),
                  key=lambda g: g["created_at"]) if d.exists() else []


def canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")


def freeze_group(items: list[tuple[dict[str, Any], dict[str, Any]]], group: dict[str, Any], target: dict[str, Any],
                 root: Path | None = None, groups_root: Path | None = None, failed_root: Path | None = None,
                 now: dt.datetime | None = None) -> Path:
    """Freeze all members of a comparison group, or none of them.

    1. every (record, payload) is validated and written to a staging directory;
    2. just before publishing, the exam-day safeguard is re-checked against the real clock;
    3. each staged version directory is renamed into place (rename fails if the target exists:
       nothing is ever overwritten);
    4. the group manifest is created last (exclusive create) - a group without manifest is incomplete
       and reported by ``verify_versions``.
    Any failure before step 3 moves the staged files to ``predictions/failed/`` with an error record."""
    import shutil
    import traceback

    tid, gid = target["target_id"], group["comparison_group"]
    vroot = target_dir(tid, root)
    stage = vroot.parent / ".staging" / gid
    failed = (failed_root or FAILED_DIR) / tid / gid
    gpath = group_path(tid, gid, groups_root)
    if gpath.exists() or failed.exists() or any((vroot / r["prediction_id"]).exists() for r, _ in items):
        raise VersionError(f"comparison group {gid} already exists (frozen or failed); never overwritten")
    stage.mkdir(parents=True, exist_ok=False)
    try:
        members = []
        for record, payload in items:
            blob = canonical(payload)
            if record.get("payload_sha256") != hashlib.sha256(blob).hexdigest():
                raise VersionError(f"{record.get('prediction_id')}: payload_sha256 does not match the payload")
            if record.get("comparison_group") != gid:
                raise VersionError(f"{record.get('prediction_id')}: belongs to another comparison group")
            probs = validate_record(record, target)
            if probs:
                raise VersionError(f"{record['prediction_id']}: " + "; ".join(probs))
            d = stage / record["prediction_id"]
            d.mkdir(exist_ok=False)
            with (d / "payload.json").open("xb") as fh:
                fh.write(blob)
            with (d / "manifest.json").open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(record, indent=1, ensure_ascii=False, default=str))
            members.append({"prediction_id": record["prediction_id"], "scope_scenario": record["scope_scenario"],
                            "variant": record["variant"], "payload_sha256": record["payload_sha256"]})
        if len({m["prediction_id"] for m in members}) != len(members):
            raise VersionError("duplicate member ids in the comparison group")
        clock = _aware(now or dt.datetime.now(dt.timezone.utc), "now")
        boundary, how = exam_boundary(target)
        if clock >= boundary:
            raise VersionError(f"exam-day safeguard: now {clock.isoformat()} is not before {boundary.isoformat()} "
                               f"({how})")
    except Exception as e:
        failed.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage), str(failed))
        (failed / "error.json").write_text(json.dumps(
            {"comparison_group": gid, "failed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
             "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=5),
             "note": "failed attempt kept for the record; it is NOT a frozen prediction"}, indent=1),
            encoding="utf-8")
        raise
    vroot.mkdir(parents=True, exist_ok=True)
    for m in members:
        (stage / m["prediction_id"]).rename(vroot / m["prediction_id"])   # fails if the target exists
    stage.rmdir()
    gpath.parent.mkdir(parents=True, exist_ok=True)
    doc = {**group, "members": members}
    with gpath.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
    return gpath


def plan(target: dict[str, Any], now: dt.datetime | None = None) -> dict[str, Any]:
    """Timing overview for the owner (no prediction)."""
    now = _aware(now or dt.datetime.now(dt.timezone.utc), "now")
    boundary, how = exam_boundary(target)
    return {"target_id": target["target_id"], "exam_date": target.get("exam_date"),
            "exam_start_time": target.get("exam_start_time"), "exam_boundary_utc": boundary.isoformat(),
            "exam_boundary_local": boundary.astimezone(EXAM_TZ).isoformat(), "boundary_rule": how,
            "now_utc": now.isoformat(), "freeze_possible_now": now < boundary,
            "hours_left": round((boundary - now).total_seconds() / 3600, 1)}
