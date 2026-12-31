"""Copy of a course store into the tables of migration 0005. Repeatable: known records are skipped, a record that differs from
its stored row is an error (records are append-only), and nothing is updated or removed."""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from exampredict.backend.contracts import BackendError
from exampredict.backend.service import Backend
from exampredict.backend.store import ModelStore, ScopeStore, digest
from exampredict.db import course_models as T

PATH_KEYS = ("locations", "path", "file", "artifact_path")


class ImportConflict(BackendError):
    pass


def jsonable(x: Any) -> Any:
    """Plain JSON without NaN (PostgreSQL refuses it) and without dates."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    return x if x is None or isinstance(x, (str, int, float, bool)) else str(x)


def _add(s: Session, counts: dict[str, int], cls: Any, key: dict[str, Any], values: dict[str, Any]) -> Any:
    row = s.scalar(select(cls).filter_by(**key))
    if row is not None:
        for k, v in values.items():
            if k in ("sha256", "status", "points", "name", "role", "kind", "level") and getattr(row, k) != v:
                raise ImportConflict(f"{cls.__tablename__} {key}: the stored {k} differs; records are never changed")
        return row
    row = cls(**key, **values)
    s.add(row)
    s.flush()
    counts[cls.__tablename__] = counts.get(cls.__tablename__, 0) + 1
    return row


def require_tables(s: Session) -> None:
    have = set(inspect(s.connection()).get_table_names())
    if miss := [t.name for t in T.TABLES if t.name not in have]:
        raise BackendError(f"the database has no table {miss[0]}; run the migrations first (alembic upgrade head)")


def import_course(s: Session, b: Backend, course_id: str, workspace: str = "local") -> dict[str, int]:
    """Number of new rows per table. The caller commits."""
    require_tables(s)
    course, n = b.course(course_id), {}
    ws = _add(s, n, T.Workspace, {"slug": workspace}, {})
    c = _add(s, n, T.BackendCourse, {"workspace_id": ws.id, "key": course.course_id},
             {"name": course.name, "module_code": course.module, "language": course.language})
    of = {"course_id": c.id}
    for t in course.targets:
        data = jsonable(t.data)
        _add(s, n, T.CourseTarget, {**of, "target_id": t.target_id, "sha256": digest(data)}, {"state": t.state, "data": data})
    k = jsonable(b.knowledge(course_id))
    _add(s, n, T.CourseCatalogue, {**of, "catalogue_id": k["catalogue_id"], "version": k["version"], "sha256": digest(k)}, {"data": k})
    for t in k["topics"]:
        _add(s, n, T.CourseTopic, {**of, "key": t["id"]}, {"name": t["name"]})
    inv, seen = b.inventory(course_id), {}
    for v in inv.versions():
        for d in inv.load(v)["documents"]:
            if seen.get(d["sha256"]) != d:
                seen[d["sha256"]] = d
                _add(s, n, T.CourseDocument, {**of, "sha256": d["sha256"], "inventory_version": v},
                     {**{f: d.get(f) for f in ("name", "role", "pages", "semester", "author", "note")},
                      "unit": str(d["unit"]) if d.get("unit") is not None else None, "locations": len(d.get("locations") or [])})
    _records(s, n, of, b, course_id)
    store = ModelStore(course.store)
    for m in store.list():
        r = store.load(m["model_id"])
        _add(s, n, T.CourseModelVersion, {**of, "model_id": r["model_id"]},
             {"evaluation_run": r["body"].get("evaluation"), "method": r["body"].get("method"), "method_kind": r["body"].get("method_kind"),
              "created_at": r["created_at"], "sha256": r["sha256"], "environment": jsonable(r["environment"]), "body": jsonable(r["body"])})
    scopes = ScopeStore(course.store)
    for x in scopes.list():
        for v in range(1, x["version"] + 1):
            r = scopes.load(x["name"], v)
            _add(s, n, T.CourseScope, {**of, "name": x["name"], "version": v},
                 {"purpose": r["body"]["purpose"], "created_at": r["created_at"], "sha256": r["sha256"],
                  "request": jsonable(r["body"]["request"]), "catalogue": jsonable(r["body"]["catalogue"])})
    return n


def _records(s: Session, n: dict[str, int], of: dict[str, Any], b: Backend, course_id: str) -> None:
    """What only the course knows: events, runs, task families, forecasts, generated papers (optional capability)."""
    a = b.adapter(course_id)
    if "records" not in a.capabilities:
        return
    rec = a.records()
    for f in rec.get("task_families", []):
        _add(s, n, T.CourseTaskFamily, {**of, "name": f["name"], "version": str(f["version"])}, {"level": f["level"], "data": jsonable(f)})
    for i, e in enumerate(rec.get("events", []), 1):
        ev = _add(s, n, T.CourseExamEvent, {**of, "corpus_id": rec["corpus_id"], "key": e["key"]},
                  {"position": i, "kind": e["kind"], **{f: e.get(f) for f in ("semester", "era", "provenance", "total_points")}})
        for it in e["items"]:
            _add(s, n, T.CourseExamItem, {"event_id": ev.id, "task": str(it["task"]), "part": str(it["part"])},
                 {"points": it["points"], "topics": jsonable(it["topics"]), "method": it.get("method"), "status": it["status"]})
    for r in rec.get("runs", []):
        res = jsonable(r["result"])
        _add(s, n, T.CourseRun, {**of, "run_id": r["run_id"]}, {"kind": r["kind"], "corpus_id": r.get("corpus_id"), "status": r["status"],
                                                                "sha256": digest(res), "result": res})
    for p in rec.get("predictions", []):
        body = jsonable(p["payload"])
        _add(s, n, T.CoursePrediction, {**of, "key": p["key"]}, {"target_id": p["target_id"], "model_id": p.get("model_id"), "status": p["status"],
                                                                 "frozen_at": p["frozen_at"], "sha256": digest(body), "payload": body})
    for g in rec.get("generations", []):
        man = jsonable(g)
        _add(s, n, T.CourseGenerationRun, {**of, "label": g["label"]}, {"seed": int(g["seed"]), "model_id": g.get("model_id"),
                                                                       "commit": g.get("commit"), "sha256": digest(man), "manifest": man})


def dry_run(b: Backend, course_id: str) -> dict[str, int]:
    """The complete import into an empty in-memory database: shows what would be stored and touches no server."""
    from sqlalchemy import create_engine

    engine = create_engine("sqlite://")
    T.Base.metadata.create_all(engine, tables=T.TABLES)
    with Session(engine) as s:
        first = import_course(s, b, course_id)
        if again := import_course(s, b, course_id):
            raise ImportConflict(f"the import is not repeatable: {again}")
        for t in T.TABLES:
            for row in s.execute(select(t)).mappings():
                if "\\u0000" in json.dumps(dict(row), default=str, allow_nan=False):
                    raise ImportConflict(f"{t.name}: a text holds a NUL character")
                for c in t.columns:                          # SQLite does not enforce lengths, PostgreSQL does
                    if (size := getattr(c.type, "length", None)) and row[c.name] is not None and len(row[c.name]) > size:
                        raise ImportConflict(f"{t.name}.{c.name}: value longer than {size} characters")
    engine.dispose()
    return first


def command(course_id: str, dry: bool, workspace: str = "local", b: Backend | None = None) -> dict[str, int]:
    """``exampredict db-import``"""
    from sqlalchemy.exc import SQLAlchemyError

    from exampredict.db.session import session_scope
    b = b or Backend()
    if dry:
        return dry_run(b, course_id)
    try:
        with session_scope() as s:
            return import_course(s, b, course_id, workspace)
    except SQLAlchemyError as e:
        raise BackendError(f"database not available or not usable ({type(e).__name__}); nothing was stored") from e
