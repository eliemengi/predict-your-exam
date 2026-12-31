"""Course registry: ``config/courses/<course_id>.yaml`` (public) and ``data/courses/<course_id>/course.yaml`` (private, never
committed). Both have the same format; an id may exist only once."""
from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.backend.contracts import TARGET_STATES, BackendError, CourseAdapter
from exampredict.config import CONFIG_DIR, PROJECT_ROOT

COURSES_DIR = CONFIG_DIR / "courses"
PRIVATE_DIR = PROJECT_ROOT / "data" / "courses"
_ID = re.compile(r"[a-z][a-z0-9_]{1,40}")
_ADAPTER = re.compile(r"exampredict(\.[a-z_][a-z0-9_]*)+:[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Target:
    target_id: str
    path: Path
    state: str
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        keys = ("module", "semester", "exam_kind", "exam_date", "exam_start_time", "exam_date_status", "duration_minutes",
                "total_points", "lecturer", "responsible_author")
        out = {"target_id": self.target_id, "state": self.state, **{k: self.data.get(k) for k in keys}}
        out["exam_date"] = str(out["exam_date"]) if out["exam_date"] else None
        out["scope_confirmed"] = bool((self.data.get("scope") or {}).get("confirmed"))
        return out


@dataclass(frozen=True)
class Course:
    course_id: str
    name: str
    module: str
    language: str
    store: Path                                # private data of the course (git-ignored)
    adapter: str
    targets: tuple[Target, ...]

    @property
    def active_target(self) -> Target | None:
        return next((t for t in self.targets if t.state == "active"), None)

    def to_dict(self) -> dict[str, Any]:
        return {"course_id": self.course_id, "name": self.name, "module": self.module, "language": self.language,
                "active_target": self.active_target.target_id if self.active_target else None,
                "targets": [t.to_dict() for t in self.targets]}


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise BackendError(f"path leaves the project: {rel}")
    return p


def load_course(path: Path, project_root: Path = PROJECT_ROOT) -> Course:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cid = str(raw["course_id"])
    if not _ID.fullmatch(cid) or cid != (path.parent.name if path.name == "course.yaml" else path.stem):
        raise BackendError(f"invalid course id {cid!r} in {path.name}")
    if not _ADAPTER.fullmatch(str(raw["adapter"])):       # configuration may only name code of this package
        raise BackendError(f"{cid}: invalid adapter {raw['adapter']!r}")
    targets = []
    for t in raw["targets"]:
        if t["state"] not in TARGET_STATES:
            raise BackendError(f"{cid}: unknown target state {t['state']!r}")
        p = _inside(project_root, t["path"])
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        targets.append(Target(data["target_id"], p, t["state"], data))
    if sum(t.state == "active" for t in targets) > 1:
        raise BackendError(f"{cid}: more than one active target")
    return Course(cid, raw["name"], raw["module"], raw.get("language", "de"), _inside(project_root, raw["store"]),
                  raw["adapter"], tuple(targets))


def load_courses(root: Path = COURSES_DIR, private: Path | None = PRIVATE_DIR, project_root: Path = PROJECT_ROOT) -> dict[str, Course]:
    paths = sorted(root.glob("*.yaml")) + (sorted(private.glob("*/course.yaml")) if private is not None and private.is_dir() else [])
    out: dict[str, Course] = {}
    for p in paths:
        c = load_course(p, project_root)
        if c.course_id in out:
            raise BackendError(f"course {c.course_id} is defined twice")
        if p.name == "course.yaml" and c.store.resolve() != p.parent.resolve():      # a private course keeps to its own folder
            raise BackendError(f"{c.course_id}: the store must be the folder of course.yaml")
        out[c.course_id] = c
    return out


def load_adapter(course: Course) -> CourseAdapter:
    mod, _, name = course.adapter.partition(":")
    adapter = getattr(importlib.import_module(mod), name)(course)
    if not isinstance(adapter, CourseAdapter):
        raise BackendError(f"{course.course_id}: the adapter does not fulfil the contract")
    return adapter
