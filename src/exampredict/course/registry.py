"""Local profile/course registry (persistent learning areas).

Identity is the opaque id; display names may repeat and may be renamed. Context is passed
explicitly (profile id, course id) - there is no implicit "current course". ``access`` records the
single local owner as a reserved ownership mapping for future authentication; it is not an
authorization mechanism and nothing here pretends to be one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exampredict.course import ids
from exampredict.course.contracts import FACT_KEYS, SCHEMA, ContractError, Fact, check_schema
from exampredict.course.store import StoreError, Workspace, utcnow


class RegistryError(StoreError):
    pass


def _empty_registry() -> dict[str, Any]:
    name, ver = SCHEMA["registry"]
    return {"schema": name, "version": ver, "profiles": {}, "courses": {}}


@dataclass
class CourseContext:
    """Explicit context of one course in one workspace."""
    ws: Workspace
    profile_id: str
    course_id: str

    @property
    def dir(self) -> Path:
        return self.ws.path("courses", self.course_id)

    def sub(self, *parts: str) -> Path:
        return self.ws.path("courses", self.course_id, *parts)

    def manifest(self) -> dict[str, Any]:
        m = Workspace.read_json(self.sub("course.json"))
        check_schema(m, "course")
        return m

    def save_manifest(self, m: dict[str, Any]) -> None:
        check_schema(m, "course")
        self.ws.write_json(self.sub("course.json"), m)


class Registry:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.file = ws.path("registry.json")

    def load(self) -> dict[str, Any]:
        if not self.file.exists():
            return _empty_registry()
        reg = Workspace.read_json(self.file)
        check_schema(reg, "registry")
        return reg

    def _save(self, reg: dict[str, Any]) -> None:
        self.ws.write_json(self.file, reg)

    # ---------------------------------------------------------------- profiles
    def create_profile(self, display_name: str) -> str:
        if not display_name.strip():
            raise RegistryError("display name must not be empty")
        with self.ws.lock("registry", "create_profile"):
            reg = self.load()
            pid = ids.new_id("profile")
            reg["profiles"][pid] = {"display_name": display_name.strip(), "created_at": utcnow()}
            self._save(reg)
        return pid

    def profiles(self) -> dict[str, Any]:
        return self.load()["profiles"]

    # ---------------------------------------------------------------- courses
    def create_course(self, profile_id: str, display_name: str, designations: list[str] | None = None,
                      facts: dict[str, Fact] | None = None) -> CourseContext:
        ids.check(profile_id, "profile")
        if not display_name.strip():
            raise RegistryError("display name must not be empty")
        with self.ws.lock("registry", "create_course"):
            reg = self.load()
            if profile_id not in reg["profiles"]:
                raise RegistryError(f"unknown profile {profile_id}")
            cid = ids.new_id("course")
            reg["courses"][cid] = {"display_name": display_name.strip(), "profile_id": profile_id,
                                   "created_at": utcnow()}
            ctx = CourseContext(self.ws, profile_id, cid)
            name, ver = SCHEMA["course"]
            all_facts = {k: Fact().as_dict() for k in FACT_KEYS}
            for k, f in (facts or {}).items():
                if k not in FACT_KEYS:
                    raise ContractError(f"unknown fact {k!r}")
                all_facts[k] = f.as_dict()
            manifest = {"schema": name, "version": ver, "course_id": cid, "profile_id": profile_id,
                        "display_name": display_name.strip(), "designations": list(designations or []),
                        "access": {"mode": "local_single_user", "owner_profile": profile_id,
                                   "note": "reserved ownership mapping; no authentication in P1"},
                        "facts": all_facts, "declaration": None, "latest_complete_run": None,
                        "rename_history": [], "created_at": utcnow()}
            ctx.dir.mkdir(parents=True, exist_ok=False)
            ctx.save_manifest(manifest)
            self._save(reg)
        return ctx

    def courses(self, profile_id: str | None = None) -> dict[str, Any]:
        cs = self.load()["courses"]
        return {k: v for k, v in cs.items() if profile_id is None or v["profile_id"] == profile_id}

    def open(self, course_id: str) -> CourseContext:
        ids.check(course_id, "course")
        reg = self.load()
        if course_id not in reg["courses"]:
            raise RegistryError(f"unknown course {course_id}")
        ctx = CourseContext(self.ws, reg["courses"][course_id]["profile_id"], course_id)
        if not ctx.sub("course.json").exists():
            raise RegistryError(f"course {course_id} has no manifest")
        return ctx

    def rename_course(self, course_id: str, display_name: str) -> None:
        if not display_name.strip():
            raise RegistryError("display name must not be empty")
        ctx = self.open(course_id)
        with self.ws.lock("registry", "rename_course"), self.ws.lock(f"course-{course_id}", "rename"):
            reg = self.load()
            old = reg["courses"][course_id]["display_name"]
            reg["courses"][course_id]["display_name"] = display_name.strip()
            m = ctx.manifest()
            m["display_name"] = display_name.strip()
            m["rename_history"].append({"from": old, "to": display_name.strip(), "at": utcnow()})
            ctx.save_manifest(m)
            self._save(reg)

    def set_fact(self, course_id: str, key: str, fact: Fact) -> None:
        if key not in FACT_KEYS:
            raise ContractError(f"unknown fact {key!r}")
        ctx = self.open(course_id)
        with self.ws.lock(f"course-{course_id}", "set_fact"):
            m = ctx.manifest()
            m["facts"][key] = fact.as_dict()
            ctx.save_manifest(m)
