"""Facade of the backend: the calls a command line, an API or a graphical interface needs. No subject knowledge."""
from __future__ import annotations

import platform
from importlib import metadata
from pathlib import Path
from typing import Any

from exampredict.backend import materials as M
from exampredict.backend.contracts import BackendError, CourseAdapter, NotSupported, PredictionRefused
from exampredict.backend.courses import COURSES_DIR, Course, load_adapter, load_courses
from exampredict.backend.store import ModelStore, ScopeStore

PACKAGES = ("numpy", "scipy", "scikit-learn", "sympy", "PyMuPDF")


def environment() -> dict[str, Any]:
    out: dict[str, Any] = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


class Backend:
    def __init__(self, courses_dir: Path = COURSES_DIR, courses: dict[str, Course] | None = None,
                 adapters: dict[str, CourseAdapter] | None = None) -> None:
        self._courses = courses if courses is not None else load_courses(courses_dir)
        self._adapters = dict(adapters or {})

    # courses and targets ------------------------------------------------------------------
    def courses(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self._courses.values()]

    def course(self, course_id: str) -> Course:
        if course_id not in self._courses:
            raise BackendError(f"unknown course {course_id!r}; known: {', '.join(self._courses)}")
        return self._courses[course_id]

    def adapter(self, course_id: str, capability: str | None = None) -> CourseAdapter:
        course = self.course(course_id)
        if course_id not in self._adapters:
            self._adapters[course_id] = load_adapter(course)
        a = self._adapters[course_id]
        if capability is not None and capability not in a.capabilities:
            raise NotSupported(f"{course.name}: '{capability}' is not available")
        return a

    def knowledge(self, course_id: str) -> dict[str, Any]:
        return self.adapter(course_id).knowledge()

    # materials ----------------------------------------------------------------------------
    def inventory(self, course_id: str) -> M.Inventory:
        return M.Inventory(self.course(course_id).store)

    def scan(self, course_id: str, roots: list[Path] | None = None) -> M.ScanReport:
        """Which documents are new since the last registration? Reads only; registers nothing."""
        opt = self.adapter(course_id, "materials").scan_options()
        known, parts = self.inventory(course_id).known(), []
        for root, depth in ([(Path(r), M.MAX_DEPTH) for r in roots] if roots else opt["roots"]):
            if root.is_dir():
                parts.append(M.scan([root], known, opt.get("generated"), None if roots else opt.get("select"),
                                    opt.get("is_generated"), depth))
        return M.merge(parts)

    def register(self, course_id: str, documents: list[dict[str, Any]]) -> dict[str, Any]:
        a = self.adapter(course_id, "materials")
        inv = self.inventory(course_id)
        before = inv.load()["version"]
        now = inv.register(documents)
        out = {"version": now["version"], "documents": len(now["documents"]), "changed": 0}
        if now["version"] != before:
            out |= {"changed": now["changed"], "course": a.materials_registered(documents)}
        return out

    # scopes -------------------------------------------------------------------------------
    def resolve_scope(self, course_id: str, request: dict[str, Any]) -> dict[str, Any]:
        return self.adapter(course_id).resolve_scope(request)

    def save_scope(self, course_id: str, name: str, purpose: str, request: dict[str, Any]) -> dict[str, Any]:
        r = self.resolve_scope(course_id, request)                         # an impossible selection is never saved
        rec = ScopeStore(self.course(course_id).store).save(name, purpose, r["request"], r["catalogue"])
        return {**rec, "resolved": r}

    def load_scope(self, course_id: str, name: str, version: int | None = None) -> dict[str, Any]:
        """The saved selection, resolved against the present catalogue (a selection such as "everything available" grows
        with the course); ``catalogue_changed`` tells the caller that this may differ from the day it was saved."""
        rec = ScopeStore(self.course(course_id).store).load(name, version)
        r = self.resolve_scope(course_id, rec["body"]["request"])
        return {**rec, "resolved": r, "catalogue_changed": r["catalogue"] != rec["body"]["catalogue"]}

    def scopes(self, course_id: str) -> list[dict[str, Any]]:
        return ScopeStore(self.course(course_id).store).list()

    # models -------------------------------------------------------------------------------
    def evaluate(self, course_id: str) -> dict[str, Any]:
        return self.adapter(course_id, "evaluate").evaluate()

    def train(self, course_id: str) -> dict[str, Any]:
        body = self.adapter(course_id, "train").train()
        rec, new = ModelStore(self.course(course_id).store).save(body, environment())
        return {**rec, "new": new}

    def models(self, course_id: str) -> list[dict[str, Any]]:
        return ModelStore(self.course(course_id).store).list()

    def model(self, course_id: str, model_id: str) -> dict[str, Any]:
        return ModelStore(self.course(course_id).store).load(model_id)

    # requests -----------------------------------------------------------------------------
    def readiness(self, course_id: str) -> list[dict[str, Any]]:
        return self.adapter(course_id, "predict").readiness()

    def _scope(self, course_id: str, scope: str | dict[str, Any], purpose: str) -> dict[str, Any]:
        if isinstance(scope, dict):
            return self.resolve_scope(course_id, scope)
        rec = self.load_scope(course_id, scope)
        if rec["body"]["purpose"] != purpose:
            raise BackendError(f"{scope!r} is a {rec['body']['purpose']} scope, not a {purpose} scope")
        return rec["resolved"]

    def request_prediction(self, course_id: str, model_id: str, scope: str | dict[str, Any]) -> dict[str, Any]:
        a = self.adapter(course_id, "predict")
        conditions = a.readiness()
        if not conditions or not all(c["ok"] for c in conditions):
            raise PredictionRefused(conditions or [{"condition": "readiness", "ok": False, "detail": "no conditions"}])
        return a.predict(self.model(course_id, model_id)["body"], self._scope(course_id, scope, "prediction"))

    def generation_preflight(self, course_id: str, scope: str | dict[str, Any]) -> dict[str, Any]:
        """What could be generated for this selection. Building an examination stays a separate, declared step."""
        return self.adapter(course_id, "generate").generation_preflight(self._scope(course_id, scope, "generation"))
