"""Contracts between the generic backend and a course.

Four things stay separate: *course knowledge* (units, topics, concepts, materials), the *examination target* (which
exam, when, how long), the *prediction scope* and the *generation scope* (selections for one purpose). A selection never
changes knowledge, labels or historical data.

All results are plain JSON-serialisable dictionaries, so a command line, a web API or a graphical interface can use the
same calls and a database can store them without a further mapping."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

PURPOSES = ("prediction", "generation")
TARGET_STATES = ("active", "concluded", "planned")


class BackendError(ValueError):
    """Expected error with a message for the user."""


class NotSupported(BackendError):
    """The course does not offer this capability (yet)."""


class PredictionRefused(BackendError):
    """A prediction of a coming examination was requested although a condition is not met."""

    def __init__(self, conditions: list[dict[str, Any]]) -> None:
        self.conditions = conditions
        super().__init__("prediction refused: " + "; ".join(c["detail"] for c in conditions if not c["ok"]))


@runtime_checkable
class CourseAdapter(Protocol):
    """What a course module has to provide. ``capabilities`` names the supported optional calls; the service refuses
    the others with ``NotSupported`` instead of returning something empty."""

    capabilities: frozenset[str]

    def knowledge(self) -> dict[str, Any]:
        """Teaching units, topics and concepts with their availability."""

    def resolve_scope(self, request: dict[str, Any]) -> dict[str, Any]:
        """The explicit result of a selection, or a ``BackendError`` that says why it is not possible."""

    def scan_options(self) -> dict[str, Any]:
        """Default folders, name filter, known generated papers of this course (capability ``materials``)."""

    def materials_registered(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Called after new documents entered the inventory (capability ``materials``)."""

    def evaluate(self) -> dict[str, Any]:
        """Chronological evaluation of all methods (capability ``evaluate``)."""

    def train(self) -> dict[str, Any]:
        """Body of the model that the evaluation selected, fitted on all labelled exams (capability ``train``)."""

    def readiness(self) -> list[dict[str, Any]]:
        """Conditions for a prediction of the active target (capability ``predict``)."""

    def predict(self, model: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
        """Only called after every readiness condition holds (capability ``predict``)."""

    def generation_preflight(self, scope: dict[str, Any]) -> dict[str, Any]:
        """What could be generated for a selection; creates no exam (capability ``generate``)."""

    # Optional, capability ``records``: ``records() -> dict`` with corpus_id, events (with items), runs, task_families,
    # predictions and generations for a database copy (exampredict.db.course_import). It contains no task text and no path.
