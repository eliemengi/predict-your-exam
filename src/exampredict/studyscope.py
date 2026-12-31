"""Study scope: which material a practice exam may use (module-agnostic, configuration-driven).

A *catalogue* (``config/scope/<module>_<semester>_v*.yaml``) lists the teaching units of one course in order, the
topics they cover and the concepts they introduce. A *request* (a plain, JSON-serialisable object, so a command
line or a later dashboard can build it) selects from the catalogue. ``resolve`` returns the explicit result: the
units, topics and concepts that task generation may use, everything that was left out, and the limitations to print
on the practice paper.

Nothing here knows a subject. There is no built-in unit number: publishing the next unit means adding it to a new
catalogue version. The scope limits *task generation* only; historical exams are always analysed completely.

Modes
-----
``covered``  every published unit up to ``as_of`` (all available material; automatic default)
``taught``   only units with evidence that they were taught (catalogue field ``taught``)
``units``    an explicit unit list and/or a unit range
``topics``   an explicit topic list (their published concepts)
``full``     the complete final examination: every concept of the catalogue, published or not

``include_topics`` / ``exclude_topics`` / ``exclude_units`` refine any mode; exclusion always wins.
``preview_topics`` adds material that has not been taught yet. It is always marked as a preparation task and is
rejected for topics that are already covered (nothing may be labelled "not yet covered" by mistake)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR

MODES = ("covered", "taught", "units", "topics", "full")
SCOPE_DIR = CONFIG_DIR / "scope"


class ScopeError(ValueError):
    pass


@dataclass(frozen=True)
class Unit:
    id: str
    order: int
    title: str
    topics: tuple[str, ...]
    published: bool
    published_on: dt.date | None
    taught: str | None = None   # evidence that the unit was taught; None = unknown


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    topic: str
    unit: str | None            # None = belongs to the module but has not been taught yet


@dataclass(frozen=True)
class Catalogue:
    catalogue_id: str
    version: int
    module: str
    semester: str
    units: tuple[Unit, ...]
    concepts: dict[str, Concept]
    topics: dict[str, str]                    # topic id -> display name
    sha256: str
    notes: tuple[str, ...] = ()

    def unit(self, uid: str) -> Unit:
        for u in self.units:
            if u.id == uid:
                return u
        raise ScopeError(f"unknown unit {uid!r}; known: {', '.join(u.id for u in self.units)}")

    def to_dict(self) -> dict[str, Any]:
        """Everything a selection dialog needs (units, topics and which of them are available)."""
        return {"catalogue_id": self.catalogue_id, "version": self.version, "module": self.module,
                "semester": self.semester,
                "units": [{"id": u.id, "title": u.title, "topics": list(u.topics), "published": u.published,
                           "published_on": u.published_on.isoformat() if u.published_on else None, "taught": u.taught}
                          for u in self.units],
                "topics": [{"id": t, "name": n,
                            "available": any(c.topic == t and self._taught(c) for c in self.concepts.values()),
                            "partly": any(c.topic == t and not self._taught(c) for c in self.concepts.values())
                            and any(c.topic == t and self._taught(c) for c in self.concepts.values())}
                           for t, n in self.topics.items()], "modes": list(MODES)}

    def _taught(self, c: Concept) -> bool:
        return c.unit is not None and self.unit(c.unit).published


@dataclass(frozen=True)
class ScopeRequest:
    mode: str = "covered"
    as_of: str | None = None                          # ISO date; only units published up to this day
    units: tuple[str, ...] = ()
    unit_from: str | None = None
    unit_to: str | None = None
    topics: tuple[str, ...] = ()
    include_topics: tuple[str, ...] = ()
    exclude_topics: tuple[str, ...] = ()
    exclude_units: tuple[str, ...] = ()
    preview_topics: tuple[str, ...] = ()

    @staticmethod
    def from_dict(d: dict[str, Any] | None) -> ScopeRequest:
        d = dict(d or {})
        known = {f.name for f in fields(ScopeRequest)}
        bad = sorted(set(d) - known)
        if bad:
            raise ScopeError(f"unknown scope option(s) {bad}")
        for k in ("units", "topics", "include_topics", "exclude_topics", "exclude_units", "preview_topics"):
            v = d.get(k) or ()
            if isinstance(v, str):
                raise ScopeError(f"{k} must be a list")
            d[k] = tuple(str(x) for x in v)
        for k in ("unit_from", "unit_to", "as_of"):
            if d.get(k) is not None:
                d[k] = str(d[k])
        return ScopeRequest(**d)

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


@dataclass(frozen=True)
class ResolvedScope:
    catalogue: dict[str, Any]
    request: dict[str, Any]
    kind: str                                   # practice_covered_material | practice_selection | full_final
    units: tuple[str, ...]
    concepts: frozenset[str]                    # concepts regular tasks may use
    preview_concepts: frozenset[str]            # only in tasks marked as preparation for untaught material
    topics: tuple[str, ...]                     # topics with at least one regular concept
    preview_topics: tuple[str, ...]
    missing_topics: tuple[str, ...]             # topics of the module without any usable concept
    partial_topics: tuple[str, ...]             # topics with usable and unusable concepts
    untaught_concepts: tuple[str, ...]
    label_de: str
    limitations_de: tuple[str, ...] = field(default_factory=tuple)
    prerequisites: frozenset[str] = frozenset()  # mode topics: taught concepts of other topics a task may rely on

    def allows(self, required: Any) -> bool:
        return set(required) <= self.concepts

    def allows_task(self, required: Any, topic_points: dict[str, int]) -> bool:
        """Like ``allows``; with a manual choice of topics a task may also rely on taught prerequisites, provided at
        least three quarters of its points belong to the chosen topics."""
        if self.allows(required):
            return True
        inside = sum(p for t, p in topic_points.items() if t in self.topics)
        return set(required) <= (self.concepts | self.prerequisites) and 4 * inside >= 3 * sum(topic_points.values())

    def allows_preview(self, required: Any) -> bool:
        """Usable only as a marked preparation task: needs at least one preview concept."""
        r = set(required)
        return r <= (self.concepts | self.preview_concepts) and bool(r & self.preview_concepts)

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        return {k: sorted(v) if isinstance(v, frozenset) else list(v) if isinstance(v, tuple) else v
                for k, v in d.items()}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_catalogue(path: str | Path) -> Catalogue:
    path = Path(path)
    if not path.is_absolute():
        path = SCOPE_DIR / path
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8"))
    topics = {str(t["id"]): str(t["name"]) for t in raw["topics"]}
    units = []
    for i, u in enumerate(raw["units"]):
        ts = tuple(u.get("topics") or ())
        bad = [t for t in ts if t not in topics]
        if bad:
            raise ScopeError(f"unit {u['id']}: unknown topics {bad}")
        on = u.get("published_on")
        units.append(Unit(str(u["id"]), i, str(u["title"]), ts, bool(u.get("published", True)),
                          dt.date.fromisoformat(str(on)) if on else None, u.get("taught")))
    if len({u.id for u in units}) != len(units):
        raise ScopeError("duplicate unit id")
    ids = {u.id for u in units}
    concepts = {}
    for c in raw["concepts"]:
        cid, unit = str(c["id"]), c.get("unit")
        if cid in concepts:
            raise ScopeError(f"duplicate concept {cid}")
        if c["topic"] not in topics:
            raise ScopeError(f"concept {cid}: unknown topic {c['topic']!r}")
        if unit is not None and str(unit) not in ids:
            raise ScopeError(f"concept {cid}: unknown unit {unit!r}")
        concepts[cid] = Concept(cid, str(c["name"]), str(c["topic"]), None if unit is None else str(unit))
    return Catalogue(raw["catalogue_id"], int(raw["version"]), raw["module"], raw["semester"], tuple(units),
                     concepts, topics, hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest(),
                     tuple(raw.get("notes") or ()))


def _check_topics(cat: Catalogue, names: tuple[str, ...], what: str) -> None:
    bad = [t for t in names if t not in cat.topics]
    if bad:
        raise ScopeError(f"{what}: unknown topic(s) {bad}; known: {', '.join(cat.topics)}")


def latest_version(path: str | Path) -> Path:
    """The highest version of the same catalogue (``<name>_vN.yaml``), so that a published unit reaches every user of
    the catalogue without a change of the target."""
    path = Path(path)
    m = re.fullmatch(r"(.+)_v(\d+)", path.stem)
    if m is None:
        return path
    found = {int(k.group(1)): p for p in path.parent.glob(f"{m.group(1)}_v*.yaml")
             if (k := re.fullmatch(re.escape(m.group(1)) + r"_v(\d+)", p.stem))}
    return found[max(found)] if found else path


def _span(cat: Catalogue, req: ScopeRequest) -> list[Unit]:
    if req.mode != "units":
        if req.units or req.unit_from or req.unit_to:
            raise ScopeError("unit selection needs mode 'units'")
        return list(cat.units)
    if not (req.units or req.unit_from or req.unit_to):
        raise ScopeError("mode 'units' needs a unit list or a unit range")
    chosen = {cat.unit(u).id for u in req.units}
    if req.unit_from or req.unit_to:
        lo = cat.unit(req.unit_from).order if req.unit_from else 0
        hi = cat.unit(req.unit_to).order if req.unit_to else len(cat.units) - 1
        if lo > hi:
            raise ScopeError(f"empty unit range {req.unit_from}..{req.unit_to}")
        chosen |= {u.id for u in cat.units if lo <= u.order <= hi}
    return [u for u in cat.units if u.id in chosen]


def _unit_label(units: list[Unit]) -> str:
    if not units:
        return "keine Einheiten"
    runs: list[list[Unit]] = []
    for u in units:
        if runs and u.order == runs[-1][-1].order + 1:
            runs[-1].append(u)
        else:
            runs.append([u])
    return "Einheiten " + ", ".join(r[0].id if len(r) == 1 else f"{r[0].id}–{r[-1].id}" for r in runs)


def resolve(cat: Catalogue, request: ScopeRequest | dict[str, Any] | None = None) -> ResolvedScope:
    req = request if isinstance(request, ScopeRequest) else ScopeRequest.from_dict(request)
    if req.mode not in MODES:
        raise ScopeError(f"unknown mode {req.mode!r}; options: {', '.join(MODES)}")
    for names, what in ((req.topics, "topics"), (req.include_topics, "include_topics"),
                        (req.exclude_topics, "exclude_topics"), (req.preview_topics, "preview_topics")):
        _check_topics(cat, names, what)
    if req.mode == "topics" and not req.topics:
        raise ScopeError("mode 'topics' needs at least one topic")
    if req.mode != "topics" and req.topics:
        raise ScopeError("option 'topics' needs mode 'topics' (use include_topics/exclude_topics otherwise)")
    clash = sorted((set(req.include_topics) | set(req.topics) | set(req.preview_topics)) & set(req.exclude_topics))
    if clash:
        raise ScopeError(f"topics both selected and excluded: {clash}")
    try:
        as_of = dt.date.fromisoformat(req.as_of) if req.as_of else None
    except ValueError as e:
        raise ScopeError(f"as_of is not an ISO date: {req.as_of!r}") from e

    def available(u: Unit) -> bool:
        return (u.published and (as_of is None or u.published_on is None or u.published_on <= as_of)
                and (req.mode != "taught" or u.taught is not None))

    drop_units = {cat.unit(u).id for u in req.exclude_units}
    span = _span(cat, req)
    if req.mode == "units":
        ahead = [u.id for u in span if not available(u) and u.id not in drop_units]
        if ahead:
            raise ScopeError(f"units not available yet: {ahead} (use preview_topics for preparation tasks)")
    units = [u for u in span if available(u) and u.id not in drop_units]
    taught = {u.id for u in cat.units if available(u)}
    in_units = {u.id for u in units}

    chosen: set[str] = set()
    for c in cat.concepts.values():
        if req.mode == "full":
            ok = c.unit not in drop_units
        elif req.mode == "topics":
            ok = c.topic in req.topics and c.unit in in_units
        else:
            ok = c.unit in in_units
        if not ok and c.topic in req.include_topics:
            ok = c.unit in taught and c.unit not in drop_units
        if ok and c.topic not in req.exclude_topics:
            chosen.add(c.id)
    for t in req.include_topics:
        if not any(cat.concepts[c].topic == t for c in chosen):
            raise ScopeError(f"include_topics: {t} has not been taught yet (use preview_topics)")
    preview: set[str] = set()
    for t in req.preview_topics:
        new = {c.id for c in cat.concepts.values() if c.topic == t and c.unit not in taught and c.id not in chosen}
        if not new:
            raise ScopeError(f"preview_topics: {t} is already covered; there is nothing to preview")
        preview |= new
    if not chosen and not preview:
        raise ScopeError("the selection contains no material")

    prereq = {c.id for c in cat.concepts.values() if req.mode == "topics" and c.unit in in_units
              and c.topic not in req.exclude_topics} - chosen

    def topics_of(ids: set[str]) -> set[str]:
        return {cat.concepts[c].topic for c in ids}

    have, prev = topics_of(chosen), topics_of(preview)
    all_by_topic = {t: {c.id for c in cat.concepts.values() if c.topic == t} for t in cat.topics}
    untaught = tuple(c.id for c in cat.concepts.values() if c.unit not in taught)
    missing = tuple(t for t in cat.topics if all_by_topic[t] and t not in have)
    partial = tuple(t for t in cat.topics if t in have and all_by_topic[t] - chosen)
    limits: list[str] = []
    names = cat.topics
    if req.mode == "full":
        kind, label = "full_final", "Vollständige Abschlussklausur (vorläufiger Umfang)"
        if untaught:
            limits.append("Enthält auch Themen, die in der Vorlesung noch nicht behandelt wurden: "
                          + ", ".join(sorted({names[cat.concepts[c].topic] for c in untaught})) + ".")
    else:
        kind = "practice_covered_material" if req.mode == "covered" and not (
            req.exclude_topics or req.exclude_units) else "practice_selection"
        label = "Übungsklausur zum bisherigen Lernstoff" if kind == "practice_covered_material" else \
            "Übungsklausur zum nachweislich behandelten Lernstoff" if req.mode == "taught" else \
            "Übungsklausur zu ausgewähltem Lernstoff"
        label += f" ({', '.join(names[t] for t in cat.topics if t in have)})" if req.mode == "topics" else \
            f" ({_unit_label(units)})"
        absent = [t for t in missing if t not in prev]            # preview topics are announced separately
        if absent:
            limits.append("Nicht enthalten: " + ", ".join(names[t] for t in absent) + ".")
        if partial:
            limits.append("Nur teilweise enthalten: " + ", ".join(names[t] for t in partial) + ".")
        limits.append("Keine Prognose der vollständigen Abschlussprüfung.")
    if preview:
        limits.append("Als Vorbereitung gekennzeichnete Aufgaben behandeln noch nicht gelehrten Stoff: "
                      + ", ".join(names[t] for t in cat.topics if t in prev) + ".")
    return ResolvedScope(
        {"catalogue_id": cat.catalogue_id, "version": cat.version, "sha256": cat.sha256}, req.to_dict(), kind,
        tuple(u.id for u in units), frozenset(chosen), frozenset(preview),
        tuple(t for t in cat.topics if t in have), tuple(t for t in cat.topics if t in prev), missing, partial,
        untaught, label, tuple(limits), frozenset(prereq))
