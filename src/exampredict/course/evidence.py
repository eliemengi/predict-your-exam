"""Per-topic evidence table for a zero- or low-history course.

Coverage (is a topic present in a source class) is kept apart from relative emphasis (descriptive
share of independent evidence units). Script pages are coverage only and never emphasis. Linked
solutions are derived from their sheet and add no unit. Practice-exam tasks are reported in their
own column and are not exam events. Note items count once per independent evidence group;
copies, recaps, script-assisted reconstructions and exercises worked in class add nothing.
Relative emphasis is not a probability.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from exampredict.course import notes as notes_mod


def _share(units: dict[str, float]) -> dict[str, float]:
    tot = sum(units.values())
    return {k: round(v / tot, 4) if tot else 0.0 for k, v in units.items()}


def build(taxonomy: dict[str, Any], task_topics: dict[str, list[str]], task_kinds: dict[str, str],
          script_sections: dict[str, dict[str, Any]], member_parts: set[str],
          extractions: dict[str, dict[str, Any]], solved_tasks: set[str]) -> dict[str, Any]:
    """``task_topics``: task ref -> topic codes; ``task_kinds``: task ref -> exercise|practice|other;
    ``script_sections``: section number -> section; ``member_parts``: part ids proposed as course members."""
    topics = {t["code"]: t for t in taxonomy.get("topics") or []}
    rows: dict[str, dict[str, Any]] = {c: {"code": c, "name": t["name"], "parent": t.get("parent"),
                                           "scope_proposal": t.get("scope_proposal", "uncertain"),
                                           "script_sections": [], "script_in_member_part": False,
                                           "exercise_tasks": [], "solved_exercise_tasks": 0,
                                           "practice_tasks": [], "note_items": 0, "note_independent_groups": 0,
                                           "note_copies_or_reconstructions": 0, "note_sources": set()}
                                       for c, t in topics.items()}
    for c, t in topics.items():
        for s in t.get("script_refs") or []:
            sec = script_sections.get(str(s))
            if sec:
                rows[c]["script_sections"].append(str(s))
                if sec.get("part") in member_parts:
                    rows[c]["script_in_member_part"] = True
    ex_units: dict[str, float] = defaultdict(float)
    for ref, codes in task_topics.items():
        codes = [c for c in codes if c in rows]
        if not codes:
            continue
        kind = task_kinds.get(ref, "other")
        for c in codes:
            if kind == "exercise":
                rows[c]["exercise_tasks"].append(ref)
                if ref in solved_tasks:
                    rows[c]["solved_exercise_tasks"] += 1
                ex_units[c] += 1 / len(codes)
            elif kind == "practice":
                rows[c]["practice_tasks"].append(ref)
    groups = notes_mod.evidence_groups(extractions)
    group_topics: dict[str, set[str]] = defaultdict(set)
    for sid, raw in extractions.items():
        for it in raw.get("items") or []:
            c = it.get("topic")
            if c not in rows:
                continue
            rows[c]["note_items"] += 1
            rows[c]["note_sources"].add(sid)
            key = f"{sid}:{it['id']}"
            if notes_mod.is_independent(it):
                group_topics[groups.get(key, key)].add(c)
            else:
                rows[c]["note_copies_or_reconstructions"] += 1
    note_units: dict[str, float] = defaultdict(float)
    for g, cs in group_topics.items():
        for c in cs:
            rows[c]["note_independent_groups"] += 1
            note_units[c] += 1 / len(cs)
    without = {c: ex_units.get(c, 0.0) for c in rows}
    with_notes = {c: ex_units.get(c, 0.0) + note_units.get(c, 0.0) for c in rows}
    s_without, s_with = _share(without), _share(with_notes)
    for c, r in rows.items():
        r["note_sources"] = sorted(r["note_sources"])
        r["coverage"] = sorted(k for k, v in (("script", r["script_sections"]), ("exercises", r["exercise_tasks"]),
                                              ("practice", r["practice_tasks"]), ("notes", r["note_items"])) if v)
        r["relative_emphasis_without_notes"] = s_without[c]
        r["relative_emphasis_with_notes"] = s_with[c]
        r["support"] = _support(r)
    only_notes = sorted(c for c, r in rows.items() if r["coverage"] == ["notes"])
    not_in_notes = sorted(c for c, r in rows.items() if r["coverage"] and "notes" not in r["coverage"]
                          and (r["exercise_tasks"] or r["practice_tasks"]))
    rank_wo = sorted(rows, key=lambda c: (-without[c], c))
    rank_w = sorted(rows, key=lambda c: (-with_notes[c], c))
    moved = sorted(({"topic": c, "rank_without_notes": rank_wo.index(c) + 1, "rank_with_notes": rank_w.index(c) + 1}
                    for c in rows if abs(rank_wo.index(c) - rank_w.index(c)) >= 3), key=lambda d: d["topic"])
    return {"rows": [rows[c] for c in rows],
            "ablation": {"topics_covered_only_by_notes": only_notes,
                         "topics_not_in_notes": not_in_notes,
                         "topics_not_in_notes_meaning": "missing note coverage is missing, never absent: the notes "
                                                        "may not have reached these topics yet, so the with-notes "
                                                        "emphasis understates them",
                         "rank_shifts_ge_3": moved,
                         "units_without_notes": round(sum(without.values()), 3),
                         "units_with_notes": round(sum(with_notes.values()), 3)},
            "definitions": {"coverage": "source classes in which the topic appears",
                            "relative_emphasis": "share of independent evidence units (exercise tasks; with notes: "
                                                 "plus independent note groups); descriptive, not a probability",
                            "note_units": "one unit per independent note group; the item granularity comes from "
                                          "the reading of the notes, so compare with the ablation",
                            "script": "coverage only; page counts are never emphasis",
                            "solutions": "derived from their sheet; add no unit",
                            "practice": "practice-exam tasks, reported separately; not exam events"}}


def _support(r: dict[str, Any]) -> list[str]:
    out = []
    if r["script_sections"]:
        out.append(f"script sections {', '.join(r['script_sections'])}"
                   + (" (in a part proposed as course member)" if r["script_in_member_part"] else
                      " (outside the parts proposed as course member)"))
    if r["exercise_tasks"]:
        out.append(f"{len(r['exercise_tasks'])} exercise task(s)")
    if r["practice_tasks"]:
        out.append(f"{len(r['practice_tasks'])} practice-exam task(s) (tutor/practice material)")
    if r["note_independent_groups"]:
        out.append(f"{r['note_independent_groups']} independent note group(s)")
    return out


TRANSFER_ASSUMPTIONS = (
    {"id": "A1", "assumption": "Exam tasks resemble exercise-sheet tasks",
     "status": "transfer assumption; check for a document statement in the script front matter"},
    {"id": "A2", "assumption": "A practice exam reflects the real exam's format",
     "status": "transfer assumption; practice material is never an exam event"},
    {"id": "A3", "assumption": "Script part membership equals exam scope",
     "status": "transfer assumption; scope is an owner decision"},
    {"id": "A4", "assumption": "Emphasis in personal notes reflects lecture emphasis",
     "status": "transfer assumption; notes are partial and may have several writers"},
)
