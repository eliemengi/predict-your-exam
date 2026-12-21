"""Current-curriculum features (target semester only, e.g. WS 2026/27).

Rules:
- Only material of the target semester, provably available before the cutoff, is used
  (``assert_coverage_feature_allowed``). It is NEVER assigned to historical rows; there,
  curriculum features are missing (NaN), not zero.
- Solutions are not counted as additional exercises. Supplementary exercises that are
  near-identical to a regular exercise are counted once.
- Repeated slides (identical text) are counted once.
- Counts describe instructional *coverage*; keyword frequency is not treated as emphasis.
Topic mappings are rule-based (``exercise_title_rules`` / ``lecture_unit_topics``) and are
proposals, stored with annotator ``rules:topic_rules_v1`` and status ``proposed``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from exampredict import dedup
from exampredict.evaluation.temporal import TemporalLeakageError, assert_coverage_feature_allowed
from exampredict.features.structure import DescriptorSet, normalise
from exampredict.segment.exam import semester_for

RULES_ANNOTATOR = "rules:topic_rules_v1"
MONTHS = {"januar": 1, "februar": 2, "märz": 3, "april": 4, "mai": 5, "juni": 6, "juli": 7, "august": 8,
          "september": 9, "oktober": 10, "november": 11, "dezember": 12}


def parse_stand(label: str | None) -> dt.date | None:
    """Parse a German 'Stand' date such as '5. Oktober 2026'; None if not parseable."""
    if not label:
        return None
    m = re.search(r"(\d{1,2})\.\s*([A-Za-zäÄ]+)\s+(\d{4})", label)
    if not m or m.group(2).lower() not in MONTHS:
        return None
    return dt.date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))


def exercise_id(x: dict[str, Any]) -> str:
    return f"{x['doc_key']}#{x['unit_kind']}{x['unit_no']}.{x['number']}"


@dataclass
class ExerciseTopics:
    ex_id: str
    series: str
    unit_no: int
    page_no: int | None
    title: str
    topics: list[str]
    method: str                    # title_rule | descriptor | unmapped
    available_on: dt.date | None
    semester: str | None


def map_exercise(x: dict[str, Any], rules: list[dict[str, Any]], ds: DescriptorSet) -> tuple[list[str], str]:
    title = (x.get("title") or "").lower()
    topics: list[str] = []
    for r in rules:
        if re.search(r["pattern"], title, re.IGNORECASE):
            topics += [t for t in r["topics"] if t not in topics]
    if topics:
        return topics, "title_rule"
    found = sorted(ds.topics(ds.describe(x.get("text", ""))))
    return (found, "descriptor") if found else ([], "unmapped")


def exercise_topics(exercises: list[dict[str, Any]], cfg: dict[str, Any], ds: DescriptorSet,
                    series: tuple[str, ...] = ("regular", "supplementary")) -> list[ExerciseTopics]:
    out = []
    for x in exercises:
        if x["series"] not in series:
            continue
        topics, method = map_exercise(x, cfg["exercise_title_rules"], ds)
        stand = parse_stand(x.get("version_label"))
        out.append(ExerciseTopics(exercise_id(x), x["series"], x["unit_no"], x.get("page_no"), x["title"],
                                  topics, method, stand, semester_for(stand, None)[0] if stand else None))
    return out


@dataclass
class CurriculumResult:
    features: dict[str, dict[str, float]]
    provenance: dict[str, dict[str, list[str]]]
    exam_statements: list[dict[str, Any]]
    excluded: list[dict[str, str]] = field(default_factory=list)


def _allowed(sem: str | None, target_sem: str, available_on: dt.date | None, cutoff: dt.date) -> str | None:
    try:
        assert_coverage_feature_allowed(sem or "unknown", target_sem, available_on, cutoff)
    except TemporalLeakageError as e:
        return str(e)
    return None


def curriculum_features(codes: list[str], segments: dict[str, Any], pages_by_doc: dict[str, list[dict]],
                        cfg: dict[str, Any], ds: DescriptorSet, target_semester: str, cutoff: dt.date,
                        undated_observed_on: dt.date | None, slides_doc: str | None,
                        struct_links: dict[str, list[str]] | None = None) -> CurriculumResult:
    """Per coarse topic: coverage counts with provenance. ``struct_links`` maps a topic to the
    historical exam items that have a strong structural link to a current exercise."""
    feats = {c: dict.fromkeys(("cur_regular_n", "cur_supplementary_n", "cur_weeks_n", "cur_lecture_units_n",
                               "cur_lecture_pages", "cur_exam_statements_n", "cur_struct_recurrence_n",
                               "cur_legacy_overlap_n"), 0.0) for c in codes}
    prov: dict[str, dict[str, list[str]]] = {c: defaultdict(list) for c in codes}
    excluded: list[dict[str, str]] = []

    ex = exercise_topics(segments["exercises"], cfg, ds)
    by_id = {exercise_id(x): x for x in segments["exercises"]}
    usable = []
    for e in ex:
        why = _allowed(e.semester, target_semester, e.available_on, cutoff)
        if why:
            excluded.append({"source": e.ex_id, "reason": why})
        else:
            usable.append(e)
    regular = [e for e in usable if e.series == "regular"]
    supp = [e for e in usable if e.series == "supplementary"]
    # supplementary exercises near-identical to a regular one are not counted twice
    dup = {supp[m.left].ex_id for m in dedup.best_matches(
        [by_id[e.ex_id]["text"] for e in supp], [by_id[e.ex_id]["text"] for e in regular],
        threshold=cfg["similarity"]["supplementary_dedup_cosine"])}
    seen_text: set[str] = set()
    weeks: dict[str, set[int]] = defaultdict(set)
    for e in regular + supp:
        h = hashlib.sha256(dedup.normalise(by_id[e.ex_id]["text"]).encode()).hexdigest()
        if h in seen_text or e.ex_id in dup:
            excluded.append({"source": e.ex_id, "reason": "duplicate of a counted exercise"})
            continue
        seen_text.add(h)
        for t in e.topics:
            if t not in feats:
                continue
            key = "cur_regular_n" if e.series == "regular" else "cur_supplementary_n"
            feats[t][key] += 1
            prov[t][key].append(e.ex_id)
            weeks[t].add(e.unit_no)
    for t, w in weeks.items():
        feats[t]["cur_weeks_n"] = float(len(w))
        prov[t]["cur_weeks_n"] = [f"week{n}" for n in sorted(w)]

    legacy_hits = {n["left"] for n in segments.get("near_duplicates", [])}
    for e in regular + supp:
        if e.ex_id in legacy_hits:
            for t in e.topics:
                if t in feats:
                    feats[t]["cur_legacy_overlap_n"] += 1
                    prov[t]["cur_legacy_overlap_n"].append(e.ex_id)

    # lecture units (slides carry no date: availability = first observation in the workspace)
    unit_topics = {int(k): v for k, v in cfg["lecture_unit_topics"].items()}
    page_unit: dict[int, int] = {}
    if slides_doc and slides_doc in pages_by_doc:
        why = _allowed(target_semester, target_semester, undated_observed_on, cutoff)
        if why:
            excluded.append({"source": slides_doc, "reason": why})
        else:
            pages = {p["page_no"]: p for p in pages_by_doc[slides_doc]}
            for u in segments["lecture_units"]:
                if u["doc_key"] != slides_doc:
                    continue
                hashes = set()
                for n in range(u["page_start"], u["page_end"] + 1):
                    page_unit[n] = u["number"]
                    txt = dedup.normalise(pages.get(n, {}).get("text_plain", ""))
                    if txt:
                        hashes.add(hashlib.sha256(txt.encode()).hexdigest())
                for t in unit_topics.get(u["number"], []):
                    if t in feats:
                        feats[t]["cur_lecture_units_n"] += 1
                        feats[t]["cur_lecture_pages"] += len(hashes)
                        prov[t]["cur_lecture_units_n"].append(f"{slides_doc}#unit{u['number']}"
                                                              f"(p{u['page_start']}-{u['page_end']})")

    # exam-related statements: counted with provenance, never acted upon
    pat = re.compile(cfg["exam_statement_pattern"], re.IGNORECASE)
    ex_by_page = defaultdict(list)
    for e in usable:
        ex_by_page[(by_id[e.ex_id]["doc_key"], e.page_no)].append(e)
    statements = []
    for doc_key, pages in sorted(pages_by_doc.items()):
        for p in pages:
            for m in pat.finditer(normalise(p.get("text_plain", ""))):
                if doc_key == slides_doc:
                    topics = unit_topics.get(page_unit.get(p["page_no"], -1), [])
                else:
                    topics = sorted({t for e in ex_by_page.get((doc_key, p["page_no"]), []) for t in e.topics})
                statements.append({"doc_key": doc_key, "page_no": p["page_no"], "term": m.group(0),
                                   "topics": topics})
                for t in topics:
                    if t in feats:
                        feats[t]["cur_exam_statements_n"] += 1
                        prov[t]["cur_exam_statements_n"].append(f"{doc_key}#p{p['page_no']}")

    for t, refs in (struct_links or {}).items():
        if t in feats:
            feats[t]["cur_struct_recurrence_n"] = float(len(refs))
            prov[t]["cur_struct_recurrence_n"] = list(refs)
    return CurriculumResult(feats, {t: dict(v) for t, v in prov.items()}, statements, excluded)
