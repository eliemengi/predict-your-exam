"""Interpretable structural descriptors and similarity between exam items and exercises.

Similarity levels (strongest first), each link keeps its evidence:
- exact:              identical normalised text
- near_identical:     char-5gram TF-IDF cosine >= near_identical_cosine
- same_structure:     weighted descriptor Jaccard >= same_structure_jaccard, identical
                      task-structure tags (table/graph/proof/...) and mostly the same numbers
- same_type_diff_numbers: as same_structure, but the numbers mostly differ (same task
                      type, different instance)
- shared_concept:     at least one shared topic-bearing descriptor tag
- lexical_only:       cosine >= lexical_cosine without any shared descriptor (superficial)
Scores are similarity measures, not probabilities. No external embedding services are used.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from exampredict.dedup import normalise as squash

LEVELS = ("exact", "near_identical", "same_structure", "same_type_diff_numbers", "shared_concept",
          "lexical_only")
STRONG_LEVELS = ("exact", "near_identical", "same_structure", "same_type_diff_numbers")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


@dataclass(frozen=True)
class Descriptors:
    tags: frozenset[str]
    numbers: frozenset[str]


class DescriptorSet:
    def __init__(self, cfg: dict[str, Any]):
        self.patterns = {k: re.compile(v["pattern"], re.IGNORECASE) for k, v in cfg.items()}
        self.topic = {k: v.get("topic") for k, v in cfg.items()}

    def describe(self, text: str) -> Descriptors:
        t = normalise(text)
        tags = frozenset(k for k, p in self.patterns.items() if p.search(t))
        nums = frozenset(re.findall(r"\d+", t))
        return Descriptors(tags, nums)

    def topics(self, d: Descriptors) -> set[str]:
        return {self.topic[t] for t in d.tags if self.topic.get(t)}

    def structural(self, d: Descriptors) -> frozenset[str]:
        """Topic-neutral task-structure tags (table, graph, proof, true/false, ...)."""
        return frozenset(t for t in d.tags if not self.topic.get(t))


def weighted_jaccard(a: frozenset[str], b: frozenset[str], idf: dict[str, float]) -> float:
    union = a | b
    if not union:
        return 0.0
    return sum(idf.get(t, 1.0) for t in a & b) / sum(idf.get(t, 1.0) for t in union)


def tag_idf(docs: list[Descriptors]) -> dict[str, float]:
    df = Counter(t for d in docs for t in d.tags)
    n = len(docs)
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


@dataclass
class Link:
    left: str
    right: str
    level: str
    score: float                  # weighted Jaccard (cosine for exact/near_identical/lexical_only)
    evidence: dict[str, Any] = field(default_factory=dict)


def classify(a_text: str, b_text: str, a: Descriptors, b: Descriptors, cosine: float,
             idf: dict[str, float], ds: DescriptorSet, thr: dict[str, float]) -> tuple[str | None, float, dict]:
    jac = weighted_jaccard(a.tags, b.tags, idf)
    shared = sorted(a.tags & b.tags)
    ev = {"shared_tags": shared, "jaccard": round(jac, 4), "cosine": round(cosine, 4),
          "shared_numbers": len(a.numbers & b.numbers)}
    if squash(a_text) and squash(a_text) == squash(b_text):
        return "exact", 1.0, ev
    if cosine >= thr["near_identical_cosine"]:
        return "near_identical", cosine, ev
    if jac >= thr["same_structure_jaccard"] and ds.structural(a) == ds.structural(b):
        nums = a.numbers | b.numbers
        num_overlap = len(a.numbers & b.numbers) / len(nums) if nums else 1.0
        ev["number_overlap"] = round(num_overlap, 4)
        level = "same_structure" if num_overlap >= 0.5 else "same_type_diff_numbers"
        return level, jac, ev
    if len(ds.topics(Descriptors(frozenset(shared), frozenset()))) >= thr["shared_concept_min_tags"]:
        return "shared_concept", jac, ev
    if cosine >= thr["lexical_cosine"]:
        return "lexical_only", cosine, ev
    return None, 0.0, ev


def link_texts(left: dict[str, str], right: dict[str, str], ds: DescriptorSet,
               thr: dict[str, float]) -> list[Link]:
    """Best link per left text (strongest level, then score); evidence preserved."""
    if not left or not right:
        return []
    lk, rk = list(left), list(right)
    desc = {("L", k): ds.describe(left[k]) for k in lk} | {("R", k): ds.describe(right[k]) for k in rk}
    idf = tag_idf(list(desc.values()))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), sublinear_tf=True)
    vec.fit([squash(left[k]) for k in lk] + [squash(right[k]) for k in rk])
    sims = cosine_similarity(vec.transform([squash(left[k]) for k in lk]),
                             vec.transform([squash(right[k]) for k in rk]))
    out = []
    for i, a in enumerate(lk):
        best: Link | None = None
        for j, b in enumerate(rk):
            level, score, ev = classify(left[a], right[b], desc[("L", a)], desc[("R", b)], float(sims[i, j]),
                                        idf, ds, thr)
            if level is None:
                continue
            cand = Link(a, b, level, round(score, 4), ev)
            if best is None or (LEVELS.index(level), -cand.score, b) < (LEVELS.index(best.level), -best.score,
                                                                         best.right):
                best = cand
        if best:
            out.append(best)
    return out


def item_texts(pages: list[dict], tasks: list[dict]) -> dict[str, str]:
    """Best-effort text per exam item ref (e.g. '2c'); for descriptors only, never authoritative."""
    from exampredict.annotation import subtask_ref
    from exampredict.review import split_subtasks, task_texts

    texts = task_texts(pages, tasks)
    out = {}
    for t in tasks:
        labels = [s["label"] for s in t["subtasks"]]
        parts = split_subtasks(texts.get(t["number"], ""), labels)
        head = texts.get(t["number"], "")
        for lab in labels:
            # the task stem (shared context) is prepended so short sub-parts keep their context
            stem = head[:head.find(f"({lab})")] if lab and f"({lab})" in head else ""
            out[subtask_ref(t["number"], lab)] = (stem[:400] + " " + parts.get(lab, "")).strip()
    return out


def topic_cooccurrence(present: dict[str, dict[str, float]]) -> dict[str, dict[str, int]]:
    """Counts of exams in which both coarse topics occur (descriptive only)."""
    codes = sorted({c for row in present.values() for c in row})
    out = {a: dict.fromkeys(codes, 0) for a in codes}
    for row in present.values():
        on = [c for c, v in row.items() if v == 1.0]
        for a in on:
            for b in on:
                out[a][b] += 1
    return out


def topic_sequence(exam_items: list[tuple[str, dict[str, float]]], coarse) -> list[str]:
    """Order of dominant coarse topics by task (descriptive; consecutive duplicates merged)."""
    seq: list[str] = []
    for _, topics in exam_items:
        if not topics:
            continue
        top = coarse(max(sorted(topics), key=lambda k: topics[k]))
        if not seq or seq[-1] != top:
            seq.append(top)
    return seq
