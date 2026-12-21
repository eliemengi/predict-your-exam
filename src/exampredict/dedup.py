"""Near-duplicate detection between exercise texts (character n-gram TF-IDF cosine).

This measures *textual* overlap only. Structural similarity between exam tasks and exercises
(same task pattern, different numbers) is NOT captured and must come from annotations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NEAR_DUPLICATE_THRESHOLD = 0.6


def normalise(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


@dataclass(frozen=True)
class Match:
    left: int
    right: int
    score: float


def best_matches(left: list[str], right: list[str], threshold: float = NEAR_DUPLICATE_THRESHOLD) -> list[Match]:
    """For each left text, its best right match if score >= threshold."""
    if not left or not right:
        return []
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), sublinear_tf=True, min_df=1)
    vec.fit([normalise(t) for t in left + right])
    a = vec.transform([normalise(t) for t in left])
    b = vec.transform([normalise(t) for t in right])
    sims = cosine_similarity(a, b)
    out = []
    for i in range(sims.shape[0]):
        j = int(sims[i].argmax())
        if sims[i, j] >= threshold:
            out.append(Match(i, j, float(sims[i, j])))
    return out
