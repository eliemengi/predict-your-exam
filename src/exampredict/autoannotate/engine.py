"""Local automated annotation engine (Phase 6.1).

Deterministic, CPU-only, existing dependencies only (regex + scikit-learn TF-IDF). No LLM and no
network. It runs inside the application, without external services.

Per exam sub-part:
1. **Convention adapters** (encodings of the adopted conventions) fire first.
2. **Topic rules** (subject adapter `config/annotation/<module>_rules_v*.yaml`) score fine topics;
   sub-part matches count fully, task-stem matches by `stem_weight`, and task headings are
   ignored (content over headings).
3. **Similarity**: TF-IDF character n-grams against the labelled items of the OTHER exams
   (leave-one-exam-out). This is an independent second signal.
4. **Task-type rules**.

`support` compares the two topic signals: consistent | conflict | single_signal | unclassified.
Scores are rule weights and cosine similarities, **not probabilities**; nothing is calibrated.
Engine output is a proposal (`auto_classified`) and is never a verification.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import Taxonomy, subtask_ref
from exampredict.config import CONFIG_DIR, Settings

DEFAULT_RULES = CONFIG_DIR / "annotation" / "math1_hka_rules_v1.yaml"
_HEADING = re.compile(r"^\s*(\d+\s+)?aufgabe\s*:?\s*\d*\s*:?[^\n(]{0,60}(\([^)]*\))?", re.IGNORECASE)


@dataclass(frozen=True)
class EngineItem:
    exam_key: str
    kind: str
    ref: str
    points: float | None
    page: int | None
    text: str          # sub-part text (normalised)
    stem: str          # task stem without heading (normalised)


@dataclass
class AutoLabel:
    exam_key: str
    ref: str
    kind: str
    points: float | None
    topics: dict[str, float]
    vehicles: list[str]
    types: list[str]
    method: str                       # rules | convention:<name> | similarity | unclassified
    support: str                      # consistent | conflict | single_signal | unclassified
    rule_coarse: str | None
    knn_coarse: str | None
    knn_cosine: float
    evidence: dict[str, Any] = field(default_factory=dict)


_REFERENCE = re.compile(r"^\(\w\)\.?\s*wie (in )?\((?P<ref>\w)\)", re.IGNORECASE)
_HINT = re.compile(r"\bhinweis(e)?\b\s*(\([^)]*\))?\s*:", re.IGNORECASE)


def split_hint(text: str) -> tuple[str, str]:
    """Separate a trailing "Hinweis(e): ..." block (help text, scored at stem weight)."""
    m = _HINT.search(text)
    if not m or m.start() == 0:
        return text, ""
    return text[:m.start()].rstrip(), text[m.start():]


def normalise(text: str) -> str:
    """Lower case, line-break hyphenation joined ("line- arkombination"), whitespace collapsed."""
    text = re.sub(r"(\w)-\s*\n\s*([a-zäöüß])", r"\1\2", text)
    text = re.sub(r"(\w)- ([a-zäöüß])", r"\1\2", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def strip_heading(text: str) -> str:
    return _HEADING.sub("", text, count=1)


def load_rules(path: Path | None = None, tax: Taxonomy | None = None) -> tuple[dict[str, Any], str]:
    path = path or DEFAULT_RULES
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8"))
    if tax is not None:
        if raw.get("taxonomy") != f"{tax.taxonomy_id}@{tax.version}":
            raise ValueError(f"rules taxonomy mismatch {raw.get('taxonomy')!r}")
        bad = [r["topic"] for r in raw["topics"] if r["topic"] not in tax.topics]
        bad += [code for c in raw.get("conventions") or [] for code in (c.get("topics") or {c.get("primary"): 1})
                if code not in tax.topics]
        bad += [t["type"] for t in raw["types"] if t["type"] not in tax.task_types]
        if bad:
            raise ValueError(f"rules reference unknown taxonomy codes: {bad}")
    for r in raw["topics"] + raw["types"]:
        r["_re"] = re.compile(r["pattern"], re.IGNORECASE)
    for c in raw.get("conventions") or []:
        c["_all"] = [re.compile(p, re.IGNORECASE) for p in c.get("all") or []]
        c["_none"] = [re.compile(p, re.IGNORECASE) for p in c.get("none") or []]
        c["_stem"] = [re.compile(p, re.IGNORECASE) for p in c.get("stem_any") or []]
    return raw, hashlib.sha256(blob).hexdigest()


def rules_label(raw: dict[str, Any]) -> str:
    return f"engine:{raw['rules_id']}@{raw['version']}"


# --------------------------------------------------------------------------- corpus
def engine_items(settings: Settings, kinds: tuple[str, ...] = ("midterm", "final")) -> list[EngineItem]:
    from exampredict.review import split_subtasks, task_texts

    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    manifest = {e["doc_key"]: e for e in json.loads(settings.manifest_path.read_text(encoding="utf-8"))["entries"]}
    out = []
    for x in sorted(seg["exams"], key=lambda e: e["exam_date"]):
        if x["kind"] not in kinds:
            continue
        pages = json.loads((settings.interim_dir / "pages" / f"{manifest[x['doc_key']]['sha256']}.json")
                           .read_text(encoding="utf-8"))
        texts = task_texts(pages, x["tasks"])
        for t in x["tasks"]:
            body = strip_heading(texts.get(t["number"], ""))
            labels = [s["label"] for s in t["subtasks"]]
            parts = split_subtasks(body, labels)
            first = min((body.find(f"({lab})") for lab in labels if lab and f"({lab})" in body), default=len(body))
            stem = body[:first] if labels != [""] else ""
            for s in t["subtasks"]:
                main, hint = split_hint(parts.get(s["label"], ""))
                out.append(EngineItem(x["exam_key"], x["kind"], subtask_ref(t["number"], s["label"]),
                                      s.get("points"), s.get("page_no"), normalise(main),
                                      normalise(f"{stem} {hint}")))
    return out


# --------------------------------------------------------------------------- rules
def _convention(item: EngineItem, raw: dict[str, Any]) -> dict[str, Any] | None:
    for c in raw.get("conventions") or []:
        if all(p.search(item.text) for p in c["_all"]) and not any(p.search(item.text) for p in c["_none"]) \
                and (not c["_stem"] or any(p.search(item.stem + " " + item.text) for p in c["_stem"])):
            return c
    return None


def topic_scores(item: EngineItem, raw: dict[str, Any]) -> tuple[dict[str, float], dict[str, list[str]]]:
    scores: dict[str, float] = defaultdict(float)
    evidence: dict[str, list[str]] = defaultdict(list)
    sw = float(raw.get("stem_weight", 0.5))
    for r in raw["topics"]:
        if m := r["_re"].search(item.text):
            scores[r["topic"]] += float(r["weight"])
            evidence[r["topic"]].append(f"text:{m.group(0)[:30]}")
        elif item.stem and (m := r["_re"].search(item.stem)):
            scores[r["topic"]] += float(r["weight"]) * sw
            evidence[r["topic"]].append(f"stem:{m.group(0)[:30]}")
    return dict(scores), dict(evidence)


def classify_types(item: EngineItem, raw: dict[str, Any]) -> list[str]:
    found = [t["type"] for t in raw["types"] if t["_re"].search(item.text)]
    return list(dict.fromkeys(found))[: int(raw.get("max_types", 2))]


def classify_rules(item: EngineItem, raw: dict[str, Any], tax: Taxonomy
                   ) -> tuple[dict[str, float], list[str], str, dict[str, Any]]:
    scores, ev = topic_scores(item, raw)
    vehicle_only = {r["topic"] for r in raw["topics"] if r.get("role") == "vehicle_only"}
    conv = _convention(item, raw)
    if conv is not None:
        topics = {str(k): float(v) for k, v in (conv.get("topics") or {conv["primary"]: 1.0}).items()}
        primary, method = max(topics, key=lambda k: topics[k]), f"convention:{conv['convention']}"
        vehicles = list(conv.get("vehicles") or [])
    else:
        cand = {t: s for t, s in scores.items() if t not in vehicle_only}
        if not cand:
            return {}, [], "none", {"matches": ev}
        order = list(tax.topics)
        top_w = {t: max((float(r["weight"]) for r in raw["topics"] if r["topic"] == t and r["_re"].search(item.text)),
                        default=0.0) for t in cand}
        # ties: the topic with the most specific single match wins, then taxonomy order
        primary = max(cand, key=lambda t: (cand[t], top_w[t], -order.index(t)))
        topics, method, vehicles = {primary: 1.0}, "rules", []
    pcs = {tax.coarse(t) for t in topics}
    extra = sorted((t for t, s in scores.items() if t not in topics and tax.coarse(t) not in pcs
                    and (s >= 1.0 or t in vehicle_only)), key=lambda t: -scores[t])
    for t in extra:
        if t not in vehicles and tax.coarse(t) not in {tax.coarse(v) for v in vehicles} and len(vehicles) < 2:
            vehicles.append(t)
    return topics, vehicles, method, {"matches": ev, "scores": {k: round(v, 2) for k, v in scores.items()}}


# --------------------------------------------------------------------------- similarity
POOL_POLICIES = ("loeo", "prior", "none")
"""Reference-pool policies for the similarity signal (Phase 6.2):

- ``loeo``  leave-one-exam-out: labelled items of ALL other exams, including later ones (Phase 6.1
  default; retrospective, not usable for leakage-free evaluation datasets);
- ``prior`` only labelled items of exams dated strictly BEFORE the item's exam (chronological; the
  annotation of an exam never depends on later exams or later curated labels);
- ``none``  no similarity signal (rules and conventions only).
"""


class Neighbours:
    """TF-IDF character n-gram neighbours among labelled items of other exams."""

    def __init__(self, items: list[EngineItem], labels: dict[tuple[str, str], dict[str, float]], cfg: dict[str, Any],
                 pool_policy: str = "loeo", exam_dates: dict[str, str] | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if pool_policy not in POOL_POLICIES:
            raise ValueError(f"unknown pool policy {pool_policy!r}; options {POOL_POLICIES}")
        if pool_policy == "prior" and not exam_dates:
            raise ValueError("pool policy 'prior' needs exam dates")
        self.items, self.labels, self.cfg = items, labels, cfg
        self.pool_policy, self.exam_dates = pool_policy, exam_dates or {}
        docs = [f"{i.text} {i.stem[:200]}" for i in items]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(cfg["ngram_min"], cfg["ngram_max"]))
        self.X = self.vec.fit_transform(docs)
        self.index = {(i.exam_key, i.ref): n for n, i in enumerate(items)}

    def in_pool(self, candidate: EngineItem, item: EngineItem) -> bool:
        if candidate.exam_key == item.exam_key or (candidate.exam_key, candidate.ref) not in self.labels:
            return False
        if self.pool_policy == "none":
            return False
        if self.pool_policy == "prior":
            return self.exam_dates[candidate.exam_key] < self.exam_dates[item.exam_key]
        return True

    def query(self, item: EngineItem, tax: Taxonomy) -> tuple[str | None, float, list[dict[str, Any]]]:
        n = self.index[(item.exam_key, item.ref)]
        sims = (self.X @ self.X[n].T).toarray().ravel()
        cands = [(float(sims[j]), it) for j, it in enumerate(self.items) if self.in_pool(it, item)]
        top = sorted(cands, key=lambda c: -c[0])[: int(self.cfg["k"])]
        top = [c for c in top if c[0] >= float(self.cfg["min_cosine"])]
        if not top:
            return None, 0.0, []
        votes: dict[str, float] = defaultdict(float)
        for cos, it in top:
            for code, w in self.labels[(it.exam_key, it.ref)].items():
                votes[tax.coarse(code)] += cos * w
        best = max(votes, key=lambda c: votes[c])
        return best, top[0][0], [{"item": f"{it.exam_key}/{it.ref}", "cosine": round(c, 3),
                                  "topics": self.labels[(it.exam_key, it.ref)]} for c, it in top[:3]]

    def fine_vote(self, nbrs: list[dict[str, Any]]) -> dict[str, float]:
        votes: dict[str, float] = defaultdict(float)
        for nb in nbrs:
            for code, w in nb["topics"].items():
                votes[code] += nb["cosine"] * w
        return dict(votes)


# --------------------------------------------------------------------------- run
def exam_dates(settings: Settings) -> dict[str, str]:
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    return {x["exam_key"]: x["exam_date"] for x in seg["exams"]}


def run_engine(settings: Settings, tax: Taxonomy, labelled: dict[tuple[str, str], dict[str, float]],
               rules_path: Path | None = None, kinds: tuple[str, ...] = ("midterm", "final"),
               pool_policy: str = "loeo", items: list[EngineItem] | None = None,
               dates: dict[str, str] | None = None) -> tuple[list[AutoLabel], dict[str, Any]]:
    """``labelled``: (exam_key, ref) -> primary topic weights of the curated (proposed or verified)
    annotations; used only as similarity neighbours from OTHER exams, restricted by ``pool_policy``."""
    raw, sha = load_rules(rules_path, tax)
    items = items if items is not None else engine_items(settings, kinds)
    if pool_policy == "prior" and dates is None:
        dates = exam_dates(settings)
    nb = Neighbours(items, labelled, raw["similarity"], pool_policy, dates)
    out: list[AutoLabel] = []
    done: dict[tuple[str, str], AutoLabel] = {}
    for it in items:
        topics, vehicles, method, ev = classify_rules(it, raw, tax)
        m = _REFERENCE.match(it.text)
        task = re.match(r"\d+", it.ref).group(0)
        if m and (it.exam_key, task + m["ref"]) in done:          # "(d) Wie (c), jedoch für g"
            src = done[(it.exam_key, task + m["ref"])]
            topics, vehicles, method = dict(src.topics), list(src.vehicles), f"reference:{task + m['ref']}"
        knn_coarse, knn_cos, nbrs = nb.query(it, tax)
        rule_coarse = tax.coarse(next(iter(topics))) if topics else None
        if not topics and knn_coarse is not None:
            votes = nb.fine_vote(nbrs)
            fine = max(votes, key=lambda c: votes[c])
            topics, method = {fine: 1.0}, "similarity"
        if rule_coarse and knn_coarse:
            support = "consistent" if rule_coarse == knn_coarse else "conflict"
        elif rule_coarse or knn_coarse:
            support = "single_signal"
        else:
            support, method = "unclassified", "unclassified"
        lab = AutoLabel(it.exam_key, it.ref, it.kind, it.points, topics, vehicles, classify_types(it, raw),
                        method, support, rule_coarse, knn_coarse, round(knn_cos, 3),
                        {**ev, "neighbours": nbrs, "text_chars": len(it.text)})
        done[(it.exam_key, it.ref)] = lab
        out.append(lab)
    return out, {"rules": rules_label(raw), "rules_sha256": sha, "n_items": len(items), "pool_policy": pool_policy}


def write_auto(settings: Settings, tax: Taxonomy, labels: list[AutoLabel], meta: dict[str, Any]) -> list[Path]:
    """Engine proposals per exam in ``data/annotations/auto/<taxonomy>/`` (never the curated files)."""
    out_dir = settings.annotations_dir / "auto" / tax.taxonomy_id
    out_dir.mkdir(parents=True, exist_ok=True)
    by_exam: dict[str, list[AutoLabel]] = defaultdict(list)
    for lab in labels:
        by_exam[lab.exam_key].append(lab)
    paths = []
    for exam_key, labs in by_exam.items():
        doc = {"kind": "auto_annotation", "exam_key": exam_key, "taxonomy": f"{tax.taxonomy_id}@{tax.version}",
               "annotator": meta["rules"], "rules_sha256": meta["rules_sha256"], "status": "proposed",
               "annotation_state": "auto_classified", "human_verification": False,
               "note": "scores are rule weights / cosine similarities, not probabilities",
               "items": {lab.ref: {"topics": lab.topics, "vehicles": lab.vehicles, "types": lab.types,
                                   "method": lab.method, "support": lab.support, "rule_coarse": lab.rule_coarse,
                                   "knn_coarse": lab.knn_coarse, "knn_cosine": lab.knn_cosine,
                                   "evidence": lab.evidence.get("matches", {})} for lab in labs}}
        p = out_dir / f"{exam_key}.yaml"
        p.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=140), encoding="utf-8")
        paths.append(p)
    return paths
