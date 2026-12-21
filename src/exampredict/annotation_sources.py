"""Annotation-source separation (Phase 6.2).

Three sources, never mixed and never silently substituted for each other:

* ``curated``  - the AI-curated annotation files ``data/annotations/<taxonomy>/<exam>.yaml``
  (status ``proposed``; exploratory datasets only);
* ``verified`` - the same files restricted to human-verified exams (validated mode; the only
  source usable for binding training/evaluation);
* ``engine``   - labels of the local annotation engine, stored as an immutable, content-addressed
  *engine run* ``data/annotations/engine_runs/<run_id>/`` (exploratory datasets only).

An engine label is never promoted: it has no reviewer, its state is ``auto_classified`` (or
``unclassified``), and validated mode rejects it. If an engine run lacks an exam, that exam is
*missing* - there is no fallback to curated labels.

Unclassified sub-parts are **unknown point mass**, not evidence that a topic was absent: a topic
that is not observed in an exam with unknown mass gets a *missing* occurrence label (not 0), point
shares stay fractions of the whole exam (unknown mass is never redistributed), and an exam whose
unknown share exceeds ``MAX_UNKNOWN_SHARE`` is excluded (the dataset abstains for that exam).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import Taxonomy, load_annotation, subtask_ref
from exampredict.config import Settings

SOURCES = ("curated", "verified", "engine")
SOURCE_LABEL = {"curated": "ai_curated_proposed", "verified": "human_verified", "engine": "engine_auto_classified"}
# Exams with more unclassified regular points than this are excluded from engine datasets.
MAX_UNKNOWN_SHARE = 0.10
EVAL_POOL_POLICIES = ("prior", "none")   # leakage-free reference pools for evaluation datasets


class SourceError(RuntimeError):
    pass


def source_for_mode(mode: str, annotation_source: str | None) -> str:
    """Resolve and check the (mode, source) combination. No silent fallback."""
    if annotation_source is None:
        return "verified" if mode == "validated" else "curated"
    if annotation_source not in SOURCES:
        raise SourceError(f"unknown annotation source {annotation_source!r}; options {SOURCES}")
    if mode == "validated" and annotation_source != "verified":
        raise SourceError(f"validated mode accepts only human-verified annotations, not {annotation_source!r}")
    if mode == "exploratory" and annotation_source == "verified":
        raise SourceError("annotation source 'verified' is the validated mode; use --mode validated")
    return annotation_source


def runs_dir(settings: Settings) -> Path:
    return settings.annotations_dir / "engine_runs"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- engine runs
def create_engine_run(settings: Settings, pool_policy: str = "prior", kinds: tuple[str, ...] = ("midterm", "final"),
                      rules_path: Path | None = None, conventions_path: Path | None = None) -> dict[str, Any]:
    """Run the local engine and store its labels as an immutable run (idempotent: identical
    inputs and outputs give the same run id; an existing run is verified, never rewritten)."""
    from exampredict.autoannotate.conventions import load_conventions
    from exampredict.autoannotate.engine import engine_items, exam_dates, run_engine
    from exampredict.features.dataset import git_state
    from exampredict.review_workflow import load_corpus

    corpus = load_corpus(settings)
    tax = corpus.tax
    conv = load_conventions(conventions_path, tax)
    labelled = {(k, it.ref): it.topics for k, ann in corpus.annotations.items() for it in ann.items.values()}
    items = engine_items(settings, kinds)
    dates = exam_dates(settings)
    auto, meta = run_engine(settings, tax, labelled, rules_path, kinds, pool_policy, items, dates)
    seg_sha = _sha((settings.interim_dir / "segments.json").read_bytes())
    # curated reference files that could enter the similarity pool (all of them for loeo)
    ref = {} if pool_policy == "none" else {k: _sha(p.read_bytes()) for k, p in sorted(corpus.paths.items())}
    files: dict[str, bytes] = {}
    by_exam: dict[str, list] = {}
    for lab in auto:
        by_exam.setdefault(lab.exam_key, []).append(lab)
    for exam_key, labs in sorted(by_exam.items()):
        doc = {"kind": "engine_annotation", "exam_key": exam_key, "taxonomy": f"{tax.taxonomy_id}@{tax.version}",
               "annotator": meta["rules"], "status": "auto_classified", "human_verification": False,
               "pool_policy": pool_policy,
               "note": "engine proposal; scores are rule weights / cosine similarities, not probabilities",
               "items": {lab.ref: {"topics": lab.topics, "vehicles": lab.vehicles, "types": lab.types,
                                   "method": lab.method, "support": lab.support, "rule_coarse": lab.rule_coarse,
                                   "knn_coarse": lab.knn_coarse, "knn_cosine": lab.knn_cosine,
                                   "neighbours": [n["item"] for n in lab.evidence.get("neighbours", [])]}
                         for lab in labs}}
        files[f"{exam_key}.yaml"] = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=140).encode("utf-8")
    params = {"pool_policy": pool_policy, "kinds": list(kinds), "rules": meta["rules"],
              "rules_sha256": meta["rules_sha256"], "conventions": conv.label, "conventions_sha256": conv.sha256,
              "taxonomy": f"{tax.taxonomy_id}@{tax.version}", "segments_sha256": seg_sha,
              "reference_annotations": ref}
    h = hashlib.sha256(json.dumps(params, sort_keys=True).encode())
    for name in sorted(files):
        h.update(name.encode())
        h.update(files[name])
    run_id = f"{pool_policy}-{h.hexdigest()[:12]}"
    out = runs_dir(settings) / run_id
    file_hashes = {name: _sha(b) for name, b in files.items()}
    if out.exists():
        stored = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if stored.get("files") != file_hashes:
            raise SourceError(f"engine run {run_id} exists with different content")
        return stored | {"path": str(out), "created": False}
    out.mkdir(parents=True, exist_ok=False)
    for name, b in files.items():
        with (out / name).open("xb") as fh:
            fh.write(b)
    info = {"run_id": run_id, "kind": "engine_run", "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            **params, "files": file_hashes, "n_items": len(auto),
            "support": dict(Counter(a.support for a in auto)), "code": git_state(),
            "human_verification": False,
            "hindsight_note": "the rules were written while looking at the whole historical corpus (in-sample); "
                              "a chronological pool removes similarity leakage, not this retrospective hindsight"}
    with (out / "run.json").open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(info, indent=1, ensure_ascii=False))
    return info | {"path": str(out), "created": True}


def list_engine_runs(settings: Settings) -> list[dict[str, Any]]:
    d = runs_dir(settings)
    return sorted((json.loads(p.read_text(encoding="utf-8")) | {"path": str(p.parent)}
                   for p in d.glob("*/run.json")), key=lambda r: r["created_at"]) if d.exists() else []


def resolve_engine_run(settings: Settings, run_id: str | None = None, pool_policy: str = "prior") -> dict[str, Any]:
    """The requested run (verified against its recorded hashes) or the latest run with ``pool_policy``."""
    runs = list_engine_runs(settings)
    if run_id:
        runs = [r for r in runs if r["run_id"] == run_id]
    else:
        runs = [r for r in runs if r["pool_policy"] == pool_policy]
    if not runs:
        raise SourceError(f"no engine run {run_id or f'with pool policy {pool_policy!r}'}; "
                          f"run `exampredict annotate engine-run --pool {pool_policy}` first")
    run = runs[-1]
    for name, sha in run["files"].items():
        p = Path(run["path"]) / name
        if not p.is_file() or _sha(p.read_bytes()) != sha:
            raise SourceError(f"engine run {run['run_id']}: {name} is missing or was modified")
    return run


# --------------------------------------------------------------------------- loading as exams
def engine_annotation(path: Path, taxonomy: Taxonomy) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("kind") != "engine_annotation" or raw.get("human_verification") is not False:
        raise SourceError(f"{path.name}: not an engine annotation (kind/human_verification)")
    if raw.get("taxonomy") != f"{taxonomy.taxonomy_id}@{taxonomy.version}":
        raise SourceError(f"{path.name}: taxonomy mismatch {raw.get('taxonomy')!r}")
    for ref, it in (raw.get("items") or {}).items():
        for code in list(it.get("topics") or {}) + list(it.get("vehicles") or []):
            if code not in taxonomy.topics:
                raise SourceError(f"{path.name}: {ref}: unknown topic {code}")
        if it.get("topics") and abs(sum(float(v) for v in it["topics"].values()) - 1.0) > 1e-6:
            raise SourceError(f"{path.name}: {ref}: topic weights do not sum to 1")
    return raw


def load_engine_exams(segments: dict[str, Any], run: dict[str, Any], taxonomy: Taxonomy,
                      kinds: tuple[str, ...] = ("midterm",), max_unknown_share: float = MAX_UNKNOWN_SHARE):
    """Exams labelled from an engine run (``features.labels.Exam`` with status ``engine``)."""
    from exampredict.features.labels import Exam, Item

    out = []
    for x in segments["exams"]:
        if x["kind"] not in kinds:
            continue
        path = Path(run["path"]) / f"{x['exam_key']}.yaml"
        base = (x["exam_key"], x["doc_key"], dt.date.fromisoformat(x["exam_date"]), x["semester"], x["kind"],
                x["attempt"], bool(x.get("author_stated")), x.get("total_points"))
        refs = [(subtask_ref(t["number"], s["label"]), s) for t in x["tasks"] for s in t["subtasks"]]
        if not path.exists():
            out.append(Exam(*base, tuple(Item(r, s.get("points"), bool(s.get("is_bonus")), s.get("page_no"), {}, (),
                                              (), None, None) for r, s in refs), "missing", None))
            continue
        raw = engine_annotation(path, taxonomy)
        labels = {str(k): v for k, v in (raw.get("items") or {}).items()}
        items = []
        for ref, s in refs:
            a = labels.get(ref) or {}
            topics = {str(k): float(v) for k, v in (a.get("topics") or {}).items()}
            items.append(Item(ref, s.get("points"), bool(s.get("is_bonus")), s.get("page_no"), topics,
                              tuple(a.get("vehicles") or ()), tuple(a.get("types") or ()),
                              "auto_classified" if topics else "unclassified", None))
        problems = [f"engine labels missing for {[r for r, _ in refs if r not in labels]}"] \
            if any(r not in labels for r, _ in refs) else []
        extra = sorted(set(labels) - {r for r, _ in refs})
        if extra:
            problems.append(f"engine labels without sub-part: {extra}")
        comp = completeness_of(items, labels)
        if comp["unknown_point_share"] is not None and comp["unknown_point_share"] > max_unknown_share:
            problems.append(f"unknown point share {comp['unknown_point_share']} > {max_unknown_share} (abstain)")
        out.append(Exam(*base, tuple(items), "engine", run["files"].get(path.name), tuple(problems)))
    return sorted(out, key=lambda e: e.exam_date)


def completeness_of(items, labels: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classified / unknown / conflicting point mass over the regular (non-bonus) sub-parts."""
    reg = [i for i in items if not i.is_bonus]
    total = sum(i.points or 0.0 for i in reg)
    unknown = [i for i in reg if not i.topics]
    conflict = [i for i in reg if labels and (labels.get(i.ref) or {}).get("support") == "conflict"]
    single = [i for i in reg if labels and (labels.get(i.ref) or {}).get("support") == "single_signal"]

    def share(xs):
        return round(sum(i.points or 0.0 for i in xs) / total, 6) if total else None

    return {"n_items": len(reg), "n_classified": len(reg) - len(unknown), "n_unclassified": len(unknown),
            "n_conflict": len(conflict), "n_single_signal": len(single),
            "unknown_point_share": share(unknown), "conflict_point_share": share(conflict),
            "unclassified_refs": [i.ref for i in unknown], "conflict_refs": [i.ref for i in conflict]}


def completeness_report(segments: dict[str, Any], run: dict[str, Any], taxonomy: Taxonomy,
                        kinds: tuple[str, ...] = ("midterm", "final")) -> dict[str, Any]:
    exams = load_engine_exams(segments, run, taxonomy, kinds, max_unknown_share=1.0)
    per = {}
    for e in exams:
        path = Path(run["path"]) / f"{e.exam_key}.yaml"
        labels = (yaml.safe_load(path.read_text(encoding="utf-8")).get("items") or {}) if path.exists() else {}
        per[e.exam_key] = {"kind": e.kind, "status": e.annotation_status,
                           **completeness_of(e.items, {str(k): v for k, v in labels.items()})}
    tot = Counter()
    for v in per.values():
        tot[v["kind"] + "_items"] += v["n_items"]
        tot[v["kind"] + "_unclassified"] += v["n_unclassified"]
        tot[v["kind"] + "_conflict"] += v["n_conflict"]
    return {"run_id": run["run_id"], "pool_policy": run["pool_policy"], "per_exam": per, "totals": dict(tot),
            "max_unknown_share": MAX_UNKNOWN_SHARE}


def curated_disagreements(settings: Settings, run: dict[str, Any], taxonomy: Taxonomy) -> list[dict[str, str]]:
    """Midterm sub-parts where the engine primary coarse topic differs from the curated one
    (conflicting classifications across sources; neither side is verified)."""
    out = []
    for p in sorted((settings.annotations_dir / taxonomy.taxonomy_id).glob("*.yaml")):
        cur = load_annotation(p, taxonomy)
        ep = Path(run["path"]) / p.name
        if not ep.exists():
            continue
        eng = yaml.safe_load(ep.read_text(encoding="utf-8")).get("items") or {}
        for ref, it in cur.items.items():
            e = (eng.get(ref) or {}).get("topics") or {}
            c1 = taxonomy.coarse(max(it.topics, key=lambda k: (it.topics[k], k))) if it.topics else None
            c2 = taxonomy.coarse(max(e, key=lambda k: (e[k], k))) if e else None
            if c1 != c2:
                out.append({"exam": cur.exam_key, "ref": ref, "curated": c1, "engine": c2})
    return out
