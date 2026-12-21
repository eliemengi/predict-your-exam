"""Build exam x topic and exam x task-type-group datasets with full provenance.

One row per (exam, eligible unit). Historical rows use only exams before the row's cutoff;
the target row (e.g. WS 2026/27 midterm) carries no labels. Subtasks are never rows.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from exampredict.annotation import Taxonomy, load_taxonomy
from exampredict.config import CONFIG_DIR, Settings
from exampredict.features import MODES
from exampredict.features.config import FeatureConfig, load_feature_config, load_target
from exampredict.features.curriculum import CurriculumResult, curriculum_features, exercise_id, exercise_topics
from exampredict.features.historical import Obs, historical_features
from exampredict.features.labels import Exam, Label, load_exams, task_group_labels, topic_labels
from exampredict.features.structure import (STRONG_LEVELS, DescriptorSet, Link, item_texts, link_texts,
                                            topic_cooccurrence, topic_sequence)

ID_COLUMNS = ["exam_id", "module_id", "semester_id", "exam_date", "exam_kind", "attempt", "row_role",
              "unit_kind", "unit_id", "scope_status", "prediction_cutoff", "cutoff_source"]
META_COLUMNS = ["annotation_status", "provisional", "n_items", "source_exam_keys", "source_snapshot_id"]
CONTEXT = ["ctx_is_ws", "ctx_is_resit", "ctx_author_stated"]
CURRICULUM = ["cur_available", "cur_regular_n", "cur_supplementary_n", "cur_weeks_n", "cur_lecture_units_n",
              "cur_lecture_pages", "cur_exam_statements_n", "cur_struct_recurrence_n", "cur_legacy_overlap_n"]
HISTORY_POLICIES = ("all_prior", "prior_semesters")
FLOAT_DIGITS = 10


def semester_start(code: str) -> dt.date:
    return dt.date(int(code[2:6]), 10, 1) if code.startswith("WS") else dt.date(int(code[2:6]), 4, 1)


@dataclass
class Context:
    settings: Settings
    taxonomy: Taxonomy
    fcfg: FeatureConfig
    target: dict[str, Any]
    segments: dict[str, Any]
    manifest: dict[str, Any]
    exams: list[Exam]
    segments_sha256: str
    pages_cache: dict[str, list[dict]] = field(default_factory=dict)
    annotation_source: str = "curated"          # curated | verified | engine (Phase 6.2)
    engine_run: dict[str, Any] | None = None     # engine run record when annotation_source == engine
    target_sha256: str | None = None             # sha256 of the target config bytes used

    @property
    def descriptors(self) -> DescriptorSet:
        return DescriptorSet(self.fcfg.raw["descriptors"])

    def doc(self, doc_key: str) -> dict[str, Any]:
        return next(e for e in self.manifest["entries"] if e["doc_key"] == doc_key)

    def pages(self, doc_key: str) -> list[dict]:
        if doc_key not in self.pages_cache:
            sha = self.doc(doc_key)["sha256"]
            path = self.settings.interim_dir / "pages" / f"{sha}.json"
            self.pages_cache[doc_key] = json.loads(path.read_text(encoding="utf-8"))
        return self.pages_cache[doc_key]

    def with_exams(self, exams: list[Exam]) -> Context:
        return dataclasses.replace(self, exams=exams)


def load_context(settings: Settings, fcfg: FeatureConfig | None = None, target_path: Path | None = None,
                 annotation_pins: dict[str, str] | None = None, segments_path: Path | None = None,
                 annotation_source: str = "curated", engine_run_id: str | None = None,
                 engine_pool: str = "prior", target_sha256: str | None = None) -> Context:
    """``annotation_source``: curated (AI-curated files) | verified (same files, validated mode) |
    engine (an immutable engine run; never mixed with curated labels, no fallback).
    ``target_sha256`` pins an older target config (snapshot reproduction)."""
    seg_path = segments_path or settings.interim_dir / "segments.json"
    if not seg_path.exists():
        raise FileNotFoundError("data/interim/segments.json missing: run `exampredict ingest` first")
    fcfg = fcfg or load_feature_config()
    tax = load_taxonomy()
    if fcfg.raw["taxonomy"] != f"{tax.taxonomy_id}@{tax.version}":
        raise ValueError("feature config taxonomy does not match the loaded taxonomy")
    segments = json.loads(seg_path.read_text(encoding="utf-8"))
    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    kinds = tuple(fcfg.historical["exam_kinds"])
    from exampredict.annotation_store import resolve
    from exampredict.features.config import load_target_versioned

    run = None
    if annotation_source == "engine":
        from exampredict.annotation_sources import load_engine_exams, resolve_engine_run

        run = resolve_engine_run(settings, engine_run_id, engine_pool)
        exams = load_engine_exams(segments, run, tax, kinds)
    elif annotation_source in ("curated", "verified"):
        exams = load_exams(segments, settings.annotations_dir, tax, kinds, annotation_pins,
                           lambda path, sha: resolve(settings, path, sha))
    else:
        raise ValueError(f"unknown annotation source {annotation_source!r}")
    target, tsha = load_target_versioned(target_path, target_sha256)
    return Context(settings, tax, fcfg, target, segments, manifest, exams,
                   hashlib.sha256(seg_path.read_bytes()).hexdigest(), annotation_source=annotation_source,
                   engine_run=run, target_sha256=tsha)


def _dataset_id(ctx: Context, mode: str, base: str, history_policy: str) -> str:
    src = "" if ctx.annotation_source in ("curated", "verified") else f"{ctx.annotation_source}_"
    return f"{mode}_{src}{base}" + ("" if history_policy == "all_prior" else f"_{history_policy}")


def _source_params(ctx: Context) -> dict[str, Any]:
    """Build parameters that identify a non-default annotation source (absent for curated/verified,
    so the content hashes of earlier snapshots are unchanged)."""
    if ctx.annotation_source in ("curated", "verified"):
        return {}
    from exampredict.annotation_sources import MAX_UNKNOWN_SHARE

    return {"annotation_source": ctx.annotation_source, "engine_run": ctx.engine_run["run_id"],
            "max_unknown_share": MAX_UNKNOWN_SHARE}


# --------------------------------------------------------------------------- helpers
def coarse_codes(tax: Taxonomy) -> list[str]:
    return [c for c in tax.topics if tax.level(c) == 1]


def _ctx_features(semester: str, attempt: str, author_stated: bool) -> dict[str, float]:
    return {"ctx_is_ws": 1.0 if semester.startswith("WS") else 0.0,
            "ctx_is_resit": {"main": 0.0, "resit": 1.0}.get(attempt, math.nan),
            "ctx_author_stated": 1.0 if author_stated else 0.0}


def _history(exams: list[Exam], cutoff: dt.date, semester: str, policy: str, mode: str) -> list[Exam]:
    if policy not in HISTORY_POLICIES:
        raise ValueError(f"unknown history policy {policy!r}")
    out = [e for e in exams if e.exam_date < cutoff and e.usable(mode)]
    if policy == "prior_semesters":
        out = [e for e in out if semester_start(e.semester) < semester_start(semester)]
    return out


def source_snapshot_id(ctx: Context) -> str:
    parts = [ctx.segments_sha256] + sorted(f"{e.exam_key}:{e.annotation_sha256}" for e in ctx.exams)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


@dataclass
class BuildResult:
    dataset_id: str
    rows: pd.DataFrame
    feature_columns: dict[str, list[str]]
    target_columns: list[str]
    params: dict[str, Any]
    excluded_exams: list[dict[str, str]]
    artifacts: dict[str, Any] = field(default_factory=dict)


def resolve_cutoff(target: dict[str, Any], cutoff: dt.date | None, today: dt.date | None = None) -> tuple[dt.date, str]:
    if cutoff:
        return cutoff, "cli"
    if target.get("information_cutoff"):
        return dt.date.fromisoformat(str(target["information_cutoff"])), "target_config"
    today = today or dt.date.today()
    # information state at the end of the build day (target cutoff unset in config) ...
    cut = today + dt.timedelta(days=1)
    exam = target.get("exam_date")
    if exam and cut > dt.date.fromisoformat(str(exam)):
        # ... but never past the exam-day boundary (start time unknown: nothing from the exam day counts)
        return dt.date.fromisoformat(str(exam)), "exam_day_boundary"
    return cut, "build_date_end_of_day"


# --------------------------------------------------------------------------- structural links
def structural_links(ctx: Context, history: list[Exam], cutoff: dt.date) -> list[Link]:
    """Links from historical exam items (before cutoff) to current-semester exercises."""
    ds = ctx.descriptors
    cm = ctx.target["current_material"]
    ex = [x for x in exercise_topics(ctx.segments["exercises"], ctx.fcfg.raw, ds)
          if x.semester == cm["semester"] and x.available_on and x.available_on < cutoff]
    by_id = {exercise_id(x): x for x in ctx.segments["exercises"]}
    right = {x.ex_id: by_id[x.ex_id]["text"] for x in ex}
    left: dict[str, str] = {}
    seg_by_key = {x["exam_key"]: x for x in ctx.segments["exams"]}
    for e in history:
        texts = item_texts(ctx.pages(e.doc_key), seg_by_key[e.exam_key]["tasks"])
        left |= {f"{e.exam_key}:{ref}": t for ref, t in texts.items() if t}
    return link_texts(left, right, ds, ctx.fcfg.raw["similarity"])


def _struct_by_topic(ctx: Context, links: list[Link], history: list[Exam]) -> dict[str, list[str]]:
    items = {f"{e.exam_key}:{i.ref}": i for e in history for i in e.regular_items}
    out: dict[str, list[str]] = {}
    for lk in links:
        if lk.level not in STRONG_LEVELS or lk.left not in items:
            continue
        for code in {ctx.taxonomy.coarse(k) for k in items[lk.left].topics}:
            out.setdefault(code, []).append(f"{lk.left}->{lk.right}({lk.level})")
    return out


def _curriculum(ctx: Context, codes: list[str], history: list[Exam], cutoff: dt.date) -> tuple[CurriculumResult, list[Link]]:
    cm = ctx.target["current_material"]
    docs = cm["exercise_documents"] + [cm["slides_document"], cm["script_document"]]
    pages = {d: ctx.pages(d) for d in docs}
    slides = next((e for e in ctx.manifest["entries"] if e["doc_key"] == cm["slides_document"]), {})
    # undated slides: first observation in the workspace (stable across re-ingests since Phase 6.1;
    # older manifests only carry the generation time)
    observed = dt.datetime.fromisoformat(slides.get("first_observed_at") or ctx.manifest["generated_at"]).date()
    links = structural_links(ctx, history, cutoff)
    res = curriculum_features(codes, ctx.segments, pages, ctx.fcfg.raw, ctx.descriptors, cm["semester"], cutoff,
                              observed, cm["slides_document"], _struct_by_topic(ctx, links, history))
    return res, links


# --------------------------------------------------------------------------- builders
def _unit_rows(ctx: Context, mode: str, unit_kind: str, units: list[str], labels_fn, cutoff: dt.date,
               cutoff_source: str, history_policy: str, scope: dict[str, str], with_curriculum: bool):
    params = ctx.fcfg.historical
    snap = source_snapshot_id(ctx)
    module = ctx.target["module"]
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    labels = {e.exam_key: labels_fn(e) for e in ctx.exams}

    def history_rows(exam_cutoff, semester, term):
        hist = _history(ctx.exams, exam_cutoff, semester, history_policy, mode)
        out = {}
        for u in units:
            obs = [Obs(h.exam_key, h.exam_date, h.term, labels[h.exam_key][u].present, labels[h.exam_key][u].share,
                       labels[h.exam_key][u].vehicle_present) for h in hist]
            out[u] = historical_features(exam_cutoff, term, obs, params)
        return hist, out

    for e in ctx.exams:
        if mode == "validated" and not e.usable(mode):
            excluded.append({"exam_key": e.exam_key,
                             "reason": f"annotation_status={e.annotation_status}; problems={list(e.problems)}"})
            continue
        _, feats = history_rows(e.exam_date, e.semester, e.term)
        for u in units:
            lab: Label = labels[e.exam_key][u]
            f, src = feats[u]
            rows.append({"exam_id": e.exam_key, "module_id": module, "semester_id": e.semester,
                         "exam_date": e.exam_date.isoformat(), "exam_kind": e.kind, "attempt": e.attempt,
                         "row_role": "history", "unit_kind": unit_kind, "unit_id": u, "scope_status": "historical",
                         "prediction_cutoff": e.exam_date.isoformat(), "cutoff_source": "exam_date",
                         **f, **_ctx_features(e.semester, e.attempt, e.author_stated),
                         **dict.fromkeys(CURRICULUM, math.nan), "cur_available": 0.0,
                         "target_present": lab.present, "target_point_share": lab.share,
                         "vehicle_present": lab.vehicle_present,
                         "annotation_status": e.annotation_status if e.usable(mode) else
                         f"unusable:{e.annotation_status}",
                         "provisional": int(mode == "exploratory"), "n_items": len(e.items),
                         "source_exam_keys": ";".join(src), "source_snapshot_id": snap})

    # target row(s): no labels, history strictly before the cutoff
    tgt_sem = ctx.target["semester"]
    hist, feats = history_rows(cutoff, tgt_sem, tgt_sem[:2])
    cur: CurriculumResult | None = None
    links: list[Link] = []
    if with_curriculum:
        cur, links = _curriculum(ctx, units, hist, cutoff)
    for u in units:
        status = scope.get(u, "covered" if u in ctx.target["scope"]["covered_topics"] else
                           "conditional" if u in ctx.target["scope"].get("conditional_topics", []) else
                           "not_listed") if unit_kind == "topic" else "n/a"
        if status == "excluded":
            continue
        f, src = feats[u]
        curf = ({**cur.features[u], "cur_available": 1.0} if cur else
                {**dict.fromkeys(CURRICULUM, math.nan), "cur_available": 0.0})
        rows.append({"exam_id": ctx.target["target_id"], "module_id": module, "semester_id": tgt_sem,
                     "exam_date": str(ctx.target.get("exam_date") or ""), "exam_kind": ctx.target["exam_kind"],
                     "attempt": ctx.target["attempt"], "row_role": "target", "unit_kind": unit_kind, "unit_id": u,
                     "scope_status": status, "prediction_cutoff": cutoff.isoformat(), "cutoff_source": cutoff_source,
                     **f, **_ctx_features(tgt_sem, ctx.target["attempt"], False), **curf,
                     "target_present": math.nan, "target_point_share": math.nan, "vehicle_present": math.nan,
                     "annotation_status": "target_unlabelled", "provisional": int(mode == "exploratory"),
                     "n_items": 0, "source_exam_keys": ";".join(src), "source_snapshot_id": snap})
    return rows, excluded, cur, links


def _finish(dataset_id: str, rows: list[dict], fcfg: FeatureConfig, extra_feature_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    hist_cols = sorted(c for c in df.columns if c.startswith("hist_"))
    feature_cols = hist_cols + CONTEXT + CURRICULUM + extra_feature_cols
    targets = ["target_present", "target_point_share", "vehicle_present"]
    df = df[ID_COLUMNS + feature_cols + targets + META_COLUMNS]
    return df.sort_values(["row_role", "exam_date", "exam_id", "unit_id"],
                          key=lambda s: s.map({"history": 0, "target": 1}) if s.name == "row_role" else s
                          ).reset_index(drop=True)


def feature_groups(df: pd.DataFrame, fcfg: FeatureConfig) -> dict[str, list[str]]:
    feats = [c for c in df.columns if c.startswith(("hist_", "ctx_", "cur_"))]
    return {"core": [c for c in fcfg.core if c in feats],
            "experimental": [c for c in feats if c not in fcfg.core],
            "historical": [c for c in feats if c.startswith("hist_")],
            "context": [c for c in feats if c.startswith("ctx_")],
            "curriculum": [c for c in feats if c.startswith("cur_")]}


def build_exam_topic(ctx: Context, mode: str, cutoff: dt.date, cutoff_source: str, scenario: str = "la_conditional",
                     history_policy: str = "all_prior", with_curriculum: bool = True) -> BuildResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    scenarios = ctx.target["scope_scenarios"]
    if scenario not in scenarios:
        raise ValueError(f"unknown scenario {scenario!r}; options: {sorted(scenarios)}")
    codes = coarse_codes(ctx.taxonomy)
    rows, excluded, cur, links = _unit_rows(
        ctx, mode, "topic", codes, lambda e: topic_labels(e, codes, ctx.taxonomy, mode), cutoff, cutoff_source,
        history_policy, scenarios[scenario], with_curriculum)
    _require_rows(rows, mode, excluded)
    df = _finish("exam_topic", rows, ctx.fcfg, [])
    hist = [e for e in ctx.exams if e.usable(mode) and e.exam_date < cutoff]
    present = {e.exam_key: {c: lab.present for c, lab in topic_labels(e, codes, ctx.taxonomy, mode).items()}
               for e in hist}
    artifacts = {
        "cooccurrence": topic_cooccurrence(present),
        "topic_sequences": {e.exam_key: topic_sequence([(i.ref, i.topics) for i in e.regular_items],
                                                       ctx.taxonomy.coarse) for e in hist},
        "similarity_links": [dataclasses.asdict(lk) for lk in links],
        "curriculum_provenance": cur.provenance if cur else {},
        "curriculum_excluded_sources": cur.excluded if cur else [],
        "exam_statements": cur.exam_statements if cur else [],
    }
    if ctx.annotation_source == "engine":
        artifacts["annotation_completeness"] = _completeness(ctx)
    return BuildResult(_dataset_id(ctx, mode, "exam_topic", history_policy),
                       df, feature_groups(df, ctx.fcfg), ["target_present", "target_point_share"],
                       {"mode": mode, "scenario": scenario, "history_policy": history_policy,
                        "cutoff": cutoff.isoformat(), "cutoff_source": cutoff_source, "unit_kind": "topic",
                        "with_curriculum": with_curriculum, "feature_config_sha256": ctx.fcfg.sha256,
                        **_source_params(ctx)},
                       excluded, artifacts)


def _completeness(ctx: Context) -> dict[str, Any]:
    import yaml

    from exampredict.annotation_sources import completeness_of

    out = {}
    for e in ctx.exams:
        path = Path(ctx.engine_run["path"]) / f"{e.exam_key}.yaml"
        labels = (yaml.safe_load(path.read_text(encoding="utf-8")).get("items") or {}) if path.exists() else {}
        out[e.exam_key] = {"status": e.annotation_status, "problems": list(e.problems),
                           **completeness_of(e.items, {str(k): v for k, v in labels.items()})}
    return out


def build_exam_tasktype(ctx: Context, mode: str, cutoff: dt.date, cutoff_source: str,
                        history_policy: str = "all_prior") -> BuildResult:
    groups = ctx.fcfg.task_type_groups
    rows, excluded, _, _ = _unit_rows(ctx, mode, "task_type_group", list(groups),
                                      lambda e: task_group_labels(e, groups, mode), cutoff, cutoff_source,
                                      history_policy, {}, with_curriculum=False)
    _require_rows(rows, mode, excluded)
    df = _finish("exam_tasktype", rows, ctx.fcfg, [])
    df = df.drop(columns=["hist_vehicle_rate", "vehicle_present"])  # vehicles are topic-only
    return BuildResult(_dataset_id(ctx, mode, "exam_tasktype", history_policy),
                       df, feature_groups(df, ctx.fcfg), ["target_present", "target_point_share"],
                       {"mode": mode, "history_policy": history_policy, "cutoff": cutoff.isoformat(),
                        "cutoff_source": cutoff_source, "unit_kind": "task_type_group", "with_curriculum": False,
                        "feature_config_sha256": ctx.fcfg.sha256, **_source_params(ctx)},
                       excluded)


class DatasetRejected(RuntimeError):
    pass


def _require_rows(rows: list[dict], mode: str, excluded: list[dict[str, str]]) -> None:
    if mode == "validated" and not any(r["row_role"] == "history" for r in rows):
        raise DatasetRejected(f"validated mode: no exam has a complete human-verified annotation; "
                              f"rejected {len(excluded)} exams: {[x['exam_key'] for x in excluded]}")


# --------------------------------------------------------------------------- folds
def folds(ctx: Context, mode: str) -> dict[str, Any]:
    exams = sorted((e for e in ctx.exams if e.usable(mode)), key=lambda e: e.exam_date)
    out: dict[str, list[dict[str, Any]]] = {"rolling_origin": [], "semester_grouped": [], "main_only": [],
                                            "midterm_only": []}
    for i, e in enumerate(exams):
        prior = exams[:i]
        if prior:
            out["rolling_origin"].append({"test": e.exam_key, "cutoff": e.exam_date.isoformat(),
                                          "train": [p.exam_key for p in prior], "history_policy": "all_prior"})
        sem_prior = [p for p in prior if semester_start(p.semester) < semester_start(e.semester)]
        if sem_prior:
            out["semester_grouped"].append({"test": e.exam_key, "cutoff": e.exam_date.isoformat(),
                                            "train": [p.exam_key for p in sem_prior],
                                            "history_policy": "prior_semesters"})
        main_prior = [p for p in prior if p.attempt != "resit"]
        if e.attempt != "resit" and main_prior:
            out["main_only"].append({"test": e.exam_key, "cutoff": e.exam_date.isoformat(),
                                     "train": [p.exam_key for p in main_prior], "history_policy": "all_prior",
                                     "unknown_attempt_kept": [p.exam_key for p in main_prior + [e]
                                                              if p.attempt == "unknown"]})
    out["midterm_only"] = [dict(f, note="all rows are midterms; finals are excluded from rows and history")
                           for f in out["rolling_origin"]]
    semesters = sorted({e.semester for e in exams}, key=semester_start)
    return {"folds": out, "effective_observations": {
        "n_labelled_exams": len(exams), "n_semesters": len(semesters), "semesters": semesters,
        "same_semester_pairs": [[a.exam_key, b.exam_key] for i, a in enumerate(exams) for b in exams[i + 1:]
                                if a.semester == b.semester],
        "n_test_folds_rolling_origin": len(out["rolling_origin"]),
        "n_test_folds_semester_grouped": len(out["semester_grouped"]),
        "note": "rows per exam are not independent (shares sum to 1; topics co-occur); the effective number "
                "of independent observations is at most the number of exams, and closer to the number of "
                "semesters because main and resit of one semester are dependent"}}


# --------------------------------------------------------------------------- quality
def quality_report(res: BuildResult) -> dict[str, Any]:
    df = res.rows
    hist = df[df.row_role == "history"]
    labelled = hist[hist.target_present.notna()]
    feats = [c for cols in (res.feature_columns["historical"], res.feature_columns["context"],
                            res.feature_columns["curriculum"]) for c in cols]
    per = {}
    for c in feats:
        s = labelled[c]
        nonnull = int(s.notna().sum())
        nunique = int(s.nunique(dropna=True))
        reasons = []
        if c.startswith("cur_"):
            reasons.append("curriculum feature exists only for the target row (no historical coverage)")
        if nunique <= 1:
            reasons.append("constant on labelled rows")
        if nonnull < 5:
            reasons.append(f"only {nonnull} non-missing labelled rows")
        per[c] = {"missing_frac_labelled": round(1 - nonnull / len(s), 4) if len(s) else None,
                  "n_unique": nunique, "constant": nunique <= 1, "group":
                  "core" if c in res.feature_columns["core"] else "experimental",
                  "usable_for_supervised_learning": not reasons, "reasons": reasons}
    num = labelled[[c for c in feats if per[c]["n_unique"] > 1]].astype(float)
    corr = num.corr(min_periods=5)
    high = sorted({tuple(sorted((a, b))) + (round(float(corr.loc[a, b]), 4),)
                   for a in corr.columns for b in corr.columns
                   if a != b and pd.notna(corr.loc[a, b]) and abs(corr.loc[a, b]) > 0.95})
    tgt = df[df.row_role == "target"]
    return {
        "n_rows": len(df), "n_history_rows": len(hist), "n_labelled_rows": len(labelled),
        "n_target_rows": len(tgt), "n_exams_labelled": int(labelled.exam_id.nunique()),
        "cold_start_rows": int((hist["hist_n_prev"] == 0).sum()),
        "missing_targets_history": int(hist.target_present.isna().sum()),
        "target_positive_rate_by_unit": {u: round(float(g.target_present.mean()), 4)
                                         for u, g in labelled.groupby("unit_id")},
        "features": per,
        "highly_correlated_pairs": [{"a": a, "b": b, "r": r} for a, b, r in high],
        "insufficient_observations": "with <= 6 labelled exams, every statistic is unstable; "
                                     "point-share std needs >= 2 prior exams and is missing before",
    }


# --------------------------------------------------------------------------- leakage checks
def _row_features(df: pd.DataFrame, exam_id: str, cols: list[str]) -> pd.DataFrame:
    return df[df.exam_id == exam_id].set_index("unit_id")[cols].sort_index()


def _equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and bool(((a == b) | (a.isna() & b.isna())).all().all())


def _perturb(e: Exam, taxonomy: Taxonomy) -> Exam:
    """Replace every label of an exam (synthetic test perturbation, never persisted)."""
    alt = "LA.VEC" if "LA.VEC" in taxonomy.topics else next(iter(taxonomy.topics))
    items = tuple(dataclasses.replace(i, topics={alt: 1.0}, vehicles=(), types=("PROOF",)) for i in e.items)
    return dataclasses.replace(e, items=items)


def leakage_checks(ctx: Context, res: BuildResult, builder) -> list[dict[str, Any]]:
    """builder(ctx) -> BuildResult with the same parameters (curriculum disabled for speed)."""
    df = res.rows
    hist_cols = res.feature_columns["historical"] + res.feature_columns["context"]
    checks = []
    hist_exams = [e for e in ctx.exams if e.exam_key in set(df[df.row_role == "history"].exam_id)]
    trunc_bad, pert_bad = [], []
    for e in hist_exams:
        truncated = builder(ctx.with_exams([x for x in ctx.exams if x.exam_date <= e.exam_date])).rows
        if not _equal(_row_features(df, e.exam_key, hist_cols), _row_features(truncated, e.exam_key, hist_cols)):
            trunc_bad.append(e.exam_key)
        perturbed = [(_perturb(x, ctx.taxonomy) if x.exam_date >= e.exam_date else x) for x in ctx.exams]
        p = builder(ctx.with_exams(perturbed)).rows
        if not _equal(_row_features(df, e.exam_key, hist_cols), _row_features(p, e.exam_key, hist_cols)):
            pert_bad.append(e.exam_key)
    checks.append({"check": "future_exams_removed_features_identical", "status": "pass" if not trunc_bad else "fail",
                   "detail": trunc_bad or f"{len(hist_exams)} exams checked"})
    checks.append({"check": "own_and_future_labels_perturbed_features_identical",
                   "status": "pass" if not pert_bad else "fail", "detail": pert_bad or f"{len(hist_exams)} exams"})
    cur_cols = [c for c in res.feature_columns["curriculum"] if c != "cur_available"]
    leaked = df[(df.row_role == "history") & df[cur_cols].notna().any(axis=1)]
    checks.append({"check": "curriculum_never_on_historical_rows", "status": "pass" if leaked.empty else "fail",
                   "detail": sorted(set(leaked.exam_id)) or "all historical curriculum features missing"})
    dates = {e.exam_key: e.exam_date for e in ctx.exams}
    bad = [(r.exam_id, k) for r in df.itertuples() for k in filter(None, r.source_exam_keys.split(";"))
           if dates[k] >= dt.date.fromisoformat(r.prediction_cutoff)]
    checks.append({"check": "source_exams_before_cutoff", "status": "pass" if not bad else "fail",
                   "detail": bad[:10] or "all provenance exams strictly before row cutoff"})
    tgt = df[df.row_role == "target"]
    checks.append({"check": "target_row_unlabelled",
                   "status": "pass" if tgt[res.target_columns].isna().all().all() else "fail", "detail": len(tgt)})
    excl = res.artifacts.get("curriculum_excluded_sources", [])
    checks.append({"check": "curriculum_sources_after_cutoff_excluded", "status": "info",
                   "detail": f"{sum('available' in x['reason'] for x in excl)} sources excluded by availability"})
    checks.append({"check": "taxonomy_informed_by_all_exams", "status": "warning",
                   "detail": "taxonomy v1 was designed after seeing all historical exams; backtests are "
                             "therefore retrospective/optimistic"})
    if ctx.annotation_source == "engine":
        from exampredict.annotation_sources import EVAL_POOL_POLICIES

        pool = ctx.engine_run["pool_policy"]
        checks.append({"check": "engine_reference_pool_chronological",
                       "status": "pass" if pool in EVAL_POOL_POLICIES else "fail",
                       "detail": f"pool policy {pool!r}: " + ("each exam is labelled only from earlier exams' "
                                                              "curated labels (or rules only)"
                                                              if pool in EVAL_POOL_POLICIES else
                                                              "similarity neighbours include LATER exams")})
        checks.append({"check": "engine_rules_hindsight", "status": "warning",
                       "detail": "engine rules were written while looking at the whole historical corpus; "
                                 "engine-label backtests are retrospective (annotation hindsight remains)"})
    return checks


# --------------------------------------------------------------------------- snapshots
def _canonical_csv(df: pd.DataFrame) -> bytes:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(FLOAT_DIGITS)
    return out.to_csv(index=False, lineterminator="\n", float_format=f"%.{FLOAT_DIGITS}g").encode("utf-8")


def content_hash(res: BuildResult) -> str:
    h = hashlib.sha256(_canonical_csv(res.rows))
    h.update(json.dumps(res.params, sort_keys=True).encode())
    return h.hexdigest()


def git_state() -> dict[str, Any]:
    import subprocess

    root = CONFIG_DIR.parent

    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _source_label(ctx: Context, mode: str) -> str:
    from exampredict.annotation_sources import SOURCE_LABEL

    return SOURCE_LABEL["verified" if mode == "validated" and ctx.annotation_source != "engine"
                        else ctx.annotation_source]


def metadata(ctx: Context, res: BuildResult, checks: list[dict], quality: dict, folds_: dict,
             created_at: dt.datetime) -> dict[str, Any]:
    mode = res.params["mode"]
    used = [e for e in ctx.exams if e.usable(mode)]
    statuses = {e.annotation_status for e in used}
    tax_path = CONFIG_DIR / "taxonomy" / f"{ctx.taxonomy.taxonomy_id}_v{ctx.taxonomy.version}.yaml"
    doc_keys = sorted({e.doc_key for e in ctx.exams} | set(ctx.target["current_material"]["exercise_documents"])
                      | {ctx.target["current_material"]["slides_document"],
                         ctx.target["current_material"]["script_document"]})
    return {
        "dataset_id": res.dataset_id, "mode": mode, "provisional": mode == "exploratory",
        "created_at": created_at.isoformat(), "target_id": ctx.target["target_id"], **res.params,
        "n_rows": len(res.rows), "n_features": sum(len(v) for k, v in res.feature_columns.items()
                                                    if k in ("historical", "context", "curriculum")),
        "feature_columns": res.feature_columns, "target_columns": res.target_columns,
        "feature_schema_version": ctx.fcfg.schema_version, "feature_config_version": ctx.fcfg.version,
        "feature_config_sha256": ctx.fcfg.sha256,
        "taxonomy_version": f"{ctx.taxonomy.taxonomy_id}@{ctx.taxonomy.version}",
        "taxonomy_sha256": hashlib.sha256(tax_path.read_bytes()).hexdigest(),
        "taxonomy_informed_by_all_exams": True,
        "verification_status": ("verified" if statuses == {"verified"} else
                                "auto_classified" if statuses <= {"engine"} else
                                "proposed" if statuses <= {"proposed"} else "mixed"),
        "annotations": {e.exam_key: {"sha256": e.annotation_sha256, "status": e.annotation_status,
                                     "usable": e.usable(mode)} for e in ctx.exams},
        "annotation_source_label": _source_label(ctx, mode),
        "engine_run_record": ({k: ctx.engine_run[k] for k in ("run_id", "pool_policy", "rules", "rules_sha256",
                                                              "conventions", "conventions_sha256",
                                                              "segments_sha256", "reference_annotations")}
                              if ctx.engine_run else None),
        "target_config_sha256": ctx.target_sha256,
        "excluded_exams": res.excluded_exams,
        "segments_sha256": ctx.segments_sha256, "source_snapshot_id": source_snapshot_id(ctx),
        "source_documents": {k: ctx.doc(k)["sha256"] for k in doc_keys},
        "code": git_state(), "leakage_checks": checks, "folds": folds_["effective_observations"],
        "quality_summary": {k: quality[k] for k in ("n_rows", "n_labelled_rows", "n_exams_labelled",
                                                    "cold_start_rows", "missing_targets_history")},
        "content_sha256": content_hash(res),
    }


def write_snapshot(ctx: Context, res: BuildResult, checks: list[dict], created_at: dt.datetime | None = None
                   ) -> tuple[Path, dict[str, Any], bool]:
    """Write rows + metadata; never overwrite. Returns (dir, metadata, created_new)."""
    created_at = created_at or dt.datetime.now(dt.timezone.utc)
    quality = quality_report(res)
    fl = folds(ctx, res.params["mode"])
    meta = metadata(ctx, res, checks, quality, fl, created_at)
    base = ctx.settings.data_dir / "datasets" / res.dataset_id
    for existing in sorted(base.glob("*/metadata.json")) if base.exists() else []:
        old = json.loads(existing.read_text(encoding="utf-8"))
        if old.get("content_sha256") == meta["content_sha256"]:
            return existing.parent, old, False
    version = f"{created_at:%Y%m%dT%H%M%SZ}-{meta['content_sha256'][:8]}"
    meta["version"] = version
    out = base / version
    out.mkdir(parents=True, exist_ok=False)
    (out / "rows.csv").write_bytes(_canonical_csv(res.rows))
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "quality.json").write_text(json.dumps(quality, indent=1, default=str), encoding="utf-8")
    (out / "folds.json").write_text(json.dumps(fl, indent=1), encoding="utf-8")
    for name, obj in res.artifacts.items():
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    return out, meta, True


def list_snapshots(settings: Settings, dataset_id: str | None = None) -> list[dict[str, Any]]:
    root = settings.data_dir / "datasets"
    pattern = f"{dataset_id}/*/metadata.json" if dataset_id else "*/*/metadata.json"
    return [json.loads(p.read_text(encoding="utf-8")) | {"path": str(p.parent)}
            for p in sorted(root.glob(pattern))] if root.exists() else []
