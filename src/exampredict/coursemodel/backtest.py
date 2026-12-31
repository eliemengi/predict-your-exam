"""Chronological backtest of a course (``config/evaluation/course_backtest_v*.yaml``).

Training papers are strictly earlier than the held-out paper. The development folds choose the production method, the
latest paper is only reported, and the older era is a second check. Everything rests on proposed labels: PROVISIONAL."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import yaml

from exampredict.baselines.table import LabelTable
from exampredict.config import CONFIG_DIR, PROJECT_ROOT
from exampredict.coursemodel import analyses as A
from exampredict.coursemodel import corpus as C
from exampredict.coursemodel.models import Filtered, LagKernel, ReuseSource, TeachingOnly, WithOther
from exampredict.evaluation.framework import FoldResult, evaluate, leakage_checks
from exampredict.finalexam import evidence as E
from exampredict.finalexam.backtest import METRICS, _mean, add_log_loss
from exampredict.finalexam.models import Pooled, build_predictors
from exampredict.ml.features import hist_params

PROTOCOLS = {v: CONFIG_DIR / "evaluation" / f"course_backtest_v{v}.yaml" for v in (1, 2, 3)}
DEFAULT_PROTOCOL = 2                             # a course may name another version in ``modelling.yaml``


class BacktestError(RuntimeError):
    pass


def load_protocol(version: int = DEFAULT_PROTOCOL) -> tuple[dict[str, Any], str]:
    if version not in PROTOCOLS:
        raise BacktestError(f"unknown protocol version {version}; known: {sorted(PROTOCOLS)}")
    blob = PROTOCOLS[version].read_bytes().replace(b"\r\n", b"\n")
    return yaml.safe_load(blob.decode("utf-8")), hashlib.sha256(blob).hexdigest()


def settings(store: Path) -> dict[str, Any]:
    """Private modelling settings of a course (``modelling.yaml``, optional): ``protocol`` and ``planning_shares``."""
    p = store / "modelling.yaml"
    s = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.is_file() else {}
    if bad := sorted(set(s) - {"protocol", "planning_shares"}):
        raise BacktestError(f"modelling.yaml: unknown settings {bad}")
    return s


def protocol_of(store: Path) -> int:
    """Protocol version of a course: the entry of its ``modelling.yaml`` or the default."""
    v = settings(store).get("protocol", DEFAULT_PROTOCOL)
    if v not in PROTOCOLS:
        raise BacktestError(f"unknown protocol version {v!r}; known: {sorted(PROTOCOLS)}")
    return int(v)


def folds(c: C.Corpus, proto: dict[str, Any]) -> tuple[list[str], str]:
    cur = [k for k in c.order if c.era_of[k] == c.current_era]
    if len(cur) < int(proto["min_current"]) + 2:
        raise BacktestError(f"only {len(cur)} papers in the current era; a backtest is not possible")
    return cur[int(proto["min_current"]):-1], cur[-1]


def _yaml(rel: str) -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / rel).read_text(encoding="utf-8"))


def predictors(proto: dict[str, Any], era_of: dict[str, str], current: str, c: C.Corpus | None, kind: str = "unit",
               one_era: bool = False) -> list[Any]:
    """All methods of the protocol. ``one_era``: only those that can be tested inside a single era. Teaching evidence is
    labelled with units, so its methods exist for the unit table only."""
    cfg = proto["candidates"]
    pools = ["all"] if one_era else proto["pools"]
    out = build_predictors(_yaml(proto["baselines"]), _yaml(proto["ml"]), hist_params(), era_of, [current], pools,
                           proto["era_prior"])
    extra: list[Any] = [LagKernel(proto["lag_kernel"])]
    if c is not None and proto.get("reuse_source"):
        extra.append(ReuseSource(proto["reuse_source"], c.repeated_pairs(), c.task_points(kind)))
    if one_era:
        return [p for p in out if not p.id.startswith("E-prior")] + E.build(cfg, era_of, [current], [], True) + \
            [Pooled(x, "all", era_of, (current,)) for x in extra]
    out += [p for p in E.build(cfg, era_of, [current], [], False) if p.id != "E-exercise"]
    out += [Pooled(extra[0], p, era_of, (current,)) for p in pools] + [Pooled(x, "all", era_of, (current,)) for x in extra[1:]]
    if c is not None and kind == "unit":
        for src, name in (("exercises", "E-exercise"), ("script", "E-script")):
            if tasks := c.teaching(src):
                out.append(E.ExerciseBlend(name, era_of, (current,), cfg["exercise"], tasks=tasks))
    return out


def select(rule: dict[str, Any], metric: str, dev: list[FoldResult], old: list[FoldResult]) -> dict[str, Any]:
    """The declared rule. The temporal test paper is not an argument, so it cannot influence the choice."""
    per = {(r.predictor_id, r.test_key): r.metrics[metric] for r in dev if not math.isnan(r.metrics[metric])}
    means, prev, default = _mean(dev, metric), _mean(old, metric), rule["default"]
    keys = sorted({r.test_key for r in dev})
    ref = prev[f"{default.split('@')[0]}@all"]
    rows = []
    for pid, mean in means.items():
        if pid == default:
            continue
        base = pid.split("@")[0]
        cv = prev.get(f"{base}@all", prev.get(base))
        wins = sum(per[(pid, f)] < per[(default, f)] - 1e-12 for f in keys)
        need = rule["min_win_share"] if cv is not None else rule["min_win_share_untested"]
        ok = wins >= need * len(keys) and (cv is None or cv <= ref + 1e-12)
        rows.append({"method": pid, "mean": round(mean, 4), "wins": wins, "folds": len(keys),
                     "older_era": round(cv, 4) if cv is not None else None,
                     "eligible": bool(mean <= means[default] - float(rule["margin"]) and ok)})
    rows.sort(key=lambda r: (r["mean"], r["method"]))
    return {"metric": metric, "default": default, "default_mean": round(means[default], 4), "older_era_default": round(ref, 4),
            "chosen": next((r["method"] for r in rows if r["eligible"]), default), "candidates": rows}


def evaluate_table(table: LabelTable, c: C.Corpus, proto: dict[str, Any], kind: str) -> tuple[dict[str, Any], list[FoldResult]]:
    era_of, cur, k = c.era_of, c.current_era, proto["k_values"]
    dev_keys, test_key = folds(c, proto)
    preds = predictors(proto, era_of, cur, c, kind)
    res = [r for r in evaluate(preds, table, ["rolling_origin"], k) if r.test_key in {*dev_keys, test_key}]
    dev, test = [r for r in res if r.test_key in dev_keys], [r for r in res if r.test_key == test_key]
    otab = LabelTable(kind, table.units, [e for e in table.exams if era_of[e.exam_key] != cur])
    opreds = predictors(proto, era_of, next(era_of[e.exam_key] for e in otab.exams), c, kind, one_era=True)
    old = evaluate(opreds, otab, ["rolling_origin"], k, min_train=int(proto["legacy_check"]["min_train"]))
    add_log_loss([*res, *old], float(proto["log_loss_clip"]))
    dates = {e.exam_key: e.exam_date for e in table.exams}
    late = [(r.predictor_id, r.test_key) for r in [*res, *old] if any(dates[t] >= r.cutoff for t in r.train_keys)]
    checks = [{"check": "training_papers_strictly_before_cutoff", "status": "fail" if late else "pass",
               "detail": late[:5] or f"{len(res) + len(old)} fold results"}]
    small = LabelTable(kind, table.units, otab.exams[-3:] + [e for e in table.exams if era_of[e.exam_key] == cur][-6:])
    checks += [x for x in leakage_checks(preds, small, [], k) if x["check"] == "held_out_and_future_labels_do_not_change_predictions"]
    metrics = (*METRICS, "log_loss")

    def table_of(rs: list[FoldResult]) -> dict[str, dict[str, float]]:
        ms = {m: _mean(rs, m) for m in metrics}
        return {pid: {m: round(ms[m][pid], 4) for m in metrics if pid in ms[m]} for pid in sorted({r.predictor_id for r in rs})}

    fitted: dict[str, dict[str, int]] = {}
    for r in dev:
        if r.fit is not None:
            f = fitted.setdefault(r.predictor_id, {})
            f[r.fit["status"]] = f.get(r.fit["status"], 0) + 1
    m = proto["primary_metric"]
    return {"labels": len(table.units), "method_kinds": {p.id: p.method_kind for p in [*preds, *opreds]},
            "n_folds": {"development": len(dev_keys), "temporal_test": 1, "older_era": len({r.test_key for r in old})},
            "development": table_of(dev), "temporal_test": table_of(test), "older_era": table_of(old),
            "selection": select(proto["selection"], m["share"], dev, old),
            "occurrence_selection": select(proto["occurrence_selection"], m["occurrence"], dev, old),
            "models_fitted": fitted, "leakage_checks": checks}, dev


# --------------------------------------------------------------------------- ablations
def _paired(a: dict[str, float], b: dict[str, float], cfg: dict[str, Any]) -> dict[str, Any]:
    """Change of the error when the evidence is used (negative = the evidence helps)."""
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    rnd = random.Random(int(cfg["seed"]))
    boot = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(int(cfg["resamples"])))
    return {"folds": len(d), "with": round(sum(a[k] for k in keys) / len(d), 4), "without": round(sum(b[k] for k in keys) / len(d), 4),
            "change": round(sum(d) / len(d), 4), "helps_in_folds": sum(x < -1e-12 for x in d),
            "interval95": [round(boot[int(0.025 * len(boot))], 4), round(boot[int(0.975 * len(boot))], 4)]}


def ablations(c: C.Corpus, table: LabelTable, proto: dict[str, Any], dev: list[FoldResult]) -> dict[str, Any]:
    dev_keys, _ = folds(c, proto)
    base = {p.id: p for p in predictors(proto, c.era_of, c.current_era, c)}
    novel = {e.exam_key: e for e in C.label_table(c, "unit", novel_only=True).exams}
    sure = {k for k, p in c.papers.items() if p["former_exam"] in ("documented", "claimed_by_archive")}
    mean = base["B5-mean@all"]
    extra: list[Any] = [Filtered(mean, "novel_tasks", lambda e: novel.get(e.exam_key)),
                        Filtered(mean, "former_exams", lambda e: e if e.exam_key in sure else None)]
    ex, script = c.teaching("exercises"), c.teaching("script")
    extra += [TeachingOnly(f"T-{n}", t) for n, t in (("exercises", ex), ("script", script)) if t]
    other = c.other_lecturer() if proto.get("other_lecturer") else []
    if other:
        extra.append(WithOther(other, float(proto["other_lecturer"]["weight"])))
    rs = [r for r in evaluate(extra, table, ["rolling_origin"], proto["k_values"]) if r.test_key in dev_keys]
    per: dict[str, dict[str, float]] = {}
    for r in [*dev, *rs]:
        per.setdefault(r.predictor_id, {})[r.test_key] = r.metrics["share_tvd"]

    def usable(tasks: list[Any]) -> set[str]:                  # the material must have existed before the paper
        return {k for k in dev_keys if any(t.dated < c.date(k) for t in tasks)}

    def cmp(a: str, b: str, keys: set[str] | None = None) -> dict[str, Any]:
        if a not in per or b not in per or keys is not None and not keys:
            return {"status": "not_testable", "reason": "no such evidence dated before a development paper"}
        f = [{k: v for k, v in per[x].items() if keys is None or k in keys} for x in (a, b)]
        return {"compared": [a, b], **_paired(f[0], f[1], proto["ablation_bootstrap"])}

    unresolved = {k for k in dev_keys if any(c.papers[t]["former_exam"] == "unresolved" for t in c.order[:c.order.index(k)])}
    kinds = {p["kind"] for p in c.papers.values()}
    out = {
        "metric": "share_tvd", "note": "retrospective description on the development folds; no significance test",
        "past_papers_vs_uniform": cmp("B5-mean@all", "B0@all"),
        "older_era": cmp("B5-mean@all", "B5-mean@current"),
        "recency_weighting": cmp("B5-rw@all", "B5-mean@all"),
        "recency_weighting_current_era": cmp("B5-rw@current", "B5-mean@current"),
        "cyclic_reuse": cmp("R-lag@all", "B5-mean@all"),
        "sources_of_repeated_tasks": cmp("R-source@all", "B5-mean@all"),
        "repeated_tasks_in_training": cmp("B5-mean@all", "novel_tasks"),
        "exercises_added": cmp("E-exercise", "B5-mean@current", usable(ex)),
        "exercises_alone_vs_past_papers": cmp("T-exercises", "B5-mean@all", usable(ex)),
        "script_added": cmp("E-script", "B5-mean@current", usable(script)),
        "script_alone_vs_past_papers": cmp("T-script", "B5-mean@all", usable(script)),
        "papers_of_unresolved_provenance": cmp("B5-mean@all", "former_exams", unresolved),
        "official_practice_papers": {"status": "not_separable" if len(kinds) == 1 else "separable",
                                     "reason": f"kinds of papers in the corpus: {sorted(kinds)}"},
        "lecture_notes": {"status": "not_testable", "reason": "notes exist for the present semester only; assigning them to "
                                                              "earlier papers would leak future curriculum information"}}
    if "other_lecturer" in proto:
        out["other_lecturer"] = cmp("other_lecturer", "B5-mean@all") if other else \
            {"status": "not_testable", "reason": "the corpus holds no papers of another lecturer"}
    return out


# --------------------------------------------------------------------------- run
def compute(c: C.Corpus, proto: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"tables": {}}
    for kind in proto["label_kinds"]:
        table = C.label_table(c, kind)
        res, dev = evaluate_table(table, c, proto, kind)
        out["tables"][kind] = res
        if kind == "unit":
            out["ablations"] = ablations(c, table, proto, dev)
    dev_keys, test = folds(c, proto)
    out["analyses"] = {"structure": A.structure(c, dev_keys), "dependencies": A.dependencies(c, [*dev_keys, test]),
                       "reuse": A.reuse(c), "calibration": A.calibration(dev, out["tables"][proto["label_kinds"][-1]]["occurrence_selection"]["chosen"]),
                       "limits": A.limits(c)}
    return out


def run(store: Path, version: int | None = None) -> tuple[dict[str, Any], Path]:
    proto, psha = load_protocol(version or protocol_of(store))
    c = C.load(store)
    body = {"kind": "course_backtest", "status": "PROVISIONAL (unverified AI-assisted labels)",
            "protocol": {"id": proto["protocol_id"], "version": proto["version"], "sha256": psha},
            "corpus": C.summary(c), **compute(c, proto)}
    rid = "cbt-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    path = store / "backtests" / rid / "result.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_id": rid, **body}, indent=1, ensure_ascii=False))
    return {"run_id": rid, **body}, path


def latest_run(store: Path) -> dict[str, Any]:
    """The run that belongs to the present corpus and protocol."""
    _, psha = load_protocol(protocol_of(store))
    cid = C.load(store).corpus_id
    for p in sorted((store / "backtests").glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if (r["protocol"]["sha256"], r["corpus"]["corpus_id"]) == (psha, cid):
            return r
    raise BacktestError("no backtest for the present corpus and protocol; run the evaluation first")


__all__ = ["BacktestError", "compute", "folds", "latest_run", "load_protocol", "predictors", "protocol_of", "run", "select", "settings"]
