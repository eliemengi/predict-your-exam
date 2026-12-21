"""Evaluation runs: select a snapshot, evaluate all baselines, persist (append-only), report.

Run directory: experiments/runs/<run_id>/ (git-ignored) with run.json, fold_results.csv,
predictions.csv, summary.csv, paired.csv, checks.json, report.md. Identical results (same result
hash) are never written twice. Only historical (held-out) exams are predicted — never the target.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from exampredict.baselines.models import registry
from exampredict.baselines.table import LabelTable, from_rows
from exampredict.config import CONFIG_DIR, PROJECT_ROOT, Settings
from exampredict.evaluation.framework import (FoldResult, evaluate, leakage_checks, paired_comparison, sensitivity,
                                              summarize)
from exampredict.features.dataset import git_state, list_snapshots
from exampredict.features.run import read_rows

DEFAULT_CONFIG = CONFIG_DIR / "baselines" / "baselines_v1.yaml"
RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
REPORT_METRICS = ["precision@3", "recall@3", "coverage@3", "precision@R", "average_precision", "ndcg_share",
                  "brier", "share_mae", "share_tvd"]
LOWER_IS_BETTER = {"brier", "share_mae", "share_rmse", "share_tvd"}


class EvaluationRejected(RuntimeError):
    pass


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def select_snapshot(settings: Settings, mode: str, unit_kind: str = "topic", dataset_id: str | None = None,
                    version: str | None = None) -> dict[str, Any]:
    base = {"topic": "exam_topic", "task_type_group": "exam_tasktype"}[unit_kind]
    dataset_id = dataset_id or f"{mode}_{base}"
    snaps = [s for s in list_snapshots(settings, dataset_id) if not version or s["version"] == version]
    if mode == "validated":
        snaps = [s for s in snaps if s["mode"] == "validated" and s["verification_status"] == "verified"]
        if not snaps:
            raise EvaluationRejected("validated evaluation needs a validated dataset snapshot built from completely "
                                     "human-verified annotations; none exists (run `exampredict features build`)")
    if not snaps:
        raise FileNotFoundError(f"no snapshot {dataset_id} {version or ''}; run `exampredict features explore`")
    meta = max(snaps, key=lambda s: s["created_at"])
    if meta["mode"] != mode:
        raise EvaluationRejected(f"snapshot mode {meta['mode']} does not match requested mode {mode}")
    return meta


def require_intact(meta: dict[str, Any]) -> dict[str, Any]:
    """Refuse a snapshot whose stored content no longer matches its content hash (or a validated
    snapshot that contains unverified rows). Returns ``meta`` unchanged."""
    from exampredict.features.run import snapshot_integrity

    problems = snapshot_integrity(meta)
    if problems:
        raise EvaluationRejected(f"snapshot {meta['dataset_id']}@{meta['version']} failed the integrity check: "
                                 + "; ".join(problems))
    return meta


def _canonical(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n", float_format="%.10g").encode("utf-8")


def _results_frames(results: list[FoldResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds, preds = [], []
    for r in results:
        folds.append({"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key,
                      "test_semester": r.test_semester, "cutoff": r.cutoff.isoformat(), "n_train": len(r.train_keys),
                      "train_exams": ";".join(r.train_keys), **r.metrics})
        for u, p in r.predictions.items():
            preds.append({"predictor": r.predictor_id, "scheme": r.scheme, "test_exam": r.test_key, "unit": u,
                          "p": p["p"], "share": p["share"], "score": p["score"], "actual_present": p["y"],
                          "actual_share": p["s"], "details": json.dumps(p["details"], sort_keys=True, default=str)})
    return pd.DataFrame(folds), pd.DataFrame(preds)


def compute(settings: Settings, meta: dict[str, Any], cfg: dict[str, Any], with_sensitivity: bool = True
            ) -> dict[str, Any]:
    rows = read_rows(meta)
    table: LabelTable = from_rows(rows, meta)
    reg = registry(cfg["defaults"])
    predictors = list(reg.values())
    ev = cfg["evaluation"]
    k = list(ev["k_values"])
    results = evaluate(predictors, table, ev["schemes"], k, ev["min_train"])
    sens = sensitivity(predictors, table, cfg["sensitivity"], k, ev["min_train"]) if with_sensitivity else []
    checks = leakage_checks(predictors, table, results, k, rows)
    folds_df, preds_df = _results_frames(results + sens)
    params = {"config": cfg, "baselines": {p.id: p.describe() for p in predictors},
              "snapshot": {"dataset_id": meta["dataset_id"], "version": meta["version"],
                           "content_sha256": meta["content_sha256"]}}
    h = hashlib.sha256(_canonical(folds_df))
    h.update(_canonical(preds_df))
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    constant = {u: v for u in table.units
                if len(v := {e.present[u] for e in table.exams if not math.isnan(e.present[u])}) == 1}
    return {"table": table, "results": results, "sensitivity": sens, "checks": checks, "folds_df": folds_df,
            "preds_df": preds_df, "summary": summarize(results + sens), "params": params,
            "result_sha256": h.hexdigest(), "predictors": predictors,
            "constant_units": {u: next(iter(v)) for u, v in constant.items()}}


def run(settings: Settings, mode: str, unit_kind: str = "topic", dataset_id: str | None = None,
        version: str | None = None, register_db: bool = True, with_sensitivity: bool = True,
        config_path: Path | None = None, runs_dir: Path | None = None) -> dict[str, Any]:
    meta = require_intact(select_snapshot(settings, mode, unit_kind, dataset_id, version))
    cfg = load_config(config_path)
    c = compute(settings, meta, cfg, with_sensitivity)
    runs_dir = runs_dir or RUNS_DIR
    for existing in sorted(runs_dir.glob("*/run.json")) if runs_dir.exists() else []:
        old = json.loads(existing.read_text(encoding="utf-8"))
        if old.get("result_sha256") == c["result_sha256"]:
            return old | {"path": str(existing.parent), "created": False}
    now = dt.datetime.now(dt.timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{c['result_sha256'][:8]}"
    out = runs_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    paired = pd.concat([paired_comparison(c["results"], cfg["evaluation"]["reference_baseline"], m,
                                          m not in LOWER_IS_BETTER) for m in ("brier", "ndcg_share", "coverage@3",
                                                                              "precision@R")]
                       + [paired_comparison(c["results"], "B5-mean", "share_tvd", False)], ignore_index=True)
    info = {
        "run_id": run_id, "created_at": now.isoformat(), "mode": mode,
        "status": "provisional" if mode == "exploratory" else "validated",
        "unit_kind": unit_kind, "label": "B7 (task-type groups)" if unit_kind == "task_type_group" else "B0-B6",
        "snapshot": {k: meta[k] for k in ("dataset_id", "version", "content_sha256", "verification_status",
                                          "taxonomy_version", "source_snapshot_id", "cutoff")},
        "code": git_state(), "result_sha256": c["result_sha256"], "params": c["params"],
        "n_folds": {s: int(c["folds_df"].query("scheme == @s").test_exam.nunique())
                    for s in c["folds_df"].scheme.unique()},
        "checks": c["checks"], "constant_units": c["constant_units"], "kind": "baselines",
        "with_sensitivity": with_sensitivity,
        "exams": [e.exam_key for e in c["table"].exams],
    }
    (out / "fold_results.csv").write_bytes(_canonical(c["folds_df"]))
    (out / "predictions.csv").write_bytes(_canonical(c["preds_df"]))
    (out / "summary.csv").write_bytes(_canonical(c["summary"]))
    (out / "paired.csv").write_bytes(_canonical(paired))
    (out / "checks.json").write_text(json.dumps(c["checks"], indent=1, default=str), encoding="utf-8")
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(info, c, paired), encoding="utf-8")
    db = _register(info, c, meta) if register_db else None
    return info | {"path": str(out), "created": True, "db": db}


def _register(info: dict[str, Any], c: dict[str, Any], meta: dict[str, Any]) -> str:
    try:
        from sqlalchemy import select

        from exampredict.db import models as m
        from exampredict.db.session import session_scope

        with session_scope() as s:
            snap_id = s.scalar(select(m.DatasetSnapshot.id).where(
                m.DatasetSnapshot.content_sha256 == meta["content_sha256"]))
            by_pred: dict[str, list[FoldResult]] = {}
            for r in c["results"] + c["sensitivity"]:
                by_pred.setdefault(r.predictor_id, []).append(r)
            reg = {p.id: p for p in c["predictors"]}
            for pid, rs in by_pred.items():
                base = reg.get(pid.split("[")[0])
                exp = m.Experiment(
                    name=("B7/" if info["unit_kind"] == "task_type_group" else "") + pid, method=pid,
                    method_kind="baseline", params=base.params if base else {}, code_version=info["code"]["commit"],
                    dataset_snapshot_id=snap_id, run_id=info["run_id"], version=base.version if base else None,
                    mode=info["mode"], status=info["status"],
                    verification_status=meta["verification_status"], taxonomy_version=meta["taxonomy_version"],
                    annotation_version=meta["source_snapshot_id"], code_dirty=info["code"]["dirty"],
                    result_sha256=info["result_sha256"],
                    details={"variant_params": _variant_params(pid, c), "unit_kind": info["unit_kind"]})
                s.add(exp)
                s.flush()
                for r in rs:
                    s.add(m.FoldResult(experiment_id=exp.id, scheme=r.scheme, test_exam_key=r.test_key,
                                       prediction_cutoff=r.cutoff, train_exam_keys=list(r.train_keys),
                                       n_train=len(r.train_keys), metrics=_jsonable(r.metrics),
                                       predictions=_jsonable(r.predictions)))
            n = len(by_pred)
        return f"{n} experiments registered (run_id={info['run_id']})"
    except Exception as e:  # report, never fail silently
        return f"not registered: {type(e).__name__}: {e}"


def _variant_params(pid: str, c: dict[str, Any]) -> dict[str, Any]:
    return {} if "[" not in pid else {"variant": pid[pid.index("[") + 1:-1]}


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def list_runs(runs_dir: Path | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    """All runs (``kind`` = baselines | ml; Phase 4 runs carry no kind and are baseline runs)."""
    d = runs_dir or RUNS_DIR
    runs = [json.loads(p.read_text(encoding="utf-8")) | {"path": str(p.parent)}
            for p in sorted(d.glob("*/run.json"))] if d.exists() else []
    return [r for r in runs if kind is None or r.get("kind", "baselines") == kind]


def find_run(run_id: str | None = None, runs_dir: Path | None = None, kind: str | None = None) -> dict[str, Any]:
    runs = list_runs(runs_dir, kind)
    runs = [r for r in runs if not run_id or r["run_id"].startswith(run_id)]
    if not runs:
        raise FileNotFoundError(f"no {kind or 'evaluation'} run {run_id or ''}")
    return max(runs, key=lambda r: r["created_at"])


def reproduce(settings: Settings, info: dict[str, Any]) -> dict[str, Any]:
    snap = info["snapshot"]
    meta = require_intact(select_snapshot(settings, info["mode"], info["unit_kind"], snap["dataset_id"],
                                          snap["version"]))
    cfg = info["params"]["config"]
    # runs created without sensitivity have no "<scheme>|<variant>" fold groups
    with_sens = info.get("with_sensitivity", any("|" in s for s in info.get("n_folds", {})))
    c = compute(settings, meta, cfg, with_sensitivity=with_sens)
    return {"identical": c["result_sha256"] == info["result_sha256"], "stored": info["result_sha256"],
            "rebuilt": c["result_sha256"], "snapshot": f"{snap['dataset_id']}@{snap['version']}"}


def compare(info: dict[str, Any], scheme: str = "rolling_origin", metrics: list[str] | None = None) -> pd.DataFrame:
    summary = pd.read_csv(Path(info["path"]) / "summary.csv")
    s = summary[(summary.scheme == scheme) & summary.metric.isin(metrics or REPORT_METRICS)]
    return s.pivot_table(index="predictor", columns="metric", values="weighted_mean")[metrics or REPORT_METRICS]


# --------------------------------------------------------------------------- report
def _f(x: Any, d: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def render_report(info: dict[str, Any], c: dict[str, Any], paired: pd.DataFrame) -> str:
    prov = info["status"] == "provisional"
    summ = c["summary"]
    L = [f"# Baseline evaluation {info['run_id']}", ""]
    if prov:
        L += ["> **PROVISIONAL** — computed from *proposed* (not human-verified) annotations. Not evidence of "
              "predictive performance; do not use for decisions.", ""]
    L += ["> Historical, retrospective evaluation only. No prediction for the upcoming midterm is shown "
          "(anti-anchoring rule: record an expert assessment first). Taxonomy v1 was designed after seeing "
          "all historical exams, so these results are optimistic.", "",
          f"- Snapshot: `{info['snapshot']['dataset_id']}@{info['snapshot']['version']}` "
          f"(verification: {info['snapshot']['verification_status']}, taxonomy {info['snapshot']['taxonomy_version']})",
          f"- Units: {info['unit_kind']} ({info['label']}); exams: {', '.join(info['exams'])}",
          f"- Code: {str(info['code']['commit'])[:10]}{' (dirty)' if info['code']['dirty'] else ''}; "
          f"result sha256 `{info['result_sha256'][:16]}`",
          f"- Folds per scheme: {info['n_folds']}", "",
          "## Baselines", "", "| id | name | targets | probabilistic p | params |", "|---|---|---|---|---|"]
    for p in c["predictors"]:
        L.append(f"| {p.id} | {p.name} | {', '.join(p.targets)} | {'yes' if p.probabilistic else 'no'} | "
                 f"`{json.dumps(p.params)}` |")
    L += ["", "## Leakage and integrity checks", ""]
    L += [f"- **{x['status']}** {x['check']}: {x['detail']}" for x in c["checks"]]
    const = c["constant_units"]
    if const:
        L += ["", "Constant targets over all labelled exams (no information for ranking/learning): "
              + ", ".join(f"{u}={'always' if v == 1 else 'never'}" for u, v in sorted(const.items()))
              + ". Never-observed topics are not impossible; B2 assigns them 0, smoothed baselines do not."]
    for scheme in [s for s in ("rolling_origin", "semester_grouped", "main_only") if s in set(summ.scheme)]:
        L += ["", f"## Summary — {scheme}", "",
              "Semester-weighted mean (each semester weight 1; SS2025 main+resit count once) "
              "[min–max over folds], n = folds with a defined value.", "",
              "| baseline | " + " | ".join(REPORT_METRICS) + " |", "|---" * (len(REPORT_METRICS) + 1) + "|"]
        s = summ[summ.scheme == scheme].set_index(["predictor", "metric"])
        for p in [x.id for x in c["predictors"]]:
            cells = []
            for m in REPORT_METRICS:
                if (p, m) not in s.index or s.loc[(p, m), "n"] == 0:
                    cells.append("–")
                    continue
                r = s.loc[(p, m)]
                cells.append(f"{_f(r.weighted_mean)} [{_f(r['min'], 2)}–{_f(r['max'], 2)}] n={int(r.n)}")
            L.append(f"| {p} | " + " | ".join(cells) + " |")
    fd = c["folds_df"]
    ro = fd[fd.scheme == "rolling_origin"]
    L += ["", "## Per-fold results — rolling origin", "",
          "| test exam | train exams | baseline | P@3 | R@3 | cov@3 | AP | NDCG | Brier | share TVD |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ro.sort_values(["cutoff", "predictor"]).iterrows():
        L.append(f"| {r.test_exam} | {r.n_train} | {r.predictor} | {_f(r['precision@3'], 2)} | {_f(r['recall@3'], 2)} "
                 f"| {_f(r['coverage@3'], 2)} | {_f(r.average_precision, 2)} | {_f(r.ndcg_share, 2)} | "
                 f"{_f(r.brier)} | {_f(r.share_tvd)} |")
    L += ["", "## Paired per-fold comparison (descriptive; no significance claims)", "",
          "| baseline | scheme | metric | reference | wins | ties | losses |", "|---|---|---|---|---|---|---|"]
    for _, r in paired[paired.scheme == "rolling_origin"].iterrows():
        L.append(f"| {r.predictor} | {r.scheme} | {r.metric} | {r.reference} | {r.wins} | {r.ties} | {r.losses} |")
    sens = summ[summ.scheme.str.contains("|", regex=False)]
    if not sens.empty:
        L += ["", "## Sensitivity (rolling origin; pre-declared, not used for parameter choice)", "",
              "| variant | scheme | Brier | NDCG | share TVD |", "|---|---|---|---|---|"]
        piv = sens.pivot_table(index=["predictor", "scheme"], columns="metric", values="weighted_mean")
        for (pid, sch), r in piv.iterrows():
            if sch.endswith("param_grid") or pid in ("B3", "B4", "B5-mean", "B5-rw", "B1"):
                L.append(f"| {pid} | {sch.split('|', 1)[1]} | {_f(r.get('brier'))} | {_f(r.get('ndcg_share'))} | "
                         f"{_f(r.get('share_tvd'))} |")
    L += ["", "## Limitations", "",
          "- 6 labelled midterms from 5 semesters → at most 5 rolling-origin test folds; SS2025 main and resit "
          "are dependent. 13 topic rows per exam are not independent samples.",
          "- Beta-Binomial intervals assume exchangeable, independent exams; curriculum drift and examiner "
          "changes (authorship of historical midterms unknown) make them too narrow.",
          "- Parameters are fixed a priori; the sensitivity grid is descriptive and must not be used to pick "
          "the best value and then report it as unbiased.",
          "- Metrics over ≤ 5 folds have large uncertainty; differences between baselines are not tested for "
          "significance and should not be read as established."]
    return "\n".join(L) + "\n"


_HTML_STYLE = ("body{font-family:system-ui,sans-serif;max-width:1200px;margin:2em auto;padding:0 1em;color:#222}"
               "table{border-collapse:collapse;margin:1em 0;font-size:.85em}"
               "th,td{border:1px solid #ccc;padding:.25em .5em;text-align:left}th{background:#f2f2f2}"
               "blockquote{border-left:4px solid #c60;background:#fff6ee;margin:1em 0;padding:.5em 1em}"
               "code{background:#f4f4f4;padding:0 .2em}")


def _inline(text: str) -> str:
    import html
    import re

    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)


def render_html(markdown: str, title: str = "Baseline evaluation") -> str:
    """Self-contained HTML for the Markdown subset used by ``render_report`` (headings, block quotes,
    bullet lists, pipe tables, inline code/bold). All text is HTML-escaped; no external resources."""
    import html

    body: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            level = min(len(ln) - len(ln.lstrip("#")), 6)
            body.append(f"<h{level}>{_inline(ln[level:].strip())}</h{level}>")
        elif ln.startswith(">"):
            body.append(f"<blockquote>{_inline(ln.lstrip('> ').strip())}</blockquote>")
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            body.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, data = rows[0], [r for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
            body.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                        + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in data)
                        + "</tbody></table>")
            continue
        elif ln.strip():
            body.append(f"<p>{_inline(ln)}</p>")
        i += 1
    return (f"<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title>"
            f"<style>{_HTML_STYLE}</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")
