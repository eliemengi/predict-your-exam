"""Markdown report for ML evaluation runs (HTML via ``evaluation.runs.render_html``)."""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from typing import Any

import pandas as pd

from exampredict.evaluation.runs import _f


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.fmean(xs) if xs else math.nan


def _pearson(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or statistics.pstdev(a) == 0 or statistics.pstdev(b) == 0:
        return math.nan
    return statistics.correlation(a, b)


def _status_table(c: dict[str, Any], schemes: list[str]) -> list[str]:
    L = ["| model | scheme | " + " | ".join(e.exam_key for e in c["table"].exams[1:]) + " |",
         "|---|---|" + "---|" * (len(c["table"].exams) - 1)]
    by = {(r.predictor_id, r.scheme, r.test_key): r for r in c["results"]}
    for m in c["models"]:
        for s in schemes:
            cells = []
            for e in c["table"].exams[1:]:
                r = by.get((m.id, s, e.exam_key))
                f = (r.fit or {}) if r else None
                cells.append("–" if r is None else ("fit" if f.get("status") == "fitted" else "fallback"))
            L.append(f"| {m.id} | {s} | " + " | ".join(cells) + " |")
    return L


def _coef_stability(c: dict[str, Any], model_id: str) -> list[str]:
    coefs: dict[str, list[float]] = defaultdict(list)
    n = 0
    for r in c["results"]:
        if r.predictor_id == model_id and (r.fit or {}).get("status") == "fitted" and r.scheme != "main_only":
            n += 1
            for k, v in r.fit["coefficients"].items():
                coefs[k].append(v)
    if not n:
        return [f"No fitted folds for {model_id}."]
    L = [f"Standardised coefficients of **{model_id}** over {n} fitted folds (rolling origin + semester-grouped; "
         "folds share most training exams, so they are NOT independent replications).", "",
         "| feature | mean | min | max | sign + / − |", "|---|---|---|---|---|"]
    for k, vs in sorted(coefs.items(), key=lambda kv: -abs(_mean(kv[1]))):
        L.append(f"| {k} | {_f(_mean(vs))} | {_f(min(vs))} | {_f(max(vs))} | "
                 f"{sum(v > 0 for v in vs)} / {sum(v < 0 for v in vs)} |")
    return L


def _topic_identity(c: dict[str, Any]) -> list[str]:
    by = {(r.predictor_id, r.scheme, r.test_key): r for r in c["results"]}
    L = ["| scheme | test exam | corr(ML1-core+topic, B2) | corr(ML1-core+topic, B3) | corr(ML1-core, B3) | "
         "mean abs diff (+topic vs B3) |", "|---|---|---|---|---|---|"]
    for (pid, s, t), r in by.items():
        if pid != "ML1-core+topic" or (r.fit or {}).get("status") != "fitted":
            continue
        units = sorted(r.predictions)
        mt = [r.predictions[u]["p"] for u in units]
        b2 = [by[("B2", s, t)].predictions[u]["p"] for u in units]
        b3 = [by[("B3", s, t)].predictions[u]["p"] for u in units]
        mc = [by[("ML1-core", s, t)].predictions[u]["p"] for u in units]
        L.append(f"| {s} | {t} | {_f(_pearson(mt, b2))} | {_f(_pearson(mt, b3))} | {_f(_pearson(mc, b3))} | "
                 f"{_f(_mean([abs(x - y) for x, y in zip(mt, b3)]))} |")
    return L


def _tree_rules(c: dict[str, Any]) -> list[str]:
    L = []
    splits: dict[str, int] = defaultdict(int)
    n = 0
    for r in c["results"]:
        if r.predictor_id != "ML2-tree" or (r.fit or {}).get("status") != "fitted":
            continue
        n += 1
        for f in r.fit["split_features"]:
            splits[f] += 1
        if r.scheme == "rolling_origin":
            leaves = "; ".join(f"leaf {k}: n={v['n']}, pos={v['positives']}, p={v['p']:.2f}"
                               for k, v in r.fit["leaves"].items())
            L += [f"**{r.test_key}** (rolling origin, depth {r.fit['depth']}, {r.fit['n_rows']} rows) — {leaves}",
                  "```", r.fit["rules"].rstrip(), "```", ""]
    head = [f"Split features over {n} fitted folds (all schemes): "
            + (", ".join(f"{k} ×{v}" for k, v in sorted(splits.items(), key=lambda kv: -kv[1])) or "none"), ""]
    return head + L


def _eb_table(c: dict[str, Any]) -> list[str]:
    L = ["| scheme | test exam | alpha | beta | prior mean | concentration | logML (EB) | logML Beta(1,1) | at bound |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in c["results"]:
        f = r.fit or {}
        if r.predictor_id == "ML3-eb" and f.get("status") == "fitted":
            L.append(f"| {r.scheme} | {r.test_key} | {_f(f['alpha'])} | {_f(f['beta'])} | {_f(f['prior_mean'])} | "
                     f"{_f(f['concentration'])} | {_f(f['log_marginal_likelihood'], 2)} | "
                     f"{_f(f['log_marginal_likelihood_beta11'], 2)} | {', '.join(f['at_bound']) or '–'} |")
    return L


def _blend_table(c: dict[str, Any]) -> list[str]:
    comps = None
    rows = []
    for r in c["results"]:
        f = r.fit or {}
        if r.predictor_id == "ML4-share" and f.get("status") == "fitted":
            comps = comps or list(f["weights"])
            rows.append(f"| {r.scheme} | {r.test_key} | " + " | ".join(_f(f["weights"][k]) for k in comps)
                        + f" | {_f(f['train_rmse'])} |")
    if not comps:
        return ["No fitted folds for ML4-share."]
    return ["| scheme | test exam | " + " | ".join(comps) + " | train RMSE |", "|---" * (len(comps) + 3) + "|", *rows]


def _fallbacks(c: dict[str, Any]) -> list[str]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in c["results"]:
        f = r.fit or {}
        if f.get("status") == "fallback":
            groups[(r.test_key, f"{f['reason']} → {f['fallback_to']}")].append(f"{r.predictor_id} ({r.scheme})")
    L = ["| test exam | reason → fallback | models (scheme) |", "|---|---|---|"]
    for (t, reason), who in sorted(groups.items()):
        L.append(f"| {t} | {reason} | {', '.join(who)} |")
    return L


def _paired_matrix(paired: pd.DataFrame, scheme: str, subset: str) -> list[str]:
    p = paired[(paired.scheme == scheme) & (paired.subset == subset)]
    if not len(p):
        return []
    metrics = [m for m in ("brier", "average_precision", "ndcg_share", "coverage@3", "share_tvd", "share_mae")
               if m in set(p.metric)]
    L = ["| model | reference | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for (pid, ref), g in p.groupby(["predictor", "reference"], sort=True):
        cells = []
        for m in metrics:
            r = g[g.metric == m]
            cells.append("–" if not len(r) else f"{r.iloc[0].wins}-{r.iloc[0].ties}-{r.iloc[0].losses}")
        L.append(f"| {pid} | {ref} | " + " | ".join(cells) + " |")
    return L


def _matched(matched: pd.DataFrame, scheme: str, metrics: list[str], models: list[str]) -> list[str]:
    m = matched[(matched.scheme == scheme) & matched.model.isin(models)]
    if not len(m):
        return []
    L = ["| model | predictor | fitted / folds | " + " | ".join(metrics) + " |", "|---|---|---|" + "---|" * len(metrics)]
    for _, r in m.iterrows():
        L.append(f"| {r.model} | {'**' + r.predictor + '**' if r.predictor == r.model else r.predictor} | "
                 f"{r.n_fitted} / {r.n_folds} | " + " | ".join(_f(r[k]) for k in metrics) + " |")
    return L


def _summary(summ: pd.DataFrame, scheme: str, metrics: list[str], predictors: list[str]) -> list[str]:
    s = summ[(summ.scheme == scheme) & summ.metric.isin(metrics) & summ.predictor.isin(predictors)]
    if not len(s):
        return []
    L = ["| predictor | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for pid in predictors:
        cells = []
        for metric in metrics:
            r = s[(s.predictor == pid) & (s.metric == metric)]
            if not len(r) or r.iloc[0].n == 0:
                cells.append("–")
            else:
                r = r.iloc[0]
                cells.append(f"{_f(r.weighted_mean)} [{_f(r['min'], 2)}–{_f(r['max'], 2)}]")
        L.append(f"| {pid} | " + " | ".join(cells) + " |")
    return L


def _per_fold(c: dict[str, Any], metric: str, predictors: list[str]) -> list[str]:
    by = {(r.predictor_id, r.scheme, r.test_key): r for r in c["results"]}
    exams = [e.exam_key for e in c["table"].exams[1:]]
    L = [f"| predictor | " + " | ".join(exams) + " |", "|---|" + "---|" * len(exams)]
    for pid in predictors:
        cells = []
        for t in exams:
            r = by.get((pid, "rolling_origin", t))
            if r is None:
                cells.append("–")
                continue
            mark = "*" if (r.fit or {}).get("status") == "fallback" else ""
            cells.append(_f(r.metrics[metric]) + mark)
        L.append(f"| {pid} | " + " | ".join(cells) + " |")
    return L


def _sensitivity(c: dict[str, Any]) -> list[str]:
    summ = c["summary"]
    s = summ[summ.scheme.str.contains(r"\|", regex=True) & summ.metric.isin(["brier", "share_tvd", "ndcg_share"])]
    if not len(s):
        return ["Sensitivity analyses were not run for this run (`--no-sensitivity`)."]
    piv = s.pivot_table(index=["predictor", "scheme"], columns="metric", values="weighted_mean").reset_index()
    L = ["| variant | scheme | Brier | NDCG | share TVD |", "|---|---|---|---|---|"]
    for _, r in piv.sort_values(["scheme", "predictor"]).iterrows():
        L.append(f"| {r.predictor} | {r.scheme.split('|', 1)[1]} | {_f(r.get('brier', math.nan))} | "
                 f"{_f(r.get('ndcg_share', math.nan))} | {_f(r.get('share_tvd', math.nan))} |")
    return L


def render_ml_report(info: dict[str, Any], c: dict[str, Any], paired: pd.DataFrame, matched: pd.DataFrame) -> str:
    prov = info["status"] == "provisional"
    occ = [m.id for m in c["models"] if m.probabilistic]
    shr = [m.id for m in c["models"] if not m.probabilistic]
    bas = [b.id for b in c["baselines"]]
    schemes = info["params"]["ml_config"]["evaluation"]["schemes"]
    L = [f"# ML evaluation {info['run_id']} ({info['unit_kind']})", ""]
    if prov:
        L += ["> **EXPLORATORY / PROVISIONAL** — trained and evaluated on *proposed* (not human-verified) annotations. "
              "These numbers test the software and show possible signal; they are not evidence of predictive "
              "accuracy and must not be used for decisions.", ""]
    L += ["> Historical, retrospective evaluation only. No prediction for the upcoming midterm is produced or shown "
          "(expert-assessment gate). Taxonomy v1, the annotation conventions and the core feature set were chosen "
          "after seeing all historical exams, so all results are optimistic. Hyperparameters were fixed a priori "
          "(config `ml_v1.yaml`); nothing was tuned on held-out exams. Model probabilities are not calibrated.", "",
          f"- Snapshot: `{info['snapshot']['dataset_id']}@{info['snapshot']['version']}` "
          f"(verification: {info['snapshot']['verification_status']}, taxonomy {info['snapshot']['taxonomy_version']}, "
          f"feature config v{info['feature_config']['version']})",
          f"- Exams: {', '.join(info['exams'])}",
          f"- Code: {str(info['code']['commit'])[:10]}{' (dirty)' if info['code']['dirty'] else ''}; result sha256 "
          f"`{info['result_sha256'][:16]}`; environment: "
          + ", ".join(f"{k} {v}" for k, v in info["environment"].items() if k != "platform"),
          f"- Folds per scheme: {json.dumps({k: v for k, v in info['n_folds'].items() if '|' not in k})}; "
          f"artifacts stored: {len(info['artifacts'])}", "",
          "## Models", "", "| id | family | method_kind | features | params | fallback |", "|---|---|---|---|---|---|"]
    for m in c["models"]:
        L.append(f"| {m.id} | {m.family} | {m.method_kind} | {len(m.features) or '–'} | `{json.dumps(m.params)}` | "
                 f"{m.fallback} |")
    L += ["", f"Matched baselines (same run, same folds): {', '.join(bas)}"
          + (" — on task-type groups these are B7." if info["unit_kind"] == "task_type_group" else "."), "",
          "## Integrity and leakage checks", ""]
    L += [f"- **{ch['status']}** {ch['check']}: {ch['detail']}" for ch in info["checks"]]
    const = ", ".join(f"{u}={'always' if v == 1 else 'never'}" for u, v in info["constant_units"].items())
    L += ["", f"Constant targets over all labelled exams: {const or 'none'}. Their rows carry no information "
              "for learning; never-observed units are not impossible.", "",
          "## Fit status per fold", "", "`fallback` = eligibility rule not met; the named baseline's prediction "
          "is used and the fold is kept (never dropped).", "", *_status_table(c, schemes), "",
          *_fallbacks(c), ""]
    occ_m = ["brier", "average_precision", "ndcg_share", "precision@3", "coverage@3"]
    shr_m = ["share_tvd", "share_mae", "coverage@3", "ndcg_share"]
    for s in schemes:
        L += [f"## Matched comparison on fitted folds — {s}", "",
              "Semester-weighted means over the folds where the model was fitted; references on exactly the "
              "same folds.", "", *_matched(matched, s, occ_m, occ), "", *_matched(matched, s, shr_m, shr), ""]
    for s in schemes:
        L += [f"## All folds — {s} (fallback folds included)", "",
              "Semester-weighted mean [min–max].", "",
              *_summary(c["summary"], s, ["brier", "average_precision", "ndcg_share", "coverage@3"], occ + bas), "",
              *_summary(c["summary"], s, ["share_tvd", "share_mae", "coverage@3"],
                        shr + [b for b in bas if b.startswith(("B0", "B1", "B5"))]), ""]
    L += ["## Per-fold results — rolling origin", "", "Brier (`*` = fallback fold):", "",
          *_per_fold(c, "brier", occ + ["B0", "B3", "B4"]), "", "Share TVD:", "",
          *_per_fold(c, "share_tvd", shr + ["B5-mean", "B5-rw", "B5-cond"]), "",
          "## Paired comparison on fitted folds (descriptive wins-ties-losses; no significance tests)", "",
          "A win means the model is better than the reference on that held-out exam. All-fold counts "
          "(fallback folds = ties against the fallback baseline) are in `paired.csv`.", ""]
    if len(paired):
        for s in schemes:
            L += [f"**{s}**", "", *_paired_matrix(paired, s, "fitted_folds"), ""]
    L += ["", "## Explainability", "", "### ML1 logistic regression", "", *_coef_stability(c, "ML1-core"), "",
          *_coef_stability(c, "ML1-recency"), "",
          "Coefficients describe associations in the training rows under strong L2 shrinkage. They are not causal "
          "and say nothing reliable about examiner behaviour. The two missing indicators "
          "(`exams_since_last`, `share_mean_cond`) are identical (both mean 'never occurred') and split one effect.",
          "", "### Topic identity (ML1-core+topic)", "", *_topic_identity(c), "",
          "### ML2 shallow tree", "", *_tree_rules(c),
          "Tree splits change with one more training exam; importances are descriptive for that fold only.", "",
          "### ML3 empirical-Bayes Beta-Binomial (method_kind = statistical)", "", *_eb_table(c), "",
          "### ML4 share blend (non-negative, shrunk towards equal weights)", "", *_blend_table(c), "",
          "## Sensitivity (pre-declared, descriptive; not used to choose parameters)", "", *_sensitivity(c), "",
          "## Limitations", "",
          "- 6 labelled midterms from 5 semesters: models are fitted on 2–4 exams with usable history (26–52 "
          "dependent rows); ≤ 5 test folds; SS2025 main and resit are dependent.",
          "- Folds share most of their training exams; fold-to-fold agreement is not independent replication.",
          "- Several targets are constant; they inflate agreement between methods.",
          "- Labels are proposed, not verified; taxonomy and core features were chosen with hindsight.",
          "- No result here establishes that ML adds predictive value; with this sample, a null result is the "
          "expected and legitimate outcome."]
    return "\n".join(L) + "\n"
