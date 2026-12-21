"""Markdown report for a final-backtest run (see evaluation.final)."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _f(x: Any, d: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def _cell(summ: pd.DataFrame, pid: str, scheme: str, metric: str, spread: bool = True) -> str:
    s = summ[(summ.predictor == pid) & (summ.scheme == scheme) & (summ.metric == metric)]
    if not len(s) or s.n.iloc[0] == 0:
        return "–"
    r = s.iloc[0]
    return f"{_f(r.weighted_mean)}" + (f" [{_f(r['min'], 2)}–{_f(r['max'], 2)}] n={int(r.n)}" if spread else "")


def _provenance(info: dict[str, Any]) -> list[str]:
    p = info.get("annotation_provenance")
    if not p:
        return []
    t = p["totals"]
    L = ["## Annotation provenance", "",
         f"Label source: **{p['label_source']}**; conventions: `{p['conventions'] or 'not pinned (protocol v1)'}`. "
         f"Sub-parts {t['items']}: human-verified {t['human_verified']}, AI-reviewed {t['ai_reviewed']}, "
         f"flagged in any AI pass {t['ai_flagged_any_pass']}, unresolved {t['unresolved']}. {p['note']}.", "",
         "| exam | annotation sha256 | verified | AI-reviewed | flagged (any pass) | revisions |", "|---|---|---:|---:|---:|---|"]
    L += [f"| {k} | `{e['sha256'][:12]}` | {e['human_verified']}/{e['items']} | {e['ai_reviewed']} | "
          f"{e['ai_flagged_any_pass']} | {', '.join(e['revisions']) or '-'} |" for k, e in p["exams"].items()]
    return L + [""]


def render_final_report(info: dict[str, Any], c: dict[str, Any], decision: dict[str, Any]) -> str:
    proto = info["params"]["protocol"]
    summ = c["summary"]
    occ = proto["candidates"]["occurrence"]
    shr = proto["candidates"]["share"]
    m_occ = proto["evaluation"]["metrics"]["occurrence"]
    m_shr = proto["evaluation"]["metrics"]["share"]
    L = [f"# Final matched backtest {info['run_id']}", ""]
    if info["mode"] == "exploratory":
        L += ["> **DRY RUN — PROVISIONAL.** Computed from *proposed* (not human-verified) annotations. It tests the "
              "pipeline and shows how sensitive the comparison is; it is **not** evidence of predictive performance "
              "and the decision below is **not** a decision.", ""]
    elif not decision["binding"]:
        L += ["> **NOT BINDING.** Validated mode, but at least one binding condition failed (see below).", ""]
    L += ["> Historical, retrospective evaluation only. No prediction for the upcoming exam is computed or shown. "
          "The taxonomy and conventions were designed after seeing all historical exams, and the protocol was written "
          "after the exploratory Phase 4/5 results on the same exams; retrospective numbers are optimistic.", "",
          f"- Protocol: `{proto['protocol_id']}` v{proto['protocol_version']} (sha256 `{info['protocol']['sha256'][:16]}`), "
          f"registered {proto['registered_on']}",
          f"- Snapshot: `{info['snapshot']['dataset_id']}@{info['snapshot']['version']}` "
          f"(verification: {info['snapshot']['verification_status']})",
          f"- Exams: {', '.join(info['exams'])}; folds per scheme: "
          + ", ".join(f"{k}={v}" for k, v in info["n_folds"].items() if "|" not in k),
          f"- Code: {str(info['code']['commit'])[:10]}{' (dirty)' if info['code']['dirty'] else ''}; "
          f"result sha256 `{info['result_sha256'][:16]}`; alternatives file sha256 "
          f"`{(info.get('alternatives_sha256') or 'none')[:16]}`", "",
          *_provenance(info),
          "## Decision (pre-registered rule)", "", f"**Status: {decision['status']}**", "",
          "| binding condition | holds |", "|---|---|"]
    L += [f"| {k} | {'yes' if v else '**no**'} |" for k, v in decision["binding_conditions"].items()]
    for target, t in decision["targets"].items():
        crit_names = list(next(iter(t["challengers"].values()))["criteria"]) if t["challengers"] else []
        L += ["", f"### {target}: {t['outcome']}", "",
              f"Default {t['default']}; primary metric `{t['primary_metric']}` "
              f"({'lower' if t['primary_metric'] in ('brier', 'share_tvd') else 'higher'} is better); "
              f"required improvement ≥ {t['min_improvement']:g}. Default: "
              + ", ".join(f"{s} {_f(v)}" for s, v in t["default_primary"].items()), "",
              "| challenger | " + " | ".join(n.replace("_", " ") for n in crit_names) + " | primary | qualifies |",
              "|---" * (len(crit_names) + 3) + "|"]
        for cid, v in t["challengers"].items():
            L.append(f"| {cid} | " + " | ".join("✓" if v["criteria"][n] else "✗" for n in crit_names)
                     + f" | {', '.join(_f(x) for x in v['primary'].values())} | {'**yes**' if v['qualifies'] else 'no'} |")
    L += ["", "## Integrity and leakage checks", ""]
    L += [f"- **{x['status']}** {x['check']}: {x['detail']}" for x in c["checks"]]
    for scheme in proto["evaluation"]["schemes"]:
        L += ["", f"## Summary — {scheme} (semester-weighted mean [min–max] n, all folds incl. fallback folds)", "",
              "| predictor | " + " | ".join([m_occ["primary"], *m_occ["secondary"]]) + " |",
              "|---" * (len(m_occ["secondary"]) + 2) + "|"]
        for p in occ:
            L.append(f"| {p} | " + " | ".join(_cell(summ, p, scheme, m, m == m_occ['primary'])
                                             for m in [m_occ["primary"], *m_occ["secondary"]]) + " |")
        L += ["", "| predictor | " + " | ".join([m_shr["primary"], *m_shr["secondary"]]) + " |",
              "|---" * (len(m_shr["secondary"]) + 2) + "|"]
        for p in shr:
            L.append(f"| {p} | " + " | ".join(_cell(summ, p, scheme, m, m == m_shr['primary'])
                                             for m in [m_shr["primary"], *m_shr["secondary"]]) + " |")
    pr = c["paired"]
    L += ["", "## Semester-level paired comparison (descriptive; folds of one semester averaged first)", "",
          "| scheme | metric | default | challenger | semesters | wins | ties | losses |", "|---|---|---|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        L.append(f"| {r.scheme} | {r.metric} | {r.default} | {r.challenger} | {r.semesters} | {r.wins} | {r.ties} | "
                 f"{r.losses} |")
    variants = sorted({s for s in summ.scheme if "|" in s})

    def variant_table(title: str, prefix: str) -> list[str]:
        vs = [v for v in variants if v.split("|", 1)[1].startswith(prefix)]
        if not vs:
            return []
        out = ["", f"## {title}", "", "| variant | " + " | ".join(f"{p} ({m_occ['primary']})" for p in occ)
               + " | " + " | ".join(f"{p} ({m_shr['primary']})" for p in shr) + " |",
               "|---" * (len(occ) + len(shr) + 1) + "|"]
        for v in vs:
            out.append(f"| {v} | " + " | ".join(_cell(summ, p, v, m_occ["primary"], False) for p in occ) + " | "
                       + " | ".join(_cell(summ, p, v, m_shr["primary"], False) for p in shr) + " |")
        return out

    L += variant_table("Leave one semester out (rolling origin)", "without_semester=")
    L += variant_table("Leave one exam out (rolling origin)", "without=")
    L += variant_table("Annotation scenarios (AI-proposed alternative labels; sensitivity only)", "scenario=")
    cold = c["cold_start"]
    if len(cold):
        L += ["", "## Cold start (rolling origin)", "",
              "Units never present in the training exams ('unseen'): Brier on them, and the mean p given to unseen "
              "units that do occur (first appearances). `fit_status` shows whether an ML model was fitted or fell back.",
              "", "| test exam | n_train | predictor | fit | unseen | first appearances | mean p (first app.) | "
              "Brier unseen | Brier all |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in cold[cold.predictor.isin(occ)].sort_values(["n_train", "predictor"]).iterrows():
            L.append(f"| {r.test_exam} | {r.n_train} | {r.predictor} | {r.fit_status} | {r.n_unseen_units} | "
                     f"{r.first_appearances or '–'} | {_f(r.mean_p_first_appearances)} | {_f(r.brier_unseen_units)} | "
                     f"{_f(r.brier)} |")
    fd = c["folds_df"]
    ro = fd[(fd.scheme == "rolling_origin")]
    L += ["", "## Per-fold results — rolling origin", "",
          "| test exam | n_train | " + " | ".join(occ) + " | " + " | ".join(shr) + " |",
          "|---" * (len(occ) + len(shr) + 2) + "|"]
    for key in dict.fromkeys(ro.sort_values("cutoff").test_exam):
        sub = ro[ro.test_exam == key].set_index("predictor")
        L.append(f"| {key} | {int(sub.n_train.iloc[0])} | "
                 + " | ".join(_f(sub.loc[p, "brier"]) if p in sub.index else "–" for p in occ) + " | "
                 + " | ".join(_f(sub.loc[p, "share_tvd"]) if p in sub.index else "–" for p in shr) + " |")
    L += ["", "## Limitations", "",
          "- 6 midterms from 5 semesters → ≤ 5 test folds per scheme, all strongly dependent (they share training "
          "exams; SS2025 main and resit share a semester). Every criterion above is descriptive; no significance test.",
          "- The decision rule protects against picking a model on noise; it cannot turn 5 folds into evidence of "
          "generalisation. Only a prospective, frozen prediction can confirm a model.",
          "- Annotation scenarios use AI-proposed alternatives; they bound the effect of the open conventions, they do "
          "not replace the human decision.",
          "- Hindsight: taxonomy, conventions, candidate set and this protocol were all designed after the historical "
          "exams were known."]
    return "\n".join(L) + "\n"
