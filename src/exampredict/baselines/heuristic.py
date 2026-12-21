"""H1 — curriculum heuristic (method_kind = heuristic, NOT machine learning).

score(u) = scope_factor(u) * ( w_hist * P_B3(u) + w_cov * coverage(u) )
coverage(u) = sum_c w_c * x_c(u) / max_u' x_c(u')  /  sum_c w_c     (each component scaled to [0, 1])

- Weights are transparent configuration choices. They were neither learned nor historically
  validated: no historical curriculum data exists, so H1 cannot be backtested.
- The score is an ordering device, not a probability, and no point-share meaning is attached.
- Linear algebra (scope ``conditional``) must be resolved by an explicit scenario.
- Applying H1 to the real target row is gated by a recorded expert assessment (anti-anchoring).
"""
from __future__ import annotations

import math
from typing import Any

from exampredict.baselines.models import Context, Pred, b3_beta_binomial
from exampredict.baselines.table import LabelTable

# la_covered_only (Phase 6.2): LA included at the coarse level; its restriction to the fine topics actually
# taught lives in the target config (scenario_restrictions) and is not expressible in coarse datasets.
SCENARIO_FACTORS = {"la_included": 1.0, "la_excluded": 0.0, "la_covered_only": 1.0}


def heuristic_scores(table: LabelTable, cfg: dict[str, Any], scenario: str,
                     prior: tuple[float, float] = (1.0, 1.0)) -> dict[str, dict[str, Any]]:
    if scenario not in SCENARIO_FACTORS:
        raise ValueError(f"scenario must be one of {sorted(SCENARIO_FACTORS)} (scope is unconfirmed)")
    if not table.target:
        raise ValueError("snapshot has no target rows")
    units = sorted(table.target)
    hist = b3_beta_binomial(table.exams, Context("target", "WS", tuple(units)), prior[0], prior[1])
    comps = cfg["coverage_components"]
    maxima = {c: max(float(table.target[u].get(c) or 0.0) for u in units) for c in comps}
    wsum = sum(comps.values()) or 1.0
    out = {}
    for u in units:
        row = table.target[u]
        if float(row.get("cur_available", 0) or 0) != 1.0:
            raise ValueError("target row has no curriculum features (build the dataset with curriculum)")
        cov = sum(w * (float(row.get(c) or 0.0) / maxima[c] if maxima[c] > 0 else 0.0)
                  for c, w in comps.items()) / wsum
        status = str(row.get("scope_status"))
        factor = cfg["scope_factor"].get(status)
        if status == "conditional":
            factor = SCENARIO_FACTORS[scenario]
        if factor is None or (isinstance(factor, float) and math.isnan(factor)):
            raise ValueError(f"unresolved scope factor for {u} ({status})")
        score = factor * (cfg["weight_history"] * hist[u].p + cfg["weight_coverage"] * cov)
        out[u] = {"score": score, "p_b3": hist[u].p, "coverage_index": cov, "scope_status": status,
                  "scope_factor": factor, "components": {c: row.get(c) for c in comps}}
    return out


def heuristic_pred(scores: dict[str, dict[str, Any]]) -> dict[str, Pred]:
    """Heuristic output in the common Pred format: score only (p and share deliberately nan)."""
    nan = float("nan")
    return {u: Pred(nan, nan, v["score"], v) for u, v in scores.items()}
