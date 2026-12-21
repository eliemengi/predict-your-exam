"""Phase 5 models: ML1 logistic regression, ML2 shallow tree, ML3 empirical-Bayes Beta-Binomial,
ML4 non-negative share blend. Formulas and rationale: docs/ml.md, ADR 0004.

Contract (same as the baselines, enforced by the evaluation framework):
- ``predict(train, ctx)`` is a pure function of the training exams and the test context. Nothing
  else is read: no snapshot, no table, no hidden copy of the corpus. Features are rebuilt
  fold-locally (``exampredict.ml.features``); imputation and scaling are fitted on training rows
  only (inside a scikit-learn Pipeline).
- A fold that does not meet the pre-declared eligibility rules is NOT dropped: the model falls back
  to a named baseline, and the reason is recorded in ``details`` and in ``last_fit``.
- ``last_fit`` (diagnostics + fitted object) is written during each call for the registry and
  reports. It is output only, never input.
- Probabilities from these models are model outputs, not calibrated probabilities.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import betaln
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from exampredict.baselines.models import Context, Pred, b3_beta_binomial, b5_share, normalise
from exampredict.baselines.table import ExamLabels
from exampredict.ml.features import holdout_frame, training_frame

NAN = float("nan")


@dataclass
class FitRecord:
    diagnostics: dict[str, Any]
    model: Any = None


@dataclass
class MLPredictor:
    id: str
    family: str
    method_kind: str                     # ml | statistical
    features: list[str]
    params: dict[str, Any]
    fallback: str                        # B3 | B5-mean
    eligibility: dict[str, Any]
    hist: dict[str, Any]                 # historical feature parameters (feature config)
    seed: int = 0
    version: int = 1
    last_fit: FitRecord | None = field(default=None, repr=False, compare=False)

    # ----------------------------------------------------------------- interface
    @property
    def probabilistic(self) -> bool:
        return self.family != "nonnegative_ridge_share_blend"

    @property
    def targets(self) -> tuple[str, ...]:
        return ("share",) if not self.probabilistic else ("occurrence",)

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "version": self.version, "family": self.family, "method_kind": self.method_kind,
                "features": self.features, "params": self.params, "fallback": self.fallback,
                "eligibility": self.eligibility, "seed": self.seed, "targets": list(self.targets)}

    def with_params(self, suffix: str, **kw: Any) -> MLPredictor:
        new = copy.deepcopy(self)
        new.id, new.params, new.last_fit = f"{self.id}[{suffix}]", {**self.params, **kw}, None
        return new

    def predict(self, train: list[ExamLabels], ctx: Context) -> dict[str, Pred]:
        self.last_fit = None
        policy = ctx.history_policy
        tr = training_frame(train, ctx.units, policy, self.hist)
        te = holdout_frame(train, ctx, self.hist)
        base = {"n_train_exams": len(train), "history_policy": policy}
        if self.family == "empirical_bayes_beta_binomial":
            return self._eb(train, ctx, base)
        target = "s" if self.family == "nonnegative_ridge_share_blend" else "y"
        rows = tr[(tr.n_hist >= self.eligibility["min_row_history"]) & tr[target].notna()] if len(tr) else tr
        exams = sorted(rows.exam_key.unique()) if len(rows) else []
        base |= {"n_rows": int(len(rows)), "train_exams_used": exams,
                 "rows_excluded_no_history": int((tr.n_hist < self.eligibility["min_row_history"]).sum())
                 if len(tr) else 0}
        if len(exams) < self.eligibility["min_train_exams"]:
            return self._fallback(train, ctx, base, f"only {len(exams)} training exam(s) with usable history "
                                                    f"(< {self.eligibility['min_train_exams']})")
        if target == "y" and rows.y.nunique() < 2:
            return self._fallback(train, ctx, base, f"single class in training rows (y={rows.y.iloc[0]:g})")
        base["n_positive"] = int(rows.y.sum()) if target == "y" else None
        if self.family == "logistic_regression":
            return self._logistic(rows, te, ctx, base)
        if self.family == "decision_tree":
            return self._tree(rows, te, ctx, base)
        if self.family == "nonnegative_ridge_share_blend":
            return self._share_blend(rows, te, train, ctx, base)
        raise ValueError(f"unknown model family {self.family!r}")

    # ----------------------------------------------------------------- fallback
    def _fallback(self, train: list[ExamLabels], ctx: Context, base: dict[str, Any], reason: str) -> dict[str, Pred]:
        if self.fallback == "B3":
            out = b3_beta_binomial(train, ctx)
        elif self.fallback == "B5-mean":
            out = b5_share(train, ctx, "mean")
        else:
            raise ValueError(f"unknown fallback {self.fallback!r}")
        self.last_fit = FitRecord({**base, "status": "fallback", "reason": reason, "fallback_to": self.fallback})
        return {u: Pred(p.p, p.share, p.score, {**p.details, "fallback": self.fallback, "reason": reason})
                for u, p in out.items()}

    # ----------------------------------------------------------------- ML1
    def _numeric(self) -> Pipeline:
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                         ("scale", StandardScaler())])

    def _logistic(self, rows: pd.DataFrame, te: pd.DataFrame, ctx: Context, base: dict[str, Any]) -> dict[str, Pred]:
        parts = [("num", self._numeric(), self.features)]
        cols = list(self.features)
        if self.params.get("topic_identity"):
            parts.append(("topic", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["unit"]))
            cols.append("unit")
        model = Pipeline([("prep", ColumnTransformer(parts)),
                          ("clf", LogisticRegression(C=float(self.params["C"]), l1_ratio=0.0, solver="lbfgs",
                                                     max_iter=10000, random_state=self.seed))])
        model.fit(rows[cols], rows.y.astype(int))
        p = model.predict_proba(te[cols])[:, 1]
        names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
        clf = model.named_steps["clf"]
        num = model.named_steps["prep"].named_transformers_["num"]
        num_names = [str(n) for n in num.get_feature_names_out(self.features)]
        diag = {**base, "status": "fitted", "C": float(self.params["C"]), "intercept": float(clf.intercept_[0]),
                "coefficients": dict(zip(names, map(float, clf.coef_[0]))),
                "scaler_mean": dict(zip(num_names, map(float, num.named_steps["scale"].mean_))),
                "scaler_scale": dict(zip(num_names, map(float, num.named_steps["scale"].scale_))),
                "imputer_median": dict(zip(self.features, map(float, num.named_steps["impute"].statistics_))),
                "n_iter": int(clf.n_iter_[0]), "train_mean_p": float(model.predict_proba(rows[cols])[:, 1].mean())}
        self.last_fit = FitRecord(diag, model)
        return {u: Pred(float(pi), NAN, float(pi), {"n_hist": int(n)})
                for u, pi, n in zip(te.unit, p, te.n_hist)}

    # ----------------------------------------------------------------- ML2
    def _tree(self, rows: pd.DataFrame, te: pd.DataFrame, ctx: Context, base: dict[str, Any]) -> dict[str, Pred]:
        a, b = self.params.get("leaf_prior", [1.0, 1.0])
        imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        tree = DecisionTreeClassifier(max_depth=int(self.params["max_depth"]),
                                      min_samples_leaf=int(self.params["min_samples_leaf"]), random_state=self.seed)
        model = Pipeline([("impute", imp), ("tree", tree)])
        y = rows.y.astype(int).to_numpy()
        model.fit(rows[self.features], y)
        xt = imp.transform(rows[self.features])
        leaves = tree.apply(xt)
        leaf_p = {}
        for leaf in sorted(set(leaves)):
            n, k = int((leaves == leaf).sum()), int(y[leaves == leaf].sum())
            leaf_p[int(leaf)] = {"n": n, "positives": k, "p": (k + a) / (n + a + b)}
        test_leaves = tree.apply(imp.transform(te[self.features]))
        names = list(imp.get_feature_names_out(self.features))
        split = [names[f] for f in tree.tree_.feature if f >= 0]
        diag = {**base, "status": "fitted", "depth": int(tree.get_depth()), "n_leaves": int(tree.get_n_leaves()),
                "split_features": split, "rules": export_text(tree, feature_names=names, show_weights=True),
                "leaves": {str(k): v for k, v in leaf_p.items()},
                "importances": {n: float(v) for n, v in zip(names, tree.feature_importances_) if v > 0}}
        self.last_fit = FitRecord(diag, {"pipeline": model, "leaf_p": leaf_p})
        return {u: Pred(leaf_p[int(lf)]["p"], NAN, leaf_p[int(lf)]["p"], {"leaf": int(lf), "n_hist": int(n)})
                for u, lf, n in zip(te.unit, test_leaves, te.n_hist)}

    # ----------------------------------------------------------------- ML3
    def _eb(self, train: list[ExamLabels], ctx: Context, base: dict[str, Any]) -> dict[str, Pred]:
        counts = {}
        for u in ctx.units:
            obs = [e.present[u] for e in train if not math.isnan(e.present[u])]
            counts[u] = (sum(obs), len(obs))
        n_exams = sum(1 for e in train if e.labelled)
        base = {**base, "train_exams_used": [e.exam_key for e in train if e.labelled]}
        if n_exams < self.eligibility["min_train_exams"]:
            return self._fallback(train, ctx, base, f"only {n_exams} labelled training exam(s) "
                                                    f"(< {self.eligibility['min_train_exams']})")
        data = [(k, n) for k, n in counts.values() if n > 0]
        lo, hi = (math.log(v) for v in self.params["bounds"])

        def nll(theta: np.ndarray) -> float:
            a, b = math.exp(theta[0]), math.exp(theta[1])
            return -sum(betaln(k + a, n - k + b) - betaln(a, b) for k, n in data)

        res = minimize(nll, x0=np.zeros(2), method="L-BFGS-B", bounds=[(lo, hi), (lo, hi)])
        if not res.success or not np.all(np.isfinite(res.x)):
            return self._fallback(train, ctx, base, f"marginal-likelihood optimisation failed: {res.message}")
        a, b = (float(math.exp(v)) for v in res.x)
        at_bound = [name for name, v in (("alpha", res.x[0]), ("beta", res.x[1]))
                    if abs(v - lo) < 1e-6 or abs(v - hi) < 1e-6]
        diag = {**base, "status": "fitted", "alpha": a, "beta": b, "prior_mean": a / (a + b),
                "concentration": a + b, "log_marginal_likelihood": float(-res.fun),
                "log_marginal_likelihood_beta11": float(-nll(np.zeros(2))), "at_bound": at_bound,
                "counts": {u: [k, n] for u, (k, n) in counts.items()}}
        self.last_fit = FitRecord(diag, {"alpha": a, "beta": b})
        return {u: Pred((k + a) / (n + a + b), NAN, (k + a) / (n + a + b), {"num": k, "den": n})
                for u, (k, n) in counts.items()}

    # ----------------------------------------------------------------- ML4
    def _share_blend(self, rows: pd.DataFrame, te: pd.DataFrame, train: list[ExamLabels], ctx: Context,
                     base: dict[str, Any]) -> dict[str, Pred]:
        comps = list(self.params["components"])
        rows = rows.dropna(subset=comps)
        if rows.exam_key.nunique() < self.eligibility["min_train_exams"]:
            return self._fallback(train, ctx, base, "too few training exams with complete share components")
        x, y = rows[comps].to_numpy(float), rows.s.to_numpy(float)
        j = len(comps)
        lam = float(self.params["shrinkage"]) * float(np.trace(x.T @ x)) / j
        w0 = np.full(j, 1.0 / j)          # shrink towards the equal-weight average of the share signals
        a_mat = np.vstack([x, math.sqrt(lam) * np.eye(j)])
        b_vec = np.concatenate([y, math.sqrt(lam) * w0])
        w, resid = nnls(a_mat, b_vec)
        xt = te[comps].fillna(0.0).to_numpy(float)
        raw = {u: max(0.0, float(v)) for u, v in zip(te.unit, xt @ w)}
        if sum(raw.values()) <= 0:
            return self._fallback(train, ctx, base, "blend produced no positive share")
        shares, uniform = normalise(raw)
        diag = {**base, "status": "fitted", "weights": dict(zip(comps, map(float, w))), "lambda": lam,
                "residual_norm": float(resid), "uniform_fallback": uniform,
                "train_rmse": float(np.sqrt(np.mean((x @ w - y) ** 2)))}
        self.last_fit = FitRecord(diag, {"weights": dict(zip(comps, map(float, w))), "components": comps})
        return {u: Pred(NAN, shares[u], shares[u], {"raw": raw[u]}) for u in ctx.units}


def build(cfg: dict[str, Any], hist: dict[str, Any]) -> list[MLPredictor]:
    sets = cfg["feature_sets"]
    out = []
    for mid, m in cfg["models"].items():
        feats = list(sets[m["features"]]) if m.get("features") else []
        out.append(MLPredictor(mid, m["family"], m["method_kind"], feats, dict(m["params"]), m["fallback"],
                               dict(cfg["eligibility"]), hist, int(cfg["random_seed"]),
                               int(cfg["ml_config_version"])))
    return out
