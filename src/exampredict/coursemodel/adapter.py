"""Any course with a labelled corpus behind the generic backend. No course is named here: identity, target, study scope,
folders and generation settings come from the private store of the course.

Store: ``corpus/`` (labelled papers), ``backtests/``, ``models/``, ``scopes/``, ``inventory/`` (backend), ``generation.yaml``,
``scan.yaml`` (folders) and the study-scope catalogue that the target names."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

import yaml

from exampredict.backend.contracts import BackendError
from exampredict.backend.courses import Course
from exampredict.config import PROJECT_ROOT
from exampredict.coursemodel import backtest as B
from exampredict.coursemodel import corpus as C
from exampredict.coursemodel import planner as P
from exampredict.coursemodel import production as M
from exampredict.course.practice.documents import UNOFFICIAL
from exampredict.studyscope import ResolvedScope, ScopeError, ScopeRequest, latest_version, load_catalogue, resolve

PAPERS = ("final_exam", "midterm", "practice_exam", "exam_solution")


class CourseModelAdapter:
    capabilities = frozenset({"materials", "evaluate", "train", "predict", "generate", "records"})

    def __init__(self, course: Course) -> None:
        self.course, self.store = course, course.store
        if course.active_target is None:
            raise BackendError(f"{course.name}: no active target")
        self.target = course.active_target

    # knowledge and scope ------------------------------------------------------------------
    def _catalogue(self) -> Any:
        p = (PROJECT_ROOT / self.target.data["scope"]["catalogue"]).resolve()
        if not (p.is_relative_to(PROJECT_ROOT.resolve()) or p.is_relative_to(self.store.resolve())):
            raise BackendError("the study-scope catalogue lies outside the project")
        try:
            return load_catalogue(latest_version(p))
        except (OSError, ScopeError) as e:
            raise BackendError(f"study-scope catalogue: {e}") from e

    def knowledge(self) -> dict[str, Any]:
        cat = self._catalogue()
        return {**cat.to_dict(), "concepts": [{"id": c.id, "name": c.name, "topic": c.topic, "unit": c.unit} for c in cat.concepts.values()]}

    def _resolve(self, request: dict[str, Any]) -> ResolvedScope:
        try:
            return resolve(self._catalogue(), ScopeRequest.from_dict(request))
        except ScopeError as e:
            raise BackendError(str(e)) from e

    def resolve_scope(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._resolve(request).to_dict()

    # materials ----------------------------------------------------------------------------
    def scan_options(self) -> dict[str, Any]:
        """Folders, name filter and markers of generated papers are private configuration, never source code."""
        p = self.store / "scan.yaml"
        if not p.is_file():
            raise BackendError("no scan.yaml with the material folders in the course store; name a folder explicitly")
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        name, skip = re.compile(cfg["name"], re.IGNORECASE), re.compile(cfg["skip"], re.IGNORECASE) if cfg.get("skip") else None
        rows = [(Path(r["path"]).expanduser().resolve(), r) for r in cfg["roots"]]
        if any(not Path(r["path"]).expanduser().is_absolute() for r in cfg["roots"]):
            raise BackendError("scan.yaml: folders must be absolute paths")
        shared, marks = [d for d, r in rows if r.get("shared")], [UNOFFICIAL, *(cfg.get("generated_markers") or [])]

        def select(loc: str) -> bool:                       # a shared folder also holds other modules and private files
            tail = re.split(r"[\\/]", loc)[-1]
            return not (skip and skip.search(loc)) and (not any(Path(loc).is_relative_to(s) for s in shared) or bool(name.search(tail)))

        def generated(blob: bytes) -> bool:
            text = " ".join(_head(blob).split())
            return any(m.lower() in text.lower() for m in marks)
        return {"roots": [(d, int(r.get("depth", 12))) for d, r in rows], "generated": set(cfg.get("generated_sha256") or []),
                "select": select, "is_generated": generated}

    def materials_registered(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """A registered paper changes nothing by itself: segmentation, provenance and duplicates need a decision and a new corpus
        version. Until then the evaluation and the model stay those of the present corpus."""
        c = C.load(self.store)
        have = {p["sha256"] for p in c.papers.values()} | {x["sha256"] for p in c.papers.values() for x in [p.get("solution") or {}] if x.get("sha256")}
        have |= {p["sha256"] for p in c.comparison.values()}        # papers of other lecturers are already decided
        other = self.store / "corpus" / "other_versions.yaml"       # reviewed files that repeat a labelled paper
        if other.is_file():
            have |= {x["sha256"] for v in (yaml.safe_load(other.read_text(encoding="utf-8")) or {}).values() for x in v}
        papers = [d["name"] for d in documents if d["role"] in PAPERS and d["sha256"] not in have]
        teaching = [d["name"] for d in documents if d["role"] in ("lecture_notes", "slides", "exercise", "exercise_solution")]
        return {"corpus_id": c.corpus_id, "needs_decision": papers,
                "next_step": "label the papers and freeze the next corpus version" if papers else None,
                "scope_review": "check whether the study-scope catalogue needs a new version" if teaching else None}

    # models -------------------------------------------------------------------------------
    def evaluate(self) -> dict[str, Any]:
        r, path = B.run(self.store)
        t = r["tables"]
        return {"run_id": r["run_id"], "status": r["status"], "corpus": r["corpus"], "file": path.name,
                "selection": {k: {"shares": v["selection"]["chosen"], "occurrence": v["occurrence_selection"]["chosen"]} for k, v in t.items()},
                "development": {k: v["development"] for k, v in t.items()}, "temporal_test": {k: v["temporal_test"] for k, v in t.items()},
                "older_era": {k: v["older_era"] for k, v in t.items()}, "ablations": r["ablations"],
                "leakage_checks": [x for v in t.values() for x in v["leakage_checks"]]}

    def train(self) -> dict[str, Any]:
        try:
            return M.fit(self.store)
        except (B.BacktestError, C.CorpusError) as e:
            raise BackendError(str(e)) from e

    def _library(self) -> Any:
        """Task-family registry of the course; a course without generation settings has the default one."""
        from exampredict.coursemodel import exam as E
        try:
            return E.library(E.load_generation(self.store) if (self.store / "generation.yaml").is_file() else {})
        except E.ExamRefused as e:
            raise BackendError(str(e)) from e

    def records(self) -> dict[str, Any]:
        """Labelled papers, runs, task families and manifests for a database copy; no task text and no path."""
        import json

        c = C.load(self.store)
        items: dict[str, list[dict[str, Any]]] = {}
        for r in c.rows:
            items.setdefault(r["paper"], []).append({"task": r["task"], "part": r["sub"], "points": r["points"], "method": r["method"], "status": "proposed",
                                                     "topics": {"primary": r["primary"], "secondary": r["secondary"]}})
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.store / "backtests").glob("*/result.json"))]
        X = self._library()
        return {"corpus_id": c.corpus_id,
                "events": [{"key": k, "semester": p["semester"], "era": p["era"], "kind": p["kind"], "provenance": p["former_exam"],
                            "total_points": p["total_points"], "items": items[k]} for k, p in c.papers.items()],
                "runs": [{"run_id": r["run_id"], "kind": "evaluation", "corpus_id": r["corpus"]["corpus_id"], "status": r["status"], "result": r} for r in runs],
                "task_families": [{"name": n, "version": f.version, "level": f.level, "points": f.default_points, "methods": list(f.methods),
                                   "concepts": list(X.CONCEPTS[n])} for n, f in X.ALL.items()],
                "generations": [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.store / "exams").glob("*/manifest.json"))]}

    # requests -----------------------------------------------------------------------------
    def readiness(self, today: dt.date | None = None) -> list[dict[str, Any]]:
        t, today = self.target.data, today or dt.datetime.now().astimezone().date()

        def cond(name: str, ok: bool, detail: str) -> dict[str, Any]:
            return {"condition": name, "ok": bool(ok), "detail": detail}
        date = dt.date.fromisoformat(str(t["exam_date"])) if t.get("exam_date") else None
        auth = t.get("prediction_authorisation") or {}
        out = [cond("exam_not_held", date is not None and today < date, f"examination date {date}, today {today}"),
               cond("owner_authorisation", auth.get("by") == "owner" and bool(auth.get("date")),
                    f"owner authorisation for a prediction of this examination: {auth.get('date') or 'none'}")]
        try:
            r = B.latest_run(self.store)
            bad = [x["check"] for v in r["tables"].values() for x in v["leakage_checks"] if x["status"] != "pass"]
            out.append(cond("backtest", not bad, f"backtest {r['run_id']}, failed leakage checks: {bad or 'none'}"))
        except (B.BacktestError, C.CorpusError) as e:
            out.append(cond("backtest", False, str(e)))
        return out

    def predict(self, model: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
        """Point shares and occurrence of the selected methods, limited to the prediction scope (only behind the gate)."""
        if bad := [c for c in self.readiness() if not c["ok"]]:
            raise BackendError("prediction refused: " + "; ".join(c["detail"] for c in bad))
        if model.get("corpus_id") != C.load(self.store).corpus_id:
            raise BackendError("the model belongs to an earlier corpus; train again")
        keep = [u for u in model["shares"] if u in {*scope["topics"], *scope["preview_topics"]}]
        tot = sum(model["shares"][u] for u in keep)
        return {"target": self.target.target_id, "status": "PROVISIONAL", "method": model["method"], "method_kind": model["method_kind"],
                "scope": scope["label_de"], "scope_limitations": scope["limitations_de"],
                "note": "point shares are no probabilities; occurrence values are smoothed relative frequencies of past papers, not calibrated",
                "shares": {u: model["shares"][u] / tot for u in keep} if tot else {}, "omitted_share": round(1 - tot, 4),
                "occurrence": {u: model["occurrence"][u] for u in keep}, "structure": model["structure"]}

    def generation_preflight(self, scope: dict[str, Any]) -> dict[str, Any]:
        """What could be generated: task families per unit, gaps, and an in-memory plan. Creates no task and no file."""
        from exampredict.coursemodel import exam as E

        s = self._resolve(scope["request"])
        try:
            cfg = E.load_generation(self.store)
        except E.ExamRefused as e:
            raise BackendError(str(e)) from e
        X, units = self._library(), list(C.load(self.store).units)
        if errs := P.mapping_problems(cfg["unit_of_method"], units, X):
            raise BackendError("generation.yaml: " + "; ".join(errs[:5]))
        reg, prep = P.usable(s, cfg["unit_of_method"], X)
        fams = [{"family": n, "level": X.ALL[n].level, "points": X.ALL[n].default_points, "methods": list(X.ALL[n].methods),
                 "units": sorted({cfg["unit_of_method"][m] for m in X.ALL[n].methods}), "preparation": n in prep} for n in reg + prep]
        have = {u for f in fams for u in f["units"]}
        used = {c for n in reg + prep for c in X.CONCEPTS[n]}
        out: dict[str, Any] = {"scope": s.label_de, "limitations": list(s.limitations_de), "creates_exam": False, "task_families": fams,
                               "units_without_task_family": [u for u in (*s.topics, *s.preview_topics) if u not in have],
                               "concepts_without_task_family": sorted(s.concepts - used),
                               "needs_more_units": sorted(({"family": n, "missing_concepts": sorted(set(X.CONCEPTS[n]) - s.concepts)}
                                                           for n in X.ALL if n not in reg and n not in prep and set(X.CONCEPTS[n]) & s.concepts),
                                                          key=lambda f: (len(f["missing_concepts"]), f["family"])),
                               "levels": {f["level"]: 0 for f in fams}}
        for f in fams:
            out["levels"][f["level"]] += 1
        try:
            m = M.fit(self.store)
            plan = P.plan(s, m["expected_shares"], cfg["unit_of_method"], cfg["structure"], E.rng_for(0, "preflight"), lib=X)
            out |= {"feasible": True, "points": plan.points, "missing_points": plan.missing_points, "deviation": round(plan.tvd, 4)}
        except (P.PlanError, B.BacktestError) as e:
            out |= {"feasible": False, "reason": str(e)}
        return out


def _head(blob: bytes, pages: int = 2) -> str:
    """Text of the first pages, read in the bounded PDF process."""
    from exampredict.ingest import pdf_worker

    return " ".join(pdf_worker.shared().text(blob, pages))
