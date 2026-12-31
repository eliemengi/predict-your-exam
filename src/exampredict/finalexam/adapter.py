"""Mathematics 1 behind the generic backend (``config/courses/math1_hka.yaml``)."""
from __future__ import annotations

import datetime as dt
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml

from exampredict.backend.contracts import BackendError
from exampredict.backend.courses import Course
from exampredict.config import PROJECT_ROOT
from exampredict.finalexam import backtest as B
from exampredict.finalexam import corpus as C
from exampredict.finalexam import labels as L
from exampredict.finalexam import production as P
from exampredict.studyscope import ScopeError, ScopeRequest, latest_version, load_catalogue, resolve

# roles of the corpus -> roles of the generic inventory
ROLE = {"final_exam": "final_exam", "final_solution": "exam_solution", "midterm": "midterm", "midterm_solution": "exam_solution",
        "practice_exam": "practice_exam", "exercise": "exercise", "exercise_supplementary": "exercise_supplementary",
        "exercise_solution": "exercise_solution", "slides": "slides", "script": "script", "lecture_notes": "lecture_notes",
        "reference": "reference", "merged_container": "merged_container", "archive_exercise": "archive_material",
        "archive_exercise_solution": "archive_material", "archive_material": "archive_material"}
NAME = re.compile(r"mathe|math1|m1_|^\d+[_ ]|uebung|übung|klausur|midterm|woche|zusatz|probe|lgs|vektor|exam|predict|ss26|ws2",
                  re.IGNORECASE)


def _head_text(blob: bytes, pages: int = 2) -> str:
    """Text of the first pages, read in the bounded PDF process."""
    from exampredict.ingest import pdf_worker

    return " ".join(pdf_worker.shared().text(blob, pages))


class Math1Adapter:
    capabilities = frozenset({"materials", "evaluate", "train", "predict", "generate", "records"})

    def __init__(self, course: Course) -> None:
        self.course = course
        self.target = course.active_target
        if self.target is None:
            raise BackendError(f"{course.name}: no active target")

    # knowledge and scope ------------------------------------------------------------------
    def _catalogue(self) -> Any:
        return load_catalogue(latest_version(PROJECT_ROOT / self.target.data["scope"]["catalogue"]))

    def knowledge(self) -> dict[str, Any]:
        """The complete expected syllabus with three separate states per unit: published material (``published``),
        evidence of teaching (``taught``) and concepts without a unit (part of earlier finals, not taught so far)."""
        cat = self._catalogue()
        return {**cat.to_dict(), "concepts": [{"id": c.id, "name": c.name, "topic": c.topic, "unit": c.unit}
                                              for c in cat.concepts.values()]}

    def resolve_scope(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            return resolve(self._catalogue(), ScopeRequest.from_dict(request)).to_dict()
        except ScopeError as e:
            raise BackendError(str(e)) from e

    # materials ----------------------------------------------------------------------------
    def scan_options(self) -> dict[str, Any]:
        """The folders are private configuration (``scan.yaml`` in the store), never part of the source code."""
        cfg = self.course.store / "scan.yaml"
        if not cfg.is_file():
            raise BackendError("no scan.yaml with the material folders in the course store; name a folder explicitly")
        base = Path(yaml.safe_load(self._sources_file().read_text(encoding="utf-8"))["base"])
        rows = [((base / r["path"]).resolve(), r) for r in yaml.safe_load(cfg.read_text(encoding="utf-8"))["roots"]]
        shared = [root for root, r in rows if r.get("shared")]

        def select(loc: str) -> bool:                     # a shared folder also holds other modules and private files
            return not any(Path(loc).is_relative_to(s) for s in shared) or bool(NAME.search(re.split(r"[\\/]", loc)[-1]))
        return {"roots": [(root, int(r.get("depth", 12))) for root, r in rows], "generated": C.generated_hashes(),
                "select": select, "is_generated": lambda blob: C.is_generated("", _head_text(blob), set()) is not None}

    def _sources_file(self) -> Path:
        files = sorted(self.course.store.glob("sources_v*.yaml"), key=lambda p: int(p.stem.rsplit("_v", 1)[1]))
        if not files:
            raise BackendError("no sources file of the course")
        return files[-1]

    def materials_registered(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """New course material enters the next version of the declared sources. Examination papers do not: their event and
        era need a decision, so they are only reported."""
        path = self._sources_file()
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        have = {(s["path"], s.get("member")) for s in raw["sources"]}
        added, manual = [], []
        for d in documents:
            loc = (d.get("locations") or [None])[0]
            if d["role"] in ("final_exam", "midterm", "exam_solution"):
                manual.append(d["name"])
            elif loc and d["role"] in C.MATERIAL_ROLES + ("practice_exam", "archive_material", "reference", "merged_container"):
                file, _, member = loc.partition("!")
                key = (Path(file).as_posix(), member or None)
                if key not in have and (Path(file).relative_to(raw["base"]).as_posix() if Path(file).is_relative_to(raw["base"])
                                        else key[0], key[1]) not in have:
                    added.append({"path": key[0], **({"member": member} if member else {}), "role": d["role"],
                                  **{k: d[k] for k in ("unit", "week") if d.get(k)}})
        out: dict[str, Any] = {"sources_added": len(added), "needs_decision": manual, "sources_file": path.name}
        if added:
            v = int(path.stem.rsplit("_v", 1)[1]) + 1
            new = path.with_name(f"sources_v{v}.yaml")
            raw["sources"] += added
            raw["version"], raw["note"] = v, f"{path.name} plus {len(added)} registered document(s)"
            with new.open("x", encoding="utf-8") as fh:
                fh.write(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, width=140))
            out |= {"sources_file": new.name, "next_step": "exampredict final intake"}
        return out

    def initial_documents(self, corpus: dict[str, Any]) -> list[dict[str, Any]]:
        """The declared documents of a corpus as inventory entries (first registration)."""
        out: dict[str, dict[str, Any]] = {}
        for d in corpus["documents"]:
            role = "synthetic_exam" if d["status"] == "excluded" else ROLE[d["role"]]
            ev = next((e for e in corpus["events"] if e["event"] == d["event"]), None)
            out.setdefault(d["sha256"], {"sha256": d["sha256"], "name": unicodedata.normalize("NFC", d["name"]), "role": role,
                                         "pages": d["pages"], "unit": d["unit"], "week": d["week"],
                                         "semester": ev["semester"] if ev else None,
                                         "note": d["reason"] if d["status"] in ("unreadable", "excluded") else None})
        return list(out.values())

    # models -------------------------------------------------------------------------------
    def evaluate(self) -> dict[str, Any]:
        r, path = B.run(C.load_corpus(L.load_proposals()["corpus_id"], self.course.store), self.course.store)
        return {"run_id": r["run_id"], "status": r["status"], "selection": r["selection"]["chosen"],
                "occurrence_selection": r["occurrence_selection"]["chosen"], "development": r["development"],
                "temporal_test": r["temporal_test"], "legacy_check": r["legacy_check"], "leakage_checks": r["leakage_checks"],
                "file": path.name}

    def train(self) -> dict[str, Any]:
        return P.fit(P.latest_backtest(self.course.store), self.course.store)

    def records(self) -> dict[str, Any]:
        """Final examinations with proposed labels, evaluation runs and manifests for a database copy; no task text, no path."""
        import json

        lab = L.load_proposals()
        c, store = C.load_corpus(lab["corpus_id"], self.course.store), self.course.store
        events = []
        for e in c["events"]:
            top, late = lab["events"].get(e["event"], {}), lab["evidence_events"].get(e["event"], {})
            items = [{"task": i["task"], "part": i["ref"], "points": i["points"], "method": None, "status": "proposed" if i["ref"] in top or i["ref"] in late else "needs_review",
                      "topics": {"weights": top.get(i["ref"]), "evidence_only": late.get(i["ref"])}} for i in e["items"]]
            pts = [i["points"] for i in e["items"] if i["points"] is not None and not i["bonus"]]
            events.append({"key": e["event"], "semester": e["semester"], "era": e["era"], "kind": e["kind"], "provenance": None,
                           "total_points": sum(pts) if pts else None, "items": items})
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((store / "backtests").glob("*/result.json"))]
        return {"corpus_id": lab["corpus_id"], "events": events,
                "runs": [{"run_id": r["run_id"], "kind": "evaluation", "corpus_id": r.get("corpus_id"), "status": r["status"], "result": r} for r in runs]}

    # requests -----------------------------------------------------------------------------
    def readiness(self, today: dt.date | None = None) -> list[dict[str, Any]]:
        t, today = self.target.data, today or dt.datetime.now().astimezone().date()

        def cond(name: str, ok: bool, detail: str) -> dict[str, Any]:
            return {"condition": name, "ok": bool(ok), "detail": detail}
        date = dt.date.fromisoformat(str(t["exam_date"])) if t.get("exam_date") else None
        auth = t.get("prediction_authorisation") or {}
        out = [cond("exam_not_held", date is not None and today < date, f"examination date {date}, today {today}"),
               cond("owner_authorisation", auth.get("by") == "owner" and bool(auth.get("date")),
                    "owner authorisation for a prediction of this examination: " + (str(auth.get("date")) if auth else "none"))]
        try:
            bt = P.latest_backtest(self.course.store)
            bad = [c["check"] for c in bt["leakage_checks"] if c["status"] != "pass"]
            out.append(cond("backtest", not bad, f"backtest {bt['run_id']}, failed leakage checks: {bad or 'none'}"))
        except (B.BacktestError, L.LabelError) as e:
            out.append(cond("backtest", False, str(e)))
        return out

    def predict(self, model: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
        """Point shares of the selected method, limited to the prediction scope (called only behind the gate)."""
        bad = [c for c in self.readiness() if not c["ok"]]
        if bad:                                           # also holds when somebody calls the adapter directly
            raise BackendError("prediction refused: " + "; ".join(c["detail"] for c in bad))
        keep = [u for u in model["shares"] if u in {*scope["topics"], *scope["preview_topics"]}]
        tot = sum(model["shares"][u] for u in keep)
        return {"target": self.target.target_id, "status": "PROVISIONAL", "method": model["method"],
                "method_kind": model["method_kind"], "scope": scope["label_de"], "scope_limitations": scope["limitations_de"],
                "note": "point shares, not probabilities", "shares": {u: model["shares"][u] / tot for u in keep} if tot else {},
                "omitted_share": round(1 - tot, 4), "structure": model["structure"]}

    def generation_preflight(self, scope: dict[str, Any]) -> dict[str, Any]:
        from exampredict.generator.final import build, planner
        from exampredict.generator.final.core import GenerationError

        s = resolve(self._catalogue(), ScopeRequest.from_dict(scope["request"]))
        cfg, _ = planner.load_config()
        forms, preview = planner.usable_forms(s)
        out: dict[str, Any] = {"scope": s.label_de, "limitations": list(s.limitations_de), "creates_exam": False,
                               "task_forms": [{"form": f.id, "points": f.points, "topics": f.units, "minutes": f.minutes,
                                               "preparation": f.id in preview} for f in forms]}
        try:
            shares = build.historical_profile(cfg, self.course.store)["shares"]
            p = planner.plan(s, shares, cfg, random.Random(0))
            out |= {"feasible": True, "points": p.points, "best_deviation": round(p.best_tvd, 4),
                    "topics_without_task_form": list(p.uncovered)}
        except GenerationError as e:
            out |= {"feasible": False, "reason": str(e)}
        return out
