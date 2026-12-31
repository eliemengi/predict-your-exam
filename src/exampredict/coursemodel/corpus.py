"""Labelled past papers of a course from its private store (``<store>/corpus/v<N>/``).

``papers.json``            order, printed points per task, era, provenance and sources of every paper
``segmentation.tsv``       one row per graded subtask (format of ``exampredict.course.history``)
``duplicates.json``        repeated tasks between papers
``units.yaml``             modelling units: which topics and methods belong together
``teaching_evidence.json`` dated exercise tasks and script sections (optional)
``comparison.json``        papers of other lecturers, points per task and unit (optional, never part of the main corpus)
``manifest.json``          hash of every file; a changed file is refused

Labels are proposals. A paper is one examination event: solutions, scans and merged copies are listed inside the paper
and never become a second one."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.course import history as H
from exampredict.finalexam.evidence import SheetTask

FILES = ("papers.json", "segmentation.tsv", "duplicates.json", "units.yaml")
FORMER_EXAM = ("documented", "claimed_by_archive", "unresolved", "no")


class CorpusError(ValueError):
    pass


@dataclass(frozen=True)
class Corpus:
    corpus_id: str
    version: int
    papers: dict[str, dict[str, Any]]           # chronological
    rows: list[dict[str, Any]]
    duplicates: list[dict[str, Any]]
    units: dict[str, dict[str, Any]]
    evidence: list[dict[str, Any]]
    comparison: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def order(self) -> list[str]:
        return list(self.papers)

    @property
    def era_of(self) -> dict[str, str]:
        return {k: p["era"] for k, p in self.papers.items()}

    @property
    def current_era(self) -> str:
        return self.papers[self.order[-1]]["era"]

    def date(self, paper: str) -> dt.date:
        return dt.date.fromisoformat(self.papers[paper]["sort_date"])

    def unit_of(self, row: dict[str, Any]) -> str:
        for u, d in self.units.items():
            if row["method"] in (d.get("methods") or ()):
                return u
        for u, d in self.units.items():
            if row["primary"] in d["topics"]:
                return u
        raise CorpusError(f"{row['paper']} {row['task']}{row['sub']}: topic {row['primary']} belongs to no unit")

    def label_of(self, kind: str) -> Any:
        if kind == "unit":
            return self.unit_of
        if kind == "method":
            return lambda r: r["method"]
        raise CorpusError(f"unknown label kind {kind!r}")

    def reused(self) -> dict[str, set[str]]:
        """Tasks per paper that repeat a task of an earlier paper."""
        n = H.novelty(self.order, {k: p["task_points"] for k, p in self.papers.items()}, self.duplicates)
        return {k: set(v["reused_tasks"]) for k, v in n["per_paper"].items()}

    def repeated_pairs(self) -> list[tuple[str, str, str, str, str]]:
        """(later paper, task, earlier paper, task, kind)"""
        pos, out = {k: i for i, k in enumerate(self.order)}, []
        for d in self.duplicates:
            (pa, ta), (pb, tb) = sorted((d["a"], d["b"]), key=lambda x: pos[x[0]])
            if pa != pb and d["kind"] in ("identical", "near"):
                out.append((pb, tb, pa, ta, d["kind"]))
        return out

    def task_points(self, kind: str) -> dict[str, dict[str, dict[str, float]]]:
        """paper -> task -> label -> points"""
        lab, out = self.label_of(kind), {}
        for r in self.rows:
            t = out.setdefault(r["paper"], {}).setdefault(r["task"], {})
            t[lab(r)] = t.get(lab(r), 0.0) + r["points"]
        return out

    def other_lecturer(self) -> list[ExamLabels]:
        """Comparison papers as labels over the units of the course. Points outside these units are left out; a paper that
        never touches them is no observation."""
        out = []
        for k, p in self.comparison.items():
            mass = dict.fromkeys(self.units, 0.0)
            for t in p["tasks"]:
                if t["unit"] is not None:
                    mass[t["unit"]] += t["points"]
            if tot := sum(mass.values()):
                out.append(ExamLabels(k, dt.date.fromisoformat(p["sort_date"]), p["semester"], "unknown",
                                      {u: float(v > 0) for u, v in mass.items()}, {u: v / tot for u, v in mass.items()}))
        return sorted(out, key=lambda e: e.exam_date)

    def teaching(self, source: str) -> list[SheetTask]:
        """One entry per exercise task or script page, with the date from which it was available."""
        return [SheetTask(dt.date.fromisoformat(e["dated"]), source, e["ref"], e["unit"])
                for e in self.evidence if e["source"] == source for _ in range(int(e["weight"]))]


def _term(paper: dict[str, Any]) -> str:
    """Printed semester; without one, the semester that contains the ordering date (used for ordering only)."""
    if paper.get("semester"):
        return paper["semester"]
    d = dt.date.fromisoformat(paper["sort_date"])
    if 4 <= d.month <= 9:
        return f"SS{d.year}"
    y = d.year if d.month >= 10 else d.year - 1
    return f"WS{y}/{(y + 1) % 100:02d}"


def latest(store: Path) -> int:
    vs = [int(p.name[1:]) for p in (store / "corpus").glob("v*") if p.is_dir() and p.name[1:].isdigit()]
    if not vs:
        raise CorpusError("the course store contains no corpus")
    return max(vs)


def load(store: Path, version: int | None = None) -> Corpus:
    v = version or latest(store)
    d = store / "corpus" / f"v{v}"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if missing := [f for f in FILES if f not in man["files"]]:
        raise CorpusError(f"corpus v{v}: missing files {missing}")
    blob = {}
    for name, sha in man["files"].items():
        if Path(name).name != name:
            raise CorpusError(f"corpus v{v}: invalid file name {name!r}")
        blob[name] = (d / name).read_bytes()
        if hashlib.sha256(blob[name]).hexdigest() != sha:
            raise CorpusError(f"corpus v{v}: {name} was changed after it had been frozen")
    papers = json.loads(blob["papers.json"])["papers"]
    papers = dict(sorted(papers.items(), key=lambda kv: kv[1]["order"]))
    ev = json.loads(blob["teaching_evidence.json"])["items"] if "teaching_evidence.json" in blob else []
    comp = json.loads(blob["comparison.json"])["papers"] if "comparison.json" in blob else {}
    c = Corpus(man["corpus_id"], v, papers, H.parse_segmentation(blob["segmentation.tsv"].decode("utf-8")),
               json.loads(blob["duplicates.json"])["pairs"], yaml.safe_load(blob["units.yaml"])["units"], ev, comp)
    if errs := check(c):
        raise CorpusError(f"corpus v{v}: " + "; ".join(errs[:5]))
    return c


def check(c: Corpus) -> list[str]:
    errs = H.validate(c.rows, c.papers)
    dates = [c.date(p) for p in c.order]
    if dates != sorted(dates) or len(set(dates)) != len(dates):
        errs.append("the ordering dates of the papers are not strictly increasing")
    seen: dict[str, str] = {}
    for k, p in c.papers.items():
        if p["former_exam"] not in FORMER_EXAM:
            errs.append(f"{k}: unknown provenance {p['former_exam']!r}")
        for s in (p["sha256"], *(x["sha256"] for x in p.get("copies") or [] if isinstance(x, dict))):
            if seen.setdefault(s, k) != k:                    # one document must not stand for two examinations
                errs.append(f"{k}: the same document already belongs to {seen[s]}")
    for k, p in c.comparison.items():
        if k in c.papers or seen.setdefault(p["sha256"], k) != k:
            errs.append(f"{k}: a comparison paper is also a paper of the course")
        errs += [f"{k} task {t['task']}: unknown unit {t['unit']}" for t in p["tasks"] if t["unit"] is not None and t["unit"] not in c.units]
    tasks = {(r["paper"], r["task"]) for r in c.rows}
    errs += [f"duplicate names an unknown task {t}" for d in c.duplicates for t in (d["a"], d["b"]) if tuple(t) not in tasks]
    for r in c.rows:
        try:
            c.unit_of(r)
        except CorpusError as e:
            errs.append(str(e))
    errs += [f"teaching evidence names an unknown unit {e['unit']}" for e in c.evidence if e["unit"] not in c.units]
    return errs


def label_table(c: Corpus, kind: str = "unit", novel_only: bool = False, papers: list[str] | None = None) -> LabelTable:
    """Point shares and occurrence per paper. ``novel_only`` leaves repeated tasks out (each task counts once)."""
    lab, reused = c.label_of(kind), c.reused() if novel_only else {}
    units = list(c.units) if kind == "unit" else sorted({r["method"] for r in c.rows})
    exams = []
    for k in papers or c.order:
        mass = dict.fromkeys(units, 0.0)
        for r in c.rows:
            if r["paper"] == k and r["task"] not in reused.get(k, ()):
                mass[lab(r)] += r["points"]
        tot = sum(mass.values())
        if tot:                                               # nothing new in the paper: no observation, not a zero
            exams.append(ExamLabels(k, c.date(k), _term(c.papers[k]), "unknown", {u: float(v > 0) for u, v in mass.items()},
                                    {u: v / tot for u, v in mass.items()}))
    return LabelTable(kind, units, exams)


def summary(c: Corpus) -> dict[str, Any]:
    n = H.novelty(c.order, {k: p["task_points"] for k, p in c.papers.items()}, c.duplicates)
    prov: dict[str, int] = {}
    for p in c.papers.values():
        prov[p["former_exam"]] = prov.get(p["former_exam"], 0) + 1
    cur = [k for k in c.order if c.era_of[k] == c.current_era]
    return {"corpus_id": c.corpus_id, "papers": len(c.papers), "subtasks": len(c.rows),
            "tasks": sum(len(p["task_points"]) for p in c.papers.values()), "former_exam": prov,
            "papers_current_era": len(cur), "effective_papers": round(n["n_eff_novelty"], 2),
            "effective_papers_current_era": round(sum(n["per_paper"][k]["novelty"] for k in cur), 2),
            "novelty": {k: round(v["novelty"], 3) for k, v in n["per_paper"].items()}}
