"""Resumable course-intake runs with content-addressed step artifacts.

A run walks the steps in order. Each step's output is stored once under
``artifacts/<step>/<sha256 of its semantic content>.json``; the run manifest records input and
output hashes. A rerun on unchanged inputs reproduces the same hashes (idempotent); changed
inputs change the hashes of every dependent step (invalidation). Completed runs are never
modified. A run that stops early is ``partial`` and can be resumed while its inputs are unchanged.
"""
from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Any, Callable

from exampredict.course import ENGINE_VERSION, ids
from exampredict.course import classify as classify_mod
from exampredict.course import evidence as evidence_mod
from exampredict.course import notes as notes_mod
from exampredict.course import regime as regime_mod
from exampredict.course import relations as relations_mod
from exampredict.course import segment as segment_mod
from exampredict.course import solutions as solutions_mod
from exampredict.course import structure as structure_mod
from exampredict.course import taxonomy as taxonomy_mod
from exampredict.course.contracts import SCHEMA, ContractError, IntakeDeclaration, check_schema, parse_declaration
from exampredict.course.extract import EXTRACTOR_VERSION, cache_path, get_extraction
from exampredict.course.intake import inventory, load_sources, source_path
from exampredict.course.registry import CourseContext
from exampredict.course.store import StoreError, Workspace, semantic_hash, sha256_file, utcnow

STEPS = ("inventory", "extract", "classify", "structure", "segment", "solutions", "relations", "notes",
         "taxonomy", "evidence", "regime")
DEPENDS = {"inventory": (), "extract": ("inventory",), "classify": ("inventory", "extract"),
           "structure": ("classify", "extract"), "segment": ("classify", "extract"), "solutions": ("segment",),
           "relations": ("inventory", "classify", "segment", "solutions"),
           "notes": ("classify", "extract", "segment", "structure"),
           "taxonomy": ("structure", "segment"), "evidence": ("taxonomy", "notes", "solutions", "structure", "segment"),
           "regime": ("classify", "relations")}
TASK_KINDS = ("exercise_sheet", "exercise_solution", "practice_exam", "authentic_exam", "exam_solution")
_DECL = re.compile(r"^declaration_v(\d+)\.yaml$")


class RunError(StoreError):
    pass


# --------------------------------------------------------------------------- declaration & confirmations
def declare(ctx: CourseContext, raw_bytes: bytes) -> dict[str, Any]:
    """Store a new immutable declaration version if the content changed."""
    import yaml

    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    decl = parse_declaration(raw)
    ctx.ws.guard_inputs(list(decl.root_paths().values()))
    with ctx.ws.lock(f"course-{ctx.course_id}", "declare"):
        m = ctx.manifest()
        cur = m.get("declaration") or {}
        new_sha = semantic_hash(raw)
        if cur.get("semantic_sha256") == new_sha:
            return cur
        d = ctx.sub("intake")
        n = 1 + max((int(x.group(1)) for x in (_DECL.match(p.name) for p in (d.iterdir() if d.exists() else []))
                     if x), default=0)
        name = f"declaration_v{n}.yaml"
        ctx.ws.write_immutable(ctx.sub("intake", name), raw_bytes)
        m["declaration"] = {"file": name, "semantic_sha256": new_sha, "declared_at": utcnow()}
        ctx.save_manifest(m)
        return m["declaration"]


def load_declaration(ctx: CourseContext) -> tuple[IntakeDeclaration, str]:
    m = ctx.manifest()
    d = m.get("declaration")
    if not d:
        raise RunError("no intake declaration; run `intake declare` first")
    raw = Workspace.read_yaml(ctx.sub("intake", d["file"]))
    return parse_declaration(raw), d["semantic_sha256"]


def load_confirmations(ctx: CourseContext) -> dict[str, Any]:
    p = ctx.sub("confirmations.json")
    return Workspace.read_json(p) if p.exists() else {"sources": {}}


def confirm_source(ctx: CourseContext, source_id: str, kind: str, exam_provenance: str | None, note: str) -> None:
    """Owner confirmation of one source's kind (and exam provenance). Recorded with time; for the owner only."""
    from exampredict.course.contracts import DECLARED_KINDS, EXAM_PROVENANCE

    ids.check(source_id, "source")
    if kind not in DECLARED_KINDS or kind == "unsorted":
        raise ContractError(f"invalid kind {kind!r}")
    if exam_provenance is not None and exam_provenance not in EXAM_PROVENANCE:
        raise ContractError(f"invalid exam provenance {exam_provenance!r}")
    with ctx.ws.lock(f"course-{ctx.course_id}", "confirm"):
        c = load_confirmations(ctx)
        c["sources"][source_id] = {"kind": kind, "exam_provenance": exam_provenance, "note": note,
                                   "confirmed_at": utcnow(), "by": "owner"}
        ctx.ws.write_json(ctx.sub("confirmations.json"), c)


def cached_extraction(ctx: CourseContext, sha: str) -> dict[str, Any]:
    p = cache_path(ctx, sha)
    if not p.exists():
        raise RunError(f"extraction cache missing for {sha[:12]}; rerun the extract step")
    return Workspace.read_json(p)


# --------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, ctx: CourseContext):
        self.ctx = ctx
        self.data: dict[str, Any] = {}
        self.hashes: dict[str, str] = {}
        self.meta: dict[str, Any] = {}

    def _artifact(self, step: str, h: str) -> Path:
        return self.ctx.sub("artifacts", step, f"{h}.json")

    def _store(self, step: str, data: Any) -> str:
        h = semantic_hash(data)
        self.ctx.ws.write_immutable_json(self._artifact(step, h), {"step": step, "data": data})
        return h

    def _load(self, step: str, h: str) -> Any:
        return Workspace.read_json(self._artifact(step, h))["data"]

    def _input_hash(self, step: str, extra: dict[str, Any]) -> str:
        return semantic_hash({"step": step, "engine": ENGINE_VERSION,
                              "upstream": {d: self.hashes[d] for d in DEPENDS[step]}, "extra": extra})

    def run(self, resume: str | None = None, stop_after: str | None = None) -> dict[str, Any]:
        ctx = self.ctx
        with ctx.ws.lock(f"course-{ctx.course_id}", "intake run"):
            decl, decl_sha = load_declaration(ctx)
            self.decl = decl
            if resume:
                ids.check(resume, "run")
                run = Workspace.read_json(ctx.sub("runs", resume, "run.json"))
                check_schema(run, "run")
                if run["state"] == "complete":
                    raise RunError(f"{resume} is complete; completed runs are never modified")
                if run["declaration_sha256"] != decl_sha:
                    raise RunError("the declaration changed since this run started; start a new run")
            else:
                name, ver = SCHEMA["run"]
                run = {"schema": name, "version": ver, "run_id": ids.new_id("run"), "state": "draft",
                       "engine_version": ENGINE_VERSION, "declaration_sha256": decl_sha, "started_at": utcnow(),
                       "finished_at": None, "steps": {}, "meta": {}, "error": None}
            rdir = ctx.sub("runs", run["run_id"])
            self._save_run(run)
            try:
                for step in STEPS:
                    extra = self._extra(step)
                    if step == "inventory":
                        data, meta = self._inventory(run["run_id"])
                        h = self._store(step, data)
                        rec = run["steps"].get("inventory")
                        if resume and rec and rec.get("output_hash") and rec["output_hash"] != h:
                            raise RunError("source files changed since this run started; start a new run")
                        self.data[step], self.hashes[step] = data, h
                        run["steps"][step] = {"status": "complete", "input_hash": self._input_hash(step, extra),
                                              "output_hash": h}
                        run["meta"]["inventory"] = meta
                    else:
                        ih = self._input_hash(step, extra)
                        rec = run["steps"].get(step)
                        if rec and rec.get("status") == "complete" and rec.get("input_hash") == ih and \
                                self._artifact(step, rec["output_hash"]).exists():
                            self.data[step], self.hashes[step] = self._load(step, rec["output_hash"]), rec["output_hash"]
                            rec["reused"] = True
                        else:
                            data = getattr(self, f"_{step}")()
                            h = self._store(step, data)
                            self.data[step], self.hashes[step] = data, h
                            run["steps"][step] = {"status": "complete", "input_hash": ih, "output_hash": h}
                    run["state"] = "partial"
                    self._save_run(run)
                    if stop_after == step and step != STEPS[-1]:
                        return run
                run["state"] = "complete"
                run["finished_at"] = utcnow()
                run["result_hash"] = semantic_hash({s: run["steps"][s]["output_hash"] for s in STEPS})
                self._save_run(run)
                ctx.ws.write_immutable_json(rdir / "complete.json", {"run_id": run["run_id"],
                                                                      "result_hash": run["result_hash"]})
                m = ctx.manifest()
                m["latest_complete_run"] = run["run_id"]
                ctx.save_manifest(m)
                return run
            except Exception as exc:
                run["state"] = "failed"
                run["error"] = {"type": type(exc).__name__, "message": str(exc)[:500],
                                "trace": traceback.format_exc(limit=3)[-1500:]}
                self._save_run(run)
                raise

    def _save_run(self, run: dict[str, Any]) -> None:
        if (self.ctx.sub("runs", run["run_id"], "complete.json")).exists():
            raise RunError("completed runs are never modified")
        self.ctx.ws.write_json(self.ctx.sub("runs", run["run_id"], "run.json"), run)

    # ---------------------------------------------------------------- step inputs that are not upstream steps
    def _extra(self, step: str) -> dict[str, Any]:
        ctx = self.ctx
        if step == "extract":
            return {"extractor": EXTRACTOR_VERSION}
        if step == "classify":
            c = load_confirmations(ctx)
            return {"confirmations": {k: {kk: v[kk] for kk in ("kind", "exam_provenance")}
                                      for k, v in c["sources"].items()}}
        if step == "structure":
            return {"designations": ctx.manifest()["designations"]}
        if step in ("notes", "taxonomy", "evidence"):
            _, tax_sha = taxonomy_mod.latest_proposal(ctx)
            _, tt_sha = taxonomy_mod.latest_task_topics(ctx)
            out: dict[str, Any] = {"taxonomy": tax_sha, "task_topics": tt_sha}
            if step in ("notes", "evidence"):
                d = ctx.sub("notes", "extractions")
                out["note_extractions"] = {p.stem: sha256_file(p) for p in sorted(d.glob("src_*.yaml"))} \
                    if d.exists() else {}
                out["order"] = self.decl.order
            return out
        if step == "regime":
            return {"declared_absent": sorted(self.decl.declared_absent)}
        return {}

    # ---------------------------------------------------------------- steps
    def _inventory(self, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        summary = inventory(self.ctx, self.decl, run_id)
        src = load_sources(self.ctx)
        data = {"sources": {sid: {"sha256": src[sid]["sha256"], "file_name": src[sid]["file_name"],
                                  "size": src[sid]["size"], "declared_kind": src[sid].get("declared_kind"),
                                  "statements": [{k: v for k, v in s.items() if k != "matched_by"}
                                                 for s in src[sid].get("statements") or []],
                                  "supported": src[sid].get("supported", False)}
                            for sid in summary["sources"]},
                "missing": summary["missing"], "identical_content_groups": summary["identical_content_groups"]}
        meta = {"events": summary["events"], "skipped": summary["skipped"], "total_bytes": summary["total_bytes"]}
        return data, meta

    def _sources(self) -> dict[str, dict[str, Any]]:
        return self.data["inventory"]["sources"]

    def _extract(self) -> dict[str, Any]:
        out = {}
        srcs = load_sources(self.ctx)
        for sid, s in sorted(self._sources().items()):
            if not s["supported"]:
                out[sid] = {"readable": False, "reason": "unsupported_type"}
                continue
            ex = get_extraction(self.ctx, source_path(self.decl, srcs[sid]), s["sha256"])
            if not ex.get("readable"):
                out[sid] = {"readable": False, "reason": ex.get("reason")}
                continue
            out[sid] = {"readable": True, "page_count": ex["page_count"], "layers": ex["summary"]["layers"],
                        "text_layer_chars": ex["summary"]["text_layer_chars"],
                        "garbled_pages": len(ex["summary"]["garbled_pages"]),
                        "security_risky": ex["security"]["risky"],
                        "security_findings": ex["security"]["findings"],
                        "mupdf_warnings": len(ex.get("mupdf_warnings") or []),
                        "metadata": ex["metadata"]}
        return out

    def _ex(self, sid: str) -> dict[str, Any]:
        return cached_extraction(self.ctx, self._sources()[sid]["sha256"])

    def _classify(self) -> dict[str, Any]:
        conf = load_confirmations(self.ctx)["sources"]
        out = {}
        for sid, s in sorted(self._sources().items()):
            exs = self.data["extract"][sid]
            if not exs.get("readable"):
                det = {"detected_kind": "unknown", "confidence": "none",
                       "reasons": [f"not readable: {exs.get('reason')}"], "signals": {}}
            else:
                det = classify_mod.detect(self._ex(sid))
            r = classify_mod.resolve(s, det, conf.get(sid))
            if exs.get("security_risky"):
                r["flags"].append({"flag": "security_findings", "impact": "high",
                                   "detail": "active PDF content found; not processed further"})
                r["effective_kind"] = "rejected"
            if not exs.get("readable"):
                r["flags"].append({"flag": "unreadable", "impact": "medium", "detail": str(exs.get("reason"))})
            r["signals"] = det.get("signals", {})
            out[sid] = r
        return out

    def _kind(self, sid: str) -> str:
        return self.data["classify"][sid]["effective_kind"]

    def _structure(self) -> dict[str, Any]:
        des = self.ctx.manifest()["designations"]
        out = {}
        for sid in sorted(self._sources()):
            if self._kind(sid) in ("script", "lecture_slides") and self.data["extract"][sid].get("readable"):
                pages = self._ex(sid)["pages"]
                st = structure_mod.analyse(pages, des)
                first = min((s["pdf_page"] for s in st["sections"] if s["pdf_page"]), default=None)
                st["exam_statements"] = structure_mod.exam_statements(pages, first)
                out[sid] = st
        return out

    def _segment(self) -> dict[str, Any]:
        out = {}
        for sid, s in sorted(self._sources().items()):
            if self._kind(sid) in TASK_KINDS and self.data["extract"][sid].get("readable"):
                out[sid] = segment_mod.segment(self._ex(sid), s["file_name"],
                                               numbered_series=self._kind(sid) in ("exercise_sheet", "exercise_solution"))
        return out

    def _solutions(self) -> dict[str, Any]:
        segs = self.data["segment"]
        sheets = {k: v for k, v in segs.items() if self._kind(k) == "exercise_sheet"}
        sols = {k: v for k, v in segs.items() if self._kind(k) == "exercise_solution"}
        texts = {k: "\n".join(p["text"] for p in self._ex(k)["pages"]) for k in [*sheets, *sols]}
        return solutions_mod.link(sheets, sols, texts)

    def _relations(self) -> dict[str, Any]:
        return relations_mod.build(self.ctx.course_id, self.data["classify"], self.data["segment"],
                                   self.data["solutions"], self.data["inventory"]["identical_content_groups"])

    # helpers shared by notes / taxonomy / evidence
    def exercise_refs(self) -> set[str]:
        refs = set()
        for sid, seg in self.data["segment"].items():
            if self._kind(sid) == "exercise_sheet" and seg["container_number"]["value"] is not None:
                for t in seg["tasks"]:
                    refs.add(f"sheet:{seg['container_number']['value']}.{t['number']}")
        return refs

    def task_refs(self) -> dict[str, str]:
        """All task refs -> kind (exercise|practice|other). Sheets by number, other documents by fragment id.
        Solutions are derived material: they inherit the topics of their linked sheet and get no ref."""
        out = {}
        for sid, seg in self.data["segment"].items():
            k = self._kind(sid)
            if k in ("exercise_solution", "exam_solution"):
                continue
            for t in seg["tasks"]:
                if k == "exercise_sheet" and seg["container_number"]["value"] is not None:
                    out[f"sheet:{seg['container_number']['value']}.{t['number']}"] = "exercise"
                else:
                    out[f"{sid}.t{t['number']}"] = "practice" if k == "practice_exam" else "other"
        return out

    def script_sections(self) -> dict[str, dict[str, Any]]:
        out = {}
        for st in self.data["structure"].values():
            for s in st["sections"]:
                if s["number"]:
                    out[str(s["number"])] = s
        return out

    def script_statements(self) -> set[str]:
        return {lab for st in self.data["structure"].values() for lab in st.get("statement_labels") or {}}

    def _notes(self) -> dict[str, Any]:
        tax, _ = taxonomy_mod.latest_proposal(self.ctx)
        topics = {t["code"] for t in tax["topics"]} if tax else None
        docs = {}
        ids_all = set(self._sources())
        for sid, s in sorted(self._sources().items()):
            if self._kind(sid) != "lecture_notes" or not self.data["extract"][sid].get("readable"):
                continue
            ex = self._ex(sid)
            scan = [{"page": p["page"], "layer": p["layer"], "ink": p["ink"],
                     "blank_candidate": p["layer"] == "blank"} for p in ex["pages"]]
            raw = notes_mod.load(self.ctx, sid)
            errs = notes_mod.validate(raw, source_sha256=s["sha256"], scan_pages=scan, topics=topics,
                                      exercise_refs=self.exercise_refs(),
                                      script_sections=set(self.script_sections()) or None,
                                      script_statements=self.script_statements() or None,
                                      source_ids=ids_all) if raw else []
            docs[sid] = {"file_name": s["file_name"], "pages": len(scan),
                         "layers": {k: sum(1 for p in scan if p["layer"] == k) for k in sorted({p["layer"] for p in scan})},
                         "coverage": notes_mod.coverage(raw, scan), "errors": errs,
                         "extraction_present": raw is not None,
                         "page_status": {str(p["page"]): p["status"] for p in raw["pages"]} if raw else {},
                         "relations": [{k: r.get(k) for k in ("rel", "other")}
                                       for r in (raw or {}).get("document", {}).get("relations") or []],
                         "photos": notes_mod.photo_counts(raw), "review_items": notes_mod.review_items(raw)}
        return {"documents": docs, "order": self._order_report(docs),
                "totals": {"documents": len(docs), "pages": sum(d["pages"] for d in docs.values()),
                           "pages_done": sum(d["coverage"]["done"] for d in docs.values()),
                           "documents_complete": sum(1 for d in docs.values() if d["coverage"]["complete"]),
                           "items": sum(d["coverage"]["items"] for d in docs.values()),
                           "documents_with_errors": sum(1 for d in docs.values() if d["errors"])}}

    def _order_report(self, docs: dict[str, Any]) -> dict[str, Any]:
        from exampredict.course.store import nfc

        by_name = {nfc(d["file_name"]): sid for sid, d in docs.items()}
        out: dict[str, Any] = {"declared": [], "unmatched_names": [], "not_in_sequence": []}
        for o in self.decl.order:
            seq = [by_name.get(nfc(n)) for n in o["sequence"]]
            out["declared"].append({"provenance": o["provenance"], "sequence": [s for s in seq if s]})
            out["unmatched_names"] += [n for n, s in zip(o["sequence"], seq) if s is None]
            out["not_in_sequence"] += sorted(set(docs) - {s for s in seq if s})
        tails: dict[str, list[str]] = {}
        for sid, d in docs.items():
            nums = re.findall(r"\d+", d["file_name"].rsplit(".", 1)[0])
            if nums:
                tails.setdefault(nums[-1], []).append(sid)
        out["shared_trailing_number"] = sorted(sorted(v) for v in tails.values() if len(v) > 1)
        # descriptive check: first script section referenced per document along the declared order
        firsts = {}
        for sid in docs:
            raw = notes_mod.load(self.ctx, sid)
            refs = [r for it in (raw or {}).get("items") or [] for r in it.get("script_refs") or []]
            if refs:
                firsts[sid] = min(refs, key=segment_mod.natural_key)
        inversions = []
        for o in out["declared"]:
            seq = [s for s in o["sequence"] if s in firsts]
            for a, b in zip(seq, seq[1:]):
                if segment_mod.natural_key(firsts[a]) > segment_mod.natural_key(firsts[b]):
                    inversions.append({"earlier": a, "later": b, "first_section_earlier": firsts[a],
                                       "first_section_later": firsts[b]})
        out["section_order_inversions"] = inversions
        return out

    def _taxonomy(self) -> dict[str, Any]:
        from exampredict.capabilities import all_ids, map_task_types

        tax, tax_sha = taxonomy_mod.latest_proposal(self.ctx)
        if tax is None:
            return {"present": False}
        secs = set(self.script_sections())
        errs = taxonomy_mod.validate(tax, secs or None, all_ids())
        tt, tt_sha = taxonomy_mod.latest_task_topics(self.ctx)
        refs = self.task_refs()
        tt_errs = taxonomy_mod.validate_task_topics(tt, tax, set(refs)) if tt else ["no task-topic proposal"]
        mapped = {it["ref"] for it in (tt or {}).get("items") or []}
        export = taxonomy_mod.export_annotation_shape(tax)
        import yaml

        from exampredict.annotation import load_taxonomy

        exp_name = f"annotation_shape_v{tax['taxonomy_version']}.yaml"
        exp_path = self.ctx.sub("taxonomy", "export", exp_name)
        blob = yaml.safe_dump(export, allow_unicode=True, sort_keys=False).encode("utf-8")
        self.ctx.ws.write_immutable(exp_path, blob)
        loaded = load_taxonomy(exp_path)
        return {"present": True, "ref": taxonomy_mod.ref(tax), "status": tax.get("status"), "errors": errs,
                "task_topic_errors": tt_errs, "n_topics": len(tax["topics"]),
                "n_task_types": len(tax.get("task_types") or []),
                "unmapped_task_refs": sorted(set(refs) - mapped),
                "capability_mapping": map_task_types(tax.get("task_types") or []),
                "annotation_export": {"file": exp_name, "loads": len(loaded.topics) == len(tax["topics"])},
                "lineage": {"version": tax["taxonomy_version"], "parent_version": tax.get("parent_version"),
                            "changes": tax.get("changes")}}

    def _evidence(self) -> dict[str, Any]:
        tax, _ = taxonomy_mod.latest_proposal(self.ctx)
        if tax is None:
            return {"present": False}
        tt, _ = taxonomy_mod.latest_task_topics(self.ctx)
        refs = self.task_refs()
        if tt:
            task_topics = {it["ref"]: it["topics"] for it in tt["items"]}
            method = tt.get("method")
        else:
            task_topics = {}
            for sid, seg in self.data["segment"].items():
                k = self._kind(sid)
                if k in ("exercise_solution", "exam_solution"):
                    continue
                for t in seg["tasks"]:
                    r = f"sheet:{seg['container_number']['value']}.{t['number']}" if k == "exercise_sheet" \
                        else f"{sid}.t{t['number']}"
                    task_topics[r] = taxonomy_mod.term_match(tax, t["text"])
            method = "term_match"
        solved = set()
        segs = self.data["segment"]
        for lk in self.data["solutions"]["links"]:
            if lk["sheet"] and lk["confidence"] in ("clear", "probable"):
                n = segs[lk["sheet"]]["container_number"]["value"]
                solved |= {f"sheet:{n}.{t['task']}" for t in lk["tasks"] if t["status"] in ("complete", "partial")}
        member_parts = set()
        for st in self.data["structure"].values():
            member_parts |= {p["part"] for p in st["parts"] if p["membership"]["proposal"] == "member_candidate"}
        extractions = {}
        for sid, d in self.data["notes"]["documents"].items():
            raw = notes_mod.load(self.ctx, sid)
            if raw and not d["errors"]:
                extractions[sid] = raw
        ev = evidence_mod.build(tax, task_topics, refs, self.script_sections(), member_parts, extractions, solved)
        ev["task_topic_method"] = method
        ev["notes_used"] = sorted(extractions)
        ev["notes_excluded_invalid"] = sorted(sid for sid, d in self.data["notes"]["documents"].items()
                                              if d["errors"])
        ev["transfer_assumptions"] = list(evidence_mod.TRANSFER_ASSUMPTIONS)
        ev["document_statements"] = {sid: st.get("exam_statements") for sid, st in self.data["structure"].items()}
        return ev

    def _regime(self) -> dict[str, Any]:
        return regime_mod.assess(self.data["classify"], self.data["relations"]["exam_events"],
                                 self.decl.declared_absent)


def latest_run(ctx: CourseContext) -> dict[str, Any] | None:
    rid = ctx.manifest().get("latest_complete_run")
    return Workspace.read_json(ctx.sub("runs", rid, "run.json")) if rid else None


def step_data(ctx: CourseContext, run: dict[str, Any], step: str) -> Any:
    return Workspace.read_json(ctx.sub("artifacts", step, f"{run['steps'][step]['output_hash']}.json"))["data"]


def list_runs(ctx: CourseContext) -> list[dict[str, Any]]:
    d = ctx.sub("runs")
    out = []
    if d.exists():
        for p in sorted(d.iterdir()):
            f = p / "run.json"
            if f.exists():
                r = Workspace.read_json(f)
                out.append({k: r.get(k) for k in ("run_id", "state", "started_at", "finished_at", "result_hash")})
    return sorted(out, key=lambda r: r["started_at"] or "")


StepFn = Callable[[], Any]
