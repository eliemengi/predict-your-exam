"""Phase 6 human-validation workflow for examination sub-task annotations.

Three steps, all local and git-ignored (data/annotations/review/):

1. ``exampredict review workbook`` writes
   - ``workbook.html`` / ``workbook.md``: every item grouped by exam and page, with the page image,
     points, proposed labels, AI verdict, AI-proposed alternatives, the exact effect of each
     alternative on the prediction units (coarse-topic occurrence and point share) and the human
     decision that is required;
   - ``decisions_template.yaml`` (always regenerated) and ``decisions.yaml`` (only if absent; it is
     the owner's work and is never overwritten). Nothing in them is pre-decided.
2. The owner fills in ``decisions.yaml`` by hand.
3. ``exampredict review apply`` validates the decisions and shows the plan (dry run). With
   ``--write`` it backs up every annotation file and writes a ``human_review`` block into it
   (provenance: reviewer, decision per item, previous labels kept). ``load_annotation`` applies the
   block, so ingest/validate/features build see the decisions.

The tool never decides anything itself: an item is verified only by an explicit owner decision
(per item, via a decided convention, or via ``accept_unlisted`` for items that are neither
AI-flagged nor listed in the template). AI-proposed alternatives (alternatives.yaml) are review
aids and sensitivity scenarios, never decisions.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import (AI_FLAGGED, ExamAnnotation, Taxonomy, load_annotation, load_taxonomy,
                                    reviewer_problems, subtask_ref)
from exampredict.config import Settings
from exampredict.features.labels import Label, build_exam, topic_labels

HUMAN_BLOCK_MARKER = "# ---- human_review: written by `exampredict review apply`"
DECISION_WORDS = ("accept", "convention", "defer", "reject")


class ReviewError(RuntimeError):
    pass


# --------------------------------------------------------------------------- alternatives
@dataclass(frozen=True)
class Option:
    topics: dict[str, float]
    vehicles: tuple[str, ...]
    types: tuple[str, ...] | None = None        # None = keep the proposed task types


@dataclass(frozen=True)
class ItemAlternatives:
    exam_key: str
    ref: str
    convention: str | None
    current: str | None
    options: dict[str, Option]
    uncertainty: str
    hint: str | None


@dataclass
class Alternatives:
    conventions: dict[str, dict[str, Any]]
    items: dict[tuple[str, str], ItemAlternatives]
    sha256: str | None
    path: Path | None

    def for_convention(self, name: str) -> list[ItemAlternatives]:
        return [a for a in self.items.values() if a.convention == name]


def _option(d: dict, ref: str, tax: Taxonomy, errors: list[str]) -> Option:
    topics = {str(k): float(v) for k, v in (d.get("topics") or {}).items()}
    vehicles = tuple(str(v) for v in d.get("vehicles") or [])
    types = tuple(str(t) for t in d["types"]) if d.get("types") else None
    for c in list(topics) + list(vehicles):
        if c not in tax.topics:
            errors.append(f"{ref}: unknown topic {c}")
    for t in types or ():
        if t not in tax.task_types:
            errors.append(f"{ref}: unknown task type {t}")
    if not topics or abs(sum(topics.values()) - 1) > 1e-6:
        errors.append(f"{ref}: option topics must be non-empty with weights summing to 1")
    if set(topics) & set(vehicles):
        errors.append(f"{ref}: topic both primary and vehicle")
    return Option(topics, vehicles, types)


def load_alternatives(path: Path, tax: Taxonomy) -> Alternatives:
    """Load and validate the AI-proposed alternatives file (missing file = no alternatives)."""
    if not path.exists():
        return Alternatives({}, {}, None, None)
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8")) or {}
    errors: list[str] = []
    if raw.get("kind") != "ai_proposed_alternatives" or raw.get("human_verification") is not False:
        errors.append("alternatives file must declare kind: ai_proposed_alternatives and human_verification: false")
    if raw.get("taxonomy") != f"{tax.taxonomy_id}@{tax.version}":
        errors.append(f"taxonomy mismatch {raw.get('taxonomy')!r}")
    conventions = raw.get("conventions") or {}
    items = {}
    for key, d in (raw.get("items") or {}).items():
        exam_key, _, ref = str(key).partition("/")
        if not ref:
            errors.append(f"item key {key!r} must be <exam_key>/<item>")
            continue
        conv = d.get("convention")
        if conv is not None and conv not in conventions:
            errors.append(f"{key}: unknown convention {conv}")
        opts = {str(n): _option(o, f"{key}.{n}", tax, errors) for n, o in (d.get("options") or {}).items()}
        current = d.get("current")
        if conv is not None:
            names = set((conventions[conv].get("options") or {}))
            if current not in names or not set(opts) <= names or current in opts:
                errors.append(f"{key}: options/current must be distinct options of convention {conv}")
        items[(exam_key, ref)] = ItemAlternatives(exam_key, ref, conv, current, opts,
                                                  str(d.get("uncertainty") or ""), d.get("decision_hint"))
    if errors:
        raise ReviewError("invalid alternatives file: " + "; ".join(errors))
    return Alternatives(conventions, items, hashlib.sha256(blob).hexdigest(), path)


# --------------------------------------------------------------------------- label overrides / impact
def with_overrides(ann: ExamAnnotation, overrides: dict[str, Option]) -> ExamAnnotation:
    """A copy of the annotation with the labels of some items replaced (status unchanged)."""
    new = copy.deepcopy(ann)
    for ref, opt in overrides.items():
        it = new.items[ref]
        it.topics, it.vehicles = dict(opt.topics), list(opt.vehicles)
        if opt.types is not None:
            it.types = list(opt.types)
    return new


def coarse_labels(seg_exam: dict[str, Any], ann: ExamAnnotation, tax: Taxonomy, codes: list[str],
                  mode: str = "exploratory") -> dict[str, Label]:
    return topic_labels(build_exam(seg_exam, ann), codes, tax, mode)


def label_delta(before: dict[str, Label], after: dict[str, Label], tol: float = 1e-9) -> list[dict[str, Any]]:
    out = []
    for u in before:
        b, a = before[u], after[u]
        occ = (not math.isnan(b.present) and not math.isnan(a.present) and b.present != a.present)
        sh = (not math.isnan(b.share) and not math.isnan(a.share) and abs(b.share - a.share) > tol)
        if occ or sh:
            out.append({"unit": u, "present": (b.present, a.present), "share": (b.share, a.share),
                        "occurrence_changes": occ})
    return out


def describe_delta(delta: list[dict[str, Any]]) -> str:
    if not delta:
        return "no change to coarse-unit labels (fine topic only)"
    parts = []
    for d in delta:
        (pb, pa), (sb, sa) = d["present"], d["share"]
        occ = f"occurrence {int(pb)}->{int(pa)}, " if d["occurrence_changes"] else ""
        parts.append(f"{d['unit']}: {occ}share {sb:.3f}->{sa:.3f}")
    return "; ".join(parts)


# --------------------------------------------------------------------------- corpus access
@dataclass
class Corpus:
    tax: Taxonomy
    codes: list[str]
    exams: dict[str, dict[str, Any]]                # segmented midterms with an annotation file
    annotations: dict[str, ExamAnnotation]
    paths: dict[str, Path]
    pages_dir: Path


def load_corpus(settings: Settings, kinds: tuple[str, ...] = ("midterm",),
                pins: dict[str, str] | None = None) -> Corpus:
    """``pins``: exam key -> annotation sha256 to load (archived versions for reproduction). The
    returned ``paths`` always point at the live files (writes never target the archive)."""
    from exampredict.annotation_store import resolve
    from exampredict.features.dataset import coarse_codes

    tax = load_taxonomy()
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    exams, anns, paths = {}, {}, {}
    for x in seg["exams"]:
        path = settings.annotations_dir / tax.taxonomy_id / f"{x['exam_key']}.yaml"
        if x["kind"] in kinds and path.exists():
            exams[x["exam_key"]], paths[x["exam_key"]] = x, path
            anns[x["exam_key"]] = load_annotation(resolve(settings, path, (pins or {}).get(x["exam_key"])), tax)
    return Corpus(tax, coarse_codes(tax), exams, anns, paths, settings.annotations_dir / "review" / "pages")


def _item_info(x: dict[str, Any]) -> dict[str, dict[str, Any]]:
    regular = sum(s["points"] or 0 for t in x["tasks"] for s in t["subtasks"] if not s["is_bonus"])
    return {subtask_ref(t["number"], s["label"]): {"points": s["points"], "page": s["page_no"],
                                                   "bonus": bool(s["is_bonus"]),
                                                   "share": (s["points"] or 0) / regular if regular else math.nan}
            for t in x["tasks"] for s in t["subtasks"]}


def _fmt_labels(topics: dict[str, float], vehicles, types) -> str:
    t = ", ".join(f"{c}={w:g}" for c, w in topics.items())
    v = ", ".join(vehicles) or "–"
    return f"{t} | veh: {v} | types: {', '.join(types) or '–'}"


# --------------------------------------------------------------------------- workbook
HIGH_POINT_SHARE = 0.15


def workbook_rows(corpus: Corpus, alts: Alternatives) -> list[dict[str, Any]]:
    from exampredict.review import review_priority

    rows = []
    for key, x in sorted(corpus.exams.items(), key=lambda kv: kv[1]["exam_date"]):
        ann = corpus.annotations[key]
        info = _item_info(x)
        base = coarse_labels(x, ann, corpus.tax, corpus.codes) if not ann.errors else None
        for ref, it in ann.items.items():
            i = info.get(ref, {})
            score, reasons, _ = review_priority(it, i.get("points"), sum(v["points"] or 0 for v in info.values()
                                                                        if not v["bonus"]),
                                                False, corpus.tax.is_conditional)
            alt = alts.items.get((key, ref))
            options = []
            if alt and base is not None:
                for name, opt in alt.options.items():
                    after = coarse_labels(x, with_overrides(ann, {ref: opt}), corpus.tax, corpus.codes)
                    delta = label_delta(base, after)
                    options.append({"name": name, "labels": _fmt_labels(opt.topics, opt.vehicles,
                                                                         opt.types or it.types),
                                    "impact": describe_delta(delta),
                                    "occurrence_impact": any(d["occurrence_changes"] for d in delta)})
            flagged_reasons = []
            if it.ai_flagged:
                flagged_reasons.append("AI review " + "/".join(v for v in it.review_verdicts if v in AI_FLAGGED))
            if any(r.get("verdict") == "revised" for r in it.revisions):
                flagged_reasons.append("label revised in a later pass")
            if alt is not None:
                flagged_reasons.append("alternative/convention" if alt.options else "open question")
            if i.get("share", 0) >= HIGH_POINT_SHARE:
                flagged_reasons.append(f"high-point ({i['share']:.0%})")
            if it.note or len(it.topics) > 1 or len(it.vehicles) >= 2 or it.confidence <= 0.7:
                flagged_reasons.append("ambiguity marker")
            rows.append({
                "exam_id": key, "semester": x["semester"], "item": ref, "page": i.get("page"),
                "points": i.get("points"), "share": i.get("share"), "bonus": i.get("bonus", False),
                "proposed": _fmt_labels(it.topics, it.vehicles, it.types), "confidence": it.confidence,
                "status": it.status, "human_decision": it.human_decision, "ai_verdict": it.ai_verdict or "",
                "ai_note": it.ai_note or "", "note": it.note or "",
                "previous": _fmt_labels(it.previous.get("topics") or {}, it.previous.get("vehicles") or [],
                                        it.previous.get("types") or []) if it.previous else "",
                "convention": alt.convention if alt else None, "current_option": alt.current if alt else None,
                "options": options, "uncertainty": alt.uncertainty if alt else "",
                "hint": alt.hint if alt else None, "flagged": bool(flagged_reasons),
                "flag_reasons": flagged_reasons, "priority": score, "priority_reasons": reasons,
                "required_decision": _required_decision(it, alt, i, options),
            })
    return rows


def _required_decision(it, alt: ItemAlternatives | None, info: dict[str, Any], options: list[dict]) -> str:
    if alt is not None and alt.convention:
        return (f"decide convention {alt.convention} (applies to all its items), then write `convention` "
                f"for this item — or decide it individually (accept | alt:<option> | custom)")
    if "revised" in it.review_verdicts:
        return "accept the AI-revised label or restore the original (custom with the previous labels)"
    if alt is not None:
        return alt.hint or "accept | custom | defer"
    if "uncertain" in it.review_verdicts:
        return "explicit decision required (accept | custom | defer)"
    if info.get("share", 0) >= HIGH_POINT_SHARE:
        return f"confirm explicitly — carries {info['share']:.0%} of the exam's regular points"
    return "confirm against the page (or bulk via accept_unlisted)"


def convention_impact(corpus: Corpus, alts: Alternatives) -> list[dict[str, Any]]:
    """For every convention option: which coarse-unit labels change in which exams, and which
    constant targets (always/never present over all exams) stop being constant."""
    out = []
    base = {k: coarse_labels(x, corpus.annotations[k], corpus.tax, corpus.codes)
            for k, x in corpus.exams.items() if not corpus.annotations[k].errors}

    def constants(table):
        res = {}
        for u in corpus.codes:
            vals = {lab[u].present for lab in table.values() if not math.isnan(lab[u].present)}
            if len(vals) == 1:
                res[u] = "always" if vals == {1.0} else "never"
        return res

    const0 = constants(base)
    for name, conv in alts.conventions.items():
        items = alts.for_convention(name)
        for option in conv.get("options") or {}:
            changed = {}
            table = dict(base)
            for k in base:
                ov = {a.ref: a.options[option] for a in items if a.exam_key == k and option in a.options}
                if ov:
                    table[k] = coarse_labels(corpus.exams[k], with_overrides(corpus.annotations[k], ov),
                                             corpus.tax, corpus.codes)
                    d = label_delta(base[k], table[k])
                    if d:
                        changed[k] = describe_delta(d)
            const1 = constants(table)
            out.append({"convention": name, "option": option,
                        "is_current_for": [f"{a.exam_key}/{a.ref}" for a in items if a.current == option],
                        "changes": changed,
                        "constant_targets_lost": sorted(f"{u}={v}" for u, v in const0.items() if const1.get(u) != v),
                        "constant_targets_gained": sorted(f"{u}={v}" for u, v in const1.items()
                                                          if const0.get(u) != v)})
    return out


def _decision_template(corpus: Corpus, alts: Alternatives, rows: list[dict[str, Any]]) -> str:
    L = ["# Human review decisions (Phase 6). Fill in BY HAND after checking each item against its page image",
         "# (workbook.html). Nothing here is pre-decided; a value left null stays UNVERIFIED.",
         "# Item values: accept | convention | alt:<option> | defer | reject",
         "#   or a mapping {decision: custom, topics: {CODE: weight, ...}, vehicles: [...], types: [...], note: ...}",
         "# `convention` = follow the decision of the item's convention below.",
         "# `accept_unlisted: true` accepts every item of that exam that is NOT listed under `items`",
         "# (AI-flagged items are always listed and must be decided explicitly).",
         "# Then run:  exampredict review apply            (dry run, shows the plan)",
         "#            exampredict review apply --write    (backs up and writes human_review blocks)",
         "kind: human_review_decisions",
         f"taxonomy: {corpus.tax.taxonomy_id}@{corpus.tax.version}",
         "reviewer: null        # your name",
         "reviewed_on: null     # YYYY-MM-DD, the day you reviewed (optional)",
         "conventions:"]
    for name, conv in alts.conventions.items():
        L.append(f"  # {conv.get('question', '')}")
        for o, txt in (conv.get("options") or {}).items():
            L.append(f"  #   {o}: {txt}")
        L.append(f"  {name}: null")
    L.append("exams:")
    for key in sorted(corpus.exams, key=lambda k: corpus.exams[k]["exam_date"]):
        L += [f"  {key}:", "    accept_unlisted: false", "    items:"]
        listed = [r for r in rows if r["exam_id"] == key and r["flagged"]]
        if not listed:
            L.append("      {}")
        for r in listed:
            opts = ", ".join(f"alt:{o['name']}" for o in r["options"])
            L.append(f"      # p.{r['page']} {r['points']}P ({(r['share'] or 0):.0%}) proposed {r['proposed']}")
            L.append(f"      # needs: {r['required_decision']}" + (f"; options: {opts}" if opts else ""))
            L.append(f"      \"{r['item']}\": null")
    return "\n".join(L) + "\n"


def _workbook_md(rows: list[dict[str, Any]], impact: list[dict[str, Any]], alts: Alternatives) -> str:
    n_flag = sum(r["flagged"] for r in rows)
    L = ["# Annotation review workbook (Phase 6)", "",
         "> AI verdicts and alternatives are an AI-assisted aid, **not** a human verification. The original "
         "PDF page is authoritative. Decide in `decisions.yaml`, then run `exampredict review apply`.", "",
         f"Items: {len(rows)}; flagged (explicit decision needed): {n_flag}; human-verified: "
         f"{sum(r['status'] == 'verified' for r in rows)}; alternatives file sha256: "
         f"`{(alts.sha256 or 'none')[:16]}`", "",
         "## Convention decisions and their effect on the prediction units", "",
         "| convention | option | current for | coarse-label changes | constant targets lost / gained |",
         "|---|---|---|---|---|"]
    for c in impact:
        ch = "; ".join(f"{k}: {v}" for k, v in c["changes"].items()) or "none (this is the proposal)"
        L.append(f"| {c['convention']} | {c['option']} | {', '.join(c['is_current_for']) or '–'} | {ch} | "
                 f"{', '.join(c['constant_targets_lost']) or '–'} / {', '.join(c['constant_targets_gained']) or '–'} |")
    L += ["", "## Flagged items (decide explicitly)", "",
          "| exam | item | page | P. (%) | proposed | AI | alternatives → effect | uncertainty | required decision |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["flagged"]), key=lambda r: -r["priority"]):
        opts = "<br>".join(f"{o['name']}: {o['labels']} → {o['impact']}" for o in r["options"]) or "–"
        unc = r["uncertainty"] or r["ai_note"] or r["note"] or ", ".join(r["flag_reasons"])
        L.append(f"| {r['exam_id']} | {r['item']} | {r['page']} | {r['points']} ({(r['share'] or 0):.0%}) | "
                 f"{r['proposed']} | {r['ai_verdict']} | {opts} | {unc} | {r['required_decision']} |")
    L += ["", "## All items by exam and page", ""]
    for key in dict.fromkeys(r["exam_id"] for r in rows):
        L += [f"### {key}", "", "| item | page | P. | proposed | conf | status | AI | flag |", "|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["exam_id"] == key):
            L.append(f"| {r['item']} | {r['page']} | {r['points']} | {r['proposed']} | {r['confidence']} | "
                     f"{r['status']}{' (' + r['human_decision'] + ')' if r['human_decision'] else ''} | "
                     f"{r['ai_verdict']} | {', '.join(r['flag_reasons'])} |")
        L.append("")
    return "\n".join(L)


_CSS = ("body{font-family:system-ui,sans-serif;margin:1.5em;color:#222;max-width:1500px}"
        "table{border-collapse:collapse;font-size:.82em;margin:.6em 0}th,td{border:1px solid #ccc;padding:.2em .45em;"
        "vertical-align:top;text-align:left}th{background:#f2f2f2}tr.flag td{background:#fff6e6}"
        ".page{display:flex;gap:1em;align-items:flex-start;margin:1em 0;border-top:2px solid #ddd;padding-top:.6em}"
        ".page img{width:560px;border:1px solid #bbb}.warn{border-left:4px solid #c60;background:#fff6ee;padding:.5em 1em}"
        "code{background:#f4f4f4;padding:0 .2em}")


def _workbook_html(rows: list[dict[str, Any]], impact: list[dict[str, Any]], corpus: Corpus) -> str:
    e = html.escape
    out = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Annotation review workbook</title>",
           f"<style>{_CSS}</style></head><body><h1>Annotation review workbook (Phase 6)</h1>",
           "<p class='warn'>AI verdicts and alternatives are an AI-assisted aid, <b>not</b> a human verification. "
           "The page image / original PDF is authoritative. Decide in <code>decisions.yaml</code>, then run "
           "<code>exampredict review apply</code>. Rows with an orange background need an explicit decision.</p>",
           "<h2>Conventions: effect of each option on the prediction units</h2><table><tr><th>convention</th>"
           "<th>option</th><th>current for</th><th>coarse-label changes</th><th>constant targets lost / gained</th></tr>"]
    for c in impact:
        ch = "<br>".join(f"{e(k)}: {e(v)}" for k, v in c["changes"].items()) or "none (this is the proposal)"
        out.append(f"<tr><td>{e(c['convention'])}</td><td>{e(c['option'])}</td>"
                   f"<td>{e(', '.join(c['is_current_for']) or '–')}</td><td>{ch}</td>"
                   f"<td>{e(', '.join(c['constant_targets_lost']) or '–')} / "
                   f"{e(', '.join(c['constant_targets_gained']) or '–')}</td></tr>")
    out.append("</table>")
    for key in dict.fromkeys(r["exam_id"] for r in rows):
        out.append(f"<h2>{e(key)}</h2>")
        pages = sorted({r["page"] for r in rows if r["exam_id"] == key and r["page"] is not None})
        for pg in pages:
            img = corpus.pages_dir / f"{key}_p{pg}.png"
            pic = (f"<img src='pages/{e(img.name)}' alt='{e(key)} page {pg}'>" if img.exists()
                   else f"<p>page {pg}: image not rendered — open the PDF</p>")
            out.append(f"<div class='page'><div>{pic}</div><div><h3>page {pg}</h3><table><tr><th>item</th><th>P. (%)</th>"
                       "<th>proposed</th><th>conf</th><th>status</th><th>AI</th><th>alternatives → effect</th>"
                       "<th>uncertainty / notes</th><th>required decision</th></tr>")
            for r in (r for r in rows if r["exam_id"] == key and r["page"] == pg):
                opts = "<br>".join(f"<b>{e(o['name'])}</b>: {e(o['labels'])} → {e(o['impact'])}"
                                   for o in r["options"]) or "–"
                notes = "<br>".join(e(x) for x in (r["uncertainty"], r["ai_note"], r["note"],
                                                   ("previous (before AI revision): " + r["previous"])
                                                   if r["previous"] else "") if x) or "–"
                status = r["status"] + (f" ({r['human_decision']})" if r["human_decision"] else "")
                out.append(f"<tr class='{'flag' if r['flagged'] else ''}'><td>{e(r['item'])}</td>"
                           f"<td>{e(str(r['points']))} ({(r['share'] or 0):.0%})</td><td>{e(r['proposed'])}</td>"
                           f"<td>{e(str(r['confidence']))}</td><td>{e(status)}</td><td>{e(r['ai_verdict'])}</td>"
                           f"<td>{opts}</td><td>{notes}</td><td>{e(r['required_decision'])}</td></tr>")
            out.append("</table></div></div>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def write_workbook(settings: Settings) -> dict[str, Any]:
    corpus = load_corpus(settings)
    review_dir = settings.annotations_dir / "review"
    alts = load_alternatives(review_dir / "alternatives.yaml", corpus.tax)
    rows = workbook_rows(corpus, alts)
    impact = convention_impact(corpus, alts)
    review_dir.mkdir(parents=True, exist_ok=True)
    (review_dir / "workbook.md").write_text(_workbook_md(rows, impact, alts), encoding="utf-8")
    (review_dir / "workbook.html").write_text(_workbook_html(rows, impact, corpus), encoding="utf-8")
    tpl = _decision_template(corpus, alts, rows)
    (review_dir / "decisions_template.yaml").write_text(tpl, encoding="utf-8")
    decisions = review_dir / "decisions.yaml"
    created = False
    if not decisions.exists():
        with decisions.open("x", encoding="utf-8") as fh:     # owner's file: never overwritten
            fh.write(tpl)
        created = True
    return {"workbook_html": str(review_dir / "workbook.html"), "workbook_md": str(review_dir / "workbook.md"),
            "decisions": str(decisions), "decisions_created": created, "items": len(rows),
            "flagged": sum(r["flagged"] for r in rows),
            "occurrence_relevant": sorted({f"{r['exam_id']}/{r['item']}" for r in rows
                                           if any(o["occurrence_impact"] for o in r["options"])}),
            "alternatives_sha256": alts.sha256}


# --------------------------------------------------------------------------- decisions -> plan
@dataclass
class ItemDecision:
    ref: str
    decision: str                       # accept | alternative | custom | reject | defer
    source: str                         # item | convention | bulk
    option: str | None = None
    labels: dict[str, Any] | None = None
    note: str | None = None


@dataclass
class Plan:
    reviewer: str
    reviewed_on: str | None
    conventions: dict[str, str]
    decisions_sha256: str
    exams: dict[str, list[ItemDecision]] = field(default_factory=dict)
    unresolved: dict[str, list[str]] = field(default_factory=dict)


def parse_decisions(path: Path, corpus: Corpus, alts: Alternatives, today: dt.date | None = None) -> Plan:
    blob = path.read_bytes()
    try:
        raw = yaml.safe_load(blob.decode("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ReviewError(f"decisions file is not valid UTF-8 YAML: {type(e).__name__}") from e
    if not isinstance(raw, dict):
        raise ReviewError("decisions file must be a mapping")
    errs: list[str] = []
    if raw.get("kind") != "human_review_decisions":
        errs.append("kind must be human_review_decisions")
    if raw.get("taxonomy") != f"{corpus.tax.taxonomy_id}@{corpus.tax.version}":
        errs.append(f"taxonomy mismatch {raw.get('taxonomy')!r}")
    reviewer = raw.get("reviewer")
    errs += reviewer_problems(reviewer)
    reviewed_on = raw.get("reviewed_on")
    if reviewed_on is not None:
        try:
            d = reviewed_on if isinstance(reviewed_on, dt.date) else dt.date.fromisoformat(str(reviewed_on))
            if d > (today or dt.date.today()):
                errs.append("reviewed_on lies in the future")
            reviewed_on = d.isoformat()
        except ValueError:
            errs.append(f"reviewed_on {reviewed_on!r} is not a YYYY-MM-DD date")
    conventions: dict[str, str] = {}
    for name, value in (raw.get("conventions") or {}).items():
        if name not in alts.conventions:
            errs.append(f"unknown convention {name}")
        elif value is not None:
            if value not in (alts.conventions[name].get("options") or {}):
                errs.append(f"convention {name}: unknown option {value!r}")
            else:
                conventions[name] = str(value)
    plan = Plan(str(reviewer or ""), reviewed_on, conventions, hashlib.sha256(blob).hexdigest())
    for key, block in (raw.get("exams") or {}).items():
        if key not in corpus.annotations:
            errs.append(f"unknown exam {key}")
            continue
        ann = corpus.annotations[key]
        block = block or {}
        listed = {str(k): v for k, v in (block.get("items") or {}).items()}
        decided: list[ItemDecision] = []
        unresolved: list[str] = []
        for ref, value in listed.items():
            if ref not in ann.items:
                errs.append(f"{key}: unknown item {ref}")
                continue
            try:
                d = _item_decision(key, ref, value, ann, alts, conventions, corpus.tax)
            except ReviewError as e:
                errs.append(str(e))
                continue
            (decided.append(d) if d else unresolved.append(ref))
        if block.get("accept_unlisted") is True:
            for ref, it in ann.items.items():
                if ref in listed:
                    continue
                if it.ai_flagged or any(r.get("verdict") == "revised" for r in it.revisions):
                    unresolved.append(ref)        # never bulk-accepted (flagged or revised in any pass)
                else:
                    decided.append(ItemDecision(ref, "accept", "bulk"))
        elif block.get("accept_unlisted") not in (False, None):
            errs.append(f"{key}: accept_unlisted must be true or false")
        plan.exams[key] = decided
        plan.unresolved[key] = sorted(set(unresolved) | {r for r in ann.items if r not in listed
                                                          and r not in {d.ref for d in decided}})
    if errs:
        raise ReviewError("decisions rejected: " + "; ".join(errs))
    return plan


def _item_decision(key: str, ref: str, value: Any, ann: ExamAnnotation, alts: Alternatives,
                   conventions: dict[str, str], tax: Taxonomy) -> ItemDecision | None:
    where = f"{key}/{ref}"
    if value is None:
        return None
    alt = alts.items.get((key, ref))
    if isinstance(value, str):
        v = value.strip()
        if v in ("accept", "defer", "reject"):
            return ItemDecision(ref, v, "item")
        if v == "convention":
            if alt is None or alt.convention is None:
                raise ReviewError(f"{where}: 'convention' used, but the item belongs to no convention")
            chosen = conventions.get(alt.convention)
            if chosen is None:
                return None                                   # convention still undecided
            if chosen == alt.current:
                return ItemDecision(ref, "accept", "convention", chosen)
            if chosen not in alt.options:
                raise ReviewError(f"{where}: convention {alt.convention}={chosen} has no labels for this item; "
                                  f"decide it with custom")
            return ItemDecision(ref, "alternative", "convention", chosen, _labels(alt.options[chosen], ann, ref))
        if v.startswith("alt:"):
            name = v[4:]
            if alt is None or name not in alt.options:
                raise ReviewError(f"{where}: unknown alternative {name!r}")
            return ItemDecision(ref, "alternative", "item", name, _labels(alt.options[name], ann, ref))
        raise ReviewError(f"{where}: unknown decision {value!r}")
    if isinstance(value, dict) and value.get("decision") == "custom":
        errs: list[str] = []
        from exampredict.annotation import _labels as check_labels

        topics, vehicles, types = check_labels(where, value, tax, errs)
        if errs:
            raise ReviewError("; ".join(errs))
        note = value.get("note")
        return ItemDecision(ref, "custom", "item", None, {"topics": topics, "vehicles": vehicles, "types": types},
                            str(note) if note is not None else None)
    raise ReviewError(f"{where}: decision must be a string or a mapping with decision: custom")


def _labels(opt: Option, ann: ExamAnnotation, ref: str) -> dict[str, Any]:
    return {"topics": dict(opt.topics), "vehicles": list(opt.vehicles),
            "types": list(opt.types) if opt.types is not None else list(ann.items[ref].types)}


# --------------------------------------------------------------------------- apply
def _block(plan: Plan, decisions: list[ItemDecision], applied_at: str) -> str:
    L = [f"{HUMAN_BLOCK_MARKER} (decisions sha256 {plan.decisions_sha256[:16]}); do not edit by hand ----",
         "human_review:",
         f"  reviewer: {json.dumps(plan.reviewer, ensure_ascii=False)}",
         f"  reviewed_on: {json.dumps(plan.reviewed_on)}",
         f"  applied_at: {json.dumps(applied_at)}",
         f"  decisions_sha256: {json.dumps(plan.decisions_sha256)}",
         f"  conventions: {json.dumps(plan.conventions, sort_keys=True)}",
         "  items:"]
    for d in sorted(decisions, key=lambda d: d.ref):
        entry: dict[str, Any] = {"decision": d.decision, "source": d.source}
        if d.option:
            entry["option"] = d.option
        if d.labels:
            entry |= d.labels
        if d.note:
            entry["note"] = d.note
        L.append(f"    {json.dumps(d.ref)}: {json.dumps(entry, ensure_ascii=False)}")
    if not decisions:
        L.append("    {}")
    return "\n".join(L) + "\n"


def _strip_block(text: str) -> str:
    idx = text.find(HUMAN_BLOCK_MARKER)
    head = text if idx < 0 else text[:idx]
    if re.search(r"(?m)^human_review\s*:", head):
        raise ReviewError("annotation file contains a hand-written human_review key; remove it first")
    return head.rstrip("\n") + "\n"


def apply_plan(settings: Settings, corpus: Corpus, plan: Plan, write: bool = False,
               now: dt.datetime | None = None) -> dict[str, Any]:
    """Summarise (dry run) or write the plan. Writing backs up each file first (exclusive create)
    and re-loads it; on any validation error the original bytes are restored."""
    now = now or dt.datetime.now(dt.timezone.utc)
    summary = {}
    backup_dir = settings.annotations_dir / "backups" / f"{now:%Y%m%dT%H%M%SZ}"
    for key, decisions in plan.exams.items():
        ann = corpus.annotations[key]
        counts: dict[str, int] = {}
        for d in decisions:
            counts[d.decision] = counts.get(d.decision, 0) + 1
        n_verified = sum(1 for d in decisions if d.decision in ("accept", "alternative", "custom"))
        summary[key] = {"decisions": counts, "items": len(ann.items), "would_be_verified": n_verified,
                        "unresolved": plan.unresolved.get(key, []),
                        "fully_verified_after": n_verified == len(ann.items)
                        and not any(d.decision == "reject" for d in decisions),
                        "changed_labels": [f"{d.ref}->{d.option or 'custom'}" for d in decisions
                                           if d.decision in ("alternative", "custom")]}
    if not write:
        return {"written": False, "exams": summary}
    for key, decisions in plan.exams.items():
        if not decisions:
            continue                       # nothing decided for this exam: leave the file untouched
        path = corpus.paths[key]
        original = path.read_bytes()
        new_text = _strip_block(original.decode("utf-8")) + "\n" + _block(plan, decisions, now.isoformat())
        backup_dir.mkdir(parents=True, exist_ok=True)
        with (backup_dir / path.name).open("xb") as fh:
            fh.write(original)
        path.write_text(new_text, encoding="utf-8")
        reloaded = load_annotation(path, corpus.tax)
        if reloaded.errors:
            path.write_bytes(original)
            raise ReviewError(f"{key}: written annotation does not validate, restored original: {reloaded.errors}")
    return {"written": True, "backup_dir": str(backup_dir), "exams": summary}


def review_status(settings: Settings) -> list[dict[str, Any]]:
    corpus = load_corpus(settings)
    out = []
    for key in sorted(corpus.exams, key=lambda k: corpus.exams[k]["exam_date"]):
        ann = corpus.annotations[key]
        items = ann.items.values()
        out.append({"exam_id": key, "items": len(ann.items),
                    "verified": sum(i.status == "verified" for i in items),
                    "flagged_open": sum(1 for i in items if i.ai_flagged and i.status != "verified"),
                    "rejected": sum(i.status == "rejected" for i in items),
                    "status": ann.verification_status, "reviewer": ann.reviewer, "errors": ann.errors})
    return out
