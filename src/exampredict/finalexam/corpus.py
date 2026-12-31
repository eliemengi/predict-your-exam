"""Exam-event corpus for the final examination (private, content-addressed, append-only).

``data/final_exam/sources_v*.yaml`` (private) declares the source documents: a path, a role, the examiner era. The
originals are only read. ``build`` hashes and extracts them, removes duplicates, rejects PYE's own generated papers
and turns exam papers into *events*: one event per held examination, whatever number of files (paper, solution,
copy, scan) document it. The result is written to ``data/final_exam/corpus/<corpus_id>/corpus.json``; the id is
the hash of its content, so the same inputs always give the same id and an existing corpus is never rewritten.

Finals and midterms are separate event kinds and are never mixed. Unreadable papers stay in the corpus as events
without items: they are *missing* observations, never zeros."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import PROJECT_ROOT
from exampredict.extract.pdf_text import extract_document, open_pdf
from exampredict.ingest.safe_zip import list_entries, read_entry
from exampredict.segment import exam as seg

ROOT = PROJECT_ROOT / "data" / "final_exam"
EXAM_ROLES = ("final_exam", "final_solution", "midterm", "midterm_solution")
MATERIAL_ROLES = ("exercise", "exercise_supplementary", "exercise_solution", "slides", "script", "lecture_notes")
# older editions of the course, official practice exams and other printed material: evidence of task types and numbers
# for the originality check, never an exam event
ARCHIVE_ROLES = ("practice_exam", "archive_exercise", "archive_exercise_solution", "archive_material", "reference")
SHEET_ROLES = ("exercise", "exercise_supplementary", "archive_exercise")
ROLES = EXAM_ROLES + MATERIAL_ROLES + ARCHIVE_ROLES + ("merged_container",)
LAYOUTS = ("current", "legacy")
# visible markers of papers produced by this project (any one is enough)
GENERATED_MARKERS = ("Inoffizielle Probeklausur", "Predict Your Exam", "Inoffizielles Übungsmaterial",
                     "Inoffizielle Übungsklausur")
SCHEMA_VERSION = 2
NEAR_IDENTICAL = 0.9                    # word-shingle similarity from which two exam events count as the same paper


class CorpusError(ValueError):
    pass


# --------------------------------------------------------------------------- generated papers
def generated_hashes(roots: list[Path] | None = None) -> set[str]:
    """sha256 of every PDF this project has generated (practice exams of all pipelines)."""
    roots = roots if roots is not None else [PROJECT_ROOT / "reports", PROJECT_ROOT / "data" / "pye"]
    out = set()
    for r in roots:
        for p in r.rglob("*.pdf") if r.is_dir() else []:
            out.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def is_generated(sha: str, text: str, known: set[str]) -> str | None:
    if sha in known:
        return "file hash of a generated practice paper"
    squeezed = re.sub(r"\s+", " ", text)
    for m in GENERATED_MARKERS:
        if m in squeezed:
            return f"marker of a generated practice paper: {m!r}"
    return None


# --------------------------------------------------------------------------- semesters
_SEM_LONG = re.compile(r"(Wintersemester|Sommersemester|\bWS|\bSS)\s*(\d{2,4})\s*(?:/\s*(\d{2,4}))?")


def semester_from_text(text: str) -> str | None:
    m = _SEM_LONG.search(text)
    if not m:
        return None
    y = int(m.group(2))
    y += 2000 if y < 100 else 0
    return f"WS{y}/{(y + 1) % 100:02d}" if m.group(1) in ("Wintersemester", "WS") else f"SS{y}"


def proxy_date(semester: str) -> dt.date:
    """Ordering date of a paper without a printed date: finals of a winter term take place in February, of a
    summer term in July. Only the order is used."""
    if semester.startswith("SS"):
        return dt.date(int(semester[2:6]), 7, 15)
    return dt.date(int(semester[2:6]) + 1, 2, 10)


_MONTHS = {m: i for i, m in enumerate(("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
                                      "Oktober", "November", "Dezember"), 1)}
_DATE_LONG = re.compile(rf"\b(\d{{1,2}})\.\s*({'|'.join(_MONTHS)})\s+(\d{{4}})\b")


_UMLAUT = re.compile(r"¨\s?([aouAOU])")


def fix_umlauts(text: str) -> str:
    """LaTeX fonts without composed glyphs extract ``Übung`` as ``¨Ubung``."""
    return _UMLAUT.sub(lambda m: unicodedata.normalize("NFC", m.group(1) + "\u0308"), text)


def printed_date(head: str) -> dt.date | None:
    m = _DATE_LONG.search(head)
    return dt.date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1))) if m else None


# --------------------------------------------------------------------------- segmentation
_EMPTY_PART = re.compile(r"\(\s*\)")


def _mark_bonus_parts(text: str) -> str:
    """Headings such as ``(2+()+3 = 5 Punkte)`` list bonus parts as ``()``; the shared parser reads them as 0."""
    out = []
    for ln in text.split("\n"):
        if "Punkte" in ln and "+" in ln and _EMPTY_PART.search(ln):
            ln = _EMPTY_PART.sub("0", ln)
        out.append(ln)
    return "\n".join(out)


def segment_current(pages: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    plain = [(p["page_no"], _mark_bonus_parts(p["text_plain"])) for p in pages]
    rec = seg.parse_exam("", "exam_final" if kind == "final" else "exam_midterm", plain)
    items: list[dict[str, Any]] = []
    from exampredict.autoannotate.engine import strip_heading
    from exampredict.review import split_subtasks, task_texts

    tasks = [{"number": t.number, "subtasks": [{"label": s.label} for s in t.subtasks]} for t in rec.tasks]
    texts = task_texts(pages, tasks)
    for t in rec.tasks:
        body = strip_heading(texts.get(t.number, ""))
        labels = [s.label for s in t.subtasks]
        parts = split_subtasks(body, labels)
        first = min((body.find(f"({x})") for x in labels if x and f"({x})" in body), default=len(body))
        for s in t.subtasks:
            bonus = s.is_bonus or s.points == 0
            items.append({"ref": f"{t.number}{s.label}", "task": t.number, "points": None if bonus else s.points,
                          "bonus": bonus, "title": heading_title(t.heading), "text": parts.get(s.label, ""),
                          "stem": body[:first] if labels != [""] else ""})
    flags = [f"{f.kind}: {f.message}" for f in rec.flags
             if f.severity in ("warning", "error") and f.kind != "cover_table_shape"]
    return {"semester": rec.semester, "exam_date": rec.exam_date, "date_source": "printed", "attempt": rec.attempt,
            "examiner_printed": rec.author_stated, "total_points": rec.total_points,
            "duration_minutes": rec.duration_minutes, "items": items, "flags": flags}


def heading_title(heading: str) -> str:
    h = re.sub(r"\([^)]*\)", " ", heading)
    h = re.sub(r"^\s*(\d+\s+)?Aufgabe\s*:?\s*\d*\s*:?|^\s*\d+\.\s", " ", h)
    return re.sub(r"\s+", " ", h).strip(" :")


_LEGACY_HEAD = re.compile(r"(?m)^Aufgabe\s+(\d+)\s*:[ \t]*(.*)$")
_LEGACY_PAREN = re.compile(r"\(([^()]*\d[^()]*)\)")
_LEGACY_SUB = re.compile(r"(?m)^\s?([a-h])\)")


def legacy_points(expr: str) -> tuple[float | None, list[float]]:
    """``8 = 3 + 2 + 3`` | ``3+3+4=10 Punkte`` | ``12 Punkte`` -> (total, parts)."""
    s = re.sub(r"Punkte?|P\.", "", expr).replace(" ", "")
    if not re.fullmatch(r"[\d+=]+", s):
        return None, []
    sides = s.split("=")
    single = [x for x in sides if "+" not in x and x]
    summed = [x for x in sides if "+" in x]
    parts = [float(x) for x in summed[0].split("+") if x] if summed else []
    total = float(single[0]) if single else (sum(parts) if parts else None)
    return total, parts


def segment_legacy(pages: list[dict[str, Any]], semester: str | None = None) -> dict[str, Any]:
    """``semester`` is only used when the paper itself prints none (declared in the sources file)."""
    full = "\n".join(p["text_math"] for p in pages)
    sem = semester_from_text(full[:900]) or semester
    if sem is None:
        raise CorpusError("no semester on the paper")
    heads = [m for m in _LEGACY_HEAD.finditer(full)]
    kept, want = [], 1
    for m in heads:
        if int(m.group(1)) == want:
            kept.append(m)
            want += 1
    items, flags, tot_seen = [], [], 0.0
    for i, m in enumerate(kept):
        n = int(m.group(1))
        body = full[m.end():kept[i + 1].start() if i + 1 < len(kept) else len(full)]
        head = m.group(2)
        pm = _LEGACY_PAREN.search(head)
        if pm is None:                                       # points and title on the next line
            nxt, _, rest = body.lstrip("\n").partition("\n")
            pm = _LEGACY_PAREN.search(nxt)
            if pm is not None:
                head, body = nxt, rest
        total, parts = legacy_points(pm.group(1)) if pm else (None, [])
        title = re.sub(r"\s+", " ", _LEGACY_PAREN.sub(" ", head, count=1)).strip(" :,")
        subs = []
        for s in _LEGACY_SUB.finditer(body):
            if s.group(1) == chr(ord("a") + len(subs)):
                subs.append(s)
        if parts and total is not None and abs(sum(parts) - total) > 1e-9:
            flags.append(f"task {n}: parts {parts} do not sum to {total}")
        if total is None:
            flags.append(f"task {n}: no points printed")
        tot_seen += total or 0.0
        if subs and len(subs) == len(parts):
            for j, s in enumerate(subs):
                items.append({"ref": f"{n}{s.group(1)}", "task": n, "points": parts[j], "bonus": False,
                              "title": title, "stem": body[:subs[0].start()],
                              "text": body[s.end():subs[j + 1].start() if j + 1 < len(subs) else len(body)]})
        else:
            if subs and parts:
                flags.append(f"task {n}: {len(parts)} point parts, {len(subs)} labels; kept as one item")
            items.append({"ref": str(n), "task": n, "points": total, "bonus": False, "title": title, "stem": "",
                          "text": body})
    pm = re.search(r"\((\d+)\s*Punkte,\s*(\d+)\s*Min", full[:1200])
    stated = float(pm.group(1)) if pm else None
    if stated and tot_seen and abs(stated - tot_seen) > 1e-9:
        flags.append(f"tasks sum to {tot_seen:g}, paper states {stated:g}")
    day = printed_date(full[:900])
    hours = re.search(r"Bearbeitungszeit:\s*(\d)\s*Stunden", full[:900])
    minutes = int(pm.group(2)) if pm else 60 * int(hours.group(1)) if hours else None
    return {"semester": sem, "exam_date": (day or proxy_date(sem)).isoformat(),
            "date_source": "printed" if day else "semester_proxy",
            "attempt": "main", "examiner_printed": None, "total_points": tot_seen or None,
            "duration_minutes": minutes, "items": items, "flags": flags}


_SHEET_TASK = re.compile(r"(?m)^\s?(\d{1,2})\.\s+(\S[^\n]{1,90})$")


def exercise_tasks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consecutively numbered tasks ``1. Title`` of an exercise sheet."""
    full = fix_umlauts("\n".join(p["text_plain"] for p in pages))
    kept: list[re.Match[str]] = []
    for m in _SHEET_TASK.finditer(full):
        if int(m.group(1)) == len(kept) + 1:
            kept.append(m)
    return [{"no": i + 1, "title": m.group(2).strip(),
             "text": full[m.end():kept[i + 1].start() if i + 1 < len(kept) else len(full)].strip()}
            for i, m in enumerate(kept)]


def _shingles(event: dict[str, Any], n: int = 5) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-zäöüß0-9]+", " ".join(f"{i['title']} {i['stem']} {i['text']}" for i in event["items"]).lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def mark_reused_papers(events: list[dict[str, Any]]) -> None:
    """A paper that repeats an earlier one (another date, the same tasks) is a separate sitting but not independent
    evidence: ``same_content_as`` names the earlier event."""
    sets = {e["event"]: _shingles(e) for e in events if e["readable"]}
    for i, e in enumerate(events):
        e["same_content_as"] = None
        a = sets.get(e["event"])
        for f in events[:i] if a else []:
            s = sets.get(f["event"])
            if s and len(a & s) / len(a | s) >= NEAR_IDENTICAL:
                e["same_content_as"] = f["same_content_as"] or f["event"]
                break


# --------------------------------------------------------------------------- transcriptions
def load_transcriptions(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Assisted visual readings of scanned papers by document hash. They stay ``human_verification: false``."""
    d = (root or ROOT) / "transcriptions"
    if not (d / "index.yaml").is_file():
        return {}
    out = {}
    for t in yaml.safe_load((d / "index.yaml").read_text(encoding="utf-8"))["transcriptions"]:
        f = (d / t["file"]).resolve()
        if f.parent != d.resolve():
            raise CorpusError(f"transcription outside its folder: {t['file']}")
        blob = f.read_bytes()
        if hashlib.sha256(blob).hexdigest() != t["text_sha256"]:
            raise CorpusError(f"transcription {t['file']} was changed")
        if t.get("human_verification") is not False and not t.get("reviewer"):
            raise CorpusError(f"transcription {t['file']}: a verification needs a human reviewer")
        out[t["sha256"]] = {**t, "text": blob.decode("utf-8")}
    return out


# --------------------------------------------------------------------------- build
def _blob(path: Path, member: str | None) -> bytes:
    if member is None:
        return path.read_bytes()
    entry = next((e for e in list_entries(path) if e.name == unicodedata.normalize("NFC", member)), None)
    if entry is None:
        raise CorpusError(f"{path.name}: no member {member!r}")
    return read_entry(path, entry.raw_name)


def _extract(blob: bytes, full: bool) -> tuple[str, list[dict[str, Any]]]:
    """Hash and page texts. Course material only needs its plain text (counts, markers); the slower
    formula-preserving extraction is used for exam papers."""
    doc = open_pdf(data=blob)
    try:
        pages = [{"page_no": p.page_no, "text_plain": p.text_plain, "text_math": p.text_math}
                 for p in extract_document(doc)] if full else \
                [{"page_no": i + 1, "text_plain": doc[i].get_text("text")} for i in range(len(doc))]
    finally:
        doc.close()
    return hashlib.sha256(blob).hexdigest(), pages


def load_sources(path: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = Path(raw["base"])
    out = []
    for s in raw["sources"]:
        if s["role"] not in ROLES:
            raise CorpusError(f"unknown role {s['role']!r} for {s['path']}")
        if s["role"] in EXAM_ROLES and s.get("layout", "current") not in LAYOUTS:
            raise CorpusError(f"unknown layout for {s['path']}")
        p = Path(s["path"])
        out.append({**s, "_file": p if p.is_absolute() else base / p})
    return out


def build_corpus(sources: list[dict[str, Any]], known_generated: set[str],
                 texts: dict[str, str] | None = None,
                 transcriptions: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """``texts`` (optional) receives the plain text of every used document, for the originality index."""
    transcriptions = transcriptions or {}
    seen: dict[str, int] = {}
    docs: list[dict[str, Any]] = []
    events: dict[str, dict[str, Any]] = {}
    for s in sources:
        f: Path = s["_file"]
        if not f.is_file():
            raise CorpusError(f"declared source is missing: {f}")
        sha, pages = _extract(_blob(f, s.get("member")), s["role"] in EXAM_ROLES)
        n_pages, tr = len(pages), transcriptions.get(sha)
        if tr is not None and s["role"] in EXAM_ROLES:
            pages = [{"page_no": 1, "text_plain": tr["text"], "text_math": tr["text"]}]
        text = "\n".join(p["text_plain"] for p in pages)
        d = {"doc_id": f"D-{sha[:12]}", "sha256": sha, "name": Path(s["member"]).name if s.get("member") else f.name,
             "text_source": "transcription" if tr else "text_layer", "role": s["role"], "pages": n_pages,
             "chars": len(text.strip()), "era": s.get("era"), "unit": s.get("unit"), "week": s.get("week"),
             "dated": None, "tasks": [], "status": "used", "reason": None, "event": None}
        if s["role"] not in EXAM_ROLES:
            stand = printed_date(fix_umlauts(text[:1500]))
            d["dated"] = stand.isoformat() if stand else None
        docs.append(d)
        gen = is_generated(sha, text, known_generated)
        if gen:
            d["status"], d["reason"] = "excluded", gen
            continue
        if sha in seen:
            d["status"], d["reason"] = "duplicate", f"same file as {docs[seen[sha]]['name']}"
            d["event"] = docs[seen[sha]]["event"]
            continue
        seen[sha] = len(docs) - 1
        if texts is not None:
            texts[d["doc_id"]] = text
        if s["role"] == "merged_container":
            d["status"], d["reason"] = "not_counted", "merged copy of documents that are listed individually"
            continue
        if s["role"] not in EXAM_ROLES:
            if d["chars"] < 40 * len(pages) and s["role"] != "lecture_notes":
                d["status"], d["reason"] = "unreadable", "no usable text layer"
            elif s["role"] in SHEET_ROLES:
                d["tasks"] = exercise_tasks(pages)
            continue
        kind = "midterm" if s["role"].startswith("midterm") else "final"
        readable = d["chars"] >= 200 * min(2, len(pages)) and (tr is not None or not s.get("unreadable"))
        rec: dict[str, Any] | None = None
        if readable:
            try:
                rec = segment_current(pages, kind) if s.get("layout", "current") == "current" else \
                    segment_legacy(pages, s.get("semester"))
            except ValueError as e:
                d["reason"] = f"segmentation failed: {e}"
        sem = rec["semester"] if rec else s.get("semester")
        if sem is None:
            raise CorpusError(f"{f.name}: semester unknown; declare it in the sources file")
        if s.get("semester") and s["semester"] != sem:
            raise CorpusError(f"{f.name}: declared {s['semester']}, printed {sem}")
        attempt = (rec or {}).get("attempt") or "main"
        key = f"{'MT' if kind == 'midterm' else 'KL'}-{sem}" + (f"-{attempt}" if kind == "midterm" else "")
        d["event"] = key
        ev = events.setdefault(key, {"event": key, "kind": kind, "semester": sem, "era": s.get("era"),
                                     "documents": [], "items": [], "flags": [], "readable": False,
                                     "exam_date": proxy_date(sem).isoformat(), "date_source": "semester_proxy",
                                     "attempt": attempt, "item_source": None, "total_points": None,
                                     "duration_minutes": None})
        if s.get("era") != ev["era"]:
            raise CorpusError(f"{f.name}: era differs from the other documents of {key}")
        if s["role"] in ("final_exam", "midterm") and any(x["role"] == s["role"] for x in ev["documents"]):
            raise CorpusError(f"{f.name}: {key} already has a different paper; two exams must not become one event")
        ev["documents"].append({"doc_id": d["doc_id"], "role": s["role"]})
        if rec is None:
            d["status"] = "unreadable"
            d["reason"] = s.get("unreadable") or d["reason"] or "no usable text layer"
            continue
        primary = s["role"] in ("final_exam", "midterm")
        # the paper is authoritative; a solution only supplies the items when the paper is unreadable
        if rec["items"] and (not ev["items"] or (primary and ev["item_source"] == "solution")):
            ev |= {k: rec[k] for k in ("exam_date", "date_source", "items", "flags", "total_points",
                                       "duration_minutes")}
            ev["examiner_printed"], ev["readable"] = rec["examiner_printed"], True
            ev["item_source"] = ("transcription" if tr else "paper") if primary else "solution"
    evs = sorted(events.values(), key=lambda e: (e["exam_date"], e["event"]))
    mark_reused_papers(evs)
    core = {"schema_version": SCHEMA_VERSION, "documents": docs, "events": evs}
    cid = "corpus-" + hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    return {"corpus_id": cid, **core, "summary": summary(core)}


def summary(core: dict[str, Any]) -> dict[str, Any]:
    ev = core["events"]
    return {"documents": dict(Counter(d["role"] for d in core["documents"])),
            "status": dict(Counter(d["status"] for d in core["documents"])),
            "finals": sum(e["kind"] == "final" for e in ev), "midterms": sum(e["kind"] == "midterm" for e in ev),
            "finals_readable": sum(e["kind"] == "final" and e["readable"] for e in ev),
            "finals_with_points": sum(e["kind"] == "final" and bool(e["total_points"]) for e in ev),
            "finals_repeating_an_earlier_paper": sum(e["kind"] == "final" and bool(e["same_content_as"]) for e in ev),
            "finals_by_era": dict(Counter(e["era"] for e in ev if e["kind"] == "final"))}


def write_corpus(corpus: dict[str, Any], root: Path | None = None) -> tuple[Path, bool]:
    out = (root or ROOT) / "corpus" / corpus["corpus_id"] / "corpus.json"
    if out.exists():
        return out, False
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(corpus, indent=1, ensure_ascii=False))
    return out, True


def load_corpus(corpus_id: str, root: Path | None = None) -> dict[str, Any]:
    p = (root or ROOT) / "corpus" / corpus_id / "corpus.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    core = {k: c[k] for k in ("schema_version", "documents", "events")}
    sha = hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    if c["corpus_id"] != f"corpus-{sha}" or corpus_id != c["corpus_id"]:
        raise CorpusError(f"{corpus_id}: content does not match its id (file was changed)")
    return c
