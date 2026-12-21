"""Link solution documents to the exercise sheets they solve, at sheet, task and subpart level.

Signals: content sheet number, task/subpart structure and boilerplate-free text similarity
(``exampredict.dedup`` char 5-gram TF-IDF). A link says which task a solution belongs to; it never
says the solution is correct (``correctness: not_assessed``). Linked solutions are derived material
of their sheet, never an independent vote.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from exampredict.dedup import best_matches


def strip_boilerplate(texts: dict[str, str], min_share: float = 0.5) -> dict[str, str]:
    """Remove lines that occur in at least ``min_share`` of the documents (letterheads, footers)."""
    if len(texts) < 3:
        return dict(texts)
    df: Counter[str] = Counter()
    for t in texts.values():
        df.update({ln.strip() for ln in t.splitlines() if ln.strip()})
    common = {ln for ln, c in df.items() if c >= min_share * len(texts)}
    return {k: "\n".join(ln for ln in t.splitlines() if ln.strip() and ln.strip() not in common)
            for k, t in texts.items()}


def _task_alignment(sol: dict[str, Any], sheet: dict[str, Any]) -> dict[str, Any]:
    st = [t for t in sol["tasks"] if t["text"]]
    sh = [t for t in sheet["tasks"] if t["text"]]
    if not st or not sh:
        return {"aligned": 0, "of": len(st)}
    ms = best_matches([t["text"] for t in st], [t["text"] for t in sh], threshold=0.0)
    aligned = sum(1 for m in ms if st[m.left]["number"] == sh[m.right]["number"])
    return {"aligned": aligned, "of": len(st)}


def link(sheets: dict[str, dict[str, Any]], solutions: dict[str, dict[str, Any]],
         texts: dict[str, str]) -> dict[str, Any]:
    """``sheets``/``solutions``: source id -> segmentation; ``texts``: source id -> full text."""
    clean = strip_boilerplate({k: texts[k] for k in [*sheets, *solutions]})
    sheet_ids = sorted(sheets)
    sims: dict[str, str | None] = {}
    if sheet_ids:
        for sid in sorted(solutions):
            m = best_matches([clean[sid]], [clean[s] for s in sheet_ids], threshold=0.0)
            sims[sid] = sheet_ids[m[0].right] if m else None
    links = []
    for sid in sorted(solutions):
        sol = solutions[sid]
        num = sol["container_number"]["value"]
        by_num = [s for s in sheet_ids if num is not None and sheets[s]["container_number"]["value"] == num]
        cand = by_num[0] if len(by_num) == 1 else None
        best = sims.get(sid)
        if cand is None:
            cand = best
        if cand is None:
            links.append({"solution": sid, "sheet": None, "confidence": "none", "signals": {},
                          "correctness": "not_assessed"})
            continue
        sheet = sheets[cand]
        sol_nums = [t["number"] for t in sol["tasks"]]
        sh_nums = [t["number"] for t in sheet["tasks"]]
        structure_equal = sol_nums == sh_nums and all(
            a["subparts"] == b["subparts"] for a, b in zip(sol["tasks"], sheet["tasks"]))
        signals = {"number_match": bool(by_num) and cand in by_num, "number_provenance":
                   sol["container_number"]["provenance"], "text_best_match": best == cand,
                   "structure_equal": structure_equal, "task_alignment": _task_alignment(sol, sheet)}
        votes = sum([signals["number_match"], signals["text_best_match"], structure_equal])
        conflict = best is not None and best != cand and signals["number_match"]
        conf = "ambiguous" if conflict else "clear" if votes == 3 else "probable" if votes == 2 else "ambiguous"
        tasks = []
        sh_by = {t["number"]: t for t in sheet["tasks"]}
        for t in sol["tasks"]:
            ref = sh_by.get(t["number"])
            if ref is None:
                tasks.append({"task": t["number"], "status": "no_matching_task"})
                continue
            have, want = set(t["subparts"]), set(ref["subparts"])
            status = "complete" if have == want else "partial" if have < want else \
                "complete" if not want and not have else "mismatch"
            tasks.append({"task": t["number"], "status": status, "subparts_solution": t["subparts"],
                          "subparts_sheet": ref["subparts"], "missing_subparts": sorted(want - have),
                          "extra_subparts": sorted(have - want)})
        missing_tasks = [n for n in sh_nums if n not in sol_nums]
        links.append({"solution": sid, "sheet": cand, "confidence": conf, "signals": signals, "tasks": tasks,
                      "missing_tasks": missing_tasks, "correctness": "not_assessed"})
    solved = {lk["sheet"] for lk in links if lk["sheet"] and lk["confidence"] in ("clear", "probable")}
    dup = [s for s, c in Counter(lk["sheet"] for lk in links if lk["sheet"]).items() if c > 1]
    return {"links": links, "sheets_without_solution": [s for s in sheet_ids if s not in solved],
            "sheets_with_several_solutions": sorted(dup)}
