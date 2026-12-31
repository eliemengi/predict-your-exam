"""No task may reuse the numbers of a known exam, exercise, solution or slide.

The private index holds, per document, the sequence of numbers in its text (absolute values, because PDF text loses
minus signs). A generated matrix, polynomial or permutation is rejected if its numbers occur as a contiguous run in
row or column order; the task is then drawn again. Paraphrased or structurally similar tasks are not detected."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

MIN_LENGTH = 3


def numbers(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", text) if len(x) < 10]


def bit_strings(text: str) -> list[str]:
    """Runs of 0 and 1, with or without separators ('1 0 1', '1, 0, 1', '101')."""
    return [s for s in (re.sub(r"[^01]", "", m) for m in re.findall(r"(?<!\d)[01](?:[ ,;\n]*[01])+(?!\d)", text))
            if len(s) >= 6]


def variants(seq: list[int]) -> list[list[int]]:
    """The sequence itself and, for every matrix shape, its column order."""
    s = [abs(int(x)) for x in seq]
    out = [s]
    for r in range(2, len(s)):
        if len(s) % r == 0:
            c = len(s) // r
            t = [s[i * c + j] for j in range(c) for i in range(r)]
            if t not in out:
                out.append(t)
    return out


class Index:
    def __init__(self, docs: dict[str, dict[str, Any]]):
        self.docs = docs
        self._runs = {d: "," + ",".join(map(str, v["numbers"])) + "," for d, v in docs.items()}

    @staticmethod
    def from_texts(texts: dict[str, str]) -> Index:
        return Index({d: {"numbers": numbers(t), "bits": bit_strings(t)} for d, t in texts.items()})

    def add_exam(self, name: str, objects: list[list[int]]) -> None:
        for i, o in enumerate(objects):
            self._runs[f"{name}#{i}"] = "," + ",".join(str(abs(x)) for x in o) + ","

    def hits(self, seq: list[int]) -> list[str]:
        if len(seq) < MIN_LENGTH:
            return []
        keys = ["," + ",".join(map(str, v)) + "," for v in variants(seq)]
        out = [d for d, run in self._runs.items() if any(k in run for k in keys)]
        if len(seq) >= 6 and set(seq) <= {0, 1}:
            b = "".join(map(str, seq))
            out += [d for d, v in self.docs.items() if any(b in x for x in v["bits"])]
        return sorted(set(out))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.docs), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> Index:
        return Index(json.loads(path.read_text(encoding="utf-8")))
