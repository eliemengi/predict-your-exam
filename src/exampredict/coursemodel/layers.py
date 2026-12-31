"""Separation of question and solution layers of a paper by colour (read-only).

Some lecturers publish one document that holds the question in black and the worked solution in a second
colour. This module splits the text spans and vector drawings of a page into layers. It never changes a
document and never guesses: what cannot be assigned stays in ``unclear`` and lowers the quality value.

``hidden`` holds text that a reader does not see (white on white). A "paper without solution" was often made
by painting the solution white, so hidden text is treated as solution text and never as part of a question.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from exampredict.ingest import pdf_worker

LAYERS = ("question", "solution", "hidden", "unclear")
_TASK = re.compile(r"^\s*Aufgabe\s+(\d{1,2})\b\s*:?")


def rgb(colour: int | tuple | list | None) -> tuple[float, float, float] | None:
    """Colour as three values from 0 to 1. PyMuPDF gives an integer for text and a tuple for drawings."""
    if colour is None:
        return None
    if isinstance(colour, int):
        return ((colour >> 16) & 255) / 255, ((colour >> 8) & 255) / 255, (colour & 255) / 255
    if len(colour) == 1:
        return (colour[0],) * 3
    if len(colour) == 4:
        c, m, y, k = colour
        return (1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)
    return tuple(colour)[:3]


def layer(colour: int | tuple | list | None) -> str:
    """Layer of one colour: neutral dark = question, blue = solution, near white = hidden, else unclear."""
    value = rgb(colour)
    if value is None:
        return "unclear"
    r, g, b = value
    if min(value) >= 0.93:
        return "hidden"
    if b >= 0.45 and b - r >= 0.3 and b - g >= 0.15:
        return "solution"
    return "question" if max(value) - min(value) <= 0.12 else "unclear"


@dataclass
class Layered:
    """Lines per layer with the page number, and counted drawings and images."""

    lines: dict[str, list[tuple[int, str]]] = field(default_factory=lambda: {k: [] for k in LAYERS})
    drawings: Counter = field(default_factory=Counter)
    images: int = 0
    pages: int = 0

    def text(self, name: str) -> str:
        return "\n".join(t for _, t in self.lines[name])

    @property
    def characters(self) -> dict[str, int]:
        return {k: sum(len(t.strip()) for _, t in v) for k, v in self.lines.items()}

    @property
    def scan(self) -> bool:
        """No text layer at all: only a person or an assisted visual reading can use the document."""
        return sum(self.characters.values()) < 40 * max(1, self.pages)

    @property
    def has_solution_layer(self) -> bool:
        return self.characters["solution"] >= 200 or self.drawings["solution"] >= 60

    def quality(self) -> dict:
        n = self.characters
        total = sum(n.values())
        return {"characters": n, "drawings": dict(self.drawings), "images": self.images, "scan": self.scan,
                "unclear_share": round(n["unclear"] / total, 4) if total else None,
                "hidden_text": n["hidden"] >= 200}


def split_document(blob: bytes, *, max_pages: int = 60, worker: pdf_worker.PdfWorker | None = None) -> Layered:
    """Split the bytes of a PDF; it is parsed in the bounded process of ``pdf_worker``. A line with spans of several
    layers contributes to each of them."""
    content = (worker or pdf_worker.shared()).spans(blob, max_pages)["content"]
    out = Layered(pages=len(content))
    for number, page in enumerate(content, 1):
        out.images += page["images"]
        for line in page["lines"]:
            parts: dict[str, list[str]] = {}
            for colour, text in line:
                if text.strip():
                    parts.setdefault(layer(colour), []).append(text)
            for name, texts in parts.items():
                out.lines[name].append((number, "".join(texts).rstrip()))
        for colour in page["drawings"]:
            out.drawings[layer(colour)] += 1
    return out


def tasks(layered: Layered, name: str = "question") -> dict[str, list[tuple[int, str]]]:
    """Lines of one layer per printed task number. Lines before the first task are under ``"0"``."""
    out: dict[str, list[tuple[int, str]]] = {"0": []}
    current = "0"
    for page, line in layered.lines[name]:
        found = _TASK.match(line)
        if found:
            current = found[1]
        out.setdefault(current, []).append((page, line))
    return out
