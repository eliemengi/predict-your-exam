"""Independent reading of printed sources: formulas, tables and drawings are recovered from the LaTeX that a student sees.

Nothing here imports the constructing modules, so a task whose text or picture disagrees with its data cannot pass. The
drawing reader knows geometry only: boxes, lines, dots, negation circles and texts. Two lines are connected when an end of
one lies on the other or when a dot marks the crossing; a crossing without a dot is no connection."""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

EPS = 0.021


class ReadError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------------ formulas
_TOKEN = re.compile(r"\\overline|\\leftrightarrow|\\rightarrow|\\oplus|\\vee|\\wedge|\\,|\\;|\s+|[a-zA-Z](?:_\{?[0-9]+\}?)?|[01(){}]")
_BIN = {r"\leftrightarrow": "eqv", r"\rightarrow": "imp", r"\oplus": "xor"}


def formula(tex: str) -> tuple:
    toks, i = [], 0
    while i < len(tex):
        m = _TOKEN.match(tex, i)
        if not m:
            raise ReadError(f"unexpected text in a formula: {tex[i:i + 12]!r}")
        if m[0].strip() and m[0] not in (r"\,", r"\;"):
            toks.append(m[0])
        i = m.end()
    pos = 0

    def peek() -> str:
        return toks[pos] if pos < len(toks) else ""

    def take(want: str | None = None) -> str:
        nonlocal pos
        t = peek()
        if want is not None and t != want or not t:
            raise ReadError(f"expected {want!r}, found {t!r}")
        pos += 1
        return t

    def atom() -> tuple:
        t = take()
        if t == r"\overline":
            take("{")
            x = chain()
            take("}")
            return ("not", x)
        if t in "({" and t:
            x = chain()
            take(")" if t == "(" else "}")
            return x
        if t in ("0", "1"):
            return ("const", int(t))
        if t[0].isalpha():
            return ("var", re.sub(r"[_{}]", "", t))
        raise ReadError(f"unexpected {t!r}")

    def conj() -> tuple:
        xs = [atom()]
        while peek() == r"\wedge" or peek() and (peek()[0].isalpha() or peek() in ("(", "{", "0", "1", r"\overline")):
            if peek() == r"\wedge":
                take()
            xs.append(atom())
        return xs[0] if len(xs) == 1 else ("and", *xs)

    def disj() -> tuple:
        xs = [conj()]
        while peek() == r"\vee":
            take()
            xs.append(conj())
        return xs[0] if len(xs) == 1 else ("or", *xs)

    def chain() -> tuple:
        x = disj()
        seen = None
        while peek() in _BIN:
            op = take()
            if seen and (op != seen or op == r"\rightarrow"):
                raise ReadError("operators without parentheses")
            seen, x = op, (_BIN[op], x, disj())
        return x
    out = chain()
    if pos != len(toks):
        raise ReadError(f"rest after a formula: {toks[pos:pos + 3]}")
    return out


def truth(e: tuple, env: dict[str, int]) -> int:
    k = e[0]
    if k == "var":
        return env[e[1]]
    if k == "const":
        return e[1]
    if k == "not":
        return 0 if truth(e[1], env) else 1
    if k == "and":
        return min(truth(x, env) for x in e[1:])
    if k == "or":
        return max(truth(x, env) for x in e[1:])
    a, b = truth(e[1], env), truth(e[2], env)
    return {"xor": (a + b) % 2, "eqv": 1 - (a + b) % 2, "imp": max(1 - a, b)}[k]


def names_in(e: tuple) -> set[str]:
    if e[0] == "var":
        return {e[1]}
    return set().union(set(), *(names_in(x) for x in e[1:] if isinstance(x, tuple)))


def column(e: tuple, names: list[str]) -> list[int]:
    return [truth(e, dict(zip(names, r))) for r in itertools.product((0, 1), repeat=len(names))]


# -------------------------------------------------------------------------------------------------------- tables
def tables(tex: str) -> list[list[list[str]]]:
    """Cells of every ``tabular`` without rules and dollar signs."""
    out = []
    for m in re.finditer(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}", tex, flags=re.S):
        body = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)", " ", m[1])
        rows = [[c.strip().strip("$").strip() for c in r.split("&")] for r in re.split(r"\\\\(?:\[[^\]]*\])?", body)]
        out.append([r for r in rows if any(r)])
    return out


# ------------------------------------------------------------------------------------------------------ drawings
_NUM = r"-?\d+(?:\.\d+)?"
_PT = re.compile(rf"\(({_NUM}),({_NUM})\)")
_RECT = re.compile(rf"\\draw\[zbox\] \(({_NUM}),({_NUM})\) rectangle \(({_NUM}),({_NUM})\);")
_LINE = re.compile(r"\\draw\[z(wire|signal|answer|bar)\] ((?:\([^)]*\)(?: -- )?)+);")
_DOT = re.compile(rf"\\fill\[zdot\] \(({_NUM}),({_NUM})\)")
_RING = re.compile(rf"\\draw\[zring\] \(({_NUM}),({_NUM})\)")
_TRI = re.compile(rf"\\draw\[zedge\] \(({_NUM}),({_NUM})\)")
_TEXT = re.compile(rf"\\node\[z(\w+)\] at \(({_NUM}),({_NUM})\) \{{(.*?)\}};")
RING = 0.09                                       # radius of a negation circle


@dataclass
class Picture:
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    lines: list[tuple[str, list[tuple[float, float]]]] = field(default_factory=list)
    dots: list[tuple[float, float]] = field(default_factory=list)
    rings: list[tuple[float, float]] = field(default_factory=list)
    edges: list[tuple[float, float]] = field(default_factory=list)
    texts: list[tuple[str, float, float, str]] = field(default_factory=list)


def picture(tex: str) -> Picture:
    p = Picture()
    known = 0
    for line in (x.strip() for x in tex.splitlines()):
        if not line or line.startswith((r"\begin{", r"\end{", r"\par", "%")):
            continue
        if m := _RECT.fullmatch(line):
            x0, y0, x1, y1 = map(float, m.groups())
            p.boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        elif m := _LINE.fullmatch(line):
            p.lines.append((m[1], [(float(a), float(b)) for a, b in _PT.findall(m[2])]))
        elif m := _DOT.match(line):
            p.dots.append((float(m[1]), float(m[2])))
        elif m := _RING.match(line):
            p.rings.append((float(m[1]), float(m[2])))
        elif m := _TRI.match(line):
            p.edges.append((float(m[1]), float(m[2])))
        elif m := _TEXT.fullmatch(line):
            p.texts.append((m[1], float(m[2]), float(m[3]), m[4]))
        elif not line.startswith((r"\fill[zshade", r"\draw[zgrid", r"\draw[zblock")):
            raise ReadError(f"unknown drawing element: {line[:60]}")
        known += 1
    if not known:
        raise ReadError("no drawing")
    return p


def _near(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) < EPS and abs(a[1] - b[1]) < EPS


def _on(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    (x, y), (x0, y0), (x1, y1) = p, a, b
    if abs(x0 - x1) < EPS:
        return abs(x - x0) < EPS and min(y0, y1) - EPS < y < max(y0, y1) + EPS
    if abs(y0 - y1) < EPS:
        return abs(y - y0) < EPS and min(x0, x1) - EPS < x < max(x0, x1) + EPS
    raise ReadError("a wire is neither horizontal nor vertical")


def netlist(tex: str) -> dict[str, Any]:
    """Circuit in a drawing: ``{"inputs", "outputs": {name: source}, "gates": [{"type", "in": [(source, negated)], "neg"}],
    "cells": [{"type", "pins": {pin: (source, negated)}, "edge", "neg_clock", "name"}]}``. A source is an input name, ``("g", i)`` or
    ``("q", i)`` / ``("qn", i)`` for the outputs of a memory cell. Raises on open pins, double drivers and unclear geometry."""
    p = picture(tex)
    segs, wires = [], [pts for k, pts in p.lines if k == "wire"]
    group = list(range(len(wires)))

    def find(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i
    for i, w in enumerate(wires):
        segs += [(i, a, b) for a, b in zip(w, w[1:])]
    for i, w in enumerate(wires):
        for end in (w[0], w[-1]):
            for j, a, b in segs:
                if j != i and _on(end, a, b):
                    inner = not any(_near(end, e) for e in (wires[j][0], wires[j][-1]))
                    if inner and not any(_near(end, d) for d in p.dots):
                        raise ReadError(f"wire ends on another wire without a dot at {end}")
                    group[find(i)] = find(j)
    for d in p.dots:
        hit = {i for i, a, b in segs if _on(d, a, b)}
        if len(hit) < 1:
            raise ReadError(f"dot without a wire at {d}")
        first = min(hit)
        for i in hit:
            group[find(i)] = find(first)
    for (i, a, b), (j, c, e) in itertools.combinations(segs, 2):      # collinear overlap of different nets is unreadable
        if find(i) != find(j):
            for u, v in ((0, 1), (1, 0)):
                if abs(a[u] - b[u]) < EPS and abs(c[u] - e[u]) < EPS and abs(a[u] - c[u]) < EPS and \
                        min(max(a[v], b[v]), max(c[v], e[v])) - max(min(a[v], b[v]), min(c[v], e[v])) > -EPS:
                    raise ReadError(f"two nets lie on each other near {a}")
    for i, a, b in segs:                                              # no wire may run through a box
        for x0, y0, x1, y1 in p.boxes:
            lo, hi = (min(a[0], b[0]), min(a[1], b[1])), (max(a[0], b[0]), max(a[1], b[1]))
            if lo[0] < x1 - EPS and hi[0] > x0 + EPS and lo[1] < y1 - EPS and hi[1] > y0 + EPS:
                raise ReadError(f"a wire runs through a box near {a}")
    ends = [(find(i), e) for i, w in enumerate(wires) for e in (w[0], w[-1])]
    drivers: dict[int, list[Any]] = {}
    gates, cells, loads, outputs, used_rings = [], [], [], {}, set()

    def ring_at(x: float, y: float) -> int | None:
        return next((k for k, r in enumerate(p.rings) if _near(r, (x, y))), None)

    for b, (x0, y0, x1, y1) in enumerate(p.boxes):
        inside = [(k, x, y, t) for k, x, y, t in p.texts if x0 - EPS < x < x1 + EPS and y0 - EPS < y < y1 + EPS]
        left = sorted({(round(e[1], 2), n, ring_at(x0 - RING, e[1])) for n, e in ends
                       if y0 < e[1] < y1 and (abs(e[0] - x0) < EPS or abs(e[0] - (x0 - 2 * RING)) < EPS and ring_at(x0 - RING, e[1]) is not None)},
                      key=lambda t: -t[0])
        right = sorted({(round(e[1], 2), n, ring_at(x1 + RING, e[1])) for n, e in ends
                        if y0 < e[1] < y1 and (abs(e[0] - x1) < EPS or abs(e[0] - (x1 + 2 * RING)) < EPS and ring_at(x1 + RING, e[1]) is not None)},
                       key=lambda t: -t[0])
        used_rings |= {r for _, _, r in (*left, *right) if r is not None}
        sym = [t for k, _, _, t in inside if k == "sym"]
        pins = [(y, t) for k, _, y, t in inside if k == "pin"]
        if sym:
            if len(sym) != 1 or len(right) != 1 or not left:
                raise ReadError(f"gate with {len(left)} inputs and {len(right)} outputs")
            kind = {r"$\&$": "and", r"${\geq}1$": "or", "${=}1$": "xor", "$=$": "eqv", "$1$": "buf"}.get(sym[0])
            if kind is None:
                raise ReadError(f"unknown gate symbol {sym[0]!r}")
            g = {"type": kind, "in": [(n, r is not None) for _, n, r in left], "neg": right[0][2] is not None}
            drivers.setdefault(right[0][1], []).append(("g", len(gates)))
            gates.append(g)
            loads += [n for n, _ in g["in"]]
        elif pins:
            at = {t: next(((n, r is not None) for y2, n, r in left if abs(y2 - y) < EPS), None) for y, t in pins}
            if any(v is None for v in at.values()) or len(left) != len(pins):
                raise ReadError(f"open pin at a memory cell: {at}")
            name = next((t for k, x, y, t in p.texts if k == "name" and x0 - EPS < x < x1 + EPS and 0 < y - y1 < 0.4), None)
            name = re.sub(r"[${}_]", "", name) if name else None
            edge = any(abs(e[0] - x0) < EPS and y0 < e[1] < y1 for e in p.edges)
            cells.append({"pins": at, "edge": edge, "name": name})
            if len(right) > 2 or len({r is None for _, _, r in right}) != len(right):
                raise ReadError("unclear outputs of a memory cell")
            for _, n, r in right:
                drivers.setdefault(n, []).append(("q" if r is None else "qn", len(cells) - 1))
            loads += [n for n, _ in at.values()]
        else:
            raise ReadError("a box without a symbol")
    if len(used_rings) != len(p.rings):
        raise ReadError("a negation circle belongs to no pin")
    inputs = []
    for k, x, y, t in p.texts:
        if k not in ("inp", "out"):
            continue
        name = re.sub(r"[${}_]", "", t)
        hit = {n for n, e in ends if abs(e[1] - y) < EPS and abs(e[0] - x) < EPS}
        if len(hit) != 1:
            raise ReadError(f"label {name} touches {len(hit)} nets")
        if k == "inp":
            drivers.setdefault(hit.pop(), []).append(name)
            if name not in inputs:
                inputs.append(name)
        else:
            outputs[name] = hit.pop()
    if bad := [d for d in drivers.values() if len(set(map(str, d))) != 1]:
        raise ReadError(f"net with several drivers {bad[:2]}")
    src = {n: d[0] for n, d in drivers.items()}
    if any(n not in src for n in [*loads, *outputs.values()]):
        raise ReadError("an input or output has no driver")
    for g in gates:
        g["in"] = [(src[n], r) for n, r in g["in"]]
    for c in cells:
        c["pins"] = {t: (src[n], r) for t, (n, r) in c["pins"].items()}
    return {"inputs": inputs, "gates": gates, "cells": cells, "outputs": {k: src[n] for k, n in outputs.items()}}


def settle(net: dict[str, Any], env: dict[str, int], state: dict[int, int] | None = None) -> dict[Any, int]:
    """Values of all sources for given inputs and cell states; refuses combinational loops."""
    val: dict[Any, int] = dict(env)
    for i, q in (state or {}).items():
        val[("q", i)], val[("qn", i)] = q, 1 - q
    todo = list(range(len(net["gates"])))
    while todo:
        ready = [i for i in todo if all(s in val for s, _ in net["gates"][i]["in"])]
        if not ready:
            raise ReadError("combinational loop")
        for i in ready:
            g = net["gates"][i]
            xs = [val[s] ^ int(r) for s, r in g["in"]]
            v = {"and": min(xs), "or": max(xs), "xor": sum(xs) % 2, "eqv": 1 - sum(xs) % 2, "buf": xs[0]}[g["type"]]
            val[("g", i)] = v ^ int(g["neg"])
            todo.remove(i)
    return val


def output_table(net: dict[str, Any], names: list[str], out: str) -> list[int]:
    return [settle(net, dict(zip(names, r)))[net["outputs"][out]] for r in itertools.product((0, 1), repeat=len(names))]


def waves(tex: str, unit: float, height: float) -> dict[str, list[int]]:
    """Signals of a timing diagram by label: one value per slot. The label stands left of the line at half its height, so it
    also fixes the zero level of a constant signal."""
    p = picture(tex)
    out: dict[str, list[int]] = {}
    for kind, pts in p.lines:
        if kind not in ("signal", "answer"):
            continue
        x0 = pts[0][0]
        lab = [(y - height / 2, t) for k, x, y, t in p.texts if k == "sig" and x < x0 and
               all(min(abs(b - y + height / 2), abs(b - y - height / 2)) < EPS for _, b in pts)]
        if len(lab) != 1:
            raise ReadError(f"signal without a unique label: {lab}")
        base, name = lab[0][0], re.sub(r"[${}_]", "", lab[0][1])
        vals = []
        for i in range(round((pts[-1][0] - x0) / unit)):
            mid = x0 + (i + 0.5) * unit
            y = next((c[1] for c, d in zip(pts, pts[1:]) if abs(c[1] - d[1]) < EPS and c[0] - EPS < mid < d[0] + EPS), None)
            if y is None:
                raise ReadError("gap in a signal")
            vals.append(int(y > base + height / 2))
        if name in out:
            raise ReadError(f"two signals with the label {name}")
        out[name] = vals
    return out


def kv_map(tex: str) -> tuple[list[str], dict[tuple[int, ...], str]]:
    """Variables and cells of a KV diagram. Which rows and columns belong to a variable is taken from the printed bars."""
    p = picture(tex)
    cells = [(x, y, t.strip("$")) for k, x, y, t in p.texts if k == "cell"]
    if not cells:
        raise ReadError("no cells")
    bars = {}
    for k, x, y, t in p.texts:
        if k == "barname":
            hit = [pts for kind, pts in p.lines if kind == "bar" and min(abs(x - pts[0][0]), abs(y - pts[0][1])) < 0.35 and
                   abs(x - (pts[0][0] + pts[-1][0]) / 2) < 0.35 and abs(y - (pts[0][1] + pts[-1][1]) / 2) < 0.35]
            if len(hit) != 1:
                raise ReadError(f"variable {t} has {len(hit)} bars")
            bars[re.sub(r"[${}_]", "", t)] = hit[0]
    names = sorted(bars)
    out: dict[tuple[int, ...], str] = {}
    for x, y, t in cells:
        key = []
        for v in names:
            (xa, ya), (xb, yb) = bars[v][0], bars[v][-1]
            key.append(int(min(xa, xb) < x < max(xa, xb)) if abs(ya - yb) < EPS else int(min(ya, yb) < y < max(ya, yb)))
        if tuple(key) in out:
            raise ReadError("two cells for one combination of the variables")
        out[tuple(key)] = t
    if len(out) != 2 ** len(names):
        raise ReadError("the map is incomplete")
    return names, out
