"""Drawings from structured objects: circuits, KV diagrams, timing diagrams. No free drawing instructions.

A circuit is laid out in columns. Signals that pass a column get their own slot, and every net has its own vertical track
between two columns, so two nets can cross but never lie on each other. The result is a list of simple elements in a fixed
line format; :mod:`.reader` recovers the circuit from exactly these lines."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any

from exampredict.capabilities.digital.expr import Cube, covers, name_tex, rows

STYLE = (r"\begin{tikzpicture}[x=1cm,y=1cm,line width=0.4pt,zbox/.style={fill=white},zwire/.style={},zsignal/.style={line width=0.8pt},"
         r"zanswer/.style={line width=0.8pt,blue!70!black},zbar/.style={|-|,line width=0.4pt},zdot/.style={},zring/.style={fill=white},zedge/.style={},"
         r"zgrid/.style={gray!50,line width=0.3pt},zshade/.style={blue!45,fill opacity=0.22},zblock/.style={blue!70!black,line width=0.7pt,rounded corners=3pt},"
         r"zsym/.style={inner sep=0pt,font=\small},zpin/.style={inner sep=0pt,font=\footnotesize,anchor=west},zname/.style={inner sep=0pt,font=\small},"
         r"zinp/.style={inner sep=1.5pt,anchor=east,font=\small},zout/.style={inner sep=1.5pt,anchor=west,font=\small},zcell/.style={inner sep=0pt},"
         r"zbarname/.style={inner sep=1pt,fill=white,font=\small},zsig/.style={inner sep=1pt,anchor=east,font=\small},znote/.style={inner sep=1pt,font=\footnotesize}]")
RING = 0.09
SYMBOL = {"and": r"$\&$", "or": r"${\geq}1$", "xor": "${=}1$", "eqv": "$=$", "buf": "$1$"}


class DrawError(ValueError):
    """The layout found no unambiguous drawing; the caller draws another object."""


def _p(x: float, y: float) -> str:
    return f"({x:.2f},{y:.2f})"


@dataclass
class Canvas:
    items: list[str] = field(default_factory=list)

    def wire(self, *pts: tuple[float, float], kind: str = "wire") -> None:
        clean = [pts[0]]
        for q in pts[1:]:
            if abs(q[0] - clean[-1][0]) > 0.005 or abs(q[1] - clean[-1][1]) > 0.005:
                clean.append(q)
        if len(clean) > 1:
            self.items.append(rf"\draw[z{kind}] " + " -- ".join(_p(*q) for q in clean) + ";")

    def box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.items.append(rf"\draw[zbox] {_p(x0, y0)} rectangle {_p(x1, y1)};")

    def dot(self, x: float, y: float) -> None:
        self.items.append(rf"\fill[zdot] {_p(x, y)} circle (0.05);")

    def ring(self, x: float, y: float) -> None:
        self.items.append(rf"\draw[zring] {_p(x, y)} circle ({RING});")

    def edge(self, x: float, y: float) -> None:
        self.items.append(rf"\draw[zedge] {_p(x, y)} ++(0,0.11) -- ++(0.17,-0.11) -- ++(-0.17,-0.11);")

    def text(self, kind: str, x: float, y: float, t: str) -> None:
        self.items.append(rf"\node[z{kind}] at {_p(x, y)} {{{t}}};")

    def tex(self) -> str:
        return "\n".join([STYLE, *self.items, r"\end{tikzpicture}"])


# ------------------------------------------------------------------------------------------------------- circuits
@dataclass
class Gate:
    kind: str                                    # and | or | xor | eqv | buf
    inputs: list[tuple[Any, bool]]               # (source, negated); a source is an input name, ("g", i), ("q", i) or ("qn", i)
    neg: bool = False


@dataclass
class Cell:
    """Memory cell. ``pins``: upper to lower, e.g. ``{"1D": source}``; the clock pin is ``C1``."""
    pins: dict[str, Any]
    name: str
    edge: bool = True
    neg_clock: bool = False
    show_qn: bool = False


@dataclass
class Circuit:
    inputs: list[str]
    gates: list[Gate]
    outputs: dict[str, Any]
    cells: list[Cell] = field(default_factory=list)


W, PITCH, CHAN = 0.8, 0.42, 0.34                 # width of a gate, distance of two pins, distance of two tracks


def circuit_tex(c: Circuit) -> str:
    """Try some vertical orders with a fixed random source and keep the drawing with the fewest crossings and bends."""
    rng = random.Random(len(c.gates) * 1000 + len(c.inputs))
    best: tuple[float, str] | None = None
    fail = "no layout"
    for k in range(60):
        try:
            cost, canvas = _layout(c, rng if k else None)
        except DrawError as e:
            fail = str(e)
            continue
        if best is None or cost < best[0] - 1e-9:
            best = (cost, canvas.tex())
    if best is None:
        raise DrawError(fail)
    return best[1]


def _level(c: Circuit) -> list[int]:
    lev: dict[int, int] = {}

    def of(i: int) -> int:
        if i not in lev:
            lev[i] = 1 + max((of(s[1]) if isinstance(s, tuple) and s[0] == "g" else 0) for s, _ in c.gates[i].inputs)
        return lev[i]
    return [of(i) for i in range(len(c.gates))]


def _layout(c: Circuit, rng: random.Random | None) -> tuple[float, Canvas]:
    lev = _level(c)
    last = max(lev, default=0) + (1 if c.cells else 0)
    starts: list[Any] = [*c.inputs]
    used = {s for g in c.gates for s, _ in g.inputs} | {s for x in c.cells for p, s in x.pins.items() if p != "C1"}
    back = [s for i in range(len(c.cells)) for s in (("q", i), ("qn", i)) if s in used]
    starts += back
    # consumers of every source: (column, node, pin index)
    nodes: list[list[Any]] = [[] for _ in range(last + 2)]
    nodes[0] = starts
    for i, x in enumerate(lev):
        nodes[x].append(("gate", i))
    if c.cells:
        nodes[last] += [("cell", i) for i in range(len(c.cells))]
    outs = [(n, s) for n, s in c.outputs.items()]
    nodes[last + 1] = [("out", n) for n, _ in outs]
    col_of = {s: 0 for s in starts} | {("g", i): x for i, x in enumerate(lev)} | \
        {("q", i): last for i in range(len(c.cells))} | {("qn", i): last for i in range(len(c.cells))}
    need: list[tuple[Any, int, Any, int]] = []           # source, column, node, pin
    for i, g in enumerate(c.gates):
        need += [(s, lev[i], ("gate", i), k) for k, (s, _) in enumerate(g.inputs)]
    for i, x in enumerate(c.cells):
        need += [(s, last, ("cell", i), k) for k, (p, s) in enumerate(x.pins.items()) if p != "C1"]
    src_col = {s: (0 if s in back else col_of[s]) for s in {n[0] for n in need}}
    need += [(s, last + 1, ("out", n), 0) for n, s in outs]
    for s in {n[0] for n in need}:                        # slots for signals that pass a column
        far = max(col for s2, col, node, _ in need if s2 == s and not (s in back and node[0] == "out"))\
            if any(s2 == s and not (s in back and node[0] == "out") for s2, _, node, _ in need) else 0
        for col in range(src_col.get(s, col_of[s]) + 1, far):
            nodes[col].append(("pass", s))
    # vertical order: average position of the sources, optionally disturbed
    pos: dict[Any, float] = {}
    for k, s in enumerate(starts):
        pos[(0, s)] = k
    if rng and len(starts) > 2 and rng.random() < 0.3 and back:
        order = starts[:]
        rng.shuffle(order)
        nodes[0] = order
        pos = {(0, s): k for k, s in enumerate(order)}

    def srcs(node: Any) -> list[Any]:
        kind, x = node
        return [s for s, _ in c.gates[x].inputs] if kind == "gate" else [s for p, s in c.cells[x].pins.items() if p != "C1"] if kind == "cell" else [x]
    where: dict[Any, float] = {s: pos[(0, s)] for s in nodes[0]}
    for col in range(1, last + 1):
        def bary(nd: Any) -> float:
            v = [where.get(s, 0.0) for s in srcs(nd)]
            return sum(v) / len(v) + (rng.uniform(-1.2, 1.2) if rng else 0.0)
        nodes[col].sort(key=bary)
        for k, nd in enumerate(nodes[col]):
            if nd[0] == "gate":
                where[("g", nd[1])] = k * 1.5
            elif nd[0] == "cell":
                where[("q", nd[1])] = k * 1.5
    # coordinates
    height = {}
    for col in range(last + 1):
        for nd in nodes[col]:
            key = (col, nd)
            height[key] = PITCH * max(2, len(c.gates[nd[1]].inputs)) if col and nd[0] == "gate" else 1.65 if col and nd[0] == "cell" else 0.0
    total = [sum(max(height[(col, nd)], 0.12) + 0.5 for nd in nodes[col]) for col in range(last + 1)]
    H = max(total)
    top: dict[Any, float] = {}
    for col in range(last + 1):
        gap = (H - sum(height[(col, nd)] for nd in nodes[col])) / (len(nodes[col]) + 1)
        y = H - gap
        for k, nd in enumerate(nodes[col]):
            top[(col, nd)] = round(y + 0.013 * ((col * 7 + k * 3) % 5 - 2), 2)
            y -= height[(col, nd)] + gap
    pin_y: dict[Any, float] = {}
    out_y: dict[tuple[int, Any], float] = {}
    for col in range(last + 1):
        if col:
            _align(c, nodes[col], col, top, height, out_y, H)
        for nd in nodes[col]:
            t = top[(col, nd)]
            if col == 0:
                out_y[(0, nd)] = t
            elif nd[0] == "pass":
                out_y[(col, nd[1])] = t
                pin_y[(col, nd, 0)] = t
            elif nd[0] == "gate":
                g = c.gates[nd[1]]
                n = len(g.inputs)
                h = height[(col, nd)]
                idx = sorted(range(n), key=lambda k: -out_y.get((col - 1, g.inputs[k][0]), 0.0))   # equivalent pins: no needless crossing
                for r, k in enumerate(idx):
                    pin_y[(col, nd, k)] = round(t - h * (r + 0.5) / n, 2)
                out_y[(col, ("g", nd[1]))] = round(t - h / 2, 2) + (0.0 if n % 2 == 0 else 0.03)
            else:
                pin_y[(col, nd, 0)] = round(t - 0.3, 2)
                if len(c.cells[nd[1]].pins) == 3:
                    pin_y[(col, nd, 1)] = round(t - 0.3, 2)
                names = list(c.cells[nd[1]].pins)
                for k, p in enumerate(names):
                    pin_y[(col, nd, k)] = round(t - (0.3 if k == 0 else 0.65 if p == "C1" and len(names) == 3 or len(names) == 2 and k == 1 else 1.0), 2)
                if len(names) == 2:
                    pin_y[(col, nd, 1)] = round(t - 0.95, 2)
                out_y[(col, ("q", nd[1]))] = round(t - 0.3, 2) - 0.03
                out_y[(col, ("qn", nd[1]))] = round(t - 0.95, 2) - 0.03
    cv, cost, x = Canvas(), 0.0, 0.0
    left_out = 0.0
    n_back = len(back)
    x_right = x
    for col in range(1, last + 1):                        # channel between column col-1 and col
        nets: dict[Any, list[float]] = {}
        for s, cc, nd, k in need:
            if cc == col and nd[0] != "out" or cc == col and nd[0] == "out":
                nets.setdefault(s, []).append(pin_y[(col, nd, k)])
        for nd in nodes[col]:
            if nd[0] == "pass":
                nets.setdefault(nd[1], []).append(pin_y[(col, nd, 0)])
        clk = 0.75 if c.cells and col == last else 0.0
        x_next = _channel(cv, nets, {s: out_y[(col - 1, s)] for s in nets}, x_right, clk)
        cost += x_next[1]
        x_next_x = x_next[0]
        for nd in nodes[col]:
            t = top[(col, nd)]
            if nd[0] == "pass":
                cv.wire((x_next_x, t), (x_next_x + W + (0.3 if clk else 0.0) + 2 * RING, t))
            elif nd[0] == "gate":
                g, h = c.gates[nd[1]], height[(col, nd)]
                cv.box(x_next_x, t - h, x_next_x + W, t)
                cv.text("sym", x_next_x + W / 2, t - 0.22, SYMBOL[g.kind])
                for k, (_, r) in enumerate(g.inputs):
                    if r:
                        cv.ring(x_next_x - RING, pin_y[(col, nd, k)])
                yo = out_y[(col, ("g", nd[1]))]
                if g.neg:
                    cv.ring(x_next_x + W + RING, yo)
                cv.wire((x_next_x + W + (2 * RING if g.neg else 0), yo), (x_next_x + W + (0.3 if clk else 0.0) + 2 * RING + 0.02, yo))
            else:
                cell = c.cells[nd[1]]
                w = W + 0.3
                cv.box(x_next_x, t - 1.3, x_next_x + w, t)
                cv.text("name", x_next_x + w / 2, t + 0.17, f"${name_tex(cell.name)}$")
                for k, p in enumerate(cell.pins):
                    yp = pin_y[(col, nd, k)]
                    cv.text("pin", x_next_x + (0.21 if p == "C1" and cell.edge else 0.08), yp, p)
                    if p == "C1":
                        if cell.edge:
                            cv.edge(x_next_x, yp)
                        if cell.neg_clock:
                            cv.ring(x_next_x - RING, yp)
                        cv.wire((x_next_x - 0.45, yp), (x_next_x - (2 * RING if cell.neg_clock else 0), yp))
                        cv.text("inp", x_next_x - 0.45, yp, "$clk$")
                qy = out_y[(col, ("q", nd[1]))]
                if ("q", nd[1]) in used or ("q", nd[1]) in [s for _, s in outs]:
                    cv.wire((x_next_x + w, qy), (x_next_x + w + 2 * RING + 0.02, qy))
                if ("qn", nd[1]) in used or ("qn", nd[1]) in [s for _, s in outs]:
                    qn = out_y[(col, ("qn", nd[1]))]
                    cv.ring(x_next_x + w + RING, qn)
                    cv.wire((x_next_x + w + 2 * RING, qn), (x_next_x + w + 2 * RING + 0.02, qn))
        # negated pins: the channel ends at the circle, everything else at the box
        _shift_rings(cv, c, nodes[col], pin_y, col, x_next_x)
        x_right = x_next_x + W + (0.3 if clk else 0.0) + 2 * RING + 0.02
    # inputs on the left, feedback loops around the drawing, outputs on the right
    tracks = {s: -0.35 - 0.3 * k for k, s in enumerate(back)}
    lab = min(tracks.values(), default=0.0) - 0.35
    for s in nodes[0]:
        y = out_y[(0, s)]
        if s in back:
            continue
        cv.text("inp", lab, y, f"${name_tex(s)}$")
        cv.wire((lab, y), (0.0, y))
    lo, hi = -0.35, H + 0.25
    ends = {s for _, s in outs}
    y_used = []
    xr = x_right + 0.25 + 0.3 * n_back
    for k, s in enumerate(back):
        y0, y1, xt = out_y[(last, s)], out_y[(0, s)], x_right + 0.2 + 0.3 * k
        up = y1 > H / 2
        yy = round((hi + 0.3 * k) if up else (lo - 0.3 * k), 2)
        cv.wire((x_right, y0), (xt, y0), (xt, yy), (tracks[s], yy), (tracks[s], y1), (0.0, y1))
        if s in ends:
            cv.dot(xt, y0)
    for n, s in outs:
        y = out_y[(last, s)] if (last, s) in out_y else out_y[(0, s)]
        if y in y_used:
            raise DrawError("one net has two output labels")
        y_used.append(y)
        cv.wire((x_right + (0.2 + 0.3 * back.index(s) if s in back else 0.0), y), (xr, y))
        cv.text("out", xr, y, f"${name_tex(n)}$")
    return cost + 0.05 * H + left_out, cv


def _align(c: Circuit, nds: list[Any], col: int, top: dict[Any, float], height: dict[Any, float], out_y: dict[Any, float], H: float) -> None:
    """Move the nodes of a column a little so that a wire arrives straight instead of with a small step."""
    for i, nd in enumerate(nds):
        key = (col, nd)
        hi = top[(col, nds[i - 1])] - height[(col, nds[i - 1])] - 0.22 if i else H + 0.2
        lo = top[(col, nds[i + 1])] + height[key] + 0.22 if i + 1 < len(nds) else height[key] - 0.2
        if nd[0] == "pass":
            want = [out_y[(col - 1, nd[1])]]
        elif nd[0] == "gate":
            g = c.gates[nd[1]]
            n = len(g.inputs)
            ys = sorted((out_y[(col - 1, s)] for s, _ in g.inputs), reverse=True)
            want = [y + height[key] * (r + 0.5) / n for r, y in enumerate(ys)]
        else:
            want = [out_y[(col - 1, next(iter(c.cells[nd[1]].pins.values())))] + 0.3]
        for w in sorted(want, key=lambda w: abs(w - top[key])):
            if lo <= w <= hi and abs(w - top[key]) < 0.7:
                top[key] = round(w, 2)
                break


def _shift_rings(cv: Canvas, c: Circuit, nds: list[Any], pin_y: dict[Any, float], col: int, x: float) -> None:
    """Shorten the wires that end at a negated input pin by the size of the circle."""
    neg = {f"{pin_y[(col, nd, k)]:.2f}" for nd in nds if nd[0] == "gate" for k, (_, r) in enumerate(c.gates[nd[1]].inputs) if r}
    for i, it in enumerate(cv.items):
        if it.startswith(r"\draw[zwire]"):
            for y in neg:
                end = f"({x:.2f},{y});"
                if it.endswith(end):
                    cv.items[i] = it[: -len(end)] + f"({x - 2 * RING:.2f},{y});"


def _channel(cv: Canvas, nets: dict[Any, list[float]], src: dict[Any, float], x0: float, extra: float) -> tuple[float, float]:
    """Vertical tracks of one channel. A net whose source lies at the height of a target of another net must turn first."""
    order = sorted(nets, key=lambda s: (src[s], str(s)))
    bent = [s for s in order if any(abs(y - src[s]) > 0.005 for y in nets[s])]
    before: dict[Any, set[Any]] = {s: set() for s in bent}
    straight = [s for s in order if s not in bent]
    for a, b in itertools.permutations(bent, 2):
        if any(abs(src[a] - y) < 0.06 for y in nets[b]):
            before[b].add(a)
    for a in straight:                                      # a straight net fills its height completely
        for b in order:
            if b != a and (abs(src[b] - src[a]) < 0.06 or any(abs(y - src[a]) < 0.06 for y in nets[b])):
                raise DrawError("two nets at the same height")
    seq: list[Any] = []
    rest = sorted(bent, key=lambda s: -max(abs(y - src[s]) for y in nets[s]))
    # nets that go up are nested in one direction, nets that go down in the other
    rest.sort(key=lambda s: (src[s] if sum(nets[s]) / len(nets[s]) > src[s] else -src[s]), reverse=True)
    while rest:
        free = [s for s in rest if not (before[s] - set(seq))]
        if not free:
            raise DrawError("cyclic order of the tracks")
        seq.append(free[0])
        rest.remove(free[0])
    cost0 = 1.5 * sum(1 for s in bent for y in nets[s] if 0.005 < abs(y - src[s]) < 0.2)
    x1 = x0 + 0.3 + CHAN * len(bent) + 0.15 + extra
    cost = 0.4 * len(bent) + cost0
    for s in straight:
        cv.wire((x0, src[s]), (x1, src[s]))
    spans = []
    for k, s in enumerate(seq):
        xt, ys = x0 + 0.25 + CHAN * k, nets[s]
        lo, hi = min(*ys, src[s]), max(*ys, src[s])
        spans.append((s, xt, lo, hi))
        ups = sorted(y for y in ys)
        far = max(ys, key=lambda y: abs(y - src[s]))
        cv.wire((x0, src[s]), (xt, src[s]), (xt, far), (x1, far))
        for y in ups:
            if abs(y - far) < 0.005:
                continue
            other = (y - src[s]) * (far - src[s]) < 0
            if abs(y - src[s]) < 0.005:
                cv.wire((xt, y), (x1, y))
                cv.dot(xt, y)
            elif other:
                nxt = [v for v in ups if (v - src[s]) * (y - src[s]) > 0]
                if abs(y - src[s]) >= max(abs(v - src[s]) for v in nxt) - 0.005:
                    cv.wire((xt, src[s]), (xt, y), (x1, y))
                    cv.dot(xt, src[s])
                else:
                    cv.wire((xt, y), (x1, y))
                    cv.dot(xt, y)
            else:
                cv.wire((xt, y), (x1, y))
                cv.dot(xt, y)
    for (s, xt, lo, hi), (t, xu, _, _) in itertools.permutations(spans, 2):     # crossings
        cost += sum(1 for y in nets[t] if lo < y < hi and xu < xt) + (1 if lo < src[t] < hi and xt < xu else 0)
        cost += 3.0 * sum(1 for y in nets[t] for v in (*nets[s], src[s]) if 0.005 < abs(y - v) < 0.12)
    return x1, cost


# ------------------------------------------------------------------------------------------------- KV diagrams
C_KV = 0.62


def kv_position(n: int, row: tuple[int, ...]) -> tuple[int, int]:
    """(line, column) of a combination. Variables in order: 1 top (middle columns), 2 left, 3 bottom (right columns), 4 right."""
    a, b, c = row[0], row[1], row[2]
    col = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(a, c)]
    if n == 3:
        return b, col
    return {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(b, row[3])], col


def kv_tex(names: list[str], tab: list[int | None], cubes: list[Cube] = [], empty: bool = False) -> str:  # noqa: B006
    """Map with the values of ``tab`` (order of :func:`expr.rows`); ``None`` is printed as a dash. ``cubes`` are drawn as blocks."""
    n = len(names)
    if n not in (3, 4):
        raise DrawError("a map needs three or four variables")
    lines, s, cv = (2 if n == 3 else 4), C_KV, Canvas()
    y0 = lines * s
    for i in range(lines + 1):
        cv.items.append(rf"\draw[zgrid,black] {_p(0, i * s)} -- {_p(4 * s, i * s)};")
    for i in range(5):
        cv.items.append(rf"\draw[zgrid,black] {_p(i * s, 0)} -- {_p(i * s, y0)};")
    for k, c in enumerate(cubes):
        cells = {kv_position(n, r) for r in rows(n) if covers(c, r)}
        inset = 0.05 + 0.035 * (k % 4)
        for ls, cs in itertools.product(_runs(sorted({x for x, _ in cells}), lines), _runs(sorted({y for _, y in cells}), 4)):
            (l0, l1, wl), (c0, c1, wc) = ls, cs
            e = 0.14
            ya, yb = y0 - l0 * s - (inset if not (wl and l0 == 0) else -e), y0 - (l1 + 1) * s + (inset if not (wl and l1 == lines - 1) else -e)
            xa, xb = c0 * s + (inset if not (wc and c0 == 0) else -e), (c1 + 1) * s - (inset if not (wc and c1 == 3) else -e)
            cv.items.append(rf"\fill[zshade] {_p(xa, ya)} rectangle {_p(xb, yb)};")
            cv.items.append(rf"\draw[zblock] {_p(xa, ya)} rectangle {_p(xb, yb)};")
    for r, v in zip(rows(n), tab):
        ln, co = kv_position(n, r)
        cv.text("cell", (co + 0.5) * s, y0 - (ln + 0.5) * s, "$\\,$" if empty else "$-$" if v is None else f"${v}$")
    m = 0.3

    def bar(name: str, p: tuple[float, float], q: tuple[float, float]) -> None:
        cv.wire(p, q, kind="bar")
        cv.text("barname", (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, f"${name_tex(name)}$")
    bar(names[0], (s, y0 + m), (3 * s, y0 + m))
    bar(names[2], (2 * s, -m), (4 * s, -m))
    if n == 3:
        bar(names[1], (-m, 0), (-m, s))
    else:
        bar(names[1], (-m, y0 - 3 * s), (-m, y0 - s))
        bar(names[3], (4 * s + m, 0), (4 * s + m, 2 * s))
    return cv.tex()


def _runs(xs: list[int], n: int) -> list[tuple[int, int, bool]]:
    """Connected index ranges; a block over the border of the map falls into two open parts."""
    out, start = [], xs[0]
    for a, b in zip(xs, [*xs[1:], None]):
        if b != a + 1:
            out.append((start, a))
            start = b
    wrap = len(out) == 2 and out[0][0] == 0 and out[1][1] == n - 1
    return [(a, b, wrap) for a, b in out]


# --------------------------------------------------------------------------------------------- timing diagrams
UNIT, LEVEL, LANE = 0.42, 0.42, 0.78


def timing_tex(signals: list[tuple[str, list[int]]], answers: list[tuple[str, list[int] | None]], symbols: list[Any] = [],  # noqa: B006
               every: int = 2) -> str:
    """Given signals, then one lane per answer (``None``: the lane stays empty for the student). ``symbols``: a memory cell
    ``(pins, edge, neg_clock)`` left of every answer lane."""
    cv = Canvas()
    n = len(signals[0][1])
    wide = 1.35 if symbols else LANE
    y = 0.0
    low = -(len(signals) * LANE + len(answers) * wide) + LANE - 0.15
    for i in range(0, n + 1, every):
        cv.items.append(rf"\draw[zgrid] {_p(i * UNIT, LEVEL + 0.12)} -- {_p(i * UNIT, low)};")
    for name, v in signals:
        _wave(cv, name, v, y, "signal")
        y -= LANE
    for k, (name, v) in enumerate(answers):
        if symbols:
            y -= (wide - LANE) / 2
            _symbol(cv, symbols[k], -2.45, y + LEVEL / 2)
        if v is None:
            cv.text("sig", -0.12, y + LEVEL / 2, f"${name_tex(name)}$")
        else:
            _wave(cv, name, v, y, "answer")
        y -= wide - (wide - LANE) / 2 if symbols else LANE
    return cv.tex()


def _wave(cv: Canvas, name: str, v: list[int], y: float, kind: str) -> None:
    pts = [(0.0, y + LEVEL * v[0])]
    for i in range(1, len(v)):
        if v[i] != v[i - 1]:
            pts += [(i * UNIT, y + LEVEL * v[i - 1]), (i * UNIT, y + LEVEL * v[i])]
    pts.append((len(v) * UNIT, y + LEVEL * v[-1]))
    cv.wire(*pts, kind=kind)
    cv.text("sig", -0.12, y + LEVEL / 2, f"${name_tex(name)}$")


def _symbol(cv: Canvas, sym: Any, x: float, y: float) -> None:
    """Small circuit symbol: pins with the signals of the same name; the clock pin carries edge and negation marks."""
    pins, edge, neg = sym
    h = 1.0
    cv.box(x, y - h / 2, x + 0.75, y + h / 2)
    step = h / (len(pins) + 0.4)
    for k, (p, s) in enumerate(pins):
        yp = y + h / 2 - step * (k + 0.7)
        clock = p == "C1"
        cv.text("pin", x + (0.2 if clock and edge else 0.06), yp, p)
        if clock and edge:
            cv.edge(x, yp)
        if clock and neg:
            cv.ring(x - RING, yp)
        cv.wire((x - 0.4, yp), (x - (2 * RING if clock and neg else 0), yp))
        cv.text("inp", x - 0.4, yp, f"${name_tex(s)}$")
    cv.wire((x + 0.75, y), (x + 1.0, y))
