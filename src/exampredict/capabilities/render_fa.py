"""TikZ state diagrams generated from the same structured automaton the checkers use.

``tikz_automaton`` returns the picture and a machine-readable edge list; ``edges_from_tikz`` parses the
picture back so a render-consistency check can compare drawn edges, labels, start arrows and final rings with
the semantic object (never trusting the picture blindly). Layout (exercise-sheet style): deterministic
left-to-right layers from the start states, start arrows from the left, labels beside the edges, bends only
where needed, loops in the freest geometrically free direction.

Legibility is checked on a geometric model of what TikZ draws, calibrated against the PDF: edges are the cubic
Bezier curves of ``bend left`` (control distance 0.3915 x chord), loops those of TikZ's loop style (looseness
8, min distance 5mm), and labels are the label nodes TikZ ``auto`` places (an anchor chosen from the path
direction, as in ``\tikz@auto@anchor``, with measured node sizes). ``label_problems`` rebuilds this model from
the picture itself and reports edges through states, edges crossing a loop or running on top of each other,
labels overlapping each other, lying on an edge or a state, and labels so close to a foreign edge that their
edge is ambiguous. The layout tries a fixed sequence of deterministic variants and draws the first without a
problem; ``check_render`` rejects any picture that still has one.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Iterable

_STATE_RX = re.compile(r"^([A-Za-z]+)(\d+)$")


def state_tex(name: str) -> str:
    """z3 -> z_{3}; {z0,z1} -> \\{z_{0},z_{1}\\}; {} -> \\emptyset; X -> X."""
    if name == "{}":
        return r"\emptyset"
    if name.startswith("{") and name.endswith("}"):
        inner = [state_tex(x) for x in name[1:-1].split(",") if x]
        return r"\{" + ",".join(inner) + r"\}"
    m = _STATE_RX.match(name)
    if m:
        return f"{m.group(1)}_{{{m.group(2)}}}"
    return name


def _label_width(tex: str) -> float:
    plain = re.sub(r"\\[a-zA-Z]+|[{}_\\]", "", tex)
    return max(1.0, 0.22 * len(plain))


def _layers(states: list[str], succ: dict[str, list[str]], starts: set[str]) -> dict[str, tuple[int, int]]:
    """Left-to-right layers: BFS depth from the start states is the column (states not reachable from a start
    follow in a last column); rows inside a column follow the predecessors' rows (barycentre, one sweep), so
    chains run straight and few edges cross."""
    depth: dict[str, int] = {}
    queue = [q for q in states if q in starts] or states[:1]
    for q in queue:
        depth[q] = 0
    i = 0
    while i < len(queue):
        q = queue[i]
        i += 1
        for t in succ[q]:
            if t not in depth:
                depth[t] = depth[q] + 1
                queue.append(t)
    last = max(depth.values()) + 1
    for q in states:
        depth.setdefault(q, last)
    cols: dict[int, list[str]] = {}
    for q in sorted(states, key=lambda s: (queue.index(s) if s in queue else len(queue) + states.index(s))):
        cols.setdefault(depth[q], []).append(q)
    row = {q: j for c in cols.values() for j, q in enumerate(c)}
    for c in sorted(cols)[1:]:
        def bary(q: str, c: int = c) -> float:
            prev = [row[p] for p in states if depth[p] == c - 1 and q in succ[p]]
            return sum(prev) / len(prev) if prev else row[q]
        cols[c].sort(key=lambda q: (bary(q), row[q]))
        for j, q in enumerate(cols[c]):
            row[q] = j
    return {q: (depth[q], row[q]) for q in states}


def _seg_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy or 1.0)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


Point = tuple[float, float]
CTRL = 0.3915            # TikZ: control-point distance factor of out/in curves at looseness 1
LOOP_LOOSENESS, LOOP_MIN = 8, 0.5   # TikZ's loop style resets looseness=8, min distance=5mm (measured in the PDF)
EDGE_NODE = 0.08         # free space (cm) between an edge and a state it does not touch
BOX_PAD = 0.02           # free space (cm) around a label node (its box already includes inner sep 1pt)
ON_EDGE = 0.02           # a foreign edge closer than this to a label node lies on the label
AMBIG_GAP = 0.09         # minimum gap (cm) between a label node and any foreign edge; its own edge touches it
_POS = (0.5, 0.38, 0.62, 0.28, 0.72, 0.2, 0.8)


def _e(deg: float) -> Point:
    r = math.radians(deg)
    return (math.cos(r), math.sin(r))


def _add(p: Point, v: Point, f: float = 1.0) -> Point:
    return (p[0] + f * v[0], p[1] + f * v[1])


def _plain(tex: str) -> str:
    return re.sub(r"\\[a-zA-Z]+|[{}_\s\\]", "", tex)


def _shape(tex: str, ellipse: bool) -> Point:
    """Semi-axes (cm) of a state drawn with minimum size 7mm (circle) or as an ellipse around its label."""
    if not ellipse:
        return (0.36, 0.36)
    return (max(0.36, 0.5 * (0.17 * len(_plain(tex)) + 0.45)), 0.36)


def _radius(axes: Point, deg: float) -> float:
    rx, ry = axes
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return 1.0 / math.sqrt((c / rx) ** 2 + (s / ry) ** 2)


def _inside(p: Point, centre: Point, axes: Point, pad: float) -> bool:
    return ((p[0] - centre[0]) / (axes[0] + pad)) ** 2 + ((p[1] - centre[1]) / (axes[1] + pad)) ** 2 < 1.0


def _curve(a: Point, b: Point, bend: float, ra: Point, rb: Point) -> tuple[Point, Point, Point, Point]:
    """Cubic Bezier of a TikZ ``edge[bend left=bend]`` from state a to state b (bend 0: straight)."""
    phi = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    out, inn = phi + bend, phi + 180.0 - bend
    s, t = _add(a, _e(out), _radius(ra, out)), _add(b, _e(inn), _radius(rb, inn))
    d = CTRL * math.dist(s, t)
    return s, _add(s, _e(out), d), _add(t, _e(inn), d), t


def _loop(a: Point, th: float, ra: Point) -> tuple[Point, Point, Point, Point]:
    s, t = _add(a, _e(th + 24), _radius(ra, th + 24)), _add(a, _e(th - 24), _radius(ra, th - 24))
    d = max(LOOP_MIN, LOOP_LOOSENESS * CTRL * math.dist(s, t))
    return s, _add(s, _e(th + 24), d), _add(t, _e(th - 24), d), t


def _bez(c: tuple, u: float) -> Point:
    p0, p1, p2, p3 = c
    v = 1.0 - u
    k = (v ** 3, 3 * v * v * u, 3 * v * u * u, u ** 3)
    return (sum(w * p[0] for w, p in zip(k, c)), sum(w * p[1] for w, p in zip(k, c)))


def _tangent(c: tuple, u: float) -> Point:
    p0, p1, p2, p3 = c
    v = 1.0 - u
    return (3 * v * v * (p1[0] - p0[0]) + 6 * v * u * (p2[0] - p1[0]) + 3 * u * u * (p3[0] - p2[0]),
            3 * v * v * (p1[1] - p0[1]) + 6 * v * u * (p2[1] - p1[1]) + 3 * u * u * (p3[1] - p2[1]))


def _box(text: str) -> Point:
    """Size (cm) of an edge-label node (inner sep 1pt) at 11pt, measured in the PDF: 0.26 x 0.32 for one digit
    or letter, +0.21 per further symbol, +0.17 per comma (with its thin space); a comma adds depth."""
    commas = text.count(",")
    symbols = len(re.findall(r"\\[a-zA-Z]+|[^\s{}_^,\\]", text))
    return (0.07 + 0.21 * max(1, symbols) + 0.17 * commas, 0.41 if commas else 0.34)


def _label_centre(c: tuple, u: float, text: str, swap: bool) -> Point:
    """Centre of the label node as TikZ ``auto`` places it (``\tikz@auto@anchor``): from the unit direction
    (x, y) of the path at ``u`` it picks an anchor of the node (a corner for oblique directions, the middle of a
    side when |x| or |y| <= 0.05) and puts that anchor on the path, left of the direction (right with
    ``swap``)."""
    p, (tx, ty) = _bez(c, u), _tangent(c, u)
    n = math.hypot(tx, ty) or 1.0
    x, y = tx / n, ty / n
    w, h = _box(text)
    if x > 0.05:
        off = (-w / 2 if y > 0.05 else (w / 2 if y < -0.05 else 0.0), h / 2)
    elif x < -0.05:
        off = (-w / 2 if y > 0.05 else (w / 2 if y < -0.05 else 0.0), -h / 2)
    else:
        off = (-w / 2 if y > 0 else w / 2, 0.0)
    if swap:
        off = (-off[0], -off[1])
    return (p[0] + off[0], p[1] + off[1])


def _box_hits_state(centre: Point, size: Point, node: Point, axes: Point) -> bool:
    qx = min(max(node[0], centre[0] - size[0] / 2), centre[0] + size[0] / 2)
    qy = min(max(node[1], centre[1] - size[1] / 2), centre[1] + size[1] / 2)
    return _inside((qx, qy), node, axes, BOX_PAD)


def _samples(c: tuple, n: int = 40) -> list[Point]:
    return [_bez(c, i / n) for i in range(n + 1)]


def _through_states(c: tuple, ends: tuple, centres: dict, axes: dict) -> list[str]:
    pts = _samples(c)
    return sorted(q for q in centres if q not in ends and any(_inside(p, centres[q], axes[q], EDGE_NODE) for p in pts))


def _cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Do the segments ab and cd intersect (proper or touching)?"""
    def orient(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 <= 0) and (o3 * o4 <= 0) and not (o1 == o2 == 0)


def _seg_seg(a: Point, b: Point, c: Point, d: Point) -> float:
    if _cross(a, b, c, d):
        return 0.0
    return min(_seg_dist(a, c, d), _seg_dist(b, c, d), _seg_dist(c, a, b), _seg_dist(d, a, b))


def _bbox(pts: Iterable[Point]) -> tuple[float, float, float, float]:
    pts = list(pts)
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


def _apart(a: tuple, b: tuple, margin: float) -> bool:
    """Are two bounding boxes more than ``margin`` apart (in x or in y)?"""
    return a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1]


def _gap(centre: Point, size: Point, pts: list[Point], limit: float = AMBIG_GAP) -> float:
    """Exact distance (cm) between a label box and a polyline, capped at ``limit`` (0 if the polyline enters
    the box)."""
    x0, x1 = centre[0] - size[0] / 2, centre[0] + size[0] / 2
    y0, y1 = centre[1] - size[1] / 2, centre[1] + size[1] / 2
    box = (x0, y0, x1, y1)
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    sides = list(zip(corners, corners[1:] + corners[:1]))
    best = limit
    for a, b in zip(pts, pts[1:]):
        if _apart(_bbox((a, b)), box, limit):
            continue
        if x0 <= a[0] <= x1 and y0 <= a[1] <= y1:
            return 0.0
        best = min(best, *(_seg_seg(a, b, c, d) for c, d in sides))
        if best == 0.0:
            return 0.0
    return best


def _label_hits(centre: Point, size: Point, own: object, items: dict, placed: dict, centres: dict,
                axes: dict) -> list[str]:
    """Why a label box at ``centre`` is not free: another label, a foreign edge, a state, or a foreign edge so
    close that a reader could not tell which edge the label belongs to (its own edge touches the node)."""
    out = []
    for k, (c2, s2) in placed.items():
        if k != own and abs(centre[0] - c2[0]) < (size[0] + s2[0]) / 2 + BOX_PAD and \
                abs(centre[1] - c2[1]) < (size[1] + s2[1]) / 2 + BOX_PAD:
            out.append(f"labels of {own} and {k} overlap")
    for k, it in items.items():
        if k == own:
            continue
        if _apart(it["bbox"], (centre[0] - size[0] / 2, centre[1] - size[1] / 2, centre[0] + size[0] / 2,
                               centre[1] + size[1] / 2), AMBIG_GAP):
            continue
        g = _gap(centre, size, it["coarse"])
        if g < ON_EDGE:
            out.append(f"label of {own} lies on the edge {k}")
        elif g < AMBIG_GAP:
            out.append(f"label of {own} is ambiguous: the edge {k} is nearly as close as its own edge")
    for q in centres:
        if _box_hits_state(centre, size, centres[q], axes[q]):
            out.append(f"label of {own} lies on the state {q}")
    return out


def _poly_dist(p: Point, pts: list[Point]) -> float:
    return min(_seg_dist(p, a, b) for a, b in zip(pts, pts[1:]))


def _away_from_states(pts: list[Point], centres: dict, axes: dict, pad: float) -> list[Point]:
    return [p for p in pts if not any(_inside(p, centres[q], axes[q], pad) for q in centres)]


def _run_together(pa: list[Point], ca: list[Point], pb: list[Point], cb: list[Point]) -> bool:
    """Two edges run on top of each other when a fifth of either one (away from the states) lies within 0.8 mm
    of the other; ``pa``/``pb`` are the sample points away from the states, ``ca``/``cb`` the whole curves."""
    if _apart(_bbox(ca), _bbox(cb), 0.08):
        return False
    return any(sum(1 for p in pts if _poly_dist(p, other) < 0.08) >= max(3, 0.2 * len(pts))
               for pts, other in ((pa, cb), (pb, ca)) if pts)


def _segments(pts: list[Point], centres: dict, axes: dict, pad: float) -> list[tuple[Point, Point]]:
    return [(a, b) for a, b in zip(pts, pts[1:])
            if not any(_inside(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), centres[q], axes[q], pad) for q in centres)]


def _layout_problems(centres: dict, axes: dict, items: dict) -> list[str]:
    """Problems of a finished layout: edges through states, edges crossing a loop or running on top of another
    edge, labels overlapping each other, lying on an edge or a state, or so close to a foreign edge that they are
    ambiguous. ``items`` holds the edges (with ``text``) and obstacles such as start arrows (``text`` None)."""
    probs = []
    edges = {k: it for k, it in items.items() if it["text"] is not None}
    for k, it in edges.items():
        if not it["loop"]:
            for q in _through_states(it["curve"], k, centres, axes):
                probs.append(f"edge {k} passes through the state {q}")
    keys = sorted(items, key=str)
    for i, a in enumerate(keys):
        pa = _away_from_states(items[a]["coarse"], centres, axes, 0.1)
        for b in keys[i + 1:]:
            pb = _away_from_states(items[b]["coarse"], centres, axes, 0.1)
            if not pa or not pb:
                continue
            if items[a]["loop"] or items[b]["loop"]:
                lp, other = (a, b) if items[a]["loop"] else (b, a)
                if _apart(items[lp]["bbox"], items[other]["bbox"], 0.05):
                    continue
                sl = _segments(items[lp]["coarse"], centres, axes, 0.1)
                so = _segments(items[other]["coarse"], centres, axes, 0.1)
                if any(not _apart(_bbox((p, q)), _bbox((r, t)), 0.05) and _seg_seg(p, q, r, t) < 0.05
                       for p, q in sl for r, t in so):
                    probs.append(f"{'edge' if items[other]['text'] is not None else 'start arrow'} {other} "
                                 f"crosses the loop {lp}")
            elif _run_together(pa, items[a]["coarse"], pb, items[b]["coarse"]):
                probs.append(f"edges {a} and {b} run on top of each other")
    placed = {k: (it["centre"], _box(it["text"])) for k, it in edges.items()}
    for k, it in edges.items():
        probs += _label_hits(it["centre"], _box(it["text"]), k, items, {o: v for o, v in placed.items()
                                                                          if str(o) > str(k)}, centres, axes)
    return probs


def _start_arrow(centre: Point, axes: Point) -> dict:
    """Obstacle for the start arrow (initial where=left, initial distance=5mm)."""
    s, t = (centre[0] - axes[0] - 0.5, centre[1]), (centre[0] - axes[0], centre[1])
    c = (s, _add(s, (1.0, 0.0), 1 / 6), _add(t, (-1.0, 0.0), 1 / 6), t)
    pts = _samples(c, 10)
    return {"curve": c, "coarse": pts, "bbox": _bbox(pts), "loop": False, "text": None}


def _item(c: tuple, loop: bool, text: str) -> dict:
    pts = _samples(c, 40)
    return {"curve": c, "coarse": pts, "bbox": _bbox(pts), "loop": loop, "text": text}


def _positions(lay: dict, widest: float, ellipse: bool, rows: str, sy: float,
               sx: float) -> tuple[dict[str, Point], float]:
    """Node coordinates (cm) and the neighbourhood radius for loops: columns from ``_layers``; ``rows`` = bary
    (as computed), mirror (every column reversed) or odd (odd columns reversed); ``sx``/``sy`` widen the column
    and row distances."""
    ncols = max(c for c, _ in lay.values()) + 1
    dx = min((1.55 + 0.75 * widest) * sx, 14.0 / max(1, ncols - 1))
    dy = (1.45 + (0.15 if ellipse else 0.0)) * sy
    cols: dict[int, list[tuple[int, str]]] = {}
    for q, (c, r) in lay.items():
        cols.setdefault(c, []).append((r, q))
    pos = {}
    for c, lst in cols.items():
        order = [q for _, q in sorted(lst)]
        if rows == "mirror" or (rows == "odd" and c % 2 == 1):
            order.reverse()
        for r, q in enumerate(order):
            pos[q] = (round(c * dx, 2), round(((len(order) - 1) / 2 - r) * dy, 2))   # exactly as drawn
    return pos, 1.2 * max(dx, dy)


# deterministic layout variants, tried in this order; the first one without problems is drawn
_VARIANTS = tuple((rows, sy, sx) for sy, sx in ((1.0, 1.0), (1.35, 1.0), (1.0, 1.25), (1.35, 1.25))
                  for rows in ("bary", "mirror", "odd"))


def _arrange(states: list[str], grouped: dict, starts: set, lay: dict, pos: dict, axes: dict, near: float) -> dict:
    """Bends, loop directions and label positions for fixed node coordinates."""
    def bend_for(q: str, t: str) -> int:
        if (t, q) in grouped:
            return 18
        (cq, _), (ct, _) = lay[q], lay[t]
        if any(_seg_dist(pos[s], pos[q], pos[t]) < 0.55 for s in states if s not in (q, t)):
            return 32
        return 26 if ct < cq and abs(pos[q][1] - pos[t][1]) < 1e-6 else 0

    bends: dict = {}
    drawn: list[tuple[list[Point], list[Point]]] = []

    def free(q: str, t: str, c: tuple) -> bool:      # misses every other state and every edge chosen so far
        if _through_states(c, (q, t), pos, axes):
            return False
        ca = _samples(c)
        pa = _away_from_states(ca, pos, axes, 0.1)
        return not any(_run_together(pa, ca, pb, cb) for pb, cb in drawn)

    for (q, t) in sorted((k for k in grouped if k[0] != k[1]), key=lambda k: (states.index(k[0]), states.index(k[1]))):
        b = bend_for(q, t)
        cands = (18, 30, 42) if (t, q) in grouped else \
            ((0, 20, -20, 34, -34) if b == 0 else (b, -b, b + 14, -(b + 14), b + 28, -(b + 28)))
        bends[(q, t)] = next((c for c in cands if free(q, t, _curve(pos[q], pos[t], c, axes[q], axes[t]))),
                             next((c for c in cands if not _through_states(_curve(pos[q], pos[t], c, axes[q], axes[t]),
                                                                            (q, t), pos, axes)), cands[0]))
        cb = _samples(_curve(pos[q], pos[t], bends[(q, t)], axes[q], axes[t]))
        drawn.append((_away_from_states(cb, pos, axes, 0.1), cb))

    def loop_dir(q: str) -> float:
        used = []
        for (s, t), b in bends.items():
            if q in (s, t):
                o = t if s == q else s
                ang = math.degrees(math.atan2(pos[o][1] - pos[q][1], pos[o][0] - pos[q][0]))
                used.append(ang + (b if s == q else -b))
        if q in starts:
            used.append(180.0)
        for o in states:              # keep loops out of neighbouring states
            if o != q and math.dist(pos[o], pos[q]) < near:
                used.append(math.degrees(math.atan2(pos[o][1] - pos[q][1], pos[o][0] - pos[q][0])))
        scored = []
        for cand in (90.0, 270.0, 0.0, 180.0, 45.0, 135.0, 315.0, 225.0):
            gap = min((abs((cand - u + 180.0) % 360.0 - 180.0) for u in used), default=360.0)
            scored.append((-(gap + (50.0 if cand % 90 == 0 and gap >= 60.0 else 0.0)), len(scored), cand))
        ranked = [c for _, _, c in sorted(scored)]           # freest angle first, axis-parallel preferred
        for cand in ranked:                                  # first direction that is geometrically free
            loop = _item(_loop(pos[q], cand, axes[q]), True, "")
            if _through_states(loop["curve"], (q, q), pos, axes):
                continue
            sl = _segments(loop["coarse"], pos, axes, 0.1)
            if not any(not _apart(loop["bbox"], o["bbox"], 0.05) and
                       any(not _apart(_bbox((a, b)), _bbox((c, d)), 0.05) and _seg_seg(a, b, c, d) < 0.05
                           for a, b in sl for c, d in _segments(o["coarse"], pos, axes, 0.1))
                       for o in obstacles):
                obstacles.append(loop)
                return cand
        return ranked[0]

    obstacles = [_item(_curve(pos[a], pos[b], bd, axes[a], axes[b]), False, "") for (a, b), bd in bends.items()]
    obstacles += [_start_arrow(pos[q], axes[q]) for q in starts]
    order = sorted(grouped, key=lambda k: (k[0] != k[1], states.index(k[0]), states.index(k[1])))   # loops first
    loops = {q: loop_dir(q) for q in states if (q, q) in grouped}
    items: dict = {}
    for k in order:
        q, t = k
        c = _loop(pos[q], loops[q], axes[q]) if q == t else _curve(pos[q], pos[t], bends[k], axes[q], axes[t])
        items[k] = _item(c, q == t, ",".join(sorted(grouped[k])))
    for q in sorted(starts, key=states.index):
        items[("start", q)] = _start_arrow(pos[q], axes[q])
    placed: dict = {}
    for k in order:                         # deterministic greedy label placement: midpoint and left side first
        it = items[k]
        cands = [(0.5, False), (0.5, True)] if it["loop"] else [(u, sw) for u in _POS for sw in (False, True)]
        best, fewest = cands[0], None
        for u, sw in cands:           # first free candidate; else the least bad one (the render gate reports it)
            n = len(_label_hits(_label_centre(it["curve"], u, it["text"], sw), _box(it["text"]), k, items, placed,
                                pos, axes))
            if fewest is None or n < fewest:
                best, fewest = (u, sw), n
            if n == 0:
                break
        it["u"], it["swap"] = best
        it["centre"] = _label_centre(it["curve"], best[0], it["text"], best[1])
        placed[k] = (it["centre"], _box(it["text"]))
    return {"bends": bends, "loops": loops, "items": items}


def tikz_automaton(states: list[str], edges: Iterable[tuple[str, str, str]], starts: Iterable[str],
                   finals: Iterable[str], label: Callable[[str], str] = state_tex, node_ids: dict[str, str] | None = None,
                   radius: float | None = None, font: str = "") -> tuple[str, list[tuple[str, str, str]]]:
    """Compact exercise-sheet style: thin circles, start arrow from the left, columns left to right, labels
    beside the edges, straight edges where nothing is in the way, bends only for opposite pairs, back edges and
    edges that would pass through a state, loops in the freest direction. Several deterministic layout variants
    are tried in a fixed order; the first without a legibility problem (``_layout_problems``) is drawn, else the
    one with the fewest (the render gate then rejects it). (``radius`` is accepted for compatibility and
    ignored.)"""
    starts, finals = set(starts), set(finals)
    edges = list(edges)
    ids = node_ids or {q: f"n{i}" for i, q in enumerate(states)}
    labels = {q: label(q) for q in states}
    widest = max(_label_width(labels[q]) for q in states)
    ellipse = widest > 1.3
    grouped: dict[tuple[str, str], list[str]] = {}
    for q, a, t in edges:
        grouped.setdefault((q, t), []).append(a)
    succ = {q: [] for q in states}
    for (q, t), syms in sorted(grouped.items(), key=lambda kv: (states.index(kv[0][0]), min(kv[1]),
                                                                 states.index(kv[0][1]))):
        if q != t and t not in succ[q]:
            succ[q].append(t)
    lay = _layers(states, succ, starts)
    axes = {q: _shape(labels[q], ellipse) for q in states}
    best = None
    for rows, sy, sx in _VARIANTS:
        pos, near = _positions(lay, widest, ellipse, rows, sy, sx)
        arr = _arrange(states, grouped, starts, lay, pos, axes, near)
        n = len(_layout_problems(pos, axes, arr["items"]))
        if best is None or n < best[0]:
            best = (n, pos, arr)
        if n == 0:
            break
    _, pos, arr = best
    bends, loops, items = arr["bends"], arr["loops"], arr["items"]
    style = (r"every state/.style={draw,minimum size=7mm,inner sep=1pt" + (",ellipse" if ellipse else "") + "}")
    lines = [r"\begin{tikzpicture}[>={Stealth[length=2mm]},shorten >=1pt,auto,thin," + style +
             r",initial text=,initial distance=5mm,accepting/.style={double distance=1.2pt,outer sep=1pt}]"]
    for q in states:
        opts = ["state"]
        if q in starts:
            opts += ["initial", "initial where=left"]
        if q in finals:
            opts.append("accepting")
        x, y = pos[q]
        lines.append(rf"\node[{','.join(opts)}] ({ids[q]}) at ({x:.2f},{y:.2f}) {{{font}${labels[q]}$}};")
    drawn: list[tuple[str, str, str]] = []
    for (q, t), syms in sorted(grouped.items(), key=lambda kv: (states.index(kv[0][0]), states.index(kv[0][1]))):
        it = items[(q, t)]
        lab = it["text"]
        nopt = (f"pos={it['u']:g}," if it["u"] != 0.5 else "") + ("swap," if it["swap"] else "")
        if q == t:
            th = loops[q]
            lines.append(rf"\path[->] ({ids[q]}) edge[out={th + 24:.0f},in={th - 24:.0f},loop] "
                         rf"node[{nopt}inner sep=1pt] {{${lab}$}} ();")
        else:
            b = bends[(q, t)]
            bopt = f"bend left={b}" if b > 0 else (f"bend right={-b}" if b < 0 else "")
            lines.append(rf"\path[->] ({ids[q]}) edge[{bopt}] node[{nopt}inner sep=1pt] "
                         rf"{{${lab}$}} ({ids[t]});")
        for a in syms:
            drawn.append((q, a, t))
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines), drawn


_NODE = re.compile(r"\\node\[([^\]]*)\] \((n\d+)\) at \([^)]*\) \{[^$]*\$(.*?)\$\};")
_EDGE = re.compile(r"\\path\[->\] \((n\d+)\) edge\[[^\]]*\] node\[[^\]]*\] \{\$(.*?)\$\} \((n\d*)\);|"
                   r"\\path\[->\] \((n\d+)\) edge\[[^\]]*\bloop\b[^\]]*\] node\[[^\]]*\] \{\$(.*?)\$\} \(\);")


_COORD = re.compile(r"\\node\[([^\]]*)\] \((n\d+)\) at \((-?[\d.]+),(-?[\d.]+)\) \{[^$]*\$(.*?)\$\};")
_GEDGE = re.compile(r"\\path\[->\] \((n\d+)\) edge\[([^\]]*)\] node\[([^\]]*)\] \{\$(.*?)\$\} \(((?:n\d+)?)\);")


def label_problems(tikz: str) -> list[str]:
    """Geometric legibility check of a picture from ``tikz_automaton``, recomputed from the picture itself (see
    ``_layout_problems``)."""
    ellipse = "ellipse" in tikz.split("]", 1)[0]
    centres, axes = {}, {}
    for _opts, nid, x, y, lab in _COORD.findall(tikz):
        centres[nid] = (float(x), float(y))
        axes[nid] = _shape(lab, ellipse)
    items: dict = {}
    for src, eopts, nopts, text, dst in _GEDGE.findall(tikz):
        if src not in centres:
            continue
        m = re.search(r"pos=([\d.]+)", nopts)
        u, swap = (float(m.group(1)) if m else 0.5), "swap" in nopts.split(",")
        if "loop" in eopts:
            mo, mi = re.search(r"out=(-?\d+)", eopts), re.search(r"in=(-?\d+)", eopts)
            c = _loop(centres[src], (int(mo.group(1)) + int(mi.group(1))) / 2, axes[src])
            key = (src, src)
        else:
            if dst not in centres:
                continue
            ml, mr = re.search(r"bend left=(\d+)", eopts), re.search(r"bend right=(\d+)", eopts)
            b = int(ml.group(1)) if ml else (-int(mr.group(1)) if mr else 0)
            c = _curve(centres[src], centres[dst], b, axes[src], axes[dst])
            key = (src, dst)
        items[key] = _item(c, key[0] == key[1], text)
        items[key]["centre"] = _label_centre(c, u, text, swap)
    for opts, nid, _x, _y, _lab in _COORD.findall(tikz):
        if "initial" in opts.split(","):
            items[("start", nid)] = _start_arrow(centres[nid], axes[nid])
    return _layout_problems(centres, axes, items)


def edges_from_tikz(tikz: str) -> dict:
    """Parse a picture produced by ``tikz_automaton`` back into node labels, start/final flags and edges."""
    nodes = {}
    for opts, nid, lab in _NODE.findall(tikz):
        o = opts.split(",")
        nodes[nid] = {"label": lab, "initial": "initial" in o, "accepting": "accepting" in o}
    edges = set()
    for m in _EDGE.finditer(tikz):
        if m.group(1):
            src, lab, dst = m.group(1), m.group(2), m.group(3)
        else:
            src, lab, dst = m.group(4), m.group(5), m.group(4)
        for a in lab.split(","):
            edges.add((src, a, dst))
    return {"nodes": nodes, "edges": edges}


def check_render(tikz: str, states: list[str], edges: Iterable[tuple[str, str, str]], starts: Iterable[str],
                 finals: Iterable[str], label: Callable[[str], str] = state_tex) -> list[str]:
    parsed = edges_from_tikz(tikz)
    ids = {f"n{i}": q for i, q in enumerate(states)}
    probs = []
    if set(parsed["nodes"]) != set(ids):
        probs.append("drawn nodes differ from the states")
        return probs
    for nid, q in ids.items():
        nd = parsed["nodes"][nid]
        if nd["label"] != label(q):
            probs.append(f"node label of {q} differs")
        if nd["initial"] != (q in set(starts)):
            probs.append(f"start marking of {q} differs")
        if nd["accepting"] != (q in set(finals)):
            probs.append(f"final marking of {q} differs")
    drawn = {(ids[s], a, ids[t]) for s, a, t in parsed["edges"]}
    if drawn != set(edges):
        probs.append(f"drawn edges differ: missing {sorted(set(edges) - drawn)[:3]}, extra {sorted(drawn - set(edges))[:3]}")
    probs += label_problems(tikz)
    return probs


def transition_table(states: list[str], alphabet: tuple[str, ...], succ: Callable[[str, str], str],
                     starts: Iterable[str], finals: Iterable[str], label: Callable[[str], str] = state_tex,
                     head: str = r"\delta") -> str:
    """Transition table (LaTeX tabular); start states marked with →, final states with *."""
    starts, finals = set(starts), set(finals)
    cols = "r" + "c" * len(alphabet)
    rows = [r"\begin{tabular}{" + cols + "}", r"\toprule",
            f"${head}$ & " + " & ".join(f"${a}$" for a in alphabet) + r" \\", r"\midrule"]
    for q in states:
        mark = (r"\rightarrow " if q in starts else "") + (r"\ast\," if q in finals else "")
        rows.append(f"${mark}{label(q)}$ & " + " & ".join(f"${succ(q, a)}$" for a in alphabet) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)
