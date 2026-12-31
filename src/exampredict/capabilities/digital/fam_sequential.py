"""Memory cells, timing diagrams, sequential circuits, automata, counters and shift registers (constructing side)."""
from __future__ import annotations

import random
from typing import Any

from exampredict.capabilities.digital import expr as E
from exampredict.capabilities.digital.base import attempt, block, part, scale, tab, task
from exampredict.capabilities.digital.draw import SYMBOL, W, Canvas, Cell, Circuit, DrawError, circuit_tex, timing_tex
from exampredict.capabilities.digital.fam_boolean import _cover
from exampredict.capabilities.digital.fam_networks import network
from exampredict.capabilities.render_fa import label_problems, tikz_automaton
from exampredict.capabilities.tasks import Notation, TaskInstance

# type -> (pins, reaction to the clock)
WHEN = {"high": "taktzustandsgesteuert (transparent bei $clk = 1$)", "low": "taktzustandsgesteuert (transparent bei $clk = 0$)", "rise": "taktflankengesteuert (positive Flanke)",
        "fall": "taktflankengesteuert (negative Flanke)"}


def _next(kind: str, a: int, b: int, q: int) -> int:
    return {"D": a, "T": q ^ a, "JK": (a & (1 - q)) | ((1 - b) & q), "RS": a | ((1 - b) & q)}[kind]


def _run(cells: list[dict[str, Any]], sig: dict[str, list[int]]) -> dict[str, list[int]]:
    """Slot by slot; a cell sees the values that its inputs had immediately before an edge."""
    n, val = len(sig["clk"]), {k: list(v) for k, v in sig.items()}
    for c in cells:
        val[c["name"]] = []
    for i in range(n):
        for c in cells:                                            # a chained cell reads an earlier cell of the list
            q = val[c["name"]][i - 1] if i else 0
            clk, before = val["clk"][i], val["clk"][i - 1] if i else 0
            act = {"high": clk == 1, "low": clk == 0, "rise": (before, clk) == (0, 1), "fall": (before, clk) == (1, 0)}[c["when"]]
            j = i if c["when"] in ("high", "low") else i - 1
            xs = [val[s][j] if j >= 0 else 0 for s in c["in"]]
            val[c["name"]].append(_next(c["kind"], xs[0], xs[-1], q) if act else q)
    return {c["name"]: val[c["name"]] for c in cells}


def _wave(rng: random.Random, n: int) -> list[int]:
    """Input that changes only in the middle of a clock phase."""
    out, v = [], rng.randint(0, 1)
    for i in range(n):
        if i % 2 == 1 and rng.random() < 0.42:
            v = 1 - v
        out.append(v)
    return out


PIN = {"D": ("1D",), "T": ("1T",), "JK": ("1J", "1K"), "RS": ("1S", "1R")}


def flipflop_timing(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 6}, spec.get("points"))
    k = 2 if p["b"] <= 5 else 3
    n = 24
    clk = [i // 2 % 2 for i in range(n)]

    def make() -> Any:
        two = rng.random() < 0.35
        if two:
            kinds = [("JK", rng.choice(("rise", "fall"))), ("RS", rng.choice(("high", "rise", "fall"))), ("RS", rng.choice(("high", "low", "fall")))]
        else:
            kinds = [("D", rng.choice(("high", "low"))), ("D", rng.choice(("rise", "fall"))), (rng.choice(("T", "D")), rng.choice(("rise", "fall")))]
        kinds = kinds[:k]
        if len(set(kinds)) < k:
            return None
        rng.shuffle(kinds)
        ins = ["x", "y"] if two else ["x"]
        sig = {"clk": clk} | {v: _wave(rng, n) for v in ins}
        if two and any(a & b for a, b in zip(sig["x"], sig["y"])) and any(kd == "RS" for kd, _ in kinds):
            sig["y"] = [b & (1 - a) for a, b in zip(sig["x"], sig["y"])]
        cells = [{"name": f"q{i}", "kind": kd, "when": w, "in": list(ins)} for i, (kd, w) in enumerate(kinds, 1)]
        if not two and rng.random() < 0.35 and cells[0]["when"] in ("rise", "fall") and cells[-1]["when"] in ("rise", "fall"):
            cells[-1]["in"] = ["q1"]
        out = _run(cells, sig)
        turns = [sum(a != b for a, b in zip(v, v[1:])) for v in out.values()]
        if min(turns) < 3 or any(sum(a != b for a, b in zip(sig[v], sig[v][1:])) < 4 for v in ins) or len({tuple(v) for v in (*out.values(), *(sig[v] for v in ins))}) < k + len(ins):
            return None
        return cells, sig, out
    cells, sig, out = attempt(4000, make, "signals")
    sym = [({**dict(zip(PIN[c["kind"]], c["in"])), "C1": "clk"}, c["when"] in ("rise", "fall"), c["when"] in ("low", "fall")) for c in cells]
    sym = [(list(s.items()), e, m) for s, e, m in sym]
    given = [(v, sig[v]) for v in sig]
    rows = [[f"${E.name_tex(c['name'])}$", c["kind"], WHEN[c["when"]]] for c in cells]
    a = part("a", p["a"], "Geben Sie für jedes Speicherelement den Typ und die Art der Taktsteuerung an.", block(tab(["Ausgang", "Typ", "Taktsteuerung"], rows, "lll")),
             [("Typen", 1), ("Taktsteuerung", 1)], 2.5, "flipflop_identify")
    b = part("b", p["b"], "Ergänzen Sie die Signalverläufe der Ausgänge im Diagramm.", block(timing_tex(given, [(c["name"], out[c["name"]]) for c in cells], sym)) +
             "Flankengesteuerte Elemente übernehmen den Wert, der unmittelbar vor der Flanke anliegt; zustandsgesteuerte folgen dem Eingang, solange der Takt aktiv ist.",
             [(f"Verlauf von ${E.name_tex(c['name'])}$", 1.0) for c in cells], 0.5, "flipflop_timing")
    return task("flipflop_timing", "Speicherelemente und Signalverläufe", "Gegeben sind die folgenden Speicherelemente und die Verläufe ihrer Eingangssignale. Zu Beginn haben alle Ausgänge den Wert 0; "
                "Laufzeiten werden vernachlässigt.", [a, b], {"cells": cells, "signals": sig}, block(timing_tex(given, [(c["name"], None) for c in cells], sym)))


OP = {(0, 1): "halten", (0, 0): "löschen", (1, 1): "setzen", (1, 0): "invertieren"}


def _table3(ns: list[str], cols: dict[str, Any], heads: list[str]) -> str:
    n = len(ns)
    body = [[*(f"${b}$" for b in r), *("$-$" if c[i] is None else f"${c[i]}$" for c in cols.values())] for i, r in enumerate(E.rows(n))]
    return tab([f"${h}$" for h in heads] + [f"${h}$" for h in cols], body, "c" * n + "|" + "c" * len(cols))


def _characteristic(rng: random.Random, avoid: set) -> tuple[tuple[int, ...], dict[tuple[int, int], str]]:
    """Next state over (x, y, q) such that both inputs matter and three different operations occur."""
    def make() -> Any:
        ops = {r: rng.choice(list(OP)) for r in E.rows(2)}
        t = tuple(ops[r[:2]][r[2]] for r in E.rows(3))
        if len(set(ops.values())) < 3 or ("char", min(t, tuple(t[i] for i in (0, 1, 4, 5, 2, 3, 6, 7)))) in avoid:
            return None
        return t, {r: OP[v] for r, v in ops.items()}
    return attempt(500, make, "characteristic table")


def _opt(tab_: dict[tuple[int, int], str]) -> str:
    return block(tab(["$x$", "$y$", "Funktion"], [[f"${a}$", f"${b}$", w] for (a, b), w in sorted(tab_.items())], "cc|l"))


def flipflop_analysis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 4, "c": 2}, spec.get("points"))
    ns = ["x", "y", "q"]

    def make() -> Any:
        t, ops = _characteristic(rng, avoid)
        kind = rng.choice(("D", "T"))
        exc = t if kind == "D" else tuple(v ^ r[2] for v, r in zip(t, E.rows(3)))
        c, m = _cover(3, exc, 1)
        f = E.dnf(c, ns)
        if len(c) > 3 or E.literals(f) > 7 or len(c) < 2:
            return None
        try:
            tex = circuit_tex(_with_cells({"q": f}, {}, ["x", "y"], kind))
        except DrawError:
            return None
        return t, ops, kind, f, tex
    t, ops, kind, f, tex = attempt(400, make, "cell")
    nxt = f"${f'{kind} = {E.tex(f)}'}$"
    law = "" if kind == "D" else r" Für den nächsten Zustand gilt $q^{t+1} = q \oplus T$."
    a = part("a", p["a"], rf"Geben Sie die Funktion am Eingang $1{kind}$ des Flipflops an.", rf"{nxt}.{law}", [("Term", 2)], 2.0, "excitation_read")
    b = part("b", p["b"], r"Stellen Sie die Zustandsübergangstabelle mit den Spalten $x$, $y$, $q^t$ und $q^{t+1}$ auf.", block(_table3(ns, ({} if kind == "D" else {"T": tuple(v ^ r[2] for v, r in zip(t, E.rows(3)))}) |
             {"q^{t+1}": t}, ["x", "y", "q^t"])), [("Zeilen", 4)], 5.0, "characteristic_table")
    c = part("c", p["c"], "Welche Funktion (halten, setzen, löschen, invertieren) hat das Element für jede Belegung von $x$ und $y$?", _opt(ops), [("Funktionen", 2)], 3.0, "cell_function", "b")
    return task("flipflop_analysis", "Analyse eines Speicherelements", "Gegeben ist das folgende Speicherelement mit den Eingängen $x$ und $y$ und dem Ausgang $q$.", [a, b, c], {"table": list(t), "kind": kind},
                block(tex))


def _with_cells(nxt: dict[str, E.Expr], outs: dict[str, E.Expr], inputs: list[str], kind: str, show: bool = True) -> Circuit:
    """Circuit with one cell per state variable; the terms may use the state variables as names."""
    state = list(nxt)
    c = network({f"@{q}": e for q, e in nxt.items()} | outs, [*inputs, *state])
    sub = {q: ("q", i) for i, q in enumerate(state)}
    for g in c.gates:
        g.inputs = [(sub.get(s, s), r) if isinstance(s, str) else (s, r) for s, r in g.inputs]
        g.inputs = [(("qn", s[1]), False) if isinstance(s, tuple) and s[0] == "q" and r else (s, r) for s, r in g.inputs]
    cells = [Cell({f"1{kind}": c.outputs[f"@{q}"], "C1": "clk"}, q) for q in state]
    return Circuit([v for v in c.inputs if v in inputs], c.gates, {n: c.outputs[n] for n in outs} | ({q: ("q", i) for i, q in enumerate(state)} if show else {}), cells)


def flipflop_conversion(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 4}, spec.get("points"))
    ns = ["x", "y", "q"]
    kind = rng.choice(("D", "T", "JK"))

    def make() -> Any:
        t, ops = _characteristic(rng, avoid)
        q = [r[2] for r in E.rows(3)]
        exc = {"D": {"D": t}, "T": {"T": tuple(a ^ b for a, b in zip(t, q))},
               "JK": {"J": tuple(None if b else a for a, b in zip(t, q)), "K": tuple(1 - a if b else None for a, b in zip(t, q))}}[kind]
        forms, many = {}, {}
        for h, v in exc.items():
            c, m = _cover(3, v, 1)
            if not c or len(c) > 3 or not any(any(x is not None for x in q2) for q2 in c):
                return None
            forms[h], many[h] = E.dnf(c, ns), m
        if kind != "JK":
            try:
                return t, ops, exc, forms, many, circuit_tex(_with_cells({"q": forms[kind]}, {}, ["x", "y"], kind))
            except DrawError:
                return None
        return t, ops, exc, forms, many, ""
    t, ops, exc, forms, many, tex = attempt(400, make, "conversion")
    extra = {"D": "", "T": "", "JK": " Wo der Eingangswert keine Rolle spielt, steht ein Strich."}[kind]
    a = part("a", p["a"], rf"Stellen Sie eine Tabelle mit den Spalten $x$, $y$, $q^t$, $q^{{t+1}}$ und den nötigen Werten an {'den Eingängen $J$ und $K$' if kind == 'JK' else f'dem Eingang ${kind}$'} des {kind}-Flipflops auf.",
             block(_table3(ns, {"q^{t+1}": t, **exc}, ["x", "y", "q^t"])) + extra.strip(), [("nächster Zustand", 2), ("Ansteuerung", 2)], 5.0, "excitation_table")
    b = part("b", p["b"], rf"Bestimmen Sie für {'jeden Eingang' if kind == 'JK' else 'den Eingang'} eine minimale disjunktive Normalform" + (" und zeichnen Sie die Schaltung." if tex else "."),
             "; ".join(rf"${h} = {E.tex(f)}$" + (f" (eine von {many[h]} gleich kurzen Lösungen)" if many[h] > 1 else "") for h, f in forms.items()) + "." + (block(tex) if tex else ""),
             [("Normalform", 2), ("Schaltung" if tex else "zweite Normalform", 2)], 5.0, "excitation_equation", "a")
    return task("flipflop_conversion", "Entwurf eines Speicherelements", rf"Ein taktflankengesteuertes Speicherelement mit den Eingängen $x$ und $y$ soll sich nach der folgenden Tabelle verhalten. Es soll aus einem {kind}-Flipflop "
                "und Logikgattern aufgebaut werden." + _opt(ops), [a, b], {"table": list(t), "kind": kind})


# --------------------------------------------------------------------------------------------- sequential circuits
def graph(states: list[str], edges: list[tuple[str, str, str]], start: list[str], label: Any = str) -> str | None:
    pic, _ = tikz_automaton(states, edges, start, [], label=label)
    return None if label_problems(pic) else pic


def _reach(n: int, step: Any) -> list[int]:
    seen, todo = {0}, [0]
    while todo:
        s = todo.pop()
        for x in (0, 1):
            t = step(s, x)
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return sorted(seen)


def sequential_analysis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 3, "c": 3, "d": 2}, spec.get("points"))
    ns = ["q1", "q0", "x"]
    moore = rng.random() < 0.5

    def make() -> Any:
        def term(vs: list[str], k: int) -> E.Expr:
            ls = [E.neg(E.var(v)) if rng.random() < 0.35 else E.var(v) for v in rng.sample(vs, min(k, len(vs)))]
            return (rng.choice(("and", "or", "xor", "xor") if k == 2 else ("and", "or")), *ls) if k > 1 else ls[0]
        kind = rng.choice(("D", "D", "T"))
        e1, e0 = term(ns, 2), term(ns, 2)
        if rng.random() < 0.5:
            e1 = (rng.choice(("and", "or", "xor")), e1, term([v for v in ns if v not in E.variables(e1)] or ns, 1))
        y = term(["q1", "q0"], 2) if moore else ("and" if rng.random() < 0.6 else "or", *[E.neg(E.var(v)) if rng.random() < 0.3 else E.var(v) for v in ("x", rng.choice(("q1", "q0")))])
        if any(e[0] in ("xor", "eqv") and any(z[0] == "not" for z in e[1:]) for e in (e1, e0, y)):
            return None
        t1, t0, ty = (E.table(e, ns) for e in (e1, e0, y))
        if kind == "T":
            t1, t0 = (tuple(v ^ r[i] for v, r in zip(t, E.rows(3))) for i, t in ((0, t1), (1, t0)))
        if ("machine", t1, t0) in avoid or not {"x"} <= E.variables(e1) | E.variables(e0) or len(_reach(4, lambda s, x: 2 * t1[2 * s + x] + t0[2 * s + x])) < 4:
            return None
        if all(t1[2 * s] == t1[2 * s + 1] and t0[2 * s] == t0[2 * s + 1] for s in range(4)):
            return None
        try:
            tex = circuit_tex(_with_cells({"q1": e1, "q0": e0}, {"y": y}, ["x"], kind, show=False))
        except DrawError:
            return None
        names = [format(s, "02b") for s in range(4)]
        lab = {(s, x): f"{x}/{ty[2 * s + x]}" for s in range(4) for x in (0, 1)}
        g = graph(names, [(names[s], lab[s, x], names[2 * t1[2 * s + x] + t0[2 * s + x]]) for s in range(4) for x in (0, 1)], ["00"])
        return (kind, e1, e0, y, t1, t0, ty, tex, g) if g else None
    kind, e1, e0, y, t1, t0, ty, tex, g = attempt(4000, make, "sequential circuit")
    more = "" if kind == "D" else r" Mit $q^{t+1} = q \oplus T$ folgt die Übergangstabelle."
    a = part("a", p["a"], "Geben Sie die Funktionen an den Eingängen beider Flipflops und die Ausgangsfunktion $y$ an.", rf"${kind}_{{1}} = {E.tex(e1)}$, ${kind}_{{0}} = {E.tex(e0)}$, $y = {E.tex(y)}$.{more}",
             [("Flipflop-Eingänge", 1.5), ("Ausgang", 1)], 2.5, "state_functions")
    b = part("b", p["b"], r"Stellen Sie die Übergangstabelle mit den Spalten $q_1^t$, $q_0^t$, $x$, $q_1^{t+1}$, $q_0^{t+1}$ und $y$ auf.",
             block(_table3(ns, {"q_1^{t+1}": t1, "q_0^{t+1}": t0, "y": ty}, ["q_1^t", "q_0^t", "x"])), [("Folgezustände", 2), ("Ausgabe", 1)], 5.0, "transition_table", "a")
    c = part("c", p["c"], r"Zeichnen Sie den zugehörigen Automaten. Bezeichnen Sie die Zustände mit $q_1 q_0$ und die Kanten mit $x/y$; der Startzustand ist 00.", block(g),
             [("Zustände und Übergänge", 2), ("Ausgaben", 1)], 5.5, "state_graph", "b")
    why = "Die Ausgabe hängt nur vom Zustand ab" if moore else "Die Ausgabe hängt auch unmittelbar vom Eingang $x$ ab"
    d = part("d", p["d"], "Handelt es sich um einen Moore- oder um einen Mealy-Automaten? Begründen Sie Ihre Antwort.", rf"{why}: Es handelt sich um einen {'Moore' if moore else 'Mealy'}-Automaten.",
             [("Entscheidung", 1), ("Begründung", 1)], 2.0, "moore_mealy")
    return task("sequential_analysis", "Analyse eines Schaltwerks", "Gegeben ist das folgende Schaltwerk mit dem Eingang $x$ und dem Ausgang $y$.", [a, b, c, d], {"q1": list(t1), "q0": list(t0), "y": list(ty), "kind": kind},
                block(tex))


def _detector(w: str) -> list[list[tuple[int, int]]]:
    """Mealy machine that reports every occurrence of ``w``; state = length of the longest matching prefix."""
    out = []
    for s in range(len(w)):
        row = []
        for x in "01":
            seen = w[:s] + x
            k = next(k for k in range(min(len(seen), len(w) - 1), -1, -1) if seen.endswith(w[:k]))
            row.append((k, int(seen == w)))
        out.append(row)
    return out


def _machine(rng: random.Random, avoid: set, detect: bool, use: Any, n: int = 4) -> tuple[list[list[tuple[int, int]]], Any, str]:
    """(table [state][input] -> (next, output), result of ``use``, drawing). ``use`` refuses a table with ``None`` before it is drawn."""
    def make() -> Any:
        if detect:
            m = _detector("".join(rng.choice("01") for _ in range(n)))
        else:
            m = [[(rng.randrange(n), int(rng.random() < 0.4)) for _ in "01"] for _ in range(n)]
        if len(_reach(n, lambda s, x: m[s][x][0])) < n or ("machine", tuple(map(tuple, m))) in avoid or sum(o for r in m for _, o in r) == 0 or sum(m[s][x][0] == s for s in range(n) for x in (0, 1)) > 2 or \
                sum(m[s][0] == m[s][1] for s in range(n)) > 1:
            return None
        found = use(m)
        if found is None:
            return None
        zs = [f"z{i}" for i in range(n)]
        g = graph(zs, [(zs[s], f"{x}/{m[s][x][1]}", zs[m[s][x][0]]) for s in range(n) for x in (0, 1)], ["z0"], E.name_tex)
        return (m, found, g) if g else None
    return attempt(6000, make, "automaton")


def state_synthesis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 5}, spec.get("points"))
    ns = ["q1", "q0", "x"]

    def use(m: Any) -> Any:
        cols = {k: tuple((m[2 * r[0] + r[1]][r[2]][0] >> 1 & 1, m[2 * r[0] + r[1]][r[2]][0] & 1, m[2 * r[0] + r[1]][r[2]][1])[i] for r in E.rows(3)) for i, k in enumerate(("d1", "d0", "y"))}
        cov = {k: _cover(3, v, 1) for k, v in cols.items()}
        return (cols, cov) if all(1 <= len(c) <= 3 and any(any(x is not None for x in q) for q in c) for c, _ in cov.values()) else None
    m, (cols, cov), g = _machine(rng, avoid, rng.random() < 0.5, use)
    a = part("a", p["a"], r"Stellen Sie die Übergangstabelle mit den Spalten $q_1^t$, $q_0^t$, $x$, $q_1^{t+1}$, $q_0^{t+1}$ und $y$ auf.",
             block(_table3(ns, {"q_1^{t+1}": cols["d1"], "q_0^{t+1}": cols["d0"], "y": cols["y"]}, ["q_1^t", "q_0^t", "x"])), [("Codierung", 1), ("Folgezustände", 2), ("Ausgabe", 1)], 5.0, "transition_table")
    b = part("b", p["b"], "Der Automat wird mit zwei D-Flipflops realisiert. Bestimmen Sie minimale disjunktive Normalformen für die Eingänge $d_1$ und $d_0$ der Flipflops und für den Ausgang $y$.",
             "Beim D-Flipflop ist der Eingang gleich dem Folgezustand: " + "; ".join(rf"${E.name_tex(k)} = {E.tex(E.dnf(c, ns))}$" + (f" (eine von {k2} gleich kurzen Lösungen)" if k2 > 1 else "")
                                                                                      for k, (c, k2) in cov.items()) + ".", [("je Funktion", 1.0)] * 3, 6.0, "state_equations", "a")
    return task("state_synthesis", "Synthese eines Schaltwerks", r"Der folgende Automat (Kantenbeschriftung Eingabe/Ausgabe) soll als Schaltwerk realisiert werden. Der Zustand $z_i$ wird durch die Binärzahl $(q_1\,q_0)_2 = i$ codiert.",
                [a, b], {"machine": [[list(x) for x in r] for r in m]}, block(g))


def automaton_io(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))
    L = 8 if p["a"] <= 4 else 10

    def use(m: Any) -> Any:
        word = "".join(rng.choice("01") for _ in range(L))
        s, path, out = 0, [0], ""
        for x in word:
            s, o = m[s][int(x)]
            path.append(s)
            out += str(o)
        dist = {0: ""}
        todo = [0]
        while todo:
            u = todo.pop(0)
            for x in "01":
                v = m[u][int(x)][0]
                if v not in dist:
                    dist[v] = dist[u] + x
                    todo.append(v)
        far = max(dist, key=lambda u: (len(dist[u]), u))
        return (word, path, out, far, dist[far]) if 2 <= out.count("1") <= L - 2 and len(set(path)) == 4 and len(dist[far]) >= 2 else None
    m, (word, path, out, far, short), g = _machine(rng, avoid, rng.random() < 0.4, use)
    a = part("a", p["a"], rf"Der Automat liest von links nach rechts das Eingabewort $w = {word}$. Geben Sie die Folge der durchlaufenen Zustände und das Ausgabewort an.",
             rf"Zustände: ${' '.join(f'z_{{{s}}}' for s in path)}$. Ausgabewort: ${out}$.", [("Zustandsfolge", 2), ("Ausgabewort", 2)], 3.0, "automaton_output")
    b = part("b", p["b"], rf"Geben Sie ein möglichst kurzes Eingabewort an, das den Automaten vom Startzustand in den Zustand $z_{{{far}}}$ bringt.",
             rf"Zum Beispiel ${short}$ (Länge {len(short)}); kürzere Wörter erreichen den Zustand nicht.", [("Wort", 1), ("Länge minimal", 1)], 2.0, "automaton_reach")
    return task("automaton_io", "Automaten mit Ausgabe", r"Gegeben ist der folgende Automat mit dem Startzustand $z_{0}$. Die Kanten sind mit Eingabe/Ausgabe beschriftet.", [a, b], {"machine": [[list(x) for x in r] for r in m], "word": word},
                block(g))


# ---------------------------------------------------------------------------------------- counters and registers
def counter_design(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 6}, spec.get("points"))
    ns = ["q2", "q1", "q0"]
    kind = rng.choice(("D", "T"))

    def make() -> Any:
        m = rng.randint(5, 8)
        how = rng.choice(("up", "down", "free"))
        seq = list(range(m)) if how == "up" else list(range(m - 1, -1, -1)) if how == "down" else [0, *rng.sample(range(1, 8), m - 1)]
        if ("cycle", tuple(seq)) in avoid:
            return None
        nxt = dict(zip(seq, [*seq[1:], seq[0]]))
        cols = {}
        for i in (2, 1, 0):
            cols[i] = tuple(None if s not in nxt else (nxt[s] >> i & 1) ^ ((s >> i & 1) if kind == "T" else 0) for s in range(8))
        cov = {i: _cover(3, v, 1) for i, v in cols.items()}
        return (seq, nxt, cols, cov) if all(1 <= len(c) <= 3 for c, _ in cov.values()) and sum(len(c) for c, _ in cov.values()) >= 5 else None
    seq, nxt, cols, cov = attempt(3000, make, "counting sequence")
    order = r" \rightarrow ".join(map(str, [*seq, seq[0]]))
    free = [s for s in range(8) if s not in nxt]
    q = {f"q_{i}^{{t+1}}": [None if s not in nxt else nxt[s] >> i & 1 for s in range(8)] for i in (2, 1, 0)}
    L = kind.lower()
    table = q | ({f"t_{i}": cols[i] for i in (2, 1, 0)} if kind == "T" else {})
    a = part("a", p["a"], "Stellen Sie die Übergangstabelle" + (" einschließlich der Werte an den Eingängen $t_2$, $t_1$, $t_0$" if kind == "T" else "") + " auf.", block(_table3(ns, table, ["q_2^t", "q_1^t", "q_0^t"])) +
             (rf"Die Zustände {', '.join(map(str, free))} treten nicht auf (Don't-Care)." if free else ""), [("Folgezustände", 2), ("Ansteuerung und Don't-Care", 2)], 5.5, "counter_table")
    b = part("b", p["b"], rf"Bestimmen Sie minimale disjunktive Normalformen für die Eingänge ${L}_2$, ${L}_1$ und ${L}_0$.",
             ("Beim D-Flipflop ist der Eingang gleich dem Folgezustand: " if kind == "D" else r"Der Eingang ist 1, wenn sich das Bit ändert: ") +
             "; ".join(rf"${L}_{{{i}}} = {E.tex(E.dnf(c, ns))}$" + (f" (eine von {k} gleich kurzen Lösungen)" if k > 1 else "") for i, (c, k) in cov.items()) + ".", [("je Funktion", 1.0)] * 3, 7.0,
             "counter_equations", "a")
    return task("counter_design", "Entwurf eines Zählers", rf"Mit drei {kind}-Flipflops soll ein synchroner Zähler entworfen werden, der die Zustände $(q_2\,q_1\,q_0)_2$ in der Reihenfolge ${order}$ durchläuft."
                + (" Alle übrigen Zustände treten nicht auf." if free else ""), [a, b], {"sequence": seq, "kind": kind})


def counter_analysis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 4, "c": 2}, spec.get("points"))

    def make() -> Any:
        n = rng.choice((2, 3))
        ns = [f"q{i}" for i in reversed(range(n))]
        kind = rng.choice(("T", "D"))
        fs = {}
        for q in ns:
            vs = rng.sample(ns, 2)
            ls = [E.neg(E.var(v)) if rng.random() < 0.4 else E.var(v) for v in vs]
            op = rng.choice(("and", "or", "xor") if not any(x[0] == "not" for x in ls) else ("and", "or"))
            fs[q] = (op, *ls)
        tabs = {q: E.table(f, ns) for q, f in fs.items()}

        def step(s: int) -> int:
            return sum(((tabs[q][s] ^ (s >> int(q[1:]) & 1)) if kind == "T" else tabs[q][s]) << int(q[1:]) for q in ns)
        nxt = [step(s) for s in range(2 ** n)]
        start = rng.randrange(2 ** n)
        path = [start]
        while nxt[path[-1]] not in path:
            path.append(nxt[path[-1]])
        cyc = path[path.index(nxt[path[-1]]):]
        if len(cyc) < 3 or n == 3 and len(cyc) < 4 or ("cycle", tuple(cyc)) in avoid:
            return None
        try:
            return ns, kind, fs, nxt, path, cyc, circuit_tex(_with_cells(fs, {}, [], kind, show=False))
        except DrawError:
            return None
    ns, kind, fs, nxt, path, cyc, tex = attempt(3000, make, "counter")
    n = len(ns)
    L = kind
    val = [[s >> i & 1 for s in nxt] for i in reversed(range(n))]
    a = part("a", p["a"], "Geben Sie die Funktionen an den Eingängen der Flipflops an.", ", ".join(rf"${L}_{{{q[1:]}}} = {E.tex(f)}$" for q, f in fs.items()) + ("." if kind == "D" else r". Es gilt $q^{t+1} = q \oplus T$."),
             [("Terme", 2)], 2.5, "state_functions")
    b = part("b", p["b"], "Stellen Sie die Übergangstabelle auf.", block(_table3(ns, {f"q_{i}^{{t+1}}": v for i, v in zip(reversed(range(n)), val)}, [f"q_{i}^t" for i in reversed(range(n))])),
             [("Zeilen", 4)], 4.5, "counter_table", "a")
    c = part("c", p["c"], rf"Der Zähler startet im Zustand $({r'\,'.join(map(E.name_tex, ns))})_2 = {path[0]}$. Welche Folge von Zuständen (als Dezimalzahlen) durchläuft er und wie lang ist die Periode?",
             rf"${r' \rightarrow '.join(map(str, [*path, nxt[path[-1]]]))}$. Die Periode umfasst {len(cyc)} Zustände.", [("Folge", 1), ("Periode", 1)], 2.5, "counter_sequence", "b")
    return task("counter_analysis", "Analyse eines Zählers", "Gegeben ist das folgende Schaltwerk ohne Eingänge.", [a, b, c], {"next": nxt, "kind": kind, "start": path[0]}, block(tex))


def shift_tex(n: int, taps: list[int], op: str) -> str:
    """Row of D flip-flops q_0, q_1, …; the gate below combines the tapped outputs and feeds the first cell."""
    cv, step, w, h = Canvas(), 2.4, 1.1, 1.3
    yd, yc = h - 0.3, 0.35
    for i in range(n):
        x = i * step
        cv.box(x, 0, x + w, h)
        cv.text("name", x + w / 2, h + 0.17, f"$q_{{{i}}}$")
        cv.text("pin", x + 0.08, yd, "1D")
        cv.text("pin", x + 0.21, yc, "C1")
        cv.edge(x, yc)
        cv.wire((x - 0.35, yc), (x, yc))
        cv.text("inp", x - 0.35, yc, "$clk$")
        if i < n - 1:
            cv.wire((x + w, yd), (x + step, yd))
        else:
            cv.wire((x + w, yd), (x + w + 0.35, yd))
    gx, gy = (n - 1) * step + w + 0.95, -1.0
    a, b = sorted(taps)
    ya, yb = gy - 0.21, gy - 0.63                                 # the later cell reaches the upper pin: the tap lines do not cross
    for t, y in ((b, ya), (a, yb)):
        x = t * step + w + (0.2 if t < n - 1 else 0.35)                # left of the clock label of the next cell
        if t < n - 1:
            cv.dot(x, yd)
        cv.wire((x, yd), (x, y), (gx, y))
    cv.box(gx, gy - 0.84, gx + W, gy)
    cv.text("sym", gx + W / 2, gy - 0.22, SYMBOL[op])
    xo, yo = gx + W, gy - 0.42
    cv.wire((xo, yo), (xo + 0.3, yo), (xo + 0.3, gy - 1.15), (-1.1, gy - 1.15), (-1.1, yd), (0, yd))
    return cv.tex()


def shift_register(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 6, "b": 2}, spec.get("points"))

    def make() -> Any:
        n = rng.choice((3, 4)) if p["a"] <= 6 else 4
        taps = sorted([n - 1, rng.randrange(n - 1)])
        op = rng.choice(("xor", "xor", "eqv"))
        s = tuple(rng.randint(0, 1) for _ in range(n))
        path = [s]
        while True:
            u = path[-1]
            f = u[taps[0]] ^ u[taps[1]] ^ int(op == "eqv")
            v = (f, *u[:-1])
            if v in path:
                break
            path.append(v)
        fixed = [r for r in E.rows(n) if (r[taps[0]] ^ r[taps[1]] ^ int(op == "eqv"), *r[:-1]) == r]
        return (n, taps, op, path, fixed) if v == path[0] and 5 <= len(path) and len(fixed) == 1 and ("lfsr", n, tuple(taps), op, s) not in avoid else None
    n, taps, op, path, fixed = attempt(500, make, "shift register")
    rows = [[f"${i}$", *(f"${b}$" for b in s)] for i, s in enumerate([*path, path[0]])]
    head = ["Takt", *(f"$q_{{{i}}}$" for i in range(n))]
    f = {"xor": r"\oplus", "eqv": r"\leftrightarrow"}[op]
    a = part("a", p["a"], rf"Zu Beginn gilt $({', '.join(f'q_{i}' for i in range(n))}) = ({', '.join(map(str, path[0]))})$. Geben Sie die Zustände nach jedem Takt an, bis sich der Anfangszustand wiederholt. Wie lang ist die Periode?",
             rf"In jedem Takt gilt $q_0^{{t+1}} = q_{taps[0]} {f} q_{taps[1]}$; alle übrigen Werte rücken eine Stelle nach rechts." + block(tab(head, rows, "c|" + "c" * n)) + rf"Die Periode umfasst {len(path)} Takte.",
             [("Rückkopplung", 1), ("Zustände", 4), ("Periode", 1)], 6.5, "shift_sequence")
    b = part("b", p["b"], "Bei welchem Anfangszustand ändert sich der Inhalt des Schieberegisters nie? Begründen Sie Ihre Antwort.",
             rf"Bei $({', '.join(map(str, fixed[0]))})$: Der Inhalt bleibt nur gleich, wenn alle Stellen den gleichen Wert haben, und es gilt ${fixed[0][0]} {f} {fixed[0][0]} = {fixed[0][0]}$.",
             [("Zustand", 1), ("Begründung", 1)], 2.5, "shift_fixed_point")
    return task("shift_register", "Rückgekoppeltes Schieberegister", "Gegeben ist das folgende Schieberegister. Alle Flipflops erhalten denselben Takt.", [a, b], {"n": n, "taps": taps, "op": op, "start": list(path[0])},
                block(shift_tex(n, taps, op)))


BUILD = {f.__name__: f for f in (flipflop_timing, flipflop_analysis, flipflop_conversion, sequential_analysis, state_synthesis, automaton_io, counter_design, counter_analysis, shift_register)}
