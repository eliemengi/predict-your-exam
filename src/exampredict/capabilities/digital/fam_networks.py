"""Combinational circuits, multiplexers, decoders and arithmetic circuits (constructing side)."""
from __future__ import annotations

import random
from typing import Any

from exampredict.capabilities.digital import expr as E
from exampredict.capabilities.digital.base import attempt, block, part, scale, tab, task
from exampredict.capabilities.digital.draw import W, Canvas, Circuit, DrawError, Gate, circuit_tex, kv_tex
from exampredict.capabilities.digital.fam_boolean import _cover, _function, _many, args, balanced, essential, func_key, names, truth
from exampredict.capabilities.tasks import GenerationError, Notation, TaskInstance

KIND = ("and", "or", "xor", "eqv")


def network(outs: dict[str, E.Expr], inputs: list[str]) -> Circuit:
    """One gate per operator; equal subterms share a gate, a negated variable is a circle at the input pin."""
    gates: list[Gate] = []
    at: dict[E.Expr, Any] = {}

    def src(e: E.Expr) -> tuple[Any, bool]:
        if e[0] == "var":
            return e[1], False
        if e[0] == "not" and e[1][0] == "var":
            return e[1][1], True
        neg, x = (True, e[1]) if e[0] == "not" else (False, e)
        if x[0] not in KIND:
            raise GenerationError(f"no gate for {x[0]}")
        key = ("not", x) if neg else x
        if key not in at:
            pins = [src(y) for y in x[1:]]
            gates.append(Gate(x[0], pins, neg))
            at[key] = ("g", len(gates) - 1)
        return at[key], False
    out = {}
    for n, e in outs.items():
        s, r = src(e)
        if r or not isinstance(s, tuple):                            # an output that is a plain input needs a driver
            gates.append(Gate("buf", [(s, False)], r))
            s = ("g", len(gates) - 1)
        out[n] = s
    used = {s for g in gates for s, _ in g.inputs}
    return Circuit([v for v in inputs if v in used], gates, out)


def drawn(outs: dict[str, E.Expr], inputs: list[str]) -> str | None:
    try:
        return circuit_tex(network(outs, inputs))
    except DrawError:
        return None


def _tree(rng: random.Random, ns: list[str], gates: int, kinds: tuple[str, ...]) -> E.Expr:
    """Random tree with the given number of gates over literals."""
    if gates == 0:
        v = E.var(rng.choice(ns))
        return E.neg(v) if rng.random() < 0.2 else v
    left = rng.randint(0, gates - 1)
    kids = [_tree(rng, ns, left, kinds), _tree(rng, ns, gates - 1 - left, kinds)]
    if left == 0 and rng.random() < 0.25:
        kids.append(_tree(rng, ns, 0, kinds))
    op = rng.choice(kinds if len(kids) == 2 else ("and", "or"))
    e = (op, *kids)
    return E.neg(e) if rng.random() < 0.25 and op in ("and", "or") else e


def _circuit(rng: random.Random, ns: list[str], lo: int, hi: int, avoid: set, kinds: tuple[str, ...] = ("and", "or", "and", "or", "xor", "eqv")) -> tuple[E.Expr, str]:
    def make() -> Any:
        e = _tree(rng, ns, rng.randint(lo, hi), kinds)
        t = E.table(e, ns)
        if E.variables(e) != set(ns) or not essential(e, ns) or not balanced(t) or func_key(t, len(ns)) in avoid or _twice(e):
            return None
        tex = drawn({"f": e}, ns)
        return (e, tex) if tex else None
    return attempt(3000, make, "circuit")


def _twice(e: E.Expr) -> bool:
    """A gate with two pins on the same signal."""
    if e[0] in ("var", "const"):
        return False
    xs = [x[1] if x[0] == "not" and x[1][0] == "var" else x for x in e[1:]]
    return len(set(xs)) < len(xs) or any(map(_twice, e[1:]))


def _short(ns: list[str], t: tuple[int, ...]) -> tuple[E.Expr, int]:
    c, m = _cover(len(ns), t, 1)
    return E.dnf(c, ns), m


def circuit_analysis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 3, "c": 2}, spec.get("points"))
    ns = names(rng, 3)
    e, tex = _circuit(rng, ns, 3, 5, avoid)
    t = E.table(e, ns)
    f, m = _short(ns, t)
    a = part("a", p["a"], "Geben Sie die Funktion $f$ so als Term an, wie sie sich unmittelbar aus der Schaltung ergibt.", rf"Von den Eingängen zum Ausgang gelesen: $f = {E.tex(e)}$.",
             [("Teilterme", 2), ("Gesamtterm", 1)], 3.0, "circuit_formula")
    b = part("b", p["b"], "Stellen Sie die Wahrheitstabelle auf.", block(truth(ns, {"f": t})), [("Werte", 3)], 4.5, "circuit_table")
    c = part("c", p["c"], "Bestimmen Sie eine minimale disjunktive Normalform.", block(kv_tex(ns, list(t), _cover(3, t, 1)[0])) + rf"$f = {E.tex(f)}$." + _many(m),
             [("Blöcke oder Umformung", 1), ("Normalform", 1)], 3.0, "circuit_simplify")
    return task("circuit_analysis", "Analyse eines Schaltnetzes", "Gegeben ist das folgende Schaltnetz.", [a, b, c], {"names": ns, "term": e}, block(tex))


def _predicates(rng: random.Random, ns: list[str]) -> tuple[str, Any]:
    n = len(ns)
    num = rf"$({r'\,'.join(map(E.name_tex, ns))})_2$"

    def val(r: Any) -> int:
        return int("".join(map(str, r)), 2)
    k, f, w = rng.randint(2, n - 1), rng.choice(ns), rng.randint(0, 1)
    j = rng.randint(1, n - 1)
    g = rng.randint(3, 2 ** n - 4)
    pool = [(f"mindestens {k} der Eingänge den Wert 1 haben", lambda r: sum(r) >= k), (f"genau {j} der Eingänge den Wert 1 {'hat' if j == 1 else 'haben'}", lambda r: sum(r) == j),
            (rf"die Binärzahl {num} größer als {g} ist", lambda r: val(r) > g), (rf"die Binärzahl {num} kleiner als {2 ** n - 1 - g} ist", lambda r: val(r) < 2 ** n - 1 - g),
            (rf"die Binärzahl {num} eine Primzahl ist", lambda r: val(r) in (2, 3, 5, 7, 11, 13)),
            (rf"die Binärzahl {num} durch 3 teilbar ist (auch die Null)", lambda r: val(r) % 3 == 0)]
    pool.append((rf"am Eingang ${E.name_tex(f)}$ der Wert {w} anliegt", lambda r: r[ns.index(f)] == w))
    if n == 4:
        x, y = (rf"$({E.name_tex(ns[i])}\,{E.name_tex(ns[i + 1])})_2$" for i in (0, 2))
        s = rng.randint(2, 5)
        pool += [(f"die Zahl {x} größer als die Zahl {y} ist", lambda r: 2 * r[0] + r[1] > 2 * r[2] + r[3]),
                 (f"die Summe der Zahlen {x} und {y} mindestens {s} beträgt", lambda r: 2 * r[0] + r[1] + 2 * r[2] + r[3] >= s)]
    return rng.choice(pool)


def circuit_design(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 4, "c": 3}, spec.get("points"))

    def make() -> Any:
        ns = names(rng, 4)
        (s1, f1), (s2, f2) = _predicates(rng, ns), _predicates(rng, ns)
        two, both = rng.random() < 0.7 and s1 != s2, rng.random() < 0.4
        t = tuple(int((f1(r) and f2(r) if both else f1(r) or f2(r)) if two else f1(r)) for r in E.rows(4))
        if not balanced(t, 4) or func_key(t, 4) in avoid:
            return None
        c, m = _cover(4, t, 1)
        f = E.dnf(c, ns)
        if not 2 <= len(c) <= 4 or m > 3 or E.literals(f) > 12:
            return None
        tex = drawn({"f": f}, ns)
        return (ns, s1 if not two else f"{s1}{' und zugleich ' if both else ' oder wenn '}{s2}", t, c, m, f, tex) if tex else None
    ns, text, t, c, m, f, tex = attempt(3000, make, "specification")
    a = part("a", p["a"], "Stellen Sie die Wahrheitstabelle auf.", block(truth(ns, {"f": t})), [("Werte", 3)], 7.0, "design_table")
    b = part("b", p["b"], "Bestimmen Sie mit einem KV-Diagramm eine minimale disjunktive Normalform.", block(kv_tex(ns, list(t), c)) + rf"$f = {E.tex(f)}$." + _many(m),
             [("Diagramm mit größtmöglichen Blöcken", 2), ("Normalform", 2)], 5.0, "kv_dnf", "a")
    d = part("c", p["c"], "Zeichnen Sie das zugehörige Schaltnetz mit UND- und ODER-Gattern. Negierte Eingänge dürfen durch einen Kreis am Gatter dargestellt werden.",
             "Je Produktterm ein UND-Gatter, zum Schluss ein ODER-Gatter:" + block(tex), [("Produktterme", 2), ("Ausgang", 1)], 5.0, "design_circuit", "b")
    return task("circuit_design", "Entwurf eines Schaltnetzes", rf"Ein Schaltnetz mit den Eingängen ${args(ns)}$ soll am Ausgang $f$ genau dann den Wert 1 liefern, wenn {text}.", [a, b, d],
                {"names": ns, "table": list(t)})


def _variant(rng: random.Random, e: E.Expr) -> E.Expr:
    """Equal function with another structure: De Morgan or distribution at random places."""
    if e[0] in ("var", "const"):
        return e
    if e[0] == "not":
        x = e[1]
        if x[0] in ("and", "or") and rng.random() < 0.8:
            return ({"and": "or", "or": "and"}[x[0]], *(_variant(rng, y[1] if y[0] == "not" else ("not", y)) for y in x[1:]))
        return _inv(_variant(rng, x)) if x[0] != "var" else e
    if e[0] == "xor" and rng.random() < 0.7:
        a, b = e[1:]
        return ("or", ("and", a, _inv(b)), ("and", _inv(a), b))
    if e[0] == "eqv" and rng.random() < 0.7:
        a, b = e[1:]
        return ("or", ("and", a, b), ("and", _inv(a), _inv(b)))
    if e[0] in ("and", "or") and rng.random() < 0.5:
        return ("not", ({"and": "or", "or": "and"}[e[0]], *(_inv(_variant(rng, y)) for y in e[1:])))
    if e[0] in ("xor", "eqv"):                                       # gates carry no negated compound operands
        return e
    return (e[0], *(_variant(rng, y) for y in e[1:]))


def _inv(e: E.Expr) -> E.Expr:
    return e[1] if e[0] == "not" else ("not", e)


def circuit_equivalence(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 6}, spec.get("points"))["a"]
    ns, same = names(rng, 3), rng.random() < 0.5

    def make() -> Any:
        e, _ = _circuit(rng, ns, 2, 4, avoid)
        base = e
        if not same:                                                 # change one gate of the circuit
            alt = _swap(rng, e)
            d = sum(x != y for x, y in zip(E.table(e, ns), E.table(alt, ns)))
            if not 1 <= d <= 3:
                return None
            base = alt
        v = _variant(rng, base)
        if v == e or _twice(v) or E.variables(v) != set(ns) or E.literals(v) > 8:
            return None
        tu, tv = drawn({"u": e}, ns), drawn({"v": v}, ns)
        return (e, tu, v, tv) if tu and tv and tv.count("zbox") != tu.count("zbox") else None
    e, t1, v, t2 = attempt(3000, make, "pair of circuits")
    a, b = E.table(e, ns), E.table(v, ns)
    diff = [r for r, x, y in zip(E.rows(3), a, b) if x != y]
    end = "Beide Spalten stimmen überein: Die Schaltnetze sind äquivalent." if not diff else \
        "Die Spalten unterscheiden sich, zum Beispiel für " + ", ".join(rf"${E.name_tex(n)} = {x}$" for n, x in zip(ns, diff[0])) + ". Die Schaltnetze sind nicht äquivalent."
    return task("circuit_equivalence", "Äquivalenz von Schaltnetzen", "Gegeben sind die folgenden beiden Schaltnetze.", [part("a", pts,
                "Realisieren beide Schaltnetze die gleiche Funktion? Begründen Sie Ihre Antwort mit Hilfe der Terme und der Wahrheitstabellen.",
                rf"$u = {E.tex(e)}$ und $v = {E.tex(v)}$." + block(truth(ns, {"u": a, "v": b})) + end, [("Terme", 2), ("Wahrheitstabellen", 3), ("Entscheidung", 1)], 6.5,
                "circuit_equivalence")], {"names": ns, "u": e, "v": v}, block(t1) + block(t2))


def _swap(rng: random.Random, e: E.Expr) -> E.Expr:
    paths: list[tuple[int, ...]] = []

    def walk(x: E.Expr, at: tuple[int, ...]) -> None:
        if x[0] in ("and", "or"):
            paths.append(at)
        if x[0] not in ("var", "const"):
            for i, y in enumerate(x[1:], 1):
                walk(y, (*at, i))
    walk(e, ())
    if not paths:
        return e
    pick = rng.choice(paths)

    def put(x: E.Expr, at: tuple[int, ...]) -> E.Expr:
        if not at:
            return ({"and": "or", "or": "and"}[x[0]], *x[1:])
        return tuple(put(y, at[1:]) if i == at[0] else y for i, y in enumerate(x))
    return put(e, pick)


def network_rewrite(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 4}, spec.get("points"))
    ns, nand = names(rng, 3), rng.random() < 0.5
    op, du, word = ("and", "or", "NAND") if nand else ("or", "and", "NOR")

    def make() -> Any:
        k = rng.randint(2, 3)
        cubes = [tuple(rng.choice((0, 1, None)) for _ in ns) for _ in range(k)]
        if any(not 2 <= sum(x is not None for x in c) <= 2 for c in cubes) or len(set(cubes)) < k:
            return None
        f = E.dnf(cubes, ns) if nand else E.knf(cubes, ns)
        t = E.table(f, ns)
        if E.variables(f) != set(ns) or not essential(f, ns) or not balanced(t) or func_key(t, 3) in avoid:
            return None
        res = ("not", (op, *(("not", t2) for t2 in f[1:])))
        a, b = drawn({"f": f}, ns), drawn({"f": res}, ns)
        return (f, res, a, b) if a and b else None
    f, res, a, b = attempt(3000, make, "two-level circuit")
    pa = part("a", p["a"], "Geben Sie die realisierte Funktion als Term an.", rf"$f = {E.tex(f)}$.", [("Term", 2)], 2.0, "circuit_formula")
    pb = part("b", p["b"], rf"Zeichnen Sie ein gleichwertiges Schaltnetz, das nur {word}-Gatter enthält. Negierte Eingänge dürfen durch einen Kreis am Gatter dargestellt werden. "
              "Geben Sie auch die Umformung des Terms an.", rf"Doppelte Negation und De Morgan: $f = {E.tex(res)}$." + block(b), [("Umformung", 2), ("Schaltnetz", 2)], 5.0, "network_rewrite", "a")
    return task("network_rewrite", "Umbau eines Schaltnetzes", "Gegeben ist das folgende Schaltnetz.", [pa, pb], {"names": ns, "term": f, "gate": word}, block(a))


# --------------------------------------------------------------------------------- multiplexers and decoders
def mux_tex(data: list[str], select: list[str], out: str) -> str:
    """Multiplexer symbol: data pins 0, 1, … and one group of selection pins below, most significant first."""
    cv, pitch = Canvas(), 0.42
    n, h = len(data), 0.42 * (len(data) + len(select)) + 0.3
    cv.box(0, 0, 1.5 * W, h)
    pins = [(str(i), d) for i, d in enumerate(data)] + [(f"$s_{{{len(select) - 1 - i}}}$", s) for i, s in enumerate(select)]
    for i, (pin, s) in enumerate(pins):
        y = h - pitch * (i + 0.5) - (0.3 if i >= n else 0.0)
        cv.text("pin", 0.08, y, pin)
        cv.wire((-0.5, y), (0, y))
        cv.text("inp", -0.5, y, f"${s}$")
    cv.wire((1.5 * W, h / 2), (1.5 * W + 0.5, h / 2))
    cv.text("out", 1.5 * W + 0.5, h / 2, f"${out}$")
    return cv.tex()


def mux_function(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 6, "b": 2}, spec.get("points"))
    n = 4 if p["a"] >= 5 else 3
    ns = attempt(50, lambda: x if (x := names(rng, n))[0] != "p" else None, "names")      # s is the letter of the selection inputs
    sel, last = ns[:-1], ns[-1]
    if n == 4 and rng.random() < 0.4 or n == 3:
        t = _function(rng, n, avoid, 2 ** (n - 2) + 1, 2 ** n - 2 ** (n - 2) - 1, lambda t: len({(t[2 * i], t[2 * i + 1]) for i in range(2 ** (n - 1))}) >= 3)
        given, term = rf"$f({args(ns)})$, die genau für die Belegungen mit den Nummern {', '.join(str(i) for i, v in enumerate(t) if v)} den Wert 1 hat (Nummer = Wert der Binärzahl " \
                      rf"$({r'\,'.join(map(E.name_tex, ns))})_2$)", None
    else:
        def make() -> Any:
            e = E.random_expr(rng, ns, 2)
            t = E.table(e, ns)
            ok = E.variables(e) == set(ns) and essential(e, ns) and balanced(t, 4) and E.literals(e) <= 6 and func_key(t, 4) not in avoid
            return (e, t) if ok and len({(t[2 * i], t[2 * i + 1]) for i in range(8)}) >= 3 else None
        term, t = attempt(3000, make, "term")
        given = rf"$f({args(ns)}) = {E.tex(term)}$"
    L = E.name_tex(last)
    form = {(0, 0): "0", (1, 1): "1", (0, 1): L, (1, 0): rf"\overline{{{L}}}"}
    data = [form[(t[2 * i], t[2 * i + 1])] for i in range(2 ** (n - 1))]
    rows = [[*(f"${b}$" for b in r), f"${t[2 * i]}$", f"${t[2 * i + 1]}$", f"${data[i]}$"] for i, r in enumerate(E.rows(n - 1))]
    head = [*(f"${E.name_tex(v)}$" for v in sel), rf"$f$ für ${L} = 0$", rf"$f$ für ${L} = 1$", "Dateneingang"]
    pa = part("a", p["a"], rf"Realisieren Sie die Funktion {given} mit einem {2 ** (n - 1)}:1-Multiplexer. An den Steuereingängen liegen in dieser Reihenfolge ${args(sel)}$ (höchstwertiges Bit zuerst). "
              rf"Für die Dateneingänge stehen $0$, $1$, ${L}$ und $\overline{{{L}}}$ zur Verfügung.", r"Für jede Belegung der Steuereingänge bleibt eine Funktion von " + f"${L}$ übrig:" +
              block(tab(head, rows, "c" * (n - 1) + "|ccc")) + block(mux_tex(data, [E.name_tex(v) for v in sel], "f")), [("Restfunktionen", 4), ("Beschaltung", 2)], 6.5, "mux_realise")
    k = rng.choice((2, 3))
    dn, sn = [f"e_{{{i}}}" for i in range(2 ** k)], [f"s_{{{i}}}" for i in reversed(range(k))]
    prod = [r"\,".join([s if b else rf"\overline{{{s}}}" for s, b in zip(sn, r)] + [d]) for r, d in zip(E.rows(k), dn)]
    pb = part("b", p["b"], rf"Geben Sie die Ausgangsfunktion $y$ eines {2 ** k}:1-Multiplexers mit den Dateneingängen {', '.join(f'${d}$' for d in dn)} und den Steuereingängen {', '.join(f'${s}$' for s in sn)} (höchstwertiges Bit zuerst) "
              "als disjunktive Form an.", rf"Jeder Dateneingang wird mit dem Minterm seiner Nummer verknüpft: $y = {r' \vee '.join(prod)}$.", [("Auswahlterme", 1), ("Verknüpfung", 1)], 2.5, "mux_formula")
    return task("mux_function", "Multiplexer", "Ein Multiplexer verbindet den Dateneingang, dessen Nummer an den Steuereingängen anliegt, mit dem Ausgang.", [pa, pb], {"names": ns, "table": list(t), "select": k})


def decoder_pla(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 4}, spec.get("points"))
    ns = names(rng, 3)

    def make() -> Any:
        f = _function(rng, 3, avoid, 3, 5)
        g = _function(rng, 3, avoid, 3, 5)
        cf, cg = _cover(3, f, 1)[0], _cover(3, g, 1)[0]
        shared = set(cf) & set(cg)
        return (f, g, cf, cg) if f != g and shared and 3 <= len(set(cf) | set(cg)) <= 5 and all(sum(x is not None for x in c) >= 2 for c in shared) and len(cf) > 1 < len(cg) else None
    f, g, cf, cg = attempt(4000, make, "pair of functions")
    if rng.random() < 0.5:
        f, g, cf, cg = g, f, cg, cf
    lf, lg = ([i for i, v in enumerate(t) if v] for t in (f, g))
    row = sorted(set(cf) | set(cg), key=lambda c: tuple(2 if x is None else x for x in c))

    def line(c: E.Cube) -> list[str]:
        return [f"${E.tex(E.dnf([c], ns))}$", *("$-$" if x is None else f"${x}$" for x in c), *(f"${int(c in y)}$" for y in (cf, cg))]
    pa = part("a", p["a"], rf"Ein 1-aus-8-Decoder hat die Eingänge ${args(ns)}$ (höchstwertiges Bit zuerst) und die Ausgänge $d_0, \dots, d_7$; genau der Ausgang mit der Nummer der anliegenden Binärzahl führt den Wert 1. "
              "Realisieren Sie $f$ und $g$ mit diesem Decoder und je einem ODER-Gatter.", rf"Die Ausgänge des Decoders sind die Minterme: $f = {r' \vee '.join(f'd_{i}' for i in lf)}$ und "
              rf"$g = {r' \vee '.join(f'd_{i}' for i in lg)}$.", [("Funktion $f$", 1.5), ("Funktion $g$", 1.5)], 3.0, "decoder_realise")
    pb = part("b", p["b"], rf"Realisieren Sie $f$ und $g$ gemeinsam mit einem PLA mit höchstens {len(row)} Produkttermen. Geben Sie die Programmiertabelle an: je Produktterm eine Zeile mit den Eingangswerten "
              r"(1, 0 oder $-$) und den angeschlossenen Ausgängen.", rf"Minimale Formen: $f = {E.tex(E.dnf(cf, ns))}$ und $g = {E.tex(E.dnf(cg, ns))}$. Gemeinsame Produktterme werden nur einmal gebildet:" +
              block(tab(["Produktterm", *(f"${E.name_tex(v)}$" for v in ns), "$f$", "$g$"], [line(c) for c in row], "l|ccc|cc")), [("Produktterme", 2), ("Ausgänge", 1), ("gemeinsame Terme genutzt", 1)], 4.5, "pla_table")
    return task("decoder_pla", "Decoder und PLA", rf"Die Funktionen $f({args(ns)})$ und $g({args(ns)})$ haben genau für die folgenden Nummern der Belegungen den Wert 1 (Nummer = Wert der Binärzahl "
                rf"$({r'\,'.join(map(E.name_tex, ns))})_2$): $f$: {', '.join(map(str, lf))}; $g$: {', '.join(map(str, lg))}.", [pa, pb], {"names": ns, "f": list(f), "g": list(g)})


# ------------------------------------------------------------------------------------------ arithmetic circuits
def adder_cell(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 3, "c": 3}, spec.get("points"))
    sub = rng.random() < 0.5
    ns = ["x", "y", "u"]
    rows = E.rows(3)
    if sub:
        v = [r[0] - r[1] - r[2] for r in rows]
        word, what = "Vollsubtrahierer", r"Er berechnet $x - y - u$; dabei ist $u$ der ankommende Borger, $d$ die Differenzstelle und $w$ der ausgehende Borger, also $x - y - u = d - 2\,w$."
        cols = {"d": [a % 2 for a in v], "w": [int(a < 0) for a in v]}
    else:
        v = [sum(r) for r in rows]
        word, what = "Volladdierer", r"Er berechnet $x + y + u$; dabei ist $u$ der ankommende Übertrag, $d$ die Summenstelle und $w$ der ausgehende Übertrag, also $x + y + u = d + 2\,w$."
        cols = {"d": [a % 2 for a in v], "w": [a // 2 for a in v]}
    w = E.dnf(_cover(3, tuple(cols["w"]), 1)[0], ns)
    x = ("xor", ("xor", E.var("x"), E.var("y")), E.var("u"))
    n, t1, t2 = rng.choice((4, 8, 16, 32)), rng.randint(2, 5), rng.randint(2, 6)
    carry, last = 2 * t2 * n, max(t1, 2 * t2 * (n - 1) + t1)
    pa = part("a", p["a"], "Stellen Sie die Wahrheitstabelle für $d$ und $w$ auf.", block(truth(ns, cols)), [("Spalte $d$", 1.5), ("Spalte $w$", 1.5)], 5.0, "adder_table")
    pb = part("b", p["b"], r"Geben Sie $d$ nur mit dem Operator $\oplus$ und $w$ als minimale disjunktive Normalform an.", rf"$d = {E.tex(x)}$ und $w = {E.tex(w)}$.",
              [("Funktion $d$", 1), ("Funktion $w$", 2)], 3.5, "adder_equations", "a")
    pc = part("c", p["c"], rf"Nun werden {n} dieser Bausteine hintereinandergeschaltet: Der Ausgang $w$ jeder Stelle führt auf den Eingang $u$ der nächsten. In jedem Baustein entsteht $d$ durch ein einziges Gatter mit drei "
              rf"Eingängen und {t1} ns Laufzeit, $w$ durch zwei Gatterstufen mit je {t2} ns. Alle Eingänge und der erste Eingang $u$ liegen gleichzeitig an. Nach welcher Zeit sind der letzte Ausgang $w$ und nach welcher "
              "Zeit alle Ausgänge $d$ stabil?", rf"Das Signal läuft durch alle {n} Stellen: letzter Ausgang $w$ nach ${n} \cdot 2 \cdot {t2} = {carry}$ ns. Die höchste Stelle $d$ wartet auf den Eingang $u$, der nach "
              rf"${n - 1} \cdot 2 \cdot {t2} = {2 * t2 * (n - 1)}$ ns stabil ist: alle Ausgänge $d$ nach ${last}$ ns.", [("Weg des Übertrags", 2), ("Ergebnisse", 1)], 3.5, "ripple_delay")
    return task("adder_cell", word, rf"Ein {word} hat die Eingänge $x$, $y$, $u$ und die Ausgänge $d$ und $w$. {what}", [pa, pb, pc], {"kind": word, "n": n, "xor_ns": t1, "stage_ns": t2})


FUNCS = {(0, 0, 0): "0", (1, 0, 0): "a", (0, 1, 0): "b", (1, 1, 0): "a + b", (1, 1, 1): "a + b + 1", (1, -1, 0): "a - b", (1, -1, -1): "a - b - 1", (-1, 1, 0): "b - a", (-1, 1, -1): "b - a - 1",
         (1, 0, 1): "a + 1", (1, 0, -1): "a - 1", (0, 1, 1): "b + 1", (0, 1, -1): "b - 1", (-1, 0, 0): "-a", (0, -1, 0): "-b", (0, 0, 1): "1", (0, 0, -1): "-1", (-1, 0, -1): "-a - 1", (0, -1, -1): "-b - 1",
         (-1, -1, -1): "-a - b - 1", (-1, -1, -2): "-a - b - 2", (0, 0, -2): "-2"}


def alu_control(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 4}, spec.get("points"))
    n = rng.choice((4, 8))
    # first operand: (a AND s4) XOR s3, second operand: (b AND s2) XOR s1, carry s0
    fn: dict[tuple[int, int, int], list[tuple[int, ...]]] = {}
    for s in E.rows(5):
        a = (-1 if s[1] else 1) if s[0] else 0
        b = (-1 if s[3] else 1) if s[2] else 0
        fn.setdefault((a, b, s[4] - s[1] - s[3]), []).append(s)
    k = max(3, min(5, p["a"]))
    known = [f for f in fn if f in FUNCS]
    hard = [f for f in known if abs(f[0]) + abs(f[1]) + abs(f[2]) >= 2]
    first = rng.sample(hard, k - 1) + rng.sample([f for f in known if f not in hard], 1)
    rng.shuffle(first)
    second = rng.sample([f for f in known if f not in first and f in hard], min(max(3, min(5, p["b"])), len([f for f in hard if f not in first])))
    ctl = [rng.choice(fn[f]) for f in first]
    sh = [rf"$s_{i}$" for i in (4, 3, 2, 1, 0)]

    def line(s: tuple[int, ...]) -> list[str]:
        return [f"${b}$" for b in s]

    def op(name: str, m: int, x: int) -> str:
        return (rf"\overline{{{name}}}" if x else name) if m else ("1" * n if x else "0" * n)
    rows = [[*line(s), rf"${op('a', s[0], s[1])}$", rf"${op('b', s[2], s[3])}$", f"${FUNCS[f]}$"] for s, f in zip(ctl, first)]
    rowb = [[f"${FUNCS[f]}$", *line(min(fn[f]))] for f in second]
    more = any(len(fn[f]) > 1 for f in second)
    intro = (rf"Eine arithmetisch-logische Einheit besteht aus einem {n}-Bit-Addierer mit Übertragseingang. Für jede Bitstelle $i$ liegen am Addierer die Operanden $(a_i \wedge s_4) \oplus s_3$ und "
             rf"$(b_i \wedge s_2) \oplus s_1$ an, am Übertragseingang $s_0$. Alle Zahlen sind im Zweierkomplement mit {n} Bits dargestellt; der ausgehende Übertrag entfällt.")
    pa = part("a", p["a"], "Welche Funktion von $a$ und $b$ berechnet die Einheit bei den folgenden Steuersignalen? Geben Sie einen arithmetischen Ausdruck an." +
              block(tab([*sh, "Ergebnis"], [[*line(s), r"\hspace*{2.5cm}"] for s in ctl], "ccccc|c")), r"Mit $\overline{x} = -x - 1$ und der Darstellung der Zahl $-1$ durch lauter Einsen:" +
              block(tab([*sh, "1. Operand", "2. Operand", "Ergebnis"], rows, "ccccc|cc|c")), [("je Zeile", 1.0)] * k, 1.5, "alu_function")
    pb = part("b", p["b"], "Geben Sie Steuersignale an, mit denen die Einheit die folgenden Funktionen berechnet." + block(tab(["Funktion", *sh], [[f"${FUNCS[f]}$", *[r"\hspace*{0.5cm}"] * 5] for f in second], "l|ccccc")),
              block(tab(["Funktion", *sh], rowb, "l|ccccc")) + ("Für einige Funktionen gibt es mehrere richtige Belegungen." if more else ""), [("je Funktion", 1.0)] * len(second), 1.5, "alu_control")
    return task("alu_control", "Arithmetisch-logische Einheit", intro, [pa, pb], {"bits": n, "first": [list(s) for s in ctl], "second": [list(f) for f in second]})


def comparator(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 4}, spec.get("points"))
    kind = rng.choice(("größer als", "kleiner als", "mindestens so groß wie", "höchstens so groß wie"))
    op = {"größer als": lambda u, v: u > v, "kleiner als": lambda u, v: u < v, "mindestens so groß wie": lambda u, v: u >= v, "höchstens so groß wie": lambda u, v: u <= v}[kind]
    ns = ["x1", "x0", "y1", "y0"]
    t = tuple(int(op(2 * r[0] + r[1], 2 * r[2] + r[3])) for r in E.rows(4))
    val = rng.choice((1, 0))
    c, m = _cover(4, t, val)
    form = E.dnf(c, ns) if val else E.knf(c, ns)
    names3 = ["x", "y", "r"]
    # the cell of the next higher position decides unless both bits are equal
    cell = tuple(int(op(r[0], r[1]) if r[0] != r[1] else r[2]) for r in E.rows(3))
    cc, mc = _cover(3, cell, 1)
    r0 = int(op(0, 0))
    n = rng.choice((4, 8, 16))
    pa = part("a", p["a"], rf"Bestimmen Sie eine minimale {'disjunktive' if val else 'konjunktive'} Normalform der Funktion $f$, die genau dann den Wert 1 hat, wenn die Zahl $(x_1\,x_0)_2$ {kind} die Zahl $(y_1\,y_0)_2$ ist.",
              block(kv_tex(ns, list(t), c)) + rf"$f = {E.tex(form)}$." + _many(m), [("Werte der Funktion", 2), ("Normalform", 2)], 5.5, "comparator_function")
    pb = part("b", p["b"], rf"Zwei {n}-Bit-Zahlen sollen stellenweise verglichen werden. Jede Stelle erhält die Bits $x$ und $y$ sowie das Ergebnis $r$ der niederwertigeren Stellen (1, wenn deren Zahl {kind} die andere ist) und liefert "
              r"das neue Ergebnis $r'$. Geben Sie $r'$ als minimale disjunktive Normalform an. Welcher Wert liegt am Eingang $r$ der niederwertigsten Stelle?",
              rf"Bei verschiedenen Bits entscheidet diese Stelle, bei gleichen Bits bleibt $r$ erhalten:" + block(truth(names3, {"r'": cell})) + rf"$r' = {E.tex(E.dnf(cc, names3))}$." + _many(mc) +
              rf" Am Anfang gilt $r = {r0}$, weil zwei gleiche Zahlen {'die Bedingung erfüllen' if r0 else 'die Bedingung nicht erfüllen'}.", [("Funktion der Stelle", 3), ("Anfangswert", 1)], 5.0, "comparator_cascade")
    return task("comparator", "Vergleicher", "Vorzeichenlose Binärzahlen werden durch ein Schaltnetz verglichen.", [pa, pb], {"relation": kind, "form": val, "n": n})


BUILD = {f.__name__: f for f in (circuit_analysis, circuit_design, circuit_equivalence, network_rewrite, mux_function, decoder_pla, adder_cell, alu_control, comparator)}
