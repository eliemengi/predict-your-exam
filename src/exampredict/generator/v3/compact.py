"""Page-2 task grammars of generator v3 (config/generator/v3/grammars_v1.yaml).

Each builder receives the seeded RNG, the planned parts (id -> points, only the parts in the plan) and a context
with the evidence-weighted chooser. It returns a ``MainTask`` whose ``data`` holds the instance parameters and
the claimed results; ``checks.validate_task`` recomputes them on a separate code path."""
from __future__ import annotations

import math
from typing import Any, Callable

from exampredict.generator.v3 import fmt3, mathx
from exampredict.generator.v3.model import GenerationError, Item, MainTask
from exampredict.generator.v3.originality import fingerprint

Z = r"\mathbb{Z}"


def split(points: int, parts: list[tuple[str, float]]) -> list[tuple[str, int]]:
    """Practice marking guide: distribute integer points over criteria by weight (largest remainder)."""
    tot = sum(w for _, w in parts)
    raw = [points * w / tot for _, w in parts]
    base = [int(x) for x in raw]
    rest = points - sum(base)
    order = sorted(range(len(parts)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:rest]:
        base[i] += 1
    return [(parts[i][0], base[i]) for i in range(len(parts)) if base[i] > 0]


def _labels(n: int) -> list[str]:
    return "abcdefgh"[:n]


def _assemble(grammar: str, title: str, intro: str, specs: list[dict], plan: dict[str, int], data: dict,
              sol_intro: str = "") -> MainTask:
    specs = [s for s in specs if s["id"] in plan]
    items = []
    for lab, s in zip(_labels(len(specs)), specs):
        pts = plan[s["id"]]
        items.append(Item(label=lab, text=s["text"], answer=s["answer"], points=pts, topic=s["topic"],
                          methods=s["methods"], marking=split(pts, s["marking"]), secondary=s.get("secondary", []),
                          verification=s.get("verification", "computed"), checks=s.get("checks", []),
                          depends_on=s.get("depends_on", []), data={"part": s["id"]}))
    # dependencies refer to part ids -> labels
    lab_of = {s["id"]: it.label for s, it in zip(specs, items)}
    for it in items:
        it.depends_on = [lab_of[d] for d in it.depends_on if d in lab_of]
    return MainTask(number=0, role="compact_tasks", grammar=grammar, title=title, intro=intro, items=items,
                    data=data, sol_intro=sol_intro)


# =============================================================================================== polynomials
def poly_division_zp(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    method = ctx.choose_method("table", ["mod.mult_table", "mod.inverse_inspection"], rng) if "table" in plan \
        else "mod.inverse_inspection"
    for attempt in range(1, ctx.max_redraws + 1):
        p = 5 if method == "mod.mult_table" else rng.choice([5, 7])
        m = [rng.randrange(2, p), rng.randrange(0, p), rng.randrange(1, p)]
        pc = [rng.randrange(1, p)] + [rng.randrange(0, p) for _ in range(5)]
        q, r, steps = mathx.poly_divmod_steps(pc, m, p)
        rt = mathx.poly_trim(r)
        if rt == [0] or q.count(0) > 1 or pc.count(0) > 2:
            continue
        if ctx.reused("polynomial", p, pc) or ctx.reused("polynomial", p, m):
            continue
        break
    else:
        raise GenerationError("poly_division_zp: no admissible instance")
    ctx.attempts = attempt
    # v3.1 error-finding part: drawn only when planned (v3 plans never contain it -> identical RNG stream)
    c_rc = rng.randrange(1, p) if "remainder_critique" in plan else None
    inv = {a: mathx.inv_mod(a, p) for a in range(1, p)}
    roots = [x for x in range(p) if mathx.poly_eval(m, x, p) == 0]
    zp = f"{Z}_{{{p}}}"
    intro = (rf"Wir rechnen im Polynomring ${zp}[X]$ mit den Polynomen"
             rf"\[ p(X) := {fmt3.poly_x(pc)} \qquad\text{{und}}\qquad m(X) := {fmt3.poly_x(m)}. \]")
    if method == "mod.mult_table":
        t_text = rf"Erstellen Sie die Multiplikationstafel für ${zp}$."
        rows = " \\\\ ".join(f"{a} & " + " & ".join(str(a * b % p) for b in range(p)) for a in range(p))
        t_ans = (rf"\[\begin{{array}}{{c|{'c' * p}}} \odot & " + " & ".join(map(str, range(p)))
                 + r" \\ \hline " + rows + r" \end{array}\]"
                 + rf"Insbesondere ist ${m[0]}^{{-1}} = {inv[m[0]]}$ in ${zp}$ (benötigt für (b)).")
        t_mark = [("Tafel vollständig und korrekt", 3)]
    else:
        t_text = rf"Bestimmen Sie zu jedem Element $a \in {zp} \setminus \{{0\}}$ das multiplikative Inverse $a^{{-1}}$."
        t_ans = (rf"\[\begin{{array}}{{c|{'c' * (p - 1)}}} a & " + " & ".join(map(str, range(1, p)))
                 + r" \\ \hline a^{-1} & " + " & ".join(str(inv[a]) for a in range(1, p)) + r" \end{array}\]"
                 + rf"(jeweils $a \cdot a^{{-1}} = 1$ in ${zp}$; z.\,B. ${m[0]} \cdot {inv[m[0]]} = "
                   rf"{m[0] * inv[m[0]]} = 1$ in ${zp}$).")
        t_mark = [("alle Inversen korrekt", 3)]
    q_x, r_x = fmt3.poly_x(mathx.poly_trim(q)), fmt3.poly_x(rt)
    specs = [
        {"id": "table", "topic": "MOD", "methods": [method], "text": t_text, "answer": t_ans, "marking": t_mark},
        {"id": "division", "topic": "POLY", "methods": ["poly.tuple_division_zp"], "secondary": ["MOD.INV"],
         "text": (r"Berechnen Sie in \textbf{Tupelschreibweise} die Polynomdivision "
                  r"$p(X) = m(X) \cdot q(X) + r(X)$, d.\,h. bestimmen Sie $q(X)$ und $r(X)$ mit "
                  r"$\deg(r) < \deg(m)$."),
         "answer": (rf"Mit ${m[0]}^{{-1}} = {inv[m[0]]}$ in ${zp}$ (Rechnung in ${zp}$):"
                    rf"\[{fmt3.division_scheme(pc, m, p, q, r, steps)}\]"
                    rf"Also $q = {fmt3.tup(q)}$ und $r = {fmt3.tup(rt)}$."),
         "marking": [("Divisionsschema mit korrekten Teilschritten", 0.5), ("Quotient q korrekt", 0.3),
                     ("Rest r korrekt", 0.2)],
         "depends_on": ["table"]},
        {"id": "written_out", "topic": "POLY", "methods": ["poly.expanded_representation"],
         "text": r"Geben Sie $q(X)$ und $r(X)$ \textbf{ausgeschrieben mit Potenzen von $X$} an.",
         "answer": (rf"$q(X) = {q_x}$, \quad $r(X) = {r_x}$. \\ Also: ${fmt3.poly_x(pc)} = "
                    rf"({fmt3.poly_x(m)}) \cdot ({q_x}) + ({r_x})$."),
         "marking": [("q(X) korrekt ausgeschrieben", 0.5), ("r(X) korrekt ausgeschrieben", 0.5)],
         "depends_on": ["division"]},
        {"id": "check", "topic": "POLY", "methods": ["poly.division_check"],
         "text": r"Führen Sie die Probe $m(X) \cdot q(X) + r(X) = p(X)$ in Tupelschreibweise durch.",
         "answer": rf"\[{fmt3.product_scheme(m, q, rt, p)}\]Das Ergebnis ist $p = {fmt3.tup(pc)}$.",
         "marking": [("Produkt m·q korrekt", 0.6), ("Addition von r und Vergleich mit p", 0.4)],
         "depends_on": ["division"]},
        {"id": "roots", "topic": "POLY", "methods": ["poly.roots"],
         "text": rf"Bestimmen Sie alle Nullstellen von $m(X)$ in ${zp}$.",
         "answer": (r"Einsetzen aller Elemente: " + ", ".join(
             f"$m({x}) = {mathx.poly_eval(m, x, p)}$" for x in range(p)) + ". "
             + (("Nullstellen: $" + ", ".join(map(str, roots)) + "$.") if roots
                else rf"$m(X)$ hat keine Nullstelle in ${zp}$.")),
         "marking": [("Auswertung an allen Stellen", 0.6), ("Nullstellenmenge korrekt", 0.4)]},
    ]
    data = {"p": p, "pc": pc, "m": m, "q": q, "r": rt, "steps": steps, "table_method": method,
            "inverses": {str(k): v for k, v in inv.items()}, "roots": roots,
            "fingerprints": [fingerprint("polynomial", p, pc), fingerprint("polynomial", p, m)]}
    if c_rc is not None:
        specs.append(_remainder_critique(p, m, rt, c_rc, zp))
        r2 = [0] * (len(m) - len(rt)) + list(rt)
        data["critique"] = {"c": c_rc, "r_tilde": [(c_rc * a + b) % p for a, b in zip(m, r2)]}
    return _assemble("poly_division_zp", "Polynome", intro, specs, plan, data)


def _remainder_critique(p: int, m: list[int], r: list[int], c: int, zp: str) -> dict[str, Any]:
    """Error finding (v3.1): with q~ := q - c
    and r~ := r + c * m the identity m * q~ + r~ = p holds, but r~ is no remainder (deg r~ = deg m), so uniqueness of
    division with remainder is not refuted. Symbolic in q and r: the text reveals nothing of the division result."""
    lead = (c * m[0]) % p
    prod = f"{c} \\cdot {m[0]} = {c * m[0]}" + (f" = {lead}" if c * m[0] != lead else "")
    deg_m = len(m) - 1
    return {
        "id": "remainder_critique", "topic": "POLY", "methods": ["poly.remainder_condition", "assess.error_finding"],
        "text": (rf"Jemand setzt $\tilde q(X) := q(X) - {c}$ und $\tilde r(X) := r(X) + {c} \cdot m(X)$ und folgert aus "
                 r"$m(X) \cdot \tilde q(X) + \tilde r(X) = p(X)$, die Polynomdivision sei nicht eindeutig. Stimmen "
                 r"Gleichung und Folgerung? Begründen Sie."),
        "answer": (rf"Die Gleichung stimmt: $m \cdot \tilde q + \tilde r = m \cdot q - {c} \cdot m + r + {c} \cdot m = "
                   rf"m \cdot q + r = p$. Die Folgerung ist falsch: Der Leitkoeffizient von ${c} \cdot m(X)$ ist ${prod}$ "
                   rf"in ${zp}$, also $\neq 0$, und $\deg(r) < {deg_m}$; daher ist $\deg(\tilde r) = {deg_m} = \deg(m)$. "
                   r"Damit ist $\tilde r$ kein Rest im Sinne der Polynomdivision (verlangt ist $\deg(r) < \deg(m)$ oder "
                   r"$r = (0)$), und die Eindeutigkeit von $q$ und $r$ wird nicht widerlegt."),
        "marking": [("Gleichung nachgerechnet", 0.4), ("Fehler benannt: der neue Rest hat denselben Grad wie m, ist also kein Rest", 0.6)],
        "verification": "computed",
        "checks": ["identity m*q~ + r~ = p and deg r~ = deg m recomputed; argument text is template"],
        "depends_on": ["division"],
    }


# =============================================================================================== functions
def _inj(images: list[int]) -> bool:
    return len(set(images)) == len(images)


def function_finite_map(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    for attempt in range(1, ctx.max_redraws + 1):
        n = rng.choice([6, 7])
        perm = list(range(1, n + 1))
        rng.shuffle(perm)
        x1, x2 = sorted(rng.sample(range(1, n + 1), 2))
        missed = perm[x2 - 1]
        images = perm[:]
        images[x2 - 1] = images[x1 - 1]
        if any(images[i] == i + 1 for i in range(n)) and sum(images[i] == i + 1 for i in range(n)) > 1:
            continue                    # at most one fixed point keeps the cycle part non-trivial
        if ctx.reused("finite_map", n, images):
            continue
        break
    else:
        raise GenerationError("function_finite_map: no admissible instance")
    ctx.attempts = attempt
    y = images[x1 - 1]
    mods = []
    for x in (x1, x2):
        f2 = images[:]
        f2[x - 1] = missed
        mods.append({"changed": x, "images": f2, "cycles": mathx.cycles_of(f2),
                     "inverse_cycles": mathx.cycles_of(mathx.inverse_images(f2))})
    M = fmt3.zset(n, 1)
    intro = (rf"Gegeben seien $M := {M}$ und die Funktion $f\colon M \to M$ mit"
             rf"\[ {fmt3.assignments_tex(images)}. \]")
    arrows = ", ".join(rf"${i + 1} \to {v}$" for i, v in enumerate(images))
    alt = lambda key: r" \quad bzw. \quad ".join(  # noqa: E731
        rf"$\tilde f = {fmt3.cycles_tex(md[key])}$" + (rf" (Variante $\tilde f({md['changed']}) := {missed}$)")
        for md in mods)
    specs = [
        {"id": "graph", "topic": "FUNC", "methods": ["func.graph_finite"],
         "text": r"Stellen Sie $f$ graphisch dar (Pfeildiagramm wie in der Vorlesung).",
         "answer": rf"Pfeildiagramm auf $M$ mit den Pfeilen {arrows}.",
         "marking": [("alle Pfeile korrekt", 1.0)], "verification": "structural"},
        {"id": "properties", "topic": "FUNC", "methods": ["func.injective_surjective"],
         "text": r"Ist $f$ injektiv, surjektiv oder bijektiv? Begründen Sie Ihre Antwort.",
         "answer": (rf"Nicht injektiv: $f({x1}) = f({x2}) = {y}$ mit ${x1} \neq {x2}$. "
                    rf"Nicht surjektiv: ${missed} \in M$ hat kein Urbild. Damit ist $f$ auch nicht bijektiv."),
         "marking": [("injektiv: nein mit Gegenbeispiel", 0.4), ("surjektiv: nein mit fehlendem Bild", 0.4),
                     ("bijektiv: nein", 0.2)]},
        {"id": "modify", "topic": "FUNC", "methods": ["func.minimal_modification"],
         "text": (r"Ändern Sie genau einen Funktionswert von $f$ so, dass eine bijektive Funktion "
                  r"$\tilde f\colon M \to M$ entsteht. Geben Sie $\tilde f$ an."),
         "answer": (rf"Zwei Lösungen: $\tilde f({x1}) := {missed}$ oder $\tilde f({x2}) := {missed}$ "
                    r"(alle anderen Werte wie bei $f$). Dann wird jedes Element von $M$ genau einmal getroffen."),
         "marking": [("geänderter Wert korrekt", 0.6), ("Begründung der Bijektivität", 0.4)],
         "depends_on": ["properties"]},
        {"id": "cycles", "topic": "PERM", "methods": ["perm.canonical_cycles"],
         "text": r"Geben Sie $\tilde f$ als Zerlegung in kanonische Zyklen an.",
         "answer": alt("cycles") + ".",
         "marking": [("Zyklen korrekt (zur eigenen Änderung)", 0.7), ("kanonische Form inkl. Fixpunkte", 0.3)],
         "depends_on": ["modify"]},
        {"id": "inverse", "topic": "PERM", "methods": ["perm.inverse_order"],
         "text": r"Geben Sie die Umkehrfunktion $\tilde f^{-1}$ als Zerlegung in kanonische Zyklen an.",
         "answer": (r"Jeder Zyklus wird rückwärts durchlaufen: " + alt("inverse_cycles").replace(r"\tilde f =",
                                                                                                r"\tilde f^{-1} =") + "."),
         "marking": [("Umkehrung korrekt", 0.7), ("kanonische Form", 0.3)], "depends_on": ["cycles"]},
    ]
    data = {"n": n, "images": images, "collision": [x1, x2], "value": y, "missed": missed, "modifications": mods,
            "injective": False, "surjective": False,
            "fingerprints": [fingerprint("finite_map", n, images)]}
    return _assemble("function_finite_map", "Funktionen", intro, specs, plan, data)


def function_mod_formula(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    for attempt in range(1, ctx.max_redraws + 1):
        n = rng.choice([8, 9, 10])
        a = rng.choice([x for x in range(2, n) if math.gcd(x, n) in (2, 3)])
        b = rng.randrange(1, n)
        c = rng.choice([x for x in range(2, n - 1) if math.gcd(x, n) == 1])
        e = rng.randrange(0, n)
        g = [(c * x + e) % n for x in range(n)]
        cyc = mathx.cycles_of([v + 1 for v in g])
        if len(cyc) == n or max(len(z) for z in cyc) < 3:
            continue                    # want a non-trivial cycle structure
        if ctx.reused("affine_map", n, a % n, b % n) or ctx.reused("affine_map", n, c % n, e % n):
            continue
        break
    else:
        raise GenerationError("function_mod_formula: no admissible instance")
    ctx.attempts = attempt
    f = [(a * x + b) % n for x in range(n)]
    xs = list(range(n))
    cycles = [[v - 1 for v in z] for z in mathx.cycles_of([v + 1 for v in g])]
    u = mathx.inv_mod(c, n)
    v = (-u * e) % n
    order = math.lcm(*[len(z) for z in cycles])
    coll = next((x1, x2) for x1 in xs for x2 in xs if x1 < x2 and f[x1] == f[x2])
    missed = next(y for y in xs if y not in f)
    M = fmt3.zset(n)
    intro = (rf"Für die Menge $M := {M}$ seien die Funktionen $f\colon M \to M$ und $g\colon M \to M$ gegeben durch"
             rf"\[ f(x) := ({a} \cdot x + {b}) \bmod {n} \qquad\text{{und}}\qquad g(x) := ({c} \cdot x"
             + (f" + {e}" if e else "") + rf") \bmod {n}. \]")
    specs = [
        {"id": "table", "topic": "FUNC", "methods": ["func.value_table"],
         "text": r"Erstellen Sie Wertetabellen für $f$ und $g$.",
         "answer": rf"\[{fmt3.value_table('f', xs, f)} \qquad {fmt3.value_table('g', xs, g)}\]",
         "marking": [("Wertetabelle f", 0.5), ("Wertetabelle g", 0.5)]},
        {"id": "properties", "topic": "FUNC", "methods": ["func.injective_surjective"],
         "text": r"Untersuchen Sie $f$ und $g$ jeweils auf Injektivität, Surjektivität und Bijektivität (mit Begründung).",
         "answer": (rf"$f$ ist nicht injektiv ($f({coll[0]}) = f({coll[1]}) = {f[coll[0]]}$), nicht surjektiv "
                    rf"(${missed}$ wird nicht getroffen), also nicht bijektiv. $g$ trifft laut Tabelle jedes Element "
                    rf"von $M$ genau einmal, ist also injektiv und surjektiv, d.\,h. bijektiv "
                    rf"(es ist $\mathrm{{ggT}}({c}, {n}) = 1$)."),
         "marking": [("f: nicht injektiv, nicht surjektiv mit Begründung", 0.5),
                     ("g: bijektiv mit Begründung", 0.5)], "depends_on": ["table"]},
        {"id": "inverse_fn", "topic": "FUNC", "methods": ["func.inverse_function"], "secondary": ["MOD.INV"],
         "text": (r"Geben Sie für die bijektive der beiden Funktionen die Umkehrfunktion in der Form "
                  rf"$x \mapsto (u \cdot x + v) \bmod {n}$ mit $u, v \in M$ an."),
         "answer": (rf"Aus $y = ({c} x" + (f" + {e}" if e else "") + rf") \bmod {n}$ folgt mit "
                    rf"${c}^{{-1}} = {u}$ in ${Z}_{{{n}}}$ (${c} \cdot {u} = {c * u} \equiv 1 \pmod{{{n}}}$): "
                    rf"$g^{{-1}}\colon M \to M,\; g^{{-1}}(x) := ({u} \cdot x + {v}) \bmod {n}$. "
                    rf"Kontrolle z.\,B. $g^{{-1}}(g(1)) = g^{{-1}}({g[1]}) = ({u} \cdot {g[1]} + {v}) \bmod {n} = "
                    rf"{(u * g[1] + v) % n}$."),
         "marking": [("Inverses von c modulo n", 0.4), ("u und v korrekt", 0.4), ("vollständige Angabe", 0.2)],
         "depends_on": ["properties"]},
        {"id": "cycles", "topic": "PERM", "methods": ["perm.canonical_cycles"],
         "text": r"Geben Sie die bijektive der beiden Funktionen als Zerlegung in kanonische Zyklen an.",
         "answer": rf"$g = {fmt3.cycles_tex(cycles)}$.",
         "marking": [("Zyklen korrekt", 0.7), ("kanonische Form inkl. Fixpunkte", 0.3)], "depends_on": ["table"]},
        {"id": "order", "topic": "PERM", "methods": ["perm.inverse_order"],
         "text": r"Bestimmen Sie die kleinste Zahl $k \geq 1$ mit $g^k = \mathrm{id}_M$.",
         "answer": (r"$k = \mathrm{kgV}(" + ", ".join(str(len(z)) for z in cycles) + rf") = {order}$ "
                    r"(kleinstes gemeinsames Vielfaches der Zykluslängen)."),
         "marking": [("Zykluslängen", 0.4), ("k korrekt", 0.6)], "depends_on": ["cycles"]},
    ]
    data = {"n": n, "f": [a, b], "g": [c, e], "f_values": f, "g_values": g, "g_cycles": cycles,
            "g_inverse": [u, v], "order": order, "f_injective": False, "f_surjective": False,
            "g_bijective": True, "fingerprints": [fingerprint("affine_map", n, a % n, b % n),
                                                  fingerprint("affine_map", n, c % n, e % n)]}
    return _assemble("function_mod_formula", "Funktionen", intro, specs, plan, data)


# =============================================================================================== structures
# indefinite article for each classification the checker can derive (checks._structure); the result sentence is
# built from the computed classification, never from the family name (Phase 7.5 stabilization)
ARTICLE = {"abelsche Gruppe": "eine", "Gruppe": "eine", "kommutatives Monoid, aber keine Gruppe": "ein",
           "Monoid, aber keine Gruppe": "ein", "Halbgruppe": "eine",
           "Magma (weder Halbgruppe noch Monoid oder Gruppe)": "ein"}
FAMILIES: dict[str, dict[str, Any]] = {
    "add_shift": {"neutral": True}, "add_mult": {"neutral": True}, "difference": {"neutral": False},
    "scaled_mult": {"neutral": True},
}


def op_of(family: str, n: int, s: int) -> Callable[[int, int], int]:
    if family == "add_shift":
        return lambda a, b: (a + b + s) % n
    if family == "add_mult":
        return lambda a, b: (a + b + a * b) % n
    if family == "difference":
        return lambda a, b: (a - b) % n
    if family == "scaled_mult":
        return lambda a, b: (s * a * b) % n
    raise ValueError(family)


def structure_operation(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    fams = [f for f in FAMILIES if FAMILIES[f]["neutral"] or "inverses" not in plan]
    family = ctx.choose_option("structure_family", {f: ["alg.group_investigation"] for f in fams}, rng,
                               uniform=True)
    for attempt in range(1, ctx.max_redraws + 1):
        if family == "scaled_mult":
            n = rng.choice([5, 7])
            s = rng.randrange(2, n)
            G = list(range(1, n))
        else:
            n = rng.choice([5, 6, 7, 8])
            s = rng.randrange(1, n) if family == "add_shift" else 0
            G = list(range(n))
        op = op_of(family, n, s)
        k = rng.choice(G)
        lval = rng.choice(G)
        sols = [x for x in G if op(k, x) == lval]
        e0 = next((e for e in G if all(op(e, a) == a == op(a, e) for a in G)), None)
        if len(sols) != 1 or k == lval or k == e0:          # k = neutral element: the equation is trivial
            continue
        if ctx.reused("operation", family, n, [s]):
            continue
        break
    else:
        raise GenerationError("structure_operation: no admissible instance")
    ctx.attempts = attempt
    x0 = sols[0]
    Gs = fmt3.zset(n - 1, 1) if family == "scaled_mult" else fmt3.zset(n)
    defs = {"add_shift": rf"a \ast b := (a + b + {s}) \bmod {n}",
            "add_mult": rf"a \ast b := (a + b + a \cdot b) \bmod {n}",
            "difference": rf"a \ast b := (a - b) \bmod {n}",
            "scaled_mult": rf"a \ast b := ({s} \cdot a \cdot b) \bmod {n}"}
    intro = (rf"Auf der Menge $G := {Gs}$ sei die Verknüpfung $\ast$ definiert durch"
             rf"\[ {defs[family]} \]"
             r"(mit $+$ und $\cdot$ als Addition und Multiplikation auf den ganzen Zahlen).")
    neutral = next((e for e in G if all(op(e, a) == a and op(a, e) == a for a in G)), None)
    inverses = ({a: next((b for b in G if op(a, b) == neutral and op(b, a) == neutral), None) for a in G}
                if neutral is not None else {})
    assoc_ce = next(((a, b, c) for a in G for b in G for c in G if op(op(a, b), c) != op(a, op(b, c))), None)
    comm_ce = next(((a, b) for a in G for b in G if op(a, b) != op(b, a)), None)
    no_inv = [a for a in G if neutral is not None and inverses[a] is None]
    if family == "add_shift":
        e_txt = rf"$e = {neutral}$, denn $a \ast {neutral} = (a + {neutral} + {s}) \bmod {n} = a$ für alle $a \in G$"
        inv_txt = rf"zu $a$ ist $a' = (-a - {2 * s}) \bmod {n}$ invers (z.\,B. ${k}' = {inverses[k]}$)"
        ass_txt = (rf"$(a \ast b) \ast c = (a + b + c + {2 * s}) \bmod {n} = a \ast (b \ast c)$ "
                   r"(Rechnen modulo $n$ ist mit $+$ verträglich)")
        cls = "abelsche Gruppe"
    elif family == "add_mult":
        e_txt = r"$e = 0$, denn $a \ast 0 = a + 0 + 0 = a$ für alle $a \in G$"
        inv_txt = (rf"es gibt nicht zu jedem Element ein Inverses: aus $a \ast b = 0$ folgt "
                   rf"$(1 + a)(1 + b) \equiv 1 \pmod{{{n}}}$, das ist für $a = {no_inv[0]}$ unlösbar "
                   rf"(${no_inv[0]} \ast b \neq 0$ für alle $b \in G$)")
        ass_txt = (r"$(a \ast b) \ast c = a + b + c + ab + ac + bc + abc = a \ast (b \ast c)$ (jeweils "
                   rf"$\bmod {n}$; der Ausdruck ist symmetrisch in $a, b, c$)")
        cls = "kommutatives Monoid, aber keine Gruppe"
    elif family == "difference":
        a_, b_, c_ = assoc_ce
        e_txt = rf"es gibt keines: für ein neutrales $e$ wäre $e = e \ast e = 0$, aber $0 \ast 1 = {op(0, 1)} \neq 1$"
        inv_txt = r"ohne neutrales Element sind inverse Elemente nicht definiert"
        ass_txt = (rf"nicht assoziativ: $({a_} \ast {b_}) \ast {c_} = {op(op(a_, b_), c_)} \neq "
                   rf"{op(a_, op(b_, c_))} = {a_} \ast ({b_} \ast {c_})$")
        cls = "Magma (weder Halbgruppe noch Monoid oder Gruppe)"
    else:
        cinv = mathx.inv_mod(s, n)
        e_txt = rf"$e = {neutral} = {s}^{{-1}}$, denn $a \ast {neutral} = {s} \cdot {neutral} \cdot a = a$ in ${Z}_{{{n}}}$"
        inv_txt = (rf"zu $a$ ist $a' = ({s}^{{-1}})^2 \cdot a^{{-1}} = {cinv * cinv % n} \cdot a^{{-1}}$ invers "
                   rf"(z.\,B. ${k}' = {inverses[k]}$)")
        ass_txt = (rf"$(a \ast b) \ast c = {s}^2 abc \bmod {n} = a \ast (b \ast c)$")
        cls = "abelsche Gruppe"
    clo_txt = (rf"abgeschlossen, da ein Rest modulo {n} in $G$ liegt"
               + (rf" (für $a, b \in G$ ist ${s}ab \not\equiv 0$, da {n} prim ist)" if family == "scaled_mult" else ""))
    comm_txt = (r"kommutativ, da $a \ast b = b \ast a$ für alle $a, b$ (die Definition ist symmetrisch in $a$ und $b$)"
                if comm_ce is None else
                rf"nicht kommutativ: ${comm_ce[0]} \ast {comm_ce[1]} = {op(*comm_ce)} \neq {op(comm_ce[1], comm_ce[0])} = "
                rf"{comm_ce[1]} \ast {comm_ce[0]}$")
    eq_txt = rf"Gesucht ist $x \in G$ mit ${k} \ast x = {lval}$."
    if family == "add_shift":
        eq_ans = rf"${k} + x + {s} \equiv {lval} \pmod{{{n}}}$, also $x = ({lval} - {k} - {s}) \bmod {n} = {x0}$."
    elif family == "add_mult":
        eq_ans = (rf"${k} + x + {k}x \equiv {lval}$, also ${1 + k} \cdot x \equiv {lval - k} \pmod{{{n}}}$; mit "
                  rf"${(1 + k) % n}^{{-1}} = {mathx.inv_mod(1 + k, n)}$ folgt $x = {x0}$.")
    elif family == "difference":
        eq_ans = rf"$({k} - x) \bmod {n} = {lval}$, also $x = ({k} - {lval}) \bmod {n} = {x0}$."
    else:
        eq_ans = (rf"${s} \cdot {k} \cdot x \equiv {lval} \pmod{{{n}}}$, also ${s * k % n} \cdot x \equiv {lval}$ und mit "
                  rf"${s * k % n}^{{-1}} = {mathx.inv_mod(s * k, n)}$ folgt $x = {x0}$.")
    eq_ans += rf" Probe: ${k} \ast {x0} = {op(k, x0)}$ \checkmark"
    inv_list = (", ".join(rf"${a}' = {inverses[a]}$" for a in G if inverses.get(a) is not None)
                + ("; ohne Inverses: $" + ", ".join(map(str, no_inv)) + "$" if no_inv else ""))
    specs = [
        {"id": "hierarchy", "topic": "ALG", "methods": ["alg.group_investigation"],
         "text": (r"Ordnen Sie $(G, \ast)$ in die Hierarchie Magma, Halbgruppe, Monoid, Gruppe ein. Untersuchen Sie "
                  r"dazu Abgeschlossenheit, Assoziativität, neutrales Element und inverse Elemente; begründen Sie "
                  r"jeweils oder geben Sie ein Gegenbeispiel an."),
         "answer": (rf"Abgeschlossenheit: {clo_txt}. Assoziativität: {ass_txt}. Neutrales Element: {e_txt}. "
                    rf"Inverse: {inv_txt}. Ergebnis: $(G, \ast)$ ist {ARTICLE[cls]} {cls}."),
         "marking": [("Abgeschlossenheit", 0.15), ("Assoziativität mit Begründung/Gegenbeispiel", 0.3),
                     ("neutrales Element", 0.25), ("inverse Elemente", 0.2), ("Einordnung", 0.1)],
         "verification": "computed", "checks": ["properties by brute force; argument text is template"]},
        {"id": "commutative", "topic": "ALG", "methods": ["alg.commutativity"],
         "text": r"Ist $(G, \ast)$ kommutativ? Begründen Sie.", "answer": comm_txt[0].upper() + comm_txt[1:] + ".",
         "marking": [("Entscheidung mit Begründung", 1.0)]},
        {"id": "equation", "topic": "MOD", "methods": ["mod.equation_in_structure"], "secondary": ["MOD.INV"],
         "text": rf"Lösen Sie die Gleichung ${k} \ast x = {lval}$ in $G$.", "answer": eq_txt + " " + eq_ans,
         "marking": [("Umformung modulo n", 0.6), ("Lösung mit Probe", 0.4)]},
        {"id": "inverses", "topic": "ALG", "methods": ["alg.group_investigation"],
         "text": r"Bestimmen Sie zu jedem Element von $G$, das bezüglich $\ast$ invertierbar ist, sein Inverses.",
         "answer": inv_list + ".", "marking": [("alle Inversen korrekt", 1.0)], "depends_on": ["hierarchy"]},
    ]
    data = {"family": family, "n": n, "s": s, "G": G, "k": k, "l": lval, "solution": x0, "neutral": neutral,
            "inverses": {str(a): b for a, b in inverses.items()}, "associative": assoc_ce is None,
            "commutative": comm_ce is None, "classification": cls,
            "fingerprints": [fingerprint("operation", family, n, [s])]}
    return _assemble("structure_operation", "Algebraische Strukturen", intro, specs, plan, data)


# =============================================================================================== residue classes
def euclid_congruence(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    for attempt in range(1, ctx.max_redraws + 1):
        m = rng.choice([x for x in range(21, 61) if any(x % t == 0 for t in (2, 3, 4))])
        a = rng.choice([x for x in range(7, m) if math.gcd(x, m) == 1])
        rows = mathx.euclid_rows(m, a)
        if not 3 <= len(rows) <= 5 or ctx.reused("euclid_pair", *sorted((a, m))):
            continue
        c = rng.randrange(2, m)
        t = rng.choice([t for t in (2, 3, 4) if m % t == 0])
        cand = [k for k in range(2, m) if math.gcd(k, m) == t and k != a]
        if not cand:
            continue
        k = rng.choice(cand)
        solvable = rng.random() < 0.75
        d_cands = [d for d in range(1, m) if (d % t == 0) == solvable]
        d = rng.choice(d_cands)
        break
    else:
        raise GenerationError("euclid_congruence: no admissible instance")
    ctx.attempts = attempt
    if "parameter" in plan:     # v3.1 parameter question: the example value is solvable and != 0 (drawn only then)
        d = rng.choice(list(range(t, m, t)))
        solvable = True
    g, al, be = mathx.bezout(m, a)
    inv = be % m
    x0 = (inv * c) % m
    sols: list[int] = []
    if solvable:
        mt0 = m // t
        y00 = (mathx.inv_mod(k // t, mt0) * (d // t)) % mt0
        sols = [y00 + j * mt0 for j in range(t)]
    Zm = f"{Z}_{{{m}}}"
    intro = (rf"Wir rechnen im Ring $({Zm}, \oplus, \odot)$. Verwenden Sie Restklassen mit den Operatoren $\oplus$ und "
             r"$\odot$; Endergebnisse sind mit eindeutigen Repräsentanten anzugeben.")
    probe = rf"{fmt3.signed_terms([(al, str(m)), (be, str(a))])} = {al * m} {'-' if be < 0 else '+'} {abs(be * a)} = {g}"
    if solvable:
        mt = m // t
        y0 = (mathx.inv_mod(k // t, mt) * (d // t)) % mt
        sev = (rf"Es ist $\mathrm{{ggT}}({k}, {m}) = {t}$ und ${t} \mid {d}$, also gibt es genau ${t}$ Lösungen. "
               rf"Division durch ${t}$: $[{k // t}] \odot x = [{d // t}]$ in ${Z}_{{{mt}}}$ liefert $x \equiv {y0} "
               rf"\pmod{{{mt}}}$, also $x \in \{{" + ", ".join(f"[{s}]" for s in sols) + r"\}$. "
               rf"Probe: $[{k}] \odot [{sols[0]}] = [{k * sols[0]}] = [{d}]$ \checkmark")
    else:
        sev = (rf"Es ist $\mathrm{{ggT}}({k}, {m}) = {t}$, aber ${t} \nmid {d}$: $[{k}] \odot x$ ist stets ein Vielfaches "
               rf"von ${t}$ (modulo {m}), daher gibt es keine Lösung.")
    specs = [
        {"id": "euclid", "topic": "DIV", "methods": ["div.euclid_table", "div.bezout_table"],
         "text": (rf"Berechnen Sie mit dem erweiterten Euklidischen Algorithmus $\mathrm{{ggT}}({m}, {a})$ sowie "
                  rf"$\alpha, \beta \in \mathbb{{Z}}$ mit $\mathrm{{ggT}}({m}, {a}) = \alpha \cdot {m} + \beta \cdot {a}$."),
         "answer": (rf"\[{fmt3.euclid_table(rows, m, a)}\]Also $\mathrm{{ggT}}({m}, {a}) = {g} = "
                    rf"{fmt3.signed_terms([(al, str(m)), (be, str(a))])}$. Probe: ${probe}$ \checkmark"),
         "marking": [("Divisionskette korrekt", 0.4), ("alpha und beta korrekt", 0.4), ("Probe", 0.2)]},
        {"id": "inverse", "topic": "MOD", "methods": ["mod.inverse_euclid"],
         "text": rf"Bestimmen Sie mit Hilfe von (a) das Inverse von $[{a}]$ in ${Zm}$.",
         "answer": (rf"Aus ${g} = {fmt3.signed_terms([(al, str(m)), (be, str(a))])}$ folgt $[{be}] \odot [{a}] = [1]$"
                    + (rf". Wegen $[{be}] = [{inv}]$ (eindeutiger Repräsentant) ist $[{a}]^{{-1}} = [{inv}]$"
                       if be != inv else rf", also $[{a}]^{{-1}} = [{inv}]$")
                    + rf". Probe: $[{a}] \odot [{inv}] = [{a * inv}] = [1]$ \checkmark"),
         "marking": [("Inverses korrekt (eindeutiger Repräsentant)", 0.7), ("Probe", 0.3)], "depends_on": ["euclid"]},
        {"id": "congruence", "topic": "MOD", "methods": ["mod.linear_congruence"],
         "text": rf"Lösen Sie in ${Zm}$ die Gleichung $[{a}] \odot x = [{c}]$ und führen Sie die Probe durch.",
         "answer": (rf"$x = [{a}]^{{-1}} \odot [{c}] = [{inv}] \odot [{c}] = [{inv * c}] = [{x0}]$. "
                    rf"Probe: $[{a}] \odot [{x0}] = [{a * x0}] = [{c}]$ \checkmark"),
         "marking": [("Multiplikation mit dem Inversen", 0.5), ("Ergebnis als eindeutiger Repräsentant", 0.3),
                     ("Probe", 0.2)], "depends_on": ["inverse"]},
        {"id": "several", "topic": "MOD", "methods": ["mod.solution_count"],
         "text": rf"Bestimmen Sie alle Lösungen der Gleichung $[{k}] \odot x = [{d}]$ in ${Zm}$.",
         "answer": sev,
         "marking": [("ggT und Lösbarkeitskriterium", 0.4), ("alle Lösungen bzw. Begründung der Unlösbarkeit", 0.6)]},
    ]
    data = {"m": m, "a": a, "rows": rows, "gcd": g, "alpha": al, "beta": be, "inverse": inv, "c": c, "x": x0,
            "k": k, "d": d, "t": t, "solutions": sols,
            "fingerprints": [fingerprint("euclid_pair", *sorted((a, m)))]}
    if "parameter" in plan:
        specs.append(_parameter_part(m, k, t, d, sols))
        data["parameter_values"] = list(range(0, m, t))
        data["parameter_count"] = t
    return _assemble("euclid_congruence", "Restklassen", intro, specs, plan, data)


def _parameter_part(m: int, k: int, t: int, d: int, sols: list[int]) -> dict[str, Any]:
    """Parameter question (v3.1). For which s is [k] (.) x = [s]
    solvable in Z_m, how many solutions, all solutions for one solvable s = d."""
    mt = m // t
    y0 = (mathx.inv_mod(k // t, mt) * (d // t)) % mt
    Zm = f"{Z}_{{{m}}}"
    answer = (rf"Es ist $\mathrm{{ggT}}({k}, {m}) = {t}$. Ist $x$ eine Lösung, so ist ${k} \cdot x = s + j \cdot {m}$ für "
              rf"ein $j \in {Z}$; wegen ${t} \mid {k}$ und ${t} \mid {m}$ folgt ${t} \mid s$. Ist umgekehrt "
              rf"$s = {t} \cdot s'$, so liefert Division durch ${t}$ die Gleichung $[{k // t}] \odot x = [s']$ in "
              rf"${Z}_{{{mt}}}$ mit $\mathrm{{ggT}}({k // t}, {mt}) = 1$, also genau eine Lösung modulo ${mt}$ und damit "
              rf"genau ${t}$ Lösungen in ${Zm}$. Ergebnis: lösbar genau für die Vielfachen von ${t}$, d.\,h. "
              rf"$s \in \{{0, {t}, {2 * t}, \dots, {m - t}\}}$, jeweils mit genau ${t}$ Lösungen; für alle anderen $s$ "
              rf"gibt es keine Lösung. Für $s = {d}$: $[{k // t}] \odot x = [{d // t}]$ in ${Z}_{{{mt}}}$ liefert "
              rf"$x \equiv {y0} \pmod{{{mt}}}$, also $x \in \{{" + ", ".join(f"[{v}]" for v in sols) + r"\}$. "
              rf"Probe: $[{k}] \odot [{sols[0]}] = [{k * sols[0]}] = [{d}]$ \checkmark")
    return {"id": "parameter", "topic": "MOD", "methods": ["mod.parameter_case_analysis", "mod.solution_count"],
            "text": (rf"Es sei $s \in \{{0, 1, \dots, {m - 1}\}}$ ein Parameter. Für welche Werte von $s$ ist die "
                     rf"Gleichung $[{k}] \odot x = [s]$ in ${Zm}$ lösbar, und wie viele Lösungen hat sie dann? "
                     rf"Geben Sie für $s = {d}$ alle Lösungen an."),
            "answer": answer,
            "marking": [("Lösbarkeitskriterium mit Begründung", 0.4), ("Anzahl der Lösungen", 0.2),
                        ("alle Lösungen für den gegebenen Wert mit Probe", 0.4)]}


# =============================================================================================== vector spaces
def vector_space_intro(rng: Any, plan: dict[str, int], ctx: Any) -> MainTask:
    for attempt in range(1, ctx.max_redraws + 1):
        p, dim = rng.choice([(5, 3), (3, 3), (5, 2), (7, 2)])
        u = [rng.randrange(0, p) for _ in range(dim)]
        v = [rng.randrange(0, p) for _ in range(dim)]
        if u.count(0) > 1 or v.count(0) > 1 or u == v:
            continue
        lam, mu = rng.randrange(2, p), rng.randrange(1, p)
        i, j = 1, 2
        form = rng.choice(["affine", "product", "homogeneous"])
        cst = rng.randrange(1, p) if form == "affine" else 0
        break
    else:
        raise GenerationError("vector_space_intro: no admissible instance")
    ctx.attempts = attempt
    Kp = f"{Z}_{{{p}}}"
    mu_txt = rf"{mu} \cdot " if mu != 1 else ""
    V = f"{Kp}^{{{dim}}}"
    w = [(lam * x + mu * y) % p for x, y in zip(u, v)]
    neg = [(-x) % p for x in u]
    U = [[(t * x) % p for x in u] for t in range(p)]
    zero = [0] * dim
    if form == "affine":
        cond = rf"x_{i} + x_{j} = {cst}"
        member = lambda x: (x[0] + x[1]) % p == cst  # noqa: E731
    elif form == "product":
        cond = rf"x_{i} \cdot x_{j} = 0"
        member = lambda x: (x[0] * x[1]) % p == 0  # noqa: E731
    else:
        cond = rf"x_{i} + x_{j} = 0"
        member = lambda x: (x[0] + x[1]) % p == 0  # noqa: E731
    is_sub = form == "homogeneous"
    if form == "affine":
        sub_ans = (rf"Nein. Der Nullvektor liegt nicht in $W$, da $0 + 0 = 0 \neq {cst}$; jeder Unterraum enthält aber "
                   r"$\vec 0$.")
        sub_method = "la.subspace_counterexample"
    elif form == "product":
        e1 = [1] + [0] * (dim - 1)
        e2 = [0, 1] + [0] * (dim - 2)
        sub_ans = (rf"Nein. Zwar ist $\vec 0 \in W$, aber $W$ ist nicht abgeschlossen bzgl. $+$: "
                   rf"${fmt3.vec(e1)}, {fmt3.vec(e2)} \in W$, ihre Summe ${fmt3.vec([1, 1] + [0] * (dim - 2))}$ "
                   rf"erfüllt $1 \cdot 1 = 1 \neq 0$.")
        sub_method = "la.subspace_counterexample"
    else:
        sub_ans = (r"Ja. $\vec 0 \in W$, also $W \neq \emptyset$. Für $\vec x, \vec y \in W$ ist $(x_1 + y_1) + "
                   r"(x_2 + y_2) = (x_1 + x_2) + (y_1 + y_2) = 0$, also $\vec x + \vec y \in W$; für $\lambda \in "
                   + Kp + r"$ ist $\lambda x_1 + \lambda x_2 = \lambda (x_1 + x_2) = 0$, also $\lambda \cdot \vec x \in W$.")
        sub_method = "la.subspace_proof"
    specs = [
        {"id": "arithmetic", "topic": "LA", "methods": ["la.vector_arithmetic"],
         "text": rf"Berechnen Sie ${lam} \cdot \vec u + {mu_txt}\vec v$.",
         "answer": (rf"${lam} \cdot {fmt3.vec(u)} + {mu_txt}{fmt3.vec(v)} = "
                    rf"{fmt3.vec([(lam * x) % p for x in u])} + {fmt3.vec([(mu * y) % p for y in v])} = {fmt3.vec(w)}$ "
                    rf"(komponentenweise in ${Kp}$)."),
         "marking": [("Skalarmultiplikation", 0.5), ("Addition modulo p", 0.5)]},
        {"id": "opposite", "topic": "LA", "methods": ["la.axioms"],
         "text": rf"Geben Sie den Nullvektor von $V$ und den Vektor $-\vec u$ an und zeigen Sie $\vec u + (-\vec u) = \vec 0$.",
         "answer": (rf"$\vec 0 = {fmt3.vec(zero)}$, $-\vec u = {fmt3.vec(neg)}$, denn ${fmt3.vec(u)} + {fmt3.vec(neg)} = "
                    rf"{fmt3.vec([x + y for x, y in zip(u, neg)])} = {fmt3.vec(zero)}$ in ${V}$."),
         "marking": [("Nullvektor", 0.3), ("-u korrekt", 0.4), ("Nachrechnen", 0.3)]},
        {"id": "multiples", "topic": "LA", "methods": ["la.scalar_multiples"],
         "text": rf"Geben Sie alle Elemente der Menge $U := \{{t \cdot \vec u \mid t \in {Kp}\}}$ an.",
         "answer": (r"$U = \left\{" + ", ".join(fmt3.vec(x) for x in U) + r"\right\}$" + rf" ({p} Elemente, da "
                    r"$\vec u \neq \vec 0$)."),
         "marking": [("alle Vielfachen korrekt", 0.8), ("Vollständigkeit", 0.2)]},
        {"id": "subset", "topic": "LA", "methods": [sub_method],
         "text": rf"Ist $W := \{{\vec x \in {V} \mid {cond}\}}$ ein Unterraum von $V$? Begründen Sie Ihre Antwort.",
         "answer": sub_ans, "marking": [("Entscheidung", 0.3), ("Begründung bzw. Gegenbeispiel", 0.7)]},
        {"id": "subspace", "topic": "LA", "methods": ["la.subspace_proof"],
         "text": r"Zeigen Sie, dass $U$ ein Unterraum von $V$ ist.",
         "answer": (r"$U \neq \emptyset$, da $\vec 0 = 0 \cdot \vec u \in U$. Für $s \cdot \vec u, t \cdot \vec u \in U$ ist "
                    r"$s \cdot \vec u + t \cdot \vec u = (s + t) \cdot \vec u \in U$, und für $\lambda \in " + Kp
                    + r"$ ist $\lambda \cdot (t \cdot \vec u) = (\lambda t) \cdot \vec u \in U$ (Vektorraumaxiome)."),
         "marking": [("U nicht leer", 0.2), ("abgeschlossen bzgl. +", 0.4), ("abgeschlossen bzgl. Skalarmult.", 0.4)],
         "depends_on": ["multiples"], "verification": "template"},
    ]
    intro = (rf"Wir betrachten den Vektorraum $V := {V}$ über dem Körper ${Kp}$ (komponentenweise Addition und "
             rf"Skalarmultiplikation) sowie \[ \vec u := {fmt3.vec(u)} \qquad\text{{und}}\qquad \vec v := {fmt3.vec(v)}. \]")
    data = {"p": p, "dim": dim, "u": u, "v": v, "lam": lam, "mu": mu, "w": w, "neg": neg, "U": U, "form": form,
            "cst": cst, "W_is_subspace": is_sub, "subset_method": sub_method}
    del member
    return _assemble("vector_space_intro", "Lineare Algebra", intro, specs, plan, data)


def _all_vectors(p: int, dim: int) -> list[tuple[int, ...]]:
    import itertools

    return list(itertools.product(range(p), repeat=dim))


BUILDERS: dict[str, Callable[[Any, dict[str, int], Any], MainTask]] = {
    "poly_division_zp": poly_division_zp, "function_finite_map": function_finite_map,
    "function_mod_formula": function_mod_formula, "structure_operation": structure_operation,
    "euclid_congruence": euclid_congruence, "vector_space_intro": vector_space_intro,
}
