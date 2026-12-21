"""Family D (ALG): finite structure -> hierarchy -> identity/inverses -> commutativity -> equations (P6) and
statement lists (P11). Universal properties are only claimed for the given FINITE structures, where they are
checked exhaustively, or by a symbolic argument (two statements about N_0 / Z). Checkers enumerate."""
from __future__ import annotations

import math
import random
from itertools import product

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim

KINDS = ("group_shift", "monoid_affine", "semigroup_k", "magma_k", "max", "table_group", "table_monoid")


def _op(kind: str, n: int, g: int, k: int, table: dict | None):
    if kind == "group_shift":
        return lambda a, b: (a + b + g) % n
    if kind == "monoid_affine":
        return lambda a, b: (a * b + a + b) % n
    if kind in ("semigroup_k", "magma_k"):
        return lambda a, b: (a + k * b) % n
    if kind == "max":
        return max
    return lambda a, b: table[(a, b)]


def _fdef(kind: str, n: int, g: int, k: int) -> str:
    return {"group_shift": rf"a \ast b := (a + b + {g}) \bmod {n}",
            "monoid_affine": rf"a \ast b := (a \cdot b + a + b) \bmod {n}",
            "semigroup_k": rf"a \ast b := (a + {k} \cdot b) \bmod {n}",
            "magma_k": rf"a \ast b := (a + {k} \cdot b) \bmod {n}",
            "max": r"a \ast b := \max(a, b)"}.get(kind, "")


def _assoc_text(kind: str, n: int, g: int, k: int, cx: tuple | None, op) -> tuple[str, list[str]]:
    if kind == "group_shift":
        return "assoziativ", [tx(r"$(a \ast b) \ast c = (a + b + c + «g2») \bmod «n» = a \ast (b \ast c)$, da das Rechnen "
                                 r"modulo $«n»$ mit $+$ verträglich ist. Also ist $\ast$ assoziativ.", g2=2 * g, n=n)]
    if kind == "monoid_affine":
        return "assoziativ", [tx(r"Es gilt $a \ast b = ((a + 1)(b + 1) - 1) \bmod «n»$, also $(a \ast b) \ast c = "
                                 r"((a + 1)(b + 1)(c + 1) - 1) \bmod «n» = a \ast (b \ast c)$ (Assoziativität und "
                                 r"Kommutativität der Multiplikation in $\mathbb{Z}$, verträglich mit $\bmod$).", n=n)]
    if kind == "semigroup_k":
        return "assoziativ", [tx(r"$(a \ast b) \ast c = (a + «k» b + «k» c) \bmod «n»$ und $a \ast (b \ast c) = (a + «k» b + "
                                 r"«k2» c) \bmod «n»$. Wegen $«k2» = «q» \cdot «n» + «k»$ ist $«k2» c \equiv «k» c \pmod{«n»}$, "
                                 r"also ist $\ast$ assoziativ.", k=k, k2=k * k, n=n, q=(k * k - k) // n)]
    if kind == "max":
        return "assoziativ", [r"$(a \ast b) \ast c = \max(a, b, c) = a \ast (b \ast c)$: assoziativ."]
    if kind.startswith("table"):
        return "assoziativ", [r"Die Assoziativität darf laut Aufgabenstellung verwendet werden."]
    a, b, c = cx
    return "nicht assoziativ", [tx(r"Gegenbeispiel: $(«a» \ast «b») \ast «c» = «ab» \ast «c» = «l»$, aber $«a» \ast («b» "
                                   r"\ast «c») = «a» \ast «bc» = «r»$. Also ist $\ast$ nicht assoziativ.", a=a, b=b, c=c,
                                   ab=op(a, b), bc=op(b, c), l=op(op(a, b), c), r=op(a, op(b, c)))]


def g_structure_classification(rng: random.Random, budget: int) -> Compound:
    kind = rng.choice(KINDS)
    g = k = 0
    table = None
    if kind == "group_shift":
        n, g = rng.choice([4, 5, 6]), rng.randint(1, 3)
    elif kind == "monoid_affine":
        n = rng.choice([4, 5, 6])
    elif kind == "semigroup_k":
        n, k = 6, rng.choice([3, 4])
    elif kind == "magma_k":
        n = rng.choice([4, 5])
        k = rng.choice([x for x in range(2, n) if (x * x - x) % n])
    elif kind == "max":
        n = rng.choice([4, 5])
    else:
        n = 4
        if kind == "table_group":
            base = rng.choice(["z4", "v4"])
            f0 = (lambda a, b: (a + b) % 4) if base == "z4" else (lambda a, b: a ^ b)
        else:
            f0 = lambda a, b: (a * b) % 4   # noqa: E731  (Z_4 with multiplication: commutative monoid)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        table = {(perm[a], perm[b]): perm[f0(a, b)] for a in range(4) for b in range(4)}
    M = list(range(n))
    op = _op(kind, n, g, k, table)
    names = ["a", "b", "c", "d"] if table else [str(x) for x in M]
    nm = (lambda x: names[x]) if table else str
    T = {(x, y): op(x, y) for x in M for y in M}
    assoc = all(op(op(x, y), z) == op(x, op(y, z)) for x, y, z in product(M, repeat=3))
    comm = all(T[(x, y)] == T[(y, x)] for x in M for y in M)
    neutral = [e for e in M if all(T[(e, x)] == x and T[(x, e)] == x for x in M)]
    right = [e for e in M if all(T[(x, e)] == x for x in M)]
    left = [e for e in M if all(T[(e, x)] == x for x in M)]
    e = neutral[0] if neutral else None
    inv = {x: next((y for y in M if T[(x, y)] == e and T[(y, x)] == e), None) for x in M} if e is not None else {}
    units = [x for x in M if inv.get(x) is not None]
    cx = next(((x, y, z) for x, y, z in product(M, repeat=3) if op(op(x, y), z) != op(x, op(y, z))), None)
    ncx = next(((x, y) for x in M for y in M if T[(x, y)] != T[(y, x)]), None)
    level = ("abelsche Gruppe" if comm else "Gruppe") if (assoc and e is not None and len(units) == n) else \
        "Monoid, aber keine Gruppe" if (assoc and e is not None) else "Halbgruppe, aber kein Monoid" if assoc \
        else "keine Halbgruppe (also weder Monoid noch Gruppe)"
    a0, b0 = rng.choice(M), rng.choice(M)
    a1, b1 = rng.choice(M), rng.choice(M)
    xs = [x for x in M if T[(a0, x)] == b0]
    ys = [y for y in M if T[(y, a1)] == b1]
    tab = F.op_table([nm(x) for x in M], {(nm(x), nm(y)): nm(T[(x, y)]) for x in M for y in M}, r"\ast")
    if table:
        intro = (r"Auf $M := \{a, b, c, d\}$ ist die Verknüpfung $\ast$ durch die folgende Tafel gegeben:\[" + tab
                 + r"\] Sie dürfen ohne Nachweis verwenden, dass $\ast$ assoziativ ist.")
    else:
        intro = tx(r"Auf $M := \{0, 1, \dots, «n1»\}$ ist die Verknüpfung $\ast$ definiert durch \[ «d», \qquad a, b \in M. "
                   r"\]", n1=n - 1, d=_fdef(kind, n, g, k))
    word, a_steps = _assoc_text(kind, n, g, k, cx, op)
    parts = []
    if not table:
        parts.append(mk(r"Stellen Sie die Verknüpfungstafel von $(M, \ast)$ auf.", r"\[" + tab + r"\]",
                        [tx(r"Z.\,B. $«x» \ast «y» = «v»$.", x=M[-1], y=M[-2], v=T[(M[-1], M[-2])]), r"\[" + tab + r"\]"],
                        key="table", weight=3, ttype="TABLE", fine="ALG.HIER", concepts=["operation_table"],
                        ver="exhaustive", marking=[["Tafel vollständig korrekt", 1.0]]))
        parts.append(mk(r"Ist $\ast$ assoziativ? Beweisen Sie Ihre Antwort oder widerlegen Sie sie durch ein "
                        r"Gegenbeispiel.", word, a_steps, key="assoc", weight=4,
                        ttype="PROOF" if assoc else "COUNTEREXAMPLE", fine="ALG.HIER", concepts=["associativity"],
                        ver="exhaustive", marking=[["korrekte Entscheidung", 0.3], ["Beweis bzw. Gegenbeispiel", 0.7]]))
    if e is not None:
        inv_txt = r",\ ".join(tx(r"«x»' = «y»", x=nm(x), y=nm(inv[x])) for x in units) or "keine"
        n_ans = tx(r"neutrales Element $«e»$; invertierbar: $«U»$", e=nm(e), U=", ".join(nm(x) for x in units))
        n_steps = [tx(r"$«e» \ast x = x \ast «e» = x$ für alle $x \in M$ (Zeile und Spalte von $«e»$ in der Tafel "
                      r"wiederholen den Kopf), also ist $«e»$ neutral.", e=nm(e)),
                   r"Inverse (Eintrag $" + nm(e) + r"$ in Zeile und Spalte): $" + inv_txt + "$."]
        if len(units) < n:
            bad = next(x for x in M if x not in units)
            n_steps.append(tx(r"$«x»$ ist nicht invertierbar: Die Zeile von $«x»$ enthält $«e»$ nicht.", x=nm(bad),
                              e=nm(e)))
    else:
        n_ans = tx(r"kein neutrales Element (rechtsneutral: $«R»$)", R=", ".join(nm(x) for x in right) or r"\text{keins}")
        n_steps = [tx(r"Rechtsneutral ($a \ast e = a$ für alle $a$): $«R»$.", R=", ".join(nm(x) for x in right) or "keins"),
                   r"Ein linksneutrales Element gibt es nicht: " + ", ".join(
                       tx(r"$«x» \ast «y» = «v» \neq «y»$", x=nm(x), y=nm(y), v=nm(T[(x, y)]))
                       for x in M for y in [next(y for y in M if T[(x, y)] != y)]) + r"; also kein neutrales "
                   r"Element (und damit auch keine Inversen)."]
    parts.append(mk(r"Besitzt $(M, \ast)$ ein neutrales Element? Bestimmen Sie gegebenenfalls alle invertierbaren "
                    r"Elemente und ihre Inversen.", n_ans, n_steps, key="neutral", weight=3, ttype="COMPUTE",
                    fine="ALG.HIER", concepts=["neutral_element", "inverse_element"], ver="exhaustive",
                    marking=[["neutrales Element (bzw. Nachweis der Nichtexistenz)", 0.5], ["Inverse", 0.5]]))
    deps = ["assoc", "neutral"] if not table else ["neutral"]
    parts.append(mk(tx(r"Ist $(M, \ast)$ eine Halbgruppe, ein Monoid oder eine Gruppe? Begründen Sie mit «r».",
                       r=r"@@ref:assoc@@ und @@ref:neutral@@" if not table else r"@@ref:neutral@@"),
                    level,
                    [tx(r"Abgeschlossen ist $\ast$ nach Definition (alle Werte liegen in $M$). Mit «a»: "
                        r"$(M, \ast)$ ist «lv».", lv=level,
                        a=r"@@ref:assoc@@ und @@ref:neutral@@" if not table else
                        r"der Assoziativität (laut Aufgabenstellung) und @@ref:neutral@@")],
                    key="hierarchy", weight=2, ttype="CLASSIFY", fine="ALG.HIER", concepts=["algebraic_hierarchy"],
                    ver="exhaustive", deps=deps, marking=[["korrekte Einordnung mit Begründung", 1.0]]))
    parts.append(mk(r"Ist $\ast$ kommutativ? (mit Begründung)", "kommutativ" if comm else "nicht kommutativ",
                    [r"Die Tafel ist symmetrisch zur Hauptdiagonalen: $a \ast b = b \ast a$ für alle $a, b$." if comm else
                     tx(r"$«x» \ast «y» = «v»$, aber $«y» \ast «x» = «w»$.", x=nm(ncx[0]), y=nm(ncx[1]),
                        v=nm(T[ncx]), w=nm(T[(ncx[1], ncx[0])]))],
                    key="comm", weight=2, ttype="CLASSIFY", fine="ALG.HIER", concepts=["commutativity"],
                    ver="exhaustive", marking=[["Entscheidung mit Begründung/Gegenbeispiel", 1.0]]))
    sols = (lambda L, v: ("$" + v + r" \in \{" + ", ".join(nm(x) for x in L) + r"\}$") if L else "keine Lösung")
    parts.append(mk(tx(r"Bestimmen Sie alle $x \in M$ mit $«a» \ast x = «b»$ und alle $y \in M$ mit $y \ast «c» = «d»$.",
                       a=nm(a0), b=nm(b0), c=nm(a1), d=nm(b1)),
                    sols(xs, "x") + "; " + sols(ys, "y"),
                    [tx(r"Zeile von $«a»$ in der Tafel: Eintrag $«b»$ in den Spalten $«X»$.", a=nm(a0), b=nm(b0),
                        X=", ".join(nm(x) for x in xs) or "(keine)"),
                     tx(r"Spalte von $«c»$: Eintrag $«d»$ in den Zeilen $«Y»$.", c=nm(a1), d=nm(b1),
                        Y=", ".join(nm(y) for y in ys) or "(keine)")],
                    key="equations", weight=3, ttype="SOLVE_EQUATION", fine="ALG.HIER", concepts=["equations"],
                    ver="exhaustive", opt=1, marking=[["erste Gleichung", 0.5], ["zweite Gleichung", 0.5]]))
    parts = trim(parts, budget)
    sol = {"table": [[x, y, T[(x, y)]] for x in M for y in M], "assoc": assoc, "comm": comm, "neutral": e,
           "right_neutral": right, "left_neutral": left, "inverses": {str(x): inv[x] for x in units},
           "units": units, "level": level, "cx": cx, "ncx": ncx, "x": xs, "y": ys}
    prm = {"kind": kind, "n": n, "g": g, "k": k, "eq": [a0, b0, a1, b1],
           "table": [[x, y, v] for (x, y), v in table.items()] if table else None}
    diff = "advanced" if kind in ("semigroup_k", "magma_k") else "medium"
    return Compound("structure_classification", "D", intro, prm, sol, parts, "P6",
                    ["structure_axiom_table", "group_table"], ["ALG"], {"set_size": n, "kind": kind}, diff)


def c_structure_classification(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    kind, n, g, k = p["kind"], p["n"], p["g"], p["k"]
    M = range(n)
    if p["table"]:
        tab = {(x, y): v for x, y, v in p["table"]}
        op = lambda a, b: tab[(a, b)]  # noqa: E731
    elif kind == "group_shift":
        op = lambda a, b: (a + b + g) % n  # noqa: E731
    elif kind == "monoid_affine":
        op = lambda a, b: (a * b + a + b) % n  # noqa: E731
    elif kind in ("semigroup_k", "magma_k"):
        op = lambda a, b: (a + k * b) % n  # noqa: E731
    else:
        op = lambda a, b: a if a >= b else b  # noqa: E731
    probs = []
    if sorted(s["table"]) != sorted([x, y, op(x, y)] for x in M for y in M):
        probs.append("table wrong")
    assoc = all(op(op(x, y), z) == op(x, op(y, z)) for x in M for y in M for z in M)
    comm = all(op(x, y) == op(y, x) for x in M for y in M)
    ids = [e for e in M if all(op(e, x) == x == op(x, e) for x in M)]
    if assoc != s["assoc"] or comm != s["comm"] or (ids[0] if ids else None) != s["neutral"]:
        probs.append("properties wrong")
    if p["table"] and not assoc:
        probs.append("table structure must be associative (hint in the text)")
    if s["right_neutral"] != [e for e in M if all(op(x, e) == x for x in M)] or \
            s["left_neutral"] != [e for e in M if all(op(e, x) == x for x in M)]:
        probs.append("one-sided neutral elements wrong")
    e = s["neutral"]
    for x in M:
        has = e is not None and any(op(x, y) == e == op(y, x) for y in M)
        if has != (str(x) in s["inverses"]) or (has and not op(x, s["inverses"][str(x)]) == e):
            probs.append(f"inverse of {x} wrong")
    lv = ("abelsche Gruppe" if comm else "Gruppe") if (assoc and e is not None and len(s["inverses"]) == n) else \
        "Monoid, aber keine Gruppe" if (assoc and e is not None) else "Halbgruppe, aber kein Monoid" if assoc \
        else "keine Halbgruppe (also weder Monoid noch Gruppe)"
    if lv != s["level"]:
        probs.append("hierarchy wrong")
    if not assoc and (s["cx"] is None or op(op(s["cx"][0], s["cx"][1]), s["cx"][2]) == op(s["cx"][0],
                                                                                          op(s["cx"][1], s["cx"][2]))):
        probs.append("associativity counterexample invalid")
    if assoc and s["cx"] is not None or s["cx"] is not None and not set(s["cx"]) <= set(M):
        probs.append("associativity counterexample outside M or for an associative operation")
    ncx = s["ncx"]
    if (ncx is None) != comm or (ncx is not None and (not set(ncx) <= set(M) or op(ncx[0], ncx[1]) == op(ncx[1], ncx[0]))):
        probs.append("commutativity counterexample invalid")
    if s["units"] != sorted(int(x) for x in s["inverses"]):
        probs.append("list of invertible elements wrong")
    if kind == "semigroup_k" and (k * k - k) % n:
        probs.append("semigroup parameter does not satisfy k^2 = k mod n")
    a0, b0, a1, b1 = p["eq"]
    if s["x"] != [x for x in M if op(a0, x) == b0] or s["y"] != [y for y in M if op(y, a1) == b1]:
        probs.append("equation solutions wrong")
    return "exhaustive", [f"all {n ** 3} triples (associativity)", "all pairs (commutativity, neutral, inverses)",
                          "equations by enumeration"], probs


# --------------------------------------------------------------------------- P11 statement list
def _statements(rng: random.Random, n: int, p: int) -> tuple[list[dict], dict]:
    a = rng.choice([x for x in range(2, n) if math.gcd(x, n) > 1])
    u = rng.choice([x for x in range(2, n) if math.gcd(x, n) == 1])
    zx, zy = next((x, y) for x in range(2, n) for y in range(2, n) if x * y % n == 0)
    b = rng.choice([x for x in range(1, n) if x % math.gcd(a, n) == 0])
    sols = [x for x in range(n) if (a * x - b) % n == 0]
    c1, c2 = next((x, y) for x in range(n) for y in range(x + 1, n) if (a * x - a * y) % n == 0)
    Zn, Zp = F.Z(n), F.Z(p)
    return [
        {"id": "field_p", "text": rf"$({Zp}, \oplus, \odot)$ ist ein Körper.", "truth": True,
         "why": tx(r"$«p»$ ist eine Primzahl; jedes $[x] \neq [0]$ ist invertierbar, z.\,B. $[2]^{-1} = [«i»]$.", p=p,
                   i=pow(2, -1, p))},
        {"id": "field_n", "text": rf"$({Zn}, \oplus, \odot)$ ist ein Körper.", "truth": False,
         "why": tx(r"$[«x»] \odot [«y»] = [0]$ mit $[«x»], [«y»] \neq [0]$ (Nullteiler); in einem Körper unmöglich.",
                   x=zx, y=zy)},
        {"id": "mult_group_n", "text": rf"$({Zn}, \odot)$ ist eine Gruppe.", "truth": False,
         "why": r"$[0] \odot x = [0] \neq [1]$ für alle $x$: $[0]$ hat kein Inverses."},
        {"id": "star_n", "text": rf"$({Zn} \setminus \{{[0]\}}, \odot)$ ist eine Gruppe.", "truth": False,
         "why": tx(r"Nicht abgeschlossen: $[«x»] \odot [«y»] = [0] \notin «Z» \setminus \{[0]\}$.", x=zx, y=zy, Z=Zn)},
        {"id": "star_p", "text": rf"$({Zp} \setminus \{{[0]\}}, \odot)$ ist eine Gruppe.", "truth": True,
         "why": tx(r"$«p»$ prim: abgeschlossen (keine Nullteiler), assoziativ, neutral $[1]$, alle Elemente "
                   r"invertierbar.", p=p)},
        {"id": "add_group", "text": rf"$({Zn}, \oplus)$ ist eine abelsche Gruppe.", "truth": True,
         "why": tx(r"Assoziativ und kommutativ (von $\mathbb{Z}$ geerbt), neutral $[0]$, Inverses von $[x]$ ist "
                   r"$[«n» - x]$.", n=n)},
        {"id": "unit_u", "text": rf"$[{u}]$ ist in ${Zn}$ invertierbar.", "truth": True,
         "why": tx(r"$\operatorname{ggT}(«u», «n») = 1$; $[«u»] \odot [«v»] = [«w»] = [1]$.", u=u, n=n,
                   v=pow(u, -1, n), w=u * pow(u, -1, n))},
        {"id": "unit_a", "text": rf"$[{a}]$ ist in ${Zn}$ invertierbar.", "truth": False,
         "why": tx(r"$\operatorname{ggT}(«a», «n») = «g» > 1$, also ist $[«a»]$ nicht invertierbar.", a=a, n=n,
                   g=math.gcd(a, n))},
        {"id": "eq_unique", "text": rf"Die Gleichung $[{a}] \odot x = [{b}]$ hat in ${Zn}$ genau eine Lösung.",
         "truth": len(sols) == 1,
         "why": tx(r"Lösungen: $x \in «S»$ ($\operatorname{ggT}(«n», «a») = «g»$ Lösungen).", S=F.rc_set(sols), n=n, a=a,
                   g=math.gcd(n, a))},
        {"id": "cancel_n", "text": rf"In ${Zn}$ folgt aus $[{a}] \odot x = [{a}] \odot y$ stets $x = y$.", "truth": False,
         "why": tx(r"Gegenbeispiel: $[«a»] \odot [«x»] = [«a»] \odot [«y»] = [«v»]$, aber $[«x»] \neq [«y»]$.", a=a,
                   x=c1, y=c2, v=a * c1 % n)},
        {"id": "monoid_group", "text": r"Jedes Monoid ist eine Gruppe.", "truth": False,
         "why": tx(r"Gegenbeispiel: $(«Z», \odot)$ ist ein Monoid (neutral $[1]$), aber $[0]$ ist nicht invertierbar.",
                   Z=Zn)},
        {"id": "n0_group", "text": r"$(\mathbb{N}_0, +)$ ist eine Gruppe.", "truth": False,
         "why": r"$1 + x = 0$ hat in $\mathbb{N}_0$ keine Lösung (einzige Lösung in $\mathbb{Z}$ ist $-1$): $1$ hat kein "
                r"Inverses."},
        {"id": "z_monoid", "text": r"$(\mathbb{Z}, \cdot)$ ist ein Monoid, aber keine Gruppe.", "truth": True,
         "why": r"Assoziativ mit neutralem Element $1$; aber $2 \cdot x = 1$ hat in $\mathbb{Z}$ keine Lösung "
                r"($x = \tfrac{1}{2} \notin \mathbb{Z}$)."},
    ], {"a": a, "u": u, "zd": [zx, zy], "b": b, "sols": sols, "cancel": [c1, c2]}


def g_true_false_algebra(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([6, 8, 9, 10, 12])
    p = rng.choice([5, 7, 11])
    bank, extra = _statements(rng, n, p)
    while True:
        pick = rng.sample(bank, 7)
        t = sum(1 for s in pick if s["truth"])
        if 2 <= t <= 5:
            break
    intro = (r"Entscheiden Sie, ob die folgenden Aussagen wahr oder falsch sind, und begründen Sie Ihre Antwort kurz "
             r"(Definition, Rechnung oder Gegenbeispiel).")
    parts = []
    for i, s in enumerate(pick):
        sym = s["id"] in ("n0_group", "z_monoid")
        parts.append(mk(s["text"], "wahr" if s["truth"] else "falsch", [s["why"]], key=f"s_{s['id']}", weight=2,
                        ttype="TRUE_FALSE", fine="ALG.RING" if "field" in s["id"] or "star" in s["id"] else "ALG.HIER",
                        concepts=["true_false"], ver="symbolic" if sym else "exhaustive", opt=0 if i < 4 else 7 - i,
                        marking=[["richtige Entscheidung", 0.5], ["Begründung", 0.5]]))
    parts = trim(parts, budget)
    used = [pt.key[2:] for pt in parts]
    sol = {"statements": {s["id"]: s["truth"] for s in pick if s["id"] in used}, **extra}
    return Compound("true_false_algebra", "D", intro, {"n": n, "p": p}, sol, parts, "P11",
                    ["ring_field_check", "zero_product", "group_table"], ["ALG", "MOD"], {"statements": len(parts)},
                    "medium")


def c_true_false_algebra(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    n, q = p["n"], p["p"]
    a, u, b = s["a"], s["u"], s["b"]
    units = lambda m: [x for x in range(1, m) if any(x * y % m == 1 for y in range(m))]  # noqa: E731
    zd = lambda m: any(x * y % m == 0 for x in range(1, m) for y in range(1, m))  # noqa: E731
    x = sp.symbols("x")
    truth = {
        "field_p": len(units(q)) == q - 1, "field_n": len(units(n)) == n - 1,
        "mult_group_n": any(y == 1 for y in [0 * z % n for z in range(n)]),
        "star_n": not zd(n) and len(units(n)) == n - 1, "star_p": not zd(q) and len(units(q)) == q - 1,
        "add_group": all(any((y + z) % n == 0 for z in range(n)) for y in range(n)),
        "unit_u": u in units(n), "unit_a": a in units(n),
        "eq_unique": len([y for y in range(n) if (a * y - b) % n == 0]) == 1,
        "cancel_n": all(y == z for y in range(n) for z in range(n) if (a * y - a * z) % n == 0),
        "monoid_group": len(units(n)) == n,          # the witness monoid (Z_n, odot) would have to be a group
        "n0_group": any(r >= 0 for r in sp.solve(sp.Eq(1 + x, 0), x)),
        "z_monoid": not any(r.is_integer for r in sp.solve(sp.Eq(2 * x, 1), x)),
    }
    probs = [f"statement {k} has the wrong truth value" for k, v in s["statements"].items() if truth[k] != v]
    zx, zy = s["zd"]
    if zx * zy % n or not (0 < zx < n and 0 < zy < n) or s["sols"] != [y for y in range(n) if (a * y - b) % n == 0]:
        probs.append("witness wrong")
    c1, c2 = s["cancel"]
    if (a * c1 - a * c2) % n or c1 == c2:
        probs.append("cancellation counterexample wrong")
    return "exhaustive", ["finite rings Z_n / Z_p enumerated", "SymPy for the N_0 / Z statements"], probs


register(TemplateSpec("structure_classification", "D", ["ALG"], ["ALG.HIER"], "P6",
                      ["structure_axiom_table", "group_table"], g_structure_classification,
                      c_structure_classification, (9, 22), "Algebraische Strukturen"))
register(TemplateSpec("true_false_algebra", "D", ["ALG", "MOD"], ["ALG.HIER", "ALG.RING"], "P11",
                      ["ring_field_check", "zero_product", "group_table"], g_true_false_algebra,
                      c_true_false_algebra, (8, 14), "Aussagen über algebraische Strukturen"))
