"""Independent checks of number tasks: Python's own integer and IEEE conversions and exact fractions."""
from __future__ import annotations

import re
import struct
from fractions import Fraction

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.digital.verify import Checks, bits, checker, find, number

BASES = {"Dezimal": 10, "Binär": 2, "Oktal": 8, "Hexadezimal": 16}


def _table(tex: str, head0: str) -> list[list[str]]:
    ts = [t for t in R.tables(tex) if t[0][0] == head0]
    if len(ts) != 1:
        raise R.ReadError(f"{len(ts)} tables with the heading {head0}")
    return ts[0]


def number_table(c: Checks) -> None:
    p = c.part("number_table")
    q, s = _table(p.prompt, "Dezimal"), _table(p.solution, "Dezimal")
    c.eq("heading", (q[0], s[0]), (list(BASES),) * 2)
    c.eq("rows", len(q), len(s))
    for given, full in zip(q[1:], s[1:]):
        vals = [int(bits(x), b) for x, b in zip(full, BASES.values())]
        c.ok("row is one number", len(set(vals)) == 1)
        shown = [(i, x) for i, x in enumerate(given) if not x.startswith(r"\hspace")]
        c.ok("one given entry", len(shown) == 1 and shown[0][1] == full[shown[0][0]])


def _expand(whole: str, pre: str, per: str, b: int) -> Fraction:
    """Value of w,pre(per) in base b by the geometric series."""
    def i(s: str) -> int:
        return int(s, b) if s else 0
    v = Fraction(i(whole)) + Fraction(i(pre), b ** len(pre))
    return v + (Fraction(i(per), (b ** len(per) - 1) * b ** len(pre)) if per else 0)


def number_base(c: Checks) -> None:
    p, q = c.part("number_base"), c.part("number_grouping")
    m = find(r"Dezimalzahl \$([0-9{},]+)\$ in das Zahlensystem zur Basis (\d+)", p.prompt)
    x, b = number(m[1]), int(m[2])
    r = find(r"Ergebnis: \$[0-9{},]+ = \(([0-9A-Z]+)\{,\}([0-9A-Z]*)(?:\\overline\{([0-9A-Z]+)\})?\)_\{(\d+)\}\$", p.solution)
    c.eq("base", int(r[4]), b)
    c.ok("number repeated", f"Ergebnis: ${find(r'Dezimalzahl [$]([0-9{},]+)[$]', p.prompt)[1]} =" in p.solution)
    c.eq("value", _expand(r[1], r[2], r[3] or "", b), x)
    for u, v, w, z in re.findall(r"\$(\d+) : (\d+) = (\d+)\$ & Rest \$(\d+)\$", p.solution):
        c.ok("division step", int(v) == b and int(w) * b + int(z) == int(u) and int(z) < b)
    for u, v, w, d in re.findall(r"\$([0-9{},]+) \\cdot (\d+) = ([0-9{},]+)\$ & Ziffer \$(\w)\$", p.solution):
        c.ok("multiplication step", number(u) * int(v) == number(w) and int(number(w)) == int(d, 36) and int(v) == b)
    m = find(r"Binärzahl \$\(([01\\,]+)\)_2\$", q.prompt)
    k = int(find(r"Zahlensystem zur Basis \$(\d+)\$", q.prompt)[1])
    r = find(r"= \(([0-9A-V]+)\)_\{(\d+)\}\$", q.solution)
    c.ok("grouping", int(r[2]) == k and int(r[1], k) == int(bits(m[1]), 2))
    c.ok("group size", 2 ** int(find(r"Gruppe von (\d) Bits", q.solution)[1]) == k)


def _read(pattern: str) -> tuple[int, int, int]:
    """Values of a bit pattern in the three formats."""
    n, u = len(pattern), int(pattern, 2)
    neg = pattern[0] == "1"
    return (-(u - 2 ** (n - 1)) if neg else u, u - (2 ** n - 1) if neg else u, u - 2 ** n if neg else u)


def signed_table(c: Checks) -> None:
    p, q = c.part("value_range"), c.part("signed_table")
    m = find(r"von \$(-?\d+)\$ bis \$(-?\d+)\$ darzustellen", p.prompt)
    lo, hi = int(m[1]), int(m[2])
    got = [int(x) for x in _table(p.solution, "Vorzeichenbit")[1]]
    want = []
    for f in range(3):
        n = 1
        while True:                                                # every pattern of n bits is decoded
            vals = {_read(format(u, f"0{n}b"))[f] for u in range(2 ** n)}
            if set(range(lo, hi + 1)) <= vals:
                break
            n += 1
        want.append(n)
    c.eq("smallest widths", got, want)
    n = int(find(r"mit (\d+) Bits dar", q.prompt)[1])
    s = _table(q.solution, "Dezimal")
    c.eq("numbers", [r[0] for r in s[1:]], [r[0] for r in _table(q.prompt, "Dezimal")[1:]])
    for r in s[1:]:
        for f, cell in enumerate(r[1:]):
            ok = [w for w in (format(u, f"0{n}b") for u in range(2 ** n)) if _read(w)[f] == int(r[0])]
            c.ok(f"pattern of {r[0]}", cell in ok if ok else cell == "--")


def complement_addition(c: Checks) -> None:
    p = c.part("complement_addition")
    n = int(find(r"mit (\d+) Bits durch", p.prompt)[1])
    head = find(r"die Rechnungen (.*?) im Zweierkomplement", p.prompt)[1]
    calc = [(int(a), int(s + b)) for a, s, b in re.findall(r"\$(-?\d+) ([+-]) (\d+)\$", head)]
    rows = _table(p.solution, "Rechnung")[1:]
    c.eq("calculations", [re.fullmatch(r"(-?\d+) ([+-]) (\d+)", r[0]).groups() for r in rows], re.findall(r"\$(-?\d+) ([+-]) (\d+)\$", head))   # type: ignore[union-attr]
    kinds = set()
    for (x, y), r in zip(calc, rows):
        c.ok("summands", len(r[1]) == len(r[2]) == len(r[3]) == n and _read(r[1])[2] == x and _read(r[2])[2] == y)
        carry, out = 0, ""
        for a, b in zip(reversed(r[1]), reversed(r[2])):          # digit by digit, as on paper
            t = int(a) + int(b) + carry
            out, carry = str(t % 2) + out, t // 2
        c.eq("sum pattern", r[3], out)
        c.eq("value", int(r[5]), _read(out)[2])
        c.eq("overflow", r[4], "ja" if _read(out)[2] != x + y else "nein")
        kinds.add(r[4])
    c.eq("both cases occur", kinds, {"ja", "nein"})
    m = find(r"Zahlen von \$(-\d+)\$ bis \$(\d+)\$", p.solution)
    vals = {_read(format(u, f"0{n}b"))[2] for u in range(2 ** n)}
    c.eq("range", (int(m[1]), int(m[2])), (min(vals), max(vals)))


def ieee_decode(c: Checks) -> None:
    p = c.part("ieee_decode")
    w = find(r"\\texttt\{([0-9A-F ]+)\}", p.prompt)[1].replace(" ", "")
    v = Fraction(struct.unpack(">f", bytes.fromhex(w))[0])
    m = find(r"Wert: \$\(-1\)\^\{([01])\} \\cdot 1\{,\}([01]*)_2 \\cdot 2\^\{(-?\d+)\} = ([-0-9{},]+)\$", p.solution)
    c.eq("value", number(m[4]), v)
    c.eq("steps", (-1) ** int(m[1]) * _expand("1", m[2], "", 2) * Fraction(2) ** int(m[3]), v)
    c.eq("bits", bits(find(r"Binär: \$([01\\,;]+)\$", p.solution)[1]), format(int(w, 16), "032b"))
    row = _table(p.solution, "Vorzeichen")[1]
    c.eq("fraction column", _expand("1", find(r"1\{,\}([01]+)_2", row[3])[1], "", 2) * Fraction(2) ** int(row[2]), abs(v))
    c.eq("fields", (int(row[0]), int(row[1]), int(row[2])), (int(w, 16) >> 31, int(w, 16) >> 23 & 255, (int(w, 16) >> 23 & 255) - 127))


def ieee_encode(c: Checks) -> None:
    p, q = c.part("ieee_encode"), c.part("number_grouping")
    v = number(find(r"Dezimalzahl \$([-0-9{},]+)\$", p.prompt)[1])
    word = struct.pack(">f", float(v))
    c.ok("exact", Fraction(struct.unpack(">f", word)[0]) == v)
    c.eq("pattern", "".join(_table(p.solution, "Vorzeichen")[1]), format(int.from_bytes(word, "big"), "032b"))
    m = find(r"Charakteristik: \$(-?\d+) \+ 127 = (\d+) = ([01]+)_2\$, Vorzeichenbit \$([01])\$", p.solution)
    c.eq("characteristic", (int(m[1]) + 127, int(m[3], 2), int(m[4])), (int(m[2]), int(m[2]), int(v < 0)))
    c.eq("hexadecimal", find(r"\\texttt\{([0-9A-F]+)\}", q.solution)[1], word.hex().upper())
    m = find(r"\$([-0-9{},]+) = ([01]+)(?:\{,\}([01]+))?_2 = 1\{,\}([01]*)_2 \\cdot 2\^\{(-?\d+)\}\$", p.solution)
    c.ok("binary steps", number(m[1]) == _expand(m[2], m[3] or "", "", 2) == _expand("1", m[4], "", 2) * Fraction(2) ** int(m[5]) == abs(v))


def float_format(c: Checks) -> None:
    ce, cm = (int(x) for x in find(r"(\d) Bits Charakteristik \$C\$ und (\d) Bits Mantisse", c.text).groups())
    bias = int(find(r"2\^\{C - (\d+)\}", c.text)[1])
    val = {}
    for u in range(2 ** (1 + ce + cm)):                             # all numbers of the format
        w = format(u, f"0{1 + ce + cm}b")
        e = int(w[1:1 + ce], 2)
        val[w] = (-1) ** int(w[0]) * _expand("1", w[1 + ce:], "", 2) * Fraction(2) ** (e - bias) if e else Fraction(0)
    p, q, r = c.part("float_decode"), c.part("float_range"), c.part("float_encode")
    c.eq("decoded", number(find(r"= ([-0-9{},]+)\$\.", p.solution)[1]), val[bits(find(r"Bitmuster \$([01\\;]+)\$", p.prompt)[1])])
    w = bits(find(r"Bitmuster \$([01\\;]+)\$", p.prompt)[1])
    c.eq("characteristic", int(find(r"\$C = (\d+)\$, also", p.solution)[1]), int(w[1:1 + ce], 2))
    t = _table(q.solution, "")
    pos = [v for v in val.values() if v > 0]
    for row, want in zip(t[1:], (max(pos), min(pos))):
        c.ok(row[0], number(row[2]) == want == val[bits(row[1])])
    x = number(find(r"Zahl \$([-0-9{},]+)\$", r.prompt)[1])
    c.eq("encoded", [bits(find(r"Bitmuster: \$([01\\;]+)\$", r.solution)[1])], [w for w, v in val.items() if v == x])


def float_add(c: Checks) -> None:
    ce, cm = (int(x) for x in find(r"(\d) Bits Charakteristik \$C\$ und (\d) Bits Mantisse", c.text).groups())
    bias = int(find(r"2\^\{C - (\d+)\}", c.text)[1])
    p = c.part("float_add")

    def value(w: str) -> Fraction:
        w = bits(w)
        if len(w) != 1 + ce + cm or int(w[1:1 + ce], 2) == 0:
            raise R.ReadError(f"pattern {w}")
        return (-1) ** int(w[0]) * _expand("1", w[1 + ce:], "", 2) * Fraction(2) ** (int(w[1:1 + ce], 2) - bias)
    m = find(r"Bitmustern \$([01\\;]+)\$ und \$([01\\;]+)\$", p.prompt)
    x, y = sorted((value(m[1]), value(m[2])), reverse=True)
    c.eq("sum", value(find(r"Bitmuster der Summe: \$([01\\;]+)\$", p.solution)[1]), x + y)
    m = find(r"Probe: \$([0-9{},]+) \+ ([0-9{},]+) = ([0-9{},]+)\$", p.solution)
    c.eq("decimal check", tuple(number(m[i]) for i in (1, 2, 3)), (x, y, x + y))
    e = [(_expand(a, b, "", 2), Fraction(2) ** int(k)) for a, b, k in re.findall(r"([01])\{,\}([01]+)_2 \\cdot 2\^\{(-?\d+)\}", p.solution)]
    c.ok("aligned summands", len(e) == 3 and e[0][0] * e[0][1] == x and e[1][0] * e[1][1] == y == e[2][0] * e[2][1] and e[2][1] == e[0][1])
    s = find(r"Summe der Mantissen: \$([01]+)\{,\}([01]+)_2\$", p.solution)
    t = _expand(s[1], s[2], "", 2)
    c.ok("sum of the fractions", t * e[0][1] == x + y and ("bereits normalisiert" in p.solution) == (t < 2))


CHECK = {k: checker(f) for k, f in dict(number_table=number_table, number_base=number_base, signed_table=signed_table, complement_addition=complement_addition,
                                        ieee_decode=ieee_decode, ieee_encode=ieee_encode, float_format=float_format, float_add=float_add).items()}
