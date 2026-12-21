"""Non-regularity arguments with certified instance conditions (proof.non_regularity).

Languages: two-letter languages defined by a linear relation  α·k + β·m + γ  OP  0  on
* "block": words a^k b^m (k, m >= 0) satisfying the relation, or
* "count": arbitrary words w with k = |w|_a, m = |w|_b satisfying the relation.

The *proof text* follows a fixed template (level: template). What is certified is every instantiated claim
the template relies on:
* pumping lemma: the witness x(n) = a^(n+u0) b^(s·n+t) lies in L for every n >= 1, its a-block has length
  >= n (so every split with |uv| <= n, |v| >= 1 has v = a^j, 1 <= j <= n), and the pumped word is outside L
  for every such j and every n (linear-arithmetic certificate over the real cone, which is sound for the
  integer points), plus an exhaustive check of all real splits for small n;
* Myhill-Nerode: a^k z_k ∈ L and a^l z_k ∉ L for all k, l in the stated order (same certificate), plus
  exhaustive small cases.
A finite enumeration alone never establishes the universal statement; it is only a cross-check.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Callable

OPS = ("=", "<", "<=", ">", ">=")


@dataclass(frozen=True)
class LinearLanguage:
    family: str            # block | count
    alpha: int
    beta: int
    gamma: int
    op: str
    letters: tuple[str, str] = ("a", "b")

    def __post_init__(self) -> None:
        if self.family not in ("block", "count") or self.op not in OPS:
            raise ValueError("invalid linear language")

    def holds(self, k: int, m: int) -> bool:
        e = self.alpha * k + self.beta * m + self.gamma
        return {"=": e == 0, "<": e < 0, "<=": e <= 0, ">": e > 0, ">=": e >= 0}[self.op]

    def member(self, w: str) -> bool:
        """Independent string predicate."""
        a, b = self.letters
        if any(c not in (a, b) for c in w):
            return False
        if self.family == "block":
            i = 0
            while i < len(w) and w[i] == a:
                i += 1
            if any(c != b for c in w[i:]):
                return False
            return self.holds(i, len(w) - i)
        return self.holds(w.count(a), w.count(b))

    def to_dict(self) -> dict:
        return {"family": self.family, "alpha": self.alpha, "beta": self.beta, "gamma": self.gamma,
                "op": self.op, "letters": list(self.letters)}

    def canonical(self) -> tuple:
        """Normal form for originality comparisons (scale by gcd, orient inequalities as < / <=)."""
        a, b, c, op = self.alpha, self.beta, self.gamma, self.op
        if op in (">", ">="):
            a, b, c, op = -a, -b, -c, {">": "<", ">=": "<="}[op]
        g = gcd(gcd(abs(a), abs(b)), abs(c)) or 1
        a, b, c = a // g, b // g, c // g
        if op == "=" and (a, b, c) < (0, 0, 0):
            a, b, c = -a, -b, -c
        if op == "<":                       # integer strictness: e < 0  <=>  e + 1 <= 0
            c, op = c + 1, "<="
        return (self.family, a, b, c, op)


# --------------------------------------------------------------------------- linear certificates
def _refuted_on_cone(cx: int, cy: int, c0: int, op: str, vertex: tuple[int, int],
                     rays: tuple[tuple[int, int], tuple[int, int]]) -> bool:
    """True if no real point v + λ1 r1 + λ2 r2 (λ >= 0) satisfies cx·x + cy·y + c0 OP 0 (sound for integers),
    or (for '=') if no integer point at all satisfies it (gcd test)."""
    ev = cx * vertex[0] + cy * vertex[1] + c0
    slopes = [cx * r[0] + cy * r[1] for r in rays]
    lo = ev if all(s >= 0 for s in slopes) else None          # None = unbounded below
    hi = ev if all(s <= 0 for s in slopes) else None          # None = unbounded above
    if op == "=":
        g = gcd(abs(cx), abs(cy))
        if g == 0:
            return c0 != 0
        if c0 % g != 0:
            return True
        return (lo is not None and lo > 0) or (hi is not None and hi < 0)
    if op == "<":
        return lo is not None and lo >= 0
    if op == "<=":
        return lo is not None and lo > 0
    if op == ">":
        return hi is not None and hi <= 0
    if op == ">=":
        return hi is not None and hi < 0
    raise ValueError(op)


def _holds_on_ray(c1: int, c0: int, op: str, start: int) -> bool:
    """c1·n + c0 OP 0 for every integer n >= start."""
    e = c1 * start + c0
    if op == "=":
        return c1 == 0 and c0 == 0
    if op == "<":
        return e < 0 and c1 <= 0
    if op == "<=":
        return e <= 0 and c1 <= 0
    if op == ">":
        return e > 0 and c1 >= 0
    return e >= 0 and c1 >= 0


@dataclass(frozen=True)
class PumpingWitness:
    u0: int          # a-exponent r·n + u0  (r >= 1, so the a-block has length >= n)
    s: int           # b-exponent s·n + t
    t: int
    i: int           # pumping exponent used for the contradiction (0 or 2)
    r: int = 1

    def word(self, L: LinearLanguage, n: int) -> str:
        a, b = L.letters
        return a * (self.r * n + self.u0) + b * (self.s * n + self.t)

    def to_dict(self) -> dict:
        return {"r": self.r, "u0": self.u0, "s": self.s, "t": self.t, "i": self.i}


def certify_pumping(L: LinearLanguage, w: PumpingWitness) -> dict:
    """Linear certificate for the instantiated pumping-lemma argument (see module docstring)."""
    al, be, ga = L.alpha, L.beta, L.gamma
    # membership of x(n): al(r n+u0) + be(s n + t) + ga OP 0 for all n >= 1
    member = _holds_on_ray(al * w.r + be * w.s, al * w.u0 + be * w.t + ga, L.op, 1)
    block_ok = w.r >= 1 and w.u0 >= 0 and w.s >= 0 and w.s + w.t >= 0
    # pumped: al(r n+u0+(i-1)j) + be(s n + t) + ga  NOT OP 0, for n >= 1, 1 <= j <= n  -> cone (n, j)
    cx = al * w.r + be * w.s
    cy = al * (w.i - 1)
    c0 = al * w.u0 + be * w.t + ga
    refuted = _refuted_on_cone(cx, cy, c0, L.op, (1, 1), ((1, 0), (1, 1)))
    if w.i == 0:
        # i = 0 removes j letters: the a-exponent n+u0-j must stay >= 0 (true since j <= n)
        pass
    return {"witness_in_L_for_all_n": member, "a_block_at_least_n": block_ok,
            "pumped_outside_L_for_all_splits": refuted, "ok": bool(member and block_ok and refuted),
            "method": "linear certificate over the real cone {n>=1, 1<=j<=n} (sound for integers)"}


def exhaustive_pumping(L: LinearLanguage, w: PumpingWitness, max_n: int = 9) -> dict:
    """Cross-check with real string splits: for n = 1..max_n, every split x = uvw with |uv| <= n, |v| >= 1
    must give u v^i w ∉ L (using the independent string predicate), and x ∈ L, |x| >= n."""
    checked = 0
    for n in range(1, max_n + 1):
        x = w.word(L, n)
        if not L.member(x) or len(x) < n:
            return {"ok": False, "failure": f"witness fails for n={n}", "cases": checked}
        for i_end in range(1, n + 1):           # |uv| = i_end
            for j in range(1, i_end + 1):       # |v| = j
                u, v, rest = x[: i_end - j], x[i_end - j: i_end], x[i_end:]
                if L.member(u + v * w.i + rest):
                    return {"ok": False, "failure": f"split u={u!r}, v={v!r} pumps inside L (n={n})",
                            "cases": checked}
                checked += 1
    return {"ok": True, "cases": checked, "bound_n": max_n}


def find_pumping_witness(L: LinearLanguage) -> PumpingWitness | None:
    for r in (1, 2, 3):
        for u0 in (0, 1, 2):
            for s in range(0, 4):
                for t in range(0, 4):
                    for i in (0, 2):
                        w = PumpingWitness(u0, s, t, i, r)
                        if certify_pumping(L, w)["ok"] and exhaustive_pumping(L, w, 6)["ok"]:
                            return w
    return None


@dataclass(frozen=True)
class MNWitness:
    """Words a^k (k >= k0) and suffixes z_k = b^(s·k + t). direction 'up': a^l z_k ∉ L for all l > k;
    'down': a^l z_k ∉ L for all k0 <= l < k."""
    k0: int
    s: int
    t: int
    direction: str

    def suffix(self, L: LinearLanguage, k: int) -> str:
        return L.letters[1] * (self.s * k + self.t)

    def to_dict(self) -> dict:
        return {"k0": self.k0, "s": self.s, "t": self.t, "direction": self.direction}


def certify_mn(L: LinearLanguage, w: MNWitness) -> dict:
    al, be, ga = L.alpha, L.beta, L.gamma
    member = _holds_on_ray(al + be * w.s, be * w.t + ga, L.op, w.k0) and w.s >= 0 and w.s * w.k0 + w.t >= 0
    # a^l b^(s k + t):  al·l + be·s·k + be·t + ga  over (k, l)
    if w.direction == "up":
        refuted = _refuted_on_cone(be * w.s, al, be * w.t + ga, L.op, (w.k0, w.k0 + 1), ((1, 1), (0, 1)))
    else:
        refuted = _refuted_on_cone(be * w.s, al, be * w.t + ga, L.op, (w.k0 + 1, w.k0), ((1, 0), (1, 1)))
    return {"prefix_with_own_suffix_in_L": member, "other_prefix_with_suffix_outside_L": refuted,
            "ok": bool(member and refuted),
            "method": "linear certificate over the real cone of index pairs (sound for integers)"}


def exhaustive_mn(L: LinearLanguage, w: MNWitness, max_k: int = 12) -> dict:
    a = L.letters[0]
    checked = 0
    for k in range(w.k0, max_k + 1):
        z = w.suffix(L, k)
        if not L.member(a * k + z):
            return {"ok": False, "failure": f"a^{k} z_{k} not in L", "cases": checked}
        others = range(k + 1, max_k + 2) if w.direction == "up" else range(w.k0, k)
        for l in others:
            if L.member(a * l + z):
                return {"ok": False, "failure": f"a^{l} z_{k} in L", "cases": checked}
            checked += 1
    return {"ok": True, "cases": checked, "bound_k": max_k}


def find_mn_witness(L: LinearLanguage) -> MNWitness | None:
    for k0 in (0, 1):
        for s in range(0, 4):
            for t in range(-2, 4):
                for d in ("up", "down"):
                    w = MNWitness(k0, s, t, d)
                    if certify_mn(L, w)["ok"] and exhaustive_mn(L, w, 8)["ok"]:
                        return w
    return None


def enumerate_members(L: LinearLanguage, max_len: int, limit: int) -> list[str]:
    from exampredict.capabilities.fa import words

    out = []
    for x in words(L.letters, max_len):
        if L.member(x):
            out.append(x)
            if len(out) >= limit:
                break
    return out


MemberFn = Callable[[str], bool]
