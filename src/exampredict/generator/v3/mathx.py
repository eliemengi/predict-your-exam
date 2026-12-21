"""Generation-side mathematics of generator v3 (results are re-derived independently in ``checks.py``)."""
from __future__ import annotations

from typing import Sequence


def inv_mod(a: int, m: int) -> int | None:
    """Inverse via the extended Euclidean algorithm (None if ggT(a, m) != 1)."""
    r0, r1, s0, s1 = a % m, m, 1, 0
    while r1:
        q = r0 // r1
        r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    return s0 % m if r0 == 1 else None


def euclid_rows(a: int, b: int) -> list[dict]:
    """Rows M = q * m + r with alpha/beta such that r = alpha * a + beta * b (course table, forward form)."""
    rows = []
    M, m = a, b
    a0, b0, a1, b1 = 1, 0, 0, 1
    while True:
        q, r = divmod(M, m)
        if r == 0:
            rows.append({"M": M, "q": q, "m": m, "r": r, "alpha": None, "beta": None})
            break
        a2, b2 = a0 - q * a1, b0 - q * b1
        rows.append({"M": M, "q": q, "m": m, "r": r, "alpha": a2, "beta": b2})
        M, m, a0, b0, a1, b1 = m, r, a1, b1, a2, b2
    return rows


def bezout(a: int, b: int) -> tuple[int, int, int]:
    rows = euclid_rows(a, b)
    if len(rows) == 1:          # b divides a
        return b, 0, 1
    last = rows[-2]
    return last["r"], last["alpha"], last["beta"]


def poly_trim(c: Sequence[int]) -> list[int]:
    c = list(c)
    while len(c) > 1 and c[0] == 0:
        c.pop(0)
    return c


def poly_divmod_steps(p: Sequence[int], m: Sequence[int], mod: int) -> tuple[list[int], list[int], list[dict]]:
    """Long division in the tuple scheme over Z_mod (descending coefficients). Returns q, r (r with exactly
    deg(m) entries, leading zeros kept for the scheme) and the scheme steps."""
    k = len(m) - 1
    lead_inv = inv_mod(m[0], mod)
    if lead_inv is None:
        raise ValueError("leading coefficient of the divisor is not invertible")
    work = [c % mod for c in p[:k + 1]]
    nxt = k + 1
    q, steps = [], []
    for pos in range(len(p) - k):
        f = (work[0] * lead_inv) % mod
        q.append(f)
        sub = [(f * c) % mod for c in m]
        diff = [(w - s) % mod for w, s in zip(work, sub)]
        rest = diff[1:]
        if nxt < len(p):
            rest = rest + [p[nxt] % mod]
            nxt += 1
            steps.append({"pos": pos, "sub": sub, "rest": rest})
            work = rest
        else:
            steps.append({"pos": pos, "sub": sub, "rest": rest})
            work = rest
    return q, work, steps


def poly_mul(a: Sequence[int], b: Sequence[int], mod: int) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x * y) % mod
    return out


def poly_eval(c: Sequence[int], x: int, mod: int) -> int:
    v = 0
    for a in c:
        v = (v * x + a) % mod
    return v


def cycles_of(images: Sequence[int], start: int = 1) -> list[list[int]]:
    """Canonical decomposition (smallest element first, fixed points included) of a permutation given by the
    images of start, start+1, ..."""
    n = len(images)
    seen, out = set(), []
    for x in range(start, start + n):
        if x in seen:
            continue
        cyc, y = [], x
        while y not in seen:
            seen.add(y)
            cyc.append(y)
            y = images[y - start]
        out.append(cyc)
    return out


def perm_power_identity_order(images: Sequence[int], start: int = 1) -> int:
    from math import lcm

    return lcm(*[len(c) for c in cycles_of(images, start)])


def inverse_images(images: Sequence[int], start: int = 1) -> list[int]:
    out = [0] * len(images)
    for i, y in enumerate(images):
        out[y - start] = i + start
    return out
