"""Small, exact CPU examples of the two output orders. No third-party imports."""
from fractions import Fraction
from math import isfinite, ldexp
from struct import pack, unpack


def binary32(value):
    """Round a rational once to finite IEEE binary32, nearest with ties to even."""
    if not value:
        return 0.0
    x = abs(Fraction(value))
    n, d = x.numerator, x.denominator
    e = n.bit_length() - d.bit_length()
    if n << max(-e, 0) < d << max(e, 0):
        e -= 1
    step = max(e - 23, -149)
    units = round(x / Fraction(2) ** step)
    if e > 127 or (e == 127 and units == 1 << 24):
        raise OverflowError("Score exceeds the finite binary32 range")
    if not units:
        return 0.0
    return ldexp(-units if value < 0 else units, step)


def coordinate(x):
    v, = unpack("!f", pack("!f", x))
    if not isfinite(v):
        raise ValueError("Use finite coordinates")
    return Fraction(v)


def reference(query, vectors, k, metric, *, rounded=True):
    """Return (score, id) pairs in canonical or exact rational order for a tiny index."""
    if metric not in ("ip", "l2") or len(query) == 0 or not 1 <= k <= len(vectors):
        raise ValueError("Check the metric, dimension and k")
    q = list(map(coordinate, query))
    pairs = []
    for i, vector in enumerate(vectors):
        if len(vector) != len(q):
            raise ValueError("Dimensions differ")
        xs = zip(q, map(coordinate, vector))
        score = sum(a*b if metric == "ip" else (a-b)**2 for a, b in xs)
        pairs.append((binary32(score) if rounded else score, i))
    return sorted(pairs, key=lambda p: (-p[0] if metric == "ip" else p[0], p[1]))[:k]


def select_one(slots, metric, threads=128, width=32):
    """Model the pinned merge of tile winners. None denotes an empty slot."""
    if metric not in ("ip", "l2") or width < 1 or threads < 1 or threads % width:
        raise ValueError("Invalid metric or reduction geometry")
    lanes = [None] * threads
    for index, pair in enumerate(slots):
        lane = index % threads
        if pair is None:
            continue
        old = lanes[lane]
        if old is None or (pair[0] > old[0] if metric == "ip" else pair[0] < old[0]):
            lanes[lane] = pair
    choose = max if metric == "ip" else min
    winners = []
    for start in range(0, threads, width):
        warp = [p for p in lanes[start:start + width] if p is not None]
        if warp:
            winners.append(choose(warp))
    return choose(winners, key=lambda pair: pair[0])


def demo():
    # Both components are exactly representable in binary32.
    q = [1, 2**-13]
    x = [[1, 0], [1, 2**-13]]
    for rounded in (False, True):
        print("Canonical" if rounded else "Exact", reference(q, x, 2, "ip", rounded=rounded))
    slots = [None] * 129
    for i in (0, 1, 32, 128):
        slots[i] = (5, i)
    print("Pinned IP reduction, equal scores at slots 0, 1, 32, 128", select_one(slots, "ip"))


if __name__ == "__main__":
    demo()
