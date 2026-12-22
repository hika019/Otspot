"""Rebuild the augmented operator independently, with exact binary64 inputs."""
from collections import defaultdict
import json
import statistics
import sys

from mpmath import mp

mp.dps = 80


def symmetric(rows):
    a = mp.matrix(rows)
    for i in range(a.rows):
        for j in range(i):
            a[i, j] = a[j, i]
    return a


def growth(k):
    # Reference elimination, no pivoting or dynamic regularization.
    peak = initial = max(map(abs, k))
    for j in range(k.rows):
        for i in range(j + 1, k.rows):
            for h in range(j + 1, k.rows):
                k[i, h] -= k[i, j] * k[j, h] / k[j, j]
                peak = max(peak, abs(k[i, h]))
    return peak / initial


def errors(k, b, x):
    r = b - k * x
    residual = mp.norm(r, mp.inf)
    norm = mp.mnorm(k, mp.inf)
    backward = residual / (norm * mp.norm(x, mp.inf) + mp.norm(b, mp.inf))
    scales = b.apply(abs) + k.apply(abs) * x.apply(abs)
    component = max(abs(r[i]) / d for i, d in enumerate(scales) if d)
    ref = mp.lu_solve(k, b)
    forward = mp.norm(x - ref, mp.inf) / mp.norm(ref, mp.inf)
    return residual, backward, component, forward, norm * mp.mnorm(k**-1, mp.inf)


stats, times = defaultdict(list), defaultdict(list)
assembly = []
for line in open(sys.argv[1]):
    fields = line.strip().replace(', ', ',').split()
    if fields[:1] == ["KKT"]:
        q, a, sigma, k, pk, p, rho, delta = map(json.loads, fields[1:])
        n, m = len(q), len(a)
        stored = symmetric(k)
        original = mp.zeros(n + m)
        original[:n, :n] = symmetric(q)
        original[n:, :n] = mp.matrix(a)
        original[:n, n:] = mp.matrix(a).T
        original[n:, n:] = -mp.diag(sigma)
        reg = original + mp.diag([rho] * n + [-delta] * m)
        assert all(float(u) == float(v) for u, v in zip(reg, stored))
        assert sorted(p) == list(range(n + m))
        permuted = symmetric(pk)
        assert all(permuted[i, j] == stored[u, v] for i, u in enumerate(p) for j, v in enumerate(p))
        assembly.append((max(map(abs, reg - stored)), growth(stored.copy()), growth(permuted)))
    if fields[:1] == ["RHS"]:
        b, x = (mp.matrix(json.loads(s)) for s in fields[2:])
        for name, operator in (("original", original), ("regularized", reg), ("stored", stored)):
            stats[name, fields[1]].append(errors(operator, b, x))
    if fields[:1] == ["STOP"]:
        _, case, workers, column, ns = fields
        times[case, workers, "sym" if column == "0" else "num"].append(int(ns) / 1000)

assert len(assembly) == 12 and len(stats) == 9 and len(times) == 8
for key, values in times.items():
    assert len(values) == 9 * int(key[1])
    print(key, len(values), statistics.median(values), max(values))
for key, rows in [("assembly", assembly), *stats.items()]:
    assert len(rows) == (1 if key == "assembly" else 2) * len(assembly)
    print(key, len(rows), *(mp.nstr(max(v), 5) for v in zip(*rows)))
