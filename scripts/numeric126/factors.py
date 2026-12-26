"""Decompose saved HS76 residuals using exact rationals for all binary64 parts."""
from collections import defaultdict
from fractions import Fraction
import json
import sys


# Guard against a wrong permutation or factor layout. Use the probe's
# requested outer accuracy here, not a platform-specific golden bit pattern.
EPS = Fraction(1, 10**6)


def read(token):
    return json.loads(token, parse_float=lambda s: Fraction(float(s)))


def matrix_from_ldl(fields, expected):
    # D is stored first in each column, followed by strict-lower entries.
    perm, ptr, idx, values = map(read, fields)
    n = len(expected)
    assert perm == expected and len(ptr) == n + 1
    assert ptr[0] == 0 and ptr[-1] == len(idx) == len(values)
    assert all(len(pair) == 2 for pair in values)
    matrix = [[0] * n for _ in range(n)]
    for j, (start, end) in enumerate(zip(ptr, ptr[1:])):
        rows = idx[start:end]
        assert start < end and rows[0] == j and rows == sorted(set(rows)) and rows[-1] < n
        diagonal = sum(values[start])
        assert diagonal != 0
        column = [(perm[j], 1)] + [(perm[idx[k]], sum(values[k])) for k in range(start + 1, end)]
        for i, u in column:
            for h, v in column:
                matrix[i][h] += u * diagonal * v
    return matrix


def residual(a, b, x):
    assert len(a) == len(b) == len(x)
    return [rhs - sum(c * v for c, v in zip(row, x, strict=True)) for row, rhs in zip(a, b)]


def norm(a):
    return max(sum(map(abs, row)) for row in a)


def inspect(stream):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    summary = defaultdict(list)
    count = 0
    expected = {}
    for line in stream:
        fields = line.strip().replace(", ", ",").split()
        if fields[:1] == ["KKT"]:
            assert not any(expected.values())
            _, _, _, k, _, perm, _, _ = map(read, fields[1:])
            n = len(perm)
            assert n == 11 and sorted(perm) == list(range(n))
            stored = [[k[min(i, j)][max(i, j)] for j in range(n)] for i in range(n)]
            expected = dict.fromkeys(("amd", "natural", "dd"), 2)
            factors = {}
            rhs = {}
            count += 1
        elif fields[:1] == ["LDL"]:
            name = fields[1]
            assert name in expected and name not in factors
            order = list(range(n)) if name == "natural" else perm
            f = matrix_from_ldl(fields[2:], order)
            diff = [[f[i][j] - stored[i][j] for j in range(n)] for i in range(n)]
            assert norm(diff) <= EPS * norm(stored), (count, name)
            factors[name] = f, diff
        elif fields[:1] == ["RHS"]:
            name = fields[1]
            assert name in expected and name in factors and expected[name] > 0, (count, name)
            expected[name] -= 1
            b, x = map(read, fields[2:])
            assert rhs.setdefault(expected[name], b) == b
            f, diff = factors[name]
            total = residual(stored, b, x)
            solve = residual(f, b, x)
            factor = [-r for r in residual(diff, [0] * n, x)]
            # b - Kx = (b - Fx) + (F - K)x, with F = P' L D L' P.
            assert all(t == s + r for t, s, r in zip(total, solve, factor))
            scale = norm(stored) * max(map(abs, x)) + max(map(abs, b))
            assert max(map(abs, total)) <= EPS * scale, (count, name)
            summary[name].append((
                norm(diff) / norm(stored), max(map(abs, factor)),
                max(map(abs, solve)), max(map(abs, total)),
            ))
    assert count == 12 and not any(expected.values())
    for name, rows in summary.items():
        print(name, len(rows), *(f"{float(max(v)):.6g}" for v in zip(*rows)))


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        inspect(stream)
