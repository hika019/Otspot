"""Recompute QPILOTNO primal violations in the original coordinates."""
import ast
import hashlib
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

source = Path("data/maros_meszaros/QPILOTNO.QPS").read_bytes()
if hashlib.sha256(source).hexdigest() != "ba84523573b437a308f49caf6cefad4bddd6ad4b4eb72d45f39e112e61d2ee0f":
    sys.exit("Expected the original QPILOTNO.QPS. This is not a general QPS reader.")


def binary64(token):
    return Fraction(float(token))


rows, columns, upper = {}, {}, {}
lower, rhs = defaultdict(Fraction), defaultdict(Fraction)
entries = []
for line in source.decode("ascii").splitlines():
    words = line.split()
    if not line.startswith(" "):
        section = words[0]
    elif section == "ROWS":
        if words[0] != "N":
            rows[words[1]] = words[0]
    elif section == "COLUMNS":
        columns.setdefault(words[0], len(columns))
        for row, value in zip(words[1::2], words[2::2]):
            if row in rows:
                entries.append((row, words[0], binary64(value)))
    elif section == "RHS":
        for row, value in zip(words[1::2], words[2::2]):
            rhs[row] = binary64(value)
    elif section == "BOUNDS":
        kind, _, name, value = words
        assert kind in ("FX", "UP")
        upper[name] = binary64(value)
        if kind == "FX":
            lower[name] = upper[name]

assert (len(columns), len(rows), len(entries)) == (2172, 975, 13057)
inexact = set()
for row, name, value in entries:
    if lower[name] and lower[name] == upper.get(name):
        product = value * lower[name]
        shifted = rhs[row] - product
        if product != float(product) or shifted != float(shifted):
            inexact.add(name)
print("Inexact fixed-column shifts:", sorted(inexact))
k = {j: a for i, j, a in entries if i == "KDRL01"}
u = k.pop("UDRL01")
print("KDRL01 implies UDRL01 =", (rhs["KDRL01"] - sum(a * lower[j] for j, a in k.items())) / u)


def violation(row, lhs):
    b = rhs[row]
    diff = lhs - b
    error = {"E": abs(diff), "L": max(0, diff), "G": max(0, -diff)}[rows[row]]
    return error / (1 + abs(lhs) + abs(b))


for path in sys.argv[1:]:
    values = ast.literal_eval(Path(path).read_text())
    if len(values) != len(columns):
        sys.exit(f"{path}: expected {len(columns)} values")
    x = {name: Fraction(values[j]) for name, j in columns.items()}
    ax = defaultdict(Fraction)
    for row, name, value in entries:
        ax[row] += value * x[name]
    pf, worst = max((violation(i, ax[i]), i) for i in rows)
    bf = max(max(0, lower[j] - v, v - upper.get(j, v)) for j, v in x.items())
    print(f"{path}: max normalized row violation {float(pf):.6g} ({worst}), max absolute bound violation {float(bf):.6g}")
