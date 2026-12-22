"""Independent KKT checks for continuous CBF files and solve_cbf full-layout dumps.

All *_rel checks are componentwise absolute errors divided by max(1, |lhs|,
|rhs|), then maximized. Gap and summed absolute complementarity use the two
objectives before the common constant. Reported header residuals are not used.
"""
from __future__ import annotations

import math
import random
from itertools import chain
from pathlib import Path

from cbflib import (CbfDoc, SUPPORTED_SECTIONS, col_perm, cone_respecting_row_perm,
                    has_var_side_cones, parse_cbf_text)


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("non-finite coefficient, certificate or residual")
    return value


def _problem(path: Path) -> CbfDoc:
    text = path.read_text(encoding="utf-8")
    # cbflib rejects duplicate coordinates but indexes sections by keyword.
    # Reject ambiguous/repeated sections before they can shadow earlier data.
    seen = set()
    needs_value = False
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for word in line.split():
            if word in SUPPORTED_SECTIONS:
                if needs_value or word in seen or word == "CHANGE":
                    raise ValueError(f"empty, duplicate or unsupported section near {word}")
                seen.add(word)
                needs_value = True
            else:
                if not seen:
                    raise ValueError("tokens before VER")
                needs_value = False
    if needs_value:
        raise ValueError("empty CBF section")
    doc = parse_cbf_text(text)
    if doc.integers:
        raise ValueError("integer CBF has no continuous optimality certificate")
    for kind, size in doc.var_blocks + doc.con_blocks:
        if size < (2 if kind == "QR" else 1):
            raise ValueError("invalid cone size")
    for value in chain(doc.obj_a.values(), doc.a_coord.values(), doc.b_coord.values(),
                       [doc.obj_b]):
        _finite(value)
    return doc


def _blocks(doc: CbfDoc):
    start = 0
    for kind, size in chain(doc.var_blocks, doc.con_blocks):
        yield kind, start, start + size
        start += size


def _read_dump(path: Path, doc: CbfDoc):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 9 or lines[1::2] != ["@@ x", "@@ y", "@@ s", "@@ z"]:
        raise ValueError("missing or malformed dump vectors")
    tokens = lines[0].split()
    if tokens[:2] != ["#", "otspot-dump"]:
        raise ValueError("missing dump header")
    fields = dict(item.split("=", 1) for item in tokens[2:])
    required = {"status", "iters", "obj", "nx", "ny", "nslots", "rp", "rd", "comp"}
    if set(fields) != required or len(tokens) != len(required) + 2:
        raise ValueError("invalid dump header fields")
    if fields["status"] != "Optimal" or int(fields["iters"]) < 0:
        raise ValueError("invalid dump status or iteration count")
    for name in ("rp", "rd", "comp"):
        if _finite(float(fields[name])) < 0:
            raise ValueError("negative dump residual")
    obj = _finite(float(fields["obj"]))
    ny = sum(end - start for k, start, end in _blocks(doc) if k == "L=")
    if (int(fields["nx"]), int(fields["ny"]), int(fields["nslots"])) != (
            doc.n, ny, doc.n + doc.m):
        raise ValueError("dump dimensions do not match CBF")
    x, y, s, z = ([_finite(float(v)) for v in line.split()] for line in lines[2::2])
    if (len(x), len(y), len(s), len(z)) != (doc.n, ny, doc.n + doc.m, doc.n + doc.m):
        raise ValueError("incorrect dump vector lengths")

    # The solver assigns y to CON equalities first, then VAR. The full-layout
    # dump stores s and z in the opposite block order. Put y in slot order.
    con_eq = sum(size for kind, size in doc.con_blocks if kind == "L=")
    y = y[con_eq:] + y[:con_eq]
    for kind, start, end in _blocks(doc):
        for vec in (s, z):
            if kind == "L-":
                for i in range(start, end):
                    vec[i] = -vec[i]
            elif kind == "QR":
                head, diff = vec[start], vec[start + 1]
                vec[start] = _finite((head + diff) / math.sqrt(2))
                vec[start + 1] = _finite((head - diff) / math.sqrt(2))
    return x, y, s, z, obj


def _inverse(base: CbfDoc, doc: CbfDoc, point, seed: int | None,
             row_scale: float, objective_scale: float, reverse_blocks: bool):
    expected_blocks = base.con_blocks[::-1] if reverse_blocks else base.con_blocks
    if (doc.n, doc.m, doc.var_blocks, doc.con_blocks, doc.maximize) != (
            base.n, base.m, base.var_blocks, expected_blocks, base.maximize):
        raise ValueError("original and transformed layouts differ")
    if reverse_blocks:
        if seed is not None:
            raise ValueError("cannot combine block and within-block permutations")
        cols = range(doc.n)
        rows = [i for _, lo, hi in reversed(doc.con_row_blocks()) for i in range(lo, hi)]
    elif seed is None:
        cols, rows = range(doc.n), range(doc.m)
    else:
        if has_var_side_cones(base):
            raise ValueError("unsupported VAR cone permutation")
        rng = random.Random(seed)
        rows = cone_respecting_row_perm(base, rng)
        cols = col_perm(base, rng)

    # Also check the claimed transformation itself. A symmetric solution may
    # satisfy two different models even when a seed or scale is wrong.
    if (len(doc.a_coord) != len(base.a_coord) or len(doc.obj_a) != len(base.obj_a)
            or len(doc.b_coord) != len(base.b_coord)
            or doc.obj_b != base.obj_b * objective_scale
            or any(doc.obj_a.get(cols[j]) != c * objective_scale
                   for j, c in base.obj_a.items())
            or any(doc.b_coord.get(rows[i]) != b * row_scale
                   for i, b in base.b_coord.items())
            or any(doc.a_coord.get((rows[i], cols[j])) != a * row_scale
                   for (i, j), a in base.a_coord.items())):
        raise ValueError("original does not match permutation or scaling")

    x, y, s, z, obj = point
    slots = list(cols) + [doc.n + i for i in rows]
    eq = [i for kind, lo, hi in _blocks(doc) if kind == "L=" for i in range(lo, hi)]
    y_by_slot = dict(zip(eq, y))
    s0 = [_finite(s[i] / row_scale) if i >= doc.n else s[i] for i in slots]
    z0 = [_finite(z[i] * (row_scale if i >= doc.n else 1.) / objective_scale)
          for i in slots]
    y0 = [_finite(y_by_slot[slots[i]] * (row_scale if i >= doc.n else 1.)
                  / objective_scale) for kind, lo, hi in _blocks(base)
          if kind == "L=" for i in range(lo, hi)]
    return [x[j] for j in cols], y0, s0, z0, _finite(obj / objective_scale)


# A binary64 value is an integer multiple of 2**-1074, including subnormals.
# Products therefore share this denominator. Keep each sparse sum and its
# residual in integer units until the final division, even across overflow.
_PRODUCT_BITS = 2 * 1074
_UNIT = 1 << _PRODUCT_BITS


def _units(value: float) -> int:
    n, d = value.as_integer_ratio()
    return n << (_PRODUCT_BITS + 1 - d.bit_length())


def _product(a: float, b: float) -> int:
    if not a or not b:
        return 0
    an, ad = a.as_integer_ratio()
    bn, bd = b.as_integer_ratio()
    return (an * bn) << (_PRODUCT_BITS + 2 - ad.bit_length() - bd.bit_length())


def _check(doc: CbfDoc, point, objective: float) -> dict:
    x, y, s, z, dump_obj = point
    sign = -1 if doc.maximize else 1
    metrics = {}

    def observe(name, lhs, rhs, *, le=False):
        diff = _finite(lhs - rhs)
        error = max(0., diff) if le else abs(diff)
        for suffix, value in (("_abs", error),
                              ("_rel", error / max(1., abs(lhs), abs(rhs)))):
            key = name + suffix
            metrics[key] = max(metrics.get(key, 0.), value)

    def exact_error(name, lhs, rhs):
        error = abs(lhs - rhs)
        metrics[name + "_abs"] = max(metrics.get(name + "_abs", 0.), error / _UNIT)
        metrics[name + "_rel"] = max(metrics.get(name + "_rel", 0.),
                                    error / max(_UNIT, abs(lhs), abs(rhs)))

    def cone(kind, vec, lo, hi, dual=False):
        name = "dual_cone" if dual else "primal_cone"
        if kind in ("Q", "QR"):
            if kind == "Q":
                head, first = vec[lo], lo + 1
            else:
                u, v = vec[lo:lo + 2]
                observe(name, 0., u, le=True)
                observe(name, 0., v, le=True)
                head = _finite(math.sqrt(2.) * math.sqrt(max(u, 0.)) * math.sqrt(max(v, 0.)))
                first = lo + 2
            observe(name, math.hypot(*vec[first:hi]), head, le=True)
            return
        for i in range(lo, hi):
            if kind == "L+":
                observe(name, 0., vec[i], le=True)
            elif kind == "L-":
                observe(name, vec[i], 0., le=True)
            elif (kind == "F") == dual:
                observe(name, vec[i], 0.)

    for name in ("primal", "primal_cone", "dual_cone", "stationarity", "equality_dual"):
        observe(name, 0., 0.)
    # One integer accumulator per output slot, no lists of per-entry terms.
    rows = [0] * doc.m
    for i, b in doc.b_coord.items():
        rows[i] = _units(b)
    for (i, j), a in doc.a_coord.items():
        rows[i] += _product(a, x[j])
    actual = x + [v / _UNIT for v in rows]
    for kind, lo, hi in _blocks(doc):
        for i in range(lo, hi):
            # A free CON row has no solver slack; its dump slot is zero.
            if i < doc.n:
                value = _units(x[i])
            else:
                value = 0 if kind == "F" else rows[i - doc.n]
            exact_error("primal", value, _units(s[i]))
    del rows
    cols = [_units(z[j]) for j in range(doc.n)]
    for (i, j), a in doc.a_coord.items():
        cols[j] += _product(a, z[doc.n + i])
    for j, value in enumerate(cols):
        exact_error("stationarity", sign * _units(doc.obj_a.get(j, 0.)), value)
    del cols

    eq = iter(y)
    complementarity = 0
    for kind, lo, hi in _blocks(doc):
        if kind == "L=":
            for i in range(lo, hi):
                observe("equality_dual", -next(eq), z[i])
        cone(kind, actual, lo, hi)
        cone(kind, s, lo, hi)
        cone(kind, z, lo, hi, dual=True)
        products = (_product(s[i], z[i]) for i in range(lo, hi))
        complementarity += abs(sum(products)) if kind in ("Q", "QR") else sum(map(abs, products))

    p = sum(_product(c, x[j]) for j, c in doc.obj_a.items())
    d = -sign * sum(_product(b, z[doc.n + i]) for i, b in doc.b_coord.items())
    offset = _units(doc.obj_b)
    metrics["primal_objective"] = (p + offset) / _UNIT
    metrics["dual_objective"] = (d + offset) / _UNIT
    exact_error("objective", p + offset, _units(objective))
    exact_error("dump_objective", sign * p, _units(dump_obj))
    exact_error("gap", p, d)
    metrics["complementarity_abs"] = complementarity / _UNIT
    metrics["complementarity_rel"] = complementarity / max(_UNIT, abs(p), abs(d))
    return metrics


def verify_certificate(cbf: Path, dump: Path, *, status: str, objective: float | None,
                       eps: float, original: Path | None = None,
                       permutation_seed: int | None = None, row_scale: float = 1.,
                       objective_scale: float = 1., reverse_blocks: bool = False) -> dict:
    """Return a JSON-safe diagnostic. Only a complete Optimal witness can pass."""
    result = {"verified": False, "reason": "", "metrics": {}, "eps": None}
    try:
        if _finite(eps) <= 0:
            raise ValueError("eps must be positive")
        result["eps"] = eps
        if status != "Optimal":
            raise ValueError("status is not Optimal")
        if objective is None:
            raise ValueError("missing objective")
        _finite(objective)
        if _finite(row_scale) <= 0 or _finite(objective_scale) <= 0:
            raise ValueError("scales must be positive")
        if original is None and (reverse_blocks or permutation_seed is not None or row_scale != 1.
                                 or objective_scale != 1.):
            raise ValueError("missing original CBF for inverse transformation")
        doc = _problem(cbf)
        point = _read_dump(dump, doc)
        metrics = result["metrics"]
        metrics["solved"] = _check(doc, point, objective)
        if original is not None:
            base = _problem(original)
            point0 = _inverse(base, doc, point, permutation_seed, row_scale, objective_scale,
                              reverse_blocks)
            metrics["original"] = _check(base, point0, _finite(objective / objective_scale))
        failures = [f"{scope}.{key}" for scope, values in metrics.items()
                    for key, value in values.items() if key.endswith("_rel") and value > eps]
        result["verified"] = not failures
        result["reason"] = ", ".join(failures) or "OK"
    except (OSError, ValueError, ArithmeticError, IndexError, TypeError) as exc:
        result["reason"] = str(exc)
    return result
