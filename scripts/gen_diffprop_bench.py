#!/usr/bin/env python3
"""gen_diffprop_bench.py — differential-node-propagation (issue 111) bench suite.

Generates MILP instances in the structural shapes the worklist differential
must be measured on (issue 111 "固有テスト" list, bench-scale counterparts):

* `blocks_s<seed>_n<k>` — k near-disconnected sparse network blocks (small
  transportation problems) coupled only through one linking row per block:
  bound changes propagate inside a block, almost never across blocks.
* `chain_s<seed>_n<N>` / `chainrev_s<seed>_n<N>` — one long
  `x_i - x_{i+1} <= 0` propagation chain, written in forward and in reversed
  row order (row-order sensitivity of the full-scan passes).
* `densemix_s<seed>_n<N>` — block structure plus a few dense linking rows
  (the full-scan fallback trigger shape).
* `infb_s<seed>_n<k>` — blocks with columns that carry no MPS bound at
  all. Under the otspot-io MPS contract (and the classical OSL/CPLEX/
  HiGHS convention it mirrors) such integer columns are read as binary
  [0, 1]; the reference model applies the same default, so the family
  measures mixed binary/UP-bounded block propagation, not +/-inf
  upper bounds (±inf bound branches are covered by the unit oracles).

MPS layout follows gen_measure_mvp.write_mip_mps (free-form, INTORG/INTEND
markers, BV for binaries, UP for bounded integers; numeric text via repr()).

Usage:
    python3 scripts/gen_diffprop_bench.py --out data/diffprop_bench [--seeds 1,2,3]

Reference objectives are written to <out>/manifest.json with the scipy.milp
(HiGHS) optimum when scipy is importable, else null (compute before judging).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def num(v: float) -> str:
    return repr(float(v))


# Mirrors otspot-io's documented MPS semantics
# (otspot-io/src/mps/types.rs::INTEGER_DEFAULT_UPPER_BINARY): an integer
# column with no BOUNDS entry is read as binary [0, 1] (classical
# OSL/CPLEX convention, also used by HiGHS). The scipy reference model
# must apply the same rule, otherwise it solves a relaxation of the
# instance the solver actually receives (the infb family exposed it:
# reference 432 vs the true optimum 537 on infb_s1_n4).
INTEGER_DEFAULT_UPPER_BINARY = 1.0


def write_mip_mps(name: str, obj: dict[str, float],
                 rows: list[tuple[str, str, dict[str, float], float]],
                 var_names: list[str], integer_vars: set[str],
                 upper_bounds: dict[str, float], free_ub: set[str],
                 path: Path) -> None:
    lines = [f"NAME          {name}", "ROWS", " N  OBJ"]
    for row_name, row_type, _, _ in rows:
        lines.append(f" {row_type}  {row_name}")
    lines.append("COLUMNS")
    ordered = [v for v in var_names if v in integer_vars] + \
              [v for v in var_names if v not in integer_vars]
    if integer_vars:
        lines.append("    M1 'MARKER' 'INTORG'")
    col_entries: dict[str, list[tuple[str, str]]] = {v: [] for v in var_names}
    for col, val in obj.items():
        col_entries[col].append(("OBJ", num(val)))
    for row_name, _, coeffs, _ in rows:
        for col, val in coeffs.items():
            col_entries[col].append((row_name, num(val)))
    for col in ordered:
        entries = col_entries[col] or [("OBJ", "0.0")]
        for i in range(0, len(entries), 2):
            pair = entries[i:i + 2]
            line = f"    {col}  {pair[0][0]}  {pair[0][1]}"
            if len(pair) == 2:
                line += f"   {pair[1][0]}  {pair[1][1]}"
            lines.append(line)
    if integer_vars:
        lines.append("    M2 'MARKER' 'INTEND'")
    rhs = [(r, v) for r, _, _, v in rows if v != 0.0]
    if rhs:
        lines.append("RHS")
        for row_name, val in rhs:
            lines.append(f"    RHS  {row_name}  {num(val)}")
    lines.append("BOUNDS")
    for col in ordered:
        if col in free_ub:
            # No bound line: MPS default 0 <= x < +inf (upper side infinite).
            continue
        u = upper_bounds[col]
        if u == 1.0:
            lines.append(f" BV BND  {col}")
        else:
            lines.append(f" UP BND  {col}  {num(u)}")
    lines.append("ENDATA")
    path.write_text("\n".join(lines) + "\n")


def gen_blocks(seed: int, k: int, dense: int,
               infb: bool) -> tuple[dict, list, dict, dict, set]:
    rng = random.Random(seed * 1009 + k * 31 + dense * 7 + int(infb))
    obj: dict[str, float] = {}
    rows: list[tuple[str, str, dict[str, float], float]] = []
    vars_: dict[str, float] = {}
    ub: dict[str, float] = {}
    free_ub: set[str] = set()
    handles: list[str] = []
    for b in range(k):
        arcs = 7
        # Feasible-by-construction transportation block: demands first, each
        # supply >= mean demand so total supply >= total demand (supply rows
        # are <=; demand rows are = and reachable through the 7-arc pattern).
        demands = [rng.randint(5, 12) for _ in range(3)]
        supplies = [
            (sum(demands) + 2) // 3 + rng.randint(0, 4) for _ in range(3)
        ]
        row_coeffs: dict[str, dict[str, float]] = {}
        used = 0
        first = None
        for i in range(3):
            for j in range(3):
                if used >= arcs:
                    continue
                used += 1
                v = f"x{i}{j}_b{b}"
                row_coeffs.setdefault(f"r{i}_b{b}", {})[v] = 1.0
                row_coeffs.setdefault(f"d{j}_b{b}", {})[v] = 1.0
                obj[v] = float(rng.randint(1, 9))
                ub[v] = float(min(supplies[i], demands[j]))
                if infb and (i + j) % 3 == 0:
                    free_ub.add(v)
                vars_[v] = 1.0
                if first is None:
                    first = v
        handles.append(first)
        for i in range(3):
            rows.append((f"r{i}_b{b}", "L", row_coeffs[f"r{i}_b{b}"],
                         float(supplies[i])))
        for j in range(3):
            rows.append((f"d{j}_b{b}", "E", row_coeffs[f"d{j}_b{b}"],
                         float(demands[j])))
    # Linking rows: only the handle arc of each block appears in them, so the
    # blocks stay coupled through a single shared row (sparse cross-section).
    if k >= 2:
        rows.append(("lk1", "L", {h: 1.0 for h in handles},
                     float(max(1, k // 2))))
        rows.append(("lk2", "G", {h: 1.0 for h in handles}, 1.0))
    for d in range(dense):
        # dense row over half the variables: the fallback shape (large
        # per-row nnz touching many blocks at once). RHS is deliberately
        # non-binding (10 * count >> any feasible flow sum) — the point is
        # the dense SCAN, not extra cutting power.
        cols = {v: 1.0 for v in list(vars_)[: max(4, len(vars_) // 2)]}
        rows.append((f"dn{d}", "L", cols, float(10 * len(cols))))
    return obj, rows, vars_, ub, free_ub


def gen_chain(seed: int, n: int, reverse: bool) -> tuple:
    rng = random.Random(seed * 7919 + n + 13 * int(reverse))
    obj = {f"x{n - 1}": -1.0}
    vars_ = {f"x{i}": 1.0 for i in range(n)}
    ub = {f"x{i}": float(n) for i in range(n)}
    rows: list[tuple[str, str, dict[str, float], float]] = []
    for i in range(n - 1):
        rows.append((f"c{i}", "L", {f"x{i + 1}": 1.0, f"x{i}": -1.0}, 0.0))
    # Force the tail through the head cap: the chain x_{i+1} <= x_i propagates
    # the cap over (n-1-i) row examinations when branching tightens x_mid.
    mid = n // 2
    rows.append(("cap", "L", {f"x{mid}": 2.0, "x0": 1.0}, float(rng.randint(3, 9))))
    if reverse:
        rows.reverse()
    return obj, rows, vars_, ub, set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/diffprop_bench")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the scipy.milp reference objectives (CPU-silent "
                         "generation only; compute the reference later)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.mps"):
        stale.unlink()
    seeds = [int(s) for s in args.seeds.split(",")]
    manifest: dict[str, dict] = {}

    def emit(name: str, obj: dict, rows: list, vars_: dict, ub: dict,
            free_ub: set) -> None:
        write_mip_mps(name, obj, rows, list(vars_), set(vars_), ub, free_ub,
                      out / f"{name}.mps")
        manifest[name] = {"objective": None, "n_vars": len(vars_),
                          "n_rows": len(rows)}

    for seed in seeds:
        for k in (2, 4, 8):
            obj, rows, vars_, ub, fub = gen_blocks(seed, k, 0, False)
            emit(f"blocks_s{seed}_n{k}", obj, rows, vars_, ub, fub)
        for k in (2, 4):
            obj, rows, vars_, ub, fub = gen_blocks(seed, k, 0, True)
            emit(f"infb_s{seed}_n{k}", obj, rows, vars_, ub, fub)
        for k in (4, 8):
            obj, rows, vars_, ub, fub = gen_blocks(seed, k, 2, False)
            emit(f"densemix_s{seed}_n{k}", obj, rows, vars_, ub, fub)
        for n in (60, 160):
            obj, rows, vars_, ub, fub = gen_chain(seed, n, False)
            emit(f"chain_s{seed}_n{n}", obj, rows, vars_, ub, fub)
            obj, rows, vars_, ub, fub = gen_chain(seed, n, True)
            emit(f"chainrev_s{seed}_n{n}", obj, rows, vars_, ub, fub)

    try:
        if args.no_reference:
            raise RuntimeError("reference deferred by --no-reference")
        import numpy as np
        from scipy.optimize import LinearConstraint, milp
        from scipy.sparse import lil_matrix

        def parse_mps(path: Path):
            text = path.read_text().splitlines()
            section = None
            obj = {}
            rows_info: dict[str, str] = {}
            coeffs: dict[tuple[str, str], float] = {}
            rhs: dict[str, float] = {}
            ub: dict[str, float] = {}
            ints: set[str] = set()
            cols: list[str] = []
            in_int = False
            for line in text[1:]:
                if not line.strip():
                    continue
                if not line.startswith(" "):
                    section = line.split()[0]
                    continue
                f = line.split()
                if section == "ROWS" and f[0] != "N":
                    rows_info[f[1]] = f[0]
                elif section == "COLUMNS":
                    if "MARKER" in line:
                        in_int = "INTORG" in line
                        if in_int:
                            ints.add(f[0])
                        continue
                    if f[0] not in cols:
                        cols.append(f[0])
                    if in_int:
                        ints.add(f[0])
                    pairs = f[1:]
                    for i in range(0, len(pairs) - 1, 2):
                        rname, val = pairs[i], float(pairs[i + 1])
                        if rname == "OBJ":
                            obj[f[0]] = val
                        else:
                            coeffs[(rname, f[0])] = val
                elif section == "RHS":
                    rhs[f[1]] = float(f[2])
                elif section == "BOUNDS":
                    # this writer's bound-line layout is
                    # " KIND BNDSET col [value]" (type first, set name
                    # second), so the kind is field 0, not field 1; the
                    # old field-1 match (= the set name "BND") silently
                    # dropped every UP bound from the reference model.
                    if f[0] == "UP":
                        ub[f[2]] = float(f[3])
                    elif f[0] == "BV":
                        ub[f[2]] = 1.0
            # integer columns absent from BOUNDS: same binary default the
            # otspot-io MPS reader applies (see module-level const).
            for c in cols:
                if c in ints and c not in ub:
                    ub[c] = INTEGER_DEFAULT_UPPER_BINARY
            return rows_info, obj, coeffs, rhs, ub, ints, cols

        for name in list(manifest):
            rows_info, obj, coeffs, rhs, ub, ints, cols = parse_mps(
                out / f"{name}.mps")
            col_ix = {c: i for i, c in enumerate(cols)}
            n = len(cols)
            A = lil_matrix((len(rows_info), n))
            b_l, b_u = [], []
            for r_i, (rname, rtype) in enumerate(rows_info.items()):
                v = rhs.get(rname, 0.0)
                for (rn, cn), val in coeffs.items():
                    if rn == rname:
                        A[r_i, col_ix[cn]] = val
                if rtype == "E":
                    b_l.append(v)
                    b_u.append(v)
                elif rtype == "L":
                    b_l.append(-np.inf)
                    b_u.append(v)
                else:
                    b_l.append(v)
                    b_u.append(np.inf)
            c = np.array([obj.get(cname, 0.0) for cname in cols])
            bounds_lo = np.zeros(n)
            bounds_up = np.array([ub.get(cname, np.inf) for cname in cols])
            integrality = np.array([1 if cname in ints else 0 for cname in cols])
            res = milp(c=c,
                       constraints=LinearConstraint(A.tocsr(), b_l, b_u),
                       integrality=integrality,
                       bounds=(bounds_lo, bounds_up),
                       options={"mip_rel_gap": 1e-6, "time_limit": 120})
            manifest[name]["objective"] = (
                float(res.fun) if res.success and np.isfinite(res.fun) else None)
            manifest[name]["hihs_status"] = res.message
    except Exception as exc:  # pragma: no cover - reference is best-effort
        print(f"[gen_diffprop_bench] scipy reference skipped: {exc}")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[gen_diffprop_bench] wrote {len(manifest)} problems to {out}")
    missing = [k for k, v in manifest.items() if v["objective"] is None]
    if missing:
        print(f"[gen_diffprop_bench] no reference objective: {missing}")


if __name__ == "__main__":
    main()
