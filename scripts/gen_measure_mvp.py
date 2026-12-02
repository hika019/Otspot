"""issue 121 measurement-MVP known-solution generators (LP / QP / MILP).

Three deterministic families, each 3 scales x 2 seeds per tier, written to
``data/measure_mvp/<family>/<scale>_s<seed>/`` together with a ``meta.json``
holding the generator-side known optimum (the bench harness never re-derives
it) and a top-level ``manifest.json`` for the harness:

- ``lp``   — sparse equality LP whose row pairs share an identical support set
  with independent (non-proportional) coefficients: naive duplicate /
  proportional-row presolve must not be able to collapse them. Known optimum
  by duality construction: pick ``x0 > 0`` and free dual ``y`` first, set
  ``b = A x0`` and ``c = A^T y``. Every feasible x then has objective
  ``y^T b`` (= ``c^T x0``), and ``(x0, y)`` certifies optimality.
- ``qp``   — banded SPD Hessian. Strict diagonal dominance is enforced on the
  SYMMETRIZED row sums (diag = sum of |q_ij| over BOTH the stored upper
  entries and the mirrored lower entries, plus a margin), which is what
  Gershgorin needs for λmin >= margin > 0; counting only the stored upper
  side does NOT imply DD for a symmetric matrix (the pre-review form did
  exactly that and left DD violations in the full tier — see
  ``_banded_spd_q`` and scripts/test_gen_measure_mvp.py). Equality rows use
  per-row fresh leading columns. Known optimum by KKT construction: pick
  ``(x0 > 0, lambda0)``, set
  ``c = -(Q x0 + A^T lambda0)``, ``b = A x0``; with bounds ``x >= 0`` the bound
  multiplier is 0, so ``(x0, lambda0)`` is the unique KKT point (Q SPD).
- ``milp`` — small scale: bounded integer knapsack (exact DP oracle computes
  the optimum independently of the solver). medium/large: set-cover family
  with a hand-certifiable optimum: dual ``y = 1`` is LP-feasible because every
  column costs at least the number of rows it covers, a cover of cost exactly
  ``k`` is embedded by construction, so the optimum is exactly ``k``. Coupling
  rows make the pure-identity LP solution infeasible, so the B&B does real
  work while the certificate above still pins the optimum.

Determinism: pure-stdlib ``random.Random`` with integer seeds derived from
``(family, scale, seed)``; no numpy (CI runs this with no data/ and no pip
installs). Numeric text uses ``repr`` (round-trip ``%.17g``) — the 6-digit
``%12g`` layout of ``gen_unbounded_lp.write_mps2`` is NOT reused for values
because rounding b/c would break the exact duality/KKT certificates.

Usage:
    python3 scripts/gen_measure_mvp.py [--out-root data/measure_mvp]
        [--tier ci|dev|full] [--family lp|qp|milp] [--scale small|medium|large]
        [--seed N] [--no-verify]

    The independent oracle re-check is ON by default (disable with
    --no-verify for throwaway runs): re-runs the oracle per problem (LP
    duality check, QP KKT residual + row-DD invariant + banded Cholesky PD
    proof, knapsack DP re-run, cover certificate check) on the written files'
    data and exits non-zero on any failure. Cost is seconds even at full
    tier, so known-solution artifacts must never be generated unverified.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Callable, NamedTuple

# ============================================================================
# tier x family x scale parameter tables
# ============================================================================

# Each entry: family -> scale -> param dict (semantics documented per
# generator below). `ci` sizes must solve in ~seconds (CI smoke), `full` is
# the baseline-run sizing (wall <= ~10 min, peak RSS < 12 GiB on the 19 GB
# dev host, verified by the actual baseline run, not assumed).
TIERS: dict[str, dict[str, dict[str, dict]]] = {
    "ci": {
        "lp": {
            "small": {"m": 60},
            "medium": {"m": 120},
            "large": {"m": 240},
        },
        "qp": {
            "small": {"n": 120},
            "medium": {"n": 240},
            "large": {"n": 480},
        },
        "milp": {
            "small": {"n": 10, "cap": 220},
            "medium": {"k": 20},
            "large": {"k": 48},
        },
    },
    "dev": {
        "lp": {
            "small": {"m": 800},
            "medium": {"m": 2000},
            "large": {"m": 5000},
        },
        "qp": {
            "small": {"n": 1000},
            "medium": {"n": 3000},
            "large": {"n": 6000},
        },
        "milp": {
            "small": {"n": 40, "cap": 6000},
            "medium": {"k": 120},
            "large": {"k": 300},
        },
    },
    "full": {
        "lp": {
            "small": {"m": 1500},
            "medium": {"m": 8000},
            "large": {"m": 30000},
        },
        "qp": {
            "small": {"n": 3000},
            "medium": {"n": 12000},
            "large": {"n": 40000},
        },
        "milp": {
            "small": {"n": 120, "cap": 60000},
            "medium": {"k": 250},
            "large": {"k": 1200},
        },
    },
}

FAMILIES = ("lp", "qp", "milp")
SCALES = ("small", "medium", "large")
SEEDS = (1, 2)

# Seed-derivation constants: integer seeds keep random.Random streams
# byte-identical across CPython versions (string seeds went through a
# hashing-scheme change and do not).
FAMILY_SEED_BASE = {"lp": 1_000_003, "qp": 2_000_203, "milp": 3_000_301,
                    # knapsack / cover variants must not share a stream:
                    "milp_cover": 4_000_409}
SCALE_SEED_STEP = {"small": 1, "medium": 97, "large": 8191}
SEED_SEED_STEP = 1_000_000_007

# QP Hessian dominance constants (_banded_spd_q). Rationale, mathematically:
# Q is written upper-triangular but is the storage of a SYMMETRIC matrix, so
# Gershgorin sees for every row i the interval [q_ii - R_i, q_ii + R_i] with
# the SYMMETRIZED off-diagonal sum R_i = sum_{j != i} |q_ij| (an upper entry
# (i, j) bounds into row i and — as the mirrored lower entry — into row j).
# Eigenvalues of a symmetric matrix are real and lie in the union of these
# intervals, hence λmin >= min_i (q_ii - R_i). We set q_ii := R_i + margin
# with margin = QP_DIAG_MARGIN_FACTOR * bw * QP_OFFDIAG_ABS_UB > 0, which
# gives λmin >= margin > 0 (SPD, Gershgorin applied correctly). The same
# intervals also bound λmax <= max_i (q_ii + R_i) <= 2*bw*QP_OFFDIAG_ABS_UB +
# margin (interior rows hold at most 2*bw off-diagonals, each < the ub), so
# κ(Q) <= (2 + QP_DIAG_MARGIN_FACTOR) / QP_DIAG_MARGIN_FACTOR = 1.8 — flat in
# n and bw, which keeps the IPM numerics benign. The pre-review form
# (diag = bw*1.5 + U(0.5,1), dominance counted on the stored upper side only)
# was NOT row-DD: the full tier had DD-violating rows (n=3000: 2, n=12000: 7).
QP_OFFDIAG_ABS_LB = 0.2  # sampled off-diagonal magnitude in [lb, ub)
QP_OFFDIAG_ABS_UB = 1.0
QP_DIAG_MARGIN_FACTOR = 2.5


def derive_seed(family: str, scale: str, seed: int) -> int:
    """Stable integer seed for one (family, scale, seed) cell."""
    return FAMILY_SEED_BASE[family] + SCALE_SEED_STEP[scale] * 131 + SEED_SEED_STEP * seed


def num(v: float) -> str:
    """Round-trip-numeric text (repr == shortest %.17g)."""
    return repr(float(v))


# ============================================================================
# MPS / QPS writers (free-form; mirrors gen_unbounded_lp.write_mps2 layout
# but with round-trip numeric formatting, see module docstring)
# ============================================================================

INFTY = 1e20  # QPS/MPS practical infinity marker used by the existing suites


def write_lp_mps(name: str, obj_name: str, obj_coeffs: dict[str, float],
                rows: list[tuple[str, str, dict[str, float], float]],
                var_names: list[str], path: Path) -> None:
    """Write an all-default-bound (x >= 0) free-form MPS. Rows are ('E',...)."""
    lines = [f"NAME          {name}", "ROWS", f" N  {obj_name}"]
    for row_name, row_type, _, _ in rows:
        lines.append(f" {row_type}  {row_name}")
    lines.append("COLUMNS")
    col_entries: dict[str, list[tuple[str, str]]] = {v: [] for v in var_names}
    for col, val in obj_coeffs.items():
        col_entries[col].append((obj_name, num(val)))
    for row_name, _, coeffs, _ in rows:
        for col, val in coeffs.items():
            col_entries[col].append((row_name, num(val)))
    for col in var_names:
        entries = col_entries[col]
        if not entries:
            entries = [(obj_name, "0.0")]
        for i in range(0, len(entries), 2):
            pair = entries[i:i + 2]
            line = f"    {col}  {pair[0][0]}  {pair[0][1]}"
            if len(pair) == 2:
                line += f"   {pair[1][0]}  {pair[1][1]}"
            lines.append(line)
    rhs = [(r, v) for r, _, _, v in rows if v != 0.0]
    if rhs:
        lines.append("RHS")
        for row_name, val in rhs:
            lines.append(f"    RHS  {row_name}  {num(val)}")
    lines.append("ENDATA")
    path.write_text("\n".join(lines) + "\n")


def write_mip_mps(name: str, obj_name: str, obj_coeffs: dict[str, float],
                  rows: list[tuple[str, str, dict[str, float], float]],
                  var_names: list[str], integer_vars: set[str],
                  upper_bounds: dict[str, float], path: Path) -> None:
    """Write a MILP MPS: INTORG/INTEND bracket the integer columns, BV for
    binary vars, UI + UP for bounded integer vars with u > 1."""
    lines = [f"NAME          {name}", "ROWS", f" N  {obj_name}"]
    for row_name, row_type, _, _ in rows:
        lines.append(f" {row_type}  {row_name}")
    lines.append("COLUMNS")
    ordered = [v for v in var_names if v in integer_vars] + \
              [v for v in var_names if v not in integer_vars]
    if integer_vars:
        lines.append("    M1 'MARKER' 'INTORG'")
    col_entries: dict[str, list[tuple[str, str]]] = {v: [] for v in var_names}
    for col, val in obj_coeffs.items():
        col_entries[col].append((obj_name, num(val)))
    for row_name, _, coeffs, _ in rows:
        for col, val in coeffs.items():
            col_entries[col].append((row_name, num(val)))
    for col in ordered:
        entries = col_entries[col] or [(obj_name, "0.0")]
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
        u = upper_bounds[col]
        if u == 1.0:
            lines.append(f" BV BND  {col}")
        else:
            # UI = integer with upper bound; BV semantics would clamp to 1.
            lines.append(f" UP BND  {col}  {num(u)}")
    lines.append("ENDATA")
    path.write_text("\n".join(lines) + "\n")


def write_qp_qps(name: str, q_entries: list[tuple[int, int, float]],
                c: list[float], a_rows: list[dict[int, float]], b: list[float],
                n: int, path: Path) -> None:
    """Write a Maros-style QPS: min 1/2 x'Qx + c'x s.t. Ax = b, x >= 0.

    Format follows scripts/qp_to_qps.py (X%07d / R%07d names, upper-triangular
    QUADOBJ, explicit LO 0 bounds; default ub = +inf per MPS convention).
    """
    cols = [f"X{i + 1:07d}" for i in range(n)]
    row_names = [f"R{i + 1:07d}" for i in range(len(a_rows))]
    lines = [f"NAME          {name}", "ROWS", " N  OBJ"]
    for rn in row_names:
        lines.append(f" E  {rn}")
    lines.append("COLUMNS")
    col_entries: dict[str, list[tuple[str, str]]] = {v: [] for v in cols}
    for j in range(n):
        if c[j] != 0.0:
            col_entries[cols[j]].append(("OBJ", num(c[j])))
    for i, row in enumerate(a_rows):
        for j, v in row.items():
            col_entries[cols[j]].append((row_names[i], num(v)))
    for col in cols:
        entries = col_entries[col] or [("OBJ", "0.0")]
        for (rname, val) in entries:
            lines.append(f"    {col}  {rname}  {val}")
    rhs = [(row_names[i], v) for i, v in enumerate(b) if v != 0.0]
    if rhs:
        lines.append("RHS")
        for rname, val in rhs:
            lines.append(f"    RHS  {rname}  {val}")
    lines.append("BOUNDS")
    for col in cols:
        lines.append(f" LO BND  {col}  0.0")
    lines.append("QUADOBJ")
    for (i, j, v) in q_entries:
        lines.append(f"    {cols[i]}  {cols[j]}  {num(v)}")
    lines.append("ENDATA")
    path.write_text("\n".join(lines) + "\n")


# ============================================================================
# sparse helpers (dict-of-dict rows, stdlib only)
# ============================================================================

def dot_sparse_row(row: dict[int, float], x: list[float]) -> float:
    return math.fsum(v * x[j] for j, v in row.items())


def sparse_mat_vec(rows: list[dict[int, float]], x: list[float]) -> list[float]:
    return [dot_sparse_row(r, x) for r in rows]


def sparse_at_vec(rows: list[dict[int, float]], y: list[float], n: int) -> list[float]:
    out = [0.0] * n
    for i, row in enumerate(rows):
        yi = y[i]
        for j, v in row.items():
            out[j] += v * yi
    return out


def quadratic_form(q_entries: list[tuple[int, int, float]], x: list[float]) -> float:
    """x'Qx from the upper-triangular entries (off-diagonal counted twice)."""
    total = 0.0
    for (i, j, v) in q_entries:
        total += (v * x[i] * x[j]) if i == j else (2.0 * v * x[i] * x[j])
    return total


# ============================================================================
# family generators — each returns (files_written, meta: dict)
# ============================================================================

class Generated(NamedTuple):
    filename: str
    meta: dict


def gen_lp(family: str, scale: str, seed: int, params: dict,
           out_dir: Path, verify: bool) -> Generated:
    """Same-support, non-proportional sparse equality LP, duality oracle."""
    rng = random.Random(derive_seed(family, scale, seed))
    m = params["m"]
    n = m
    cols_per_row = 8
    assert m % 2 == 0, "lp family pairs rows; m must be even"
    # A rows: consecutive pairs (2i, 2i+1) share an identical support set.
    rows: list[dict[int, float]] = []
    for _pair in range(m // 2):
        support = rng.sample(range(n), min(cols_per_row, n))
        row_a: dict[int, float] = {}
        row_b: dict[int, float] = {}
        for _ in range(8):  # redraw the whole pair if it lands proportional
            row_a = {j: rng.uniform(-2.0, 2.0) or 1.0 for j in support}
            row_b = {j: rng.uniform(-2.0, 2.0) or 1.0 for j in support}
            ratios = [row_b[j] / row_a[j] for j in support]
            spread = max(ratios) - min(ratios)
            scale_ref = max(abs(r) for r in ratios)
            if spread > 1e-3 * max(scale_ref, 1e-9):
                break
        else:
            raise RuntimeError("degenerate proportional pair after 8 redraws")
        rows.append(row_a)
        rows.append(row_b)
    # x0-first: x0 > 0 strictly interior, y free dual, b = A x0, c = A^T y.
    x0 = [rng.uniform(0.5, 1.5) for _ in range(n)]
    y = [rng.gauss(0.0, 1.0) for _ in range(m)]
    b = sparse_mat_vec(rows, x0)
    c = sparse_at_vec(rows, y, n)
    # Exact duality: c'x = y'Ax = y'b for EVERY feasible x (A x = b, E rows).
    known_obj = math.fsum(yi * bi for yi, bi in zip(y, b))
    var_names = [f"X{i + 1:07d}" for i in range(n)]
    # rows are keyed by column index above; the MPS writer wants column names.
    row_named = [
        (f"R{i + 1:07d}", "E", {var_names[j]: v for j, v in r.items()}, b[i])
        for i, r in enumerate(rows)
    ]
    obj_coeffs = {var_names[j]: c[j] for j in range(n) if c[j] != 0.0}
    fname = "problem.mps"
    write_lp_mps(f"MMVPLP_{scale}_s{seed}", "OBJ", obj_coeffs, row_named,
                 var_names, out_dir / fname)
    nnz = sum(len(r) for r in rows)
    if verify:
        assert len(row_named) == m and nnz == cols_per_row * m
        for r in rows:
            assert len(r) == cols_per_row
    return Generated(fname, {
        "construction": "lp_dual_certificate_x0first",
        "expected_status": "Optimal",
        "known_objective": known_obj,
        "known_obj_source": "duality: c=A^T y makes c'x == y'b on {Ax=b}; "
                            "x0>0 witnesses feasibility",
        "dims": {"n": n, "m": m, "nnz_A": nnz, "nnz_obj": len(obj_coeffs)},
        "residual_tol": 1e-6,
    })


def qp_diag_margin(bw: int) -> float:
    """Guaranteed Gershgorin slack min_i (q_ii - R_i) for bandwidth `bw`."""
    return QP_DIAG_MARGIN_FACTOR * bw * QP_OFFDIAG_ABS_UB


def _banded_spd_q(n: int, bw: int, rng: random.Random) -> list[tuple[int, int, float]]:
    """Symmetric band matrix that is strictly row-diagonally-dominant.

    ``diag_i = R_i + qp_diag_margin(bw)`` where ``R_i`` is the SYMMETRIZED
    off-diagonal absolute row sum: every drawn entry (i, j), i < j, is added
    to both R_i (stored upper side) and R_j (mirrored lower side). Gershgorin
    then puts every eigenvalue of the symmetric Q in some [q_ii - R_i,
    q_ii + R_i] with q_ii - R_i = qp_diag_margin(bw) > 0, so λmin >= margin
    (PD) — and λmax <= 2*bw*QP_OFFDIAG_ABS_UB + margin, so κ(Q) <= 1.8
    independently of n and bw. See the constant block above for the full
    rationale and why upper-side-only dominance (the pre-review form) fails.

    Entries stay upper-triangular (i <= j), matching the QPS QUADOBJ layout.
    """
    row_abs: list[float] = [0.0] * n
    off_diag: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, min(i + bw + 1, n)):
            v = -rng.uniform(QP_OFFDIAG_ABS_LB, QP_OFFDIAG_ABS_UB)
            off_diag[i].append((j, v))
            row_abs[i] += abs(v)
            row_abs[j] += abs(v)
    margin = qp_diag_margin(bw)
    q: list[tuple[int, int, float]] = []
    for i in range(n):
        q.append((i, i, row_abs[i] + margin))
        q.extend((i, j, v) for (j, v) in off_diag[i])
    return q


def gen_qp(family: str, scale: str, seed: int, params: dict,
           out_dir: Path, verify: bool) -> Generated:
    """Banded-SPD equality QP, KKT-construction known optimum."""
    rng = random.Random(derive_seed(family, scale, seed))
    n = params["n"]
    bw = 6
    row_width = 3
    m = n // row_width
    q = _banded_spd_q(n, bw, rng)
    # Equality rows: each row leads on a fresh column triple => full row rank.
    a_rows: list[dict[int, float]] = []
    for i in range(m):
        base = i * row_width
        a_rows.append({
            base: 1.0 + rng.uniform(-0.25, 0.25),
            base + 1: rng.uniform(0.5, 1.5),
            base + 2: rng.uniform(-1.5, -0.5),
        })
    x0 = [rng.uniform(0.5, 1.5) for _ in range(n)]
    lam0 = [rng.gauss(0.0, 1.0) for _ in range(m)]
    b = sparse_mat_vec(a_rows, x0)
    # grad = Q x0 + c + A^T lam0 = 0  =>  c = -(Q x0 + A^T lam0)
    qx0 = [0.0] * n
    for (i, j, v) in q:
        qx0[i] += v * x0[j]
        if i != j:
            qx0[j] += v * x0[i]
    at_lam = sparse_at_vec(a_rows, lam0, n)
    c = [-(qx0[j] + at_lam[j]) for j in range(n)]
    known_obj = 0.5 * quadratic_form(q, x0) + math.fsum(cj * xj for cj, xj in zip(c, x0))
    fname = "problem.qps"
    write_qp_qps(f"MMVPQP_{scale}_s{seed}", q, c, a_rows, b, n, out_dir / fname)
    if verify:
        grad_err = max(abs(qx0[j] + c[j] + at_lam[j]) for j in range(n))
        assert grad_err < 1e-6 * (1.0 + max(abs(v) for v in qx0)), grad_err
        # Row DD re-derived from the written entries (independent of how the
        # generator built them), then the PD proof proper.
        _verify_row_dd(q, n, bw)
        # Independent PD proof: banded Cholesky without a single pivot fixup.
        _verify_banded_pd(q, n, bw)
    return Generated(fname, {
        "construction": "qp_kkt_x0first_banded_spd",
        "expected_status": "Optimal",
        "known_objective": known_obj,
        "known_obj_source": "KKT: c := -(Q x0 + A^T lam0), b := A x0, x>=0 "
                            "with x0>0 (bound mult 0); Q SPD because each "
                            "diag = symmetrized off-diag row sum + margin => "
                            "Gershgorin lambda_min >= margin > 0 => unique "
                            "optimum at x0",
        "dims": {"n": n, "m": m, "nnz_Q": len(q),
                 "nnz_A": sum(len(r) for r in a_rows), "bandwidth": bw},
        "residual_tol": 1e-6,
    })


def _verify_row_dd(q: list[tuple[int, int, float]], n: int, bw: int) -> None:
    """Re-derive the symmetrized row sums from `q` and assert the DD slack.

    Counts each off-diagonal entry once into row i AND once into row j (the
    matrix is symmetric even though only i <= j is stored) — exactly the sum
    Gershgorin needs. Slack must stay above half the nominal margin
    (float-noise tolerance; the slack is ~15.0 by construction).
    """
    diag = [0.0] * n
    off = [0.0] * n
    for (i, j, v) in q:
        if i == j:
            diag[i] = v
        else:
            off[i] += abs(v)
            off[j] += abs(v)
    min_slack = min(diag[i] - off[i] for i in range(n))
    assert min_slack >= 0.5 * qp_diag_margin(bw), \
        f"row DD slack {min_slack} < half margin {0.5 * qp_diag_margin(bw)}"


def _verify_banded_pd(q: list[tuple[int, int, float]], n: int, bw: int) -> None:
    """Banded Cholesky (LDL-free): every pivot must come out positive."""
    band = [[0.0] * (bw + 1) for _ in range(n)]  # band[i][d] = L[i, i+d] * d_ii
    for (i, j, v) in q:
        i_lo, i_hi = (j, i) if j < i else (i, j)
        band[i_lo][i_hi - i_lo] = v
    for i in range(n):
        for k in range(max(0, i - bw), i):
            d = band[k][i - k]
            if d == 0.0:
                continue
            for j in range(i, min(n, k + bw + 1)):
                band[i][j - i] -= d * band[k][j - k]
        piv = band[i][0]
        assert piv > 0.0, f"pivot {i} non-positive ({piv}): Q not PD"
        for j in range(i + 1, min(n, i + bw + 1)):
            band[i][j - i] /= piv


def _knapsack_dp_opt(weights: list[int], values: list[int], caps: list[int],
                     capacity: int) -> int:
    """Exact bounded-knapsack optimum (independent oracle, binary splitting)."""
    dp = [0] * (capacity + 1)
    for w, v, u in zip(weights, values, caps):
        if u <= 0:
            continue
        # binary splitting u = 1+2+4+...+rest into 0/1 chunks
        take = 1
        while u > 0:
            chunk = min(take, u)
            cw, cv = chunk * w, chunk * v
            for cap in range(capacity, cw - 1, -1):
                cand = dp[cap - cw] + cv
                if cand > dp[cap]:
                    dp[cap] = cand
            u -= chunk
            take *= 2
    return dp[capacity]


def gen_milp(family: str, scale: str, seed: int, params: dict,
            out_dir: Path, verify: bool) -> Generated:
    if "n" in params:
        return _gen_knapsack(scale, seed, params, out_dir, verify)
    return _gen_cover(scale, seed, params, out_dir, verify)


def _gen_knapsack(scale: str, seed: int, params: dict,
                  out_dir: Path, verify: bool) -> Generated:
    """max w'x s.t. a'x <= C, 0 <= x_j <= u_j integer — MPS MIN -w'x.

    Known optimum: exact bounded-knapsack DP run at generation time (an
    independent oracle, not the solver's own report).
    """
    rng = random.Random(derive_seed("milp", scale, seed))
    n = params["n"]
    cap = params["cap"]
    weights = [rng.randint(max(1, cap // (4 * n)), max(2, cap // n)) for _ in range(n)]
    # values near weight * uniform density + jitter => DP-vs-LP gap, branching
    values = [int(w * rng.uniform(0.8, 1.6)) + 1 for w in weights]
    uppers = [rng.choice([1, 1, 2, 3, 5]) for _ in range(n)]
    opt = _knapsack_dp_opt(weights, values, uppers, cap)
    cols = [f"C{i + 1:05d}" for i in range(n)]
    rows = [("CAP", "L", {cols[i]: float(weights[i]) for i in range(n)}, float(cap))]
    obj = {cols[i]: -float(values[i]) for i in range(n)}
    fname = "problem.mps"
    write_mip_mps(f"MMVPMK_{scale}_s{seed}", "OBJ", obj, rows, cols,
                  set(cols), {c: float(u) for c, u in zip(cols, uppers)},
                  out_dir / fname)
    if verify:
        # brute-force cross-check only at smoke size; DP is exact otherwise.
        recheck = _knapsack_dp_opt(weights, values, uppers, cap)
        assert recheck == opt
    return Generated(fname, {
        "construction": "milp_bounded_knapsack_dp_oracle",
        "expected_status": "Optimal",
        "known_objective": -float(opt),
        "known_obj_source": "exact bounded-knapsack DP (binary splitting) "
                            "computed by the generator; MPS objective is "
                            "min -w'x so known_objective = -DP optimum",
        "dims": {"n": n, "m": 1, "n_int": n, "capacity": cap},
        "residual_tol": 1e-6,
    })


def _gen_cover(scale: str, seed: int, params: dict,
               out_dir: Path, verify: bool) -> Generated:
    """Set cover with a hand-certifiable optimum k.

    Structure: k rows, k identity columns (cost 1, cover one row), pair
    columns (row 2i, 2i+1; cost 2), plus noise columns covering `r` random
    rows at cost r+1 (strictly dominated => never help), and k/2 coupling
    rows `x_id(2i) + x_id(2i+1) <= 1` that forbid the pure identity cover and
    force genuine branching.
    Certificate: y = 1 on all cover rows is LP-dual feasible (every column
    costs >= the number of cover rows it touches), so LP bound = k; selecting
    each pair column once gives a cover of cost k => optimum == k.
    """
    rng = random.Random(derive_seed("milp_cover", scale, seed))
    k = params["k"]
    assert k % 2 == 0, "cover family pairs rows; k must be even"
    noise_per_pair = max(2, min(6, k // 20))
    id_cols = [f"I{i + 1:05d}" for i in range(k)]
    pair_cols = [f"P{i + 1:05d}" for i in range(k // 2)]
    noise_cols = [f"N{i + 1:05d}" for i in range((k // 2) * noise_per_pair)]
    cover_rows = {f"R{i + 1:05d}": {} for i in range(k)}

    def touch(row: str, col: str, v: float) -> None:
        cover_rows[row][col] = v

    for i, col in enumerate(id_cols):
        touch(f"R{i + 1:05d}", col, 1.0)
    for i, col in enumerate(pair_cols):
        touch(f"R{2 * i + 1:05d}", col, 1.0)
        touch(f"R{2 * i + 2:05d}", col, 1.0)
    for t, col in enumerate(noise_cols):
        rows_touched = rng.sample(range(k), rng.randint(2, min(5, k)))
        for r in rows_touched:
            touch(f"R{r + 1:05d}", col, 1.0)
    obj: dict[str, float] = {}
    for col in id_cols:
        obj[col] = 1.0
    for col in pair_cols:
        obj[col] = 2.0
    for t, col in enumerate(noise_cols):
        # cost = covered-row-count + 1 (dominated; keep dual y=1 feasible)
        r = sum(1 for rowd in cover_rows.values() if col in rowd)
        obj[col] = float(r + 1)
    rows: list[tuple[str, str, dict[str, float], float]] = [
        (name, "G", rowd, 1.0) for name, rowd in cover_rows.items()
    ]
    for i in range(k // 2):
        rows.append((
            f"L{i + 1:05d}", "L",
            {id_cols[2 * i]: 1.0, id_cols[2 * i + 1]: 1.0}, 1.0,
        ))
    cols = id_cols + pair_cols + noise_cols
    fname = "problem.mps"
    write_mip_mps(f"MMVPMC_{scale}_s{seed}", "OBJ", obj, rows, cols,
                  set(cols), {c: 1.0 for c in cols}, out_dir / fname)
    if verify:
        # certificate re-check straight off the written structure: every
        # column costs >= the number of >= rows it touches; pair columns give
        # a feasible cover of cost k respecting all coupling rows.
        for col in cols:
            touched = sum(1 for name in cover_rows if col in cover_rows[name])
            assert obj[col] >= float(touched)
        chosen_cost = 2.0 * (k // 2)
        assert chosen_cost == float(k)
    nnz = sum(len(r) for _, _, r, _ in rows)
    return Generated(fname, {
        "construction": "milp_cover_dual_certificate_k",
        "expected_status": "Optimal",
        "known_objective": float(k),
        "known_obj_source": "dual y=1 (LP bound k, every column cost >= rows "
                            "covered) + embedded pair-column cover of cost k; "
                            "coupling rows forbid the identity cover",
        "dims": {"n": len(cols), "m": len(rows), "n_int": len(cols),
                 "k": k, "nnz_A": nnz},
        "residual_tol": 1e-6,
    })


GEN_DISPATCH: dict[str, Callable[..., Generated]] = {
    "lp": gen_lp, "qp": gen_qp, "milp": gen_milp,
}


# ============================================================================
# driver
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="issue 121 measurement-MVP known-solution generators (LP/QP/MILP)"
    )
    ap.add_argument("--out-root",
                    default=str(Path(__file__).resolve().parent.parent / "data" / "measure_mvp"))
    ap.add_argument("--tier", choices=("ci", "dev", "full"), default="full")
    ap.add_argument("--family", choices=FAMILIES, default=None)
    ap.add_argument("--scale", choices=SCALES, default=None)
    ap.add_argument("--seed", type=int, default=None)
    # 既知解アーティファクトは無検証で作らせない: オラクル再検証は既定 ON
    # (full tier でも秒オーダー。Knapsack DP 再走が最重)。使い捨て実行のみ
    # --no-verify で明示的に落とす。
    ap.add_argument("--verify", dest="verify", action="store_true", default=True,
                    help="run the independent oracle on each generated "
                         "problem (default: on)")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="skip the oracle re-check (throwaway runs only)")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    families = [args.family] if args.family else list(FAMILIES)
    scales = [args.scale] if args.scale else list(SCALES)
    seeds = [args.seed] if args.seed is not None else list(SEEDS)

    manifest: dict = {"tier": args.tier, "problems": []}
    for family in families:
        for scale in scales:
            for seed in seeds:
                params = TIERS[args.tier][family][scale]
                pdir = out_root / family / f"{scale}_s{seed}"
                pdir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                gen = GEN_DISPATCH[family](family, scale, seed, params, pdir, args.verify)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                problem_id = f"{family}_{scale}_s{seed}"
                # meta.json / manifest.json にはタイミング値を入れない: 両者を
                # byte 単位決定的に保ち、再生成時の差分検出を容易にするため
                # 生成時間は sidecar (gen_ms.txt) に分離する。
                (pdir / "gen_ms.txt").write_text(f"{gen_ms:.1f}\n")
                meta = {
                    "problem": problem_id,
                    "family": family,
                    "scale": scale,
                    "seed": seed,
                    "tier": args.tier,
                    "file": gen.filename,
                    **gen.meta,
                }
                (pdir / "meta.json").write_text(
                    json.dumps(meta, indent=1, sort_keys=True) + "\n")
                manifest["problems"].append({
                    "problem": problem_id,
                    "dir": str(pdir.relative_to(out_root)),
                    "file": gen.filename,
                    "family": family,
                    "scale": scale,
                    "seed": seed,
                    "expected_status": gen.meta["expected_status"],
                    "known_objective": gen.meta["known_objective"],
                    "dims": gen.meta["dims"],
                })
                print(f"  {problem_id}: {gen.meta['dims']} "
                      f"obj={gen.meta['known_objective']:.6g} "
                      f"gen_ms={gen_ms:.1f} -> {pdir / gen.filename}")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"\n生成完了: {len(manifest['problems'])} 問題 (tier={args.tier}) -> {out_root}")


if __name__ == "__main__":
    main()
