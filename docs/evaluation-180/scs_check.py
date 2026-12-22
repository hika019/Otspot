"""Cross-check the 16 pinned tuning cases directly with SCS, without CVXPY."""
import csv
import hashlib
import itertools
import math
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
import scs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from cbflib import parse_cbf_text


def solve(doc):
    # The fixed inputs are small. Build [A | b] and stack the slack
    # coordinates in SCS order (zero, nonnegative, Lorentz cones).
    if doc.integers or doc.maximize or set(doc.var_domain()) - {"F", "L+"}:
        raise ValueError("unexpected tuning problem")
    affine = np.zeros((doc.m, doc.n + 1))
    for key, value in doc.a_coord.items():
        affine[key] = value
    for i, value in doc.b_coord.items():
        affine[i, -1] = value
    cost = np.zeros(doc.n)
    for j, value in doc.obj_a.items():
        cost[j] = value
    zero, soc = [], []
    positive = [np.eye(doc.n, doc.n + 1)[np.array(doc.var_domain()) == "L+"]]
    for kind, lo, hi in doc.con_row_blocks():
        rows = affine[lo:hi]
        if kind == "L=":
            zero.append(rows)
        elif kind == "L+":
            positive.append(rows)
        elif kind == "Q":
            soc.append(rows)
        elif kind == "QR":
            u, v = rows[:2]
            soc.append(np.vstack((u + v, u - v, np.sqrt(2.) * rows[2:])))
        else:
            raise ValueError(kind)
    all_rows = np.vstack(zero + positive + soc)
    data = dict(A=sp.csc_matrix(-all_rows[:, :-1]), b=all_rows[:, -1].copy(), c=cost)
    cones = dict(z=sum(map(len, zero)), l=sum(map(len, positive)), q=list(map(len, soc)))
    result = scs.solve(data, cones, eps_abs=1e-6, eps_rel=1e-6, time_limit_secs=1000,
                       verbose=False)
    return result["info"], float(cost @ result["x"] + doc.obj_b)


def main(root):
    with (HERE.parent / "evaluation-178/inputs.csv").open() as f:
        inputs = [r for r in csv.DictReader(f) if r["path"].startswith("conic/")]
    with (HERE / "cumulative.csv").open() as f:
        certs = [r for r in csv.DictReader(f) if (r["version"], r["suite"]) == ("current", "cert")]
    expected = {f"{family}_s{s}_b{n}" for family, s, n in itertools.product(
        ("socp_ball", "socp_portfolio", "qcqp_ball", "qcqp_portfolio"), (1, 2), (1000, 10000))}
    if any(len(group) != len(expected) or {r["id"] for r in group} != expected
           for group in (inputs, certs)):
        raise ValueError("incomplete or duplicate tuning cases")
    otspot = {r["id"]: float(r["objective"]) for r in certs if r["verified"] == "True"}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "status", "iterations", "scs", "clarabel", "otspot",
                     "scs_vs_clarabel", "scs_vs_otspot", "pass"])
    ok = True
    for row in inputs:
        raw = (root / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"input changed: {row['id']}")
        info, value = solve(parse_cbf_text(raw.decode()))
        refs = [float(row["reference"]), otspot[row["id"]]]
        errors = [abs(value - ref) / max(1., abs(ref)) for ref in refs]
        passed = info["status"] == "solved" and all(
            math.isfinite(e) and e <= 1e-4 for e in errors)
        writer.writerow([row["id"], info["status"], info["iter"], value, *refs, *errors, passed])
        ok &= passed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
